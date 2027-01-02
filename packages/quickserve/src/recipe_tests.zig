// SPDX-License-Identifier: Apache-2.0

//! S4 (#824) Recipes acceptance tests for `quickserve` (`qsrv`): T1–T10 mapped 1-to-1
//! to `#824` acceptance criteria, using `#955` path-derived recipe identity
//! (`<backend>/<stem>[@variant]`, no `recipe.name`), `quickterm` shared terminal UI,
//! `selected_choice` multi-GPU picking, and `QSRV_RECIPE` override.

const std = @import("std");
const qd = @import("quickdevice");
const qe = @import("quickengine");
const qpl = @import("quickpack_lookup");
const qterm = @import("quickterm");
const qs = @import("quickserve");

const Allocator = std.mem.Allocator;

fn makeApple10Profile(gpa: Allocator, with_nax: bool) !qd.DeviceProfile {
    return qd.testProfile(gpa, .{
        .name = "apple-m5-ultra-512",
        .vendor = qd.Vendor.apple,
        .arch = qd.Arch.arm64,
        .os = qd.Os.macos,
        .gpu_family = "apple10",
        .vram_gb = @as(u32, 512),
        .endpoints = @as([]const []const u8, &.{"metal"}),
        .features = if (with_nax)
            @as([]const []const u8, &.{ "fp16", "nax_bf16" })
        else
            @as([]const []const u8, &.{"fp16"}),
    }, .host);
}

fn makeCudaSm90Profile(gpa: Allocator) !qd.DeviceProfile {
    return qd.testProfile(gpa, .{
        .name = "nvidia-h100",
        .vendor = qd.Vendor.nvidia,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "sm90",
        .vram_gb = @as(u32, 80),
        .endpoints = @as([]const []const u8, &.{"cuda"}),
        .features = @as([]const []const u8, &.{"tensor_cores"}),
    }, .host);
}

const METAL_DEFAULT_YAML =
    \\recipe:
    \\  schema: 2
    \\target:
    \\  endpoint: metal
    \\serve:
    \\  context: 8192
    \\  max_concurrent: 4
    \\  defaults:
    \\    temperature: 0.7
    \\
;

const METAL_APPLE10_YAML =
    \\recipe:
    \\  schema: 2
    \\  extends: default
    \\target:
    \\  endpoint: metal
    \\  gpu_family: apple10
    \\serve:
    \\  context: 32768
    \\  memory_budget_mb: 65536
    \\  engine_options:
    \\    kv_quant: q8
    \\
;

const METAL_APPLE10_LONG_YAML =
    \\recipe:
    \\  schema: 2
    \\  extends: apple10
    \\target:
    \\  endpoint: metal
    \\  gpu_family: apple10
    \\serve:
    \\  context: 131072
    \\  max_concurrent: 2
    \\
;

const METAL_APPLE10_NAX_YAML =
    \\recipe:
    \\  schema: 2
    \\  extends: apple10
    \\target:
    \\  endpoint: metal
    \\  gpu_family: apple10
    \\  features: [nax_bf16]
    \\serve:
    \\  context: 65536
    \\
;

const CUDA_SM90_YAML =
    \\recipe:
    \\  schema: 2
    \\target:
    \\  endpoint: cuda
    \\  gpu_family: sm90
    \\serve:
    \\  context: 16384
    \\
;

test "recipes (#2215): the mismatch reason of a number names the wanted and the found value" {
    const gpa = std.testing.allocator;
    const Row = struct { target: qd.TargetSpec, device: qd.MatchProfile, want: []const u8 };
    const rows = [_]Row{
        .{ .target = .{ .memory_gb = 16 }, .device = .{ .memory_gb = 8 }, .want = "memory_gb mismatch: recipe wants 16, device has 8" },
        .{ .target = .{ .memory_gb = 16 }, .device = .{}, .want = "memory_gb unknown: recipe wants 16, device value not reported" },
        .{ .target = .{ .chip = "NVIDIA RTX 5090" }, .device = .{}, .want = "chip: chip mismatch (NVIDIA RTX 5090)" },
    };
    for (rows) |row| {
        const reason = try qs.recipes.formatMismatchReasonAlloc(gpa, &qd.devmatch.accepts(&row.device, &row.target));
        defer gpa.free(reason);
        try std.testing.expectEqualStrings(row.want, reason);
    }
}

test "S4 T1 & T2 & T9: recipe sets context on matching device only, flags beat recipe, settings_json stays empty, R6 no-match root mismatches, canonical startup line lists variants" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.createDirPath(io, "pkg/recipes/cuda");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10.yaml", .data = METAL_APPLE10_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10@long-context.yaml", .data = METAL_APPLE10_LONG_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/cuda/sm90.yaml", .data = CUDA_SM90_YAML });

    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);

    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null);
    defer rset.deinit(gpa);

    // T1: Apple10 matches metal/default -> metal/apple10 (context=32768); CUDA SM90 gets 16384; unmatched device gets 0 + R6 root mismatches.
    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);
    var res_apple = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .overlay_note = "project overlay ./quickdevice.yaml removed metal4",
        .set = &rset,
    }, null);
    defer res_apple.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 32768), res_apple.context);
    try std.testing.expectEqual(@as(u32, 4), res_apple.max_concurrent);
    try std.testing.expectEqual(@as(u64, 65536), res_apple.memory_budget_mb);
    try std.testing.expectEqual(@as(u64, 65536 * 1024 * 1024), res_apple.memoryBudgetBytes());
    try std.testing.expectEqualStrings("{\"kv_quant\":\"q8\"}", res_apple.options_json);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), res_apple.sampling_defaults.temperature, 1e-5);
    try std.testing.expectEqual(@as(usize, 2), res_apple.chain.len);
    try std.testing.expectEqualStrings("metal/default", res_apple.chain[0].name);
    try std.testing.expectEqualStrings("metal/apple10", res_apple.chain[1].name);

    // T9: Canonical #826 S1d startup line names device, backend, overlay_note, chosen path-identity chain, and variants.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatStartupLine(gpa, &aw.writer, &res_apple);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: device apple10 \"apple-m5-ultra-512\" (host), backend metal (project overlay ./quickdevice.yaml removed metal4); chain=metal/default -> metal/apple10") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "variants available: long-context (--variant long-context)") != null);
    }

    // Other device (CUDA SM90) does not get Apple10's 32768.
    var sm90 = try makeCudaSm90Profile(gpa);
    defer sm90.deinit(gpa);
    var res_cuda = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &sm90,
        .backend = "cuda",
        .set = &rset,
    }, null);
    defer res_cuda.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16384), res_cuda.context);

    // Unmatched device (rdna4) -> context stays 0 and R6 startup line prints first mismatch of each root recipe.
    var rdna4 = try qd.testProfile(gpa, .{
        .name = "amd-rx9070",
        .vendor = qd.Vendor.amd,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "gfx1201",
        .endpoints = @as([]const []const u8, &.{"rdna4"}),
    }, .host);
    defer rdna4.deinit(gpa);
    var res_none = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &rdna4,
        .backend = "rdna4",
        .set = &rset,
    }, null);
    defer res_none.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), res_none.context);
    try std.testing.expectEqual(@as(usize, 0), res_none.chain.len);
    try std.testing.expect(res_none.root_mismatches.len >= 2);
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatStartupLine(gpa, &aw.writer, &res_none);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "chain=none") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "root recipe 'metal/default' did not match:") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "root recipe 'cuda/sm90' did not match:") != null);
    }

    // T2: CLI flags beat recipe values.
    var res_flags = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
        .flags = .{
            .context = 4096,
            .max_concurrent = 1,
            .memory_budget_mb = 16384,
            .engine_options_json = "{\"kv_quant\":\"fp16\",\"flash\":true}",
            .defaults_json = "{\"temperature\":0.2}",
        },
    }, null);
    defer res_flags.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 4096), res_flags.context);
    try std.testing.expectEqual(@as(u32, 1), res_flags.max_concurrent);
    try std.testing.expectEqual(@as(u64, 16384), res_flags.memory_budget_mb);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), res_flags.sampling_defaults.temperature, 1e-5);
    try std.testing.expect(std.mem.indexOf(u8, res_flags.options_json, "\"kv_quant\":\"fp16\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, res_flags.options_json, "\"flash\":true") != null);
}

test "recipes (#1840, #1841): every spelling of serve gives the same values; YAML 0 is unset and CLI --max-concurrent 0 beats recipe" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);
    const head = "recipe:\n  schema: 2\n{s}target:\n  vendor: apple\n  os: macos\n  arch: arm64\n{s}{s}\n{s}";

    for ([_][]const u8{ "serve:", "\"serve\":", "'serve':", "serve :" }) |key| {
        errdefer std.debug.print("key {s}\n", .{key});
        const parent = try std.fmt.allocPrint(gpa, head, .{ "", "", key, "  context: 32768\n  max_concurrent: 2\n  engine_options:\n    kv_quant: q8\n" });
        defer gpa.free(parent);
        const child = try std.fmt.allocPrint(gpa, head, .{ "  extends: default\n", "  gpu_family: apple10\n", key, "  context: 0\n  max_concurrent: 0\n" });
        defer gpa.free(child);
        var rset = try qd.loadRecipesWithBuffers(gpa, io, &.{
            .{ .path = "recipes/metal/default.yaml", .bytes = parent },
            .{ .path = "recipes/metal/apple10.yaml", .bytes = child },
        }, &.{}, "serve", null);
        defer rset.deinit(gpa);
        // YAML 0 never replaces parent values, and omitted flags keep recipe values.
        {
            var res = try qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &rset,
                .flags = .{ .context = 0, .max_concurrent = null },
            }, null);
            defer res.deinit(gpa);
            try std.testing.expectEqual(@as(usize, 2), res.chain.len);
            try std.testing.expectEqual(@as(u32, 32768), res.context);
            try std.testing.expectEqual(@as(u32, 2), res.max_concurrent);
            try std.testing.expectEqualStrings("{\"kv_quant\":\"q8\"}", res.options_json);
            for (res.traces) |t| {
                if (std.mem.eql(u8, t.key, "context") or std.mem.eql(u8, t.key, "max_concurrent"))
                    try std.testing.expectEqualStrings("metal/default", t.source);
            }
        }
        // CLI `--max-concurrent 0` (auto) beats the recipe value.
        {
            var res = try qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &rset,
                .flags = .{ .max_concurrent = 0 },
            }, null);
            defer res.deinit(gpa);
            try std.testing.expectEqual(@as(u32, 32768), res.context);
            try std.testing.expectEqual(@as(u32, 0), res.max_concurrent);
            for (res.traces) |t| {
                if (std.mem.eql(u8, t.key, "max_concurrent"))
                    try std.testing.expectEqualStrings("flag", t.source);
            }
        }

        // The check of a relative path sees the block too.
        const missing = try std.fmt.allocPrint(gpa, head, .{ "", "", key, "  engine_options:\n    table: ./no-such-file.bin\n" });
        defer gpa.free(missing);
        var mset = try qd.loadRecipesWithBuffers(gpa, io, &.{.{ .path = "recipes/metal/default.yaml", .bytes = missing }}, &.{}, "serve", null);
        defer mset.deinit(gpa);
        try std.testing.expectError(error.RelativePathMissing, qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &mset,
        }, null));
    }
}

test "S4 T3: unknown serve key, api_key, engine_settings, settings_json, recipe.name, folder/endpoint mismatch, and missing R4 relative path are refused" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const bad_blocks = [_][]const u8{
        "serve:\n  unknown_knob: 1\n",
        "serve:\n  api_key: secret\n",
        "serve:\n  engine_settings:\n    a: 1\n",
        "serve:\n  settings_json: \"{}\"\n",
        "serve:\n  host: 0.0.0.0\n",
        "serve:\n  port: 9000\n",
        "serve:\n  model: /tmp/m\n",
        "serve:\n  defaults:\n    bogus: 1\n",
    };
    for (bad_blocks) |blk| {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.UnknownServeKey, qs.recipes.parseServeBlock(gpa, blk, "", &diag));
        try std.testing.expect(diag.message().len > 0);
    }

    // Schema-2 refuses explicit `recipe.name:` (identity is strictly path-derived `<backend>/<stem>[@variant]`).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "pkg/recipes/metal");
        try tmp.dir.writeFile(io, .{
            .sub_path = "pkg/recipes/metal/named.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\  name: forbidden-name
            \\target:
            \\  endpoint: metal
            \\serve:
            \\  context: 4096
            \\
            ,
        });
        const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
        defer gpa.free(pkg_dir);
        try std.testing.expectError(error.UnexpectedRecipeName, qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null));
    }

    // Folder/endpoint disagreement refused by quickdevice.loadRecipes.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "pkg/recipes/cuda");
        try tmp.dir.writeFile(io, .{
            .sub_path = "pkg/recipes/cuda/bad.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  endpoint: metal
            \\serve:
            \\  context: 4096
            \\
            ,
        });
        const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
        defer gpa.free(pkg_dir);
        try std.testing.expectError(error.FolderEndpointMismatch, qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null));
    }

    // R4: relative path inside serve.engine_options missing file is refused; existing file resolves cleanly.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "pkg/recipes/metal");
        const recipe_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg/recipes/metal/r.yaml", .{&tmp.sub_path});
        defer gpa.free(recipe_path);

        const missing_yaml = "serve:\n  engine_options:\n    draft_path: ./missing_draft.bin\n";
        try std.testing.expectError(error.RelativePathMissing, qs.recipes.parseServeBlock(gpa, missing_yaml, recipe_path, null));

        try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/present_draft.bin", .data = "ok" });
        const present_yaml = "serve:\n  engine_options:\n    draft_path: ./present_draft.bin\n";
        var ov = try qs.recipes.parseServeBlock(gpa, present_yaml, recipe_path, null);
        defer ov.deinit(gpa);
        try std.testing.expect(std.mem.indexOf(u8, ov.engine_options_json.?, "present_draft.bin") != null);
    }
}

test "S4 T4 & T5 & T6: --variant long-context, VariantNotFound lists variants, project extends package recipe, path identity --recipe/QSRV_RECIPE + AmbiguousRecipeName, and qsrv recipe show --json" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.createDirPath(io, "pkg/recipes/cuda");
    try tmp.dir.createDirPath(io, "proj/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10.yaml", .data = METAL_APPLE10_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10@long-context.yaml", .data = METAL_APPLE10_LONG_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/cuda/default.yaml", .data = CUDA_SM90_YAML });
    // T5: Project recipe overrides context via `extends:` package recipe (bare stem or canonical `<backend>/<stem>`).
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "name: test-proj\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/recipes/metal/apple10-local.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: metal/apple10
        \\target:
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\serve:
        \\  context: 49152
        \\
        ,
    });

    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);

    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, proj_dir, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // T5: Without --variant, deepest plain recipe (project override) wins.
    var res_plain = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .backend_rule = "single_gpu",
        .set = &rset,
    }, null);
    defer res_plain.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 49152), res_plain.context);
    try std.testing.expectEqual(@as(u32, 4), res_plain.max_concurrent);

    // Path identity resolution:
    // - Canonical `<backend>/<stem>` (`metal/apple10`) resolves cleanly.
    {
        var res_canon = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .forced_recipe = "metal/apple10",
        }, null);
        defer res_canon.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32768), res_canon.context);
        try std.testing.expectEqualStrings("metal/apple10", res_canon.chain[res_canon.chain.len - 1].name);
    }
    // - Unique bare stem (`apple10`) resolves cleanly.
    {
        var res_bare = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .forced_recipe = "apple10",
        }, null);
        defer res_bare.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32768), res_bare.context);
        try std.testing.expectEqualStrings("metal/apple10", res_bare.chain[res_bare.chain.len - 1].name);
    }
    // - Ambiguous bare stem (`default` exists under both `metal/default` and `cuda/default`) fails with AmbiguousRecipeName listing both matches.
    {
        var amb_diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.AmbiguousRecipeName, qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .forced_recipe = "default",
        }, &amb_diag));
        try std.testing.expect(std.mem.indexOf(u8, amb_diag.message(), "metal/default") != null);
        try std.testing.expect(std.mem.indexOf(u8, amb_diag.message(), "cuda/default") != null);
    }

    // T4: --variant long-context selects <device>@long-context.yaml.
    var res_var = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
        .variant = "long-context",
    }, null);
    defer res_var.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 131072), res_var.context);
    try std.testing.expectEqual(@as(u32, 2), res_var.max_concurrent);

    // T4: Unknown --variant fails with VariantNotFound listing available variants.
    var diag: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(error.VariantNotFound, qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
        .variant = "does-not-exist",
    }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "long-context") != null);

    // T6: `qsrv recipe show --json` dispatches before serve flags and lists every value with its canonical path-identity recipe source.
    const cmd = try qs.cli.parseCommand(&.{ "recipe", "show", "--json" });
    try std.testing.expect(cmd == .recipe_show);
    try std.testing.expect(cmd.recipe_show.json);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try qs.recipes.formatRecipeShow(gpa, &aw.writer, &apple10, &res_plain, true);
    const parsed_json = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed_json.deinit();
    const values = parsed_json.value.object.get("values").?.array.items;
    var saw_context_source = false;
    var saw_mc_source = false;
    for (values) |entry| {
        const k = entry.object.get("key").?.string;
        const v = entry.object.get("value").?.string;
        const src = entry.object.get("source").?.string;
        if (std.mem.eql(u8, k, "context")) {
            try std.testing.expectEqualStrings("49152", v);
            try std.testing.expectEqualStrings("metal/apple10-local", src);
            saw_context_source = true;
        } else if (std.mem.eql(u8, k, "max_concurrent")) {
            try std.testing.expectEqualStrings("4", v);
            try std.testing.expectEqualStrings("metal/default", src);
            saw_mc_source = true;
        }
    }
    try std.testing.expect(saw_context_source);
    try std.testing.expect(saw_mc_source);

    // Missing recipe folder counts as empty (no error).
    const missing_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/no_such_dir", .{&tmp.sub_path});
    defer gpa.free(missing_dir);
    var empty_set = try qs.recipes.loadServeRecipeSet(gpa, io, missing_dir, null, null);
    defer empty_set.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), empty_set.recipes.len);
}

test "S4 T7 & T8: forced recipe enforces attested nax, TTY skips menu on plain match, and unknown machine prompts every time" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.createDirPath(io, "pkg/recipes/cuda");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10.yaml", .data = METAL_APPLE10_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10@long-context.yaml", .data = METAL_APPLE10_LONG_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10-nax.yaml", .data = METAL_APPLE10_NAX_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/cuda/sm90.yaml", .data = CUDA_SM90_YAML });

    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);

    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null);
    defer rset.deinit(gpa);

    var apple10_no_nax = try makeApple10Profile(gpa, false);
    defer apple10_no_nax.deinit(gpa);
    var apple10_with_nax = try makeApple10Profile(gpa, true);
    defer apple10_with_nax.deinit(gpa);

    // T7: Forcing a recipe requiring attested `nax_bf16` fails when hardware lacks `nax_bf16`, succeeds when probed.
    var diag: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(error.AttestedFeatureNotObserved, qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10_no_nax,
        .backend = "metal",
        .set = &rset,
        .forced_recipe = "metal/apple10-nax",
    }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "nax_bf16") != null);

    var res_nax_ok = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10_with_nax,
        .backend = "metal",
        .set = &rset,
        .forced_recipe = "metal/apple10-nax",
    }, null);
    defer res_nax_ok.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 65536), res_nax_ok.context);

    // T8a: Non-TTY with >1 recipe auto-selects deepest plain match without reading or blocking.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10_no_nax,
            .backend = "metal",
            .set = &rset,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = false },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32768), res.context);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
    }

    // T8b: TTY with a plain match takes the deepest plain match directly without prompting,
    // and formatStartupLine names the matched recipe plus --recipe <name> and `qsrv recipe show`.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10_no_nax,
            .backend = "metal",
            .set = &rset,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32768), res.context);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);

        var line: std.Io.Writer.Allocating = .init(gpa);
        defer line.deinit();
        try qs.recipes.formatStartupLine(gpa, &line.writer, &res);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "metal/apple10") != null);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "--recipe <name>") != null);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "`qsrv recipe show`") != null);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "--variant long-context") != null);
    }

    // T8c: Unknown machine (no plain recipe matches) shows the TTY recipe picker every time (never persists);
    // sorted by file path, index 2 is metal/apple10-nax.yaml ('-' < '.' in apple10.yaml), unavailable for
    // missing attested nax_bf16 and rejected/re-prompted, while index 1 (cuda/sm90) acts like `--recipe cuda/sm90`.
    var unknown_rdna4 = try qd.testProfile(gpa, .{
        .name = "amd-rx9070",
        .vendor = qd.Vendor.amd,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "gfx1201",
        .endpoints = @as([]const []const u8, &.{"rdna4"}),
    }, .host);
    defer unknown_rdna4.deinit(gpa);

    for (0..2) |_| {
        var r = std.Io.Reader.fixed("2\n1\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &unknown_rdna4,
            .backend = "rdna4",
            .set = &rset,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 16384), res.context);
        try std.testing.expectEqual(qd.ChainRule.forced, res.chain_rule);
        const menu = aw.written();
        try std.testing.expect(std.mem.indexOf(u8, menu, "Incompatible recipes:") != null);
        try std.testing.expect(std.mem.indexOf(u8, menu, "[1] cuda/sm90") != null);
        try std.testing.expect(std.mem.indexOf(u8, menu, "[-] metal/apple10-nax [unavailable:") != null);
        try std.testing.expect(std.mem.indexOf(u8, menu, "Choice 2 (metal/apple10-nax) is unavailable:") != null);
    }
}

test "recipes: Enter picks no recipe when only recipes for other devices exist, and equals the run without a terminal" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.createDirPath(io, "pkg/recipes/cuda");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10.yaml", .data = METAL_APPLE10_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/cuda/sm90.yaml", .data = CUDA_SM90_YAML });
    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);
    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null);
    defer rset.deinit(gpa);

    var rdna4 = try qd.testProfile(gpa, .{
        .name = "amd-rx9070",
        .vendor = qd.Vendor.amd,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "gfx1201",
        .endpoints = @as([]const []const u8, &.{"rdna4"}),
    }, .host);
    defer rdna4.deinit(gpa);

    var startup: [2][]u8 = undefined;
    var n: usize = 0;
    defer for (startup[0..n]) |s| gpa.free(s);
    for ([_]bool{ false, true }) |is_tty| {
        var r = std.Io.Reader.fixed("\n");
        var menu: std.Io.Writer.Allocating = .init(gpa);
        defer menu.deinit();
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &rdna4,
            .backend = "rdna4",
            .set = &rset,
            .picker = .{ .reader = &r, .writer = &menu.writer, .is_tty = is_tty },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), res.chain.len);
        try std.testing.expect(res.chain_rule != .forced);
        try std.testing.expectEqual(@as(u32, 0), res.context);
        try std.testing.expectEqual(is_tty, std.mem.indexOf(u8, menu.written(), "press Enter for none") != null);
        try std.testing.expect(std.mem.indexOf(u8, menu.written(), "(default)") == null);

        var line: std.Io.Writer.Allocating = .init(gpa);
        defer line.deinit();
        try qs.recipes.formatStartupLine(gpa, &line.writer, &res);
        startup[n] = try gpa.dupe(u8, line.written());
        n += 1;
    }
    try std.testing.expect(std.mem.indexOf(u8, startup[0], "root recipe 'cuda/sm90' did not match:") != null);
    try std.testing.expectEqualStrings(startup[0], startup[1]);
}

test "S4 T10: resolveProjectBackend falls back to builtin backends outside qpk project, prompts+saves across makers, and refuses 2 same-maker GPUs (#2200)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "home");
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    const home_dir = try tmp.dir.realPathFileAlloc(io, "home", gpa);
    defer gpa.free(home_dir);

    var gpu0 = try makeCudaSm90Profile(gpa);
    defer gpu0.deinit(gpa);
    var gpu1 = try qd.testProfile(gpa, .{
        .name = "gpu-amd",
        .vendor = qd.Vendor.amd,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "gfx1201",
        .endpoints = @as([]const []const u8, &.{"rdna4"}),
    }, .host);
    defer gpu1.deinit(gpa);

    var gpus = [_]qd.ProbedGpu{
        .{ .id = "0000:01:00.0", .profile = gpu0, .endpoints = &.{"cuda"} },
        .{ .id = "0000:02:00.0", .profile = gpu1, .endpoints = &.{"rdna4"} },
    };
    const host: qd.HostProbe = .{
        .host_profile = gpu0,
        .gpus = &gpus,
    };

    // Non-TTY fails closed with BackendChoiceNeeded.
    try std.testing.expectError(error.BackendChoiceNeeded, qs.recipes.resolveProjectBackend(gpa, io, .{
        .project_dir = proj_dir,
        .home_dir = home_dir,
        .engine_arg = "builtin",
        .builtin_backends = &.{ "cuda", "rdna4" },
        .synthetic_host = &host,
    }));

    // End of input at the backend picker cancels and saves nothing: a run without a terminal still needs the choice.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EndOfStream, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{ "cuda", "rdna4" },
            .synthetic_host = &host,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Available backends:") != null);
        try std.testing.expectEqualStrings("selection cancelled", diag.message());
        try std.testing.expectError(error.BackendChoiceNeeded, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{ "cuda", "rdna4" },
            .synthetic_host = &host,
        }));
    }

    // TTY prompts via quickterm, picks choice 2 (rdna4), saves via quickdevice.saveBackendChoice,
    // and subsequent non-TTY call reuses the saved choice automatically!
    {
        var r = std.Io.Reader.fixed("2\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{ "cuda", "rdna4" },
            .synthetic_host = &host,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.in_qpk_project);
        try std.testing.expectEqualStrings("rdna4", res.resolution.backend);
        try std.testing.expectEqualStrings("0000:02:00.0", res.resolution.device_id);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Available backends:") != null);
    }

    // Saved choice is reused without prompting!
    {
        var res2 = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{ "cuda", "rdna4" },
            .synthetic_host = &host,
        });
        defer res2.deinit(gpa);
        try std.testing.expectEqualStrings("rdna4", res2.resolution.backend);
        try std.testing.expectEqualStrings("0000:02:00.0", res2.resolution.device_id);
    }

    // Two GPUs of the same maker (`nvidia`, both `cuda`): qsrv refuses to start and names both
    // cards rather than selecting one card's budget while the engine opens the other (#2200).
    {
        try tmp.dir.createDirPath(io, "proj2");
        const proj2_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj2", .{&tmp.sub_path});
        defer gpa.free(proj2_dir);

        var gpu_b = try qd.testProfile(gpa, .{
            .name = "nvidia-h100-slot2",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .gpu_family = "sm90",
            .vram_gb = @as(u32, 80),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer gpu_b.deinit(gpa);

        var same_gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = gpu0, .endpoints = &.{"cuda"} },
            .{ .id = "0000:02:00.0", .profile = gpu_b, .endpoints = &.{"cuda"} },
        };
        const same_host: qd.HostProbe = .{
            .host_profile = gpu0,
            .gpus = &same_gpus,
        };

        // (a) TTY refuses immediately without prompting and names both cards.
        {
            var r = std.Io.Reader.fixed("2\n");
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            var diag_out: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj2_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"cuda"},
                .synthetic_host = &same_host,
                .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
                .diag = &diag_out,
            }));
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:01:00.0") != null);
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:02:00.0") != null);
            try std.testing.expectEqual(@as(usize, 0), aw.written().len);
            // No saved choice written for the refused multi-GPU project.
            try std.testing.expectEqual(@as(?qd.resolve.SavedChoice, null), try qd.loadBackendChoice(gpa, io, home_dir, proj2_dir, false));
        }

        // (b) Explicit QUICKSILVER_ENDPOINT=cuda also refuses and names both cards.
        {
            var diag_out: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj2_dir,
                .home_dir = home_dir,
                .env_endpoint = "cuda",
                .engine_arg = "builtin",
                .builtin_backends = &.{ "cuda", "cpu" },
                .synthetic_host = &same_host,
                .diag = &diag_out,
            }));
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:01:00.0") != null);
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:02:00.0") != null);
        }

        // (c) Explicit cpu backend stays allowed on a multi-GPU host.
        {
            var res_cpu = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj2_dir,
                .home_dir = home_dir,
                .env_endpoint = "cpu",
                .engine_arg = "builtin",
                .builtin_backends = &.{ "cuda", "cpu" },
                .synthetic_host = &same_host,
            });
            defer res_cpu.deinit(gpa);
            try std.testing.expectEqualStrings("cpu", res_cpu.resolution.backend);
        }
    }
}

test "resolveProjectBackend (#2200): refuses 2 AMD GPUs even when only one matches rdna4, and allows single-maker pick on 2 NVIDIA + 1 AMD" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj-amd");
    try tmp.dir.createDirPath(io, "proj-mix");
    try tmp.dir.createDirPath(io, "home");
    const proj_amd = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj-amd", .{&tmp.sub_path});
    defer gpa.free(proj_amd);
    const proj_mix = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj-mix", .{&tmp.sub_path});
    defer gpa.free(proj_mix);
    const home_dir = try tmp.dir.realPathFileAlloc(io, "home", gpa);
    defer gpa.free(home_dir);

    // 1. Two AMD GPUs (e.g. integrated + discrete) where only the discrete card provides rdna4:
    //    devmatch auto-picks the single rdna4 card, and qsrv still refuses naming both AMD cards.
    {
        var amd_igpu = try qd.testProfile(gpa, .{
            .name = "amd-igpu",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD Raphael iGPU",
            .gpu_family = "gfx1036",
            .vram_gb = @as(u32, 4),
            .endpoints = @as([]const []const u8, &.{"hip"}),
        }, .host);
        defer amd_igpu.deinit(gpa);

        var amd_dgpu = try qd.testProfile(gpa, .{
            .name = "amd-rx9070",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD Radeon RX 9070 XT",
            .gpu_family = "gfx1201",
            .vram_gb = @as(u32, 16),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer amd_dgpu.deinit(gpa);

        var amd_gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:0c:00.0", .profile = amd_igpu, .endpoints = &.{"hip"} },
            .{ .id = "0000:03:00.0", .profile = amd_dgpu, .endpoints = &.{"rdna4"} },
        };
        const amd_host: qd.HostProbe = .{
            .host_profile = amd_dgpu,
            .gpus = &amd_gpus,
        };

        var diag_out: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_amd,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{"rdna4"},
            .synthetic_host = &amd_host,
            .diag = &diag_out,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:0c:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:03:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "AMD Raphael iGPU") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "AMD Radeon RX 9070 XT") != null);
    }

    // 2. Mixed host (2 NVIDIA + 1 AMD): picking NVIDIA refuses naming both NVIDIA cards without
    //    saving a choice; picking the single AMD card succeeds and saves the choice.
    {
        var nv0 = try qd.testProfile(gpa, .{
            .name = "nvidia-0",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "NVIDIA RTX 5090 A",
            .gpu_family = "sm120",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer nv0.deinit(gpa);

        var nv1 = try qd.testProfile(gpa, .{
            .name = "nvidia-1",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "NVIDIA RTX 5090 B",
            .gpu_family = "sm120",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer nv1.deinit(gpa);

        var amd0 = try qd.testProfile(gpa, .{
            .name = "amd-0",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD RX 9070 XT",
            .gpu_family = "gfx1201",
            .vram_gb = @as(u32, 16),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer amd0.deinit(gpa);

        var mix_gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = nv0, .endpoints = &.{"cuda"} },
            .{ .id = "0000:02:00.0", .profile = nv1, .endpoints = &.{"cuda"} },
            .{ .id = "0000:03:00.0", .profile = amd0, .endpoints = &.{"rdna4"} },
        };
        const mix_host: qd.HostProbe = .{
            .host_profile = nv0,
            .gpus = &mix_gpus,
        };

        // Pick choice #2 (second NVIDIA GPU) -> refused, names both NVIDIA cards, does not save.
        {
            var r = std.Io.Reader.fixed("2\n");
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            var diag_out: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_mix,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "cuda", "rdna4" },
                .synthetic_host = &mix_host,
                .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
                .diag = &diag_out,
            }));
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:01:00.0") != null);
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:02:00.0") != null);
            try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "0000:03:00.0") == null);
            try std.testing.expectEqual(@as(?qd.resolve.SavedChoice, null), try qd.loadBackendChoice(gpa, io, home_dir, proj_mix, false));
        }

        // Pick choice #3 (single AMD GPU) -> succeeds and saves the choice.
        {
            var r = std.Io.Reader.fixed("3\n");
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_mix,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "cuda", "rdna4" },
                .synthetic_host = &mix_host,
                .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("rdna4", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:03:00.0", res.resolution.device_id);
        }
    }
}

test "resolveProjectBackend (#2439): identical & different multi-GPU fixtures with/without ROCR/HIP/CUDA_VISIBLE_DEVICES and nonexistent index" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "home");
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    const home_dir = try tmp.dir.realPathFileAlloc(io, "home", gpa);
    defer gpa.free(home_dir);

    // Fixture 1: two identical AMD R9700 GPUs.
    {
        var r0 = try qd.testProfile(gpa, .{
            .name = "amd-r9700-rdna4",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD Radeon AI PRO R9700",
            .gpu_family = "gfx1201",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer r0.deinit(gpa);
        var r1 = try r0.clone(gpa);
        defer r1.deinit(gpa);

        var gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = r0, .endpoints = &.{"rdna4"}, .kfd_node_index = 1 },
            .{ .id = "0000:02:00.0", .profile = r1, .endpoints = &.{"rdna4"}, .kfd_node_index = 2 },
        };
        const host: qd.HostProbe = .{ .host_profile = r0, .gpus = &gpus, .vendor_gpu_counts = .{ .amd = 2 } };

        // Without variable -> refused, naming both cards and ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES.
        {
            var d: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "rdna4", "cpu" },
                .synthetic_host = &host,
                .diag = &d,
            }));
            try std.testing.expect(std.mem.indexOf(u8, d.message(), qd.visible_devices.rocr_env_name) != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message(), qd.visible_devices.hip_env_name) != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message(), "0000:01:00.0") != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message(), "0000:02:00.0") != null);
        }

        // ROCR_VISIBLE_DEVICES=1 -> succeeds on second R9700.
        {
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "rdna4", "cpu" },
                .probe_options = .{ .overlays = null, .visible_devices = .{ .rocr = "1" } },
                .synthetic_host = &host,
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("rdna4", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:02:00.0", res.resolution.device_id);
        }

        // HIP_VISIBLE_DEVICES=1 -> succeeds on second R9700.
        {
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "rdna4", "cpu" },
                .probe_options = .{ .overlays = null, .visible_devices = .{ .hip = "1" } },
                .synthetic_host = &host,
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("rdna4", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:02:00.0", res.resolution.device_id);
        }

        // ROCR_VISIBLE_DEVICES=0,1 leaves 2 GPUs -> still refused naming ROCR_VISIBLE_DEVICES.
        {
            var d: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"rdna4"},
                .probe_options = .{ .overlays = null, .visible_devices = .{ .rocr = "0,1" } },
                .synthetic_host = &host,
                .diag = &d,
            }));
            try std.testing.expect(std.mem.indexOf(u8, d.message(), qd.visible_devices.rocr_env_name) != null);
        }

        // Nonexistent index ROCR_VISIBLE_DEVICES=2 -> refused (NEVER silently falls back to cpu!).
        {
            var d: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.InvalidVisibleDevice, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "rdna4", "cpu" },
                .probe_options = .{ .overlays = null, .visible_devices = .{ .rocr = "2" } },
                .synthetic_host = &host,
                .diag = &d,
            }));
            try std.testing.expect(std.mem.indexOf(u8, d.message(), qd.visible_devices.rocr_env_name) != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message(), "0..1") != null);
        }
    }

    // Fixture 2: two different AMD GPUs (iGPU gfx1036 + dGPU gfx1201).
    {
        var igpu = try qd.testProfile(gpa, .{
            .name = "amd-igpu",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD Raphael iGPU",
            .gpu_family = "gfx1036",
            .vram_gb = @as(u32, 4),
            .endpoints = @as([]const []const u8, &.{"hip"}),
        }, .host);
        defer igpu.deinit(gpa);
        var dgpu = try qd.testProfile(gpa, .{
            .name = "amd-r9700-rdna4",
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "AMD Radeon AI PRO R9700",
            .gpu_family = "gfx1201",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer dgpu.deinit(gpa);

        var gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:0c:00.0", .profile = igpu, .endpoints = &.{"hip"}, .kfd_node_index = 1 },
            .{ .id = "0000:03:00.0", .profile = dgpu, .endpoints = &.{"rdna4"}, .kfd_node_index = 2 },
        };
        const host: qd.HostProbe = .{ .host_profile = dgpu, .gpus = &gpus, .vendor_gpu_counts = .{ .amd = 2 } };

        // ROCR_VISIBLE_DEVICES=1 selects the discrete RDNA4 card cleanly.
        {
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"rdna4"},
                .probe_options = .{ .overlays = null, .visible_devices = .{ .rocr = "1" } },
                .synthetic_host = &host,
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("rdna4", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:03:00.0", res.resolution.device_id);
        }

        // ROCR_VISIBLE_DEVICES=0 exposes only the hip-only iGPU -> rdna4-only refuses (NoUsableBackend).
        try std.testing.expectError(error.NoUsableBackend, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{"rdna4"},
            .probe_options = .{ .overlays = null, .visible_devices = .{ .rocr = "0" } },
            .synthetic_host = &host,
        }));
    }

    // Fixture 3: two identical NVIDIA RTX 5090 GPUs.
    {
        var n0 = try qd.testProfile(gpa, .{
            .name = "nvidia-rtx-5090",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "NVIDIA GeForce RTX 5090",
            .gpu_family = "sm120",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer n0.deinit(gpa);
        var n1 = try n0.clone(gpa);
        defer n1.deinit(gpa);

        var gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = n0, .endpoints = &.{"cuda"} },
            .{ .id = "0000:02:00.0", .profile = n1, .endpoints = &.{"cuda"} },
        };
        const host: qd.HostProbe = .{ .host_profile = n0, .gpus = &gpus, .vendor_gpu_counts = .{ .nvidia = 2 } };

        // Without CUDA_VISIBLE_DEVICES -> refused naming CUDA_VISIBLE_DEVICES.
        {
            var d: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.MultipleGpusOfSameVendor, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"cuda"},
                .synthetic_host = &host,
                .diag = &d,
            }));
            try std.testing.expect(std.mem.indexOf(u8, d.message(), qd.visible_devices.cuda_env_name) != null);
        }

        // With CUDA_VISIBLE_DEVICES=1 -> succeeds on second RTX 5090.
        {
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{ "cuda", "cpu" },
                .probe_options = .{ .overlays = null, .visible_devices = .{ .cuda = "1" } },
                .synthetic_host = &host,
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("cuda", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:02:00.0", res.resolution.device_id);
        }

        // Nonexistent index -> refused (never CPU).
        try std.testing.expectError(error.InvalidVisibleDevice, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .engine_arg = "builtin",
            .builtin_backends = &.{ "cuda", "cpu" },
            .probe_options = .{ .overlays = null, .visible_devices = .{ .cuda = "9" } },
            .synthetic_host = &host,
        }));
    }

    // Fixture 4: two different NVIDIA GPUs (RTX 4090 + RTX 5090).
    {
        var n4090 = try qd.testProfile(gpa, .{
            .name = "nvidia-rtx-4090",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "NVIDIA GeForce RTX 4090",
            .gpu_family = "sm89",
            .vram_gb = @as(u32, 24),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer n4090.deinit(gpa);
        var n5090 = try qd.testProfile(gpa, .{
            .name = "nvidia-rtx-5090",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .chip = "NVIDIA GeForce RTX 5090",
            .gpu_family = "sm120",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer n5090.deinit(gpa);

        var gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = n4090, .endpoints = &.{"cuda"} },
            .{ .id = "0000:02:00.0", .profile = n5090, .endpoints = &.{"cuda"} },
        };
        const host: qd.HostProbe = .{ .host_profile = n4090, .gpus = &gpus, .vendor_gpu_counts = .{ .nvidia = 2 } };

        // CUDA_VISIBLE_DEVICES=1 alone -> refused naming CUDA_DEVICE_ORDER=PCI_BUS_ID.
        {
            var d: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.InvalidVisibleDevice, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"cuda"},
                .probe_options = .{ .overlays = null, .visible_devices = .{ .cuda = "1" } },
                .synthetic_host = &host,
                .diag = &d,
            }));
            try std.testing.expect(std.mem.indexOf(u8, d.message(), "CUDA_DEVICE_ORDER=PCI_BUS_ID") != null);
        }

        // CUDA_VISIBLE_DEVICES=1 + CUDA_DEVICE_ORDER=PCI_BUS_ID -> succeeds on RTX 5090.
        {
            var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_dir,
                .home_dir = home_dir,
                .engine_arg = "builtin",
                .builtin_backends = &.{"cuda"},
                .probe_options = .{ .overlays = null, .visible_devices = .{ .cuda = "1", .cuda_device_order = "PCI_BUS_ID" } },
                .synthetic_host = &host,
            });
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings("cuda", res.resolution.backend);
            try std.testing.expectEqualStrings("0000:02:00.0", res.resolution.device_id);
            try std.testing.expectEqualStrings("nvidia-rtx-5090", res.resolution.profile.name);
        }
    }
}

test "S4 B1b: every build-time embedded builtin recipe loads through quickdevice.loadRecipesWithBuffers and validates serve: cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // The test runs in the folder of this package or in the root of the repository.
    const package_root: []const u8 = for ([_][]const u8{ ".", "packages/quickserve" }, [_][]const u8{
        "recipes/metal/default.yaml", "packages/quickserve/recipes/metal/default.yaml",
    }) |dir, probe| {
        _ = std.Io.Dir.cwd().statFile(io, probe, .{}) catch continue;
        break dir;
    } else return error.FileNotFound;

    // Walk shipped `recipes/<backend>/*.{yaml,yml}` on disk and prove every shipped file is
    // present in the build-time embedded table (catches `addBuiltinRecipesModule`'s `catch continue`
    // silently yielding 0 == 0).
    var disk_paths: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (disk_paths.items) |p| gpa.free(p);
        disk_paths.deinit(gpa);
    }
    for (qd.backend_catalog.ALL_BACKEND_SHORTHANDS) |be| {
        const sub = try std.fmt.allocPrint(gpa, "{s}/recipes/{s}", .{ package_root, be });
        defer gpa.free(sub);
        var dir = std.Io.Dir.cwd().openDir(io, sub, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".yaml") and !std.mem.endsWith(u8, ent.name, ".yml")) continue;
            try disk_paths.append(gpa, try std.fmt.allocPrint(gpa, "recipes/{s}/{s}", .{ be, ent.name }));
        }
    }
    try std.testing.expect(disk_paths.items.len >= 6);

    const embedded = qs.recipes.builtinRecipeBuffers();
    try std.testing.expectEqual(disk_paths.items.len, embedded.len);
    for (disk_paths.items) |rel| {
        const full = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ package_root, rel });
        defer gpa.free(full);
        const on_disk = try std.Io.Dir.cwd().readFileAlloc(io, full, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(on_disk);
        var found = false;
        for (embedded) |buf| {
            if (std.mem.eql(u8, buf.path, rel)) {
                try std.testing.expectEqualStrings(on_disk, buf.bytes);
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }

    var rset = try qd.loadRecipesWithBuffers(gpa, io, embedded, &.{}, "serve", null);
    defer rset.deinit(gpa);
    try std.testing.expectEqual(embedded.len, rset.recipes.len);

    var found_apple10 = false;
    for (rset.recipes) |r| {
        if (std.mem.eql(u8, r.name, "metal/apple10")) found_apple10 = true;
        var ov = try qs.recipes.parseServeBlock(gpa, r.payload_raw, r.path, null);
        defer ov.deinit(gpa);
        if (ov.engine_options_json) |eo| {
            var fake_host: qe.Host = undefined;
            const open_cfg: qe.Open = .{
                .model_dir = qe.Str.of("mock://b1b"),
                .model_type = .{},
                .config_json = .{},
                .context = 0,
                .max_concurrent = 0,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = qe.Str.of(eo),
                .host = &fake_host,
            };
            const v = qe.runtime.EngineRuntime.validateOpenJsonFields(&open_cfg);
            if (!v.isOk()) return error.EngineOptionsRejected;
        }
    }
    try std.testing.expect(found_apple10);
}

test "S4 B1: builtin engine loads embedded Quicksilver recipes from an empty temp dir (no ./recipes), and project ./recipes still overrides" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Ensure the build-time embedded table symbol is wired cleanly.
    _ = qs.recipes.builtinRecipeBuffers();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "empty_cwd");
    const empty_cwd = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/empty_cwd", .{&tmp.sub_path});
    defer gpa.free(empty_cwd);

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
    };

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // 1. From a temp dir with NO `./recipes`, builtin picks the embedded `metal/apple10` recipe.
    {
        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, empty_cwd, null);
        defer rset.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32768), res.context);
        try std.testing.expectEqual(@as(usize, 2), res.chain.len);
        try std.testing.expectEqualStrings("metal/default", res.chain[0].name);
        try std.testing.expectEqualStrings("metal/apple10", res.chain[1].name);
    }

    // 2. Project `./recipes/metal/apple10-local.yaml` extending embedded `metal/apple10` overrides it.
    {
        try tmp.dir.createDirPath(io, "empty_cwd/recipes/metal");
        try tmp.dir.writeFile(io, .{ .sub_path = "empty_cwd/quickpack.yaml", .data = "name: test-proj\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "empty_cwd/recipes/metal/apple10-local.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\  extends: metal/apple10
            \\target:
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\  memory_gb: 512
            \\serve:
            \\  context: 49152
            \\
            ,
        });
        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, empty_cwd, null);
        defer rset.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 49152), res.context);
        try std.testing.expectEqual(@as(usize, 3), res.chain.len);
        try std.testing.expectEqualStrings("metal/apple10-local", res.chain[2].name);
    }
}

test "S4 B2: recipe show tracks engine_options provenance per top-level key across recipe chain and --engine-options flag" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const def_yaml =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  endpoint: metal
        \\serve:
        \\  engine_options:
        \\    a: 1
        \\
    ;
    const child_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\serve:
        \\  engine_options:
        \\    b: 2
        \\
    ;
    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = def_yaml },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = child_yaml },
    };

    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, null, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // 1. Without flag: `a` comes from `metal/default`, `b` comes from `metal/apple10`.
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatRecipeShow(gpa, &aw.writer, &apple10, &res, true);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();

        var saw_a = false;
        var saw_b = false;
        for (parsed.value.object.get("values").?.array.items) |entry| {
            const k = entry.object.get("key").?.string;
            const v = entry.object.get("value").?.string;
            const src = entry.object.get("source").?.string;
            if (std.mem.eql(u8, k, "engine_options.a")) {
                try std.testing.expectEqualStrings("1", v);
                try std.testing.expectEqualStrings("metal/default", src);
                saw_a = true;
            } else if (std.mem.eql(u8, k, "engine_options.b")) {
                try std.testing.expectEqualStrings("2", v);
                try std.testing.expectEqualStrings("metal/apple10", src);
                saw_b = true;
            }
        }
        try std.testing.expect(saw_a and saw_b);
    }

    // 2. With `--engine-options '{"b":3}'`: `a` STILL reports `metal/default`, while `b` reports `flag`.
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .engine_options_json = "{\"b\":3}" },
        }, null);
        defer res.deinit(gpa);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatRecipeShow(gpa, &aw.writer, &apple10, &res, true);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();

        var saw_a = false;
        var saw_b = false;
        for (parsed.value.object.get("values").?.array.items) |entry| {
            const k = entry.object.get("key").?.string;
            const v = entry.object.get("value").?.string;
            const src = entry.object.get("source").?.string;
            if (std.mem.eql(u8, k, "engine_options.a")) {
                try std.testing.expectEqualStrings("1", v);
                try std.testing.expectEqualStrings("metal/default", src);
                saw_a = true;
            } else if (std.mem.eql(u8, k, "engine_options.b")) {
                try std.testing.expectEqualStrings("3", v);
                try std.testing.expectEqualStrings("flag", src);
                saw_b = true;
            }
        }
        try std.testing.expect(saw_a and saw_b);
    }
}

test "S4 B3: --use-generation-config layers per-field default < generation_config < recipe < flag and reports exact sources" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // CLI dispatch accepts --use-generation-config with or without --model (omitted --model resolves via qpk #1455).
    const show_auto = try qs.cli.parseCommand(&.{ "recipe", "show", "--use-generation-config" });
    try std.testing.expect(show_auto == .recipe_show and show_auto.recipe_show.use_generation_config and !show_auto.recipe_show.model_set);
    const show_cmd = try qs.cli.parseCommand(&.{ "recipe", "show", "--model", "/tmp/m", "--use-generation-config", "--json" });
    try std.testing.expect(show_cmd == .recipe_show);
    try std.testing.expect(show_cmd.recipe_show.use_generation_config);
    try std.testing.expectEqualStrings("/tmp/m", show_cmd.recipe_show.model_dir);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "generation_config.json",
        .data = "{\"temperature\": 0.9, \"top_p\": 0.85, \"top_k\": 40}",
    });
    const model_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(model_dir);

    const gc_partial = try qs.openai.loadGenerationConfigPartial(gpa, model_dir, 0, null);

    const recipe_yaml =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  endpoint: metal
        \\serve:
        \\  defaults:
        \\    top_k: 20
        \\
    ;
    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = recipe_yaml },
    };
    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, null, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    var res = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
        .generation_config_defaults = gc_partial,
        .flags = .{ .defaults_json = "{\"temperature\":0.2}" },
    }, null);
    defer res.deinit(gpa);

    // Effective sampling defaults: temperature from flag (0.2), top_k from recipe (20), top_p from generation_config (0.85), min_p default (0.0).
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), res.sampling_defaults.temperature, 1e-5);
    try std.testing.expectEqual(@as(u32, 20), res.sampling_defaults.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), res.sampling_defaults.top_p, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), res.sampling_defaults.min_p, 1e-5);

    // `recipe show --json` reports exact per-field sources (`flag`, `metal/default`, `generation_config`, `default`).
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try qs.recipes.formatRecipeShow(gpa, &aw.writer, &apple10, &res, true);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();

    var saw_temp = false;
    var saw_topp = false;
    var saw_topk = false;
    var saw_minp = false;
    for (parsed.value.object.get("values").?.array.items) |entry| {
        const k = entry.object.get("key").?.string;
        const src = entry.object.get("source").?.string;
        if (std.mem.eql(u8, k, "defaults.temperature")) {
            try std.testing.expectEqualStrings("flag", src);
            saw_temp = true;
        } else if (std.mem.eql(u8, k, "defaults.top_p")) {
            try std.testing.expectEqualStrings("generation_config", src);
            saw_topp = true;
        } else if (std.mem.eql(u8, k, "defaults.top_k")) {
            try std.testing.expectEqualStrings("metal/default", src);
            saw_topk = true;
        } else if (std.mem.eql(u8, k, "defaults.min_p")) {
            try std.testing.expectEqualStrings("default", src);
            saw_minp = true;
        }
    }
    try std.testing.expect(saw_temp and saw_topp and saw_topk and saw_minp);
}

test "S4 R4-dir: relative *_dir path accepts existing directory and refuses missing directory or symlink" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "recipes/metal/cachedir");
    try tmp.dir.symLink(io, "cachedir", "recipes/metal/linkdir", .{ .is_directory = true });

    const recipe_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recipes/metal/apple10.yaml", .{&tmp.sub_path});
    defer gpa.free(recipe_path);

    // Existing directory (with and without trailing slash) passes.
    {
        var ov = try qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    cache_dir: ./cachedir\n", recipe_path, null);
        defer ov.deinit(gpa);
        try std.testing.expect(ov.engine_options_json != null);
        try std.testing.expect(std.mem.indexOf(u8, ov.engine_options_json.?, "cachedir") != null);
    }
    {
        var ov = try qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    cache_dir: ./cachedir/\n", recipe_path, null);
        defer ov.deinit(gpa);
        try std.testing.expect(ov.engine_options_json != null);
    }

    // Missing directory fails with RelativePathMissing.
    try std.testing.expectError(
        error.RelativePathMissing,
        qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    cache_dir: ./nope_dir\n", recipe_path, null),
    );

    // Symlink fails closed with RelativePathMissing.
    try std.testing.expectError(
        error.RelativePathMissing,
        qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    cache_dir: ./linkdir\n", recipe_path, null),
    );
}

test "S4 forced+variant: --recipe / QSRV_RECIPE combined with --variant fails closed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
        .{ .path = "recipes/metal/apple10@long-context.yaml", .bytes = METAL_APPLE10_LONG_YAML },
    };
    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, null, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    var diag: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(
        error.ConflictingRecipeAndVariant,
        qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .forced_recipe = "metal/apple10",
            .variant = "long-context",
        }, &diag),
    );
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "@long-context") != null);
}

test "S4 vocab-bound: validateResolvedAgainstVocab refuses resolved top_k above model vocab_size with exact source" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "generation_config.json",
        .data = "{\"top_k\": 500}",
    });
    const model_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(model_dir);

    const gc_partial = try qs.openai.loadGenerationConfigPartial(gpa, model_dir, 0, null);

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
    };
    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, null, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // 1. generation_config top_k=500 exceeds vocab_size=128 -> refused with source="generation_config".
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .generation_config_defaults = gc_partial,
        }, null);
        defer res.deinit(gpa);

        const vb = qs.recipes.validateResolvedAgainstVocab(&res, 128) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("defaults.top_k", vb.field);
        try std.testing.expectEqualStrings("generation_config", vb.source);
        try std.testing.expectEqual(@as(u32, 500), vb.value);
        try std.testing.expectEqual(@as(u32, 128), vb.vocab_size);
        // Within vocab_size=1000 or unknown vocab_size=0 -> accepted.
        try std.testing.expect(qs.recipes.validateResolvedAgainstVocab(&res, 1000) == null);
        try std.testing.expect(qs.recipes.validateResolvedAgainstVocab(&res, 0) == null);
    }

    // 2. CLI --defaults top_k=256 exceeds vocab_size=128 -> refused with source="flag".
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .defaults_json = "{\"top_k\": 256}" },
        }, null);
        defer res.deinit(gpa);

        const vb = qs.recipes.validateResolvedAgainstVocab(&res, 128) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("defaults.top_k", vb.field);
        try std.testing.expectEqualStrings("flag", vb.source);
        try std.testing.expectEqual(@as(u32, 256), vb.value);
        try std.testing.expectEqual(@as(u32, 128), vb.vocab_size);
    }

    // 3. Recipe top_k=300 exceeds vocab_size=128 -> refused with source="metal/default".
    {
        const recipe_topk =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  endpoint: metal
            \\serve:
            \\  defaults:
            \\    top_k: 300
            \\
        ;
        const r_embedded = [_]qd.RecipeBuffer{
            .{ .path = "recipes/metal/default.yaml", .bytes = recipe_topk },
        };
        var rset2 = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &r_embedded, null, null, null);
        defer rset2.deinit(gpa);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset2,
        }, null);
        defer res.deinit(gpa);

        const vb = qs.recipes.validateResolvedAgainstVocab(&res, 128) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("defaults.top_k", vb.field);
        try std.testing.expectEqualStrings("metal/default", vb.source);
        try std.testing.expectEqual(@as(u32, 300), vb.value);
        try std.testing.expectEqual(@as(u32, 128), vb.vocab_size);
    }
}

test "S4 probe-options: resolveProjectBackend forwards probe_options (env_file and home ~/.quickdevice/device.yaml)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "home/.quickdevice");
    try tmp.dir.writeFile(io, .{
        .sub_path = "home/.quickdevice/device.yaml",
        .data =
        \\device:
        \\  schema_version: 1
        \\  memory_bandwidth_gbs: 555
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "env-overlay.yaml",
        .data =
        \\device:
        \\  schema_version: 1
        \\  memory_bandwidth_gbs: 777
        \\
        ,
    });

    const proj_dir = try tmp.dir.realPathFileAlloc(io, "proj", gpa);
    defer gpa.free(proj_dir);
    const home_dir = try tmp.dir.realPathFileAlloc(io, "home", gpa);
    defer gpa.free(home_dir);
    const overlay_path = try tmp.dir.realPathFileAlloc(io, "env-overlay.yaml", gpa);
    defer gpa.free(overlay_path);

    // 1. QUICKDEVICE_FILE (`env_file`) is applied through resolveProjectBackend -> resolveDevice.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .explicit_endpoint = "cpu",
            .probe_options = .{
                .query_metal = false,
                .overlays = .{ .home = home_dir, .env_file = overlay_path },
            },
        });
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 777), res.resolution.profile.memory_bandwidth_gbs);
        try std.testing.expectEqual(.environment, res.resolution.profile.provenance.memory_bandwidth_gbs);
    }

    // 2. `~/.quickdevice/device.yaml` (`home`) is applied when `env_file` is unset.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .explicit_endpoint = "cpu",
            .probe_options = .{
                .query_metal = false,
                .overlays = .{ .home = home_dir, .env_file = null },
            },
        });
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 555), res.resolution.profile.memory_bandwidth_gbs);
        try std.testing.expectEqual(.user, res.resolution.profile.provenance.memory_bandwidth_gbs);
    }

    // 3. Retry after BackendChoiceNeeded + picker ALSO forwards `probe_options` (`env_file`).
    {
        const RetryHook = struct {
            const ChoiceElem = std.meta.Elem(@FieldType(qd.BackendChoicePrompt, "choices"));
            fn resolve(
                alloc: Allocator,
                io_opt: ?std.Io,
                ropts: qd.ResolveOptions,
                choice_out: ?*qd.BackendChoicePrompt,
            ) @typeInfo(@TypeOf(qd.resolveDevice)).@"fn".return_type.? {
                if (ropts.selected_choice == null) {
                    if (choice_out) |co| {
                        var backends = try alloc.alloc([]const u8, 2);
                        backends[0] = try alloc.dupe(u8, "cuda");
                        backends[1] = try alloc.dupe(u8, "hip");
                        var choices = try alloc.alloc(ChoiceElem, 1);
                        choices[0] = .{
                            .device_id = try alloc.dupe(u8, "0000:01:00.0"),
                            .chip = try alloc.dupe(u8, "test-gpu"),
                            .backends = backends,
                        };
                        co.choices = choices;
                    }
                    return error.BackendChoiceNeeded;
                }
                var live_opts = ropts;
                live_opts.selected_choice = null;
                live_opts.explicit_endpoint = "cpu";
                return qd.resolveDevice(alloc, io_opt, live_opts, choice_out);
            }
        };

        var in_r = std.Io.Reader.fixed("1\n");
        var out_w: std.Io.Writer.Allocating = .init(gpa);
        defer out_w.deinit();

        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .home_dir = home_dir,
            .probe_options = .{
                .query_metal = false,
                .overlays = .{ .home = home_dir, .env_file = overlay_path },
            },
            .picker = .{
                .reader = &in_r,
                .writer = &out_w.writer,
                .is_tty = true,
            },
            .resolve_device_fn = RetryHook.resolve,
        });
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 777), res.resolution.profile.memory_bandwidth_gbs);
        try std.testing.expectEqual(.environment, res.resolution.profile.provenance.memory_bandwidth_gbs);
    }
}

test "S4 double-free guard: malformed --engine-options and --defaults with matching @variant fail cleanly without double free" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
        .{ .path = "recipes/metal/apple10@long-context.yaml", .bytes = METAL_APPLE10_LONG_YAML },
    };
    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, null, null);
    defer rset.deinit(gpa);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    try std.testing.expectError(
        error.InvalidEngineOptions,
        qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .engine_options_json = "not-json" },
        }, null),
    );

    try std.testing.expectError(
        error.InvalidDefaults,
        qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .defaults_json = "not-json" },
        }, null),
    );
}

test "S4 R11-layout: quickdevice loader reads only recipes/<backend>/, skips loose schema-1 files & non-backend dirs, and reports skips in recipe show (text and --json)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/recipes/adapters");
    try tmp.dir.createDirPath(io, "proj/recipes/metl"); // typo folder -> visible in skipped list
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "name: test-proj\n" });

    // Legacy top-level schema-1 file (must NOT be read; reported as skipped).
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/recipes/m5-ultra-512.yaml",
        .data =
        \\name: m5-ultra-512
        \\legacy_root_key: true
        \\
        ,
    });
    // Non-backend subfolder `recipes/adapters/` (must NOT be read; reported as skipped).
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/recipes/adapters/mlx-serve-primitives.yaml",
        .data =
        \\adapter:
        \\  name: mlx-serve-primitives
        \\
        ,
    });

    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // 1. Repo-root layout (only loose schema-1 files + adapters/ + typo metl/): loads with 0 serving recipes and lists all 3 skips.
    {
        var rset = try qs.recipes.loadServeRecipeSet(gpa, io, null, proj_dir, null);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), rset.recipes.len);
        try std.testing.expectEqual(@as(usize, 3), rset.skipped.len);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), res.chain.len);
        try std.testing.expectEqual(@as(usize, 3), res.skipped.len);

        // Text `recipe show` lists every skipped entry with reason.
        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "m5-ultra-512.yaml (not in a backend folder)") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "adapters/ (not in a backend folder)") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "metl/ (not in a backend folder)") != null);

        // JSON `recipe show --json` includes `"skipped":[...]`.
        var js: std.Io.Writer.Allocating = .init(gpa);
        defer js.deinit();
        try qs.recipes.formatRecipeShow(gpa, &js.writer, &apple10, &res, true);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js.written(), .{});
        defer parsed.deinit();
        const sk_arr = parsed.value.object.get("skipped").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), sk_arr.len);
        for (sk_arr) |entry| {
            try std.testing.expectEqualStrings("not in a backend folder", entry.object.get("reason").?.string);
        }
    }

    // 2. Adding a valid R11 recipe under `recipes/metal/x.yaml`: loads `metal/x` and still reports the 3 skips.
    {
        try tmp.dir.createDirPath(io, "proj/recipes/metal");
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/recipes/metal/x.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  endpoint: metal
            \\serve:
            \\  context: 12345
            \\
            ,
        });

        var rset = try qs.recipes.loadServeRecipeSet(gpa, io, null, proj_dir, null);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), rset.recipes.len);
        try std.testing.expectEqualStrings("metal/x", rset.recipes[0].name);
        try std.testing.expectEqual(qd.RecipeSource.project, rset.recipes[0].source);
        try std.testing.expectEqual(@as(usize, 3), rset.skipped.len);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 12345), res.context);
    }
}

test "S4 project-overrides-package: project file overrides package/embedded recipe (same or different bytes), startup & show name source, intra-project dup stays DuplicateEntry" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/quickpack.yaml", .data = "name: test-repo\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/recipes/metal/apple10.yaml",
        .data = METAL_APPLE10_YAML,
    });

    const repo_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/repo", .{&tmp.sub_path});
    defer gpa.free(repo_dir);

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
    };

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    // 1. Same identity with IDENTICAL bytes: project overrides package cleanly, naming both sources.
    {
        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, repo_dir, null);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), rset.recipes.len);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), res.chain.len);
        try std.testing.expectEqual(qd.RecipeSource.package, res.chain[0].source);
        try std.testing.expectEqual(qd.RecipeSource.project, res.chain[1].source);

        var line: std.Io.Writer.Allocating = .init(gpa);
        defer line.deinit();
        try qs.recipes.formatStartupLine(gpa, &line.writer, &res);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "source=project") != null);

        var js: std.Io.Writer.Allocating = .init(gpa);
        defer js.deinit();
        try qs.recipes.formatRecipeShow(gpa, &js.writer, &apple10, &res, true);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js.written(), .{});
        defer parsed.deinit();
        const ch = parsed.value.object.get("chain").?.array.items;
        try std.testing.expectEqualStrings("package", ch[0].object.get("source").?.string);
        try std.testing.expectEqualStrings("project", ch[1].object.get("source").?.string);
    }

    // 2. Same identity with DIFFERENT bytes: project overrides package with new serve values.
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "repo/recipes/metal/apple10.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\  extends: default
            \\target:
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\serve:
            \\  context: 99999
            \\
            ,
        });
        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, repo_dir, null);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), rset.recipes.len);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 99999), res.context);
        try std.testing.expectEqual(qd.RecipeSource.project, res.chain[1].source);
    }

    // 2b. Project overrides only an ancestor recipe (`default.yaml`) while the leaf (`apple10.yaml`)
    //     remains from the package: startup line must still report `source=project` (#1875).
    {
        try tmp.dir.createDirPath(io, "repo_parent/recipes/metal");
        try tmp.dir.writeFile(io, .{ .sub_path = "repo_parent/quickpack.yaml", .data = "name: test-parent\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "repo_parent/recipes/metal/default.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  endpoint: metal
            \\serve:
            \\  context: 8192
            \\
            ,
        });
        const parent_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/repo_parent", .{&tmp.sub_path});
        defer gpa.free(parent_dir);

        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, parent_dir, null);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), rset.recipes.len);

        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), res.chain.len);
        try std.testing.expectEqual(qd.RecipeSource.project, res.chain[0].source);
        try std.testing.expectEqual(qd.RecipeSource.package, res.chain[1].source);

        var line: std.Io.Writer.Allocating = .init(gpa);
        defer line.deinit();
        try qs.recipes.formatStartupLine(gpa, &line.writer, &res);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "source=project") != null);
        try std.testing.expect(std.mem.indexOf(u8, line.written(), "source=package") == null);
    }

    // 3. Intra-project duplicate (`apple10.yaml` + `apple10.yml`) STILL fails closed with DuplicateEntry.
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "repo/recipes/metal/apple10.yml",
            .data = METAL_APPLE10_YAML,
        });
        try std.testing.expectError(
            error.DuplicateEntry,
            qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &embedded, null, repo_dir, null),
        );
    }
}

test "S5 (#825): every shipped recipe in recipes/<backend>/ loads in qsrv with path identity, matches probe-shaped hosts, and every engine_options key has an engine reader" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // The test runs in the folder of this package or in the root of the repository.
    const package_root: []const u8 = for ([_][]const u8{ ".", "packages/quickserve" }, [_][]const u8{
        "recipes/metal/default.yaml", "packages/quickserve/recipes/metal/default.yaml",
    }) |dir, probe| {
        _ = std.Io.Dir.cwd().statFile(io, probe, .{}) catch continue;
        break dir;
    } else return error.FileNotFound;

    var conflict: qd.devmatch.SealConflict = undefined;
    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, null, package_root, &conflict);
    defer rset.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 9), rset.recipes.len);
    // All legacy top-level schema-1 files and recipes/adapters/ are moved away -> 0 skipped entries.
    try std.testing.expectEqual(@as(usize, 0), rset.skipped.len);

    // 1. Apple M4 (apple9, probed Metal) -> [metal/default].
    {
        var m4 = try qd.testProfile(gpa, .{
            .name = "apple-m4",
            .chip = "Apple M4",
            .vendor = qd.Vendor.apple,
            .arch = qd.Arch.arm64,
            .os = qd.Os.macos,
            .gpu_family = "apple9",
            .vram_gb = @as(u32, 32),
            .gpu_cores = @as(u32, 10),
            .unified_memory = true,
            .endpoints = @as([]const []const u8, &.{"metal"}),
            .features = @as([]const []const u8, &.{"simdgroup_matrix"}),
        }, .metal);
        defer m4.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &m4,
            .backend = "metal",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 1), res.chain.len);
        try std.testing.expectEqualStrings("metal/default", res.chain[0].name);
        try std.testing.expectEqualStrings("", res.options_json);
    }

    // 2. Apple M5 Max (apple10, probed Metal 4 + NAX) -> [metal/default, metal/apple10].
    {
        var m5max = try qd.testProfile(gpa, .{
            .name = "apple-m5-max",
            .chip = "Apple M5 Max",
            .vendor = qd.Vendor.apple,
            .arch = qd.Arch.arm64,
            .os = qd.Os.macos,
            .gpu_family = "apple10",
            .vram_gb = @as(u32, 128),
            .gpu_cores = @as(u32, 40),
            .unified_memory = true,
            .endpoints = @as([]const []const u8, &.{"metal"}),
            .features = @as([]const []const u8, &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" }),
        }, .metal);
        defer m5max.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &m5max,
            .backend = "metal",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 2), res.chain.len);
        try std.testing.expectEqualStrings("metal/default", res.chain[0].name);
        try std.testing.expectEqualStrings("metal/apple10", res.chain[1].name);
        try std.testing.expectEqualStrings("", res.options_json);
    }

    // 3. Apple M5 Ultra 512 GB (probed Metal 4 + NAX + gpu_cores=80) -> [metal/default, metal/apple10, metal/apple10-m5-ultra-512].
    {
        var m5u = try qd.testProfile(gpa, .{
            .name = "apple-m5-ultra-512",
            .chip = "Apple M5 Ultra",
            .vendor = qd.Vendor.apple,
            .arch = qd.Arch.arm64,
            .os = qd.Os.macos,
            .gpu_family = "apple10",
            .vram_gb = @as(u32, 512),
            .gpu_cores = @as(u32, 80),
            .unified_memory = true,
            .endpoints = @as([]const []const u8, &.{"metal"}),
            .features = @as([]const []const u8, &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" }),
        }, .metal);
        defer m5u.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &m5u,
            .backend = "metal",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 3), res.chain.len);
        try std.testing.expectEqualStrings("metal/default", res.chain[0].name);
        try std.testing.expectEqualStrings("metal/apple10", res.chain[1].name);
        try std.testing.expectEqualStrings("metal/apple10-m5-ultra-512", res.chain[2].name);
        try std.testing.expectEqualStrings("", res.options_json);

        // Probe-shaped M5 Ultra 512 without observed gpu_cores (0) falls back to metal/apple10.
        m5u.gpu_cores = 0;
        var res_no_cores = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &m5u,
            .backend = "metal",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res_no_cores.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), res_no_cores.chain.len);
        try std.testing.expectEqualStrings("metal/apple10", res_no_cores.chain[1].name);
    }

    // 4. NVIDIA GeForce RTX 3090 (probed sm86) -> [cuda/sm86-rtx-3090] with no unsupported options,
    //    and cuda_rms_threads is refused fail-closed (naming the option) in both recipe serve.engine_options
    //    and CLI --engine-options / Open.options_json.
    {
        var rtx3090 = try qd.testProfile(gpa, .{
            .name = "nvidia-rtx-3090",
            .chip = "NVIDIA GeForce RTX 3090",
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .gpu_family = "sm86",
            .vram_gb = @as(u32, 24),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer rtx3090.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &rtx3090,
            .backend = "cuda",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 1), res.chain.len);
        try std.testing.expectEqualStrings("cuda/sm86-rtx-3090", res.chain[0].name);
        try std.testing.expectEqualStrings("", res.options_json);

        // 4b. NVIDIA RTX 5090 (sm_120, x86_64 discrete) -> [cuda/sm120-rtx-5090].
        {
            var rtx5090 = try qd.testProfile(gpa, .{
                .name = "nvidia-rtx-5090",
                .device_id = "nvidia-rtx-5090",
                .chip = "NVIDIA RTX 5090",
                .vendor = qd.Vendor.nvidia,
                .arch = qd.Arch.x86_64,
                .os = qd.Os.linux,
                .gpu_family = "sm_120",
                .vram_gb = @as(u32, 32),
                .unified_memory = false,
                .endpoints = @as([]const []const u8, &.{"cuda"}),
                .features = @as([]const []const u8, &.{ "fp4", "fp8", "bf16", "int8", "tma", "tensor_cores", "flash_attn" }),
            }, .host);
            defer rtx5090.deinit(gpa);

            var r5090_diag: qs.recipes.Diagnostic = .{};
            var r5090 = try qs.recipes.resolveServeConfig(gpa, .{
                .device = &rtx5090,
                .backend = "cuda",
                .backend_rule = "single_device",
                .set = &rset,
            }, &r5090_diag);
            defer r5090.deinit(gpa);
            try std.testing.expectEqual(qd.ChainRule.matched, r5090.chain_rule);
            try std.testing.expectEqual(@as(usize, 1), r5090.chain.len);
            try std.testing.expectEqualStrings("cuda/sm120-rtx-5090", r5090.chain[0].name);
        }

        // 4c. NVIDIA GB10 DGX Spark (sm_121, arm64 unified) -> [cuda/sm121-gb10].
        {
            var gb10 = try qd.testProfile(gpa, .{
                .name = "nvidia-gb10",
                .device_id = "nvidia-gb10",
                .chip = "NVIDIA GB10",
                .vendor = qd.Vendor.nvidia,
                .arch = qd.Arch.arm64,
                .os = qd.Os.linux,
                .gpu_family = "sm_121",
                .vram_gb = @as(u32, 128),
                .unified_memory = true,
                .endpoints = @as([]const []const u8, &.{"cuda"}),
                .features = @as([]const []const u8, &.{ "fp4", "fp8", "bf16", "int8", "tma", "tensor_cores", "flash_attn" }),
            }, .host);
            defer gb10.deinit(gpa);

            var gb10_diag: qs.recipes.Diagnostic = .{};
            var rgb10 = try qs.recipes.resolveServeConfig(gpa, .{
                .device = &gb10,
                .backend = "cuda",
                .backend_rule = "single_device",
                .set = &rset,
            }, &gb10_diag);
            defer rgb10.deinit(gpa);
            try std.testing.expectEqual(qd.ChainRule.matched, rgb10.chain_rule);
            try std.testing.expectEqual(@as(usize, 1), rgb10.chain.len);
            try std.testing.expectEqualStrings("cuda/sm121-gb10", rgb10.chain[0].name);
        }

        // 4d. NVIDIA RTX PRO 6000 Blackwell (sm_120, x86_64 discrete 96 GiB) -> [cuda/sm120-rtx-pro-6000].
        {
            var rtx6000 = try qd.testProfile(gpa, .{
                .name = "nvidia-rtx-pro-6000",
                .device_id = "nvidia-rtx-pro-6000",
                .chip = "NVIDIA RTX PRO 6000 Blackwell",
                .vendor = qd.Vendor.nvidia,
                .arch = qd.Arch.x86_64,
                .os = qd.Os.linux,
                .gpu_family = "sm_120",
                .vram_gb = @as(u32, 96),
                .unified_memory = false,
                .endpoints = @as([]const []const u8, &.{"cuda"}),
                .features = @as([]const []const u8, &.{ "fp4", "fp8", "bf16", "int8", "tma", "tensor_cores", "flash_attn" }),
            }, .host);
            defer rtx6000.deinit(gpa);

            var r6000_diag: qs.recipes.Diagnostic = .{};
            var r6000 = try qs.recipes.resolveServeConfig(gpa, .{
                .device = &rtx6000,
                .backend = "cuda",
                .backend_rule = "single_device",
                .set = &rset,
            }, &r6000_diag);
            defer r6000.deinit(gpa);
            try std.testing.expectEqual(qd.ChainRule.matched, r6000.chain_rule);
            try std.testing.expectEqual(@as(usize, 1), r6000.chain.len);
            try std.testing.expectEqualStrings("cuda/sm120-rtx-pro-6000", r6000.chain[0].name);
        }

        // Recipe parser refuses serve.engine_options.cuda_rms_threads naming the option.
        var rdiag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidEngineOptions,
            qs.recipes.parseServeBlock(
                gpa,
                "serve:\n  engine_options:\n    cuda_rms_threads: \"128:32,512:64,2048:128,max:256\"\n",
                "recipes/cuda/sm86-rtx-3090.yaml",
                &rdiag,
            ),
        );
        try std.testing.expect(std.mem.indexOf(u8, rdiag.message(), "cuda_rms_threads") != null);

        // CLI --engine-options refuses cuda_rms_threads naming the option.
        var cdiag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidEngineOptions,
            qs.recipes.resolveServeConfig(gpa, .{
                .device = &rtx3090,
                .backend = "cuda",
                .backend_rule = "single_device",
                .set = &rset,
                .flags = .{ .engine_options_json = "{\"cuda_rms_threads\":\"128:32,512:64,2048:128,max:256\"}" },
            }, &cdiag),
        );
        try std.testing.expect(std.mem.indexOf(u8, cdiag.message(), "cuda_rms_threads") != null);

        // Engine option validator also refuses cuda_rms_threads with .unsupported naming the option.
        var fake_host: qe.Host = undefined;
        const open_cfg: qe.Open = .{
            .model_dir = qe.Str.of("mock://cuda-3090"),
            .model_type = .{},
            .config_json = .{},
            .context = 0,
            .max_concurrent = 0,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = qe.Str.of("{\"cuda_rms_threads\":\"128:32,512:64,2048:128,max:256\"}"),
            .host = &fake_host,
        };
        const ov = qe.runtime.EngineRuntime.validateOpenJsonFields(&open_cfg);
        try std.testing.expectEqual(qe.Verdict.Code.unsupported, ov.code);
        try std.testing.expect(std.mem.indexOf(u8, ov.whySlice(), "cuda_rms_threads") != null);
    }

    // 5. Negative CUDA controls: RTX 3090 Ti, RTX 3080, and sm89 -> no match (empty options_json).
    for ([_]struct { chip: []const u8, fam: []const u8 }{
        .{ .chip = "NVIDIA GeForce RTX 3090 Ti", .fam = "sm86" },
        .{ .chip = "NVIDIA GeForce RTX 3080", .fam = "sm86" },
        .{ .chip = "NVIDIA GeForce RTX 3090", .fam = "sm89" },
    }) |neg| {
        var prof = try qd.testProfile(gpa, .{
            .name = "nvidia-neg",
            .chip = neg.chip,
            .vendor = qd.Vendor.nvidia,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .gpu_family = neg.fam,
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer prof.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &prof,
            .backend = "cuda",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.none, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 0), res.chain.len);
        try std.testing.expectEqualStrings("", res.options_json);
    }

    // 6. AMD RDNA4 gfx1200 and gfx1201 (probed wmma_bf16) -> [rdna4/gfx1200] / [rdna4/gfx1201].
    for ([_]struct { fam: []const u8, want: []const u8 }{
        .{ .fam = "gfx1200", .want = "rdna4/gfx1200" },
        .{ .fam = "gfx1201", .want = "rdna4/gfx1201" },
    }) |amd_case| {
        var prof = try qd.testProfile(gpa, .{
            .name = amd_case.want,
            .vendor = qd.Vendor.amd,
            .arch = qd.Arch.x86_64,
            .os = qd.Os.linux,
            .gpu_family = amd_case.fam,
            .vram_gb = @as(u32, 16),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
            .features = @as([]const []const u8, &.{"wmma_bf16"}),
        }, .host);
        defer prof.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &prof,
            .backend = "rdna4",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(qd.ChainRule.matched, res.chain_rule);
        try std.testing.expectEqual(@as(usize, 1), res.chain.len);
        try std.testing.expectEqualStrings(amd_case.want, res.chain[0].name);
        try std.testing.expectEqualStrings("", res.options_json);
    }
}

test "#987: serve.engine_options resolves only explicit ./ or ../ prefixes (no key-suffix guessing) and recipe show prints canonical absolute path" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/recipes/metal/cachedir");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/recipes/metal/draft.bin", .data = "draft" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/recipes/shared.bin", .data = "shared" });
    try tmp.dir.symLink(io, "draft.bin", "proj/recipes/metal/link.bin", .{});

    const recipe_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj/recipes/metal/apple10.yaml", .{&tmp.sub_path});
    defer gpa.free(recipe_path);

    // 1. Key-suffix guessing removed: bare strings under *_path/*_file/*_dir/path/file pass through verbatim.
    {
        const yaml =
            \\serve:
            \\  engine_options:
            \\    cache_dir: memory
            \\    log_file: stderr
            \\    draft_path: draft.bin
            \\    path: none
            \\    file: auto
            \\    nested:
            \\      weights_path: nonexistent_bare.bin
            \\
        ;
        var ov = try qs.recipes.parseServeBlock(gpa, yaml, recipe_path, null);
        defer ov.deinit(gpa);
        try std.testing.expect(ov.engine_options_json != null);

        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ov.engine_options_json.?, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("memory", obj.get("cache_dir").?.string);
        try std.testing.expectEqualStrings("stderr", obj.get("log_file").?.string);
        try std.testing.expectEqualStrings("draft.bin", obj.get("draft_path").?.string);
        try std.testing.expectEqualStrings("none", obj.get("path").?.string);
        try std.testing.expectEqualStrings("auto", obj.get("file").?.string);
        try std.testing.expectEqualStrings("nonexistent_bare.bin", obj.get("nested").?.object.get("weights_path").?.string);
    }

    // 2. Negative prefix cases: ".", "..", "..foo", and ".hidden" stay plain strings (even on *_path keys).
    {
        const yaml =
            \\serve:
            \\  engine_options:
            \\    dot: "."
            \\    dotdot: ".."
            \\    dotdot_foo: "..foo"
            \\    hidden: ".hidden"
            \\    dot_path: "."
            \\    dotdot_dir: ".."
            \\    dotdot_file: "..foo"
            \\    hidden_path: ".hidden"
            \\
        ;
        var ov = try qs.recipes.parseServeBlock(gpa, yaml, recipe_path, null);
        defer ov.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ov.engine_options_json.?, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings(".", obj.get("dot").?.string);
        try std.testing.expectEqualStrings("..", obj.get("dotdot").?.string);
        try std.testing.expectEqualStrings("..foo", obj.get("dotdot_foo").?.string);
        try std.testing.expectEqualStrings(".hidden", obj.get("hidden").?.string);
        try std.testing.expectEqualStrings(".", obj.get("dot_path").?.string);
        try std.testing.expectEqualStrings("..", obj.get("dotdot_dir").?.string);
        try std.testing.expectEqualStrings("..foo", obj.get("dotdot_file").?.string);
        try std.testing.expectEqualStrings(".hidden", obj.get("hidden_path").?.string);
    }

    // 3. Explicit ./ and ../ prefixes resolve to canonical absolute paths under ANY key (and in lists);
    //    missing targets and symlinks still fail closed with RelativePathMissing.
    {
        const yaml =
            \\serve:
            \\  engine_options:
            \\    draft: ./draft.bin
            \\    parent_asset: ../shared.bin
            \\    cache: ./cachedir/
            \\    items:
            \\      - ./draft.bin
            \\      - draft.bin
            \\      - .hidden
            \\
        ;
        var ov = try qs.recipes.parseServeBlock(gpa, yaml, recipe_path, null);
        defer ov.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ov.engine_options_json.?, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const draft_val = obj.get("draft").?.string;
        try std.testing.expect(std.fs.path.isAbsolute(draft_val));
        try std.testing.expect(std.mem.endsWith(u8, draft_val, "/proj/recipes/metal/draft.bin"));
        try std.testing.expect(std.mem.indexOf(u8, draft_val, "/./") == null);

        const parent_val = obj.get("parent_asset").?.string;
        try std.testing.expect(std.fs.path.isAbsolute(parent_val));
        try std.testing.expect(std.mem.endsWith(u8, parent_val, "/proj/recipes/shared.bin"));
        try std.testing.expect(std.mem.indexOf(u8, parent_val, "/../") == null);

        const cache_val = obj.get("cache").?.string;
        try std.testing.expect(std.fs.path.isAbsolute(cache_val));
        try std.testing.expect(std.mem.endsWith(u8, cache_val, "/proj/recipes/metal/cachedir"));

        const items = obj.get("items").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), items.len);
        try std.testing.expectEqualStrings(draft_val, items[0].string);
        try std.testing.expectEqualStrings("draft.bin", items[1].string);
        try std.testing.expectEqualStrings(".hidden", items[2].string);
    }
    try std.testing.expectError(
        error.RelativePathMissing,
        qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    draft: ./missing.bin\n", recipe_path, null),
    );
    try std.testing.expectError(
        error.RelativePathMissing,
        qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    draft: ../missing.bin\n", recipe_path, null),
    );
    try std.testing.expectError(
        error.RelativePathMissing,
        qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    draft: ./link.bin\n", recipe_path, null),
    );

    // 4. `qsrv recipe show` prints the resolved absolute path for `./draft.bin` with the recipe as its source
    //    (and passes bare `draft.bin` verbatim).
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/recipes/metal/default.yaml",
            .data = METAL_DEFAULT_YAML,
        });
        const apple10_with_opts =
            \\recipe:
            \\  schema: 2
            \\  extends: default
            \\target:
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\serve:
            \\  engine_options:
            \\    draft: ./draft.bin
            \\    draft_bare: draft.bin
            \\
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "name: test-proj\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/recipes/metal/apple10.yaml",
            .data = apple10_with_opts,
        });

        const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
        defer gpa.free(proj_dir);
        var rset = try qs.recipes.loadServeRecipeSet(gpa, io, null, proj_dir, null);
        defer rset.deinit(gpa);

        var apple10 = try makeApple10Profile(gpa, false);
        defer apple10.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        var resolved = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .backend_rule = "single_device",
            .set = &rset,
        }, &diag);
        defer resolved.deinit(gpa);

        var opts_parsed = try std.json.parseFromSlice(std.json.Value, gpa, resolved.options_json, .{});
        defer opts_parsed.deinit();
        const abs_draft = opts_parsed.value.object.get("draft").?.string;
        try std.testing.expect(std.fs.path.isAbsolute(abs_draft));
        try std.testing.expect(std.mem.endsWith(u8, abs_draft, "/proj/recipes/metal/draft.bin"));
        try std.testing.expectEqualStrings("draft.bin", opts_parsed.value.object.get("draft_bare").?.string);

        // Text `recipe show` output names the resolved absolute path with `metal/apple10` as source.
        var text_aw: std.Io.Writer.Allocating = .init(gpa);
        defer text_aw.deinit();
        try qs.recipes.formatRecipeShow(gpa, &text_aw.writer, &apple10, &resolved, false);
        const text_out = text_aw.written();

        const want_draft_line = try std.fmt.allocPrint(gpa, "  engine_options.draft: (unset) -> \"{s}\" from metal/apple10\n", .{abs_draft});
        defer gpa.free(want_draft_line);
        try std.testing.expect(std.mem.indexOf(u8, text_out, want_draft_line) != null);
        try std.testing.expect(std.mem.indexOf(u8, text_out, "  engine_options.draft_bare: (unset) -> \"draft.bin\" from metal/apple10\n") != null);

        // JSON `recipe show --json` output carries the same resolved absolute path and recipe source.
        var json_aw: std.Io.Writer.Allocating = .init(gpa);
        defer json_aw.deinit();
        try qs.recipes.formatRecipeShow(gpa, &json_aw.writer, &apple10, &resolved, true);
        var show_json = try std.json.parseFromSlice(std.json.Value, gpa, json_aw.written(), .{});
        defer show_json.deinit();

        var saw_draft = false;
        var saw_bare = false;
        for (show_json.value.object.get("values").?.array.items) |entry| {
            const k = entry.object.get("key").?.string;
            if (std.mem.eql(u8, k, "engine_options.draft")) {
                const eff = entry.object.get("value").?.string;
                var eff_parsed = try std.json.parseFromSlice(std.json.Value, gpa, eff, .{});
                defer eff_parsed.deinit();
                try std.testing.expectEqualStrings(abs_draft, eff_parsed.value.string);
                try std.testing.expectEqualStrings("metal/apple10", entry.object.get("source").?.string);
                saw_draft = true;
            } else if (std.mem.eql(u8, k, "engine_options.draft_bare")) {
                try std.testing.expectEqualStrings("\"draft.bin\"", entry.object.get("value").?.string);
                try std.testing.expectEqualStrings("metal/apple10", entry.object.get("source").?.string);
                saw_bare = true;
            }
        }
        try std.testing.expect(saw_draft and saw_bare);
    }
}

test "#1028: qsrv memory budget precedence, narrow-only device alloc_ceiling clamp, and startup log" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const gib: u64 = 1024 * 1024 * 1024;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/apple10.yaml", .data = METAL_APPLE10_YAML });
    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);

    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null);
    defer rset.deinit(gpa);

    // 512 GiB Apple10 profile with ws=500 GiB -> device alloc_ceiling = 480 GiB = 491520 MiB.
    var mac512 = try makeApple10Profile(gpa, false);
    defer mac512.deinit(gpa);
    try mac512.setField(gpa, .unified_memory, true, .host);
    try mac512.setField(gpa, .total_memory_bytes, 512 * gib, .host);
    try mac512.setField(gpa, .recommended_working_set_bytes, 500 * gib, .host);

    // 1. Default without recipe memory_budget_mb -> device alloc_ceiling (491520 MiB).
    var empty_set = try qs.recipes.loadServeRecipeSet(gpa, io, null, null, null);
    defer empty_set.deinit(gpa);
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &mac512,
            .backend = "metal",
            .set = &empty_set,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 480 * 1024), res.memory_budget_mb);
        try std.testing.expectEqualStrings("device-alloc-ceiling", res.memory_budget_source);
        try std.testing.expectEqual(@as(?u64, null), res.memory_budget_clamped_from_mb);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatStartupLine(gpa, &aw.writer, &res);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: memory_budget=491520 MiB (source=device-alloc-ceiling)") != null);
    }

    // 2. Recipe serve.memory_budget_mb (65536) overrides default; env (32768) overrides recipe; flag (16384) overrides env.
    {
        var res_env = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &mac512,
            .backend = "metal",
            .set = &rset,
            .env_memory_budget_mb = 32768,
        }, null);
        defer res_env.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 32768), res_env.memory_budget_mb);
        try std.testing.expectEqualStrings("env", res_env.memory_budget_source);
    }
    {
        var res_flag = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &mac512,
            .backend = "metal",
            .set = &rset,
            .env_memory_budget_mb = 32768,
            .flags = .{ .memory_budget_mb = 16384 },
        }, null);
        defer res_flag.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 16384), res_flag.memory_budget_mb);
        try std.testing.expectEqualStrings("flag", res_flag.memory_budget_source);
    }

    // 3. Narrow-only clamp: requesting 500000 MiB (> 491520 MiB ceiling) clamps to 491520 MiB and logs clamp.
    {
        var res_clamp = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &mac512,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .memory_budget_mb = 500000 },
        }, null);
        defer res_clamp.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 480 * 1024), res_clamp.memory_budget_mb);
        try std.testing.expectEqual(@as(?u64, 500000), res_clamp.memory_budget_clamped_from_mb);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.recipes.formatStartupLine(gpa, &aw.writer, &res_clamp);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "clamped from 500000 MiB to device alloc_ceiling") != null);
    }

    // 4. The hint for a model that does not fit names what set the limit, and an option only if raising it helps. The hint
    // of the weight offer names only --memory-budget-mb and --model: nothing else changes the offer.
    const machine = "This is the most that this machine can give a model. Use a smaller model, a smaller --context, or a lower --max-concurrent.";
    const machine_offer = "This is the most that this machine can give a model, and --memory-budget-mb cannot raise it. You can pass --model <dir> to use another pack.";
    for ([_]struct { set: *const qd.RecipeSet, env_mb: ?u64 = null, flag_mb: ?u64 = null, hint: []const u8, offer: []const u8 }{
        .{ .set = &empty_set, .hint = machine, .offer = machine_offer },
        .{ .set = &rset, .flag_mb = 500000, .hint = machine, .offer = machine_offer },
        .{
            .set = &rset,
            .env_mb = 32768,
            .flag_mb = 16384,
            .hint = "--memory-budget-mb set this limit. Raise it, or use a smaller model, a smaller --context, or a lower --max-concurrent.",
            .offer = "--memory-budget-mb set this limit. Raise it, or pass --model <dir> to use another pack.",
        },
        .{
            .set = &rset,
            .env_mb = 32768,
            .hint = "QSRV_MEMORY_BUDGET_MB set this limit. Raise it, or use a smaller model, a smaller --context, or a lower --max-concurrent.",
            .offer = "QSRV_MEMORY_BUDGET_MB set this limit. Raise it with --memory-budget-mb, or pass --model <dir> to use another pack.",
        },
        .{
            .set = &rset,
            .hint = "The recipe set this limit. Use a smaller model, a smaller --context, or a lower --max-concurrent.",
            .offer = "The recipe set this limit. Raise it with --memory-budget-mb, or pass --model <dir> to use another pack.",
        },
    }) |case| {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &mac512,
            .backend = "metal",
            .set = case.set,
            .env_memory_budget_mb = case.env_mb,
            .flags = .{ .memory_budget_mb = case.flag_mb },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings(case.hint, res.memoryBudgetHint());
        try std.testing.expectEqualStrings(case.offer, res.weightOfferHint());
    }
}

test "qpk weight lookup (#1455): 0, 1, and >1 weight packages on and off a terminal, explicit name/path, and no persistence" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);

    // 0 packages (missing .quickpack/) — off TTY and on TTY both fail closed naming the exact qpk command.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk add hf://") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install") != null);
    }
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install") != null);
    }

    // 0 packages (.quickpack/ exists, empty weights/) — fails closed with qpk command.
    try tmp.dir.createDirPath(io, "proj/.quickpack/weights");
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), ".quickpack/weights/") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk add hf://") != null);
    }

    // 1 package — auto-selected both off TTY and on TTY without prompting.
    try tmp.dir.createDirPath(io, "proj/.quickpack/weights/qwen4_hint8");
    {
        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expect(res.from_qpk);
        try std.testing.expectEqualStrings("qwen4_hint8", res.package_name.?);
        const exp = try std.fmt.allocPrint(gpa, "{s}/.quickpack/weights/qwen4_hint8", .{proj_dir});
        defer gpa.free(exp);
        try std.testing.expectEqualStrings(exp, res.model_dir);
    }
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4_hint8", res.package_name.?);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
    }

    // >1 packages — non-TTY fails closed listing all found packages; TTY prompts and saves nothing.
    try tmp.dir.createDirPath(io, "proj/.quickpack/weights/alpha_w");
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelChoiceNeeded, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "alpha_w") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qwen4_hint8") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--model") != null);
    }
    // End of input at the installed weight picker cancels.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EndOfStream, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Installed weight packages:") != null);
        try std.testing.expectEqualStrings("selection cancelled", diag.message());
    }
    {
        var r1 = std.Io.Reader.fixed("2\n");
        var aw1: std.Io.Writer.Allocating = .init(gpa);
        defer aw1.deinit();
        var res1 = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = .{ .reader = &r1, .writer = &aw1.writer, .is_tty = true },
        }, null);
        defer res1.deinit(gpa);
        try std.testing.expect(res1.from_qpk);
        try std.testing.expectEqualStrings("qwen4_hint8", res1.package_name.?);
        try std.testing.expect(std.mem.indexOf(u8, aw1.written(), "Installed weight packages:") != null);

        // Picker saves nothing: a second call still prompts (non-TTY fails closed again, TTY prompts again).
        try std.testing.expectError(error.ModelChoiceNeeded, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, null));
        var r2 = std.Io.Reader.fixed("1\n");
        var aw2: std.Io.Writer.Allocating = .init(gpa);
        defer aw2.deinit();
        var res2 = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = .{ .reader = &r2, .writer = &aw2.writer, .is_tty = true },
        }, null);
        defer res2.deinit(gpa);
        try std.testing.expectEqualStrings("alpha_w", res2.package_name.?);
    }

    // `alpha_w` belongs to the pack `qwen4_hint8`, for example as its table: no choice is left.
    {
        const entry =
            \\        kind: weights
            \\        source: path
            \\        resolved: path:x
            \\        base_identity_sha256: "qpk-base-inputs-v1:1111111111111111111111111111111111111111111111111111111111111111"
            \\        prepared_sha256: "sha256-tree-v2:2222222222222222222222222222222222222222222222222222222222222222"
            \\        edges:
            \\          - want: head
            \\            from:
        ;
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/quickpack.lock",
            .data = "version: 5\nsections:\n  cpu/macos/arm64:\n    backend: cpu\n    os: macos\n    arch: arm64\n    build_mode: no-build\n    resolution: null\n    packages:\n" ++
                "      alpha_w:\n        install_path: .quickpack/weights/alpha_w\n" ++ entry ++ " qwen4_hint8\n" ++
                "      qwen4_hint8:\n        install_path: .quickpack/weights/qwen4_hint8\n" ++ entry ++ " \"root:app\"\n",
        });
        var diag: qs.recipes.Diagnostic = .{};
        var res = qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = null,
            .picker = null,
        }, &diag) catch |err| {
            std.debug.print("{s}\n", .{diag.message()});
            return err;
        };
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4_hint8", res.package_name.?);
    }

    // Explicit bare package name resolves from .quickpack/weights/; unknown bare name fails closed naming found packs.
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = "alpha_w",
            .picker = null,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expect(res.from_qpk);
        try std.testing.expectEqualStrings("alpha_w", res.package_name.?);
    }
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.NotInstalled, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = "missing_w",
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "alpha_w") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qwen4_hint8") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install") != null);
    }

    // Explicit filesystem path bypasses qpk lookup unchanged.
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = "./local_weights",
            .picker = null,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expect(!res.from_qpk);
        try std.testing.expect(res.package_name == null);
        try std.testing.expectEqualStrings("./local_weights", res.model_dir);
    }
}

test "qpk model engine lookup (#1455): 0, 1, >1 models on and off a terminal, root kind:model, explicit builtin override, and no persistence" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);

    var gpu_metal = try qd.testProfile(gpa, .{
        .name = "apple-m5",
        .vendor = qd.Vendor.apple,
        .arch = qd.Arch.arm64,
        .os = qd.Os.macos,
        .gpu_family = "apple10",
        .endpoints = @as([]const []const u8, &.{"metal"}),
    }, .host);
    defer gpu_metal.deinit(gpa);
    var gpus = [_]qd.ProbedGpu{
        .{ .id = "apple-gpu-0", .profile = gpu_metal, .endpoints = &.{"metal"} },
    };
    const host: qd.HostProbe = .{
        .host_profile = gpu_metal,
        .gpus = &gpus,
    };

    // 0 installed models (no .quickpack/) -> falls back to builtin on and off TTY.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.is_builtin_engine);
        try std.testing.expect(res.engine_library_path == null);
    }
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.is_builtin_engine);
    }

    // 1 matching model in .quickpack/models/ (plus a non-matching cuda-only model) -> auto-selects matching model.
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/qwen4/zig-out/lib");
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/cuda_only");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/qwen4/quickpack.yaml",
        .data = "package:\n  name: qwen4\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libqwen4.dylib\n    symbol: qs_engine_v1\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/qwen4/zig-out/lib/libqwen4.dylib",
        .data = "macho",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/cuda_only/quickpack.yaml",
        .data = "package:\n  name: cuda_only\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: libcuda.so\n",
    });
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);
        try std.testing.expect(std.mem.endsWith(u8, res.engine_library_path.?, "/.quickpack/models/qwen4/zig-out/lib/libqwen4.dylib"));
    }

    // Explicit `--engine builtin` overrides installed .quickpack/models/.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = true,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.is_builtin_engine);
        try std.testing.expect(res.engine_library_path == null);
    }

    // >1 matching models in .quickpack/models/ -> non-TTY fails closed listing all names; TTY prompts and saves nothing.
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/alpha_model/zig-out/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/alpha_model/quickpack.yaml",
        .data = "package:\n  name: alpha_model\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libalpha.dylib\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/alpha_model/zig-out/lib/libalpha.dylib",
        .data = "macho",
    });
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EngineChoiceNeeded, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "alpha_model") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qwen4") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--engine") != null);
    }
    // End of input at the engine picker cancels. A terminal that cannot be read is not a cancel, and is named.
    for ([_]struct { reader: std.Io.Reader, err: anyerror, message: []const u8 }{
        .{ .reader = .fixed(""), .err = error.EndOfStream, .message = "selection cancelled" },
        .{ .reader = .failing, .err = error.ReadFailed, .message = "could not read a selection from the terminal (ReadFailed)" },
    }) |case| {
        var r = case.reader;
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(case.err, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Installed model engines:") != null);
        try std.testing.expectEqualStrings(case.message, diag.message());
    }
    // A terminal that cannot show the choices is not a terminal that cannot be read.
    {
        var r: std.Io.Reader = .fixed("1\n");
        var w: std.Io.Writer = .fixed(&.{});
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.WriteFailed, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .picker = .{ .reader = &r, .writer = &w, .is_tty = true },
            .diag = &diag,
        }));
        try std.testing.expectEqualStrings("could not show the choices on the terminal (WriteFailed)", diag.message());
    }
    {
        var r1 = std.Io.Reader.fixed("2\n");
        var aw1: std.Io.Writer.Allocating = .init(gpa);
        defer aw1.deinit();
        var res1 = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .picker = .{ .reader = &r1, .writer = &aw1.writer, .is_tty = true },
        });
        defer res1.deinit(gpa);
        try std.testing.expect(!res1.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res1.selected_engine_name.?);
        try std.testing.expect(std.mem.indexOf(u8, aw1.written(), "Installed model engines:") != null);

        // Picker saves nothing: non-TTY still fails closed and a second TTY call prompts again.
        try std.testing.expectError(error.EngineChoiceNeeded, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
        }));
        var r2 = std.Io.Reader.fixed("1\n");
        var aw2: std.Io.Writer.Allocating = .init(gpa);
        defer aw2.deinit();
        var res2 = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .picker = .{ .reader = &r2, .writer = &aw2.writer, .is_tty = true },
        });
        defer res2.deinit(gpa);
        try std.testing.expectEqualStrings("alpha_model", res2.selected_engine_name.?);
    }

    // Root `kind: model` quickpack.yaml (running bare `qsrv` inside a model package checkout).
    try tmp.dir.createDirPath(io, "root_pkg/zig-out/lib");
    const root_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/root_pkg", .{&tmp.sub_path});
    defer gpa.free(root_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_pkg/quickpack.yaml",
        .data = "package:\n  name: qwen4\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libqwen4.dylib\n",
    });
    // Missing built library fails closed with `qpk build` hint.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.NotInstalled, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = root_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk build") != null);
    }
    // Once built, bare `qsrv` auto-picks root dylib and loads root recipes without duplicate conflict.
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_pkg/zig-out/lib/libqwen4.dylib",
        .data = "macho",
    });
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = root_dir,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"metal"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings(root_dir, res.engine_package_dir.?);
        try std.testing.expect(std.mem.endsWith(u8, res.engine_library_path.?, "/zig-out/lib/libqwen4.dylib"));
    }
}

test "serve.weight (#1456): schema parsing, inheritance across recipe chains, invalid name refusal, and trace" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Invalid serve.weight names fail closed.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidServeValue, qs.recipes.parseServeBlock(
            gpa,
            "serve:\n  weight: ../escape\n",
            "recipes/metal/bad.yaml",
            &diag,
        ));
    }
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidServeValue, qs.recipes.parseServeBlock(
            gpa,
            "serve:\n  weight: 123\n",
            "recipes/metal/bad.yaml",
            &diag,
        ));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg/recipes/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context: 16384
        \\  weight: qwen4-oq4e
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg/recipes/metal/apple10@hint8.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  weight: qwen4-hint8
        \\  engine_options:
        \\    route: hint8
        \\
        ,
    });
    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);

    var rset = try qs.recipes.loadServeRecipeSet(gpa, io, pkg_dir, null, null);
    defer rset.deinit(gpa);

    var dev = try qd.testProfile(gpa, .{
        .name = "apple-m5-max",
        .vendor = qd.Vendor.apple,
        .arch = qd.Arch.arm64,
        .os = qd.Os.macos,
        .gpu_family = "apple10",
        .endpoints = @as([]const []const u8, &.{"metal"}),
    }, .host);
    defer dev.deinit(gpa);

    // Base recipe sets weight=qwen4-oq4e.
    {
        var resolved = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &dev,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer resolved.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4-oq4e", resolved.weight.?);
    }

    // Variant child overrides weight -> qwen4-hint8 and records trace provenance.
    {
        var resolved = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &dev,
            .backend = "metal",
            .set = &rset,
            .variant = "hint8",
        }, null);
        defer resolved.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4-hint8", resolved.weight.?);
        var saw_weight_trace = false;
        for (resolved.traces) |t| {
            if (std.mem.eql(u8, t.key, "weight")) {
                try std.testing.expectEqualStrings("qwen4-hint8", t.effective_value);
                try std.testing.expectEqualStrings("metal/apple10@hint8", t.source);
                saw_weight_trace = true;
            }
        }
        try std.testing.expect(saw_weight_trace);
    }
}

const FAKE_QPK_EXE = "/opt/qpk/bin/qpk";

fn fakeQpkVersion(allocator: Allocator, answer: []const u8) anyerror!qs.recipes.QpkVersionOutput {
    const exe = try allocator.dupe(u8, FAKE_QPK_EXE);
    errdefer allocator.free(exe);
    return .{ .exe = exe, .answer = try allocator.dupe(u8, answer) };
}

/// A qpk that installs model packs.
fn currentQpk(allocator: Allocator, _: std.Io) anyerror!qs.recipes.QpkVersionOutput {
    return fakeQpkVersion(allocator, "qpk " ++ qs.recipes.QPK_MIN_VERSION ++ "\n");
}

test "optional weight prompt (#1456): recipe serve.weight disambiguates, prompts with size on TTY, refuses non-TTY, and picks from optional catalog" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const FakeInstaller = struct {
        var call_count: usize = 0;
        var last_weight_buf: [64]u8 = undefined;
        var last_weight_len: usize = 0;
        var last_endpoint_buf: [32]u8 = undefined;
        var last_endpoint_len: usize = 0;
        var last_scope: qpl.Scope = .project;

        fn reset() void {
            call_count = 0;
            last_weight_len = 0;
            last_endpoint_len = 0;
            last_scope = .project;
        }

        fn install(alloc: std.mem.Allocator, io_in: std.Io, scope: qpl.Scope, project_dir: []const u8, weight_name: []const u8, endpoint: ?[]const u8) anyerror!void {
            call_count += 1;
            last_scope = scope;
            @memcpy(last_weight_buf[0..weight_name.len], weight_name);
            last_weight_len = weight_name.len;
            if (endpoint) |ep| {
                @memcpy(last_endpoint_buf[0..ep.len], ep);
                last_endpoint_len = ep.len;
            }
            const dir_path = try std.fmt.allocPrint(alloc, "{s}/.quickpack/weights/{s}", .{ project_dir, weight_name });
            defer alloc.free(dir_path);
            try std.Io.Dir.cwd().createDirPath(io_in, dir_path);
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/qwen4");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data = "package:\n  name: app\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  kind: model
        \\  version: 0.1.0
        \\weights:
        \\  qwen4-hint8:
        \\    source: hf://org/qwen4-hint8@rev1
        \\    optional: true
        \\    size: 24 GiB
        \\  qwen4-oq4e:
        \\    source: hf://org/qwen4-oq4e@rev2
        \\    optional: true
        \\    size: 16 GiB
        \\
        ,
    });
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    const eng_dir = try std.fmt.allocPrint(gpa, "{s}/.quickpack/models/qwen4", .{proj_dir});
    defer gpa.free(eng_dir);

    // 1. Uninstalled recipe serve.weight OFF TTY: never installs; fails closed naming size, source, and exact qpk command.
    FakeInstaller.reset();
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "qwen4-hint8",
            .recipe_label = "metal/apple10@hint8",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "24 GiB") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install --weight qwen4-hint8") != null);
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), "the weight pack 'qwen4-hint8' ("));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), ") of recipe 'metal/apple10@hint8' is not installed; run ") != null);
    }

    // 2. Uninstalled recipe serve.weight ON TTY, user answers 'n' (and empty Enter): shows size, never installs.
    FakeInstaller.reset();
    for ([_][]const u8{ "n\n", "\n" }) |ans| {
        var r = std.Io.Reader.fixed(ans);
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.WeightInstallDeclined, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "qwen4-hint8",
            .recipe_label = "metal/apple10@hint8",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "24 GiB") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[y/N]") != null);
    }

    // 3. No recipe_weight + 0 installed weights + 2 optional weights: off TTY fails closed listing names & sizes;
    //    on TTY shows sizes in picker, picks 2 (qwen4-oq4e), confirms 'y', and installs ONLY qwen4-oq4e.
    FakeInstaller.reset();
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qwen4-hint8 (24 GiB)") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qwen4-oq4e (16 GiB)") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install --weight <name>") != null);
    }
    // End of input at the optional weight picker cancels and installs nothing.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EndOfStream, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Available optional weight packs") != null);
        try std.testing.expectEqualStrings("selection cancelled", diag.message());
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
    }
    {
        var r = std.Io.Reader.fixed("2\ny\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("qwen4-oq4e", FakeInstaller.last_weight_buf[0..FakeInstaller.last_weight_len]);
        try std.testing.expectEqualStrings("metal", FakeInstaller.last_endpoint_buf[0..FakeInstaller.last_endpoint_len]);
        try std.testing.expectEqualStrings("qwen4-oq4e", res.package_name.?);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "24 GiB") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "16 GiB") != null);
    }

    // 4. Uninstalled recipe serve.weight (qwen4-hint8) ON TTY, user answers 'y': installs and resolves.
    FakeInstaller.reset();
    {
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "qwen4-hint8",
            .recipe_label = "metal/apple10@hint8",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("qwen4-hint8", FakeInstaller.last_weight_buf[0..FakeInstaller.last_weight_len]);
        try std.testing.expectEqualStrings("qwen4-hint8", res.package_name.?);
    }

    // 5. Now BOTH qwen4-hint8 and qwen4-oq4e are installed: recipe serve.weight disambiguates with ZERO prompting,
    //    and explicit --model flag still beats recipe serve.weight.
    FakeInstaller.reset();
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "qwen4-hint8",
            .engine_package_dir = eng_dir,
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("qwen4-hint8", res.package_name.?);
    }
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = "qwen4-oq4e",
            .recipe_weight = "qwen4-hint8",
            .engine_package_dir = eng_dir,
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4-oq4e", res.package_name.?);
    }

    // 6. User-scoped install forwards `.user` scope to `install_weight_fn` and adds `-g` to `qpk install`.
    {
        var argv_buf: [7][]const u8 = undefined;
        const user_with_ep = qs.recipes.buildQpkInstallWeightArgv(&argv_buf, "qpk", .user, "qwen4-hint8", "metal");
        try std.testing.expectEqualSlices([]const u8, &.{ "qpk", "install", "-g", "--weight", "qwen4-hint8", "--endpoint", "metal" }, user_with_ep);

        const user_no_ep = qs.recipes.buildQpkInstallWeightArgv(&argv_buf, "qpk", .user, "qwen4-hint8", null);
        try std.testing.expectEqualSlices([]const u8, &.{ "qpk", "install", "-g", "--weight", "qwen4-hint8" }, user_no_ep);

        const proj_with_ep = qs.recipes.buildQpkInstallWeightArgv(&argv_buf, "qpk", .project, "qwen4-hint8", "metal");
        try std.testing.expectEqualSlices([]const u8, &.{ "qpk", "install", "--weight", "qwen4-hint8", "--endpoint", "metal" }, proj_with_ep);

        const proj_empty_ep = qs.recipes.buildQpkInstallWeightArgv(&argv_buf, "qpk", .project, "qwen4-hint8", "");
        try std.testing.expectEqualSlices([]const u8, &.{ "qpk", "install", "--weight", "qwen4-hint8" }, proj_empty_ep);
    }
    try tmp.dir.createDirPath(io, "user_global/.quickpack/models/qwen4");
    try tmp.dir.writeFile(io, .{
        .sub_path = "user_global/quickpack.yaml",
        .data = "package:\n  name: global\n  version: 0.1.0\n",
    });
    const user_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/user_global", .{&tmp.sub_path});
    defer gpa.free(user_dir);
    FakeInstaller.reset();
    {
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = user_dir,
            .recipe_weight = "qwen4-hint8",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), FakeInstaller.call_count);
        try std.testing.expectEqual(qpl.Scope.user, FakeInstaller.last_scope);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qpk install -g --weight qwen4-hint8") != null);
    }
}

test "qsrv reads the version of qpk before it installs a model pack, and names the install command that ran (#2090)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/qwen4");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data = "package:\n  name: app\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  kind: model
        \\  version: 0.1.0
        \\weights:
        \\  qwen4-hint8:
        \\    source: hf://org/qwen4-hint8@rev1
        \\    optional: true
        \\    size: 24 GiB
        \\
        ,
    });
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    const eng_dir = try std.fmt.allocPrint(gpa, "{s}/.quickpack/models/qwen4", .{proj_dir});
    defer gpa.free(eng_dir);

    const Qpk = struct {
        var answer: []const u8 = "";
        var installs: usize = 0;

        fn version(a: Allocator, _: std.Io) anyerror!qs.recipes.QpkVersionOutput {
            return fakeQpkVersion(a, answer);
        }

        fn versionFails(_: Allocator, _: std.Io) anyerror!qs.recipes.QpkVersionOutput {
            return error.FileNotFound;
        }

        /// Fails as qpk does when it refuses the pack, so no pack is left for the next run.
        fn install(_: Allocator, _: std.Io, _: qpl.Scope, _: []const u8, _: []const u8, _: ?[]const u8) anyerror!void {
            installs += 1;
            return error.WeightInstallFailed;
        }

        /// Answers `y` to the offer of the pack.
        fn resolve(proj: []const u8, eng: []const u8, version_fn: ?qs.recipes.QpkVersionFn, diag: *qs.recipes.Diagnostic) !void {
            installs = 0;
            var r = std.Io.Reader.fixed("y\n");
            var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
            defer aw.deinit();
            var res = try qs.recipes.resolveProjectModel(std.testing.allocator, std.testing.io, .{
                .scope = .project,
                .project_dir = proj,
                .recipe_weight = "qwen4-hint8",
                .engine_package_dir = eng,
                .endpoint = "metal",
                .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
                .install_weight_fn = install,
                .qpk_version_fn = version_fn,
            }, diag);
            res.deinit(std.testing.allocator);
            return error.TestUnexpectedResult;
        }
    };

    // 1. An older qpk: nothing runs, and one message names the qpk, both versions and how to update.
    {
        Qpk.answer = "qpk 0.7.2\n";
        var diag: qs.recipes.Diagnostic = .{};
        errdefer std.debug.print("{s}\n", .{diag.message()});
        try std.testing.expectError(error.QpkTooOld, Qpk.resolve(proj_dir, eng_dir, Qpk.version, &diag));
        try std.testing.expectEqual(@as(usize, 0), Qpk.installs);
        for ([_][]const u8{
            FAKE_QPK_EXE ++ " is qpk 0.7.2",
            "qpk " ++ qs.recipes.QPK_MIN_VERSION ++ " or newer",
            "`brew upgrade qpk`",
            "`curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh`",
        }) |want| try std.testing.expect(std.mem.indexOf(u8, diag.message(), want) != null);
    }

    // 2. The needed qpk and a newer one (0.10.0: numbers, not text): the install runs, and its failure names
    //    the command that ran.
    for ([_][]const u8{ "qpk " ++ qs.recipes.QPK_MIN_VERSION ++ "\n", "qpk 0.10.0\n" }) |answer| {
        Qpk.answer = answer;
        var diag: qs.recipes.Diagnostic = .{};
        errdefer std.debug.print("{s}: {s}\n", .{ answer, diag.message() });
        try std.testing.expectError(error.WeightInstallFailed, Qpk.resolve(proj_dir, eng_dir, Qpk.version, &diag));
        try std.testing.expectEqual(@as(usize, 1), Qpk.installs);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "`qpk install --weight qwen4-hint8 --endpoint metal` failed (WeightInstallFailed)") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "the lines above, from qpk, say why") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "run it again yourself") == null);
    }

    // 3. An answer that is not `qpk X.Y.Z`, or a qpk that does not start: refused, and the message says so.
    for ([_][]const u8{ "garbage\n", "qpk 0.7\n", "qpk 0.7.3.1\n", "qpk\n", "" }) |answer| {
        Qpk.answer = answer;
        var diag: qs.recipes.Diagnostic = .{};
        errdefer std.debug.print("{s}: {s}\n", .{ answer, diag.message() });
        try std.testing.expectError(error.QpkVersionUnreadable, Qpk.resolve(proj_dir, eng_dir, Qpk.version, &diag));
        try std.testing.expectEqual(@as(usize, 0), Qpk.installs);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "cannot read the version of " ++ FAKE_QPK_EXE) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "`brew upgrade qpk`") != null);
    }
    {
        var diag: qs.recipes.Diagnostic = .{};
        errdefer std.debug.print("{s}\n", .{diag.message()});
        try std.testing.expectError(error.FileNotFound, Qpk.resolve(proj_dir, eng_dir, Qpk.versionFails, &diag));
        try std.testing.expectEqual(@as(usize, 0), Qpk.installs);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "found no qpk beside it or on PATH") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "`brew install quicksilver-ai/tap/qpk`") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "brew upgrade") == null);
    }

    // 4. Without the version callback qsrv installs nothing, and names the command instead.
    {
        var diag: qs.recipes.Diagnostic = .{};
        errdefer std.debug.print("{s}\n", .{diag.message()});
        try std.testing.expectError(error.ModelPackMissing, Qpk.resolve(proj_dir, eng_dir, null, &diag));
        try std.testing.expectEqual(@as(usize, 0), Qpk.installs);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "run `qpk install --weight qwen4-hint8`") != null);
    }
}

test "serve.weight list and quickplan memory-fit offer (#482): picks first fitting candidate, refuses when none fits, and skips prompt once installed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Parse validation: empty list, duplicate name, and invalid name fail closed.
    for ([_][]const u8{
        "serve:\n  weight: []\n",
        "serve:\n  weight: [pack-a, pack-a]\n",
        "serve:\n  weight: [pack-a, ../escape]\n",
        "serve:\n  weight: 123\n",
    }) |bad_yaml| {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidServeValue, qs.recipes.parseServeBlock(gpa, bad_yaml, "recipes/metal/bad.yaml", &diag));
    }

    // 2. Valid list parses in order; child scalar overrides parent list and vice versa in resolveServeConfig.
    {
        var ov = try qs.recipes.parseServeBlock(gpa,
            \\serve:
            \\  weight:
            \\    - Qwen4-35B-A3B-HINT8-E4-P4
            \\    - Qwen4-35B-A3B-HINT6-E4-P4
            \\    - Qwen4-35B-A3B-HINT5-E3-P4
            \\    - Qwen4-35B-A3B-HINT4-E2-P4
            \\
        , "recipes/metal/apple10.yaml", null);
        defer ov.deinit(gpa);
        try std.testing.expectEqual(@as(?[]u8, null), ov.weight);
        try std.testing.expectEqual(@as(usize, 4), ov.weight_candidates.len);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E4-P4", ov.weight_candidates[0]);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT4-E2-P4", ov.weight_candidates[3]);
    }

    // 3. End-to-end quickplan memory-fit selection with declared pack+table+draft sizes.
    const FakeInstaller = struct {
        var call_count: usize = 0;
        var last_weight_buf: [128]u8 = undefined;
        var last_weight_len: usize = 0;

        fn reset() void {
            call_count = 0;
            last_weight_len = 0;
        }

        fn install(alloc: std.mem.Allocator, io_in: std.Io, _: qpl.Scope, project_dir: []const u8, weight_name: []const u8, _: ?[]const u8) anyerror!void {
            call_count += 1;
            @memcpy(last_weight_buf[0..weight_name.len], weight_name);
            last_weight_len = weight_name.len;
            const dir_path = try std.fmt.allocPrint(alloc, "{s}/.quickpack/weights/{s}", .{ project_dir, weight_name });
            defer alloc.free(dir_path);
            try std.Io.Dir.cwd().createDirPath(io_in, dir_path);
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/.quickpack/models/qwen4");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data = "package:\n  name: app\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  kind: model
        \\  version: 0.1.2
        \\weights:
        \\  Qwen4-35B-A3B-HINT8-E6-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E6-P4@079217480b682c3eca2f890efc8b9d639494fba8
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 44811104091
        \\  Qwen4-35B-A3B-HINT8-E4-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4@afca1cd1b0638bc652f1fed06256f9a12c2b0061
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 36758151414
        \\  Qwen4-35B-A3B-HINT6-E4-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT6-E4-P4@bbc9e82c670b70e37d3c521369e1ef21ea2dcebb
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 36329371422
        \\  Qwen4-35B-A3B-HINT5-E3-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT5-E3-P4@2da0eee26887e1beee001b9bd0890d2572dd51a3
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 32016773987
        \\  Qwen4-35B-A3B-HINT4-E2-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT4-E2-P4@d68926072ff1f4d31e46d73707b72d0e779e8249
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 28207534117
        \\
        ,
    });
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    const eng_dir = try std.fmt.allocPrint(gpa, "{s}/.quickpack/models/qwen4", .{proj_dir});
    defer gpa.free(eng_dir);

    const cands = [_][]const u8{
        "Qwen4-35B-A3B-HINT8-E4-P4",
        "Qwen4-35B-A3B-HINT6-E4-P4",
        "Qwen4-35B-A3B-HINT5-E3-P4",
        "Qwen4-35B-A3B-HINT4-E2-P4",
    };
    const gib: u64 = 1024 * 1024 * 1024;

    // 48 GiB Mac (effectiveAllocCeiling = 42 GiB): offers HINT8-E4-P4 (never E6 even though E6 fits).
    // Off TTY prints the single concrete command without asking.
    FakeInstaller.reset();
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 42 * gib,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install -g --weight Qwen4-35B-A3B-HINT8-E4-P4") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "34.2 GiB") != null);
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), "the weight pack 'Qwen4-35B-A3B-HINT8-E4-P4' ("));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), ") of recipe 'metal/apple10' is not installed; run ") != null);
    }

    // 36 GiB Mac (effectiveAllocCeiling = 31.5 GiB): skips E4 & H6-E4, offers HINT5-E3-P4.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 31 * gib + 512 * 1024 * 1024,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install -g --weight Qwen4-35B-A3B-HINT5-E3-P4") != null);
    }

    // 32 GiB Mac (effectiveAllocCeiling = 28 GiB): offers HINT4-E2-P4.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 28 * gib,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk install -g --weight Qwen4-35B-A3B-HINT4-E2-P4") != null);
    }

    // 24 GiB Mac (effectiveAllocCeiling = 20 GiB): none fits; refuses via quickplan.overBudget naming smallest pack.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 20 * gib,
            .weight_offer_hint = "Raise the limit.",
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Qwen4-35B-A3B-HINT4-E2-P4") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "20.00 GiB") != null);
        try std.testing.expect(std.mem.endsWith(u8, diag.message(), "). Raise the limit."));
    }

    // Interactive TTY accepts HINT8-E4-P4 on a 64 GiB Mac, installs it, and a second start opens it with zero prompts.
    FakeInstaller.reset();
    {
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 56 * gib,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E4-P4", res.package_name.?);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "34.2 GiB") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[y/N]") != null);
    }
    // Second start downloads nothing and asks nothing.
    FakeInstaller.reset();
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 56 * gib,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E4-P4", res.package_name.?);
    }

    // If a user installed HINT8-E6-P4 by name (outside the offer list), bare qsrv opens it without prompting for E4.
    try tmp.dir.createDirPath(io, "proj_e6/.quickpack/weights/Qwen4-35B-A3B-HINT8-E6-P4");
    const proj_e6 = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/proj_e6", .{&tmp.sub_path});
    defer gpa.free(proj_e6);
    FakeInstaller.reset();
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_e6,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = 480 * gib,
            .recipe_label = "metal/apple10",
            .engine_package_dir = eng_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.call_count);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT8-E6-P4", res.package_name.?);
    }
}

test "resolveProjectBackend: require_built_engine=false allows recipe show before qpk build" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(base_dir);

    var metal_gpu = try qd.testProfile(gpa, .{
        .name = "apple-m5-max",
        .vendor = qd.Vendor.apple,
        .os = qd.Os.macos,
        .arch = qd.Arch.arm64,
        .gpu_family = "apple10",
        .vram_gb = 128,
        .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
        .unified_memory = true,
        .endpoints = @as([]const []const u8, &.{"metal"}),
        .features = @as([]const []const u8, &.{ "metal4", "nax_int8", "nax_bf16" }),
    }, .host);
    defer metal_gpu.deinit(gpa);
    var metal_gpus = [_]qd.ProbedGpu{
        .{ .id = "apple-gpu-0", .profile = metal_gpu, .endpoints = &.{"metal"} },
    };
    const host: qd.HostProbe = .{
        .host_profile = metal_gpu,
        .gpus = &metal_gpus,
    };

    // Case 1: Root `kind: model` repo before `qpk build` (no zig-out/lib/libqwen4.dylib on disk).
    try tmp.dir.createDirPath(io, "root_model/recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_model/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  version: 0.1.0
        \\  kind: model
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libqwen4.dylib
        \\    symbol: qs_engine_v1
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_model/recipes/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context: 8192
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_model/recipes/metal/apple10@hint8.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  weight: qwen4-hint8
        \\  context: 32768
        \\
        ,
    });

    const root_dir = try std.fmt.allocPrint(gpa, "{s}/root_model", .{base_dir});
    defer gpa.free(root_dir);

    // Serving (`require_built_engine = true`, default) still fails closed naming `qpk build`.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.NotInstalled, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = root_dir,
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "qpk build") != null);
    }

    // `recipe show` (`require_built_engine = false`) succeeds and resolves package recipes.
    {
        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = root_dir,
            .synthetic_host = &host,
            .diag = &diag,
            .require_built_engine = false,
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings(root_dir, res.engine_package_dir.?);
        try std.testing.expect(res.engine_library_path == null);

        var conflict: qd.devmatch.SealConflict = undefined;
        var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &.{}, res.engine_package_dir, root_dir, &conflict);
        defer rset.deinit(gpa);
        var resolved = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &res.resolution.profile,
            .backend = res.resolution.backend,
            .backend_rule = @tagName(res.resolution.rule),
            .set = &rset,
            .variant = "hint8",
        }, null);
        defer resolved.deinit(gpa);
        try std.testing.expectEqualStrings("qwen4-hint8", resolved.weight.?);
        try std.testing.expectEqual(@as(u32, 32768), resolved.context);
    }

    // Case 2: Consumer project with `.quickpack/models/qwen4` installed via `--no-build` (no dylib yet).
    try tmp.dir.createDirPath(io, "consumer/.quickpack/models/qwen4/recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  version: 0.1.0
        \\  kind: model
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libqwen4.dylib
        \\    symbol: qs_engine_v1
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/qwen4/recipes/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  weight: qwen4-hint8
        \\
        ,
    });

    const consumer_dir = try std.fmt.allocPrint(gpa, "{s}/consumer", .{base_dir});
    defer gpa.free(consumer_dir);

    // Serving still fails closed on missing built dylib.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.NotInstalled, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = consumer_dir,
            .synthetic_host = &host,
            .diag = &diag,
        }));
    }

    // `recipe show` (`require_built_engine = false`) resolves `.quickpack/models/qwen4` for both auto-detect and explicit `--engine qwen4`.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = consumer_dir,
            .synthetic_host = &host,
            .require_built_engine = false,
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);
        try std.testing.expect(res.engine_package_dir != null);
        try std.testing.expect(res.engine_library_path == null);
    }
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = consumer_dir,
            .engine_arg = "qwen4",
            .engine_explicit = true,
            .synthetic_host = &host,
            .require_built_engine = false,
        });
        defer res.deinit(gpa);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);
        try std.testing.expect(res.engine_library_path == null);
    }
}

test "recipes: interactive recipe picker cancels on EOF and shows inherited serve.weight" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context: 8192
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/apple10@hint8.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  weight: Qwen4-35B-A3B-HINT4L
        \\  context: 32768
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/apple10-ultra@hint8.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10@hint8
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  context: 65536
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/apple10@oq4e.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  weight: Qwen4-35B-A3B-oQ4e-mtp
        \\
        ,
    });

    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    var conflict: qd.devmatch.SealConflict = undefined;
    var rset = try qs.recipes.loadServeRecipeSetWithEmbedded(gpa, io, &.{}, proj_dir, proj_dir, &conflict);
    defer rset.deinit(gpa);

    var dev = try qd.testProfile(gpa, .{
        .name = "apple-m5-ultra",
        .vendor = qd.Vendor.apple,
        .os = qd.Os.macos,
        .arch = qd.Arch.arm64,
        .gpu_family = "apple10",
        .endpoints = @as([]const []const u8, &.{"metal"}),
    }, .host);
    defer dev.deinit(gpa);

    // 1. Ctrl-D / EOF on TTY recipe picker for an unknown machine MUST cancel with EndOfStream.
    {
        var unknown_dev = try qd.testProfile(gpa, .{
            .name = "amd-rx9070",
            .vendor = qd.Vendor.amd,
            .os = qd.Os.linux,
            .arch = qd.Arch.x86_64,
            .gpu_family = "gfx1201",
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer unknown_dev.deinit(gpa);

        var eof_r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EndOfStream, qs.recipes.resolveServeConfig(gpa, .{
            .device = &unknown_dev,
            .backend = "rdna4",
            .set = &rset,
            .picker = .{ .reader = &eof_r, .writer = &aw.writer, .is_tty = true },
        }, &diag));
        try std.testing.expectEqualStrings("selection cancelled", diag.message());
    }

    // 2. Matched Apple10 machine on a TTY takes the plain match directly without prompting,
    //    and --variant hint8 / --variant oq4e inherit serve.weight cleanly.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &dev,
            .backend = "metal",
            .set = &rset,
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 8192), res.context);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
    }
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &dev,
            .backend = "metal",
            .set = &rset,
            .variant = "hint8",
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-HINT4L", res.weight.?);
        try std.testing.expectEqual(@as(u32, 65536), res.context);
    }
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &dev,
            .backend = "metal",
            .set = &rset,
            .variant = "oq4e",
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-oQ4e-mtp", res.weight.?);
    }
}

test "recipes: Diagnostic.set truncates instead of erasing and optional weight list fits 6+ packs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Oversized Diagnostic.set truncates cleanly with "..." instead of returning empty string.
    {
        var long_buf: [1500]u8 = undefined;
        @memset(&long_buf, 'x');
        var diag: qs.recipes.Diagnostic = .{};
        diag.set("prefix: {s}", .{&long_buf});
        try std.testing.expect(diag.message().len > 0);
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), "prefix: xxx"));
        try std.testing.expect(std.mem.endsWith(u8, diag.message(), "..."));
    }

    // 2. Six optional weight packs all appear in the off-TTY diagnostic without truncation.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data =
        \\package:
        \\  name: many-weights
        \\  version: 0.1.0
        \\weights:
        \\  Model-Pack-Alpha-35B-Q4:
        \\    source: hf://org/Model-Pack-Alpha-35B-Q4@0000000000000000000000000000000000000001
        \\    optional: true
        \\    size: 21474836480
        \\  Model-Pack-Beta-35B-Q4:
        \\    source: hf://org/Model-Pack-Beta-35B-Q4@0000000000000000000000000000000000000002
        \\    optional: true
        \\    size: 22548578304
        \\  Model-Pack-Gamma-35B-Q4:
        \\    source: hf://org/Model-Pack-Gamma-35B-Q4@0000000000000000000000000000000000000003
        \\    optional: true
        \\    size: 23622320128
        \\  Model-Pack-Delta-35B-Q4:
        \\    source: hf://org/Model-Pack-Delta-35B-Q4@0000000000000000000000000000000000000004
        \\    optional: true
        \\    size: 24696061952
        \\  Model-Pack-Epsilon-35B-Q4:
        \\    source: hf://org/Model-Pack-Epsilon-35B-Q4@0000000000000000000000000000000000000005
        \\    optional: true
        \\    size: 25769803776
        \\  Model-Pack-Zeta-35B-Q4:
        \\    source: hf://org/Model-Pack-Zeta-35B-Q4@0000000000000000000000000000000000000006
        \\    optional: true
        \\    size: 26843545600
        \\
        ,
    });
    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    var diag: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
        .scope = .project,
        .project_dir = proj_dir,
        .picker = null,
    }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Model-Pack-Alpha-35B-Q4") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Model-Pack-Zeta-35B-Q4") != null);
}

test "resolveProjectModel: filters optional weights by active endpoint and refuses incompatible weight installs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/ep_weights", .{&tmp.sub_path});
    defer gpa.free(proj_dir);
    try tmp.dir.createDirPath(io, "ep_weights");
    try tmp.dir.writeFile(io, .{
        .sub_path = "ep_weights/quickpack.yaml",
        .data =
        \\package:
        \\  name: ep-weights
        \\  version: 0.1.0
        \\weights:
        \\  metal-pack:
        \\    source: hf://org/metal-pack@1111111111111111111111111111111111111111
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 1 GiB
        \\  cuda-only-pack:
        \\    source: hf://org/cuda-only-pack@1111111111111111111111111111111111111111
        \\    optional: true
        \\    endpoints: [cuda]
        \\    size: 2 GiB
        \\  shared-pack:
        \\    source: hf://org/shared-pack@1111111111111111111111111111111111111111
        \\    optional: true
        \\    size: 3 GiB
        \\
        ,
    });

    const FakeInstaller = struct {
        var calls: usize = 0;
        fn install(_: std.mem.Allocator, _: std.Io, _: qpl.Scope, _: []const u8, _: []const u8, _: ?[]const u8) !void {
            calls += 1;
        }
    };
    FakeInstaller.calls = 0;

    // 1. Off-TTY on metal lists metal-pack and shared-pack, and excludes cuda-only-pack.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .endpoint = "metal",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "metal-pack") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "shared-pack") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "cuda-only-pack") == null);
    }

    // 2. Explicit --model cuda-only-pack on metal fails closed BEFORE prompting [y/N] or calling qpk.
    {
        var diag: qs.recipes.Diagnostic = .{};
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = "cuda-only-pack",
            .endpoint = "metal",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.calls);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "does not support endpoint 'metal'") != null);
    }
}

test "minimal native LLM: real shipped recipes and fixture step_fusion engine_options resolve via resolveServeConfig" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var prof_generic: qd.DeviceProfile = .{};
    defer prof_generic.deinit(gpa);
    try prof_generic.setField(gpa, .vendor, .apple, .host);
    try prof_generic.setField(gpa, .os, .macos, .host);
    try prof_generic.setField(gpa, .arch, .arm64, .host);
    try prof_generic.setField(gpa, .gpu_family, "apple9", .metal);
    try prof_generic.addEndpointWithOrigin(gpa, "metal", .host);
    try prof_generic.addFeatureWithOrigin(gpa, "simdgroup_matrix", .metal);

    var prof_tuned: qd.DeviceProfile = .{};
    defer prof_tuned.deinit(gpa);
    try prof_tuned.setField(gpa, .vendor, .apple, .host);
    try prof_tuned.setField(gpa, .os, .macos, .host);
    try prof_tuned.setField(gpa, .arch, .arm64, .host);
    try prof_tuned.setField(gpa, .gpu_family, "apple10", .metal);
    try prof_tuned.addEndpointWithOrigin(gpa, "metal", .host);
    try prof_tuned.addFeatureWithOrigin(gpa, "simdgroup_matrix", .metal);
    try prof_tuned.addFeatureWithOrigin(gpa, "metal4", .metal);
    try prof_tuned.addFeatureWithOrigin(gpa, "nax_bf16", .metal);
    try prof_tuned.addFeatureWithOrigin(gpa, "nax_int8", .metal);

    // 1. Verify the repository's real shipped recipes (`recipes/metal/default.yaml` & `apple10.yaml`)
    //    select `metal/default` for non-NAX Apple9 and `metal/apple10` for NAX Apple10.
    {
        var real_set = try qd.loadRecipesWithBuffers(gpa, io, qs.recipes.builtinRecipeBuffers(), &.{}, "serve", null);
        defer real_set.deinit(gpa);
        var real_diag: qs.recipes.Diagnostic = .{};
        var real_gen = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &prof_generic,
            .backend = "metal",
            .set = &real_set,
        }, &real_diag);
        defer real_gen.deinit(gpa);
        var real_tun = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &prof_tuned,
            .backend = "metal",
            .set = &real_set,
        }, &real_diag);
        defer real_tun.deinit(gpa);
        try std.testing.expectEqualStrings("metal/default", real_gen.chain[real_gen.chain.len - 1].name);
        try std.testing.expectEqualStrings("metal/apple10", real_tun.chain[real_tun.chain.len - 1].name);
    }

    // 2. Resolve non-shadowing fixture recipes (`metal/fixture-generic` vs `metal/fixture-tuned`)
    //    through `resolveServeConfig` and parse `options_json` with `std.json.parseFromSlice`.
    const generic_yaml =
        \\recipe:
        \\  schema: 2
        \\  description: "Minimal engine fixture generic Metal recipe"
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  required_features: [simdgroup_matrix]
        \\serve:
        \\  engine_options:
        \\    step_fusion: false
        \\
    ;
    const tuned_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: fixture-generic
        \\  description: "Minimal engine fixture tuned Apple10 Metal recipe"
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_bf16, nax_int8, simdgroup_matrix]
        \\serve:
        \\  engine_options:
        \\    step_fusion: true
        \\
    ;
    const rbufs = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/fixture-generic.yaml", .bytes = generic_yaml },
        .{ .path = "recipes/metal/fixture-tuned.yaml", .bytes = tuned_yaml },
    };
    var rset = try qd.loadRecipesWithBuffers(gpa, io, &rbufs, &.{}, "serve", null);
    defer rset.deinit(gpa);

    var rdiag: qs.recipes.Diagnostic = .{};
    var res_gen = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &prof_generic,
        .backend = "metal",
        .set = &rset,
    }, &rdiag);
    defer res_gen.deinit(gpa);
    var res_tun = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &prof_tuned,
        .backend = "metal",
        .set = &rset,
    }, &rdiag);
    defer res_tun.deinit(gpa);
    try std.testing.expectEqualStrings("metal/fixture-generic", res_gen.chain[res_gen.chain.len - 1].name);
    try std.testing.expectEqualStrings("metal/fixture-tuned", res_tun.chain[res_tun.chain.len - 1].name);

    const ParsedOpts = struct { step_fusion: bool };
    const parsed_gen = try std.json.parseFromSlice(ParsedOpts, gpa, res_gen.options_json, .{ .ignore_unknown_fields = true });
    defer parsed_gen.deinit();
    const parsed_tun = try std.json.parseFromSlice(ParsedOpts, gpa, res_tun.options_json, .{ .ignore_unknown_fields = true });
    defer parsed_tun.deinit();
    try std.testing.expect(!parsed_gen.value.step_fusion);
    try std.testing.expect(parsed_tun.value.step_fusion);
}

test "quickserve (#1629): unreadable recipes directory fails closed instead of silently skipping" {
    if (std.c.geteuid() == 0) return;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    const sample_yaml =
        \\recipe:
        \\  schema: 2
        \\  description: "Unreadable dir probe recipe"
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context_window: 4096
        \\
    ;

    // 1. Project recipes/ directory (in a project with quickpack.yaml) at chmod 000 must fail closed.
    try tmp.dir.createDirPath(io, "proj/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "name: test-proj\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/recipes/metal/demo.yaml", .data = sample_yaml });
    const proj_dir = try std.fs.path.join(gpa, &.{ root_abs, "proj" });
    defer gpa.free(proj_dir);
    const proj_recipes_z = try std.fmt.allocPrintSentinel(gpa, "{s}/recipes", .{proj_dir}, 0);
    defer gpa.free(proj_recipes_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(proj_recipes_z.ptr, 0o000));
    defer _ = std.c.chmod(proj_recipes_z.ptr, 0o755);

    var detail_proj: ?[]u8 = null;
    defer if (detail_proj) |d| gpa.free(d);
    try std.testing.expectError(
        error.AccessDenied,
        qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, null, proj_dir, null, &detail_proj, null),
    );
    try std.testing.expect(detail_proj != null);
    try std.testing.expect(std.mem.indexOf(u8, detail_proj.?, "recipes") != null);

    // 2. Engine package recipes/ directory with chmod 000 must also fail closed.
    try tmp.dir.createDirPath(io, "pkg/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/recipes/metal/demo.yaml", .data = sample_yaml });
    const pkg_dir = try std.fs.path.join(gpa, &.{ root_abs, "pkg" });
    defer gpa.free(pkg_dir);
    const pkg_recipes_z = try std.fmt.allocPrintSentinel(gpa, "{s}/recipes", .{pkg_dir}, 0);
    defer gpa.free(pkg_recipes_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(pkg_recipes_z.ptr, 0o000));
    defer _ = std.c.chmod(pkg_recipes_z.ptr, 0o755);

    var detail_pkg: ?[]u8 = null;
    defer if (detail_pkg) |d| gpa.free(d);
    try std.testing.expectError(
        error.AccessDenied,
        qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_dir, null, null, &detail_pkg, null),
    );
    try std.testing.expect(detail_pkg != null);
    try std.testing.expect(std.mem.indexOf(u8, detail_pkg.?, "recipes") != null);
}

test "quickserve (#1631): recipes/ in a folder without quickpack.yaml is ignored and changes nothing" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    // Downloaded model folder containing a recipes/ override (context=99999) but NO quickpack.yaml.
    try tmp.dir.createDirPath(io, "downloaded_model/recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "downloaded_model/recipes/metal/apple10.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\serve:
        \\  context: 99999
        \\
        ,
    });
    const model_dir = try std.fs.path.join(gpa, &.{ root_abs, "downloaded_model" });
    defer gpa.free(model_dir);

    const embedded = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
    };

    // 1. Without quickpack.yaml, downloaded_model/recipes/ must NOT override embedded recipes (context stays 32768)
    // and must emit one log line explaining why the recipes/ folder was ignored.
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &embedded, null, model_dir, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        var apple10 = try makeApple10Profile(gpa, false);
        defer apple10.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 32768), res.context);
        try std.testing.expectEqual(qd.RecipeSource.package, res.chain[res.chain.len - 1].source);
        const logged = log_buf.written();
        try std.testing.expect(std.mem.indexOf(u8, logged, "ignoring") != null);
        try std.testing.expect(std.mem.indexOf(u8, logged, "no quickpack.yaml") != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "\n"));
    }

    // 2. Without quickpack.yaml, even an unreadable chmod 000 recipes/ folder must be ignored (no startup failure)
    // and still log one line.
    if (std.c.geteuid() != 0) {
        const model_recipes_z = try std.fmt.allocPrintSentinel(gpa, "{s}/recipes", .{model_dir}, 0);
        defer gpa.free(model_recipes_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(model_recipes_z.ptr, 0o000));
        defer _ = std.c.chmod(model_recipes_z.ptr, 0o755);

        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &embedded, null, model_dir, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), rset.recipes.len);
        const logged = log_buf.written();
        try std.testing.expect(std.mem.indexOf(u8, logged, "ignoring") != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "\n"));
    }

    // 3. A folder with neither quickpack.yaml nor recipes/ logs nothing.
    {
        try tmp.dir.createDirPath(io, "plain_dir");
        const plain_dir = try std.fs.path.join(gpa, &.{ root_abs, "plain_dir" });
        defer gpa.free(plain_dir);
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &embedded, null, plain_dir, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }

    // 4. Adding quickpack.yaml activates the project recipes/ layer with no ignore warning.
    {
        try tmp.dir.writeFile(io, .{ .sub_path = "downloaded_model/quickpack.yaml", .data = "name: local-proj\n" });
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &embedded, null, model_dir, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        var apple10 = try makeApple10Profile(gpa, false);
        defer apple10.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 99999), res.context);
        try std.testing.expectEqual(qd.RecipeSource.project, res.chain[res.chain.len - 1].source);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }
}

test "quickserve (#1708): --engine-options, --defaults, and HTTP JSON accept depth 128 and refuse depth 129 cleanly" {
    const gpa = std.testing.allocator;

    const makeNested = struct {
        fn f(allocator: std.mem.Allocator, brackets: usize) ![]u8 {
            var aw: std.Io.Writer.Allocating = .init(allocator);
            errdefer aw.deinit();
            try aw.writer.writeAll("{\"nested\":");
            for (0..brackets) |_| try aw.writer.writeByte('[');
            try aw.writer.writeByte('0');
            for (0..brackets) |_| try aw.writer.writeByte(']');
            try aw.writer.writeByte('}');
            return aw.toOwnedSlice();
        }
    }.f;

    const d128 = try makeNested(gpa, 127);
    defer gpa.free(d128);
    const d129 = try makeNested(gpa, 128);
    defer gpa.free(d129);

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);
    var empty_set = try qs.recipes.loadServeRecipeSet(gpa, std.testing.io, null, null, null);
    defer empty_set.deinit(gpa);

    // 1. --engine-options at depth 128 parses, merges, and re-stringifies without panic.
    {
        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &empty_set,
            .flags = .{ .engine_options_json = d128 },
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings(d128, res.options_json);
    }

    // 2. --engine-options and base engine_options at depth 129 fail closed with a clear message.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidEngineOptions,
            qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &empty_set,
                .flags = .{ .engine_options_json = d129 },
            }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "maximum JSON nesting depth (128)") != null);

        const merged_128 = try qs.recipes.mergeEngineOptionStringAlloc(gpa, d128, "extra", "ok");
        defer gpa.free(merged_128);
        try std.testing.expect(std.mem.indexOf(u8, merged_128, "\"extra\":\"ok\"") != null);
        try std.testing.expectError(
            error.InvalidEngineOptions,
            qs.recipes.mergeEngineOptionStringAlloc(gpa, d129, "extra", "ok"),
        );
    }

    // 3. --defaults at depth 129 fails closed with a clear message.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidDefaults,
            qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &empty_set,
                .flags = .{ .defaults_json = d129 },
            }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "maximum JSON nesting depth (128)") != null);
    }

    // 4. openai.parseJsonObject accepts depth 128 and refuses depth 129 with 400.
    {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ok = qs.openai.parseJsonObject(arena.allocator(), d128);
        try std.testing.expect(ok == .ok);
        const bad = qs.openai.parseJsonObject(arena.allocator(), d129);
        try std.testing.expect(bad == .err);
        try std.testing.expectEqual(std.http.Status.bad_request, bad.err.status);
        try std.testing.expect(std.mem.indexOf(u8, bad.err.message, "maximum nesting depth (128)") != null);
    }
}

test "quickserve: warns in one line when an engine package brings no recipes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    // 1. Engine package without a recipes/ directory (no project recipes) -> one warning line, defaults unchanged.
    try tmp.dir.createDirPath(io, "pkg_no_recipes");
    const pkg_no_recipes = try std.fs.path.join(gpa, &.{ root_abs, "pkg_no_recipes" });
    defer gpa.free(pkg_no_recipes);
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_no_recipes, null, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), rset.recipes.len);
        const logged = log_buf.written();
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "\n"));
        try std.testing.expect(std.mem.indexOf(u8, logged, pkg_no_recipes) != null);
        try std.testing.expect(std.mem.indexOf(u8, logged, "no recipes") != null);
        try std.testing.expect(std.mem.indexOf(u8, logged, "engine defaults") != null);

        var apple10 = try makeApple10Profile(gpa, false);
        defer apple10.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), res.chain.len);
        try std.testing.expectEqual(@as(u32, 0), res.context);
    }

    // 2. Engine package with an empty recipes/ directory -> still emits one warning line.
    try tmp.dir.createDirPath(io, "pkg_empty_recipes/recipes");
    const pkg_empty_recipes = try std.fs.path.join(gpa, &.{ root_abs, "pkg_empty_recipes" });
    defer gpa.free(pkg_empty_recipes);
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_empty_recipes, null, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), rset.recipes.len);
        const logged = log_buf.written();
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "\n"));
        try std.testing.expect(std.mem.indexOf(u8, logged, pkg_empty_recipes) != null);
        try std.testing.expect(std.mem.indexOf(u8, logged, "no recipes") != null);
    }

    // 3. Engine package without recipes inside a project that HAS local recipes/ -> warns once, project recipes still apply.
    try tmp.dir.createDirPath(io, "proj_with_recipes/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_with_recipes/quickpack.yaml", .data = "name: proj\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_with_recipes/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    const proj_with_recipes = try std.fs.path.join(gpa, &.{ root_abs, "proj_with_recipes" });
    defer gpa.free(proj_with_recipes);
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_no_recipes, proj_with_recipes, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), rset.recipes.len);
        const logged = log_buf.written();
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "\n"));
        try std.testing.expect(std.mem.indexOf(u8, logged, pkg_no_recipes) != null);
        try std.testing.expect(std.mem.indexOf(u8, logged, "project recipes") != null);

        var apple10 = try makeApple10Profile(gpa, false);
        defer apple10.deinit(gpa);
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 8192), res.context);
    }

    // 4. Engine package WITH recipes -> silent (zero warning lines).
    try tmp.dir.createDirPath(io, "pkg_with_recipes/recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg_with_recipes/recipes/metal/default.yaml", .data = METAL_DEFAULT_YAML });
    const pkg_with_recipes = try std.fs.path.join(gpa, &.{ root_abs, "pkg_with_recipes" });
    defer gpa.free(pkg_with_recipes);
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_with_recipes, null, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), rset.recipes.len);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }

    // 5. Builtin engine (embedded) or bare dylib (engine_pkg_dir = null) -> silent.
    {
        const embedded = [_]qd.RecipeBuffer{
            .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        };
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &embedded, null, null, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, null, null, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }

    // 6. Engine package WITH recipes that are ALL overridden by same-name project recipes -> silent
    //    (must not emit a false "engine package contains no recipes" notice; #1875).
    {
        var log_buf: std.Io.Writer.Allocating = .init(gpa);
        defer log_buf.deinit();
        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_with_recipes, proj_with_recipes, null, null, &log_buf.writer);
        defer rset.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), rset.recipes.len);
        try std.testing.expectEqual(qd.RecipeSource.project, rset.recipes[0].source);
        try std.testing.expectEqual(@as(usize, 0), log_buf.written().len);
    }
}

test "recipes.resolveProjectBackend (#2168): user-global fallback outside a local project and strict local precedence" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "empty_cwd");
    try tmp.dir.createDirPath(io, "local_proj");
    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/models/qwen4/zig-out/lib");
    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/weights/qwen4-pack");
    try tmp.dir.createDirPath(io, "user_home/.quickpack/global/.quickpack/models/home_eng/zig-out/lib");
    try tmp.dir.createDirPath(io, "explicit_model_dir");

    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/quickpack.yaml",
        .data = "package:\n  name: global\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/models/qwen4/quickpack.yaml",
        .data = "package:\n  name: qwen4\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: zig-out/lib/libqwen4.so\n    symbol: qs_engine_plugin_init_v2\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/models/qwen4/zig-out/lib/libqwen4.so",
        .data = "elf",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/weights/qwen4-pack/config.json",
        .data = "{}\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "user_home/.quickpack/global/quickpack.yaml",
        .data = "package:\n  name: global\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "user_home/.quickpack/global/.quickpack/models/home_eng/quickpack.yaml",
        .data = "package:\n  name: home_eng\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: zig-out/lib/libhome.so\n    symbol: qs_engine_plugin_init_v2\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "user_home/.quickpack/global/.quickpack/models/home_eng/zig-out/lib/libhome.so",
        .data = "elf",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "local_proj/quickpack.yaml",
        .data = "package:\n  name: local\n  version: 0.1.0\n",
    });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);
    const empty_cwd = try std.fs.path.join(gpa, &.{ root_abs, "empty_cwd" });
    defer gpa.free(empty_cwd);
    const local_proj = try std.fs.path.join(gpa, &.{ root_abs, "local_proj" });
    defer gpa.free(local_proj);
    const qpk_home = try std.fs.path.join(gpa, &.{ root_abs, "qpk_home" });
    defer gpa.free(qpk_home);
    const global_proj = try std.fs.path.join(gpa, &.{ qpk_home, "global" });
    defer gpa.free(global_proj);
    const user_home = try std.fs.path.join(gpa, &.{ root_abs, "user_home" });
    defer gpa.free(user_home);
    const explicit_model = try std.fs.path.join(gpa, &.{ root_abs, "explicit_model_dir" });
    defer gpa.free(explicit_model);

    var gpu_cuda = try qd.testProfile(gpa, .{
        .name = "nvidia-rtx-5090",
        .vendor = qd.Vendor.nvidia,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .gpu_family = "sm_120",
        .endpoints = @as([]const []const u8, &.{"cuda"}),
    }, .host);
    defer gpu_cuda.deinit(gpa);
    var gpus = [_]qd.ProbedGpu{
        .{ .id = "0000:65:00.0", .profile = gpu_cuda, .endpoints = &.{"cuda"} },
    };
    const host: qd.HostProbe = .{
        .host_profile = gpu_cuda,
        .gpus = &gpus,
    };

    // 1. Outside a local project with QUICKPACK_HOME set: omitted --engine auto-selects global qwen4.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .home_dir = user_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .user);
        try std.testing.expectEqualStrings(global_proj, res.effective_project_dir);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);
        try std.testing.expect(std.mem.endsWith(u8, res.engine_library_path.?, "/qpk_home/global/.quickpack/models/qwen4/zig-out/lib/libqwen4.so"));

        // Global weight resolution via effective_project_dir: bare name, auto-select, and explicit path.
        var m_bare = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = res.effective_project_dir,
            .model_arg = "qwen4-pack",
        }, null);
        defer m_bare.deinit(gpa);
        try std.testing.expect(m_bare.from_qpk);
        try std.testing.expect(std.mem.endsWith(u8, m_bare.model_dir, "/qpk_home/global/.quickpack/weights/qwen4-pack"));

        var m_auto = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = res.effective_project_dir,
            .model_arg = null,
        }, null);
        defer m_auto.deinit(gpa);
        try std.testing.expect(m_auto.from_qpk);
        try std.testing.expectEqualStrings("qwen4-pack", m_auto.package_name.?);

        var m_path = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = res.effective_project_dir,
            .model_arg = explicit_model,
        }, null);
        defer m_path.deinit(gpa);
        try std.testing.expect(!m_path.from_qpk);
        try std.testing.expectEqualStrings(explicit_model, m_path.model_dir);
    }

    // 2. Explicit --engine qwen4 outside a local project resolves from QUICKPACK_HOME/global.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .engine_arg = "qwen4",
            .engine_explicit = true,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .user);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);
    }

    // 3. Explicit --engine builtin outside a local project skips global fallback.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .engine_arg = "builtin",
            .engine_explicit = true,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .project);
        try std.testing.expect(res.is_builtin_engine);
        try std.testing.expectEqualStrings(empty_cwd, res.effective_project_dir);
    }

    // 4. When QUICKPACK_HOME is unset, falls back to $HOME/.quickpack/global.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = null,
            .home_dir = user_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .user);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("home_eng", res.selected_engine_name.?);
    }

    // 5. A relative QUICKPACK_HOME, and one with `..`, are refused, as `qpk` does.
    for ([_][]const u8{ "relative/qpk_home", "/a/../b" }) |bad_home| {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidHome, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = bad_home,
            .home_dir = user_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "cannot find your own packages") != null);
    }

    // 5b. The home folder itself, and a folder with only a lock, are no projects. The line names the folder.
    try tmp.dir.createDirPath(io, "lock_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "lock_only/quickpack.lock", .data = "version: 4\nsections: {}\n" });
    const lock_only = try std.fs.path.join(gpa, &.{ root_abs, "lock_only" });
    defer gpa.free(lock_only);
    for ([_][]const u8{ user_home, lock_only }) |dir| {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = dir,
            .home_dir = user_home,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("home_eng", res.selected_engine_name.?);
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try qs.recipes.writeUserPackagesLine(&out.writer, &res);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), res.effective_project_dir) != null);
        try std.testing.expect(std.mem.endsWith(u8, res.effective_project_dir, "/user_home/.quickpack/global"));
    }

    // 6. Local project ALWAYS wins: never silently falls back to global store.
    {
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = local_proj,
            .quickpack_home = qpk_home,
            .home_dir = user_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .project);
        try std.testing.expect(res.is_builtin_engine);
        try std.testing.expectEqualStrings(local_proj, res.effective_project_dir);

        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.StoreMissing, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = local_proj,
            .quickpack_home = qpk_home,
            .engine_arg = "qwen4",
            .engine_explicit = true,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
    }

    // 7. Symlinked $QUICKPACK_HOME/global is refused (O_NOFOLLOW).
    {
        try tmp.dir.createDirPath(io, "sym_home");
        try tmp.dir.symLink(io, global_proj, "sym_home/global", .{ .is_directory = true });
        const sym_home = try std.fs.path.join(gpa, &.{ root_abs, "sym_home" });
        defer gpa.free(sym_home);

        try std.testing.expectError(error.IsSymlink, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = sym_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        }));
    }

    // 7b. The command that qsrv names for a missing weight reaches the user's own packages.
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "user_home/.quickpack/global/quickpack.yaml",
            .data = "package:\n  name: global\n  version: 0.1.0\nweights:\n  pack:\n    source: path\n    path: ../pack\n    optional: true\n",
        });
        const user = try std.fs.path.join(gpa, &.{ user_home, ".quickpack/global" });
        defer gpa.free(user);
        for ([_]struct { user: bool, command: []const u8 }{
            .{ .user = true, .command = "`qpk install -g --weight pack`" },
            .{ .user = false, .command = "`qpk install --weight pack`" },
        }) |row| {
            var diag: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
                .project_dir = user,
                .model_arg = "pack",
                .scope = if (row.user) .user else .project,
            }, &diag));
            try std.testing.expect(std.mem.indexOf(u8, diag.message(), row.command) != null);
        }
    }

    // 8. Corrupt/legacy quickpack.lock in global store fails closed.
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "qpk_home/global/quickpack.lock",
            .data = "version: 4\nsections: {}\n",
        });
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.LegacyLockfile, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "quickpack.lock") != null);
    }
}

test "every qpk command that qsrv names reaches the packages it is about (#2090)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "empty");
    try tmp.dir.createDirPath(io, "home/.quickpack/global/.quickpack/models");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.quickpack/global/quickpack.yaml", .data = "package:\n  name: global\n  version: 0.1.0\n" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const empty = try std.fs.path.join(gpa, &.{ root, "empty" });
    defer gpa.free(empty);
    const home = try std.fs.path.join(gpa, &.{ root, "home" });
    defer gpa.free(home);
    const user = try std.fs.path.join(gpa, &.{ home, ".quickpack/global" });
    defer gpa.free(user);

    var bad: usize = 0;
    const Check = struct {
        /// Whether each command of the message has `-g` if it must, and has none otherwise.
        fn wrong(name: []const u8, message: []const u8, user_packages: bool) usize {
            var commands: usize = 0;
            var with_flag: usize = 0;
            for ([_][]const u8{ "qpk install", "qpk lock", "qpk add", "qpk recover" }) |command| {
                var at: usize = 0;
                while (std.mem.indexOfPos(u8, message, at, command)) |i| {
                    at = i + command.len;
                    commands += 1;
                    if (std.mem.startsWith(u8, message[at..], " -g")) with_flag += 1;
                }
            }
            if (commands > 0 and with_flag == if (user_packages) commands else 0) return 0;
            std.debug.print("{s}, user_packages={}: {s}\n", .{ name, user_packages, message });
            return 1;
        }
    };

    for ([_]struct { name: []const u8, dir: []const u8, model: ?[]const u8 = null, recipe_weight: ?[]const u8 = null }{
        .{ .name = "a weight without a store", .dir = empty, .model = "nope" },
        .{ .name = "a weight that is not installed", .dir = user, .model = "nope" },
        .{ .name = "a weight of a recipe", .dir = user, .recipe_weight = "nope" },
        .{ .name = "no weight and no store", .dir = empty },
        .{ .name = "no weight", .dir = user },
    }) |row| {
        for ([_]bool{ true, false }) |user_packages| {
            var diag: qs.recipes.Diagnostic = .{};
            if (qs.recipes.resolveProjectModel(gpa, io, .{
                .project_dir = row.dir,
                .model_arg = row.model,
                .recipe_weight = row.recipe_weight,
                .scope = if (user_packages) .user else .project,
            }, &diag)) |_| return error.TestUnexpectedResult else |_| {}
            bad += Check.wrong(row.name, diag.message(), user_packages);
        }
    }

    var gpu = try makeCudaSm90Profile(gpa);
    defer gpu.deinit(gpa);
    var gpus = [_]qd.ProbedGpu{.{ .id = "0000:01:00.0", .profile = gpu, .endpoints = &.{"cuda"} }};
    const host: qd.HostProbe = .{ .host_profile = gpu, .gpus = &gpus };
    for ([_]struct { name: []const u8, err: anyerror, file: ?[]const u8 = null, data: []const u8 = "", names: []const u8 }{
        .{ .name = "an engine that is not installed", .err = error.NotInstalled, .names = "qpk " },
        .{ .name = "an old lock", .err = error.LegacyLockfile, .file = "quickpack.lock", .data = "version: 4\nsections: {}\n", .names = "qpk lock" },
        .{ .name = "an interrupted command", .err = error.RecoveryRequired, .file = ".qpk-history/journal", .data = "v1\nstage=.qpk-history/qpk-legacy\ninode=1\nprior=\n", .names = "run `qpk recover" },
    }) |row| {
        if (row.file) |file| {
            const path = try std.fs.path.join(gpa, &.{ "home/.quickpack/global", file });
            defer gpa.free(path);
            try tmp.dir.createDirPath(io, std.fs.path.dirname(path).?);
            try tmp.dir.writeFile(io, .{ .sub_path = path, .data = row.data });
        }
        for ([_][]const u8{ empty, user }) |dir| {
            errdefer std.debug.print("{s}\n", .{row.name});
            var diag: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(row.err, qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = dir,
                .home_dir = home,
                .engine_arg = "nope",
                .engine_explicit = true,
                .builtin_backends = &.{"cuda"},
                .synthetic_host = &host,
                .diag = &diag,
            }));
            try std.testing.expect(std.mem.indexOf(u8, diag.message(), row.names) != null);
            // In the folder of the user's packages itself, it is the project of the current folder.
            bad += Check.wrong(row.name, diag.message(), dir.ptr == empty.ptr);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "conc-ux: --max-concurrent 0 beats recipe, recipe show says 0 = auto, memoryBudgetHint names --max-concurrent, and help mentions auto/memory" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    var rset = try qd.loadRecipesWithBuffers(gpa, io, &.{
        .{ .path = "recipes/metal/default.yaml", .bytes = METAL_DEFAULT_YAML },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = METAL_APPLE10_YAML },
    }, &.{}, "serve", null);
    defer rset.deinit(gpa);

    // 1. CLI --max-concurrent 0 beats recipe's max_concurrent: 4.
    var res_auto = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
        .flags = .{ .max_concurrent = 0 },
    }, null);
    defer res_auto.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 0), res_auto.max_concurrent);
    var saw_mc_trace = false;
    for (res_auto.traces) |t| {
        if (std.mem.eql(u8, t.key, "max_concurrent")) {
            try std.testing.expectEqualStrings("0", t.effective_value);
            try std.testing.expectEqualStrings("flag", t.source);
            saw_mc_trace = true;
        }
    }
    try std.testing.expect(saw_mc_trace);

    // 2. `qsrv recipe show` text explains `0 = auto` on the max_concurrent line (both when 0 and when set by recipe).
    {
        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res_auto, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "max_concurrent: 0 -> 0 from flag (0 = auto)\n") != null);
    }
    {
        var res_recipe = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res_recipe.deinit(gpa);
        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res_recipe, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "max_concurrent: 0 -> 4 from metal/default (0 = auto)\n") != null);
    }

    // 3. memoryBudgetHint names a lower --max-concurrent across all budget sources.
    try std.testing.expect(std.mem.indexOf(u8, res_auto.memoryBudgetHint(), "--max-concurrent") != null);

    // 4. --help documents `0 = auto` and that the engine may lower max_concurrent to fit memory.
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, "0 = auto") != null);
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, "fit memory") != null);
}

test "qsrv <engine>: the word chooses the engine and its pack is offered; a missing engine is named with the command that helps" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    try tmp.dir.createDirPath(io, "empty_cwd");
    try tmp.dir.createDirPath(io, "empty_home");
    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/models/qwen4/zig-out/lib");
    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/models/alpha/zig-out/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "qpk_home/global/quickpack.yaml", .data = "schema: 1\npackage:\n  name: global\n  version: 0.1.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\schema: 1
        \\package:
        \\  name: qwen4
        \\  version: 0.1.2
        \\  kind: model
        \\entrypoints:
        \\  cuda:
        \\    library: zig-out/lib/libqwen4.so
        \\    symbol: qs_engine_plugin_init_v2
        \\weights:
        \\  Qwen4-35B-A3B-HINT8-E4-P4:
        \\    source: hf://OpensourceWTF/Qwen4-35B-A3B-HINT8-E4-P4
        \\    optional: true
        \\    size: 36758151414
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "qpk_home/global/.quickpack/models/qwen4/zig-out/lib/libqwen4.so", .data = "stub" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/models/alpha/quickpack.yaml",
        .data =
        \\schema: 1
        \\package:
        \\  name: alpha
        \\  version: 0.1.0
        \\  kind: model
        \\entrypoints:
        \\  cuda:
        \\    library: zig-out/lib/libalpha.so
        \\    symbol: qs_engine_plugin_init_v2
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "qpk_home/global/.quickpack/models/alpha/zig-out/lib/libalpha.so", .data = "stub" });

    const empty_cwd = try std.fs.path.join(gpa, &.{ root_abs, "empty_cwd" });
    defer gpa.free(empty_cwd);
    const empty_home = try std.fs.path.join(gpa, &.{ root_abs, "empty_home" });
    defer gpa.free(empty_home);
    const qpk_home = try std.fs.path.join(gpa, &.{ root_abs, "qpk_home" });
    defer gpa.free(qpk_home);

    var gpu = try makeCudaSm90Profile(gpa);
    defer gpu.deinit(gpa);
    var gpus = [_]qd.ProbedGpu{.{ .id = "0000:01:00.0", .profile = gpu, .endpoints = &.{"cuda"} }};
    const host: qd.HostProbe = .{ .host_profile = gpu, .gpus = &gpus };

    // 1. Two engines installed: bare `qsrv` without TTY needs a choice, while `qsrv qwen4` picks qwen4 directly.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.EngineChoiceNeeded, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .engine_arg = "builtin",
            .engine_explicit = false,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
    }
    {
        const cmd = try qs.cli.parseCommand(&.{"qwen4"});
        try std.testing.expect(cmd == .serve);
        var res = try qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = empty_cwd,
            .quickpack_home = qpk_home,
            .engine_arg = cmd.serve.engine,
            .engine_explicit = cmd.serve.engine_set,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
        });
        defer res.deinit(gpa);
        try std.testing.expect(res.scope == .user);
        try std.testing.expect(!res.is_builtin_engine);
        try std.testing.expectEqualStrings("qwen4", res.selected_engine_name.?);

        // And offering its recipe weight candidate uses the existing #2381 resolveProjectModel path.
        const cands = [_][]const u8{"Qwen4-35B-A3B-HINT8-E4-P4"};
        var mdiag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = res.scope,
            .project_dir = res.effective_project_dir,
            .recipe_weight_candidates = &cands,
            .memory_budget_bytes = @as(u64, 56) << 30,
            .engine_package_dir = res.engine_package_dir,
            .endpoint = res.resolution.backend,
            .picker = null,
            .install_weight_fn = null,
        }, &mdiag));
        try std.testing.expect(std.mem.indexOf(u8, mdiag.message(), "qpk install -g --weight Qwen4-35B-A3B-HINT8-E4-P4") != null);
    }

    // 2. An engine without a library: not installed (the message names those that are), or not built.
    try tmp.dir.deleteFile(io, "qpk_home/global/.quickpack/models/alpha/zig-out/lib/libalpha.so");
    try tmp.dir.createDirPath(io, "checkout");
    try tmp.dir.writeFile(io, .{ .sub_path = "checkout/quickpack.yaml", .data = "package:\n  name: qwen4\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: zig-out/lib/libqwen4.so\n    symbol: qs_engine_plugin_init_v2\n" });
    const checkout = try std.fs.path.join(gpa, &.{ root_abs, "checkout" });
    defer gpa.free(checkout);
    for ([_]struct { dir: []const u8, home: []const u8, word: []const u8, err: anyerror, message: []const u8 }{
        .{ .dir = empty_cwd, .home = qpk_home, .word = "bogus", .err = error.NotInstalled, .message = "engine 'bogus' is not installed (installed here for backend 'cuda': alpha, qwen4); run `qpk install -g bogus`" },
        // Without packages of the user, `qpk install` outside a project installs for the user.
        .{ .dir = empty_cwd, .home = empty_home, .word = "qwen4", .err = error.StoreMissing, .message = "engine 'qwen4' is not installed (installed here for backend 'cuda': no engine); run `qpk install qwen4`" },
        .{ .dir = empty_cwd, .home = qpk_home, .word = "alpha", .err = error.NotInstalled, .message = "model engine 'alpha' in .quickpack/models/ could not be loaded for backend 'cuda' (NotInstalled): run `qpk install -g`" },
        .{ .dir = checkout, .home = qpk_home, .word = "qwen4", .err = error.NotInstalled, .message = "root model package library is missing for backend 'cuda'; run `qpk build` (or pass --engine builtin)" },
    }) |row| {
        const cmd = try qs.cli.parseCommand(&.{row.word});
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(row.err, qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = row.dir,
            .quickpack_home = row.home,
            .engine_arg = cmd.serve.engine,
            .engine_explicit = cmd.serve.engine_set,
            .builtin_backends = &.{"cuda"},
            .synthetic_host = &host,
            .diag = &diag,
        }));
        try std.testing.expectEqualStrings(row.message, diag.message());
    }
}

test "recipes: unknown recipe keys and newer schema versions suggest upgrading qsrv" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const expected_hint = "if this recipe comes from an engine package, it needs a newer qsrv: run `qpk update -g qsrv`";

    // 1. Unknown key in recipe `serve:` block mentions the conditional upgrade hint + `qpk update -g qsrv`.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.UnknownServeKey,
            qs.recipes.parseServeBlock(gpa, "serve:\n  future_key: 1\n", "", &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "disallowed key 'future_key' in serve: block") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), expected_hint) != null);
    }

    // 2. Unknown key in recipe `serve.defaults` also suggests upgrading qsrv.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.UnknownServeKey,
            qs.recipes.parseServeBlock(gpa, "serve:\n  defaults:\n    future_param: 1\n", "", &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "unknown key 'future_param' in serve.defaults") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), expected_hint) != null);
    }

    // 3. A refused `--defaults` names the flag, not the recipe key, and does NOT tell the user to upgrade qsrv.
    {
        var apple10 = try qd.testProfile(gpa, .{
            .vendor = qd.Vendor.apple,
            .os = qd.Os.macos,
            .arch = qd.Arch.arm64,
            .gpu_family = "apple10",
            .vram_gb = 128,
            .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
            .unified_memory = true,
            .endpoints = @as([]const []const u8, &.{"metal"}),
        }, .metal);
        defer apple10.deinit(gpa);

        var empty_set: qd.RecipeSet = .{};
        for ([_]struct { json: []const u8, err: anyerror, text: []const u8 }{
            .{ .json = "{\"bogus\":1}", .err = error.UnknownServeKey, .text = "unknown key 'bogus' in --defaults" },
            .{ .json = "{\"top_p\":2}", .err = error.InvalidDefaults, .text = "invalid --defaults (top_p): " },
        }) |row| {
            var diag: qs.recipes.Diagnostic = .{};
            try std.testing.expectError(row.err, qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &empty_set,
                .flags = .{ .defaults_json = row.json },
            }, &diag));
            try std.testing.expect(std.mem.indexOf(u8, diag.message(), row.text) != null);
            try std.testing.expect(std.mem.indexOf(u8, diag.message(), "newer qsrv") == null);
        }

        // The same bad value in a recipe names the recipe key.
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidDefaults,
            qs.recipes.parseServeBlock(gpa, "serve:\n  defaults:\n    top_p: 2\n", "", &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "invalid serve.defaults (top_p): ") != null);
    }

    // 4. formatRecipeLoadFailure appends the upgrade hint on unknown recipe keys & unsupported schema, and omits it otherwise.
    {
        const upgrade_errs = [_]qd.recipes.LoadError{
            error.UnknownRootKey,
            error.UnknownRecipeKey,
            error.UnknownPredicateKey,
            error.UnsupportedRecipeSchema,
        };
        for (upgrade_errs) |e| {
            var buf: [1024]u8 = undefined;
            const msg_with = qs.recipes.formatRecipeLoadFailure(&buf, e, "metal/default.yaml: unknown key");
            try std.testing.expect(std.mem.indexOf(u8, msg_with, expected_hint) != null);
            const msg_no = qs.recipes.formatRecipeLoadFailure(&buf, e, null);
            try std.testing.expect(std.mem.indexOf(u8, msg_no, expected_hint) != null);
        }

        const other_errs = [_]qd.recipes.LoadError{
            error.MissingTargetSection,
            error.InvalidYaml,
            error.FolderEndpointMismatch,
        };
        for (other_errs) |e| {
            var buf: [1024]u8 = undefined;
            const msg = qs.recipes.formatRecipeLoadFailure(&buf, e, "metal/default.yaml");
            try std.testing.expect(std.mem.indexOf(u8, msg, "newer qsrv") == null);
        }
    }

    // 5. Real engine-package recipe with an unknown top-level key surfaces UnknownRootKey + conditional hint.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "pkg/recipes/metal");
        try tmp.dir.writeFile(io, .{
            .sub_path = "pkg/recipes/metal/default.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: apple
            \\  os: macos
            \\  arch: arm64
            \\future_section:
            \\  enabled: true
            \\serve:
            \\  context: 8192
            \\
            ,
        });
        const pkg_dir = try tmp.dir.realPathFileAlloc(io, "pkg", gpa);
        defer gpa.free(pkg_dir);

        var detail: ?[]u8 = null;
        defer if (detail) |d| gpa.free(d);
        const res = qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, pkg_dir, null, null, &detail, null);
        try std.testing.expectError(error.UnknownRootKey, res);
        var buf: [1024]u8 = undefined;
        const line = qs.recipes.formatRecipeLoadFailure(&buf, error.UnknownRootKey, detail);
        try std.testing.expect(std.mem.indexOf(u8, line, "UnknownRootKey") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, expected_hint) != null);
    }

    // 6. User/project recipe with a misspelled serve key keeps neutral conditional wording (never blames the engine unconditionally).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "proj/recipes/metal");
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/quickpack.yaml",
            .data = "package:\n  name: demo\n  version: 0.1.0\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "proj/recipes/metal/default.yaml",
            .data =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: apple
            \\  os: macos
            \\  arch: arm64
            \\serve:
            \\  contxt: 4096
            \\
            ,
        });
        const proj_dir = try tmp.dir.realPathFileAlloc(io, "proj", gpa);
        defer gpa.free(proj_dir);

        var rset = try qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, &.{}, null, proj_dir, null, null, null);
        defer rset.deinit(gpa);

        var apple10 = try qd.testProfile(gpa, .{
            .vendor = qd.Vendor.apple,
            .os = qd.Os.macos,
            .arch = qd.Arch.arm64,
            .gpu_family = "apple10",
            .vram_gb = 128,
            .total_memory_bytes = @as(u64, 128) * 1024 * 1024 * 1024,
            .unified_memory = true,
            .endpoints = @as([]const []const u8, &.{"metal"}),
        }, .metal);
        defer apple10.deinit(gpa);

        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.UnknownServeKey,
            qs.recipes.resolveServeConfig(gpa, .{
                .device = &apple10,
                .backend = "metal",
                .set = &rset,
            }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "disallowed key 'contxt' in serve: block") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), expected_hint) != null);
    }
}

test "serve.tokenizer: parse, inheritance, override, empty-string clear, invalid values, and recipe show trace" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    const parent_yaml =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context: 8192
        \\  tokenizer: Qwen4-35B-A3B-Tokenizer
        \\
    ;
    const child_inherit_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  context: 32768
        \\
    ;
    const child_override_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  tokenizer: Qwen4-35B-A3B-Tokenizer-V2
        \\
    ;
    const child_clear_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\serve:
        \\  tokenizer: ""
        \\
    ;

    var rset = try qd.loadRecipesWithBuffers(gpa, io, &.{
        .{ .path = "recipes/metal/default.yaml", .bytes = parent_yaml },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = child_inherit_yaml },
        .{ .path = "recipes/metal/apple10@v2.yaml", .bytes = child_override_yaml },
        .{ .path = "recipes/metal/apple10@local.yaml", .bytes = child_clear_yaml },
    }, &.{}, "serve", null);
    defer rset.deinit(gpa);

    // 1. Child inherits parent serve.tokenizer and emits trace row in `recipe show`.
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", res.tokenizer.?);

        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "tokenizer: (unset) -> Qwen4-35B-A3B-Tokenizer from metal/default\n") != null);
    }

    // 2. Variant child overrides serve.tokenizer.
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .variant = "v2",
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer-V2", res.tokenizer.?);

        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "tokenizer: (unset) -> Qwen4-35B-A3B-Tokenizer-V2 from metal/apple10@v2\n") != null);
    }

    // 3. Variant child with `tokenizer: ""` clears inherited serve.tokenizer back to unset (model folder).
    {
        var res = try qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .variant = "local",
        }, null);
        defer res.deinit(gpa);
        try std.testing.expect(res.tokenizer == null);

        var txt: std.Io.Writer.Allocating = .init(gpa);
        defer txt.deinit();
        try qs.recipes.formatRecipeShow(gpa, &txt.writer, &apple10, &res, false);
        try std.testing.expect(std.mem.indexOf(u8, txt.written(), "tokenizer:") == null);
    }

    // 4. Invalid serve.tokenizer values fail closed.
    for ([_][]const u8{
        "serve:\n  tokenizer: ../escape\n",
        "serve:\n  tokenizer: [a, b]\n",
        "serve:\n  tokenizer: 123\n",
    }) |bad_yaml| {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidServeValue, qs.recipes.parseServeBlock(gpa, bad_yaml, "", &diag));
        try std.testing.expect(diag.message().len > 0);
    }

    // 5. Setting `tokenizer_dir` directly in `serve.engine_options` or `--engine-options` is refused
    //    so `quickserve` remains the single owner via `serve.tokenizer`.
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.InvalidEngineOptions,
            qs.recipes.parseServeBlock(gpa, "serve:\n  engine_options:\n    tokenizer_dir: /other\n", "", &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "serve.tokenizer") != null);

        var rdiag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidEngineOptions, qs.recipes.resolveServeConfig(gpa, .{
            .device = &apple10,
            .backend = "metal",
            .set = &rset,
            .flags = .{ .engine_options_json = "{\"tokenizer_dir\":\"/other\"}" },
        }, &rdiag));
        try std.testing.expect(std.mem.indexOf(u8, rdiag.message(), "serve.tokenizer") != null);
    }
}

test "serve.tokenizer: combined weight + tokenizer offer, single TTY prompt, chained command, and fail-closed preflight" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data =
        \\package:
        \\  name: tok-demo
        \\  version: 0.1.0
        \\weights:
        \\  Qwen4-35B-A3B-NVFP4:
        \\    source: hf://org/Qwen4-35B-A3B-NVFP4@1111111111111111111111111111111111111111
        \\    optional: true
        \\    endpoints: [cuda]
        \\    size: 20 GiB
        \\  Qwen4-35B-A3B-Tokenizer:
        \\    source: hf://org/Qwen4-35B-A3B-Tokenizer@2222222222222222222222222222222222222222
        \\    optional: true
        \\    size: 12 MiB
        \\  Metal-Only-Tokenizer:
        \\    source: hf://org/Metal-Only-Tokenizer@3333333333333333333333333333333333333333
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 12 MiB
        \\
        ,
    });
    const proj_dir = try std.fs.path.join(gpa, &.{ root_abs, "proj" });
    defer gpa.free(proj_dir);

    const FakeInstaller = struct {
        var calls: usize = 0;
        var names: [4][64]u8 = undefined;
        var name_lens: [4]usize = .{ 0, 0, 0, 0 };
        var also_install_tok: bool = false;

        fn reset() void {
            calls = 0;
            name_lens = .{ 0, 0, 0, 0 };
            also_install_tok = false;
        }

        fn install(alloc: Allocator, io_in: std.Io, _: qpl.Scope, pdir: []const u8, wname: []const u8, _: ?[]const u8) anyerror!void {
            if (calls < 4) {
                const n = @min(wname.len, 64);
                @memcpy(names[calls][0..n], wname[0..n]);
                name_lens[calls] = n;
            }
            calls += 1;
            const wdir = try std.fs.path.join(alloc, &.{ pdir, ".quickpack/weights", wname });
            defer alloc.free(wdir);
            try std.Io.Dir.cwd().createDirPath(io_in, wdir);
            if (also_install_tok and std.mem.eql(u8, wname, "Qwen4-35B-A3B-NVFP4")) {
                const tdir = try std.fs.path.join(alloc, &.{ pdir, ".quickpack/weights", "Qwen4-35B-A3B-Tokenizer" });
                defer alloc.free(tdir);
                try std.Io.Dir.cwd().createDirPath(io_in, tdir);
            }
        }
    };

    // 1. Off-TTY (both .project and .user scope): names both packs and the chained qpk install command.
    for ([_]struct { scope: qpl.Scope, cmd: []const u8 }{
        .{ .scope = .project, .cmd = "`qpk install --weight Qwen4-35B-A3B-NVFP4 && qpk install --weight Qwen4-35B-A3B-Tokenizer`" },
        .{ .scope = .user, .cmd = "`qpk install -g --weight Qwen4-35B-A3B-NVFP4 && qpk install -g --weight Qwen4-35B-A3B-Tokenizer`" },
    }) |row| {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = row.scope,
            .project_dir = proj_dir,
            .recipe_weight = "Qwen4-35B-A3B-NVFP4",
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .endpoint = "cuda",
            .picker = null,
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Qwen4-35B-A3B-NVFP4") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Qwen4-35B-A3B-Tokenizer") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), row.cmd) != null);
    }

    // 2. Undeclared or endpoint-mismatched serve.tokenizer fails closed BEFORE prompting or downloading the weight.
    for ([_]struct { tok: []const u8, needle: []const u8 }{
        .{ .tok = "Missing-Tokenizer", .needle = "neither installed nor declared" },
        .{ .tok = "Metal-Only-Tokenizer", .needle = "does not support endpoint 'cuda'" },
    }) |row| {
        FakeInstaller.reset();
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "Qwen4-35B-A3B-NVFP4",
            .recipe_tokenizer = row.tok,
            .recipe_label = "cuda/sm120",
            .endpoint = "cuda",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.calls);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), row.needle) != null);
    }

    // 3. On TTY: declining [y/N] installs neither pack.
    {
        FakeInstaller.reset();
        var r = std.Io.Reader.fixed("n\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.WeightInstallDeclined, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "Qwen4-35B-A3B-NVFP4",
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .endpoint = "cuda",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag));
        try std.testing.expectEqual(@as(usize, 0), FakeInstaller.calls);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Qwen4-35B-A3B-NVFP4") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Qwen4-35B-A3B-Tokenizer") != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, aw.written(), "[y/N]"));
    }

    // 4. On TTY: accepting ONE [y/N] prompt installs both weight and tokenizer and returns both dirs.
    {
        FakeInstaller.reset();
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "Qwen4-35B-A3B-NVFP4",
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .endpoint = "cuda",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, aw.written(), "[y/N]"));
        try std.testing.expectEqual(@as(usize, 2), FakeInstaller.calls);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-NVFP4", FakeInstaller.names[0][0..FakeInstaller.name_lens[0]]);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", FakeInstaller.names[1][0..FakeInstaller.name_lens[1]]);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-NVFP4", res.package_name.?);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", res.tokenizer_package_name.?);
        try std.testing.expect(std.mem.endsWith(u8, res.model_dir, "/.quickpack/weights/Qwen4-35B-A3B-NVFP4"));
        try std.testing.expect(std.mem.endsWith(u8, res.tokenizer_dir.?, "/.quickpack/weights/Qwen4-35B-A3B-Tokenizer"));
        try std.testing.expectEqualStrings(res.tokenizer_dir.?, res.effectiveTokenizerDir());
    }

    // 5. If installing the weight already installs the tokenizer (e.g. via `needs:`), do not invoke install twice.
    {
        try tmp.dir.deleteTree(io, "proj/.quickpack");
        FakeInstaller.reset();
        FakeInstaller.also_install_tok = true;
        var r = std.Io.Reader.fixed("y\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_weight = "Qwen4-35B-A3B-NVFP4",
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .endpoint = "cuda",
            .picker = .{ .reader = &r, .writer = &aw.writer, .is_tty = true },
            .install_weight_fn = FakeInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), FakeInstaller.calls);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", res.tokenizer_package_name.?);
    }
}

test "serve.tokenizer: second start excludes tokenizer from model picker, handles --model dir, and require_tokenizer=false" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);

    try tmp.dir.createDirPath(io, "proj/.quickpack/weights/Qwen4-35B-A3B-NVFP4");
    try tmp.dir.createDirPath(io, "proj/.quickpack/weights/Qwen4-35B-A3B-Tokenizer");
    try tmp.dir.createDirPath(io, "local_weights");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data =
        \\package:
        \\  name: tok-second
        \\  version: 0.1.0
        \\weights:
        \\  Qwen4-35B-A3B-NVFP4:
        \\    source: hf://org/Qwen4-35B-A3B-NVFP4@1111111111111111111111111111111111111111
        \\    optional: true
        \\    size: 20 GiB
        \\  Qwen4-35B-A3B-Tokenizer:
        \\    source: hf://org/Qwen4-35B-A3B-Tokenizer@2222222222222222222222222222222222222222
        \\    optional: true
        \\    size: 12 MiB
        \\
        ,
    });
    const proj_dir = try std.fs.path.join(gpa, &.{ root_abs, "proj" });
    defer gpa.free(proj_dir);
    const local_dir = try std.fs.path.join(gpa, &.{ root_abs, "local_weights" });
    defer gpa.free(local_dir);

    // 1. Second start with both model and tokenizer packs installed and NO serve.weight:
    //    tokenizer pack is excluded from model auto-discovery, so the model auto-selects (no ModelChoiceNeeded)
    //    and tokenizer_dir points to the companion tokenizer pack.
    {
        var diag: qs.recipes.Diagnostic = .{};
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .picker = null,
        }, &diag);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-NVFP4", res.package_name.?);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", res.tokenizer_package_name.?);
        try std.testing.expect(std.mem.endsWith(u8, res.tokenizer_dir.?, "/.quickpack/weights/Qwen4-35B-A3B-Tokenizer"));
    }

    // 2. Explicit `--model <local_dir>` with serve.tokenizer unset leaves tokenizer_dir null (effective = model_dir).
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = local_dir,
            .recipe_tokenizer = null,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expect(res.tokenizer_dir == null);
        try std.testing.expectEqualStrings(local_dir, res.effectiveTokenizerDir());
    }

    // 3. Explicit `--model <local_dir>` with uninstalled serve.tokenizer fails closed off-TTY naming `qpk install --weight <tok>`,
    //    prompts/installs tokenizer alone on TTY, and succeeds without it when `require_tokenizer = false`.
    try tmp.dir.deleteTree(io, "proj/.quickpack/weights/Qwen4-35B-A3B-Tokenizer");
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .user,
            .project_dir = proj_dir,
            .model_arg = local_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "`qpk install -g --weight Qwen4-35B-A3B-Tokenizer`") != null);
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), "the tokenizer pack 'Qwen4-35B-A3B-Tokenizer' ("));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), ") of recipe 'cuda/sm120' is not installed; run ") != null);
    }
    {
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = local_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .require_tokenizer = false,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqualStrings(local_dir, res.model_dir);
        try std.testing.expect(res.tokenizer_dir == null);
    }
    {
        const TokInstaller = struct {
            var calls: usize = 0;
            fn install(alloc: Allocator, io_in: std.Io, _: qpl.Scope, pdir: []const u8, wname: []const u8, _: ?[]const u8) anyerror!void {
                calls += 1;
                const wdir = try std.fs.path.join(alloc, &.{ pdir, ".quickpack/weights", wname });
                defer alloc.free(wdir);
                try std.Io.Dir.cwd().createDirPath(io_in, wdir);
            }
        };
        TokInstaller.calls = 0;
        var r_no = std.Io.Reader.fixed("n\n");
        var aw_no: std.Io.Writer.Allocating = .init(gpa);
        defer aw_no.deinit();
        try std.testing.expectError(error.WeightInstallDeclined, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = local_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .picker = .{ .reader = &r_no, .writer = &aw_no.writer, .is_tty = true },
            .install_weight_fn = TokInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null));
        try std.testing.expectEqual(@as(usize, 0), TokInstaller.calls);

        var r_yes = std.Io.Reader.fixed("y\n");
        var aw_yes: std.Io.Writer.Allocating = .init(gpa);
        defer aw_yes.deinit();
        var res = try qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .model_arg = local_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .recipe_label = "cuda/sm120",
            .picker = .{ .reader = &r_yes, .writer = &aw_yes.writer, .is_tty = true },
            .install_weight_fn = TokInstaller.install,
            .qpk_version_fn = currentQpk,
        }, null);
        defer res.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), TokInstaller.calls);
        try std.testing.expectEqualStrings(local_dir, res.model_dir);
        try std.testing.expectEqualStrings("Qwen4-35B-A3B-Tokenizer", res.tokenizer_package_name.?);
        try std.testing.expect(std.mem.endsWith(u8, res.tokenizer_dir.?, "/.quickpack/weights/Qwen4-35B-A3B-Tokenizer"));
    }

    // 4. Only tokenizer installed (model removed): tokenizer is excluded from model discovery AND optional-weight list.
    try tmp.dir.deleteTree(io, "proj/.quickpack/weights/Qwen4-35B-A3B-NVFP4");
    try tmp.dir.createDirPath(io, "proj/.quickpack/weights/Qwen4-35B-A3B-Tokenizer");
    {
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.ModelPackMissing, qs.recipes.resolveProjectModel(gpa, io, .{
            .scope = .project,
            .project_dir = proj_dir,
            .recipe_tokenizer = "Qwen4-35B-A3B-Tokenizer",
            .picker = null,
        }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Qwen4-35B-A3B-NVFP4") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "Qwen4-35B-A3B-Tokenizer") == null);
    }
}

test "serve.tokenizer: checkEngineOptions requires tokenizer_dir in schema and buildEffectiveOptionsJsonAlloc sets it once" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var apple10 = try makeApple10Profile(gpa, false);
    defer apple10.deinit(gpa);

    const tok_recipe =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  tokenizer: Qwen4-35B-A3B-Tokenizer
        \\  engine_options:
        \\    draft_tokens: 4
        \\
    ;
    var rset = try qd.loadRecipesWithBuffers(gpa, io, &.{
        .{ .path = "recipes/metal/default.yaml", .bytes = tok_recipe },
    }, &.{}, "serve", null);
    defer rset.deinit(gpa);

    var resolved = try qs.recipes.resolveServeConfig(gpa, .{
        .device = &apple10,
        .backend = "metal",
        .set = &rset,
    }, null);
    defer resolved.deinit(gpa);

    // 1. Engine schema missing `tokenizer_dir` fails closed before model/weight download.
    {
        const specs = [_]qe.OptionSpec{
            .{ .name = "draft_tokens", .kind = .integer, .default_json = "0", .help = "Draft tokens" },
        };
        const json = try qe.formatOptionsSchemaJsonAlloc(gpa, &specs);
        defer gpa.free(json);
        var od: qe.OptionsDiagnostic = .{};
        var schema = try qe.parseOptionsSchemaJson(gpa, json, &od);
        defer schema.deinit();

        var notes: std.Io.Writer.Allocating = .init(gpa);
        defer notes.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidEngineOptions, qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "serve.tokenizer") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "tokenizer_dir") != null);
    }

    // 2. Engine schema declaring `tokenizer_dir` with wrong type (`integer`) fails closed.
    {
        const specs = [_]qe.OptionSpec{
            .{ .name = "draft_tokens", .kind = .integer, .default_json = "0", .help = "Draft tokens" },
            .{ .name = "tokenizer_dir", .kind = .integer, .default_json = "0", .help = "Wrong type" },
        };
        const json = try qe.formatOptionsSchemaJsonAlloc(gpa, &specs);
        defer gpa.free(json);
        var od: qe.OptionsDiagnostic = .{};
        var schema = try qe.parseOptionsSchemaJson(gpa, json, &od);
        defer schema.deinit();

        var notes: std.Io.Writer.Allocating = .init(gpa);
        defer notes.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidEngineOptions, qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "instead of path/string") != null);
    }

    // 3. Engine schema declaring `tokenizer_dir` as `.path` passes.
    {
        const specs = [_]qe.OptionSpec{
            .{ .name = "draft_tokens", .kind = .integer, .default_json = "0", .help = "Draft tokens" },
            .{ .name = "tokenizer_dir", .kind = .path, .default_json = "\"\"", .help = "Companion tokenizer directory" },
        };
        const json = try qe.formatOptionsSchemaJsonAlloc(gpa, &specs);
        defer gpa.free(json);
        var od: qe.OptionsDiagnostic = .{};
        var schema = try qe.parseOptionsSchemaJson(gpa, json, &od);
        defer schema.deinit();

        var notes: std.Io.Writer.Allocating = .init(gpa);
        defer notes.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag);
    }

    // 4. buildEffectiveOptionsJsonAlloc leaves options untouched when tokenizer_dir is null,
    //    and injects tokenizer_dir (and optional prompt_logits_dump) cleanly when set.
    {
        const untouched = try qs.recipes.buildEffectiveOptionsJsonAlloc(gpa, resolved.options_json, null, null);
        defer gpa.free(untouched);
        try std.testing.expectEqualStrings(resolved.options_json, untouched);

        const with_tok = try qs.recipes.buildEffectiveOptionsJsonAlloc(gpa, resolved.options_json, "/packs/Qwen4-35B-A3B-Tokenizer", null);
        defer gpa.free(with_tok);
        const Parsed = struct { draft_tokens: i64, tokenizer_dir: []const u8 };
        const p = try std.json.parseFromSlice(Parsed, gpa, with_tok, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(i64, 4), p.value.draft_tokens);
        try std.testing.expectEqualStrings("/packs/Qwen4-35B-A3B-Tokenizer", p.value.tokenizer_dir);

        const with_both = try qs.recipes.buildEffectiveOptionsJsonAlloc(gpa, "", "/packs/tok", "/tmp/logits.bin");
        defer gpa.free(with_both);
        const ParsedBoth = struct { tokenizer_dir: []const u8, prompt_logits_dump: []const u8 };
        const pb = try std.json.parseFromSlice(ParsedBoth, gpa, with_both, .{});
        defer pb.deinit();
        try std.testing.expectEqualStrings("/packs/tok", pb.value.tokenizer_dir);
        try std.testing.expectEqualStrings("/tmp/logits.bin", pb.value.prompt_logits_dump);
    }
}
