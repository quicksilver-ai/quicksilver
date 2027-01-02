// SPDX-License-Identifier: Apache-2.0
//! Row family `plg` (PLG-DLOPEN, PLG-METAL-C) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "PLG-DLOPEN",
        .added_by = "PG-V3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/fsopen/src/plugin_boundary.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda_api.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlopen" },
                .name = "dlopen",
                .count = 1,
                .reason = "test-only extern dlopen for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlsym" },
                .name = "dlsym",
                .count = 1,
                .reason = "test-only extern dlsym for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "dlclose" },
                .name = "dlclose",
                .count = 1,
                .reason = "test-only extern dlclose for foreign-image RTLD_NOLOAD pin verification",
                .remover = "none: test file top-level extern decl",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "dlopen" },
                    .{ .exact = "dlerror" },
                    .{ .exact = "dlmopen" },
                    .{ .exact = "dlopen_preflight" },
                    .{ .exact = "dlopen_from" },
                    .{ .exact = "dlopen_audited" },
                    .{ .exact = "dlsym" },
                    .{ .exact = "dlvsym" },
                    .{ .exact = "dlclose" },
                    .{ .exact = "dladdr" },
                    .{ .exact = "dlinfo" },
                    .{ .exact = "dl_iterate_phdr" },
                    .{ .exact = "_dyld_get_image_header" },
                    .{ .exact = "_dyld_image_count" },
                    .{ .exact = "_dyld_get_image_name" },
                    .{ .exact = "_availability_version_check" },
                    .{ .exact = "DynLib" },
                    .{ .exact = "NSAddImage" },
                    .{ .exact = "NSLinkModule" },
                    .{ .exact = "NSLookupSymbolInImage" },
                    .{ .exact = "CFBundleLoadExecutable" },
                    .{ .exact = "CFBundleGetFunctionPointerForName" },
                },
            },
        },
    },
    .{
        .id = "PLG-METAL-C",
        // plugin.zig owner dropped, and full qs_metal.h symbol prefixes
        // + exact qs_device_* Metal C entry points added in #776.
        .added_by = "PG-V3",
        .scope = &.{""},
        .except = &.{
            .{
                .path = "build.zig",
                .names = &.{ "qs_metal_c", "qs_metal_objc_flags", "qs_metal_tc" },
                .reason = "it passes them on to the graph audit and a compile test",
            },
            .{
                .path = "packages/quicksilver-core/build.zig",
                .names = &.{ "qs_metal_c", "qs_metal_objc_flags", "qs_metal_tc" },
                .reason = "it builds the Metal C files and their module",
            },
        },
        .owners = &.{
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .suffix = "metal.zig" },
                    .{ .prefix = "qs_metal_" },
                    .{ .prefix = "qs_queue_" },
                    .{ .prefix = "qs_buffer_" },
                    .{ .prefix = "qs_library_" },
                    .{ .prefix = "qs_precompiled_" },
                    .{ .prefix = "qs_pipeline_" },
                    .{ .prefix = "qs_shared_event_" },
                    .{ .prefix = "qs_cmdbuf_" },
                    .{ .prefix = "qs_encoder_" },
                    .{ .exact = "qs_device_default" },
                    .{ .exact = "qs_device_release" },
                    .{ .exact = "qs_device_info" },
                    .{ .exact = "qs_device_arch_name" },
                    .{ .exact = "qs_device_supports_residency_sets" },
                },
            },
        },
    },
    // Bans direct field access (`.field`), deref (`.*`), and `@field` on pointers to plugin
    // ABI structs outside the copy-in / struct-definition owners. Tracks function parameters,
    // typed/untyped variable bindings, `@as`/`@ptrCast`/`@alignCast`/`@constCast`, `if`/`while`/
    // `for`/`switch` captures, same-file type aliases (`const T = qe.Event`), and same-file
    // struct fields of type `*const AbiType`. Single-file AST scope: pointer fields or type
    // aliases declared in another file are not resolved across imports.
    .{
        .id = "PLG-COPYIN",
        .added_by = "#896",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/fsopen/src/plugin_boundary.zig" },
            .{ .path = "packages/quickengine/src/engine_abi.zig" },
            .{ .path = "packages/quickengine/src/model_vtable.zig", .decl = "QsModelInfo" },
            .{ .path = "packages/quickengine/src/model_vtable.zig", .decl = "QsModelVtable" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .no_ptr_field_access_on_abi_types = .{
                .abi_type_names = &.{
                    "Event",
                    "LogMsg",
                    "Info",
                    "Stats",
                    "Engine",
                    "QsOpDesc",
                    "QsModelVtable",
                    "QsModelInfo",
                },
            },
        },
    },
};

test "zigcheck (#861): src/x_test.zig with extern \"c\" fn dlopen gives PLG-DLOPEN finding" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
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
    try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", owner_ok, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/cuda_api.zig", owner_ok, &single, NO_ALLOW, &st, &rep);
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
    try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", owner_ok, &single, NO_ALLOW, &st2, &rep2);
    try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/cuda_api.zig", owner_ok, &single, NO_ALLOW, &st2, &rep2);
    try zc.rules.checkBytes(a, "src/x_test.zig", inside_test_only, &single, NO_ALLOW, &st2, &rep2);
    try st2.finalize(a, &single, NO_ALLOW, &rep2);
    try std.testing.expectEqual(@as(usize, 0), rep2.findings.items.len);
}

test "PG-V3 T7 (#531/#776): PLG-DLOPEN and PLG-METAL-C refuse non-owner loader and Metal C symbols" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const hasFindingId = th.hasFindingId;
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
    try std.testing.expectEqualStrings("packages/fsopen/src/plugin_boundary.zig", dl_row.owners[0].path);
    try std.testing.expectEqualStrings("packages/quicksilver-core/backend/cuda_api.zig", dl_row.owners[1].path);

    try std.testing.expectEqualDeep(@as([]const []const u8, &.{""}), mc_row.scope);
    try std.testing.expectEqual(@as(usize, 2), mc_row.owners.len);
    try std.testing.expectEqualStrings("packages/quicksilver-core/backend/backend.zig", mc_row.owners[0].path);
    try std.testing.expectEqualStrings("packages/quicksilver-core/backend/metal.zig", mc_row.owners[1].path);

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
        try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/cuda_api.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/device.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try st1.finalize(a, &single, NO_ALLOW, &r1);
        try expectSingleFinding(&r1, "PLG-DLOPEN", 2, 42, "load");

        const bad_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quicksilver-core/device.zig", .src = bad_dlopen },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlerror() ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return dlerror(); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlmopen(c_long, [*:0]const u8, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return dlmopen(0, \"x\", 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlopen_preflight([*:0]const u8) bool;\npub fn f() bool { return dlopen_preflight(\"x\"); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlopen_from([*:0]const u8, c_int, ?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return dlopen_from(\"x\", 0, null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlopen_audited([*:0]const u8, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return dlopen_audited(\"x\", 0); }\n" },
            .{ .path = "packages/quickpack/src/runner.zig", .src = "extern \"c\" fn dlsym(?*anyopaque, [*:0]const u8) ?*anyopaque;\npub fn f() ?*anyopaque { return dlsym(null, \"x\"); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlvsym(?*anyopaque, [*:0]const u8, [*:0]const u8) ?*anyopaque;\npub fn f() ?*anyopaque { return dlvsym(null, \"x\", \"v\"); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlclose(?*anyopaque) c_int;\npub fn f() c_int { return dlclose(null); }\n" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig", .src = "extern \"c\" fn dladdr(?*const anyopaque, *anyopaque) c_int;\npub fn f(p: *anyopaque) c_int { return dladdr(p, p); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dlinfo(?*anyopaque, c_int, *anyopaque) c_int;\npub fn f(p: *anyopaque) c_int { return dlinfo(null, 2, p); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn dl_iterate_phdr(?*anyopaque, ?*anyopaque) c_int;\npub fn f() c_int { return dl_iterate_phdr(null, null); }\n" },
            .{ .path = "packages/quicksilver-core/ext/plugin_registry.zig", .src = "extern \"c\" fn _dyld_get_image_header(u32) ?*const anyopaque;\npub fn f() ?*const anyopaque { return _dyld_get_image_header(0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn _dyld_image_count() u32;\npub fn f() u32 { return _dyld_image_count(); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn _dyld_get_image_name(u32) ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return _dyld_get_image_name(0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn _availability_version_check(u32, *const anyopaque) bool;\npub fn f(v: *const anyopaque) bool { return _availability_version_check(1, v); }\n" },
            .{ .path = "packages/quicksilver-core/pool.zig", .src = "const std = @import(\"std\");\npub fn f() !std.DynLib { return std.DynLib.open(\"x\"); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn NSAddImage([*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSAddImage(\"x\", 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn NSLinkModule(?*anyopaque, [*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSLinkModule(null, \"x\", 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn NSLookupSymbolInImage(?*anyopaque, [*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSLookupSymbolInImage(null, \"x\", 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn CFBundleLoadExecutable(?*anyopaque) bool;\npub fn f() bool { return CFBundleLoadExecutable(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn CFBundleGetFunctionPointerForName(?*anyopaque, ?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return CFBundleGetFunctionPointerForName(null, null); }\n" },
        };
        try std.testing.expectEqual(dl_row.rule.names_only_in_owners.names.len, bad_cases.len);
        for (bad_cases) |bc| {
            var rep = try zc.checkSource(a, bc.path, bc.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "PLG-DLOPEN"));
        }

        // Owner file produces zero PLG-DLOPEN findings (both owners already verified together above).
        var r_ok = try zc.checkSource(a, "packages/fsopen/src/plugin_boundary.zig", bad_dlopen, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PLG-DLOPEN"));
    }

    // 2. PLG-METAL-C: table-driven red case for EVERY rule.names entry (suffix, 9 prefixes, and
    //    5 exact qs_device_* Metal C entry points; assert exact 1:1 count).
    {
        var row_no_allow = mc_row;
        row_no_allow.allow = &.{};
        row_no_allow.except = &.{};
        const single = [_]zc.Row{row_no_allow};

        const bad_c = "const c = @import(\"qs_metal_c\");\npub fn f() usize { return @sizeOf(@TypeOf(c)); }\n";
        var st1 = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st1.deinit(a);
        var r1: zc.Report = .{};
        defer r1.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/backend.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/metal.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/pool.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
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
            .{ .path = "packages/quicksilver-core/root.zig", .src = "const m = @import(\"backend/metal.zig\");\npub fn f() void { _ = m; }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_metal_last_error() ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return qs_metal_last_error(); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_queue_create(?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_queue_create(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_buffer_alloc(?*anyopaque, usize) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_buffer_alloc(null, 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_library_precompiled_count() c_int;\npub fn f() c_int { return qs_library_precompiled_count(); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_precompiled_lang_ver_matches(u32, u32) c_int;\npub fn f() c_int { return qs_precompiled_lang_ver_matches(0, 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_pipeline_release(?*anyopaque) void;\npub fn f() void { qs_pipeline_release(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_shared_event_create(?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_shared_event_create(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_cmdbuf_begin(?*anyopaque, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_cmdbuf_begin(null, 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_encoder_end(?*anyopaque) void;\npub fn f() void { qs_encoder_end(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_device_default() ?*anyopaque;\npub fn f() ?*anyopaque { return qs_device_default(); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_device_release(?*anyopaque) void;\npub fn f() void { qs_device_release(null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_device_info(?*anyopaque, ?*anyopaque) c_int;\npub fn f() c_int { return qs_device_info(null, null); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_device_arch_name(?*anyopaque, [*]u8, usize) c_int;\npub fn f() c_int { return qs_device_arch_name(null, undefined, 0); }\n" },
            .{ .path = "packages/quicksilver-core/device.zig", .src = "extern \"c\" fn qs_device_supports_residency_sets(?*anyopaque) c_int;\npub fn f() c_int { return qs_device_supports_residency_sets(null); }\n" },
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
        var r_ok = try zc.checkSource(a, "packages/quicksilver-core/backend/metal.zig", bad_c, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PLG-METAL-C"));
    }
}

test "PLG-COPYIN (#896): bans direct field access and deref on plugin ABI pointers outside copyIn" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const a = std.testing.allocator;

    var copyin_row: ?zc.Row = null;
    for (rows) |r| {
        if (std.mem.eql(u8, r.id, "PLG-COPYIN")) {
            copyin_row = r;
            break;
        }
    }
    const row_full = copyin_row orelse return error.TestUnexpectedResult;
    var row_test = row_full;
    row_test.owners = &.{.{ .path = "packages/fsopen/src/plugin_boundary.zig" }};
    const single = [_]zc.Row{row_test};

    // Every reviewed copy-out hole (Q1..Q4, v1 table deref, ModelRegistry.register) fails PLG-COPYIN:
    const bad_cases = [_]struct { path: []const u8, src: []const u8 }{
        // Q1: RequestBridge.onEvent reads ev.kind in place
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn onEvent(ev: *const qe.Event) void { _ = ev.kind; }\n" },
        // Q2: defaultLog reads msg.level in place
        .{ .path = "packages/quickserve/src/engine_host.zig", .src = "pub fn defaultLog(msg: *const qe.LogMsg) void { _ = msg.level; }\n" },
        // Q3: V1SinkBridge.onEvent reads ev1.size in place
        .{ .path = "packages/quickserve/src/engine_host.zig", .src = "pub fn onEvent(ev1: *const qe.v1.Event) void { _ = ev1.size; }\n" },
        // Q4: implRegisterOp unwraps optional and dereferences d.*
        .{ .path = "packages/quicksilver-core/c_abi.zig", .src = "pub fn implRegisterOp(desc: ?*const ext.QsOpDesc) void { const d = desc orelse return; _ = d.*; }\n" },
        // Nit 1: local typed pointer raw_v1.*
        .{ .path = "packages/quickserve/src/engine_host.zig", .src = "pub fn open(sym: *anyopaque) void { const raw_v1: *const qe.v1.Engine = @ptrCast(@alignCast(sym)); _ = raw_v1.*; }\n" },
        // Nit 6: ModelRegistry.register reads vt.validate() before copyIn
        .{ .path = "packages/quickengine/src/model_vtable.zig", .src = "pub const ModelRegistry = struct { pub fn register(vt: *const QsModelVtable) void { _ = vt.validate(); } };\n" },
        // Optional payload capture + @field bypasses
        .{ .path = "packages/quicksilver-core/c_abi.zig", .src = "pub fn f(desc: ?*const ext.QsOpDesc) void { if (desc) |d| _ = d.struct_size; }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(ev: *const qe.Event) void { _ = @field(ev, \"kind\"); }\n" },
        // B3-B: @as / @ptrCast on untyped var decl and inline expression
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(raw_ev: *const anyopaque) void { const p = @as(*const qe.Event, @ptrCast(raw_ev)); _ = p.kind; }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(raw_ev: *const anyopaque) void { _ = @as(*const qe.Event, @ptrCast(raw_ev)).kind; }\n" },
        // B3-C: same-file type alias and pointer-type alias
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "const PlantEv = qe.Event;\npub fn f(e: *const PlantEv) void { _ = e.kind; }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "const PlantEvPtr = *const qe.Event;\npub fn f(e: PlantEvPtr) void { _ = e.kind; }\n" },
        // B3-D: same-file struct field holding *const qe.Event
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "const Holder = struct { p: *const qe.Event };\npub fn f(h: Holder) void { _ = h.p.kind; }\n" },
        // B3 captures: while, for (slice & tuple), and switch payload captures
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(ev: ?*const qe.Event) void { while (ev) |e| { _ = e.kind; break; } }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(evs: []const *const qe.Event) void { for (evs) |e| { _ = e.kind; } }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(ev: *const qe.Event) void { for (.{ev}) |e| { _ = e.kind; } }\n" },
        .{ .path = "packages/quickserve/src/stream_bridge.zig", .src = "pub fn f(ev: *const qe.Event) void { switch (ev) { else => |e| _ = e.kind } }\n" },
    };

    for (bad_cases) |bc| {
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", "pub fn copyIn() void {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, bc.path, bc.src, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expect(hasFindingId(&rep, "PLG-COPYIN"));
    }

    // Documented single-file AST limit: a struct field whose type is declared in another file
    // cannot be inferred without cross-file type resolution.
    {
        const cross_file = "pub fn f(h: ExternalHolder) void { _ = h.p.kind; }\n";
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", "pub fn copyIn() void {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickserve/src/stream_bridge.zig", cross_file, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // Passing control: passing raw_ev to pb.copyInExact and reading fields on the host copy passes.
    {
        const clean =
            \\pub fn onEvent(raw_ev: *const qe.Event) void {
            \\    const ev = pb.copyInExact(qe.Event, raw_ev) catch return;
            \\    _ = ev.kind;
            \\    _ = ev.verdict;
            \\}
            \\
        ;
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/plugin_boundary.zig", "pub fn copyIn() void {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickserve/src/stream_bridge.zig", clean, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
