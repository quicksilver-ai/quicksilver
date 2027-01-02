// SPDX-License-Identifier: Apache-2.0
//! Row family `objc_pool` (OBJC-POOL-1, OBJC-POOL-2, OBJC-POOL-3) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Single-owner ObjC autorelease-pool call boundary (#906): every extern declaration or
        // `@extern` matching the Metal / quickdevice / objc runtime symbol prefixes (including
        // inside `test` blocks) must live inside the private raw containers owned by `objc_pool.Caller`.
        .id = "OBJC-POOL-1",
        .added_by = "objc-pool-906",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .extern_gate = .{
                .match_prefixes = &.{
                    "qs_metal_",
                    "qs_device_",
                    "qs_queue_",
                    "qs_buffer_",
                    "qs_library_",
                    "qs_precompiled_",
                    "qs_pipeline_",
                    "qs_shared_event_",
                    "qs_cmdbuf_",
                    "qs_encoder_",
                    "qd_",
                    "objc_",
                },
                .owner_rows = &.{
                    .{
                        .path = "packages/quicksilver-core/backend/metal.zig",
                        .decl = "c_raw",
                        .prefixes = &.{
                            "qs_metal_",
                            "qs_device_",
                            "qs_queue_",
                            "qs_buffer_",
                            "qs_library_",
                            "qs_precompiled_",
                            "qs_pipeline_",
                            "qs_shared_event_",
                            "qs_cmdbuf_",
                            "qs_encoder_",
                        },
                        .allow_pub = true,
                        .forbid_pub_container = true,
                    },
                    .{
                        .path = "packages/quicksilver-core/backend/metal.zig",
                        .decl = "c_raw_probes",
                        .prefixes = &.{
                            "qs_metal_",
                            "qs_device_",
                            "qs_queue_",
                            "qs_buffer_",
                            "qs_library_",
                            "qs_precompiled_",
                            "qs_pipeline_",
                            "qs_shared_event_",
                            "qs_cmdbuf_",
                            "qs_encoder_",
                        },
                        .allow_pub = true,
                        .forbid_pub_container = true,
                    },
                    .{
                        .path = "packages/quickdevice/src/observe.zig",
                        .decl = "c_ffi",
                        .prefixes = &.{"qd_"},
                        .allow_pub = true,
                        .forbid_pub_container = true,
                    },
                    .{
                        .path = "packages/quickdevice/src/objc_pool.zig",
                        .decl = "raw_pool",
                        .prefixes = &.{"objc_"},
                        .allow_pub = false,
                        .forbid_pub_container = true,
                    },
                },
            },
        },
    },
    .{
        // Single-owner ObjC autorelease-pool call boundary (#906): translate-c modules `qs_metal_c`
        // and `qd_observe_c` may only be used for types/constants (`Qs*`, `QS_*`, `Qd*`, `QD_*`)
        // and `@hasDecl`/`@typeInfo`, never for C function member access or alias escape.
        .id = "OBJC-POOL-2",
        .added_by = "objc-pool-906",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .import_member_gate = .{
                .import_modules = &.{ "qs_metal_c", "qd_observe_c" },
                .allowed_member_prefixes = &.{ "Qs", "QS_", "Qd", "QD_" },
            },
        },
    },
    .{
        // Single-owner ObjC autorelease-pool call boundary (#906): confine `c_raw`, `c_raw_probes`,
        // and `c_ffi` identifiers to their own declarations and `objc_pool.Caller` instantiations.
        .id = "OBJC-POOL-3",
        .added_by = "objc-pool-906",
        .scope = &.{ "packages/quicksilver-core/backend/metal.zig", "packages/quickdevice/src/observe.zig" },
        .owners = &.{
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "c_raw" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "c_raw_probes" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "C" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "CP" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "CP_measure" },
            .{ .path = "packages/quickdevice/src/observe.zig", .decl = "c_ffi" },
            .{ .path = "packages/quickdevice/src/observe.zig", .decl = "C" },
        },
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "c_raw" },
                    .{ .exact = "c_raw_probes" },
                    .{ .exact = "c_ffi" },
                },
            },
        },
    },
};

test "OBJC-POOL-1/2/3: extern prefix gate, translate-c alias gate, and raw container confinement (#906)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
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
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque;\n" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "pub const c_raw = struct { pub extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque; };\n" },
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
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/metal.zig", green_metal, &single, NO_ALLOW, &st, &rep);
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
            var rep = try zc.checkSource(a, "packages/quicksilver-core/backend/metal.zig", src, &single, NO_ALLOW);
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
        var rep = try zc.checkSource(a, "packages/quicksilver-core/backend/metal.zig", green_src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. OBJC-POOL-3: raw container identifiers confined to own decls and Caller instantiations.
    {
        const row = findLiveRow("OBJC-POOL-3") orelse return error.MissingObjcPool3Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "const c_raw = struct {};\npub fn f() void { _ = c_raw.qs_buffer_alloc; }\n" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "const c_raw = struct {};\ntest \"t\" { _ = c_raw.qs_buffer_alloc; }\n" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "const c_raw_probes = struct {};\npub fn f() void { _ = c_raw_probes.qs_metal_probe; }\n" },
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
            \\pub fn f() void { _ = C; _ = CP; _ = CP_measure; }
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
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/metal.zig", green_metal, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickdevice/src/observe.zig", green_obs, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
