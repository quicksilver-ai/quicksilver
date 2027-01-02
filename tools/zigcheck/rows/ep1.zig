// SPDX-License-Identifier: Apache-2.0
//! Row family `ep1` (EP-1-quickpack, EP-1-qsyaml, EP-1-quickdevice, EP-1-quickformats, EP-1-quicktok, EP-1-quickserve, EP-1-groups, EP-1-zigcheck) and its tests.

const ep1_uncovered = @import("../ep1_uncovered.zig");
const root = @import("../root.zig");
const Row = root.Row;

// Only the folders that `test_roots` compile: this rule asks whether those tests reach each error path.
pub const rows = [_]Row{
    .{
        .id = "EP-1-quickpack",
        .added_by = "#962",
        .scope = &.{"packages/quickpack/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "quickpack",
                .test_roots = &.{
                    "packages/quickpack/src/tests.zig",
                    "packages/quickpack/src/lookup.zig",
                },
                .test_support = &.{
                    "packages/quickpack/src/tests.zig",
                    "packages/quickpack/src/store_tests.zig",
                    "packages/quickpack/src/golden_tests.zig",
                    "packages/quickpack/src/tools_tests.zig",
                    "packages/quickpack/src/git_meta_tests.zig",
                    "packages/quickpack/src/patcher_table_test.zig",
                    "packages/quickpack/src/patcher_cases.zig",
                },
                .uncovered = &ep1_uncovered.quickpack,
            },
        },
    },
    .{
        .id = "EP-1-qsyaml",
        .added_by = "#962",
        .scope = &.{"packages/qsyaml/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "qsyaml",
                .test_roots = &.{
                    "packages/qsyaml/src/qsyaml.zig",
                    "packages/qsyaml/src/tests.zig",
                    "packages/qsyaml/src/doc_parity_test.zig",
                    "packages/qsyaml/src/json_cli.zig",
                },
                .test_support = &.{
                    "packages/qsyaml/src/tests.zig",
                    "packages/qsyaml/src/doc_parity_test.zig",
                },
                .uncovered = &ep1_uncovered.qsyaml,
            },
        },
    },
    .{
        .id = "EP-1-quickdevice",
        .added_by = "#962",
        .scope = &.{"packages/quickdevice/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "quickdevice",
                .test_roots = &.{
                    "packages/quickdevice/src/root.zig",
                    "packages/quickdevice/src/tests.zig",
                    "packages/quickdevice/src/cabi_error.zig",
                    "packages/quickdevice/src/devmatch.zig",
                    "packages/quickdevice/src/objc_pool.zig",
                    "packages/quickdevice/src/observe.zig",
                    "packages/quickdevice/src/capability.zig",
                },
                .test_support = &.{
                    "packages/quickdevice/src/tests.zig",
                    "packages/quickdevice/src/device_file_tests.zig",
                },
                .uncovered = &ep1_uncovered.quickdevice,
            },
        },
    },
    .{
        .id = "EP-1-quickformats",
        .added_by = "#962",
        .scope = &.{"packages/quickformats/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "quickformats",
                .test_roots = &.{
                    "packages/quickformats/src/root.zig",
                    "packages/quickformats/src/tests.zig",
                    "packages/quickformats/src/containers_test.zig",
                },
                .test_support = &.{
                    "packages/quickformats/src/tests.zig",
                    "packages/quickformats/src/containers_test.zig",
                    "packages/quickformats/src/codec_edge_red_tests.zig",
                },
                .uncovered = &ep1_uncovered.quickformats,
            },
        },
    },
    .{
        .id = "EP-1-quicktok",
        .added_by = "#1912",
        .scope = &.{"packages/quicktok/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "quicktok",
                .test_roots = &.{
                    "packages/quicktok/src/root.zig",
                    "packages/quicktok/src/tests.zig",
                    "packages/quicktok/src/golden_tests.zig",
                },
                .test_support = &.{
                    "packages/quicktok/src/tests.zig",
                    "packages/quicktok/src/golden_tests.zig",
                },
                .uncovered = &ep1_uncovered.quicktok,
            },
        },
    },
    .{
        .id = "EP-1-quickserve",
        .added_by = "#1912",
        .scope = &.{"packages/quickserve/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "quickserve",
                .test_roots = &.{
                    "packages/quickserve/src/root.zig",
                    "packages/quickserve/src/tests.zig",
                    "packages/quickserve/src/quicktok_tests.zig",
                },
                .test_support = &.{
                    "packages/quickserve/src/tests.zig",
                    "packages/quickserve/src/quicktok_tests.zig",
                    "packages/quickserve/src/recipe_tests.zig",
                    "packages/quickserve/src/bench_tests.zig",
                    "packages/quickserve/src/engine_options_tests.zig",
                    "packages/quickserve/src/kl_eval_tests.zig",
                },
                .uncovered = &ep1_uncovered.quickserve,
            },
        },
    },
    .{
        .id = "EP-1-groups",
        .added_by = "#962",
        .scope = &.{
            "packages/quickgroup-fusion/src/",
            "packages/quickgroup-catalog/src/fusion_gen_main.zig",
            "tools/fusion_zero_overhead_check.zig",
        },
        .rule = .{
            .error_path_coverage = .{
                .package_name = "groups_codegen",
                .test_roots = &.{
                    "packages/quickgroup-fusion/src/root.zig",
                    "packages/quickgroup-catalog/src/fusion_gen_main.zig",
                    "tools/fusion_zero_overhead_check.zig",
                },
                .test_support = &.{},
                .uncovered = &ep1_uncovered.groups_codegen,
            },
        },
    },
    .{
        .id = "EP-1-zigcheck",
        .added_by = "#962",
        .scope = &.{"tools/zigcheck/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "zigcheck",
                .test_roots = &.{"tools/zigcheck/tests.zig"},
                .test_support = &.{"tools/zigcheck/tests.zig"},
                .uncovered = &ep1_uncovered.zigcheck,
            },
        },
    },
};

test "EP-1 trigger: allocator param, self-field allocator, nested folding, and non-triggers" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const runEp1MultiFile = th.runEp1MultiFile;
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
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const runEp1MultiFile = th.runEp1MultiFile;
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
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const hasFindingId = th.hasFindingId;
    const runEp1MultiFile = th.runEp1MultiFile;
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
    const std = @import("std");
    // Shrink-only exact pins for the eight EP-1 package uncovered lists (#962).
    // Covering, deleting, or de-triggering a unit triggers ZC-STALE until its entry is removed
    // from `ep1_uncovered.zig` and the pin below is lowered by 1.
    try std.testing.expectEqual(@as(usize, 252), ep1_uncovered.quickpack.len);
    try std.testing.expectEqual(@as(usize, 31), ep1_uncovered.qsyaml.len);
    try std.testing.expectEqual(@as(usize, 119), ep1_uncovered.quickdevice.len);
    try std.testing.expectEqual(@as(usize, 52), ep1_uncovered.quickformats.len);
    try std.testing.expectEqual(@as(usize, 70), ep1_uncovered.quicktok.len);
    try std.testing.expectEqual(@as(usize, 111), ep1_uncovered.quickserve.len);
    try std.testing.expectEqual(@as(usize, 27), ep1_uncovered.groups_codegen.len);
    try std.testing.expectEqual(@as(usize, 58), ep1_uncovered.zigcheck.len);
}
