//! Standalone consumer fixture proving Quicksilver's exported modules (`dep.module("quicksilver")`
//! and every named module exported by `quicksilverModules`) compile cleanly both as a local path
//! dependency and as a `.paths`-filtered hash package, and that `createModule` remains deleted.
const std = @import("std");
const qs_build = @import("quicksilver");

comptime {
    if (@hasDecl(qs_build, "createModule")) {
        @compileError("quicksilver build.zig must not re-introduce createModule");
    }
}

/// Exported modules that share their files with another one, so no program can take both. Each is compiled in
/// an object of its own. `quickengine_abi` shares them with `quickengine`.
const ALONE = [_][]const u8{"quickengine_abi"};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile = b.option(bool, "precompile-metal", "Forward precompile-metal to quicksilver dependency");
    const quicktok_dir = b.option([]const u8, "quicktok-mlx-serve-dir", "Optional materialized mlx_serve_text adapter dir");

    const qs_dep = if (precompile) |pc|
        (if (quicktok_dir) |qd|
            b.dependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = pc,
                .@"quicktok-mlx-serve-dir" = qd,
            })
        else
            b.dependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = pc,
            }))
    else
        (if (quicktok_dir) |qd|
            b.dependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"quicktok-mlx-serve-dir" = qd,
            })
        else
            b.dependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
            }));

    // Dynamically import every module exported by `quicksilver` (`qs_dep.builder.modules`)
    // so this fixture owns no hand-maintained export list and proves every exported module's
    // backing paths are present in root `build.zig.zon` `.paths` (#905 E2).
    const wf = b.addWriteFiles();
    var all_exports_src: std.ArrayList(u8) = .empty;
    all_exports_src.appendSlice(
        b.allocator,
        "// Auto-generated from qs_dep.builder.modules to force compile-time resolution of every exported module.\n",
    ) catch @panic("OOM");

    const mod = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const all_exports_mod = b.createModule(.{
        .root_source_file = wf.add("all_exports_placeholder.zig", ""),
        .target = target,
        .optimize = optimize,
    });

    var export_names: std.ArrayList([]const u8) = .empty;
    var mod_it = qs_dep.builder.modules.iterator();
    while (mod_it.next()) |kv| {
        export_names.append(b.allocator, kv.key_ptr.*) catch @panic("OOM");
    }
    std.mem.sort([]const u8, export_names.items, {}, struct {
        fn less(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.less);

    const min_exports: usize = 20;
    if (export_names.items.len < min_exports) {
        std.debug.panic(
            "consumer fixture expected at least {d} exported quicksilver modules, found {d}",
            .{ min_exports, export_names.items.len },
        );
    }
    var alone_count: usize = 0;
    names: for (export_names.items) |name| {
        const exp_mod = qs_dep.builder.modules.get(name).?;
        const import_line = b.fmt("comptime {{ _ = @import(\"{s}\"); }}\n", .{name});
        for (ALONE) |alone_name| {
            if (!std.mem.eql(u8, name, alone_name)) continue;
            const alone_mod = b.createModule(.{
                .root_source_file = wf.add(b.fmt("alone_{s}.zig", .{name}), import_line),
                .target = target,
                .optimize = optimize,
            });
            alone_mod.addImport(name, exp_mod);
            const alone_obj = b.addObject(.{
                .name = b.fmt("quicksilver-consumer-{s}", .{name}),
                .root_module = alone_mod,
            });
            b.getInstallStep().dependOn(&alone_obj.step);
            alone_count += 1;
            continue :names;
        }
        mod.addImport(name, exp_mod);
        all_exports_mod.addImport(name, exp_mod);
        all_exports_src.appendSlice(b.allocator, import_line) catch @panic("OOM");
    }
    if (alone_count != ALONE.len) {
        std.debug.panic("consumer fixture found {d} of the {d} modules in ALONE", .{ alone_count, ALONE.len });
    }
    all_exports_mod.root_source_file = wf.add("all_exports.zig", all_exports_src.items);
    mod.addImport("all_exports", all_exports_mod);
    const consumer_opts = b.addOptions();
    consumer_opts.addOption(usize, "exported_module_count", export_names.items.len);
    mod.addOptions("consumer_opts", consumer_opts);

    const obj = b.addObject(.{
        .name = "quicksilver-consumer-fixture",
        .root_module = mod,
    });
    b.getInstallStep().dependOn(&obj.step);

    const consumer_tests = b.addTest(.{
        .name = "consumer-precompile-test",
        .root_module = mod,
    });
    const test_step = b.step("test", "Run consumer precompiled metallib verification tests");
    test_step.dependOn(&b.addRunArtifact(consumer_tests).step);

    const audit = qs_build.addGraphAuditStep(b, qs_dep, .{});
    b.getInstallStep().dependOn(audit);
}
