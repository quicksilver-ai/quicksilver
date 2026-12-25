//! npm-style `scripts:` runner for `quickpack` (`qpk run <script> [-- args...]`).
//!
//! Automatically executes optional `pre<script>` and `post<script>` hooks and injects:
//! - `QUICKPACK_ROOT=<cwd>/.quickpack`
//! - `QUICKSILVER_BACKEND_PATH=<cwd>/.quickpack/backends[:existing]`
//! - `QPK_RUNTIME_LIB=<resolved_libquicksilver_path>` (omitted when no runtime is selected)
//! - `QPK_ENDPOINT=<active_endpoint>`
//! - `PATH=<cwd>/.quickpack/bin:<toolchain_dir>/bin:$PATH`
//! - `QPK_<KIND>_<UPPER_NAME>=<cwd>/.quickpack/<kind>/<name>` for every declared dependency that matches the active endpoint
//! - `QPK_ENTRY_<UPPER_NAME>_LIB` and `QPK_ENTRY_<UPPER_NAME>_SYMBOL` for every installed dependency matching the active endpoint with a resolvable entrypoint!

const std = @import("std");
const fsopen = @import("fsopen");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const runtime_mod = @import("runtime.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const resolution = @import("resolution.zig");
const target_context = @import("target_context.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

fn toEnvIdent(allocator: Allocator, name: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, name.len);
    for (name, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c)) std.ascii.toUpper(c) else '_';
    }
    return out;
}

fn runShellCommand(
    allocator: Allocator,
    io: std.Io,
    cmd: []const u8,
    extra_args: []const []const u8,
    env_map: *const std.process.Environ.Map,
) !u8 {
    var full_cmd: std.ArrayListUnmanaged(u8) = .empty;
    defer full_cmd.deinit(allocator);
    try full_cmd.appendSlice(allocator, cmd);
    for (extra_args) |arg| {
        try full_cmd.appendSlice(allocator, " '");
        for (arg) |ch| {
            if (ch == '\'') {
                try full_cmd.appendSlice(allocator, "'\\''");
            } else {
                try full_cmd.append(allocator, ch);
            }
        }
        try full_cmd.append(allocator, '\'');
    }

    var res = try tools.run(allocator, io, .runner_script, .{
        .build_cmd = full_cmd.items,
        .script_env = env_map,
    });
    defer res.deinit(allocator);
    return tools.statusToExitCode(res.status);
}

fn runBuildCommand(
    allocator: Allocator,
    io: std.Io,
    cmd: manifest.BuildCommandView,
    extra_args: []const []const u8,
    env_map: anytype,
) !u8 {
    switch (cmd) {
        .shell => |s| return runShellCommand(allocator, io, s, extra_args, env_map),
        .exec => |base_args| {
            var full_args: std.ArrayListUnmanaged([]const u8) = .empty;
            defer full_args.deinit(allocator);
            try full_args.ensureTotalCapacity(allocator, base_args.len + extra_args.len);
            full_args.appendSliceAssumeCapacity(base_args);
            full_args.appendSliceAssumeCapacity(extra_args);
            var res = try tools.run(allocator, io, .runner_argv, .{
                .build_argv = full_args.items,
                .script_env = env_map,
            });
            defer res.deinit(allocator);
            return tools.statusToExitCode(res.status);
        },
    }
}

/// Typed environment values resolved once at CLI startup via `qsenv` and forwarded to `runner`.
pub const RunEnv = struct {
    target: declaration.EnvInput = .{},
    home: runtime_mod.HomeEnv = .{},
    quicksilver_lib: ?[]const u8 = null,
    build_path: ?[]const u8 = null,
};

/// Runs `script_name` from `m.scripts` (with `pre<script_name>` and `post<script_name>` hooks).
pub fn runScript(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
) !u8 {
    return runScriptWithOverrides(allocator, io, base_env, run_env, m, script_name, extra_args, null, null);
}

const LockCheck = struct {
    manifest: *manifest.Manifest,
};

/// Runs `script_name` with a pre-resolved `TargetContext`,
/// enforcing `quickpack.lock`'s resolution fingerprint before executing any hook or script.
pub fn runScriptWithDeclaration(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    tc: *const target_context.TargetContext,
) !u8 {
    return runScriptImpl(
        allocator,
        io,
        base_env,
        run_env,
        m,
        script_name,
        extra_args,
        tc,
        .{ .manifest = m },
    );
}

const ScriptEnvMap = @typeInfo(@typeInfo(@FieldType(tools.Args, "script_env")).optional.child).pointer.child;

/// Runs local `qpk build` with a pre-resolved `TargetContext` (#1274), sharing the exact
/// `manifest.resolveBuildCommand` owner, `.quickpack` / `QPK_*` env injection, lockfile check,
/// and `prebuild` / `postbuild` hooks with `qpk run build`.
pub fn runBuildWithDeclaration(
    allocator: Allocator,
    io: std.Io,
    base_env: *const ScriptEnvMap,
    run_env: RunEnv,
    m_opt: ?*manifest.Manifest,
    extra_args: []const []const u8,
    tc: *const target_context.TargetContext,
) !u8 {
    return runScriptImpl(
        allocator,
        io,
        base_env,
        run_env,
        if (m_opt) |m| m else null,
        "build",
        extra_args,
        tc,
        if (m_opt) |m| .{ .manifest = m } else null,
    );
}

/// Runs `script_name` with optional explicit endpoint/device overrides injected into
/// the child process environment.
pub fn runScriptWithOverrides(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
) !u8 {
    var tc = try target_context.resolveTargetContext(allocator, io, run_env.target, m, explicit_endpoint, explicit_device);
    defer tc.deinit(allocator);
    return runScriptImpl(
        allocator,
        io,
        base_env,
        run_env,
        m,
        script_name,
        extra_args,
        &tc,
        null,
    );
}

fn runScriptImpl(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m_opt: ?*const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    tc: *const target_context.TargetContext,
    lock_check: ?LockCheck,
) !u8 {
    const is_build = std.mem.eql(u8, script_name, "build");
    const triple = tc.triple();
    const main_cmd: manifest.BuildCommandView = if (is_build) blk_b: {
        const has_build_zig = (try fsopen.statOptional(
            allocator,
            fsopen.CWD,
            "build.zig",
            .{ .source = .project, .max_bytes = 0 },
            .file,
        )) != null;
        break :blk_b manifest.resolveBuildCommand(.{
            .mode = .local,
            .pkg = m_opt,
            .endpoint = triple.backend,
            .target_os = triple.os,
            .has_build_zig = has_build_zig,
        }) orelse return error.NoBuildDefined;
    } else blk_s: {
        const m = m_opt orelse return error.ScriptNotFound;
        break :blk_s .{ .shell = m.findScript(script_name) orelse return error.ScriptNotFound };
    };

    // Read-only generation check (waits out any live writer under LOCK_SH, fails closed
    // on crashed pending/journal). Held while reading lockfile and store, then released
    // strictly BEFORE spawning any script/build child so child `qpk install` cannot deadlock.
    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var env = try base_env.clone(allocator);
    defer env.deinit();

    // D3a: strip inherited parent runner outputs listed in QPK_OUTPUT_KEYS immediately
    // after env clone (before PATH or anything else is read), plus unconditional
    // QPK_RUNTIME_LIB strip (D5).
    try declaration.stripInheritedOutputs(allocator, &env);
    _ = env.swapRemove(declaration.QPK_RUNTIME_LIB_VAR);

    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);

    const qp_root = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cwd_path, manifest.STORE_DIR });
    defer allocator.free(qp_root);
    try env.put(declaration.QUICKPACK_ROOT_VAR, qp_root);

    const backend_dir = try std.fmt.allocPrint(allocator, "{s}/backends", .{qp_root});
    defer allocator.free(backend_dir);
    if (env.get(declaration.QUICKSILVER_BACKEND_PATH_VAR)) |prev| {
        const merged = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ backend_dir, prev });
        defer allocator.free(merged);
        try env.put(declaration.QUICKSILVER_BACKEND_PATH_VAR, merged);
    } else {
        try env.put(declaration.QUICKSILVER_BACKEND_PATH_VAR, backend_dir);
    }

    var invalid_cand: ?[]u8 = null;
    defer if (invalid_cand) |c| allocator.free(c);
    var rt_sel_opt = runtime_mod.resolve(allocator, io, .{
        .quicksilver_lib = run_env.quicksilver_lib,
        .home = run_env.home,
        .cwd = cwd_path,
    }, &invalid_cand) catch |err| {
        if (runtime_mod.InvalidReason.fromError(err)) |reason| {
            std.debug.print("qpk run: invalid runtime '{s}': {s}\n", .{ invalid_cand orelse "<runtime>", reason.describe() });
            return error.InvalidRuntime;
        }
        return err;
    };
    defer if (rt_sel_opt) |*s| s.deinit(allocator);

    var rt_bin_dir: ?[]const u8 = null;
    if (rt_sel_opt) |sel| {
        try env.put(declaration.QPK_RUNTIME_LIB_VAR, sel.lib_path);
        rt_bin_dir = sel.bin_dir;
    }

    const local_bin = try std.fmt.allocPrint(allocator, "{s}/bin", .{qp_root});
    defer allocator.free(local_bin);
    const old_path = run_env.build_path orelse (env.get("PATH") orelse "/usr/bin:/bin");
    const new_path = if (rt_bin_dir) |bdir|
        try std.fmt.allocPrint(allocator, "{s}:{s}:{s}", .{ local_bin, bdir, old_path })
    else
        try std.fmt.allocPrint(allocator, "{s}:{s}", .{ local_bin, old_path });
    defer allocator.free(new_path);
    try env.put("PATH", new_path);

    const active_endpoint = triple.backend;
    try env.put(declaration.OUTPUT_ENDPOINT_VAR, active_endpoint);

    // Export the user's declaration losslessly (and QPK_DEVICE_ID + QPK_TARGET_OS/ARCH
    // in child env only when a device was declared so nested qpk keeps the same target).
    try tc.decl.exportTo(
        allocator,
        &env,
        tc.probe.device_id orelse tc.probe.device,
        if (tc.decl.device != .none) .{ .os = triple.os, .arch = triple.arch } else null,
    );

    var output_keys: declaration.OutputKeys = .{};
    defer output_keys.deinit(allocator);

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.run));
    defer lf.deinit();
    const triple_key = try triple.formatKeyAlloc(allocator);
    defer allocator.free(triple_key);

    var opened_dep_store = try store.Store.openOptional(allocator, ".", .live);
    defer opened_dep_store.deinit(allocator);
    const dep_store_opt: ?*const store.Store = switch (opened_dep_store) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk run: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk run: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    const deps_slice: []const manifest.DepSpec = if (m_opt) |m| m.deps.items else &.{};
    for (deps_slice) |*d| {
        // Dependencies excluded by `endpoints:` are not installed for this backend,
        // so their env vars and entrypoints must not be exported either.
        if (!d.matchesEndpoint(active_endpoint)) continue;
        const up = try toEnvIdent(allocator, d.name);
        defer allocator.free(up);
        const key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ d.kind.envPrefix(), up });
        defer allocator.free(key);
        const rel = try store.lockInstallPath(allocator, d.kind, d.name);
        defer allocator.free(rel);
        const abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cwd_path, rel });
        defer allocator.free(abs);
        try env.put(key, abs);
        try output_keys.record(allocator, key);

        var opened_pkg_opt: ?store.Opened(store.Dir) = if (dep_store_opt) |s| try s.openPackage(d.kind, d.name) else null;
        defer if (opened_pkg_opt) |*op| op.deinit(allocator);
        const pkg_opt: ?*const store.Dir = if (opened_pkg_opt) |*op| switch (op.*) {
            .ok => |*pkg| pkg,
            .missing => null,
            .wrong_type => |issue| {
                std.debug.print("qpk run: package folder for '{s}' {s} ({s})\n", .{ d.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk run: package folder for '{s}' {s} ({s})\n", .{ d.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        } else null;
        const adapter_kind = dep_manifest.adapterKindForEntry(&lf, triple_key, d, d.name);
        const ep_opt = dep_manifest.loadDepEntrypoint(
            allocator,
            io,
            d,
            pkg_opt,
            active_endpoint,
            triple.os,
            adapter_kind,
        ) catch |err| {
            if (pkg_opt) |pkg| {
                if (err == error.IoFailed) {
                    std.debug.print("qpk run: package '{s}' ({s}) is not readable\n", .{ d.name, pkg.path });
                } else if (err == error.PathEscape) {
                    std.debug.print("qpk run: package '{s}' ({s}) is a symlink or wrong type\n", .{ d.name, pkg.path });
                }
            }
            return err;
        };
        if (ep_opt) |ep_val| {
            var ep = ep_val;
            defer ep.deinit(allocator);
            const lib_key = try std.fmt.allocPrint(allocator, "QPK_ENTRY_{s}_LIB", .{up});
            defer allocator.free(lib_key);
            const lib_abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ abs, ep.library });
            defer allocator.free(lib_abs);
            try env.put(lib_key, lib_abs);
            try output_keys.record(allocator, lib_key);

            if (ep.symbol) |sym| {
                const sym_key = try std.fmt.allocPrint(allocator, "QPK_ENTRY_{s}_SYMBOL", .{up});
                defer allocator.free(sym_key);
                try env.put(sym_key, sym);
                try output_keys.record(allocator, sym_key);
            }
        }
    }

    try output_keys.writeTo(allocator, &env);

    if (lock_check) |lc| {
        if (lf.sections.items.len > 0 or lf.entries.items.len > 0 or lf.resolution != null) {
            const fm = try resolution.checkFingerprint(
                &lf,
                lc.manifest,
                triple,
                null,
                "qpk run",
            );
            // Fresh checkout check (#822 F4): when the lockfile has this machine's section and its
            // fingerprint matches, verify every locked package in that section is present in
            // `.quickpack/`. If absent, fail closed directing the user to `qpk install --frozen`
            // (never `ResolutionDrift`).
            for (fm.section.entries.items) |*e| {
                const s = dep_store_opt orelse {
                    std.debug.print(
                        "qpk run: locked package '{s}' ({s}) is not installed in {s}; run `qpk install --frozen`\n",
                        .{ e.name, fm.section.key, manifest.STORE_DIR },
                    );
                    return error.NotInstalled;
                };
                var opened_pkg = try s.openPackage(e.kind, e.name);
                defer opened_pkg.deinit(allocator);
                switch (opened_pkg) {
                    .ok => {},
                    .missing => {
                        std.debug.print(
                            "qpk run: locked package '{s}' ({s}) is not installed in {s}; run `qpk install --frozen`\n",
                            .{ e.name, fm.section.key, manifest.STORE_DIR },
                        );
                        return error.NotInstalled;
                    },
                    .wrong_type => |issue| {
                        std.debug.print("qpk run: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.PathEscape;
                    },
                    .unreadable => |issue| {
                        std.debug.print("qpk run: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.IoFailed;
                    },
                }
            }
        }
    }
    // Release LOCK_SH BEFORE spawning `pre<script>`, `<script>`, or `post<script>` (#1522).
    gen.releaseLock();

    // Run optional `pre<script>` hook.
    const pre_name = try std.fmt.allocPrint(allocator, "pre{s}", .{script_name});
    defer allocator.free(pre_name);
    if (m_opt) |m| {
        if (m.findScript(pre_name)) |pre_cmd| {
            std.debug.print("qpk> [{s}] {s}\n", .{ pre_name, pre_cmd });
            const pre_rc = try runShellCommand(allocator, io, pre_cmd, &.{}, &env);
            if (pre_rc != 0) return pre_rc;
        }
    }

    var disp_aw: std.Io.Writer.Allocating = .init(allocator);
    defer disp_aw.deinit();
    try main_cmd.writeDisplay(&disp_aw.writer);
    std.debug.print("qpk> [{s}] {s}\n", .{ script_name, disp_aw.written() });
    const rc = try runBuildCommand(allocator, io, main_cmd, extra_args, &env);
    if (rc != 0) return rc;

    // Run optional `post<script>` hook.
    const post_name = try std.fmt.allocPrint(allocator, "post{s}", .{script_name});
    defer allocator.free(post_name);
    if (m_opt) |m| {
        if (m.findScript(post_name)) |post_cmd| {
            std.debug.print("qpk> [{s}] {s}\n", .{ post_name, post_cmd });
            const post_rc = try runShellCommand(allocator, io, post_cmd, &.{}, &env);
            if (post_rc != 0) return post_rc;
        }
    }

    return 0;
}

test "error-path: runBuildCommand, runBuildWithDeclaration" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var env_map = ScriptEnvMap.init(gpa);
    defer env_map.deinit();
    try env_map.put("PATH", "/usr/bin:/bin");

    // Non-existent executable fails closed via ToolNotFound.
    try std.testing.expectError(
        tools.Error.ToolNotFound,
        runBuildCommand(gpa, io, .{ .exec = &.{"qpk-nonexistent-build-tool-xyz"} }, &.{}, &env_map),
    );

    // Run `runBuildWithDeclaration` with an explicit argv build_script so it executes without touching repo build.zig.
    var m = try manifest.Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: build-demo
        \\scripts:
        \\  build: ["/bin/sh", "-c", "true"]
        \\
    );
    defer m.deinit();
    var tc = try target_context.resolveTargetContext(gpa, io, .{}, &m, "cpu", null);
    defer tc.deinit(gpa);
    const runs = try qsgate.run(struct {
        fn runBoth(
            a: Allocator,
            io_h: std.Io,
            env: *const ScriptEnvMap,
            man: *manifest.Manifest,
            tctx: *const target_context.TargetContext,
        ) !void {
            const rc = try runBuildCommand(a, io_h, .{ .exec = &.{ "/bin/sh", "-c", "true" } }, &.{}, env);
            try std.testing.expectEqual(@as(u8, 0), rc);
            const brc = try runBuildWithDeclaration(a, io_h, env, .{}, man, &.{}, tctx);
            try std.testing.expectEqual(@as(u8, 0), brc);
        }
    }.runBoth, .{ io, &env_map, &m, &tc });
    try std.testing.expect(runs >= 2);
}
