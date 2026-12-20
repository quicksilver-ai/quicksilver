//! npm-style `scripts:` runner for `quickpack` (`qpk run <script> [-- args...]`).
//!
//! Automatically executes optional `pre<script>` and `post<script>` hooks and injects:
//! - `QUICKPACK_ROOT=<cwd>/.quickpack`
//! - `QUICKSILVER_BACKEND_PATH=<cwd>/.quickpack/backends[:existing]`
//! - `QUICKSILVER_HOME=<toolchain_dir>`
//! - `QPK_ENDPOINT=<active_endpoint>`
//! - `PATH=<cwd>/.quickpack/bin:<toolchain_dir>/bin:$PATH`
//! - `QPK_<KIND>_<UPPER_NAME>=<cwd>/.quickpack/<kind>/<name>` for every declared dependency that matches the active endpoint
//! - `QPK_ENTRY_<UPPER_NAME>_LIB` and `QPK_ENTRY_<UPPER_NAME>_SYMBOL` for every installed dependency matching the active endpoint with a resolvable entrypoint!

const std = @import("std");
const quickdevice = @import("quickdevice");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const runtime_mod = @import("runtime.zig");
const recipe = @import("recipe.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const patchsrc = @import("patchsrc.zig");
const resolution = @import("resolution.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const NaxObserver = *const fn (Allocator) anyerror!bool;

fn defaultNaxObserver(allocator: Allocator) anyerror!bool {
    const root = @import("root");
    if (@hasDecl(root, "observeNax")) {
        if (try root.observeNax(allocator)) |stubbed| return stubbed;
    }
    return quickdevice.observeHostNax(allocator);
}

pub fn isTruthySettingValue(raw: []const u8) bool {
    const v = std.mem.trim(u8, raw, " \t\r\n");
    if (v.len == 0) return false;
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.ascii.eqlIgnoreCase(v, "false")) return false;
    if (std.ascii.eqlIgnoreCase(v, "no")) return false;
    if (std.ascii.eqlIgnoreCase(v, "off")) return false;
    return true;
}

/// Returns true iff a matched recipe attempts to export a truthy `QPK_SETTING_NAX`
/// via `settings.nax` or `env.QPK_SETTING_NAX`.
pub fn recipeRequestsNax(
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
) bool {
    if (recipe_settings) |smap| {
        var sit = smap.iterator();
        while (sit.next()) |kv| {
            if (std.ascii.eqlIgnoreCase(kv.key_ptr.*, "nax") and isTruthySettingValue(kv.value_ptr.*)) {
                return true;
            }
        }
    }
    if (recipe_env) |rmap| {
        var eit = rmap.iterator();
        while (eit.next()) |kv| {
            if (std.ascii.eqlIgnoreCase(kv.key_ptr.*, "QPK_SETTING_NAX") and isTruthySettingValue(kv.value_ptr.*)) {
                return true;
            }
        }
    }
    return false;
}

/// Runtime export gate (#340): exporting an enabling `QPK_SETTING_NAX` into a child
/// process requires observed host hardware provenance from `quickdevice.observeHostNax`.
/// Declared `--device` files and environment variables cannot enable runtime NAX.
pub fn validateRuntimeNaxExport(
    nax_observed: bool,
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
) error{UnobservedHardwareFeature}!void {
    if (nax_observed) return;
    if (recipe_settings) |smap| {
        var sit = smap.iterator();
        while (sit.next()) |kv| {
            if (std.ascii.eqlIgnoreCase(kv.key_ptr.*, "nax") and isTruthySettingValue(kv.value_ptr.*)) {
                std.debug.print(
                    "qpk: refusing to export QPK_SETTING_NAX={s} without observed host NAX hardware provenance (quickdevice.probeHost did not observe Apple10/Metal 4/NAX; declared --device files and environment variables cannot enable runtime NAX)\n",
                    .{kv.value_ptr.*},
                );
                return error.UnobservedHardwareFeature;
            }
        }
    }
    if (recipe_env) |rmap| {
        var eit = rmap.iterator();
        while (eit.next()) |kv| {
            if (std.ascii.eqlIgnoreCase(kv.key_ptr.*, "QPK_SETTING_NAX") and isTruthySettingValue(kv.value_ptr.*)) {
                std.debug.print(
                    "qpk: refusing to export QPK_SETTING_NAX={s} without observed host NAX hardware provenance (quickdevice.probeHost did not observe Apple10/Metal 4/NAX; declared --device files and environment variables cannot enable runtime NAX)\n",
                    .{kv.value_ptr.*},
                );
                return error.UnobservedHardwareFeature;
            }
        }
    }
}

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

/// Typed environment values resolved once at CLI startup via `qsenv` and forwarded to `runner`.
pub const RunEnv = struct {
    target: recipe.TargetEnv = .{},
    home: runtime_mod.HomeEnv = .{},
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
    return runScriptWithOverrides(allocator, io, base_env, run_env, m, script_name, extra_args, null, null, null, null);
}

const LockCheck = struct {
    manifest: *manifest.Manifest,
    recipe_digests: []const [64]u8,
    recipe_dirs: []const patchsrc.RecipeDirEntry,
};

/// Runs `script_name` with a pre-classified `Declaration` and declared-only resolved target,
/// enforcing `quickpack.lock`'s resolution fingerprint before executing any hook or script.
pub fn runScriptWithDeclaration(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    decl: *const declaration.Declaration,
    target: *const recipe.OwnedHostProbe,
    recipe_digests: []const [64]u8,
    recipe_dirs: []const patchsrc.RecipeDirEntry,
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
) !u8 {
    return runScriptImpl(
        allocator,
        io,
        base_env,
        run_env,
        m,
        script_name,
        extra_args,
        decl,
        target,
        recipe_env,
        recipe_settings,
        .{ .manifest = m, .recipe_digests = recipe_digests, .recipe_dirs = recipe_dirs },
        defaultNaxObserver,
    );
}

/// Runs `script_name` with optional external device recipe `env:` and `settings:` (`QPK_SETTING_<KEY>`)
/// plus optional explicit endpoint/device overrides injected into the child process environment.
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
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
) !u8 {
    return runScriptWithOverridesAndObserver(
        allocator,
        io,
        base_env,
        run_env,
        m,
        script_name,
        extra_args,
        explicit_endpoint,
        explicit_device,
        recipe_env,
        recipe_settings,
        defaultNaxObserver,
    );
}

/// Runs `script_name` using an explicit `nax_observer` for the runtime NAX export gate.
/// The observer is called only when a matched recipe requests a truthy `QPK_SETTING_NAX`.
pub fn runScriptWithOverridesAndObserver(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
    nax_observer: NaxObserver,
) !u8 {
    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_endpoint,
        .device = explicit_device,
    }, run_env.target, cwd_path);
    defer decl.deinit(allocator);
    var target = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, run_env.home.home, m);
    defer target.deinit(allocator);
    return runScriptImpl(
        allocator,
        io,
        base_env,
        run_env,
        m,
        script_name,
        extra_args,
        &decl,
        &target,
        recipe_env,
        recipe_settings,
        null,
        nax_observer,
    );
}

fn runScriptImpl(
    allocator: Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    run_env: RunEnv,
    m: *const manifest.Manifest,
    script_name: []const u8,
    extra_args: []const []const u8,
    decl: *const declaration.Declaration,
    target: *const recipe.OwnedHostProbe,
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8),
    recipe_settings: ?*const std.StringArrayHashMapUnmanaged([]u8),
    lock_check: ?LockCheck,
    nax_observer: NaxObserver,
) !u8 {
    const main_cmd = m.findScript(script_name) orelse return error.ScriptNotFound;

    // Recover any interrupted journal and lease the active store inode while
    // holding the project reader lock across entrypoint resolution.
    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    var env = try base_env.clone(allocator);
    defer env.deinit();

    // D3a: strip inherited parent runner outputs listed in QPK_OUTPUT_KEYS immediately
    // after env clone (before PATH or anything else is read), beside #688's unconditional
    // QPK_SETTING_NAX strip.
    try declaration.stripInheritedOutputs(allocator, &env);
    _ = env.swapRemove("QPK_SETTING_NAX");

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

    const active_rt = runtime_mod.activeRuntimeDir(allocator, run_env.home) catch null;
    defer if (active_rt) |r| allocator.free(r);
    if (active_rt) |rt| {
        try env.put(declaration.QUICKSILVER_HOME_VAR, rt);
    }

    const local_bin = try std.fmt.allocPrint(allocator, "{s}/bin", .{qp_root});
    defer allocator.free(local_bin);
    const old_path = run_env.build_path orelse (env.get("PATH") orelse "/usr/bin:/bin");
    const new_path = if (active_rt) |rt|
        try std.fmt.allocPrint(allocator, "{s}:{s}/{s}:{s}", .{ local_bin, rt, runtime_mod.BIN_SUBDIR, old_path })
    else
        try std.fmt.allocPrint(allocator, "{s}:{s}", .{ local_bin, old_path });
    defer allocator.free(new_path);
    try env.put("PATH", new_path);

    const active_endpoint = target.endpoint;
    try env.put(declaration.OUTPUT_ENDPOINT_VAR, active_endpoint);

    // Export the user's declaration losslessly (and QPK_DEVICE_ID when a device was declared).
    try decl.exportTo(allocator, &env, target.device_id orelse target.device);

    // Invariant 3 (#340): qpk owns `QPK_SETTING_NAX`. Export only when a matched recipe
    // asks for NAX and the live host NAX observer confirms hardware provenance.
    if (recipeRequestsNax(recipe_env, recipe_settings)) {
        const nax_observed = try nax_observer(allocator);
        try validateRuntimeNaxExport(nax_observed, recipe_env, recipe_settings);
    }

    var output_keys: declaration.OutputKeys = .{};
    defer output_keys.deinit(allocator);

    // Export external recipe `env:` and `settings:` (`QPK_SETTING_<UPPER_KEY>`).
    if (recipe_env) |rmap| {
        var eit = rmap.iterator();
        while (eit.next()) |kv| {
            try env.put(kv.key_ptr.*, kv.value_ptr.*);
            try output_keys.record(allocator, kv.key_ptr.*);
        }
    }
    if (recipe_settings) |smap| {
        var sit = smap.iterator();
        while (sit.next()) |kv| {
            const up = try toEnvIdent(allocator, kv.key_ptr.*);
            defer allocator.free(up);
            const skey = try std.fmt.allocPrint(allocator, "QPK_SETTING_{s}", .{up});
            defer allocator.free(skey);
            try env.put(skey, kv.value_ptr.*);
            try output_keys.record(allocator, skey);
        }
    }

    var dep_store_opt = try store.Store.openOptional(allocator, ".", .live);
    defer if (dep_store_opt) |*s| s.close();
    for (m.deps.items) |*d| {
        // Dependencies excluded by the active endpoint or `target:` filter are not installed for it,
        // so their env vars and entrypoints must not be exported either.
        if (!d.matchesDevice(active_endpoint, &target.device_profile)) continue;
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

        var pkg_opt: ?store.Dir = null;
        defer if (pkg_opt) |*pkg| pkg.close();
        if (dep_store_opt) |*s| {
            pkg_opt = s.openPackage(d.kind, d.name) catch |err| switch (err) {
                error.NotInstalled => null,
                else => return err,
            };
        }
        const ep_opt = try dep_manifest.loadDepEntrypoint(
            allocator,
            io,
            d,
            if (pkg_opt) |*pkg| pkg else null,
            active_endpoint,
        );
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
        var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk run", true, "");
        defer lf.deinit();
        if (lf.isLegacy()) {
            std.debug.print("qpk run: legacy v{d} lockfile cannot be used; run `qpk lock` to migrate\n", .{lf.legacy_version.?});
            return error.LegacyLockfile;
        }
        if (lf.sections.items.len > 0 or lf.entries.items.len > 0 or lf.resolution != null) {
            const fm = try resolution.checkFingerprintWithRecipeDigests(
                &lf,
                lc.manifest,
                active_endpoint,
                &target.device_profile,
                null,
                lc.recipe_digests,
                lc.recipe_dirs,
                "qpk run",
            );
            // Fresh checkout check (#822 F4): when the lockfile has this machine's section and its
            // fingerprint matches, verify every locked package in that section is present in
            // `.quickpack/`. If absent, fail closed directing the user to `qpk install --frozen`
            // (never `ResolutionDrift`).
            for (fm.section.entries.items) |*e| {
                var pkg = (if (dep_store_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
                    error.NotInstalled => {
                        std.debug.print(
                            "qpk run: locked package '{s}' ({s}) is not installed in {s}; run `qpk install --frozen`\n",
                            .{ e.name, fm.section.key, manifest.STORE_DIR },
                        );
                        return error.NotInstalled;
                    },
                    else => return err,
                };
                pkg.close();
            }
        }
    }

    // Drop the project reader lock before spawning the child so installs and
    // GC can proceed, while keeping the store inode leased until exit.
    lease.releaseProject();

    // Run optional `pre<script>` hook.
    const pre_name = try std.fmt.allocPrint(allocator, "pre{s}", .{script_name});
    defer allocator.free(pre_name);
    if (m.findScript(pre_name)) |pre_cmd| {
        std.debug.print("qpk> [{s}] {s}\n", .{ pre_name, pre_cmd });
        const pre_rc = try runShellCommand(allocator, io, pre_cmd, &.{}, &env);
        if (pre_rc != 0) return pre_rc;
    }

    std.debug.print("qpk> [{s}] {s}\n", .{ script_name, main_cmd });
    const rc = try runShellCommand(allocator, io, main_cmd, extra_args, &env);
    if (rc != 0) return rc;

    // Run optional `post<script>` hook.
    const post_name = try std.fmt.allocPrint(allocator, "post{s}", .{script_name});
    defer allocator.free(post_name);
    if (m.findScript(post_name)) |post_cmd| {
        std.debug.print("qpk> [{s}] {s}\n", .{ post_name, post_cmd });
        const post_rc = try runShellCommand(allocator, io, post_cmd, &.{}, &env);
        if (post_rc != 0) return post_rc;
    }

    return 0;
}
