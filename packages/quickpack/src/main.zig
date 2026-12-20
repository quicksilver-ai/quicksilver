//! `qpk` — Quickpack CLI for Quicksilver (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`,
//! per-endpoint `entrypoints:`, npm-style `scripts:`, `.quickpack/` local store, `quickpack.lock`,
//! and Quicksilver toolchain updates).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const qsenv = @import("qsenv");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const runner = @import("runner.zig");
const runtime_mod = @import("runtime.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const patchsrc = @import("patchsrc.zig");
const recipe = @import("recipe.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const activation = @import("activation.zig");
const publish_odb = @import("publish_odb.zig");
const tools = @import("tools.zig");
const cli_args = @import("cli_args.zig");
const graph = @import("graph.zig");
const patch_command = @import("patch_command.zig");
const gc_mod = @import("gc.zig");

const version = @import("version.zig");
const SKILL_MD = @embedFile("quickpack_skill");

const CliEnv = struct {
    cfg: qsenv.Config,
    raw_map: *const std.process.Environ.Map,

    fn targetEnv(self: CliEnv) declaration.EnvInput {
        return .{
            .endpoint = self.cfg.get(.endpoint),
            .device = self.cfg.get(.qpk_device),
            .device_file = self.cfg.get(.qpk_device_file),
            .recipes = self.cfg.get(.qpk_recipes),
            .home = self.cfg.get(.home),
        };
    }

    fn homeEnv(self: CliEnv) runtime_mod.HomeEnv {
        return .{
            .quickpack_home = self.cfg.get(.quickpack_home),
            .home = self.cfg.get(.home),
        };
    }

    fn buildPath(self: CliEnv) []const u8 {
        return self.cfg.get(.path);
    }

    fn runEnv(self: CliEnv) runner.RunEnv {
        return .{
            .target = self.targetEnv(),
            .home = self.homeEnv(),
            .build_path = self.buildPath(),
        };
    }

    fn toolEnv(self: CliEnv) tools.EnvLookup {
        return tools.EnvLookup.fromEnvironMapWithConfig(self.raw_map, self.cfg.get(.path), self.cfg.get(.hf_token));
    }
};

const Ctx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    cli_env: CliEnv,
};

const Handler = *const fn (*Ctx, *const cli_args.Parsed) anyerror!void;

const INIT_ENTRYPOINTS_COMMENT =
    \\
    \\# Optional per-endpoint module entrypoints (`qpk resolve [--endpoint <metal|cuda|cpu>]`):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libmybackend.dylib
    \\#     symbol: qs_backend_plugin_init
    \\#   metal:
    \\#     library: zig-out/lib/libmybackend.dylib
    \\#     symbol: qs_backend_plugin_init
    \\#     build: zig build -Doptimize=ReleaseFast
    \\
;

fn readManifest(allocator: std.mem.Allocator, io: std.Io) !manifest.Manifest {
    _ = io;
    const text = fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => {
            std.debug.print("qpk: '{s}' not found (run `qpk init` first)\n", .{manifest.MANIFEST_FILE});
            return error.ManifestNotFound;
        },
        else => {
            std.debug.print("qpk: failed to read '{s}': {s}\n", .{ manifest.MANIFEST_FILE, @errorName(err) });
            return err;
        },
    };
    defer allocator.free(text);
    return manifest.Manifest.parseFromYaml(allocator, text) catch |err| {
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk: AMD backends are excluded from this release\n", .{});
        } else if (err == error.InvalidSubdir) {
            std.debug.print("qpk: invalid monorepo 'subdir' path in '{s}' (traversal, absolute path, backslash, NUL, or .git rejected)\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidKind) {
            std.debug.print("qpk: backend:* shorthand in '{s}' requires kind: backend\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidVersion) {
            std.debug.print("qpk: invalid SemVer version range in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidAdapter) {
            std.debug.print("qpk: invalid package 'adapter:' configuration in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidLicensePolicy) {
            std.debug.print("qpk: invalid 'licenses:' policy in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidPatch) {
            std.debug.print("qpk: invalid 'patches:' entry in '{s}'\n", .{manifest.MANIFEST_FILE});
        } else if (err == error.InvalidLimits) {
            std.debug.print("qpk: invalid 'limits:' entry in '{s}' (expected positive integer 'entries' and/or 'bytes')\n", .{manifest.MANIFEST_FILE});
        }
        return err;
    };
}

const AppliedTarget = struct {
    probe: recipe.OwnedHostProbe,
    applied: recipe.AppliedRecipes,
    recipe_digests: [][64]u8,
    recipe_dirs: patchsrc.RecipeDirSet = .empty,

    pub fn deinit(self: *AppliedTarget, allocator: std.mem.Allocator) void {
        self.probe.deinit(allocator);
        self.applied.deinit();
        allocator.free(self.recipe_digests);
        self.recipe_dirs.deinit(allocator);
    }
};

const RecipeContext = struct {
    decl: declaration.Declaration,
    probe: recipe.OwnedHostProbe,
    applied: recipe.AppliedRecipes,
    recipe_digests: [][64]u8,
    recipe_dirs: patchsrc.RecipeDirSet = .empty,

    pub fn deinit(self: *RecipeContext, allocator: std.mem.Allocator) void {
        self.decl.deinit(allocator);
        self.probe.deinit(allocator);
        self.applied.deinit();
        allocator.free(self.recipe_digests);
        self.recipe_dirs.deinit(allocator);
    }
};

fn applyClassifiedDeclaration(
    allocator: std.mem.Allocator,
    io: std.Io,
    decl: *const declaration.Declaration,
    m: *manifest.Manifest,
    home_dir: ?[]const u8,
) !AppliedTarget {
    var probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, decl, home_dir, m);
    errdefer probe.deinit(allocator);

    var applied = recipe.AppliedRecipes.init(allocator);
    errdefer applied.deinit();
    try applied.applyProfile(probe.asProbe());

    var recipe_dirs: patchsrc.RecipeDirSet = .empty;
    errdefer recipe_dirs.deinit(allocator);

    const paths = decl.recipes.items;
    var loaded: std.ArrayListUnmanaged(recipe.Recipe) = .empty;
    defer {
        for (loaded.items) |*r| r.deinit();
        loaded.deinit(allocator);
    }
    var recipe_digests: std.ArrayListUnmanaged([64]u8) = .empty;
    errdefer recipe_digests.deinit(allocator);
    for (paths) |rp| {
        const res = recipe.Recipe.loadFromFileWithDigestIntoDirs(allocator, io, rp, &recipe_dirs) catch |err| {
            if (err == error.MissingTarget) {
                std.debug.print("qpk: failed to load recipe '{s}': MissingTarget (no target: section; inline target maps are not supported)\n", .{rp});
            } else {
                std.debug.print("qpk: failed to load recipe '{s}': {s}\n", .{ rp, @errorName(err) });
            }
            return err;
        };
        try loaded.append(allocator, res.recipe);
        try recipe_digests.append(allocator, res.sha256);
    }

    if (loaded.items.len > 0) {
        var refs: std.ArrayListUnmanaged(*const recipe.Recipe) = .empty;
        defer refs.deinit(allocator);
        for (loaded.items) |*r| try refs.append(allocator, r);

        const order = recipe.applyRecipeChain(allocator, m, refs.items, probe.asProbe(), &applied) catch |err| {
            switch (err) {
                // `applyRecipeChain` already reports the seal conflict for these.
                error.EmptyEntryName, error.DuplicateEntry, error.MissingFallback, error.FallbackCycle, error.ChildViolatesParent, error.AmbiguousOffChain, error.WildcardNotAllowed, error.EmptyValue, error.InvalidEnumValue, error.InvalidCount => {},
                else => std.debug.print("qpk: recipe apply failed: {s}\n", .{@errorName(err)}),
            }
            return err;
        };
        defer allocator.free(order);

        for (order) |ri| {
            const r = refs.items[ri];
            std.debug.print("qpk: applied recipe '{s}' ({s}) for endpoint={s}", .{
                r.name,
                paths[ri],
                probe.endpoint,
            });
            if (probe.device) |d| std.debug.print(", device={s}", .{d});
            std.debug.print("\n", .{});
        }
    }

    const owned_digests = try recipe_digests.toOwnedSlice(allocator);
    return .{
        .probe = probe,
        .applied = applied,
        .recipe_digests = owned_digests,
        .recipe_dirs = recipe_dirs,
    };
}

fn collectAndApplyRecipes(
    allocator: std.mem.Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m: *manifest.Manifest,
    cli_recipes: []const []const u8,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !RecipeContext {
    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_device,
        .recipes = cli_recipes,
    }, target_env, cwd_path);
    errdefer decl.deinit(allocator);

    const res = try applyClassifiedDeclaration(allocator, io, &decl, m, target_env.home);
    return .{
        .decl = decl,
        .probe = res.probe,
        .applied = res.applied,
        .recipe_digests = res.recipe_digests,
        .recipe_dirs = res.recipe_dirs,
    };
}

fn writeManifest(allocator: std.mem.Allocator, io: std.Io, m: *const manifest.Manifest) !void {
    _ = io;
    const out = try m.serialize(allocator);
    defer allocator.free(out);
    try fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, out, .{
        .source = .project,
        .max_bytes = 0,
    });
}

fn cmdInit(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const pkg_name_opt = parsed.positional(0);
    const force = parsed.has("--force");
    if (!force) {
        if (fsopen.statNoFollow(allocator, fsopen.CWD, manifest.MANIFEST_FILE)) |_| {
            std.debug.print("qpk init: '{s}' already exists (remove it or pass --force to overwrite)\n", .{manifest.MANIFEST_FILE});
            return error.AlreadyExists;
        } else |err| switch (err) {
            fsopen.Error.NotFound => {},
            else => {
                std.debug.print("qpk init: failed to inspect '{s}': {s}\n", .{ manifest.MANIFEST_FILE, @errorName(err) });
                return err;
            },
        }
    }
    const pkg_name = pkg_name_opt orelse "quicksilver-app";
    var m = try manifest.Manifest.initDefault(allocator, pkg_name);
    defer m.deinit();
    {
        const script_name = try allocator.dupe(u8, "info");
        errdefer allocator.free(script_name);
        const script_cmd = try allocator.dupe(u8, "echo \"QUICKPACK_ROOT=$QUICKPACK_ROOT QPK_ENDPOINT=$QPK_ENDPOINT QUICKSILVER_BACKEND_PATH=$QUICKSILVER_BACKEND_PATH\"");
        errdefer allocator.free(script_cmd);
        try m.scripts.append(allocator, .{
            .name = script_name,
            .cmd = script_cmd,
        });
    }
    const base_yaml = try m.serialize(allocator);
    defer allocator.free(base_yaml);
    const full_yaml = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base_yaml, INIT_ENTRYPOINTS_COMMENT });
    defer allocator.free(full_yaml);
    _ = io;
    try fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, full_yaml, .{
        .source = .project,
        .max_bytes = 0,
    });
    for ([_][]const u8{
        manifest.STORE_DIR ++ "/backends",
        manifest.STORE_DIR ++ "/plugins",
        manifest.STORE_DIR ++ "/bin",
    }) |sub| {
        var d = try fsopen.makeDirBeneath(allocator, fsopen.CWD, sub, .{
            .source = .project,
            .max_bytes = 0,
        });
        d.close();
    }
    std.debug.print("qpk: initialized '{s}' and '{s}/'\n", .{ manifest.MANIFEST_FILE, manifest.STORE_DIR });
}

fn cmdAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const spec_str = parsed.positional(0).?;
    const explicit_name = parsed.get("--name");
    const explicit_kind: ?manifest.DepKind = if (parsed.get("--kind")) |k|
        manifest.DepKind.fromString(k) orelse return error.InvalidKind
    else
        null;
    const explicit_subdir = parsed.get("--subdir");
    const explicit_version = parsed.get("--version");
    const explicit_sha = parsed.get("--sha256");
    const explicit_build = parsed.get("--build");
    const explicit_ep = parsed.get("--endpoint");
    const no_install = parsed.has("--no-install");

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var dep = manifest.parseShorthandSpec(allocator, spec_str, explicit_name, explicit_kind) catch |err| {
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk add: AMD backends are excluded from this release\n", .{});
        } else if (err == error.InvalidSubdir) {
            std.debug.print("qpk add: invalid monorepo subdir in '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{spec_str});
        } else if (err == error.InvalidKind) {
            std.debug.print("qpk add: backend:* shorthand requires --kind backend\n", .{});
        } else if (err == error.InvalidVersion) {
            std.debug.print("qpk add: invalid SemVer version range in '{s}'\n", .{spec_str});
        }
        return err;
    };
    var dep_owned = true;
    errdefer if (dep_owned) dep.deinit(allocator);
    if (explicit_subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) {
            std.debug.print("qpk add: invalid --subdir '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{sd});
            return error.InvalidSubdir;
        }
        const dup = try allocator.dupe(u8, sd);
        if (dep.subdir) |old| allocator.free(old);
        dep.subdir = dup;
    }
    if (explicit_version) |ver| {
        manifest.applyExplicitSelectors(allocator, &dep.version, &dep.rev, &dep.ref_from_default, ver, null, null) catch |err| {
            if (err == error.ConflictingRevision) {
                std.debug.print("qpk add: cannot specify both explicit revision/version and --version '{s}'\n", .{ver});
            } else if (err == error.InvalidVersion) {
                std.debug.print("qpk add: invalid --version SemVer range '{s}'\n", .{ver});
            }
            return err;
        };
    }
    if (explicit_sha) |h| {
        const dup = try allocator.dupe(u8, h);
        if (dep.sha256) |old| allocator.free(old);
        dep.sha256 = dup;
    }
    if (explicit_build) |bc| {
        const dup = try allocator.dupe(u8, bc);
        if (dep.build_cmd) |old| allocator.free(old);
        dep.build_cmd = dup;
    }

    // Fail closed on legacy v1/v2 lockfiles before editing quickpack.yaml.
    {
        const resolution = @import("resolution.zig");
        var existing_lock = try resolution.load(allocator, io, false);
        defer existing_lock.deinit();
        if (existing_lock.isLegacy()) {
            std.debug.print("qpk add: legacy v{d} lockfile cannot be used; run `qpk lock` to migrate\n", .{existing_lock.legacy_version.?});
            return error.LegacyLockfile;
        }
    }

    const dep_name = try allocator.dupe(u8, dep.name);
    defer allocator.free(dep_name);

    _ = m.removeDep(dep.name);
    try m.deps.append(allocator, dep);
    dep_owned = false;
    const names = [_][]const u8{dep_name};
    const install_opts: ?InstallOptions = if (no_install) null else .{
        .mode = .resolve_add,
        .explicit_ep = explicit_ep,
        .positionals = &names,
        .inline_already_expanded = true,
    };
    try saveAndInstall(ctx, &m, install_opts);
    std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });
}

fn saveAndInstall(
    ctx: *Ctx,
    m: *const manifest.Manifest,
    opts: ?InstallOptions,
) anyerror!void {
    const allocator = ctx.gpa;
    const before = try fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    });
    defer allocator.free(before);
    const proposed = try m.serialize(allocator);
    defer allocator.free(proposed);
    try fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, proposed, .{
        .source = .project,
        .max_bytes = 0,
    });
    errdefer {
        // Never overwrite edits made while a fetch was in progress.
        if (fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        })) |now| {
            defer allocator.free(now);
            if (std.mem.eql(u8, now, proposed)) {
                fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, before, .{
                    .source = .project,
                    .max_bytes = 0,
                }) catch
                    std.debug.print("qpk: failed to restore quickpack.yaml\n", .{});
            }
        } else |_| {}
    }
    if (opts) |install_opts| try runInstall(ctx, install_opts);
}

fn cmdRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const dep_name = parsed.positional(0).?;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cli_recipes = try parsed.getAllAlloc(allocator, "--recipe");
    defer allocator.free(cli_recipes);

    var m = try readManifest(allocator, io);
    defer m.deinit();
    if (!m.removeDep(dep_name)) {
        std.debug.print("qpk: dependency '{s}' not found\n", .{dep_name});
        return error.NotFound;
    }
    const resolution = @import("resolution.zig");
    var lock = try resolution.load(allocator, io, false);
    defer lock.deinit();
    if (lock.isLegacy()) {
        std.debug.print("qpk remove: legacy v{d} lockfile cannot be used; run `qpk lock` to migrate\n", .{lock.legacy_version.?});
        return error.LegacyLockfile;
    }
    const observed_epoch = try activation.readEpoch(allocator, io, ".qpk-history");
    const before = try fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    });
    defer allocator.free(before);
    try writeManifest(allocator, io, &m);
    errdefer fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, before, .{
        .source = .project,
        .max_bytes = 0,
    }) catch {};
    var has_dep_in_lock = lock.findEntry(dep_name) != null;
    if (!has_dep_in_lock) {
        for (lock.sections.items) |*sec| {
            if (sec.findEntry(dep_name) != null) {
                has_dep_in_lock = true;
                break;
            }
        }
    }
    if (has_dep_in_lock) {
        const remove_ep = if (explicit_ep == null and explicit_dev == null and lock.sections.items.len == 1)
            lock.sections.items[0].backend
        else
            explicit_ep;
        var rc = try collectAndApplyRecipes(allocator, io, ctx.cli_env.targetEnv(), &m, cli_recipes, remove_ep, explicit_dev);
        defer rc.deinit(allocator);
        const recipe_dirs = rc.recipe_dirs.slice();
        const inputs = try resolution.prepareWithRecipeDigests(&m, rc.recipe_digests, recipe_dirs);
        const provided_backends = try m.providedBackendsAlloc(allocator);
        defer {
            for (provided_backends) |pb| allocator.free(pb);
            if (provided_backends.len > 0) allocator.free(provided_backends);
        }
        _ = try fetcher.installTransactional(allocator, io, &m, &lock, &.{}, rc.probe.endpoint, .{
            .remove_root = dep_name,
            .device = rc.probe.device,
            .device_profile = &rc.probe.device_profile,
            .provided_backends = @ptrCast(provided_backends),
            .expected_epoch = observed_epoch,
            .recipe_digest = inputs,
            .recipe_dirs = recipe_dirs,
            .tool_env = ctx.cli_env.toolEnv(),
            .home_env = ctx.cli_env.homeEnv(),
            .build_path = ctx.cli_env.buildPath(),
        });
    }
    std.debug.print("qpk: removed '{s}' from {s}\n", .{ dep_name, manifest.MANIFEST_FILE });
}

const InstallMode = enum {
    install,
    lock,
    update,
    resolve_add,
};

const InstallOptions = struct {
    mode: InstallMode,
    explicit_ep: ?[]const u8 = null,
    explicit_dev: ?[]const u8 = null,
    cli_recipes: []const []const u8 = &.{},
    frozen: bool = false,
    offline: bool = false,
    no_build: bool = false,
    allow_builds: bool = false,
    request: ?@import("approval.zig").Request = null,
    positionals: []const []const u8 = &.{},
    inline_already_expanded: bool = false,
};

fn cmdInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const cli_recipes = try parsed.getAllAlloc(ctx.gpa, "--recipe");
    defer ctx.gpa.free(cli_recipes);
    return runInstall(ctx, .{
        .mode = .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .cli_recipes = cli_recipes,
        .frozen = parsed.has("--frozen"),
        .offline = parsed.has("--offline"),
        .no_build = parsed.has("--no-build"),
        .allow_builds = parsed.has("--allow-builds"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdLock(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const cli_recipes = try parsed.getAllAlloc(ctx.gpa, "--recipe");
    defer ctx.gpa.free(cli_recipes);
    return runInstall(ctx, .{
        .mode = .lock,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .cli_recipes = cli_recipes,
        .positionals = parsed.positionals.items,
    });
}

fn cmdUpdate(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const cli_recipes = try parsed.getAllAlloc(ctx.gpa, "--recipe");
    defer ctx.gpa.free(cli_recipes);
    return runInstall(ctx, .{
        .mode = .update,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .cli_recipes = cli_recipes,
        .no_build = parsed.has("--no-build"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdApprove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const name = parsed.positional(0).?;
    if (!manifest.isSafeName(name)) {
        std.debug.print("qpk approve: invalid dependency name '{s}'\n", .{name});
        return error.InvalidArgs;
    }
    const cli_recipes = try parsed.getAllAlloc(ctx.gpa, "--recipe");
    defer ctx.gpa.free(cli_recipes);
    return runInstall(ctx, .{
        .mode = .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .cli_recipes = cli_recipes,
        .request = .{ .name = name },
    });
}

fn runInstall(ctx: *Ctx, opts: InstallOptions) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const mode = opts.mode;
    const allow_update = mode == .update;
    const allow_resolution = mode != .install;
    const explicit_ep = opts.explicit_ep;
    const explicit_dev = opts.explicit_dev;
    const resolution = @import("resolution.zig");
    const frozen = opts.frozen;
    const offline = opts.offline;
    const no_build = opts.no_build;
    const allow_builds = opts.allow_builds;
    var request = opts.request;
    const cli_recipes = opts.cli_recipes;

    var filter_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer filter_names.deinit(allocator);
    var inline_specs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer inline_specs.deinit(allocator);

    for (opts.positionals) |arg| {
        if (!opts.inline_already_expanded and !allow_update and mode != .lock and manifest.looksLikeShorthandSpec(arg)) {
            try inline_specs.append(allocator, arg);
        } else if (mode == .lock and manifest.looksLikeShorthandSpec(arg)) {
            return error.InvalidArgs;
        } else {
            try filter_names.append(allocator, arg);
        }
    }

    if (allow_builds and no_build) return error.InvalidArgs;
    if (allow_resolution and allow_builds) {
        std.debug.print("qpk: --allow-builds cannot be used with resolving commands (lock, add, update); lock first, then run `qpk install --allow-builds`\n", .{});
        return error.InvalidArgs;
    }
    if (mode == .lock and (frozen or offline or inline_specs.items.len != 0 or request != null)) return error.InvalidArgs;
    if (request != null and (allow_builds or frozen or offline or inline_specs.items.len != 0 or filter_names.items.len != 0)) return error.InvalidArgs;
    const locked_mode = frozen or offline;
    if (locked_mode and (allow_update or inline_specs.items.len != 0 or filter_names.items.len != 0)) return error.InvalidArgs;
    var reader_lease: ?activation.ReaderLease = if (locked_mode) try fetcher.openReaderLease(allocator, io) else null;
    defer if (reader_lease) |*rl| rl.deinit();
    var lf = try resolution.load(allocator, io, locked_mode or allow_update);
    defer lf.deinit();
    if (lf.isLegacy() and (mode == .install or mode == .resolve_add)) {
        std.debug.print("qpk: legacy v{d} lockfile cannot be used with {s}; run `qpk lock` to migrate\n", .{
            lf.legacy_version.?,
            if (mode == .resolve_add) "add" else "install",
        });
        return error.LegacyLockfile;
    }
    const observed_epoch = try activation.readEpoch(allocator, io, ".qpk-history");

    var m = try readManifest(allocator, io);
    defer m.deinit();

    // Resolve the whole batch against one manifest and publish one generation.
    if (inline_specs.items.len > 0) {
        var names: std.StringHashMapUnmanaged(void) = .empty;
        defer names.deinit(allocator);
        for (inline_specs.items) |spec| {
            var dep = manifest.parseShorthandSpec(allocator, spec, null, null) catch |err| {
                if (err == error.UnsupportedBackendRdna) {
                    std.debug.print("qpk install: AMD backends are excluded from this release\n", .{});
                }
                return err;
            };
            errdefer dep.deinit(allocator);
            if ((try names.getOrPut(allocator, dep.name)).found_existing) return error.DuplicateDependency;
            try filter_names.append(allocator, dep.name);
            _ = m.removeDep(dep.name);
            try m.deps.append(allocator, dep);
        }
        return saveAndInstall(ctx, &m, .{
            .mode = mode,
            .explicit_ep = explicit_ep,
            .explicit_dev = explicit_dev,
            .cli_recipes = cli_recipes,
            .allow_builds = allow_builds,
            .no_build = no_build,
            .positionals = filter_names.items,
            .inline_already_expanded = true,
        });
    }

    var rc = try collectAndApplyRecipes(allocator, io, ctx.cli_env.targetEnv(), &m, cli_recipes, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    recipe.printDeviceSummaryLine(allocator, &m, &rc.probe);

    // A direct approval should resolve just that root and its dependencies.
    // Transitive approvals still need the full graph to locate their slot.
    if (request) |r| {
        if (m.findDepConst(r.name) != null) try filter_names.append(allocator, r.name);
    }
    for (filter_names.items) |name| {
        const dep = m.findDepConst(name) orelse {
            std.debug.print("qpk: unknown dependency '{s}'\n", .{name});
            return error.UnknownDependency;
        };
        if (!dep.matchesEndpoint(rc.probe.endpoint)) {
            fetcher.reportUnsupportedEndpoint(dep, rc.probe.endpoint);
            fetcher.reportUnsupportedEndpointHint();
            return error.UnsupportedEndpoint;
        }
    }
    const recipe_dirs = rc.recipe_dirs.slice();
    var inputs: [32]u8 = undefined;
    var expected_fingerprint: ?[64]u8 = null;
    var expected_section_key: ?[]const u8 = null;
    var sort_lists = true;
    if (locked_mode) {
        const fm = try resolution.checkFingerprintWithRecipeDigests(
            &lf,
            &m,
            rc.probe.endpoint,
            &rc.probe.device_profile,
            allow_builds,
            rc.recipe_digests,
            recipe_dirs,
            "qpk",
        );
        inputs = fm.inputs;
        sort_lists = fm.sort_lists;
        switch (try resolution.preflight(io, &lf, fm.section, &m, rc.probe.endpoint, &rc.probe.device_profile, fm.expected, offline, recipe_dirs)) {
            .warm => {
                try fetcher.runtimeLibrariesForSection(allocator, manifest.STORE_DIR, fm.section, null);
                std.debug.print("qpk: verified {d} locked packages from local store\n", .{fm.section.entries.items.len});
                return;
            },
            .stage => {
                if (offline) return error.StoreMiss;
                expected_fingerprint = fm.expected;
                expected_section_key = fm.section.key;
            },
        }
    } else {
        inputs = try resolution.prepareWithRecipeDigests(&m, rc.recipe_digests, recipe_dirs);
    }

    if (reader_lease) |*rl| {
        rl.deinit();
        reader_lease = null;
    }
    try fetcher.checkpoint("pause:before-lock");
    const provided_backends = try m.providedBackendsAlloc(allocator);
    defer {
        for (provided_backends) |pb| allocator.free(pb);
        if (provided_backends.len > 0) allocator.free(provided_backends);
    }
    const installed = try fetcher.installTransactional(
        allocator,
        io,
        &m,
        &lf,
        filter_names.items,
        rc.probe.endpoint,
        .{
            .allow_update = allow_update,
            .allow_resolution = allow_resolution,
            .run_builds = allow_builds,
            .request = if (request) |*r| r else null,
            .device = rc.probe.device,
            .device_profile = &rc.probe.device_profile,
            .provided_backends = @ptrCast(provided_backends),
            .recipe_digest = inputs,
            .expected_fingerprint = expected_fingerprint,
            .expected_section_key = expected_section_key,
            .expected_epoch = observed_epoch,
            .sort_lists = sort_lists,
            .recipe_env = if (rc.applied.env.count() > 0) &rc.applied.env else null,
            .recipe_dirs = recipe_dirs,
            .tool_env = ctx.cli_env.toolEnv(),
            .home_env = ctx.cli_env.homeEnv(),
            .build_path = ctx.cli_env.buildPath(),
        },
    );

    if (frozen) {
        std.debug.print("qpk: installed {d} packages matching the frozen lock\n", .{installed});
        return;
    }
    if (request != null) {
        std.debug.print("qpk: approved {s}. No builds executed or packages activated.\n", .{request.?.name});
        return;
    }
    if (mode == .lock) {
        std.debug.print("qpk: locked {d} package(s) into {s}\n", .{ installed, manifest.LOCK_FILE });
        return;
    }
    std.debug.print("qpk: done ({d} package(s) {s}, wrote {s})\n", .{
        installed,
        if (allow_update) "updated" else "installed",
        manifest.LOCK_FILE,
    });
}

fn cmdAdapt(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const target_dir = parsed.positional(0);
    const explicit_name = parsed.get("--name");
    const explicit_kind: manifest.DepKind = if (parsed.get("--kind")) |k|
        manifest.DepKind.fromString(k) orelse return error.InvalidKind
    else
        .lib;
    const overlay_path = parsed.get("--overlay");
    const write_manifest = parsed.has("--write");

    const dir = target_dir orelse ".";
    var loaded_ov: ?adapter.AdapterOverlay = null;
    defer if (loaded_ov) |*ov| ov.deinit(allocator);
    if (overlay_path) |op| {
        loaded_ov = try adapter.AdapterOverlay.loadTypedOverlayFile(allocator, op);
    }

    var root_m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (root_m_opt) |*rm| rm.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (root_m_opt) |*rm|
        (if (rm.license_policy) |*lp| lp else null)
    else
        null;

    // Mandatory fail-closed license compliance check on adapted package directory!
    const detected_lic = try fetcher.runLicenseCheck(allocator, io, dir, explicit_name orelse dir, explicit_kind, policy_opt);
    defer if (detected_lic) |dl| allocator.free(dl);

    var adapted = try adapter.detectAndSynthesize(
        allocator,
        io,
        dir,
        explicit_name orelse "",
        explicit_kind,
        if (loaded_ov) |*ov| ov else null,
    );
    defer adapted.deinit(allocator);

    if (adapted.kind == .native_quickpack) {
        std.debug.print("qpk adapt: '{s}' already has a native '{s}' (license={s})\n", .{
            dir,
            manifest.MANIFEST_FILE,
            detected_lic orelse "UNKNOWN",
        });
        return;
    }

    std.debug.print("# qpk adapt: detected adapter={s}", .{adapted.kind.asString()});
    if (adapted.language) |l| std.debug.print(", language={s}", .{l});
    if (detected_lic) |dl| std.debug.print(", license={s}", .{dl});
    std.debug.print("\n", .{});

    if (adapted.synthesized_yaml) |yaml_text| {
        if (write_manifest) {
            try adapter.writeStandaloneManifest(allocator, io, dir, &adapted);
            std.debug.print("qpk adapt: wrote '{s}/{s}' (adapter={s})\n", .{
                std.mem.trimEnd(u8, dir, "/"),
                manifest.MANIFEST_FILE,
                adapted.kind.asString(),
            });
        } else {
            try std.Io.File.stdout().writeStreamingAll(io, yaml_text);
        }
    }
}

fn cmdResolve(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const dep_opt = parsed.positional(0);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cli_recipes = try parsed.getAllAlloc(allocator, "--recipe");
    defer allocator.free(cli_recipes);

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_dev,
        .recipes = cli_recipes,
    }, ctx.cli_env.targetEnv(), cwd_path);
    defer decl.deinit(allocator);

    var active_endpoint_owned: ?[]u8 = null;
    defer if (active_endpoint_owned) |ae| allocator.free(ae);

    var resolved_opt: ?manifest.EntrypointSpec = null;
    defer if (resolved_opt) |*ep_clean| ep_clean.deinit(allocator);

    if (dep_opt) |dep_name| {
        if (!manifest.isSafeName(dep_name)) {
            std.debug.print("qpk resolve: invalid dependency name '{s}'\n", .{dep_name});
            std.process.exit(1);
        }

        // First check root manifest entry (supports recipe overrides + consumer overrides + exact store kind).
        var found_via_manifest = false;
        const root_txt_opt: ?[]u8 = fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        }) catch |err| switch (err) {
            fsopen.Error.NotFound => null,
            else => return err,
        };
        if (root_txt_opt) |root_txt| {
            defer allocator.free(root_txt);
            var root_m = try manifest.Manifest.parseFromYaml(allocator, root_txt);
            defer root_m.deinit();
            var rc = try applyClassifiedDeclaration(allocator, io, &decl, &root_m, ctx.cli_env.cfg.get(.home));
            defer rc.deinit(allocator);
            recipe.printDeviceSummaryLine(allocator, &root_m, &rc.probe);
            active_endpoint_owned = try allocator.dupe(u8, rc.probe.endpoint);
            if (root_m.findDepConst(dep_name)) |d| {
                found_via_manifest = true;
                if (d.matchesDevice(rc.probe.endpoint, &rc.probe.device_profile)) {
                    var st = store.Store.open(allocator, ".", .live) catch |err| switch (err) {
                        error.NotInstalled => null,
                        else => return err,
                    };
                    defer if (st) |*s| s.close();
                    if (st) |*s| {
                        var pkg = s.openPackage(d.kind, d.name) catch |err| switch (err) {
                            error.NotInstalled => null,
                            else => return err,
                        };
                        defer if (pkg) |*p| p.close();
                        if (pkg) |*p| {
                            resolved_opt = try dep_manifest.loadDepEntrypoint(allocator, io, d, p, rc.probe.endpoint);
                        }
                    }
                }
            }
        }

        // If not in root manifest, probe `.quickpack/<kind>/<dep>/quickpack.yaml`.
        if (!found_via_manifest) {
            var st = store.Store.open(allocator, ".", .live) catch |err| switch (err) {
                error.NotInstalled => null,
                else => return err,
            };
            defer if (st) |*s| s.close();
            if (st) |*s| {
                for (manifest.DepKind.ALL) |kind| {
                    var pkg = s.openPackage(kind, dep_name) catch |err| switch (err) {
                        error.NotInstalled => continue,
                        else => return err,
                    };
                    defer pkg.close();
                    const ep_for_dep: []const u8 = if (active_endpoint_owned) |ae| ae else blk_dep_ep: {
                        var pkg_m_opt = try dep_manifest.loadDepManifest(allocator, io, &pkg);
                        defer if (pkg_m_opt) |*pm| pm.deinit();
                        var probe = try recipe.resolveDeclarationWithEnvAlloc(
                            allocator,
                            io,
                            &decl,
                            ctx.cli_env.cfg.get(.home),
                            if (pkg_m_opt) |*pm| pm else null,
                        );
                        defer probe.deinit(allocator);
                        recipe.printDeviceSummaryLine(allocator, if (pkg_m_opt) |*pm| pm else null, &probe);
                        active_endpoint_owned = try allocator.dupe(u8, probe.endpoint);
                        break :blk_dep_ep active_endpoint_owned.?;
                    };
                    if (try dep_manifest.loadDepEntrypoint(allocator, io, null, &pkg, ep_for_dep)) |found_ep| {
                        resolved_opt = found_ep;
                        break;
                    }
                }
            }
        }
    } else {
        var m = blk_rm: {
            if (dep_manifest.loadDepManifestAt(allocator, io, ".")) |maybe_m| {
                if (maybe_m) |loaded| break :blk_rm loaded;
            } else |err| return err;
            break :blk_rm readManifest(allocator, io) catch |err| {
                if (err == error.ManifestNotFound) {
                    var probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, ctx.cli_env.cfg.get(.home), null);
                    probe.deinit(allocator);
                }
                return err;
            };
        };
        defer m.deinit();
        var rc = try applyClassifiedDeclaration(allocator, io, &decl, &m, ctx.cli_env.cfg.get(.home));
        defer rc.deinit(allocator);
        recipe.printDeviceSummaryLine(allocator, &m, &rc.probe);
        active_endpoint_owned = try allocator.dupe(u8, rc.probe.endpoint);
        if (m.resolveEntrypoint(rc.probe.endpoint)) |root_ep| {
            resolved_opt = try root_ep.clone(allocator);
        }
    }

    const active_endpoint: []const u8 = active_endpoint_owned orelse blk_fb: {
        var probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, ctx.cli_env.cfg.get(.home), null);
        defer probe.deinit(allocator);
        recipe.printDeviceSummaryLine(allocator, null, &probe);
        active_endpoint_owned = try allocator.dupe(u8, probe.endpoint);
        break :blk_fb active_endpoint_owned.?;
    };

    const resolved = resolved_opt orelse {
        if (dep_opt) |dn| {
            std.debug.print("qpk resolve: no matching entrypoint for dependency '{s}' on endpoint '{s}'\n", .{ dn, active_endpoint });
        } else {
            std.debug.print("qpk resolve: no matching entrypoint in '{s}' for endpoint '{s}'\n", .{ manifest.MANIFEST_FILE, active_endpoint });
        }
        std.process.exit(1);
    };

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("endpoint: ");
    try qsyaml.writeScalar(w, active_endpoint);
    try w.writeAll("\nlibrary: ");
    try qsyaml.writeScalar(w, resolved.library);
    try w.writeByte('\n');
    if (resolved.symbol) |sym| {
        try w.writeAll("symbol: ");
        try qsyaml.writeScalar(w, sym);
        try w.writeByte('\n');
    }
    if (resolved.shutdown_symbol) |sh| {
        try w.writeAll("shutdown_symbol: ");
        try qsyaml.writeScalar(w, sh);
        try w.writeByte('\n');
    }
    if (resolved.build) |bc| {
        try w.writeAll("build: ");
        try qsyaml.writeScalar(w, bc);
        try w.writeByte('\n');
    }
    const out = try aw.toOwnedSlice();
    defer allocator.free(out);
    try std.Io.File.stdout().writeStreamingAll(io, out);
}

fn cmdVerify(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cli_recipes = try parsed.getAllAlloc(allocator, "--recipe");
    defer allocator.free(cli_recipes);

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk verify", false, " (run `qpk install` first)");
    defer lf.deinit();
    if (lf.isLegacy()) {
        std.debug.print("qpk verify: legacy v{d} lockfile; run `qpk lock` to migrate\n", .{lf.legacy_version.?});
        return error.LegacyLockfile;
    }

    if (lf.sections.items.len == 0) {
        std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
        return error.EmptyLockfile;
    }

    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_dev,
        .recipes = cli_recipes,
    }, ctx.cli_env.targetEnv(), cwd_path);
    defer decl.deinit(allocator);

    var target_opt: ?AppliedTarget = null;
    defer if (target_opt) |*t| t.deinit(allocator);

    const has_explicit_target = decl.hasAny();

    var m_opt: ?manifest.Manifest = if (has_explicit_target)
        try readManifest(allocator, io)
    else
        (readManifest(allocator, io) catch |err| switch (err) {
            error.ManifestNotFound => null,
            else => return err,
        });
    defer if (m_opt) |*m| m.deinit();

    var standalone_probe_opt: ?recipe.OwnedHostProbe = null;
    defer if (standalone_probe_opt) |*p| p.deinit(allocator);

    const active_sec: *const manifest.LockSection = blk_sec: {
        if (m_opt) |*m| {
            // DeepSeek F12: plain `qpk verify` ALWAYS resolves the current lock section
            // and validates its resolution fingerprint unconditionally whenever `quickpack.yaml`
            // exists (not gated on `--endpoint`/`--device`/`--recipe` flags or env vars).
            target_opt = try applyClassifiedDeclaration(allocator, io, &decl, m, ctx.cli_env.cfg.get(.home));
            const rc = &target_opt.?;
            recipe.printDeviceSummaryLine(allocator, m, &rc.probe);
            const fm = try resolution.checkFingerprintWithRecipeDigests(
                &lf,
                m,
                rc.probe.endpoint,
                &rc.probe.device_profile,
                null,
                rc.recipe_digests,
                rc.recipe_dirs.slice(),
                "qpk verify",
            );
            break :blk_sec fm.section;
        }
        standalone_probe_opt = recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, ctx.cli_env.cfg.get(.home), null) catch |err| blk_sp: {
            if (!has_explicit_target and lf.sections.items.len == 1 and
                (err == error.NoUsableBackend or err == error.BackendChoiceNeeded or err == error.UnsupportedEndpoint))
            {
                break :blk_sp null;
            }
            return err;
        };
        if (standalone_probe_opt) |*sp| recipe.printDeviceSummaryLine(allocator, null, sp);
        if (standalone_probe_opt) |*probe| {
            if (try lf.resolveActiveSection(allocator, null, probe.endpoint, &probe.device_profile)) |sec| {
                break :blk_sec sec;
            }
        }
        if (lf.sections.items.len == 1) break :blk_sec &lf.sections.items[0];
        std.debug.print("qpk verify: FAIL resolution drift (no lockfile section for endpoint={s})\n", .{if (standalone_probe_opt) |*p| p.endpoint else "unknown"});
        return error.ResolutionDrift;
    };
    const recipe_dirs: []const patchsrc.RecipeDirEntry = if (target_opt) |*rc| rc.recipe_dirs.slice() else &.{};

    if (active_sec.entries.items.len == 0) {
        const allow_empty_target = active_sec.resolution != null and m_opt != null and m_opt.?.deps.items.len > 0;
        if (!allow_empty_target) {
            std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
            return error.EmptyLockfile;
        }
    }

    // A symlinked store always fails PathEscape. A missing store is fine only
    // when the lock has no packages (checked before the loop); with entries it
    // fails as NotInstalled.
    var st_opt = store.Store.openOptional(allocator, ".", .live) catch |err| switch (err) {
        error.PathEscape => {
            std.debug.print("qpk verify: FAIL {s}: store path is a symlink or wrong type\n", .{manifest.STORE_DIR});
            return error.PathEscape;
        },
        error.IoFailed => return error.IoFailed,
        error.NotInstalled => null,
    };
    defer if (st_opt) |*s| s.close();

    var ok: usize = 0;
    for (active_sec.entries.items) |*e| {
        const expected_hex = try manifest.validateLockedPin(e);
        var pkg = (if (st_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
            error.NotInstalled => {
                std.debug.print("qpk verify: FAIL {s}: package folder is not installed\n", .{e.name});
                return error.NotInstalled;
            },
            error.PathEscape => {
                std.debug.print("qpk verify: FAIL {s}: package folder is a symlink or wrong type\n", .{e.name});
                return error.PathEscape;
            },
            error.IoFailed => return error.IoFailed,
        };
        defer pkg.close();
        fetcher.assertNoGitMetadataFd(allocator, pkg.fd) catch |err| {
            if (err == fetcher.FetchError.GitMetadataPath) {
                std.debug.print("qpk verify: FAIL {s} ({s}): git metadata entry found inside installed package; reinstall with `qpk lock && qpk install`\n", .{ e.name, pkg.path });
            }
            return err;
        };
        const got = try fetcher.hashTreeFd(allocator, pkg.fd);
        if (!std.ascii.eqlIgnoreCase(expected_hex, &got)) {
            std.debug.print("qpk verify: FAIL {s} ({s}): expected {s}, got {s}\n", .{ e.name, pkg.path, e.sha256, got });
            return error.HashMismatch;
        }
        // Verify every locked patch file bit-for-bit through the single patchsrc owner.
        // Missing, unreadable, symlinked, oversize, and tampered patches all produce one
        // unified L1 diagnostic without leaking on-disk hashes or existence.
        for (e.patches.items) |lp| {
            const outcome = try patchsrc.verifyLockedPatch(allocator, fsopen.CWD, lp.path, lp.sha256, recipe_dirs);
            switch (outcome) {
                .ok => {},
                .invalid_path => {
                    std.debug.print("qpk verify: FAIL {s}: unsafe locked patch path '{s}'\n", .{ e.name, lp.path });
                    return error.InvalidPath;
                },
                .mismatch, .recipe_required => {
                    const prefix = try std.fmt.allocPrint(allocator, "qpk verify: FAIL {s}: ", .{e.name});
                    defer allocator.free(prefix);
                    patchsrc.printMismatch(prefix, lp.path, outcome == .recipe_required);
                    std.debug.print("\n", .{});
                    return error.HashMismatch;
                },
            }
        }
        std.debug.print("qpk verify: OK   {s}{s} ({s}", .{
            e.name,
            if (e.isTransitive()) " [transitive]" else "",
            expected_hex[0..@min(expected_hex.len, 16)],
        });
        if (e.recipe) |rn| std.debug.print(", recipe={s}", .{rn});
        if (e.patches.items.len > 0) std.debug.print(", patches={d}", .{e.patches.items.len});
        std.debug.print(")\n", .{});
        ok += 1;
    }
    try fetcher.runtimeLibrariesForSection(allocator, manifest.STORE_DIR, active_sec, null);
    std.debug.print("qpk verify: all {d} package(s) verified bit-for-bit.\n", .{ok});
}

fn printStrSlice(label: []const u8, items: []const []const u8) void {
    if (items.len == 0) return;
    std.debug.print("  {s}: [", .{label});
    for (items, 0..) |it, idx| {
        if (idx > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{it});
    }
    std.debug.print("]\n", .{});
}

fn printMutStrSlice(label: []const u8, items: []const []u8) void {
    if (items.len == 0) return;
    std.debug.print("  {s}: [", .{label});
    for (items, 0..) |it, idx| {
        if (idx > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{it});
    }
    std.debug.print("]\n", .{});
}

fn cmdRecipeApply(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const recipe_file = parsed.positional(0).?;
    const extra_recipes = try parsed.getAllAlloc(ctx.gpa, "--recipe");
    defer ctx.gpa.free(extra_recipes);
    var all_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer all_recipes.deinit(ctx.gpa);
    try all_recipes.append(ctx.gpa, recipe_file);
    try all_recipes.appendSlice(ctx.gpa, extra_recipes);
    return runInstall(ctx, .{
        .mode = .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .cli_recipes = all_recipes.items,
        .frozen = parsed.has("--frozen"),
        .offline = parsed.has("--offline"),
        .no_build = parsed.has("--no-build"),
        .allow_builds = parsed.has("--allow-builds"),
        .positionals = parsed.positionals.items[1..],
    });
}

fn cmdRecipeInspect(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const recipe_path = parsed.positional(0).?;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    var r = recipe.Recipe.loadFromFile(allocator, io, recipe_path) catch |err| {
        if (err == error.MissingTarget) {
            std.debug.print("qpk recipe inspect: failed to load recipe '{s}': MissingTarget (no target: section; inline target maps are not supported)\n", .{recipe_path});
        }
        return err;
    };
    defer r.deinit();

    var cwd_m_opt: ?manifest.Manifest = null;
    defer if (cwd_m_opt) |*cm| cm.deinit();
    const cwd_m_txt: ?[]u8 = fsopen.readAlloc(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => null,
        else => return err,
    };
    if (cwd_m_txt) |txt| {
        defer allocator.free(txt);
        cwd_m_opt = try manifest.Manifest.parseFromYaml(allocator, txt);
    }

    var probe = try recipe.detectHostProbeWithManifestAlloc(
        allocator,
        io,
        explicit_ep,
        explicit_dev,
        ctx.cli_env.targetEnv(),
        if (cwd_m_opt) |*cm| cm else null,
    );
    defer probe.deinit(allocator);
    const match_res = recipe.matchTargetSpec(&r.target, probe.asProbe());
    if (match_res.mismatch_predicate) |reason| std.debug.print("Rejected predicate: {s}\n", .{reason});

    std.debug.print("Recipe: {s}@{d} ({s})\n", .{ r.name, r.version, recipe_path });
    if (r.description) |desc| std.debug.print("Description: {s}\n", .{desc});
    if (r.fallback) |fb| std.debug.print("Fallback: {s} (pass every fallback in the chain to --recipe / QPK_RECIPES; recipe inspect evaluates one file only)\n", .{fb});

    std.debug.print("Host probe: endpoint={s}", .{probe.endpoint});
    if (probe.device_id orelse probe.device) |d| std.debug.print(", device={s}", .{d});
    if (probe.chip) |c| std.debug.print(", chip={s}", .{c});
    if (probe.vendor) |v| std.debug.print(", vendor={s}", .{v});
    if (probe.gpu_family) |gf| std.debug.print(", gpu_family={s}", .{gf});
    if (probe.memory_gib) |m| std.debug.print(", memory_gb={d}", .{m});
    if (probe.gpu_cores) |gc| std.debug.print(", gpu_cores={d}", .{gc});
    if (probe.profile_path) |pp| std.debug.print(", profile={s}", .{pp});
    std.debug.print("\n", .{});
    printStrSlice("probe.features", probe.features.items);
    printStrSlice("probe.tags", probe.tags.items);

    std.debug.print("Target predicates:\n", .{});
    if (r.target.vendor) |v| std.debug.print("  vendor: {s}\n", .{v.asString()});
    if (r.target.device_id) |d| std.debug.print("  device_id: {s}\n", .{d});
    if (r.target.chip) |c| std.debug.print("  chip: {s}\n", .{c});
    if (r.target.gpu_family) |gf| std.debug.print("  gpu_family: {s}\n", .{gf});
    if (r.target.memory_gb) |mv| std.debug.print("  memory_gb: {d}\n", .{mv});
    if (r.target.gpu_cores) |gc| std.debug.print("  gpu_cores: {d}\n", .{gc});
    if (r.target.cpu_cores) |cc| std.debug.print("  cpu_cores: {d}\n", .{cc});
    if (r.target.shared_mem_kb) |sm| std.debug.print("  shared_mem_kb: {d}\n", .{sm});
    if (r.target.os) |o| std.debug.print("  os: {s}\n", .{o.asString()});
    if (r.target.arch) |a| std.debug.print("  arch: {s}\n", .{a.asString()});
    if (r.target.endpoint) |e| std.debug.print("  endpoint: {s}\n", .{e});
    if (r.target.runtime_abi) |a| std.debug.print("  runtime_abi: {s}\n", .{a});
    if (r.target.driver_version) |d| std.debug.print("  driver_version: {s}\n", .{d});
    if (r.target.unified_memory) |um| std.debug.print("  unified_memory: {s}\n", .{if (um) "true" else "false"});
    printStrSlice("features", r.target.features);
    printStrSlice("tags", r.target.tags);
    std.debug.print("Matches current host: {s}\n", .{if (match_res.matched) "YES" else "NO"});

    if (r.env.count() > 0) {
        std.debug.print("Env ({d}):\n", .{r.env.count()});
        var it = r.env.iterator();
        while (it.next()) |kv| {
            std.debug.print("  {s}={s}\n", .{ kv.key_ptr.*, kv.value_ptr.* });
        }
    }
    if (r.settings.count() > 0) {
        std.debug.print("Settings ({d}):\n", .{r.settings.count()});
        var it = r.settings.iterator();
        while (it.next()) |kv| {
            std.debug.print("  {s}={s}\n", .{ kv.key_ptr.*, kv.value_ptr.* });
        }
    }
    if (r.overrides.items.len > 0) {
        std.debug.print("Overrides ({d}):\n", .{r.overrides.items.len});
        for (r.overrides.items) |*ov| {
            std.debug.print("  [{s}] {s}", .{ ov.kind.sectionPrefix(), ov.name });
            if (ov.source) |src| std.debug.print(" source={s}", .{src.asString()});
            if (ov.repo) |repo| std.debug.print(" repo={s}", .{repo});
            if (ov.path) |path| std.debug.print(" path={s}", .{path});
            if (ov.version) |v| std.debug.print(" version={s}", .{v});
            if (ov.rev) |rv| std.debug.print(" rev={s}", .{rv});
            if (ov.subdir) |sd| std.debug.print(" subdir={s}", .{sd});
            if (ov.adapter_overlay != null or ov.adapter_recipe != null) std.debug.print(" [adapter]", .{});
            if (ov.patches.items.len > 0) std.debug.print(" patches={d}", .{ov.patches.items.len});
            std.debug.print("\n", .{});
            for (ov.patches.items) |p| {
                if (p.replace) |rep| {
                    std.debug.print("    patch(replace -> {s}): {s}\n", .{ rep, p.path });
                } else {
                    std.debug.print("    patch(diff): {s}\n", .{p.path});
                }
            }
        }
    }
}

fn activeLockEntries(
    allocator: std.mem.Allocator,
    io: std.Io,
    lf: *const manifest.Lockfile,
    m_opt: ?*const manifest.Manifest,
) []const manifest.LockEntry {
    if (lf.isLegacy() or lf.entries.items.len > 0) return lf.entries.items;
    if (lf.sections.items.len == 0) return &.{};
    if (lf.sections.items.len == 1) return lf.sections.items[0].entries.items;
    if (recipe.detectHostProbeForManifestAlloc(allocator, io, m_opt, null, null, .{})) |probe_val| {
        var probe = probe_val;
        defer probe.deinit(allocator);
        if (lf.resolveActiveSection(allocator, m_opt, probe.endpoint, &probe.device_profile) catch null) |sec| {
            return sec.entries.items;
        }
    } else |_| {}
    return lf.sections.items[0].entries.items;
}

fn printTransitiveTree(
    allocator: std.mem.Allocator,
    entries: []const manifest.LockEntry,
    parent_name: []const u8,
    depth: usize,
    ancestors: *[32][]const u8,
    anc_len: usize,
) void {
    if (depth >= 16 or anc_len >= ancestors.len) return;
    for (entries) |*le| {
        if (!le.hasRequester(parent_name)) continue;

        var pad: usize = 0;
        while (pad <= depth) : (pad += 1) {
            std.debug.print("  ", .{});
        }
        std.debug.print("└─ [{s}] {s} ({s}", .{ le.kind.sectionPrefix(), le.name, le.source.asString() });
        if (le.subdir) |sd| {
            std.debug.print(", subdir={s}", .{sd});
        }
        if (le.displayVersionAlloc(allocator, null) catch null) |lv| {
            defer allocator.free(lv);
            std.debug.print(", locked={s}", .{lv});
        }
        if (le.isTransitive()) {
            std.debug.print(", transitive", .{});
        }

        var is_cycle = false;
        for (ancestors[0..anc_len]) |anc| {
            if (std.mem.eql(u8, anc, le.name)) {
                is_cycle = true;
                break;
            }
        }
        if (is_cycle) {
            std.debug.print(", cycle)\n", .{});
            continue;
        }
        const rel_path = store.lockInstallPath(allocator, le.kind, le.name) catch return;
        defer allocator.free(rel_path);
        std.debug.print(") -> {s}\n", .{rel_path});

        ancestors[anc_len] = le.name;
        printTransitiveTree(allocator, entries, le.name, depth + 1, ancestors, anc_len + 1);
    }
}

fn cmdLicenses(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const write_notices = parsed.has("--write-notices");
    const notices_path = parsed.get("--write-notices") orelse "THIRD_PARTY_NOTICES.md";

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (m_opt) |*m|
        (if (m.license_policy) |*lp| lp else null)
    else
        null;

    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk licenses", true, "");
    defer lf.deinit();

    const entries = activeLockEntries(allocator, io, &lf, if (m_opt) |*m| m else null);
    std.debug.print("License Compliance & Attribution Audit ({d} locked package(s)):\n", .{entries.len});
    var blocked_count: usize = 0;
    var missing_count: usize = 0;
    var st_opt = store.Store.openOptional(allocator, ".", .live) catch |err| switch (err) {
        error.PathEscape => {
            std.debug.print("qpk licenses: store path is a symlink or wrong type\n", .{});
            return error.PathEscape;
        },
        error.IoFailed => return error.IoFailed,
        error.NotInstalled => null,
    };
    defer if (st_opt) |*s| s.close();
    for (entries) |*e| {
        var pkg = (if (st_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
            error.NotInstalled => {
                std.debug.print("  [{s}] {s} ({s}): NOT INSTALLED\n", .{
                    e.kind.sectionPrefix(),
                    e.name,
                    if (e.isTransitive()) "transitive" else "direct",
                });
                missing_count += 1;
                continue;
            },
            error.PathEscape => {
                std.debug.print("qpk licenses: FAIL {s}: package folder is a symlink or wrong type\n", .{e.name});
                return error.PathEscape;
            },
            error.IoFailed => return error.IoFailed,
        };
        defer pkg.close();
        const is_code = e.kind == .backend or e.kind == .kernel or e.kind == .lib;
        var rep = try license.checkPackageLicense(allocator, io, &pkg, is_code, policy_opt);
        defer rep.deinit();
        const spdx = rep.primary_license orelse "MISSING";
        const status = if (rep.blocked) "BLOCKED" else "OK";
        std.debug.print("  [{s}] {s} ({s}): spdx={s}, category={s}, license_file={s}, notice={s} -> {s}\n", .{
            e.kind.sectionPrefix(),
            e.name,
            if (e.isTransitive()) "transitive" else "direct",
            spdx,
            rep.primary_category.asString(),
            if (rep.has_license_file) "yes" else "no",
            if (rep.has_notice_file) "yes" else "no",
            status,
        });
        if (rep.blocked) {
            std.debug.print("    reason ({s}): {s}\n", .{
                rep.block_path orelse pkg.path,
                rep.block_reason orelse "disallowed by licenses policy",
            });
            blocked_count += 1;
        }
    }

    if (write_notices) {
        const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
        const proj_ver = if (m_opt) |*m| m.version else "0.1.0";
        const st = if (st_opt) |*s| s else {
            std.debug.print("qpk licenses: package store not installed; no notices written\n", .{});
            std.process.exit(2);
        };
        const notices_md = try manifest.generateNoticesForEntries(allocator, io, st, proj_name, proj_ver, entries);
        defer allocator.free(notices_md);
        try fetcher.writeNoticesFile(allocator, notices_path, notices_md);
        std.debug.print("qpk licenses: wrote attribution notices to '{s}'\n", .{notices_path});
    }

    if (blocked_count > 0) {
        std.debug.print("qpk licenses: FAIL ({d} package(s) blocked by license policy)\n", .{blocked_count});
        std.process.exit(2);
    }
    if (missing_count > 0) {
        std.debug.print("qpk licenses: FAIL ({d} package(s) not installed)\n", .{missing_count});
        std.process.exit(2);
    }
}

fn cmdNotices(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const write_file = parsed.has("--write");
    const out_path = parsed.get("--write") orelse "THIRD_PARTY_NOTICES.md";

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk notices", true, "");
    defer lf.deinit();

    const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
    const proj_ver = if (m_opt) |*m| m.version else "0.1.0";
    var st = store.Store.open(allocator, ".", .live) catch |err| switch (err) {
        error.NotInstalled => {
            std.debug.print("qpk notices: package store not installed (run `qpk install` first)\n", .{});
            return error.NotInstalled;
        },
        error.PathEscape => {
            std.debug.print("qpk notices: store path is a symlink or wrong type\n", .{});
            return error.PathEscape;
        },
        error.IoFailed => return error.IoFailed,
    };
    defer st.close();
    const entries = activeLockEntries(allocator, io, &lf, if (m_opt) |*m| m else null);
    const notices_md = try manifest.generateNoticesForEntries(allocator, io, &st, proj_name, proj_ver, entries);
    defer allocator.free(notices_md);

    if (write_file) {
        try fetcher.writeNoticesFile(allocator, out_path, notices_md);
        std.debug.print("qpk notices: wrote '{s}' ({d} package(s))\n", .{ out_path, entries.len });
    } else {
        try std.Io.File.stdout().writeStreamingAll(io, notices_md);
    }
}

fn runPublishGit(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    dir: []const u8,
    extra_args: []const []const u8,
    stdout_cap: usize,
) !tools.RunResult {
    return tools.run(allocator, io, .git_publish, .{
        .git_dir = dir,
        .git_args = extra_args,
        .stdout_cap_override = stdout_cap,
        .env_lookup = tools.EnvLookup.fromEnvironMap(base_env),
    });
}

fn runPublishGitWithStdin(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    dir: []const u8,
    extra_args: []const []const u8,
    stdin_bytes: []const u8,
) !tools.RunResult {
    return tools.run(allocator, io, .git_publish, .{
        .git_dir = dir,
        .git_args = extra_args,
        .stdin_data = stdin_bytes,
        .stdout_cap_override = 64 * 1024,
        .env_lookup = tools.EnvLookup.fromEnvironMap(base_env),
    });
}

fn gitRunSucceeded(res: tools.RunResult) bool {
    return switch (res.status) {
        .exited => |code| code == 0,
        else => false,
    };
}

fn stripSingleTrailingNewline(s: []const u8) []const u8 {
    if (s.len > 0 and s[s.len - 1] == '\n') return s[0 .. s.len - 1];
    return s;
}

fn hasLocalGitConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    repo_dir: []const u8,
    key: []const u8,
) bool {
    var res = runPublishGit(allocator, io, env_map, repo_dir, &.{ "config", "--local", "--get", key }, 256) catch return false;
    defer res.deinit(allocator);
    return gitRunSucceeded(res) and std.mem.trim(u8, res.stdout, " \t\r\n").len > 0;
}

/// Resolves the sanitized tagger identity line (`Name <email> epoch tz`) through git itself
/// (`git var GIT_COMMITTER_IDENT`), falling back to `quickpack-release` when repo-local
/// `user.name` or `user.email` is unset.
fn resolvePublishTaggerIdent(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    repo_dir: []const u8,
) ![]u8 {
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(allocator);
    if (!hasLocalGitConfig(allocator, io, env_map, repo_dir, "user.name")) {
        try args.appendSlice(allocator, &.{ "-c", "user.name=quickpack-release" });
    }
    if (!hasLocalGitConfig(allocator, io, env_map, repo_dir, "user.email")) {
        try args.appendSlice(allocator, &.{ "-c", "user.email=quickpack-release" });
    }
    try args.appendSlice(allocator, &.{ "var", "GIT_COMMITTER_IDENT" });

    var res = try runPublishGit(allocator, io, env_map, repo_dir, args.items, 4096);
    defer res.deinit(allocator);
    const ident = stripSingleTrailingNewline(res.stdout);
    if (!gitRunSucceeded(res) or ident.len == 0) {
        std.debug.print("qpk publish: git var GIT_COMMITTER_IDENT failed: {s}\n", .{std.mem.trim(u8, res.stderr, " \t\r\n")});
        return error.CommandFailed;
    }
    return allocator.dupe(u8, ident);
}

fn createAnnotatedTagObject(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    repo_dir: []const u8,
    pkg_name: []const u8,
    git_tag: []const u8,
    target_sha: []const u8,
    tagger_ident: []const u8,
) ![]u8 {
    const payload = try std.fmt.allocPrint(
        allocator,
        "object {s}\ntype commit\ntag {s}\ntagger {s}\n\nRelease {s}\n",
        .{ target_sha, git_tag, tagger_ident, git_tag },
    );
    defer allocator.free(payload);

    var res = try runPublishGitWithStdin(allocator, io, env_map, repo_dir, &.{"mktag"}, payload);
    defer res.deinit(allocator);
    if (!gitRunSucceeded(res)) {
        std.debug.print("qpk publish: git mktag failed for package '{s}' (tag '{s}'): {s}\n", .{ pkg_name, git_tag, std.mem.trim(u8, res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }
    const oid = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (!manifest.isFullCommitSha(oid)) {
        std.debug.print("qpk publish: git mktag returned invalid OID '{s}' for package '{s}' (tag '{s}')\n", .{ oid, pkg_name, git_tag });
        return error.CommandFailed;
    }
    return allocator.dupe(u8, oid);
}

const RefTxMode = enum { check_abort, apply_commit };

const RefTxEntry = struct {
    name: []const u8,
    tag: []const u8,
    oid: []const u8,
};

/// Single owner of the release ref transaction (`git update-ref --stdin`).
/// `--check` and `--apply` run the identical mktag + update-ref path, differing only
/// in the final verb (`abort` vs `commit`).
fn runPublishRefTransaction(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    repo_dir: []const u8,
    entries: []const RefTxEntry,
    mode: RefTxMode,
) !void {
    if (entries.len == 0) return;

    var tx_buf: std.ArrayList(u8) = .empty;
    defer tx_buf.deinit(allocator);
    try tx_buf.appendSlice(allocator, "start\n");
    for (entries) |entry| {
        const line = try std.fmt.allocPrint(allocator, "create refs/tags/{s} {s}\n", .{ entry.tag, entry.oid });
        defer allocator.free(line);
        try tx_buf.appendSlice(allocator, line);
    }
    const end_cmd = switch (mode) {
        .check_abort => "prepare\nabort\n",
        .apply_commit => "prepare\ncommit\n",
    };
    try tx_buf.appendSlice(allocator, end_cmd);

    var res = try runPublishGitWithStdin(allocator, io, env_map, repo_dir, &.{ "update-ref", "--stdin" }, tx_buf.items);
    defer res.deinit(allocator);

    if (!gitRunSucceeded(res)) {
        const err_msg = std.mem.trim(u8, res.stderr, " \t\r\n");
        var matched: ?RefTxEntry = null;
        for (entries) |entry| {
            const needle = std.fmt.allocPrint(allocator, "refs/tags/{s}", .{entry.tag}) catch null;
            defer if (needle) |n| allocator.free(n);
            if (needle) |n| {
                if (std.mem.indexOf(u8, err_msg, n) != null) {
                    matched = entry;
                    break;
                }
            }
        }
        if (matched) |e| {
            std.debug.print("qpk publish: git ref transaction failed for package '{s}' (tag '{s}'): {s}\n", .{ e.name, e.tag, err_msg });
        } else {
            var names_buf: std.ArrayList(u8) = .empty;
            defer names_buf.deinit(allocator);
            for (entries, 0..) |entry, idx| {
                if (idx > 0) names_buf.appendSlice(allocator, ", ") catch {};
                names_buf.appendSlice(allocator, entry.name) catch {};
            }
            std.debug.print("qpk publish: git ref transaction failed for package(s) [{s}]: {s}\n", .{ names_buf.items, err_msg });
        }
        return error.CommandFailed;
    }
}

fn rollbackCreatedTags(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    repo_dir: []const u8,
    entries: []const RefTxEntry,
) void {
    if (entries.len == 0) return;
    var tx_buf: std.ArrayList(u8) = .empty;
    defer tx_buf.deinit(allocator);
    tx_buf.appendSlice(allocator, "start\n") catch return;
    for (entries) |entry| {
        const line = std.fmt.allocPrint(allocator, "delete refs/tags/{s}\n", .{entry.tag}) catch return;
        defer allocator.free(line);
        tx_buf.appendSlice(allocator, line) catch return;
    }
    tx_buf.appendSlice(allocator, "prepare\ncommit\n") catch return;
    var res = runPublishGitWithStdin(allocator, io, env_map, repo_dir, &.{ "update-ref", "--stdin" }, tx_buf.items) catch null;
    if (res) |*r| r.deinit(allocator);
}

fn commitHasMonorepoPackages(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    toplevel: []const u8,
    commit_sha: []const u8,
) !bool {
    var res = runPublishGit(allocator, io, env_map, toplevel, &.{ "ls-tree", "-r", "-z", "--name-only", commit_sha, "--", "packages" }, 256 * 1024) catch |err| {
        std.debug.print("qpk publish: failed to inspect monorepo packages in commit {s} ({s})\n", .{ commit_sha, @errorName(err) });
        return error.CommandFailed;
    };
    defer res.deinit(allocator);
    if (!gitRunSucceeded(res)) {
        std.debug.print("qpk publish: git ls-tree failed while deciding root tag scope for commit {s}: {s}\n", .{ commit_sha, std.mem.trim(u8, res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }
    var entries = std.mem.splitScalar(u8, res.stdout, 0);
    while (entries.next()) |entry| {
        if (entry.len == 0) continue;
        if (std.mem.endsWith(u8, entry, "/" ++ manifest.MANIFEST_FILE)) return true;
    }
    return false;
}

fn makeTempPublishDir(
    allocator: std.mem.Allocator,
    _: std.Io,
    env_map: *const std.process.Environ.Map,
) ![]u8 {
    const tmp_base = std.mem.trimEnd(u8, env_map.get("TMPDIR") orelse "/tmp", "/");
    const parent = if (tmp_base.len > 0) tmp_base else "/tmp";
    const tmp_z = activation.temporary(allocator, parent) catch return error.CommandFailed;
    defer allocator.free(tmp_z);
    return allocator.dupe(u8, tmp_z);
}

const PublishValidation = struct {
    publishable: bool,
    name: []u8,
    tag: ?[]u8,

    fn deinit(self: *PublishValidation, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        if (self.tag) |s| allocator.free(s);
    }
};

fn validatePublishPackage(
    allocator: std.mem.Allocator,
    io: std.Io,
    validate_dir: []const u8,
    is_subdir: bool,
    is_monorepo_root: bool,
) !PublishValidation {
    const mpath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ validate_dir, manifest.MANIFEST_FILE });
    defer allocator.free(mpath);
    var pkg_dir_h = fsopen.openDir(allocator, fsopen.CWD, validate_dir, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => {
            std.debug.print("qpk publish: '{s}' not found\n", .{mpath});
            return error.ManifestNotFound;
        },
        else => {
            std.debug.print("qpk publish: cannot open '{s}': {s}\n", .{ validate_dir, @errorName(err) });
            return err;
        },
    };
    defer pkg_dir_h.close();
    const mtext = fsopen.readAlloc(allocator, pkg_dir_h.fd, manifest.MANIFEST_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => {
            std.debug.print("qpk publish: '{s}' not found\n", .{mpath});
            return error.ManifestNotFound;
        },
        else => {
            std.debug.print("qpk publish: failed to read '{s}': {s}\n", .{ mpath, @errorName(err) });
            return err;
        },
    };
    defer allocator.free(mtext);
    if (!std.unicode.utf8ValidateSlice(mtext)) {
        std.debug.print("qpk publish: '{s}' is not valid UTF-8\n", .{mpath});
        return error.InvalidManifest;
    }
    var m = try manifest.Manifest.parseFromYaml(allocator, mtext);
    defer m.deinit();

    if (!m.has_package_section or !m.has_explicit_name) {
        std.debug.print("qpk publish: '{s}' must declare explicit package.name\n", .{mpath});
        return error.InvalidName;
    }
    if (!manifest.isSafeName(m.name)) {
        std.debug.print("qpk publish: invalid package.name '{s}'\n", .{m.name});
        return error.InvalidName;
    }
    if (!m.has_explicit_version) {
        std.debug.print("qpk publish: '{s}' must declare explicit package.version\n", .{mpath});
        return error.InvalidVersion;
    }

    const pv = semver.Version.parse(m.version) catch {
        std.debug.print("qpk publish: invalid SemVer package.version '{s}'\n", .{m.version});
        return error.InvalidVersion;
    };
    const target_ver = try pv.formatAlloc(allocator);
    defer allocator.free(target_ver);

    const name_dup = try allocator.dupe(u8, m.name);
    errdefer allocator.free(name_dup);

    if (!m.publishable) {
        std.debug.print("qpk publish: package '{s}' has publish: false (not publishable)\n", .{name_dup});
        return .{
            .publishable = false,
            .name = name_dup,
            .tag = null,
        };
    }

    for (m.deps.items) |*dep| {
        if (fetcher.releaseInputError(allocator, dep)) |why| {
            std.debug.print("qpk publish: dependency '{s}' refused: {s}\n", .{ dep.name, why });
            return error.UnpinnedDependency;
        }
    }

    try fetcher.runParanoidScan(allocator, validate_dir, m.name);

    const policy_opt: ?*const license.LicensePolicy = if (m.license_policy) |*lp| lp else null;
    const pkg_lic = try fetcher.runLicenseCheck(allocator, io, validate_dir, m.name, .lib, policy_opt);
    if (pkg_lic) |pl| allocator.free(pl);

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ validate_dir, manifest.LOCK_FILE });
    defer allocator.free(lock_path);
    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, lock_path, "qpk publish", true, "");
    defer lf.deinit();
    try fetcher.validatePublishLock(allocator, &m, &lf);

    var pst: ?store.Store = store.Store.openOptional(allocator, validate_dir, .live) catch |err| switch (err) {
        error.PathEscape => {
            std.debug.print("qpk publish: store path is a symlink or wrong type\n", .{});
            return error.PathEscape;
        },
        error.IoFailed => return error.IoFailed,
        error.NotInstalled => null,
    };
    defer if (pst) |*s| s.close();
    const pub_entries = activeLockEntries(allocator, io, &lf, &m);
    if (pst == null and pub_entries.len > 0) {
        std.debug.print("qpk publish: package store not installed\n", .{});
        return error.NotInstalled;
    }

    for (pub_entries) |*e| {
        const s = if (pst) |*ps| ps else {
            std.debug.print("qpk publish: package store not installed\n", .{});
            return error.NotInstalled;
        };
        var pkg = s.openPackage(e.kind, e.name) catch |err| switch (err) {
            error.NotInstalled => {
                std.debug.print("qpk publish: package '{s}' not installed\n", .{e.name});
                return error.NotInstalled;
            },
            error.PathEscape => {
                std.debug.print("qpk publish: package folder for '{s}' is a symlink or wrong type\n", .{e.name});
                return error.PathEscape;
            },
            error.IoFailed => return error.IoFailed,
        };
        defer pkg.close();
        const is_code = e.kind == .backend or e.kind == .kernel or e.kind == .lib;
        var rep = try license.checkPackageLicense(allocator, io, &pkg, is_code, policy_opt);
        defer rep.deinit();
        if (rep.blocked) {
            std.debug.print("qpk: [LICENSE BLOCKED] '{s}' ({s}): detected '{s}' — {s}\n", .{
                e.name,
                rep.block_path orelse pkg.path,
                rep.block_spdx orelse "UNKNOWN",
                rep.block_reason orelse "disallowed license",
            });
            return error.LicenseCheckFailed;
        }
    }

    const lic_s = m.license orelse "";
    if (!std.mem.eql(u8, lic_s, "Apache-2.0")) {
        std.debug.print("qpk publish: package.license must be Apache-2.0 (found '{s}')\n", .{lic_s});
        return error.InvalidLicensePolicy;
    }

    const is_scoped = is_subdir or is_monorepo_root;
    const git_tag = try semver.formatPublishTagAlloc(allocator, m.name, target_ver, is_scoped);
    errdefer allocator.free(git_tag);

    return .{
        .publishable = true,
        .name = name_dup,
        .tag = git_tag,
    };
}

fn writeStdoutFmt(allocator: std.mem.Allocator, io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    const line = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(line);
    try std.Io.File.stdout().writeStreamingAll(io, line);
}

fn lessThanStrings(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

const AllPkgEntry = struct {
    rel: []u8,
    name: []u8,
    tag: []u8,
    skip_existing: bool = false,

    fn deinit(self: *AllPkgEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.rel);
        allocator.free(self.name);
        allocator.free(self.tag);
    }
};

const PublishWorktree = struct {
    top: []u8,
    head: []u8,

    fn deinit(self: *PublishWorktree, allocator: std.mem.Allocator) void {
        allocator.free(self.top);
        allocator.free(self.head);
    }
};

/// Single owner of publish scope resolution: refuses anything other than the top directory of a
/// git worktree (rejects `.git`, bare repositories, non-git paths, and subdirectories) and pins
/// the target commit SHA once. Separate `rev-parse` calls preserve embedded `\r` and avoid
/// newline ambiguity in repository paths.
fn resolvePublishWorktree(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
) !PublishWorktree {
    var inside_res = runPublishGit(allocator, io, env_map, ".", &.{ "rev-parse", "--is-inside-work-tree" }, 64) catch |err| {
        std.debug.print("qpk publish: failed to inspect git worktree ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer inside_res.deinit(allocator);
    if (!gitRunSucceeded(inside_res) or !std.mem.eql(u8, stripSingleTrailingNewline(inside_res.stdout), "true")) {
        std.debug.print("qpk publish: current directory is not inside a git worktree\n", .{});
        return error.CommandFailed;
    }

    var pref_res = runPublishGit(allocator, io, env_map, ".", &.{ "rev-parse", "--show-prefix" }, 4096) catch |err| {
        std.debug.print("qpk publish: failed to inspect worktree prefix ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer pref_res.deinit(allocator);
    if (!gitRunSucceeded(pref_res) or stripSingleTrailingNewline(pref_res.stdout).len != 0) {
        std.debug.print("qpk publish: must run from the top of the git worktree (subdirectory refused)\n", .{});
        return error.CommandFailed;
    }

    var top_res = runPublishGit(allocator, io, env_map, ".", &.{ "rev-parse", "--show-toplevel" }, 4096) catch |err| {
        std.debug.print("qpk publish: failed to resolve worktree top ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer top_res.deinit(allocator);
    if (!gitRunSucceeded(top_res)) {
        std.debug.print("qpk publish: cannot resolve git worktree top: {s}\n", .{std.mem.trim(u8, top_res.stderr, " \t\r\n")});
        return error.CommandFailed;
    }
    const top_val = stripSingleTrailingNewline(top_res.stdout);
    if (top_val.len == 0) {
        std.debug.print("qpk publish: empty git worktree top\n", .{});
        return error.CommandFailed;
    }
    const top = try allocator.dupe(u8, top_val);
    errdefer allocator.free(top);

    var sha_res = runPublishGit(allocator, io, env_map, top, &.{ "rev-parse", "--verify", "HEAD^{commit}" }, 256) catch |err| {
        std.debug.print("qpk publish: failed to resolve HEAD commit ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer sha_res.deinit(allocator);
    if (!gitRunSucceeded(sha_res)) {
        std.debug.print("qpk publish: cannot resolve HEAD commit: {s}\n", .{std.mem.trim(u8, sha_res.stderr, " \t\r\n")});
        return error.CommandFailed;
    }
    const head_val = stripSingleTrailingNewline(sha_res.stdout);
    if (!manifest.isFullCommitSha(head_val)) {
        std.debug.print("qpk publish: invalid HEAD commit SHA '{s}'\n", .{head_val});
        return error.CommandFailed;
    }
    const head = try allocator.dupe(u8, head_val);
    errdefer allocator.free(head);

    return .{ .top = top, .head = head };
}

fn cmdPublish(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const env_map = ctx.env;
    const has_check = parsed.has("--check");
    const has_apply = parsed.has("--apply");
    if (!has_check and !has_apply) {
        std.debug.print("qpk publish: expected exactly one mode flag (--check or --apply)\n", .{});
        cli_args.printUsage(allocator, parsed.parent, parsed.spec);
        return error.InvalidArgs;
    }
    const check_only = has_check;

    var wt = try resolvePublishWorktree(allocator, io, env_map);
    defer wt.deinit(allocator);

    const is_monorepo = try commitHasMonorepoPackages(allocator, io, env_map, wt.top, wt.head);

    var discovered: std.ArrayList([]u8) = .empty;
    defer {
        for (discovered.items) |p| allocator.free(p);
        discovered.deinit(allocator);
    }

    const stage_dir = try makeTempPublishDir(allocator, io, env_map);
    defer {
        std.Io.Dir.cwd().deleteTree(io, stage_dir) catch {};
        allocator.free(stage_dir);
    }
    const inspect_root = try std.fmt.allocPrint(allocator, "{s}/tree", .{stage_dir});
    defer allocator.free(inspect_root);
    try publish_odb.extractCommitTreeFromOdb(
        allocator,
        io,
        tools.EnvLookup.fromEnvironMap(env_map),
        wt.top,
        wt.head,
        inspect_root,
        &discovered,
    );

    if (discovered.items.len == 0) {
        std.debug.print("error: no tracked quickpack.yaml manifests found\n", .{});
        return error.ManifestNotFound;
    }
    std.mem.sort([]u8, discovered.items, {}, lessThanStrings);

    var packages: std.ArrayList(AllPkgEntry) = .empty;
    defer {
        for (packages.items) |*p| p.deinit(allocator);
        packages.deinit(allocator);
    }
    var skipped: std.ArrayList([]u8) = .empty;
    defer {
        for (skipped.items) |s| allocator.free(s);
        skipped.deinit(allocator);
    }
    var had_errors = false;

    for (discovered.items) |rel| {
        const pkg_path = if (std.mem.eql(u8, rel, "."))
            try allocator.dupe(u8, inspect_root)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ inspect_root, rel });
        defer allocator.free(pkg_path);

        const is_sub = !std.mem.eql(u8, rel, ".");
        const is_mroot = !is_sub and is_monorepo;

        var vres = validatePublishPackage(allocator, io, pkg_path, is_sub, is_mroot) catch |err| {
            std.debug.print("error: {s}: qpk publish validation failed ({s})\n", .{ rel, @errorName(err) });
            had_errors = true;
            continue;
        };
        defer vres.deinit(allocator);

        if (!vres.publishable) {
            try skipped.append(allocator, try allocator.dupe(u8, rel));
            continue;
        }

        for (packages.items) |prev| {
            if (std.mem.eql(u8, prev.name, vres.name)) {
                std.debug.print("error: {s}: duplicate package name '{s}' (also in {s})\n", .{ rel, vres.name, prev.rel });
                had_errors = true;
            }
            if (std.mem.eql(u8, prev.tag, vres.tag.?)) {
                std.debug.print("error: {s}: duplicate tag '{s}' (also in {s})\n", .{ rel, vres.tag.?, prev.rel });
                had_errors = true;
            }
        }

        try packages.append(allocator, .{
            .rel = try allocator.dupe(u8, rel),
            .name = try allocator.dupe(u8, vres.name),
            .tag = try allocator.dupe(u8, vres.tag.?),
        });
    }

    if (had_errors) return error.CommandFailed;
    if (packages.items.len == 0) {
        std.debug.print("error: no publishable packages found\n", .{});
        return error.NotPublishable;
    }

    for (packages.items) |*p| {
        const peeled_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}^{{commit}}", .{p.tag});
        defer allocator.free(peeled_ref);
        var peeled = try runPublishGit(allocator, io, env_map, wt.top, &.{ "rev-parse", "--verify", "--quiet", peeled_ref }, 256);
        defer peeled.deinit(allocator);
        if (gitRunSucceeded(peeled)) {
            const sha = std.mem.trim(u8, peeled.stdout, " \t\r\n");
            if (std.mem.eql(u8, sha, wt.head)) {
                p.skip_existing = true;
            } else {
                std.debug.print("error: tag {s} already exists at {s}, not HEAD {s}\n", .{ p.tag, sha, wt.head });
            }
        } else {
            const raw_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{p.tag});
            defer allocator.free(raw_ref);
            var exists = try runPublishGit(allocator, io, env_map, wt.top, &.{ "show-ref", "--verify", "--quiet", raw_ref }, 256);
            defer exists.deinit(allocator);
            if (gitRunSucceeded(exists)) {
                std.debug.print("error: tag {s} already exists but does not point to a commit\n", .{p.tag});
            }
        }
    }

    var tx_entries: std.ArrayList(RefTxEntry) = .empty;
    defer {
        for (tx_entries.items) |e| allocator.free(e.oid);
        tx_entries.deinit(allocator);
    }

    var has_pending = false;
    for (packages.items) |p| {
        if (!p.skip_existing) {
            has_pending = true;
            break;
        }
    }

    if (has_pending) {
        const tagger_ident = try resolvePublishTaggerIdent(allocator, io, env_map, wt.top);
        defer allocator.free(tagger_ident);

        for (packages.items) |p| {
            if (p.skip_existing) continue;
            const tag_oid = try createAnnotatedTagObject(
                allocator,
                io,
                env_map,
                wt.top,
                p.name,
                p.tag,
                wt.head,
                tagger_ident,
            );
            errdefer allocator.free(tag_oid);
            try tx_entries.append(allocator, .{ .name = p.name, .tag = p.tag, .oid = tag_oid });
        }

        const tx_mode: RefTxMode = if (check_only) .check_abort else .apply_commit;
        try runPublishRefTransaction(allocator, io, env_map, wt.top, tx_entries.items, tx_mode);
    }

    if (check_only) {
        for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s} (publish: false)\n", .{s});
        for (packages.items) |p| try writeStdoutFmt(allocator, io, "ok {s} ({s})\n", .{ p.tag, p.rel });
        try writeStdoutFmt(allocator, io, "tag-qpk-packages: {d} package manifest(s) valid\n", .{packages.items.len});
        return;
    }

    for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s} (publish: false)\n", .{s});
    for (packages.items) |p| try writeStdoutFmt(allocator, io, "publish-check {s}: ok\n", .{p.tag});

    for (tx_entries.items) |entry| {
        const tag_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}^{{commit}}", .{entry.tag});
        defer allocator.free(tag_ref);
        var verify_res = runPublishGit(allocator, io, env_map, wt.top, &.{ "rev-parse", "--verify", "--quiet", tag_ref }, 256) catch {
            rollbackCreatedTags(allocator, io, env_map, wt.top, tx_entries.items);
            std.debug.print("qpk publish: created tag '{s}' does not point at validated commit {s}\n", .{ entry.tag, wt.head });
            return error.CommandFailed;
        };
        defer verify_res.deinit(allocator);
        const tagged_sha = std.mem.trim(u8, verify_res.stdout, " \t\r\n");
        if (!gitRunSucceeded(verify_res) or !std.mem.eql(u8, tagged_sha, wt.head)) {
            rollbackCreatedTags(allocator, io, env_map, wt.top, tx_entries.items);
            std.debug.print("qpk publish: created tag '{s}' does not point at validated commit {s}\n", .{ entry.tag, wt.head });
            return error.CommandFailed;
        }
    }

    var to_push: std.ArrayList([]const u8) = .empty;
    defer to_push.deinit(allocator);
    for (packages.items) |p| {
        if (p.skip_existing) {
            try writeStdoutFmt(allocator, io, "skip {s} (already points at HEAD)\n", .{p.tag});
        } else {
            try to_push.append(allocator, p.tag);
            try writeStdoutFmt(allocator, io, "created annotated tag {s} -> {s}\n", .{ p.tag, wt.head });
        }
    }

    if (to_push.items.len > 0) {
        var push_buf: std.ArrayList(u8) = .empty;
        defer push_buf.deinit(allocator);
        try push_buf.appendSlice(allocator, "git push origin");
        for (to_push.items) |t| {
            try push_buf.append(allocator, ' ');
            try push_buf.appendSlice(allocator, t);
        }
        try push_buf.append(allocator, '\n');
        try std.Io.File.stdout().writeStreamingAll(io, push_buf.items);
    } else {
        try writeStdoutFmt(allocator, io, "all {d} package tag(s) already point at HEAD; nothing to push\n", .{packages.items.len});
    }
}

fn cmdList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cli_recipes = try parsed.getAllAlloc(allocator, "--recipe");
    defer allocator.free(cli_recipes);

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var rc = try collectAndApplyRecipes(allocator, io, ctx.cli_env.targetEnv(), &m, cli_recipes, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);

    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk list", true, "");
    defer lf.deinit();

    std.debug.print("Package: {s}@{s}\n", .{ m.name, m.version });
    if (rc.applied.applied_names.items.len > 0) {
        std.debug.print("Active recipes:", .{});
        for (rc.applied.applied_names.items) |rn| std.debug.print(" {s}", .{rn});
        std.debug.print("\n", .{});
    }
    if (m.toolchain) |tc| {
        std.debug.print("Toolchain: quicksilver={s} ({s})\n", .{ tc.quicksilver, tc.repo });
    }
    if (m.entrypoints.count() > 0) {
        std.debug.print("Entrypoints ({d}):\n", .{m.entrypoints.count()});
        var ep_it = m.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            if (kv.value_ptr.symbol) |sym| {
                std.debug.print("  {s}: {s} ({s})\n", .{ kv.key_ptr.*, kv.value_ptr.library, sym });
            } else {
                std.debug.print("  {s}: {s}\n", .{ kv.key_ptr.*, kv.value_ptr.library });
            }
        }
    }
    const list_entries: []const manifest.LockEntry = blk_le: {
        if (!lf.isLegacy()) {
            if (try lf.resolveActiveSection(allocator, &m, rc.probe.endpoint, &rc.probe.device_profile)) |sec| {
                break :blk_le sec.entries.items;
            }
        }
        break :blk_le lf.defaultEntries();
    };
    std.debug.print("Dependencies ({d}):\n", .{m.deps.items.len});
    for (m.deps.items) |d| {
        const rel = try store.lockInstallPath(allocator, d.kind, d.name);
        defer allocator.free(rel);
        const lock_ent: ?*const manifest.LockEntry = blk_fe: {
            for (list_entries) |*cand| {
                if (std.mem.eql(u8, cand.name, d.name)) break :blk_fe cand;
            }
            break :blk_fe null;
        };

        std.debug.print("  [{s}] {s} ({s}", .{ d.kind.sectionPrefix(), d.name, d.source.asString() });
        if (d.subdir) |sd| {
            std.debug.print(", subdir={s}", .{sd});
        }
        if (d.version) |ver_range| {
            std.debug.print(", version={s}", .{ver_range});
        } else if (d.rev) |rv| {
            std.debug.print(", rev={s}", .{rv});
        }
        if (d.applied_recipe) |rn| {
            std.debug.print(", recipe={s}", .{rn});
        }
        if (d.patches.items.len > 0) {
            std.debug.print(", patches={d}", .{d.patches.items.len});
        }
        if (lock_ent) |le| {
            if (le.adapter) |ad| {
                std.debug.print(", adapter={s}", .{ad});
            }
            if (d.applied_recipe == null) {
                if (le.recipe) |lr| std.debug.print(", locked_recipe={s}", .{lr});
            }
            if (d.patches.items.len == 0 and le.patches.items.len > 0) {
                std.debug.print(", locked_patches={d}", .{le.patches.items.len});
            }
            const disp_ver = le.displayVersionAlloc(allocator, null) catch null;
            defer if (disp_ver) |v| allocator.free(v);
            if (disp_ver) |lv| {
                if (le.commit) |lc| {
                    std.debug.print(", locked={s}@{s}", .{ lv, lc[0..@min(lc.len, 12)] });
                } else {
                    std.debug.print(", locked={s}", .{lv});
                }
            } else if (le.commit) |lc| {
                std.debug.print(", locked={s}", .{lc[0..@min(lc.len, 12)]});
            } else if (le.sha256.len > 0) {
                std.debug.print(", sha256={s}", .{le.sha256[0..@min(le.sha256.len, 12)]});
            }
        } else {
            std.debug.print(", unlocked", .{});
        }
        std.debug.print(") -> {s}\n", .{rel});

        var ancestors: [32][]const u8 = undefined;
        ancestors[0] = m.name;
        ancestors[1] = d.name;
        printTransitiveTree(allocator, list_entries, d.name, 1, &ancestors, 2);
    }
    if (m.scripts.items.len > 0) {
        std.debug.print("Scripts ({d}):\n", .{m.scripts.items.len});
        for (m.scripts.items) |s| {
            std.debug.print("  {s}: {s}\n", .{ s.name, s.cmd });
        }
    }
}

fn cmdRuntimeList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    try runtime_mod.listVersions(ctx.gpa, ctx.cli_env.homeEnv());
}

fn cmdRuntimeWhich(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    const cur = try runtime_mod.activeRuntimeDir(ctx.gpa, ctx.cli_env.homeEnv());
    defer ctx.gpa.free(cur);
    std.debug.print("{s}\n", .{cur});
}

fn cmdRuntimeUse(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    try runtime_mod.useVersion(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), parsed.positional(0).?);
}

fn cmdRuntimeRollback(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runtime_mod.rollbackVersion(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), parsed.positional(0).?);
}

fn cmdRuntimeApprove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    var ver: []const u8 = "main";
    var repo: []const u8 = manifest.DEFAULT_QS_REPO;
    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    if (m_opt) |m| {
        if (m.toolchain) |tc| {
            ver = tc.quicksilver;
            repo = tc.repo;
        }
    }
    if (parsed.get("--repo")) |r| repo = r;
    if (parsed.positional(0)) |v| ver = v;
    const sha = parsed.get("--commit") orelse {
        std.debug.print("qpk runtime approve: --commit <40-char-sha> is required\n", .{});
        return error.InvalidCommitPin;
    };
    try runtime_mod.approveVersion(allocator, io, ctx.cli_env.homeEnv(), ctx.cli_env.buildPath(), ver, repo, sha);
}

fn cmdRuntimeInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    var ver: []const u8 = "main";
    var repo: []const u8 = manifest.DEFAULT_QS_REPO;
    var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
    defer if (m_opt) |*m| m.deinit();
    if (m_opt) |m| {
        if (m.toolchain) |tc| {
            ver = tc.quicksilver;
            repo = tc.repo;
        }
    }
    if (parsed.get("--repo")) |r| repo = r;
    if (parsed.positional(0)) |v| ver = v;
    const expected_commit = parsed.get("--commit");
    if (!parsed.has("--allow-builds")) {
        std.debug.print("Runtime compilation requires --allow-builds and a commit-bound approval (--commit <sha> or `qpk runtime approve <version> --commit <sha>`).\n", .{});
        return error.BuildApprovalRequired;
    }
    const installed_dir = try runtime_mod.installVersion(allocator, io, ctx.cli_env.homeEnv(), ctx.cli_env.buildPath(), ver, repo, expected_commit, ctx.cli_env.toolEnv());
    allocator.free(installed_dir);
    try runtime_mod.useVersion(allocator, io, ctx.cli_env.homeEnv(), ver);
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

fn joinAbsPath(allocator: std.mem.Allocator, base: []const u8, child: []const u8) ![]u8 {
    if (std.mem.eql(u8, base, "/")) {
        return std.fmt.allocPrint(allocator, "/{s}", .{child});
    }
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, child });
}

fn hasStoreDirSegment(path: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, manifest.STORE_DIR)) return true;
    }
    return false;
}

const ProjectRoot = struct {
    root: []u8,
    found: bool,
};

fn findScanProjectRoot(allocator: std.mem.Allocator, cwd_real: []const u8) !ProjectRoot {
    var cur: []const u8 = cwd_real;
    while (true) {
        if (!hasStoreDirSegment(cur)) {
            const cand = try joinAbsPath(allocator, cur, manifest.MANIFEST_FILE);
            defer allocator.free(cand);
            if (fsopen.statNoFollow(allocator, fsopen.CWD, cand)) |st| {
                if (st.kind == .file) {
                    return .{ .root = try allocator.dupe(u8, cur), .found = true };
                }
            } else |_| {}
        }
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
    return .{ .root = try allocator.dupe(u8, cwd_real), .found = false };
}

const ResolvedScanTarget = struct {
    path: []u8,
    is_symlink: bool,
};

fn resolveScanTarget(allocator: std.mem.Allocator, cwd_real: []const u8, raw_arg: []const u8) !ResolvedScanTarget {
    if (raw_arg.len == 0) {
        return .{ .path = try allocator.dupe(u8, ""), .is_symlink = false };
    }
    const clean = trimTrailingSlashes(raw_arg);
    if (fsopen.statNoFollow(allocator, fsopen.CWD, clean)) |st| {
        if (st.kind == .symlink) {
            const parent_in = std.fs.path.dirname(clean) orelse ".";
            const leaf = std.fs.path.basename(clean);
            if (fetcher.realpathAlloc(allocator, parent_in)) |parent_real| {
                defer allocator.free(parent_real);
                return .{ .path = try joinAbsPath(allocator, parent_real, leaf), .is_symlink = true };
            } else |_| {}
            const fallback = if (clean[0] == '/')
                try allocator.dupe(u8, clean)
            else
                try joinAbsPath(allocator, cwd_real, clean);
            return .{ .path = fallback, .is_symlink = true };
        }
        if (fetcher.realpathAlloc(allocator, clean)) |real| {
            return .{ .path = real, .is_symlink = false };
        } else |_| {}
    } else |_| {
        // Target missing or unreadable: still resolve parent so store-root identity stays consistent
        // after `chdir(project_root)` (e.g. `./.quickpack` before any install).
        const parent_in = std.fs.path.dirname(clean) orelse ".";
        const leaf = std.fs.path.basename(clean);
        if (leaf.len > 0 and !std.mem.eql(u8, leaf, ".") and !std.mem.eql(u8, leaf, "..")) {
            if (fetcher.realpathAlloc(allocator, parent_in)) |parent_real| {
                defer allocator.free(parent_real);
                return .{ .path = try joinAbsPath(allocator, parent_real, leaf), .is_symlink = false };
            } else |_| {}
        }
    }
    const fallback = if (clean[0] == '/')
        try allocator.dupe(u8, clean)
    else
        try joinAbsPath(allocator, cwd_real, clean);
    return .{ .path = fallback, .is_symlink = false };
}

fn clearTrustedSet(allocator: std.mem.Allocator, set: *std.StringHashMapUnmanaged(void)) void {
    var it = set.keyIterator();
    while (it.next()) |k| allocator.free(k.*);
    set.deinit(allocator);
    set.* = .empty;
}

const ScanStoreTrust = struct {
    lease: ?activation.ReaderLease = null,
    lockfile: ?manifest.Lockfile = null,
    trusted_files: std.StringHashMapUnmanaged(void) = .empty,

    fn deinit(self: *ScanStoreTrust, gpa: std.mem.Allocator) void {
        clearTrustedSet(gpa, &self.trusted_files);
        if (self.lockfile) |*lf| lf.deinit();
        if (self.lease) |*sl| sl.deinit();
    }
};

fn verifyStoreTrusted(
    gpa: std.mem.Allocator,
    store_root_path: []const u8,
    entries: []const manifest.LockEntry,
    trusted_files: *std.StringHashMapUnmanaged(void),
) !void {
    const wired_kinds = [_]manifest.DepKind{ .backend, .kernel };
    try fetcher.verifyGenerationEntries(gpa, manifest.STORE_DIR, entries, &wired_kinds);
    try fetcher.runtimeLibrariesEntries(gpa, store_root_path, entries, null, trusted_files);
}

/// Single owner for `qpk scan` lockfile validation and verified-store native trust.
/// Used identically for store-root (`qpk scan .quickpack`) and project-root (`qpk scan .`) targets:
/// - A present but malformed, unreadable, or directory `quickpack.lock` always fails closed.
/// - A missing `quickpack.lock` grants zero store trust and lets scanning continue.
/// - Any store lease/read/verification failure (symlinked `.quickpack`, unreadable package file,
///   hash mismatch, missing package, etc.) revokes store binary trust so the scanner still runs
///   and reports all HIGH findings instead of aborting with zero findings.
fn buildScanTrust(
    gpa: std.mem.Allocator,
    io: std.Io,
    store_root_path: []const u8,
) !ScanStoreTrust {
    const resolution = @import("resolution.zig");

    var out: ScanStoreTrust = .{};
    errdefer out.deinit(gpa);

    var store_accessible = true;
    out.lease = fetcher.openReaderLease(gpa, io) catch |err| switch (err) {
        error.PathEscape, error.AccessDenied => blk_l: {
            std.debug.print("qpk scan: store verification failed ({s}); trusting no store binaries\n", .{@errorName(err)});
            store_accessible = false;
            break :blk_l null;
        },
        else => return err,
    };

    const lock_present = blk_lp: {
        if (fsopen.statNoFollow(gpa, fsopen.CWD, manifest.LOCK_FILE)) |_| {
            break :blk_lp true;
        } else |err| switch (err) {
            fsopen.Error.NotFound => {
                if (store_accessible) {
                    std.debug.print("qpk scan: store verification skipped (no lockfile); trusting no store binaries\n", .{});
                }
                break :blk_lp false;
            },
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => break :blk_lp true,
        }
    };
    if (!lock_present) return out;

    out.lockfile = try resolution.loadReader(gpa, io, manifest.LOCK_FILE, "qpk scan", false, "");
    if (!store_accessible) return out;

    const lf = &out.lockfile.?;
    const scan_entries = activeLockEntries(gpa, io, lf, null);
    if (scan_entries.len == 0) {
        std.debug.print("qpk scan: store has no wired libraries\n", .{});
        return out;
    }

    const verify_ok = blk_v: {
        verifyStoreTrusted(gpa, store_root_path, scan_entries, &out.trusted_files) catch |err| {
            if (err == error.OutOfMemory) return err;
            clearTrustedSet(gpa, &out.trusted_files);
            std.debug.print("qpk scan: store verification failed ({s}); trusting no store binaries\n", .{@errorName(err)});
            break :blk_v false;
        };
        break :blk_v true;
    };
    if (verify_ok and out.trusted_files.count() == 0) {
        std.debug.print("qpk scan: store has no wired libraries\n", .{});
    }
    return out;
}

fn cmdScan(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const targets = parsed.positionals.items;
    const cwd_real = try fetcher.realpathAlloc(gpa, ".");
    defer gpa.free(cwd_real);

    const proj = try findScanProjectRoot(gpa, cwd_real);
    defer gpa.free(proj.root);

    const store_root_path = try joinAbsPath(gpa, proj.root, manifest.STORE_DIR);
    defer gpa.free(store_root_path);

    var resolved_targets: std.ArrayListUnmanaged(ResolvedScanTarget) = .empty;
    defer {
        for (resolved_targets.items) |rt| gpa.free(rt.path);
        resolved_targets.deinit(gpa);
    }
    if (targets.len == 0) {
        try resolved_targets.append(gpa, try resolveScanTarget(gpa, cwd_real, store_root_path));
    } else {
        for (targets) |arg| {
            try resolved_targets.append(gpa, try resolveScanTarget(gpa, cwd_real, arg));
        }
    }

    const proj_z = try gpa.dupeSentinel(u8, proj.root, 0);
    defer gpa.free(proj_z);
    if (std.c.chdir(proj_z.ptr) != 0) return error.IoFailed;

    var root_m_opt: ?manifest.Manifest = if (proj.found) (readManifest(gpa, io) catch null) else null;
    defer if (root_m_opt) |*rm| rm.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (root_m_opt) |*rm|
        (if (rm.license_policy) |*lp| lp else null)
    else
        null;

    var total_files: usize = 0;
    var total_bytes: u64 = 0;
    var total_high: usize = 0;
    var total_medium: usize = 0;
    var had_error = false;

    for (resolved_targets.items) |rt| {
        const is_project_root = proj.found and !rt.is_symlink and std.mem.eql(u8, rt.path, proj.root);
        const is_store_root = std.mem.eql(u8, rt.path, store_root_path);
        const mode: scanner.ScanMode = if (is_project_root) .project else .package;
        const needs_trust = is_store_root or is_project_root;

        var scan_trust: ScanStoreTrust = if (needs_trust)
            try buildScanTrust(gpa, io, store_root_path)
        else
            .{};
        defer scan_trust.deinit(gpa);

        const trust: scanner.NativeTrust = .{
            .trusted_files = if (needs_trust and scan_trust.trusted_files.count() > 0) &scan_trust.trusted_files else null,
            .project_root = if (is_project_root) proj.root else null,
        };

        var rep = scanner.scanPathWithTrust(gpa, rt.path, mode, trust) catch |err| {
            std.debug.print("qpk scan: failed to scan '{s}': {s}\n", .{ rt.path, @errorName(err) });
            had_error = true;
            continue;
        };
        defer rep.deinit();

        for (rep.findings.items) |f| {
            if (f.line > 0) {
                std.debug.print("[{s}] {s}:{d} ({s}): {s}\n", .{ f.severity.label(), f.path, f.line, f.rule, f.detail });
            } else {
                std.debug.print("[{s}] {s} ({s}): {s}\n", .{ f.severity.label(), f.path, f.rule, f.detail });
            }
        }
        total_files += rep.files_scanned;
        total_bytes +|= rep.bytes_scanned;
        total_high += rep.high_count;
        total_medium += rep.medium_count;

        // Fail-closed license compliance check: store-wide when targeting the store root;
        // single-folder otherwise (including project-root scans).
        if (is_store_root) {
            var empty_lf = manifest.Lockfile.init(gpa);
            defer empty_lf.deinit();
            const lf = if (scan_trust.lockfile) |*lf_ptr| lf_ptr else &empty_lf;
            const store_entries = activeLockEntries(gpa, io, lf, if (root_m_opt) |*rm| rm else null);
            var st = store.Store.open(gpa, ".", .live) catch |err| switch (err) {
                error.NotInstalled => {
                    if (store_entries.len > 0) {
                        std.debug.print("[HIGH] {s} (package-missing): lock lists packages but the store is not installed\n", .{manifest.STORE_DIR});
                        total_high += 1;
                    }
                    continue;
                },
                error.PathEscape => {
                    std.debug.print("[HIGH] {s} (path-escape): store path is a symlink or wrong type\n", .{manifest.STORE_DIR});
                    total_high += 1;
                    continue;
                },
                error.IoFailed => {
                    std.debug.print("[HIGH] {s} (store-unreadable): failed to open store\n", .{manifest.STORE_DIR});
                    total_high += 1;
                    continue;
                },
            };
            defer st.close();
            for (store_entries) |*le| {
                var pkg = st.openPackage(le.kind, le.name) catch |err| switch (err) {
                    error.NotInstalled => {
                        const rel = try store.lockInstallPath(gpa, le.kind, le.name);
                        defer gpa.free(rel);
                        std.debug.print("[HIGH] {s} (package-missing): locked package folder is not installed\n", .{rel});
                        total_high += 1;
                        continue;
                    },
                    error.PathEscape => {
                        const rel = try store.lockInstallPath(gpa, le.kind, le.name);
                        defer gpa.free(rel);
                        std.debug.print("[HIGH] {s} (path-escape): package folder is a symlink or wrong type\n", .{rel});
                        total_high += 1;
                        continue;
                    },
                    error.IoFailed => {
                        const rel = try store.lockInstallPath(gpa, le.kind, le.name);
                        defer gpa.free(rel);
                        std.debug.print("[HIGH] {s} (store-unreadable): failed to open package folder\n", .{rel});
                        total_high += 1;
                        continue;
                    },
                };
                defer pkg.close();
                var lrep = try license.checkPackageLicense(gpa, io, &pkg, true, policy_opt);
                defer lrep.deinit();
                if (lrep.blocked) {
                    std.debug.print("[HIGH] {s} (license-compliance): {s} — {s}\n", .{
                        lrep.block_path orelse pkg.path,
                        lrep.block_spdx orelse "UNKNOWN",
                        lrep.block_reason orelse "disallowed license",
                    });
                    total_high += 1;
                }
            }
        } else if (!rt.is_symlink) {
            const is_dir = if (fsopen.statNoFollow(gpa, fsopen.CWD, rt.path)) |st|
                st.kind == .directory
            else |_|
                false;
            if (is_dir) {
                var lrep = try license.checkPackageLicenseAt(gpa, io, rt.path, true, policy_opt);
                defer lrep.deinit();
                if (lrep.blocked) {
                    std.debug.print("[HIGH] {s} (license-compliance): {s} — {s}\n", .{
                        lrep.block_path orelse rt.path,
                        lrep.block_spdx orelse "UNKNOWN",
                        lrep.block_reason orelse "disallowed license",
                    });
                    total_high += 1;
                }
            }
        }
    }

    std.debug.print("qpk scan: {d} files ({d} bytes) -> {d} HIGH, {d} MED findings\n", .{
        total_files,
        total_bytes,
        total_high,
        total_medium,
    });
    if (total_high > 0) std.process.exit(2);
    if (had_error) std.process.exit(1);
}

fn cmdHelp(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    cli_args.printGlobalUsage(ctx.gpa);
}

fn cmdVersion(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = ctx;
    _ = parsed;
    std.debug.print("qpk {s} (quickpack for Quicksilver)\n", .{version.VERSION});
}

fn cmdGc(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const dry = parsed.has("--dry-run");
    const report = try gc_mod.collect(ctx.gpa, ctx.io, dry);
    std.debug.print("qpk gc: eligible={d} removed={d} kept={d}\n", .{ report.eligible, report.removed, report.kept });
}

fn cmdRollback(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    return fetcher.rollback(ctx.gpa, ctx.io);
}

fn cmdTree(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    return graph.run(ctx.gpa, ctx.io, .tree, null, null, ctx.cli_env.targetEnv());
}

fn cmdWhy(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return graph.run(ctx.gpa, ctx.io, .why, parsed.positional(0).?, null, ctx.cli_env.targetEnv());
}

fn cmdPath(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return graph.run(ctx.gpa, ctx.io, .path, parsed.positional(0).?, parsed.get("--from"), ctx.cli_env.targetEnv());
}

fn runPatchOp(ctx: *Ctx, op: patch_command.Op, parsed: *const cli_args.Parsed) anyerror!void {
    const dep = parsed.positional(0).?;
    const target_or_path = parsed.positional(1);
    if (!manifest.isSafeName(dep)) return error.InvalidArgs;
    var project = try readManifest(ctx.gpa, ctx.io);
    defer project.deinit();
    if (try patch_command.run(ctx.gpa, ctx.io, &project, op, dep, target_or_path)) {
        try writeManifest(ctx.gpa, ctx.io, &project);
        std.debug.print("Updated quickpack.yaml. Reinstall {s} to refresh quickpack.lock.\n", .{dep});
    }
}

fn cmdPatchEdit(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runPatchOp(ctx, .edit, parsed);
}

fn cmdPatchAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runPatchOp(ctx, .add, parsed);
}

fn cmdPatchList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runPatchOp(ctx, .list, parsed);
}

fn cmdPatchRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runPatchOp(ctx, .remove, parsed);
}

fn cmdSkillPrint(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    try std.Io.File.stdout().writeStreamingAll(ctx.io, SKILL_MD);
}

fn cmdSkillInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const gpa = ctx.gpa;
    const local = parsed.has("--local");
    const dst_dir = if (local)
        try gpa.dupe(u8, ".agents/skills/quickpack")
    else blk_h: {
        const home = ctx.cli_env.homeEnv().home orelse return error.MissingHome;
        if (home.len == 0) return error.MissingHome;
        break :blk_h try std.fmt.allocPrint(gpa, "{s}/.agents/skills/quickpack", .{home});
    };
    defer gpa.free(dst_dir);
    const dst_file = try std.fmt.allocPrint(gpa, "{s}/SKILL.md", .{dst_dir});
    defer gpa.free(dst_file);
    if (local) {
        try fsopen.replaceFile(gpa, fsopen.CWD, dst_file, SKILL_MD, .{
            .source = .project,
            .max_bytes = 0,
        });
    } else {
        try fsopen.replaceFile(gpa, fsopen.CWD, dst_file, SKILL_MD, .{
            .source = .typed,
            .max_bytes = 0,
        });
    }
    std.debug.print("qpk: installed agent skill to {s}\n", .{dst_file});
}

fn cmdClean(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    const fd = try activation.acquire(".");
    defer _ = std.c.close(fd);
    try fetcher.recover(ctx.gpa, ctx.io);
    try std.Io.Dir.cwd().deleteTree(ctx.io, manifest.STORE_DIR);
    std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
}

fn cmdRun(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const script_name = parsed.positional(0).?;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cli_recipes = try parsed.getAllAlloc(gpa, "--recipe");
    defer gpa.free(cli_recipes);

    var m = try readManifest(gpa, io);
    defer m.deinit();
    var rc = try collectAndApplyRecipes(gpa, io, ctx.cli_env.targetEnv(), &m, cli_recipes, explicit_ep, explicit_dev);
    defer rc.deinit(gpa);
    recipe.printDeviceSummaryLine(gpa, &m, &rc.probe);
    const exit_code = try runner.runScriptWithDeclaration(
        gpa,
        io,
        ctx.env,
        ctx.cli_env.runEnv(),
        &m,
        script_name,
        parsed.passthrough.items,
        &rc.decl,
        &rc.probe,
        rc.recipe_digests,
        rc.recipe_dirs.slice(),
        if (rc.applied.env.count() > 0) &rc.applied.env else null,
        if (rc.applied.settings.count() > 0) &rc.applied.settings else null,
    );
    if (exit_code != 0) std.process.exit(exit_code);
}

fn handlerFor(id: cli_args.CommandId) Handler {
    return switch (id) {
        .help => cmdHelp,
        .version => cmdVersion,
        .tree => cmdTree,
        .why => cmdWhy,
        .path => cmdPath,
        .patch_edit => cmdPatchEdit,
        .patch_add => cmdPatchAdd,
        .patch_list => cmdPatchList,
        .patch_remove => cmdPatchRemove,
        .init => cmdInit,
        .add => cmdAdd,
        .remove => cmdRemove,
        .approve => cmdApprove,
        .lock => cmdLock,
        .install => cmdInstall,
        .update => cmdUpdate,
        .update_quicksilver => cmdRuntimeInstall,
        .recipe_inspect => cmdRecipeInspect,
        .recipe_apply => cmdRecipeApply,
        .adapt => cmdAdapt,
        .resolve => cmdResolve,
        .verify => cmdVerify,
        .scan => cmdScan,
        .licenses => cmdLicenses,
        .notices => cmdNotices,
        .publish => cmdPublish,
        .skill_print => cmdSkillPrint,
        .skill_install => cmdSkillInstall,
        .list => cmdList,
        .run => cmdRun,
        .runtime_list => cmdRuntimeList,
        .runtime_which => cmdRuntimeWhich,
        .runtime_use => cmdRuntimeUse,
        .runtime_rollback => cmdRuntimeRollback,
        .runtime_approve => cmdRuntimeApprove,
        .runtime_install => cmdRuntimeInstall,
        .runtime_update => cmdRuntimeInstall,
        .rollback => cmdRollback,
        .gc => cmdGc,
        .clean => cmdClean,
        .script_shorthand => cmdRun,
        .patch_group, .recipe_group, .skill_group, .runtime_group => unreachable,
    };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var env_diag: qsenv.ParseDiagnostic = .{};
    const env_cfg = qsenv.Config.initForImageFromMap(.qpk, init.environ_map, &env_diag) catch {
        std.debug.print("qpk: invalid environment variable {s}=\"{s}\" (expected {s})\n", .{
            env_diag.var_name,
            env_diag.raw_value,
            env_diag.expected,
        });
        std.process.exit(2);
    };
    const cli_env: CliEnv = .{
        .cfg = env_cfg,
        .raw_map = init.environ_map,
    };

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| {
        try arg_list.append(gpa, a);
    }

    const raw_args = arg_list.items;
    if (raw_args.len < 2) {
        cli_args.printGlobalUsage(gpa);
        return;
    }

    const cmd = raw_args[1];
    const rest = raw_args[2..];
    var ctx: Ctx = .{ .gpa = gpa, .io = io, .env = init.environ_map, .cli_env = cli_env };
    var diag: cli_args.Diagnostic = .{};

    if (cli_args.lookupCommand(cmd)) |top_spec| {
        var parsed = cli_args.parseDispatch(gpa, top_spec, rest, &diag) catch |err| {
            if (err == error.InvalidArgs) {
                cli_args.printDiagnostic(gpa, diag);
            }
            return err;
        };
        defer parsed.deinit(gpa);
        if (parsed.help) {
            cli_args.printUsage(gpa, parsed.parent, parsed.spec);
            return;
        }
        const handler: Handler = handlerFor(parsed.spec.id);
        return handler(&ctx, &parsed);
    }

    // npm-style shorthand: if `cmd` is not a flag and matches a `scripts:` entry in `quickpack.yaml`, run it.
    if (cmd.len > 0 and cmd[0] != '-') {
        const is_script = blk_s: {
            var m = readManifest(gpa, io) catch break :blk_s false;
            defer m.deinit();
            break :blk_s m.findScript(cmd) != null;
        };
        if (is_script) {
            var parsed = cli_args.parseScriptShorthand(gpa, cmd, rest, &diag) catch |err| {
                if (err == error.InvalidArgs) {
                    cli_args.printDiagnostic(gpa, diag);
                }
                return err;
            };
            defer parsed.deinit(gpa);
            const handler: Handler = handlerFor(parsed.spec.id);
            return handler(&ctx, &parsed);
        }
    }

    std.debug.print("qpk: unknown command or script '{s}' (run `qpk help`)\n", .{cmd});
    return error.InvalidArgs;
}
