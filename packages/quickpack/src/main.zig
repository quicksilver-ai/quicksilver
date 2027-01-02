//! `qpk` — Quickpack CLI for Quicksilver (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`,
//! per-endpoint `entrypoints:`, npm-style `scripts:`, `.quickpack/` local store, and `quickpack.lock`).

const std = @import("std");
const builtin = @import("builtin");
const backend_catalog = @import("backend_catalog");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const qsenv = @import("qsenv");
const quickdevice = @import("quickdevice");
const quickterm = @import("quickterm");
const address_mod = @import("address.zig");
const command_error = @import("command_error.zig");
const command_text = @import("command_text.zig");
const process_scope = @import("process_scope.zig");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const manifest_edit = @import("manifest_edit.zig");
const manifest_schema = @import("manifest_schema.zig");
const home_env_mod = @import("home_env.zig");
const fetcher = @import("fetcher.zig");
const runner = @import("runner.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const patchsrc = @import("patchsrc.zig");
const recipe = @import("recipe.zig");
const target_context = @import("target_context.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const activation = @import("activation.zig");
const publish_gate = @import("publish_gate.zig");
const publish_odb = @import("publish_odb.zig");
const tools = @import("tools.zig");
const cli_args = @import("cli_args.zig");
const graph = @import("graph.zig");
const patch_command = @import("patch_command.zig");
const history = @import("history.zig");
const global_store = @import("global_store.zig");
const project_lock = @import("project_lock.zig");
const receipt_mod = @import("receipt.zig");
const inspect_mod = @import("inspect.zig");
const package_arg = @import("package_arg.zig");
const short_names = @import("short_names.zig");
const zig_preflight = @import("zig_preflight.zig");
const bin_links = @import("bin_links.zig");
const publish_release = @import("publish_release.zig");
const release_fetch = @import("release_fetch.zig");
const config = @import("config.zig");
const trust = @import("trust.zig");
const publisher_keys = @import("publisher_keys.zig");
const registry = @import("registry.zig");
const project_init = @import("project_init.zig");

const version = @import("version.zig");
const skills = @import("skills.zig");

const CliEnv = struct {
    cfg: qsenv.Config,
    raw_map: *const std.process.Environ.Map,

    fn targetEnv(self: CliEnv) declaration.EnvInput {
        return .{
            .endpoint = self.cfg.get(.endpoint),
            .device = self.cfg.get(.qpk_device),
            .home = self.cfg.get(.home),
            .target_os = self.cfg.get(.qpk_target_os),
            .target_arch = self.cfg.get(.qpk_target_arch),
        };
    }

    fn homeEnv(self: CliEnv) home_env_mod.HomeEnv {
        return .{
            .quickpack_home = self.cfg.get(.quickpack_home),
            .home = self.cfg.get(.home),
            .install_dir = self.cfg.get(.qpk_install_dir),
            .no_modify_path = self.cfg.get(.qpk_no_modify_path),
            .shell = self.cfg.get(.shell),
            .zdotdir = self.cfg.get(.zdotdir),
            .xdg_config_home = self.cfg.get(.xdg_config_home),
            .path = self.cfg.get(.path),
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
        return tools.EnvLookup.fromEnvironMapWithConfig(
            self.raw_map,
            self.cfg.get(.path),
            self.cfg.get(.hf_token),
            self.cfg.get(.gh_token),
            self.cfg.get(.github_token),
        );
    }
};

const Ctx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    cli_env: CliEnv,
    global_dir: ?[]const u8 = null,
    auto_global: bool = false,
    plain_names: PlainNames,
};

/// The errors that `function` returns, for a variable that keeps the first one.
fn ErrorsOf(comptime function: anytype) type {
    return @typeInfo(@typeInfo(@TypeOf(function)).@"fn".return_type.?).error_union.error_set;
}

fn parseManifestText(allocator: std.mem.Allocator, text: []const u8) !manifest.Manifest {
    var where: qsyaml.Diagnostic = .{};
    return manifest.Manifest.parseFromYamlAt(allocator, text, &where) catch |err| {
        const place: manifest.ManifestPlace = .{ .at = &where };
        if (err == error.UnsupportedBackendRdna) {
            std.debug.print("qpk: AMD backends are excluded from this release{f}\n", .{place});
        } else if (err == error.InvalidSubdir) {
            std.debug.print("qpk: invalid monorepo 'subdir' path in '{s}' (traversal, absolute path, backslash, NUL, or .git rejected){f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidKind) {
            std.debug.print("qpk: backend:* shorthand in '{s}' requires kind: backend{f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidVersion) {
            std.debug.print("qpk: invalid SemVer version range in '{s}'{f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidAdapter) {
            std.debug.print("qpk: invalid package 'adapter:' configuration in '{s}'{f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidLicensePolicy) {
            std.debug.print("qpk: invalid 'licenses:' policy in '{s}'{f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidPatch) {
            std.debug.print("qpk: invalid 'patches:' entry in '{s}'{f}\n", .{ manifest.MANIFEST_FILE, place });
        } else if (err == error.InvalidLimits) {
            std.debug.print("qpk: invalid 'limits:' entry in '{s}' (expected positive integer 'entries' and/or 'bytes'){f}\n", .{ manifest.MANIFEST_FILE, place });
        } else {
            std.debug.print("qpk: malformed '{s}': {s}{f}\n", .{ manifest.MANIFEST_FILE, @errorName(err), place });
        }
        return err;
    };
}

fn parseOptionalManifest(allocator: std.mem.Allocator, source: anytype) !?manifest.Manifest {
    const text_opt = source.manifest() catch |err| {
        std.debug.print("qpk: failed to read '{s}': {s}\n", .{ manifest.MANIFEST_FILE, @errorName(err) });
        return err;
    };
    const text = text_opt orelse return null;
    return try parseManifestText(allocator, text);
}

fn parseManifestFromGen(allocator: std.mem.Allocator, gen: *const activation.Generation) !manifest.Manifest {
    return (try parseOptionalManifest(allocator, gen)) orelse {
        // `qpk init` has no `-g`: it would write into the current folder.
        const first: command_text.Command = if (process_scope.get() == .user) .{ .id = .add, .args = &.{"<spec>"} } else .{ .id = .init };
        std.debug.print("qpk: '{s}' not found (run {f} first)\n", .{ manifest.MANIFEST_FILE, process_scope.here(&.{first}) });
        return error.ManifestNotFound;
    };
}

fn cmdInit(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    if (parsed.has("--list-templates")) {
        for (&project_init.TEMPLATES) |*t| try writeStdoutFmt(allocator, io, "{s}  {s}\n", .{ t.name, t.summary });
        return;
    }
    const template: ?*const project_init.Template = if (parsed.get("--template")) |name|
        project_init.findTemplate(name) orelse {
            std.debug.print("qpk init: there is no template '{s}'. The templates are:\n", .{name});
            for (&project_init.TEMPLATES) |*t| std.debug.print("  {s}  {s}\n", .{ t.name, t.summary });
            return error.UnknownTemplate;
        }
    else
        null;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const pkg_name = try project_init.resolvePackageNameAlloc(arena, parsed.positional(0));
    const files: []const project_init.ProjectFile = if (template) |t| blk: {
        var random: [4]u8 = undefined;
        io.random(&random);
        break :blk try project_init.renderTemplate(arena, t, pkg_name, @bitCast(random));
    } else try arena.dupe(project_init.ProjectFile, &.{
        .{ .path = manifest.MANIFEST_FILE, .text = try project_init.renderInitManifestAlloc(arena, pkg_name) },
    });
    try home_env_mod.refuseQpkHomeAsProject(allocator, ctx.cli_env.homeEnv());
    var plan: project_init.Plan = .{ .template = template, .pkg_name = pkg_name, .files = files, .force = parsed.has("--force") };
    try plan.check(allocator, fsopen.CWD);
    try activation.checkpoint("pause:before-manifest-create");
    var proj_lock = try project_lock.acquireWrite(allocator, fsopen.CWD, fetcher.HISTORY_DIR, fetcher.HISTORY_DIR);
    defer proj_lock.release();
    // Another qpk command may have changed the folder before this one got the lock.
    try plan.check(allocator, fsopen.CWD);
    const gi_action = try plan.writeProject(allocator, fsopen.CWD);
    const gi_note: []const u8 = switch (gi_action) {
        .created => " and '" ++ project_init.GITIGNORE_FILE ++ "'",
        .updated => " (updated '" ++ project_init.GITIGNORE_FILE ++ "')",
        .unchanged => " ('" ++ project_init.GITIGNORE_FILE ++ "' already up to date)",
    };
    std.debug.print("qpk: initialized '{s}', '{s}/'{s}\n", .{ manifest.MANIFEST_FILE, manifest.STORE_DIR, gi_note });
    if (template) |t| switch (t.kind) {
        .model => std.debug.print("qpk: '{s}' is a {s} package. Next, build and start it:\n  zig build\n  qsrv --engine ./zig-out/lib/lib{s}{s} --model ./model\n", .{
            pkg_name, t.name, try project_init.zigPackageName(arena, pkg_name), builtin.target.dynamicLibSuffix(),
        }),
        .kernel => std.debug.print("qpk: '{s}' is a {s} package. Next, build and test it:\n  zig build test\n  zig build gpu-test    # on a Mac\n", .{ pkg_name, t.name }),
    };
}

/// The value of `--kind`.
fn kindOf(command: []const u8, value: []const u8) error{InvalidKind}!manifest.DepKind {
    if (manifest.DepKind.fromString(value)) |kind| return kind;
    std.debug.print("qpk {s}: --kind '{f}' is not a kind; take one of:", .{ command, manifest.ScreenText{ .text = value } });
    for (std.enums.values(manifest.DepKind)) |kind| std.debug.print(" {t}", .{kind});
    std.debug.print("\n", .{});
    return error.InvalidKind;
}

/// Says what is wrong with an address on the command line.
fn reportBadSpec(command: []const u8, spec: []const u8, err: anyerror) void {
    const text: manifest.ScreenText = .{ .text = spec };
    switch (err) {
        error.UnsupportedBackendRdna => std.debug.print("qpk {s}: AMD backends are excluded from this release\n", .{command}),
        error.InvalidSubdir => std.debug.print("qpk {s}: invalid monorepo subdir in '{f}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{ command, text }),
        error.InvalidKind => std.debug.print("qpk {s}: backend:* shorthand requires --kind backend\n", .{command}),
        error.InvalidVersion => std.debug.print("qpk {s}: invalid SemVer version range in '{f}'\n", .{ command, text }),
        else => {},
    }
}

/// The words of `qpk add` that make its entry, and so the build that it asks for. `qpk approve <spec>` takes
/// them too, so that it approves that build (#2090).
const EntryWords = struct {
    name: ?[]const u8 = null,
    kind: ?manifest.DepKind = null,
    subdir: ?[]const u8 = null,
    version: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
    build: ?[]const u8 = null,

    fn of(command: []const u8, parsed: *const cli_args.Parsed) error{InvalidKind}!EntryWords {
        return .{
            .name = parsed.get("--name"),
            .kind = if (parsed.get("--kind")) |k| try kindOf(command, k) else null,
            .subdir = parsed.get("--subdir"),
            .version = parsed.get("--version"),
            .sha256 = parsed.get("--sha256"),
            .build = parsed.get("--build"),
        };
    }

    /// The words that change an entry, beside its name.
    fn changeEntry(self: EntryWords) bool {
        return self.kind != null or self.subdir != null or self.version != null or self.sha256 != null or self.build != null;
    }

    /// The entry of `spec` with these words. `shown` is the spec as the user wrote it.
    fn depOf(self: EntryWords, ctx: *const Ctx, command: []const u8, spec: package_arg.Spec, shown: []const u8) !manifest.DepSpec {
        const allocator = ctx.gpa;
        if (self.subdir) |sd| {
            if (!manifest.isSafeSubdir(sd)) {
                std.debug.print("qpk {s}: invalid --subdir '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{ command, sd });
                return error.InvalidSubdir;
            }
        }
        var dep = package_arg.parseSpec(allocator, spec, self.name, self.kind, self.subdir) catch |err| {
            reportBadSpec(command, shown, err);
            return err;
        };
        errdefer dep.deinit(allocator);
        if (self.version) |ver| {
            if (spec.short) |entry| {
                if (entry.release_range == null) {
                    std.debug.print("qpk {s}: '{s}' has no versions of its own: this qpk takes it at the commit that fits; leave out --version\n", .{ command, entry.short_name });
                    return error.ConflictingRevision;
                }
                // The range comes from the table of this qpk, not from the user.
                if (dep.version) |range| allocator.free(range);
                dep.version = null;
            }
            manifest.applyExplicitSelectors(allocator, &dep.version, &dep.rev, &dep.ref_from_default, ver, null, null) catch |err| {
                if (err == error.ConflictingRevision) {
                    std.debug.print("qpk {s}: cannot specify both explicit revision/version and --version '{s}'\n", .{ command, ver });
                } else if (err == error.InvalidVersion) {
                    std.debug.print("qpk {s}: invalid --version SemVer range '{s}'\n", .{ command, ver });
                }
                return err;
            };
        }
        if (self.sha256) |h| {
            const dup = try allocator.dupe(u8, h);
            if (dep.sha256) |old| allocator.free(old);
            dep.sha256 = dup;
        }
        if (self.build) |bc| {
            const parsed_b = try manifest.BuildSpec.fromShellAlloc(allocator, bc);
            if (dep.build_cmd) |*old| old.deinit(allocator);
            dep.build_cmd = parsed_b;
        }
        return dep;
    }
};

fn cmdAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const spec_str = parsed.positional(0).?;
    const words = try EntryWords.of("add", parsed);
    const explicit_name = words.name;
    const explicit_kind = words.kind;
    const explicit_subdir = words.subdir;
    const explicit_version = words.version;
    const explicit_build = words.build;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const from_source = parsed.has("--from-source");
    const no_install = parsed.has("--no-install");

    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);

    try startUserPackages(ctx, .add, parsed.positionals.items);
    var gen = try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();

    var m = try parseManifestFromGen(allocator, &gen);
    defer m.deinit();

    // With `--name`, the user asks for an entry of that name, whatever is declared already.
    const spec: package_arg.Spec = found: switch (package_arg.resolve(if (explicit_name == null) &m else null, spec_str)) {
        .spec => |s| s,
        .unknown => {
            var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.add, process_scope.invocation()));
            defer lf.deinit();
            continue :found try findPlainName(ctx, .add, &m, &lf, spec_str, explicit_name != null, if (explicit_version == null and explicit_subdir == null and !from_source) &publishers.known else null);
        },
        .declared => |name| {
            const pin = try m.findDepConst(name).?.formatSourceDisplayAlloc(allocator);
            defer allocator.free(pin);
            const changes_entry = words.changeEntry();
            std.debug.print(
                "qpk add: {s} '{s}', already declared as {s}; to replace it, run {f} first, or {f} with the full package spec\n",
                .{ if (changes_entry) "will not change" else "keeping", name, pin, process_scope.here(&.{.{ .id = .remove, .args = &.{name} }}), process_scope.here(&.{.{ .id = .add }}) },
            );
            if (changes_entry) return error.InvalidArgs;
            if (no_install) return;
            return runInstallWithGen(ctx, &gen, &m, null, .{
                .mode = .install,
                .explicit_ep = explicit_ep,
                .explicit_dev = explicit_dev,
                .from_source = from_source,
                .no_modify_path = parsed.has("--no-modify-path"),
                .publishers = &publishers.known,
                .allow_tty_trust_prompt = true,
                .local_only = parsed.has("--local"),
                .positionals = &.{name},
            });
        },
    };

    if (!no_install) {
        const gh_api_off = if (ctx.cli_env.cfg.get(.qpk_github_api_url)) |u| std.mem.eql(u8, u, "off") else false;
        const is_github_candidate = (spec.isGithub() or spec.isBackend()) and !gh_api_off;
        const needs_zig = (spec.requiresZig() or
            (explicit_build != null and (manifest.BuildCommandView{ .shell = explicit_build.? }).usesZig())) and !is_github_candidate;
        if (needs_zig) {
            const fb_bin = try home_env_mod.commandBinDirOptional(allocator, ctx.cli_env.homeEnv());
            defer if (fb_bin) |b| allocator.free(b);
            _ = try zig_preflight.ensurePinnedZig(allocator, io, ctx.cli_env.toolEnv(), fb_bin);
        }
    }

    var dep = try words.depOf(ctx, "add", spec, spec_str);
    var dep_owned = true;
    errdefer if (dep_owned) dep.deinit(allocator);

    // Fail closed on legacy v1/v2 lockfiles before editing quickpack.yaml.
    {
        var existing_lock = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.add, process_scope.invocation()));
        existing_lock.deinit();
    }

    if (explicit_kind == null) {
        _ = manifest_edit.startFromDeclaredKind(&m, &dep);
        // The kind of a short name is in its table, but not the kind of another folder.
        const in_table = spec.short != null and explicit_subdir == null;
        if (!in_table) applyDeclaredKind(ctx, &gen, &m, &dep, .{
            .mode = .resolve_add,
            .explicit_ep = explicit_ep,
            .explicit_dev = explicit_dev,
            .from_source = from_source,
            .publishers = &publishers.known,
        }) catch |err| {
            if (no_install) std.debug.print(
                "qpk add: cannot read the kind of '{s}' from its package, so nothing was added; pass --kind to add it without reading the package\n",
                .{dep.name},
            );
            return err;
        };
    }

    const dep_name = try allocator.dupe(u8, dep.name);
    defer allocator.free(dep_name);

    const replaced = try manifest_edit.replacedAlloc(allocator, &m, &dep);
    defer if (replaced) |r| allocator.free(r);

    try manifest_edit.putDep(allocator, &m, &dep, explicit_build != null);
    dep_owned = false;
    // For a key that the user accepted, so that whoever takes this package gets the same one.
    try trust.nameTrustedKeys(allocator, m.findDep(dep_name).?, publishers.known.entries);
    const proposed = try manifest_edit.proposeAlloc(allocator, &gen, &m);
    defer allocator.free(proposed);
    if (no_install) {
        var renamed = false;
        try manifest_edit.write(allocator, &gen, proposed, &renamed);
        if (ctx.auto_global) {
            std.debug.print("qpk: no project here: added for your user\n", .{});
        }
    } else {
        const names = [_][]const u8{dep_name};
        try runInstallWithGen(ctx, &gen, &m, proposed, .{
            .mode = .resolve_add,
            .explicit_ep = explicit_ep,
            .explicit_dev = explicit_dev,
            .from_source = from_source,
            .no_modify_path = parsed.has("--no-modify-path"),
            .publishers = &publishers.known,
            .allow_tty_trust_prompt = true,
            .local_only = parsed.has("--local"),
            .positionals = &names,
            .source_spec = spec.text,
            .registry_names = if (spec.from_registry) &names else &.{},
        });
    }
    if (ctx.global_dir != null) {
        std.debug.print("qpk: added '{s}' to user packages\n", .{dep_name});
    } else {
        std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });
    }
    if (replaced) |was| manifest_edit.printReplaced(dep_name, was);
}

/// Reads the kind of a new dependency from its package, with the host and trusted publishers
/// of the install that follows.
fn applyDeclaredKind(ctx: *Ctx, gen: *const activation.Generation, m: *manifest.Manifest, dep: *manifest.DepSpec, opts: InstallOptions) !void {
    if (!package_arg.kindNeedsFetch(dep)) return package_arg.applyDeclaredKind(ctx.gpa, ctx.io, gen, dep, null);
    var rc = try target_context.resolveTargetContext(ctx.gpa, ctx.io, ctx.cli_env.targetEnv(), m, opts.explicit_ep, opts.explicit_dev);
    defer rc.deinit(ctx.gpa);
    const triple = rc.triple();
    try package_arg.applyDeclaredKind(ctx.gpa, ctx.io, gen, dep, .{
        .allow_resolution = true,
        .target_triple = triple,
        .tool_env = ctx.cli_env.toolEnv(),
        .home_env = ctx.cli_env.homeEnv(),
        .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
        .from_source = opts.from_source,
        // The install that follows asks about a new publisher; this download never does.
        .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, opts.publishers.host.trust_publishers, false),
        .publishers = opts.publishers,
    });
}

/// For commands that read the project: the declared name behind a package argument.
fn declaredNameInProject(ctx: *Ctx, arg: []const u8) ![]const u8 {
    if (package_arg.resolve(null, arg) == .unknown) return arg;
    var gen = try fetcher.openGenerationRead(ctx.gpa, ctx.io);
    defer gen.deinit();
    var m_opt = try parseOptionalManifest(ctx.gpa, &gen);
    defer if (m_opt) |*m| m.deinit();
    return package_arg.declaredName(if (m_opt) |*m| m else null, arg);
}

fn cmdRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    if (parsed.get("--weight") != null) {
        if (parsed.positionals.items.len > 0) {
            std.debug.print("qpk remove: --weight cannot be combined with a positional dependency name\n", .{});
            return error.InvalidArgs;
        }
        return cmdUninstallWeight(ctx, parsed);
    }
    if (parsed.has("--keep-cache")) {
        std.debug.print("qpk remove: --keep-cache is only valid with --weight <name>\n", .{});
        return error.InvalidArgs;
    }
    const dep_name = parsed.positional(0) orelse {
        std.debug.print("qpk remove: missing <name> (or pass --weight <name> to uninstall a weight pack)\n", .{});
        return error.InvalidArgs;
    };
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();
    var m = try parseManifestFromGen(allocator, &gen);
    defer m.deinit();
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(allocator, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer if (user_scope_gdir) |g| allocator.free(g);
    const effective_name = package_arg.declaredName(&m, dep_name);
    const removed_kind: manifest.DepKind = if (m.findDepConst(effective_name)) |d| d.kind else {
        if (user_scope_gdir) |gdir| {
            const stale_unlinked = try bin_links.removePackageBins(allocator, ctx.cli_env.homeEnv(), gdir, .lib, effective_name);
            if (stale_unlinked > 0) {
                std.debug.print("qpk: unlinked {d} stale command(s) for '{s}'\n", .{ stale_unlinked, effective_name });
                if (ctx.auto_global) {
                    std.debug.print("qpk: no project here: removed for your user\n", .{});
                }
                return;
            }
        }
        var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.remove, process_scope.invocation()));
        defer lf.deinit();
        if (lf.hasPackage(effective_name)) {
            std.debug.print("qpk: '{s}' is here only because another package needs it; it goes when that package is removed\n", .{effective_name});
        } else std.debug.print("qpk: dependency '{s}' not found\n", .{dep_name});
        return error.NotFound;
    };
    _ = m.removeDep(effective_name);
    const proposed = try manifest_edit.proposeAlloc(allocator, &gen, &m);
    defer allocator.free(proposed);
    const resolution = @import("resolution.zig");
    const lock_policy = lock_reader.policyFor(.remove, process_scope.invocation());
    var lock_read = try lock_reader.readFromGenerationWithBytes(allocator, &gen, lock_policy);
    defer lock_read.deinit();
    var lock = &lock_read.lock;
    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), &m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();
    const rewriting_earlier_v4 = lock.earlier_v4_dropped_sections > 0;
    const sec_opt = lock.sectionFor(triple);
    const has_current_sec = !rewriting_earlier_v4 and !lock.isLegacy() and !lock.v4_lock and sec_opt != null;
    // Whenever a lockfile exists and `quickpack.yaml` changes, update (or create) the
    // current triple's section so its manifest fingerprint cannot go stale (#953) while
    // preserving the section's existing `build_mode` (#1355). `publishGeneration` reconciles
    // user-scope command links in the same step (#1624).
    if (lock_read.bytes != null) {
        const inputs = try resolution.prepare(&m);
        const provided_backends = try m.providedBackendsAlloc(allocator);
        defer {
            for (provided_backends) |pb| allocator.free(pb);
            if (provided_backends.len > 0) allocator.free(provided_backends);
        }
        const cmd_dir = try home_env_mod.commandBinDirOptional(allocator, ctx.cli_env.homeEnv());
        defer if (cmd_dir) |d| allocator.free(d);
        const build_path = try zig_preflight.buildPathWithFallback(allocator, ctx.cli_env.buildPath(), cmd_dir);
        defer if (build_path) |p| allocator.free(p);
        var tool_env = ctx.cli_env.toolEnv();
        if (build_path) |p| tool_env.path_override = p;
        var publishers = try CliPublishers.init(ctx, parsed);
        defer publishers.deinit(ctx.gpa);
        _ = try fetcher.installTransactionalWithGen(allocator, io, &gen, &m, lock, &.{}, triple.backend, .{
            .remove_root = if (has_current_sec) effective_name else null,
            .preserve_section_build_mode = has_current_sec,
            .allow_resolution = !has_current_sec,
            .target_triple = triple,
            .earlier_v4 = lock_policy.earlier_v4,
            .v4_policy = lock_policy.v4,
            .use_shared_store = true,
            .provided_backends = @ptrCast(provided_backends),
            .inputs_digest = inputs,
            .tool_env = tool_env,
            .home_env = ctx.cli_env.homeEnv(),
            .build_path = build_path orelse ctx.cli_env.buildPath(),
            .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
            .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, publishers.overrides, false),
            .publishers = &publishers.known,
            .explicit_global_dir = ctx.global_dir,
        });
        try fetcher.checkpoint("crash:before-manifest");
        try fetcher.checkpoint("enospc:manifest-write");
    } else if (user_scope_gdir) |gdir| {
        const unlinked = try bin_links.removePackageBins(allocator, ctx.cli_env.homeEnv(), gdir, removed_kind, effective_name);
        if (unlinked > 0) {
            std.debug.print("qpk: unlinked {d} command(s) for '{s}'\n", .{ unlinked, effective_name });
        }
    }
    var renamed = false;
    try manifest_edit.write(allocator, &gen, proposed, &renamed);
    if (ctx.auto_global) {
        std.debug.print("qpk: no project here: removed for your user\n", .{});
    }
    if (ctx.global_dir != null) {
        std.debug.print("qpk: removed '{s}' from user packages\n", .{effective_name});
    } else {
        std.debug.print("qpk: removed '{s}' from {s}\n", .{ effective_name, manifest.MANIFEST_FILE });
    }
}

fn cmdUninstall(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    if (parsed.get("--weight") != null) {
        if (parsed.positionals.items.len > 0) {
            std.debug.print("qpk uninstall: --weight cannot be combined with a positional package name\n", .{});
            return error.InvalidArgs;
        }
        return cmdUninstallWeight(ctx, parsed);
    }
    if (parsed.positionals.items.len > 0) {
        return cmdRemove(ctx, parsed);
    }
    std.debug.print("qpk uninstall: missing <name> or --weight <name>\n", .{});
    return error.InvalidArgs;
}

fn cmdUninstallWeight(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const cmd: []const u8 = if (parsed.spec.id == .remove) "remove" else "uninstall";
    const weight_name = parsed.get("--weight") orelse {
        std.debug.print("qpk {s}: missing required --weight <name>\n", .{cmd});
        return error.InvalidArgs;
    };
    if (!manifest.isSafeName(weight_name)) {
        std.debug.print("qpk {s}: invalid weight name '{s}'\n", .{ cmd, weight_name });
        return error.InvalidArgs;
    }
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const keep_cache = parsed.has("--keep-cache");

    var gen = try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();
    var m = try parseManifestFromGen(allocator, &gen);
    defer m.deinit();

    if (m.findDepConst(weight_name)) |dep| {
        if (dep.kind == .weight and !dep.optional) {
            std.debug.print(
                "qpk {s} --weight: '{s}' is a required (non-optional) weight in {s}; use {f} or mark it `optional: true`\n",
                .{ cmd, weight_name, manifest.MANIFEST_FILE, process_scope.here(&.{.{ .id = .remove, .args = &.{weight_name} }}) },
            );
            return error.InvalidArgs;
        }
    }

    const lock_policy = lock_reader.policyFor(.remove, process_scope.invocation());
    var lock_read = try lock_reader.readFromGenerationWithBytes(allocator, &gen, lock_policy);
    defer lock_read.deinit();
    var lock = &lock_read.lock;

    // An earlier uninstall can stop after its commit and before `history.drop`. This one finishes it.
    const locked = for (lock.sections.items) |*s| {
        if (s.findEntry(weight_name) != null) break true;
    } else false;
    if (!locked and !keep_cache) {
        const dropped = try history.drop(allocator, io, weight_name);
        if (dropped > 0) {
            std.debug.print("qpk: removed {d} older version(s) that held weight '{s}'; run {f} to clear the shared store too\n", .{ dropped, weight_name, process_scope.here(&.{.{ .id = .store_gc }}) });
            return;
        }
    }

    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), &m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();
    recipe.printDeviceSummaryLine(triple, &rc.probe);

    const sec = lock.sectionFor(triple) orelse {
        std.debug.print("qpk {s} --weight: weight '{s}' is not installed (no lock section for {s}/{s}/{s})\n", .{
            cmd,
            weight_name,
            triple.backend,
            triple.os,
            triple.arch,
        });
        return error.UnknownDependency;
    };
    const existing_entry = sec.findEntry(weight_name) orelse {
        std.debug.print("qpk {s} --weight: weight '{s}' is not installed\n", .{ cmd, weight_name });
        return error.UnknownDependency;
    };
    if (existing_entry.kind != .weight) {
        std.debug.print("qpk {s} --weight: '{s}' is installed as '{s}', not a weight\n", .{
            cmd,
            weight_name,
            existing_entry.kind.sectionPrefix(),
        });
        return error.InvalidKind;
    }

    if (try fetcher.findRequiredWeightOwnerInModels(allocator, lock, sec.key, weight_name)) |owner_model| {
        defer allocator.free(owner_model);
        std.debug.print(
            "qpk {s} --weight: '{s}' is a required (non-optional) weight of installed model '{s}'\n",
            .{ cmd, weight_name, owner_model },
        );
        return error.InvalidArgs;
    }
    if (sec.weightPackThatNeeds(weight_name)) |pack| {
        std.debug.print(
            "qpk {s} --weight: the installed weight pack '{s}' needs '{s}'; '{s}' is removed together with the last pack that needs it\n",
            .{ cmd, pack, weight_name, weight_name },
        );
        return error.InvalidArgs;
    }

    var prepared_hex_opt: ?[64]u8 = null;
    const raw_digest = existing_entry.prepared_sha256 orelse existing_entry.sha256;
    if (std.mem.startsWith(u8, raw_digest, manifest.TREE_DIGEST_PREFIX)) {
        const hex = raw_digest[manifest.TREE_DIGEST_PREFIX.len..];
        if (manifest.validDigest(hex)) prepared_hex_opt = hex[0..64].*;
    }

    const resolution = @import("resolution.zig");
    const inputs = try resolution.prepare(&m);
    const provided_backends = try m.providedBackendsAlloc(allocator);
    defer {
        for (provided_backends) |pb| allocator.free(pb);
        if (provided_backends.len > 0) allocator.free(provided_backends);
    }
    const cmd_dir = try home_env_mod.commandBinDirOptional(allocator, ctx.cli_env.homeEnv());
    defer if (cmd_dir) |d| allocator.free(d);
    const build_path = try zig_preflight.buildPathWithFallback(allocator, ctx.cli_env.buildPath(), cmd_dir);
    defer if (build_path) |p| allocator.free(p);
    var tool_env = ctx.cli_env.toolEnv();
    if (build_path) |p| tool_env.path_override = p;

    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);
    _ = try fetcher.installTransactionalWithGen(allocator, io, &gen, &m, lock, &.{}, triple.backend, .{
        .remove_weight = weight_name,
        .preserve_section_build_mode = true,
        .allow_resolution = false,
        .target_triple = triple,
        .earlier_v4 = lock_policy.earlier_v4,
        .v4_policy = lock_policy.v4,
        .use_shared_store = true,
        .provided_backends = @ptrCast(provided_backends),
        .inputs_digest = inputs,
        .tool_env = tool_env,
        .home_env = ctx.cli_env.homeEnv(),
        .build_path = build_path orelse ctx.cli_env.buildPath(),
        .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
        .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, publishers.overrides, false),
        .publishers = &publishers.known,
    });

    var free_space = process_scope.here(&.{ .{ .id = .uninstall, .args = &.{ "--weight", weight_name } }, .{ .id = .store_gc } });
    // Not `&&`: if no older version is left, the uninstall fails, and the shared store still has to be cleared.
    free_space.separator = "; ";
    if (keep_cache) {
        std.debug.print("qpk: uninstalled weight '{s}' (kept its copies in older versions and in the shared store; to free the disk space, run: {f})\n", .{ weight_name, free_space.bare() });
        return;
    }

    const what = try std.fmt.allocPrint(allocator, "uninstalled weight '{s}', but older copies may still use disk space", .{weight_name});
    defer allocator.free(what);
    try fetcher.afterCommit(freeWeightSpace(ctx, weight_name, prepared_hex_opt), what, free_space);
}

fn freeWeightSpace(ctx: *Ctx, weight_name: []const u8, prepared_hex_opt: ?[64]u8) !void {
    const allocator = ctx.gpa;
    _ = try history.drop(allocator, ctx.io, weight_name);

    if (prepared_hex_opt) |hex| {
        const outcome = try global_store.tryReclaimSrcIfUnreferenced(allocator, ctx.cli_env.homeEnv(), &hex);
        switch (outcome) {
            .reclaimed => std.debug.print("qpk: uninstalled weight '{s}' (reclaimed shared-store entry {s})\n", .{ weight_name, hex[0..12] }),
            .still_referenced => std.debug.print("qpk: uninstalled weight '{s}' (shared-store entry {s} still referenced; kept)\n", .{ weight_name, hex[0..12] }),
            .store_busy => std.debug.print("qpk: uninstalled weight '{s}' (shared store busy; run {f} to reclaim disk space)\n", .{ weight_name, process_scope.here(&.{.{ .id = .store_gc }}) }),
            .absent => std.debug.print("qpk: uninstalled weight '{s}'\n", .{weight_name}),
            .skipped_read_only => std.debug.print("qpk: uninstalled weight '{s}' (skipped shared-store reclaim: read-only store)\n", .{weight_name}),
            .skipped_no_space => std.debug.print("qpk: uninstalled weight '{s}' (skipped shared-store reclaim: no space left on device)\n", .{weight_name}),
        }
    } else {
        std.debug.print("qpk: uninstalled weight '{s}'\n", .{weight_name});
    }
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
    weight_name: ?[]const u8 = null,
    frozen: bool = false,
    offline: bool = false,
    no_build: bool = false,
    no_modify_path: bool = false,
    allow_builds: bool = false,
    from_source: bool = false,
    publishers: *const release_fetch.KnownPublishers,
    allow_tty_trust_prompt: bool = false,
    local_only: bool = false,
    rebuild: bool = false,
    request: ?@import("approval.zig").Request = null,
    positionals: []const []const u8 = &.{},
    /// For `qpk approve <spec>`: the words of the `qpk add` whose build it approves.
    entry: EntryWords = .{},
    source_spec: ?[]const u8 = null,
    /// The new packages whose address the registry gave.
    registry_names: []const []const u8 = &.{},
};

/// The publishers that a command knows, read once at its start (#1550).
const CliPublishers = struct {
    overrides: []trust.TrustPublisherOverride,
    known: release_fetch.KnownPublishers,

    fn init(ctx: *Ctx, parsed: *const cli_args.Parsed) !CliPublishers {
        const raw_vals = try parsed.getAllAlloc(ctx.gpa, "--trust-publisher");
        defer ctx.gpa.free(raw_vals);
        const overrides = trust.parseTrustPublisherOverridesAlloc(ctx.gpa, raw_vals) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidArgs,
        };
        errdefer trust.freeTrustOverrides(ctx.gpa, overrides);
        return .{ .overrides = overrides, .known = try .init(ctx.gpa, .{
            .trust_publishers = overrides,
            .home_env = ctx.cli_env.homeEnv(),
        }) };
    }

    fn deinit(self: *CliPublishers, a: std.mem.Allocator) void {
        self.known.deinit(a);
        trust.freeTrustOverrides(a, self.overrides);
    }
};

fn cmdInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);
    // With these, qpk takes no new package.
    if (!parsed.has("--frozen") and !parsed.has("--offline") and parsed.get("--weight") == null) {
        try startUserPackages(ctx, .install, parsed.positionals.items);
    }
    return runInstall(ctx, .{
        .mode = .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .weight_name = parsed.get("--weight"),
        .frozen = parsed.has("--frozen"),
        .offline = parsed.has("--offline"),
        .no_build = parsed.has("--no-build"),
        .no_modify_path = parsed.has("--no-modify-path"),
        .allow_builds = parsed.has("--allow-builds"),
        .from_source = parsed.has("--from-source"),
        .publishers = &publishers.known,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .rebuild = parsed.has("--rebuild"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdLock(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);
    return runInstall(ctx, .{
        .mode = .lock,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .from_source = parsed.has("--from-source"),
        .publishers = &publishers.known,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdUpdate(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);
    return runInstall(ctx, .{
        .mode = .update,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .no_build = parsed.has("--no-build"),
        .no_modify_path = parsed.has("--no-modify-path"),
        .from_source = parsed.has("--from-source"),
        .publishers = &publishers.known,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdApprove(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const is_update = parsed.has("--update");
    const names = parsed.positionals.items;
    if (names.len > 1 and !is_update) {
        std.debug.print("qpk approve: give one package, or none for the whole project; only --update takes more\n", .{});
        return error.InvalidArgs;
    }
    var publishers = try CliPublishers.init(ctx, parsed);
    defer publishers.deinit(ctx.gpa);
    // The words of `qpk add` make a new entry, so they come only with the address of a package.
    const words = try EntryWords.of("approve", parsed);
    const arg = parsed.positional(0) orelse {
        if (is_update) {
            std.debug.print("qpk approve: --update needs the name of a dependency\n", .{});
            return error.InvalidArgs;
        }
        if (words.name != null or words.changeEntry()) return refuseEntryWords();
        return runInstall(ctx, .{
            .mode = .install,
            .explicit_ep = parsed.get("--endpoint"),
            .explicit_dev = parsed.get("--device"),
            .from_source = parsed.has("--from-source"),
            .local_only = parsed.has("--local"),
            .publishers = &publishers.known,
            .allow_tty_trust_prompt = true,
            .request = .{ .name = "", .include_transitive = true },
        });
    };
    if (is_update) {
        if (words.name != null or words.changeEntry()) return refuseEntryWords();
        for (names) |name| if (!manifest.isSafeName(name)) {
            std.debug.print("qpk approve: invalid dependency name '{s}'\n", .{name});
            return error.InvalidArgs;
        };
        return runInstall(ctx, .{
            .mode = .update,
            .explicit_ep = parsed.get("--endpoint"),
            .explicit_dev = parsed.get("--device"),
            .from_source = parsed.has("--from-source"),
            .local_only = parsed.has("--local"),
            .publishers = &publishers.known,
            .allow_tty_trust_prompt = true,
            .request = .{ .name = arg, .include_transitive = names.len > 1 },
            // One name can also be a package that is only here for another one.
            .positionals = if (names.len > 1) names else &.{},
        });
    }
    if (package_arg.resolve(null, arg) == .unknown and !manifest.isSafeName(arg)) {
        std.debug.print("qpk approve: invalid dependency name '{s}'\n", .{arg});
        return error.InvalidArgs;
    }
    var gen = try fetcher.openGenerationWrite(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();
    var m = try parseManifestFromGen(ctx.gpa, &gen);
    defer m.deinit();
    // With `--name`, as in `qpk add`, the address makes an entry of that name.
    const is_spec = package_arg.resolve(if (words.name == null) &m else null, arg) == .spec;
    if (!is_spec and (words.name != null or words.changeEntry())) return refuseEntryWords();
    return runInstallWithGen(ctx, &gen, &m, null, .{
        .mode = if (is_spec) .resolve_add else .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .from_source = parsed.has("--from-source"),
        .local_only = parsed.has("--local"),
        .publishers = &publishers.known,
        .allow_tty_trust_prompt = true,
        .request = if (is_spec) .{ .name = "", .include_transitive = true } else .{ .name = arg },
        .positionals = if (is_spec) &.{arg} else &.{},
        .entry = words,
    });
}

fn refuseEntryWords() error{InvalidArgs} {
    std.debug.print("qpk approve: --name, --kind, --subdir, --version, --sha256 and --build make the entry that add writes; give them with the address of one package\n", .{});
    return error.InvalidArgs;
}

fn runInstall(ctx: *Ctx, opts: InstallOptions) !void {
    var gen = try fetcher.openGenerationWrite(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();
    return runInstallWithGen(ctx, &gen, null, null, opts);
}

fn runInstallWithGen(
    ctx: *Ctx,
    gen: *activation.Generation,
    preloaded_m: ?*manifest.Manifest,
    preloaded_proposed: ?[]const u8,
    opts: InstallOptions,
) !void {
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
    defer if (request) |*r| r.deinit(allocator);

    var filter_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer filter_names.deinit(allocator);
    var inline_specs: std.ArrayListUnmanaged(package_arg.Spec) = .empty;
    defer inline_specs.deinit(allocator);
    const has_args = opts.positionals.len != 0;

    if (mode == .lock) {
        for (opts.positionals) |arg| {
            if (manifest.looksLikeShorthandSpec(arg)) {
                std.debug.print("qpk lock: '{f}' is the address of a package, but lock takes only the names of packages in {s}; to add the package and lock it, run {f}\n", .{
                    manifest.ScreenText{ .text = arg },
                    manifest.MANIFEST_FILE,
                    process_scope.here(&.{.{ .id = .add, .args = &.{arg} }}),
                });
                return error.InvalidArgs;
            }
        }
    }

    if (allow_builds and no_build) return error.InvalidArgs;
    if (allow_resolution and allow_builds) {
        std.debug.print("qpk: --allow-builds cannot be used with resolving commands (lock, add, update); lock first, then run {f}\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--allow-builds"} }})});
        return error.InvalidArgs;
    }
    if (mode == .lock and (frozen or offline or request != null)) return error.InvalidArgs;
    if (request != null and (allow_builds or frozen or offline or (has_args and mode == .install))) return error.InvalidArgs;
    if (opts.weight_name) |wname| {
        if (mode != .install or frozen or request != null or has_args) {
            std.debug.print("qpk install --weight: cannot be combined with positional packages or --frozen\n", .{});
            return error.InvalidArgs;
        }
        if (!manifest.isSafeName(wname)) {
            std.debug.print("qpk install --weight: invalid weight name '{s}'\n", .{wname});
            return error.InvalidArgs;
        }
    }
    const locked_mode = (frozen or offline) and opts.weight_name == null;
    if (locked_mode and (allow_update or has_args)) {
        std.debug.print("qpk install: {s} installs exactly what {s} has and takes no package names\n", .{ if (frozen) "--frozen" else "--offline", manifest.LOCK_FILE });
        return error.InvalidArgs;
    }
    const reader_cmd: lock_reader.Command = switch (mode) {
        .install => if (request != null) .approve else if (locked_mode) .install_locked else .install,
        .lock => .lock,
        .update => .update,
        .resolve_add => .add,
    };
    const lock_policy = lock_reader.policyFor(reader_cmd, process_scope.invocation());
    var lf = try lock_reader.readFromGeneration(allocator, gen, lock_policy);
    defer lf.deinit();

    var owned_m: ?manifest.Manifest = if (preloaded_m == null) try parseManifestFromGen(allocator, gen) else null;
    defer if (owned_m) |*om| om.deinit();
    const m: *manifest.Manifest = preloaded_m orelse &owned_m.?;

    // `lock` and `update` take only names; a name that is not declared is refused below.
    const takes_specs = mode == .install or mode == .resolve_add;
    for (opts.positionals) |arg| {
        found: switch (package_arg.resolve(m, arg)) {
            .declared => |name| try filter_names.append(allocator, name),
            .unknown => if (mode == .install)
                continue :found try findPlainName(ctx, .install, m, &lf, arg, false, if (opts.from_source) null else opts.publishers)
            else
                try filter_names.append(allocator, arg),
            .spec => |spec| if (takes_specs)
                try inline_specs.append(allocator, spec)
            else
                try filter_names.append(allocator, arg),
        }
    }
    if (request) |*r| r.name = package_arg.declaredName(m, r.name);
    var needs_zig_preflight = false;
    const fb_bin_dir = try home_env_mod.commandBinDirOptional(allocator, ctx.cli_env.homeEnv());
    defer if (fb_bin_dir) |b| allocator.free(b);
    const gh_api_off = if (ctx.cli_env.cfg.get(.qpk_github_api_url)) |u| std.mem.eql(u8, u, "off") else false;
    const eager_github_zig = opts.from_source or gh_api_off;
    // The kind of a new package comes from a download, so a missing Zig is reported before it.
    if (eager_github_zig and mode == .install and request == null and !no_build) {
        for (inline_specs.items) |spec| {
            if (!spec.requiresZig()) continue;
            _ = try zig_preflight.ensurePinnedZig(allocator, io, ctx.cli_env.toolEnv(), fb_bin_dir);
            break;
        }
    }

    // Resolve inline specs in memory and write `quickpack.yaml` only after commit.
    var inline_proposed: ?[]u8 = null;
    defer if (inline_proposed) |p| allocator.free(p);
    var approved_spec_dep_name: ?[]u8 = null;
    defer if (approved_spec_dep_name) |n| allocator.free(n);
    var replaced_arena: std.heap.ArenaAllocator = .init(allocator);
    defer replaced_arena.deinit();
    var replaced: std.ArrayListUnmanaged([2][]const u8) = .empty;
    var registry_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer registry_names.deinit(allocator);
    try registry_names.appendSlice(allocator, opts.registry_names);
    if (inline_specs.items.len > 0) {
        var names: std.StringHashMapUnmanaged(package_arg.Spec) = .empty;
        defer names.deinit(allocator);
        for (inline_specs.items) |spec| {
            if (spec.requiresZig()) needs_zig_preflight = true;
            var dep = try opts.entry.depOf(ctx, if (request != null) "approve" else "install", spec, if (spec.short) |entry| entry.short_name else spec.text);
            errdefer dep.deinit(allocator);
            // The kind of a short name is in its table.
            if (spec.short == null and opts.entry.kind == null) {
                _ = manifest_edit.startFromDeclaredKind(m, &dep);
                try applyDeclaredKind(ctx, gen, m, &dep, opts);
            }
            const slot = try names.getOrPut(allocator, dep.name);
            if (slot.found_existing) {
                const first = slot.value_ptr.*;
                const first_arg = if (first.short) |entry| entry.short_name else first.text;
                const arg = if (spec.short) |entry| entry.short_name else spec.text;
                if ((first.short != null and spec.short != null) or std.mem.eql(u8, first.text, spec.text)) {
                    std.debug.print("qpk install: '{s}' and '{s}' name the same package, '{s}'; give it once\n", .{ first_arg, arg, dep.name });
                    return error.InvalidArgs;
                }
                std.debug.print("qpk install: '{s}' and '{s}' both want the name '{s}'; install one of them with {f}\n", .{
                    first_arg,
                    arg,
                    dep.name,
                    process_scope.here(&.{.{ .id = .add, .args = &.{ "<spec>", "--name", "<other-name>" } }}),
                });
                return error.DuplicateDependency;
            }
            slot.value_ptr.* = spec;
            try filter_names.append(allocator, dep.name);
            if (spec.from_registry) try registry_names.append(allocator, dep.name);
            if (request != null and request.?.name.len == 0) {
                approved_spec_dep_name = try allocator.dupe(u8, dep.name);
                request.?.name = approved_spec_dep_name.?;
            }
            if (request == null) if (try manifest_edit.replacedAlloc(replaced_arena.allocator(), m, &dep)) |was| {
                try replaced.append(replaced_arena.allocator(), .{ try replaced_arena.allocator().dupe(u8, dep.name), was });
            };
            try manifest_edit.putDep(allocator, m, &dep, opts.entry.build != null);
        }
        if (request == null) {
            inline_proposed = try manifest_edit.proposeAlloc(allocator, gen, m);
        }
    }

    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();
    const prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, opts.publishers.host.trust_publishers, opts.allow_tty_trust_prompt);
    recipe.printDeviceSummaryLine(triple, &rc.probe);

    var resolved_weight: ?fetcher.ResolvedDeclaredWeight = null;
    defer if (resolved_weight) |*rw| rw.deinit(allocator);
    if (opts.weight_name) |wname| {
        resolved_weight = try fetcher.resolveDeclaredWeightForInstall(allocator, io, m, &lf, triple, wname);
        if (!resolved_weight.?.dep.matchesEndpoint(triple.backend)) {
            fetcher.reportUnsupportedEndpoint(&resolved_weight.?.dep, triple.backend);
            fetcher.reportUnsupportedEndpointHint();
            return error.UnsupportedEndpoint;
        }
    }

    // A direct approval should resolve just that root and its dependencies.
    // Transitive approvals still need the full graph to locate their slot.
    if (request) |*r| {
        if (filter_names.items.len == 0 and m.findDepConst(r.name) != null) {
            try filter_names.append(allocator, r.name);
            if (mode == .update) r.include_transitive = true;
        }
    }
    for (filter_names.items) |name| {
        const dep = m.findDepConst(name) orelse {
            if (lf.hasPackage(name)) {
                std.debug.print("qpk: '{s}' is here only because another package needs it; name that package, or give no name for all packages\n", .{name});
            } else std.debug.print("qpk: unknown dependency '{s}'\n", .{name});
            return error.UnknownDependency;
        };
        if (!dep.matchesEndpoint(triple.backend)) {
            fetcher.reportUnsupportedEndpoint(dep, triple.backend);
            fetcher.reportUnsupportedEndpointHint();
            return error.UnsupportedEndpoint;
        }
    }
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(allocator, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer if (user_scope_gdir) |g| allocator.free(g);
    const is_user_scope = user_scope_gdir != null;
    const mode_allows_builds = (mode == .install) or (is_user_scope and (mode == .resolve_add or (mode == .update and filter_names.items.len > 0)));
    var inputs: [32]u8 = undefined;
    var expected_fingerprint: ?[64]u8 = null;
    var expected_section_key: ?[]const u8 = null;
    var sort_lists = true;
    var effective_run_builds = mode_allows_builds and (request == null) and !no_build;
    if (locked_mode) {
        const fixed_builds: ?bool = if (no_build) false else if (allow_builds) true else null;
        const fm = try resolution.checkFingerprint(
            &lf,
            m,
            triple,
            fixed_builds,
            "qpk",
        );
        inputs = fm.inputs;
        sort_lists = fm.sort_lists;
        effective_run_builds = fm.builds;
        try release_fetch.checkSectionArchiveFlags(fm.section, opts.from_source);
        var replay = try resolution.preflight(
            io,
            &lf,
            fm.section,
            m,
            triple,
            fm.expected,
            offline,
            if (offline and !opts.local_only) ctx.cli_env.homeEnv() else null,
            is_user_scope,
        );
        if (replay == .warm and !opts.rebuild) {
            replay = try resolution.replayOnThisMachine(allocator, io, fm.section, ctx.cli_env.toolEnv(), ctx.cli_env.homeEnv(), effective_run_builds and !offline);
        }
        if (replay == .warm and !opts.rebuild and try fetcher.mayHaveWrongNeighbour(allocator, ".", fm.section)) replay = .stage;
        if (frozen and !offline) {
            try fetcher.verifyFrozenSectionReleasePins(
                allocator,
                io,
                fm.section,
                prebuilt_host,
                opts.from_source,
                ctx.cli_env.cfg.get(.qpk_github_api_url),
                ctx.cli_env.toolEnv(),
            );
        }
        switch (replay) {
            .warm => {
                if (!opts.rebuild) {
                    const live = manifest.STORE_DIR;
                    if (!no_build) try resolution.requireLibraries(allocator, io, live, fm.section, m, triple);
                    try fetcher.refuseExtraPackages(allocator, live, fm.section, "qpk install");
                    try fetcher.runtimeLibrariesForSectionCmd(allocator, live, fm.section, "qpk install");
                    try fetcher.refreshStoreLock(allocator, io, gen, fm.section, .{
                        .home_env = ctx.cli_env.homeEnv(),
                        .explicit_global_dir = ctx.global_dir,
                        .no_modify_path = opts.no_modify_path,
                    });
                    std.debug.print("qpk: verified {d} locked packages from local store\n", .{fm.section.entries.items.len});
                    return;
                }
                expected_fingerprint = fm.expected;
                expected_section_key = fm.section.key;
            },
            .stage => {
                expected_fingerprint = fm.expected;
                expected_section_key = fm.section.key;
            },
        }
    } else {
        inputs = try resolution.prepare(m);
        if (offline) {
            // Only `--weight` gets here. Its files come from the shared store by the digest in the
            // lock, so the manifest and the patches must still be those of the lock (#1940). The
            // other packages stay as they are; the store need not hold them.
            const fm = try resolution.checkFingerprint(&lf, m, triple, null, "qpk");
            _ = try resolution.preflight(io, &lf, fm.section, m, triple, fm.expected, false, null, is_user_scope);
        }
    }

    // Run the pre-download Zig version check ONLY when builds will actually execute
    // (never on a warm locked store replay or `--no-build`), and before any network fetch.
    // Every command uses the same build PATH when `zig` lives in `~/.local/bin` (off `PATH`), so
    // that permits match and `add` and `update` find the builds of `install`.
    var effective_tool_env = ctx.cli_env.toolEnv();
    const augmented_build_path = try zig_preflight.buildPathWithFallback(allocator, ctx.cli_env.buildPath(), fb_bin_dir);
    defer if (augmented_build_path) |p| allocator.free(p);
    if (effective_run_builds and resolved_weight == null) {
        if (needs_zig_preflight and !eager_github_zig) {
            // Short-name `github:` installs may resolve to a ready-built archive that needs no Zig;
            // `fetcher.zig` runs `ensurePinnedZig` immediately before building if it falls back to source (#1641).
            needs_zig_preflight = false;
        }
        if (!needs_zig_preflight) {
            if (filter_names.items.len > 0) {
                for (filter_names.items) |fname| {
                    if (m.findDepConst(fname)) |dep| {
                        if (depRequiresZigPreflight(dep) and (dep.source != .github or eager_github_zig)) {
                            needs_zig_preflight = true;
                            break;
                        }
                    }
                }
            } else {
                for (m.deps.items) |*dep| {
                    if (!dep.matchesEndpoint(triple.backend)) continue;
                    if (depRequiresZigPreflight(dep) and (dep.source != .github or eager_github_zig)) {
                        needs_zig_preflight = true;
                        break;
                    }
                }
            }
        }
        if (needs_zig_preflight) {
            _ = try zig_preflight.ensurePinnedZig(allocator, io, effective_tool_env, fb_bin_dir);
        }
    }
    if ((effective_run_builds or request != null) and resolved_weight == null) {
        if (augmented_build_path) |p| effective_tool_env.path_override = p;
    }

    const provided_backends = try m.providedBackendsAlloc(allocator);
    defer {
        for (provided_backends) |pb| allocator.free(pb);
        if (provided_backends.len > 0) allocator.free(provided_backends);
    }
    // Approve the builds of this command, and run it again. The carried options go to both.
    const update_words = try std.mem.concat(allocator, []const u8, &.{ &.{"--update"}, filter_names.items });
    defer allocator.free(update_words);
    var spec_word: [1][]const u8 = undefined;
    var approve_again: [2]command_text.Command = undefined;
    const approval: []const command_text.Command = found: {
        if (mode == .update and filter_names.items.len > 0) {
            approve_again = .{ .{ .id = .approve, .args = update_words }, .{ .id = .update, .args = filter_names.items } };
            break :found &approve_again;
        }
        spec_word = .{opts.source_spec orelse if (inline_specs.items.len == 1 and opts.positionals.len == 1) inline_specs.items[0].text else break :found &.{}};
        approve_again = .{ .{ .id = .approve, .args = &spec_word }, .{ .id = if (opts.source_spec != null) .add else .install, .args = &spec_word } };
        break :found &approve_again;
    };

    // A partial run cannot take other files for a package that it keeps, but these steps can.
    const take_signed_files = if (opts.weight_name) |wname|
        try std.fmt.allocPrint(allocator, "To keep the installed files, declare '{s}' in {s} with `rev:` set to that commit, then run the same command again", .{ wname, manifest.MANIFEST_FILE })
    else switch (mode) {
        .update => try std.fmt.allocPrint(allocator, "To take the signed files, run {f} without a name", .{process_scope.here(&.{.{ .id = .update }})}),
        .resolve_add => try std.fmt.allocPrint(allocator, "To take the signed files, run {f}, then {f} and {f}", .{
            process_scope.here(&.{.{ .id = .add, .args = &.{ "--no-install", opts.source_spec orelse opts.positionals[0] } }}),
            process_scope.here(&.{.{ .id = .lock }}),
            process_scope.here(&.{.{ .id = .install }}),
        }),
        .lock, .install => try std.fmt.allocPrint(allocator, "To take the signed files, run {f} without a name, then {f}", .{ process_scope.here(&.{.{ .id = .lock }}), process_scope.here(&.{.{ .id = .install }}) }),
    };
    defer allocator.free(take_signed_files);

    const installed = try fetcher.installTransactionalWithGen(
        allocator,
        io,
        gen,
        m,
        &lf,
        filter_names.items,
        triple.backend,
        .{
            .allow_update = allow_update,
            // A package that the command names for the first time is looked up, as in `qpk add`.
            .allow_resolution = allow_resolution or inline_specs.items.len > 0 or (resolved_weight != null and !offline),
            .run_builds = effective_run_builds and resolved_weight == null,
            .lock_only = mode == .lock,
            .report_skipped_builds = no_build and mode != .lock,
            .explicit_allow_builds = allow_builds or (locked_mode and effective_run_builds),
            .prompt_approval = mode_allows_builds and (request == null) and effective_run_builds and resolved_weight == null,
            .approval = approval,
            .request = if (request) |*r| r else null,
            .install_weight = if (resolved_weight) |*rw| rw.asSelected() else null,
            .preserve_section_build_mode = resolved_weight != null,
            .target_triple = triple,
            .earlier_v4 = lock_policy.earlier_v4,
            .v4_policy = lock_policy.v4,
            .use_shared_store = !opts.local_only,
            .offline = offline,
            .rebuild = opts.rebuild,
            .provided_backends = @ptrCast(provided_backends),
            .inputs_digest = inputs,
            .expected_fingerprint = expected_fingerprint,
            .expected_section_key = expected_section_key,
            .sort_lists = sort_lists,
            .tool_env = effective_tool_env,
            .home_env = ctx.cli_env.homeEnv(),
            .build_path = augmented_build_path orelse ctx.cli_env.buildPath(),
            .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
            .from_source = opts.from_source,
            .prebuilt_host = prebuilt_host,
            .publishers = opts.publishers,
            .take_signed_files = take_signed_files,
            .registry_names = registry_names.items,
            .legacy_v1 = lock_policy.legacy_v1,
            .explicit_global_dir = ctx.global_dir,
            .no_modify_path = opts.no_modify_path,
        },
    );

    if (request == null) {
        if (preloaded_proposed orelse inline_proposed) |proposed| {
            try fetcher.checkpoint("crash:before-manifest");
            try fetcher.checkpoint("enospc:manifest-write");
            var renamed = false;
            try manifest_edit.write(allocator, gen, proposed, &renamed);
        }
    }
    for (replaced.items) |r| manifest_edit.printReplaced(r[0], r[1]);

    if (ctx.auto_global and (mode == .install or mode == .resolve_add)) {
        std.debug.print("qpk: no project here: installed for your user\n", .{});
    }

    if (frozen or offline) {
        std.debug.print("qpk: installed {d} packages matching the {s} lock\n", .{
            installed,
            if (frozen) "frozen" else "offline",
        });
        return;
    }
    if (request != null) {
        const name = request.?.name;
        if (request.?.recordedSlice().len == 0) {
            std.debug.print("qpk: no package here has a build that needs an approval\n", .{});
        } else std.debug.print("qpk: approved {s}. No builds executed or packages activated.\n", .{if (name.len > 0 and opts.positionals.len < 2) name else "the builds above"});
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

fn printNativeManifest(dir: []const u8) void {
    std.debug.print("qpk adapt: '{s}' already has a native '{s}'\n", .{ dir, manifest.MANIFEST_FILE });
}

fn cmdAdapt(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const target_dir = parsed.positional(0);
    const explicit_name = parsed.get("--name");
    const explicit_kind: manifest.DepKind = if (parsed.get("--kind")) |k|
        try kindOf("adapt", k)
    else
        .lib;
    const overlay_path = parsed.get("--overlay");
    const write_manifest = parsed.has("--write");

    const dir = target_dir orelse ".";
    var loaded_ov: ?adapter.AdapterOverlay = null;
    defer if (loaded_ov) |*ov| ov.deinit(allocator);
    if (overlay_path) |op| {
        loaded_ov = adapter.AdapterOverlay.loadTypedOverlayFile(allocator, op) catch |err| {
            std.debug.print("qpk adapt: cannot use '{f}', the file of --overlay ({s})\n", .{ manifest.ScreenText{ .text = op }, @errorName(err) });
            return err;
        };
    }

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
        printNativeManifest(dir);
        return;
    }

    std.debug.print("# qpk adapt: detected adapter={s}", .{adapted.kind.asString()});
    if (adapted.language) |l| std.debug.print(", language={s}", .{l});
    std.debug.print("\n", .{});

    if (adapted.manifest) |*m| {
        const yaml_text = try m.fileTextAlloc(allocator);
        defer allocator.free(yaml_text);
        if (write_manifest) {
            const clean_dir = std.mem.trimEnd(u8, dir, "/");
            try activation.checkpoint("pause:before-manifest-create");
            var adapt_lock: ?fsopen.FileLock = null;
            defer if (adapt_lock) |*l| l.release();
            if (clean_dir.len > 0) {
                var target_d = try store.Dir.openPath(allocator, clean_dir);
                defer target_d.close();
                const has_hist = (try fsopen.statOptional(allocator, target_d.fd, fetcher.HISTORY_DIR, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .directory)) != null;
                if (has_hist) {
                    const hist_disp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, fetcher.HISTORY_DIR });
                    defer allocator.free(hist_disp);
                    adapt_lock = try project_lock.acquireWrite(allocator, target_d.fd, fetcher.HISTORY_DIR, hist_disp);
                }
            }
            if (!try adapter.writeStandaloneManifest(allocator, dir, yaml_text)) {
                if (loaded_ov == null) {
                    printNativeManifest(dir);
                    return;
                }
                std.debug.print(
                    "qpk adapt: '{s}' already has a '{s}', and it is not replaced; run the command without --write to see the new one, or remove the file first\n",
                    .{ dir, manifest.MANIFEST_FILE },
                );
                return error.AlreadyExists;
            }
            std.debug.print("qpk adapt: wrote '{s}/{s}' (adapter={s})\n", .{
                clean_dir,
                manifest.MANIFEST_FILE,
                adapted.kind.asString(),
            });
        } else {
            try std.Io.File.stdout().writeStreamingAll(io, yaml_text);
        }
    }
}

fn cmdResolve(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const dep_opt = parsed.positional(0);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.resolve, process_scope.invocation()));
    defer lf.deinit();

    const target_env = ctx.cli_env.targetEnv();

    var active_endpoint_owned: ?[]u8 = null;
    defer if (active_endpoint_owned) |ae| allocator.free(ae);

    var active_os_owned: ?[]u8 = null;
    defer if (active_os_owned) |ao| allocator.free(ao);
    var active_arch_owned: ?[]u8 = null;
    defer if (active_arch_owned) |aa| allocator.free(aa);

    var resolved_opt: ?manifest.EntrypointSpec = null;
    defer if (resolved_opt) |*ep_clean| ep_clean.deinit(allocator);

    if (dep_opt) |dep_arg| {
        const dep_name = try declaredNameInProject(ctx, dep_arg);
        if (!manifest.isSafeName(dep_name)) {
            std.debug.print("qpk resolve: invalid dependency name '{s}'\n", .{dep_name});
            std.process.exit(1);
        }

        // First check root manifest entry (supports recipe overrides + consumer overrides + exact store kind).
        var found_via_manifest = false;
        if (try parseOptionalManifest(allocator, &gen)) |root_m_val| {
            var root_m = root_m_val;
            defer root_m.deinit();
            var tc = try target_context.resolveTargetContext(allocator, io, target_env, &root_m, explicit_ep, explicit_dev);
            defer tc.deinit(allocator);
            const triple = tc.triple();
            recipe.printDeviceSummaryLine(triple, &tc.probe);
            active_endpoint_owned = try allocator.dupe(u8, triple.backend);
            active_os_owned = try allocator.dupe(u8, triple.os);
            active_arch_owned = try allocator.dupe(u8, triple.arch);
            if (root_m.findDepConst(dep_name)) |d| {
                found_via_manifest = true;
                if (d.matchesEndpoint(triple.backend)) {
                    var opened_st = try store.Store.open(allocator, ".", .live);
                    defer opened_st.deinit(allocator);
                    switch (opened_st) {
                        .ok => |*s| {
                            var opened_pkg = try s.openPackage(d.kind, d.name);
                            defer opened_pkg.deinit(allocator);
                            switch (opened_pkg) {
                                .ok => |*p| {
                                    const section_key = try triple.formatKeyAlloc(allocator);
                                    defer allocator.free(section_key);
                                    const ref = dep_manifest.findPackageRef(&lf, section_key, d, d.name);
                                    resolved_opt = dep_manifest.loadDepEntrypoint(allocator, io, d, p, triple.backend, triple.os, ref) catch |err| {
                                        if (err == error.IoFailed) {
                                            std.debug.print("qpk resolve: package '{s}' ({s}) is not readable\n", .{ d.name, p.path });
                                        } else if (err == error.PathEscape) {
                                            std.debug.print("qpk resolve: package '{s}' ({s}) is a symlink or wrong type\n", .{ d.name, p.path });
                                        }
                                        return err;
                                    };
                                },
                                .missing => {},
                                .wrong_type => |issue| {
                                    std.debug.print("qpk resolve: package folder for '{s}' {s} ({s})\n", .{ d.name, issue.reason, issue.path });
                                    return error.PathEscape;
                                },
                                .unreadable => |issue| {
                                    std.debug.print("qpk resolve: package folder for '{s}' {s} ({s})\n", .{ d.name, issue.reason, issue.path });
                                    return error.IoFailed;
                                },
                            }
                        },
                        .missing => {},
                        .wrong_type => |issue| {
                            std.debug.print("qpk resolve: store path {s} ({s})\n", .{ issue.reason, issue.path });
                            return error.PathEscape;
                        },
                        .unreadable => |issue| {
                            std.debug.print("qpk resolve: store path {s} ({s})\n", .{ issue.reason, issue.path });
                            return error.IoFailed;
                        },
                    }
                }
            }
        }

        // If not in root manifest, probe `.quickpack/<kind>/<dep>/quickpack.yaml`.
        if (!found_via_manifest) {
            var opened_st = try store.Store.open(allocator, ".", .live);
            defer opened_st.deinit(allocator);
            switch (opened_st) {
                .ok => |*s| {
                    for (manifest.DepKind.ALL) |kind| {
                        var opened_pkg = try s.openPackage(kind, dep_name);
                        defer opened_pkg.deinit(allocator);
                        const pkg = switch (opened_pkg) {
                            .ok => |*d| d,
                            .missing => continue,
                            .wrong_type => |issue| {
                                std.debug.print("qpk resolve: package folder for '{s}' {s} ({s})\n", .{ dep_name, issue.reason, issue.path });
                                return error.PathEscape;
                            },
                            .unreadable => |issue| {
                                std.debug.print("qpk resolve: package folder for '{s}' {s} ({s})\n", .{ dep_name, issue.reason, issue.path });
                                return error.IoFailed;
                            },
                        };
                        const ep_for_dep: []const u8 = if (active_endpoint_owned) |ae| ae else blk_dep_ep: {
                            // The target, and with it the lock section, is not known yet.
                            const any_ref = dep_manifest.findPackageRef(&lf, null, null, dep_name);
                            var pkg_m_opt = dep_manifest.packageManifest(allocator, pkg, any_ref) catch |err| {
                                if (err == error.IoFailed) {
                                    std.debug.print("qpk resolve: package '{s}' ({s}) is not readable\n", .{ dep_name, pkg.path });
                                } else if (err == error.PathEscape) {
                                    std.debug.print("qpk resolve: package '{s}' ({s}) is a symlink or wrong type\n", .{ dep_name, pkg.path });
                                }
                                return err;
                            };
                            defer if (pkg_m_opt) |*pm| pm.deinit();
                            var tc = try target_context.resolveTargetContext(
                                allocator,
                                io,
                                target_env,
                                if (pkg_m_opt) |*pm| pm else null,
                                explicit_ep,
                                explicit_dev,
                            );
                            defer tc.deinit(allocator);
                            const triple = tc.triple();
                            recipe.printDeviceSummaryLine(triple, &tc.probe);
                            active_endpoint_owned = try allocator.dupe(u8, triple.backend);
                            active_os_owned = try allocator.dupe(u8, triple.os);
                            active_arch_owned = try allocator.dupe(u8, triple.arch);
                            break :blk_dep_ep active_endpoint_owned.?;
                        };
                        const section_key = dep_manifest.sectionKeyForBackend(&lf, ep_for_dep, active_os_owned.?, active_arch_owned.?);
                        const ref = dep_manifest.findPackageRef(&lf, section_key, null, dep_name);
                        const found_ep_opt = dep_manifest.loadDepEntrypoint(allocator, io, null, pkg, ep_for_dep, active_os_owned.?, ref) catch |err| {
                            if (err == error.IoFailed) {
                                std.debug.print("qpk resolve: package '{s}' ({s}) is not readable\n", .{ dep_name, pkg.path });
                            } else if (err == error.PathEscape) {
                                std.debug.print("qpk resolve: package '{s}' ({s}) is a symlink or wrong type\n", .{ dep_name, pkg.path });
                            }
                            return err;
                        };
                        if (found_ep_opt) |found_ep| {
                            resolved_opt = found_ep;
                            break;
                        }
                    }
                },
                .missing => {},
                .wrong_type => |issue| {
                    std.debug.print("qpk resolve: store path {s} ({s})\n", .{ issue.reason, issue.path });
                    return error.PathEscape;
                },
                .unreadable => |issue| {
                    std.debug.print("qpk resolve: store path {s} ({s})\n", .{ issue.reason, issue.path });
                    return error.IoFailed;
                },
            }
        }
    } else {
        var m = blk_rm: {
            if (dep_manifest.sourceManifestAt(allocator, ".")) |maybe_m| {
                if (maybe_m) |loaded| break :blk_rm loaded;
            } else |err| return err;
            break :blk_rm parseManifestFromGen(allocator, &gen) catch |err| {
                if (err == error.ManifestNotFound) {
                    var tc = try target_context.resolveTargetContext(allocator, io, target_env, null, explicit_ep, explicit_dev);
                    tc.deinit(allocator);
                }
                return err;
            };
        };
        defer m.deinit();
        var tc = try target_context.resolveTargetContext(allocator, io, target_env, &m, explicit_ep, explicit_dev);
        defer tc.deinit(allocator);
        const triple = tc.triple();
        recipe.printDeviceSummaryLine(triple, &tc.probe);
        active_endpoint_owned = try allocator.dupe(u8, triple.backend);
        if (m.resolveEntrypoint(triple.backend)) |root_ep| {
            resolved_opt = try root_ep.cloneResolved(allocator, triple.os);
        }
    }

    const active_endpoint: []const u8 = active_endpoint_owned orelse blk_fb: {
        var tc = try target_context.resolveTargetContext(allocator, io, target_env, null, explicit_ep, explicit_dev);
        defer tc.deinit(allocator);
        const triple = tc.triple();
        recipe.printDeviceSummaryLine(triple, &tc.probe);
        active_endpoint_owned = try allocator.dupe(u8, triple.backend);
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
    if (resolved.build) |*bc| {
        try bc.writeYamlField(w, "", "build", .file);
    }
    const out = try aw.toOwnedSlice();
    defer allocator.free(out);
    try std.Io.File.stdout().writeStreamingAll(io, out);
}

fn cmdInspect(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const target_opt = parsed.positional(0);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const explicit_header = parsed.get("--header");
    const format: inspect_mod.OutputFormat = if (parsed.get("--format")) |fmt|
        inspect_mod.OutputFormat.fromString(fmt) orelse {
            std.debug.print("qpk inspect: invalid --format '{s}' (expected 'json' or 'md')\n", .{fmt});
            return error.InvalidArgs;
        }
    else
        .json;

    const target_env = ctx.cli_env.targetEnv();

    var endpoint_owned: ?[]u8 = null;
    defer if (endpoint_owned) |s| allocator.free(s);
    var pkg_name_owned: ?[]u8 = null;
    defer if (pkg_name_owned) |s| allocator.free(s);
    var pkg_version_owned: ?[]u8 = null;
    defer if (pkg_version_owned) |s| allocator.free(s);
    var pkg_kind_owned: ?[]u8 = null;
    defer if (pkg_kind_owned) |s| allocator.free(s);
    var pkg_header_owned: ?[]u8 = null;
    defer if (pkg_header_owned) |s| allocator.free(s);
    var binary_path_owned: ?[]u8 = null;
    defer if (binary_path_owned) |s| allocator.free(s);
    var ep_symbol_owned: ?[]u8 = null;
    defer if (ep_symbol_owned) |s| allocator.free(s);
    var shutdown_symbol_owned: ?[]u8 = null;
    defer if (shutdown_symbol_owned) |s| allocator.free(s);

    var binary_info_opt: ?inspect_mod.BinaryInfo = null;
    defer if (binary_info_opt) |*bi| bi.deinit(allocator);
    var header_parse_opt: ?inspect_mod.HeaderParseResult = null;
    defer if (header_parse_opt) |*hp| hp.deinit(allocator);

    var target_label_owned: ?[]u8 = null;
    defer if (target_label_owned) |s| allocator.free(s);

    const is_direct_binary = if (target_opt) |t| try inspect_mod.looksLikeBinaryPath(allocator, t) else false;

    if (is_direct_binary) {
        const bin_path = target_opt.?;
        target_label_owned = try allocator.dupe(u8, bin_path);
        binary_path_owned = try allocator.dupe(u8, bin_path);
        binary_info_opt = inspect_mod.inspectBinaryTyped(allocator, fsopen.CWD, bin_path) catch |err| {
            std.debug.print("qpk inspect: failed to inspect binary '{s}': {s}\n", .{ bin_path, @errorName(err) });
            return err;
        };

        // Enrich with root manifest metadata only when CWD has a quickpack.yaml and the
        // target binary resolves to the project's configured entrypoint library (canonical match).
        if ((try fsopen.statAnyOptional(allocator, fsopen.CWD, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 })) != null) {
            var gen = try fetcher.openGenerationRead(allocator, io);
            defer gen.deinit();
            if (try parseOptionalManifest(allocator, &gen)) |root_m_val| {
                var root_m = root_m_val;
                defer root_m.deinit();
                var tc = try target_context.resolveTargetContext(allocator, io, target_env, &root_m, explicit_ep, explicit_dev);
                defer tc.deinit(allocator);
                const triple = tc.triple();
                endpoint_owned = try allocator.dupe(u8, triple.backend);
                if (root_m.resolveEntrypoint(triple.backend)) |root_ep| {
                    var ep = try root_ep.cloneResolved(allocator, triple.os);
                    defer ep.deinit(allocator);
                    const bin_real = try fsopen.canonicalPathOptional(allocator, bin_path);
                    defer if (bin_real) |p| allocator.free(p);
                    const ep_real = try fsopen.canonicalPathOptional(allocator, ep.library);
                    defer if (ep_real) |p| allocator.free(p);
                    const same_bin = std.mem.eql(u8, ep.library, bin_path) or
                        (bin_real != null and ep_real != null and std.mem.eql(u8, bin_real.?, ep_real.?));
                    if (same_bin) {
                        pkg_name_owned = try allocator.dupe(u8, root_m.name);
                        if (root_m.version) |v| pkg_version_owned = try allocator.dupe(u8, v);
                        if (root_m.package_kind) |pk| pkg_kind_owned = try allocator.dupe(u8, @tagName(pk));
                        if (root_m.package_header) |ph| pkg_header_owned = try allocator.dupe(u8, ph);
                        if (ep.symbol) |sym| ep_symbol_owned = try allocator.dupe(u8, sym);
                        if (ep.shutdown_symbol) |sh| shutdown_symbol_owned = try allocator.dupe(u8, sh);
                    }
                }
            }
        }

        if (explicit_header) |hdr| {
            header_parse_opt = inspect_mod.parseHeaderTyped(allocator, fsopen.CWD, hdr) catch |err| {
                std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                return err;
            };
        } else if (pkg_header_owned) |hdr| {
            if ((try fsopen.statAnyOptional(allocator, fsopen.CWD, hdr, .{ .source = .project, .max_bytes = 0 })) != null) {
                header_parse_opt = inspect_mod.parseHeaderProject(allocator, fsopen.CWD, hdr) catch |err| {
                    std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                    return err;
                };
            }
        }
    } else if (target_opt) |target| {
        if (!manifest.isSafeName(target)) {
            std.debug.print("qpk inspect: invalid target name '{s}'\n", .{target});
            return error.InvalidArgs;
        }
        const dep_name = try declaredNameInProject(ctx, target);
        target_label_owned = try allocator.dupe(u8, dep_name);

        var gen = try fetcher.openGenerationRead(allocator, io);
        defer gen.deinit();
        var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.resolve, process_scope.invocation()));
        defer lf.deinit();

        var opened_st = try store.Store.open(allocator, ".", .live);
        defer opened_st.deinit(allocator);
        const st = switch (opened_st) {
            .ok => |*s| s,
            .missing => {
                std.debug.print("qpk inspect: dependency '{s}' not installed ('.quickpack/' not found)\n", .{dep_name});
                return error.InspectTargetMissing;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk inspect: store path {s} ({s})\n", .{ issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk inspect: store path {s} ({s})\n", .{ issue.reason, issue.path });
                return error.IoFailed;
            },
        };

        var root_m_opt = try parseOptionalManifest(allocator, &gen);
        defer if (root_m_opt) |*rm| rm.deinit();

        var found_pkg = false;
        const root_dep: ?*const manifest.DepSpec = if (root_m_opt) |*rm| rm.findDepConst(dep_name) else null;

        const kinds_to_probe: []const manifest.DepKind = if (root_dep) |d|
            &[_]manifest.DepKind{d.kind}
        else
            &manifest.DepKind.ALL;

        for (kinds_to_probe) |kind| {
            var opened_pkg = try st.openPackage(kind, dep_name);
            defer opened_pkg.deinit(allocator);
            const pkg = switch (opened_pkg) {
                .ok => |*p| p,
                .missing => continue,
                .wrong_type => |issue| {
                    std.debug.print("qpk inspect: package folder for '{s}' {s} ({s})\n", .{ dep_name, issue.reason, issue.path });
                    return error.PathEscape;
                },
                .unreadable => |issue| {
                    std.debug.print("qpk inspect: package folder for '{s}' {s} ({s})\n", .{ dep_name, issue.reason, issue.path });
                    return error.IoFailed;
                },
            };
            found_pkg = true;

            const section_key_opt: ?[]u8 = blk_sk: {
                if (root_m_opt) |*rm| {
                    var tc = try target_context.resolveTargetContext(allocator, io, target_env, rm, explicit_ep, explicit_dev);
                    defer tc.deinit(allocator);
                    const triple = tc.triple();
                    endpoint_owned = try allocator.dupe(u8, triple.backend);
                    break :blk_sk try triple.formatKeyAlloc(allocator);
                }
                break :blk_sk null;
            };
            defer if (section_key_opt) |sk| allocator.free(sk);

            const ref = dep_manifest.findPackageRef(&lf, section_key_opt, root_dep, dep_name);
            var pkg_m_opt = try dep_manifest.packageManifest(allocator, pkg, ref);
            defer if (pkg_m_opt) |*pm| pm.deinit();

            var active_os_owned: []u8 = undefined;
            if (endpoint_owned == null) {
                var tc = try target_context.resolveTargetContext(
                    allocator,
                    io,
                    target_env,
                    if (pkg_m_opt) |*pm| pm else null,
                    explicit_ep,
                    explicit_dev,
                );
                defer tc.deinit(allocator);
                const triple = tc.triple();
                endpoint_owned = try allocator.dupe(u8, triple.backend);
                active_os_owned = try allocator.dupe(u8, triple.os);
            } else {
                var tc = try target_context.resolveTargetContext(
                    allocator,
                    io,
                    target_env,
                    if (root_m_opt) |*rm| rm else null,
                    explicit_ep,
                    explicit_dev,
                );
                defer tc.deinit(allocator);
                active_os_owned = try allocator.dupe(u8, tc.triple().os);
            }
            defer allocator.free(active_os_owned);

            if (pkg_m_opt) |*pm| {
                pkg_name_owned = try allocator.dupe(u8, pm.name);
                if (pm.version) |v| pkg_version_owned = try allocator.dupe(u8, v);
                if (pm.package_kind) |pk| pkg_kind_owned = try allocator.dupe(u8, @tagName(pk));
                if (pm.package_header) |ph| pkg_header_owned = try allocator.dupe(u8, ph);
            }
            if (pkg_header_owned == null) {
                if (root_dep) |d| {
                    if (d.adapter_overlay) |*ov| {
                        if (ov.header) |oh| pkg_header_owned = try allocator.dupe(u8, oh);
                    }
                }
            }

            if (try dep_manifest.loadDepEntrypoint(allocator, io, root_dep, pkg, endpoint_owned.?, active_os_owned, ref)) |ep_val| {
                var ep = ep_val;
                defer ep.deinit(allocator);
                binary_path_owned = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ pkg.path, ep.library });
                if (ep.symbol) |sym| ep_symbol_owned = try allocator.dupe(u8, sym);
                if (ep.shutdown_symbol) |sh| shutdown_symbol_owned = try allocator.dupe(u8, sh);
                if ((try fsopen.statAnyOptional(allocator, pkg.fd, ep.library, .{ .source = .project, .max_bytes = 0 })) != null) {
                    binary_info_opt = inspect_mod.inspectBinaryProject(allocator, pkg.fd, ep.library) catch |err| {
                        std.debug.print("qpk inspect: failed to inspect '{s}': {s}\n", .{ binary_path_owned.?, @errorName(err) });
                        return err;
                    };
                }
            }

            if (explicit_header) |hdr| {
                header_parse_opt = inspect_mod.parseHeaderTyped(allocator, fsopen.CWD, hdr) catch |err| {
                    std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                    return err;
                };
            } else if (pkg_header_owned) |hdr| {
                if ((try fsopen.statAnyOptional(allocator, pkg.fd, hdr, .{ .source = .project, .max_bytes = 0 })) != null) {
                    header_parse_opt = inspect_mod.parseHeaderProject(allocator, pkg.fd, hdr) catch |err| {
                        std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                        return err;
                    };
                }
            }
            break;
        }

        if (!found_pkg) {
            std.debug.print("qpk inspect: package '{s}' is not installed in '.quickpack/'\n", .{dep_name});
            return error.InspectTargetMissing;
        }
        if (binary_info_opt == null and header_parse_opt == null) {
            std.debug.print("qpk inspect: package '{s}' has neither a built entrypoint binary nor a declared C header\n", .{dep_name});
            return error.InspectTargetMissing;
        }
    } else {
        var gen = try fetcher.openGenerationRead(allocator, io);
        defer gen.deinit();

        var m = blk_rm: {
            if (try dep_manifest.sourceManifestAt(allocator, ".")) |loaded| break :blk_rm loaded;
            break :blk_rm try parseManifestFromGen(allocator, &gen);
        };
        defer m.deinit();

        var tc = try target_context.resolveTargetContext(allocator, io, target_env, &m, explicit_ep, explicit_dev);
        defer tc.deinit(allocator);
        const triple = tc.triple();
        endpoint_owned = try allocator.dupe(u8, triple.backend);
        target_label_owned = try allocator.dupe(u8, m.name);
        pkg_name_owned = try allocator.dupe(u8, m.name);
        if (m.version) |v| pkg_version_owned = try allocator.dupe(u8, v);
        if (m.package_kind) |pk| pkg_kind_owned = try allocator.dupe(u8, @tagName(pk));
        if (m.package_header) |ph| pkg_header_owned = try allocator.dupe(u8, ph);

        if (m.resolveEntrypoint(triple.backend)) |root_ep| {
            var ep = try root_ep.cloneResolved(allocator, triple.os);
            defer ep.deinit(allocator);
            binary_path_owned = try allocator.dupe(u8, ep.library);
            if (ep.symbol) |sym| ep_symbol_owned = try allocator.dupe(u8, sym);
            if (ep.shutdown_symbol) |sh| shutdown_symbol_owned = try allocator.dupe(u8, sh);
            if ((try fsopen.statAnyOptional(allocator, fsopen.CWD, ep.library, .{ .source = .project, .max_bytes = 0 })) != null) {
                binary_info_opt = inspect_mod.inspectBinaryProject(allocator, fsopen.CWD, ep.library) catch |err| {
                    std.debug.print("qpk inspect: failed to inspect '{s}': {s}\n", .{ ep.library, @errorName(err) });
                    return err;
                };
            }
        }

        if (explicit_header) |hdr| {
            header_parse_opt = inspect_mod.parseHeaderTyped(allocator, fsopen.CWD, hdr) catch |err| {
                std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                return err;
            };
        } else if (pkg_header_owned) |hdr| {
            if ((try fsopen.statAnyOptional(allocator, fsopen.CWD, hdr, .{ .source = .project, .max_bytes = 0 })) != null) {
                header_parse_opt = inspect_mod.parseHeaderProject(allocator, fsopen.CWD, hdr) catch |err| {
                    std.debug.print("qpk inspect: failed to parse header '{s}': {s}\n", .{ hdr, @errorName(err) });
                    return err;
                };
            }
        }

        if (binary_info_opt == null and header_parse_opt == null) {
            std.debug.print("qpk inspect: project '{s}' has neither a built entrypoint binary nor a declared C header (pass a binary path or --header <path>)\n", .{m.name});
            return error.InspectTargetMissing;
        }
    }

    var report = try inspect_mod.buildReport(allocator, .{
        .target = target_label_owned orelse ".",
        .endpoint = endpoint_owned,
        .package = .{
            .name = pkg_name_owned,
            .version = pkg_version_owned,
            .kind = pkg_kind_owned,
            .header = pkg_header_owned,
        },
        .binary_path = binary_path_owned,
        .binary_present = binary_info_opt != null,
        .binary_info = if (binary_info_opt) |*bi| bi else null,
        .entrypoint_symbol = ep_symbol_owned,
        .shutdown_symbol = shutdown_symbol_owned,
        .header_parse = if (header_parse_opt) |*hp| hp else null,
    });
    defer report.deinit(allocator);

    const out = switch (format) {
        .json => try inspect_mod.formatJsonAlloc(allocator, &report),
        .md => try inspect_mod.formatMarkdownAlloc(allocator, &report),
    };
    defer allocator.free(out);
    try std.Io.File.stdout().writeStreamingAll(io, out);
}

fn cmdVerify(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    const resolution = @import("resolution.zig");
    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.verify, process_scope.invocation()));
    defer lf.deinit();

    if (lf.sections.items.len == 0) {
        std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
        return error.EmptyLockfile;
    }

    const has_explicit_target = target_context.hasExplicitTarget(ctx.cli_env.targetEnv(), explicit_ep, explicit_dev);

    var m_opt: ?manifest.Manifest = if (has_explicit_target)
        try parseManifestFromGen(allocator, &gen)
    else
        try parseOptionalManifest(allocator, &gen);
    defer if (m_opt) |*m| m.deinit();

    var tc = try target_context.resolveTargetContext(
        allocator,
        io,
        ctx.cli_env.targetEnv(),
        if (m_opt) |*m| m else null,
        explicit_ep,
        explicit_dev,
    );
    defer tc.deinit(allocator);
    const triple = tc.triple();
    recipe.printDeviceSummaryLine(triple, &tc.probe);

    const active_sec: *const manifest.LockSection = blk_sec: {
        if (m_opt) |*m| {
            // #822/#953: plain `qpk verify` ALWAYS resolves the current triple's lock section
            // and validates its resolution fingerprint unconditionally whenever `quickpack.yaml` exists.
            const fm = try resolution.checkFingerprint(
                &lf,
                m,
                triple,
                null,
                "qpk verify",
            );
            break :blk_sec fm.section;
        }
        if (lf.sectionFor(triple)) |sec| break :blk_sec sec;
        std.debug.print("qpk verify: FAIL no lock section for {s}/{s}/{s}; run {f}\n", .{
            triple.backend,
            triple.os,
            triple.arch,
            process_scope.here(&.{.{ .id = .lock }}),
        });
        return error.NoSectionForBackend;
    };

    if (active_sec.entries.items.len == 0) {
        if (!resolution.allowEmptyVerifiedSection(active_sec.resolution != null, m_opt != null)) {
            std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
            return error.EmptyLockfile;
        }
    }

    const user_dir = try bin_links.detectUserScopeGlobalDir(allocator, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer if (user_dir) |g| allocator.free(g);
    var own: VerifyCommand = .{
        .ctx = ctx,
        .user_scope = user_dir != null,
        .section = active_sec,
        .project = if (m_opt) |*m| m else null,
        .triple = triple,
    };
    defer own.deinit();
    try fetcher.verifySection(allocator, manifest.STORE_DIR, active_sec.entries.items, active_sec.os, .{
        .cmd = "qpk verify",
        .section = active_sec.key,
        .libraries = true,
        .top_level = .refuse,
    }, &own);
    if (active_sec.entries.items.len == 0) {
        std.debug.print("qpk verify: no packages for {s}, and none is installed.\n", .{active_sec.key});
        return;
    }
    std.debug.print("qpk verify: all {d} package(s) verified bit-for-bit.\n", .{own.ok});
}

/// What `qpk verify` checks beside `fetcher.verifySection`: the build and the locked patches.
const VerifyCommand = struct {
    ctx: *Ctx,
    section: *const manifest.LockSection,
    project: ?*const manifest.Manifest,
    triple: manifest.TargetTriple,
    user_scope: bool,
    /// The build inputs of the package that is checked now; null if it is not built.
    inputs: ?@import("approval.zig").Inputs = null,
    /// What the machine gives a build now; read for the first package that was built.
    machine: ?@import("approval.zig").Machine = null,
    ok: usize = 0,

    fn deinit(self: *VerifyCommand) void {
        if (self.machine) |*m| m.deinit(self.ctx.gpa);
    }

    pub fn beforeDigest(self: *VerifyCommand, st: *const store.Store, e: *const manifest.LockEntry, dir: *const store.Dir) !void {
        const resolution = @import("resolution.zig");
        self.inputs = try resolution.checkEntryBuiltMatches(self.ctx.gpa, self.ctx.io, st, self.section, self.project, e, dir, self.triple, self.user_scope);
    }

    pub fn package(self: *VerifyCommand, found: fetcher.VerifiedPackage) !void {
        const resolution = @import("resolution.zig");
        const allocator = self.ctx.gpa;
        const e = found.entry;
        const expected_hex = try manifest.validateLockedPin(e);
        if (found.not_built) {
            std.debug.print("qpk verify: FAIL {s} is not built; run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install }}) });
            return error.NotBuilt;
        }
        if (!resolution.isBuiltFrom(found.receipt, e, self.inputs)) {
            std.debug.print("qpk verify: FAIL {s} was built with another build command; run {f}\n", .{ e.name, process_scope.here(&.{.{ .id = .install }}) });
            return error.NotBuilt;
        }
        if (self.inputs != null) {
            if (self.machine == null) {
                self.machine = try resolution.machineNow(allocator, self.ctx.io, self.ctx.cli_env.toolEnv(), self.ctx.cli_env.homeEnv());
            }
            switch (resolution.machineState(found.receipt, e, &self.machine.?)) {
                .same, .unknown => {},
                .changed => |change| resolution.printMachineNote("qpk verify", e.name, change),
            }
        }
        // Verify every locked patch file bit-for-bit through the single patchsrc owner.
        // Missing, unreadable, symlinked, oversize, and tampered patches all produce one
        // unified L1 diagnostic without leaking on-disk hashes or existence.
        for (e.projectPatches()) |lp| {
            const outcome = try patchsrc.verifyLockedPatch(allocator, fsopen.CWD, lp.path, lp.sha256);
            switch (outcome) {
                .ok => {},
                .invalid_path => {
                    std.debug.print("qpk verify: FAIL {s}: unsafe locked patch path '{s}'\n", .{ e.name, lp.path });
                    return error.InvalidPath;
                },
                .mismatch => {
                    const prefix = try std.fmt.allocPrint(allocator, "qpk verify: FAIL {s}: ", .{e.name});
                    defer allocator.free(prefix);
                    patchsrc.printMismatch(prefix, lp.path);
                    std.debug.print("\n", .{});
                    return error.HashMismatch;
                },
            }
        }
        if (self.project) |m| if (!e.isTransitive()) if (m.findDepConst(e.name)) |dep|
            try fetcher.refuseChangedShim(allocator, fsopen.CWD, "qpk verify: FAIL ", dep, found.dir.fd);
        std.debug.print("qpk verify: OK   {s}{s} ({s}", .{
            e.name,
            if (e.isTransitive()) " [transitive]" else "",
            expected_hex[0..@min(expected_hex.len, 16)],
        });
        if (e.patches.items.len > 0) std.debug.print(", patches={d}", .{e.patches.items.len});
        std.debug.print(")\n", .{});
        self.ok += 1;
    }
};

const SelectedLockSection = struct {
    entries: []const manifest.LockEntry,
    section_key: ?[]const u8 = null,
    target_os: []const u8,
};

/// Selects the target triple's lock section for `qpk licenses`, `notices`, `publish`,
/// and `scan` (#953 R3: target section only). Refuses with `NoSectionForBackend` when
/// a non-empty v4 lock has no section for the target, and prints any other sections in
/// the lock that were not covered.
fn selectTargetLockSection(
    allocator: std.mem.Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m_opt: ?*const manifest.Manifest,
    explicit_ep: ?[]const u8,
    explicit_dev: ?[]const u8,
    lf: *const manifest.Lockfile,
    cmd: []const u8,
    emit_uncovered: bool,
) !SelectedLockSection {
    if (lf.isLegacy() or lf.sections.items.len == 0) {
        return .{ .entries = lf.defaultEntries(), .section_key = null, .target_os = backend_catalog.osNameFromTag(builtin.os.tag) };
    }
    var tc = try target_context.resolveTargetContext(
        allocator,
        io,
        target_env,
        m_opt,
        explicit_ep,
        explicit_dev,
    );
    defer tc.deinit(allocator);
    const triple = tc.triple();
    const sec = lf.sectionFor(triple) orelse {
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run {f}\n", .{
            cmd,
            triple.backend,
            triple.os,
            triple.arch,
            process_scope.here(&.{.{ .id = .lock }}),
        });
        return error.NoSectionForBackend;
    };
    if (emit_uncovered and lf.sections.items.len > 1) {
        var uncovered: std.ArrayListUnmanaged([]const u8) = .empty;
        defer uncovered.deinit(allocator);
        for (lf.sections.items) |*other| {
            if (!std.mem.eql(u8, other.key, sec.key)) {
                try uncovered.append(allocator, other.key);
            }
        }
        if (uncovered.items.len > 0) {
            std.mem.sort([]const u8, uncovered.items, {}, struct {
                fn less(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.less);
            std.debug.print("{s}: checked section {s}; sections not covered: ", .{ cmd, sec.key });
            for (uncovered.items, 0..) |k, i| {
                if (i > 0) std.debug.print(", ", .{});
                std.debug.print("{s}", .{k});
            }
            std.debug.print("\n", .{});
        }
    }
    return .{ .entries = sec.entries.items, .section_key = sec.key, .target_os = sec.os };
}

/// Notices and citations are published, so the commands that write them refuse a lock section that nothing confirms.
fn refuseUnprovenSection(
    ctx: *Ctx,
    gen: *const activation.Generation,
    lf: *const manifest.Lockfile,
    section_key: ?[]const u8,
    cmd: []const u8,
) !void {
    var arena: std.heap.ArenaAllocator = .init(ctx.gpa);
    defer arena.deinit();
    const sec = if (section_key) |key| lf.findSection(key) else null;
    if (try fetcher.keptEntriesProven(arena.allocator(), ctx.io, gen, lf, sec, ctx.cli_env.toolEnv())) return;
    std.debug.print("{s}: qpk cannot confirm the entries of {s}, so it writes nothing from them; run {f} first, which compares them\n", .{
        cmd, manifest.LOCK_FILE, process_scope.here(&.{.{ .id = .install }}),
    });
    return error.UnconfirmedLockEntries;
}

fn printDigestMismatch(cmd: []const u8, e: *const manifest.LockEntry, mm: fetcher.DigestMismatch) void {
    if (mm.section) |sk| {
        std.debug.print("{s}: FAIL {s}: installed package does not match locked digest for section {s} (expected {s}, got {s}{s})\n", .{
            cmd,
            e.name,
            sk,
            mm.expected,
            manifest.TREE_DIGEST_PREFIX,
            mm.actual,
        });
    } else {
        std.debug.print("{s}: FAIL {s}: installed package does not match locked digest (expected {s}, got {s}{s})\n", .{
            cmd,
            e.name,
            mm.expected,
            manifest.TREE_DIGEST_PREFIX,
            mm.actual,
        });
    }
}

fn verifyEntryDigest(
    allocator: std.mem.Allocator,
    cmd: []const u8,
    section_key: ?[]const u8,
    e: *const manifest.LockEntry,
    pkg: *const store.Dir,
    rec_opt: ?*const receipt_mod.Receipt,
) !void {
    _ = try lock_reader.requirePin(e, process_scope.invocation());
    var digest_out = try fetcher.verifyLockedDigest(allocator, pkg, e, section_key, rec_opt);
    defer digest_out.deinit(allocator);
    switch (digest_out) {
        // The callers read the source of the package, which is complete without a build.
        .match, .not_built => {},
        .mismatch => |mm| {
            printDigestMismatch(cmd, e, mm);
            return error.HashMismatch;
        },
        .wrong_type => |issue| {
            std.debug.print("{s}: FAIL {s}: {s} {s}\n", .{ cmd, e.name, issue.path, issue.reason });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("{s}: FAIL {s}: {s} {s}\n", .{ cmd, e.name, issue.path, issue.reason });
            return error.IoFailed;
        },
    }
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

fn cmdLicenses(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const write_notices = parsed.has("--write-notices");
    const notices_path = parsed.get("--write-notices") orelse "THIRD_PARTY_NOTICES.md";
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = if (write_notices)
        try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir)
    else
        try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var m_opt: ?manifest.Manifest = try parseOptionalManifest(allocator, &gen);
    defer if (m_opt) |*m| m.deinit();
    const policy_opt: ?*const license.LicensePolicy = if (m_opt) |*m|
        (if (m.license_policy) |*lp| lp else null)
    else
        null;

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.licenses, process_scope.invocation()));
    defer lf.deinit();

    const sel = try selectTargetLockSection(
        allocator,
        io,
        ctx.cli_env.targetEnv(),
        if (m_opt) |*m| m else null,
        explicit_ep,
        explicit_dev,
        &lf,
        "qpk licenses",
        true,
    );
    if (write_notices) try refuseUnprovenSection(ctx, &gen, &lf, sel.section_key, "qpk licenses");
    const entries = sel.entries;
    var opened_st = try store.Store.openOptional(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk licenses: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk licenses: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };

    var proj_dir = try store.Dir.openPath(allocator, ".");
    defer proj_dir.close();

    const proj_name = if (m_opt) |*m|
        m.name
    else if (ctx.global_dir != null)
        "global"
    else
        "quicksilver-app";
    const proj_ver: ?[]const u8 = if (m_opt) |*m| m.version else null;

    var gate = try publish_gate.publishLicenseGate(allocator, io, .{
        .project_name = proj_name,
        .project_version = proj_ver,
        .project_dir = &proj_dir,
        .store_opt = st_opt,
        .entries = entries,
        .section_key = sel.section_key,
        .policy = policy_opt,
        .mode = .report,
        .skip_project_root = (ctx.global_dir != null),
    });
    defer gate.deinit();
    gate.print(.report);

    if (write_notices) {
        if (gate.store_mismatch) {
            std.debug.print("qpk licenses: installed store does not match quickpack.lock; no notices written — run {f}\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }})});
            std.process.exit(2);
        }
        const st = st_opt orelse {
            std.debug.print("qpk licenses: package store not installed; no notices written\n", .{});
            std.process.exit(2);
        };
        const notices_md = try manifest.generateNoticesForEntries(allocator, io, st, proj_name, proj_ver, entries);
        defer allocator.free(notices_md);
        try fetcher.writeNoticesFile(allocator, notices_path, notices_md);
        std.debug.print("qpk licenses: wrote attribution notices to '{s}'\n", .{notices_path});
    }

    if (gate.store_mismatch) {
        std.debug.print("qpk licenses: FAIL (installed store does not match quickpack.lock — run {f})\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{"--frozen"} }})});
        std.process.exit(2);
    }
    if (gate.blocked_count > 0) {
        std.debug.print("qpk licenses: FAIL ({d} package(s) blocked by license policy)\n", .{gate.blocked_count});
        std.process.exit(2);
    }
    if (gate.missing_count > 0) {
        std.debug.print("qpk licenses: FAIL ({d} package(s) not installed)\n", .{gate.missing_count});
        std.process.exit(2);
    }
}

fn cmdNotices(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const write_file = parsed.has("--write");
    const out_path = parsed.get("--write") orelse "THIRD_PARTY_NOTICES.md";
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = if (write_file)
        try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir)
    else
        try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var m_opt: ?manifest.Manifest = try parseOptionalManifest(allocator, &gen);
    defer if (m_opt) |*m| m.deinit();
    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.notices, process_scope.invocation()));
    defer lf.deinit();

    const sel = try selectTargetLockSection(
        allocator,
        io,
        ctx.cli_env.targetEnv(),
        if (m_opt) |*m| m else null,
        explicit_ep,
        explicit_dev,
        &lf,
        "qpk notices",
        true,
    );
    try refuseUnprovenSection(ctx, &gen, &lf, sel.section_key, "qpk notices");
    const entries = sel.entries;

    const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
    const proj_ver: ?[]const u8 = if (m_opt) |*m| m.version else null;
    var opened_st = try store.Store.open(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => {
            std.debug.print("qpk notices: package store not installed (run {f} first)\n", .{process_scope.here(&.{.{ .id = .install }})});
            return error.NotInstalled;
        },
        .wrong_type => |issue| {
            std.debug.print("qpk notices: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk notices: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    const notices_md = try manifest.generateNoticesForEntries(allocator, io, st, proj_name, proj_ver, entries);
    defer allocator.free(notices_md);
    var rec = try receipt_mod.Receipt.readOptionalFromStoreFd(allocator, st.fd);
    defer rec.deinit();
    for (entries) |*e| {
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(allocator);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                std.debug.print("qpk notices: package '{s}' is not installed\n", .{e.name});
                return error.NotInstalled;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk notices: package folder for '{s}' is not accessible ({s}) ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk notices: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        try verifyEntryDigest(allocator, "qpk notices", sel.section_key, e, pkg, &rec);
    }

    if (write_file) {
        try fetcher.writeNoticesFile(allocator, out_path, notices_md);
        std.debug.print("qpk notices: wrote '{s}' ({d} package(s))\n", .{ out_path, entries.len });
    } else {
        try std.Io.File.stdout().writeStreamingAll(io, notices_md);
    }
}

fn cmdCitations(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const write_file = parsed.has("--write");
    const out_path = parsed.get("--write") orelse license.CITATIONS_FILE;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = if (write_file)
        try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir)
    else
        try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var m_opt: ?manifest.Manifest = try parseOptionalManifest(allocator, &gen);
    defer if (m_opt) |*m| m.deinit();
    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.citations, process_scope.invocation()));
    defer lf.deinit();

    const sel = try selectTargetLockSection(
        allocator,
        io,
        ctx.cli_env.targetEnv(),
        if (m_opt) |*m| m else null,
        explicit_ep,
        explicit_dev,
        &lf,
        "qpk citations",
        true,
    );
    try refuseUnprovenSection(ctx, &gen, &lf, sel.section_key, "qpk citations");
    const entries = sel.entries;

    const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
    const proj_ver: ?[]const u8 = if (m_opt) |*m| m.version else null;
    var opened_st = try store.Store.open(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => {
            std.debug.print("qpk citations: package store not installed (run {f} first)\n", .{process_scope.here(&.{.{ .id = .install }})});
            return error.NotInstalled;
        },
        .wrong_type => |issue| {
            std.debug.print("qpk citations: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk citations: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    const citations_md = try manifest.generateCitationsForEntries(
        allocator,
        io,
        st,
        proj_name,
        proj_ver,
        if (m_opt) |*m| m else null,
        entries,
    );
    defer allocator.free(citations_md);
    var rec = try receipt_mod.Receipt.readOptionalFromStoreFd(allocator, st.fd);
    defer rec.deinit();
    for (entries) |*e| {
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(allocator);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                std.debug.print("qpk citations: package '{s}' is not installed\n", .{e.name});
                return error.NotInstalled;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk citations: package folder for '{s}' is not accessible ({s}) ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk citations: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        try verifyEntryDigest(allocator, "qpk citations", sel.section_key, e, pkg, &rec);
    }

    if (write_file) {
        try fetcher.writeNoticesFile(allocator, out_path, citations_md);
        std.debug.print("qpk citations: wrote '{s}' ({d} package(s))\n", .{ out_path, entries.len });
    } else {
        try std.Io.File.stdout().writeStreamingAll(io, citations_md);
    }
}

/// The arguments of a `.git_publish` run in `dir`, with `stdin_data` on its stdin.
fn publishGitArgs(base_env: *const std.process.Environ.Map, dir: []const u8, git_args: []const []const u8, stdout_cap: usize, stdin_data: ?[]const u8) tools.Args {
    return .{
        .git_dir = dir,
        .git_args = git_args,
        .stdin_data = stdin_data,
        .stdout_cap_override = stdout_cap,
        .env_lookup = tools.EnvLookup.fromEnvironMap(base_env),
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
    var res = tools.run(allocator, io, .git_publish, publishGitArgs(env_map, repo_dir, &.{ "config", "--local", "--get", key }, 256, null)) catch return false;
    defer res.deinit(allocator);
    return tools.exitedZero(res) and std.mem.trim(u8, res.stdout, " \t\r\n").len > 0;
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

    var res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, repo_dir, args.items, 4096, null), "qpk publish: git var GIT_COMMITTER_IDENT failed", .{}) catch |err|
        return if (err == tools.Error.Exited) error.CommandFailed else err;
    defer res.deinit(allocator);
    const ident = stripSingleTrailingNewline(res.stdout);
    if (ident.len == 0) {
        std.debug.print("qpk publish: git var GIT_COMMITTER_IDENT printed no identity\n", .{});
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

    var res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, repo_dir, &.{"mktag"}, 64 * 1024, payload), "qpk publish: git mktag failed for package '{s}' (tag '{s}')", .{ pkg_name, git_tag }) catch |err|
        return if (err == tools.Error.Exited) error.CommandFailed else err;
    defer res.deinit(allocator);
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

    var res = try tools.run(allocator, io, .git_publish, publishGitArgs(env_map, repo_dir, &.{ "update-ref", "--stdin" }, 64 * 1024, tx_buf.items));
    defer res.deinit(allocator);

    if (!tools.exitedZero(res)) {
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
    var res = tools.run(allocator, io, .git_publish, publishGitArgs(env_map, repo_dir, &.{ "update-ref", "--stdin" }, 64 * 1024, tx_buf.items)) catch null;
    if (res) |*r| r.deinit(allocator);
}

const PublishValidation = struct {
    publishable: bool,
    name: []u8,
    tag: ?[]u8,
    version: ?[]u8 = null,
    package_kind: ?manifest.DepKind = null,
    tag_prefix: ?[]u8 = null,
    commit_deps: ?publish_gate.CommitDeps = null,

    fn deinit(self: *PublishValidation, allocator: std.mem.Allocator) void {
        if (self.commit_deps) |*deps| deps.deinit();
        allocator.free(self.name);
        if (self.tag) |s| allocator.free(s);
        if (self.version) |v| allocator.free(v);
        if (self.tag_prefix) |tp| allocator.free(tp);
    }
};

fn validatePublishPackage(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    stage_dir: []const u8,
    worktree_top: []const u8,
    commit_sha: []const u8,
    gitlinks: []const []const u8,
    remote: []const u8,
    odb_tree_root: []const u8,
    pkg_rel: []const u8,
    source_archive_path: ?[]const u8,
    target_env: declaration.EnvInput,
    explicit_ep: ?[]const u8,
    explicit_dev: ?[]const u8,
    validate_dir: []const u8,
    worktree_pkg_dir: []const u8,
    is_subdir: bool,
    is_monorepo_root: bool,
    check_only: bool,
    ready_built: bool,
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
    if (!m.has_explicit_version or m.version == null) {
        std.debug.print("qpk publish: '{s}' must declare explicit package.version\n", .{mpath});
        return error.InvalidVersion;
    }

    const ver_str = m.version.?;
    const pv = semver.Version.parse(ver_str) catch {
        std.debug.print("qpk publish: invalid SemVer package.version '{s}'\n", .{ver_str});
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
    if (m.package_kind_text == null) std.debug.print(
        "qpk publish: warning: '{s}' names no kind, so a project that needs it under `libs:` can get it twice; write `kind: kernel` under `package:` in {s} to keep its place under `kernels:`, or the kind that it is\n",
        .{ m.name, manifest.MANIFEST_FILE },
    );

    for (m.deps.items) |*dep| {
        if (fetcher.releaseInputError(allocator, dep)) |why| {
            std.debug.print("qpk publish: dependency '{s}' refused: {s}\n", .{ dep.name, why });
            return error.UnpinnedDependency;
        }
    }
    {
        // An install of this package makes the same checks.
        var as_installed = try manifest.Manifest.parseFromYaml(allocator, mtext);
        defer as_installed.deinit();
        try dep_manifest.bindToPackage(allocator, &as_installed, .{ .source = .github }, pkg_dir_h.fd);
        for (as_installed.deps.items) |*dep| try dep_manifest.checkDeclaredByPackage(dep, m.name);
    }

    const is_scoped = is_subdir or is_monorepo_root;
    const git_tag = try semver.formatPublishTagAlloc(allocator, m.name, m.tag_prefix, target_ver, is_scoped);
    errdefer allocator.free(git_tag);
    // Single owner (#1810): refuse +build metadata and >128-char derived source-archive names
    // up front in both `--check` and `--apply` so publish never emits unreadable releases.
    try manifest.validatePublishReleaseNames(allocator, m.name, target_ver, source_archive_path);

    var all_deps_bundled_in_archive = false;
    var unpacked_archive_dir: ?fsopen.Dir = null;
    defer if (unpacked_archive_dir) |*ud| ud.close();
    var unpacked_archive_path: ?[]u8 = null;
    defer if (unpacked_archive_path) |up| allocator.free(up);
    const tool_env = tools.EnvLookup.fromEnvironMap(env_map);
    const origin_slug = try publish_release.resolveRemoteRepoSlugAlloc(allocator, io, worktree_top, remote, tool_env);
    defer if (origin_slug) |s| allocator.free(s);
    const neighbours: publish_gate.Neighbours = .{ .repo = origin_slug, .pkg_rel = pkg_rel, .kind = m.package_kind orelse .lib, .name = m.name, .deps = m.deps.items };
    if (origin_slug) |own| try publish_gate.requireNamedKeys(m.name, own, m.deps.items);

    // A supplied archive brings the packages of its repository itself.
    var commit_deps: ?publish_gate.CommitDeps = if (source_archive_path == null) blk: {
        var commit_tree = try publish_release.openTypedDir(allocator, odb_tree_root, false);
        defer commit_tree.close();
        break :blk try publish_gate.readCommitDeps(allocator, commit_tree.fd, m.name, &neighbours, ready_built);
    } else null;
    errdefer if (commit_deps) |*deps| deps.deinit();

    const has_build_zig = if (source_archive_path) |arch_path| blk_sa: {
        try publish_release.verifySuppliedSourceArchive(
            allocator,
            io,
            odb_tree_root,
            pkg_rel,
            m.name,
            target_ver,
            git_tag,
            is_scoped,
            gitlinks,
            stage_dir,
            arch_path,
            tool_env,
        );
        const unpack_path = try std.fmt.allocPrint(allocator, "{s}/src-archive-check", .{stage_dir});
        unpacked_archive_path = unpack_path;
        unpacked_archive_dir = try publish_release.openTypedDir(allocator, unpack_path, false);
        const unpack_fd = unpacked_archive_dir.?.fd;

        // Treat declared deps as bundled in the verified `--source-archive` ONLY when every
        // dep is a same-repo GitHub monorepo subdir present inside the archive (and has no
        // external patches). Foreign-repo deps still require a valid locked section.
        if (m.deps.items.len == 0) {
            all_deps_bundled_in_archive = true;
        } else {
            if (origin_slug) |slug| {
                var bundled = true;
                for (m.deps.items) |*dep| {
                    if (dep.source != .github or dep.patches.items.len > 0) {
                        bundled = false;
                        break;
                    }
                    const dep_repo = dep.repo orelse {
                        bundled = false;
                        break;
                    };
                    if (!std.ascii.eqlIgnoreCase(dep_repo, slug)) {
                        bundled = false;
                        break;
                    }
                    const sd = dep.subdir orelse {
                        bundled = false;
                        break;
                    };
                    const st = try fsopen.statOptional(allocator, unpack_fd, sd, .{
                        .source = .project,
                        .max_bytes = 0,
                    }, .directory);
                    if (st == null) {
                        bundled = false;
                        break;
                    }
                }
                all_deps_bundled_in_archive = bundled;
            }
        }

        const bz_rel = if (pkg_rel.len == 0 or std.mem.eql(u8, pkg_rel, "."))
            try allocator.dupe(u8, "build.zig")
        else
            try std.fmt.allocPrint(allocator, "{s}/build.zig", .{pkg_rel});
        defer allocator.free(bz_rel);
        const bz_st = try fsopen.statOptional(allocator, unpack_fd, bz_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .file);
        if (bz_st == null and publish_gate.manifestInvokesZigBuild(&m)) {
            std.debug.print("qpk publish: {s}: manifest runs 'zig build' without '{s}' in --source-archive\n", .{ m.name, bz_rel });
            return error.NotStandalone;
        }
        break :blk_sa (bz_st != null);
    } else try publish_gate.validateStandalonePackage(allocator, pkg_dir_h.fd, &m, &neighbours);

    const scan_target_dir = unpacked_archive_path orelse validate_dir;
    var scan_report: scanner.ScanReport = .init(allocator);
    defer scan_report.deinit();
    try fetcher.scanPackage(allocator, scan_target_dir, m.name, &.{}, &scan_report);
    scan_report.printWarningCount(m.name);
    try release_fetch.verifySourceReleaseTreeHasNoBinaries(allocator, scan_target_dir, m.name);

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ validate_dir, manifest.LOCK_FILE });
    defer allocator.free(lock_path);
    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, lock_path, lock_reader.policyFor(.publish, process_scope.invocation()));
    defer lf.deinit();
    var pub_entries: []const manifest.LockEntry = &.{};
    var pub_section_key: ?[]const u8 = null;
    if (!all_deps_bundled_in_archive) {
        const sel = try selectTargetLockSection(
            allocator,
            io,
            target_env,
            &m,
            explicit_ep,
            explicit_dev,
            &lf,
            "qpk publish",
            true,
        );
        pub_entries = sel.entries;
        pub_section_key = sel.section_key;
        var needs_lock = try manifest.Manifest.parseFromYaml(allocator, mtext);
        defer needs_lock.deinit();
        if (commit_deps != null and !neighbours.inLock(pub_entries)) neighbours.keepLocked(&needs_lock);
        try fetcher.validatePublishLockSection(allocator, &needs_lock, &lf, pub_entries);
        if (needs_lock.deps.items.len == 0) for (pub_entries) |*e| if (e.rootEdge() != null) {
            std.debug.print("qpk publish: {s} still has dependency '{s}', which {s} no longer declares; run {f} and commit the lock\n", .{
                manifest.LOCK_FILE,
                e.name,
                manifest.MANIFEST_FILE,
                process_scope.here(&.{.{ .id = .lock }}),
            });
            return error.ResolutionDrift;
        };
        // The same check as for `qpk install --frozen`, on the files of the commit.
        if (needs_lock.deps.items.len > 0) if (sel.section_key) |key| {
            const sec = lf.findSection(key) orelse return error.NoSectionForBackend;
            const triple: manifest.TargetTriple = .{ .backend = sec.backend, .os = sec.os, .arch = sec.arch };
            const fm = resolution.checkFingerprintInDir(&lf, &needs_lock, triple, null, "qpk publish", pkg_dir_h.fd) catch |err| {
                if (err == error.ResolutionDrift)
                    std.debug.print("qpk publish: quickpack.yaml changed after quickpack.lock was written; run {f} and commit the lock\n", .{process_scope.here(&.{.{ .id = .lock }})});
                return err;
            };
            try resolution.preflightProject(&lf, fm.section, &needs_lock, triple, fm.expected, pkg_dir_h.fd);
        };
    }

    var opened_pst: ?store.Opened(store.Store) = if (pub_entries.len > 0)
        try store.Store.openOptional(allocator, worktree_pkg_dir, .live)
    else
        null;
    defer if (opened_pst) |*op| op.deinit(allocator);
    const pst: ?*const store.Store = if (opened_pst) |*op| switch (op.*) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk publish: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk publish: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    } else null;

    const policy_opt: ?*const license.LicensePolicy = if (m.license_policy) |*lp| lp else null;
    const proj_dir_view: store.Dir = if (unpacked_archive_dir) |ud| .{
        .allocator = allocator,
        .fd = ud.fd,
        .path = @constCast(unpacked_archive_path.?),
    } else .{
        .allocator = allocator,
        .fd = pkg_dir_h.fd,
        .path = @constCast(validate_dir),
    };
    const is_official_repo = if (origin_slug) |s| trust.isOfficialRepoSlug(s) else false;
    // The path is where the package lies in `proj_dir_view`. A supplied archive also holds other packages, which have
    // their own `package.license`. Its files of this package are those of the commit (`verifySuppliedSourceArchive`).
    const at_top = pkg_rel.len == 0 or std.mem.eql(u8, pkg_rel, ".");
    const own_path = if (unpacked_archive_path != null and !at_top)
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ proj_dir_view.path, pkg_rel })
    else
        try allocator.dupe(u8, proj_dir_view.path);
    defer allocator.free(own_path);
    const own_dir_view: store.Dir = .{ .allocator = allocator, .fd = pkg_dir_h.fd, .path = own_path };
    var gate = try publish_gate.publishLicenseGate(allocator, io, .{
        .project_name = m.name,
        .project_version = m.version,
        .project_dir = &proj_dir_view,
        .store_opt = pst,
        .entries = pub_entries,
        .section_key = pub_section_key,
        .policy = policy_opt,
        .manifest_opt = &m,
        .mode = .publish,
        .own_dir = if (is_official_repo) &own_dir_view else null,
    });
    defer gate.deinit();
    gate.print(.publish);
    if (gate.isBlocked()) {
        // On `qpk publish --apply`, when the only gate failure is missing/stale committed
        // `THIRD_PARTY_NOTICES.md` or `CITATIONS.md`, refresh them safely in the working tree
        // (via `fsopen.replaceFile`, refusing symlinks) so the user can commit and re-run.
        if (!check_only and gate.blocked_count == 0 and gate.missing_count == 0 and !gate.store_mismatch and
            (gate.notices_mismatch or gate.citations_mismatch))
        {
            try publish_release.checkAttributionFilesCommitted(allocator, io, worktree_pkg_dir, tool_env);
            var sync_res: fetcher.AttributionSyncResult = .{};
            fetcher.syncProjectAttributionFiles(
                allocator,
                io,
                worktree_pkg_dir,
                m.name,
                m.version,
                &m,
                pst,
                pub_entries,
                false,
                &sync_res,
            ) catch |sync_err| {
                std.debug.print(
                    "qpk publish: could not refresh '{s}' in '{s}' ({s}){s}\n",
                    .{
                        sync_res.file,
                        worktree_pkg_dir,
                        @errorName(sync_err),
                        if (sync_res.notices_written) "; THIRD_PARTY_NOTICES.md is refreshed already" else "",
                    },
                );
                return error.LicenseCheckFailed;
            };
            if (sync_res.notices_written or sync_res.citations_written) {
                const next_step: []const u8 = if (source_archive_path != null)
                    "commit the updated file(s), rebuild --source-archive, and re-run"
                else
                    "commit the updated file(s) and re-run";
                std.debug.print(
                    "qpk publish: refreshed{s}{s} in '{s}'; {s} {f}\n",
                    .{
                        if (sync_res.notices_written) " THIRD_PARTY_NOTICES.md" else "",
                        if (sync_res.citations_written) " CITATIONS.md" else "",
                        worktree_pkg_dir,
                        next_step,
                        process_scope.here(&.{.{ .id = .publish, .args = &.{"--apply"} }}),
                    },
                );
            }
        }
        return error.LicenseCheckFailed;
    }
    if (pst) |st| for (pub_entries) |*e| {
        if (e.isTransitive()) continue;
        const dep = m.findDepConst(e.name) orelse continue;
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(allocator);
        if (opened_pkg != .ok) return error.IoFailed;
        fetcher.refuseChangedShim(allocator, pkg_dir_h.fd, "qpk publish: ", dep, opened_pkg.ok.fd) catch |err| {
            if (err == error.HashMismatch)
                std.debug.print("qpk publish: only committed files count; commit the shim and {s}\n", .{manifest.LOCK_FILE});
            return err;
        };
    };

    const lic_s = std.mem.trim(u8, m.license orelse "", " \t\r\n");
    if (lic_s.len == 0 or license.classifySpdx(lic_s) == .unknown_or_missing) {
        std.debug.print("qpk publish: package.license must be a valid SPDX license identifier (found '{s}')\n", .{lic_s});
        return error.InvalidLicensePolicy;
    }

    if (source_archive_path == null) {
        try publish_release.buildAndVerifyAutoSourceArchive(
            allocator,
            io,
            worktree_top,
            odb_tree_root,
            pkg_rel,
            m.name,
            &neighbours,
            commit_sha,
            gitlinks,
            stage_dir,
            tools.EnvLookup.fromEnvironMap(env_map),
        );
    }

    if (has_build_zig) {
        const iso_root = try activation.temporary(allocator, stage_dir);
        defer allocator.free(iso_root);
        const iso_home = try activation.temporary(allocator, iso_root);
        defer allocator.free(iso_home);
        // A package from a folder lies beside its neighbours, as in a project and in the build of an install.
        const in_place = is_subdir and source_archive_path == null;
        const own_place = try store.lockInstallPath(allocator, m.package_kind orelse .lib, m.name);
        defer allocator.free(own_place);
        const iso_rel = if (in_place) own_place else "pkg";
        const iso_pkg = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ iso_root, iso_rel });
        defer allocator.free(iso_pkg);
        if (in_place) {
            // From the files of the commit, never from the working folder.
            var arena: std.heap.ArenaAllocator = .init(allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var inputs: std.ArrayListUnmanaged(fetcher.BuildInput) = .empty;
            // What comes from elsewhere. The digest says whether two are the same.
            var outside: std.ArrayListUnmanaged(struct { name: []const u8, sha256: []const u8 }) = .empty;
            if (pst) |st| for (pub_entries) |*e| {
                if (e.kind == .weight) continue;
                const name = manifest.packageBaseName(e.name);
                try inputs.append(a, .{ .place = try store.lockInstallPath(a, e.kind, name), .tree = try store.packagePath(a, st.root_path, e.kind, e.name) });
                try outside.append(a, .{ .name = inputs.items[inputs.items.len - 1].place, .sha256 = e.sha256 });
            };
            if (commit_deps) |*deps| for (deps.items) |dep| {
                const dep_tree = try std.fmt.allocPrint(a, "{s}/{s}", .{ odb_tree_root, dep.folder });
                try inputs.append(a, .{ .place = dep.place, .tree = dep_tree });
                if (!dep.needs_lock) continue;

                // Its own lock says what it brings from elsewhere. The same checks as in its own publish.
                var dep_dir = try publish_release.openTypedDir(a, dep_tree, false);
                defer dep_dir.close();
                const dep_text = try fsopen.readAlloc(a, dep_dir.fd, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
                const dep_m = try manifest.Manifest.parseFromYaml(a, dep_text);
                const dep_neighbours: publish_gate.Neighbours = .{ .repo = origin_slug, .pkg_rel = dep.folder, .kind = dep_m.package_kind orelse .lib, .name = dep_m.name, .deps = dep_m.deps.items };
                const dep_lock_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dep_tree, manifest.LOCK_FILE });
                const dep_lf = try resolution.loadReader(a, io, dep_lock_path, lock_reader.policyFor(.publish, process_scope.invocation()));
                const dep_sel = try selectTargetLockSection(a, io, target_env, &dep_m, explicit_ep, explicit_dev, &dep_lf, "qpk publish", false);
                var dep_locked = try manifest.Manifest.parseFromYaml(a, dep_text);
                if (!dep_neighbours.inLock(dep_sel.entries)) dep_neighbours.keepLocked(&dep_locked);
                try fetcher.validatePublishLockSection(a, &dep_locked, &dep_lf, dep_sel.entries);
                if (dep_sel.entries.len == 0) continue;

                const dep_worktree = try std.fmt.allocPrint(a, "{s}/{s}", .{ worktree_top, dep.folder });
                var dep_store = try store.Store.openOptional(a, dep_worktree, .live);
                defer dep_store.deinit(a);
                // The gate says what to do about a store that is not there.
                const dep_st: ?*const store.Store = switch (dep_store) {
                    .ok => |*s| s,
                    else => null,
                };
                const dep_view: store.Dir = .{ .allocator = a, .fd = dep_dir.fd, .path = dep_tree };
                var dep_gate = publish_gate.publishLicenseGate(a, io, .{
                    .project_name = dep.name,
                    .project_version = dep.version,
                    .project_dir = &dep_view,
                    .store_opt = dep_st,
                    .entries = dep_sel.entries,
                    .section_key = dep_sel.section_key,
                    .policy = if (dep_m.license_policy) |*lp| lp else null,
                    .manifest_opt = &dep_m,
                    .mode = .publish,
                }) catch |err| {
                    std.debug.print("qpk publish: {s}: that is about '{s}', in '{s}'\n", .{ m.name, dep.name, dep_worktree });
                    return err;
                };
                defer dep_gate.deinit();
                if (dep_gate.isBlocked()) {
                    dep_gate.print(.publish);
                    std.debug.print("qpk publish: {s}: '{s}' cannot be published as it is, see above\n", .{ m.name, dep.name });
                    return error.DependencyNotReady;
                }
                next: for (dep_sel.entries) |*e| {
                    if (e.kind == .weight) continue;
                    const place = try store.lockInstallPath(a, e.kind, manifest.packageBaseName(e.name));
                    for (outside.items) |known| {
                        if (!std.mem.eql(u8, known.name, place)) continue;
                        if (std.mem.eql(u8, known.sha256, e.sha256)) continue :next;
                        std.debug.print("qpk publish: {s}: '{s}' needs another '{s}' than the other packages do\n", .{ m.name, dep.name, e.name });
                        return error.DependencyNotReady;
                    }
                    try outside.append(a, .{ .name = place, .sha256 = try a.dupe(u8, e.sha256) });
                    try inputs.append(a, .{ .place = place, .tree = try store.packagePath(a, dep_st.?.root_path, e.kind, e.name) });
                }
            };
            try fetcher.layOutBuild(allocator, iso_root, m.name, validate_dir, own_place, inputs.items);
        } else {
            var iso_parent = try publish_release.openTypedDir(allocator, std.fs.path.dirname(iso_pkg).?, true);
            iso_parent.close();

            const iso_copy_src = unpacked_archive_path orelse validate_dir;
            var cp_res = try tools.run(allocator, io, .copy_fs, .{
                .copy_mode = .recursive_no_deref,
                .copy_src = iso_copy_src,
                .copy_dst = iso_pkg,
                .env_lookup = tools.EnvLookup.fromEnvironMap(env_map),
            });
            defer cp_res.deinit(allocator);
            if (cp_res.status != .exited or cp_res.status.exited != 0) {
                std.debug.print("qpk publish: {s}: failed to stage isolated standalone build copy\n", .{m.name});
                return error.NotStandalone;
            }
        }

        const iso_build_dir = if (unpacked_archive_path != null and pkg_rel.len > 0 and !std.mem.eql(u8, pkg_rel, "."))
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ iso_pkg, pkg_rel })
        else
            try allocator.dupe(u8, iso_pkg);
        defer allocator.free(iso_build_dir);

        if (pst) |st| {
            const iso_store = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ iso_build_dir, std.fs.path.basename(st.root_path) });
            defer allocator.free(iso_store);
            var cp_st = try tools.run(allocator, io, .copy_fs, .{
                .copy_mode = .recursive_no_deref,
                .copy_src = st.root_path,
                .copy_dst = iso_store,
                .env_lookup = tools.EnvLookup.fromEnvironMap(env_map),
            });
            defer cp_st.deinit(allocator);
            if (cp_st.status != .exited or cp_st.status.exited != 0) {
                std.debug.print("qpk publish: {s}: failed to copy locked store for isolated standalone build\n", .{m.name});
                return error.NotStandalone;
            }
        }

        var b_res = tools.run(allocator, io, .zig_build_runtime, .{
            .cwd = .{ .path = iso_build_dir },
            .zig_args = &.{"build"},
            .build_home = iso_home,
            .zig_global_cache_dir = env_map.get("ZIG_GLOBAL_CACHE_DIR"),
            .ceiling_dir = iso_root,
            .env_lookup = tools.EnvLookup.fromEnvironMap(env_map),
        }) catch |err| {
            std.debug.print("qpk publish: {s}: isolated standalone 'zig build' failed ({s})\n", .{ m.name, @errorName(err) });
            return error.NotStandalone;
        };
        defer b_res.deinit(allocator);
        if (b_res.status != .exited or b_res.status.exited != 0) {
            std.debug.print("qpk publish: {s}: isolated standalone 'zig build' failed\n", .{m.name});
            return error.NotStandalone;
        }
    }

    const ver_dup = try allocator.dupe(u8, target_ver);
    errdefer allocator.free(ver_dup);
    const tp_dup: ?[]u8 = if (m.tag_prefix) |tp| try allocator.dupe(u8, tp) else null;
    errdefer if (tp_dup) |s| allocator.free(s);

    return .{
        .publishable = true,
        .name = name_dup,
        .tag = git_tag,
        .version = ver_dup,
        .package_kind = m.package_kind,
        .tag_prefix = tp_dup,
        .commit_deps = commit_deps,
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
    version: []u8,
    package_kind: ?manifest.DepKind = null,
    tag_prefix: ?[]u8 = null,
    skip_existing: bool = false,
    commit_deps: ?publish_gate.CommitDeps = null,

    fn deinit(self: *AllPkgEntry, allocator: std.mem.Allocator) void {
        if (self.commit_deps) |*deps| deps.deinit();
        allocator.free(self.rel);
        allocator.free(self.name);
        allocator.free(self.tag);
        allocator.free(self.version);
        if (self.tag_prefix) |tp| allocator.free(tp);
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
    var inside_res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, ".", &.{ "rev-parse", "--is-inside-work-tree" }, 64, null), "qpk publish: git cannot read the current directory", .{}) catch |err| {
        if (err != tools.Error.Exited) std.debug.print("qpk publish: failed to inspect git worktree ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer inside_res.deinit(allocator);
    if (!std.mem.eql(u8, stripSingleTrailingNewline(inside_res.stdout), "true")) {
        std.debug.print("qpk publish: current directory is not inside a git worktree\n", .{});
        return error.CommandFailed;
    }

    var pref_res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, ".", &.{ "rev-parse", "--show-prefix" }, 4096, null), "qpk publish: git cannot read the folder of the current directory in its worktree", .{}) catch |err| {
        if (err != tools.Error.Exited) std.debug.print("qpk publish: failed to inspect worktree prefix ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer pref_res.deinit(allocator);
    if (stripSingleTrailingNewline(pref_res.stdout).len != 0) {
        std.debug.print("qpk publish: must run from the top of the git worktree (subdirectory refused)\n", .{});
        return error.CommandFailed;
    }

    var top_res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, ".", &.{ "rev-parse", "--show-toplevel" }, 4096, null), "qpk publish: cannot resolve git worktree top", .{}) catch |err| {
        if (err != tools.Error.Exited) std.debug.print("qpk publish: failed to resolve worktree top ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer top_res.deinit(allocator);
    const top_val = stripSingleTrailingNewline(top_res.stdout);
    if (top_val.len == 0) {
        std.debug.print("qpk publish: empty git worktree top\n", .{});
        return error.CommandFailed;
    }
    const top = try allocator.dupe(u8, top_val);
    errdefer allocator.free(top);

    var sha_res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, top, &.{ "rev-parse", "--verify", "HEAD^{commit}" }, 256, null), "qpk publish: cannot resolve HEAD commit", .{}) catch |err| {
        if (err != tools.Error.Exited) std.debug.print("qpk publish: failed to resolve HEAD commit ({s})\n", .{@errorName(err)});
        return error.CommandFailed;
    };
    defer sha_res.deinit(allocator);
    const head_val = stripSingleTrailingNewline(sha_res.stdout);
    if (!manifest.isFullCommitSha(head_val)) {
        std.debug.print("qpk publish: invalid HEAD commit SHA '{s}'\n", .{head_val});
        return error.CommandFailed;
    }
    const head = try allocator.dupe(u8, head_val);
    errdefer allocator.free(head);

    return .{ .top = top, .head = head };
}

/// What `qpk publish --register` does on the package registry after the releases.
const RegistryListing = struct {
    base_url: []u8,
    org: []u8,
    repo: []u8,
    key_path: []const u8,
    key: trust.SshPublicKeyInfo,

    fn deinit(self: *RegistryListing, a: std.mem.Allocator) void {
        a.free(self.base_url);
        a.free(self.org);
        a.free(self.repo);
        self.key.deinit(a);
    }
};

/// Only reads. Null when the repository is on the list already; fails when the registry would refuse to list it.
fn planRegistryListing(ctx: *Ctx, top: []const u8, remote: []const u8, sign_key: ?[]const u8) !?RegistryListing {
    const tool_env = ctx.cli_env.toolEnv();
    const key_path = sign_key orelse {
        std.debug.print("qpk publish: --register needs a signed release; pass `--sign-key <path>`, or set publish.sign to true\n", .{});
        return error.InvalidArgs;
    };
    const slug = try publish_release.resolveRemoteRepoSlugAlloc(ctx.gpa, ctx.io, top, remote, tool_env) orelse {
        std.debug.print("qpk publish: --register needs a GitHub repository, and the remote '{s}' is none\n", .{remote});
        return error.InvalidArgs;
    };
    defer ctx.gpa.free(slug);
    const owner, const name = std.mem.cutScalar(u8, slug, '/').?;
    const org = try registry.orgNameAlloc(ctx.gpa, owner);
    errdefer ctx.gpa.free(org);
    const repo = try registry.repoNameAlloc(ctx.gpa, name);
    errdefer ctx.gpa.free(repo);
    const base_url = try registry.baseUrlAlloc(ctx.gpa, ctx.cli_env.cfg.get(.qpk_registry_url));
    errdefer ctx.gpa.free(base_url);

    const orgs = try registry.orgs(ctx.gpa, ctx.io, base_url, tool_env);
    defer orgs.deinit();
    const known = try registry.findOrg(orgs.value, base_url, org);
    for (known.repos) |other| {
        if (!std.mem.eql(u8, other, repo)) continue;
        std.debug.print("qpk publish: {s} lists {s}/{s} already\n", .{ base_url, org, repo });
        ctx.gpa.free(org);
        ctx.gpa.free(repo);
        ctx.gpa.free(base_url);
        return null;
    }
    var key = try readRegistryKey(ctx, key_path);
    errdefer key.deinit(ctx.gpa);
    _ = try registry.findMember(known, key.fingerprint);
    std.debug.print("qpk publish: {s} gets {s}/{s} after the release, signed with the key {s}\n", .{ base_url, org, repo, key.fingerprint });
    return .{ .base_url = base_url, .org = org, .repo = repo, .key_path = key_path, .key = key };
}

fn addRegistryListing(ctx: *Ctx, listing: *const RegistryListing) !void {
    const name = try std.fmt.allocPrint(ctx.gpa, "{s}/{s}", .{ listing.org, listing.repo });
    defer ctx.gpa.free(name);
    errdefer std.debug.print("qpk publish: the release is public, but maybe not listed; to list it, run {f}\n", .{
        command_text.text(.user, &.{.{ .id = .registry_add, .args = &.{ "--key", listing.key_path, name } }}),
    });
    try registry.change(ctx.gpa, ctx.io, listing.base_url, .{
        .action = .add,
        .org = listing.org,
        .repo = listing.repo,
    }, listing.key_path, &listing.key, ctx.cli_env.toolEnv());
    try writeStdoutFmt(ctx.gpa, ctx.io, "added {s}\n", .{name});
}

fn cmdPublish(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const env_map = ctx.env;
    const has_check = parsed.has("--check");
    const has_apply = parsed.has("--apply");
    const tag_only = parsed.has("--tag-only");
    const assume_yes = parsed.has("--yes");
    const filter_pkg = parsed.get("--package");
    const source_archive = parsed.get("--source-archive");
    const remote = parsed.get("--remote") orelse "origin";
    const cli_sign_key = parsed.get("--sign-key");
    const no_sign = parsed.has("--no-sign");
    const extra_assets = try parsed.getAllAlloc(allocator, "--asset");
    defer allocator.free(extra_assets);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    if (!has_check and !has_apply) {
        std.debug.print("qpk publish: expected exactly one mode flag (--check or --apply)\n", .{});
        cli_args.printUsage(allocator, parsed.parent, parsed.spec);
        return error.InvalidArgs;
    }
    if (source_archive != null and filter_pkg == null) {
        std.debug.print("qpk publish: --source-archive requires --package <name>\n", .{});
        return error.InvalidArgs;
    }
    const folder = parsed.get("--folder");
    if (folder) |f| if (!manifest.isSafeRelPath(f)) {
        std.debug.print("qpk publish: --folder '{s}' must be a folder inside the repository, written from its top folder, without './', '..' or a '/' at the end\n", .{f});
        return error.InvalidArgs;
    };
    const check_only = has_check;

    var wt = try resolvePublishWorktree(allocator, io, env_map);
    defer wt.deinit(allocator);

    var eff_pub_cfg = config.resolveEffectivePublishConfig(allocator, io, ctx.cli_env.homeEnv(), wt.top, ctx.cli_env.toolEnv()) catch |err| {
        std.debug.print("qpk publish: failed to read signing config ({s})\n", .{@errorName(err)});
        return err;
    };
    defer eff_pub_cfg.deinit(allocator);

    var effective_sign_key_owned: ?[]u8 = null;
    defer if (effective_sign_key_owned) |sk| allocator.free(sk);
    if (!no_sign) {
        if (cli_sign_key) |raw_k| {
            effective_sign_key_owned = config.expandTildeAlloc(allocator, raw_k, ctx.cli_env.homeEnv()) catch |err| {
                std.debug.print("qpk publish: cannot resolve --sign-key '{s}' ({s})\n", .{ raw_k, @errorName(err) });
                return error.InvalidArgs;
            };
        } else if (eff_pub_cfg.sign) {
            if (eff_pub_cfg.signing_key_expanded) |sk| {
                effective_sign_key_owned = try allocator.dupe(u8, sk);
            } else {
                std.debug.print(
                    "qpk publish: publish.sign is true in config, but publish.signing_key is not set; run {f} or pass `--sign-key <path>` / `--no-sign`\n",
                    .{process_scope.here(&.{.{ .id = .config_set, .args = &.{ "publish.signing_key", "<path>" } }})},
                );
                return error.InvalidArgs;
            }
        }
    }
    const sign_key: ?[]const u8 = effective_sign_key_owned;

    // A public release cannot be signed later. So without a signature only when the user says so.
    if (sign_key == null and !no_sign and !tag_only) {
        const slug = try publish_release.resolveRemoteRepoSlugAlloc(allocator, io, wt.top, remote, ctx.cli_env.toolEnv());
        defer if (slug) |s| allocator.free(s);
        const official = if (slug) |s| trust.isOfficialRepoSlug(s) else false;
        if (official or eff_pub_cfg.signing_key_raw != null) {
            std.debug.print("qpk publish: {s}{s}; pass `--sign-key <path>`, or `--no-sign` to publish without a signature\n", .{
                if (check_only) "warning: --apply will stop: " else "",
                if (eff_pub_cfg.signing_key_raw != null)
                    "publish.signing_key is set, but publish.sign is not true, so the release would have no signature"
                else
                    "the release would have no signature, and qpk refuses unsigned quicksilver-ai releases",
            });
            if (!check_only) return error.InvalidArgs;
        }
    }

    // Before the first change on GitHub: a release cannot be taken back when the listing is refused.
    var listing: ?RegistryListing = if (parsed.has("--register")) try planRegistryListing(ctx, wt.top, remote, sign_key) else null;
    defer if (listing) |*l| l.deinit(allocator);

    // Before the checks of the packages, because those refresh stale attribution files.
    if (!check_only and !tag_only) {
        try publish_release.ensurePublishPreflight(
            allocator,
            io,
            wt.top,
            wt.head,
            remote,
            assume_yes,
            ctx.cli_env.toolEnv(),
        );
    }

    var discovered: std.ArrayList([]u8) = .empty;
    defer {
        for (discovered.items) |p| allocator.free(p);
        discovered.deinit(allocator);
    }

    var stage_folder = try global_store.TempFolder.open(allocator, ctx.cli_env.homeEnv(), env_map.get("TMPDIR") orelse "/tmp");
    defer stage_folder.close();
    const stage_dir = stage_folder.path;
    try activation.checkpoint("crash:publish-staged");
    try activation.checkpoint("pause:publish-staged");

    // Copy any caller-supplied `--source-archive` ONCE into our private 0700 stage dir before
    // any validation, then use ONLY that staged copy for both validation and upload (no TOCTOU).
    var staged_source_archive: ?[]u8 = null;
    defer if (staged_source_archive) |sa| allocator.free(sa);
    if (source_archive) |raw_arch| {
        const base = std.fs.path.basename(raw_arch);
        if (!manifest.isSafeReleaseAssetName(base) or !std.mem.endsWith(u8, base, ".tar.gz")) {
            std.debug.print("qpk publish: --source-archive '{s}' must have a safe .tar.gz filename\n", .{raw_arch});
            return error.InvalidAsset;
        }
        const supplied_dir_path = try std.fmt.allocPrint(allocator, "{s}/supplied-source", .{stage_dir});
        defer allocator.free(supplied_dir_path);
        var supplied_dir = try publish_release.openTypedDir(allocator, supplied_dir_path, true);
        supplied_dir.close();
        const staged_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ supplied_dir_path, base });
        errdefer allocator.free(staged_path);
        var cp_arch = try tools.run(allocator, io, .copy_fs, .{
            .copy_mode = .plain,
            .copy_src = raw_arch,
            .copy_dst = staged_path,
            .env_lookup = tools.EnvLookup.fromEnvironMap(env_map),
        });
        defer cp_arch.deinit(allocator);
        if (cp_arch.status != .exited or cp_arch.status.exited != 0) {
            std.debug.print("qpk publish: failed to stage --source-archive '{s}'\n", .{raw_arch});
            return error.InvalidAsset;
        }
        staged_source_archive = staged_path;
    }

    const inspect_root = try std.fmt.allocPrint(allocator, "{s}/tree", .{stage_dir});
    defer allocator.free(inspect_root);
    var gitlinks: std.ArrayList([]u8) = .empty;
    defer {
        for (gitlinks.items) |g| allocator.free(g);
        gitlinks.deinit(allocator);
    }
    try publish_odb.extractCommitTreeFromOdb(
        allocator,
        io,
        tools.EnvLookup.fromEnvironMap(env_map),
        wt.top,
        wt.head,
        inspect_root,
        folder,
        &discovered,
        &gitlinks,
    );

    if (discovered.items.len == 0) {
        std.debug.print("error: no tracked quickpack.yaml manifests found\n", .{});
        return error.ManifestNotFound;
    }
    std.mem.sort([]u8, discovered.items, {}, lessThanStrings);
    var is_monorepo = false;
    var folder_found = false;
    for (discovered.items) |rel| {
        if (folder != null and std.mem.eql(u8, rel, folder.?)) folder_found = true;
        if (!std.mem.eql(u8, rel, ".")) is_monorepo = true;
    }
    if (folder != null and !folder_found) {
        std.debug.print("qpk publish: no {s} in folder '{s}' of the commit {s}\n", .{ manifest.MANIFEST_FILE, folder.?, wt.head });
        return error.ManifestNotFound;
    }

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
    // Each package gets its own line. The command ends with the first error, whose advice helps.
    var first_err: ?(ErrorsOf(validatePublishPackage) || publish_release.Error || error{InvalidManifest}) = null;

    // When `--package <name>` or `--folder <path>` is supplied, first scan all manifests lightly to detect
    // duplicate publishable names/tags across the repo without failing on unrelated
    // packages' standalone/license validation.
    var filter_identities: std.ArrayList(publish_release.ManifestIdentity) = .empty;
    defer {
        for (filter_identities.items) |*id| id.deinit(allocator);
        filter_identities.deinit(allocator);
    }
    const only_one = filter_pkg != null or folder != null;
    if (only_one) {
        var odb_root = try publish_release.openTypedDir(allocator, inspect_root, false);
        defer odb_root.close();
        for (discovered.items) |rel| {
            const is_sub = !std.mem.eql(u8, rel, ".");
            const is_scoped = is_sub or is_monorepo;
            const ident_opt = publish_release.parseManifestIdentity(allocator, odb_root.fd, rel, is_scoped) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                if (first_err == null) first_err = err;
                continue;
            };
            if (ident_opt) |ident_val| {
                var ident = ident_val;
                errdefer ident.deinit(allocator);
                try filter_identities.append(allocator, ident);
            }
        }
        for (filter_identities.items, 0..) |cur, i| {
            if (!cur.publishable) continue;
            for (filter_identities.items[0..i]) |prev| {
                if (!prev.publishable) continue;
                if (std.mem.eql(u8, prev.name, cur.name)) {
                    std.debug.print("error: {s}: duplicate package name '{s}' (also in {s})\n", .{ cur.rel, cur.name, prev.rel });
                    if (first_err == null) first_err = error.InvalidManifest;
                }
                if (prev.tag != null and cur.tag != null and std.mem.eql(u8, prev.tag.?, cur.tag.?)) {
                    std.debug.print("error: {s}: duplicate tag '{s}' (also in {s})\n", .{ cur.rel, cur.tag.?, prev.rel });
                    if (first_err == null) first_err = error.InvalidManifest;
                }
            }
        }
    }

    const here_path = try home_env_mod.currentFolder(allocator);
    defer allocator.free(here_path);
    var filter_matched = false;
    for (discovered.items) |rel| {
        if (only_one) {
            const matches_filter = if (folder) |f| std.mem.eql(u8, rel, f) else for (filter_identities.items) |ident| {
                if (std.mem.eql(u8, ident.rel, rel) and std.mem.eql(u8, ident.name, filter_pkg.?)) break true;
            } else false;
            if (!matches_filter) {
                try skipped.append(allocator, try std.fmt.allocPrint(allocator, "{s} (not selected by {s})", .{
                    rel,
                    if (folder != null) "--folder" else "--package",
                }));
                continue;
            }
            filter_matched = true;
        }

        const pkg_path = if (std.mem.eql(u8, rel, "."))
            try allocator.dupe(u8, inspect_root)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ inspect_root, rel });
        defer allocator.free(pkg_path);

        const wt_pkg_path = if (std.mem.eql(u8, rel, "."))
            try allocator.dupe(u8, wt.top)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ wt.top, rel });
        defer allocator.free(wt_pkg_path);
        // A command that its messages name runs in the folder of the package (#2090).
        const other_folder = !std.mem.eql(u8, std.mem.trimEnd(u8, wt_pkg_path, "/"), std.mem.trimEnd(u8, here_path, "/"));
        process_scope.checksFolder(if (other_folder) wt_pkg_path else null);
        defer process_scope.checksFolder(null);

        const is_sub = !std.mem.eql(u8, rel, ".");
        const is_mroot = !is_sub and is_monorepo;

        var vres = validatePublishPackage(
            allocator,
            io,
            env_map,
            stage_dir,
            wt.top,
            wt.head,
            gitlinks.items,
            remote,
            inspect_root,
            rel,
            staged_source_archive,
            ctx.cli_env.targetEnv(),
            explicit_ep,
            explicit_dev,
            pkg_path,
            wt_pkg_path,
            is_sub,
            is_mroot,
            check_only,
            publish_release.namesArchive(extra_assets),
        ) catch |err| {
            std.debug.print("error: {s}: qpk publish validation failed ({s})\n", .{ rel, @errorName(err) });
            if (first_err == null) first_err = err;
            continue;
        };
        defer vres.deinit(allocator);

        if (!vres.publishable) {
            try skipped.append(allocator, try std.fmt.allocPrint(allocator, "{s} (publish: false)", .{rel}));
            continue;
        }

        if (!only_one) {
            for (packages.items) |prev| {
                if (std.mem.eql(u8, prev.name, vres.name)) {
                    std.debug.print("error: {s}: duplicate package name '{s}' (also in {s})\n", .{ rel, vres.name, prev.rel });
                    if (first_err == null) first_err = error.InvalidManifest;
                }
                if (std.mem.eql(u8, prev.tag, vres.tag.?)) {
                    std.debug.print("error: {s}: duplicate tag '{s}' (also in {s})\n", .{ rel, vres.tag.?, prev.rel });
                    if (first_err == null) first_err = error.InvalidManifest;
                }
            }
        }

        try packages.append(allocator, .{
            .rel = try allocator.dupe(u8, rel),
            .name = try allocator.dupe(u8, vres.name),
            .tag = try allocator.dupe(u8, vres.tag.?),
            .version = try allocator.dupe(u8, vres.version.?),
            .package_kind = vres.package_kind,
            .tag_prefix = if (vres.tag_prefix) |tp| try allocator.dupe(u8, tp) else null,
        });
        packages.items[packages.items.len - 1].commit_deps = vres.commit_deps;
        vres.commit_deps = null;
    }

    if (first_err) |err| return err;
    if (packages.items.len == 0) {
        if (filter_pkg) |name| if (!filter_matched) {
            std.debug.print("qpk publish: --package '{s}' names no package of commit {s}; its packages are:", .{ name, wt.head });
            for (filter_identities.items) |ident| std.debug.print(" {s}", .{ident.name});
            std.debug.print("\n", .{});
            return error.NotPublishable;
        };
        std.debug.print("error: no publishable packages found\n", .{});
        return error.NotPublishable;
    }
    if (extra_assets.len > 0 and packages.items.len > 1) {
        std.debug.print("qpk publish: --asset requires --package <name> when publishing multiple packages\n", .{});
        return error.InvalidArgs;
    }
    if (extra_assets.len > 0 and (check_only or tag_only)) {
        const remote_slug = try publish_release.resolveRemoteRepoSlugAlloc(
            allocator,
            io,
            wt.top,
            remote,
            ctx.cli_env.toolEnv(),
        );
        defer if (remote_slug) |s| allocator.free(s);
        const asset_rel = packages.items[0].rel;
        const asset_pkg_dir = if (std.mem.eql(u8, asset_rel, "."))
            try allocator.dupe(u8, inspect_root)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ inspect_root, asset_rel });
        defer allocator.free(asset_pkg_dir);
        try publish_release.validatePublishExtraAssets(
            allocator,
            io,
            packages.items[0].name,
            packages.items[0].version,
            packages.items[0].package_kind,
            packages.items[0].tag_prefix,
            asset_pkg_dir,
            inspect_root,
            gitlinks.items,
            remote_slug,
            stage_dir,
            extra_assets,
            ctx.cli_env.toolEnv(),
        );
    }
    if (check_only) {
        if (sign_key) |sk| {
            const check_slug = try publish_release.resolveRemoteRepoSlugAlloc(allocator, io, wt.top, remote, ctx.cli_env.toolEnv());
            defer if (check_slug) |s| allocator.free(s);
            var signing_key = try publish_release.resolveSigningKey(allocator, io, sk, check_slug, extra_assets, ctx.cli_env.toolEnv());
            signing_key.deinit(allocator);
        }
    }

    if (!check_only and !tag_only) {
        for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s}\n", .{s});
        for (packages.items) |p| {
            const pkg_tree = if (std.mem.eql(u8, p.rel, "."))
                try allocator.dupe(u8, inspect_root)
            else
                try std.fmt.allocPrint(allocator, "{s}/{s}", .{ inspect_root, p.rel });
            defer allocator.free(pkg_tree);

            const outcome = publish_release.publishPackageRelease(allocator, io, .{
                .rel = p.rel,
                .name = p.name,
                .version = p.version,
                .tag = p.tag,
                .commit = wt.head,
                .pkg_dir = pkg_tree,
                .repo_root_tree = inspect_root,
                .gitlinks = gitlinks.items,
                .package_kind = p.package_kind,
                .tag_prefix = p.tag_prefix,
                .commit_deps = if (p.commit_deps) |*deps| deps.released else &.{},
            }, .{
                .worktree_top = wt.top,
                .stage_dir = stage_dir,
                .remote = remote,
                .source_archive_path = staged_source_archive,
                .extra_assets = extra_assets,
                .sign_key = sign_key,
                .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
                .tool_env = ctx.cli_env.toolEnv(),
            }) catch |err| {
                std.debug.print("qpk publish: package '{s}' ({s}) failed ({s})\n", .{ p.name, p.tag, @errorName(err) });
                if (first_err == null) first_err = err;
                continue;
            };
            try writeStdoutFmt(allocator, io, "published {s} -> {s} ({d} assets{s})\n", .{
                p.tag,
                wt.head,
                outcome.asset_count,
                if (outcome.resumed_draft) ", resumed draft" else "",
            });
        }
        if (first_err) |err| return err;
        if (listing) |*l| {
            errdefer for (packages.items) |p| {
                std.debug.print("qpk publish: public release: https://github.com/{s}/{s}/releases/tag/{s}\n", .{ l.org, l.repo, p.tag });
            };
            try addRegistryListing(ctx, l);
        }
        return;
    }

    for (packages.items) |*p| {
        const peeled_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}^{{commit}}", .{p.tag});
        defer allocator.free(peeled_ref);
        var peeled = try tools.runProbe(allocator, io, .git_publish, publishGitArgs(env_map, wt.top, &.{ "rev-parse", "--verify", "--quiet", peeled_ref }, 256, null), "qpk publish: cannot read tag '{s}'", .{p.tag});
        defer if (peeled) |*r| r.deinit(allocator);
        if (peeled) |found| {
            const sha = std.mem.trim(u8, found.stdout, " \t\r\n");
            if (std.mem.eql(u8, sha, wt.head)) {
                p.skip_existing = true;
            } else {
                std.debug.print("error: tag {s} already exists at {s}, not HEAD {s}\n", .{ p.tag, sha, wt.head });
            }
        } else {
            const raw_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{p.tag});
            defer allocator.free(raw_ref);
            var exists = try tools.runProbe(allocator, io, .git_publish, publishGitArgs(env_map, wt.top, &.{ "show-ref", "--verify", "--quiet", raw_ref }, 256, null), "qpk publish: cannot read tag '{s}'", .{p.tag});
            if (exists) |*r| {
                r.deinit(allocator);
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
        for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s}\n", .{s});
        for (packages.items) |p| try writeStdoutFmt(allocator, io, "ok {s} ({s})\n", .{ p.tag, p.rel });
        try writeStdoutFmt(allocator, io, "tag-qpk-packages: {d} package manifest(s) valid\n", .{packages.items.len});
        return;
    }

    for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s}\n", .{s});
    for (packages.items) |p| try writeStdoutFmt(allocator, io, "publish-check {s}: ok\n", .{p.tag});

    for (tx_entries.items) |entry| {
        const tag_ref = try std.fmt.allocPrint(allocator, "refs/tags/{s}^{{commit}}", .{entry.tag});
        defer allocator.free(tag_ref);
        var verify_res = tools.runRequired(allocator, io, .git_publish, publishGitArgs(env_map, wt.top, &.{ "rev-parse", "--verify", "--quiet", tag_ref }, 256, null), "qpk publish: cannot read the created tag '{s}'", .{entry.tag}) catch |err| {
            rollbackCreatedTags(allocator, io, env_map, wt.top, tx_entries.items);
            if (err != tools.Error.Exited) std.debug.print("qpk publish: cannot read the created tag '{s}' ({s})\n", .{ entry.tag, @errorName(err) });
            return error.CommandFailed;
        };
        defer verify_res.deinit(allocator);
        const tagged_sha = std.mem.trim(u8, verify_res.stdout, " \t\r\n");
        if (!std.mem.eql(u8, tagged_sha, wt.head)) {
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
        try push_buf.appendSlice(allocator, "git push ");
        try push_buf.appendSlice(allocator, remote);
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

fn cmdList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var m = if (ctx.global_dir != null)
        (try parseOptionalManifest(allocator, &gen)) orelse {
            std.debug.print("Global packages: none (run {f} to install)\n", .{process_scope.here(&.{.{ .id = .add, .args = &.{"<spec>"} }})});
            return;
        }
    else
        try parseManifestFromGen(allocator, &gen);
    defer m.deinit();

    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), &m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.list, process_scope.invocation()));
    defer lf.deinit();

    if (m.version) |ver| {
        std.debug.print("Package: {s}@{s}\n", .{ m.name, ver });
    } else {
        std.debug.print("Package: {s}\n", .{m.name});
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
        if (!lf.isLegacy() and lf.sections.items.len > 0) {
            if (lf.sectionFor(triple)) |sec| break :blk_le sec.entries.items;
            std.debug.print("qpk list: no lock section for {s}/{s}/{s}; run {f}\n", .{
                triple.backend,
                triple.os,
                triple.arch,
                process_scope.here(&.{.{ .id = .lock }}),
            });
            return error.NoSectionForBackend;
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
        if (d.patches.items.len > 0) {
            std.debug.print(", patches={d}", .{d.patches.items.len});
        }
        if (lock_ent) |le| {
            if (le.adapter) |ad| {
                std.debug.print(", adapter={s}", .{ad});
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
    const script_count = m.scripts.items.len + @as(usize, if (m.build_script != null) 1 else 0);
    if (script_count > 0) {
        std.debug.print("Scripts ({d}):\n", .{script_count});
        if (m.build_script) |*bs| std.debug.print("  build:{f}\n", .{bs});
        for (m.scripts.items) |*s| {
            std.debug.print("  {f}: {f}\n", .{ manifest.ScreenText{ .text = s.name }, s.command() });
        }
    }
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
            var anc = fsopen.openDir(allocator, fsopen.CWD, cur, .{
                .source = .typed,
                .max_bytes = 0,
            }) catch |err| {
                std.debug.print("qpk scan: cannot inspect directory '{s}': {s}\n", .{ cur, @errorName(err) });
                return err;
            };
            defer anc.close();
            const st_opt = fsopen.statOptional(allocator, anc.fd, manifest.MANIFEST_FILE, .{
                .source = .project,
                .max_bytes = 0,
            }, .file) catch |err| {
                std.debug.print("qpk scan: '{s}' at '{s}': {s}\n", .{ manifest.MANIFEST_FILE, cur, @errorName(err) });
                return err;
            };
            if (st_opt != null) {
                return .{ .root = try allocator.dupe(u8, cur), .found = true };
            }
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
            if (try fsopen.canonicalPathBestEffort(allocator, parent_in)) |parent_real| {
                defer allocator.free(parent_real);
                return .{ .path = try joinAbsPath(allocator, parent_real, leaf), .is_symlink = true };
            }
            const fallback = if (clean[0] == '/')
                try allocator.dupe(u8, clean)
            else
                try joinAbsPath(allocator, cwd_real, clean);
            return .{ .path = fallback, .is_symlink = true };
        }
        if (try fsopen.canonicalPathBestEffort(allocator, clean)) |real| {
            return .{ .path = real, .is_symlink = false };
        }
    } else |_| {
        // Target missing or unreadable: still resolve parent so store-root identity stays consistent
        // after `chdir(project_root)` (e.g. `./.quickpack` before any install).
        const parent_in = std.fs.path.dirname(clean) orelse ".";
        const leaf = std.fs.path.basename(clean);
        if (leaf.len > 0 and !std.mem.eql(u8, leaf, ".") and !std.mem.eql(u8, leaf, "..")) {
            if (try fsopen.canonicalPathBestEffort(allocator, parent_in)) |parent_real| {
                defer allocator.free(parent_real);
                return .{ .path = try joinAbsPath(allocator, parent_real, leaf), .is_symlink = false };
            }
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
    view: ?activation.ScanView = null,
    lockfile: ?manifest.Lockfile = null,
    opened_store: ?store.Opened(store.Store) = null,
    trusted_files: std.StringHashMapUnmanaged(void) = .empty,
    selected_entries: []const manifest.LockEntry = &.{},
    selected_section_key: ?[]const u8 = null,

    fn deinit(self: *ScanStoreTrust, gpa: std.mem.Allocator) void {
        clearTrustedSet(gpa, &self.trusted_files);
        if (self.opened_store) |*os| os.deinit(gpa);
        if (self.lockfile) |*lf| lf.deinit();
        if (self.view) |*v| v.deinit();
    }
};

const ScanEntriesMode = enum {
    store_root,
    project_root,
};

/// Single owner for scanning locked entries in `qpk scan` (both store-root and project-root).
/// Checks the store's `store.Opened` outcome and every entry's open outcome and tree digest
/// without letting one unreadable package suppress digest checks of the remaining entries
/// (security scan only; no license gate per D1).
fn scanLockedEntries(
    gpa: std.mem.Allocator,
    opened_st: *const store.Opened(store.Store),
    entries: []const manifest.LockEntry,
    section_key: ?[]const u8,
    mode: ScanEntriesMode,
) !usize {
    var high: usize = 0;
    const st = switch (opened_st.*) {
        .ok => |*s| s,
        .missing => |issue| {
            if (mode == .store_root and entries.len > 0) {
                std.debug.print("[HIGH] {s} (package-missing): lock lists packages but the store is not installed\n", .{issue.path});
                high += 1;
            }
            return high;
        },
        .wrong_type => |issue| {
            std.debug.print("[HIGH] {s} (path-escape): store path {s}\n", .{ issue.path, issue.reason });
            high += 1;
            return high;
        },
        .unreadable => |issue| {
            std.debug.print("[HIGH] {s} (store-unreadable): store path {s}\n", .{ issue.path, issue.reason });
            high += 1;
            return high;
        },
    };
    var rec = receipt_mod.Receipt.readOptionalFromStoreFd(gpa, st.fd) catch |err| {
        std.debug.print("[HIGH] .quickpack/{s} (invalid-receipt): generation receipt is malformed or unreadable ({s})\n", .{ receipt_mod.RECEIPT_FILE, @errorName(err) });
        return err;
    };
    defer rec.deinit();
    for (entries) |*le| {
        var opened_pkg = try st.openPackage(le.kind, le.name);
        defer opened_pkg.deinit(gpa);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => |issue| {
                if (mode == .store_root) {
                    std.debug.print("[HIGH] {s} (package-missing): locked package folder is not installed\n", .{issue.path});
                    high += 1;
                }
                continue;
            },
            .wrong_type => |issue| {
                std.debug.print("[HIGH] {s} (path-escape): package folder {s}\n", .{ issue.path, issue.reason });
                high += 1;
                continue;
            },
            .unreadable => |issue| {
                std.debug.print("[HIGH] {s} (store-unreadable): package folder {s}\n", .{ issue.path, issue.reason });
                high += 1;
                continue;
            },
        };
        _ = try lock_reader.requirePin(le, process_scope.invocation());
        var digest_out = try fetcher.verifyLockedDigest(gpa, pkg, le, section_key, &rec);
        defer digest_out.deinit(gpa);
        switch (digest_out) {
            .match, .not_built => {},
            .mismatch => |mm| {
                printDigestMismatch("qpk scan", le, mm);
                std.debug.print("[HIGH] {s} (digest-mismatch): HashMismatch against locked target section\n", .{pkg.path});
                high += 1;
            },
            .wrong_type => |issue| {
                std.debug.print("[HIGH] {s} (path-escape): package {s}\n", .{ issue.path, issue.reason });
                high += 1;
            },
            .unreadable => |issue| {
                std.debug.print("[HIGH] {s} (store-unreadable): package {s}\n", .{ issue.path, issue.reason });
                high += 1;
            },
        }
    }
    return high;
}

fn verifyStoreTrusted(
    gpa: std.mem.Allocator,
    io: std.Io,
    store_root_path: []const u8,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
    section: ?*const manifest.LockSection,
    project: ?*const manifest.Manifest,
    trusted_files: *std.StringHashMapUnmanaged(void),
) !void {
    const wired_kinds = [_]manifest.DepKind{ .backend, .kernel };
    try fetcher.verifySection(gpa, manifest.STORE_DIR, entries, target_os, .{ .kinds = &wired_kinds }, {});
    try fetcher.runtimeLibrariesEntries(gpa, store_root_path, entries, target_os, null, trusted_files);
    if (section) |sec| try fetcher.trustAcceptedNativeFiles(gpa, io, store_root_path, sec, project, trusted_files);
}

/// Single owner for `qpk scan` lockfile validation and verified-store native trust.
/// Used identically for store-root (`qpk scan .quickpack`) and project-root (`qpk scan .`) targets:
/// - A present but malformed, unreadable, symlinked, or directory `quickpack.lock` always fails closed.
/// - The live store is classified exclusively by `store.Store.open`; any refused store outcome
///   revokes store binary trust and defers to `scanLockedEntries` for HIGH findings before target
///   section selection so a refused store always reports HIGH and exits 2 (#692, #976).
/// - A missing `quickpack.lock` grants zero store trust and lets scanning continue.
fn buildScanTrust(
    gpa: std.mem.Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m_opt: ?*const manifest.Manifest,
    explicit_ep: ?[]const u8,
    explicit_dev: ?[]const u8,
    store_root_path: []const u8,
    shared_view: ?*const activation.ScanView,
    emit_uncovered: bool,
) !ScanStoreTrust {
    var out: ScanStoreTrust = .{};
    errdefer out.deinit(gpa);

    const active_view: *const activation.ScanView = if (shared_view) |sv| sv else blk_v: {
        out.view = try fetcher.openScanView(gpa, io);
        break :blk_v &out.view.?;
    };

    var lock_read = try lock_reader.readFromGenerationWithBytes(gpa, active_view, lock_reader.policyFor(.scan, process_scope.invocation()));
    if (lock_read.bytes != null) {
        out.lockfile = lock_read.lock;
    } else {
        lock_read.deinit();
    }

    // #692 / #976: classify the live store solely through `store.Store.open` and report refused
    // stores as HIGH findings via `scanLockedEntries` (winning over missing-section errors).
    out.opened_store = try store.Store.open(gpa, ".", .live);
    switch (out.opened_store.?) {
        .wrong_type => {
            std.debug.print("qpk scan: store verification failed (PathEscape); trusting no store binaries\n", .{});
            return out;
        },
        .unreadable => {
            std.debug.print("qpk scan: store verification failed (IoFailed); trusting no store binaries\n", .{});
            return out;
        },
        .missing, .ok => {},
    }

    if (out.lockfile == null) {
        std.debug.print("qpk scan: store verification skipped (no lockfile); trusting no store binaries\n", .{});
        return out;
    }

    const lf = &out.lockfile.?;
    const sel = try selectTargetLockSection(
        gpa,
        io,
        target_env,
        m_opt,
        explicit_ep,
        explicit_dev,
        lf,
        "qpk scan",
        emit_uncovered,
    );
    out.selected_entries = sel.entries;
    out.selected_section_key = sel.section_key;
    if (sel.entries.len == 0) {
        std.debug.print("qpk scan: store has no wired libraries\n", .{});
        return out;
    }

    const verify_ok = blk_v: {
        const section = if (sel.section_key) |key| lf.findSection(key) else null;
        verifyStoreTrusted(gpa, io, store_root_path, sel.entries, sel.target_os, section, m_opt, &out.trusted_files) catch |err| {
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

fn cmdScan(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const targets = parsed.positionals.items;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    const cwd_real = try home_env_mod.currentFolder(gpa);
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

    fsopen.changeDirPath(gpa, proj.root) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };

    var proj_view_opt: ?activation.ScanView = if (proj.found)
        try fetcher.openScanView(gpa, io)
    else
        null;
    defer if (proj_view_opt) |*pv| pv.deinit();

    var root_m_opt: ?manifest.Manifest = if (proj_view_opt) |*pv| try parseOptionalManifest(gpa, pv) else null;
    defer if (root_m_opt) |*rm| rm.deinit();

    var total_files: usize = 0;
    var total_bytes: u64 = 0;
    var total_high: usize = 0;
    var total_warnings: usize = 0;
    var total_notes: usize = 0;
    var had_error = false;
    var printed_uncovered = false;

    for (resolved_targets.items) |rt| {
        const is_project_root = proj.found and !rt.is_symlink and std.mem.eql(u8, rt.path, proj.root);
        const is_store_root = std.mem.eql(u8, rt.path, store_root_path);
        const mode: scanner.ScanMode = if (is_project_root) .project else .package;
        const needs_trust = is_store_root or is_project_root;

        var scan_trust: ScanStoreTrust = if (needs_trust)
            try buildScanTrust(
                gpa,
                io,
                ctx.cli_env.targetEnv(),
                if (root_m_opt) |*rm| rm else null,
                explicit_ep,
                explicit_dev,
                store_root_path,
                if (proj_view_opt) |*pv| pv else null,
                !printed_uncovered,
            )
        else
            .{};
        defer scan_trust.deinit(gpa);
        if (needs_trust and scan_trust.selected_section_key != null) {
            printed_uncovered = true;
        }

        const native_trust: scanner.NativeTrust = .{
            .trusted_files = if (needs_trust and scan_trust.trusted_files.count() > 0) &scan_trust.trusted_files else null,
            .project_root = if (is_project_root) proj.root else null,
        };

        var rep = scanner.scanPathWithTrust(gpa, rt.path, mode, native_trust) catch |err| {
            std.debug.print("qpk scan: failed to scan '{s}': {s}\n", .{ rt.path, @errorName(err) });
            had_error = true;
            if (is_store_root or is_project_root) {
                if (scan_trust.opened_store) |*opened_st| {
                    total_high += try scanLockedEntries(
                        gpa,
                        opened_st,
                        scan_trust.selected_entries,
                        scan_trust.selected_section_key,
                        if (is_store_root) .store_root else .project_root,
                    );
                }
            }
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
        total_warnings += rep.warning_count;
        total_notes += rep.note_count;

        // Fail-closed store digest check for the target section (security scan only; no license gate per D1):
        // single owner (`scanLockedEntries`) for both store-root and project-root scans.
        if (is_store_root) {
            if (scan_trust.opened_store) |*opened_st| {
                total_high += try scanLockedEntries(
                    gpa,
                    opened_st,
                    scan_trust.selected_entries,
                    scan_trust.selected_section_key,
                    .store_root,
                );
            }
        } else if (!rt.is_symlink) {
            if (is_project_root) {
                if (scan_trust.opened_store) |*opened_st| {
                    total_high += try scanLockedEntries(
                        gpa,
                        opened_st,
                        scan_trust.selected_entries,
                        scan_trust.selected_section_key,
                        .project_root,
                    );
                }
            }
        }
    }

    std.debug.print("qpk scan: {d} files ({d} bytes) -> {d} HIGH (refused), {d} WARN, {d} NOTE (words to look at; finding none does not prove that the code is safe)\n", .{
        total_files,
        total_bytes,
        total_high,
        total_warnings,
        total_notes,
    });
    if (total_high > 0) std.process.exit(2);
    if (had_error) std.process.exit(1);
}

fn cmdHelp(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    cli_args.printGlobalUsage(ctx.gpa);
}

fn cmdVersion(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const key_tag: []const u8 = if (trust.HAS_TEST_RELEASE_KEY) " [test-key]" else "";
    std.debug.print("qpk {s} ({s}){s} (quickpack for Quicksilver)\n", .{
        version.VERSION,
        manifest.defaultHostRev(),
        key_tag,
    });
    try bin_links.warnIfDualInstall(ctx.gpa, ctx.cli_env.homeEnv(), ctx.cli_env.buildPath());
}

fn cmdGc(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const dry = parsed.has("--dry-run");
    const report = try history.collect(ctx.gpa, ctx.io, dry, ctx.cli_env.homeEnv(), ctx.global_dir);
    if (report.leftovers > 0) {
        std.debug.print("qpk gc: {s} {d} leftover(s) of stopped commands\n", .{ if (dry) "would remove" else "removed", report.leftovers });
    }
    std.debug.print("qpk gc: eligible={d} removed={d} kept={d}\n", .{ report.eligible, report.removed, report.kept });
}

fn cmdRollback(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    return fetcher.rollback(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
}

fn cmdRecover(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const recovered = try fetcher.recoverProject(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    if (recovered) {
        std.debug.print("qpk recover: recovered interrupted transaction\n", .{});
    } else {
        std.debug.print("qpk recover: no interrupted transaction found\n", .{});
    }
}

fn cmdTree(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    return graph.run(ctx.gpa, ctx.io, .tree, null, null, ctx.cli_env.targetEnv(), null);
}

fn cmdWhy(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return graph.run(ctx.gpa, ctx.io, .why, try declaredNameInProject(ctx, parsed.positional(0).?), null, ctx.cli_env.targetEnv(), null);
}

fn cmdPath(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return graph.run(ctx.gpa, ctx.io, .path, try declaredNameInProject(ctx, parsed.positional(0).?), parsed.get("--from"), ctx.cli_env.targetEnv(), ctx.global_dir);
}

fn cmdStorePath(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const p = try global_store.storeRootPath(ctx.gpa, ctx.cli_env.homeEnv());
    defer ctx.gpa.free(p);
    try std.Io.File.stdout().writeStreamingAll(ctx.io, p);
    try std.Io.File.stdout().writeStreamingAll(ctx.io, "\n");
}

fn cmdStoreGc(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const dry_run = parsed.has("--dry-run");
    const remove_all = parsed.has("--all");
    const rep = global_store.gcStore(ctx.gpa, ctx.cli_env.homeEnv(), dry_run, remove_all) catch |err| {
        if (err == error.ReadOnlyStore) {
            std.debug.print("qpk store gc: shared store is on a read-only filesystem (use --dry-run to inspect)\n", .{});
        }
        return err;
    };
    const verb = if (dry_run) "would remove" else "removed";
    std.debug.print(
        "qpk store gc: {s} {d} staging, {d} corrupted, {d} src (kept {d}), {d} built (kept {d})\n",
        .{ verb, rep.staging_removed, rep.corrupted_removed, rep.src_removed, rep.src_kept, rep.built_removed, rep.built_kept },
    );
}

fn runPatchOp(ctx: *Ctx, op: patch_command.Op, parsed: *const cli_args.Parsed) !void {
    const dep_arg = parsed.positional(0).?;
    const target_or_path = parsed.positional(1);
    if (!manifest.isSafeName(dep_arg)) return error.InvalidArgs;
    var gen = if (op == .list)
        try fetcher.openGenerationRead(ctx.gpa, ctx.io)
    else
        try fetcher.openGenerationWrite(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();
    var project = try parseManifestFromGen(ctx.gpa, &gen);
    defer project.deinit();
    const dep = package_arg.declaredName(&project, dep_arg);
    var res = try patch_command.run(ctx.gpa, ctx.io, &gen, &project, op, dep, target_or_path, ctx.cli_env.targetEnv());
    defer res.deinit(ctx.gpa);
    if (res.mutated) {
        var manifest_renamed = false;
        errdefer if (!manifest_renamed) {
            if (res.created_path) |cp| fsopen.deleteRelTreeBestEffort(ctx.gpa, cp);
        };
        const proposed = try manifest_edit.proposeAlloc(ctx.gpa, &gen, &project);
        defer ctx.gpa.free(proposed);
        try fetcher.checkpoint("enospc:manifest-write");
        try manifest_edit.write(ctx.gpa, &gen, proposed, &manifest_renamed);
        try fetcher.checkpoint("fail:manifest-post-rename-sync");
        std.debug.print("Updated quickpack.yaml. Run {f} to install the change and write it to quickpack.lock.\n", .{process_scope.here(&.{.{ .id = .install, .args = &.{dep} }})});
    }
}

fn cmdPatchEdit(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return runPatchOp(ctx, .edit, parsed);
}

fn cmdPatchAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return runPatchOp(ctx, .add, parsed);
}

fn cmdPatchList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return runPatchOp(ctx, .list, parsed);
}

fn cmdPatchRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return runPatchOp(ctx, .remove, parsed);
}

fn cmdSkillList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const text = try skills.formatListAlloc(ctx.gpa);
    defer ctx.gpa.free(text);
    try std.Io.File.stdout().writeStreamingAll(ctx.io, text);
}

fn cmdSkillPrint(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const name = parsed.positional(0) orelse skills.DEFAULT_SKILL_NAME;
    const skill = skills.lookup(name) orelse {
        std.debug.print("qpk skill: unknown skill '{s}' (run {f} to see available skills)\n", .{ name, process_scope.here(&.{.{ .id = .skill_list }}) });
        return error.UnknownSkill;
    };
    try std.Io.File.stdout().writeStreamingAll(ctx.io, skill.content);
}

fn cmdSkillInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const gpa = ctx.gpa;
    const local = parsed.has("--local");
    const install_all = parsed.has("--all");
    const install_dev = parsed.has("--dev");

    var sel = skills.selectForInstall(gpa, install_all, install_dev, parsed.positionals.items) catch |err| switch (err) {
        error.ConflictingSelection => {
            std.debug.print("qpk skill install: cannot combine `--all`/`--dev` with each other or with explicit skill names\n", .{});
            return error.InvalidArgs;
        },
        error.UnknownSkill => {
            for (parsed.positionals.items) |name| {
                if (skills.lookup(name) == null) {
                    std.debug.print("qpk skill: unknown skill '{s}' (run {f} to see available skills)\n", .{ name, process_scope.here(&.{.{ .id = .skill_list }}) });
                    break;
                }
            }
            return error.UnknownSkill;
        },
        else => return err,
    };
    defer sel.deinit(gpa);

    const base_dir = if (local)
        try gpa.dupe(u8, ".agents/skills")
    else blk_h: {
        const home = ctx.cli_env.homeEnv().home orelse return error.MissingHome;
        if (home.len == 0) return error.MissingHome;
        break :blk_h try std.fmt.allocPrint(gpa, "{s}/.agents/skills", .{home});
    };
    defer gpa.free(base_dir);

    for (sel.items.items) |skill| {
        const dst_file = try std.fmt.allocPrint(gpa, "{s}/{s}/SKILL.md", .{ base_dir, skill.name });
        defer gpa.free(dst_file);
        if (local) {
            try fsopen.replaceFile(gpa, fsopen.CWD, dst_file, skill.content, .{
                .source = .project,
                .max_bytes = 0,
            });
        } else {
            try fsopen.replaceFile(gpa, fsopen.CWD, dst_file, skill.content, .{
                .source = .typed,
                .max_bytes = 0,
            });
        }
        std.debug.print("qpk: installed agent skill to {s}\n", .{dst_file});
    }
}

fn cmdClean(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(ctx.gpa, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer if (user_scope_gdir) |g| ctx.gpa.free(g);
    try home_env_mod.refuseQpkHomeAsProject(ctx.gpa, ctx.cli_env.homeEnv());
    if (user_scope_gdir == null and !try fsopen.existsNoFollowAt(ctx.gpa, fsopen.CWD, manifest.MANIFEST_FILE)) {
        std.debug.print("qpk clean: this folder has no {s}, so it is not a project; nothing was removed\n", .{manifest.MANIFEST_FILE});
        return error.NotAProject;
    }
    // The lock covers the command links too, so that they never belong to a later install (#1976).
    var proj_lock = try project_lock.acquireWrite(ctx.gpa, fsopen.CWD, fetcher.HISTORY_DIR, fetcher.HISTORY_DIR);
    defer proj_lock.release();
    var marked = true;
    if (user_scope_gdir) |gdir| {
        bin_links.markBinsDirty(ctx.gpa, gdir) catch |err| switch (err) {
            // `clean` makes space, so the marker comes after the removal then.
            error.NoSpace => marked = false,
            else => return err,
        };
    }
    var arena = std.heap.ArenaAllocator.init(ctx.gpa);
    defer arena.deinit();
    const users = try @import("replaced.zig").findUsers(arena.allocator(), ctx.io, null);
    try activation.Generation.clearProject(ctx.gpa, ctx.io, fetcher.writeJournalCfg(ctx.cli_env.homeEnv()));
    users.print();
    if (user_scope_gdir) |gdir| {
        if (!marked) try fetcher.afterCommit(bin_links.markBinsDirty(ctx.gpa, gdir), "could not mark the command links for repair", command_text.text(.user, &.{.{ .id = .clean }}));
        try activation.checkpoint("pause:clean-before-links");
        const sres = try bin_links.linkAfterCommit(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), gdir, &.{}, true);
        if (sres.unlinked > 0) {
            std.debug.print("qpk: unlinked {d} command(s)\n", .{sres.unlinked});
        }
    }
    std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
}

fn cmdBuild(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(gpa, io);
    defer gen.deinit();
    var m_opt = try parseOptionalManifest(gpa, &gen);
    defer if (m_opt) |*m| m.deinit();
    // Release LOCK_SH BEFORE spawning the build child so a script calling `qpk install` cannot deadlock.
    gen.releaseLock();
    var rc = try target_context.resolveTargetContext(
        gpa,
        io,
        ctx.cli_env.targetEnv(),
        if (m_opt) |*m| m else null,
        explicit_ep,
        explicit_dev,
    );
    defer rc.deinit(gpa);
    recipe.printDeviceSummaryLine(rc.triple(), &rc.probe);
    const exit_code = runner.runBuildWithDeclaration(
        gpa,
        io,
        ctx.env,
        ctx.cli_env.runEnv(),
        if (m_opt) |*m| m else null,
        parsed.passthrough.items,
        &rc,
    ) catch |err| {
        if (err == error.NoBuildDefined) {
            std.debug.print("qpk build: no build command configured (set entrypoints.<ep>.build, scripts.build, or add build.zig)\n", .{});
        }
        return err;
    };
    if (exit_code != 0) std.process.exit(exit_code);
}

fn cmdRun(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const script_name = parsed.positional(0).?;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(gpa, io);
    defer gen.deinit();
    var m = try parseManifestFromGen(gpa, &gen);
    defer m.deinit();
    // Release LOCK_SH BEFORE spawning the script child so a script calling `qpk install` cannot deadlock.
    gen.releaseLock();
    var rc = try target_context.resolveTargetContext(gpa, io, ctx.cli_env.targetEnv(), &m, explicit_ep, explicit_dev);
    defer rc.deinit(gpa);
    recipe.printDeviceSummaryLine(rc.triple(), &rc.probe);
    const exit_code = try runner.runScriptWithDeclaration(
        gpa,
        io,
        ctx.env,
        ctx.cli_env.runEnv(),
        &m,
        script_name,
        parsed.passthrough.items,
        &rc,
    );
    if (exit_code != 0) std.process.exit(exit_code);
}

fn cmdConfigGet(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const key_name = parsed.positional(0).?;
    const key = config.ConfigKey.parse(key_name) orelse {
        std.debug.print("qpk config: unknown key '{s}' (supported: publish.signing_key, publish.sign)\n", .{key_name});
        return error.InvalidArgs;
    };
    var eff = try config.resolveEffectivePublishConfig(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", ctx.cli_env.toolEnv());
    defer eff.deinit(ctx.gpa);
    switch (key) {
        .publish_signing_key => {
            if (eff.signing_key_raw) |sk| {
                try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\n", .{sk});
            } else {
                std.process.exit(1);
            }
        },
        .publish_sign => {
            if (eff.sign_explicit) {
                try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\n", .{if (eff.sign) "true" else "false"});
            } else {
                std.process.exit(1);
            }
        },
    }
}

fn cmdConfigSet(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;
    const key_name = parsed.positional(0).?;
    const val = parsed.positional(1).?;
    config.setKey(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", scope, key_name, val, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            config.Error.UnknownConfigKey => std.debug.print("qpk config: unknown key '{s}' (supported: publish.signing_key, publish.sign)\n", .{key_name}),
            config.Error.InvalidConfigValue => std.debug.print("qpk config: invalid value '{s}' for '{s}' (publish.sign is true or false; publish.signing_key is a path in UTF-8 without line breaks or control characters)\n", .{ val, key_name }),
            config.Error.NotInGitRepo => std.debug.print("qpk config: --local requires running inside a git repository\n", .{}),
            config.Error.HomeNotSet => std.debug.print("qpk config: HOME is not set\n", .{}),
            else => std.debug.print("qpk config: failed to write config ({s})\n", .{@errorName(err)}),
        }
        return err;
    };
}

fn cmdConfigUnset(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;
    const key_name = parsed.positional(0).?;
    _ = config.unsetKey(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", scope, key_name, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            config.Error.UnknownConfigKey => std.debug.print("qpk config: unknown key '{s}' (supported: publish.signing_key, publish.sign)\n", .{key_name}),
            config.Error.NotInGitRepo => std.debug.print("qpk config: --local requires running inside a git repository\n", .{}),
            config.Error.HomeNotSet => std.debug.print("qpk config: HOME is not set\n", .{}),
            else => std.debug.print("qpk config: failed to update config ({s})\n", .{@errorName(err)}),
        }
        return err;
    };
}

fn cmdConfigList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    var eff = try config.resolveEffectivePublishConfig(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", ctx.cli_env.toolEnv());
    defer eff.deinit(ctx.gpa);
    if (eff.signing_key_raw) |sk| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "publish.signing_key={s} ({s})\n", .{ sk, eff.signing_key_scope.?.label() });
    }
    if (eff.sign_explicit) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "publish.sign={s} ({s})\n", .{ if (eff.sign) "true" else "false", eff.sign_scope.?.label() });
    }
}

fn cmdTrustAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const publisher = parsed.positional(0).?;
    const key_arg = parsed.positional(1).?;
    var res = trust.addTrustedPublisher(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), publisher, key_arg, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            trust.Error.OfficialPublisherReserved => std.debug.print(
                "qpk trust: 'quicksilver-ai' is reserved: qpk checks its releases only against the built-in keys\n",
                .{},
            ),
            trust.Error.InvalidPublisherName => std.debug.print("qpk trust: invalid publisher name '{s}' (wildcards, patterns, and whitespace are forbidden)\n", .{publisher}),
            trust.Error.SshKeygenNotFound => std.debug.print("qpk trust: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{}),
            trust.Error.InvalidSshKey => std.debug.print("qpk trust: invalid SSH public key '{s}'\n", .{key_arg}),
            trust.Error.AllowedSignersFull => std.debug.print("qpk trust: allowed_signers would be larger than {d} KiB, and qpk could not read it again; remove a publisher first\n", .{trust.MAX_ALLOWED_SIGNERS_BYTES / 1024}),
            else => std.debug.print("qpk trust: failed to add publisher '{s}' ({s})\n", .{ publisher, @errorName(err) }),
        }
        return err;
    };
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s} {s} {s} {s}\n", .{
        if (res.added) "trusted" else "already trusted",
        res.owner,
        res.key_type,
        res.fingerprint,
    });
}

fn cmdTrustList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const entries = trust.listTrustedPublishers(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.cli_env.toolEnv()) catch |err| {
        if (err == trust.Error.SshKeygenNotFound) {
            std.debug.print("qpk trust: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{});
        } else {
            std.debug.print("qpk trust: failed to read allowed_signers ({s})\n", .{@errorName(err)});
        }
        return err;
    };
    defer trust.freeListedEntries(ctx.gpa, entries);
    for (entries) |e| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\t{s}\t{s}\n", .{ e.owner, e.key_type, e.fingerprint });
    }
    const revoked = trust.loadRevokedKeys(ctx.gpa, ctx.cli_env.homeEnv()) catch |err| {
        std.debug.print("qpk trust: failed to read {s} ({s})\n", .{ trust.REVOKED_KEYS_FILE_NAME, @errorName(err) });
        return err;
    };
    defer ctx.gpa.free(revoked);
    for (revoked) |*fp| try writeStdoutFmt(ctx.gpa, ctx.io, "(revoked)\t-\t{s}\n", .{fp});
}

fn cmdTrustRevoke(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const fp = parsed.positional(0).?;
    const added = trust.revokeKey(ctx.gpa, ctx.cli_env.homeEnv(), fp) catch |err| {
        switch (err) {
            trust.Error.InvalidTrustOverride => std.debug.print("qpk trust: '{s}' is not the fingerprint of a key (expected SHA256:<base64>, as {f} shows it)\n", .{ fp, command_text.text(.user, &.{.{ .id = .trust_list }}) }),
            else => std.debug.print("qpk trust: failed to revoke the key ({s})\n", .{@errorName(err)}),
        }
        return err;
    };
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s} {s}\n", .{ if (added) "revoked" else "already revoked", fp });
}

fn cmdTrustRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const publisher = parsed.positional(0).?;
    const fp_opt = parsed.get("--fingerprint");
    const removed = trust.removeTrustedPublisher(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), publisher, fp_opt, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            trust.Error.OfficialPublisherReserved => std.debug.print(
                "qpk trust: 'quicksilver-ai' is reserved for official Quicksilver releases\n",
                .{},
            ),
            trust.Error.InvalidPublisherName => std.debug.print("qpk trust: invalid publisher name '{s}'\n", .{publisher}),
            trust.Error.InvalidTrustOverride => std.debug.print("qpk trust: invalid --fingerprint (expected SHA256:<base64>)\n", .{}),
            trust.Error.TrustedKeyNotFound => std.debug.print(
                "qpk trust: no trusted key with fingerprint '{s}' found for publisher '{s}'\n",
                .{ fp_opt orelse "", publisher },
            ),
            trust.Error.SshKeygenNotFound => std.debug.print("qpk trust: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{}),
            else => std.debug.print("qpk trust: failed to remove publisher '{s}' ({s})\n", .{ publisher, @errorName(err) }),
        }
        return err;
    };
    try writeStdoutFmt(ctx.gpa, ctx.io, "removed {d} key(s) for {s}\n", .{ removed, publisher });
}

/// The reason why `qpk key` cannot use the key `spec`, for the user.
fn printKeyError(spec: []const u8, err: publisher_keys.Error) void {
    switch (err) {
        error.InvalidKeyName => std.debug.print("qpk key: '{s}' is not a key name: use letters, digits, '.', '_' and '-', not '.' or '-' first and not '.pub' last; write a path with a '/'\n", .{spec}),
        error.KeyExists => std.debug.print("qpk key: a key '{s}' exists already, and qpk never replaces a key; use another name\n", .{spec}),
        error.KeyNotFound => std.debug.print("qpk key: there is no key '{s}'; {f} shows your keys\n", .{ spec, command_text.text(.user, &.{.{ .id = .key_list }}) }),
        error.InvalidSshKey => std.debug.print("qpk key: '{s}' is not an OpenSSH key\n", .{spec}),
        error.KeyFileReadableByOthers => std.debug.print("qpk key: other users can read the signing key '{s}'; run `chmod 600` on it first\n", .{spec}),
        error.SshKeygenNotFound => std.debug.print("qpk key: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{}),
        error.InvalidConfigValue => std.debug.print("qpk key: the path '{s}' cannot be saved: it must be UTF-8 without line breaks or control characters\n", .{spec}),
        error.NotInGitRepo => std.debug.print("qpk key: --local requires running inside a git repository\n", .{}),
        error.HomeNotSet => std.debug.print("qpk key: HOME is not set\n", .{}),
        else => std.debug.print("qpk key: cannot use the key '{s}' ({s})\n", .{ spec, @errorName(err) }),
    }
}

fn cmdKeyGenerate(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const name = parsed.positional(0).?;
    const tool_env = ctx.cli_env.toolEnv();
    const path = publisher_keys.generate(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), name, tool_env) catch |err| {
        printKeyError(name, err);
        return err;
    };
    defer ctx.gpa.free(path);
    try printKey(ctx, path);
    std.debug.print("qpk key: the key has no passphrase. Keep a backup of the file, and do not share it.\nqpk key: to sign your releases with it, run {f}\n", .{
        command_text.text(.user, &.{.{ .id = .key_select, .args = &.{name} }}),
    });
}

fn printKey(ctx: *Ctx, path: []const u8) !void {
    var key = publisher_keys.readPublicKey(ctx.gpa, ctx.io, path, ctx.cli_env.toolEnv()) catch |err| {
        printKeyError(path, err);
        return err;
    };
    defer key.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "file: {s}\ntype: {s}\nfingerprint: {s}\n", .{ path, key.key_type, key.fingerprint });
}

fn cmdKeySelect(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const spec = parsed.positional(0).?;
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;
    const home_env = ctx.cli_env.homeEnv();
    const tool_env = ctx.cli_env.toolEnv();
    const path = publisher_keys.findPath(ctx.gpa, home_env, spec) catch |err| {
        printKeyError(spec, err);
        return err;
    };
    defer ctx.gpa.free(path);
    var key = publisher_keys.readPublicKey(ctx.gpa, ctx.io, path, tool_env) catch |err| {
        printKeyError(path, err);
        return err;
    };
    defer key.deinit(ctx.gpa);
    config.setKey(ctx.gpa, ctx.io, home_env, ".", scope, "publish.signing_key", path, tool_env) catch |err| {
        printKeyError(path, err);
        return err;
    };
    try writeStdoutFmt(ctx.gpa, ctx.io, "selected {s} {s} ({s})\n", .{ path, key.fingerprint, scope.label() });

    var eff = try config.resolveEffectivePublishConfig(ctx.gpa, ctx.io, home_env, ".", tool_env);
    defer eff.deinit(ctx.gpa);
    if (scope == .global and eff.signing_key_scope.? == .local) {
        std.debug.print("qpk key: this repository has its own key, {s}; to change it, add --local\n", .{eff.signing_key_raw.?});
    }
    if (!eff.sign) {
        const flag = if (scope == .local) "--local" else "";
        std.debug.print("qpk key: qpk does not sign yet; run {f}\n", .{
            command_text.text(.user, &.{.{ .id = .config_set, .args = &.{ flag, "publish.sign", "true" } }}),
        });
    }
}

fn cmdKeyList(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    _ = parsed;
    const home_env = ctx.cli_env.homeEnv();
    const tool_env = ctx.cli_env.toolEnv();
    const names = publisher_keys.listNames(ctx.gpa, home_env) catch |err| {
        std.debug.print("qpk key: cannot read the keys folder ({s})\n", .{@errorName(err)});
        return err;
    };
    defer publisher_keys.freeNames(ctx.gpa, names);
    var eff = try config.resolveEffectivePublishConfig(ctx.gpa, ctx.io, home_env, ".", tool_env);
    defer eff.deinit(ctx.gpa);
    const selected: ?[]u8 = if (eff.signing_key_expanded) |path|
        try fsopen.canonicalPathOptional(ctx.gpa, path)
    else
        null;
    defer if (selected) |path| ctx.gpa.free(path);

    // A key that cannot be used does not hide the others, but the command fails.
    var first_err: ?ErrorsOf(printKeyRow) = null;
    var selected_listed = false;
    for (names) |name| {
        const path = publisher_keys.findPath(ctx.gpa, home_env, name) catch |err| {
            printKeyError(name, err);
            return err;
        };
        defer ctx.gpa.free(path);
        const is_selected = if (selected) |s| std.mem.eql(u8, s, path) else false;
        if (is_selected) selected_listed = true;
        printKeyRow(ctx, name, path, if (is_selected) eff.signing_key_scope else null) catch |err| {
            if (first_err == null) first_err = err;
        };
    }
    if (eff.signing_key_expanded) |raw| {
        if (!selected_listed) try printKeyRow(ctx, raw, selected orelse raw, eff.signing_key_scope);
    }
    if (first_err) |err| return err;
}

/// One line of `qpk key list`.
fn printKeyRow(ctx: *Ctx, name: []const u8, path: []const u8, selected: ?config.ConfigScope) !void {
    var key = publisher_keys.readPublicKey(ctx.gpa, ctx.io, path, ctx.cli_env.toolEnv()) catch |err| {
        printKeyError(path, err);
        return err;
    };
    defer key.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\t{s}\t{s}{s}\n", .{
        name,
        key.key_type,
        key.fingerprint,
        if (selected) |scope| switch (scope) {
            .global => "\tselected (global)",
            .local => "\tselected (local)",
        } else "",
    });
}

/// The path of the key that the command names, or of the selected key.
fn keyArgPath(ctx: *Ctx, named: ?[]const u8) ![]u8 {
    const home_env = ctx.cli_env.homeEnv();
    if (named) |spec| {
        return publisher_keys.findPath(ctx.gpa, home_env, spec) catch |err| {
            printKeyError(spec, err);
            return err;
        };
    }
    var eff = try config.resolveEffectivePublishConfig(ctx.gpa, ctx.io, home_env, ".", ctx.cli_env.toolEnv());
    defer eff.deinit(ctx.gpa);
    const path = eff.signing_key_expanded orelse {
        std.debug.print("qpk key: no key is selected; name one, or run {f}\n", .{
            command_text.text(.user, &.{.{ .id = .key_select, .args = &.{"<name>"} }}),
        });
        return error.InvalidArgs;
    };
    return ctx.gpa.dupe(u8, path);
}

fn cmdKeyShow(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const path = try keyArgPath(ctx, parsed.positional(0));
    defer ctx.gpa.free(path);
    try printKey(ctx, path);
}

fn cmdKeyExport(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const path = try keyArgPath(ctx, parsed.positional(0));
    defer ctx.gpa.free(path);
    var key = publisher_keys.readPublicKey(ctx.gpa, ctx.io, path, ctx.cli_env.toolEnv()) catch |err| {
        printKeyError(path, err);
        return err;
    };
    defer key.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\n", .{key.canonical_line});
}

fn screen(text: []const u8) manifest.ScreenText {
    return .{ .text = text };
}

/// Only ASCII: no text of the registry reaches the terminal as it is.
fn printRegistryJson(ctx: *Ctx, value: anytype) !void {
    try writeStdoutFmt(ctx.gpa, ctx.io, "{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2, .escape_unicode = true })});
}

fn cmdRegistryOrgs(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const base_url = try registry.baseUrlAlloc(ctx.gpa, ctx.cli_env.cfg.get(.qpk_registry_url));
    defer ctx.gpa.free(base_url);
    const orgs = try registry.orgs(ctx.gpa, ctx.io, base_url, ctx.cli_env.toolEnv());
    defer orgs.deinit();
    if (parsed.has("--json")) return printRegistryJson(ctx, orgs.value);
    for (orgs.value) |org| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{f}\t{d} repositories\t{d} members\t{f}\n", .{ screen(org._id), org.repos.len, org.principals.len, screen(org.description) });
    }
}

fn cmdRegistryShow(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const name = try registry.orgNameAlloc(ctx.gpa, parsed.positional(0).?);
    defer ctx.gpa.free(name);
    const base_url = try registry.baseUrlAlloc(ctx.gpa, ctx.cli_env.cfg.get(.qpk_registry_url));
    defer ctx.gpa.free(base_url);
    const orgs = try registry.orgs(ctx.gpa, ctx.io, base_url, ctx.cli_env.toolEnv());
    defer orgs.deinit();
    const org = try registry.findOrg(orgs.value, base_url, name);
    if (parsed.has("--json")) return printRegistryJson(ctx, org);
    try writeStdoutFmt(ctx.gpa, ctx.io, "organization: {s}\ndescription: {f}\n", .{ name, screen(org.description) });
    for (org.repos) |repo| try writeStdoutFmt(ctx.gpa, ctx.io, "repository: {s}/{f}\n", .{ name, screen(repo) });
    for (org.principals) |member| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{f}: {f} {f}\n", .{ screen(member.role), screen(member.fingerprint), screen(member.alias) });
    }
}

fn cmdRegistryHistory(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const name = try registry.orgNameAlloc(ctx.gpa, parsed.positional(0).?);
    defer ctx.gpa.free(name);
    const base_url = try registry.baseUrlAlloc(ctx.gpa, ctx.cli_env.cfg.get(.qpk_registry_url));
    defer ctx.gpa.free(base_url);
    const events = try registry.history(ctx.gpa, ctx.io, base_url, name, ctx.cli_env.toolEnv());
    defer events.deinit();
    if (events.value.len == 0) {
        std.debug.print("qpk registry: there are no changes for '{s}'; {f} shows whether the organization exists\n", .{
            name, command_text.text(.user, &.{.{ .id = .registry_show, .args = &.{name} }}),
        });
    }
    if (parsed.has("--json")) return printRegistryJson(ctx, events.value);
    for (events.value) |event| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{f}\t{f}\t{f}\t{f}\tby {f}\n", .{
            screen(event.at), screen(event.action), screen(event.repo), screen(event.target), screen(event.actor),
        });
    }
}

/// The public key at `path`, of the only type that the registry takes.
fn readRegistryKey(ctx: *Ctx, path: []const u8) !trust.SshPublicKeyInfo {
    var key = publisher_keys.readPublicKey(ctx.gpa, ctx.io, path, ctx.cli_env.toolEnv()) catch |err| {
        printKeyError(path, err);
        return err;
    };
    errdefer key.deinit(ctx.gpa);
    if (!std.mem.eql(u8, key.key_type, "ssh-ed25519")) {
        std.debug.print("qpk registry: the registry takes only ssh-ed25519 keys, and '{s}' is {s}\n", .{ path, key.key_type });
        return error.InvalidSshKey;
    }
    return key;
}

/// Returns only when the user typed the name of the organization.
fn confirmRegistryDelete(io: std.Io, base_url: []const u8, org: []const u8) !void {
    if (!quickterm.stdinIsTty() or !quickterm.isTty(std.Io.File.stderr().handle)) {
        std.debug.print("qpk registry: delete is forever; without a terminal it needs --yes\n", .{});
        return error.InvalidArgs;
    }
    std.debug.print(
        \\qpk registry: {s} removes '{s}', its list of repositories and its members forever.
        \\Nobody can register the name again, you neither. GitHub does not change.
        \\Type the name of the organization to delete it:
    ++ " ", .{ base_url, org });
    var buf: [256]u8 = undefined;
    var stdin = std.Io.File.stdin().reader(io, &buf);
    const line = try stdin.interface.takeDelimiter('\n') orelse "";
    if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, line, " \t\r"), org)) return;
    std.debug.print("qpk registry: this is not the name; nothing changed\n", .{});
    return error.InvalidArgs;
}

/// Every command that changes the registry. It has the name of its action.
fn cmdRegistryChange(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    const action = std.meta.stringToEnum(registry.Action, parsed.spec.name).?;
    const target = parsed.positional(0).?;
    const has_repo = action == .add or action == .remove;
    const slash = if (!has_repo) target.len else std.mem.indexOfScalar(u8, target, '/') orelse {
        std.debug.print("qpk registry: write the repository as <org>/<repo>, not '{f}'\n", .{screen(target)});
        return error.InvalidArgs;
    };
    const org = try registry.orgNameAlloc(ctx.gpa, target[0..slash]);
    defer ctx.gpa.free(org);
    const repo: ?[]u8 = if (has_repo) try registry.repoNameAlloc(ctx.gpa, target[slash + 1 ..]) else null;
    defer if (repo) |name| ctx.gpa.free(name);
    const base_url = try registry.baseUrlAlloc(ctx.gpa, ctx.cli_env.cfg.get(.qpk_registry_url));
    defer ctx.gpa.free(base_url);

    const tool_env = ctx.cli_env.toolEnv();
    const key_path = try keyArgPath(ctx, parsed.get("--key"));
    defer ctx.gpa.free(key_path);
    var key = try readRegistryKey(ctx, key_path);
    defer key.deinit(ctx.gpa);

    var new_key: ?trust.SshPublicKeyInfo = null;
    defer if (new_key) |*new| new.deinit(ctx.gpa);
    if (action == .invite or action == .rotate) {
        const new_path = try keyArgPath(ctx, parsed.positional(1).?);
        defer ctx.gpa.free(new_path);
        new_key = try readRegistryKey(ctx, new_path);
    }
    const reads_members = switch (action) {
        .rotate, .revoke, .promote, .demote, .transfer => true,
        .register, .add, .remove, .invite, .alias, .describe, .delete => false,
    };
    const orgs = if (reads_members) try registry.orgs(ctx.gpa, ctx.io, base_url, tool_env) else null;
    defer if (orgs) |all| all.deinit();
    const member = if (orgs) |all|
        try registry.findMember(try registry.findOrg(all.value, base_url, org), if (action == .rotate) key.fingerprint else parsed.positional(1).?)
    else
        null;

    var change: registry.Change = .{ .action = action, .org = org, .repo = repo };
    if (new_key) |new| {
        change.subject = new.fingerprint;
        // The registry reads the new key of the owner from GitHub, and refuses it here.
        if (action == .invite or !std.mem.eql(u8, member.?.role, "owner")) change.public_key = new.canonical_line;
    } else if (member) |known| {
        change.subject = known.fingerprint;
    }
    if (action == .alias) change.alias = parsed.positional(1).?;
    if (action == .describe) change.description = parsed.positional(1).?;
    if (action == .delete and !parsed.has("--yes")) try confirmRegistryDelete(ctx.io, base_url, org);

    std.debug.print("qpk registry: signing with the key {s}\n", .{key.fingerprint});
    if (change.subject) |subject| std.debug.print("qpk registry: {t} {s}\n", .{ action, subject });
    try registry.change(ctx.gpa, ctx.io, base_url, change, key_path, &key, tool_env);
    const done = switch (action) {
        .register => "registered",
        .add => "added",
        .remove => "removed",
        .invite => "invited to",
        .revoke => "revoked in",
        .promote => "promoted in",
        .demote => "demoted in",
        .transfer => "transferred",
        .rotate => "changed the key in",
        .alias => "changed the alias in",
        .describe => "described",
        .delete => "deleted",
    };
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s} {s}{s}{s}\n", .{ done, org, if (repo == null) "" else "/", repo orelse "" });
}

/// The error set is inferred: `command_error.report` sees every name that a command can return.
fn runCommand(ctx: *Ctx, parsed: *const cli_args.Parsed) !void {
    return switch (parsed.spec.id) {
        .help => cmdHelp(ctx, parsed),
        .version => cmdVersion(ctx, parsed),
        .tree => cmdTree(ctx, parsed),
        .why => cmdWhy(ctx, parsed),
        .path => cmdPath(ctx, parsed),
        .patch_edit => cmdPatchEdit(ctx, parsed),
        .patch_add => cmdPatchAdd(ctx, parsed),
        .patch_list => cmdPatchList(ctx, parsed),
        .patch_remove => cmdPatchRemove(ctx, parsed),
        .init => cmdInit(ctx, parsed),
        .add => cmdAdd(ctx, parsed),
        .remove => cmdRemove(ctx, parsed),
        .uninstall => cmdUninstall(ctx, parsed),
        .approve => cmdApprove(ctx, parsed),
        .lock => cmdLock(ctx, parsed),
        .install => cmdInstall(ctx, parsed),
        .build => cmdBuild(ctx, parsed),
        .update => cmdUpdate(ctx, parsed),
        .adapt => cmdAdapt(ctx, parsed),
        .resolve => cmdResolve(ctx, parsed),
        .inspect => cmdInspect(ctx, parsed),
        .verify => cmdVerify(ctx, parsed),
        .scan => cmdScan(ctx, parsed),
        .licenses => cmdLicenses(ctx, parsed),
        .notices => cmdNotices(ctx, parsed),
        .citations => cmdCitations(ctx, parsed),
        .publish => cmdPublish(ctx, parsed),
        .skill_list => cmdSkillList(ctx, parsed),
        .skill_print => cmdSkillPrint(ctx, parsed),
        .skill_install => cmdSkillInstall(ctx, parsed),
        .list => cmdList(ctx, parsed),
        .run => cmdRun(ctx, parsed),
        .rollback => cmdRollback(ctx, parsed),
        .recover => cmdRecover(ctx, parsed),
        .gc => cmdGc(ctx, parsed),
        .clean => cmdClean(ctx, parsed),
        .store_gc => cmdStoreGc(ctx, parsed),
        .store_path => cmdStorePath(ctx, parsed),
        .config_get => cmdConfigGet(ctx, parsed),
        .config_set => cmdConfigSet(ctx, parsed),
        .config_unset => cmdConfigUnset(ctx, parsed),
        .config_list => cmdConfigList(ctx, parsed),
        .trust_add => cmdTrustAdd(ctx, parsed),
        .trust_list => cmdTrustList(ctx, parsed),
        .trust_remove => cmdTrustRemove(ctx, parsed),
        .trust_revoke => cmdTrustRevoke(ctx, parsed),
        .key_generate => cmdKeyGenerate(ctx, parsed),
        .key_select => cmdKeySelect(ctx, parsed),
        .key_list => cmdKeyList(ctx, parsed),
        .key_show => cmdKeyShow(ctx, parsed),
        .key_export => cmdKeyExport(ctx, parsed),
        .registry_orgs => cmdRegistryOrgs(ctx, parsed),
        .registry_show => cmdRegistryShow(ctx, parsed),
        .registry_history => cmdRegistryHistory(ctx, parsed),
        .registry_register,
        .registry_add,
        .registry_remove,
        .registry_invite,
        .registry_revoke,
        .registry_promote,
        .registry_demote,
        .registry_transfer,
        .registry_rotate,
        .registry_alias,
        .registry_describe,
        .registry_delete,
        => cmdRegistryChange(ctx, parsed),
        .script_shorthand => cmdRun(ctx, parsed),
        .patch_group, .skill_group, .store_group, .config_group, .trust_group, .key_group, .registry_group => unreachable,
    };
}

fn prebuiltHostFromCtx(
    ctx: *const Ctx,
    triple: manifest.TargetTriple,
    profile: *const quickdevice.DeviceProfile,
    trust_publishers: []const trust.TrustPublisherOverride,
    allow_tty_trust_prompt: bool,
) release_fetch.PrebuiltHost {
    return release_fetch.PrebuiltHost.fromProfile(
        triple,
        profile,
        trust_publishers,
        allow_tty_trust_prompt,
        ctx.cli_env.homeEnv(),
    );
}

fn depRequiresZigPreflight(dep: *const manifest.DepSpec) bool {
    if (dep.build_cmd) |*bc| {
        if (bc.any(manifest.BuildCommandView.usesZig)) return true;
    }
    // For first-party Quicksilver packages whose `build:` lives inside the remote repo
    // manifest, match strictly on exact `(source == .github, repo, subdir)` — never on
    // arbitrary dependency names or third-party sources.
    if (dep.source == .github) {
        if (dep.repo) |r| {
            if (dep.subdir) |sd| {
                for (short_names.TABLE) |se| {
                    if (se.requires_zig and std.mem.eql(u8, r, manifest_schema.QUICKSILVER_GITHUB_SLUG) and std.mem.eql(u8, sd, se.subdir)) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

fn enterGlobalProjectIfRequested(
    ctx: *Ctx,
    parsed: *cli_args.Parsed,
    rewritten_specs: *std.ArrayListUnmanaged([]u8),
) !?[]u8 {
    if (parsed.spec.id == .skill_install) return null;

    const gpa = ctx.gpa;
    const explicit_global = parsed.has("--global");
    const explicit_local = parsed.has("--local");
    var auto_global = false;

    if (!explicit_global and !explicit_local) {
        const eligible = switch (parsed.spec.id) {
            .add => true,
            .approve => parsed.positionals.items.len > 0,
            .install => parsed.positionals.items.len > 0 and
                !parsed.has("--frozen") and
                !parsed.has("--offline") and
                parsed.get("--weight") == null,
            .remove, .uninstall => parsed.positionals.items.len > 0 and
                parsed.get("--weight") == null,
            else => false,
        };
        if (eligible) {
            var applies = try home_env_mod.projectFolder(gpa, ctx.cli_env.homeEnv(), ".");
            defer applies.deinit(gpa);
            auto_global = command_text.Scope.of(false, applies) == .user;
        }
    }

    if (!explicit_global and !auto_global) return null;

    // Resolve any relative local path specs (`path:`, `file:`, `./`, `../`) against the
    // caller's original CWD BEFORE chdir into the user-global project directory.
    if (parsed.spec.id == .add or parsed.spec.id == .install or parsed.spec.id == .approve) {
        for (parsed.positionals.items) |*pos| {
            const spec = pos.*;
            const rest = manifest.localSpec(spec) orelse continue;
            if (rest.len == 0 or rest[0] == '/') continue;
            const split_idx = std.mem.indexOf(u8, rest, "//");
            const path_part = if (split_idx) |idx| rest[0..idx] else rest;
            const subdir_suffix = if (split_idx) |idx| rest[idx..] else "";
            const cwd_abs = try home_env_mod.currentFolder(gpa);
            defer gpa.free(cwd_abs);
            const abs_path = try std.fs.path.resolve(gpa, &.{ cwd_abs, path_part });
            defer gpa.free(abs_path);
            const abs_spec = try std.fmt.allocPrint(gpa, "path:{s}{s}", .{ abs_path, subdir_suffix });
            errdefer gpa.free(abs_spec);
            try rewritten_specs.append(gpa, abs_spec);
            pos.* = abs_spec;
        }
    }

    // Auto-init `$QUICKPACK_HOME/global/quickpack.yaml` when approving an inline spec or a known
    // first-party short name. `add` and `install` do it in `startUserPackages`.
    const auto_init = if (parsed.positional(0)) |arg| parsed.spec.id == .approve and package_arg.resolve(null, arg) == .spec else false;
    const gdir = try global_store.ensureGlobalProjectDir(gpa, ctx.cli_env.homeEnv(), auto_init);
    errdefer gpa.free(gdir);

    try fsopen.changeDirPath(gpa, gdir);

    ctx.global_dir = gdir;
    ctx.auto_global = auto_global;
    return gdir;
}

/// The addresses that the registry gave for plain names. Each name is asked for once.
const PlainNames = struct {
    arena: std.heap.ArenaAllocator,
    found: std.StringHashMapUnmanaged(package_arg.Address) = .empty,
};

/// The address of a package that `add` or `install` takes for the first time by a plain name.
fn addressOf(ctx: *Ctx, command: cli_args.CommandId, name: []const u8) !package_arg.Address {
    if (ctx.plain_names.found.get(name)) |address| return address;
    if (!manifest.isSafeName(name) or std.mem.indexOf(u8, name, manifest.SLOT_MARKER) != null) {
        std.debug.print("qpk {t}: '{f}' is not a package name or an address\n", .{ command, manifest.ScreenText{ .text = name } });
        return error.InvalidSpec;
    }
    const a = ctx.plain_names.arena.allocator();
    const answer = package_arg.askRegistry(a, ctx.io, ctx.cli_env.cfg.get(.qpk_registry_url), name, ctx.cli_env.toolEnv()) catch |err| {
        if (err == error.OutOfMemory) return err;
        std.debug.print("qpk: '{s}' is not declared, and its address was not found; give the address:\n  {f}\n", .{
            name, process_scope.here(&.{.{ .id = command, .args = &.{"<owner>/<repo>"} }}).bare(),
        });
        return err;
    };
    const address = answer.found orelse {
        short_names.printUnknownPackage(name, answer.names);
        if (answer.matches.len > 0) std.debug.print("Packages with this name from others. To take one, give its address:\n", .{});
        for (answer.matches) |match| std.debug.print("  {f}\n", .{match});
        return error.UnknownDependency;
    };
    try ctx.plain_names.found.put(a, name, address);
    return address;
}

/// What a name stands for that `package_arg.resolve` does not know: the declared package with the
/// address that the registry gives, or else that address. A package that is here only for another one
/// keeps its name, so the registry is not asked for it. `new_entry`: the user asks for an entry of its own.
/// `publishers`: the address of one that must sign gets the range of its newest release, as the table gives
/// one to `qsrv`. Null if the user chose something else.
fn findPlainName(
    ctx: *Ctx,
    command: cli_args.CommandId,
    m: *const manifest.Manifest,
    lf: *const manifest.Lockfile,
    name: []const u8,
    new_entry: bool,
    publishers: ?*const release_fetch.KnownPublishers,
) !package_arg.PackageArg {
    if (m.findDepConst(name) == null and lf.hasPackage(name)) {
        std.debug.print("qpk {t}: '{s}' is here only because another package needs it; for an entry of its own, give the address:\n  {f}\n", .{
            command, name, process_scope.here(&.{.{ .id = command, .args = &.{"<owner>/<repo>"} }}).bare(),
        });
        return error.UnknownDependency;
    }
    const address = try addressOf(ctx, command, name);
    const a = ctx.plain_names.arena.allocator();
    if (!new_entry) if (package_arg.declaredAt(m, address)) |declared| return .{ .declared = try a.dupe(u8, declared) };
    const spec: package_arg.Spec = .{ .text = try std.fmt.allocPrint(a, "{f}", .{address}), .from_registry = true };
    const known = publishers orelse return .{ .spec = spec };
    const dep = try package_arg.parseSpec(a, spec, null, null, null);
    var git: fetcher.GitListingCache = .{};
    var releases: release_fetch.ReleaseListingCache = .{};
    const newest = try fetcher.newestReleaseAlloc(a, ctx.io, &dep, known, &git, &releases, ctx.cli_env.cfg.get(.qpk_github_api_url), ctx.cli_env.toolEnv()) orelse return .{ .spec = spec };
    std.debug.print("qpk: the newest release of {s} is {s}\n", .{ name, newest });
    return .{ .spec = .{ .text = try std.fmt.allocPrint(a, "{f}@^{s}", .{ address, newest }), .from_registry = true } };
}

/// Makes the `quickpack.yaml` of the user before the first package, if the registry knows every plain
/// name in `args`.
fn startUserPackages(ctx: *Ctx, command: cli_args.CommandId, args: []const []const u8) !void {
    if (ctx.global_dir == null or args.len == 0) return;
    if (try fsopen.statOptional(ctx.gpa, fsopen.CWD, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 }, .file) != null) return;
    for (args) |arg| if (package_arg.resolve(null, arg) == .unknown) {
        _ = try addressOf(ctx, command, arg);
    };
    ctx.gpa.free(try global_store.ensureGlobalProjectDir(ctx.gpa, ctx.cli_env.homeEnv(), true));
}

pub fn main(init: std.process.Init) u8 {
    var command: ?cli_args.CommandId = null;
    // The last message comes after `run` freed the command line, and repeats its options.
    var invocation_arena: std.heap.ArenaAllocator = .init(init.gpa);
    defer invocation_arena.deinit();
    run(init, invocation_arena.allocator(), &command) catch |err| return command_error.report(command, err);
    return 0;
}

/// Refuses an address with a login on the command line or in a variable of qpk, before any other code can
/// show it. The words after `--` are for a script, and a word with a space is a command, not an address.
fn refuseLogins(raw_args: []const []const u8, cli_env: CliEnv) error{AddressHoldsLogin}!void {
    for (raw_args, 0..) |word, i| {
        if (std.mem.eql(u8, word, "--")) break;
        if (std.mem.indexOfScalar(u8, word, ' ') != null or !address_mod.holdsLogin(word)) continue;
        std.debug.print("qpk: argument {d} is an address with a login, which qpk does not take from there\n", .{i});
        return error.AddressHoldsLogin;
    }
    inline for (.{ .qpk_registry_url, .qpk_github_api_url }) |variable| {
        if (address_mod.holdsLogin(cli_env.cfg.get(variable) orelse "")) {
            std.debug.print("qpk: {s} is an address with a login, which qpk does not take from there\n", .{qsenv.name(variable)});
            return error.AddressHoldsLogin;
        }
    }
}

/// `command` becomes the command of the user as soon as it is known.
fn run(init: std.process.Init, invocation_memory: std.mem.Allocator, command: *?cli_args.CommandId) !void {
    const gpa = init.gpa;
    const io = init.io;
    var env_diag: qsenv.ParseDiagnostic = .{};
    const env_cfg = qsenv.Config.initForImageFromMap(.qpk, init.environ_map, &env_diag) catch {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        qsenv.formatEnvError(&aw.writer, env_diag, null) catch {
            std.debug.print("qpk: invalid environment variable (InvalidEnvValue)\n", .{});
            std.process.exit(2);
        };
        std.debug.print("qpk: {s}\n", .{aw.written()});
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
    try refuseLogins(raw_args, cli_env);
    if (raw_args.len < 2) {
        cli_args.printGlobalUsage(gpa);
        return;
    }

    const cmd = raw_args[1];
    const rest = raw_args[2..];
    var ctx: Ctx = .{ .gpa = gpa, .io = io, .env = init.environ_map, .cli_env = cli_env, .plain_names = .{ .arena = .init(gpa) } };
    defer ctx.plain_names.arena.deinit();
    var diag: cli_args.Diagnostic = .{};

    if (cli_args.isRemovedRecipeCommand(cmd)) {
        cli_args.printRemovedRecipeCommandError();
        return error.InvalidArgs;
    }

    if (cli_args.isRemovedRuntimeCommand(cmd)) {
        cli_args.printRemovedRuntimeCommandError();
        return error.InvalidArgs;
    }

    if (cli_args.lookupCommand(cmd)) |top_spec| {
        var parsed = cli_args.parseDispatch(gpa, top_spec, rest, &diag) catch |err| {
            if (err == error.InvalidArgs) {
                cli_args.printDiagnostic(gpa, diag);
            }
            return err;
        };
        defer parsed.deinit(gpa);
        command.* = parsed.spec.id;
        if (parsed.help) {
            cli_args.printUsage(gpa, parsed.parent, parsed.spec);
            return;
        }
        var rewritten_specs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (rewritten_specs.items) |s| gpa.free(s);
            rewritten_specs.deinit(gpa);
        }
        const gdir_owned = try enterGlobalProjectIfRequested(&ctx, &parsed, &rewritten_specs);
        defer if (gdir_owned) |g| gpa.free(g);
        try process_scope.setProcessScope(try process_scope.invocationOf(invocation_memory, &parsed, .of(gdir_owned != null, null)));
        return runCommand(&ctx, &parsed);
    }

    try process_scope.setProcessScope(.{ .scope = .project });
    // npm-style shorthand: if `cmd` is not a flag and matches a `scripts:` entry in `quickpack.yaml`, run it.
    if (cmd.len > 0 and cmd[0] != '-') {
        const is_script = blk_s: {
            var shorthand_gen = try fetcher.openGenerationRead(gpa, io);
            defer shorthand_gen.deinit();
            var m = (try parseOptionalManifest(gpa, &shorthand_gen)) orelse break :blk_s false;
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
            command.* = parsed.spec.id;
            return runCommand(&ctx, &parsed);
        }
    }

    std.debug.print("qpk: unknown command or script '{s}' (run {f})\n", .{ cmd, process_scope.here(&.{.{ .id = .help }}) });
    return error.InvalidArgs;
}
