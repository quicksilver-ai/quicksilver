//! `qpk` — Quickpack CLI for Quicksilver (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`,
//! per-endpoint `entrypoints:`, npm-style `scripts:`, `.quickpack/` local store, and `quickpack.lock`).

const std = @import("std");
const builtin = @import("builtin");
const backend_catalog = @import("backend_catalog");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const qsenv = @import("qsenv");
const quickdevice = @import("quickdevice");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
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

const version = @import("version.zig");
const SKILL_MD = @embedFile("quickpack_skill");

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
};

const Handler = *const fn (*Ctx, *const cli_args.Parsed) anyerror!void;

const INIT_ENTRYPOINTS_COMMENT =
    \\
    \\# Optional per-endpoint module entrypoints (`qpk resolve [--endpoint <metal|cuda|cpu>]`):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libquickmetal.dylib
    \\#     symbol: qs_backend_plugin_init_v3
    \\#   metal:
    \\#     library: zig-out/lib/libquickmetal.dylib
    \\#     symbol: qs_backend_plugin_init_v3
    \\#     build: zig build -Doptimize=ReleaseFast
    \\
;

fn parseManifestText(allocator: std.mem.Allocator, text: []const u8) !manifest.Manifest {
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
        } else {
            std.debug.print("qpk: malformed '{s}': {s}\n", .{ manifest.MANIFEST_FILE, @errorName(err) });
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
        std.debug.print("qpk: '{s}' not found (run `qpk init` first)\n", .{manifest.MANIFEST_FILE});
        return error.ManifestNotFound;
    };
}

fn refuseExistingManifest() error{AlreadyExists} {
    std.debug.print("qpk init: '{s}' already exists (remove it or pass --force to overwrite)\n", .{manifest.MANIFEST_FILE});
    return error.AlreadyExists;
}

fn cmdInit(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const pkg_name_opt = parsed.positional(0);
    const force = parsed.has("--force");
    const pkg_name = pkg_name_opt orelse "quicksilver-app";
    var m = try manifest.Manifest.initDefault(allocator, pkg_name);
    defer m.deinit();
    try home_env_mod.refuseQpkHomeAsProject(allocator, ctx.cli_env.homeEnv());
    if (!force) {
        if (fsopen.statNoFollow(allocator, fsopen.CWD, manifest.MANIFEST_FILE)) |_| {
            return refuseExistingManifest();
        } else |err| switch (err) {
            fsopen.Error.NotFound => {},
            else => {
                std.debug.print("qpk init: failed to inspect '{s}': {s}\n", .{ manifest.MANIFEST_FILE, @errorName(err) });
                return err;
            },
        }
    }
    {
        const script_name = try allocator.dupe(u8, "info");
        errdefer allocator.free(script_name);
        const script_cmd = try allocator.dupe(
            u8,
            "echo \"" ++ declaration.QUICKPACK_ROOT_VAR ++ "=$" ++ declaration.QUICKPACK_ROOT_VAR ++
                " " ++ declaration.OUTPUT_ENDPOINT_VAR ++ "=$" ++ declaration.OUTPUT_ENDPOINT_VAR ++
                " " ++ declaration.QUICKSILVER_BACKEND_PATH_VAR ++ "=$" ++ declaration.QUICKSILVER_BACKEND_PATH_VAR ++ "\"",
        );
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
    try activation.checkpoint("pause:before-manifest-create");
    var proj_lock = try project_lock.acquireWrite(allocator, fsopen.CWD, fetcher.HISTORY_DIR, fetcher.HISTORY_DIR);
    defer proj_lock.release();
    if (force) {
        try fsopen.replaceFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, full_yaml, .{
            .source = .project,
            .max_bytes = 0,
        });
    } else if (!try fsopen.createNewFile(allocator, fsopen.CWD, manifest.MANIFEST_FILE, full_yaml)) {
        return refuseExistingManifest();
    }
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

    const trust_pubs = try parseCliTrustPublishers(ctx, parsed);
    defer trust.freeTrustOverrides(ctx.gpa, trust_pubs);

    var gen = try fetcher.openGenerationWrite(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer gen.deinit();

    var m = try parseManifestFromGen(allocator, &gen);
    defer m.deinit();

    // With `--name`, the user asks for an entry of that name, whatever is declared already.
    const spec: package_arg.Spec = switch (package_arg.resolve(if (explicit_name == null) &m else null, spec_str)) {
        .spec => |s| s,
        .unknown => .{ .text = spec_str },
        .declared => |name| {
            const pin = try m.findDepConst(name).?.formatSourceDisplayAlloc(allocator);
            defer allocator.free(pin);
            std.debug.print(
                "qpk add: '{s}' is already declared as {s}; to replace it, run `qpk remove {s}` first, or `qpk add` with the full package spec\n",
                .{ name, pin, name },
            );
            if (explicit_kind != null or explicit_subdir != null or explicit_version != null or explicit_sha != null or explicit_build != null) {
                return error.InvalidArgs;
            }
            if (no_install) return;
            return runInstallWithGen(ctx, &gen, &m, null, .{
                .mode = .install,
                .explicit_ep = explicit_ep,
                .no_modify_path = parsed.has("--no-modify-path"),
                .trust_publishers = trust_pubs,
                .allow_tty_trust_prompt = true,
                .local_only = parsed.has("--local"),
                .positionals = &.{name},
            });
        },
    };

    if (!no_install) {
        const gh_api_off = if (ctx.cli_env.cfg.get(.qpk_github_api_url)) |u| std.mem.eql(u8, u, "off") else false;
        const is_github_candidate = (spec.short != null or spec.isBackend() or std.mem.startsWith(u8, spec.text, "github:")) and !gh_api_off;
        const needs_zig = (spec.requiresZig() or
            (explicit_build != null and zig_preflight.commandUsesZig(explicit_build.?))) and !is_github_candidate;
        if (needs_zig) {
            const fb_bin = try home_env_mod.commandBinDirOptional(allocator, ctx.cli_env.homeEnv());
            defer if (fb_bin) |b| allocator.free(b);
            _ = try zig_preflight.ensurePinnedZig(allocator, io, ctx.cli_env.toolEnv(), fb_bin);
        }
    }

    if (explicit_subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) {
            std.debug.print("qpk add: invalid --subdir '{s}' (path traversal, absolute path, backslash, NUL, or .git rejected)\n", .{sd});
            return error.InvalidSubdir;
        }
    }
    var dep = package_arg.parseSpec(allocator, spec, explicit_name, explicit_kind, explicit_subdir) catch |err| {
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
        const parsed_b = try manifest.BuildSpec.fromShellAlloc(allocator, bc);
        if (dep.build_cmd) |*old| old.deinit(allocator);
        dep.build_cmd = parsed_b;
    }

    // Fail closed on legacy v1/v2 lockfiles before editing quickpack.yaml.
    {
        var existing_lock = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.add));
        existing_lock.deinit();
    }

    if (explicit_kind == null) {
        if (no_install and package_arg.kindNeedsFetch(&dep)) {
            if (spec.short == null) std.debug.print(
                "qpk add: --no-install does not download '{s}', so its kind is not known; added as '{s}' (pass --kind to change it)\n",
                .{ dep.name, dep.kind.sectionPrefix() },
            );
        } else try applyDeclaredKind(ctx, &m, &dep, .{
            .mode = .resolve_add,
            .explicit_ep = explicit_ep,
            .trust_publishers = trust_pubs,
        });
    }

    const dep_name = try allocator.dupe(u8, dep.name);
    defer allocator.free(dep_name);

    const replaced: ?[]u8 = if (m.findDepConst(dep_name)) |old|
        (if (sameSource(old, &dep)) null else try old.formatSourceDisplayAlloc(allocator))
    else
        null;
    defer if (replaced) |r| allocator.free(r);

    _ = m.removeDep(dep.name);
    try m.addDep(allocator, dep);
    dep_owned = false;
    const proposed = try m.serialize(allocator);
    defer allocator.free(proposed);
    if (no_install) {
        try gen.writeManifest(proposed);
        if (ctx.auto_global) {
            std.debug.print("qpk: no project here: added for your user\n", .{});
        }
    } else {
        const names = [_][]const u8{dep_name};
        try runInstallWithGen(ctx, &gen, &m, proposed, .{
            .mode = .resolve_add,
            .explicit_ep = explicit_ep,
            .no_modify_path = parsed.has("--no-modify-path"),
            .trust_publishers = trust_pubs,
            .allow_tty_trust_prompt = true,
            .local_only = parsed.has("--local"),
            .positionals = &names,
            .source_spec = spec_str,
        });
    }
    if (ctx.global_dir != null) {
        std.debug.print("qpk: added '{s}' to user packages\n", .{dep_name});
    } else {
        std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });
    }
    if (replaced) |was| std.debug.print("qpk: replaced '{s}' (was {s}); use --name to keep both\n", .{ dep_name, was });
}

/// Whether two entries name the same package, whatever version they ask for.
fn sameSource(a: *const manifest.DepSpec, b: *const manifest.DepSpec) bool {
    return a.source == b.source and
        std.mem.eql(u8, a.repo orelse "", b.repo orelse "") and
        std.mem.eql(u8, a.url orelse "", b.url orelse "") and
        std.mem.eql(u8, a.path orelse "", b.path orelse "") and
        std.mem.eql(u8, a.subdir orelse "", b.subdir orelse "");
}

/// Reads the kind of a new dependency from its package, with the host and trusted publishers
/// of the install that follows.
fn applyDeclaredKind(ctx: *Ctx, m: *manifest.Manifest, dep: *manifest.DepSpec, opts: InstallOptions) !void {
    if (!package_arg.kindNeedsFetch(dep)) return package_arg.applyDeclaredKind(ctx.gpa, ctx.io, dep, null);
    var rc = try target_context.resolveTargetContext(ctx.gpa, ctx.io, ctx.cli_env.targetEnv(), m, opts.explicit_ep, opts.explicit_dev);
    defer rc.deinit(ctx.gpa);
    const triple = rc.triple();
    try package_arg.applyDeclaredKind(ctx.gpa, ctx.io, dep, .{
        // `qpk install` refuses a branch, tag or range without a lock, so it must not fetch one here.
        .allow_resolution = opts.mode != .install,
        .target_triple = triple,
        .tool_env = ctx.cli_env.toolEnv(),
        .home_env = ctx.cli_env.homeEnv(),
        .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
        .from_source = opts.from_source,
        // The install that follows asks about a new publisher; this download never does.
        .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, opts.trust_publishers, false),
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

fn cmdRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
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
        std.debug.print("qpk: dependency '{s}' not found\n", .{dep_name});
        return error.NotFound;
    };
    _ = m.removeDep(effective_name);
    const proposed = try m.serialize(allocator);
    defer allocator.free(proposed);
    const resolution = @import("resolution.zig");
    const lock_policy = lock_reader.policyFor(.remove);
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
            .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, &.{}, false),
            .explicit_global_dir = ctx.global_dir,
            .approval_remedy_global = user_scope_gdir != null,
        });
        try fetcher.checkpoint("crash:before-manifest");
        try fetcher.checkpoint("enospc:manifest-write");
    } else if (user_scope_gdir) |gdir| {
        const unlinked = try bin_links.removePackageBins(allocator, ctx.cli_env.homeEnv(), gdir, removed_kind, effective_name);
        if (unlinked > 0) {
            std.debug.print("qpk: unlinked {d} command(s) for '{s}'\n", .{ unlinked, effective_name });
        }
    }
    try gen.writeManifest(proposed);
    if (ctx.auto_global) {
        std.debug.print("qpk: no project here: removed for your user\n", .{});
    }
    if (ctx.global_dir != null) {
        std.debug.print("qpk: removed '{s}' from user packages\n", .{effective_name});
    } else {
        std.debug.print("qpk: removed '{s}' from {s}\n", .{ effective_name, manifest.MANIFEST_FILE });
    }
}

fn cmdUninstall(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdUninstallWeight(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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
                "qpk {s} --weight: '{s}' is a required (non-optional) weight in {s}; use `qpk remove {s}` or mark it `optional: true`\n",
                .{ cmd, weight_name, manifest.MANIFEST_FILE, weight_name },
            );
            return error.InvalidArgs;
        }
    }

    const lock_policy = lock_reader.policyFor(.remove);
    var lock_read = try lock_reader.readFromGenerationWithBytes(allocator, &gen, lock_policy);
    defer lock_read.deinit();
    var lock = &lock_read.lock;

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

    if (try fetcher.findRequiredWeightOwnerInModels(allocator, io, lock, weight_name)) |owner_model| {
        defer allocator.free(owner_model);
        std.debug.print(
            "qpk {s} --weight: '{s}' is a required (non-optional) weight of installed model '{s}'\n",
            .{ cmd, weight_name, owner_model },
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
        .prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, &.{}, false),
    });

    if (keep_cache) {
        std.debug.print("qpk: uninstalled weight '{s}' (kept shared-store cache; run `qpk store gc` to reclaim disk space)\n", .{weight_name});
        return;
    }

    const what = try std.fmt.allocPrint(allocator, "uninstalled weight '{s}', but older copies may still use disk space", .{weight_name});
    defer allocator.free(what);
    try fetcher.afterCommit(freeWeightSpace(ctx, weight_name, prepared_hex_opt), what, "qpk gc && qpk store gc");
}

fn freeWeightSpace(ctx: *Ctx, weight_name: []const u8, prepared_hex_opt: ?[64]u8) !void {
    const allocator = ctx.gpa;
    _ = try history.drop(allocator, ctx.io, weight_name);

    if (prepared_hex_opt) |hex| {
        const outcome = try global_store.tryReclaimSrcIfUnreferenced(allocator, ctx.cli_env.homeEnv(), &hex);
        switch (outcome) {
            .reclaimed => std.debug.print("qpk: uninstalled weight '{s}' (reclaimed shared-store entry {s})\n", .{ weight_name, hex[0..12] }),
            .still_referenced => std.debug.print("qpk: uninstalled weight '{s}' (shared-store entry {s} still referenced; kept)\n", .{ weight_name, hex[0..12] }),
            .store_busy => std.debug.print("qpk: uninstalled weight '{s}' (shared store busy; run `qpk store gc` to reclaim disk space)\n", .{weight_name}),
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
    trust_publishers: []const trust.TrustPublisherOverride = &.{},
    allow_tty_trust_prompt: bool = false,
    local_only: bool = false,
    rebuild: bool = false,
    request: ?@import("approval.zig").Request = null,
    positionals: []const []const u8 = &.{},
    source_spec: ?[]const u8 = null,
};

fn parseCliTrustPublishers(ctx: *Ctx, parsed: *const cli_args.Parsed) ![]trust.TrustPublisherOverride {
    const raw_vals = try parsed.getAllAlloc(ctx.gpa, "--trust-publisher");
    defer ctx.gpa.free(raw_vals);
    return trust.parseTrustPublisherOverridesAlloc(ctx.gpa, raw_vals) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidArgs,
    };
}

fn cmdInstall(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const trust_pubs = try parseCliTrustPublishers(ctx, parsed);
    defer trust.freeTrustOverrides(ctx.gpa, trust_pubs);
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
        .trust_publishers = trust_pubs,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .rebuild = parsed.has("--rebuild"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdLock(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const trust_pubs = try parseCliTrustPublishers(ctx, parsed);
    defer trust.freeTrustOverrides(ctx.gpa, trust_pubs);
    return runInstall(ctx, .{
        .mode = .lock,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .from_source = parsed.has("--from-source"),
        .trust_publishers = trust_pubs,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdUpdate(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const trust_pubs = try parseCliTrustPublishers(ctx, parsed);
    defer trust.freeTrustOverrides(ctx.gpa, trust_pubs);
    return runInstall(ctx, .{
        .mode = .update,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .no_build = parsed.has("--no-build"),
        .no_modify_path = parsed.has("--no-modify-path"),
        .from_source = parsed.has("--from-source"),
        .trust_publishers = trust_pubs,
        .allow_tty_trust_prompt = true,
        .local_only = parsed.has("--local"),
        .positionals = parsed.positionals.items,
    });
}

fn cmdApprove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const arg = parsed.positional(0).?;
    const is_update = parsed.has("--update");
    const trust_pubs = try parseCliTrustPublishers(ctx, parsed);
    defer trust.freeTrustOverrides(ctx.gpa, trust_pubs);
    if (is_update) {
        if (!manifest.isSafeName(arg)) {
            std.debug.print("qpk approve: invalid dependency name '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
        return runInstall(ctx, .{
            .mode = .update,
            .explicit_ep = parsed.get("--endpoint"),
            .explicit_dev = parsed.get("--device"),
            .trust_publishers = trust_pubs,
            .allow_tty_trust_prompt = true,
            .request = .{ .name = arg },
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
    const is_spec = package_arg.resolve(&m, arg) == .spec;
    return runInstallWithGen(ctx, &gen, &m, null, .{
        .mode = if (is_spec) .resolve_add else .install,
        .explicit_ep = parsed.get("--endpoint"),
        .explicit_dev = parsed.get("--device"),
        .trust_publishers = trust_pubs,
        .allow_tty_trust_prompt = true,
        .request = if (is_spec) .{ .name = "", .include_transitive = true } else .{ .name = arg },
        .positionals = if (is_spec) &.{arg} else &.{},
    });
}

fn runInstall(ctx: *Ctx, opts: InstallOptions) anyerror!void {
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
) anyerror!void {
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
            if (manifest.looksLikeShorthandSpec(arg)) return error.InvalidArgs;
        }
    }

    if (allow_builds and no_build) return error.InvalidArgs;
    if (allow_resolution and allow_builds) {
        std.debug.print("qpk: --allow-builds cannot be used with resolving commands (lock, add, update); lock first, then run `qpk install --allow-builds`\n", .{});
        return error.InvalidArgs;
    }
    if (mode == .lock and (frozen or offline or request != null)) return error.InvalidArgs;
    if (request != null and (allow_builds or frozen or offline or (has_args and mode != .resolve_add))) return error.InvalidArgs;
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
    if (locked_mode and (allow_update or has_args)) return error.InvalidArgs;
    const reader_cmd: lock_reader.Command = switch (mode) {
        .install => if (request != null) .approve else if (locked_mode) .install_locked else .install,
        .lock => .lock,
        .update => .update,
        .resolve_add => .add,
    };
    const lock_policy = lock_reader.policyFor(reader_cmd);
    var lf = try lock_reader.readFromGeneration(allocator, gen, lock_policy);
    defer lf.deinit();

    var owned_m: ?manifest.Manifest = if (preloaded_m == null) try parseManifestFromGen(allocator, gen) else null;
    defer if (owned_m) |*om| om.deinit();
    const m: *manifest.Manifest = preloaded_m orelse &owned_m.?;

    // `lock` and `update` take only names; a name that is not declared is refused below.
    const takes_specs = mode == .install or mode == .resolve_add;
    for (opts.positionals) |arg| {
        switch (package_arg.resolve(m, arg)) {
            .declared => |name| try filter_names.append(allocator, name),
            .unknown => try filter_names.append(allocator, arg),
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
    if (inline_specs.items.len > 0) {
        var names: std.StringHashMapUnmanaged(void) = .empty;
        defer names.deinit(allocator);
        for (inline_specs.items) |spec| {
            if (spec.requiresZig()) needs_zig_preflight = true;
            var dep = package_arg.parseSpec(allocator, spec, null, null, null) catch |err| {
                if (err == error.UnsupportedBackendRdna) {
                    std.debug.print("qpk install: AMD backends are excluded from this release\n", .{});
                }
                return err;
            };
            errdefer dep.deinit(allocator);
            try applyDeclaredKind(ctx, m, &dep, opts);
            if ((try names.getOrPut(allocator, dep.name)).found_existing) return error.DuplicateDependency;
            try filter_names.append(allocator, dep.name);
            if (request != null and request.?.name.len == 0) {
                approved_spec_dep_name = try allocator.dupe(u8, dep.name);
                request.?.name = approved_spec_dep_name.?;
            }
            _ = m.removeDep(dep.name);
            try m.addDep(allocator, dep);
        }
        if (request == null) {
            inline_proposed = try m.serialize(allocator);
        }
    }

    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();
    const prebuilt_host = prebuiltHostFromCtx(ctx, triple, &rc.probe.device_profile, opts.trust_publishers, opts.allow_tty_trust_prompt);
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
            if (ctx.global_dir != null) {
                short_names.printUnknownShortName(name);
            } else {
                std.debug.print("qpk: unknown dependency '{s}'\n", .{name});
            }
            return error.UnknownDependency;
        };
        if (!dep.matchesEndpoint(triple.backend)) {
            fetcher.reportUnsupportedEndpoint(dep, triple.backend);
            fetcher.reportUnsupportedEndpointHint();
            return error.UnsupportedEndpoint;
        }
    }
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(allocator, io, ctx.cli_env.homeEnv(), ctx.global_dir);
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
        const replay = try resolution.preflight(
            io,
            &lf,
            fm.section,
            m,
            triple,
            fm.expected,
            offline,
            if (offline and !opts.local_only) ctx.cli_env.homeEnv() else null,
        );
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
                    try fetcher.runtimeLibrariesForSectionCmd(allocator, manifest.STORE_DIR, fm.section, "qpk install");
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
            _ = try resolution.preflight(io, &lf, fm.section, m, triple, fm.expected, false, null);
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
    const gflag: []const u8 = if (is_user_scope) " -g" else "";
    var approval_remedy_owned: ?[]u8 = null;
    defer if (approval_remedy_owned) |r| allocator.free(r);
    if (mode == .update and filter_names.items.len == 1) {
        approval_remedy_owned = try std.fmt.allocPrint(
            allocator,
            "qpk approve{s} --update {s} && qpk update{s} {s}",
            .{ gflag, filter_names.items[0], gflag, filter_names.items[0] },
        );
    } else if (opts.source_spec) |sspec| {
        approval_remedy_owned = try std.fmt.allocPrint(
            allocator,
            "qpk approve{s} {s} && qpk install{s} {s}",
            .{ gflag, sspec, gflag, sspec },
        );
    } else if (inline_specs.items.len == 1 and opts.positionals.len == 1) {
        approval_remedy_owned = try std.fmt.allocPrint(
            allocator,
            "qpk approve{s} {s} && qpk install{s} {s}",
            .{ gflag, opts.positionals[0], gflag, opts.positionals[0] },
        );
    }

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
            .allow_resolution = allow_resolution or (resolved_weight != null and !offline),
            .run_builds = effective_run_builds and resolved_weight == null,
            .lock_only = mode == .lock,
            .report_skipped_builds = no_build and mode != .lock,
            .explicit_allow_builds = allow_builds or (locked_mode and effective_run_builds),
            .prompt_approval = mode_allows_builds and (request == null) and effective_run_builds and resolved_weight == null,
            .approval_remedy = approval_remedy_owned,
            .approval_remedy_global = is_user_scope,
            .approval_remedy_update = mode == .update,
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
            .legacy_v1 = lock_policy.legacy_v1,
            .explicit_global_dir = ctx.global_dir,
            .no_modify_path = opts.no_modify_path,
        },
    );

    if (request == null) {
        if (preloaded_proposed orelse inline_proposed) |proposed| {
            try fetcher.checkpoint("crash:before-manifest");
            try fetcher.checkpoint("enospc:manifest-write");
            try gen.writeManifest(proposed);
        }
    }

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

fn printNativeManifest(dir: []const u8) void {
    std.debug.print("qpk adapt: '{s}' already has a native '{s}'\n", .{ dir, manifest.MANIFEST_FILE });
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

    if (adapted.synthesized_yaml) |yaml_text| {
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
            // Only an overlay replaces an existing manifest.
            if (!try adapter.writeStandaloneManifest(allocator, dir, yaml_text, loaded_ov != null)) {
                printNativeManifest(dir);
                return;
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

fn cmdResolve(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const dep_opt = parsed.positional(0);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.resolve));
    defer lf.deinit();

    const target_env = ctx.cli_env.targetEnv();

    var active_endpoint_owned: ?[]u8 = null;
    defer if (active_endpoint_owned) |ae| allocator.free(ae);

    var active_os_owned: ?[]u8 = null;
    defer if (active_os_owned) |ao| allocator.free(ao);

    var resolved_opt: ?manifest.EntrypointSpec = null;
    defer if (resolved_opt) |*ep_clean| ep_clean.deinit(allocator);

    if (dep_opt) |dep_name| {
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
                                    const adapter_kind = dep_manifest.adapterKindForEntry(&lf, section_key, d, d.name);
                                    resolved_opt = dep_manifest.loadDepEntrypoint(allocator, io, d, p, triple.backend, triple.os, adapter_kind) catch |err| {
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
                        const dep_adapter_kind = dep_manifest.adapterKindForEntry(&lf, null, null, dep_name);
                        const ep_for_dep: []const u8 = if (active_endpoint_owned) |ae| ae else blk_dep_ep: {
                            var pkg_m_opt = dep_manifest.effectiveManifest(allocator, io, pkg, dep_adapter_kind) catch |err| {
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
                            break :blk_dep_ep active_endpoint_owned.?;
                        };
                        const found_ep_opt = dep_manifest.loadDepEntrypoint(allocator, io, null, pkg, ep_for_dep, active_os_owned.?, dep_adapter_kind) catch |err| {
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
            if (dep_manifest.loadDepManifestAt(allocator, io, ".")) |maybe_m| {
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
        try bc.writeYamlField(w, "", "build");
    }
    const out = try aw.toOwnedSlice();
    defer allocator.free(out);
    try std.Io.File.stdout().writeStreamingAll(io, out);
}

fn cmdInspect(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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
        var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.resolve));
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

            const adapter_kind = dep_manifest.adapterKindForEntry(&lf, section_key_opt, root_dep, dep_name);
            var pkg_m_opt = try dep_manifest.effectiveManifest(allocator, io, pkg, adapter_kind);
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

            if (try dep_manifest.loadDepEntrypoint(allocator, io, root_dep, pkg, endpoint_owned.?, active_os_owned, adapter_kind)) |ep_val| {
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
            if (try dep_manifest.loadDepManifestAt(allocator, io, ".")) |loaded| break :blk_rm loaded;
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

fn cmdVerify(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const allocator = ctx.gpa;
    const io = ctx.io;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    const resolution = @import("resolution.zig");
    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.verify));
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

    // A symlinked store always fails PathEscape. A missing store is fine only
    // when the lock has no packages (checked before the loop); with entries it
    // fails as NotInstalled.
    var opened_st = try store.Store.openOptional(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk verify: FAIL {s}: store path {s} ({s})\n", .{ manifest.STORE_DIR, issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk verify: FAIL {s}: store path {s} ({s})\n", .{ manifest.STORE_DIR, issue.reason, issue.path });
            return error.IoFailed;
        },
    };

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
        std.debug.print("qpk verify: FAIL no lock section for {s}/{s}/{s}; run `qpk lock`\n", .{
            triple.backend,
            triple.os,
            triple.arch,
        });
        return error.NoSectionForBackend;
    };

    if (active_sec.entries.items.len == 0) {
        const manifest_dep_count: usize = if (m_opt) |m| m.deps.items.len else 0;
        const allow_empty_target = resolution.allowEmptyVerifiedSection(
            active_sec.resolution != null,
            manifest_dep_count,
            ctx.global_dir != null,
        );
        if (!allow_empty_target) {
            std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
            return error.EmptyLockfile;
        }
    }

    var rec_opt: ?receipt_mod.Receipt = if (st_opt) |s|
        receipt_mod.Receipt.readOptionalFromStoreFd(allocator, s.fd) catch |err| {
            std.debug.print("qpk verify: FAIL invalid .quickpack/{s}: {s}\n", .{ receipt_mod.RECEIPT_FILE, @errorName(err) });
            return err;
        }
    else
        null;
    defer if (rec_opt) |*r| r.deinit();

    var ok: usize = 0;
    for (active_sec.entries.items) |*e| {
        const expected_hex = try manifest.validateLockedPin(e);
        const s = st_opt orelse {
            std.debug.print("qpk verify: FAIL {s}: package folder is not installed\n", .{e.name});
            return error.NotInstalled;
        };
        var opened_pkg = try s.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(allocator);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                std.debug.print("qpk verify: FAIL {s}: package folder is not installed\n", .{e.name});
                return error.NotInstalled;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk verify: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk verify: FAIL {s}: package folder {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        fetcher.assertNoGitMetadataFd(allocator, pkg.fd) catch |err| {
            if (err == fetcher.FetchError.GitMetadataPath) {
                std.debug.print("qpk verify: FAIL {s} ({s}): git metadata entry found inside installed package; reinstall with `qpk lock && qpk install`\n", .{ e.name, pkg.path });
            }
            return err;
        };
        const inputs = try resolution.checkEntryBuiltMatches(
            allocator,
            io,
            s,
            active_sec,
            if (m_opt) |*m| m else null,
            e,
            pkg,
            triple,
        );
        var digest_out = try fetcher.verifyLockedDigest(allocator, pkg, e, active_sec.key, if (rec_opt) |*r| r else null);
        defer digest_out.deinit(allocator);
        switch (digest_out) {
            .match => if (!resolution.isBuiltFrom(if (rec_opt) |*r| r else null, e, inputs)) {
                std.debug.print("qpk verify: FAIL {s} was built with another build command; run `qpk install`\n", .{e.name});
                return error.NotBuilt;
            },
            .not_built => {
                std.debug.print("qpk verify: FAIL {s} is not built; run `qpk install`\n", .{e.name});
                return error.NotBuilt;
            },
            .mismatch => |mm| {
                std.debug.print("qpk verify: FAIL {s} ({s}): expected {s}, got {s}\n", .{ e.name, pkg.path, mm.expected, mm.actual });
                return error.HashMismatch;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk verify: FAIL {s}: {s} {s}\n", .{ e.name, issue.path, issue.reason });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk verify: FAIL {s}: {s} {s}\n", .{ e.name, issue.path, issue.reason });
                return error.IoFailed;
            },
        }
        // Verify every locked patch file bit-for-bit through the single patchsrc owner.
        // Missing, unreadable, symlinked, oversize, and tampered patches all produce one
        // unified L1 diagnostic without leaking on-disk hashes or existence.
        for (e.patches.items) |lp| {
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
        std.debug.print("qpk verify: OK   {s}{s} ({s}", .{
            e.name,
            if (e.isTransitive()) " [transitive]" else "",
            expected_hex[0..@min(expected_hex.len, 16)],
        });
        if (e.patches.items.len > 0) std.debug.print(", patches={d}", .{e.patches.items.len});
        std.debug.print(")\n", .{});
        ok += 1;
    }
    try fetcher.runtimeLibrariesForSectionCmd(allocator, manifest.STORE_DIR, active_sec, "qpk verify");
    std.debug.print("qpk verify: all {d} package(s) verified bit-for-bit.\n", .{ok});
}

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
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run `qpk lock` (or pass --endpoint/--device)\n", .{
            cmd,
            triple.backend,
            triple.os,
            triple.arch,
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

fn cmdLicenses(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.licenses));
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
            std.debug.print("qpk licenses: installed store does not match quickpack.lock; no notices written — run `qpk install --frozen`\n", .{});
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
        std.debug.print("qpk licenses: FAIL (installed store does not match quickpack.lock — run `qpk install --frozen`)\n", .{});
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

fn cmdNotices(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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
    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.notices));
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
    const entries = sel.entries;

    const proj_name = if (m_opt) |*m| m.name else "quicksilver-app";
    const proj_ver: ?[]const u8 = if (m_opt) |*m| m.version else null;
    var opened_st = try store.Store.open(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => {
            std.debug.print("qpk notices: package store not installed (run `qpk install` first)\n", .{});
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
    version: ?[]u8 = null,
    package_kind: ?manifest.DepKind = null,
    tag_prefix: ?[]u8 = null,

    fn deinit(self: *PublishValidation, allocator: std.mem.Allocator) void {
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

    for (m.deps.items) |*dep| {
        if (fetcher.releaseInputError(allocator, dep)) |why| {
            std.debug.print("qpk publish: dependency '{s}' refused: {s}\n", .{ dep.name, why });
            return error.UnpinnedDependency;
        }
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

    const has_build_zig = if (source_archive_path) |arch_path| blk_sa: {
        const tool_env = tools.EnvLookup.fromEnvironMap(env_map);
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
            const remote_repo_slug = try publish_release.resolveRemoteRepoSlugAlloc(
                allocator,
                io,
                worktree_top,
                remote,
                tool_env,
            );
            defer if (remote_repo_slug) |s| allocator.free(s);
            if (remote_repo_slug) |slug| {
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
    } else try publish_gate.validateStandalonePackage(allocator, pkg_dir_h.fd, &m);

    const scan_target_dir = unpacked_archive_path orelse validate_dir;
    const sec_policy_opt: ?*const scanner.SecurityPolicy = if (m.security_policy) |*sp| sp else null;
    try fetcher.runParanoidScanWithWaivers(allocator, scan_target_dir, m.name, sec_policy_opt);
    try release_fetch.verifySourceReleaseTreeHasNoBinaries(allocator, scan_target_dir, m.name);

    const lock_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ validate_dir, manifest.LOCK_FILE });
    defer allocator.free(lock_path);
    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, lock_path, lock_reader.policyFor(.publish));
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
        try fetcher.validatePublishLockSection(allocator, &m, &lf, pub_entries);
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
    var gate = try publish_gate.publishLicenseGate(allocator, io, .{
        .project_name = m.name,
        .project_version = m.version,
        .project_dir = &proj_dir_view,
        .store_opt = pst,
        .entries = pub_entries,
        .section_key = pub_section_key,
        .policy = policy_opt,
        .mode = .publish,
    });
    defer gate.deinit();
    gate.print(.publish);
    if (gate.isBlocked()) {
        return error.LicenseCheckFailed;
    }

    const lic_s = std.mem.trim(u8, m.license orelse "", " \t\r\n");
    const pub_remote_slug = try publish_release.resolveRemoteRepoSlugAlloc(allocator, io, worktree_top, remote, tools.EnvLookup.fromEnvironMap(env_map));
    defer if (pub_remote_slug) |s| allocator.free(s);
    const is_official_repo = if (pub_remote_slug) |s| trust.isOfficialRepoSlug(s) else false;
    if (is_official_repo) {
        if (!std.mem.eql(u8, lic_s, "Apache-2.0")) {
            std.debug.print("qpk publish: package.license must be Apache-2.0 for official quicksilver-ai/* packages (found '{s}')\n", .{lic_s});
            return error.InvalidLicensePolicy;
        }
    } else if (lic_s.len == 0 or license.classifySpdx(lic_s) == .unknown_or_missing) {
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
        const iso_pkg = try std.fmt.allocPrint(allocator, "{s}/pkg", .{iso_root});
        defer allocator.free(iso_pkg);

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

    fn deinit(self: *AllPkgEntry, allocator: std.mem.Allocator) void {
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
    const tag_only = parsed.has("--tag-only");
    const assume_yes = parsed.has("--yes");
    const filter_pkg = parsed.get("--package");
    const source_archive = parsed.get("--source-archive");
    const remote = parsed.get("--remote") orelse "origin";
    const cli_sign_key = parsed.get("--sign-key");
    const no_sign = parsed.has("--no-sign");
    const register_mode = parsed.has("--register") or parsed.has("--registry-only");
    const registry_only = parsed.has("--registry-only");
    const cli_registry_url = parsed.get("--registry");
    const cli_registry_key = parsed.get("--registry-key");
    const extra_assets = try parsed.getAllAlloc(allocator, "--asset");
    defer allocator.free(extra_assets);
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
    if (!has_check and !has_apply) {
        std.debug.print("qpk publish: expected exactly one mode flag (--check or --apply)\n", .{});
        cli_args.printUsage(allocator, parsed.parent, parsed.spec);
        return error.InvalidArgs;
    }
    if (registry_only and has_check) {
        std.debug.print("qpk publish: --registry-only can only be used with --apply\n", .{});
        return error.InvalidArgs;
    }
    if (cli_registry_key != null and !register_mode) {
        std.debug.print("qpk publish: --registry-key requires --register (or --registry-only)\n", .{});
        return error.InvalidArgs;
    }
    if (source_archive != null and filter_pkg == null) {
        std.debug.print("qpk publish: --source-archive requires --package <name>\n", .{});
        return error.InvalidArgs;
    }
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
            const is_managed_name = publisher_keys.isValidKeyName(raw_k) and std.mem.indexOfScalar(u8, raw_k, '/') == null;
            if (is_managed_name) {
                effective_sign_key_owned = publisher_keys.resolveKeySpecPathAlloc(allocator, ctx.cli_env.homeEnv(), raw_k) catch |err| {
                    std.debug.print("qpk publish: cannot resolve --sign-key '{s}' ({s})\n", .{ raw_k, @errorName(err) });
                    return error.InvalidArgs;
                };
            } else {
                effective_sign_key_owned = config.expandTildeAlloc(allocator, raw_k, ctx.cli_env.homeEnv()) catch |err| {
                    std.debug.print("qpk publish: cannot resolve --sign-key '{s}' ({s})\n", .{ raw_k, @errorName(err) });
                    return error.InvalidArgs;
                };
            }
        } else if (eff_pub_cfg.sign or register_mode) {
            if (eff_pub_cfg.signing_key_expanded) |sk| {
                effective_sign_key_owned = try allocator.dupe(u8, sk);
            } else if (eff_pub_cfg.sign) {
                std.debug.print(
                    "qpk publish: publish.sign is true in config, but publish.signing_key is not set; run `qpk config set publish.signing_key <path>` or pass `--sign-key <path>` / `--no-sign`\n",
                    .{},
                );
                return error.InvalidArgs;
            }
        }
    }
    const sign_key: ?[]const u8 = effective_sign_key_owned;

    // Pre-flight registry state when `--register` / `--registry-only` is opted in (#1997).
    var reg_base_url: ?[]u8 = null;
    defer if (reg_base_url) |u| allocator.free(u);
    var reg_repo_slug: ?[]u8 = null;
    defer if (reg_repo_slug) |s| allocator.free(s);
    var reg_org_name: ?[]u8 = null;
    defer if (reg_org_name) |o| allocator.free(o);
    var reg_release_pub: ?trust.SshPublicKeyInfo = null;
    defer if (reg_release_pub) |*p| p.deinit(allocator);
    var reg_signer_key_path: ?[]u8 = null;
    defer if (reg_signer_key_path) |p| allocator.free(p);
    var reg_signer_pub: ?trust.SshPublicKeyInfo = null;
    defer if (reg_signer_pub) |*p| p.deinit(allocator);
    var reg_signer_role: registry.Role = .member;
    var reg_already_listed = false;
    var reg_org_revision: ?[]u8 = null;
    defer if (reg_org_revision) |r| allocator.free(r);

    if (register_mode) {
        const sk = sign_key orelse {
            std.debug.print(
                "qpk publish: --register requires signing; configure `qpk key select <key>` or pass `--sign-key <key>`\n",
                .{},
            );
            return error.InvalidArgs;
        };
        const raw_reg = cli_registry_url orelse ctx.cli_env.cfg.get(.qpk_registry_url);
        reg_base_url = registry.normalizeRegistryBaseUrlAlloc(allocator, raw_reg) catch |err| {
            std.debug.print("qpk publish: invalid registry URL ({s})\n", .{@errorName(err)});
            return error.InvalidArgs;
        };
        const slug = (try publish_release.resolveRemoteRepoSlugAlloc(allocator, io, wt.top, remote, ctx.cli_env.toolEnv())) orelse {
            std.debug.print("qpk publish: --register requires remote '{s}' to point to a public GitHub owner/repo\n", .{remote});
            return error.CommandFailed;
        };
        reg_repo_slug = slug;
        const parsed_slug = registry.validateRepoSlug(slug) catch {
            std.debug.print("qpk publish: invalid GitHub repository slug '{s}'\n", .{slug});
            return error.CommandFailed;
        };
        if (std.mem.eql(u8, reg_base_url.?, registry.DEFAULT_REGISTRY_URL) and !publish_release.isPublicGithubRepo(allocator, io, slug, ctx.cli_env.cfg.get(.qpk_github_api_url), ctx.cli_env.toolEnv())) {
            std.debug.print("qpk publish: registry listing requires confirmed public GitHub visibility\n", .{});
            return error.CommandFailed;
        }
        reg_org_name = try allocator.dupe(u8, parsed_slug.owner);

        // Validate release signing key (OpenSSH key required for third-party registry workflow).
        const key_fmt = try publish_release.validatePublishSigningKeyForRepo(allocator, sk, slug, false);
        if (key_fmt == .ssh) {
            reg_release_pub = trust.deriveSshPublicKeyFromSigningKeyAlloc(allocator, io, sk, ctx.cli_env.toolEnv()) catch |err| {
                std.debug.print("qpk publish: failed to extract release signing public key '{s}' ({s})\n", .{ sk, @errorName(err) });
                return error.CommandFailed;
            };
        }

        // Resolve registry signer key: explicit `--registry-key`, or reuse release SSH key.
        if (cli_registry_key) |raw_rk| {
            const rk_path = publisher_keys.resolveKeySpecPathAlloc(allocator, ctx.cli_env.homeEnv(), raw_rk) catch |err| {
                std.debug.print("qpk publish: cannot resolve --registry-key '{s}' ({s})\n", .{ raw_rk, @errorName(err) });
                return error.InvalidArgs;
            };
            errdefer allocator.free(rk_path);
            reg_signer_pub = trust.deriveSshPublicKeyFromSigningKeyAlloc(allocator, io, rk_path, ctx.cli_env.toolEnv()) catch |err| {
                std.debug.print("qpk publish: invalid --registry-key '{s}' ({s})\n", .{ raw_rk, @errorName(err) });
                return error.InvalidArgs;
            };
            reg_signer_key_path = rk_path;
        } else {
            if (reg_release_pub == null) {
                std.debug.print(
                    "qpk publish: release key '{s}' is not an OpenSSH key; pass `--registry-key <ssh-key>` for registry listing\n",
                    .{sk},
                );
                return error.InvalidArgs;
            }
            reg_signer_key_path = try allocator.dupe(u8, sk);
            reg_signer_pub = trust.deriveSshPublicKeyFromSigningKeyAlloc(allocator, io, sk, ctx.cli_env.toolEnv()) catch |err| {
                std.debug.print("qpk publish: failed to inspect registry signing key '{s}' ({s})\n", .{ sk, @errorName(err) });
                return error.CommandFailed;
            };
        }

        // Read-only pre-flight check against `GET /api/orgs` (validates org + role before any mutation).
        var org_info = registry.fetchOrg(allocator, io, reg_base_url.?, reg_org_name.?, ctx.cli_env.toolEnv()) catch |err| {
            std.debug.print("qpk publish: registry preflight failed for org '{s}' at '{s}' ({s})\n", .{
                reg_org_name.?,
                reg_base_url.?,
                @errorName(err),
            });
            return err;
        };
        defer org_info.deinit(allocator);

        const signer_fp = reg_signer_pub.?.fingerprint;
        const principal = org_info.findPrincipalByFingerprint(signer_fp) orelse {
            std.debug.print(
                "qpk publish: registry signer {s} is not enrolled in org '{s}' on {s}; enroll it or pass `--registry-key <enrolled-key>`\n",
                .{ signer_fp, org_info.id, reg_base_url.? },
            );
            return error.UnauthorizedRole;
        };
        if (!principal.role.canAddRepo()) {
            std.debug.print(
                "qpk publish: principal {s} with role '{s}' cannot add listings to org '{s}'\n",
                .{ signer_fp, principal.role.label(), org_info.id },
            );
            return error.UnauthorizedRole;
        }
        reg_signer_role = principal.role;
        reg_already_listed = org_info.hasRepo(slug);
        if (org_info.revision) |rev| reg_org_revision = try allocator.dupe(u8, rev);
    }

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
        &discovered,
        &gitlinks,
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

    // When `--package <name>` is supplied, first scan all manifests lightly to detect
    // duplicate publishable names/tags across the repo without failing on unrelated
    // packages' standalone/license validation.
    var filter_identities: std.ArrayList(publish_release.ManifestIdentity) = .empty;
    defer {
        for (filter_identities.items) |*id| id.deinit(allocator);
        filter_identities.deinit(allocator);
    }
    if (filter_pkg != null) {
        var odb_root = try publish_release.openTypedDir(allocator, inspect_root, false);
        defer odb_root.close();
        for (discovered.items) |rel| {
            const is_sub = !std.mem.eql(u8, rel, ".");
            const is_scoped = is_sub or is_monorepo;
            const ident_opt = publish_release.parseManifestIdentity(allocator, odb_root.fd, rel, is_scoped) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                had_errors = true;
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
                    had_errors = true;
                }
                if (prev.tag != null and cur.tag != null and std.mem.eql(u8, prev.tag.?, cur.tag.?)) {
                    std.debug.print("error: {s}: duplicate tag '{s}' (also in {s})\n", .{ cur.rel, cur.tag.?, prev.rel });
                    had_errors = true;
                }
            }
        }
    }

    for (discovered.items) |rel| {
        if (filter_pkg) |fp| {
            var matches_filter = false;
            for (filter_identities.items) |ident| {
                if (std.mem.eql(u8, ident.rel, rel) and std.mem.eql(u8, ident.name, fp)) {
                    matches_filter = true;
                    break;
                }
            }
            if (!matches_filter) {
                try skipped.append(allocator, try allocator.dupe(u8, rel));
                continue;
            }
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
        ) catch |err| {
            std.debug.print("error: {s}: qpk publish validation failed ({s})\n", .{ rel, @errorName(err) });
            had_errors = true;
            continue;
        };
        defer vres.deinit(allocator);

        if (!vres.publishable) {
            try skipped.append(allocator, try allocator.dupe(u8, rel));
            continue;
        }

        if (filter_pkg == null) {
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
        }

        try packages.append(allocator, .{
            .rel = try allocator.dupe(u8, rel),
            .name = try allocator.dupe(u8, vres.name),
            .tag = try allocator.dupe(u8, vres.tag.?),
            .version = try allocator.dupe(u8, vres.version.?),
            .package_kind = vres.package_kind,
            .tag_prefix = if (vres.tag_prefix) |tp| try allocator.dupe(u8, tp) else null,
        });
    }

    if (had_errors) return error.CommandFailed;
    if (packages.items.len == 0) {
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
            var has_release_pem = false;
            for (extra_assets) |spec| {
                const raw_path = if (std.mem.indexOfScalar(u8, spec, '=')) |eq| spec[0..eq] else spec;
                if (std.mem.eql(u8, std.fs.path.basename(raw_path), "release.pem")) {
                    has_release_pem = true;
                    break;
                }
            }
            _ = try publish_release.validatePublishSigningKeyForRepo(allocator, sk, check_slug, has_release_pem);
        }
    }

    if (!check_only and !tag_only) {
        if (registry_only) {
            // Safe listing-only retry: verify every existing public GitHub release before touching
            // the registry; NEVER overwrite, duplicate, or delete any GitHub release (#1997).
            for (packages.items) |p| {
                try publish_release.verifyExistingPublicRelease(
                    allocator,
                    io,
                    wt.top,
                    remote,
                    reg_repo_slug.?,
                    p.tag,
                    wt.head,
                    ctx.cli_env.toolEnv(),
                );
                try writeStdoutFmt(allocator, io, "verified existing GitHub release https://github.com/{s}/releases/tag/{s} ({s})\n", .{
                    reg_repo_slug.?,
                    p.tag,
                    wt.head,
                });
            }
            if (reg_release_pub) |rp| {
                try writeStdoutFmt(allocator, io, "release signer: {s}\n", .{rp.fingerprint});
            }
            try writeStdoutFmt(allocator, io, "registry signer: {s} (role={s})\n", .{
                reg_signer_pub.?.fingerprint,
                reg_signer_role.label(),
            });
            if (reg_already_listed) {
                try writeStdoutFmt(allocator, io, "registry: {s} already listed in org '{s}' on {s} (no-op)\n", .{
                    reg_repo_slug.?,
                    reg_org_name.?,
                    reg_base_url.?,
                });
                return;
            }
            const add_intent: registry.ActionIntent = .{
                .org = reg_org_name.?,
                .action = .add,
                .actor_fingerprint = reg_signer_pub.?.fingerprint,
                .repo = reg_repo_slug.?,
                .revision = reg_org_revision,
            };
            var cres = try registry.executeSignedAction(
                allocator,
                io,
                reg_base_url.?,
                reg_signer_key_path.?,
                &reg_signer_pub.?,
                &add_intent,
                ctx.cli_env.toolEnv(),
            );
            defer cres.deinit(allocator);
            try writeStdoutFmt(allocator, io, "registry: listed {s} in org '{s}' on {s}\n", .{
                reg_repo_slug.?,
                reg_org_name.?,
                reg_base_url.?,
            });
            return;
        }

        try publish_release.ensurePublishPreflight(
            allocator,
            io,
            wt.top,
            wt.head,
            remote,
            assume_yes,
            ctx.cli_env.toolEnv(),
        );
        if (register_mode) {
            if (reg_release_pub) |rp| {
                try writeStdoutFmt(allocator, io, "release signer: {s}\n", .{rp.fingerprint});
            }
            try writeStdoutFmt(allocator, io, "registry signer: {s} (role={s})\n", .{
                reg_signer_pub.?.fingerprint,
                reg_signer_role.label(),
            });
        }
        for (skipped.items) |s| try writeStdoutFmt(allocator, io, "skip {s} (publish: false)\n", .{s});
        var publish_failed = false;
        var published_tags: std.ArrayList([]const u8) = .empty;
        defer published_tags.deinit(allocator);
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
                .package_kind = p.package_kind,
                .tag_prefix = p.tag_prefix,
            }, .{
                .worktree_top = wt.top,
                .stage_dir = stage_dir,
                .remote = remote,
                .notify = !parsed.has("--no-notify") and cli_registry_url == null and ctx.cli_env.cfg.get(.qpk_registry_url) == null,
                .source_archive_path = staged_source_archive,
                .extra_assets = extra_assets,
                .sign_key = sign_key,
                .github_api_url = ctx.cli_env.cfg.get(.qpk_github_api_url),
                .tool_env = ctx.cli_env.toolEnv(),
            }) catch |err| {
                std.debug.print("qpk publish: package '{s}' ({s}) failed ({s})\n", .{ p.name, p.tag, @errorName(err) });
                publish_failed = true;
                continue;
            };
            try published_tags.append(allocator, p.tag);
            try writeStdoutFmt(allocator, io, "published {s} -> {s} ({d} assets{s})\n", .{
                p.tag,
                wt.head,
                outcome.asset_count,
                if (outcome.resumed_draft) ", resumed draft" else "",
            });
        }
        // Never list after a failed GitHub release.
        if (publish_failed) return error.CommandFailed;

        if (register_mode) {
            if (reg_already_listed) {
                try writeStdoutFmt(allocator, io, "registry: {s} already listed in org '{s}' on {s} (no duplicate listing needed)\n", .{
                    reg_repo_slug.?,
                    reg_org_name.?,
                    reg_base_url.?,
                });
            } else {
                const add_intent: registry.ActionIntent = .{
                    .org = reg_org_name.?,
                    .action = .add,
                    .actor_fingerprint = reg_signer_pub.?.fingerprint,
                    .repo = reg_repo_slug.?,
                    .revision = reg_org_revision,
                };
                var cres = registry.executeSignedAction(
                    allocator,
                    io,
                    reg_base_url.?,
                    reg_signer_key_path.?,
                    &reg_signer_pub.?,
                    &add_intent,
                    ctx.cli_env.toolEnv(),
                ) catch |err| {
                    std.debug.print(
                        "qpk publish: PARTIAL SUCCESS — GitHub release published, but registry listing on {s} failed ({s})\n",
                        .{ reg_base_url.?, @errorName(err) },
                    );
                    for (published_tags.items) |t| {
                        std.debug.print("  release URL: https://github.com/{s}/releases/tag/{s}\n", .{ reg_repo_slug.?, t });
                    }
                    if (cli_registry_key) |rk| {
                        std.debug.print(
                            "  safe retry (verifies release without modifying GitHub): qpk publish --apply --register --registry-only --sign-key {s} --registry-key {s}\n",
                            .{ sign_key.?, rk },
                        );
                    } else {
                        std.debug.print(
                            "  safe retry (verifies release without modifying GitHub): qpk publish --apply --register --registry-only --sign-key {s}\n",
                            .{sign_key.?},
                        );
                    }
                    return error.CommandFailed;
                };
                defer cres.deinit(allocator);
                try writeStdoutFmt(allocator, io, "registry: listed {s} in org '{s}' on {s}\n", .{
                    reg_repo_slug.?,
                    reg_org_name.?,
                    reg_base_url.?,
                });
            }
        }
        return;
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
        if (register_mode) {
            try writeStdoutFmt(allocator, io, "registry: url={s} org={s} repo={s}\n", .{
                reg_base_url.?,
                reg_org_name.?,
                reg_repo_slug.?,
            });
            if (reg_release_pub) |rp| {
                try writeStdoutFmt(allocator, io, "registry: release_signer={s}\n", .{rp.fingerprint});
            }
            try writeStdoutFmt(allocator, io, "registry: registry_signer={s} role={s}\n", .{
                reg_signer_pub.?.fingerprint,
                reg_signer_role.label(),
            });
            try writeStdoutFmt(allocator, io, "registry: listing_change={s}\n", .{
                if (reg_already_listed) "none (already listed)" else "add",
            });
        }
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

    var gen = try fetcher.openGenerationRead(allocator, io);
    defer gen.deinit();

    var m = if (ctx.global_dir != null)
        (try parseOptionalManifest(allocator, &gen)) orelse {
            std.debug.print("Global packages: none (run `qpk add -g <spec>` to install)\n", .{});
            return;
        }
    else
        try parseManifestFromGen(allocator, &gen);
    defer m.deinit();

    var rc = try target_context.resolveTargetContext(allocator, io, ctx.cli_env.targetEnv(), &m, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);
    const triple = rc.triple();

    var lf = try lock_reader.readFromGeneration(allocator, &gen, lock_reader.policyFor(.list));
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
            std.debug.print("qpk list: no lock section for {s}/{s}/{s}; run `qpk lock`\n", .{
                triple.backend,
                triple.os,
                triple.arch,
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
        if (m.build_script) |*bs| {
            var bs_aw: std.Io.Writer.Allocating = .init(allocator);
            defer bs_aw.deinit();
            try bs.writeYamlField(&bs_aw.writer, "  ", "build");
            std.debug.print("{s}", .{bs_aw.written()});
        }
        for (m.scripts.items) |s| {
            std.debug.print("  {s}: {s}\n", .{ s.name, s.cmd });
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
    try fetcher.verifyGenerationEntries(gpa, manifest.STORE_DIR, entries, target_os, &wired_kinds);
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

    var lock_read = try lock_reader.readFromGenerationWithBytes(gpa, active_view, lock_reader.policyFor(.scan));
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

fn cmdScan(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const gpa = ctx.gpa;
    const io = ctx.io;
    const targets = parsed.positionals.items;
    const explicit_ep = parsed.get("--endpoint");
    const explicit_dev = parsed.get("--device");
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
    var total_medium: usize = 0;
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
        total_medium += rep.medium_count;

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

    std.debug.print("qpk scan: {d} files ({d} bytes) -> {d} HIGH, {d} MED heuristic findings (pattern scan only; does not prove safety against obfuscated or dynamic code)\n", .{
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
    _ = parsed;
    const key_tag: []const u8 = if (release_fetch.ALLOW_TEST_RELEASE_KEY) " [test-key]" else "";
    std.debug.print("qpk {s} ({s}){s} (quickpack for Quicksilver)\n", .{
        version.VERSION,
        manifest.defaultHostRev(),
        key_tag,
    });
    try bin_links.warnIfDualInstall(ctx.gpa, ctx.cli_env.homeEnv(), ctx.cli_env.buildPath());
}

fn cmdGc(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const dry = parsed.has("--dry-run");
    const report = try history.collect(ctx.gpa, ctx.io, dry, ctx.cli_env.homeEnv(), ctx.global_dir);
    std.debug.print("qpk gc: eligible={d} removed={d} kept={d}\n", .{ report.eligible, report.removed, report.kept });
}

fn cmdRollback(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    return fetcher.rollback(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
}

fn cmdRecover(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    const recovered = try fetcher.recoverProject(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    if (recovered) {
        std.debug.print("qpk recover: recovered interrupted transaction\n", .{});
    } else {
        std.debug.print("qpk recover: no interrupted transaction found\n", .{});
    }
}

fn cmdTree(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    return graph.run(ctx.gpa, ctx.io, .tree, null, null, ctx.cli_env.targetEnv(), null);
}

fn cmdWhy(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return graph.run(ctx.gpa, ctx.io, .why, try declaredNameInProject(ctx, parsed.positional(0).?), null, ctx.cli_env.targetEnv(), null);
}

fn cmdPath(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return graph.run(ctx.gpa, ctx.io, .path, try declaredNameInProject(ctx, parsed.positional(0).?), parsed.get("--from"), ctx.cli_env.targetEnv(), ctx.global_dir);
}

fn cmdStorePath(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    const p = try global_store.storeRootPath(ctx.gpa, ctx.cli_env.homeEnv());
    defer ctx.gpa.free(p);
    try std.Io.File.stdout().writeStreamingAll(ctx.io, p);
    try std.Io.File.stdout().writeStreamingAll(ctx.io, "\n");
}

fn cmdStoreGc(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn runPatchOp(ctx: *Ctx, op: patch_command.Op, parsed: *const cli_args.Parsed) anyerror!void {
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
        const proposed = try project.serialize(ctx.gpa);
        defer ctx.gpa.free(proposed);
        try fetcher.checkpoint("enospc:manifest-write");
        try gen.writeManifestTracked(proposed, &manifest_renamed);
        try fetcher.checkpoint("fail:manifest-post-rename-sync");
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
    const user_scope_gdir = try bin_links.detectUserScopeGlobalDir(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ctx.global_dir);
    defer if (user_scope_gdir) |g| ctx.gpa.free(g);
    try home_env_mod.refuseQpkHomeAsProject(ctx.gpa, ctx.cli_env.homeEnv());
    if (user_scope_gdir == null and !try fsopen.existsNoFollowAt(ctx.gpa, fsopen.CWD, manifest.MANIFEST_FILE)) {
        std.debug.print("qpk clean: this folder has no {s}, so it is not a project; nothing was removed\n", .{manifest.MANIFEST_FILE});
        return error.NotAProject;
    }
    // The lock covers the command links too, so that they never belong to a later install (#1976).
    var proj_lock = try project_lock.acquireWrite(ctx.gpa, fsopen.CWD, fetcher.HISTORY_DIR, fetcher.HISTORY_DIR);
    defer proj_lock.release();
    if (user_scope_gdir) |gdir| {
        try bin_links.markBinsDirty(ctx.gpa, gdir);
    }
    try activation.Generation.clearProject(ctx.gpa, ctx.io, fetcher.pkg_journal_cfg);
    if (user_scope_gdir) |gdir| {
        try activation.checkpoint("pause:clean-before-links");
        const sres = try bin_links.linkAfterCommit(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), gdir, &.{}, "", true);
        if (sres.unlinked > 0) {
            std.debug.print("qpk: unlinked {d} command(s)\n", .{sres.unlinked});
        }
    }
    std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
}

fn cmdBuild(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdRun(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdConfigGet(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdConfigSet(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;
    const key_name = parsed.positional(0).?;
    const val = parsed.positional(1).?;
    config.setKey(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", scope, key_name, val, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            config.Error.UnknownConfigKey => std.debug.print("qpk config: unknown key '{s}' (supported: publish.signing_key, publish.sign)\n", .{key_name}),
            config.Error.InvalidConfigValue => std.debug.print("qpk config: invalid value '{s}' for '{s}'\n", .{ val, key_name }),
            config.Error.NotInGitRepo => std.debug.print("qpk config: --local requires running inside a git repository\n", .{}),
            config.Error.HomeNotSet => std.debug.print("qpk config: HOME is not set\n", .{}),
            else => std.debug.print("qpk config: failed to write config ({s})\n", .{@errorName(err)}),
        }
        return err;
    };
}

fn cmdConfigUnset(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdConfigList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn cmdTrustAdd(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const publisher = parsed.positional(0).?;
    const key_arg = parsed.positional(1).?;
    var res = trust.addTrustedPublisher(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), publisher, key_arg, ctx.cli_env.toolEnv()) catch |err| {
        switch (err) {
            trust.Error.OfficialPublisherReserved => std.debug.print(
                "qpk trust: 'quicksilver-ai' is reserved for official Quicksilver releases, which verify only against the compiled-in fingerprint\n",
                .{},
            ),
            trust.Error.InvalidPublisherName => std.debug.print("qpk trust: invalid publisher name '{s}' (wildcards, patterns, and whitespace are forbidden)\n", .{publisher}),
            trust.Error.SshKeygenNotFound => std.debug.print("qpk trust: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{}),
            trust.Error.InvalidSshKey => std.debug.print("qpk trust: invalid SSH public key '{s}'\n", .{key_arg}),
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

fn cmdTrustList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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
}

fn cmdTrustRemove(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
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

fn printKeyError(op: []const u8, err: publisher_keys.Error) void {
    switch (err) {
        publisher_keys.Error.InvalidKeyName => std.debug.print("qpk key {s}: invalid key name (use ASCII letters, digits, '.', '_', '-'; no path separators or .pub)\n", .{op}),
        publisher_keys.Error.KeyAlreadyExists => std.debug.print("qpk key {s}: key already exists; refusing to overwrite (use a new --name/--out or `qpk key rotate`)\n", .{op}),
        publisher_keys.Error.KeyNotFound => std.debug.print("qpk key {s}: key not found\n", .{op}),
        publisher_keys.Error.AmbiguousKey => std.debug.print("qpk key {s}: ambiguous key name (matches both managed key and file in current directory; pass an explicit path)\n", .{op}),
        publisher_keys.Error.FileAlreadyExists => std.debug.print("qpk key {s}: destination file already exists; refusing to overwrite (pass --overwrite to replace)\n", .{op}),
        publisher_keys.Error.NoSigningKeyConfigured => std.debug.print("qpk key {s}: no signing key configured; run `qpk key generate --select` or `qpk key select <key>`\n", .{op}),
        publisher_keys.Error.UnsupportedKeyFormat => std.debug.print("qpk key {s}: unsupported key format; OpenSSH Ed25519/ECDSA/RSA keys are required\n", .{op}),
        publisher_keys.Error.SshKeygenNotFound => std.debug.print("qpk key {s}: ssh-keygen (OpenSSH >= 8.2) is required; install openssh-client\n", .{op}),
        publisher_keys.Error.NotInGitRepo => std.debug.print("qpk key {s}: --local requires running inside a git repository\n", .{op}),
        publisher_keys.Error.HomeNotSet => std.debug.print("qpk key {s}: HOME is not set\n", .{op}),
        else => std.debug.print("qpk key {s}: failed ({s})\n", .{ op, @errorName(err) }),
    }
}

fn cmdKeyGenerate(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const name_opt = parsed.get("--name");
    const out_opt = parsed.get("--out");
    const do_select = parsed.has("--select");
    const enable_sign = parsed.has("--enable-sign");
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;

    var rec = publisher_keys.generateEd25519Key(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        name_opt,
        out_opt,
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("generate", err);
        return err;
    };
    defer rec.deinit(ctx.gpa);

    if (do_select) {
        var sel = publisher_keys.selectSigningKey(
            ctx.gpa,
            ctx.io,
            ctx.cli_env.homeEnv(),
            ".",
            rec.path,
            scope,
            enable_sign,
            ctx.cli_env.toolEnv(),
        ) catch |err| {
            printKeyError("generate", err);
            return err;
        };
        sel.deinit(ctx.gpa);
        rec.active_scope = scope;
    }

    try writeStdoutFmt(ctx.gpa, ctx.io, "generated {s} {s}\npath: {s}\npub:  {s}\n", .{
        rec.key_type,
        rec.fingerprint,
        rec.path,
        rec.pub_path,
    });
    if (rec.active_scope) |sc| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "selected: publish.signing_key ({s})\n", .{sc.label()});
    }
}

fn cmdKeySelect(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const spec = parsed.positional(0).?;
    const scope: config.ConfigScope = if (parsed.has("--local")) .local else .global;
    const enable_sign = parsed.has("--enable-sign");

    var rec = publisher_keys.selectSigningKey(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        ".",
        spec,
        scope,
        enable_sign,
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("select", err);
        return err;
    };
    defer rec.deinit(ctx.gpa);

    try writeStdoutFmt(ctx.gpa, ctx.io, "selected {s} {s} ({s})\npath: {s}\n", .{
        rec.key_type,
        rec.fingerprint,
        scope.label(),
        rec.path,
    });
}

fn cmdKeyList(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    _ = parsed;
    const recs = publisher_keys.listManagedKeys(ctx.gpa, ctx.io, ctx.cli_env.homeEnv(), ".", ctx.cli_env.toolEnv()) catch |err| {
        printKeyError("list", err);
        return err;
    };
    defer publisher_keys.freeKeyRecords(ctx.gpa, recs);

    if (recs.len == 0) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "(no publisher keys found; run `qpk key generate --select`)\n", .{});
        return;
    }
    for (recs) |r| {
        const mark: []const u8 = if (r.active_scope) |sc| switch (sc) {
            .local => "*[local]",
            .global => "*[global]",
        } else "-";
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\t{s}\t{s}\t{s}\t{s}\n", .{
            mark,
            r.name,
            r.key_type,
            r.fingerprint,
            r.path,
        });
    }
}

fn cmdKeyInspect(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const spec_opt = parsed.positional(0);
    var rk = publisher_keys.resolveEffectiveSigningKey(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        ".",
        spec_opt,
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("inspect", err);
        return err;
    };
    defer rk.deinit(ctx.gpa);

    try writeStdoutFmt(ctx.gpa, ctx.io, "source:      {s}\npath:        {s}\ntype:        {s}\nfingerprint: {s}\npublic_key:  {s}\n", .{
        rk.source_label,
        rk.path,
        rk.pub_info.key_type,
        rk.pub_info.fingerprint,
        rk.pub_info.canonical_line,
    });
}

fn cmdKeyExport(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const spec_opt = parsed.positional(0);
    const out_opt = parsed.get("--out");
    const overwrite = parsed.has("--overwrite");

    const pub_line = publisher_keys.exportPublicKeyAlloc(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        ".",
        spec_opt,
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("export", err);
        return err;
    };
    defer ctx.gpa.free(pub_line);

    if (out_opt) |out_path| {
        publisher_keys.writeExportedPublicKey(ctx.gpa, out_path, pub_line, overwrite) catch |err| {
            printKeyError("export", err);
            return err;
        };
        try writeStdoutFmt(ctx.gpa, ctx.io, "exported comment-free public key -> {s}\n", .{out_path});
    } else {
        try std.Io.File.stdout().writeStreamingAll(ctx.io, pub_line);
    }
}

fn cmdKeyRotate(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const name_opt = parsed.get("--name");
    const out_opt = parsed.get("--out");
    const do_select = parsed.has("--select");
    const enable_sign = parsed.has("--enable-sign");
    const select_scope: ?config.ConfigScope = if (do_select)
        (if (parsed.has("--local")) .local else .global)
    else
        null;

    var res = publisher_keys.rotateLocalKey(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        ".",
        name_opt,
        out_opt,
        select_scope,
        enable_sign,
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("rotate", err);
        return err;
    };
    defer res.deinit(ctx.gpa);

    if (res.old_fingerprint) |ofp| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "previous: {s} ({s})\n", .{ ofp, res.old_path.? });
    }
    try writeStdoutFmt(ctx.gpa, ctx.io, "new:      {s} {s}\npath:     {s}\npub:      {s}\n", .{
        res.new_key.key_type,
        res.new_key.fingerprint,
        res.new_key.path,
        res.new_key.pub_path,
    });
    if (res.selected_scope) |sc| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "selected: publish.signing_key ({s})\n", .{sc.label()});
    }
}

fn resolveRegistryBaseUrl(ctx: *Ctx, parsed: *const cli_args.Parsed) ![]u8 {
    const raw = parsed.get("--registry") orelse ctx.cli_env.cfg.get(.qpk_registry_url);
    return registry.normalizeRegistryBaseUrlAlloc(ctx.gpa, raw) catch |err| {
        std.debug.print("qpk registry: invalid registry URL ({s})\n", .{@errorName(err)});
        return err;
    };
}

fn resolvePublicKeyInputAlloc(
    ctx: *Ctx,
    raw_input: []const u8,
) !trust.SshPublicKeyInfo {
    const trimmed = std.mem.trim(u8, raw_input, " \t\r\n");
    var toks = std.mem.tokenizeAny(u8, trimmed, " \t");
    if (toks.next()) |first| {
        if (std.mem.startsWith(u8, first, "ssh-") or
            std.mem.startsWith(u8, first, "ecdsa-sha2-") or
            std.mem.startsWith(u8, first, "sk-"))
        {
            return trust.canonicalizeAndFingerprintSshPubKeyAlloc(ctx.gpa, ctx.io, trimmed, ctx.cli_env.toolEnv()) catch |err| {
                std.debug.print("qpk registry: invalid OpenSSH public key line ({s})\n", .{@errorName(err)});
                return err;
            };
        }
    }
    const path = publisher_keys.resolveKeySpecPathAlloc(ctx.gpa, ctx.cli_env.homeEnv(), raw_input) catch |err| {
        printKeyError("resolve", err);
        return err;
    };
    defer ctx.gpa.free(path);
    return trust.deriveSshPublicKeyFromSigningKeyAlloc(ctx.gpa, ctx.io, path, ctx.cli_env.toolEnv()) catch |err| {
        std.debug.print("qpk registry: failed to extract public key from '{s}' ({s})\n", .{ path, @errorName(err) });
        return err;
    };
}

fn cmdRegistryOrgs(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    const as_json = parsed.has("--json");

    const orgs = try registry.fetchOrgs(ctx.gpa, ctx.io, base_url, ctx.cli_env.toolEnv());
    defer registry.freeOrgs(ctx.gpa, orgs);

    if (as_json) {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(ctx.gpa);
        try out.append(ctx.gpa, '[');
        for (orgs, 0..) |*o, i| {
            if (i > 0) try out.append(ctx.gpa, ',');
            const item = try registry.formatOrgJsonAlloc(ctx.gpa, o);
            defer ctx.gpa.free(item);
            try out.appendSlice(ctx.gpa, item);
        }
        try out.appendSlice(ctx.gpa, "]\n");
        try std.Io.File.stdout().writeStreamingAll(ctx.io, out.items);
        return;
    }

    if (orgs.len == 0) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "(no organizations registered on {s})\n", .{base_url});
        return;
    }
    for (orgs) |o| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\trepos={d}\tprincipals={d}\n", .{
            o.id,
            o.repos.len,
            o.principals.len,
        });
    }
}

fn cmdRegistryShow(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    const as_json = parsed.has("--json");

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);

    if (as_json) {
        const js = try registry.formatOrgJsonAlloc(ctx.gpa, &org);
        defer ctx.gpa.free(js);
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\n", .{js});
        return;
    }

    try writeStdoutFmt(ctx.gpa, ctx.io, "org: {s}\n", .{org.id});
    if (org.description) |d| {
        if (d.len > 0) try writeStdoutFmt(ctx.gpa, ctx.io, "description: {s}\n", .{d});
    }
    if (org.revision) |r| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "revision: {s}\n", .{r});
    }
    try writeStdoutFmt(ctx.gpa, ctx.io, "repos ({d}):\n", .{org.repos.len});
    for (org.repos) |r| try writeStdoutFmt(ctx.gpa, ctx.io, "  {s}\n", .{r});
    try writeStdoutFmt(ctx.gpa, ctx.io, "principals ({d}):\n", .{org.principals.len});
    for (org.principals) |p| {
        try writeStdoutFmt(ctx.gpa, ctx.io, "  {s}\t{s}\t{s}\n", .{
            p.role.label(),
            p.alias orelse "-",
            p.fingerprint,
        });
    }
}

fn cmdRegistryHistory(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    const as_json = parsed.has("--json");

    const events = try registry.fetchOrgHistory(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer registry.freeHistory(ctx.gpa, events);

    if (as_json) {
        const js = try registry.formatHistoryJsonAlloc(ctx.gpa, events);
        defer ctx.gpa.free(js);
        try std.Io.File.stdout().writeStreamingAll(ctx.io, js);
        return;
    }

    if (events.len == 0) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "(no audit history for '{s}')\n", .{org_name});
        return;
    }
    for (events) |ev| {
        const subject: []const u8 = ev.repo orelse ev.target orelse ev.alias orelse "-";
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s}\t{s}\tactor={s}\tsubject={s}\n", .{
            if (ev.timestamp.len > 0) ev.timestamp else "-",
            ev.action,
            ev.actor,
            subject,
        });
    }
}

fn resolveRegistrySignerKey(ctx: *Ctx, parsed: *const cli_args.Parsed) !publisher_keys.ResolvedKey {
    return publisher_keys.resolveEffectiveSigningKey(
        ctx.gpa,
        ctx.io,
        ctx.cli_env.homeEnv(),
        ".",
        parsed.get("--key"),
        ctx.cli_env.toolEnv(),
    ) catch |err| {
        printKeyError("signer", err);
        return err;
    };
}

fn cmdRegistryRegister(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    try registry.validateOrgName(org_name);
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    try writeStdoutFmt(ctx.gpa, ctx.io, "registering org '{s}' on {s} with key {s}\n", .{
        org_name,
        base_url,
        signer.pub_info.fingerprint,
    });
    const intent: registry.ActionIntent = .{
        .org = org_name,
        .action = .register,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .public_key = signer.pub_info.canonical_line,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "registered org '{s}' (owner {s})\n", .{ org_name, signer.pub_info.fingerprint });
}

fn cmdRegistryInvite(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const pubkey_arg = parsed.positional(1).?;
    try registry.validateOrgName(org_name);
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);
    var invited = try resolvePublicKeyInputAlloc(ctx, pubkey_arg);
    defer invited.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);
    const actor_p = org.findPrincipalByFingerprint(signer.pub_info.fingerprint) orelse {
        std.debug.print("qpk registry invite: signer {s} is not enrolled in org '{s}'\n", .{ signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    };
    if (!actor_p.role.canInvite()) {
        std.debug.print("qpk registry invite: role '{s}' cannot invite principals to org '{s}' (requires owner or admin)\n", .{ actor_p.role.label(), org.id });
        return error.UnauthorizedRole;
    }

    try writeStdoutFmt(ctx.gpa, ctx.io, "inviting {s} (role=member) to org '{s}' as {s} ({s})\n", .{
        invited.fingerprint,
        org.id,
        signer.pub_info.fingerprint,
        actor_p.role.label(),
    });
    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = .invite,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .public_key = invited.canonical_line,
        .expected_new_fingerprint = invited.fingerprint,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "invited {s} as member of '{s}'\n", .{ invited.fingerprint, org.id });
}

fn runTargetedPrincipalAction(ctx: *Ctx, parsed: *const cli_args.Parsed, action: registry.Action) anyerror!void {
    const org_name = parsed.positional(0).?;
    const selector = parsed.positional(1).?;
    try registry.validateOrgName(org_name);
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);

    const actor_p = org.findPrincipalByFingerprint(signer.pub_info.fingerprint) orelse {
        std.debug.print("qpk registry {s}: signer {s} is not enrolled in org '{s}'\n", .{ action.name(), signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    };
    const target_p = registry.resolvePrincipalInOrg(&org, selector) catch |err| {
        if (err == registry.Error.PrincipalNotFound) {
            std.debug.print("qpk registry {s}: no principal matching '{s}' in org '{s}'\n", .{ action.name(), selector, org.id });
        }
        return err;
    };

    const allowed = switch (action) {
        .promote, .demote, .transfer => actor_p.role.canManageAdmins(),
        .revoke => actor_p.role.canRevokeRole(target_p.role),
        else => false,
    };
    if (!allowed) {
        std.debug.print(
            "qpk registry {s}: role '{s}' cannot perform '{s}' on {s} (role='{s}') in org '{s}'\n",
            .{ action.name(), actor_p.role.label(), action.name(), target_p.fingerprint, target_p.role.label(), org.id },
        );
        return error.UnauthorizedRole;
    }

    // Always display resolved target fingerprint before signing (binds authorization to fingerprint).
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s}: target={s} (alias={s}, role={s}) in org '{s}' signed by {s}\n", .{
        action.name(),
        target_p.fingerprint,
        target_p.alias orelse "-",
        target_p.role.label(),
        org.id,
        signer.pub_info.fingerprint,
    });

    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = action,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .target_fingerprint = target_p.fingerprint,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "{s}: completed for {s} in org '{s}'\n", .{ action.name(), target_p.fingerprint, org.id });
    if (action == .revoke) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "note: revoking registry membership does not revoke GitHub access or remove existing consumer trust pins (`qpk trust`)\n", .{});
    }
}

fn cmdRegistryPromote(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runTargetedPrincipalAction(ctx, parsed, .promote);
}

fn cmdRegistryDemote(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runTargetedPrincipalAction(ctx, parsed, .demote);
}

fn cmdRegistryRevoke(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runTargetedPrincipalAction(ctx, parsed, .revoke);
}

fn cmdRegistryTransfer(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runTargetedPrincipalAction(ctx, parsed, .transfer);
}

fn cmdRegistryRotate(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const new_key_arg = parsed.get("--new-key");
    const force_owner = parsed.has("--owner");
    try registry.validateOrgName(org_name);
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);
    const actor_p = org.findPrincipalByFingerprint(signer.pub_info.fingerprint) orelse {
        std.debug.print("qpk registry rotate: signer {s} is not enrolled in org '{s}'\n", .{ signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    };

    const is_owner_rotate = force_owner or actor_p.role == .owner;
    var new_pub: ?trust.SshPublicKeyInfo = null;
    defer if (new_pub) |*p| p.deinit(ctx.gpa);

    if (new_key_arg) |nka| {
        new_pub = try resolvePublicKeyInputAlloc(ctx, nka);
    } else {
        std.debug.print("qpk registry rotate: rotation requires `--new-key <name|path|pubkey>`\n", .{});
        return error.InvalidArgs;
    }

    if (is_owner_rotate) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "rotating owner key {s} in org '{s}' (reads updated <org>/.github qsrv.pub; preserves alias)\n", .{
            signer.pub_info.fingerprint,
            org.id,
        });
    } else {
        try writeStdoutFmt(ctx.gpa, ctx.io, "rotating key {s} -> {s} in org '{s}' (preserves alias)\n", .{
            signer.pub_info.fingerprint,
            new_pub.?.fingerprint,
            org.id,
        });
    }

    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = .rotate,
        .actor_fingerprint = signer.pub_info.fingerprint,
        // Owner rotation reads the updated qsrv.pub on the server; non-owner rotation supplies publicKey.
        .public_key = if (!is_owner_rotate) new_pub.?.canonical_line else null,
        .expected_new_fingerprint = if (new_pub) |p| p.fingerprint else null,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "rotated key in org '{s}'\n", .{org.id});
}

fn cmdRegistryAlias(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const alias_opt = parsed.positional(1);
    const clear = parsed.has("--clear");
    if (clear and alias_opt != null) {
        std.debug.print("qpk registry alias: pass either <alias> or --clear, not both\n", .{});
        return error.InvalidArgs;
    }
    if (!clear and alias_opt == null) {
        std.debug.print("qpk registry alias: expected <alias> or --clear\n", .{});
        return error.InvalidArgs;
    }
    try registry.validateOrgName(org_name);
    if (alias_opt) |al| try registry.validateAlias(al);

    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);
    if (org.findPrincipalByFingerprint(signer.pub_info.fingerprint) == null) {
        std.debug.print("qpk registry alias: signer {s} is not enrolled in org '{s}'\n", .{ signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    }

    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = .alias,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .alias = alias_opt,
        .clear_alias = clear,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    if (clear) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "cleared alias for {s} in org '{s}'\n", .{ signer.pub_info.fingerprint, org.id });
    } else {
        try writeStdoutFmt(ctx.gpa, ctx.io, "set alias '{s}' for {s} in org '{s}'\n", .{ alias_opt.?, signer.pub_info.fingerprint, org.id });
    }
}

fn runRepoListingAction(ctx: *Ctx, parsed: *const cli_args.Parsed, action: registry.Action) anyerror!void {
    const org_name = parsed.positional(0).?;
    const repo_slug = parsed.positional(1).?;
    try registry.validateOrgName(org_name);
    const parsed_repo = try registry.validateRepoSlug(repo_slug);
    if (!std.ascii.eqlIgnoreCase(parsed_repo.owner, org_name)) {
        std.debug.print("qpk registry {s}: repo '{s}' does not belong to org '{s}'\n", .{ action.name(), repo_slug, org_name });
        return error.InvalidRepoSlug;
    }

    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);
    const actor_p = org.findPrincipalByFingerprint(signer.pub_info.fingerprint) orelse {
        std.debug.print("qpk registry {s}: signer {s} is not enrolled in org '{s}'\n", .{ action.name(), signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    };
    const allowed = if (action == .add) actor_p.role.canAddRepo() else actor_p.role.canRemoveRepo();
    if (!allowed) {
        std.debug.print("qpk registry {s}: role '{s}' cannot {s} repository listings in org '{s}'\n", .{
            action.name(),
            actor_p.role.label(),
            action.name(),
            org.id,
        });
        return error.UnauthorizedRole;
    }

    if (action == .add and org.hasRepo(repo_slug)) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "{s} is already listed in org '{s}' (no-op)\n", .{ repo_slug, org.id });
        return;
    }

    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = action,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .repo = repo_slug,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    if (action == .add) {
        try writeStdoutFmt(ctx.gpa, ctx.io, "listed {s} in org '{s}'\n", .{ repo_slug, org.id });
    } else {
        try writeStdoutFmt(ctx.gpa, ctx.io, "delisted {s} from org '{s}' (GitHub repository and releases untouched)\n", .{ repo_slug, org.id });
    }
}

fn cmdRegistryAddRepo(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runRepoListingAction(ctx, parsed, .add);
}

fn cmdRegistryRemoveRepo(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    return runRepoListingAction(ctx, parsed, .remove);
}

fn cmdRegistryDescribe(ctx: *Ctx, parsed: *const cli_args.Parsed) anyerror!void {
    const org_name = parsed.positional(0).?;
    const desc = parsed.positional(1).?;
    try registry.validateOrgName(org_name);
    const base_url = try resolveRegistryBaseUrl(ctx, parsed);
    defer ctx.gpa.free(base_url);
    var signer = try resolveRegistrySignerKey(ctx, parsed);
    defer signer.deinit(ctx.gpa);

    var org = try registry.fetchOrg(ctx.gpa, ctx.io, base_url, org_name, ctx.cli_env.toolEnv());
    defer org.deinit(ctx.gpa);
    const actor_p = org.findPrincipalByFingerprint(signer.pub_info.fingerprint) orelse {
        std.debug.print("qpk registry describe: signer {s} is not enrolled in org '{s}'\n", .{ signer.pub_info.fingerprint, org.id });
        return error.UnauthorizedRole;
    };
    if (!actor_p.role.canDescribe()) {
        std.debug.print("qpk registry describe: role '{s}' cannot update org description (requires owner or admin)\n", .{actor_p.role.label()});
        return error.UnauthorizedRole;
    }

    const intent: registry.ActionIntent = .{
        .org = org.id,
        .action = .describe,
        .actor_fingerprint = signer.pub_info.fingerprint,
        .description = desc,
        .revision = org.revision,
    };
    var res = try registry.executeSignedAction(ctx.gpa, ctx.io, base_url, signer.path, &signer.pub_info, &intent, ctx.cli_env.toolEnv());
    defer res.deinit(ctx.gpa);
    try writeStdoutFmt(ctx.gpa, ctx.io, "updated description for org '{s}'\n", .{org.id});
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
        .uninstall => cmdUninstall,
        .approve => cmdApprove,
        .lock => cmdLock,
        .install => cmdInstall,
        .build => cmdBuild,
        .update => cmdUpdate,
        .adapt => cmdAdapt,
        .resolve => cmdResolve,
        .inspect => cmdInspect,
        .verify => cmdVerify,
        .scan => cmdScan,
        .licenses => cmdLicenses,
        .notices => cmdNotices,
        .publish => cmdPublish,
        .skill_print => cmdSkillPrint,
        .skill_install => cmdSkillInstall,
        .list => cmdList,
        .run => cmdRun,
        .rollback => cmdRollback,
        .recover => cmdRecover,
        .gc => cmdGc,
        .clean => cmdClean,
        .store_gc => cmdStoreGc,
        .store_path => cmdStorePath,
        .config_get => cmdConfigGet,
        .config_set => cmdConfigSet,
        .config_unset => cmdConfigUnset,
        .config_list => cmdConfigList,
        .trust_add => cmdTrustAdd,
        .trust_list => cmdTrustList,
        .trust_remove => cmdTrustRemove,
        .key_generate => cmdKeyGenerate,
        .key_select => cmdKeySelect,
        .key_list => cmdKeyList,
        .key_inspect => cmdKeyInspect,
        .key_export => cmdKeyExport,
        .key_rotate => cmdKeyRotate,
        .registry_orgs => cmdRegistryOrgs,
        .registry_show => cmdRegistryShow,
        .registry_history => cmdRegistryHistory,
        .registry_register => cmdRegistryRegister,
        .registry_invite => cmdRegistryInvite,
        .registry_promote => cmdRegistryPromote,
        .registry_demote => cmdRegistryDemote,
        .registry_revoke => cmdRegistryRevoke,
        .registry_transfer => cmdRegistryTransfer,
        .registry_rotate => cmdRegistryRotate,
        .registry_alias => cmdRegistryAlias,
        .registry_add_repo => cmdRegistryAddRepo,
        .registry_remove_repo => cmdRegistryRemoveRepo,
        .registry_describe => cmdRegistryDescribe,
        .script_shorthand => cmdRun,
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
        ctx.cli_env.cfg.get(.qpk_release_key),
        ctx.cli_env.cfg.get(.qpk_release_key_sha256),
        trust_publishers,
        allow_tty_trust_prompt,
        ctx.cli_env.homeEnv(),
    );
}

fn depRequiresZigPreflight(dep: *const manifest.DepSpec) bool {
    if (dep.build_cmd) |*bc| {
        if (bc.usesZig()) return true;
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
            const local_manifest = try fsopen.statOptional(gpa, fsopen.CWD, manifest.MANIFEST_FILE, .{
                .source = .project,
                .max_bytes = 0,
            }, .file);
            if (local_manifest == null) {
                auto_global = true;
            }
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
            const cwd_abs = try std.process.currentPathAlloc(ctx.io, gpa);
            defer gpa.free(cwd_abs);
            const abs_path = try std.fs.path.resolve(gpa, &.{ cwd_abs, path_part });
            defer gpa.free(abs_path);
            const abs_spec = try std.fmt.allocPrint(gpa, "path:{s}{s}", .{ abs_path, subdir_suffix });
            errdefer gpa.free(abs_spec);
            try rewritten_specs.append(gpa, abs_spec);
            pos.* = abs_spec;
        }
    }

    // Auto-init `$QUICKPACK_HOME/global/quickpack.yaml` when adding, installing, or approving
    // inline specs or known first-party short names.
    const auto_init = parsed.spec.id == .add or ((parsed.spec.id == .install or parsed.spec.id == .approve) and blk_in: {
        for (parsed.positionals.items) |pos| {
            if (package_arg.resolve(null, pos) == .spec) break :blk_in true;
        }
        break :blk_in false;
    });
    const gdir = try global_store.ensureGlobalProjectDir(gpa, ctx.cli_env.homeEnv(), auto_init);
    errdefer gpa.free(gdir);

    try fsopen.changeDirPath(gpa, gdir);

    // If `qpk install <unknown>` ran outside a project (or with `-g`) before any global
    // manifest exists, list available short names instead of failing with a cryptic ManifestNotFound.
    if (parsed.spec.id == .install and !auto_init and parsed.positionals.items.len > 0) {
        const has_global_manifest = try fsopen.statOptional(gpa, fsopen.CWD, manifest.MANIFEST_FILE, .{
            .source = .project,
            .max_bytes = 0,
        }, .file);
        if (has_global_manifest == null) {
            short_names.printUnknownShortName(parsed.positionals.items[0]);
            return error.UnknownDependency;
        }
    }

    ctx.global_dir = gdir;
    ctx.auto_global = auto_global;
    return gdir;
}

pub fn main(init: std.process.Init) !void {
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
    if (raw_args.len < 2) {
        cli_args.printGlobalUsage(gpa);
        return;
    }

    const cmd = raw_args[1];
    const rest = raw_args[2..];
    var ctx: Ctx = .{ .gpa = gpa, .io = io, .env = init.environ_map, .cli_env = cli_env };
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
        const handler: Handler = handlerFor(parsed.spec.id);
        handler(&ctx, &parsed) catch |err| {
            if (err == error.UnknownTargetTriple) std.process.exit(2);
            return err;
        };
        return;
    }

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
            const handler: Handler = handlerFor(parsed.spec.id);
            handler(&ctx, &parsed) catch |err| {
                if (err == error.UnknownTargetTriple) std.process.exit(2);
                return err;
            };
            return;
        }
    }

    std.debug.print("qpk: unknown command or script '{s}' (run `qpk help`)\n", .{cmd});
    return error.InvalidArgs;
}
