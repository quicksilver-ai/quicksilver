//! `qpk` — Quickpack CLI for Quicksilver (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`,
//! per-endpoint `entrypoints:`, npm-style `scripts:`, `.quickpack/` local store, `quickpack.lock`,
//! and Quicksilver toolchain updates).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const qsenv = @import("qsenv");
const approval = @import("approval.zig");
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

const version = @import("version.zig");
const SKILL_MD = @embedFile("quickpack_skill");

const USAGE =
    \\qpk (Quickpack) — Package manager, script runner & runtime updater for Quicksilver
    \\
    \\Usage:
    \\  qpk tree                                 Show locked dependency edges and local paths
    \\  qpk why <name>                           Show all parents back to the project
    \\  qpk path <name> [--from <parent>]        Print the selected local installation path
    \\  qpk patch edit <dep> <file>              Copy installed file into patches/<dep>/ for editing
    \\  qpk patch add <dep> <diff>               Register a project-relative unified diff
    \\  qpk patch list <dep>                     Show patches in application order
    \\  qpk patch remove <dep> <path>            Unregister patch, keep file. Reinstall to apply changes
    \\  qpk init [name] [--force]                Create quickpack.yaml + .quickpack/
    \\  qpk add <spec> [--name <n>] [--kind <k>] [--subdir <p>] [--version <range>] [--sha256 <hex>] [--build <cmd>] [--endpoint <ep>] [--no-install]
    \\                                           Add backend/weight/kernel/model/lib/asset & install
    \\    Specs (support monorepo `//<subdir>` and npm SemVer `@^0.2.0`, `@~1.2.3`, `@1.2.x`, `@*`):
    \\      backend:<metal|cuda>[@ref|^range]
    \\                                           Quicksilver GPU backend plugin (quickmetal, quickcuda)
    \\      hf://org/model[//subdir][@rev]       Hugging Face repo (weights)
    \\      github:owner/repo[//subdir][@ref|^range]
    \\                                           GitHub repo, monorepo subdir & SemVer range/tag (kernels/libs/backends)
    \\      git:https://host/repo.git[//subdir][@ref|^range]
    \\      git+https://host/repo.git[//subdir][@ref|^range]
    \\                                           Custom Git server (HTTPS or SSH)
    \\      https://host/file.tar.gz[//subdir][#sha256=...]
    \\                                           Direct URL asset or archive subdir
    \\      ../local-pkg | /absolute/path | file:///path | path:../local-pkg[//subdir]          Local directory or monorepo subdir package
    \\  qpk remove <name> [--endpoint <ep>] [--device <dev>] [--recipe <file>...]
    \\                                           Remove dependency from quickpack.yaml
    \\  qpk approve <name> [--endpoint <ep>] [--recipe <path>]   Grant a local permit for these exact build inputs
    \\  qpk lock [--endpoint <ep>] [--device <dev>] [--recipe <file>...]
    \\                                           Resolve manifest branches, tags & SemVer ranges once into immutable commit SHAs + digests in quickpack.lock
    \\  qpk install | i [name|spec...] [--frozen] [--offline] [--endpoint <ep>] [--device <dev>] [--recipe <file>...] [--allow-builds | --no-build]
    \\                                           Install dependencies into .quickpack/ (honoring quickpack.lock & recipes) & write quickpack.lock
    \\  qpk update [name...] [--endpoint <ep>] [--device <dev>] [--recipe <file>...] [--no-build]
    \\                                           Re-resolve highest satisfying SemVer tags (or `qpk update quicksilver`) & refresh quickpack.lock
    \\  qpk recipe inspect <file> [--endpoint <ep>] [--device <dev>]
    \\                                           Inspect an external device recipe, its target predicates, overrides, patches & host match
    \\  qpk recipe apply <file> [--endpoint <ep>] [--device <dev>] [--allow-builds | --no-build]
    \\                                           Install dependencies with an external device recipe applied from quickpack.lock (alias for `qpk install --recipe <file>`)
    \\  qpk adapt <dir> [--name <n>] [--kind <k>] [--overlay <file>] [--write]
    \\                                           Inspect a non-Quicksilver repo (Cargo/CMake/Zig/Make/HF) & print/write its synthesized quickpack.yaml
    \\  qpk resolve [dep] [--endpoint <metal|cuda|cpu>] [--device <dev>] [--recipe <file>...]
    \\                                           Resolve per-endpoint module entrypoint (library, symbol, build)
    \\  qpk verify [--recipe <file>...] [--device <dev>]
    \\                                           Verify every installed file & locked patch in .quickpack/ against quickpack.lock
    \\  qpk scan [path...]                       Paranoid static supply-chain security + license scan (default: .quickpack)
    \\  qpk licenses [--write-notices [path]]    Audit SPDX licenses & attribution across all installed packages
    \\  qpk notices [--write [path]]             Generate deterministic THIRD_PARTY_NOTICES.md attribution bundle
    \\  qpk publish --check | --apply            ODB-validate (or locally tag) all publishable packages at current worktree HEAD (never pushes)
    \\  qpk skill [print|install [--global|--local]]
    \\                                           Print or install the bundled paranoid `quickpack` agent skill
    \\  qpk list | ls | status [--endpoint <ep>] [--device <dev>] [--recipe <file>...]
    \\                                           List configured entrypoints, dependencies (subdir + SemVer + recipe + locked state), and scripts
    \\  qpk run [--recipe <file>...] [--device <dev>] [--endpoint <ep>] <script> [-- args...]
    \\                                           Run a `scripts:` entry with .quickpack, endpoint & recipe env/settings injected
    \\  qpk runtime <install|use|update|list|which|rollback> [ver] [--repo <url>] [--allow-builds]
    \\                                           Manage Quicksilver runtime versions (like nvm/volta)
    \\  qpk rollback                             Restore the previous project installation offline
    \\  qpk gc [--dry-run]                       Collect unreachable unpinned history
    \\  qpk clean                                Remove .quickpack/ local store
    \\  qpk <script> [-- args...]                Shorthand for `qpk run <script>`
    \\
;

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

const RecipeContext = struct {
    probe: recipe.OwnedHostProbe,
    applied: recipe.AppliedRecipes,
    recipe_digests: [][64]u8,

    pub fn deinit(self: *RecipeContext, allocator: std.mem.Allocator) void {
        self.probe.deinit(allocator);
        self.applied.deinit();
        allocator.free(self.recipe_digests);
    }
};

const CliEnv = struct {
    cfg: qsenv.Config,
    raw_map: *const std.process.Environ.Map,

    fn targetEnv(self: CliEnv) recipe.TargetEnv {
        return .{
            .endpoint = self.cfg.get(.endpoint),
            .device = self.cfg.get(.qpk_device),
            .device_file = self.cfg.get(.qpk_device_file),
            .recipes = self.cfg.get(.qpk_recipes),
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

    fn toolEnv(self: CliEnv) tools.EnvLookup {
        return tools.EnvLookup.fromEnvironMapWithConfig(self.raw_map, self.cfg.get(.path), self.cfg.get(.hf_token));
    }

    fn runEnv(self: CliEnv) runner.RunEnv {
        return .{
            .target = self.targetEnv(),
            .home = self.homeEnv(),
            .build_path = self.buildPath(),
        };
    }
};

fn collectAndApplyRecipes(
    allocator: std.mem.Allocator,
    io: std.Io,
    target_env: recipe.TargetEnv,
    m: *manifest.Manifest,
    cli_recipes: []const []const u8,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !RecipeContext {
    var probe = try recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_device, target_env);
    errdefer probe.deinit(allocator);

    var applied = recipe.AppliedRecipes.init(allocator);
    errdefer applied.deinit();
    try applied.applyProfile(probe.asProbe());

    var paths: std.ArrayListUnmanaged([]const u8) = .empty;
    defer paths.deinit(allocator);

    // 1. Environment variable `QPK_RECIPES` (colon or comma separated) resolved once via `qsenv`.
    if (target_env.recipes) |env_val| {
        var it = std.mem.tokenizeAny(u8, env_val, ":,");
        while (it.next()) |raw| {
            const p = std.mem.trim(u8, raw, " \t\r\n");
            if (p.len > 0) try paths.append(allocator, p);
        }
    }
    // 2. Explicit `--recipe <path>` CLI flags. Input order is ignored: the sealed fallback
    //    chain decides application order (root to winner).
    for (cli_recipes) |rp| {
        if (rp.len > 0) try paths.append(allocator, rp);
    }

    var loaded: std.ArrayListUnmanaged(recipe.Recipe) = .empty;
    defer {
        for (loaded.items) |*r| r.deinit();
        loaded.deinit(allocator);
    }
    var recipe_digests: std.ArrayListUnmanaged([64]u8) = .empty;
    errdefer recipe_digests.deinit(allocator);
    for (paths.items) |rp| {
        const res = recipe.Recipe.loadFromFileWithDigest(allocator, io, rp) catch |err| {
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
                paths.items[ri],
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

fn cmdInit(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var pkg_name_opt: ?[]const u8 = null;
    var force = false;
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--force") or std.mem.eql(u8, arg, "-f")) {
            force = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk init: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (pkg_name_opt == null) {
            pkg_name_opt = arg;
        } else {
            std.debug.print("qpk init: unexpected extra argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }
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

fn cmdAdd(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    args: []const []const u8,
) !void {
    if (args.len == 0) {
        std.debug.print("qpk add: missing package spec (e.g. backend:metal, backend:cuda, hf://org/model@main, or github:owner/repo@v1)\n", .{});
        return error.InvalidArgs;
    }
    const spec_str = args[0];
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: ?manifest.DepKind = null;
    var explicit_subdir: ?[]const u8 = null;
    var explicit_version: ?[]const u8 = null;
    var explicit_sha: ?[]const u8 = null;
    var explicit_build: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var no_install = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--name") and i + 1 < args.len) {
            i += 1;
            explicit_name = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--name=")) {
            explicit_name = args[i]["--name=".len..];
        } else if (std.mem.eql(u8, args[i], "--kind") and i + 1 < args.len) {
            i += 1;
            explicit_kind = manifest.DepKind.fromString(args[i]) orelse return error.InvalidKind;
        } else if (std.mem.startsWith(u8, args[i], "--kind=")) {
            explicit_kind = manifest.DepKind.fromString(args[i]["--kind=".len..]) orelse return error.InvalidKind;
        } else if (std.mem.eql(u8, args[i], "--subdir") and i + 1 < args.len) {
            i += 1;
            explicit_subdir = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--subdir=")) {
            explicit_subdir = args[i]["--subdir=".len..];
        } else if (std.mem.eql(u8, args[i], "--version") and i + 1 < args.len) {
            i += 1;
            explicit_version = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--version=")) {
            explicit_version = args[i]["--version=".len..];
        } else if (std.mem.eql(u8, args[i], "--sha256") and i + 1 < args.len) {
            i += 1;
            explicit_sha = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--sha256=")) {
            explicit_sha = args[i]["--sha256=".len..];
        } else if (std.mem.eql(u8, args[i], "--build") and i + 1 < args.len) {
            i += 1;
            explicit_build = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--build=")) {
            explicit_build = args[i]["--build=".len..];
        } else if (std.mem.eql(u8, args[i], "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, args[i], "--endpoint=")) {
            explicit_ep = args[i]["--endpoint=".len..];
        } else if (std.mem.eql(u8, args[i], "--no-install")) {
            no_install = true;
        } else return error.InvalidArgs;
    }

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
    const install_args: []const []const u8 = if (explicit_ep) |ep| &.{ "--endpoint", ep, dep_name } else &.{dep_name};
    try saveAndInstall(allocator, io, cli_env, &m, if (no_install) null else install_args, .resolve_add);
    std.debug.print("qpk: added '{s}' to {s}\n", .{ dep_name, manifest.MANIFEST_FILE });

}

fn saveAndInstall(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    m: *const manifest.Manifest,
    args: ?[]const []const u8,
    mode: InstallMode,
) !void {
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
    if (args) |install_args| try cmdInstallWithMode(allocator, io, cli_env, install_args, mode);
}

fn cmdRemove(allocator: std.mem.Allocator, io: std.Io, cli_env: CliEnv, args: []const []const u8) !void {
    var target_name: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--recipe")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            try cli_recipes.append(allocator, args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            explicit_dev = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--endpoint")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            explicit_ep = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk remove: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (target_name == null) {
            target_name = arg;
        } else {
            std.debug.print("qpk remove: unexpected extra argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }
    const dep_name = target_name orelse return error.InvalidArgs;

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
    if (lock.findEntry(dep_name) != null) {
        const tenv = cli_env.targetEnv();
        var rc = try collectAndApplyRecipes(allocator, io, tenv, &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(allocator);
        const env_recipes = cli_env.targetEnv().recipes orelse "";
        const recipe_dirs = try patchsrc.collectRecipeDirs(allocator, io, env_recipes, cli_recipes.items);
        defer patchsrc.freeRecipeDirs(allocator, recipe_dirs);
        const inputs = try resolution.prepareWithRecipeDigests(&m, rc.recipe_digests, recipe_dirs);
        _ = try fetcher.installTransactional(allocator, io, &m, &lock, &.{}, rc.probe.endpoint, .{
            .remove_root = dep_name,
            .device = rc.probe.device,
            .expected_epoch = observed_epoch,
            .recipe_digest = inputs,
            .recipe_dirs = recipe_dirs,
            .tool_env = cli_env.toolEnv(),
            .home_env = cli_env.homeEnv(),
            .build_path = cli_env.buildPath(),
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

fn cmdInstall(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    raw_args: []const []const u8,
) !void {
    return cmdInstallWithMode(allocator, io, cli_env, raw_args, .install);
}

fn cmdInstallWithMode(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    raw_args: []const []const u8,
    mode: InstallMode,
) anyerror!void {
    const allow_update = mode == .update;
    const allow_resolution = mode != .install;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    const resolution = @import("resolution.zig");
    var frozen = false;
    var offline = false;
    var no_build = false;
    var allow_builds = false;
    var request: ?@import("approval.zig").Request = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);
    var filter_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer filter_names.deinit(allocator);
    var inline_specs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer inline_specs.deinit(allocator);

    var ai: usize = 0;
    while (ai < raw_args.len) : (ai += 1) {
        const arg = raw_args[ai];
        if (std.mem.eql(u8, arg, "--endpoint")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            explicit_ep = raw_args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            explicit_dev = raw_args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (ai + 1 >= raw_args.len) return error.InvalidArgs;
            ai += 1;
            try cli_recipes.append(allocator, raw_args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        } else if (std.mem.eql(u8, arg, "--no-build")) {
            no_build = true;
        } else if (std.mem.eql(u8, arg, "--approve-build")) {
            ai += 1;
            if (request != null or ai >= raw_args.len or !manifest.isSafeName(raw_args[ai])) return error.InvalidArgs;
            request = .{ .name = raw_args[ai] };
        } else if (std.mem.eql(u8, arg, "--allow-builds")) {
            allow_builds = true;
        } else if (std.mem.eql(u8, arg, "--frozen")) {
            frozen = true;
        } else if (std.mem.eql(u8, arg, "--offline")) {
            offline = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.InvalidArgs;
        } else if (!allow_update and manifest.looksLikeShorthandSpec(arg)) {
            try inline_specs.append(allocator, arg);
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
        if (explicit_ep) |ep| try filter_names.appendSlice(allocator, &.{ "--endpoint", ep });
        if (explicit_dev) |dev| try filter_names.appendSlice(allocator, &.{ "--device", dev });
        for (cli_recipes.items) |recipe_path| try filter_names.appendSlice(allocator, &.{ "--recipe", recipe_path });
        if (allow_builds) try filter_names.append(allocator, "--allow-builds");
        if (no_build) try filter_names.append(allocator, "--no-build");
        return saveAndInstall(allocator, io, cli_env, &m, filter_names.items, mode);
    }

    const tenv = cli_env.targetEnv();
    var rc = try collectAndApplyRecipes(allocator, io, tenv, &m, cli_recipes.items, explicit_ep, explicit_dev);
    defer rc.deinit(allocator);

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
    const env_recipes = cli_env.targetEnv().recipes orelse "";
    const recipe_dirs = try patchsrc.collectRecipeDirs(allocator, io, env_recipes, cli_recipes.items);
    defer patchsrc.freeRecipeDirs(allocator, recipe_dirs);
    var inputs: [32]u8 = undefined;
    var expected_fingerprint: ?[64]u8 = null;
    var sort_lists = true;
    if (locked_mode) {
        const fm = try resolution.checkFingerprintWithRecipeDigests(
            &lf,
            &m,
            rc.probe.endpoint,
            rc.probe.device,
            allow_builds,
            rc.recipe_digests,
            recipe_dirs,
            "qpk",
        );
        inputs = fm.inputs;
        sort_lists = fm.sort_lists;
        switch (try resolution.preflight(io, &lf, &m, rc.probe.endpoint, fm.expected, offline, recipe_dirs)) {
            .warm => {
                try fetcher.runtimeLibraries(allocator, manifest.STORE_DIR, &lf, null);
                std.debug.print("qpk: verified {d} locked packages from local store\n", .{lf.entries.items.len});
                return;
            },
            .stage => {
                if (offline) return error.StoreMiss;
                expected_fingerprint = fm.expected;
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
            .recipe_digest = inputs,
            .expected_fingerprint = expected_fingerprint,
            .expected_epoch = observed_epoch,
            .sort_lists = sort_lists,
            .recipe_env = if (rc.applied.env.count() > 0) &rc.applied.env else null,
            .recipe_dirs = recipe_dirs,
            .tool_env = cli_env.toolEnv(),
            .home_env = cli_env.homeEnv(),
            .build_path = cli_env.buildPath(),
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

fn cmdAdapt(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
) !void {
    var target_dir: ?[]const u8 = null;
    var explicit_name: ?[]const u8 = null;
    var explicit_kind: manifest.DepKind = .lib;
    var overlay_path: ?[]const u8 = null;
    var write_manifest = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write")) {
            write_manifest = true;
        } else if (std.mem.eql(u8, arg, "--name") and i + 1 < args.len) {
            i += 1;
            explicit_name = args[i];
        } else if (std.mem.startsWith(u8, arg, "--name=")) {
            explicit_name = arg["--name=".len..];
        } else if (std.mem.eql(u8, arg, "--kind") and i + 1 < args.len) {
            i += 1;
            explicit_kind = manifest.DepKind.fromString(args[i]) orelse return error.InvalidKind;
        } else if (std.mem.startsWith(u8, arg, "--kind=")) {
            explicit_kind = manifest.DepKind.fromString(arg["--kind=".len..]) orelse return error.InvalidKind;
        } else if (std.mem.eql(u8, arg, "--overlay") and i + 1 < args.len) {
            i += 1;
            overlay_path = args[i];
        } else if (std.mem.startsWith(u8, arg, "--overlay=")) {
            overlay_path = arg["--overlay=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk adapt: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else if (target_dir == null) {
            target_dir = arg;
        } else {
            std.debug.print("qpk adapt: unexpected argument '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    const dir = target_dir orelse ".";
    var loaded_ov: ?adapter.AdapterOverlay = null;
    defer if (loaded_ov) |*ov| ov.deinit(allocator);
    if (overlay_path) |op| {
        loaded_ov = try adapter.AdapterOverlay.loadRecipeFile(allocator, io, op);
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

fn cmdResolve(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    args: []const []const u8,
) !void {
    var dep_opt: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--endpoint")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --endpoint requires a value\n", .{});
                std.process.exit(1);
            }
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --device requires a value\n", .{});
                std.process.exit(1);
            }
            i += 1;
            explicit_dev = args[i];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (i + 1 >= args.len) {
                std.debug.print("qpk resolve: --recipe requires a path\n", .{});
                std.process.exit(1);
            }
            i += 1;
            try cli_recipes.append(allocator, args[i]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk resolve: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else if (dep_opt == null) {
            dep_opt = arg;
        } else {
            std.debug.print("qpk resolve: unexpected argument '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    const tenv = cli_env.targetEnv();
    var probe = recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_dev, tenv) catch {
        std.debug.print("qpk resolve: invalid endpoint or device profile\n", .{});
        std.process.exit(1);
    };
    defer probe.deinit(allocator);
    const active_endpoint = probe.endpoint;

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
            var rc = try collectAndApplyRecipes(allocator, io, tenv, &root_m, cli_recipes.items, explicit_ep, explicit_dev);
            defer rc.deinit(allocator);
            if (root_m.findDepConst(dep_name)) |d| {
                found_via_manifest = true;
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
                    if (try dep_manifest.loadDepEntrypoint(allocator, io, null, &pkg, active_endpoint)) |found_ep| {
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
            break :blk_rm try readManifest(allocator, io);
        };
        defer m.deinit();
        var rc = try collectAndApplyRecipes(allocator, io, tenv, &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(allocator);
        if (m.resolveEntrypoint(rc.probe.endpoint)) |root_ep| {
            resolved_opt = try root_ep.clone(allocator);
        }
    }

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

fn cmdVerify(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    args: []const []const u8,
) !void {
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--recipe")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            try cli_recipes.append(allocator, args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            explicit_dev = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--endpoint")) {
            if (ai + 1 >= args.len) return error.InvalidArgs;
            ai += 1;
            explicit_ep = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else {
            std.debug.print("qpk verify: unknown option or argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    const resolution = @import("resolution.zig");
    var lf = try resolution.loadReader(allocator, io, manifest.LOCK_FILE, "qpk verify", false, " (run `qpk install` first)");
    defer lf.deinit();
    if (lf.isLegacy()) {
        std.debug.print("qpk verify: legacy v{d} lockfile; run `qpk lock` to migrate\n", .{lf.legacy_version.?});
        return error.LegacyLockfile;
    }

    if (lf.entries.items.len == 0) {
        std.debug.print("qpk verify: FAIL '{s}' has no locked packages\n", .{manifest.LOCK_FILE});
        return error.EmptyLockfile;
    }

    const tenv = cli_env.targetEnv();
    const env_recipes = tenv.recipes orelse "";
    const recipe_dirs = try patchsrc.collectRecipeDirs(allocator, io, env_recipes, cli_recipes.items);
    defer patchsrc.freeRecipeDirs(allocator, recipe_dirs);

    if (explicit_ep != null or explicit_dev != null or cli_recipes.items.len > 0 or resolution.hasEnvTargetOrRecipes(tenv)) {
        var m = try readManifest(allocator, io);
        defer m.deinit();
        var rc = try collectAndApplyRecipes(allocator, io, tenv, &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(allocator);
        _ = try resolution.checkFingerprintWithRecipeDigests(
            &lf,
            &m,
            rc.probe.endpoint,
            rc.probe.device,
            null,
            rc.recipe_digests,
            recipe_dirs,
            "qpk verify",
        );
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
    for (lf.entries.items) |*e| {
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
    try fetcher.runtimeLibraries(allocator, manifest.STORE_DIR, &lf, null);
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

fn cmdRecipe(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    args: []const []const u8,
) !void {
    if (args.len < 2) {
        std.debug.print("qpk recipe: expected `qpk recipe inspect <file> [--endpoint <ep>] [--device <dev|quickdevice.yaml>]` or `qpk recipe apply <file> [...]`\n", .{});
        return error.InvalidArgs;
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "apply")) {
        const recipe_file = args[1];
        var fwd: std.ArrayListUnmanaged([]const u8) = .empty;
        defer fwd.deinit(allocator);
        try fwd.append(allocator, "--recipe");
        try fwd.append(allocator, recipe_file);
        for (args[2..]) |a| try fwd.append(allocator, a);
        try cmdInstallWithMode(allocator, io, cli_env, fwd.items, .install);
        return;
    }
    if (!std.mem.eql(u8, sub, "inspect")) {
        std.debug.print("qpk recipe: unknown subcommand '{s}' (expected inspect|apply)\n", .{sub});
        return error.InvalidArgs;
    }

    var file_opt: ?[]const u8 = null;
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_ep = args[i];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device") and i + 1 < args.len) {
            i += 1;
            explicit_dev = args[i];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("qpk recipe inspect: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (file_opt == null) {
            file_opt = arg;
        } else {
            return error.InvalidArgs;
        }
    }

    const recipe_path = file_opt orelse return error.InvalidArgs;
    var r = recipe.Recipe.loadFromFile(allocator, io, recipe_path) catch |err| {
        if (err == error.MissingTarget) {
            std.debug.print("qpk recipe inspect: failed to load recipe '{s}': MissingTarget (no target: section; inline target maps are not supported)\n", .{recipe_path});
        }
        return err;
    };
    defer r.deinit();

    var probe = try recipe.detectHostProbeWithIoAlloc(allocator, io, explicit_ep, explicit_dev, cli_env.targetEnv());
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

fn printTransitiveTree(
    lf: *const manifest.Lockfile,
    parent_name: []const u8,
    depth: usize,
    ancestors: *[32][]const u8,
    anc_len: usize,
) void {
    if (depth >= 16 or anc_len >= ancestors.len) return;
    for (lf.entries.items) |*le| {
        if (!le.hasRequester(parent_name)) continue;

        var pad: usize = 0;
        while (pad <= depth) : (pad += 1) {
            std.debug.print("  ", .{});
        }
        std.debug.print("└─ [{s}] {s} ({s}", .{ le.kind.sectionPrefix(), le.name, le.source.asString() });
        if (le.subdir) |sd| {
            std.debug.print(", subdir={s}", .{sd});
        }
        if (le.displayVersionAlloc(lf.allocator, null) catch null) |lv| {
            defer lf.allocator.free(lv);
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
        const rel_path = store.lockInstallPath(lf.allocator, le.kind, le.name) catch return;
        defer lf.allocator.free(rel_path);
        std.debug.print(") -> {s}\n", .{rel_path});

        ancestors[anc_len] = le.name;
        printTransitiveTree(lf, le.name, depth + 1, ancestors, anc_len + 1);
    }
}

fn cmdLicenses(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var write_notices = false;
    var notices_path: []const u8 = "THIRD_PARTY_NOTICES.md";

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write-notices")) {
            write_notices = true;
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                i += 1;
                notices_path = args[i];
            }
        } else if (std.mem.startsWith(u8, arg, "--write-notices=")) {
            write_notices = true;
            notices_path = arg["--write-notices=".len..];
        }
    }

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

    std.debug.print("License Compliance & Attribution Audit ({d} locked package(s)):\n", .{lf.entries.items.len});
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
    for (lf.entries.items) |*e| {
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
        const spdx = rep.primary_license orelse (e.license orelse "MISSING");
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
        const notices_md = try lf.generateNotices(allocator, io, st, proj_name, proj_ver);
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

fn cmdNotices(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var write_file = false;
    var out_path: []const u8 = "THIRD_PARTY_NOTICES.md";

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--write")) {
            write_file = true;
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                i += 1;
                out_path = args[i];
            }
        } else if (std.mem.startsWith(u8, arg, "--write=")) {
            write_file = true;
            out_path = arg["--write=".len..];
        }
    }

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
    const notices_md = try lf.generateNotices(allocator, io, &st, proj_name, proj_ver);
    defer allocator.free(notices_md);

    if (write_file) {
        try fetcher.writeNoticesFile(allocator, out_path, notices_md);
        std.debug.print("qpk notices: wrote '{s}' ({d} package(s))\n", .{ out_path, lf.entries.items.len });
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
    if (pst == null and lf.entries.items.len > 0) {
        std.debug.print("qpk publish: package store not installed\n", .{});
        return error.NotInstalled;
    }

    for (lf.entries.items) |*e| {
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

fn cmdPublish(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    if (args.len != 1) {
        std.debug.print("qpk publish: expected exactly one mode flag (--check or --apply)\n", .{});
        return error.InvalidArgs;
    }
    const check_only = if (std.mem.eql(u8, args[0], "--check"))
        true
    else if (std.mem.eql(u8, args[0], "--apply"))
        false
    else {
        std.debug.print("qpk publish: unknown option '{s}' (expected --check or --apply)\n", .{args[0]});
        return error.InvalidArgs;
    };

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

fn cmdList(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_env: CliEnv,
    args: []const []const u8,
) !void {
    var explicit_ep: ?[]const u8 = null;
    var explicit_dev: ?[]const u8 = null;
    var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cli_recipes.deinit(allocator);

    var ai: usize = 0;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--endpoint") and ai + 1 < args.len) {
            ai += 1;
            explicit_ep = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--endpoint=")) {
            explicit_ep = arg["--endpoint=".len..];
        } else if (std.mem.eql(u8, arg, "--device") and ai + 1 < args.len) {
            ai += 1;
            explicit_dev = args[ai];
        } else if (std.mem.startsWith(u8, arg, "--device=")) {
            explicit_dev = arg["--device=".len..];
        } else if (std.mem.eql(u8, arg, "--recipe") and ai + 1 < args.len) {
            ai += 1;
            try cli_recipes.append(allocator, args[ai]);
        } else if (std.mem.startsWith(u8, arg, "--recipe=")) {
            try cli_recipes.append(allocator, arg["--recipe=".len..]);
        }
    }

    var lease = try fetcher.openReaderLease(allocator, io);
    defer lease.deinit();

    var m = try readManifest(allocator, io);
    defer m.deinit();

    var rc = try collectAndApplyRecipes(allocator, io, cli_env.targetEnv(), &m, cli_recipes.items, explicit_ep, explicit_dev);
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
    std.debug.print("Dependencies ({d}):\n", .{m.deps.items.len});
    for (m.deps.items) |d| {
        const rel = try store.lockInstallPath(allocator, d.kind, d.name);
        defer allocator.free(rel);
        const lock_ent = lf.findEntry(d.name);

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
            if (le.license) |lic| {
                std.debug.print(", license={s}", .{lic});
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
        printTransitiveTree(&lf, d.name, 1, &ancestors, 2);
    }
    if (m.scripts.items.len > 0) {
        std.debug.print("Scripts ({d}):\n", .{m.scripts.items.len});
        for (m.scripts.items) |s| {
            std.debug.print("  {s}: {s}\n", .{ s.name, s.cmd });
        }
    }
}

fn cmdRuntime(allocator: std.mem.Allocator, io: std.Io, cli_env: CliEnv, args: []const []const u8) !void {
    const home_env = cli_env.homeEnv();
    const build_path = cli_env.buildPath();
    if (args.len == 0 or std.mem.eql(u8, args[0], "list") or std.mem.eql(u8, args[0], "ls")) {
        try runtime_mod.listVersions(allocator, home_env);
        return;
    }
    const sub = args[0];
    if (std.mem.eql(u8, sub, "rollback")) {
        if (args.len != 2) return error.InvalidArgs;
        return runtime_mod.rollbackVersion(allocator, io, home_env, args[1]);
    }
    if (std.mem.eql(u8, sub, "which")) {
        const cur = try runtime_mod.activeRuntimeDir(allocator, home_env);
        defer allocator.free(cur);
        std.debug.print("{s}\n", .{cur});
        return;
    }
    if (std.mem.eql(u8, sub, "use")) {
        if (args.len < 2) return error.InvalidArgs;
        try runtime_mod.useVersion(allocator, io, home_env, args[1]);
        return;
    }
    if (std.mem.eql(u8, sub, "approve")) {
        var ver: []const u8 = "main";
        var repo: []const u8 = manifest.DEFAULT_QS_REPO;
        var commit_sha: ?[]const u8 = null;
        var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
        defer if (m_opt) |*m| m.deinit();
        if (m_opt) |m| {
            if (m.toolchain) |tc| {
                ver = tc.quicksilver;
                repo = tc.repo;
            }
        }
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo")) {
                if (i + 1 >= args.len) return error.InvalidArgs;
                i += 1;
                repo = args[i];
            } else if (std.mem.startsWith(u8, args[i], "--repo=")) {
                repo = args[i]["--repo=".len..];
            } else if (std.mem.eql(u8, args[i], "--commit")) {
                if (i + 1 >= args.len) return error.InvalidArgs;
                i += 1;
                commit_sha = args[i];
            } else if (std.mem.startsWith(u8, args[i], "--commit=")) {
                commit_sha = args[i]["--commit=".len..];
            } else if (args[i].len > 0 and args[i][0] == '-') {
                return error.InvalidArgs;
            } else {
                ver = args[i];
            }
        }
        const sha = commit_sha orelse {
            std.debug.print("qpk runtime approve: --commit <40-char-sha> is required\n", .{});
            return error.InvalidCommitPin;
        };
        try runtime_mod.approveVersion(allocator, io, home_env, build_path, ver, repo, sha);
        return;
    }
    if (std.mem.eql(u8, sub, "install") or std.mem.eql(u8, sub, "update")) {
        var approved = false;
        var ver: []const u8 = "main";
        var repo: []const u8 = manifest.DEFAULT_QS_REPO;
        var expected_commit: ?[]const u8 = null;
        var m_opt: ?manifest.Manifest = readManifest(allocator, io) catch null;
        defer if (m_opt) |*m| m.deinit();
        if (m_opt) |m| {
            if (m.toolchain) |tc| {
                ver = tc.quicksilver;
                repo = tc.repo;
            }
        }
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--repo")) {
                if (i + 1 >= args.len) return error.InvalidArgs;
                i += 1;
                repo = args[i];
            } else if (std.mem.startsWith(u8, args[i], "--repo=")) {
                repo = args[i]["--repo=".len..];
            } else if (std.mem.eql(u8, args[i], "--commit")) {
                if (i + 1 >= args.len) return error.InvalidArgs;
                i += 1;
                expected_commit = args[i];
            } else if (std.mem.startsWith(u8, args[i], "--commit=")) {
                expected_commit = args[i]["--commit=".len..];
            } else if (std.mem.eql(u8, args[i], "--allow-builds")) {
                approved = true;
            } else if (args[i].len > 0 and args[i][0] == '-') {
                return error.InvalidArgs;
            } else {
                ver = args[i];
            }
        }
        if (!approved) {
            std.debug.print("Runtime compilation requires --allow-builds and a commit-bound approval (--commit <sha> or `qpk runtime approve <version> --commit <sha>`).\n", .{});
            return error.BuildApprovalRequired;
        }
        const installed_dir = try runtime_mod.installVersion(allocator, io, home_env, build_path, ver, repo, expected_commit, cli_env.toolEnv());
        allocator.free(installed_dir);
        try runtime_mod.useVersion(allocator, io, home_env, ver);
        return;
    }
    std.debug.print("qpk runtime: unknown subcommand '{s}' (expected approve|install|use|update|list|which|rollback)\n", .{sub});
    return error.InvalidArgs;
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
    lf: *const manifest.Lockfile,
    trusted_files: *std.StringHashMapUnmanaged(void),
) !void {
    const wired_kinds = [_]manifest.DepKind{ .backend, .kernel };
    try fetcher.verifyGenerationKinds(gpa, manifest.STORE_DIR, lf, &wired_kinds);
    try fetcher.verifyRuntimeLibrariesTrusted(gpa, store_root_path, lf, trusted_files);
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
    if (lf.entries.items.len == 0) {
        std.debug.print("qpk scan: store has no wired libraries\n", .{});
        return out;
    }

    const verify_ok = blk_v: {
        verifyStoreTrusted(gpa, store_root_path, lf, &out.trusted_files) catch |err| {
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

fn cmdScan(gpa: std.mem.Allocator, io: std.Io, rest: []const []const u8) !void {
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
    if (rest.len == 0) {
        try resolved_targets.append(gpa, try resolveScanTarget(gpa, cwd_real, store_root_path));
    } else {
        for (rest) |arg| {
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
            var st = store.Store.open(gpa, ".", .live) catch |err| switch (err) {
                error.NotInstalled => {
                    if (lf.entries.items.len > 0) {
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
            for (lf.entries.items) |*le| {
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

    const args = arg_list.items;
    if (args.len < 2) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        std.debug.print("qpk {s} (quickpack for Quicksilver)\n", .{version.VERSION});
        return;
    }
    if (std.mem.eql(u8, cmd, "init")) {
        try cmdInit(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "add")) {
        try cmdAdd(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "gc")) {
        const dry = rest.len == 1 and std.mem.eql(u8, rest[0], "--dry-run");
        if (!dry and rest.len != 0) return error.InvalidArgs;
        const report = try @import("gc.zig").collect(gpa, io, dry);
        std.debug.print("qpk gc: eligible={d} removed={d} kept={d}\n", .{ report.eligible, report.removed, report.kept });
        return;
    }
    if (std.mem.eql(u8, cmd, "rollback")) {
        if (rest.len != 0) return error.InvalidArgs;
        return fetcher.rollback(gpa, io);
    }
    if (std.mem.eql(u8, cmd, "tree") or std.mem.eql(u8, cmd, "why") or std.mem.eql(u8, cmd, "path")) {
        return @import("graph.zig").run(gpa, io, cmd, rest);
    }
    if (std.mem.eql(u8, cmd, "patch")) {
        var project = try readManifest(gpa, io);
        defer project.deinit();
        if (try @import("patch_command.zig").run(gpa, io, &project, rest)) {
            try writeManifest(gpa, io, &project);
            std.debug.print("Updated quickpack.yaml. Reinstall {s} to refresh quickpack.lock.\n", .{rest[1]});
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "remove") or std.mem.eql(u8, cmd, "rm")) {
        try cmdRemove(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "approve")) {
        if (rest.len == 0) return error.InvalidArgs;
        const forwarded = try gpa.alloc([]const u8, rest.len + 1);
        defer gpa.free(forwarded);
        forwarded[0] = "--approve-build";
        @memcpy(forwarded[1..], rest);
        return cmdInstallWithMode(gpa, io, cli_env, forwarded, .install);
    }
    if (std.mem.eql(u8, cmd, "lock")) {
        try cmdInstallWithMode(gpa, io, cli_env, rest, .lock);
        return;
    }
    if (std.mem.eql(u8, cmd, "install") or std.mem.eql(u8, cmd, "i")) {
        try cmdInstall(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "update")) {
        if (rest.len > 0 and std.mem.eql(u8, rest[0], "quicksilver")) {
            const forwarded = try gpa.alloc([]const u8, rest.len);
            defer gpa.free(forwarded);
            forwarded[0] = "update";
            @memcpy(forwarded[1..], rest[1..]);
            try cmdRuntime(gpa, io, cli_env, forwarded);
            return;
        }
        try cmdInstallWithMode(gpa, io, cli_env, rest, .update);
        return;
    }
    if (std.mem.eql(u8, cmd, "recipe")) {
        try cmdRecipe(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "adapt")) {
        try cmdAdapt(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "resolve")) {
        try cmdResolve(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "verify")) {
        try cmdVerify(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "licenses")) {
        try cmdLicenses(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "notices")) {
        try cmdNotices(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "publish")) {
        try cmdPublish(gpa, io, init.environ_map, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "scan")) {
        try cmdScan(gpa, io, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "skill")) {
        if (rest.len == 0 or std.mem.eql(u8, rest[0], "print")) {
            if (rest.len > 1) {
                std.debug.print("qpk skill print: unexpected argument '{s}'\n", .{rest[1]});
                std.process.exit(1);
            }
            try std.Io.File.stdout().writeStreamingAll(io, SKILL_MD);
            return;
        }
        if (std.mem.eql(u8, rest[0], "install")) {
            var local = false;
            for (rest[1..]) |a| {
                if (std.mem.eql(u8, a, "--local")) {
                    local = true;
                } else if (std.mem.eql(u8, a, "--global")) {
                    local = false;
                } else {
                    std.debug.print("qpk skill install: unknown option '{s}' (expected --global|--local)\n", .{a});
                    std.process.exit(1);
                }
            }
            const dst_dir = if (local)
                try gpa.dupe(u8, ".agents/skills/quickpack")
            else blk_h: {
                const home = env_cfg.get(.home) orelse return error.MissingHome;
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
            return;
        }
        std.debug.print("qpk skill: unknown subcommand '{s}' (expected print|install)\n", .{rest[0]});
        std.process.exit(1);
    }
    if (std.mem.eql(u8, cmd, "list") or std.mem.eql(u8, cmd, "ls") or std.mem.eql(u8, cmd, "status")) {
        try cmdList(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "clean")) {
        const fd = try @import("activation.zig").acquire(".");
        defer _ = std.c.close(fd);
        try fetcher.recover(gpa, io);
        try std.Io.Dir.cwd().deleteTree(io, manifest.STORE_DIR);
        std.debug.print("qpk: removed '{s}/'\n", .{manifest.STORE_DIR});
        return;
    }
    if (std.mem.eql(u8, cmd, "runtime")) {
        try cmdRuntime(gpa, io, cli_env, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "run")) {
        if (rest.len == 0) return error.InvalidArgs;
        var explicit_ep: ?[]const u8 = null;
        var explicit_dev: ?[]const u8 = null;
        var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
        defer cli_recipes.deinit(gpa);
        var script_opt: ?[]const u8 = null;
        var extra_args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer extra_args.deinit(gpa);

        var ri: usize = 0;
        var passthrough = false;
        while (ri < rest.len) : (ri += 1) {
            const a = rest[ri];
            if (!passthrough and std.mem.eql(u8, a, "--")) {
                passthrough = true;
                continue;
            }
            if (!passthrough and script_opt == null) {
                if (std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                    continue;
                } else if (std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                    continue;
                } else if (std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                    continue;
                } else if (std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                    continue;
                } else if (std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                    continue;
                } else if (std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                    continue;
                }
                script_opt = a;
            } else if (!passthrough and (std.mem.eql(u8, a, "--recipe") or std.mem.startsWith(u8, a, "--recipe=") or
                std.mem.eql(u8, a, "--device") or std.mem.startsWith(u8, a, "--device=") or
                std.mem.eql(u8, a, "--endpoint") or std.mem.startsWith(u8, a, "--endpoint=")))
            {
                if (std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                } else if (std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                } else if (std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                } else if (std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                } else if (std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                } else if (std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                }
            } else {
                try extra_args.append(gpa, a);
            }
        }
        const script_name = script_opt orelse return error.InvalidArgs;
        var m = try readManifest(gpa, io);
        defer m.deinit();
        var rc = try collectAndApplyRecipes(gpa, io, cli_env.targetEnv(), &m, cli_recipes.items, explicit_ep, explicit_dev);
        defer rc.deinit(gpa);
        const exit_code = try runner.runScriptWithRecipes(
            gpa,
            io,
            init.environ_map,
            cli_env.runEnv(),
            &m,
            script_name,
            extra_args.items,
            explicit_ep,
            explicit_dev,
            rc.recipe_digests,
            cli_recipes.items,
            if (rc.applied.env.count() > 0) &rc.applied.env else null,
            if (rc.applied.settings.count() > 0) &rc.applied.settings else null,
        );
        if (exit_code != 0) std.process.exit(exit_code);
        return;
    }

    // npm-style shorthand: if `cmd` matches a `scripts:` entry in `quickpack.yaml`, run it!
    if (readManifest(gpa, io)) |m_val| {
        var m = m_val;
        defer m.deinit();
        if (m.findScript(cmd) != null) {
            var explicit_ep: ?[]const u8 = null;
            var explicit_dev: ?[]const u8 = null;
            var cli_recipes: std.ArrayListUnmanaged([]const u8) = .empty;
            defer cli_recipes.deinit(gpa);
            var extra_args: std.ArrayListUnmanaged([]const u8) = .empty;
            defer extra_args.deinit(gpa);

            var ri: usize = 0;
            var passthrough = false;
            while (ri < rest.len) : (ri += 1) {
                const a = rest[ri];
                if (!passthrough and std.mem.eql(u8, a, "--")) {
                    passthrough = true;
                    continue;
                }
                if (!passthrough and std.mem.eql(u8, a, "--recipe") and ri + 1 < rest.len) {
                    ri += 1;
                    try cli_recipes.append(gpa, rest[ri]);
                } else if (!passthrough and std.mem.startsWith(u8, a, "--recipe=")) {
                    try cli_recipes.append(gpa, a["--recipe=".len..]);
                } else if (!passthrough and std.mem.eql(u8, a, "--device") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_dev = rest[ri];
                } else if (!passthrough and std.mem.startsWith(u8, a, "--device=")) {
                    explicit_dev = a["--device=".len..];
                } else if (!passthrough and std.mem.eql(u8, a, "--endpoint") and ri + 1 < rest.len) {
                    ri += 1;
                    explicit_ep = rest[ri];
                } else if (!passthrough and std.mem.startsWith(u8, a, "--endpoint=")) {
                    explicit_ep = a["--endpoint=".len..];
                } else {
                    try extra_args.append(gpa, a);
                }
            }
            var rc = try collectAndApplyRecipes(gpa, io, cli_env.targetEnv(), &m, cli_recipes.items, explicit_ep, explicit_dev);
            defer rc.deinit(gpa);
            const exit_code = try runner.runScriptWithRecipes(
                gpa,
                io,
                init.environ_map,
                cli_env.runEnv(),
                &m,
                cmd,
                extra_args.items,
                explicit_ep,
                explicit_dev,
                rc.recipe_digests,
                cli_recipes.items,
                if (rc.applied.env.count() > 0) &rc.applied.env else null,
                if (rc.applied.settings.count() > 0) &rc.applied.settings else null,
            );
            if (exit_code != 0) std.process.exit(exit_code);
            return;
        }
    } else |_| {}

    std.debug.print("qpk: unknown command or script '{s}' (run `qpk help`)\n", .{cmd});
    std.process.exit(1);
}
