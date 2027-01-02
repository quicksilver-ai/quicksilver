//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const fsopen = @import("fsopen");
const process_scope = @import("process_scope.zig");
const activation = @import("activation.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const patchsrc = @import("patchsrc.zig");
const adapter = @import("adapter.zig");
const approval = @import("approval.zig");
const store = @import("store.zig");
const global_store = @import("global_store.zig");
const home_env_mod = @import("home_env.zig");
const dep_manifest = @import("dep_manifest.zig");
const receipt_mod = @import("receipt.zig");
const tools = @import("tools.zig");
const zig_preflight = @import("zig_preflight.zig");
const Allocator = std.mem.Allocator;

/// Parse the project lock bytes already recovered and read by `Generation.open` or `Generation.openScanView`.
pub fn parseFromGeneration(
    a: Allocator,
    gen: anytype,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    return lock_reader.readFromGeneration(a, gen, policy);
}

/// Loads a lockfile relative to an already-open directory handle via `lock_reader.read`.
pub fn loadReaderInDir(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    const res = try lock_reader.read(a, dir_fd, rel_path, display_path, policy);
    if (res.bytes.len > 0) a.free(res.bytes);
    return res.lock;
}

/// Load a lockfile from an arbitrary path (used by `qpk publish` on extracted
/// ODB directories), walking the parent directory and delegating to `lock_reader.read`.
pub fn loadReader(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    _ = io;
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = fsopen.openDir(a, fsopen.CWD, parent, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| {
            return lock_reader.handleParentOpenError(a, path, policy, err);
        };
        defer pdir.close();
        return loadReaderInDir(a, pdir.fd, leaf, path, policy);
    }
    return loadReaderInDir(a, fsopen.CWD, path, path, policy);
}

/// Computes the resolution input digest over each dependency's `adapter_recipe`
/// read once via `patchsrc` (`fsopen`).
pub fn prepare(m: *manifest.Manifest) ![32]u8 {
    return manifest.LockSection.prepareInputsInDir(m, fsopen.CWD);
}

pub const FingerprintMatch = struct {
    expected: [64]u8,
    inputs: [32]u8,
    sort_lists: bool,
    builds: bool,
    section: *const manifest.LockSection,
};

/// Shared resolution-fingerprint owner called by `install --frozen`, `verify`, and `run`,
/// selecting the Lock v4 section for `triple` (`backend/os/arch`) without touching `.quickpack/`
/// and validating its `"qpk-resolution-v4"` fingerprint (#953).
pub fn checkFingerprint(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    triple: manifest.TargetTriple,
    fixed_builds: ?bool,
    command: []const u8,
) !FingerprintMatch {
    return checkFingerprintInDir(lf, m, triple, fixed_builds, command, fsopen.CWD);
}

/// `checkFingerprint` for the project in the folder `project_fd`.
pub fn checkFingerprintInDir(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    triple: manifest.TargetTriple,
    fixed_builds: ?bool,
    command: []const u8,
    project_fd: fsopen.Fd,
) !FingerprintMatch {
    const a = lf.allocator;
    try lock_reader.requireCurrentVersion(lf, command, manifest.LOCK_FILE, process_scope.invocation());

    const sec = lf.sectionFor(triple) orelse {
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run {f}\n", .{
            command,
            triple.backend,
            triple.os,
            triple.arch,
            process_scope.here(&.{.{ .id = .lock }}),
        });
        return error.NoSectionForBackend;
    };
    if (sec.resolution == null) {
        std.debug.print("{s}: lock section '{s}' has an incomplete resolution (partial install); run a full {f} to complete it\n", .{ command, sec.key, process_scope.here(&.{.{ .id = .install }}).bare() });
        return error.IncompleteResolution;
    }
    if (lf.entryWithLogin()) |e| {
        std.debug.print("{s}: in {s}, the address of '{s}' holds a login; write it in {s} without the login, then run {f} and {f}\n", .{
            command,                                   manifest.LOCK_FILE,                           e.name, manifest.MANIFEST_FILE,
            process_scope.here(&.{.{ .id = .lock }}), process_scope.here(&.{.{ .id = .install }}),
        });
        return error.AddressHoldsLogin;
    }
    for (sec.entries.items) |*e| {
        _ = try lock_reader.requirePin(e, process_scope.invocation());
    }

    if (try sec.checkFingerprintInDir(a, m, project_fd, fixed_builds)) |hit| {
        return .{
            .expected = hit.expected,
            .inputs = hit.inputs,
            .sort_lists = hit.sort_lists,
            .builds = hit.builds,
            .section = sec,
        };
    }

    std.debug.print("{s}: FAIL resolution drift for section '{s}' (endpoint={s}); run {f} to write the changes to {s}\n", .{
        command,
        sec.key,
        triple.backend,
        process_scope.here(&.{.{ .id = .lock }}),
        manifest.LOCK_FILE,
    });
    return error.ResolutionDrift;
}

/// What shows that a lock section is as qpk wrote it. `resolution` covers quickpack.yaml, the build
/// mode and the entries, so it proves the entries if it fits a quickpack.yaml.
pub const Proof = enum {
    /// The one on disk.
    project,
    /// None is needed: the section equals the one that qpk installed in this folder, so nobody changed
    /// it since. Only quickpack.yaml was edited.
    installed,
    /// The one of the last commit: only quickpack.yaml or its recipe files were edited since.
    last_commit,
    none,
};

/// Looks for a proof of `sec`. `m` is quickpack.yaml of the folder `project_dir`. Only an error that
/// says nothing about the section is returned.
pub fn proveSection(
    a: Allocator,
    io: std.Io,
    sec: *const manifest.LockSection,
    m: *manifest.Manifest,
    project_dir: []const u8,
    tool_env: tools.EnvLookup,
) !Proof {
    if (sec.resolution == null) return .none;
    var dir = try fsopen.openDir(a, fsopen.CWD, project_dir, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    if (try fitsProject(a, sec, m, dir.fd)) return .project;
    if (try isInstalled(a, dir.fd, sec)) return .installed;

    const commit: LastCommit = .{ .a = a, .io = io, .project_dir = project_dir, .tool_env = tool_env };
    const fits = commit.fits(sec) catch |err| switch (err) {
        error.NotCommitted => false,
        else => |other| return other,
    };
    return if (fits) .last_commit else .none;
}

/// Whether `resolution` of `sec`, which must be set, fits quickpack.yaml and its recipe files on disk.
pub fn fitsProject(a: Allocator, sec: *const manifest.LockSection, m: *manifest.Manifest, project_fd: fsopen.Fd) !bool {
    const match = sec.checkFingerprintInDir(a, m, project_fd, null) catch |err| switch (err) {
        // A recipe file that is gone or not readable was edited too.
        error.NotFound, error.NotRegular, error.TooLarge, error.PathEscape, error.InvalidAdapter => return false,
        else => |other| return other,
    };
    return match != null;
}

/// Whether the lock inside the installed store has the same section. A store without a lock that can be
/// read proves nothing.
pub fn isInstalled(a: Allocator, project_fd: fsopen.Fd,sec: *const manifest.LockSection) !bool {
    var installed = lock_reader.read(a, project_fd, store.STORE_LOCK_DISPLAY_PATH, "", .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = .refuse,
    }) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
    defer installed.deinit(a);
    const same = installed.lock.findSection(sec.key) orelse return false;
    return std.mem.eql(u8, &try same.sha256(a), &try sec.sha256(a));
}

/// The files of a project as they are in the last commit.
const LastCommit = struct {
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    tool_env: tools.EnvLookup,

    /// Whether `resolution` of `sec` fits quickpack.yaml. `NotCommitted` if the commit has no valid one.
    fn fits(self: LastCommit, sec: *const manifest.LockSection) !bool {
        const text = try self.read(manifest.MANIFEST_FILE, manifest.manifest_max_bytes);
        defer self.a.free(text);
        var m = manifest.Manifest.parseFromYaml(self.a, text) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.NotCommitted,
        };
        defer m.deinit();
        const inputs = try manifest.LockSection.prepareInputs(&m, self);
        const match = sec.matchFingerprint(self.a, &m, inputs) catch |err| switch (err) {
            error.OutOfMemory, error.WriteFailed => return error.OutOfMemory,
            else => return error.NotCommitted,
        };
        return match != null;
    }

    /// `NotCommitted` without Git, without a commit, or if the commit has no such file of at most
    /// `max_bytes`.
    fn read(self: LastCommit, path: []const u8, max_bytes: usize) ![]u8 {
        const object = try std.fmt.allocPrint(self.a, "HEAD:./{s}", .{path});
        defer self.a.free(object);
        const res = tools.run(self.a, self.io, .git_publish, .{
            .git_dir = self.project_dir,
            .git_args = &.{ "cat-file", "blob", object },
            .stdout_cap_override = max_bytes,
            // A partial clone would download a file that it does not have.
            .extra_env = &.{.{ .key = "GIT_ALLOW_PROTOCOL", .value = "none" }},
            .env_lookup = self.tool_env,
        }) catch |err| switch (err) {
            error.ToolNotFound, error.OutputTooLarge => return error.NotCommitted,
            else => return err,
        };
        defer self.a.free(res.stderr);
        if (res.status == .exited and res.status.exited == 0) return res.stdout;
        self.a.free(res.stdout);
        return error.NotCommitted;
    }

    pub fn recipeSha256(self: LastCommit, path: []const u8) ![64]u8 {
        if (!manifest.isSafeSubdir(path)) return error.NotCommitted;
        const bytes = try self.read(path, adapter.adapter_max_bytes);
        defer self.a.free(bytes);
        return fsopen.sha256BytesHex(bytes);
    }
};

// Walk reverse edges breadth-first. The first route to the project is
// shortest, and a visited slot cannot pull us around a cycle.
fn reportSection(a: Allocator, sec: *const manifest.LockSection, entry: *const manifest.LockEntry, project: []const u8) !void {
    var queue: std.StringArrayHashMapUnmanaged(usize) = .empty;
    defer queue.deinit(a);
    try queue.put(a, entry.name, 0);
    var i: usize = 0;
    while (i < queue.count()) : (i += 1) {
        const node = sec.findEntry(queue.keys()[i]) orelse continue;
        for (node.edges.items) |edge| {
            const parent = edge.from;
            if (manifest.isRootFrom(parent) or std.mem.eql(u8, project, parent)) {
                std.debug.print("{s}", .{project});
                var at = i;
                while (true) {
                    std.debug.print(" -> {s}", .{queue.keys()[at]});
                    if (at == 0) return;
                    at = queue.values()[at];
                }
            }
            if (!queue.contains(parent)) try queue.put(a, parent, i);
        }
    }
    std.debug.print("{s} (unreachable from {s})", .{ entry.name, project });
}

/// `approval.inputsDigest` of the build that the manifests ask for now, or null without a build
/// command. `install` records it and `verify` compares it, both from the installed files. In `user_scope`
/// a package that the user named also has the build of its commands.
fn buildInputs(
    a: Allocator,
    io: std.Io,
    st: *const store.Store,
    sec: *const manifest.LockSection,
    m_opt: ?*const manifest.Manifest,
    e: *const manifest.LockEntry,
    pkg: *const store.Dir,
    triple: manifest.TargetTriple,
    user_scope: bool,
) !?approval.Inputs {
    var pkg_m_opt = dep_manifest.installedManifest(a, pkg, e) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidTransitiveManifest,
    };
    defer if (pkg_m_opt) |*pm| pm.deinit();

    var owned_parent_m: ?manifest.Manifest = null;
    defer if (owned_parent_m) |*pm| pm.deinit();
    var dep_opt: ?*const manifest.DepSpec = if (m_opt) |m| m.findDepConst(e.name) else null;
    if (dep_opt == null or dep_opt.?.source_only) {
        // They all name the same content. Only `source_only` can differ: the package is built if one does not say it.
        for (e.edges.items) |edge| {
            if (dep_opt) |dep| if (!dep.source_only) break;
            if (manifest.isRootFrom(edge.from)) continue;
            const parent_entry = sec.findEntry(edge.from) orelse continue;
            var opened_parent = try st.openPackage(parent_entry.kind, parent_entry.name);
            defer opened_parent.deinit(a);
            const parent_pkg = switch (opened_parent) {
                .ok => |*d| d,
                .missing => continue,
                .wrong_type => return error.PathEscape,
                .unreadable => return error.IoFailed,
            };
            var parent_m_opt = dep_manifest.installedManifest(a, parent_pkg, parent_entry) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidTransitiveManifest,
            };
            if (parent_m_opt) |*pm| {
                errdefer pm.deinit();
                try dep_manifest.bindToPackage(a, pm, .ofEntry(parent_entry), parent_pkg.fd);
                var matched_idx: ?usize = null;
                for (pm.deps.items, 0..) |*child_dep, idx| {
                    if (std.mem.eql(u8, child_dep.name, e.name)) {
                        matched_idx = idx;
                        break;
                    }
                    if (e.base_identity_sha256) |ebid| {
                        const cbid = try manifest.baseIdentitySha256(a, child_dep);
                        defer a.free(cbid);
                        if (std.mem.eql(u8, cbid, ebid)) {
                            matched_idx = idx;
                            break;
                        }
                    }
                }
                if (matched_idx) |idx| if (dep_opt == null or !pm.deps.items[idx].source_only) {
                    if (owned_parent_m) |*earlier| earlier.deinit();
                    owned_parent_m = pm.*;
                    dep_opt = &owned_parent_m.?.deps.items[idx];
                    continue;
                };
                pm.deinit();
            }
        }
    }

    const command = manifest.resolveBuildCommand(.{
        .mode = .install,
        .dep = dep_opt,
        .pkg = if (pkg_m_opt) |*pm| pm else null,
        .endpoint = triple.backend,
        .target_os = triple.os,
        .links_commands = user_scope and e.rootEdge() != null,
    }) orelse return null;
    const dep = dep_opt orelse return approval.inputsDigest(command, @as(?*const adapter.AdapterOverlay, null));
    switch (dep.effectiveAdapter()) {
        .none => return approval.inputsDigest(command, @as(?*const adapter.AdapterOverlay, null)),
        .overlay => |ov| return approval.inputsDigest(command, @as(?*const adapter.AdapterOverlay, ov)),
        .recipe_path => |path| {
            // The file is missing in the package that names it, so the build cannot come from it.
            if (owned_parent_m != null) return error.InvalidTransitiveManifest;
            var ov = try adapter.AdapterOverlay.loadOverlayFile(a, io, path);
            defer ov.deinit(a);
            return approval.inputsDigest(command, @as(?*const adapter.AdapterOverlay, &ov));
        },
    }
}

/// Fills in the build inputs of each new build in `receipt`. `store_root` holds the new files.
pub fn recordBuildInputs(
    a: Allocator,
    io: std.Io,
    store_root: []const u8,
    sec: *const manifest.LockSection,
    m: ?*const manifest.Manifest,
    triple: manifest.TargetTriple,
    user_scope: bool,
    receipt: *receipt_mod.Receipt,
) !void {
    var opened_st = try store.Store.openRoot(a, store_root);
    defer opened_st.deinit(a);
    if (opened_st != .ok) return error.IoFailed;
    for (receipt.entries.items) |*re| {
        if (re.build_mode == .prebuilt or re.build_inputs_sha256 != null) continue;
        const e = sec.findEntry(re.name) orelse return error.InvalidReceipt;
        var opened_pkg = try opened_st.ok.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        if (opened_pkg != .ok) return error.IoFailed;
        const inputs = try buildInputs(a, io, &opened_st.ok, sec, m, e, &opened_pkg.ok, triple, user_scope) orelse continue;
        re.build_inputs_sha256 = inputs.forEntry(re.machine != null).*;
    }
}

/// What this machine gives the builds of one run. It is read for the first build key, so a run without a
/// build never looks for a compiler.
pub const MachineSource = struct {
    a: Allocator,
    io: std.Io,
    tool_env: tools.EnvLookup,
    home_env: home_env_mod.HomeEnv,
    /// The receipt of the store that is installed now.
    installed: receipt_mod.Receipt,
    now: ?approval.Machine = null,

    pub fn deinit(self: *MachineSource) void {
        if (self.now) |*m| m.deinit(self.a);
        self.installed.deinit();
    }

    fn get(self: *MachineSource) !*const approval.Machine {
        if (self.now == null) self.now = try machineNow(self.a, self.io, self.tool_env, self.home_env);
        return &self.now.?;
    }

    /// What goes into the key of the package `name`.
    pub fn forPackage(self: *MachineSource, a: Allocator, kind: manifest.DepKind, name: []const u8) !approval.Machine {
        const recorded = if (self.installed.find(kind, name)) |e| (if (e.machine) |*m| m else null) else null;
        return (try self.get()).forPackage(a, recorded);
    }

    /// The Xcode of the builds of this project, if there is none now. No build may run then: it would
    /// silently use something else, or nothing.
    pub fn goneXcode(self: *MachineSource) !?[]const u8 {
        const now = try self.get();
        for (self.installed.entries.items) |*e| if (e.machine) |*m| {
            if (now.lacksXcodeOf(m)) return m.values.get(approval.Machine.XCODE).?;
        };
        return null;
    }
};

/// What this machine gives a build now, and nothing else.
pub fn machineNow(
    a: Allocator,
    io: std.Io,
    tool_env: tools.EnvLookup,
    home_env: home_env_mod.HomeEnv,
) !approval.Machine {
    var user = try tools.BuildShell.read(a, tool_env);
    defer user.deinit(a);
    const bin_dir = try home_env_mod.commandBinDirOptional(a, home_env);
    defer if (bin_dir) |d| a.free(d);
    var chain = zig_preflight.Toolchain.read(a, io, tool_env, bin_dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ToolchainUnreadable => {
            std.debug.print("qpk: cannot read the compilers that a build uses; check `zig` on PATH, DEVELOPER_DIR and `xcode-select -p`\n", .{});
            return error.IoFailed;
        },
    };
    defer chain.deinit(a);
    return approval.Machine.of(a, &user, &chain);
}

/// False if the files of `e` come from another build command than `inputs`.
pub fn isBuiltFrom(receipt_opt: ?*const receipt_mod.Receipt, e: *const manifest.LockEntry, inputs: ?approval.Inputs) bool {
    const want = inputs orelse return true;
    const rec = receipt_opt orelse return true;
    const re = rec.find(e.kind, e.name) orelse return true;
    const have = re.build_inputs_sha256 orelse return true;
    return std.mem.eql(u8, &have, want.forEntry(re.machine != null));
}

pub const MachineState = union(enum) {
    same,
    /// An older qpk wrote the receipt entry, so nobody knows what the machine gave.
    unknown,
    changed: approval.Machine.Change,
};

/// The one comparison of what the machine gave the build of `e` with what it gives now. A change does
/// not make the installed files wrong: an install builds again, every other command only says it.
pub fn machineState(receipt: *const receipt_mod.Receipt, e: *const manifest.LockEntry, now: *const approval.Machine) MachineState {
    const re = receipt.find(e.kind, e.name) orelse return .same;
    if (re.build_mode == .prebuilt) return .same;
    const recorded = if (re.machine) |*m| m else return .unknown;
    return if (now.changeSince(recorded)) |change| .{ .changed = change } else .same;
}

/// Says that `name` was built with something else. It never shows the value of a git setting.
pub fn printMachineNote(cmd: []const u8, name: []const u8, change: approval.Machine.Change) void {
    std.debug.print("{s}: note: '{s}' was built with another ", .{ cmd, name });
    if (!std.mem.startsWith(u8, change.name, "git ")) {
        std.debug.print("{s} (then: {f}, now: {f})", .{
            change.name,
            manifest.ScreenText{ .text = change.old orelse "none" },
            manifest.ScreenText{ .text = change.new orelse "none" },
        });
    } else std.debug.print("setting '{f}'", .{manifest.ScreenText{ .text = change.name }});
    std.debug.print("; run {f} to build it again\n", .{process_scope.here(&.{.{ .id = .install }})});
}

/// For an install whose files all match the lock: `.stage` if a package must be built again because the
/// machine gives something else. Without `may_build` the files stay, with a note.
pub fn replayOnThisMachine(
    a: Allocator,
    io: std.Io,
    sec: *const manifest.LockSection,
    tool_env: tools.EnvLookup,
    home_env: home_env_mod.HomeEnv,
    may_build: bool,
) !Replay {
    var opened = try store.Store.openOptional(a, ".", .live);
    defer opened.deinit(a);
    if (opened != .ok) return .warm;
    var receipt = try receipt_mod.Receipt.readOptionalFromStoreFd(a, opened.ok.fd);
    defer receipt.deinit();
    for (receipt.entries.items) |*re| {
        if (re.build_mode == .built) break;
    } else return .warm;
    var now = try machineNow(a, io, tool_env, home_env);
    defer now.deinit(a);
    for (sec.entries.items) |*e| switch (machineState(&receipt, e, &now)) {
        .same => {},
        .unknown => if (may_build) return .stage,
        .changed => |change| {
            if (may_build) return .stage;
            printMachineNote("qpk install", e.name, change);
        },
    };
    return .warm;
}

test "error-path: machineNow, replayOnThisMachine, MachineSource.get, MachineSource.forPackage, MachineSource.goneXcode" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io: std.Io) !void {
            var env: std.StringHashMapUnmanaged([]const u8) = .empty;
            defer env.deinit(a);
            for ([_][2][]const u8{
                .{ "PATH", "/nonexistent-bin" }, .{ "DEVELOPER_DIR", "/nonexistent-xcode" }, .{ "GIT_ALLOW_PROTOCOL", "https" },
            }) |kv| try env.put(a, kv[0], kv[1]);
            var receipt = receipt_mod.Receipt.init(a);
            defer receipt.deinit();
            var then = try machineNow(a, io, .fromMap(&env), .{});
            defer then.deinit(a);
            try then.putFmt(a, approval.Machine.ZIG, "sha256 abc", .{});
            try then.putFmt(a, approval.Machine.XCODE, "17A1 /X", .{});
            try receipt.upsert(.lib, "new", @splat('a'), @splat('b'), @splat('c'), &then);
            try receipt.upsert(.lib, "old", @splat('a'), @splat('b'), @splat('c'), null);
            var entry: manifest.LockEntry = .{
                .name = @constCast("new"),
                .kind = .lib,
                .source = .path,
                .resolved = @constCast("path:new"),
                .sha256 = @constCast(""),
                .built = true,
            };

            // The compilers of the receipt are gone here, which changes nothing for the installed build.
            var gone = try machineNow(a, io, .fromMap(&env), .{});
            defer gone.deinit(a);
            try std.testing.expect(machineState(&receipt, &entry, &gone) == .same);

            var source: MachineSource = .{ .a = a, .io = io, .tool_env = .fromMap(&env), .home_env = .{}, .installed = receipt_mod.Receipt.init(a) };
            defer source.deinit();
            try source.installed.upsert(.lib, "new", @splat('a'), @splat('b'), @splat('c'), &then);
            try std.testing.expect(!(try source.get()).values.contains(approval.Machine.XCODE));
            var installed = try source.forPackage(a, .lib, "new");
            defer installed.deinit(a);
            try std.testing.expect(installed.values.contains(approval.Machine.XCODE));
            var never_built = try source.forPackage(a, .lib, "other");
            defer never_built.deinit(a);
            try std.testing.expect(!never_built.values.contains(approval.Machine.XCODE));
            try std.testing.expectEqualStrings("17A1 /X", (try source.goneXcode()).?);

            try env.put(a, "GIT_ALLOW_PROTOCOL", "file");
            var other = try machineNow(a, io, .fromMap(&env), .{});
            defer other.deinit(a);
            try std.testing.expectEqualStrings("GIT_ALLOW_PROTOCOL", machineState(&receipt, &entry, &other).changed.name);
            entry.name = @constCast("old");
            try std.testing.expect(machineState(&receipt, &entry, &other) == .unknown);

            const sec: manifest.LockSection = .{
                .key = @constCast("cpu/macos/arm64"),
                .backend = @constCast("cpu"),
                .os = @constCast("macos"),
                .arch = @constCast("arm64"),
            };
            try std.testing.expectEqual(Replay.warm, try replayOnThisMachine(a, io, &sec, .fromMap(&env), .{}, true));
        }
    }.body, .{std.testing.io});
    try std.testing.expect(runs >= 2);
}

/// Derives whether `e` should be `built: true` via the single `manifest.deriveEntryBuilt`
/// decider and fails closed with `error.ResolutionDrift` naming `qpk lock` when the locked
/// entry's `built` flag disagrees (e.g. a stale lockfile written before `deriveEntryBuilt`).
/// Returns the inputs of the build for `isBuiltFrom`, or null if `e` is not a built entry.
pub fn checkEntryBuiltMatches(
    a: Allocator,
    io: std.Io,
    st: *const store.Store,
    sec: *const manifest.LockSection,
    m_opt: ?*const manifest.Manifest,
    e: *const manifest.LockEntry,
    pkg: *const store.Dir,
    triple: manifest.TargetTriple,
    user_scope: bool,
) !?approval.Inputs {
    const inputs = try buildInputs(a, io, st, sec, m_opt, e, pkg, triple, user_scope);
    const derived_built = manifest.deriveEntryBuilt(sec.buildMode(), inputs != null, false);
    if (e.built != derived_built) {
        std.debug.print(
            "qpk: lockfile section '{s}' is out of date for '{s}' (built={}, expected built={}); run {f} to refresh {s}\n",
            .{ sec.key, e.name, e.built, derived_built, process_scope.here(&.{.{ .id = .lock }}), manifest.LOCK_FILE },
        );
        return error.ResolutionDrift;
    }
    return if (derived_built) inputs else null;
}

/// For an install from a lock whose section has no builds: refuses a package that has a library here if the
/// library is not there, so that no such install ends well without it. A ready-built package has it, and nobody
/// needs the library of one that is only a source.
pub fn requireLibraries(
    a: Allocator,
    io: std.Io,
    store_root: []const u8,
    sec: *const manifest.LockSection,
    m: ?*const manifest.Manifest,
    triple: manifest.TargetTriple,
) !void {
    if (sec.buildMode().allowsBuilds()) return;
    var opened = try store.Store.openRoot(a, store_root);
    defer opened.deinit(a);
    if (opened != .ok) return;
    var receipt = try receipt_mod.Receipt.readOptionalFromStoreFd(a, opened.ok.fd);
    defer receipt.deinit();
    var missing = false;
    for (sec.entries.items) |*e| {
        if (receipt.find(e.kind, e.name)) |re| if (re.build_mode == .prebuilt) continue;
        var opened_pkg = try opened.ok.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        if (opened_pkg != .ok) continue;
        const library = (try missingLibraryAlloc(a, &opened_pkg.ok, e, triple)) orelse continue;
        defer a.free(library);
        // A package with a library is never built only for its commands.
        _ = (try buildInputs(a, io, &opened.ok, sec, m, e, &opened_pkg.ok, triple, false)) orelse continue;
        std.debug.print("qpk: '{s}' is installed without its library {s}: {s} allows no build, and there is no ready-built one for this machine\n", .{ e.name, library, manifest.LOCK_FILE });
        missing = true;
    }
    if (missing) return error.NotBuilt;
}

/// The library that the installed package `pkg` declares for the target, if it is not there.
fn missingLibraryAlloc(a: Allocator, pkg: *const store.Dir, e: *const manifest.LockEntry, triple: manifest.TargetTriple) !?[]u8 {
    var pm = (dep_manifest.installedManifest(a, pkg, e) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidTransitiveManifest,
    }) orelse return null;
    defer pm.deinit();
    const entrypoint = pm.resolveEntrypoint(triple.backend) orelse return null;
    const library = try manifest.resolveLibraryPathAlloc(a, entrypoint.library, triple.os);
    errdefer a.free(library);
    const policy: fsopen.Policy = .{ .source = .project, .max_bytes = 0 };
    var found = try fsopen.statOptional(a, pkg.fd, library, policy, .file) != null;
    // A package that brings its repository has the library in its folder there.
    if (!found) if (e.subdir) |subdir| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ subdir, library });
        defer a.free(path);
        found = try fsopen.statOptional(a, pkg.fd, path, policy, .file) != null;
    };
    if (!found) return library;
    a.free(library);
    return null;
}

test "error-path: requireLibraries, missingLibraryAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const library = "entrypoints:\n  default:\n    library: zig-out/lib/libx{ext}\n";
    const build = "    build: make\n";
    const Case = struct { name: []const u8, more: []const u8, file: ?[]const u8 = null, dep: []const u8 = "", refused: bool = false };
    const cases = [_]Case{
        .{ .name = "none", .more = library ++ build, .refused = true },
        .{ .name = "there", .more = library ++ build, .file = "zig-out/lib/libx.so" },
        .{ .name = "other-system", .more = library ++ build, .file = "zig-out/lib/libx.dylib", .refused = true },
        .{ .name = "source", .more = library ++ build, .dep = "    source_only: true\n" },
        .{ .name = "nobuild", .more = library },
        .{ .name = "nolibrary", .more = "entrypoints:\n  metal:\n    library: a{ext}\n" ++ build },
    };
    for (&cases) |*case| {
        const folder = try std.fmt.allocPrint(gpa, "libs/{s}", .{case.name});
        defer gpa.free(folder);
        try tmp.dir.createDirPath(io, folder);
        const file = try std.fmt.allocPrint(gpa, "{s}/quickpack.yaml", .{folder});
        defer gpa.free(file);
        const text = try std.fmt.allocPrint(gpa, "package:\n  name: {s}\n  version: 0.1.0\n{s}", .{ case.name, case.more });
        defer gpa.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = text });
        if (case.file) |name| {
            const made = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ folder, name });
            defer gpa.free(made);
            try tmp.dir.createDirPath(io, std.fs.path.dirname(made).?);
            try tmp.dir.writeFile(io, .{ .sub_path = made, .data = "x" });
        }
    }
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, sroot: []const u8, all: []const Case) !void {
            const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" };
            for (all) |*case| {
                const text = try std.fmt.allocPrint(a, "package:\n  name: app\n  version: 0.1.0\nlibs:\n  {s}:\n    source: path\n    path: x\n{s}", .{ case.name, case.dep });
                defer a.free(text);
                var m = try manifest.Manifest.parseFromYaml(a, text);
                defer m.deinit();
                var entries = [_]manifest.LockEntry{.{ .name = @constCast(case.name), .kind = .lib, .source = .path, .resolved = @constCast("path:x"), .sha256 = @constCast("") }};
                var sec: manifest.LockSection = .{ .key = @constCast("cpu/linux/x86_64"), .backend = @constCast("cpu"), .os = @constCast("linux"), .arch = @constCast("x86_64"), .entries = .fromOwnedSlice(&entries) };
                if (requireLibraries(a, std.testing.io, sroot, &sec, &m, triple)) |_| {
                    try std.testing.expect(!case.refused);
                } else |err| {
                    if (err != error.NotBuilt) return err;
                    try std.testing.expect(case.refused);
                }
                // A section with builds has its own checks.
                sec.build_mode = .build;
                try requireLibraries(a, std.testing.io, sroot, &sec, &m, triple);

                var opened = try store.Store.openRoot(a, sroot);
                defer opened.deinit(a);
                var pkg = try opened.ok.openPackage(.lib, case.name);
                defer pkg.deinit(a);
                if (try missingLibraryAlloc(a, &pkg.ok, &entries[0], triple)) |path| a.free(path);
            }
        }
    }.body, .{ root, &cases });
    try std.testing.expect(runs >= 2);
}

pub const Replay = enum { warm, stage };

/// The part of `preflight` that needs only the project in the folder `project_fd`: its own
/// dependencies match `sec`, every pin is valid, and every patch file is the locked one.
/// `qpk publish` runs it on the files of the commit.
pub fn preflightProject(
    lf: *const manifest.Lockfile,
    sec: *const manifest.LockSection,
    m: *const manifest.Manifest,
    triple: manifest.TargetTriple,
    expected: [64]u8,
    project_fd: fsopen.Fd,
) !void {
    const a = lf.allocator;
    try lock_reader.requireCurrentVersion(lf, "qpk", manifest.LOCK_FILE, process_scope.invocation());
    const locked = sec.resolution orelse {
        std.debug.print("qpk: lock section '{s}' has an incomplete resolution (partial install); run a full {f} to complete it\n", .{ sec.key, process_scope.here(&.{.{ .id = .install }}).bare() });
        return error.IncompleteResolution;
    };
    if (!std.mem.eql(u8, &locked, &expected)) return error.ResolutionDrift;

    // Borrowed single-section Lockfile view for `bindEdgeReplay` (never deinit'd).
    const sec_view: manifest.Lockfile = .{
        .allocator = a,
        .entries = sec.entries,
        .resolution = sec.resolution,
    };

    const root_from = try manifest.formatRootFromAlloc(a, m.name);
    defer a.free(root_from);
    for (m.deps.items) |*dep| {
        if (dep.optional) continue;
        if (!dep.matchesEndpoint(triple.backend)) continue;
        const entry = sec.findEntry(dep.name) orelse return error.IncompleteLockfile;
        if (entry.kind != dep.kind or entry.source != dep.source or !entry.hasRequester(root_from))
            return error.ResolutionDrift;
        const base_id = try manifest.baseIdentitySha256(a, dep);
        defer a.free(base_id);
        var bound = try fetcher.bindEdgeReplay(a, &sec_view, dep, base_id, root_from);
        defer bound.deinit(a);
        const want_key = manifest.slotKeyDigest(base_id, bound.commit);
        const entry_key = entry.slotKey() orelse return error.UnboundEdge;
        if (!std.mem.eql(u8, &want_key, &entry_key)) return error.UnboundEdge;
    }
    for (sec.entries.items) |*e| {
        _ = try lock_reader.requirePin(e, process_scope.invocation());
        for (e.projectPatches()) |patch| {
            const outcome = try patchsrc.verifyLockedPatch(a, project_fd, patch.path, patch.sha256);
            if (outcome != .ok) {
                patchsrc.printMismatch("qpk: ", patch.path);
                std.debug.print(": sha256={s} for ", .{patch.sha256});
                try reportSection(a, sec, e, m.name);
                std.debug.print("\n", .{});
                return error.PatchDrift;
            }
        }
    }
}

/// Only absence permits a cold install. Check every remaining object and patch
/// in `sec` before allowing the caller to stage anything, even after the first miss.
/// On a warm replay, read each installed package manifest from the store and
/// verify every transitive edge by `bindEdge` rule 2.
pub fn preflight(
    io: std.Io,
    lf: *const manifest.Lockfile,
    sec: *const manifest.LockSection,
    m: *const manifest.Manifest,
    triple: manifest.TargetTriple,
    expected: [64]u8,
    offline: bool,
    shared_store_home_opt: ?home_env_mod.HomeEnv,
    user_scope: bool,
) !Replay {
    const a = lf.allocator;
    try preflightProject(lf, sec, m, triple, expected, fsopen.CWD);

    // Borrowed single-section Lockfile view for `bindEdgeReplay` (never deinit'd).
    const sec_view: manifest.Lockfile = .{
        .allocator = a,
        .entries = sec.entries,
        .resolution = sec.resolution,
    };

    var replay: Replay = .warm;
    var first_missing_idx: ?usize = null;
    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk install: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk install: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    var rec_opt: ?receipt_mod.Receipt = if (st_opt) |st|
        try receipt_mod.Receipt.readOptionalFromStoreFd(a, st.fd)
    else
        null;
    defer if (rec_opt) |*r| r.deinit();
    for (sec.entries.items, 0..) |*e, entry_idx| {
        const st = st_opt orelse {
            if (first_missing_idx == null) first_missing_idx = entry_idx;
            replay = .stage;
            continue;
        };
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                if (first_missing_idx == null) first_missing_idx = entry_idx;
                replay = .stage;
                continue;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        const inputs = try checkEntryBuiltMatches(a, io, st, sec, m, e, pkg, triple, user_scope);
        var digest_out = try fetcher.verifyLockedDigest(a, pkg, e, sec.key, if (rec_opt) |*r| r else null);
        defer digest_out.deinit(a);
        if (digest_out == .match or digest_out == .not_built) {
            if (!e.isTransitive()) if (m.findDepConst(e.name)) |dep|
                try fetcher.refuseChangedShim(a, fsopen.CWD, "qpk: ", dep, pkg.fd);
        }
        switch (digest_out) {
            .match => if (!isBuiltFrom(if (rec_opt) |*r| r else null, e, inputs)) {
                if (first_missing_idx == null) first_missing_idx = entry_idx;
                replay = .stage;
                continue;
            },
            .not_built => {
                if (first_missing_idx == null) first_missing_idx = entry_idx;
                replay = .stage;
                continue;
            },
            .mismatch => {
                const diag = try formatHashMismatchDiagAlloc(a, e.name);
                defer a.free(diag);
                std.debug.print("{s}\n", .{diag});
                return error.HashMismatch;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        }
    }

    // Offline cold materialization stages every entry in the section from the per-user
    // shared store (`$QUICKPACK_HOME/store/src/`). Open the shared store lazily ONLY when
    // `.quickpack/` had a local miss so warm `--offline` never touches `$QUICKPACK_HOME`
    // (preserving warm `--offline` with read-only or unavailable `$QUICKPACK_HOME`).
    // Confirm every entry is available there once before allowing `.stage` (starting at
    // the first entry absent from `.quickpack` so diagnostics report the missing package first).
    if (offline and replay == .stage) {
        var gs_opt: ?global_store.GlobalStore = if (shared_store_home_opt) |home_env|
            try global_store.GlobalStore.open(a, home_env, .shared)
        else
            null;
        defer if (gs_opt) |*gs| gs.close();

        const n = sec.entries.items.len;
        const start = first_missing_idx orelse 0;
        var offset: usize = 0;
        while (offset < n) : (offset += 1) {
            const e = &sec.entries.items[(start + offset) % n];
            const expected_hex = try manifest.validateLockedPin(e);
            const in_shared = if (gs_opt) |*gs|
                try gs.hasValidSrcOffline(expected_hex[0..64], e.name)
            else
                false;
            if (!in_shared) {
                std.debug.print("qpk: unavailable object sha256={s} for ", .{expected_hex});
                try reportSection(a, sec, e, m.name);
                std.debug.print("\n", .{});
                return error.StoreMiss;
            }
        }
    }

    // Warm replay: verify every transitive edge declared by each installed package manifest
    // via rule 2 (`bindEdgeReplay`), with zero network access.
    if (replay == .warm) {
        if (st_opt) |st| {
            for (sec.entries.items) |*e| {
                var opened_pkg = try st.openPackage(e.kind, e.name);
                defer opened_pkg.deinit(a);
                const pkg = switch (opened_pkg) {
                    .ok => |*d| d,
                    .missing => return error.StoreMiss,
                    .wrong_type => |issue| {
                        std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.PathEscape;
                    },
                    .unreadable => |issue| {
                        std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.IoFailed;
                    },
                };
                var child_m_opt = dep_manifest.installedManifest(a, pkg, e) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidTransitiveManifest,
                };
                defer if (child_m_opt) |*cm| cm.deinit();
                if (child_m_opt) |*child_m| {
                    try dep_manifest.bindToPackage(a, child_m, .ofEntry(e), pkg.fd);
                    try replayPackageEdges(a, &sec_view, e, child_m, triple.backend);
                }
            }
        }
    }
    return replay;
}

/// Each dependency that the manifest `m` of the installed package `e` asks for is allowed and has
/// its entry in the section `lock`.
fn replayPackageEdges(
    a: Allocator,
    lock: *const manifest.Lockfile,
    e: *const manifest.LockEntry,
    m: *const manifest.Manifest,
    backend: []const u8,
) !void {
    for (m.deps.items) |*dep| {
        if (dep.optional) continue;
        if (!dep.matchesEndpoint(backend)) continue;
        if (fetcher.skipsSourceOnlyChild(e.archive_kind, e.archive_sha256 != null, dep)) continue;
        try dep_manifest.checkDeclaredByPackage(dep, e.name);
        const base_id = try manifest.baseIdentitySha256(a, dep);
        defer a.free(base_id);
        var bound = try fetcher.bindEdgeReplay(a, lock, dep, base_id, e.name);
        defer bound.deinit(a);
        const want_key = manifest.slotKeyDigest(base_id, bound.commit);
        for (lock.entries.items) |*cand| {
            const key = cand.slotKey() orelse continue;
            if (std.mem.eql(u8, &key, &want_key) and cand.hasRequester(e.name)) break;
        } else {
            std.debug.print("qpk: unbound transitive edge '{s}' from '{s}' (UnboundEdge); run {f} first\n", .{ dep.name, e.name, process_scope.here(&.{.{ .id = .lock }}) });
            return error.UnboundEdge;
        }
    }
}

test "error-path: replayPackageEdges" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    var m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: pkg\nlibs:\n  near:\n    source: path\n    path: ../near\n");
    defer m.deinit();
    const digest = manifest.TREE_DIGEST_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    try lf.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "pkg"),
        .kind = .lib,
        .source = .github,
        .resolved = try gpa.dupe(u8, "git+https://github.com/acme/pkg.git"),
        .sha256 = try gpa.dupe(u8, digest),
    });
    try lf.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "near"),
        .kind = .lib,
        .source = .path,
        .resolved = try gpa.dupe(u8, "path:../near"),
        .base_identity_sha256 = try manifest.baseIdentitySha256(gpa, &m.deps.items[0]),
        .sha256 = try gpa.dupe(u8, digest),
    });
    const want = try manifest.formatEdgeWantAlloc(gpa, &m.deps.items[0]);
    try lf.entries.items[1].addEdge(gpa, .{ .from = try gpa.dupe(u8, "pkg"), .want = want });
    const pkg = &lf.entries.items[0];

    // The lock has the entry, but a package from GitHub may not name a local folder.
    try std.testing.expectError(error.PathEscape, replayPackageEdges(gpa, &lf, pkg, &m, "cpu"));
    m.deps.items[0].path_anchored = true;
    // An older qpk did not put the content of a package's patch into the identity of its dependency.
    var patched = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: pkg\nlibs:\n  near:\n    source: path\n    path: ../near\n    patches: [fix.patch]\n");
    defer patched.deinit();
    const near = &patched.deps.items[0];
    near.path_anchored = true;
    const now = lf.entries.items[1].base_identity_sha256.?;
    const before = try manifest.baseIdentitySha256(gpa, near);
    defer gpa.free(before);
    lf.entries.items[1].base_identity_sha256 = before;
    {
        var file = try manifest.LocalFile.init(gpa, "fix.patch", "one\n");
        errdefer file.deinit(gpa);
        try near.local_files.append(gpa, file);
    }
    try std.testing.expectError(error.UnboundEdge, replayPackageEdges(gpa, &lf, pkg, &patched, "cpu"));
    lf.entries.items[1].base_identity_sha256 = now;
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, lock: *const manifest.Lockfile, project_m: *const manifest.Manifest) !void {
            try replayPackageEdges(a, lock, &lock.entries.items[0], project_m, "cpu");
        }
    }.body, .{ &lf, &m });
    try std.testing.expect(runs >= 2);
}

/// Decides whether `qpk verify` permits a lock section without packages. The project's file, whose
/// fingerprint is the `resolution` of the section, must say that there are none: a project without
/// dependencies, or one whose dependencies are all for other targets.
pub fn allowEmptyVerifiedSection(has_resolution: bool, has_manifest: bool) bool {
    return has_resolution and has_manifest;
}

/// Formats the actionable diagnostic printed when `preflight` detects on-disk store drift.
pub fn formatHashMismatchDiagAlloc(a: Allocator, pkg_name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        a,
        "qpk: installed package '{s}' in .quickpack does not match quickpack.lock (HashMismatch); run {f} to inspect or {f} to restore",
        .{ pkg_name, process_scope.here(&.{.{ .id = .verify }}), process_scope.here(&.{ .{ .id = .clean }, .{ .id = .install, .args = &.{"--frozen"} } }) },
    );
}

test "error-path: formatHashMismatchDiagAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runDiag(a: Allocator) !void {
            const msg = try formatHashMismatchDiagAlloc(a, "demo-pkg");
            defer a.free(msg);
            try std.testing.expect(std.mem.indexOf(u8, msg, "demo-pkg") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "HashMismatch") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "qpk verify") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "qpk clean && qpk install --frozen") != null);
        }
    }.runDiag, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: checkFingerprintInDir, preflightProject" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "fix.patch", .data = "one\n" });
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var project = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer project.close();

    var m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\n  version: 0.1.0\n");
    defer m.deinit();
    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
    try lf.upsertSection(try manifest.LockSection.initCopy(gpa, "cpu/macos/arm64", "cpu", "macos", "arm64"));
    const sec = lf.findSectionMut("cpu/macos/arm64").?;
    var patches: std.ArrayListUnmanaged(manifest.LockedPatch) = .empty;
    try patches.append(gpa, .{ .path = try gpa.dupe(u8, "fix.patch"), .sha256 = try gpa.dupe(u8, &fsopen.sha256BytesHex("one\n")) });
    try sec.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "dep"),
        .kind = .lib,
        .source = .path,
        .resolved = try gpa.dupe(u8, "path:../dep"),
        .base_identity_sha256 = try gpa.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        .patches = patches,
        .sha256 = try gpa.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    });
    try sec.entries.items[0].addEdge(gpa, .{ .from = try gpa.dupe(u8, "root:app"), .want = try gpa.dupe(u8, "head") });
    sec.resolution = try sec.fingerprint(gpa, &m, false, try manifest.LockSection.prepareInputsInDir(&m, project.fd));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, lock: *const manifest.Lockfile, project_m: *manifest.Manifest, t: manifest.TargetTriple, fd: fsopen.Fd) !void {
            var view = lock.*;
            view.allocator = a;
            const fm = try checkFingerprintInDir(&view, project_m, t, null, "qpk publish", fd);
            try preflightProject(&view, fm.section, project_m, t, fm.expected, fd);
        }
    }.body, .{ &lf, &m, triple, project.fd });
    try std.testing.expect(runs >= 2);

    // The patch in the project folder is not the locked one any more.
    try tmp.dir.writeFile(io, .{ .sub_path = "fix.patch", .data = "two\n" });
    const fm = try checkFingerprintInDir(&lf, &m, triple, null, "qpk publish", project.fd);
    try std.testing.expectError(error.PatchDrift, preflightProject(&lf, fm.section, &m, triple, fm.expected, project.fd));
    // Declared by a package, the patch is a file of that package. The project's file does not count.
    sec.entries.items[0].edges.items[0].from[0] = 'x';
    try std.testing.expectEqual(@as(usize, 0), sec.entries.items[0].projectPatches().len);
    sec.entries.items[0].edges.items[0].from[0] = 'r';
    sec.resolution = @splat('0');
    try std.testing.expectError(error.ResolutionDrift, checkFingerprintInDir(&lf, &m, triple, null, "qpk publish", project.fd));
}

test "a lock section is proven by quickpack.yaml on disk or in the last commit (#2077)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The project is in a folder of the repository, and another project is above it.
    try tmp.dir.createDirPath(io, "app");
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const app = try std.fmt.allocPrint(gpa, "{s}/app", .{root});
    defer gpa.free(app);
    const yaml = "package:\n  name: app\nlibs:\n  dep:\n    source: github\n    repo: acme/dep\n    adapter: dep.yaml\n";
    const edited = yaml ++ "  more:\n    source: github\n    repo: acme/more\n";
    const twice = yaml ++ "kernels:\n  dep:\n    source: path\n    path: ../dep\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: another-project\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "app/quickpack.yaml", .data = yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "app/dep.yaml", .data = "one\n" });
    // The section below is newer than the lock of each commit: `qpk lock` ran after it.
    try tmp.dir.writeFile(io, .{ .sub_path = "app/quickpack.lock", .data = "version: 5\nsections: {}\n" });

    var sec = try manifest.LockSection.initCopy(gpa, "cpu/macos/arm64", "cpu", "macos", "arm64");
    defer sec.deinit(gpa);
    try sec.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "dep"),
        .kind = .lib,
        .source = .github,
        .resolved = try gpa.dupe(u8, "git+https://github.com/acme/dep.git"),
        .commit = try gpa.dupe(u8, "abababababababababababababababababababab"),
        .base_identity_sha256 = try gpa.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        .sha256 = try gpa.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    });
    const entry = &sec.entries.items[0];
    try entry.addEdge(gpa, .{ .from = try gpa.dupe(u8, "root:app"), .want = try gpa.dupe(u8, "head") });
    {
        var m = try manifest.Manifest.parseFromYaml(gpa, yaml);
        defer m.deinit();
        var dir = try fsopen.openDir(gpa, fsopen.CWD, app, .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();
        sec.resolution = try sec.fingerprint(gpa, &m, false, try manifest.LockSection.prepareInputsInDir(&m, dir.fd));
    }

    const Repo = struct {
        root: []const u8,
        app: []const u8,
        sec: *const manifest.LockSection,

        fn git(self: @This(), args: []const []const u8) !void {
            try tools.runVoid(std.testing.allocator, std.testing.io, .git_untrusted_meta, .{ .git_dir = self.root, .git_args = args, .ceiling_dir = self.root });
        }

        fn commit(self: @This()) !void {
            try self.git(&.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "state" });
        }

        fn expect(self: @This(), want: Proof, project_yaml: []const u8, tool_env: tools.EnvLookup) !void {
            var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, project_yaml);
            defer m.deinit();
            try std.testing.expectEqual(want, try proveSection(std.testing.allocator, std.testing.io, self.sec, &m, self.app, tool_env));
        }
    };
    const repo: Repo = .{ .root = root, .app = app, .sec = &sec };

    // Without a commit only the file on disk counts.
    try repo.expect(.project, yaml, .{});
    try repo.git(&.{ "init", "-q", "." });
    try repo.expect(.none, edited, .{});

    // The same section in the installed store proves it, and one with another commit does not.
    try tmp.dir.createDirPath(io, "app/.quickpack");
    for ([_]bool{ true, false }) |same| {
        var installed = manifest.Lockfile.init(gpa);
        defer installed.deinit();
        try installed.upsertSection(try sec.clone(gpa));
        if (!same) installed.sections.items[0].entries.items[0].commit.?[0] = 'c';
        const text = try installed.serialize(gpa);
        defer gpa.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = "app/.quickpack/.qpk-lock", .data = text });
        try repo.expect(if (same) .installed else .none, edited, .{});
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "app/.quickpack/.qpk-lock", .data = "no lock\n" });
    try repo.expect(.none, edited, .{});
    try tmp.dir.deleteTree(io, "app/.quickpack");

    try repo.git(&.{ "add", "." });
    try repo.commit();
    try repo.expect(.last_commit, edited, .{});
    // No git in this PATH.
    try repo.expect(.none, edited, .{ .path_override = app });

    // The recipe file of the commit counts, not the one on disk.
    try tmp.dir.writeFile(io, .{ .sub_path = "app/dep.yaml", .data = "two\n" });
    try repo.expect(.last_commit, yaml, .{});
    try tmp.dir.deleteFile(io, "app/dep.yaml");
    try repo.expect(.last_commit, yaml, .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "app/dep.yaml", .data = "two\n" });

    // A change in the lock fits neither file.
    entry.commit.?[0] = 'c';
    try repo.expect(.none, edited, .{});
    entry.commit.?[0] = 'a';
    sec.build_mode = .build;
    try repo.expect(.none, edited, .{});
    sec.build_mode = .no_build;
    const resolution = sec.resolution;
    sec.resolution = null;
    try repo.expect(.none, yaml, .{});
    sec.resolution = resolution;
    try repo.expect(.last_commit, edited, .{});

    // The last commit has another recipe file, no recipe file, or no valid quickpack.yaml.
    try repo.git(&.{ "add", "." });
    try repo.commit();
    try repo.expect(.none, edited, .{});
    try repo.git(&.{ "rm", "-q", "--cached", "app/dep.yaml" });
    try repo.commit();
    try repo.expect(.none, edited, .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "app/dep.yaml", .data = "one\n" });
    for ([_][]const u8{ twice, "package: [\n" }) |bad| {
        try tmp.dir.writeFile(io, .{ .sub_path = "app/quickpack.yaml", .data = bad });
        try repo.git(&.{ "add", "." });
        try repo.commit();
        try repo.expect(.none, edited, .{});
    }
}

test "error-path: proveSection, fitsProject, isInstalled, LastCommit.fits, LastCommit.read, LastCommit.recipeSha256" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const yaml = "libs:\n  dep:\n    source: path\n    path: ../dep\n    adapter: dep.yaml\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "dep.yaml", .data = "one\n" });
    try tools.runVoid(gpa, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", root }, .ceiling_dir = root });
    try tools.runVoid(gpa, io, .git_untrusted_meta, .{ .git_dir = root, .git_args = &.{ "add", "." }, .ceiling_dir = root });
    try tools.runVoid(gpa, io, .git_untrusted_meta, .{
        .git_dir = root,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "state" },
        .ceiling_dir = root,
    });
    var sec = try manifest.LockSection.initCopy(gpa, "cpu/macos/arm64", "cpu", "macos", "arm64");
    defer sec.deinit(gpa);
    var committed = try manifest.Manifest.parseFromYaml(gpa, yaml);
    defer committed.deinit();
    const commit: LastCommit = .{ .a = gpa, .io = io, .project_dir = root, .tool_env = .{} };
    sec.resolution = try sec.fingerprint(gpa, &committed, false, try manifest.LockSection.prepareInputs(&committed, commit));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8, section: *const manifest.LockSection) !void {
            var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: edited\n");
            defer m.deinit();
            try std.testing.expectEqual(Proof.last_commit, try proveSection(a, std.testing.io, section, &m, dir, .{}));
            var project = try fsopen.openDir(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 });
            defer project.close();
            try std.testing.expect(!try fitsProject(a, section, &m, project.fd));
            try std.testing.expect(!try isInstalled(a, project.fd, section));
            const last: LastCommit = .{ .a = a, .io = std.testing.io, .project_dir = dir, .tool_env = .{} };
            try std.testing.expect(try LastCommit.fits(last, section));
            const text = try LastCommit.read(last, "dep.yaml", 4);
            defer a.free(text);
            try std.testing.expectEqualStrings("one\n", text);
            try std.testing.expectEqualStrings(&fsopen.sha256BytesHex(text), &try LastCommit.recipeSha256(last, "dep.yaml"));
            try std.testing.expectError(error.NotCommitted, LastCommit.recipeSha256(last, "../dep.yaml"));
        }
    }.body, .{ root, &sec });
    try std.testing.expect(runs >= 2);
}

test "error-path: checkEntryBuiltMatches, recordBuildInputs" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".quickpack/libs/demo");
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/libs/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: MIT\nentrypoints:\n  default:\n    library: out.txt\n    symbol: s\n    build: echo ok > out.txt\n",
    });
    const store_root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/.quickpack", .{&tmp.sub_path});
    defer gpa.free(store_root);

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io_h: std.Io, sroot: []const u8) !void {
            var opened_st = try store.Store.openRoot(a, sroot);
            defer opened_st.deinit(a);
            const st = switch (opened_st) {
                .ok => |*s| s,
                else => return error.TestUnexpectedResult,
            };
            var opened_pkg = try st.openPackage(.lib, "demo");
            defer opened_pkg.deinit(a);
            const pkg = switch (opened_pkg) {
                .ok => |*d| d,
                else => return error.TestUnexpectedResult,
            };

            var sec: manifest.LockSection = .{
                .key = @constCast("cpu/macos/arm64"),
                .backend = @constCast("cpu"),
                .os = @constCast("macos"),
                .arch = @constCast("arm64"),
                .build_mode = .build,
            };
            const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
            var ok_entry: manifest.LockEntry = .{
                .name = @constCast("demo"),
                .kind = .lib,
                .source = .path,
                .resolved = @constCast("path:demo"),
                .sha256 = @constCast(""),
                .built = true,
            };
            const got = try checkEntryBuiltMatches(a, io_h, st, &sec, null, &ok_entry, pkg, triple, false);
            try std.testing.expect(got != null);

            // The receipt of a build with this command fits; one of another command does not.
            var rec = receipt_mod.Receipt.init(a);
            defer rec.deinit();
            try rec.upsert(.lib, "demo", @splat('a'), @splat('b'), @splat('c'), &.{});
            try std.testing.expect(isBuiltFrom(&rec, &ok_entry, got));
            var entries = [_]manifest.LockEntry{ok_entry};
            sec.entries = .fromOwnedSlice(&entries);
            try recordBuildInputs(a, io_h, sroot, &sec, null, triple, false, &rec);
            try std.testing.expect(isBuiltFrom(&rec, &ok_entry, got));
            rec.entries.items[0].build_inputs_sha256 = @splat('d');
            try std.testing.expect(!isBuiltFrom(&rec, &ok_entry, got));

            var stale_entry = ok_entry;
            stale_entry.built = false;
            if (checkEntryBuiltMatches(a, io_h, st, &sec, null, &stale_entry, pkg, triple, false)) |_| {
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ResolutionDrift => {},
                else => return err,
            }
        }
    }.runCheck, .{ io, store_root });
    try std.testing.expect(runs >= 2);
}
