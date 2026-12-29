// SPDX-License-Identifier: Apache-2.0
//! Single owner of what a package argument on the command line means (#1891).
//!
//! `resolve` says whether an argument names a declared dependency, is a package spec, or is
//! neither. `askRegistry` finds the address behind a plain name that is neither. `parseSpec` and
//! `applyDeclaredKind` turn a spec into a dependency. Commands use the answer and never look at
//! short names or shorthand specs themselves.

const std = @import("std");
const qsgate = @import("qsgate");
const qsyaml = @import("qsyaml");
const activation = @import("activation.zig");
const dep_manifest = @import("dep_manifest.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");
const registry = @import("registry.zig");
const short_names = @import("short_names.zig");
const store = @import("store.zig");
const tools = @import("tools.zig");
const Allocator = std.mem.Allocator;

pub const Spec = struct {
    text: []const u8,
    /// Set when `text` is a first-party short name such as `qsrv`.
    short: ?short_names.Entry = null,

    /// True for a package on GitHub: a short name, `github:owner/name` or `owner/name`.
    pub fn isGithub(self: Spec) bool {
        return self.short != null or std.mem.startsWith(u8, self.text, "github:") or isOwnerAndName(self.text);
    }

    pub fn isBackend(self: Spec) bool {
        return std.mem.startsWith(u8, self.text, "backend:");
    }

    pub fn requiresZig(self: Spec) bool {
        return if (self.short) |entry| entry.requires_zig else self.isBackend();
    }
};

pub const PackageArg = union(enum) {
    /// Name of a dependency in the manifest: the argument itself, or the package behind a short name.
    declared: []const u8,
    spec: Spec,
    unknown,
};

fn lookup(name: []const u8) ?short_names.Entry {
    for (short_names.TABLE) |entry| {
        if (std.mem.eql(u8, entry.short_name, name)) return entry;
    }
    return null;
}

/// `owner/name`, with an optional `//folder` and `@version`, stands for the same text after `github:`.
/// A local folder needs `./`, so the two cannot be mixed up.
fn isOwnerAndName(arg: []const u8) bool {
    if (manifest.looksLikeShorthandSpec(arg)) return false;
    const address = arg[0 .. std.mem.indexOfScalar(u8, arg, '@') orelse arg.len];
    const repo = address[0 .. std.mem.indexOf(u8, address, "//") orelse address.len];
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return false;
    return manifest.isSafeName(repo[0..slash]) and manifest.isSafeName(repo[slash + 1 ..]);
}

/// Expands a first-party short name to a `github:` shorthand spec: with its `release_range`, or else
/// with the host commit compiled into this `qpk` binary (`qpk_build_opts.host_metal_backend_rev`).
fn expandSpecAlloc(allocator: Allocator, entry: short_names.Entry) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "github:{s}//{s}@{s}",
        .{ manifest_schema.QUICKSILVER_GITHUB_SLUG, entry.subdir, entry.release_range orelse manifest.defaultHostRev() },
    );
}

/// A declared dependency always wins: first by its literal name, then by a short name for it.
/// `m` is the manifest of the scope in use, or null when there is none.
pub fn resolve(m: ?*const manifest.Manifest, arg: []const u8) PackageArg {
    const short = lookup(arg);
    if (m) |man| {
        if (man.findDepConst(arg) != null) return .{ .declared = arg };
        if (short) |entry| {
            if (man.findDepConst(entry.package_name) != null) return .{ .declared = entry.package_name };
        }
    }
    if (short != null or manifest.looksLikeShorthandSpec(arg) or isOwnerAndName(arg)) return .{ .spec = .{ .text = arg, .short = short } };
    return .unknown;
}

/// The name of the one dependency that takes the package at `address`, or null. An address of the
/// registry is always on GitHub.
pub fn declaredAt(m: *const manifest.Manifest, address: Address) ?[]const u8 {
    var name: ?[]const u8 = null;
    for (m.deps.items) |*dep| {
        if (dep.source != .github) continue;
        const repo = dep.repo orelse continue;
        if (!std.ascii.eqlIgnoreCase(manifest.extractGithubSlug(repo) orelse repo, address.repo)) continue;
        if (!std.mem.eql(u8, dep.subdir orelse "", address.subdir)) continue;
        if (name != null) return null;
        name = dep.name;
    }
    return name;
}

/// Where the registry says that a package is. It never says that the package can be trusted.
pub const Address = struct {
    repo: []const u8,
    /// Empty for the whole repository.
    subdir: []const u8,

    /// As a user writes it, after `github:`.
    pub fn format(self: Address, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(self.repo);
        if (self.subdir.len > 0) try w.print("//{s}", .{self.subdir});
    }

    /// Null for an address that does not mean the same when qpk reads it back.
    fn fromJson(value: std.json.Value) ?Address {
        if (value != .object) return null;
        const repo = value.object.get("repo") orelse return null;
        const subdir = value.object.get("subdir") orelse return null;
        if (repo != .string or subdir != .string) return null;
        const slash = std.mem.indexOfScalar(u8, repo.string, '/') orelse return null;
        if (!manifest.isSafeName(repo.string[0..slash]) or !manifest.isSafeName(repo.string[slash + 1 ..])) return null;
        if (subdir.string.len > 0) {
            var parts = std.mem.splitScalar(u8, subdir.string, '/');
            while (parts.next()) |part| if (!manifest.isSafeName(part)) return null;
        }
        return .{ .repo = repo.string, .subdir = subdir.string };
    }
};

/// The answer of the registry about one plain name.
pub const Answer = struct {
    arena: std.heap.ArenaAllocator,
    found: ?Address = null,
    /// Why there is no usable answer. It is printed already.
    failure: ?registry.Error = null,
    /// Without `found`: every plain name that the registry has.
    names: []const []const u8 = &.{},
    /// Without `found`: packages with this name that others list. They are only shown.
    matches: []const Address = &.{},

    pub fn deinit(self: *Answer) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Asks the registry for the plain name `name`, for which `isSafeName` is true.
pub fn askRegistry(a: Allocator, io: std.Io, configured_url: ?[]const u8, name: []const u8, tool_env: tools.EnvLookup) Allocator.Error!Answer {
    return requestAnswer(a, io, configured_url, name, tool_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => |failure| .{ .arena = .init(a), .failure = failure },
    };
}

fn requestAnswer(a: Allocator, io: std.Io, configured_url: ?[]const u8, name: []const u8, tool_env: tools.EnvLookup) registry.Error!Answer {
    const base = try registry.baseUrlAlloc(a, configured_url);
    defer a.free(base);
    const path = try std.mem.concat(a, u8, &.{ "/api/packages/", name });
    defer a.free(path);
    var response = try registry.get(a, io, base, path, tool_env);
    defer response.deinit(a);
    var answer = parseAnswer(a, response.status, name, response.body) catch |err| {
        if (err == error.MalformedResponse) {
            std.debug.print("qpk: the registry ({s}{s}) gives no usable answer (HTTP {d})\n", .{ base, path, response.status });
        }
        return err;
    };
    errdefer answer.deinit();
    if (answer.found) |address| {
        std.debug.print("qpk: {s} is {f} ({s})\n", .{ name, address, base[std.mem.indexOf(u8, base, "://").? + 3 ..] });
    }
    return answer;
}

fn parseAnswer(a: Allocator, status: u16, name: []const u8, body: []const u8) error{ OutOfMemory, MalformedResponse }!Answer {
    if (status != 200 and status != 404) return error.MalformedResponse;
    var answer: Answer = .{ .arena = .init(a) };
    errdefer answer.arena.deinit();
    const aa = answer.arena.allocator();
    const root = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, body, .{ .allocate = .alloc_always }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    if (root != .object) return error.MalformedResponse;
    const listed = root.object.get("names") orelse return error.MalformedResponse;
    if (listed != .array) return error.MalformedResponse;
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    for (listed.array.items) |item| {
        if (item == .string and manifest.isSafeName(item.string)) try names.append(aa, item.string);
    }
    if (status == 200) {
        for (names.items) |own| {
            if (std.ascii.eqlIgnoreCase(own, name)) break;
        } else return error.MalformedResponse;
        answer.found = Address.fromJson(root) orelse return error.MalformedResponse;
        return answer;
    }
    // Another 404 comes from a server that has no lookup.
    const code = root.object.get("code") orelse return error.MalformedResponse;
    if (code != .string or !std.mem.eql(u8, code.string, "unknown_package")) return error.MalformedResponse;
    var matches: std.ArrayListUnmanaged(Address) = .empty;
    if (root.object.get("matches")) |list| if (list == .array) {
        for (list.array.items) |item| {
            if (Address.fromJson(item)) |address| try matches.append(aa, address);
        }
    };
    answer.names = names.items;
    answer.matches = matches.items;
    return answer;
}

/// For commands that take only names: the declared name behind `arg`, or `arg` itself.
pub fn declaredName(m: ?*const manifest.Manifest, arg: []const u8) []const u8 {
    return switch (resolve(m, arg)) {
        .declared => |name| name,
        .spec, .unknown => arg,
    };
}

/// Parses a spec. Without `explicit_kind`, the kind is only a first guess: `applyDeclaredKind`
/// replaces it with the kind that the package declares. `explicit_subdir` replaces the folder of the
/// spec. A first-party package whose build reads its neighbours also gets their paths in `files:`,
/// so all of them come from one commit.
pub fn parseSpec(
    a: Allocator,
    spec: Spec,
    explicit_name: ?[]const u8,
    explicit_kind: ?manifest.DepKind,
    explicit_subdir: ?[]const u8,
) !manifest.DepSpec {
    var dep = if (spec.short) |entry| blk: {
        const text = try expandSpecAlloc(a, entry);
        defer a.free(text);
        break :blk try manifest.parseShorthandSpec(a, text, explicit_name, explicit_kind orelse entry.kind);
    } else if (isOwnerAndName(spec.text)) blk: {
        const text = try std.mem.concat(a, u8, &.{ "github:", spec.text });
        defer a.free(text);
        break :blk try manifest.parseShorthandSpec(a, text, explicit_name, explicit_kind);
    } else try manifest.parseShorthandSpec(a, spec.text, explicit_name, explicit_kind);
    errdefer dep.deinit(a);

    if (explicit_subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) return error.InvalidSubdir;
        const dup = try a.dupe(u8, sd);
        if (dep.subdir) |old| a.free(old);
        dep.subdir = dup;
    }
    if (dep.files.items.len == 0) {
        if (short_names.closureEntryFor(&dep)) |entry| {
            try dep.files.ensureTotalCapacity(a, entry.closure_files.len);
            for (entry.closure_files) |rel| dep.files.appendAssumeCapacity(try a.dupe(u8, rel));
        }
    }
    return dep;
}

/// True when only a download can tell the kind of the package.
pub fn kindNeedsFetch(dep: *const manifest.DepSpec) bool {
    return (dep.source == .git or dep.source == .github) and dep.kind != .backend;
}

/// Reads the kind of a local `path` package, with its optional `dep.subdir`. No-op for other sources.
fn applyDeclaredPathKind(a: Allocator, io: std.Io, dep: *manifest.DepSpec) !void {
    if (dep.source != .path) return;
    const raw_path = dep.path orelse return;
    const probe_dir = if (dep.subdir) |sd|
        try std.fmt.allocPrint(a, "{s}/{s}", .{ raw_path, sd })
    else
        try a.dupe(u8, raw_path);
    defer a.free(probe_dir);
    if (try dep_manifest.probeLocalPackageKindAt(a, io, probe_dir)) |declared_kind| {
        dep.kind = declared_kind;
    }
}

/// Sets `dep.kind` to the `package.kind` that the package declares, and keeps it when the package
/// declares none. A git package is fetched into an unfinished folder of `gen` with `fetch_options`, which are
/// those of the install that follows; null means no download, so its kind stays as it is.
/// A package manifest that cannot be read is an error.
pub fn applyDeclaredKind(
    a: Allocator,
    io: std.Io,
    gen: *const activation.Generation,
    dep: *manifest.DepSpec,
    fetch_options: ?fetcher.InstallOptions,
) !void {
    if (!kindNeedsFetch(dep)) return applyDeclaredPathKind(a, io, dep);
    const options = fetch_options orelse return;

    const probe_root = try gen.makeTemp(a);
    defer a.free(probe_root);
    defer gen.discardTemp(a, probe_root);

    var probe = options;
    probe.store_root = probe_root;
    probe.run_builds = false;
    probe.enforce_approval = false;
    var entry = try fetcher.installDepWithOptions(a, io, dep, options.target_triple.backend, probe);
    defer entry.deinit(a);
    try activation.checkpoint("crash:lookup");
    const pkg_path = try store.packagePath(a, probe_root, dep.kind, dep.name);
    defer a.free(pkg_path);
    // An adapted package (a closure of this repository, for example) declares its kind in the
    // manifest that the adapter wrote, not in the root file of the archive.
    var pkg_opt = dep_manifest.installedManifestAt(a, pkg_path, &entry) catch |err| {
        std.debug.print("qpk: cannot read the manifest of '{s}' to find its kind ({s})\n", .{ dep.name, @errorName(err) });
        return err;
    };
    defer if (pkg_opt) |*pkg| pkg.deinit();
    if (pkg_opt) |*pkg| {
        if (pkg.package_kind) |kind| dep.kind = kind;
    }
}

test "package_arg (#1891): a declared package wins, first by its literal name" {
    const a = std.testing.allocator;
    var pinned = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  quickserve:\n    source: path\n    path: ../local\n");
    defer pinned.deinit();
    var literal = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  quickserve:\n    source: path\n    path: ../local\n  qsrv:\n    source: path\n    path: ../other\n");
    defer literal.deinit();

    try std.testing.expectEqualStrings("quickserve", resolve(&pinned, "qsrv").declared);
    try std.testing.expectEqualStrings("qsrv", resolve(&literal, "qsrv").declared);
    try std.testing.expectEqualStrings("quickserve", resolve(null, "qsrv").spec.short.?.package_name);
    try std.testing.expect(resolve(&pinned, "quickdevice").spec.requiresZig());
    try std.testing.expect(resolve(&pinned, "backend:metal").spec.requiresZig());
    try std.testing.expect(!resolve(&pinned, "path:../quickserve").spec.requiresZig());
    try std.testing.expect(resolve(&pinned, "typo") == .unknown);
    try std.testing.expectEqualStrings("quickserve", declaredName(&pinned, "qsrv"));
    try std.testing.expectEqualStrings("qsrv", declaredName(null, "qsrv"));
}

test "package_arg (#1891): a short name stands for the releases of its package, or for the commit of this qpk" {
    const a = std.testing.allocator;
    const repo = "github:quicksilver-ai/quicksilver//packages/";
    const released = repo ++ "quickserve@" ++ comptime short_names.TABLE[0].release_range.?;
    const commit = repo ++ "quickdevice@" ++ comptime manifest.defaultHostRev();
    const rows = [_]struct { []const u8, []const u8 }{
        .{ "qsrv", released },
        .{ "qslv", released },
        .{ "quickserve", released },
        .{ "quickdevice", commit },
    };
    try std.testing.expectEqual(short_names.TABLE.len, rows.len);
    for (rows) |row| {
        const spec = try expandSpecAlloc(a, lookup(row[0]).?);
        defer a.free(spec);
        try std.testing.expectEqualStrings(row[1], spec);
    }
}

test "package_arg: owner/name is a package on GitHub" {
    const a = std.testing.allocator;
    const Case = struct { arg: []const u8, repo: []const u8, subdir: ?[]const u8 = null, rev: ?[]const u8 = "main", version: ?[]const u8 = null };
    for ([_]Case{
        .{ .arg = "acme/tool", .repo = "acme/tool" },
        .{ .arg = "acme/tool@v1", .repo = "acme/tool", .rev = "v1" },
        .{ .arg = "acme/tool@feature/x", .repo = "acme/tool", .rev = "feature/x" },
        .{ .arg = "acme/tool//packages/one@^1.2.0", .repo = "acme/tool", .subdir = "packages/one", .rev = null, .version = "^1.2.0" },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.arg});
        const spec = resolve(null, case.arg).spec;
        try std.testing.expect(spec.isGithub());
        var dep = try parseSpec(a, spec, null, null, null);
        defer dep.deinit(a);
        try std.testing.expectEqual(manifest.SourceKind.github, dep.source);
        try std.testing.expectEqualStrings(case.repo, dep.repo.?);
        try std.testing.expectEqualDeep(case.subdir, @as(?[]const u8, dep.subdir));
        try std.testing.expectEqualDeep(case.rev, @as(?[]const u8, dep.rev));
        try std.testing.expectEqualDeep(case.version, @as(?[]const u8, dep.version));
    }
    for ([_][]const u8{ "tool", "a/b/c", "/tool", "acme/", "acme/..", "../tool", "-x/tool", "acme//tool", "acme/tool name", "tool@a/b" }) |arg| {
        errdefer std.debug.print("case: {s}\n", .{arg});
        try std.testing.expect(!isOwnerAndName(arg));
    }
    try std.testing.expect(!resolve(null, "./acme/tool").spec.isGithub());
}

test "package_arg (#1784): every way to name a first-party package takes its neighbours too" {
    const a = std.testing.allocator;
    const repo = "github:quicksilver-ai/quicksilver";
    const Case = struct { arg: []const u8, subdir: ?[]const u8 = null, want: []const []const u8 = &.{} };
    for ([_]Case{
        .{ .arg = "quickdevice", .want = &manifest.quickdevice_files },
        .{ .arg = repo ++ "//packages/quickdevice@main", .want = &manifest.quickdevice_files },
        .{ .arg = repo ++ "@main", .subdir = "packages/quickdevice", .want = &manifest.quickdevice_files },
        .{ .arg = "qsrv", .want = &manifest.qsrv_files },
        .{ .arg = "quickserve", .want = &manifest.qsrv_files },
        .{ .arg = repo ++ "//packages/quickserve@main", .want = &manifest.qsrv_files },
        .{ .arg = "quickdevice", .subdir = "packages/fsopen" },
        .{ .arg = repo ++ "//packages/fsopen@main" },
        .{ .arg = "github:someone/quicksilver//packages/quickdevice@main" },
        .{ .arg = "path:../quicksilver//packages/quickdevice" },
    }) |case| {
        errdefer std.debug.print("case: {s} subdir={s}\n", .{ case.arg, case.subdir orelse "-" });
        var dep = try parseSpec(a, resolve(null, case.arg).spec, null, null, case.subdir);
        defer dep.deinit(a);
        try std.testing.expectEqual(case.want.len, dep.files.items.len);
        for (case.want, dep.files.items) |w, got| try std.testing.expectEqualStrings(w, got);
    }
    try std.testing.expectError(error.InvalidSubdir, parseSpec(a, resolve(null, "quickdevice").spec, null, null, "../x"));
}

test "package_arg: only a usable answer of the registry names a package" {
    const a = std.testing.allocator;
    const Case = struct { name: []const u8 = "0mlx", status: u16 = 200, body: []const u8, address: ?[]const u8 = null };
    const head = "{\"names\":[\"0mlx\",\"omlx\"],\"repo\":\"quicksilver-ai/omlx\",\"subdir\":";
    for ([_]Case{
        .{ .body = head ++ "\"packages/omlx\",\"kind\":\"lib\"}", .address = "quicksilver-ai/omlx//packages/omlx" },
        .{ .name = "OMLX", .body = head ++ "\"\"}", .address = "quicksilver-ai/omlx" },
        // The answer is about another name.
        .{ .name = "qwen4", .body = head ++ "\"\"}" },
        .{ .status = 500, .body = head ++ "\"\"}" },
        .{ .status = 429, .body = "Too many requests" },
        .{ .status = 404, .body = "{\"error\":\"Not found\",\"names\":[]}" },
        .{ .status = 404, .body = "<html>" },
        .{ .body = "[]" },
        .{ .body = "{}" },
        .{ .body = head ++ "null}" },
        .{ .body = head ++ "\"../x\"}" },
        .{ .body = head ++ "\"a//b\"}" },
        .{ .body = head ++ "\"a@main\"}" },
        .{ .body = "{\"names\":[\"0mlx\"],\"repo\":\"omlx\",\"subdir\":\"\"}" },
        .{ .body = "{\"names\":[\"0mlx\"],\"repo\":\"a/b/c\",\"subdir\":\"\"}" },
        .{ .body = "{\"names\":[\"0mlx\"],\"repo\":\"a/b@main\",\"subdir\":\"\"}" },
        .{ .body = "{\"names\":[\"0mlx\"],\"repo\":\"-x/b\",\"subdir\":\"\"}" },
    }) |case| {
        errdefer std.debug.print("case: {s} {d} {s}\n", .{ case.name, case.status, case.body });
        const want = case.address orelse {
            try std.testing.expectError(error.MalformedResponse, parseAnswer(a, case.status, case.name, case.body));
            continue;
        };
        var answer = try parseAnswer(a, case.status, case.name, case.body);
        defer answer.deinit();
        const got = try std.fmt.allocPrint(a, "{f}", .{answer.found.?});
        defer a.free(got);
        try std.testing.expectEqualStrings(want, got);
    }

    var unknown = try parseAnswer(a, 404, "tool",
        \\{"code":"unknown_package","names":["qwen4","\u001b[31m"],
        \\ "matches":[{"repo":"alice/tool","subdir":""},{"repo":"bob/x","subdir":"\u001b"},{"repo":"bob/x","subdir":"tool"}]}
    );
    defer unknown.deinit();
    try std.testing.expect(unknown.found == null);
    try std.testing.expectEqual(1, unknown.names.len);
    try std.testing.expectEqual(2, unknown.matches.len);
    try std.testing.expectEqualStrings("tool", unknown.matches[1].subdir);
}

test "package_arg: declaredAt finds a package by its address" {
    const a = std.testing.allocator;
    var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  omlx:\n    source: github\n    repo: Quicksilver-AI/omlx\n    subdir: packages/omlx\n    rev: main\n" ++
        "  other:\n    source: path\n    path: ../qwen4\n  whole:\n    source: github\n    repo: quicksilver-ai/qwen4\n    rev: main\n" ++
        "  twin1:\n    source: github\n    repo: a/twin\n    rev: main\n  twin2:\n    source: github\n    repo: a/twin\n    rev: old\n");
    defer m.deinit();
    try std.testing.expectEqualStrings("omlx", declaredAt(&m, .{ .repo = "quicksilver-ai/omlx", .subdir = "packages/omlx" }).?);
    try std.testing.expectEqualStrings("whole", declaredAt(&m, .{ .repo = "quicksilver-ai/qwen4", .subdir = "" }).?);
    try std.testing.expect(declaredAt(&m, .{ .repo = "quicksilver-ai/omlx", .subdir = "" }) == null);
    try std.testing.expect(declaredAt(&m, .{ .repo = "someone/qwen4", .subdir = "" }) == null);
    // Two entries have this address, so it names neither.
    try std.testing.expect(declaredAt(&m, .{ .repo = "a/twin", .subdir = "" }) == null);
}

test "error-path: askRegistry, requestAnswer, parseAnswer" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data = "#!/bin/sh\ncase \"$*\" in\n" ++
            "*/tool*) printf 'HTTP/1.1 404 Not Found\\r\\n\\r\\n{\"code\":\"unknown_package\",\"names\":[\"x\"],\"matches\":[{\"repo\":\"a/tool\",\"subdir\":\"\"}]}' ;;\n" ++
            "*) printf 'HTTP/1.1 200 OK\\r\\n\\r\\n{\"names\":[\"x\"],\"repo\":\"o/x\",\"subdir\":\"\"}' ;;\nesac\n",
        .flags = .{ .permissions = .executable_file },
    });
    const bin = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bin);
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, path: []const u8) !void {
            var found = try askRegistry(alloc, io_h, null, "x", .{ .path_override = path });
            defer found.deinit();
            // An injected fault can also end the request itself.
            if (found.failure) |err| return err;
            try std.testing.expectEqualStrings("o/x", found.found.?.repo);
            var unknown = try requestAnswer(alloc, io_h, null, "tool", .{ .path_override = path });
            defer unknown.deinit();
            try std.testing.expectEqual(1, unknown.matches.len);
            var parsed = try parseAnswer(alloc, 200, "x", "{\"names\":[\"x\"],\"repo\":\"o/x\",\"subdir\":\"\"}");
            defer parsed.deinit();
            var other = try askRegistry(alloc, io_h, null, "y", .{ .path_override = path });
            defer other.deinit();
            if (other.failure.? != error.MalformedResponse) return other.failure.?;
        }
    }.body, .{ io, bin });
    try std.testing.expect(runs >= 4);
}

test "error-path: parseSpec, applyDeclaredKind" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  kind: model\n" });
    const text = try std.fmt.allocPrint(a, "path:.zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(text);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, path_spec: []const u8) !void {
            var closure = try parseSpec(alloc, resolve(null, "quickdevice").spec, null, null, "packages/quickdevice");
            closure.deinit(alloc);
            var short = try parseSpec(alloc, resolve(null, "qsrv").spec, null, null, null);
            defer short.deinit(alloc);
            if (short.kind != .lib or !kindNeedsFetch(&short)) return error.TestUnexpectedResult;
            var hub = try parseSpec(alloc, resolve(null, "acme/tool").spec, null, null, null);
            hub.deinit(alloc);
            var local = try parseSpec(alloc, .{ .text = path_spec }, "demo", null, null);
            defer local.deinit(alloc);
            // A path package needs no folder of the generation.
            const gen: activation.Generation = .{ .allocator = alloc, .io = io_h, .cfg = fetcher.pkg_journal_cfg };
            try applyDeclaredKind(alloc, io_h, &gen, &local, null);
            if (local.kind != .model) return error.TestUnexpectedResult;
        }
    }.body, .{ io, text });
    try std.testing.expect(runs >= 2);
}
