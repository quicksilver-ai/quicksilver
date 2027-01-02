// SPDX-License-Identifier: Apache-2.0
//! Project scaffolding for `qpk init` (`quickpack.yaml`, `.gitignore`, and `.quickpack/`).
//!
//! Modeled on `npm init`:
//! - Defaults `package.name` to the current directory basename (sanitized to `[A-Za-z0-9._-]`,
//!   falling back to `quicksilver-app`) when no `[name]` argument is given.
//! - Writes a clean starter `quickpack.yaml` (`schema: 1`, `package.name`, `package.version: 0.1.0`,
//!   starter `scripts.info`, and commented `description`/`license`/`libs`/`entrypoints` guidance).
//! - Sets up `.gitignore` with Quickpack (`.quickpack/`, `.qpk-history/`, `.quickpack-adapted.yaml`)
//!   and common Zig/OS/editor ignores. When `.gitignore` already exists as a regular file, preserves
//!   existing bytes, file mode, and line endings (CRLF or LF), and appends only missing Quickpack entries.
//! - With `--template`, writes the files of one of `TEMPLATES` instead of the bare `quickpack.yaml`.
//! - Refuses symlinks, non-regular files, and oversized `.gitignore` fail-closed via `fsopen`.
//! - `Plan` checks every target before the first write, and writes `quickpack.yaml` last. Without that file
//!   the folder is no project, so an `init` that stops in the middle does not block the next one.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const command_text = @import("command_text.zig");
const declaration = @import("declaration.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

pub const GITIGNORE_FILE = ".gitignore";
pub const DEFAULT_PACKAGE_NAME = "quicksilver-app";
pub const STARTER_SEMVER = "0.1.0";
pub const GITIGNORE_MAX_BYTES: usize = 512 * 1024;

const STORE_DIR_ENTRY = manifest.STORE_DIR_GITIGNORE;
const HISTORY_DIR_ENTRY = fetcher.HISTORY_DIR ++ "/";

pub const INIT_TEMPLATE_FORMAT =
    \\
    \\# Optional package metadata (fill in before publishing):
    \\#   description: "Short summary of this package"
    \\#   license: Apache-2.0
    \\
    \\# Optional dependencies (or run {f} / {f}):
    \\# libs:
    \\#   example:
    \\#     source: github
    \\#     repo: owner/repo
    \\#     version: ^0.1.0
    \\
    \\# Optional per-endpoint module entrypoints ({f}):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libquickmetal{{ext}}
    \\#     symbol: qs_backend_plugin_init_v3
    \\#   metal:
    \\#     library: zig-out/lib/libquickmetal{{ext}}
    \\#     symbol: qs_backend_plugin_init_v3
    \\#     build: zig build -Doptimize=ReleaseFast
    \\
;

pub const DEFAULT_GITIGNORE =
    "# Quickpack (qpk)\n" ++
    STORE_DIR_ENTRY ++ "\n" ++
    HISTORY_DIR_ENTRY ++ "\n" ++
    manifest.ADAPTED_MANIFEST_FILE ++ "\n" ++
    "\n" ++
    "# Zig build outputs & caches\n" ++
    ".zig-cache/\n" ++
    "zig-out/\n" ++
    "zig-pkg/\n" ++
    "\n" ++
    "# OS & editor files\n" ++
    ".DS_Store\n" ++
    "*.swp\n" ++
    "*.swo\n";

/// Quickpack-owned entries guaranteed by `qpk init` when creating or updating `.gitignore`.
pub const REQUIRED_GITIGNORE_ENTRIES = [_][]const u8{
    STORE_DIR_ENTRY,
    HISTORY_DIR_ENTRY,
    manifest.ADAPTED_MANIFEST_FILE,
};

pub const GitignoreAction = enum {
    created,
    updated,
    unchanged,
};

pub const GitignorePlan = struct {
    action: GitignoreAction,
    bytes_to_write: ?[]u8 = null,

    pub fn deinit(self: *GitignorePlan, allocator: Allocator) void {
        if (self.bytes_to_write) |b| allocator.free(b);
        self.bytes_to_write = null;
    }
};

fn isSafeNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-';
}

/// Derive a safe default `package.name` from a directory path (like `npm init`).
/// Falls back to `DEFAULT_PACKAGE_NAME` when the basename cannot be sanitized into a safe name.
pub fn deriveDefaultPackageNameAlloc(allocator: Allocator, cwd_path: []const u8) Allocator.Error![]u8 {
    const trimmed_path = std.mem.trimEnd(u8, cwd_path, "/\\");
    const base = std.fs.path.basename(trimmed_path);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..") or std.ascii.eqlIgnoreCase(base, ".git")) {
        return allocator.dupe(u8, DEFAULT_PACKAGE_NAME);
    }
    if (manifest.isSafeName(base)) return allocator.dupe(u8, base);

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try buf.ensureTotalCapacity(allocator, base.len);

    var prev_dash = false;
    for (base) |c| {
        if (isSafeNameChar(c)) {
            buf.appendAssumeCapacity(c);
            prev_dash = (c == '-');
        } else if (!prev_dash and buf.items.len > 0) {
            buf.appendAssumeCapacity('-');
            prev_dash = true;
        }
    }

    const cleaned = std.mem.trim(u8, buf.items, ".-");
    if (cleaned.len == 0 or !manifest.isSafeName(cleaned)) {
        return allocator.dupe(u8, DEFAULT_PACKAGE_NAME);
    }
    return allocator.dupe(u8, cleaned);
}

/// Resolve the package name for `qpk init`: explicit positional wins verbatim (validated later),
/// otherwise derive from the current working directory basename.
pub fn resolvePackageNameAlloc(allocator: Allocator, explicit_opt: ?[]const u8) ![]u8 {
    if (explicit_opt) |explicit| return allocator.dupe(u8, explicit);
    const cwd = try @import("home_env.zig").currentFolder(allocator);
    defer allocator.free(cwd);
    return deriveDefaultPackageNameAlloc(allocator, cwd);
}

/// Build the starter `quickpack.yaml` document for `qpk init`.
pub fn renderInitManifestAlloc(allocator: Allocator, pkg_name: []const u8) ![]u8 {
    var m = try manifest.Manifest.initDefault(allocator, pkg_name);
    defer m.deinit();

    m.version = try allocator.dupe(u8, STARTER_SEMVER);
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
        try m.scripts.ensureUnusedCapacity(allocator, 1);
        m.scripts.appendAssumeCapacity(.{
            .name = script_name,
            .script_text = script_cmd,
        });
    }

    const base_yaml = try m.fileTextAlloc(allocator);
    defer allocator.free(base_yaml);
    return std.fmt.allocPrint(allocator, "{s}" ++ INIT_TEMPLATE_FORMAT, .{
        base_yaml,
        command_text.text(.project, &.{.{ .id = .add, .args = &.{"<owner>/<repo>"} }}),
        command_text.text(.project, &.{.{ .id = .add, .args = &.{"backend:metal"} }}),
        command_text.text(.project, &.{.{ .id = .resolve, .args = &.{"[--endpoint <metal|cuda|cpu>]"} }}),
    });
}

/// One file that `qpk init` writes. `path` is relative to the project folder.
pub const ProjectFile = struct {
    path: []const u8,
    text: []const u8,
};

pub const Template = struct {
    name: []const u8,
    summary: []const u8,
    /// What `qpk init` prints as the next commands.
    kind: enum { model, kernel } = .model,
    /// With `@…@` placeholders, which `renderTemplate` fills in. `quickpack.yaml` is the last one: see `Plan`.
    files: []const ProjectFile,
};

/// The files that are the same for a model in every language.
const MODEL_FILES = [_]ProjectFile{
    .{ .path = "build.zig.zon", .text = @embedFile("templates/model-zig/build.zig.zon.tmpl") },
    .{ .path = "model/config.json", .text = @embedFile("templates/model-zig/model/config.json.tmpl") },
    .{ .path = "model/tokenizer.json", .text = @embedFile("templates/model-zig/model/tokenizer.json.tmpl") },
    .{ .path = "model/chat_template.jinja", .text = @embedFile("templates/model-zig/model/chat_template.jinja.tmpl") },
    .{ .path = "recipes/metal/default.yaml", .text = @embedFile("templates/model-zig/recipes/metal/default.yaml.tmpl") },
};

/// `MODEL_FILES`, and the Zig files that register and test a model in another language.
const NATIVE_MODEL_FILES = MODEL_FILES ++ [_]ProjectFile{
    .{ .path = "src/engine.zig", .text = @embedFile("templates/model-native/src/engine.zig.tmpl") },
    .{ .path = "src/test.zig", .text = @embedFile("templates/model-native/src/test.zig.tmpl") },
};

pub const TEMPLATES = [_]Template{
    .{
        .name = "model-zig",
        .summary = "A model engine for qsrv, in Zig. It repeats the prompt until you add your model.",
        .files = &([_]ProjectFile{
            .{ .path = "build.zig", .text = @embedFile("templates/model-zig/build.zig.tmpl") },
            .{ .path = "src/engine.zig", .text = @embedFile("templates/model-zig/src/engine.zig.tmpl") },
            .{ .path = "src/model.zig", .text = @embedFile("templates/model-zig/src/model.zig.tmpl") },
        } ++ MODEL_FILES ++ [_]ProjectFile{
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-zig/quickpack.yaml.tmpl") },
        }),
    },
    .{
        .name = "model-c",
        .summary = "The same model engine, in C.",
        .files = &([_]ProjectFile{
            .{ .path = "build.zig", .text = @embedFile("templates/model-c/build.zig.tmpl") },
            .{ .path = "src/model.c", .text = @embedFile("templates/model-c/src/model.c.tmpl") },
        } ++ NATIVE_MODEL_FILES ++ [_]ProjectFile{
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-c/quickpack.yaml.tmpl") },
        }),
    },
    .{
        .name = "model-cpp",
        .summary = "The same model engine, in C++.",
        .files = &([_]ProjectFile{
            .{ .path = "build.zig", .text = @embedFile("templates/model-cpp/build.zig.tmpl") },
            .{ .path = "src/model.cpp", .text = @embedFile("templates/model-cpp/src/model.cpp.tmpl") },
        } ++ NATIVE_MODEL_FILES ++ [_]ProjectFile{
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-cpp/quickpack.yaml.tmpl") },
        }),
    },
    .{
        .name = "kernel-kgdag",
        .summary = "A Metal kernel made of parts, with a check of the shader. It multiplies BF16 values until you add your calculation.",
        .kind = .kernel,
        .files = &.{
            .{ .path = "build.zig", .text = @embedFile("templates/kernel-kgdag/build.zig.tmpl") },
            .{ .path = "build.zig.zon", .text = @embedFile("templates/kernel-kgdag/build.zig.zon.tmpl") },
            .{ .path = "kernels/scale.qkh.hpp", .text = @embedFile("templates/kernel-kgdag/kernels/scale.qkh.hpp.tmpl") },
            .{ .path = "src/check.zig", .text = @embedFile("templates/kernel-kgdag/src/check.zig.tmpl") },
            .{ .path = "src/gen.zig", .text = @embedFile("templates/kernel-kgdag/src/gen.zig.tmpl") },
            .{ .path = "src/gpu_test.zig", .text = @embedFile("templates/kernel-kgdag/src/gpu_test.zig.tmpl") },
            .{ .path = "src/graph.zig", .text = @embedFile("templates/kernel-kgdag/src/graph.zig.tmpl") },
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/kernel-kgdag/quickpack.yaml.tmpl") },
        },
    },
};

/// The quicksilver archive that the templates build with. A commit cannot name its own hash, so this is an older
/// commit. `scripts/test-qpk-init-template.py` builds each template with it, and requires that it contains the
/// previous qpk release. So the pull request with a new qpk version moves it.
const TEMPLATE_QUICKSILVER_COMMIT = "eb2743a312e2ec2810b316c4dfa6d5f5de1739b1";
const TEMPLATE_QUICKSILVER_HASH = "quicksilver-0.1.0-v3PSMw3rnANuE-6sRHVll3aI3XeRBvAhSy2fx3PJ5Hpi";

pub fn findTemplate(name: []const u8) ?*const Template {
    for (&TEMPLATES) |*t| {
        if (std.mem.eql(u8, t.name, name)) return t;
    }
    return null;
}

/// `pkg_name` as a name that Zig accepts in `build.zig.zon`: an identifier of at most 32 bytes.
pub fn zigPackageName(arena: Allocator, pkg_name: []const u8) Allocator.Error![]const u8 {
    const max_len = 32;
    const out = try std.fmt.allocPrint(arena, "_{s}", .{pkg_name[0..@min(pkg_name.len, max_len - 1)]});
    for (out) |*c| {
        if (!std.ascii.isAlphanumeric(c.*)) c.* = '_';
    }
    const plain = out[1..];
    if (plain.len == 0 or std.ascii.isDigit(plain[0]) or std.mem.eql(u8, plain, "_") or std.zig.Token.getKeyword(plain) != null) return out;
    return plain;
}

/// The fingerprint that Zig checks in `build.zig.zon`: the CRC-32 of the name above a random number, which is not 0 or all ones.
fn zigFingerprint(zig_name: []const u8, random: u32) u64 {
    const id = std.math.clamp(random, 1, std.math.maxInt(u32) - 1);
    return (@as(u64, std.hash.Crc32.hash(zig_name)) << 32) | id;
}

/// The files of `template` for the package `pkg_name`. `arena` owns them.
pub fn renderTemplate(arena: Allocator, template: *const Template, pkg_name: []const u8, random: u32) (Allocator.Error || error{InvalidName})![]const ProjectFile {
    try manifest.validatePackageName(pkg_name);
    const zig_name = try zigPackageName(arena, pkg_name);
    const values = [_][2][]const u8{
        .{ "@NAME@", pkg_name },
        .{ "@IDENT@", zig_name },
        .{ "@FINGERPRINT@", try std.fmt.allocPrint(arena, "0x{x:0>16}", .{zigFingerprint(zig_name, random)}) },
        .{ "@QUICKSILVER_COMMIT@", TEMPLATE_QUICKSILVER_COMMIT },
        .{ "@QUICKSILVER_HASH@", TEMPLATE_QUICKSILVER_HASH },
    };
    const files = try arena.alloc(ProjectFile, template.files.len);
    for (files, template.files) |*out, in| {
        out.* = in;
        for (values) |v| out.text = try std.mem.replaceOwned(u8, arena, out.text, v[0], v[1]);
    }
    return files;
}

const STORE_DIRS = [_][]const u8{
    manifest.STORE_DIR ++ "/backends",
    manifest.STORE_DIR ++ "/plugins",
    manifest.STORE_DIR ++ "/" ++ store.BIN_DIR,
};

/// What one `qpk init` writes.
pub const Plan = struct {
    template: ?*const Template,
    pkg_name: []const u8,
    /// `quickpack.yaml` is the last one.
    files: []const ProjectFile,
    force: bool,
    /// The target in work. After an error, it is what the message names.
    at: []const u8 = ".",

    pub const Error = fsopen.Error || error{AlreadyExists};

    /// Looks at every target and changes nothing. Prints what is in the way.
    pub fn check(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd) Error!void {
        self.checkTargets(allocator, dir_fd) catch |err| {
            self.printProblem(err);
            return err;
        };
    }

    /// Writes the project. If it fails, it prints the problem and the command that finishes the project.
    pub fn writeProject(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd) Error!GitignoreAction {
        return self.writeTargets(allocator, dir_fd) catch |err| {
            self.printProblem(err);
            try self.printRest(allocator, dir_fd, err);
            return err;
        };
    }

    fn checkTargets(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd) Error!void {
        try self.checkFolder(allocator, dir_fd, ".", true);
        try self.checkFolder(allocator, dir_fd, fetcher.HISTORY_DIR, false);
        for (STORE_DIRS) |path| try self.checkFolder(allocator, dir_fd, path, false);
        self.at = GITIGNORE_FILE;
        var gitignore = try prepareGitignore(allocator, dir_fd);
        gitignore.deinit(allocator);
        for (self.files) |f| try self.checkFile(allocator, dir_fd, f.path);
    }

    /// The folder can be used, or can be made. `new_entry`: something will be made in it.
    fn checkFolder(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd, path: []const u8, new_entry: bool) Error!void {
        var dir = if (std.mem.eql(u8, path, ".")) dir: {
            self.at = path;
            break :dir try fsopen.openDir(allocator, dir_fd, path, .{ .source = .project, .max_bytes = 0 });
        } else dir: {
            const parent = std.fs.path.dirname(path) orelse ".";
            try self.checkFolder(allocator, dir_fd, parent, false);
            self.at = path;
            break :dir try fsopen.openDirOptional(allocator, dir_fd, path, .{ .source = .project, .max_bytes = 0 }) orelse
                return self.checkFolder(allocator, dir_fd, parent, true);
        };
        defer dir.close();
        if (new_entry) try fsopen.checkNewEntryAllowed(dir.fd);
    }

    fn checkFile(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd, path: []const u8) Error!void {
        try self.checkFolder(allocator, dir_fd, std.fs.path.dirname(path) orelse ".", true);
        self.at = path;
        const st = try fsopen.statAnyOptional(allocator, dir_fd, path, .{ .source = .project, .max_bytes = 0 }) orelse return;
        switch (st.kind) {
            .file => if (!self.force) return error.AlreadyExists,
            .symlink => return error.IsSymlink,
            else => return error.NotRegular,
        }
    }

    fn makeFolder(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd, path: []const u8) Error!void {
        var dir = fsopen.makeDirBeneath(allocator, dir_fd, path, .{ .source = .project, .max_bytes = 0 }) catch |err| {
            // What is in the way can be a folder above `path`. The check stops at it and names it.
            try self.checkFolder(allocator, dir_fd, path, false);
            self.at = path;
            return err;
        };
        dir.close();
    }

    fn writeTargets(self: *Plan, allocator: Allocator, dir_fd: fsopen.Fd) Error!GitignoreAction {
        for (STORE_DIRS) |path| try self.makeFolder(allocator, dir_fd, path);
        self.at = GITIGNORE_FILE;
        var gitignore = try prepareGitignore(allocator, dir_fd);
        defer gitignore.deinit(allocator);
        const action = try commitGitignore(allocator, dir_fd, &gitignore);
        for (self.files) |f| {
            if (std.fs.path.dirname(f.path)) |parent| try self.makeFolder(allocator, dir_fd, parent);
            self.at = f.path;
            try writeProjectFile(allocator, dir_fd, f, self.force);
        }
        return action;
    }

    fn printProblem(self: *const Plan, err: Error) void {
        const at = if (std.mem.eql(u8, self.at, ".")) "this folder" else self.at;
        switch (err) {
            error.AlreadyExists => std.debug.print("qpk init: '{s}' already exists (remove it or pass --force to overwrite)\n", .{at}),
            error.IsSymlink => std.debug.print("qpk init: '{s}' is a link, and qpk does not write through links. Remove it first\n", .{at}),
            error.NotDir => std.debug.print("qpk init: '{s}' must be a folder. Remove or rename what is there now\n", .{at}),
            error.NotRegular => std.debug.print("qpk init: '{s}' must be a normal file. Remove or rename what is there now\n", .{at}),
            error.AccessDenied => std.debug.print("qpk init: you have no permission to read or write '{s}'\n", .{at}),
            error.ReadOnlyFs => std.debug.print("qpk init: '{s}' is on a read-only disk\n", .{at}),
            error.NoSpace => std.debug.print("qpk init: no space on the disk for '{s}'\n", .{at}),
            error.TooLarge => std.debug.print("qpk init: '{s}' is larger than {d} KiB. Make it smaller\n", .{ at, GITIGNORE_MAX_BYTES / 1024 }),
            else => std.debug.print("qpk init: failed at '{s}': {s}\n", .{ at, @errorName(err) }),
        }
    }

    fn printRest(self: *const Plan, allocator: Allocator, dir_fd: fsopen.Fd, err: Error) fsopen.Error!void {
        // Only `quickpack.yaml` was missing, and now it is there: another command made this a project.
        if (err == error.AlreadyExists and self.template == null) return;
        const force = try self.needsForce(allocator, dir_fd);
        std.debug.print("qpk init: the project is not complete. Solve the problem, then run: qpk init{s}{s}{s} {s}\n", .{
            if (self.template != null) " --template " else "",
            if (self.template) |t| t.name else "",
            if (force) " --force" else "",
            self.pkg_name,
        });
        if (force) std.debug.print("qpk init: some files may have their new text already. --force replaces them again, so first copy a file that you want to keep\n", .{});
    }

    /// Whether the next run finds files of this plan.
    fn needsForce(self: *const Plan, allocator: Allocator, dir_fd: fsopen.Fd) fsopen.Error!bool {
        if (self.force) return true;
        for (self.files) |f| {
            if (try fsopen.statAnyOptional(allocator, dir_fd, f.path, .{ .source = .project, .max_bytes = 0 }) != null) return true;
        }
        return false;
    }
};

/// Writes a file that `Plan.check` allowed, and the folders above it. Without `force` it never replaces a file.
fn writeProjectFile(allocator: Allocator, dir_fd: fsopen.Fd, file: ProjectFile, force: bool) Plan.Error!void {
    var parent: ?fsopen.Dir = if (std.fs.path.dirname(file.path)) |dir| try fsopen.makeDirBeneath(allocator, dir_fd, dir, .{ .source = .project, .max_bytes = 0 }) else null;
    defer if (parent) |*p| p.close();
    const parent_fd = if (parent) |p| p.fd else dir_fd;
    const name = std.fs.path.basename(file.path);
    if (force) return fsopen.replaceFile(allocator, parent_fd, name, file.text, .{ .source = .project, .max_bytes = 0 });
    if (!try fsopen.createNewFile(allocator, parent_fd, name, file.text)) return error.AlreadyExists;
}

fn normalizeGitignorePattern(raw_line: []const u8) ?[]const u8 {
    const line = std.mem.trim(u8, raw_line, " \t\r");
    if (line.len == 0 or line[0] == '#') return null;
    var norm = line;
    if (norm.len > 1 and norm[0] == '/') norm = norm[1..];
    if (norm.len > 1 and norm[norm.len - 1] == '/') norm = norm[0 .. norm.len - 1];
    return norm;
}

fn existingContainsPattern(existing: []const u8, want: []const u8) bool {
    const want_norm = normalizeGitignorePattern(want) orelse return false;
    var lines = std.mem.splitScalar(u8, existing, '\n');
    while (lines.next()) |line| {
        const have_norm = normalizeGitignorePattern(line) orelse continue;
        if (std.mem.eql(u8, have_norm, want_norm)) return true;
    }
    return false;
}

fn detectLineEnding(existing: []const u8) []const u8 {
    return if (std.mem.indexOf(u8, existing, "\r\n") != null) "\r\n" else "\n";
}

/// Merge missing Quickpack rules into an existing `.gitignore`, preserving all existing bytes
/// verbatim and matching the file's existing line ending (`\r\n` vs `\n`).
/// Returns `null` when every required entry is already present (so the caller avoids rewriting).
pub fn mergeExistingGitignoreAlloc(allocator: Allocator, existing: []const u8) Allocator.Error!?[]u8 {
    var missing: [REQUIRED_GITIGNORE_ENTRIES.len][]const u8 = undefined;
    var missing_count: usize = 0;
    for (REQUIRED_GITIGNORE_ENTRIES) |entry| {
        if (!existingContainsPattern(existing, entry)) {
            missing[missing_count] = entry;
            missing_count += 1;
        }
    }
    if (missing_count == 0) return null;

    const eol = detectLineEnding(existing);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll(existing) catch return error.OutOfMemory;
    if (existing.len > 0) {
        if (existing[existing.len - 1] != '\n') {
            w.writeAll(eol) catch return error.OutOfMemory;
            w.writeAll(eol) catch return error.OutOfMemory;
        } else if (!std.mem.endsWith(u8, existing, "\r\n\r\n") and !std.mem.endsWith(u8, existing, "\n\n")) {
            w.writeAll(eol) catch return error.OutOfMemory;
        }
    }
    w.writeAll("# Quickpack (added by qpk init)") catch return error.OutOfMemory;
    w.writeAll(eol) catch return error.OutOfMemory;
    for (missing[0..missing_count]) |entry| {
        w.writeAll(entry) catch return error.OutOfMemory;
        w.writeAll(eol) catch return error.OutOfMemory;
    }
    const owned = try aw.toOwnedSlice();
    return owned;
}

/// Reads `.gitignore` and merges the missing entries, without a write. Refuses symlinks, non-regular
/// files, and more than `GITIGNORE_MAX_BYTES`, before or after the merge.
pub fn prepareGitignore(allocator: Allocator, dir_fd: fsopen.Fd) fsopen.Error!GitignorePlan {
    const st_opt = try fsopen.statOptional(allocator, dir_fd, GITIGNORE_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file);
    if (st_opt == null) {
        return .{ .action = .created };
    }
    const existing = try fsopen.readAlloc(allocator, dir_fd, GITIGNORE_FILE, .{
        .source = .project,
        .max_bytes = GITIGNORE_MAX_BYTES,
    });
    defer allocator.free(existing);

    const merged_opt = try mergeExistingGitignoreAlloc(allocator, existing);
    if (merged_opt) |merged| {
        if (merged.len > GITIGNORE_MAX_BYTES) {
            allocator.free(merged);
            return error.TooLarge;
        }
        return .{ .action = .updated, .bytes_to_write = merged };
    }
    return .{ .action = .unchanged };
}

/// Commit a prepared `.gitignore` plan. Preserves the existing file mode via `fsopen.replaceFile`.
pub fn commitGitignore(allocator: Allocator, dir_fd: fsopen.Fd, plan: *const GitignorePlan) fsopen.Error!GitignoreAction {
    switch (plan.action) {
        .unchanged => return .unchanged,
        .created => {
            if (try fsopen.createNewFile(allocator, dir_fd, GITIGNORE_FILE, DEFAULT_GITIGNORE)) {
                return .created;
            }
            var fallback = try prepareGitignore(allocator, dir_fd);
            defer fallback.deinit(allocator);
            if (fallback.action == .updated) {
                try fsopen.replaceFile(allocator, dir_fd, GITIGNORE_FILE, fallback.bytes_to_write.?, .{
                    .source = .project,
                    .max_bytes = 0,
                });
                return .updated;
            }
            return .unchanged;
        },
        .updated => {
            try fsopen.replaceFile(allocator, dir_fd, GITIGNORE_FILE, plan.bytes_to_write.?, .{
                .source = .project,
                .max_bytes = 0,
            });
            return .updated;
        },
    }
}

test "project_init: deriveDefaultPackageNameAlloc sanitizes folder names and falls back" {
    const a = std.testing.allocator;
    const cases = [_]struct { path: []const u8, want: []const u8 }{
        .{ .path = "/Users/dev/my-cool-app", .want = "my-cool-app" },
        .{ .path = "/Users/dev/my-cool-app/", .want = "my-cool-app" },
        .{ .path = "/Users/dev/My Cool App", .want = "My-Cool-App" },
        .{ .path = "/Users/dev/  foo@bar!baz  ", .want = "foo-bar-baz" },
        .{ .path = "/Users/dev/.git", .want = DEFAULT_PACKAGE_NAME },
        .{ .path = "/", .want = DEFAULT_PACKAGE_NAME },
        .{ .path = "", .want = DEFAULT_PACKAGE_NAME },
        .{ .path = "/tmp/...", .want = DEFAULT_PACKAGE_NAME },
    };
    for (cases) |tc| {
        const got = try deriveDefaultPackageNameAlloc(a, tc.path);
        defer a.free(got);
        try std.testing.expectEqualStrings(tc.want, got);
    }
}

test "project_init: renderInitManifestAlloc produces valid parseable starter quickpack.yaml" {
    const a = std.testing.allocator;
    const yaml_text = try renderInitManifestAlloc(a, "starter-app");
    defer a.free(yaml_text);

    var parsed = try manifest.Manifest.parseFromYaml(a, yaml_text);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("starter-app", parsed.name);
    try std.testing.expectEqualStrings(STARTER_SEMVER, parsed.version.?);
    try std.testing.expectEqual(@as(usize, 1), parsed.scripts.items.len);
    try std.testing.expectEqualStrings("info", parsed.scripts.items[0].name);
    try std.testing.expect(std.mem.indexOf(u8, yaml_text, "libquickmetal{ext}") != null);
    try std.testing.expect(std.mem.indexOf(u8, yaml_text, "#   license: Apache-2.0") != null);

    try std.testing.expectError(error.InvalidName, renderInitManifestAlloc(a, ""));
    try std.testing.expectError(error.InvalidName, renderInitManifestAlloc(a, "a/b"));
}

test "project_init: mergeExistingGitignoreAlloc preserves bytes, LF/CRLF line endings, and is idempotent" {
    const a = std.testing.allocator;
    const store_bare = STORE_DIR_ENTRY[0 .. STORE_DIR_ENTRY.len - 1];

    // 1. LF file without a final newline: preserves exact prefix, uses LF only for appended lines.
    {
        const old = "*.log\n/" ++ store_bare;
        const merged = (try mergeExistingGitignoreAlloc(a, old)).?;
        defer a.free(merged);
        try std.testing.expect(std.mem.startsWith(u8, merged, old));
        const suffix = merged[old.len..];
        const expected_suffix =
            "\n\n# Quickpack (added by qpk init)\n" ++
            HISTORY_DIR_ENTRY ++ "\n" ++
            manifest.ADAPTED_MANIFEST_FILE ++ "\n";
        try std.testing.expectEqualStrings(expected_suffix, suffix);
        try std.testing.expect(std.mem.indexOfScalar(u8, suffix, '\r') == null);
        try std.testing.expect((try mergeExistingGitignoreAlloc(a, merged)) == null);
    }

    // 2. CRLF file with trailing CRLF: preserves exact prefix, uses CRLF for blank line + all added lines.
    {
        const old = "build/\r\n!device.yaml\r\n";
        const merged = (try mergeExistingGitignoreAlloc(a, old)).?;
        defer a.free(merged);
        try std.testing.expect(std.mem.startsWith(u8, merged, old));
        const suffix = merged[old.len..];
        const expected_suffix =
            "\r\n# Quickpack (added by qpk init)\r\n" ++
            STORE_DIR_ENTRY ++ "\r\n" ++
            HISTORY_DIR_ENTRY ++ "\r\n" ++
            manifest.ADAPTED_MANIFEST_FILE ++ "\r\n";
        try std.testing.expectEqualStrings(expected_suffix, suffix);
        try std.testing.expect((try mergeExistingGitignoreAlloc(a, merged)) == null);
    }

    // 3. CRLF file without trailing CRLF: preserves exact prefix, closes line + blank line + entries with CRLF.
    {
        const old = "build/\r\n*.tmp";
        const merged = (try mergeExistingGitignoreAlloc(a, old)).?;
        defer a.free(merged);
        try std.testing.expect(std.mem.startsWith(u8, merged, old));
        const suffix = merged[old.len..];
        const expected_suffix =
            "\r\n\r\n# Quickpack (added by qpk init)\r\n" ++
            STORE_DIR_ENTRY ++ "\r\n" ++
            HISTORY_DIR_ENTRY ++ "\r\n" ++
            manifest.ADAPTED_MANIFEST_FILE ++ "\r\n";
        try std.testing.expectEqualStrings(expected_suffix, suffix);
    }

    // 4. DEFAULT_GITIGNORE already satisfies all required entries and omits project/user device files.
    try std.testing.expect((try mergeExistingGitignoreAlloc(a, DEFAULT_GITIGNORE)) == null);
    try std.testing.expect(std.mem.indexOf(u8, DEFAULT_GITIGNORE, "device.yaml") == null);
}

test "project_init: prepareGitignore and commitGitignore preserve mode, fail on oversized, and refuse symlinks" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(cwd);
    const dir_path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, &tmp.sub_path });
    defer a.free(dir_path);

    var dir = try fsopen.openDir(a, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    // 1. Missing .gitignore -> created with DEFAULT_GITIGNORE.
    {
        var p = try prepareGitignore(a, dir.fd);
        defer p.deinit(a);
        try std.testing.expectEqual(GitignoreAction.created, p.action);
        try std.testing.expectEqual(GitignoreAction.created, try commitGitignore(a, dir.fd, &p));
        const created_bytes = try fsopen.readAlloc(a, dir.fd, GITIGNORE_FILE, .{ .source = .project, .max_bytes = GITIGNORE_MAX_BYTES });
        defer a.free(created_bytes);
        try std.testing.expectEqualStrings(DEFAULT_GITIGNORE, created_bytes);
    }

    // 2. Re-running on DEFAULT_GITIGNORE -> unchanged.
    {
        var p = try prepareGitignore(a, dir.fd);
        defer p.deinit(a);
        try std.testing.expectEqual(GitignoreAction.unchanged, p.action);
        try std.testing.expectEqual(GitignoreAction.unchanged, try commitGitignore(a, dir.fd, &p));
    }

    // 3. Pre-existing .gitignore with custom modes (0664 and 0444) preserves exact permission bits.
    for ([_]u32{ 0o664, 0o444 }) |want_mode| {
        try fsopen.replaceFile(a, dir.fd, GITIGNORE_FILE, "custom-artifact/\n", .{ .source = .project, .max_bytes = 0 });
        try fsopen.chmodAtZ(dir.fd, GITIGNORE_FILE, want_mode);
        var p = try prepareGitignore(a, dir.fd);
        defer p.deinit(a);
        try std.testing.expectEqual(GitignoreAction.updated, p.action);
        try std.testing.expectEqual(GitignoreAction.updated, try commitGitignore(a, dir.fd, &p));
        const st = try fsopen.statNoFollow(a, dir.fd, GITIGNORE_FILE);
        try std.testing.expectEqual(want_mode, st.mode & 0o777);
        const updated_bytes = try fsopen.readAlloc(a, dir.fd, GITIGNORE_FILE, .{ .source = .project, .max_bytes = GITIGNORE_MAX_BYTES });
        defer a.free(updated_bytes);
        try std.testing.expect(std.mem.startsWith(u8, updated_bytes, "custom-artifact/\n"));
        try std.testing.expect(std.mem.indexOf(u8, updated_bytes, STORE_DIR_ENTRY ++ "\n") != null);
        try fsopen.chmodAtZ(dir.fd, GITIGNORE_FILE, 0o644);
    }

    // 4. A .gitignore that is too large, or would be after the merge (#2362), fails closed before any write.
    for ([_]usize{ GITIGNORE_MAX_BYTES + 16, GITIGNORE_MAX_BYTES }) |size| {
        const big = try a.alloc(u8, size);
        defer a.free(big);
        @memset(big, 'a');
        try fsopen.replaceFile(a, dir.fd, GITIGNORE_FILE, big, .{ .source = .project, .max_bytes = 0 });
        try std.testing.expectError(fsopen.Error.TooLarge, prepareGitignore(a, dir.fd));
    }

    // 5. Symlinked .gitignore -> refused with IsSymlink without writing through.
    try fsopen.replaceFile(a, dir.fd, "victim.txt", "keep\n", .{ .source = .project, .max_bytes = 0 });
    try fsopen.unlinkAtZ(dir.fd, GITIGNORE_FILE, false);
    try fsopen.createSymlinkAtZ(dir.fd, "victim.txt", GITIGNORE_FILE);
    try std.testing.expectError(fsopen.Error.IsSymlink, prepareGitignore(a, dir.fd));
    const victim_bytes = try fsopen.readAlloc(a, dir.fd, "victim.txt", .{ .source = .project, .max_bytes = 64 });
    defer a.free(victim_bytes);
    try std.testing.expectEqualStrings("keep\n", victim_bytes);
}

test "project_init: every template renders a valid manifest with no placeholder left" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (&TEMPLATES) |*t| {
        try std.testing.expectEqual(t, findTemplate(t.name).?);
        for ([_][]const u8{ "my-model", "3d", "123", "true" }) |name| {
            const files = try renderTemplate(arena, t, name, 7);
            for (files) |f| {
                // `@IDENT@` is a placeholder; `@import` and `@"name"` are Zig.
                for (f.text, 0..) |c, at| {
                    if (c == '@' and at + 1 < f.text.len) try std.testing.expect(!std.ascii.isUpper(f.text[at + 1]));
                }
            }
            const own_manifest = files[files.len - 1];
            try std.testing.expectEqualStrings(manifest.MANIFEST_FILE, own_manifest.path);
            var parsed = try manifest.Manifest.parseFromYaml(std.testing.allocator, own_manifest.text);
            defer parsed.deinit();
            try std.testing.expectEqualStrings(name, parsed.name);
        }
        try std.testing.expectError(error.InvalidName, renderTemplate(arena, t, "a/b", 7));
    }
    try std.testing.expect(findTemplate("model") == null);
}

test "project_init: zigPackageName and zigFingerprint follow the rules of build.zig.zon" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const long: [64]u8 = @splat('a');
    for ([_][2][]const u8{
        .{ "my-model", "my_model" },
        .{ "a.b", "a_b" },
        .{ "3d", "_3d" },
        .{ "test", "_test" },
        .{ "_", "__" },
        .{ &long, long[0..31] },
    }) |case| try std.testing.expectEqualStrings(case[1], try zigPackageName(arena, case[0]));

    // The fingerprints of packages that Zig itself checks.
    try std.testing.expectEqual(@as(u64, 0x3a344195933af2cb), zigFingerprint("quickengine", 0x933af2cb));
    try std.testing.expectEqual(@as(u64, 0xfdc7434333d273bf), zigFingerprint("quicksilver", 0x33d273bf));
    try std.testing.expectEqual(@as(u32, 1), @as(u32, @truncate(zigFingerprint("a", 0))));
    try std.testing.expectEqual(@as(u32, 0xffff_fffe), @as(u32, @truncate(zigFingerprint("a", 0xffff_ffff))));
}

fn testPlan(files: []const ProjectFile, force: bool) Plan {
    return .{ .template = &TEMPLATES[0], .pkg_name = "my-model", .files = files, .force = force };
}

test "error-path: zigPackageName, renderTemplate, Plan.check, Plan.writeProject" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir = try fsopen.openDir(std.testing.allocator, tmp.dir.handle, ".", .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    _ = try qsgate.run(struct {
        fn body(fa: Allocator, dir_fd: fsopen.Fd) !void {
            var arena_state = std.heap.ArenaAllocator.init(fa);
            defer arena_state.deinit();
            const arena = arena_state.allocator();
            _ = try zigPackageName(arena, "my-model");
            var plan = testPlan(try renderTemplate(arena, &TEMPLATES[0], "my-model", 7), true);
            try plan.check(fa, dir_fd);
            _ = try plan.writeProject(fa, dir_fd);
        }
    }.body, .{dir.fd});
    const again = [_]ProjectFile{.{ .path = "src/engine.zig", .text = "mine\n" }};
    var plan = testPlan(&again, false);
    try std.testing.expectError(error.AlreadyExists, plan.check(std.testing.allocator, dir.fd));
    try std.testing.expectError(error.AlreadyExists, plan.writeProject(std.testing.allocator, dir.fd));
}

test "project_init: a write that fails at any target leaves no quickpack.yaml, and the next run finishes the project" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const files = try renderTemplate(arena, &TEMPLATES[0], "my-model", 7);

    var targets: std.ArrayListUnmanaged([]const u8) = .empty;
    try targets.appendSlice(arena, &STORE_DIRS);
    try targets.append(arena, GITIGNORE_FILE);
    for (files) |f| try targets.append(arena, f.path);
    for (targets.items, 0..) |target, step| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir = try fsopen.openDir(arena, tmp.dir.handle, ".", .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();

        // A link stops the write of a folder and of a file. `check` does not run, as if the link came after it.
        if (std.fs.path.dirname(target)) |parent| {
            var made = try fsopen.makeDirBeneath(arena, dir.fd, parent, .{ .source = .project, .max_bytes = 0 });
            made.close();
        }
        const target_z = try arena.dupeSentinel(u8, target, 0);
        try fsopen.createSymlinkAtZ(dir.fd, "missing", target_z);

        var plan = testPlan(files, false);
        const want: Plan.Error = if (step <= STORE_DIRS.len) error.IsSymlink else error.AlreadyExists;
        try std.testing.expectError(want, plan.writeProject(arena, dir.fd));
        try std.testing.expectEqualStrings(target, plan.at);

        try fsopen.unlinkAtZ(dir.fd, target_z, false);
        try std.testing.expect(!try fsopen.existsNoFollowAt(arena, dir.fd, manifest.MANIFEST_FILE));
        const files_written = step > STORE_DIRS.len + 1;
        try std.testing.expectEqual(files_written, try plan.needsForce(arena, dir.fd));
        var next = testPlan(files, files_written);
        try next.check(arena, dir.fd);
        _ = try next.writeProject(arena, dir.fd);
        for (files) |f| {
            try std.testing.expectEqualStrings(f.text, try fsopen.readAlloc(arena, dir.fd, f.path, .{ .source = .project, .max_bytes = f.text.len }));
        }
    }
}

test "project_init: a folder that is in the way after the check is named itself (#2090)" {
    const a = std.testing.allocator;
    const files = [_]ProjectFile{ .{ .path = "src/deep/engine.zig", .text = "x\n" }, .{ .path = manifest.MANIFEST_FILE, .text = "y\n" } };
    for ([_][]const u8{ "src", manifest.STORE_DIR }) |in_the_way| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir = try fsopen.openDir(a, tmp.dir.handle, ".", .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();
        var plan = testPlan(&files, false);
        try plan.check(a, dir.fd);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = in_the_way, .data = "" });
        try std.testing.expectError(error.NotDir, plan.writeProject(a, dir.fd));
        try std.testing.expectEqualStrings(in_the_way, plan.at);
        try std.testing.expect(!try fsopen.existsNoFollowAt(a, dir.fd, manifest.MANIFEST_FILE));
    }
}

test "a folder whose full path is too long (#2090)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const home_env = @import("home_env.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var orig = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .typed, .max_bytes = 0 });
    defer orig.close();
    defer fsopen.changeDirFd(orig.fd) catch @panic("cannot go back to the first folder");
    try fsopen.changeDirFd(tmp.dir.handle);
    // Each step down is short.
    const step: [200]u8 = @splat('d');
    for (0..std.fs.max_path_bytes / step.len + 1) |_| {
        try std.Io.Dir.cwd().createDir(io, &step, .default_dir);
        try fsopen.changeDirPath(a, &step);
    }
    try std.testing.expectError(error.PathTooLong, home_env.currentFolder(a));
    try std.testing.expectError(error.PathTooLong, home_env.refuseQpkHomeAsProject(a, .{}));
    try std.testing.expectError(error.PathTooLong, resolvePackageNameAlloc(a, null));
    try std.testing.expectError(error.PathTooLong, @import("bin_links.zig").detectUserScopeGlobalDir(a, .{}, null));
    try std.testing.expectError(error.PathTooLong, @import("target_context.zig").resolveTargetContext(a, io, .{}, null, "cpu", null));
}

test "error-path: deriveDefaultPackageNameAlloc, resolvePackageNameAlloc, renderInitManifestAlloc, mergeExistingGitignoreAlloc, prepareGitignore, commitGitignore" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(cwd);
    const dir_path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, &tmp.sub_path });
    defer a.free(dir_path);

    var dir = try fsopen.openDir(a, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    const runs = try qsgate.run(struct {
        fn body(fa: Allocator, dir_fd: fsopen.Fd) !void {
            const d1 = try deriveDefaultPackageNameAlloc(fa, "/tmp/My Cool App");
            defer fa.free(d1);

            const r1 = try resolvePackageNameAlloc(fa, "explicit-app");
            defer fa.free(r1);

            const r2 = try resolvePackageNameAlloc(fa, null);
            defer fa.free(r2);

            const y = try renderInitManifestAlloc(fa, "oom-app");
            defer fa.free(y);

            if (try mergeExistingGitignoreAlloc(fa, "*.log\n")) |merged| {
                fa.free(merged);
            }

            var plan = try prepareGitignore(fa, dir_fd);
            defer plan.deinit(fa);
            _ = try commitGitignore(fa, dir_fd, &plan);
        }
    }.body, .{dir.fd});
    try std.testing.expect(runs >= 4);
}
