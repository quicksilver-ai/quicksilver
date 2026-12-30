// SPDX-License-Identifier: Apache-2.0
//! Project scaffolding for `qpk init` (`quickpack.yaml`, `.gitignore`, and `.quickpack/`).
//!
//! Modeled on `npm init`:
//! - Defaults `package.name` to the current directory basename (sanitized to `[A-Za-z0-9._-]`,
//!   falling back to `quicksilver-app`) when no `[name]` argument is given.
//! - Writes a clean starter `quickpack.yaml` (`schema: 1`, `package.name`, `package.version: 0.1.0`,
//!   starter `scripts.info`, and commented `description`/`license`/`libs`/`entrypoints` guidance).
//! - Sets up `.gitignore` with Quickpack (`.quickpack/`, `.qpk-history/`, `.quickpack-adapted.yaml`)
//!   and common Zig/OS/editor ignores. When `.gitignore` already exists as a regular file, reads
//!   and merges before creating `quickpack.yaml` or `.quickpack/`, preserves existing bytes, file
//!   mode, and line endings (CRLF or LF), and appends only missing Quickpack entries.
//! - With `--template`, writes the files of one of `TEMPLATES` instead of the bare `quickpack.yaml`.
//! - Refuses symlinks, non-regular files, and oversized `.gitignore` fail-closed via `fsopen`.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const declaration = @import("declaration.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

pub const GITIGNORE_FILE = ".gitignore";
pub const DEFAULT_PACKAGE_NAME = "quicksilver-app";
pub const STARTER_SEMVER = "0.1.0";
pub const GITIGNORE_MAX_BYTES: usize = 512 * 1024;

const STORE_DIR_ENTRY = manifest.STORE_DIR_GITIGNORE;
const HISTORY_DIR_ENTRY = fetcher.HISTORY_DIR ++ "/";

pub const INIT_TEMPLATE_COMMENTS =
    \\
    \\# Optional package metadata (fill in before publishing):
    \\#   description: "Short summary of this package"
    \\#   license: Apache-2.0
    \\
    \\# Optional dependencies (or run `qpk add <owner>/<repo>` / `qpk add backend:metal`):
    \\# libs:
    \\#   example:
    \\#     source: github
    \\#     repo: owner/repo
    \\#     version: ^0.1.0
    \\
    \\# Optional per-endpoint module entrypoints (`qpk resolve [--endpoint <metal|cuda|cpu>]`):
    \\# entrypoints:
    \\#   default:
    \\#     library: zig-out/lib/libquickmetal{ext}
    \\#     symbol: qs_backend_plugin_init_v3
    \\#   metal:
    \\#     library: zig-out/lib/libquickmetal{ext}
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
pub fn resolvePackageNameAlloc(allocator: Allocator, io: std.Io, explicit_opt: ?[]const u8) ![]u8 {
    if (explicit_opt) |explicit| return allocator.dupe(u8, explicit);
    const cwd = try std.process.currentPathAlloc(io, allocator);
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
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ base_yaml, INIT_TEMPLATE_COMMENTS });
}

/// One file that `qpk init` writes. `path` is relative to the project folder.
pub const ProjectFile = struct {
    path: []const u8,
    text: []const u8,
};

pub const Template = struct {
    name: []const u8,
    summary: []const u8,
    /// With `@…@` placeholders, which `renderTemplate` fills in.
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
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-zig/quickpack.yaml.tmpl") },
            .{ .path = "build.zig", .text = @embedFile("templates/model-zig/build.zig.tmpl") },
            .{ .path = "src/engine.zig", .text = @embedFile("templates/model-zig/src/engine.zig.tmpl") },
            .{ .path = "src/model.zig", .text = @embedFile("templates/model-zig/src/model.zig.tmpl") },
        } ++ MODEL_FILES),
    },
    .{
        .name = "model-c",
        .summary = "The same model engine, in C.",
        .files = &([_]ProjectFile{
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-c/quickpack.yaml.tmpl") },
            .{ .path = "build.zig", .text = @embedFile("templates/model-c/build.zig.tmpl") },
            .{ .path = "src/model.c", .text = @embedFile("templates/model-c/src/model.c.tmpl") },
        } ++ NATIVE_MODEL_FILES),
    },
    .{
        .name = "model-cpp",
        .summary = "The same model engine, in C++.",
        .files = &([_]ProjectFile{
            .{ .path = manifest.MANIFEST_FILE, .text = @embedFile("templates/model-cpp/quickpack.yaml.tmpl") },
            .{ .path = "build.zig", .text = @embedFile("templates/model-cpp/build.zig.tmpl") },
            .{ .path = "src/model.cpp", .text = @embedFile("templates/model-cpp/src/model.cpp.tmpl") },
        } ++ NATIVE_MODEL_FILES),
    },
};

/// The quicksilver archive that the templates build with. A commit cannot name its own hash, so this is an older
/// commit. `scripts/test-qpk-init-template.py` builds each template with it, and requires that it contains the
/// previous qpk release. So the pull request with a new qpk version moves it.
const TEMPLATE_QUICKSILVER_COMMIT = "9ea0f1ac8425b1f402407a0813ba8ee455a05d7b";
const TEMPLATE_QUICKSILVER_HASH = "quicksilver-0.1.0-v3PSMwCVLwOlhePLxq7CSc7bYXXOtcQpsxMEMZKOsHJG";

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
    if (!manifest.isSafeName(pkg_name)) return error.InvalidName;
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

/// Refuses a target that exists, unless `force` replaces it. A link, also as a folder on the way, is always refused.
pub fn checkTarget(allocator: Allocator, dir_fd: fsopen.Fd, path: []const u8, force: bool) (fsopen.Error || error{AlreadyExists})!void {
    const st = try fsopen.statAnyOptional(allocator, dir_fd, path, .{ .source = .project, .max_bytes = 0 }) orelse return;
    switch (st.kind) {
        .file => if (!force) return error.AlreadyExists,
        .symlink => return error.IsSymlink,
        else => return error.NotRegular,
    }
}

/// Writes a file that `checkTarget` allowed, and the folders above it. Without `force` it never replaces a file.
pub fn writeProjectFile(allocator: Allocator, dir_fd: fsopen.Fd, file: ProjectFile, force: bool) (fsopen.Error || error{AlreadyExists})!void {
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

/// Fail-closed preflight for `.gitignore`: allows absent or regular file; rejects symlink / dir / special.
pub fn inspectGitignore(allocator: Allocator, dir_fd: fsopen.Fd) fsopen.Error!void {
    _ = try fsopen.statOptional(allocator, dir_fd, GITIGNORE_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file);
}

/// Read and merge `.gitignore` before any project files are created, so symlinks, non-regular
/// files, or oversized `.gitignore` (> 512 KiB) fail closed without leaving a half-created project.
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
        return .{ .action = .updated, .bytes_to_write = merged };
    }
    return .{ .action = .unchanged };
}

/// Commit a prepared `.gitignore` plan after `quickpack.yaml` and `.quickpack/` are in place.
/// Preserves the existing file mode via `fsopen.replaceFile`.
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

    // 4. Oversized .gitignore (> 512 KiB) fails closed during prepareGitignore before any write.
    {
        const big = try a.alloc(u8, GITIGNORE_MAX_BYTES + 16);
        defer a.free(big);
        @memset(big, 'a');
        try fsopen.replaceFile(a, dir.fd, GITIGNORE_FILE, big, .{ .source = .project, .max_bytes = 0 });
        try std.testing.expectError(fsopen.Error.TooLarge, prepareGitignore(a, dir.fd));
    }

    // 5. Symlinked .gitignore -> refused with IsSymlink without writing through.
    try fsopen.replaceFile(a, dir.fd, "victim.txt", "keep\n", .{ .source = .project, .max_bytes = 0 });
    try fsopen.unlinkAtZ(dir.fd, GITIGNORE_FILE, false);
    try fsopen.createSymlinkAtZ(dir.fd, "victim.txt", GITIGNORE_FILE);
    try std.testing.expectError(fsopen.Error.IsSymlink, inspectGitignore(a, dir.fd));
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
            try std.testing.expectEqualStrings(manifest.MANIFEST_FILE, files[0].path);
            var parsed = try manifest.Manifest.parseFromYaml(std.testing.allocator, files[0].text);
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

test "error-path: zigPackageName, renderTemplate, checkTarget, writeProjectFile" {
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
            const files = try renderTemplate(arena, &TEMPLATES[0], "my-model", 7);
            try checkTarget(fa, dir_fd, files[2].path, true);
            try writeProjectFile(fa, dir_fd, files[2], true);
        }
    }.body, .{dir.fd});
    const again: ProjectFile = .{ .path = "src/engine.zig", .text = "mine\n" };
    try std.testing.expectError(error.AlreadyExists, checkTarget(std.testing.allocator, dir.fd, again.path, false));
    try std.testing.expectError(error.AlreadyExists, writeProjectFile(std.testing.allocator, dir.fd, again, false));
}

test "error-path: deriveDefaultPackageNameAlloc, resolvePackageNameAlloc, renderInitManifestAlloc, mergeExistingGitignoreAlloc, inspectGitignore, prepareGitignore, commitGitignore" {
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
        fn body(fa: Allocator, io_arg: std.Io, dir_fd: fsopen.Fd) !void {
            const d1 = try deriveDefaultPackageNameAlloc(fa, "/tmp/My Cool App");
            defer fa.free(d1);

            const r1 = try resolvePackageNameAlloc(fa, io_arg, "explicit-app");
            defer fa.free(r1);

            const r2 = try resolvePackageNameAlloc(fa, io_arg, null);
            defer fa.free(r2);

            const y = try renderInitManifestAlloc(fa, "oom-app");
            defer fa.free(y);

            if (try mergeExistingGitignoreAlloc(fa, "*.log\n")) |merged| {
                fa.free(merged);
            }

            try inspectGitignore(fa, dir_fd);
            var plan = try prepareGitignore(fa, dir_fd);
            defer plan.deinit(fa);
            _ = try commitGitignore(fa, dir_fd, &plan);
        }
    }.body, .{ io, dir.fd });
    try std.testing.expect(runs >= 4);
}
