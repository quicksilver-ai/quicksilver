// SPDX-License-Identifier: Apache-2.0
//! Single-owner schema-2 recipe loader, sealer, and chain selector (`#826` S1, R3/R6/R11).
//!
//! `quickdevice` owns:
//! - Reading each recipe YAML file ONCE with a single size cap (`MAX_RECIPE_FILE_BYTES`).
//! - Allowing ONLY root keys `recipe:`, `target:`, and the caller's `payload_key` (e.g. `"serve"`).
//! - Parsing `recipe:` (`schema: 2`, optional `extends:`, optional `description:`, refusing `name`
//!   because identity is derived from `<backend>/<stem>[@variant]`) and `target:` (via
//!   `devmatch.parseTargetMap`).
//! - Enforcing the backend folder rule (`recipes/<backend>/*.yaml` sets `target.endpoint`; a
//!   file whose explicit `target.endpoint` disagrees with its folder is refused).
//! - Sealing the full set via `devmatch.seal` (duplicate names, missing parents, cycles, overlaps).
//! - Returning each payload block unparsed alongside its file path and SHA-256 hex digest.
//! - Selecting the active chain (`selectChain`) with match/forced/none rule and first failed
//!   predicate for every other recipe, enforcing attested features even on forced recipes.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const backend_catalog = @import("backend_catalog");
const prof = @import("profile.zig");
const devmatch = @import("devmatch.zig");
const resolve = @import("resolve.zig");

const Allocator = std.mem.Allocator;

pub const RECIPE_SCHEMA_VERSION: i64 = 2;
pub const MAX_RECIPE_FILE_BYTES: usize = 2 * 1024 * 1024;

pub const LoadError = error{
    UnknownRootKey,
    MissingRecipeSection,
    UnexpectedRecipeName,
    ExtendsRequiresPath,
    MissingRecipeSchema,
    UnsupportedRecipeSchema,
    UnknownRecipeKey,
    MissingTargetSection,
    FolderEndpointMismatch,
    InvalidYaml,
} || devmatch.ParseError || devmatch.SealError || fsopen.Error || Allocator.Error;

pub const SelectError = error{
    RecipeNotFound,
    AmbiguousRecipeName,
    VariantNotFound,
    AttestedFeatureNotObserved,
} || Allocator.Error;

pub const RecipeSource = enum {
    package,
    project,
};

pub const SkippedEntry = struct {
    path: []const u8,
    reason: []const u8,

    pub fn deinit(self: *SkippedEntry, allocator: Allocator) void {
        prof.freeStr(allocator, self.path);
        prof.freeStr(allocator, self.reason);
        self.* = undefined;
    }
};

pub const RecipeBuffer = struct {
    path: []const u8,
    bytes: []const u8,
};

pub const LoadedRecipe = struct {
    name: []const u8 = "",
    extends: ?[]const u8 = null,
    /// Optional `@<variant>` parsed from `<device>@<variant>.yaml` (R11, #826); `null` for plain files.
    variant: ?[]const u8 = null,
    target: devmatch.Target = .{},
    path: []const u8 = "",
    sha256: [64]u8 = @splat('0'),
    /// Unparsed raw bytes of the `<payload_key>:` top-level YAML block (empty if omitted).
    payload_raw: []const u8 = "",
    /// Origin layer (`package` = embedded/engine package, `project` = local project `./recipes`).
    source: RecipeSource = .project,

    pub fn deinit(self: *LoadedRecipe, allocator: Allocator) void {
        prof.freeStr(allocator, self.name);
        if (self.extends) |e| prof.freeStr(allocator, e);
        if (self.variant) |v| prof.freeStr(allocator, v);
        self.target.deinit(allocator);
        prof.freeStr(allocator, self.path);
        prof.freeStr(allocator, self.payload_raw);
        self.* = .{};
    }
};

pub const RecipeSet = struct {
    recipes: []LoadedRecipe = &.{},
    match_entries: []devmatch.Entry = &.{},
    sealed: devmatch.SealedSet = .{ .entries = &.{} },
    /// Non-backend files/subdirectories encountered under a `recipes/` root and skipped per R11.
    skipped: []SkippedEntry = &.{},
    /// The package layer had a recipe, even if project recipes replaced all of them.
    has_package_recipes: bool = false,

    pub fn deinit(self: *RecipeSet, allocator: Allocator) void {
        for (self.recipes) |*r| r.deinit(allocator);
        if (self.recipes.len > 0) allocator.free(self.recipes);
        if (self.match_entries.len > 0) allocator.free(self.match_entries);
        for (self.skipped) |*sk| sk.deinit(allocator);
        if (self.skipped.len > 0) allocator.free(self.skipped);
        self.* = .{};
    }
};

pub const ChainRule = enum {
    matched,
    forced,
    none,
};

pub const RecipeMismatch = struct {
    index: usize,
    name: []const u8,
    path: []const u8,
    outcome: devmatch.MatchOutcome,
};

pub const SelectDiagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const SelectDiagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn clear(self: *SelectDiagnostic) void {
        self.len = 0;
    }
};

pub const Selection = struct {
    /// Indices into `RecipeSet.recipes`, ordered from root parent to most-specific winner.
    chain: []usize = &.{},
    rule: ChainRule = .none,
    /// First failed predicate for every recipe not in `chain` (sorted deterministically by path, name).
    mismatches: []RecipeMismatch = &.{},

    pub fn deinit(self: *Selection, allocator: Allocator) void {
        if (self.chain.len > 0) allocator.free(self.chain);
        if (self.mismatches.len > 0) allocator.free(self.mismatches);
        self.* = .{};
    }
};

fn isYamlFileName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".yaml") or std.mem.endsWith(u8, name, ".yml");
}

fn strLess(_: void, a: []u8, b: []u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Detects an implicit backend endpoint from a `recipes/<backend>/<file>.yaml` directory layout.
pub fn folderBackendForPath(path: []const u8) ?[]const u8 {
    const parent = std.fs.path.dirname(path) orelse return null;
    const base = std.fs.path.basename(parent);
    return resolve.canonicalBackendName(base);
}

/// Extracts `<variant>` from a `<device>@<variant>.yaml` filename (R11, #826).
/// Returns `null` for plain files without `@`. Rejects empty base/variant, multiple `@`,
/// or invalid recipe-name characters with `error.InvalidName`.
pub fn parseFilenameVariant(path: []const u8) devmatch.ParseError!?[]const u8 {
    const base = std.fs.path.basename(path);
    const stem = if (std.mem.endsWith(u8, base, ".yaml"))
        base[0 .. base.len - 5]
    else if (std.mem.endsWith(u8, base, ".yml"))
        base[0 .. base.len - 4]
    else
        base;
    const at = std.mem.indexOfScalar(u8, stem, '@') orelse return null;
    try devmatch.validateRecipeName(stem);
    return stem[at + 1 ..];
}

/// Extracts the raw unparsed byte slice of top-level YAML block `<key>:` from `text`.
/// Starts at the `<key>:` line and extends until the next non-indented top-level key or EOF.
pub fn extractTopLevelBlockRaw(text: []const u8, key: []const u8) ?[]const u8 {
    if (key.len == 0) return null;
    var pos: usize = 0;
    var start_opt: ?usize = null;
    while (pos < text.len) {
        const line_end_rel = std.mem.indexOfScalar(u8, text[pos..], '\n');
        const line_end = if (line_end_rel) |rel| pos + rel else text.len;
        const next_pos = if (line_end_rel != null) line_end + 1 else text.len;
        const line = std.mem.trimEnd(u8, text[pos..line_end], "\r");

        if (start_opt == null) {
            if (line.len > key.len and std.mem.startsWith(u8, line, key) and line[key.len] == ':') {
                const after = line[key.len + 1 ..];
                if (after.len == 0 or after[0] == ' ' or after[0] == '\t' or after[0] == '#') {
                    start_opt = pos;
                }
            }
        } else {
            // A non-empty, non-comment, column-0 line ends the top-level block.
            if (line.len > 0 and line[0] != ' ' and line[0] != '\t' and line[0] != '#') {
                return std.mem.trimEnd(u8, text[start_opt.?..pos], "\r\n");
            }
        }
        pos = next_pos;
    }
    if (start_opt) |s| {
        return std.mem.trimEnd(u8, text[s..], "\r\n");
    }
    return null;
}

fn findKeyLine(map: *const qsyaml.Map, key: []const u8) ?usize {
    const idx = map.entries.getIndex(key) orelse return null;
    if (idx >= map.key_spans.items.len) return null;
    return map.key_spans.items[idx].line;
}

/// Single schema-2 recipe parser shared by file-based `loadRecipes` (including `quickdevice check`)
/// and path-less in-memory buffer loading (`loadRecipesFromBuffers` / C ABI `qs_device_select_yaml`).
///
/// - File-backed recipes (`path_opt != null`) derive identity from `<backend>/<stem>[@variant]`
///   (or `<stem>[@variant]` outside a backend folder when no `target.endpoint` is set) and resolve
///   `extends:` as a bare stem in the same backend folder or a full `<backend>/<stem>`.
/// - Path-less buffers (`path_opt == null`) receive identity `buffer/<n>` (0-based input order)
///   and refuse `extends:` with `error.ExtendsRequiresPath`.
fn parseSchema2RecipeBytes(
    allocator: Allocator,
    raw: []const u8,
    path_opt: ?[]const u8,
    buffer_index_opt: ?usize,
    payload_key: ?[]const u8,
) LoadError!LoadedRecipe {
    var doc = qsyaml.parse(allocator, raw, .{}) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return error.InvalidYaml;
    };
    defer doc.deinit();

    return parseSchema2RecipeDoc(allocator, &doc, raw, path_opt, buffer_index_opt, payload_key);
}

fn parseSchema2RecipeDoc(
    allocator: Allocator,
    doc: *const qsyaml.Document,
    raw: []const u8,
    path_opt: ?[]const u8,
    buffer_index_opt: ?usize,
    payload_key: ?[]const u8,
) LoadError!LoadedRecipe {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    const root_map = doc.asMap(null) catch return error.InvalidYaml;

    // Strict root-key allow-list: ONLY `recipe`, `target`, and optional `payload_key`.
    var rit = root_map.entries.iterator();
    while (rit.next()) |kv| {
        const k = kv.key_ptr.*;
        const allowed = std.mem.eql(u8, k, "recipe") or
            std.mem.eql(u8, k, "target") or
            (payload_key != null and std.mem.eql(u8, k, payload_key.?));
        if (!allowed) return error.UnknownRootKey;
    }

    const recipe_node = root_map.get("recipe") orelse return error.MissingRecipeSection;
    const recipe_key_line = findKeyLine(root_map, "recipe") orelse 0;
    const recipe_map = switch (recipe_node.*) {
        .map => |*m| blk_rm: {
            // Inline flow map `recipe: {...}` starts on the same line as `recipe:`.
            if (m.line == recipe_key_line) return error.InvalidYaml;
            break :blk_rm m;
        },
        else => return error.InvalidYaml,
    };

    var schema_opt: ?i64 = null;
    var extends_opt: ?[]const u8 = null;

    var rmit = recipe_map.entries.iterator();
    while (rmit.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr;
        if (std.mem.eql(u8, k, "name")) {
            // Schema 2 derives identity from path `<backend>/<stem>[@variant]` (or `buffer/<n>`
            // for path-less buffers) and always refuses `recipe.name` (#826 S1c).
            return error.UnexpectedRecipeName;
        } else if (std.mem.eql(u8, k, "schema")) {
            schema_opt = v.asInt(i64, "recipe.schema", null) catch return error.InvalidYaml;
        } else if (std.mem.eql(u8, k, "extends")) {
            const s = v.asString("recipe.extends", null) catch return error.InvalidYaml;
            if (path_opt == null) return error.ExtendsRequiresPath;
            try devmatch.validateRecipeName(s);
            extends_opt = s;
        } else if (std.mem.eql(u8, k, "description")) {
            _ = v.asString("recipe.description", null) catch return error.InvalidYaml;
        } else {
            return error.UnknownRecipeKey;
        }
    }

    const schema_ver = schema_opt orelse return error.MissingRecipeSchema;
    if (schema_ver != RECIPE_SCHEMA_VERSION) return error.UnsupportedRecipeSchema;

    const target_node = root_map.get("target") orelse return error.MissingTargetSection;
    const target_key_line = findKeyLine(root_map, "target") orelse 0;
    const target_map = switch (target_node.*) {
        .map => |*m| blk_tm: {
            // Inline flow map `target: {...}` starts on the same line as `target:`.
            if (m.line == target_key_line) return error.MissingTargetSection;
            break :blk_tm m;
        },
        else => return error.MissingTargetSection,
    };

    const folder_ep: ?[]const u8 = if (path_opt) |p| folderBackendForPath(p) else null;
    var target: devmatch.Target = if (target_map.entries.count() == 0 and folder_ep != null)
        .{}
    else
        try devmatch.parseTargetMap(allocator, target_map);
    errdefer target.deinit(allocator);

    // Backend folder (`recipes/<backend>/`) sets `target.endpoint`; disagreement is refused.
    if (folder_ep) |fep| {
        if (target.endpoint) |explicit_ep| {
            if (!std.ascii.eqlIgnoreCase(explicit_ep, fep)) {
                return error.FolderEndpointMismatch;
            }
        } else {
            target.endpoint = try prof.dupStr(allocator, fep);
            try target.validate();
        }
    }

    const payload_raw: []const u8 = if (payload_key) |pk| blk: {
        if (root_map.get(pk) != null) {
            if (extractTopLevelBlockRaw(raw, pk)) |slice| {
                break :blk try prof.dupStr(allocator, slice);
            }
        }
        break :blk "";
    } else "";
    errdefer prof.freeStr(allocator, payload_raw);

    var out: LoadedRecipe = .{
        .target = target,
        .sha256 = sha_hex,
        .payload_raw = payload_raw,
    };
    errdefer {
        prof.freeStr(allocator, out.name);
        if (out.extends) |e| prof.freeStr(allocator, e);
        if (out.variant) |v| prof.freeStr(allocator, v);
        prof.freeStr(allocator, out.path);
    }

    if (path_opt) |path| {
        // Derive recipe identity from path: `<backend>/<stem>[@variant]` (or `<stem>[@variant]`
        // when neither folder backend nor `target.endpoint` is set).
        const base_name = std.fs.path.basename(path);
        const stem = if (std.mem.endsWith(u8, base_name, ".yaml"))
            base_name[0 .. base_name.len - 5]
        else if (std.mem.endsWith(u8, base_name, ".yml"))
            base_name[0 .. base_name.len - 4]
        else
            base_name;
        if (std.mem.indexOfScalar(u8, stem, '/') != null) return error.InvalidName;
        try devmatch.validateRecipeName(stem);

        const backend_prefix: ?[]const u8 = folder_ep orelse if (target.endpoint) |ep|
            resolve.canonicalBackendName(ep)
        else
            null;
        const variant_opt = try parseFilenameVariant(path);

        out.name = if (backend_prefix) |bp|
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ bp, stem })
        else
            try prof.dupStr(allocator, stem);
        out.extends = if (extends_opt) |e| blk_ext: {
            if (std.mem.indexOfScalar(u8, e, '/') != null) {
                break :blk_ext try prof.dupStr(allocator, e);
            } else if (backend_prefix) |bp| {
                break :blk_ext try std.fmt.allocPrint(allocator, "{s}/{s}", .{ bp, e });
            } else {
                break :blk_ext try prof.dupStr(allocator, e);
            }
        } else null;
        out.variant = if (variant_opt) |v| try prof.dupStr(allocator, v) else null;
        out.path = try prof.dupStr(allocator, path);
    } else {
        out.name = try std.fmt.allocPrint(allocator, "buffer/{d}", .{buffer_index_opt orelse 0});
    }
    return out;
}

/// Loads all schema-2 recipes from `paths` (each path may be a `.yaml` file or a directory
/// such as `recipes/`), reading each file once with a single 2 MiB size cap, returning each
/// `<payload_key>:` block unparsed with path + SHA-256, and sealing the full set (#826).
pub fn loadRecipes(
    allocator: Allocator,
    io: std.Io,
    paths: []const []const u8,
    payload_key: ?[]const u8,
    conflict_out: ?*devmatch.SealConflict,
) LoadError!RecipeSet {
    return loadRecipesWithBuffersAndDetail(allocator, io, &.{}, paths, payload_key, conflict_out, null, null);
}

/// Loads and seals named in-memory schema-2 recipe buffers (e.g. build-time embedded package
/// recipes) combined with optional on-disk `paths` (e.g. `./recipes`) through the single
/// schema-2 parser (`parseSchema2RecipeBytes`), preserving path identity `<backend>/<stem>[@variant]`
/// and allowing on-disk project recipes to `extends:` embedded package recipes (#824/#826).
pub fn loadRecipesWithBuffers(
    allocator: Allocator,
    io: std.Io,
    embedded: []const RecipeBuffer,
    paths: []const []const u8,
    payload_key: ?[]const u8,
    conflict_out: ?*devmatch.SealConflict,
) LoadError!RecipeSet {
    return loadRecipesWithBuffersAndDetail(allocator, io, embedded, paths, payload_key, conflict_out, null, null);
}

/// Same as `loadRecipes`, additionally capturing an owned human-readable seal conflict detail
/// (formatted before `errdefer` frees recipe names) and the failing file path on I/O or parse errors.
pub fn loadRecipesWithDetail(
    allocator: Allocator,
    io: std.Io,
    paths: []const []const u8,
    payload_key: ?[]const u8,
    conflict_out: ?*devmatch.SealConflict,
    seal_detail_out: ?*?[]u8,
    failed_path_out: ?*?[]u8,
) LoadError!RecipeSet {
    return loadRecipesWithBuffersAndDetail(allocator, io, &.{}, paths, payload_key, conflict_out, seal_detail_out, failed_path_out);
}

pub fn loadRecipesWithBuffersAndDetail(
    allocator: Allocator,
    io: std.Io,
    embedded: []const RecipeBuffer,
    paths: []const []const u8,
    payload_key: ?[]const u8,
    conflict_out: ?*devmatch.SealConflict,
    seal_detail_out: ?*?[]u8,
    failed_path_out: ?*?[]u8,
) LoadError!RecipeSet {
    return loadRecipesLayered(allocator, io, embedded, &.{}, paths, payload_key, conflict_out, seal_detail_out, failed_path_out);
}

fn isBackendFolderName(name: []const u8) bool {
    for (backend_catalog.ALL_BACKEND_SHORTHANDS) |be| {
        if (std.mem.eql(u8, name, be)) return true;
    }
    return false;
}

fn formatSkippedDisplayPath(allocator: Allocator, trimmed_dir: []const u8, name: []const u8, is_dir: bool) Allocator.Error![]u8 {
    var base = trimmed_dir;
    while (std.mem.startsWith(u8, base, "./")) base = base[2..];
    if (base.len == 0 or std.mem.eql(u8, base, ".")) {
        return if (is_dir)
            std.fmt.allocPrint(allocator, "{s}/", .{name})
        else
            allocator.dupe(u8, name);
    }
    return if (is_dir)
        std.fmt.allocPrint(allocator, "{s}/{s}/", .{ base, name })
    else
        std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, name });
}

fn skippedLess(_: void, a: SkippedEntry, b: SkippedEntry) bool {
    return std.mem.order(u8, a.path, b.path) == .lt;
}

fn appendSkipped(
    allocator: Allocator,
    skipped: *std.ArrayListUnmanaged(SkippedEntry),
    display_path: []const u8,
    reason: []const u8,
) Allocator.Error!void {
    try skipped.ensureUnusedCapacity(allocator, 1);
    const p = try allocator.dupe(u8, display_path);
    errdefer allocator.free(p);
    const r = try allocator.dupe(u8, reason);
    errdefer allocator.free(r);
    skipped.appendAssumeCapacity(.{ .path = p, .reason = r });
}

/// Single-owner R11 layered schema-2 recipe loader (`#826` / `#824`):
/// - Walks ONLY `<dir>/<backend>/*.{yaml,yml}` (for `<backend>` in `ALL_BACKEND_SHORTHANDS`),
///   recording skipped loose files and non-backend folders in `RecipeSet.skipped`.
/// - Loads `embedded` buffers + `package_paths` as `.package`, then `project_paths` as `.project`.
/// - When a `.project` recipe has the same identity (`<backend>/<stem>[@variant]`) as a `.package`
///   recipe, the project recipe overrides the package recipe (identical bytes or not).
/// - Duplicate identities within the same layer still fail closed with `error.DuplicateEntry`.
pub fn loadRecipesLayered(
    allocator: Allocator,
    io: std.Io,
    embedded: []const RecipeBuffer,
    package_paths: []const []const u8,
    project_paths: []const []const u8,
    payload_key: ?[]const u8,
    conflict_out: ?*devmatch.SealConflict,
    seal_detail_out: ?*?[]u8,
    failed_path_out: ?*?[]u8,
) LoadError!RecipeSet {
    _ = io;
    if (seal_detail_out) |slot| slot.* = null;
    if (failed_path_out) |slot| slot.* = null;

    const NOT_IN_BACKEND_REASON = "not in a backend folder";
    const DirWork = struct { path: []u8, is_backend: bool };
    const LayerSpec = struct { paths: []const []const u8, source: RecipeSource };
    const layers = [_]LayerSpec{
        .{ .paths = package_paths, .source = .package },
        .{ .paths = project_paths, .source = .project },
    };

    var skipped_list: std.ArrayListUnmanaged(SkippedEntry) = .empty;
    errdefer {
        for (skipped_list.items) |*sk| sk.deinit(allocator);
        skipped_list.deinit(allocator);
    }

    var loaded: std.ArrayListUnmanaged(LoadedRecipe) = .empty;
    errdefer {
        for (loaded.items) |*r| r.deinit(allocator);
        loaded.deinit(allocator);
    }

    var has_package_recipes = embedded.len > 0;

    // 1. Embedded package recipes (`source = .package`).
    for (embedded) |buf| {
        try loaded.ensureUnusedCapacity(allocator, 1);
        var rec = parseSchema2RecipeBytes(allocator, buf.bytes, buf.path, null, payload_key) catch |err| {
            if (failed_path_out) |slot| slot.* = allocator.dupe(u8, buf.path) catch null;
            return err;
        };
        rec.source = .package;
        loaded.appendAssumeCapacity(rec);
    }

    // 2. On-disk layers (`.package` then `.project`), single R11 walk + read.
    for (layers) |layer| {
        var file_paths: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (file_paths.items) |p| allocator.free(p);
            file_paths.deinit(allocator);
        }
        var dir_queue: std.ArrayListUnmanaged(DirWork) = .empty;
        defer {
            for (dir_queue.items) |dw| allocator.free(dw.path);
            dir_queue.deinit(allocator);
        }

        for (layer.paths) |p| {
            const st = fsopen.statNoFollow(allocator, fsopen.CWD, p) catch |err| switch (err) {
                fsopen.Error.NotFound => {
                    // Missing `recipes/` folder counts as empty (R11); explicit `.yaml` file is an error.
                    if (isYamlFileName(p)) {
                        if (failed_path_out) |slot| slot.* = allocator.dupe(u8, p) catch null;
                        return err;
                    }
                    continue;
                },
                else => {
                    if (failed_path_out) |slot| slot.* = allocator.dupe(u8, p) catch null;
                    return err;
                },
            };
            if (st.kind != .directory) {
                try file_paths.ensureUnusedCapacity(allocator, 1);
                file_paths.appendAssumeCapacity(try allocator.dupe(u8, p));
            } else {
                const trimmed = std.mem.trimEnd(u8, p, "/");
                const is_be = isBackendFolderName(std.fs.path.basename(trimmed));
                try dir_queue.ensureUnusedCapacity(allocator, 1);
                dir_queue.appendAssumeCapacity(.{ .path = try allocator.dupe(u8, trimmed), .is_backend = is_be });
            }
        }

        var qi: usize = 0;
        while (qi < dir_queue.items.len) : (qi += 1) {
            const dw = dir_queue.items[qi];
            var d = fsopen.openDir(allocator, fsopen.CWD, dw.path, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
                fsopen.Error.NotFound => continue,
                else => {
                    if (failed_path_out) |slot| slot.* = allocator.dupe(u8, dw.path) catch null;
                    return err;
                },
            };
            defer d.close();

            var it = fsopen.iterate(allocator, d.fd) catch |err| {
                if (failed_path_out) |slot| slot.* = allocator.dupe(u8, dw.path) catch null;
                return err;
            };
            defer it.deinit();
            while (it.next() catch |err| {
                if (failed_path_out) |slot| slot.* = allocator.dupe(u8, dw.path) catch null;
                return err;
            }) |ent| {
                if (ent.name.len == 0 or ent.name[0] == '.') continue;
                const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dw.path, ent.name });
                var full_owned = true;
                defer if (full_owned) allocator.free(full);

                const est = fsopen.statNoFollow(allocator, fsopen.CWD, full) catch |err| switch (err) {
                    fsopen.Error.NotFound => continue,
                    else => {
                        if (failed_path_out) |slot| slot.* = allocator.dupe(u8, full) catch null;
                        return err;
                    },
                };
                if (dw.is_backend) {
                    if (est.kind == .file and isYamlFileName(ent.name)) {
                        try file_paths.append(allocator, full);
                        full_owned = false;
                    } else if (est.kind == .directory) {
                        const disp = try formatSkippedDisplayPath(allocator, dw.path, ent.name, true);
                        defer allocator.free(disp);
                        try appendSkipped(allocator, &skipped_list, disp, NOT_IN_BACKEND_REASON);
                    }
                } else {
                    if (est.kind == .directory and isBackendFolderName(ent.name)) {
                        try dir_queue.append(allocator, .{ .path = full, .is_backend = true });
                        full_owned = false;
                    } else {
                        const disp = try formatSkippedDisplayPath(allocator, dw.path, ent.name, est.kind == .directory);
                        defer allocator.free(disp);
                        try appendSkipped(allocator, &skipped_list, disp, NOT_IN_BACKEND_REASON);
                    }
                }
            }
        }

        std.mem.sort([]u8, file_paths.items, {}, strLess);

        for (file_paths.items) |fpath| {
            const raw = fsopen.readAlloc(allocator, fsopen.CWD, fpath, .{
                .source = .typed,
                .max_bytes = MAX_RECIPE_FILE_BYTES,
            }) catch |err| {
                if (failed_path_out) |slot| slot.* = allocator.dupe(u8, fpath) catch null;
                return err;
            };
            defer allocator.free(raw);
            try loaded.ensureUnusedCapacity(allocator, 1);
            var rec = parseSchema2RecipeBytes(allocator, raw, fpath, null, payload_key) catch |err| {
                if (failed_path_out) |slot| slot.* = allocator.dupe(u8, fpath) catch null;
                return err;
            };
            rec.source = layer.source;

            var replaced_pkg = false;
            if (layer.source == .package) has_package_recipes = true;
            if (layer.source == .project) {
                for (loaded.items) |*existing| {
                    if (std.mem.eql(u8, existing.name, rec.name)) {
                        if (existing.source == .package) {
                            existing.deinit(allocator);
                            existing.* = rec;
                            replaced_pkg = true;
                        }
                        // Intra-project duplicate stays unreplaced so `sealLoadedRecipes` refuses it.
                        break;
                    }
                }
            }
            if (!replaced_pkg) {
                loaded.appendAssumeCapacity(rec);
            }
        }
    }

    std.mem.sort(SkippedEntry, skipped_list.items, {}, skippedLess);

    const skipped = try skipped_list.toOwnedSlice(allocator);
    const recipes = loaded.toOwnedSlice(allocator) catch |err| {
        for (skipped) |*sk| sk.deinit(allocator);
        if (skipped.len > 0) allocator.free(skipped);
        return err;
    };
    var rset = try sealLoadedRecipesWithSkipped(allocator, recipes, skipped, conflict_out, seal_detail_out);
    rset.has_package_recipes = has_package_recipes;
    return rset;
}

fn sealLoadedRecipes(
    allocator: Allocator,
    recipes: []LoadedRecipe,
    conflict_out: ?*devmatch.SealConflict,
    seal_detail_out: ?*?[]u8,
) LoadError!RecipeSet {
    return sealLoadedRecipesWithSkipped(allocator, recipes, &.{}, conflict_out, seal_detail_out);
}

fn sealLoadedRecipesWithSkipped(
    allocator: Allocator,
    recipes: []LoadedRecipe,
    skipped: []SkippedEntry,
    conflict_out: ?*devmatch.SealConflict,
    seal_detail_out: ?*?[]u8,
) LoadError!RecipeSet {
    errdefer {
        for (recipes) |*r| r.deinit(allocator);
        if (recipes.len > 0) allocator.free(recipes);
        for (skipped) |*sk| sk.deinit(allocator);
        if (skipped.len > 0) allocator.free(skipped);
    }

    const match_entries = try allocator.alloc(devmatch.Entry, recipes.len);
    errdefer allocator.free(match_entries);
    for (recipes, 0..) |r, idx| {
        match_entries[idx] = .{
            .name = r.name,
            .fallback = r.extends,
            .variant = r.variant,
            .target = r.target,
        };
    }

    var local_conflict: devmatch.SealConflict = undefined;
    const sealed = devmatch.seal(match_entries, &local_conflict) catch |err| {
        if (conflict_out) |co| co.* = local_conflict;
        if (seal_detail_out) |detail_slot| {
            // Format while `recipes` (holding `first_name`/`second_name` slices) is still alive.
            detail_slot.* = devmatch.describeSealConflict(allocator, local_conflict) catch null;
        }
        return err;
    };
    return .{
        .recipes = recipes,
        .match_entries = match_entries,
        .sealed = sealed,
        .skipped = skipped,
    };
}

/// Loads and seals path-less in-memory schema-2 YAML recipe buffers into a `RecipeSet` for
/// `selectChain` (used by C ABI `qs_device_select_yaml`, #826 S1c F4/B1).
/// Each buffer receives identity `buffer/<n>` (0-based input order), uses the single schema-2
/// grammar (refusing `recipe.name`, top-level `name:`, `fallback:`, and `version:`), and refuses
/// `extends:` with `error.ExtendsRequiresPath` since path-less buffers cannot name parents.
pub fn loadRecipesFromBuffers(
    allocator: Allocator,
    docs: []const []const u8,
    seal_detail_out: ?*?[]u8,
) LoadError!RecipeSet {
    if (seal_detail_out) |slot| slot.* = null;
    var loaded: std.ArrayListUnmanaged(LoadedRecipe) = .empty;
    errdefer {
        for (loaded.items) |*r| r.deinit(allocator);
        loaded.deinit(allocator);
    }

    for (docs, 0..) |raw, idx| {
        try loaded.ensureUnusedCapacity(allocator, 1);
        const rec = try parseSchema2RecipeBytes(allocator, raw, null, idx, "serve");
        loaded.appendAssumeCapacity(rec);
    }

    const recipes = try loaded.toOwnedSlice(allocator);
    return sealLoadedRecipes(allocator, recipes, null, seal_detail_out);
}

/// Parses a single in-memory YAML buffer for C ABI `qs_device_match_yaml` (#826 S1c B3):
/// Parses YAML once through `qsyaml.parse`:
/// - Any document containing a `recipe:` root section goes through `parseSchema2RecipeDoc`
///   as `buffer/0` (identical schema-2 grammar to `qs_device_select_yaml`: refuses `recipe.name`,
///   `fallback`, `version`, unknown root/recipe keys, inline `{...}` maps, and `extends:`).
/// - Pure target-spec documents (`target:`-only with no sibling root keys and no inline `{...}`,
///   or bare target keys) parse directly through `devmatch.parseTargetMap`
///   (never touching legacy recipe syntax).
/// - Legacy root keys (`name:`, `fallback:`, `match:`, `env:`, `settings:`, `overrides:`) or
///   sibling keys beside `target:` are refused with `error.UnknownRootKey`.
pub fn parseMatchYamlBuffer(allocator: Allocator, raw: []const u8) LoadError!devmatch.Target {
    var doc = qsyaml.parse(allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        qsyaml.Error.EmptyDocument => return error.EmptyTarget,
        else => return error.InvalidYaml,
    };
    defer doc.deinit();

    const root_map = doc.asMap(null) catch return error.InvalidYaml;
    if (root_map.entries.count() == 0) return error.EmptyTarget;

    if (root_map.get("recipe") != null) {
        var rec = try parseSchema2RecipeDoc(allocator, &doc, raw, null, 0, "serve");
        const target = rec.target;
        rec.target = .{};
        rec.deinit(allocator);
        return target;
    }
    if (root_map.get("name") != null or
        root_map.get("fallback") != null or
        root_map.get("match") != null or
        root_map.get("env") != null or
        root_map.get("settings") != null or
        root_map.get("overrides") != null)
    {
        return error.UnknownRootKey;
    }

    if (root_map.get("target")) |target_node| {
        if (root_map.entries.count() > 1) return error.UnknownRootKey;
        const target_key_line = findKeyLine(root_map, "target") orelse 0;
        const target_map = switch (target_node.*) {
            .map => |*m| blk_tm: {
                if (m.line == target_key_line) return error.MissingTargetSection;
                break :blk_tm m;
            },
            else => return error.MissingTargetSection,
        };
        return try devmatch.parseTargetMap(allocator, target_map);
    }

    return try devmatch.parseTargetMap(allocator, root_map);
}

fn mismatchLess(_: void, a: RecipeMismatch, b: RecipeMismatch) bool {
    const c = std.mem.order(u8, a.path, b.path);
    if (c != .eq) return c == .lt;
    return std.mem.lessThan(u8, a.name, b.name);
}

fn inIndexList(list: []const usize, target: usize) bool {
    for (list) |v| {
        if (v == target) return true;
    }
    return false;
}

/// Selects the matching (or forced) recipe chain from root parent to winner and computes
/// the first failed predicate for every other recipe (#826, R11, F6).
/// - When `forced_name` is set, looks up by exact name (plain or `@variant`), skips target
///   matching for every member EXCEPT attested hardware features (which must still be observed
///   on `device`), and on refusal writes `"recipe '<name>' requires observed <feat1>, <feat2>"`
///   into `diag_out` before returning `error.AttestedFeatureNotObserved`.
/// - When `variant` is `null`, selects only plain recipes (`LoadedRecipe.variant == null`).
/// - When `variant` is non-null, selects the deepest matching `@<variant>` recipe and walks
///   its full `extends:` chain (including plain ancestors); fails closed with
///   `error.VariantNotFound` if no `@<variant>` recipe matches this device.
pub fn selectChain(
    allocator: Allocator,
    set: *const RecipeSet,
    device: *const prof.DeviceProfile,
    explicit_endpoint: ?[]const u8,
    forced_name: ?[]const u8,
    variant: ?[]const u8,
    diag_out: ?*SelectDiagnostic,
) SelectError!Selection {
    if (diag_out) |d| d.clear();
    const view = devmatch.MatchProfile.fromDeviceProfile(device);

    var chain_list: std.ArrayListUnmanaged(usize) = .empty;
    errdefer chain_list.deinit(allocator);
    var rule: ChainRule = .none;

    if (forced_name) |fname| {
        const winner: usize = blk_find: {
            if (set.sealed.findByName(fname)) |idx| break :blk_find idx;
            // Bare `<stem>[@variant]` matches when unique across backends (#826 S1c).
            if (std.mem.indexOfScalar(u8, fname, '/') == null) {
                var matches: std.ArrayListUnmanaged(usize) = .empty;
                defer matches.deinit(allocator);
                for (set.recipes, 0..) |r, idx| {
                    const slash = std.mem.indexOfScalar(u8, r.name, '/') orelse continue;
                    const suffix = r.name[slash + 1 ..];
                    if (std.mem.eql(u8, suffix, fname)) {
                        try matches.append(allocator, idx);
                    }
                }
                if (matches.items.len == 1) break :blk_find matches.items[0];
                if (matches.items.len > 1) {
                    if (diag_out) |d| {
                        var pos: usize = 0;
                        const prefix = std.fmt.bufPrint(d.buf[pos..], "recipe '{s}' is ambiguous; matches: ", .{fname}) catch "";
                        pos += prefix.len;
                        for (matches.items, 0..) |mi, fi| {
                            if (fi > 0 and pos + 2 <= d.buf.len) {
                                @memcpy(d.buf[pos .. pos + 2], ", ");
                                pos += 2;
                            }
                            const nm = set.recipes[mi].name;
                            const n = @min(nm.len, d.buf.len - pos);
                            @memcpy(d.buf[pos .. pos + n], nm[0..n]);
                            pos += n;
                        }
                        d.len = pos;
                    }
                    return error.AmbiguousRecipeName;
                }
            }
            if (diag_out) |d| {
                const s = std.fmt.bufPrint(&d.buf, "recipe '{s}' not found", .{fname}) catch d.buf[0..0];
                d.len = s.len;
            }
            return error.RecipeNotFound;
        };
        var rev: std.ArrayListUnmanaged(usize) = .empty;
        defer rev.deinit(allocator);
        var cur: ?usize = winner;
        while (cur) |idx| {
            try rev.append(allocator, idx);
            cur = set.sealed.parentOf(idx);
        }
        var missing_attested: std.ArrayListUnmanaged([]const u8) = .empty;
        defer missing_attested.deinit(allocator);

        var ri: usize = rev.items.len;
        while (ri > 0) {
            ri -= 1;
            const idx = rev.items[ri];
            // Forced recipes skip target matching EXCEPT attested hardware features (F6, #826).
            for (set.recipes[idx].target.features) |need_feat| {
                if (prof.isAttestedFeature(need_feat) and !device.hasProbedFeature(need_feat)) {
                    var seen = false;
                    for (missing_attested.items) |prev| {
                        if (std.ascii.eqlIgnoreCase(prev, need_feat)) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) try missing_attested.append(allocator, need_feat);
                }
            }
            try chain_list.append(allocator, idx);
        }
        if (missing_attested.items.len > 0) {
            if (diag_out) |d| {
                var pos: usize = 0;
                const prefix = std.fmt.bufPrint(d.buf[pos..], "recipe '{s}' requires observed ", .{set.recipes[winner].name}) catch "";
                pos += prefix.len;
                for (missing_attested.items, 0..) |feat, fi| {
                    if (fi > 0 and pos + 2 <= d.buf.len) {
                        @memcpy(d.buf[pos .. pos + 2], ", ");
                        pos += 2;
                    }
                    const n = @min(feat.len, d.buf.len - pos);
                    @memcpy(d.buf[pos .. pos + n], feat[0..n]);
                    pos += n;
                }
                d.len = pos;
            }
            return error.AttestedFeatureNotObserved;
        }
        rule = .forced;
    } else {
        const matched = try devmatch.chainWithVariant(allocator, set.sealed, &view, explicit_endpoint, variant);
        defer allocator.free(matched);
        if (variant != null and matched.len == 0) {
            if (diag_out) |d| {
                const s = std.fmt.bufPrint(&d.buf, "variant '{s}' matched no recipe for this device", .{variant.?}) catch d.buf[0..0];
                d.len = s.len;
            }
            return error.VariantNotFound;
        }
        try chain_list.appendSlice(allocator, matched);
        rule = if (matched.len > 0) .matched else .none;
    }

    var mismatches: std.ArrayListUnmanaged(RecipeMismatch) = .empty;
    errdefer mismatches.deinit(allocator);
    for (set.recipes, 0..) |r, idx| {
        if (inIndexList(chain_list.items, idx)) continue;
        const outcome = devmatch.acceptsWithEndpoint(&view, explicit_endpoint, &r.target);
        try mismatches.append(allocator, .{
            .index = idx,
            .name = r.name,
            .path = r.path,
            .outcome = outcome,
        });
    }
    std.mem.sort(RecipeMismatch, mismatches.items, {}, mismatchLess);

    const chain = try chain_list.toOwnedSlice(allocator);
    errdefer allocator.free(chain);
    const mismatches_slice = try mismatches.toOwnedSlice(allocator);
    return .{
        .chain = chain,
        .rule = rule,
        .mismatches = mismatches_slice,
    };
}
