// SPDX-License-Identifier: Apache-2.0
//! Single-owner schema-2 recipe loader, sealer, and chain selector (`#826` S1, R3/R6/R11).
//!
//! `quickdevice` owns:
//! - Reading each recipe YAML file ONCE with a single size cap (`MAX_RECIPE_FILE_BYTES`).
//! - Allowing ONLY root keys `recipe:`, `target:`, and the caller's `payload_key` (e.g. `"serve"`).
//! - Parsing `recipe:` (`name`, `schema: 2`, optional `extends:`, optional `description:`) and
//!   `target:` (via `devmatch.parseTargetMap`).
//! - Enforcing the backend folder rule (`recipes/<backend>/*.yaml` sets `target.endpoint`; a
//!   file whose explicit `target.endpoint` disagrees with its folder is refused).
//! - Sealing the full set via `devmatch.seal` (duplicate names, missing parents, cycles, overlaps).
//! - Returning each payload block unparsed alongside its file path and SHA-256 hex digest.
//! - Selecting the active chain (`selectChain`) with match/forced/none rule and first failed
//!   predicate for every other recipe, enforcing attested features even on forced recipes.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const prof = @import("profile.zig");
const devmatch = @import("devmatch.zig");
const resolve = @import("resolve.zig");

const Allocator = std.mem.Allocator;

pub const RECIPE_SCHEMA_VERSION: i64 = 2;
pub const MAX_RECIPE_FILE_BYTES: usize = 2 * 1024 * 1024;

pub const LoadError = error{
    UnknownRootKey,
    MissingRecipeSection,
    MissingRecipeName,
    MissingRecipeSchema,
    UnsupportedRecipeSchema,
    UnknownRecipeKey,
    MissingTargetSection,
    FolderEndpointMismatch,
    InvalidYaml,
} || devmatch.ParseError || devmatch.SealError || fsopen.Error || Allocator.Error;

pub const SelectError = error{
    RecipeNotFound,
    VariantNotFound,
    AttestedFeatureNotObserved,
} || Allocator.Error;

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

    pub fn deinit(self: *RecipeSet, allocator: Allocator) void {
        for (self.recipes) |*r| r.deinit(allocator);
        if (self.recipes.len > 0) allocator.free(self.recipes);
        if (self.match_entries.len > 0) allocator.free(self.match_entries);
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

fn parseOneRecipeBytes(
    allocator: Allocator,
    path: []const u8,
    raw: []const u8,
    payload_key: ?[]const u8,
) LoadError!LoadedRecipe {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    var doc = qsyaml.parse(allocator, raw, .{}) catch return error.InvalidYaml;
    defer doc.deinit();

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
    const recipe_map = switch (recipe_node.*) {
        .map => |*m| m,
        else => return error.InvalidYaml,
    };

    var name_opt: ?[]const u8 = null;
    var schema_opt: ?i64 = null;
    var extends_opt: ?[]const u8 = null;

    var rmit = recipe_map.entries.iterator();
    while (rmit.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr;
        if (std.mem.eql(u8, k, "name")) {
            const s = v.asString("recipe.name", null) catch return error.InvalidYaml;
            try devmatch.validateRecipeName(s);
            name_opt = s;
        } else if (std.mem.eql(u8, k, "schema")) {
            schema_opt = v.asInt(i64, "recipe.schema", null) catch return error.InvalidYaml;
        } else if (std.mem.eql(u8, k, "extends")) {
            const s = v.asString("recipe.extends", null) catch return error.InvalidYaml;
            try devmatch.validateExactValue(s);
            extends_opt = s;
        } else if (std.mem.eql(u8, k, "description")) {
            _ = v.asString("recipe.description", null) catch return error.InvalidYaml;
        } else {
            return error.UnknownRecipeKey;
        }
    }

    const name_str = name_opt orelse return error.MissingRecipeName;
    const schema_ver = schema_opt orelse return error.MissingRecipeSchema;
    if (schema_ver != RECIPE_SCHEMA_VERSION) return error.UnsupportedRecipeSchema;

    const target_node = root_map.get("target") orelse return error.MissingTargetSection;
    const target_map = switch (target_node.*) {
        .map => |*m| m,
        else => return error.MissingTargetSection,
    };

    const folder_ep = folderBackendForPath(path);
    var target: devmatch.Target = if (target_map.entries.count() == 0 and folder_ep != null)
        .{}
    else
        try devmatch.parseTargetMap(allocator, target_map, false, null);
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

    const variant_opt = try parseFilenameVariant(path);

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
    out.name = try prof.dupStr(allocator, name_str);
    out.extends = if (extends_opt) |e| try prof.dupStr(allocator, e) else null;
    out.variant = if (variant_opt) |v| try prof.dupStr(allocator, v) else null;
    out.path = try prof.dupStr(allocator, path);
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
    _ = io;
    var file_paths: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (file_paths.items) |p| allocator.free(p);
        file_paths.deinit(allocator);
    }
    var dir_queue: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dir_queue.items) |p| allocator.free(p);
        dir_queue.deinit(allocator);
    }

    for (paths) |p| {
        const st = fsopen.statNoFollow(allocator, fsopen.CWD, p) catch |err| switch (err) {
            fsopen.Error.NotFound => {
                // Missing `recipes/` folder counts as empty (R11); explicit `.yaml` file is an error.
                if (isYamlFileName(p)) return err;
                continue;
            },
            else => return err,
        };
        if (st.kind == .directory) {
            try dir_queue.append(allocator, try allocator.dupe(u8, p));
        } else {
            try file_paths.append(allocator, try allocator.dupe(u8, p));
        }
    }

    var qi: usize = 0;
    while (qi < dir_queue.items.len) : (qi += 1) {
        const dir_path = dir_queue.items[qi];
        var d = fsopen.openDir(allocator, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
            fsopen.Error.NotFound => continue,
            else => return err,
        };
        defer d.close();

        var it = try fsopen.iterate(allocator, d.fd);
        defer it.deinit();
        const trimmed_dir = std.mem.trimEnd(u8, dir_path, "/");
        while (try it.next()) |ent| {
            if (ent.name.len == 0 or ent.name[0] == '.') continue;
            const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed_dir, ent.name });
            errdefer allocator.free(full);

            const st = fsopen.statNoFollow(allocator, fsopen.CWD, full) catch {
                allocator.free(full);
                continue;
            };
            if (st.kind == .directory) {
                try dir_queue.append(allocator, full);
            } else if (st.kind == .file and isYamlFileName(ent.name)) {
                try file_paths.append(allocator, full);
            } else {
                allocator.free(full);
            }
        }
    }
    std.mem.sort([]u8, file_paths.items, {}, strLess);

    var loaded: std.ArrayListUnmanaged(LoadedRecipe) = .empty;
    errdefer {
        for (loaded.items) |*r| r.deinit(allocator);
        loaded.deinit(allocator);
    }

    for (file_paths.items) |fpath| {
        const raw = try fsopen.readAlloc(allocator, fsopen.CWD, fpath, .{
            .source = .typed,
            .max_bytes = MAX_RECIPE_FILE_BYTES,
        });
        defer allocator.free(raw);
        const rec = try parseOneRecipeBytes(allocator, fpath, raw, payload_key);
        try loaded.append(allocator, rec);
    }

    const recipes = try loaded.toOwnedSlice(allocator);
    errdefer {
        for (recipes) |*r| r.deinit(allocator);
        allocator.free(recipes);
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

    const sealed = try devmatch.seal(match_entries, conflict_out);
    return .{
        .recipes = recipes,
        .match_entries = match_entries,
        .sealed = sealed,
    };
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

/// Structured refusal detail populated when `selectChain` fails with
/// `error.AttestedFeatureNotObserved` on a forced recipe (F6, #826).
pub const SelectDiagnostic = struct {
    /// Human-readable message naming the recipe and missing observed attested features,
    /// e.g. `"recipe 'm5-ultra-512' requires observed nax_int8, nax_bf16"`.
    message: []const u8 = "",
    /// Name of the forced recipe whose chain required unobserved attested features.
    recipe_name: []const u8 = "",
    /// Missing observed attested feature names (with non-probed origin when claimed, e.g. `"nax_int8 (declared)"`).
    missing_features: []const []const u8 = &.{},

    pub fn deinit(self: *SelectDiagnostic, allocator: Allocator) void {
        prof.freeStr(allocator, self.message);
        prof.freeStr(allocator, self.recipe_name);
        prof.freeStrList(allocator, self.missing_features);
        self.* = .{};
    }
};

/// Selects the matching (or forced) recipe chain from root parent to winner and computes
/// the first failed predicate for every other recipe (#826, R11, F6).
/// - When `forced_name` is set, looks up by exact name (plain or `@variant`), walks its full
///   `extends:` chain, skips non-attested target predicates, and still requires attested hardware
///   features from the live probe. On refusal, populates `diag_out` naming the recipe and every
///   missing observed attested feature (`"recipe '<name>' requires observed <f1>, <f2>"`).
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
    if (diag_out) |d| d.deinit(allocator);
    const view = devmatch.MatchProfile.fromDeviceProfile(device);

    var chain_list: std.ArrayListUnmanaged(usize) = .empty;
    errdefer chain_list.deinit(allocator);
    var rule: ChainRule = .none;

    if (forced_name) |fname| {
        const winner = set.sealed.findByName(fname) orelse return error.RecipeNotFound;
        var rev: std.ArrayListUnmanaged(usize) = .empty;
        defer rev.deinit(allocator);
        var cur: ?usize = winner;
        while (cur) |idx| {
            try rev.append(allocator, idx);
            cur = set.sealed.parentOf(idx);
        }
        var missing_raw: std.ArrayListUnmanaged([]const u8) = .empty;
        defer missing_raw.deinit(allocator);
        var ri: usize = rev.items.len;
        while (ri > 0) {
            ri -= 1;
            const idx = rev.items[ri];
            // Forced recipes skip target matching EXCEPT attested hardware features, which must
            // still be observed on the live probe's origins (F6, #826).
            for (set.recipes[idx].target.features) |need_feat| {
                if (prof.isAttestedFeature(need_feat) and !device.hasProbedFeature(need_feat)) {
                    var seen = false;
                    for (missing_raw.items) |prev| {
                        if (std.ascii.eqlIgnoreCase(prev, need_feat)) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) try missing_raw.append(allocator, need_feat);
                }
            }
            try chain_list.append(allocator, idx);
        }
        if (missing_raw.items.len > 0) {
            if (diag_out) |d| {
                const recipe_name = set.recipes[winner].name;
                var formatted_feats: std.ArrayListUnmanaged([]const u8) = .empty;
                errdefer {
                    for (formatted_feats.items) |s| allocator.free(s);
                    formatted_feats.deinit(allocator);
                }
                var msg_buf: std.ArrayListUnmanaged(u8) = .empty;
                errdefer msg_buf.deinit(allocator);
                try msg_buf.print(allocator, "recipe '{s}' requires observed ", .{recipe_name});
                for (missing_raw.items, 0..) |feat, fi| {
                    if (fi > 0) try msg_buf.appendSlice(allocator, ", ");
                    const label: []u8 = if (device.featureOrigin(feat)) |orig|
                        try std.fmt.allocPrint(allocator, "{s} ({s})", .{ feat, @tagName(orig) })
                    else
                        try allocator.dupe(u8, feat);
                    errdefer allocator.free(label);
                    try formatted_feats.append(allocator, label);
                    try msg_buf.appendSlice(allocator, label);
                }
                const owned_feats = try formatted_feats.toOwnedSlice(allocator);
                errdefer prof.freeStrList(allocator, owned_feats);
                const owned_name = try prof.dupStr(allocator, recipe_name);
                errdefer prof.freeStr(allocator, owned_name);
                d.* = .{
                    .message = try msg_buf.toOwnedSlice(allocator),
                    .recipe_name = owned_name,
                    .missing_features = owned_feats,
                };
            }
            return error.AttestedFeatureNotObserved;
        }
        rule = .forced;
    } else {
        const matched = try devmatch.chainWithVariant(allocator, set.sealed, &view, explicit_endpoint, variant);
        defer allocator.free(matched);
        if (variant != null and matched.len == 0) {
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

    return .{
        .chain = try chain_list.toOwnedSlice(allocator),
        .rule = rule,
        .mismatches = try mismatches.toOwnedSlice(allocator),
    };
}
