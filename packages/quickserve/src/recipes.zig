// SPDX-License-Identifier: Apache-2.0

//! Single-owner serving recipe loader, schema validator, picker, and `qsrv recipe show`
//! formatter for `quickserve` (Recipes S4, #824).
//!
//! Architecture:
//! - Layout (R11): loads `<engine_package>/recipes/` and optional `<project_dir>/recipes/`
//!   as ONE sealed `quickdevice.RecipeSet` via `quickdevice.loadRecipes(..., "serve", ...)`.
//!   Missing folders count as empty; duplicate names and folder/endpoint mismatches fail closed.
//! - Schema (`serve:` allowlist): ONLY `context`, `max_concurrent`, `memory_budget_mb`,
//!   `engine_options` (mapped unchanged to `Open.options_json`; `Open.settings_json` stays empty
//!   per #827), and `defaults` (7 `qe.Sampling` fields validated by the single owner
//!   `openai.parseSamplingDefaultsFields`). Every other key is refused.
//! - Terminal UI: delegates interactive choice menus and startup status-line formatting to
//!   `packages/quickterm` so `qsrv` and `qpk` share one layout.
//! - Backend/lock integration: consumes `quickpack_lookup` (`projectBackends`, `checkLock`,
//!   `resolveEntrypoint`) and `quickdevice` (`resolveDevice`, `saveBackendChoice`, `selectChain`).

const std = @import("std");
const fsopen = @import("fsopen");
const qe = @import("quickengine");
const quickplan = qe.quickplan;
const qd = @import("quickdevice");
const qpl = @import("quickpack_lookup");
const qterm = @import("quickterm");
const qsyaml = @import("qsyaml");
const builtin_recipes_embed = @import("builtin_recipes");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

pub const PartialSamplingDefaults = openai.PartialSamplingDefaults;

const builtin_recipe_buffers: [builtin_recipes_embed.entries.len]qd.RecipeBuffer = blk: {
    var arr: [builtin_recipes_embed.entries.len]qd.RecipeBuffer = undefined;
    for (builtin_recipes_embed.entries, 0..) |e, i| {
        arr[i] = .{ .path = e.path, .bytes = e.bytes };
    }
    break :blk arr;
};

/// Build-time embedded schema-2 serving recipes from `recipes/<backend>/` of this package.
pub fn builtinRecipeBuffers() []const qd.RecipeBuffer {
    return &builtin_recipe_buffers;
}

pub const SERVE_ALLOWED_KEYS = [_][]const u8{
    "context",
    "max_concurrent",
    "memory_budget_mb",
    "weight",
    "tokenizer",
    "engine_options",
    "defaults",
};

pub const SAMPLING_DEFAULT_KEYS = [_][]const u8{
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
};

pub const ServeError = error{
    UnknownServeKey,
    InvalidServeValue,
    RelativePathMissing,
    InvalidEngineOptions,
    InvalidDefaults,
    VariantNotFound,
    RecipeNotFound,
    AmbiguousRecipeName,
    ConflictingRecipeAndVariant,
    AttestedFeatureNotObserved,
    EndOfStream,
    OutOfMemory,
};

/// Prefix of the upgrade hint appended when a recipe uses a key or schema version this `qsrv` does not know.
pub const NEWER_QSRV_HINT_PREFIX = "if this recipe comes from an engine package, it needs a newer qsrv: run ";

const UPGRADE_QSRV_CMD = qpl.commandText(.user, &.{.{ .id = .update, .args = &.{"qsrv"} }});

/// Returns true when a recipe load failure indicates an unknown recipe key or newer schema version.
pub fn isUnknownRecipeKeyOrSchemaError(err: qd.recipes.LoadError) bool {
    return switch (err) {
        error.UnknownRootKey,
        error.UnknownRecipeKey,
        error.UnknownPredicateKey,
        error.UnsupportedRecipeSchema,
        => true,
        else => false,
    };
}

/// Formats a one-line `qsrv: failed to load serving recipes ...` message, appending
/// the upgrade hint whenever the failure is an unknown recipe key or newer schema version.
pub fn formatRecipeLoadFailure(
    buf: []u8,
    err: qd.recipes.LoadError,
    detail: ?[]const u8,
) []const u8 {
    if (isUnknownRecipeKeyOrSchemaError(err)) {
        const res = if (detail) |d|
            std.fmt.bufPrint(buf, "qsrv: failed to load serving recipes ({s}): {s}; {s}{f}", .{
                @errorName(err),
                d,
                NEWER_QSRV_HINT_PREFIX,
                UPGRADE_QSRV_CMD,
            })
        else
            std.fmt.bufPrint(buf, "qsrv: failed to load serving recipes ({s}); {s}{f}", .{
                @errorName(err),
                NEWER_QSRV_HINT_PREFIX,
                UPGRADE_QSRV_CMD,
            });
        return res catch std.fmt.bufPrint(buf, "qsrv: failed to load serving recipes; {s}{f}", .{
            NEWER_QSRV_HINT_PREFIX,
            UPGRADE_QSRV_CMD,
        }) catch "qsrv: failed to load serving recipes";
    }
    if (detail) |d| {
        return std.fmt.bufPrint(buf, "qsrv: failed to load serving recipes ({s}): {s}", .{
            @errorName(err),
            d,
        }) catch "qsrv: failed to load serving recipes";
    }
    return std.fmt.bufPrint(buf, "qsrv: failed to load serving recipes ({s})", .{
        @errorName(err),
    }) catch "qsrv: failed to load serving recipes";
}

pub const ServeOverlay = struct {
    context: ?u32 = null,
    max_concurrent: ?u32 = null,
    memory_budget_mb: ?u64 = null,
    /// Optional single required weight package name bound to this serving recipe (`serve.weight`, #1456).
    weight: ?[]u8 = null,
    /// Optional ordered list of candidate weight package names (`serve.weight: [...]`), offered by
    /// `quickplan` memory fit when no weight pack is installed yet.
    weight_candidates: [][]u8 = &.{},
    /// Optional companion tokenizer weight package name (`serve.tokenizer`), using the same
    /// weight-pack resolver and inheritance as `serve.weight` (unset = model folder).
    tokenizer: ?[]u8 = null,
    /// Explicit `tokenizer: ""` in a child recipe clears an inherited parent `serve.tokenizer`.
    tokenizer_cleared: bool = false,
    /// Canonical JSON object string for `Open.options_json` (null if unset by this overlay).
    engine_options_json: ?[]u8 = null,
    defaults: PartialSamplingDefaults = .{},

    pub fn deinit(self: *ServeOverlay, allocator: Allocator) void {
        if (self.weight) |w| allocator.free(w);
        if (self.weight_candidates.len > 0) {
            for (self.weight_candidates) |w| allocator.free(w);
            allocator.free(self.weight_candidates);
        }
        if (self.tokenizer) |t| allocator.free(t);
        if (self.engine_options_json) |s| allocator.free(s);
        self.* = .{};
    }
};

pub const FlagOverrides = struct {
    context: ?u32 = null,
    max_concurrent: ?u32 = null,
    memory_budget_mb: ?u64 = null,
    engine_options_json: ?[]const u8 = null,
    defaults_json: ?[]const u8 = null,
};

pub const ValueTrace = struct {
    key: []u8,
    default_value: []u8,
    effective_value: []u8,
    source: []u8,

    pub fn deinit(self: *ValueTrace, allocator: Allocator) void {
        allocator.free(self.key);
        allocator.free(self.default_value);
        allocator.free(self.effective_value);
        allocator.free(self.source);
    }
};

pub const MismatchSummary = struct {
    recipe_name: []u8,
    path: []u8,
    reason: []u8,
    is_root: bool,

    pub fn deinit(self: *MismatchSummary, allocator: Allocator) void {
        allocator.free(self.recipe_name);
        allocator.free(self.path);
        allocator.free(self.reason);
    }
};

pub const ChainStep = struct {
    name: []u8,
    path: []u8,
    reason: []u8,
    source: qd.RecipeSource = .project,

    pub fn deinit(self: *ChainStep, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.path);
        allocator.free(self.reason);
    }
};

pub const ResolvedServe = struct {
    device_name: []u8,
    gpu_family: []u8,
    origin: []u8,
    overlay_note: []u8,
    backend: []u8,
    backend_rule: []u8,
    chain_rule: qd.ChainRule,
    chain: []ChainStep,
    available_variants: [][]u8,
    root_mismatches: []MismatchSummary,
    skipped: []qd.SkippedEntry,
    traces: []ValueTrace,
    values_set: usize,

    context: u32 = 0,
    max_concurrent: u32 = 0,
    memory_budget_mb: u64 = 0,
    /// Provenance of `memory_budget_mb` (`"flag"`, `"env"`, `<recipe>`, `"device-alloc-ceiling"`, or `"default"`).
    memory_budget_source: []u8,
    /// Non-null when the requested budget exceeded the device `alloc_ceiling` and was narrowed.
    memory_budget_clamped_from_mb: ?u64 = null,
    /// Optional single required weight package name selected by the matched recipe chain (`serve.weight`, #1456).
    weight: ?[]u8 = null,
    /// Optional ordered list of candidate weight package names (`serve.weight: [...]`), mutually exclusive
    /// with `weight`. Offered in order by `quickplan` memory fit when no model weight is installed yet.
    weight_candidates: [][]u8 = &.{},
    /// Optional companion tokenizer weight package name (`serve.tokenizer`), unset = model folder.
    tokenizer: ?[]u8 = null,
    /// Passed to `Open.options_json`. `Open.settings_json` stays empty (#827).
    options_json: []u8,
    sampling_defaults: qe.Sampling = .{},

    pub fn deinit(self: *ResolvedServe, allocator: Allocator) void {
        allocator.free(self.device_name);
        allocator.free(self.gpu_family);
        allocator.free(self.origin);
        allocator.free(self.overlay_note);
        allocator.free(self.backend);
        allocator.free(self.backend_rule);
        for (self.chain) |*c| c.deinit(allocator);
        allocator.free(self.chain);
        for (self.available_variants) |v| allocator.free(v);
        allocator.free(self.available_variants);
        for (self.root_mismatches) |*m| m.deinit(allocator);
        allocator.free(self.root_mismatches);
        for (self.skipped) |*sk| sk.deinit(allocator);
        if (self.skipped.len > 0) allocator.free(self.skipped);
        for (self.traces) |*t| t.deinit(allocator);
        allocator.free(self.traces);
        allocator.free(self.memory_budget_source);
        if (self.weight) |w| allocator.free(w);
        if (self.weight_candidates.len > 0) {
            for (self.weight_candidates) |w| allocator.free(w);
            allocator.free(self.weight_candidates);
        }
        if (self.tokenizer) |t| allocator.free(t);
        allocator.free(self.options_json);
        self.* = undefined;
    }

    /// Memory budget in bytes (`memory_budget_mb * 1024 * 1024`, saturating).
    pub fn memoryBudgetBytes(self: *const ResolvedServe) u64 {
        return std.math.mul(u64, self.memory_budget_mb, 1024 * 1024) catch std.math.maxInt(u64);
    }

    /// For a model that does not fit: what set the budget, and what helps. `formatStartupLine` names the recipe.
    pub fn memoryBudgetHint(self: *const ResolvedServe) []const u8 {
        const smaller = "a smaller model, a smaller --context, or a lower --max-concurrent.";
        return switch (self.budgetSetBy()) {
            .machine => "This is the most that this machine can give a model. Use " ++ smaller,
            .flag => "--memory-budget-mb set this limit. Raise it, or use " ++ smaller,
            .env => "QSRV_MEMORY_BUDGET_MB set this limit. Raise it, or use " ++ smaller,
            .recipe => "The recipe set this limit. Use " ++ smaller,
        };
    }

    /// For a recipe without a weight pack that fits. The offer compares only the packs with the budget, so no context and
    /// no number of requests changes it.
    pub fn weightOfferHint(self: *const ResolvedServe) []const u8 {
        const other = "pass --model <dir> to use another pack.";
        return switch (self.budgetSetBy()) {
            .machine => "This is the most that this machine can give a model, and --memory-budget-mb cannot raise it. You can " ++ other,
            .flag => "--memory-budget-mb set this limit. Raise it, or " ++ other,
            .env => "QSRV_MEMORY_BUDGET_MB set this limit. Raise it with --memory-budget-mb, or " ++ other,
            .recipe => "The recipe set this limit. Raise it with --memory-budget-mb, or " ++ other,
        };
    }

    fn budgetSetBy(self: *const ResolvedServe) enum { machine, flag, env, recipe } {
        const src = self.memory_budget_source;
        if (self.memory_budget_clamped_from_mb != null or std.mem.eql(u8, src, "device-alloc-ceiling")) return .machine;
        if (std.mem.eql(u8, src, "flag")) return .flag;
        if (std.mem.eql(u8, src, "env")) return .env;
        return .recipe;
    }
};

pub const Diagnostic = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        var w = std.Io.Writer.fixed(&self.buf);
        if (w.print(fmt, args)) {
            self.len = w.buffered().len;
        } else |_| {
            const written = w.buffered().len;
            const ell = "...";
            if (self.buf.len >= ell.len) {
                const cut = @min(written, self.buf.len - ell.len);
                @memcpy(self.buf[cut .. cut + ell.len], ell);
                self.len = cut + ell.len;
            } else {
                self.len = written;
            }
        }
    }
};

fn dirExists(allocator: Allocator, path: []const u8) bool {
    var d = fsopen.openDir(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch return false;
    d.close();
    return true;
}

fn resolveRelativeRecipePath(allocator: Allocator, recipe_path: []const u8, rel_val: []const u8) ?[]u8 {
    const base_dir = std.fs.path.dirname(recipe_path) orelse ".";
    const joined = std.fs.path.join(allocator, &.{ base_dir, rel_val }) catch return null;
    defer allocator.free(joined);
    var trimmed: []const u8 = joined;
    while (trimmed.len > 1 and trimmed[trimmed.len - 1] == '/') {
        trimmed = trimmed[0 .. trimmed.len - 1];
    }
    const file_st = fsopen.statOptional(allocator, fsopen.CWD, trimmed, .{ .source = .typed, .max_bytes = 0 }, .file) catch |err| switch (err) {
        error.NotRegular => {
            const dir_st = fsopen.statOptional(allocator, fsopen.CWD, trimmed, .{ .source = .typed, .max_bytes = 0 }, .directory) catch return null;
            if (dir_st == null) return null;
            return fsopen.canonicalPath(allocator, trimmed) catch null;
        },
        else => return null,
    };
    if (file_st == null) return null;
    return fsopen.canonicalPath(allocator, trimmed) catch null;
}

fn looksRelativePath(s: []const u8) bool {
    return std.mem.startsWith(u8, s, "./") or std.mem.startsWith(u8, s, "../");
}

/// Load embedded builtin package recipes (when non-empty), `<engine_pkg_dir>/recipes` (package layer),
/// and `<project_dir>/recipes` (project layer, ONLY when `<project_dir>/quickpack.yaml` exists)
/// as ONE sealed `quickdevice.RecipeSet` via `quickdevice.loadRecipesLayered(..., "serve", ...)`.
/// `quickdevice` owns the R11 `recipes/<backend>/*.yaml` walk, skip list, and project-over-package override.
/// When `project_dir` has a `recipes/` folder but no `quickpack.yaml`, it is ignored and one line is
/// written to `warn_writer` (if non-null).
pub fn loadServeRecipeSetWithEmbeddedDetail(
    allocator: Allocator,
    io: std.Io,
    embedded: []const qd.RecipeBuffer,
    engine_pkg_dir: ?[]const u8,
    project_dir: ?[]const u8,
    conflict_out: ?*qd.devmatch.SealConflict,
    detail_out: ?*?[]u8,
    warn_writer: ?*std.Io.Writer,
) qd.recipes.LoadError!qd.RecipeSet {
    if (detail_out) |slot| slot.* = null;
    var pkg_dir_owned: ?[]u8 = null;
    defer if (pkg_dir_owned) |p| allocator.free(p);
    var proj_dir_owned: ?[]u8 = null;
    defer if (proj_dir_owned) |p| allocator.free(p);

    if (engine_pkg_dir) |ed| {
        pkg_dir_owned = try std.fs.path.join(allocator, &.{ ed, "recipes" });
    }
    if (project_dir) |pd| {
        const p = try std.fs.path.join(allocator, &.{ pd, "recipes" });
        const same_as_pkg = if (pkg_dir_owned) |pk| std.mem.eql(u8, pk, p) else false;
        if (!same_as_pkg) {
            const manifest_path = std.fs.path.join(allocator, &.{ pd, "quickpack.yaml" }) catch |err| {
                allocator.free(p);
                return err;
            };
            defer allocator.free(manifest_path);

            const has_manifest: bool = blk_m: {
                const mst = fsopen.statNoFollow(allocator, fsopen.CWD, manifest_path) catch |err| switch (err) {
                    fsopen.Error.NotFound => break :blk_m false,
                    else => {
                        if (detail_out) |slot| {
                            if (slot.* == null) slot.* = allocator.dupe(u8, manifest_path) catch null;
                        }
                        allocator.free(p);
                        return err;
                    },
                };
                break :blk_m mst.kind == .file;
            };

            if (has_manifest) {
                proj_dir_owned = p;
            } else {
                if (warn_writer) |w| {
                    if (fsopen.statNoFollow(allocator, fsopen.CWD, p)) |rst| {
                        if (rst.kind == .directory) {
                            w.print("qsrv: ignoring {s} (no quickpack.yaml in {s})\n", .{ p, pd }) catch {};
                        }
                    } else |_| {}
                }
                allocator.free(p);
            }
        } else {
            allocator.free(p);
        }
    }

    if (embedded.len == 0 and pkg_dir_owned == null and proj_dir_owned == null) {
        return .{};
    }

    const pkg_slice: []const []const u8 = if (pkg_dir_owned) |p| &.{p} else &.{};
    const proj_slice: []const []const u8 = if (proj_dir_owned) |p| &.{p} else &.{};

    var failed_path: ?[]u8 = null;
    defer if (failed_path) |fp| allocator.free(fp);

    var rset = qd.loadRecipesLayered(allocator, io, embedded, pkg_slice, proj_slice, "serve", conflict_out, detail_out, &failed_path) catch |err| {
        if (detail_out) |slot| {
            if (slot.* == null) {
                slot.* = failed_path;
                failed_path = null;
            }
        }
        return err;
    };
    errdefer rset.deinit(allocator);

    if (warn_writer) |w| {
        if (engine_pkg_dir) |ed| {
            if (!rset.has_package_recipes) {
                if (rset.recipes.len == 0) {
                    w.print("qsrv: engine package '{s}' contains no recipes; using engine defaults\n", .{ed}) catch {};
                } else {
                    w.print("qsrv: engine package '{s}' contains no recipes; using project recipes\n", .{ed}) catch {};
                }
            }
        }
    }
    return rset;
}

/// Load embedded builtin package recipes (when non-empty), `<engine_pkg_dir>/recipes/<backend>/`,
/// and `<project_dir>/recipes/<backend>/` as ONE sealed `quickdevice.RecipeSet`. Missing folders count as empty.
pub fn loadServeRecipeSetWithEmbedded(
    allocator: Allocator,
    io: std.Io,
    embedded: []const qd.RecipeBuffer,
    engine_pkg_dir: ?[]const u8,
    project_dir: ?[]const u8,
    conflict_out: ?*qd.devmatch.SealConflict,
) qd.recipes.LoadError!qd.RecipeSet {
    return loadServeRecipeSetWithEmbeddedDetail(allocator, io, embedded, engine_pkg_dir, project_dir, conflict_out, null, null);
}

/// Load `<engine_pkg_dir>/recipes` (when present) and `<project_dir>/recipes` (when present)
/// as ONE sealed `quickdevice.RecipeSet` via `quickdevice.loadRecipes(..., "serve", ...)`.
/// Missing folders count as empty.
pub fn loadServeRecipeSet(
    allocator: Allocator,
    io: std.Io,
    engine_pkg_dir: ?[]const u8,
    project_dir: ?[]const u8,
    conflict_out: ?*qd.devmatch.SealConflict,
) qd.recipes.LoadError!qd.RecipeSet {
    return loadServeRecipeSetWithEmbedded(allocator, io, &.{}, engine_pkg_dir, project_dir, conflict_out);
}

fn yamlNodeToJsonValue(
    aa: Allocator,
    node: *const qsyaml.Node,
    recipe_path: []const u8,
    diag: ?*Diagnostic,
) ServeError!std.json.Value {
    return switch (node.*) {
        .null_ => .null,
        .scalar => |sc| blk: {
            if (sc.style == .plain) {
                if (std.mem.eql(u8, sc.text, "null") or std.mem.eql(u8, sc.text, "~")) {
                    break :blk .null;
                }
                if (std.mem.eql(u8, sc.text, "true")) break :blk .{ .bool = true };
                if (std.mem.eql(u8, sc.text, "false")) break :blk .{ .bool = false };
                if (std.fmt.parseInt(i64, sc.text, 10)) |iv| {
                    break :blk .{ .integer = iv };
                } else |_| {}
                if (std.fmt.parseFloat(f64, sc.text)) |fv| {
                    if (std.math.isFinite(fv)) break :blk .{ .float = fv };
                } else |_| {}
            }
            // R4 (#987): resolve only explicit `./` or `../` relative path values against
            // the recipe file directory into canonical absolute paths; bare strings stay verbatim.
            if (recipe_path.len > 0 and sc.text.len > 0 and !std.fs.path.isAbsolute(sc.text) and looksRelativePath(sc.text)) {
                const resolved = resolveRelativeRecipePath(aa, recipe_path, sc.text) orelse {
                    if (diag) |d| d.set("missing relative path '{s}' referenced by recipe '{s}'", .{ sc.text, recipe_path });
                    return error.RelativePathMissing;
                };
                break :blk .{ .string = resolved };
            }
            break :blk .{ .string = try aa.dupe(u8, sc.text) };
        },
        .list => |l| blk: {
            var arr = std.json.Array.init(aa);
            try arr.ensureTotalCapacity(l.items.items.len);
            for (l.items.items) |*item| {
                arr.appendAssumeCapacity(try yamlNodeToJsonValue(aa, item, recipe_path, diag));
            }
            break :blk .{ .array = arr };
        },
        .map => |m| blk: {
            var obj: std.json.ObjectMap = .empty;
            var it = m.entries.iterator();
            while (it.next()) |kv| {
                const k = try aa.dupe(u8, kv.key_ptr.*);
                const v = try yamlNodeToJsonValue(aa, kv.value_ptr, recipe_path, diag);
                try obj.put(aa, k, v);
            }
            break :blk .{ .object = obj };
        },
    };
}

fn validateSamplingDefaultsObject(
    obj: std.json.ObjectMap,
    out: *PartialSamplingDefaults,
    from_recipe: bool,
    diag: ?*Diagnostic,
) ServeError!void {
    // Reject unknown keys in defaults.
    var it = obj.iterator();
    while (it.next()) |kv| {
        var allowed = false;
        for (SAMPLING_DEFAULT_KEYS) |ok| {
            if (std.mem.eql(u8, kv.key_ptr.*, ok)) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            if (diag) |d| {
                if (from_recipe) {
                    d.set("unknown key '{s}' in serve.defaults; {s}{f}", .{ kv.key_ptr.*, NEWER_QSRV_HINT_PREFIX, UPGRADE_QSRV_CMD });
                } else {
                    d.set("unknown key '{s}' in --defaults", .{kv.key_ptr.*});
                }
            }
            return error.UnknownServeKey;
        }
    }

    var validated: qe.Sampling = .{};
    if (openai.parseSamplingDefaultsFields(obj, 0, &validated)) |err_resp| {
        const source = if (from_recipe) "serve.defaults" else "--defaults";
        if (diag) |d| d.set("invalid {s} ({s}): {s}", .{ source, err_resp.param orelse "defaults", err_resp.message });
        return error.InvalidDefaults;
    }

    if (obj.get("temperature")) |v| if (v != .null) {
        out.temperature = validated.temperature;
    };
    if (obj.get("top_p")) |v| if (v != .null) {
        out.top_p = validated.top_p;
    };
    if (obj.get("top_k")) |v| if (v != .null) {
        out.top_k = validated.top_k;
    };
    if (obj.get("min_p")) |v| if (v != .null) {
        out.min_p = validated.min_p;
    };
    if (obj.get("presence_penalty")) |v| if (v != .null) {
        out.presence_penalty = validated.presence_penalty;
    };
    if (obj.get("frequency_penalty")) |v| if (v != .null) {
        out.frequency_penalty = validated.frequency_penalty;
    };
    if (obj.get("repetition_penalty")) |v| if (v != .null) {
        out.repetition_penalty = validated.repeat_penalty;
    };
}

/// Parse and strictly validate a recipe's `serve:` YAML block against the #824 allowlist.
pub fn parseServeBlock(
    allocator: Allocator,
    serve_raw: []const u8,
    recipe_path: []const u8,
    diag: ?*Diagnostic,
) ServeError!ServeOverlay {
    var out: ServeOverlay = .{};
    errdefer out.deinit(allocator);

    const trimmed = std.mem.trim(u8, serve_raw, " \t\r\n");
    if (trimmed.len == 0) return out;

    var ydiag: qsyaml.Diagnostic = .{};
    var doc = qsyaml.parseWithDiag(allocator, serve_raw, .{}, &ydiag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            if (diag) |d| d.set("invalid YAML in serve: block ({s})", .{@errorName(err)});
            return error.InvalidServeValue;
        },
    };
    defer doc.deinit();

    const root_map = doc.asMap(&ydiag) catch {
        if (diag) |d| d.set("serve: block must be a YAML mapping", .{});
        return error.InvalidServeValue;
    };

    const serve_node = root_map.get("serve") orelse return out;
    if (serve_node.isNull()) return out;
    const serve_map = serve_node.asMap("serve", &ydiag) catch {
        if (diag) |d| d.set("serve: value must be a YAML mapping", .{});
        return error.InvalidServeValue;
    };

    // Strict closed allowlist: refuse api_key, host, port, model, engine, settings_json, unknown keys.
    serve_map.expectOnly(&SERVE_ALLOWED_KEYS, &ydiag) catch {
        if (diag) |d| d.set("disallowed key '{s}' in serve: block; {s}{f}", .{ ydiag.keyName() orelse "<unknown>", NEWER_QSRV_HINT_PREFIX, UPGRADE_QSRV_CMD });
        return error.UnknownServeKey;
    };

    if (serve_map.get("context")) |n| {
        const v = n.asInt(u32, "context", &ydiag) catch {
            if (diag) |d| d.set("serve.context must be an unsigned 32-bit integer", .{});
            return error.InvalidServeValue;
        };
        out.context = v;
    }

    if (serve_map.get("max_concurrent")) |n| {
        const v = n.asInt(u32, "max_concurrent", &ydiag) catch {
            if (diag) |d| d.set("serve.max_concurrent must be an unsigned 32-bit integer", .{});
            return error.InvalidServeValue;
        };
        out.max_concurrent = v;
    }

    if (serve_map.get("memory_budget_mb")) |n| {
        const v = n.asInt(u64, "memory_budget_mb", &ydiag) catch {
            if (diag) |d| d.set("serve.memory_budget_mb must be an unsigned 64-bit integer", .{});
            return error.InvalidServeValue;
        };
        out.memory_budget_mb = v;
    }

    if (serve_map.get("weight")) |n| {
        if (!n.isNull()) {
            switch (n.*) {
                .scalar => {
                    const w = n.asString("weight", &ydiag) catch {
                        if (diag) |d| d.set("serve.weight must be a string package name or a non-empty list of package names", .{});
                        return error.InvalidServeValue;
                    };
                    if (!isSafeWeightName(w)) {
                        if (diag) |d| d.set("serve.weight '{s}' is not a valid package name", .{w});
                        return error.InvalidServeValue;
                    }
                    out.weight = try allocator.dupe(u8, w);
                },
                .list => |l| {
                    const items = l.items.items;
                    if (items.len == 0) {
                        if (diag) |d| d.set("serve.weight list must not be empty", .{});
                        return error.InvalidServeValue;
                    }
                    var list: std.ArrayListUnmanaged([]u8) = .empty;
                    errdefer {
                        for (list.items) |w| allocator.free(w);
                        list.deinit(allocator);
                    }
                    for (items) |item| {
                        const w = item.asString("weight", &ydiag) catch {
                            if (diag) |d| d.set("serve.weight list entries must be string package names", .{});
                            return error.InvalidServeValue;
                        };
                        if (!isSafeWeightName(w)) {
                            if (diag) |d| d.set("serve.weight '{s}' is not a valid package name", .{w});
                            return error.InvalidServeValue;
                        }
                        for (list.items) |prev| {
                            if (std.mem.eql(u8, prev, w)) {
                                if (diag) |d| d.set("duplicate package name '{s}' in serve.weight", .{w});
                                return error.InvalidServeValue;
                            }
                        }
                        try list.append(allocator, try allocator.dupe(u8, w));
                    }
                    out.weight_candidates = try list.toOwnedSlice(allocator);
                },
                else => {
                    if (diag) |d| d.set("serve.weight must be a string package name or a non-empty list of package names", .{});
                    return error.InvalidServeValue;
                },
            }
        }
    }

    if (serve_map.get("tokenizer")) |n| {
        if (!n.isNull()) {
            const t = n.asString("tokenizer", &ydiag) catch {
                if (diag) |d| d.set("serve.tokenizer must be a string package name", .{});
                return error.InvalidServeValue;
            };
            if (t.len == 0) {
                out.tokenizer_cleared = true;
            } else {
                if (!isSafeWeightName(t)) {
                    if (diag) |d| d.set("serve.tokenizer '{s}' is not a valid package name", .{t});
                    return error.InvalidServeValue;
                }
                out.tokenizer = try allocator.dupe(u8, t);
            }
        }
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    if (serve_map.get("engine_options")) |n| {
        if (!n.isNull()) {
            const eo_map = n.asMap("engine_options", &ydiag) catch {
                if (diag) |d| d.set("serve.engine_options must be a YAML mapping", .{});
                return error.InvalidEngineOptions;
            };
            if (eo_map.get("cuda_rms_threads") != null) {
                if (diag) |d| d.set("serve.engine_options option 'cuda_rms_threads' is not supported", .{});
                return error.InvalidEngineOptions;
            }
            if (eo_map.get("tokenizer_dir") != null) {
                if (diag) |d| d.set("serve.engine_options option 'tokenizer_dir' is managed by serve.tokenizer; set serve.tokenizer instead", .{});
                return error.InvalidEngineOptions;
            }
            const jval = try yamlNodeToJsonValue(aa, n, recipe_path, diag);
            out.engine_options_json = try std.json.Stringify.valueAlloc(allocator, jval, .{});
        }
    }

    if (serve_map.get("defaults")) |n| {
        if (!n.isNull()) {
            _ = n.asMap("defaults", &ydiag) catch {
                if (diag) |d| d.set("serve.defaults must be a YAML mapping", .{});
                return error.InvalidDefaults;
            };
            const jval = try yamlNodeToJsonValue(aa, n, "", diag);
            try validateSamplingDefaultsObject(jval.object, &out.defaults, true, diag);
        }
    }

    return out;
}

/// Format a `devmatch.MatchOutcome` into a concise human reason string.
pub fn formatMismatchReasonAlloc(allocator: Allocator, outcome: *const qd.devmatch.MatchOutcome) Allocator.Error![]u8 {
    var detail_buf: [256]u8 = undefined;
    const pred = outcome.mismatch_predicate orelse "target";
    const reason = outcome.mismatch_reason orelse "mismatch";
    if (outcome.mismatch_values) |values| return std.fmt.allocPrint(allocator, "{s}: {f}", .{ reason, values });
    if (outcome.formatDetail(&detail_buf)) |det| {
        return std.fmt.allocPrint(allocator, "{s}: {s} ({s})", .{ pred, reason, det });
    }
    return std.fmt.allocPrint(allocator, "{s}: {s}", .{ pred, reason });
}

fn collectMatchingVariantsAlloc(
    allocator: Allocator,
    set: *const qd.RecipeSet,
    device: *const qd.DeviceProfile,
    endpoint: ?[]const u8,
) Allocator.Error![][]u8 {
    const view = qd.devmatch.MatchProfile.fromDeviceProfile(device);
    var list: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (list.items) |s| allocator.free(s);
        list.deinit(allocator);
    }

    for (set.recipes) |r| {
        const vname = r.variant orelse continue;
        // Check whether this variant produces a valid matching chain on this device.
        const ch = qd.devmatch.chainWithVariant(allocator, set.sealed, &view, endpoint, vname) catch continue;
        defer allocator.free(ch);
        if (ch.len == 0) continue;

        var seen = false;
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, vname)) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            try list.append(allocator, try allocator.dupe(u8, vname));
        }
    }

    const less = struct {
        fn f(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.f;
    std.mem.sort([]u8, list.items, {}, less);
    return list.toOwnedSlice(allocator);
}

pub fn mergeEngineOptionStringAlloc(
    allocator: Allocator,
    base_options_json: []const u8,
    key: []const u8,
    val: []const u8,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeByte('{');
    try std.json.Stringify.encodeJsonString(key, .{}, w);
    try w.writeByte(':');
    try std.json.Stringify.encodeJsonString(val, .{}, w);
    try w.writeByte('}');
    const overlay = aw.written();
    const base = if (base_options_json.len > 0) base_options_json else "{}";
    return mergeJsonObjectsAlloc(allocator, base, overlay, true, null);
}

/// Build the effective `Open.options_json` passed to the engine by layering host-owned
/// runtime options (`tokenizer_dir` when `serve.tokenizer` resolved a companion pack, and
/// `prompt_logits_dump` when `--prompt-logits-dump` is set) on top of `base_options_json`.
/// When neither override is set, returns a copy of `base_options_json` unchanged.
pub fn buildEffectiveOptionsJsonAlloc(
    allocator: Allocator,
    base_options_json: []const u8,
    tokenizer_dir: ?[]const u8,
    prompt_logits_dump: ?[]const u8,
) ![]u8 {
    var current = try allocator.dupe(u8, base_options_json);
    errdefer allocator.free(current);
    if (tokenizer_dir) |tok_dir| {
        const next = try mergeEngineOptionStringAlloc(allocator, current, "tokenizer_dir", tok_dir);
        allocator.free(current);
        current = next;
    }
    if (prompt_logits_dump) |dump_path| {
        const next = try mergeEngineOptionStringAlloc(allocator, current, "prompt_logits_dump", dump_path);
        allocator.free(current);
        current = next;
    }
    return current;
}

test "error-path: buildEffectiveOptionsJsonAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            const out = try buildEffectiveOptionsJsonAlloc(a, "{\"draft_tokens\":4}", "/packs/tok", "/tmp/logits.bin");
            defer a.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "\"tokenizer_dir\":\"/packs/tok\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, out, "\"prompt_logits_dump\":\"/tmp/logits.bin\"") != null);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

fn mergeJsonObjectsAlloc(
    allocator: Allocator,
    base_json: []const u8,
    overlay_json: []const u8,
    allow_host_managed: bool,
    diag: ?*Diagnostic,
) ServeError![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var merged: std.json.ObjectMap = .empty;
    if (base_json.len > 0) {
        const bp = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, base_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NestingTooDeep => {
                if (diag) |d| d.set("base engine_options exceeds maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
                return error.InvalidEngineOptions;
            },
            else => {
                if (diag) |d| d.set("malformed JSON in base engine_options", .{});
                return error.InvalidEngineOptions;
            },
        };
        if (bp != .object) {
            if (diag) |d| d.set("engine_options must be a JSON object", .{});
            return error.InvalidEngineOptions;
        }
        var it = bp.object.iterator();
        while (it.next()) |kv| {
            try merged.put(aa, kv.key_ptr.*, kv.value_ptr.*);
        }
    }
    if (overlay_json.len > 0) {
        const op = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, overlay_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NestingTooDeep => {
                if (diag) |d| d.set("--engine-options exceeds maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
                return error.InvalidEngineOptions;
            },
            else => {
                if (diag) |d| d.set("malformed JSON in --engine-options", .{});
                return error.InvalidEngineOptions;
            },
        };
        if (op != .object) {
            if (diag) |d| d.set("--engine-options must be a JSON object", .{});
            return error.InvalidEngineOptions;
        }
        var it = op.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "cuda_rms_threads")) {
                if (diag) |d| d.set("engine_options option 'cuda_rms_threads' is not supported", .{});
                return error.InvalidEngineOptions;
            }
            if (!allow_host_managed and std.mem.eql(u8, kv.key_ptr.*, "tokenizer_dir")) {
                if (diag) |d| d.set("engine_options option 'tokenizer_dir' is managed by serve.tokenizer; set serve.tokenizer instead", .{});
                return error.InvalidEngineOptions;
            }
            try merged.put(aa, kv.key_ptr.*, kv.value_ptr.*);
        }
    }
    if (merged.count() == 0) return allocator.alloc(u8, 0);
    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = merged }, .{});
}

pub const PickerIo = struct {
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    is_tty: bool = false,
};

pub const ResolveServeInput = struct {
    device: *const qd.DeviceProfile,
    backend: []const u8,
    backend_rule: []const u8 = "matched",
    overlay_note: []const u8 = "",
    set: *const qd.RecipeSet,
    forced_recipe: ?[]const u8 = null,
    variant: ?[]const u8 = null,
    /// Optional per-field sampling defaults loaded from `<model>/generation_config.json`
    /// (`--use-generation-config`). Precedence per field: `default < generation_config < recipe < flag`.
    generation_config_defaults: ?PartialSamplingDefaults = null,
    /// Optional `QSRV_MEMORY_BUDGET_MB` environment override (`#1028`).
    /// Precedence: `--memory-budget-mb` > `QSRV_MEMORY_BUDGET_MB` > `serve.memory_budget_mb` > device `alloc_ceiling`.
    env_memory_budget_mb: ?u64 = null,
    flags: FlagOverrides = .{},
    picker: ?PickerIo = null,
    /// No `--engine` was given and no engine package was found, so the built-in engine serves.
    no_engine_package: bool = false,
};

fn effectiveChainWeight(aa: Allocator, set: *const qd.RecipeSet, chain: []const usize) ?[]const u8 {
    var weight: ?[]const u8 = null;
    for (chain) |idx| {
        const r = set.recipes[idx];
        const ov = parseServeBlock(aa, r.payload_raw, r.path, null) catch continue;
        if (ov.weight) |w| {
            weight = w;
        } else if (ov.weight_candidates.len > 0) {
            weight = ov.weight_candidates[0];
        }
    }
    return weight;
}

fn buildInteractiveChoice(
    allocator: Allocator,
    set: *const qd.RecipeSet,
    device: *const qd.DeviceProfile,
    backend: []const u8,
    plain_sel: *const qd.Selection,
    variants: []const []u8,
    picker: PickerIo,
    diag: ?*Diagnostic,
) !?struct { forced_name: ?[]const u8, variant_name: ?[]const u8 } {
    if (!picker.is_tty or set.recipes.len <= 1) return null;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const ChoiceTarget = struct {
        forced_name: ?[]const u8 = null,
        variant_name: ?[]const u8 = null,
    };

    var compat_items: std.ArrayListUnmanaged(qterm.ChoiceItem) = .empty;
    var compat_targets: std.ArrayListUnmanaged(ChoiceTarget) = .empty;
    var compat_indices: std.ArrayListUnmanaged(usize) = .empty;

    // Section 1: deepest plain match first (default), then its matching @variant recipes.
    if (plain_sel.chain.len > 0) {
        const win_idx = plain_sel.chain[plain_sel.chain.len - 1];
        const plain_detail = if (effectiveChainWeight(aa, set, plain_sel.chain)) |wname|
            try std.fmt.allocPrint(aa, "{s} (weight: {s})", .{ set.recipes[win_idx].path, wname })
        else
            set.recipes[win_idx].path;
        try compat_items.append(aa, .{
            .label = set.recipes[win_idx].name,
            .detail = plain_detail,
            .selectable = true,
        });
        try compat_targets.append(aa, .{ .forced_name = null, .variant_name = null });
        for (plain_sel.chain) |ci| try compat_indices.append(aa, ci);
    }

    for (variants) |vname| {
        const vsel = qd.selectChain(aa, set, device, backend, null, vname, null) catch continue;
        if (vsel.chain.len == 0) continue;
        const win_idx = vsel.chain[vsel.chain.len - 1];
        const detail = if (effectiveChainWeight(aa, set, vsel.chain)) |wname|
            try std.fmt.allocPrint(aa, "variant {s} (--variant {s}, weight: {s})", .{ vname, vname, wname })
        else
            try std.fmt.allocPrint(aa, "variant {s} (--variant {s})", .{ vname, vname });
        try compat_items.append(aa, .{
            .label = set.recipes[win_idx].name,
            .detail = detail,
            .selectable = true,
        });
        try compat_targets.append(aa, .{ .forced_name = null, .variant_name = vname });
        for (vsel.chain) |ci| try compat_indices.append(aa, ci);
    }

    // Section 2: non-compatible recipes, each with its first mismatch.
    // Picking one acts like `--recipe <name>`, so recipes requiring unobserved attested
    // features (e.g. nax) are listed as unavailable with the exact quickdevice reason.
    var incompat_items: std.ArrayListUnmanaged(qterm.ChoiceItem) = .empty;
    var incompat_targets: std.ArrayListUnmanaged(ChoiceTarget) = .empty;

    const view = qd.devmatch.MatchProfile.fromDeviceProfile(device);
    for (set.recipes, 0..) |r, idx| {
        var in_compat = false;
        for (compat_indices.items) |ci| {
            if (ci == idx) {
                in_compat = true;
                break;
            }
        }
        if (in_compat) continue;

        const outcome = qd.devmatch.acceptsWithEndpoint(&view, backend, &r.target);
        if (outcome.matched) continue;

        const mismatch_str = try formatMismatchReasonAlloc(aa, &outcome);
        var sdiag: qd.SelectDiagnostic = .{};
        var selectable = true;
        var unavail_reason: ?[]const u8 = null;

        if (qd.selectChain(aa, set, device, backend, r.name, null, &sdiag)) |_| {
            selectable = true;
        } else |err| switch (err) {
            error.AttestedFeatureNotObserved => {
                selectable = false;
                unavail_reason = try aa.dupe(u8, sdiag.message());
            },
            else => {
                selectable = false;
                unavail_reason = mismatch_str;
            },
        }

        try incompat_items.append(aa, .{
            .label = r.name,
            .detail = mismatch_str,
            .selectable = selectable,
            .unavailable_reason = unavail_reason,
        });
        try incompat_targets.append(aa, .{ .forced_name = r.name, .variant_name = null });
    }

    const total = compat_items.items.len + incompat_items.items.len;
    if (total <= 1) return null;

    // Only the plain match is a default: it is what a run without a terminal uses.
    const default_idx: ?usize = if (plain_sel.chain.len > 0) 0 else null;

    const sections = [_]qterm.ChoiceSection{
        .{ .heading = "Compatible recipes", .items = compat_items.items },
        .{ .heading = "Incompatible recipes", .items = incompat_items.items },
    };

    const chosen = (qterm.readChoiceOrNone(
        picker.reader,
        picker.writer,
        "Choose a serving recipe",
        &sections,
        default_idx,
    ) catch |err| switch (err) {
        error.EndOfStream => {
            setPickDiag(diag, err);
            return error.EndOfStream;
        },
        else => return null,
    }) orelse return null;

    const target = if (chosen.section_index == 0)
        compat_targets.items[chosen.item_index]
    else
        incompat_targets.items[chosen.item_index];

    return .{
        .forced_name = if (target.forced_name) |s| try allocator.dupe(u8, s) else null,
        .variant_name = if (target.variant_name) |s| try allocator.dupe(u8, s) else null,
    };
}

/// Select the active recipe chain (including interactive 2-section TTY picker when
/// no `--recipe`/`QSRV_RECIPE`/`--variant` is set), validate every `serve:` block in the
/// chain, merge values with CLI flag precedence, and build full provenance traces.
pub fn resolveServeConfig(
    allocator: Allocator,
    input: ResolveServeInput,
    diag: ?*Diagnostic,
) ServeError!ResolvedServe {
    // Validate every recipe's `serve:` block in the sealed set up front so malformed
    // recipes fail closed immediately (even if a non-matching recipe has an illegal key).
    for (input.set.recipes) |r| {
        var check_ov = try parseServeBlock(allocator, r.payload_raw, r.path, diag);
        check_ov.deinit(allocator);
    }

    // Refuse `--recipe` / `QSRV_RECIPE` combined with `--variant`: a forced recipe name
    // already carries any `@variant`, and `quickdevice.selectChain` ignores `variant` when forced.
    if (input.forced_recipe != null and input.variant != null) {
        if (diag) |d| d.set(
            "--recipe / QSRV_RECIPE ('{s}') cannot be combined with --variant ('{s}'); specify '@{s}' in the recipe name instead",
            .{ input.forced_recipe.?, input.variant.?, input.variant.? },
        );
        return error.ConflictingRecipeAndVariant;
    }

    const all_variants = try collectMatchingVariantsAlloc(allocator, input.set, input.device, input.backend);
    defer {
        for (all_variants) |v| allocator.free(v);
        allocator.free(all_variants);
    }

    var effective_forced: ?[]const u8 = input.forced_recipe;
    var effective_variant: ?[]const u8 = input.variant;
    var owned_picked_forced: ?[]u8 = null;
    defer if (owned_picked_forced) |s| allocator.free(s);
    var owned_picked_variant: ?[]u8 = null;
    defer if (owned_picked_variant) |s| allocator.free(s);

    // Interactive picker only when no --recipe / QSRV_RECIPE / --variant was provided AND
    // no plain recipe matches this machine (a matched machine starts directly without prompting).
    if (effective_forced == null and effective_variant == null) {
        if (input.picker) |pk| {
            var plain_probe = qd.selectChain(allocator, input.set, input.device, input.backend, null, null, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => qd.Selection{},
            };
            defer plain_probe.deinit(allocator);

            if (plain_probe.chain.len == 0) {
                const picked_opt = try buildInteractiveChoice(allocator, input.set, input.device, input.backend, &plain_probe, all_variants, pk, diag);
                if (picked_opt) |picked| {
                    owned_picked_forced = if (picked.forced_name) |s| @constCast(s) else null;
                    owned_picked_variant = if (picked.variant_name) |s| @constCast(s) else null;
                    effective_forced = picked.forced_name;
                    effective_variant = picked.variant_name;
                }
            }
        }
    }

    var sdiag: qd.SelectDiagnostic = .{};
    var sel = qd.selectChain(
        allocator,
        input.set,
        input.device,
        input.backend,
        effective_forced,
        effective_variant,
        &sdiag,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.RecipeNotFound => {
            if (diag) |d| d.set("{s}", .{sdiag.message()});
            return error.RecipeNotFound;
        },
        error.AmbiguousRecipeName => {
            if (diag) |d| d.set("{s}", .{sdiag.message()});
            return error.AmbiguousRecipeName;
        },
        error.AttestedFeatureNotObserved => {
            if (diag) |d| d.set("{s}", .{sdiag.message()});
            return error.AttestedFeatureNotObserved;
        },
        error.VariantNotFound => {
            if (diag) |d| {
                if (all_variants.len == 0 and input.no_engine_package) {
                    d.set("variant '{s}' not found: no engine package was found in this folder or in your packages; start qsrv in the folder of the project that has the engine package, or pass --engine <name or library path>", .{effective_variant orelse ""});
                } else if (all_variants.len == 0) {
                    d.set("variant '{s}' not found (no variants available for this device)", .{effective_variant orelse ""});
                } else {
                    var aw: std.Io.Writer.Allocating = .init(allocator);
                    defer aw.deinit();
                    aw.writer.print("variant '{s}' not found; available variants: ", .{effective_variant orelse ""}) catch {};
                    for (all_variants, 0..) |v, i| {
                        if (i > 0) aw.writer.writeAll(", ") catch {};
                        aw.writer.writeAll(v) catch {};
                    }
                    d.set("{s}", .{aw.written()});
                }
            }
            return error.VariantNotFound;
        },
    };
    defer sel.deinit(allocator);

    // Filter `available_variants` for startup line: other available variants (excluding active variant).
    var other_variants: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (other_variants.items) |v| allocator.free(v);
        other_variants.deinit(allocator);
    }
    for (all_variants) |v| {
        if (effective_variant) |ev| {
            if (std.mem.eql(u8, v, ev)) continue;
        }
        try other_variants.append(allocator, try allocator.dupe(u8, v));
    }

    // Build chain steps + merge serve overlays parent -> child.
    var chain_steps: std.ArrayListUnmanaged(ChainStep) = .empty;
    errdefer {
        for (chain_steps.items) |*cs| cs.deinit(allocator);
        chain_steps.deinit(allocator);
    }

    const device_ceiling_mb: u64 = qd.effectiveAllocCeiling(input.device) / (1024 * 1024);

    var ctx_val: u32 = 0;
    var ctx_src: []const u8 = "default";
    var mc_val: u32 = 0;
    var mc_src: []const u8 = "default";
    var mb_val: u64 = device_ceiling_mb;
    var mb_src: []const u8 = if (device_ceiling_mb > 0) "device-alloc-ceiling" else "default";
    var mb_clamped_from: ?u64 = null;
    var weight_val: ?[]u8 = null;
    errdefer if (weight_val) |w| allocator.free(w);
    var weight_candidates: [][]u8 = &.{};
    errdefer if (weight_candidates.len > 0) {
        for (weight_candidates) |w| allocator.free(w);
        allocator.free(weight_candidates);
    };
    var weight_src: []const u8 = "default";
    var tokenizer_val: ?[]u8 = null;
    errdefer if (tokenizer_val) |t| allocator.free(t);
    var tokenizer_src: []const u8 = "default";
    var opt_json: []u8 = try allocator.alloc(u8, 0);
    errdefer allocator.free(opt_json);

    const OptionKeyEntry = struct {
        value: []u8,
        source: []const u8,
    };
    var opt_key_traces: std.StringArrayHashMapUnmanaged(OptionKeyEntry) = .empty;
    defer {
        for (opt_key_traces.keys(), opt_key_traces.values()) |k, v| {
            allocator.free(k);
            allocator.free(v.value);
        }
        opt_key_traces.deinit(allocator);
    }

    const recordOptionKeys = struct {
        fn record(
            alloc: Allocator,
            map: *std.StringArrayHashMapUnmanaged(OptionKeyEntry),
            json_str: []const u8,
            source: []const u8,
        ) ServeError!void {
            if (json_str.len == 0) return;
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json_str, .{}) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidEngineOptions,
            };
            if (parsed != .object) return error.InvalidEngineOptions;
            var it = parsed.object.iterator();
            while (it.next()) |kv| {
                const val_json = try std.json.Stringify.valueAlloc(alloc, kv.value_ptr.*, .{});
                errdefer alloc.free(val_json);
                if (map.getPtr(kv.key_ptr.*)) |existing| {
                    alloc.free(existing.value);
                    existing.* = .{ .value = val_json, .source = source };
                } else {
                    const owned_key = try alloc.dupe(u8, kv.key_ptr.*);
                    errdefer alloc.free(owned_key);
                    try map.put(alloc, owned_key, .{ .value = val_json, .source = source });
                }
            }
        }
    }.record;

    var sd: qe.Sampling = .{};
    var sd_temp_src: []const u8 = "default";
    var sd_topp_src: []const u8 = "default";
    var sd_topk_src: []const u8 = "default";
    var sd_minp_src: []const u8 = "default";
    var sd_pres_src: []const u8 = "default";
    var sd_freq_src: []const u8 = "default";
    var sd_rep_src: []const u8 = "default";

    // Layer 1 (--use-generation-config): default < generation_config < recipe < flag.
    if (input.generation_config_defaults) |gc| {
        if (gc.temperature) |v| {
            sd.temperature = v;
            sd_temp_src = "generation_config";
        }
        if (gc.top_p) |v| {
            sd.top_p = v;
            sd_topp_src = "generation_config";
        }
        if (gc.top_k) |v| {
            sd.top_k = v;
            sd_topk_src = "generation_config";
        }
        if (gc.min_p) |v| {
            sd.min_p = v;
            sd_minp_src = "generation_config";
        }
        if (gc.presence_penalty) |v| {
            sd.presence_penalty = v;
            sd_pres_src = "generation_config";
        }
        if (gc.frequency_penalty) |v| {
            sd.frequency_penalty = v;
            sd_freq_src = "generation_config";
        }
        if (gc.repetition_penalty) |v| {
            sd.repeat_penalty = v;
            sd_rep_src = "generation_config";
        }
    }

    for (sel.chain) |idx| {
        const r = input.set.recipes[idx];
        const reason_str = switch (sel.rule) {
            .forced => try allocator.dupe(u8, "forced (--recipe)"),
            .matched => if (r.variant) |vn|
                try std.fmt.allocPrint(allocator, "matched device (variant {s})", .{vn})
            else
                try allocator.dupe(u8, "matched device"),
            .none => try allocator.dupe(u8, "none"),
        };
        try chain_steps.append(allocator, .{
            .name = try allocator.dupe(u8, r.name),
            .path = try allocator.dupe(u8, r.path),
            .reason = reason_str,
            .source = r.source,
        });

        var ov = try parseServeBlock(allocator, r.payload_raw, r.path, diag);
        defer ov.deinit(allocator);

        // In recipe YAML, 0 means "not set" so a child omits a knob without clearing its parent.
        if (ov.context) |v| {
            if (v > 0) {
                ctx_val = v;
                ctx_src = r.name;
            }
        }
        if (ov.max_concurrent) |v| {
            if (v > 0) {
                mc_val = v;
                mc_src = r.name;
            }
        }
        if (ov.memory_budget_mb) |v| {
            if (v > 0) {
                mb_val = v;
                mb_src = r.name;
            }
        }
        if (ov.weight) |w| {
            const next_w = try allocator.dupe(u8, w);
            if (weight_val) |prev_w| allocator.free(prev_w);
            if (weight_candidates.len > 0) {
                for (weight_candidates) |prev_c| allocator.free(prev_c);
                allocator.free(weight_candidates);
                weight_candidates = &.{};
            }
            weight_val = next_w;
            weight_src = r.name;
        } else if (ov.weight_candidates.len > 0) {
            var next_c = try allocator.alloc([]u8, ov.weight_candidates.len);
            var duped: usize = 0;
            errdefer {
                for (next_c[0..duped]) |s| allocator.free(s);
                allocator.free(next_c);
            }
            for (ov.weight_candidates, 0..) |c, ci| {
                next_c[ci] = try allocator.dupe(u8, c);
                duped += 1;
            }
            if (weight_val) |prev_w| {
                allocator.free(prev_w);
                weight_val = null;
            }
            if (weight_candidates.len > 0) {
                for (weight_candidates) |prev_c| allocator.free(prev_c);
                allocator.free(weight_candidates);
            }
            weight_candidates = next_c;
            weight_src = r.name;
        }
        if (ov.tokenizer) |t| {
            const next_t = try allocator.dupe(u8, t);
            if (tokenizer_val) |prev_t| allocator.free(prev_t);
            tokenizer_val = next_t;
            tokenizer_src = r.name;
        } else if (ov.tokenizer_cleared) {
            if (tokenizer_val) |prev_t| {
                allocator.free(prev_t);
                tokenizer_val = null;
            }
            tokenizer_src = "default";
        }
        if (ov.engine_options_json) |eo| {
            const next = try mergeJsonObjectsAlloc(allocator, opt_json, eo, false, diag);
            allocator.free(opt_json);
            opt_json = next;
            try recordOptionKeys(allocator, &opt_key_traces, eo, r.name);
        }
        if (ov.defaults.temperature) |v| {
            sd.temperature = v;
            sd_temp_src = r.name;
        }
        if (ov.defaults.top_p) |v| {
            sd.top_p = v;
            sd_topp_src = r.name;
        }
        if (ov.defaults.top_k) |v| {
            sd.top_k = v;
            sd_topk_src = r.name;
        }
        if (ov.defaults.min_p) |v| {
            sd.min_p = v;
            sd_minp_src = r.name;
        }
        if (ov.defaults.presence_penalty) |v| {
            sd.presence_penalty = v;
            sd_pres_src = r.name;
        }
        if (ov.defaults.frequency_penalty) |v| {
            sd.frequency_penalty = v;
            sd_freq_src = r.name;
        }
        if (ov.defaults.repetition_penalty) |v| {
            sd.repeat_penalty = v;
            sd_rep_src = r.name;
        }
    }

    // Apply QSRV_MEMORY_BUDGET_MB env override (env beats recipe; CLI flag beats env, #1028).
    if (input.env_memory_budget_mb) |v| {
        if (v > 0) {
            mb_val = v;
            mb_src = "env";
        }
    }

    // Apply CLI flags (flags beat env, recipe, and generation_config values).
    if (input.flags.context) |v| {
        if (v > 0) {
            ctx_val = v;
            ctx_src = "flag";
        }
    }
    if (input.flags.max_concurrent) |v| {
        mc_val = v;
        mc_src = "flag";
    }
    if (input.flags.memory_budget_mb) |v| {
        if (v > 0) {
            mb_val = v;
            mb_src = "flag";
        }
    }

    // Narrow-only clamp against hardware `alloc_ceiling` (#1028): no knob may exceed the OS-safe ceiling.
    if (device_ceiling_mb > 0 and mb_val > device_ceiling_mb) {
        mb_clamped_from = mb_val;
        mb_val = device_ceiling_mb;
    }
    if (input.flags.engine_options_json) |eo| {
        const next = try mergeJsonObjectsAlloc(allocator, opt_json, eo, false, diag);
        allocator.free(opt_json);
        opt_json = next;
        try recordOptionKeys(allocator, &opt_key_traces, eo, "flag");
    }
    if (input.flags.defaults_json) |dj| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), dj, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NestingTooDeep => {
                if (diag) |d| d.set("--defaults exceeds maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
                return error.InvalidDefaults;
            },
            else => {
                if (diag) |d| d.set("malformed JSON in --defaults", .{});
                return error.InvalidDefaults;
            },
        };
        if (parsed != .object) {
            if (diag) |d| d.set("--defaults must be a JSON object", .{});
            return error.InvalidDefaults;
        }
        var fdef: PartialSamplingDefaults = .{};
        try validateSamplingDefaultsObject(parsed.object, &fdef, false, diag);
        if (fdef.temperature) |v| {
            sd.temperature = v;
            sd_temp_src = "flag";
        }
        if (fdef.top_p) |v| {
            sd.top_p = v;
            sd_topp_src = "flag";
        }
        if (fdef.top_k) |v| {
            sd.top_k = v;
            sd_topk_src = "flag";
        }
        if (fdef.min_p) |v| {
            sd.min_p = v;
            sd_minp_src = "flag";
        }
        if (fdef.presence_penalty) |v| {
            sd.presence_penalty = v;
            sd_pres_src = "flag";
        }
        if (fdef.frequency_penalty) |v| {
            sd.frequency_penalty = v;
            sd_freq_src = "flag";
        }
        if (fdef.repetition_penalty) |v| {
            sd.repeat_penalty = v;
            sd_rep_src = "flag";
        }
    }

    // Collect root mismatches (for R6 no-match reporting and recipe show).
    var root_mismatches: std.ArrayListUnmanaged(MismatchSummary) = .empty;
    errdefer {
        for (root_mismatches.items) |*m| m.deinit(allocator);
        root_mismatches.deinit(allocator);
    }
    for (sel.mismatches) |mm| {
        const is_root = input.set.recipes[mm.index].extends == null;
        if (!is_root) continue;
        try root_mismatches.append(allocator, .{
            .recipe_name = try allocator.dupe(u8, mm.name),
            .path = try allocator.dupe(u8, mm.path),
            .reason = try formatMismatchReasonAlloc(allocator, &mm.outcome),
            .is_root = true,
        });
    }

    // Build complete provenance trace list.
    var traces: std.ArrayListUnmanaged(ValueTrace) = .empty;
    errdefer {
        for (traces.items) |*t| t.deinit(allocator);
        traces.deinit(allocator);
    }
    const def_sd: qe.Sampling = .{};

    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "context"),
        .default_value = try allocator.dupe(u8, "0"),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{ctx_val}),
        .source = try allocator.dupe(u8, ctx_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "max_concurrent"),
        .default_value = try allocator.dupe(u8, "0"),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{mc_val}),
        .source = try allocator.dupe(u8, mc_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "memory_budget_mb"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{device_ceiling_mb}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{mb_val}),
        .source = try allocator.dupe(u8, mb_src),
    });
    if (weight_val) |w| {
        try traces.append(allocator, .{
            .key = try allocator.dupe(u8, "weight"),
            .default_value = try allocator.dupe(u8, "(unset)"),
            .effective_value = try allocator.dupe(u8, w),
            .source = try allocator.dupe(u8, weight_src),
        });
    } else if (weight_candidates.len > 0) {
        const joined = try std.mem.join(allocator, ", ", weight_candidates);
        errdefer allocator.free(joined);
        try traces.append(allocator, .{
            .key = try allocator.dupe(u8, "weight"),
            .default_value = try allocator.dupe(u8, "(unset)"),
            .effective_value = joined,
            .source = try allocator.dupe(u8, weight_src),
        });
    }
    if (tokenizer_val) |t| {
        try traces.append(allocator, .{
            .key = try allocator.dupe(u8, "tokenizer"),
            .default_value = try allocator.dupe(u8, "(unset)"),
            .effective_value = try allocator.dupe(u8, t),
            .source = try allocator.dupe(u8, tokenizer_src),
        });
    }
    if (opt_key_traces.count() == 0) {
        try traces.append(allocator, .{
            .key = try allocator.dupe(u8, "engine_options"),
            .default_value = try allocator.dupe(u8, "{}"),
            .effective_value = try allocator.dupe(u8, "{}"),
            .source = try allocator.dupe(u8, "default"),
        });
    } else {
        const sorted_keys = try allocator.alloc([]const u8, opt_key_traces.count());
        defer allocator.free(sorted_keys);
        for (opt_key_traces.keys(), 0..) |k, i| sorted_keys[i] = k;
        std.mem.sort([]const u8, sorted_keys, {}, struct {
            fn less(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.less);
        for (sorted_keys) |k| {
            const entry = opt_key_traces.get(k).?;
            try traces.append(allocator, .{
                .key = try std.fmt.allocPrint(allocator, "engine_options.{s}", .{k}),
                .default_value = try allocator.dupe(u8, "(unset)"),
                .effective_value = try allocator.dupe(u8, entry.value),
                .source = try allocator.dupe(u8, entry.source),
            });
        }
    }
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.temperature"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.temperature}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.temperature}),
        .source = try allocator.dupe(u8, sd_temp_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.top_p"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.top_p}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.top_p}),
        .source = try allocator.dupe(u8, sd_topp_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.top_k"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.top_k}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.top_k}),
        .source = try allocator.dupe(u8, sd_topk_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.min_p"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.min_p}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.min_p}),
        .source = try allocator.dupe(u8, sd_minp_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.presence_penalty"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.presence_penalty}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.presence_penalty}),
        .source = try allocator.dupe(u8, sd_pres_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.frequency_penalty"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.frequency_penalty}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.frequency_penalty}),
        .source = try allocator.dupe(u8, sd_freq_src),
    });
    try traces.append(allocator, .{
        .key = try allocator.dupe(u8, "defaults.repetition_penalty"),
        .default_value = try std.fmt.allocPrint(allocator, "{d}", .{def_sd.repeat_penalty}),
        .effective_value = try std.fmt.allocPrint(allocator, "{d}", .{sd.repeat_penalty}),
        .source = try allocator.dupe(u8, sd_rep_src),
    });

    var values_set: usize = 0;
    for (traces.items) |t| {
        if (!std.mem.eql(u8, t.source, "default") and !std.mem.eql(u8, t.source, "device-alloc-ceiling")) {
            values_set += 1;
        }
    }

    const dev_name = if (!qd.isUnsetString(input.device.name)) input.device.name else "unknown";
    const gpu_fam = if (!qd.isUnsetString(input.device.gpu_family)) input.device.gpu_family else "";
    const dev_origin: []const u8 = if (gpu_fam.len > 0)
        @tagName(input.device.provenance.gpu_family)
    else
        @tagName(input.device.provenance.name);

    var skipped_copies: std.ArrayListUnmanaged(qd.SkippedEntry) = .empty;
    errdefer {
        for (skipped_copies.items) |*sk| sk.deinit(allocator);
        skipped_copies.deinit(allocator);
    }
    for (input.set.skipped) |sk| {
        const p = try allocator.dupe(u8, sk.path);
        errdefer allocator.free(p);
        const r = try allocator.dupe(u8, sk.reason);
        errdefer allocator.free(r);
        try skipped_copies.append(allocator, .{ .path = p, .reason = r });
    }

    return .{
        .device_name = try allocator.dupe(u8, dev_name),
        .gpu_family = try allocator.dupe(u8, gpu_fam),
        .origin = try allocator.dupe(u8, dev_origin),
        .overlay_note = try allocator.dupe(u8, input.overlay_note),
        .backend = try allocator.dupe(u8, input.backend),
        .backend_rule = try allocator.dupe(u8, input.backend_rule),
        .chain_rule = sel.rule,
        .chain = try chain_steps.toOwnedSlice(allocator),
        .available_variants = try other_variants.toOwnedSlice(allocator),
        .root_mismatches = try root_mismatches.toOwnedSlice(allocator),
        .skipped = try skipped_copies.toOwnedSlice(allocator),
        .traces = try traces.toOwnedSlice(allocator),
        .values_set = values_set,
        .context = ctx_val,
        .max_concurrent = mc_val,
        .memory_budget_mb = mb_val,
        .memory_budget_source = try allocator.dupe(u8, mb_src),
        .memory_budget_clamped_from_mb = mb_clamped_from,
        .weight = weight_val,
        .weight_candidates = weight_candidates,
        .tokenizer = tokenizer_val,
        .options_json = opt_json,
        .sampling_defaults = sd,
    };
}

pub const VocabBoundError = struct {
    field: []const u8,
    source: []const u8,
    value: u32,
    vocab_size: u32,
};

/// Validate resolved `sampling_defaults` against the opened engine's `vocab_size`.
/// Returns `null` when `vocab_size == 0` (unknown) or all defaults are within range;
/// otherwise returns the offending field, its provenance source, value, and `vocab_size`.
pub fn validateResolvedAgainstVocab(
    resolved: *const ResolvedServe,
    vocab_size: u32,
) ?VocabBoundError {
    if (vocab_size == 0) return null;
    if (resolved.sampling_defaults.top_k > vocab_size) {
        var src: []const u8 = "default";
        for (resolved.traces) |t| {
            if (std.mem.eql(u8, t.key, "defaults.top_k")) {
                src = t.source;
                break;
            }
        }
        return .{
            .field = "defaults.top_k",
            .source = src,
            .value = resolved.sampling_defaults.top_k,
            .vocab_size = vocab_size,
        };
    }
    return null;
}

/// Format the one-line startup summary via `quickterm.formatStatusLine`.
/// When no recipe matched (`chain.len == 0`), also prints the first mismatch of each root recipe (R6).
pub fn formatStartupLine(
    allocator: Allocator,
    writer: *std.Io.Writer,
    resolved: *const ResolvedServe,
) !void {
    const chain_names = try allocator.alloc([]const u8, resolved.chain.len);
    defer allocator.free(chain_names);
    var from_project = false;
    for (resolved.chain, 0..) |c, i| {
        chain_names[i] = c.name;
        if (c.source == .project) from_project = true;
    }

    const var_names = try allocator.alloc([]const u8, resolved.available_variants.len);
    defer allocator.free(var_names);
    for (resolved.available_variants, 0..) |v, i| var_names[i] = v;

    const detail_str: []const u8 = if (resolved.chain.len == 0)
        "chain=none"
    else if (from_project)
        "source=project; change with --recipe <name> (see `qsrv recipe show`)"
    else
        "source=package; change with --recipe <name> (see `qsrv recipe show`)";

    try qterm.formatStatusLine(writer, .{
        .tool = "qsrv",
        .device = resolved.device_name,
        .gpu_family = resolved.gpu_family,
        .chip = if (!std.mem.eql(u8, resolved.device_name, "unknown")) resolved.device_name else "",
        .origin = resolved.origin,
        .backend = resolved.backend,
        .overlay_note = resolved.overlay_note,
        .detail = detail_str,
        .chain = chain_names,
        .values_set = resolved.values_set,
        .available_variants = var_names,
    });

    if (resolved.memory_budget_mb > 0) {
        if (resolved.memory_budget_clamped_from_mb) |req_mb| {
            try writer.print(
                "qsrv: memory_budget={d} MiB (source={s}, clamped from {d} MiB to device alloc_ceiling)\n",
                .{ resolved.memory_budget_mb, resolved.memory_budget_source, req_mb },
            );
        } else {
            try writer.print(
                "qsrv: memory_budget={d} MiB (source={s})\n",
                .{ resolved.memory_budget_mb, resolved.memory_budget_source },
            );
        }
    }

    try writeSettingsInForce(writer, resolved);

    if (resolved.chain.len == 0 and resolved.root_mismatches.len > 0) {
        for (resolved.root_mismatches) |mm| {
            try writer.print("qsrv: root recipe '{s}' did not match: {s}\n", .{ mm.recipe_name, mm.reason });
        }
    }
}

fn isDefaultSource(source: []const u8) bool {
    return std.mem.eql(u8, source, "default") or std.mem.eql(u8, source, "device-alloc-ceiling");
}

/// Where the value that `t` traces was set, as a user can change it: the flag, or the name of the recipe.
fn settingSource(t: *const ValueTrace) []const u8 {
    if (!std.mem.eql(u8, t.source, "flag")) return t.source;
    if (optionTraceName(t) != null) return optionSourceLabel(t.source);
    if (std.mem.eql(u8, t.key, "context")) return "--context";
    if (std.mem.eql(u8, t.key, "max_concurrent")) return "--max-concurrent";
    return "the command line";
}

/// One line with each engine option, the context and the number of requests that do not have their default,
/// and where each one comes from. The engine says itself when a variable of the environment changes one.
fn writeSettingsInForce(writer: *std.Io.Writer, resolved: *const ResolvedServe) std.Io.Writer.Error!void {
    var n: usize = 0;
    for (resolved.traces) |*t| {
        if (isDefaultSource(t.source)) continue;
        if (optionTraceName(t) == null and !std.mem.eql(u8, t.key, "context") and !std.mem.eql(u8, t.key, "max_concurrent")) continue;
        try writer.writeAll(if (n == 0) "qsrv: settings: " else ", ");
        n += 1;
        if (qe.isOneLineText(t.key) and qe.isOneLineText(t.effective_value)) {
            try writer.print("{s}={s} ({s})", .{ t.key, t.effective_value, settingSource(t) });
        } else {
            try writer.print("one that cannot be shown in a line ({s})", .{settingSource(t)});
        }
    }
    if (n > 0) try writer.writeAll("; `qsrv recipe help` shows all options\n");
}

fn isNameByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Whether `text` holds `name` as a whole word.
fn namesSetting(text: []const u8, name: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, name)) |at| : (from = at + 1) {
        const end = at + name.len;
        if ((at == 0 or !isNameByte(text[at - 1])) and (end == text.len or !isNameByte(text[end]))) return true;
    }
    return false;
}

/// Writes the reason of an engine that refused to open. For each setting that the reason names as
/// `engine_options.<option>` or `serve.<setting>`, it adds where the value was set. Another reason stays as it is.
pub fn writeOpenRefusal(writer: *std.Io.Writer, resolved: *const ResolvedServe, why: []const u8) std.Io.Writer.Error!void {
    try writer.writeAll(why);
    var n: usize = 0;
    for (resolved.traces) |*t| {
        if (isDefaultSource(t.source)) continue;
        const named = if (optionTraceName(t) != null) namesSetting(why, t.key) else blk: {
            const serve = "serve.";
            var from: usize = 0;
            break :blk while (std.mem.indexOfPos(u8, why, from, serve)) |at| : (from = at + 1) {
                const rest = why[at + serve.len ..];
                if (std.mem.startsWith(u8, rest, t.key) and (rest.len == t.key.len or !isNameByte(rest[t.key.len]))) break true;
            } else false;
        };
        if (!named) continue;
        try writer.writeAll(if (n == 0) " (" else "; ");
        n += 1;
        try writer.print("{s} is set in {s}", .{ t.key, settingSource(t) });
        for (resolved.chain) |c| {
            if (std.mem.eql(u8, c.name, t.source)) try writer.print(", {s}", .{c.path});
        }
    }
    if (n > 0) try writer.writeByte(')');
}

/// Format `qsrv recipe show` (human text or `--json`).
pub fn formatRecipeShow(
    allocator: Allocator,
    writer: *std.Io.Writer,
    device: *const qd.DeviceProfile,
    resolved: *const ResolvedServe,
    json_mode: bool,
) !void {
    if (!json_mode) {
        try writer.print("device: {s} (vendor={s} [{s}], arch={s} [{s}], os={s} [{s}], gpu_family={s} [{s}], vram_gb={d} [{s}])\n", .{
            resolved.device_name,
            @tagName(device.vendor),
            @tagName(device.provenance.vendor),
            @tagName(device.arch),
            @tagName(device.provenance.arch),
            @tagName(device.os),
            @tagName(device.provenance.os),
            if (device.gpu_family.len > 0) device.gpu_family else "unknown",
            @tagName(device.provenance.gpu_family),
            device.vram_gb,
            @tagName(device.provenance.vram_gb),
        });
        try writer.print("backend: {s} (rule={s})\n", .{ resolved.backend, resolved.backend_rule });
        try writer.writeAll("chain:\n");
        if (resolved.chain.len == 0) {
            try writer.writeAll("  (none)\n");
            for (resolved.root_mismatches) |mm| {
                try writer.print("  mismatch {s}: {s}\n", .{ mm.recipe_name, mm.reason });
            }
        } else {
            for (resolved.chain) |c| {
                try writer.print("  - {s} [{s}] ({s}): {s}\n", .{ c.name, @tagName(c.source), c.path, c.reason });
            }
        }
        if (resolved.skipped.len > 0) {
            try writer.writeAll("skipped:\n");
            for (resolved.skipped) |sk| {
                try writer.print("  skipped {s} ({s})\n", .{ sk.path, sk.reason });
            }
        }
        try writer.writeAll("values:\n");
        for (resolved.traces) |t| {
            if (std.mem.eql(u8, t.key, "max_concurrent")) {
                try writer.print("  {s}: {s} -> {s} from {s} (0 = auto)\n", .{
                    t.key,
                    t.default_value,
                    t.effective_value,
                    t.source,
                });
            } else {
                try writer.print("  {s}: {s} -> {s} from {s}\n", .{
                    t.key,
                    t.default_value,
                    t.effective_value,
                    t.source,
                });
            }
        }
        return;
    }

    // JSON output
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\"device\":{\"name\":");
    try std.json.Stringify.encodeJsonString(resolved.device_name, .{}, w);
    try w.print(",\"vendor\":{{\"value\":\"{s}\",\"origin\":\"{s}\"}}", .{ @tagName(device.vendor), @tagName(device.provenance.vendor) });
    try w.print(",\"arch\":{{\"value\":\"{s}\",\"origin\":\"{s}\"}}", .{ @tagName(device.arch), @tagName(device.provenance.arch) });
    try w.print(",\"os\":{{\"value\":\"{s}\",\"origin\":\"{s}\"}}", .{ @tagName(device.os), @tagName(device.provenance.os) });
    try w.writeAll(",\"gpu_family\":{\"value\":");
    try std.json.Stringify.encodeJsonString(device.gpu_family, .{}, w);
    try w.print(",\"origin\":\"{s}\"}}", .{@tagName(device.provenance.gpu_family)});
    try w.print(",\"vram_gb\":{{\"value\":{d},\"origin\":\"{s}\"}}", .{ device.vram_gb, @tagName(device.provenance.vram_gb) });
    try w.writeAll("},\"backend\":{\"name\":");
    try std.json.Stringify.encodeJsonString(resolved.backend, .{}, w);
    try w.writeAll(",\"rule\":");
    try std.json.Stringify.encodeJsonString(resolved.backend_rule, .{}, w);
    try w.writeAll("},\"chain\":[");
    for (resolved.chain, 0..) |c, i| {
        if (i > 0) try w.writeAll(",");
        try w.writeAll("{\"name\":");
        try std.json.Stringify.encodeJsonString(c.name, .{}, w);
        try w.writeAll(",\"source\":");
        try std.json.Stringify.encodeJsonString(@tagName(c.source), .{}, w);
        try w.writeAll(",\"path\":");
        try std.json.Stringify.encodeJsonString(c.path, .{}, w);
        try w.writeAll(",\"reason\":");
        try std.json.Stringify.encodeJsonString(c.reason, .{}, w);
        try w.writeAll("}");
    }
    try w.writeAll("],\"available_variants\":[");
    for (resolved.available_variants, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        try std.json.Stringify.encodeJsonString(v, .{}, w);
    }
    try w.writeAll("],\"root_mismatches\":[");
    for (resolved.root_mismatches, 0..) |mm, i| {
        if (i > 0) try w.writeAll(",");
        try w.writeAll("{\"name\":");
        try std.json.Stringify.encodeJsonString(mm.recipe_name, .{}, w);
        try w.writeAll(",\"path\":");
        try std.json.Stringify.encodeJsonString(mm.path, .{}, w);
        try w.writeAll(",\"reason\":");
        try std.json.Stringify.encodeJsonString(mm.reason, .{}, w);
        try w.writeAll("}");
    }
    try w.writeAll("],\"skipped\":[");
    for (resolved.skipped, 0..) |sk, i| {
        if (i > 0) try w.writeAll(",");
        try w.writeAll("{\"path\":");
        try std.json.Stringify.encodeJsonString(sk.path, .{}, w);
        try w.writeAll(",\"reason\":");
        try std.json.Stringify.encodeJsonString(sk.reason, .{}, w);
        try w.writeAll("}");
    }
    try w.writeAll("],\"values\":[");
    for (resolved.traces, 0..) |t, i| {
        if (i > 0) try w.writeAll(",");
        try w.writeAll("{\"key\":");
        try std.json.Stringify.encodeJsonString(t.key, .{}, w);
        try w.writeAll(",\"default\":");
        try std.json.Stringify.encodeJsonString(t.default_value, .{}, w);
        try w.writeAll(",\"value\":");
        try std.json.Stringify.encodeJsonString(t.effective_value, .{}, w);
        try w.writeAll(",\"source\":");
        try std.json.Stringify.encodeJsonString(t.source, .{}, w);
        try w.writeAll("}");
    }
    try w.writeAll("]}\n");

    try writer.writeAll(aw.written());
}

/// What `qsrv` knows about the option list of the selected engine (#1656).
pub const EngineOptionList = union(enum) {
    listed: *const qe.OptionsSchema,
    /// The engine declares no list.
    none,
    /// For the packages of the project, or for the user's own.
    not_built: qpl.Scope,
    load_failed,

    /// The options that can be shown, or null.
    fn specs(self: EngineOptionList) ?[]const qe.OptionSpec {
        return switch (self) {
            .listed => |schema| if (schema.newer_format) null else schema.options,
            .none, .not_built, .load_failed => null,
        };
    }

    fn state(self: EngineOptionList) []const u8 {
        return switch (self) {
            .listed => |schema| if (schema.newer_format) "newer_format" else "listed",
            .none, .not_built, .load_failed => @tagName(self),
        };
    }

    fn writeNotice(self: EngineOptionList, w: *std.Io.Writer) std.Io.Writer.Error!void {
        return w.writeAll(switch (self) {
            .listed => "The engine's option list has a newer format than this qsrv can read. Update qsrv to see the descriptions.",
            .none => "The engine does not declare its options.",
            .not_built => |scope| return w.print("The engine is not built, so its options cannot be described. Build or install it first ({f}).", .{builtText(scope)}),
            .load_failed => "The engine library is missing or cannot be loaded, so its options cannot be described. Check the path, or build or install the engine.",
        });
    }
};

/// The command that builds an engine that is there but not built. A project builds its own engine; one
/// of the user's own packages is built by its install.
fn builtText(scope: qpl.Scope) @TypeOf(qpl.commandText(scope, &.{})) {
    return switch (scope) {
        .project => qpl.commandText(scope, &.{.{ .id = .build }}),
        .user => qpl.commandText(scope, &.{.{ .id = .install }}),
    };
}

const OPTION_TRACE_PREFIX = "engine_options.";

/// Name of the engine option that `t` traces, or null if it traces another setting.
fn optionTraceName(t: *const ValueTrace) ?[]const u8 {
    if (!std.mem.startsWith(u8, t.key, OPTION_TRACE_PREFIX)) return null;
    return t.key[OPTION_TRACE_PREFIX.len..];
}

/// The refusal in `odiag` and where the refused option was set. A long refusal is cut to make room.
fn setRefusalWithSource(diag: *Diagnostic, resolved: *const ResolvedServe, odiag: *const qe.OptionsDiagnostic) void {
    const message = odiag.message();
    const source = for (resolved.traces) |*t| {
        const name = optionTraceName(t) orelse continue;
        if (odiag.isAbout(name)) break optionSourceLabel(t.source);
    } else return diag.set("{s}", .{message});

    const room = diag.buf.len -| (" (set in )".len + source.len);
    if (message.len <= room) return diag.set("{s} (set in {s})", .{ message, source });
    const ellipsis = "...";
    const body = std.mem.cutSuffix(u8, message, ellipsis) orelse message;
    diag.set("{s}{s} (set in {s})", .{ body[0..@min(body.len, room -| ellipsis.len)], ellipsis, source });
}

fn findOptionTrace(resolved: *const ResolvedServe, name: []const u8) ?*const ValueTrace {
    for (resolved.traces) |*t| {
        const traced = optionTraceName(t) orelse continue;
        if (std.mem.eql(u8, traced, name)) return t;
    }
    return null;
}

fn findOptionSpec(specs: []const qe.OptionSpec, name: []const u8) ?*const qe.OptionSpec {
    for (specs) |*spec| {
        if (std.mem.eql(u8, spec.name, name)) return spec;
    }
    return null;
}

fn optionSourceLabel(source: []const u8) []const u8 {
    return if (std.mem.eql(u8, source, "flag")) "--engine-options" else source;
}

/// Checks the resolved engine options against the engine's own list, before anything is loaded (#1656).
/// Options that this qsrv does not understand are left to the engine, with a note on `notes`.
pub fn checkEngineOptions(
    allocator: Allocator,
    schema: *const qe.OptionsSchema,
    resolved: *const ResolvedServe,
    notes: *std.Io.Writer,
    diag: *Diagnostic,
) (std.Io.Writer.Error || error{ InvalidEngineOptions, OutOfMemory })!void {
    var noted_newer_format = false;
    var noted_unknown_tokenizer_dir = false;
    for (resolved.traces) |*t| {
        const name = optionTraceName(t) orelse continue;
        if (schema.newer_format) {
            try notes.writeAll("qsrv: note: the engine's option list has a newer format; the engine checks its options itself\n");
            noted_newer_format = true;
            break;
        }
        const spec = schema.find(name) orelse continue;
        if (spec.kind != .unknown) continue;
        if (std.mem.eql(u8, name, "tokenizer_dir")) noted_unknown_tokenizer_dir = true;
        try notes.print("qsrv: note: this qsrv does not know how to check engine option '{s}'; the engine checks it\n", .{name});
    }

    if (resolved.tokenizer) |tok_name| {
        if (schema.newer_format) {
            if (!noted_newer_format) {
                try notes.writeAll("qsrv: note: the engine's option list has a newer format; the engine checks its options itself\n");
            }
        } else {
            const spec = schema.find("tokenizer_dir") orelse {
                diag.set(
                    "recipe sets serve.tokenizer ('{s}'), but this engine does not declare option 'tokenizer_dir' (update the engine or omit serve.tokenizer)",
                    .{tok_name},
                );
                return error.InvalidEngineOptions;
            };
            switch (spec.kind) {
                .path, .string => {},
                .unknown => {
                    if (!noted_unknown_tokenizer_dir) {
                        try notes.writeAll("qsrv: note: this qsrv does not know how to check engine option 'tokenizer_dir'; the engine checks it\n");
                    }
                },
                else => {
                    diag.set(
                        "recipe sets serve.tokenizer ('{s}'), but engine option 'tokenizer_dir' has type '{s}' instead of path/string",
                        .{ tok_name, spec.typeName() },
                    );
                    return error.InvalidEngineOptions;
                },
            }
        }
    }

    var odiag: qe.OptionsDiagnostic = .{};
    qe.validateOptionsJson(allocator, schema, resolved.options_json, &odiag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidOptions => {
            setRefusalWithSource(diag, resolved, &odiag);
            return error.InvalidEngineOptions;
        },
    };
}

/// JSON strings without quotes, unless they are empty or need escapes. Other values as JSON.
fn displayJsonValue(aa: Allocator, json: []const u8) Allocator.Error![]const u8 {
    const value = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return json,
    };
    if (value == .string and qe.isOneLineText(value.string)) return value.string;
    return escapeTerminalControls(aa, json);
}

/// Writes characters that can control a terminal as `\uXXXX`.
pub fn escapeTerminalControls(aa: Allocator, text: []const u8) Allocator.Error![]const u8 {
    if (qe.isOneLineText(text)) return text;
    const view = std.unicode.Utf8View.init(text) catch return "(not valid UTF-8)";
    var out: std.ArrayListUnmanaged(u8) = .empty;
    var it = view.iterator();
    var start: usize = 0;
    while (it.nextCodepoint()) |cp| {
        if (qe.isTerminalControl(cp)) {
            try out.print(aa, "\\u{x:0>4}", .{cp});
        } else {
            try out.appendSlice(aa, text[start..it.i]);
        }
        start = it.i;
    }
    return out.items;
}

/// A longer cell moves the rest of its own row. It does not widen the column.
const MAX_HELP_COLUMN: usize = 40;

fn writePadded(w: *std.Io.Writer, text: []const u8, width: usize) std.Io.Writer.Error!void {
    try w.writeAll(text);
    try w.splatByteAll(' ', (width -| text.len) + 2);
}

fn writeJoined(w: *std.Io.Writer, list: []const []const u8) std.Io.Writer.Error!void {
    for (list, 0..) |s, i| {
        if (i > 0) try w.writeAll(", ");
        try w.writeAll(s);
    }
}

fn writeOptionBounds(w: *std.Io.Writer, min: anytype, max: anytype) std.Io.Writer.Error!void {
    if (min) |m| try w.print(" (min: {d})", .{m});
    if (max) |m| try w.print(" (max: {d})", .{m});
}

/// Format `qsrv recipe help` (text or `--json`, #1648): the options that the engine declares, with the
/// value each one has now and where it comes from. Without a list, the values set by the recipe.
pub fn formatRecipeHelp(
    allocator: Allocator,
    writer: *std.Io.Writer,
    resolved: *const ResolvedServe,
    list: EngineOptionList,
    json_mode: bool,
) !void {
    const recipe_name: []const u8 = if (resolved.chain.len > 0) resolved.chain[resolved.chain.len - 1].name else "(none)";
    const specs = list.specs() orelse &.{};
    if (json_mode) return writeRecipeHelpJson(writer, resolved, recipe_name, list.state(), specs);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    try writer.print("Recipe: {s}\n", .{recipe_name});
    for (resolved.root_mismatches) |mm| {
        if (resolved.chain.len == 0) try writer.print("  mismatch {s}: {s}\n", .{ mm.recipe_name, mm.reason });
    }
    try writer.writeByte('\n');
    const listed = list.specs() != null;
    if (!listed) {
        try list.writeNotice(writer);
        try writer.writeAll("\n\n");
    }
    try writer.writeAll("Engine options (set in a recipe's serve.engine_options, or with --engine-options '{\"name\":value}')\n");

    const Row = struct { name: []const u8, type: []const u8, value: []const u8, source: []const u8, spec: ?*const qe.OptionSpec };
    var rows: std.ArrayListUnmanaged(Row) = .empty;
    for (specs) |*spec| {
        const trace = findOptionTrace(resolved, spec.name);
        try rows.append(aa, .{
            .name = spec.name,
            .type = spec.typeName(),
            .value = try displayJsonValue(aa, if (trace) |t| t.effective_value else spec.default_json),
            .source = if (trace) |t| try std.fmt.allocPrint(aa, "from {s}", .{optionSourceLabel(t.source)}) else "default",
            .spec = spec,
        });
    }
    for (resolved.traces) |*t| {
        const name = optionTraceName(t) orelse continue;
        if (findOptionSpec(specs, name) != null) continue;
        try rows.append(aa, .{
            .name = try escapeTerminalControls(aa, name),
            .type = if (listed) "?" else "",
            .value = try displayJsonValue(aa, t.effective_value),
            .source = try std.fmt.allocPrint(aa, "from {s}{s}", .{
                optionSourceLabel(t.source),
                if (listed) " (not in the option list)" else "",
            }),
            .spec = null,
        });
    }
    if (rows.items.len == 0) return writer.writeAll("  (none)\n");

    var name_w: usize = 0;
    var type_w: usize = 0;
    var value_w: usize = 0;
    for (rows.items) |r| {
        name_w = @min(@max(name_w, r.name.len), MAX_HELP_COLUMN);
        type_w = @min(@max(type_w, r.type.len), MAX_HELP_COLUMN);
        value_w = @min(@max(value_w, r.value.len), MAX_HELP_COLUMN);
    }
    for (rows.items) |r| {
        try writer.writeAll("  ");
        try writePadded(writer, r.name, name_w);
        if (listed) try writePadded(writer, r.type, type_w);
        try writePadded(writer, r.value, value_w);
        try writer.print("{s}\n", .{r.source});

        const spec = r.spec orelse continue;
        try writer.splatByteAll(' ', name_w + 4);
        try writer.print("{s}\n", .{spec.help});
        try writer.splatByteAll(' ', name_w + 4);
        if (spec.choices.len > 0) {
            try writer.writeAll("Choices: ");
            try writeJoined(writer, spec.choices);
            try writer.writeAll(" | ");
        }
        if (spec.applies_to.len > 0) {
            try writer.writeAll("Applies to: ");
            try writeJoined(writer, spec.applies_to);
            try writer.writeAll(" | ");
        }
        try writer.print("Default: {s}", .{try displayJsonValue(aa, spec.default_json)});
        try writeOptionBounds(writer, spec.min_int, spec.max_int);
        try writeOptionBounds(writer, spec.min_num, spec.max_num);
        if (spec.kind == .unknown) try writer.writeAll(" | This qsrv does not know this kind of option. The engine checks it.");
        try writer.writeByte('\n');
    }
}

fn writeJsonBound(js: *std.json.Stringify, name: []const u8, bound: anytype) std.Io.Writer.Error!void {
    const value = bound orelse return;
    try js.objectField(name);
    try js.write(value);
}

fn writeRecipeHelpJson(
    w: *std.Io.Writer,
    resolved: *const ResolvedServe,
    recipe_name: []const u8,
    list_state: []const u8,
    specs: []const qe.OptionSpec,
) std.Io.Writer.Error!void {
    var js: std.json.Stringify = .{ .writer = w };
    try js.beginObject();
    try js.objectField("recipe_name");
    try js.write(recipe_name);
    try js.objectField("option_list");
    try js.write(list_state);
    try js.objectField("options");
    try js.beginArray();
    for (specs) |*spec| {
        const trace = findOptionTrace(resolved, spec.name);
        try js.beginObject();
        try js.objectField("name");
        try js.write(spec.name);
        try js.objectField("type");
        try js.write(spec.typeName());
        try js.objectField("value");
        try js.print("{s}", .{if (trace) |t| t.effective_value else spec.default_json});
        try js.objectField("source");
        try js.write(if (trace) |t| t.source else "default");
        try js.objectField("default");
        try js.print("{s}", .{spec.default_json});
        try writeJsonBound(&js, "min", spec.min_int);
        try writeJsonBound(&js, "max", spec.max_int);
        try writeJsonBound(&js, "min", spec.min_num);
        try writeJsonBound(&js, "max", spec.max_num);
        if (spec.choices.len > 0) {
            try js.objectField("choices");
            try js.write(spec.choices);
        }
        if (spec.applies_to.len > 0) {
            try js.objectField("applies_to");
            try js.write(spec.applies_to);
        }
        try js.objectField("help");
        try js.write(spec.help);
        try js.endObject();
    }
    try js.endArray();
    try js.objectField("unlisted");
    try js.beginArray();
    for (resolved.traces) |*t| {
        const name = optionTraceName(t) orelse continue;
        if (findOptionSpec(specs, name) != null) continue;
        try js.beginObject();
        try js.objectField("name");
        try js.write(name);
        try js.objectField("value");
        try js.print("{s}", .{t.effective_value});
        try js.objectField("source");
        try js.write(t.source);
        try js.endObject();
    }
    try js.endArray();
    try js.endObject();
    try w.writeByte('\n');
}

pub const EffectiveProjectDir = struct {
    path: []u8,
    /// Whose packages these are.
    scope: qpl.Scope,

    pub fn deinit(self: *EffectiveProjectDir, allocator: Allocator) void {
        allocator.free(self.path);
        self.* = undefined;
    }
};

/// The folder whose packages `qsrv` uses in `project_dir` (#2168). `qpl.projectFolder` decides, as for
/// `qpk`. If the user has no packages of their own either, it is `project_dir`.
pub fn resolveEffectiveProjectDir(
    allocator: Allocator,
    project_dir: []const u8,
    quickpack_home: ?[]const u8,
    home_dir: ?[]const u8,
) !EffectiveProjectDir {
    var applies = try qpl.projectFolder(allocator, .{ .quickpack_home = quickpack_home, .home = home_dir }, project_dir);
    defer applies.deinit(allocator);
    const user: ?[]const u8 = switch (applies) {
        .here => null,
        .user => |path| path,
    };
    if (user) |dir| {
        // A link in place of the folder is refused, as `qpk` does.
        if (try fsopen.statOptional(allocator, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 }, .directory) != null and
            try qpl.hasManifest(allocator, dir))
            return .{ .path = try allocator.dupe(u8, dir), .scope = .of(false, applies) };
    }
    return .{ .path = try allocator.dupe(u8, project_dir), .scope = .project };
}

test "error-path: resolveEffectiveProjectDir" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".quickpack/global");
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/global/quickpack.yaml", .data = "package:\n  name: global\n" });
    const home = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(home);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8) !void {
            var found = try resolveEffectiveProjectDir(a, dir, null, dir);
            defer found.deinit(a);
            try std.testing.expectEqual(qpl.Scope.user, found.scope);
            var own = try resolveEffectiveProjectDir(a, found.path, null, dir);
            defer own.deinit(a);
            try std.testing.expectEqual(qpl.Scope.project, own.scope);
        }
    }.body, .{home});
    try std.testing.expect(runs >= 2);
}

test "error-path: enforceSingleGpuForVendor, checkPromptOnlyAmbiguousVendor" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;

    var nv0 = try qd.testProfile(gpa, .{
        .name = "nv0",
        .vendor = qd.Vendor.nvidia,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .chip = "NVIDIA RTX 5090 A",
        .gpu_family = "sm120",
        .vram_gb = @as(u32, 32),
        .endpoints = @as([]const []const u8, &.{"cuda"}),
    }, .host);
    defer nv0.deinit(gpa);

    var nv1 = try qd.testProfile(gpa, .{
        .name = "nv1",
        .vendor = qd.Vendor.nvidia,
        .arch = qd.Arch.x86_64,
        .os = qd.Os.linux,
        .chip = "NVIDIA RTX 5090 B",
        .gpu_family = "sm120",
        .vram_gb = @as(u32, 32),
        .endpoints = @as([]const []const u8, &.{"cuda"}),
    }, .host);
    defer nv1.deinit(gpa);

    var gpus = [_]qd.ProbedGpu{
        .{ .id = "0000:01:00.0", .profile = nv0, .endpoints = &.{"cuda"} },
        .{ .id = "0000:02:00.0", .profile = nv1, .endpoints = &.{"cuda"} },
    };
    const res: qd.DeviceResolution = .{
        .profile = nv0,
        .devices = &gpus,
        .device_id = "0000:01:00.0",
        .backend = "cuda",
    };
    const cuda_only = [_][]const u8{"cuda"};
    const choices = [_]qd.devmatch.DeviceChoice{
        .{ .device_id = "0000:01:00.0", .chip = "NVIDIA RTX 5090 A", .backends = &cuda_only },
        .{ .device_id = "0000:02:00.0", .chip = "NVIDIA RTX 5090 B", .backends = &cuda_only },
    };

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, r: *const qd.DeviceResolution, ch: []const qd.devmatch.DeviceChoice) !void {
            var d1: Diagnostic = .{};
            if (enforceSingleGpuForVendor(a, r, &d1)) |_| {
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.MultipleGpusOfSameVendor => {},
            }
            var d2: Diagnostic = .{};
            if (checkPromptOnlyAmbiguousVendor(a, ch, &d2)) |_| {
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.MultipleGpusOfSameVendor => {},
            }
        }
    }.body, .{ &res, &choices });
    try std.testing.expect(runs >= 2);
}

/// Says that the user's own packages are used, and where they are. `qsrv` prints it before anything
/// that depends on them.
pub fn writeUserPackagesLine(w: *std.Io.Writer, res: *const ProjectBackendResolution) std.Io.Writer.Error!void {
    if (res.scope != .user) return;
    try w.print("qsrv: no quickpack.yaml in this folder; using your packages in {s}\n", .{res.effective_project_dir});
    try w.flush();
}

pub const ProjectBackendResolution = struct {
    resolution: qd.DeviceResolution,
    effective_project_dir: []u8,
    scope: qpl.Scope,
    in_qpk_project: bool = false,
    is_builtin_engine: bool = true,
    selected_engine_name: ?[]u8 = null,
    engine_package_dir: ?[]u8 = null,
    engine_library_path: ?[]u8 = null,

    pub fn deinit(self: *ProjectBackendResolution, allocator: Allocator) void {
        self.resolution.deinit(allocator);
        allocator.free(self.effective_project_dir);
        if (self.selected_engine_name) |n| allocator.free(n);
        if (self.engine_package_dir) |p| allocator.free(p);
        if (self.engine_library_path) |p| allocator.free(p);
        self.* = undefined;
    }
};

pub const ResolveProjectBackendOptions = struct {
    project_dir: []const u8 = ".",
    home_dir: ?[]const u8 = null,
    quickpack_home: ?[]const u8 = null,
    engine_arg: []const u8 = "builtin",
    engine_explicit: bool = false,
    builtin_backends: []const []const u8 = &qd.backend_catalog.ALL_BACKEND_SHORTHANDS,
    explicit_endpoint: ?[]const u8 = null,
    env_endpoint: ?[]const u8 = null,
    probe_options: qd.ProbeOptions = .{ .overlays = null },
    synthetic_host: ?*const qd.HostProbe = null,
    picker: ?PickerIo = null,
    diag: ?*Diagnostic = null,
    /// When false (used by `qsrv recipe show`), allow resolving a declared model package directory
    /// even before its shared library has been built so recipe inspection works prior to `qpk build`.
    require_built_engine: bool = true,
    /// Injectable resolver for unit tests driving `BackendChoiceNeeded` -> picker -> retry.
    resolve_device_fn: *const @TypeOf(qd.resolveDevice) = qd.resolveDevice,
};

pub const ProjectModelResolution = struct {
    model_dir: []u8,
    package_name: ?[]u8 = null,
    from_qpk: bool = false,
    /// Companion tokenizer pack folder resolved from `serve.tokenizer` (null = use `model_dir`).
    tokenizer_dir: ?[]u8 = null,
    tokenizer_package_name: ?[]u8 = null,

    /// The single folder for both tokenizer and chat template (`tokenizer_dir` when `serve.tokenizer`
    /// resolved a companion pack, otherwise `model_dir`).
    pub fn effectiveTokenizerDir(self: *const ProjectModelResolution) []const u8 {
        return self.tokenizer_dir orelse self.model_dir;
    }

    pub fn deinit(self: *ProjectModelResolution, allocator: Allocator) void {
        allocator.free(self.model_dir);
        if (self.package_name) |n| allocator.free(n);
        if (self.tokenizer_dir) |d| allocator.free(d);
        if (self.tokenizer_package_name) |n| allocator.free(n);
        self.* = undefined;
    }
};

pub const WeightInstallFn = *const fn (
    allocator: Allocator,
    io: std.Io,
    scope: qpl.Scope,
    project_dir: []const u8,
    weight_name: []const u8,
    endpoint: ?[]const u8,
) anyerror!void;

/// Builds the `qpk install` argument vector for installing an optional weight pack.
/// Passes `-g` for user-scoped installs so the invoked command matches the printed hint.
pub fn buildQpkInstallWeightArgv(
    buf: *[7][]const u8,
    qpk_exe: []const u8,
    scope: qpl.Scope,
    weight_name: []const u8,
    endpoint: ?[]const u8,
) []const []const u8 {
    var argc: usize = 0;
    buf[argc] = qpk_exe;
    argc += 1;
    buf[argc] = "install";
    argc += 1;
    if (scope == .user) {
        buf[argc] = "-g";
        argc += 1;
    }
    buf[argc] = "--weight";
    argc += 1;
    buf[argc] = weight_name;
    argc += 1;
    if (endpoint) |ep| {
        if (ep.len > 0) {
            buf[argc] = "--endpoint";
            argc += 1;
            buf[argc] = ep;
            argc += 1;
        }
    }
    return buf[0..argc];
}

/// The oldest qpk that installs a model pack for this qsrv: qpk 0.7.2 refuses every model pack.
pub const QPK_MIN_VERSION = "0.7.3";

/// The answer of `qpk --version`, from the qpk that `WeightInstallFn` runs. Both slices belong to the caller.
pub const QpkVersionOutput = struct {
    exe: []u8,
    answer: []u8,

    pub fn deinit(self: *QpkVersionOutput, allocator: Allocator) void {
        allocator.free(self.exe);
        allocator.free(self.answer);
        self.* = undefined;
    }
};

pub const QpkVersionFn = *const fn (allocator: Allocator, io: std.Io) anyerror!QpkVersionOutput;

const QPK_INSTALL_SCRIPT = "`curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh`";
const QPK_NEEDED = "qsrv needs qpk " ++ QPK_MIN_VERSION ++ " or newer to install a model pack, so it did not start the install. ";
const QPK_UPDATE_HINT = QPK_NEEDED ++ "Update qpk with `brew upgrade qpk`, or run the install script again: " ++ QPK_INSTALL_SCRIPT;
const QPK_INSTALL_HINT = QPK_NEEDED ++ "Install qpk with `brew install quicksilver-ai/tap/qpk`, or with the install script: " ++ QPK_INSTALL_SCRIPT;

/// Reads `X.Y.Z` as three numbers.
fn parseVersionNumbers(text: []const u8) ?[3]u32 {
    var numbers: [3]u32 = undefined;
    var parts = std.mem.splitScalar(u8, text, '.');
    for (&numbers) |*n| n.* = std.fmt.parseInt(u32, parts.next() orelse return null, 10) catch return null;
    return if (parts.next() == null) numbers else null;
}

/// Refuses an install when the qpk that would run it is older than `QPK_MIN_VERSION`, or when its
/// version cannot be read. Reads `qpk X.Y.Z` as the install script does: the first two words.
fn requireQpkVersion(allocator: Allocator, io: std.Io, version_fn: QpkVersionFn, diag: ?*Diagnostic) !void {
    var out = version_fn(allocator, io) catch |err| {
        if (err == error.FileNotFound) {
            setDiag(diag, "qsrv found no qpk beside it or on PATH. " ++ QPK_INSTALL_HINT, .{});
        } else {
            setDiag(diag, "qsrv cannot read the version of qpk ({s}). " ++ QPK_UPDATE_HINT, .{@errorName(err)});
        }
        return err;
    };
    defer out.deinit(allocator);
    var words = std.mem.tokenizeAny(u8, out.answer, " \t\r\n");
    const name = words.next() orelse "";
    const version = words.next() orelse "";
    const have = (if (std.mem.eql(u8, name, "qpk")) parseVersionNumbers(version) else null) orelse {
        setDiag(diag, "qsrv cannot read the version of {s}: its answer to --version is not qpk X.Y.Z. " ++ QPK_UPDATE_HINT, .{out.exe});
        return error.QpkVersionUnreadable;
    };
    const need = comptime parseVersionNumbers(QPK_MIN_VERSION).?;
    if (std.mem.order(u32, &have, &need) == .lt) {
        setDiag(diag, "{s} is qpk {s}. " ++ QPK_UPDATE_HINT, .{ out.exe, version });
        return error.QpkTooOld;
    }
}

pub const ResolveProjectModelOptions = struct {
    project_dir: []const u8 = ".",
    model_arg: ?[]const u8 = null,
    /// Optional single required weight package name bound by the matched serving recipe (`serve.weight`, #1456).
    recipe_weight: ?[]const u8 = null,
    /// Optional ordered list of candidate weight package names (`serve.weight: [...]`), offered by
    /// `quickplan` memory fit when no weight pack is installed yet.
    recipe_weight_candidates: []const []const u8 = &.{},
    /// Optional companion tokenizer weight package name (`serve.tokenizer`), resolved with the
    /// same weight-pack resolver as `serve.weight` (unset = model folder).
    recipe_tokenizer: ?[]const u8 = null,
    /// When false (used by `qsrv recipe show --use-generation-config`), exclude `recipe_tokenizer`
    /// from model-weight auto-discovery without requiring the companion tokenizer pack to be installed.
    require_tokenizer: bool = true,
    /// Active memory budget in bytes (`ResolvedServe.memoryBudgetBytes()`, 0 = unbounded), checked
    /// exclusively via `quickplan` (`MemoryPlan` + `fits` / `overBudget`).
    memory_budget_bytes: u64 = 0,
    /// `ResolvedServe.weightOfferHint()`, appended when no candidate fits.
    weight_offer_hint: []const u8 = "",
    /// Optional matched recipe chain label for prompts/diagnostics (e.g. `"metal/apple10@variant"`).
    recipe_label: ?[]const u8 = null,
    /// Optional owning engine package directory (e.g. `.quickpack/models/<engine>`) for optional-weight lookup.
    engine_package_dir: ?[]const u8 = null,
    /// Active backend endpoint forwarded to `qpk install --weight <name> --endpoint <ep>`.
    endpoint: ?[]const u8 = null,
    picker: ?PickerIo = null,
    /// Callback invoked ONLY after explicit interactive `y`/`yes` confirmation on a TTY (#1456).
    install_weight_fn: ?WeightInstallFn = null,
    /// Reads the version of the qpk that `install_weight_fn` runs, before each install. An install needs
    /// both callbacks: without this one qsrv installs nothing and names the qpk command instead.
    qpk_version_fn: ?QpkVersionFn = null,
    /// Whose packages `project_dir` has. Every `qpk` command in a message depends on it.
    scope: qpl.Scope,
};

fn isSafeWeightName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    if (name[0] == '-') return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    if (std.ascii.eqlIgnoreCase(name, ".git")) return false;
    for (name) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn confirmYesNo(reader: *std.Io.Reader, writer: *std.Io.Writer, prompt: []const u8) !bool {
    try writer.writeAll(prompt);
    try writer.flush();
    const raw = reader.takeDelimiter('\n') catch |err| switch (err) {
        error.StreamTooLong => return false,
        else => return err,
    } orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return std.ascii.eqlIgnoreCase(trimmed, "y") or std.ascii.eqlIgnoreCase(trimmed, "yes");
}

fn formatWeightMeta(buf: []u8, w: *const qpl.OptionalWeight) []const u8 {
    const sz = w.size orelse "size unknown";
    return std.fmt.bufPrint(buf, "{s}, {s}", .{ sz, w.source }) catch sz;
}

/// Plans the GPU memory bytes of a declared weight pack (pack + table + draft model) through
/// `quickplan.MemoryPlan` so weight offers use the single memory planner and rounding rule.
fn weightPlannedBytes(size_bytes: u64) ?u64 {
    const plan_page_bytes: u64 = 16 * 1024;
    var plan = quickplan.MemoryPlan.init(plan_page_bytes, true) catch return null;
    const weights_part = plan.addPart("weights", .gpu) catch return null;
    plan.add(weights_part, size_bytes) catch return null;
    return plan.loadBytes();
}

fn formatOptionalWeightList(buf: []u8, weights: []const qpl.OptionalWeight) []const u8 {
    var pos: usize = 0;
    for (weights, 0..) |w, i| {
        const sep: []const u8 = if (i == 0) "" else ", ";
        var item_buf: [160]u8 = undefined;
        const item = if (w.size) |sz|
            (std.fmt.bufPrint(&item_buf, "{s} ({s})", .{ w.name, sz }) catch w.name)
        else
            w.name;
        if (pos + sep.len + item.len > buf.len) {
            const ell = "...";
            if (pos + ell.len <= buf.len) {
                @memcpy(buf[pos .. pos + ell.len], ell);
                pos += ell.len;
            }
            break;
        }
        @memcpy(buf[pos .. pos + sep.len], sep);
        pos += sep.len;
        @memcpy(buf[pos .. pos + item.len], item);
        pos += item.len;
    }
    return buf[0..pos];
}

const TtyInstall = struct {
    picker: PickerIo,
    install_fn: WeightInstallFn,
    qpk_version_fn: QpkVersionFn,
};

fn ttyInstallReady(opts: ResolveProjectModelOptions) ?TtyInstall {
    const pk = opts.picker orelse return null;
    if (!pk.is_tty) return null;
    const install_fn = opts.install_weight_fn orelse return null;
    const qpk_version_fn = opts.qpk_version_fn orelse return null;
    return .{ .picker = pk, .install_fn = install_fn, .qpk_version_fn = qpk_version_fn };
}

fn formatRecipeRequiresPrefix(buf: *[160]u8, recipe_label: ?[]const u8) []const u8 {
    return if (recipe_label) |rl|
        (std.fmt.bufPrint(buf, "recipe '{s}' requires ", .{rl}) catch "recipe requires ")
    else
        "recipe requires ";
}

fn formatOfRecipe(buf: *[160]u8, recipe_label: ?[]const u8) []const u8 {
    return if (recipe_label) |rl|
        (std.fmt.bufPrint(buf, " of recipe '{s}'", .{rl}) catch " of the recipe")
    else
        " of the recipe";
}

fn installAndResolvePack(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    tty: TtyInstall,
    kind_label: []const u8,
    pack_name: []const u8,
    diag: ?*Diagnostic,
) !qpl.InstalledPackage {
    try requireQpkVersion(allocator, io, tty.qpk_version_fn, diag);
    const endpoint = opts.endpoint orelse "";
    const endpoint_flag: []const u8 = if (endpoint.len > 0) "--endpoint" else "";
    const cmd = qpl.commandText(opts.scope, &.{.{ .id = .install, .args = &.{ "--weight", pack_name, endpoint_flag, endpoint } }});
    tty.install_fn(allocator, io, opts.scope, opts.project_dir, pack_name, opts.endpoint) catch |err| {
        setDiag(diag, "{f} failed ({s}); the lines above, from qpk, say why. Repair that, then start qsrv again", .{ cmd, @errorName(err) });
        return err;
    };
    return qpl.resolvePackage(allocator, io, opts.project_dir, .weight, pack_name) catch |err| {
        setDiag(diag, "{s} pack '{s}' was not found in .quickpack/weights/ after install ({s}): {f}", .{
            kind_label,
            pack_name,
            @errorName(err),
            qpl.errorHintFor(err, opts.scope),
        });
        return err;
    };
}

/// Look up a recipe-required companion tokenizer pack in declared weights and verify its endpoint.
fn findDeclaredRecipeTokenizer(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    tok_name: []const u8,
    ctx_prefix: []const u8,
    diag: ?*Diagnostic,
) !qpl.OptionalWeight {
    const decl_opt = qpl.findDeclaredWeight(allocator, io, opts.project_dir, opts.engine_package_dir, tok_name, opts.endpoint) catch |ferr| switch (ferr) {
        error.StoreMissing => null,
        else => {
            setDiag(diag, "failed to inspect declared weights for tokenizer pack '{s}' ({s}): {f}", .{
                tok_name,
                @errorName(ferr),
                qpl.errorHintFor(ferr, opts.scope),
            });
            return ferr;
        },
    };
    const decl_val = decl_opt orelse {
        setDiag(diag, "{s}tokenizer pack '{s}', which is neither installed nor declared in quickpack.yaml; run {f}", .{
            ctx_prefix,
            tok_name,
            qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{ "hf://<org>/<repo>", "--name", tok_name } }, .{ .id = .install } }),
        });
        return error.ModelPackMissing;
    };
    var decl = decl_val;
    errdefer decl.deinit(allocator);
    if (!decl.matches_endpoint) {
        var meta_buf: [512]u8 = undefined;
        const meta = formatWeightMeta(&meta_buf, &decl);
        setDiag(diag, "{s}tokenizer pack '{s}' ({s}) does not support endpoint '{s}'", .{
            ctx_prefix,
            decl.name,
            meta,
            opts.endpoint orelse "active",
        });
        return error.ModelPackMissing;
    }
    return decl;
}

/// If `opts.recipe_tokenizer` names a distinct uninstalled companion pack, return its validated
/// declaration so it can be offered and installed together with `weight_name` (and fail closed
/// before downloading a multi-GB weight pack if the tokenizer is undeclared or incompatible).
fn findUninstalledCompanionTokenizer(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    weight_name: []const u8,
    diag: ?*Diagnostic,
) !?qpl.OptionalWeight {
    if (!opts.require_tokenizer) return null;
    const tok_name = opts.recipe_tokenizer orelse return null;
    if (std.mem.eql(u8, tok_name, weight_name)) return null;

    if (qpl.resolvePackage(allocator, io, opts.project_dir, .weight, tok_name)) |pkg_val| {
        var pkg = pkg_val;
        pkg.deinit(allocator);
        return null;
    } else |err| switch (err) {
        error.StoreMissing, error.NotInstalled => {},
        else => {
            setDiag(diag, "failed to open recipe tokenizer pack '{s}' ({s}): {f}", .{
                tok_name,
                @errorName(err),
                qpl.errorHintFor(err, opts.scope),
            });
            return err;
        },
    }

    var ctx_buf: [160]u8 = undefined;
    return try findDeclaredRecipeTokenizer(allocator, io, opts, tok_name, formatRecipeRequiresPrefix(&ctx_buf, opts.recipe_label), diag);
}

fn promptAndInstallDeclaredWeight(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    w: *const qpl.OptionalWeight,
    from_recipe: bool,
    diag: ?*Diagnostic,
) !ProjectModelResolution {
    var meta_buf: [512]u8 = undefined;
    const meta = formatWeightMeta(&meta_buf, w);
    var recipe_buf: [160]u8 = undefined;
    const of_recipe = if (from_recipe) formatOfRecipe(&recipe_buf, opts.recipe_label) else "";

    if (!w.matches_endpoint) {
        setDiag(diag, "the weight pack '{s}' ({s}){s} does not support endpoint '{s}'; choose a compatible weight pack or pass --model <dir>", .{
            w.name,
            meta,
            of_recipe,
            opts.endpoint orelse "active",
        });
        return error.ModelPackMissing;
    }

    var companion = try findUninstalledCompanionTokenizer(allocator, io, opts, w.name, diag);
    defer if (companion) |*c| c.deinit(allocator);

    if (companion) |*tok| {
        var tok_meta_buf: [512]u8 = undefined;
        const tok_meta = formatWeightMeta(&tok_meta_buf, tok);
        const combined_cmd = qpl.commandText(opts.scope, &.{
            .{ .id = .install, .args = &.{ "--weight", w.name } },
            .{ .id = .install, .args = &.{ "--weight", tok.name } },
        });
        const tty = ttyInstallReady(opts) orelse {
            setDiag(diag, "the weight pack '{s}' ({s}){s} and tokenizer pack '{s}' ({s}) are not installed; run {f}", .{
                w.name,
                meta,
                of_recipe,
                tok.name,
                tok_meta,
                combined_cmd,
            });
            return error.ModelPackMissing;
        };

        var prompt_buf: [1536]u8 = undefined;
        const prompt = std.fmt.bufPrint(
            &prompt_buf,
            "the weight pack '{s}' ({s}){s} and tokenizer pack '{s}' ({s}) are not installed.\nInstall via {f} now? [y/N] ",
            .{ w.name, meta, of_recipe, tok.name, tok_meta, combined_cmd },
        ) catch "Install weight and tokenizer packs now? [y/N] ";

        if (!try confirmYesNo(tty.picker.reader, tty.picker.writer, prompt)) {
            setDiag(diag, "declined installing weight pack '{s}' and tokenizer pack '{s}'; run {f} or pass --model <dir>", .{
                w.name,
                tok.name,
                combined_cmd,
            });
            return error.WeightInstallDeclined;
        }

        var pkg = try installAndResolvePack(allocator, io, opts, tty, "weight", w.name, diag);
        defer pkg.deinit(allocator);

        // If `w` declared `tok` in its own `needs:`, the first install already brought `tok` in.
        var tok_pkg = qpl.resolvePackage(allocator, io, opts.project_dir, .weight, tok.name) catch |err| switch (err) {
            error.StoreMissing, error.NotInstalled => try installAndResolvePack(allocator, io, opts, tty, "tokenizer", tok.name, diag),
            else => {
                setDiag(diag, "failed to open recipe tokenizer pack '{s}' ({s}): {f}", .{
                    tok.name,
                    @errorName(err),
                    qpl.errorHintFor(err, opts.scope),
                });
                return err;
            },
        };
        defer tok_pkg.deinit(allocator);

        const dir_copy = try allocator.dupe(u8, pkg.root_path);
        errdefer allocator.free(dir_copy);
        const name_copy = try allocator.dupe(u8, pkg.name);
        errdefer allocator.free(name_copy);
        const tok_dir_copy = try allocator.dupe(u8, tok_pkg.root_path);
        errdefer allocator.free(tok_dir_copy);
        const tok_name_copy = try allocator.dupe(u8, tok_pkg.name);
        return .{
            .model_dir = dir_copy,
            .package_name = name_copy,
            .from_qpk = true,
            .tokenizer_dir = tok_dir_copy,
            .tokenizer_package_name = tok_name_copy,
        };
    }

    const weight_cmd = qpl.commandText(opts.scope, &.{.{ .id = .install, .args = &.{ "--weight", w.name } }});
    const tty = ttyInstallReady(opts) orelse {
        setDiag(diag, "the weight pack '{s}' ({s}){s} is not installed; run {f}", .{
            w.name,
            meta,
            of_recipe,
            weight_cmd,
        });
        return error.ModelPackMissing;
    };

    var prompt_buf: [1024]u8 = undefined;
    const prompt = std.fmt.bufPrint(
        &prompt_buf,
        "the weight pack '{s}' ({s}){s} is not installed.\nInstall via {f} now? [y/N] ",
        .{ w.name, meta, of_recipe, weight_cmd },
    ) catch "Install weight pack via qpk now? [y/N] ";

    if (!try confirmYesNo(tty.picker.reader, tty.picker.writer, prompt)) {
        setDiag(diag, "declined installing weight pack '{s}'; run {f} or pass --model <dir>", .{ w.name, weight_cmd });
        return error.WeightInstallDeclined;
    }

    var pkg = try installAndResolvePack(allocator, io, opts, tty, "weight", w.name, diag);
    defer pkg.deinit(allocator);
    const dir_copy = try allocator.dupe(u8, pkg.root_path);
    errdefer allocator.free(dir_copy);
    const name_copy = try allocator.dupe(u8, pkg.name);
    return .{
        .model_dir = dir_copy,
        .package_name = name_copy,
        .from_qpk = true,
    };
}

fn attachRecipeTokenizer(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    res: *ProjectModelResolution,
    diag: ?*Diagnostic,
) !void {
    if (!opts.require_tokenizer or res.tokenizer_dir != null) return;
    const tok_name = opts.recipe_tokenizer orelse return;

    var pkg = qpl.resolvePackage(allocator, io, opts.project_dir, .weight, tok_name) catch |err| switch (err) {
        error.StoreMissing, error.NotInstalled => blk_inst: {
            var ctx_buf: [160]u8 = undefined;
            const ctx_prefix = formatRecipeRequiresPrefix(&ctx_buf, opts.recipe_label);
            var decl = try findDeclaredRecipeTokenizer(allocator, io, opts, tok_name, ctx_prefix, diag);
            defer decl.deinit(allocator);

            var meta_buf: [512]u8 = undefined;
            const meta = formatWeightMeta(&meta_buf, &decl);
            const tok_cmd = qpl.commandText(opts.scope, &.{.{ .id = .install, .args = &.{ "--weight", decl.name } }});
            var recipe_buf: [160]u8 = undefined;
            const of_recipe = formatOfRecipe(&recipe_buf, opts.recipe_label);
            const tty = ttyInstallReady(opts) orelse {
                setDiag(diag, "the tokenizer pack '{s}' ({s}){s} is not installed; run {f}", .{
                    decl.name,
                    meta,
                    of_recipe,
                    tok_cmd,
                });
                return error.ModelPackMissing;
            };

            var prompt_buf: [1024]u8 = undefined;
            const prompt = std.fmt.bufPrint(
                &prompt_buf,
                "the tokenizer pack '{s}' ({s}){s} is not installed.\nInstall via {f} now? [y/N] ",
                .{ decl.name, meta, of_recipe, tok_cmd },
            ) catch "Install tokenizer pack now? [y/N] ";

            if (!try confirmYesNo(tty.picker.reader, tty.picker.writer, prompt)) {
                setDiag(diag, "declined installing tokenizer pack '{s}'; run {f}", .{ decl.name, tok_cmd });
                return error.WeightInstallDeclined;
            }
            break :blk_inst try installAndResolvePack(allocator, io, opts, tty, "tokenizer", decl.name, diag);
        },
        else => {
            setDiag(diag, "failed to open recipe tokenizer pack '{s}' ({s}): {f}", .{
                tok_name,
                @errorName(err),
                qpl.errorHintFor(err, opts.scope),
            });
            return err;
        },
    };
    defer pkg.deinit(allocator);
    const dir_copy = try allocator.dupe(u8, pkg.root_path);
    errdefer allocator.free(dir_copy);
    const name_copy = try allocator.dupe(u8, pkg.name);
    res.tokenizer_dir = dir_copy;
    res.tokenizer_package_name = name_copy;
}

fn formatPackageList(buf: []u8, names: []const []u8) []const u8 {
    var pos: usize = 0;
    for (names, 0..) |name, i| {
        const sep: []const u8 = if (i == 0) "" else ", ";
        if (pos + sep.len + name.len > buf.len) {
            const ell = "...";
            if (pos + ell.len <= buf.len) {
                @memcpy(buf[pos .. pos + ell.len], ell);
                pos += ell.len;
            }
            break;
        }
        @memcpy(buf[pos .. pos + sep.len], sep);
        pos += sep.len;
        @memcpy(buf[pos .. pos + name.len], name);
        pos += name.len;
    }
    return buf[0..pos];
}

pub fn isDirectLibraryPath(arg: []const u8) bool {
    return std.mem.indexOfScalar(u8, arg, '/') != null or
        std.mem.endsWith(u8, arg, ".dylib") or
        std.mem.endsWith(u8, arg, ".so");
}

fn looksLikeFilesystemPath(arg: []const u8) bool {
    return std.mem.indexOfScalar(u8, arg, '/') != null or
        std.mem.startsWith(u8, arg, ".");
}

fn setDiag(diag: ?*Diagnostic, comptime fmt: []const u8, args: anytype) void {
    if (diag) |d| d.set(fmt, args);
}

/// The one owner of the message for a picker that ends without a choice.
fn setPickDiag(diag: ?*Diagnostic, err: qterm.ReadChoiceError) void {
    switch (err) {
        error.EndOfStream => setDiag(diag, "selection cancelled", .{}),
        error.ReadFailed => setDiag(diag, "could not read a selection from the terminal ({s})", .{@errorName(err)}),
        error.WriteFailed => setDiag(diag, "could not show the choices on the terminal ({s})", .{@errorName(err)}),
        error.NoSelectableChoices, error.InvalidDefault => setDiag(diag, "there is no valid choice to offer ({s})", .{@errorName(err)}),
    }
}

/// Asks for one row on the terminal. Enter takes `default_index`; if it is null, Enter asks again.
fn readPick(
    pk: PickerIo,
    title: []const u8,
    sections: []const qterm.ChoiceSection,
    default_index: ?usize,
    diag: ?*Diagnostic,
) qterm.ReadChoiceError!qterm.ChoiceSelection {
    return qterm.readChoiceOptional(pk.reader, pk.writer, title, sections, default_index, true) catch |err| {
        setPickDiag(diag, err);
        return err;
    };
}

fn formatLockDisplay(buf: []u8, project_dir: []const u8) []const u8 {
    if (project_dir.len == 0 or std.mem.eql(u8, project_dir, ".")) return "quickpack.lock";
    const trimmed = std.mem.trimEnd(u8, project_dir, "/");
    if (trimmed.len == 0) return "/quickpack.lock";
    return std.fmt.bufPrint(buf, "{s}/quickpack.lock", .{trimmed}) catch "quickpack.lock";
}

fn setLockDiag(diag: ?*Diagnostic, project: *const EffectiveProjectDir, err: anyerror, triple_opt: ?qpl.TargetTriple) void {
    var path_buf: [512]u8 = undefined;
    const lock_path = formatLockDisplay(&path_buf, project.path);
    const hint = qpl.errorHintFor(err, project.scope);
    switch (err) {
        error.LegacyLockfile => setDiag(
            diag,
            "'{s}' uses a legacy lockfile format ({s}): {f}",
            .{ lock_path, @errorName(err), hint },
        ),
        error.LockFromEarlierQpk => setDiag(
            diag,
            "'{s}' was written by an earlier qpk ({s}): {f}",
            .{ lock_path, @errorName(err), hint },
        ),
        error.LockSectionMissing => {
            var tri_buf: [128]u8 = undefined;
            const tri_str = if (triple_opt) |t|
                std.fmt.bufPrint(&tri_buf, "{s}/{s}/{s}", .{ t.backend, t.os, t.arch }) catch "unknown"
            else
                "unknown";
            setDiag(
                diag,
                "'{s}' has no section for target '{s}' ({s}): {f}",
                .{ lock_path, tri_str, @errorName(err), hint },
            );
        },
        error.ResolutionDrift => setDiag(
            diag,
            "'{s}' is out of date with quickpack.yaml ({s}): {f}",
            .{ lock_path, @errorName(err), hint },
        ),
        error.LockfileMalformed => setDiag(
            diag,
            "'{s}' is unreadable or malformed ({s}): {f}",
            .{ lock_path, @errorName(err), hint },
        ),
        error.ManifestMalformed => setDiag(
            diag,
            "the quickpack.yaml beside '{s}' is missing or malformed ({s}): {f}",
            .{ lock_path, @errorName(err), hint },
        ),
        // Only here is it known whose packages they are.
        else => if (diag) |d| if (d.message().len == 0) setDiag(d, "failed to resolve backend/lock ({s}): {f}", .{ @errorName(err), hint }),
    }
}

fn setEngineResolveDiag(
    diag: ?*Diagnostic,
    is_models_store: bool,
    name: []const u8,
    backend: []const u8,
    err: qpl.LookupError,
    scope: qpl.Scope,
) void {
    const hint = qpl.errorHintFor(err, scope);
    if (is_models_store) {
        setDiag(diag, "model engine '{s}' in .quickpack/models/ could not be loaded for backend '{s}' ({s}): {f}", .{
            name,
            backend,
            @errorName(err),
            hint,
        });
    } else {
        setDiag(diag, "engine package '{s}' could not be resolved for backend '{s}' ({s}): {f}", .{
            name,
            backend,
            @errorName(err),
            hint,
        });
    }
}

fn setRootNotBuiltDiag(diag: ?*Diagnostic, backend: []const u8, scope: qpl.Scope) void {
    setDiag(diag, "root model package library is missing for backend '{s}'; run {f} (or pass --engine builtin)", .{ backend, builtText(scope) });
}

/// The installed model engines for `backend`, built or not. Null if nothing is installed here. `arch` is
/// that of the lock section that `checkLock` checks.
fn listModelEngines(
    allocator: Allocator,
    io: std.Io,
    project: *const EffectiveProjectDir,
    backend: []const u8,
    arch: []const u8,
    diag: ?*Diagnostic,
) qpl.LookupError!?[][]u8 {
    return qpl.listEntrypointPackages(allocator, io, project.path, .model, backend, arch) catch |err| switch (err) {
        error.StoreMissing => null,
        else => {
            setDiag(diag, "failed to scan .quickpack/models/ ({s}): {f}", .{ @errorName(err), qpl.errorHintFor(err, project.scope) });
            return err;
        },
    };
}

/// The message for an engine that the command line names and that has no library here: it is not
/// built, or it is not installed.
fn setEngineMissingDiag(
    allocator: Allocator,
    io: std.Io,
    project: *const EffectiveProjectDir,
    name: []const u8,
    backend: []const u8,
    arch: []const u8,
    diag: ?*Diagnostic,
) qpl.LookupError!void {
    var root = qpl.resolveRootEntrypoint(allocator, io, project.path, null, name, backend) catch |err| switch (err) {
        error.NotInstalled => return setRootNotBuiltDiag(diag, backend, project.scope),
        error.StoreMissing => null,
        else => return err,
    };
    if (root) |*ep| ep.deinit(allocator);

    const installed_opt = try listModelEngines(allocator, io, project, backend, arch, diag);
    defer if (installed_opt) |list| qpl.freeStringSlice(allocator, list);
    const installed: []const []u8 = if (installed_opt) |list| list else &.{};
    for (installed) |engine| {
        if (std.mem.eql(u8, engine, name)) return setEngineResolveDiag(diag, true, name, backend, error.NotInstalled, project.scope);
    }
    var list_buf: [256]u8 = undefined;
    setDiag(diag, "engine '{s}' is not installed (installed here for backend '{s}': {s}); run {f}", .{
        name,
        backend,
        if (installed.len == 0) "no engine" else formatPackageList(&list_buf, installed),
        qpl.commandText(project.scope, &.{.{ .id = .install, .args = &.{name} }}),
    });
}

test "error-path: listModelEngines, setEngineMissingDiag" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".quickpack/models/alpha");
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: own\n  version: 0.1.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/models/alpha/quickpack.yaml",
        .data = "package:\n  name: alpha\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: libalpha.so\n    symbol: qs_engine_plugin_init_v2\n",
    });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const project: EffectiveProjectDir = .{ .path = dir, .scope = .project };
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, here: *const EffectiveProjectDir) !void {
            const engines = (try listModelEngines(a, std.testing.io, here, "cuda", "x86_64", null)).?;
            defer qpl.freeStringSlice(a, engines);
            try std.testing.expectEqual(@as(usize, 1), engines.len);
            var diag: Diagnostic = .{};
            try setEngineMissingDiag(a, std.testing.io, here, "beta", "cuda", "x86_64", &diag);
            try std.testing.expectEqualStrings("engine 'beta' is not installed (installed here for backend 'cuda': alpha); run `qpk install beta`", diag.message());
        }
    }.body, .{&project});
    try std.testing.expect(runs >= 2);
}

const ResolvedEnginePackage = struct {
    name: []u8,
    pkg_dir: []u8,
    lib_path: ?[]u8,
};

fn resolveInstalledEnginePackage(
    allocator: Allocator,
    io: std.Io,
    project: *const EffectiveProjectDir,
    name: []const u8,
    backend: []const u8,
    arch: []const u8,
    require_built: bool,
    is_models_store: bool,
    diag: ?*Diagnostic,
) !ResolvedEnginePackage {
    const project_dir = project.path;
    if (qpl.resolveEntrypoint(allocator, io, project_dir, name, backend, arch)) |ep_val| {
        var ep = ep_val;
        defer ep.deinit(allocator);
        const name_dup = try allocator.dupe(u8, name);
        errdefer allocator.free(name_dup);
        const dir_dup = try allocator.dupe(u8, ep.package_dir);
        errdefer allocator.free(dir_dup);
        const lib_dup = try allocator.dupe(u8, ep.library_path);
        return .{ .name = name_dup, .pkg_dir = dir_dup, .lib_path = lib_dup };
    } else |err| {
        if (!require_built and err == error.NotInstalled) {
            if (qpl.resolvePackage(allocator, io, project_dir, .model, name)) |pkg_val| {
                var pkg = pkg_val;
                defer pkg.deinit(allocator);
                const name_dup = try allocator.dupe(u8, name);
                errdefer allocator.free(name_dup);
                const dir_dup = try allocator.dupe(u8, pkg.root_path);
                return .{ .name = name_dup, .pkg_dir = dir_dup, .lib_path = null };
            } else |_| {}
        }
        if (!is_models_store and (err == error.NotInstalled or err == error.StoreMissing))
            try setEngineMissingDiag(allocator, io, project, name, backend, arch, diag)
        else
            setEngineResolveDiag(diag, is_models_store, name, backend, err, project.scope);
        return err;
    }
}

fn vendorForBackend(backend: []const u8) qd.Vendor {
    const canon = qd.backend_catalog.canonicalBackendName(backend) orelse backend;
    const entry = qd.backend_catalog.byShorthand(canon) orelse return .unknown;
    return switch (entry.kind) {
        .metal => .apple,
        .cuda => .nvidia,
        .hip, .rdna4_hsa => .amd,
    };
}

fn formatCardLabel(w: *std.Io.Writer, chip: []const u8, id: []const u8) !void {
    if (chip.len > 0 and !std.mem.eql(u8, chip, id)) {
        try w.print("{s} ({s})", .{ chip, id });
    } else if (id.len > 0) {
        try w.writeAll(id);
    } else {
        try w.writeAll(chip);
    }
}

fn multiGpuSelectionHint(vendor: qd.Vendor) []const u8 {
    return switch (vendor) {
        .amd => "set " ++ qd.devmatch.rocr_env_name ++ "=0 (or " ++ qd.devmatch.hip_env_name ++ "=0) to pick one AMD GPU, or choose another backend (for example " ++ qd.devmatch.endpoint_env_name ++ "=cpu)",
        .nvidia => "set " ++ qd.devmatch.cuda_env_name ++ "=0 (with " ++ qd.devmatch.cuda_device_order_env_name ++ "=PCI_BUS_ID if the cards differ) to pick one NVIDIA GPU, or choose another backend (for example " ++ qd.devmatch.endpoint_env_name ++ "=cpu)",
        .apple => "expose one Apple GPU or choose another backend (for example " ++ qd.devmatch.endpoint_env_name ++ "=cpu)",
        else => "expose one GPU or choose another backend (for example " ++ qd.devmatch.endpoint_env_name ++ "=cpu)",
    };
}

/// Fails closed when the chosen GPU backend has two or more GPUs of the same maker on this host
/// (#2200, #2439): `qsrv` cannot pass a chosen card to the engine without a vendor visibility
/// variable, so opening the engine could use a different card than the one whose recipe and
/// memory budget were selected.
///
/// Single owner for AMD, NVIDIA, and Apple alike:
/// - `cpu` backend is unaffected (never opens a GPU).
/// - Hosts with one visible GPU per maker (including after `ROCR_VISIBLE_DEVICES`,
///   `HIP_VISIBLE_DEVICES`, or `CUDA_VISIBLE_DEVICES` filtering) are unaffected.
/// - Hosts with 2+ visible GPUs of the chosen backend's maker return `error.MultipleGpusOfSameVendor`,
///   naming every card of that maker and the vendor visibility variable in `diag_out`.
pub fn enforceSingleGpuForVendor(
    allocator: Allocator,
    resolution: *const qd.DeviceResolution,
    diag_out: ?*Diagnostic,
) error{ MultipleGpusOfSameVendor, OutOfMemory }!void {
    if (std.ascii.eqlIgnoreCase(resolution.backend, "cpu")) return;

    var chosen_vendor = vendorForBackend(resolution.backend);
    if (chosen_vendor == .unknown and resolution.profile.vendor != .unknown) {
        chosen_vendor = resolution.profile.vendor;
    }
    if (chosen_vendor == .unknown) {
        for (resolution.devices) |g| {
            if (std.ascii.eqlIgnoreCase(g.id, resolution.device_id) and g.profile.vendor != .unknown) {
                chosen_vendor = g.profile.vendor;
                break;
            }
        }
    }

    var count: usize = 0;
    for (resolution.devices) |g| {
        const matches = if (chosen_vendor != .unknown)
            (g.profile.vendor == chosen_vendor or (g.profile.vendor == .unknown and g.supportsBackend(resolution.backend)))
        else
            g.supportsBackend(resolution.backend);
        if (matches) count += 1;
    }
    if (count < 2) return;

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    var written: usize = 0;
    for (resolution.devices) |g| {
        const matches = if (chosen_vendor != .unknown)
            (g.profile.vendor == chosen_vendor or (g.profile.vendor == .unknown and g.supportsBackend(resolution.backend)))
        else
            g.supportsBackend(resolution.backend);
        if (!matches) continue;
        if (written > 0) aw.writer.writeAll(", ") catch return error.OutOfMemory;
        formatCardLabel(&aw.writer, g.profile.chip, g.id) catch return error.OutOfMemory;
        written += 1;
    }

    const hint = multiGpuSelectionHint(chosen_vendor);
    if (chosen_vendor != .unknown) {
        const vname = chosen_vendor.asString();
        setDiag(
            diag_out,
            "found {d} {s} GPUs for backend '{s}' ({s}); qsrv cannot yet choose between multiple {s} GPUs — {s}",
            .{ count, vname, resolution.backend, aw.written(), vname, hint },
        );
    } else {
        setDiag(
            diag_out,
            "found {d} GPUs for backend '{s}' ({s}); qsrv cannot yet choose between multiple GPUs of one maker — {s}",
            .{ count, resolution.backend, aw.written(), hint },
        );
    }
    return error.MultipleGpusOfSameVendor;
}

/// If every candidate choice in `BackendChoicePrompt` belongs to the same GPU maker across 2+
/// distinct cards (so no interactive pick can resolve to a single-card maker), fail closed right
/// away naming all cards instead of offering a misleading prompt (#2200).
fn checkPromptOnlyAmbiguousVendor(
    allocator: Allocator,
    choices: []const qd.devmatch.DeviceChoice,
    diag_out: ?*Diagnostic,
) error{ MultipleGpusOfSameVendor, OutOfMemory }!void {
    if (choices.len < 2) return;

    var only_vendor: ?qd.Vendor = null;
    var first_backend: []const u8 = "";
    for (choices) |dc| {
        if (dc.backends.len == 0) return;
        for (dc.backends) |b| {
            const v = vendorForBackend(b);
            if (v == .unknown) return;
            if (only_vendor) |prev| {
                if (prev != v) return;
            } else {
                only_vendor = v;
                first_backend = b;
            }
        }
    }
    const vendor = only_vendor orelse return;

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    for (choices, 0..) |dc, idx| {
        if (idx > 0) aw.writer.writeAll(", ") catch return error.OutOfMemory;
        formatCardLabel(&aw.writer, dc.chip, dc.device_id) catch return error.OutOfMemory;
    }
    const vname = vendor.asString();
    const hint = multiGpuSelectionHint(vendor);
    setDiag(
        diag_out,
        "found {d} {s} GPUs for backend '{s}' ({s}); qsrv cannot yet choose between multiple {s} GPUs — {s}",
        .{ choices.len, vname, first_backend, aw.written(), vname, hint },
    );
    return error.MultipleGpusOfSameVendor;
}

/// Resolve host device + backend via `quickpack_lookup` (when in a qpk project with `quickpack.lock`)
/// and `quickdevice.resolveDevice`. Handles `BackendChoiceNeeded` through `quickterm.readChoice` and
/// persists the chosen backend through `quickdevice.saveBackendChoice`.
/// Engine resolution (#1455):
/// - Explicit `--engine <builtin|path|pkg>`: honors explicit choice (`pkg` resolved via `quickpack_lookup.resolveEntrypoint`).
/// - Omitted `--engine`: checks root `quickpack.yaml` (`kind: model`) via `quickpack_lookup.resolveRootEntrypoint`,
///   then `.quickpack/models/` via `quickpack_lookup.listEntrypointPackages` (1 auto-selects, >1 prompts via
///   `quickterm` without saving on a TTY or fails closed listing found names on non-TTY, 0 falls back to `builtin`).
pub fn resolveProjectBackend(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectBackendOptions,
) !ProjectBackendResolution {
    const explicit_builtin = opts.engine_explicit and std.mem.eql(u8, opts.engine_arg, "builtin");
    var eff_proj: EffectiveProjectDir = if (explicit_builtin)
        .{ .path = try allocator.dupe(u8, opts.project_dir), .scope = .project }
    else
        resolveEffectiveProjectDir(allocator, opts.project_dir, opts.quickpack_home, opts.home_dir) catch |err| {
            switch (err) {
                error.InvalidHome => setDiag(opts.diag, "cannot find your own packages: QUICKPACK_HOME (or HOME) must be a full path without '..' (InvalidHome)", .{}),
                else => setDiag(opts.diag, "cannot tell which quickpack.yaml applies here ({s}): the file and the folder 'global' of qpk must not be links, and must be readable", .{@errorName(err)}),
            }
            return err;
        };
    errdefer eff_proj.deinit(allocator);
    const active_project_dir = eff_proj.path;

    var in_qpk_project = false;
    var project_backends_owned: ?[][]u8 = null;
    defer if (project_backends_owned) |pb| qpl.freeStringSlice(allocator, pb);

    const provided: []const []const u8 = blk: {
        if (qpl.projectBackends(allocator, io, active_project_dir)) |pb| {
            in_qpk_project = true;
            project_backends_owned = pb;
            // Per #826/#822: an empty list means the project is backend-agnostic (e.g.
            // declares `models:` + `weights:` without `backends:`); resolve with no package
            // constraint and still validate the lock section below.
            break :blk if (pb.len > 0) pb else opts.builtin_backends;
        } else |err| switch (err) {
            error.LockfileMissing => break :blk opts.builtin_backends,
            else => {
                setLockDiag(opts.diag, &eff_proj, err, null);
                return err;
            },
        }
    };

    var prompt_out: qd.BackendChoicePrompt = .{};
    defer prompt_out.deinit(allocator);

    const base_resolve_opts: qd.ResolveOptions = .{
        .project_dir = active_project_dir,
        .home_dir = opts.home_dir,
        .explicit_endpoint = opts.explicit_endpoint,
        .env_endpoint = opts.env_endpoint,
        .provided = provided,
        .warn_malformed_choice = true,
        .probe_options = opts.probe_options,
        .synthetic_host = opts.synthetic_host,
    };

    const PickedChoice = struct {
        device_id: []u8,
        backend: []u8,
        writer: *std.Io.Writer,
    };
    var picked_to_save: ?PickedChoice = null;
    defer if (picked_to_save) |p| {
        allocator.free(p.device_id);
        allocator.free(p.backend);
    };

    var res = opts.resolve_device_fn(allocator, io, base_resolve_opts, &prompt_out) catch |err| switch (err) {
        error.BackendChoiceNeeded => blk: {
            try checkPromptOnlyAmbiguousVendor(allocator, prompt_out.choices, opts.diag);

            const pk = opts.picker orelse {
                if (prompt_out.message.len > 0) setDiag(opts.diag, "{s}", .{prompt_out.message});
                return error.BackendChoiceNeeded;
            };
            if (!pk.is_tty) {
                if (prompt_out.message.len > 0) setDiag(opts.diag, "{s}", .{prompt_out.message});
                return error.BackendChoiceNeeded;
            }

            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const aa = arena.allocator();

            const Pair = struct { device_id: []const u8, backend: []const u8 };
            var items: std.ArrayListUnmanaged(qterm.ChoiceItem) = .empty;
            var pairs: std.ArrayListUnmanaged(Pair) = .empty;

            for (prompt_out.choices) |dc| {
                for (dc.backends) |b| {
                    const detail = if (dc.chip.len > 0)
                        try std.fmt.allocPrint(aa, "{s} ({s})", .{ dc.chip, dc.device_id })
                    else
                        dc.device_id;
                    try items.append(aa, .{
                        .label = b,
                        .detail = detail,
                        .selectable = true,
                    });
                    try pairs.append(aa, .{ .device_id = dc.device_id, .backend = b });
                }
            }
            if (items.items.len == 0) {
                if (prompt_out.message.len > 0) setDiag(opts.diag, "{s}", .{prompt_out.message});
                return error.BackendChoiceNeeded;
            }

            const sections = [_]qterm.ChoiceSection{
                .{ .heading = "Available backends", .items = items.items },
            };
            const picked = try readPick(pk, "Choose a device and backend", &sections, 0, opts.diag);
            const chosen = pairs.items[picked.item_index];
            var retry_prompt: qd.BackendChoicePrompt = .{};
            defer retry_prompt.deinit(allocator);
            var retry_opts = base_resolve_opts;
            retry_opts.warn_malformed_choice = false;
            retry_opts.selected_choice = .{ .device_id = chosen.device_id, .backend = chosen.backend };
            const resolved_pick = opts.resolve_device_fn(allocator, io, retry_opts, &retry_prompt) catch |retry_err| {
                if (retry_prompt.message.len > 0) setDiag(opts.diag, "{s}", .{retry_prompt.message});
                return retry_err;
            };
            if (opts.home_dir) |hd| {
                if (hd.len > 0) {
                    const owned_dev = try allocator.dupe(u8, chosen.device_id);
                    errdefer allocator.free(owned_dev);
                    const owned_be = try allocator.dupe(u8, chosen.backend);
                    picked_to_save = .{
                        .device_id = owned_dev,
                        .backend = owned_be,
                        .writer = pk.writer,
                    };
                }
            }
            break :blk resolved_pick;
        },
        else => {
            if (prompt_out.message.len > 0) setDiag(opts.diag, "{s}", .{prompt_out.message});
            return err;
        },
    };
    errdefer res.deinit(allocator);

    try enforceSingleGpuForVendor(allocator, &res, opts.diag);

    if (picked_to_save) |p| {
        if (opts.home_dir) |hd| {
            qd.saveBackendChoice(allocator, io, hd, active_project_dir, p.device_id, p.backend) catch |save_err| {
                p.writer.print("qsrv: warning: could not save backend choice ({s})\n", .{@errorName(save_err)}) catch {};
                p.writer.flush() catch {};
            };
        }
    }

    if (in_qpk_project) {
        const lock_triple = try qpl.tripleFor(res.backend, res.profile.os.asString(), res.profile.arch.asString());
        var check = qpl.checkLock(
            allocator,
            io,
            active_project_dir,
            lock_triple,
        ) catch |err| {
            setLockDiag(opts.diag, &eff_proj, err, lock_triple);
            return err;
        };
        check.deinit(allocator);
    }

    var is_builtin_engine = true;
    var selected_engine_name: ?[]u8 = null;
    errdefer if (selected_engine_name) |n| allocator.free(n);
    var pkg_dir: ?[]u8 = null;
    errdefer if (pkg_dir) |p| allocator.free(p);
    var lib_path: ?[]u8 = null;
    errdefer if (lib_path) |p| allocator.free(p);

    const direct_path = isDirectLibraryPath(opts.engine_arg);
    const explicit_non_builtin = !std.mem.eql(u8, opts.engine_arg, "builtin");
    if (opts.engine_explicit or explicit_non_builtin) {
        if (std.mem.eql(u8, opts.engine_arg, "builtin")) {
            is_builtin_engine = true;
        } else if (direct_path) {
            is_builtin_engine = false;
        } else {
            const ep = try resolveInstalledEnginePackage(
                allocator,
                io,
                &eff_proj,
                opts.engine_arg,
                res.backend,
                res.profile.arch.asString(),
                opts.require_built_engine,
                false,
                opts.diag,
            );
            is_builtin_engine = false;
            selected_engine_name = ep.name;
            pkg_dir = ep.pkg_dir;
            lib_path = ep.lib_path;
        }
    } else {
        // Omitted `--engine`: first check root `quickpack.yaml` (`kind: model`), then `.quickpack/models/`.
        var unbuilt_root_model = false;
        const root_ep_opt = qpl.resolveRootEntrypoint(allocator, io, active_project_dir, .model, null, res.backend) catch |err| switch (err) {
            error.NotInstalled => blk_root_missing: {
                if (!opts.require_built_engine) {
                    unbuilt_root_model = true;
                    break :blk_root_missing null;
                }
                setRootNotBuiltDiag(opts.diag, res.backend, eff_proj.scope);
                return err;
            },
            else => {
                setDiag(opts.diag, "failed to inspect root model package ({s}): {f}", .{ @errorName(err), qpl.errorHintFor(err, eff_proj.scope) });
                return err;
            },
        };
        if (root_ep_opt) |root_ep_val| {
            var root_ep = root_ep_val;
            defer root_ep.deinit(allocator);
            is_builtin_engine = false;
            pkg_dir = try allocator.dupe(u8, root_ep.package_dir);
            lib_path = try allocator.dupe(u8, root_ep.library_path);
        } else if (unbuilt_root_model) {
            is_builtin_engine = false;
            pkg_dir = try allocator.dupe(u8, active_project_dir);
        } else {
            if (try listModelEngines(allocator, io, &eff_proj, res.backend, res.profile.arch.asString(), opts.diag)) |candidates| {
                defer qpl.freeStringSlice(allocator, candidates);
                const store_label: []const u8 = if (eff_proj.scope == .user) "user-global store" else ".quickpack/models/";
                const chosen_opt: ?[]const u8 = if (candidates.len == 1)
                    candidates[0]
                else if (candidates.len > 1) blk_pick: {
                    var list_buf: [256]u8 = undefined;
                    const found_list = formatPackageList(&list_buf, candidates);
                    const pk = opts.picker orelse {
                        setDiag(opts.diag, "multiple model engines installed in {s} ({s}); pass --engine <name> (or --engine builtin)", .{ store_label, found_list });
                        return error.EngineChoiceNeeded;
                    };
                    if (!pk.is_tty) {
                        setDiag(opts.diag, "multiple model engines installed in {s} ({s}); pass --engine <name> (or --engine builtin)", .{ store_label, found_list });
                        return error.EngineChoiceNeeded;
                    }
                    const items = try allocator.alloc(qterm.ChoiceItem, candidates.len);
                    defer allocator.free(items);
                    for (candidates, 0..) |name, idx| {
                        items[idx] = .{
                            .label = name,
                            .detail = store_label,
                            .selectable = true,
                        };
                    }
                    const sections = [_]qterm.ChoiceSection{
                        .{ .heading = "Installed model engines", .items = items },
                    };
                    // Picker saves nothing; asks each time (#1455).
                    const picked = try readPick(pk, "Choose a model engine", &sections, 0, opts.diag);
                    break :blk_pick candidates[picked.item_index];
                } else null;

                if (chosen_opt) |chosen| {
                    const ep = try resolveInstalledEnginePackage(
                        allocator,
                        io,
                        &eff_proj,
                        chosen,
                        res.backend,
                        res.profile.arch.asString(),
                        opts.require_built_engine,
                        true,
                        opts.diag,
                    );
                    is_builtin_engine = false;
                    selected_engine_name = ep.name;
                    pkg_dir = ep.pkg_dir;
                    lib_path = ep.lib_path;
                }
            }
        }
    }

    return .{
        .resolution = res,
        .effective_project_dir = eff_proj.path,
        .scope = eff_proj.scope,
        .in_qpk_project = in_qpk_project,
        .is_builtin_engine = is_builtin_engine,
        .selected_engine_name = selected_engine_name,
        .engine_package_dir = pkg_dir,
        .engine_library_path = lib_path,
    };
}

/// Resolve the model/weight pack directory with precedence (#1455, #1456):
/// 1. Explicit `--model <dir|pkg>` flag always wins:
///    - Path (contains `/`, starts with `.`, or exists on disk as a directory) -> raw path.
///    - Bare package name -> `.quickpack/weights/<name>` (or if declared in `quickpack.yaml`
///      / model manifest and uninstalled, prompts `[y/N]` on TTY before invoking `qpk`).
/// 2. Matched serving recipe's `serve.weight: <name>` (when `--model` is omitted):
///    - Installed -> returns `.quickpack/weights/<name>` (disambiguates multiple installed packs).
///    - Uninstalled & declared -> on TTY shows size + source and prompts `[y/N]` before calling
///      `install_weight_fn`; off TTY fails closed naming the exact `qpk install --weight <name>` command.
/// 3. Project `.quickpack/weights/` auto-lookup via `quickpack_lookup.listModelWeights`, which leaves
///    out the weights that belong to another installed pack:
///    - 1 installed -> auto-select.
///    - >1 installed -> interactive `quickterm` picker on a TTY (saves nothing, asks each time),
///      or `error.ModelChoiceNeeded` listing all found packages on non-TTY.
///    - 0 installed -> checks declared `optional: true` weights via `quickpack_lookup.listOptionalWeights`
///      (on TTY picks with no default + confirms `[y/N]` showing size; off TTY fails closed listing
///      available names/sizes and exact `qpk install --weight <name>` command).
pub fn resolveProjectModel(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    diag: ?*Diagnostic,
) !ProjectModelResolution {
    var res = try resolveProjectModelCore(allocator, io, opts, diag);
    errdefer res.deinit(allocator);
    try attachRecipeTokenizer(allocator, io, opts, &res, diag);
    return res;
}

fn resolveProjectModelCore(
    allocator: Allocator,
    io: std.Io,
    opts: ResolveProjectModelOptions,
    diag: ?*Diagnostic,
) !ProjectModelResolution {
    if (opts.model_arg) |arg| {
        if (arg.len > 0) {
            if (looksLikeFilesystemPath(arg) or dirExists(allocator, arg)) {
                return .{
                    .model_dir = try allocator.dupe(u8, arg),
                    .package_name = null,
                    .from_qpk = false,
                };
            }
            var pkg = qpl.resolvePackage(allocator, io, opts.project_dir, .weight, arg) catch |err| switch (err) {
                error.StoreMissing, error.NotInstalled => {
                    const decl_opt = qpl.findDeclaredWeight(allocator, io, opts.project_dir, opts.engine_package_dir, arg, opts.endpoint) catch |ferr| switch (ferr) {
                        error.StoreMissing => null,
                        else => {
                            setDiag(diag, "failed to inspect declared weights for '{s}' ({s}): {f}", .{
                                arg,
                                @errorName(ferr),
                                qpl.errorHintFor(ferr, opts.scope),
                            });
                            return ferr;
                        },
                    };
                    if (decl_opt) |decl_val| {
                        var decl = decl_val;
                        defer decl.deinit(allocator);
                        return promptAndInstallDeclaredWeight(allocator, io, opts, &decl, false, diag);
                    }
                    if (err == error.StoreMissing) {
                        setDiag(diag, "model '{s}' not found as a directory and no '.quickpack/' store exists; run {f} or pass --model <dir>", .{ arg, qpl.commandText(opts.scope, &.{.{ .id = .install }}) });
                        return error.StoreMissing;
                    }
                    const installed_opt: ?[][]u8 = qpl.listPackages(allocator, io, opts.project_dir, .weight) catch null;
                    defer if (installed_opt) |list| qpl.freeStringSlice(allocator, list);
                    if (installed_opt) |list| {
                        if (list.len > 0) {
                            var list_buf: [256]u8 = undefined;
                            const found_list = formatPackageList(&list_buf, list);
                            setDiag(diag, "weight package '{s}' not installed in .quickpack/weights/ (found: {s}); run {f} or pass --model <name|dir>", .{ arg, found_list, qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{"hf://<org>/<repo>"} }, .{ .id = .install } }) });
                            return error.NotInstalled;
                        }
                    }
                    setDiag(diag, "weight package '{s}' not installed in .quickpack/weights/ (found none); run {f} or pass --model <dir>", .{ arg, qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{"hf://<org>/<repo>"} }, .{ .id = .install } }) });
                    return error.NotInstalled;
                },
                else => {
                    setDiag(diag, "failed to resolve weight package '{s}' ({s}): {f}", .{ arg, @errorName(err), qpl.errorHintFor(err, opts.scope) });
                    return err;
                },
            };
            defer pkg.deinit(allocator);
            const dir_copy = try allocator.dupe(u8, pkg.root_path);
            errdefer allocator.free(dir_copy);
            const name_copy = try allocator.dupe(u8, pkg.name);
            return .{
                .model_dir = dir_copy,
                .package_name = name_copy,
                .from_qpk = true,
            };
        }
    }

    if (opts.recipe_weight) |want_name| {
        var pkg = qpl.resolvePackage(allocator, io, opts.project_dir, .weight, want_name) catch |err| switch (err) {
            error.StoreMissing, error.NotInstalled => {
                var ctx_buf: [160]u8 = undefined;
                const ctx_prefix = if (opts.recipe_label) |rl|
                    (std.fmt.bufPrint(&ctx_buf, "recipe '{s}' requires ", .{rl}) catch "recipe requires ")
                else
                    "recipe requires ";
                const decl_opt = qpl.findDeclaredWeight(allocator, io, opts.project_dir, opts.engine_package_dir, want_name, opts.endpoint) catch |ferr| switch (ferr) {
                    error.StoreMissing => null,
                    else => {
                        setDiag(diag, "failed to inspect declared weights for '{s}' ({s}): {f}", .{
                            want_name,
                            @errorName(ferr),
                            qpl.errorHintFor(ferr, opts.scope),
                        });
                        return ferr;
                    },
                };
                if (decl_opt) |decl_val| {
                    var decl = decl_val;
                    defer decl.deinit(allocator);
                    return promptAndInstallDeclaredWeight(allocator, io, opts, &decl, true, diag);
                }
                setDiag(diag, "{s}weight pack '{s}', which is neither installed nor declared in quickpack.yaml; run {f} or pass --model <dir>", .{
                    ctx_prefix,
                    want_name,
                    qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{ "hf://<org>/<repo>", "--name", want_name } }, .{ .id = .install } }),
                });
                return error.ModelPackMissing;
            },
            else => {
                setDiag(diag, "failed to open recipe weight pack '{s}' ({s}): {f}", .{
                    want_name,
                    @errorName(err),
                    qpl.errorHintFor(err, opts.scope),
                });
                return err;
            },
        };
        defer pkg.deinit(allocator);
        const dir_copy = try allocator.dupe(u8, pkg.root_path);
        errdefer allocator.free(dir_copy);
        const name_copy = try allocator.dupe(u8, pkg.name);
        return .{
            .model_dir = dir_copy,
            .package_name = name_copy,
            .from_qpk = true,
        };
    }

    const weights_opt: ?[][]u8 = qpl.listModelWeights(allocator, opts.project_dir) catch |err| switch (err) {
        error.StoreMissing => null,
        else => {
            setDiag(diag, "failed to list .quickpack/weights/ ({s}): {f}", .{ @errorName(err), qpl.errorHintFor(err, opts.scope) });
            return err;
        },
    };
    defer if (weights_opt) |ws| qpl.freeStringSlice(allocator, ws);
    var filtered_weights: std.ArrayListUnmanaged([]u8) = .empty;
    defer filtered_weights.deinit(allocator);
    if (weights_opt) |ws| {
        for (ws) |wname| {
            if (opts.recipe_tokenizer) |tok_name| {
                if (std.mem.eql(u8, wname, tok_name)) continue;
            }
            try filtered_weights.append(allocator, wname);
        }
    }
    const weights: []const []u8 = filtered_weights.items;

    if (weights.len == 0) {
        if (opts.recipe_weight_candidates.len > 0) {
            const budget = quickplan.budgetFromOpen(opts.memory_budget_bytes);

            var any_declared = false;
            var smallest_name: ?[]u8 = null;
            defer if (smallest_name) |n| allocator.free(n);
            var smallest_bytes: u64 = std.math.maxInt(u64);

            for (opts.recipe_weight_candidates) |cand_name| {
                const decl_opt = qpl.findDeclaredWeight(allocator, io, opts.project_dir, opts.engine_package_dir, cand_name, opts.endpoint) catch |ferr| switch (ferr) {
                    error.StoreMissing => null,
                    else => {
                        setDiag(diag, "failed to inspect declared weights for '{s}' ({s}): {f}", .{
                            cand_name,
                            @errorName(ferr),
                            qpl.errorHintFor(ferr, opts.scope),
                        });
                        return ferr;
                    },
                };
                if (decl_opt) |decl_val| {
                    var decl = decl_val;
                    defer decl.deinit(allocator);
                    if (!decl.matches_endpoint) continue;
                    any_declared = true;

                    const fits_budget = if (decl.size_bytes) |sz| blk_fit: {
                        const planned = weightPlannedBytes(sz) orelse break :blk_fit false;
                        if (quickplan.fits(planned, budget)) break :blk_fit true;
                        if (planned < smallest_bytes) {
                            const dup_n = try allocator.dupe(u8, decl.name);
                            if (smallest_name) |old| allocator.free(old);
                            smallest_name = dup_n;
                            smallest_bytes = planned;
                        }
                        break :blk_fit false;
                    } else (budget == null);

                    if (fits_budget) {
                        return promptAndInstallDeclaredWeight(allocator, io, opts, &decl, true, diag);
                    }
                }
            }

            if (any_declared) {
                if (budget) |b| {
                    if (smallest_name) |sname| {
                        var qmsg: quickplan.MessageBuffer = undefined;
                        const over = quickplan.overBudget(.before_open, smallest_bytes, b, &qmsg) orelse "model does not fit the memory budget";
                        if (opts.weight_offer_hint.len > 0) {
                            setDiag(diag, "no weight pack offered by this recipe fits (smallest is '{s}': {s}). {s}", .{ sname, over, opts.weight_offer_hint });
                        } else {
                            setDiag(diag, "no weight pack offered by this recipe fits (smallest is '{s}': {s})", .{ sname, over });
                        }
                        return error.ModelPackMissing;
                    }
                }
            }
        }

        const declared_raw = qpl.listOptionalWeights(allocator, io, opts.project_dir, opts.engine_package_dir, opts.endpoint) catch |err| switch (err) {
            error.StoreMissing => try allocator.alloc(qpl.OptionalWeight, 0),
            else => {
                setDiag(diag, "failed to inspect declared optional weights ({s}): {f}", .{ @errorName(err), qpl.errorHintFor(err, opts.scope) });
                return err;
            },
        };
        defer qpl.freeOptionalWeights(allocator, declared_raw);

        var filtered_declared: std.ArrayListUnmanaged(qpl.OptionalWeight) = .empty;
        defer filtered_declared.deinit(allocator);
        for (declared_raw) |w| {
            if (opts.recipe_tokenizer) |tok_name| {
                if (std.mem.eql(u8, w.name, tok_name)) continue;
            }
            try filtered_declared.append(allocator, w);
        }
        const declared = filtered_declared.items;

        if (declared.len > 0) {
            var list_buf: [1024]u8 = undefined;
            const avail = formatOptionalWeightList(&list_buf, declared);
            const pk = opts.picker orelse {
                setDiag(diag, "no weight packs installed (available optional weights: {s}); run {f} or pass --model <dir>", .{ avail, qpl.commandText(opts.scope, &.{.{ .id = .install, .args = &.{ "--weight", "<name>" } }}) });
                return error.ModelPackMissing;
            };
            if (ttyInstallReady(opts) == null) {
                setDiag(diag, "no weight packs installed (available optional weights: {s}); run {f} or pass --model <dir>", .{ avail, qpl.commandText(opts.scope, &.{.{ .id = .install, .args = &.{ "--weight", "<name>" } }}) });
                return error.ModelPackMissing;
            }
            if (declared.len == 1) {
                return promptAndInstallDeclaredWeight(allocator, io, opts, &declared[0], false, diag);
            }
            const items = try allocator.alloc(qterm.ChoiceItem, declared.len);
            defer allocator.free(items);
            const details = try allocator.alloc([]u8, declared.len);
            var built_details: usize = 0;
            defer {
                for (details[0..built_details]) |d| allocator.free(d);
                allocator.free(details);
            }
            for (declared, 0..) |*w, idx| {
                const sz = w.size orelse "size unknown";
                details[idx] = try std.fmt.allocPrint(allocator, "{s} - {s}", .{ sz, w.source });
                built_details += 1;
                items[idx] = .{
                    .label = w.name,
                    .detail = details[idx],
                    .selectable = true,
                };
            }
            const sections = [_]qterm.ChoiceSection{
                .{ .heading = "Available optional weight packs (not installed)", .items = items },
            };
            // No default on Enter so pressing Enter never triggers a multi-GB download (#1456).
            const picked = try readPick(pk, "Choose a weight pack to install", &sections, null, diag);
            return promptAndInstallDeclaredWeight(allocator, io, opts, &declared[picked.item_index], false, diag);
        }

        if (weights_opt == null) {
            setDiag(diag, "no --model specified and no '.quickpack/' store found; run {f} or pass --model <dir>", .{qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{"hf://<org>/<repo>"} }, .{ .id = .install } })});
        } else {
            setDiag(diag, "no weight packages installed in .quickpack/weights/; run {f} or pass --model <dir>", .{qpl.commandText(opts.scope, &.{ .{ .id = .add, .args = &.{"hf://<org>/<repo>"} }, .{ .id = .install } })});
        }
        return error.ModelPackMissing;
    }

    const chosen: []const u8 = if (weights.len == 1) weights[0] else blk: {
        if (opts.recipe_weight_candidates.len > 0) {
            var matched_cand: ?[]const u8 = null;
            var match_count: usize = 0;
            for (opts.recipe_weight_candidates) |cand| {
                for (weights) |inst| {
                    if (std.mem.eql(u8, inst, cand)) {
                        matched_cand = inst;
                        match_count += 1;
                        break;
                    }
                }
            }
            if (match_count == 1) break :blk matched_cand.?;
        }
        var list_buf: [256]u8 = undefined;
        const found_list = formatPackageList(&list_buf, weights);
        const pk = opts.picker orelse {
            setDiag(diag, "multiple weight packages installed in .quickpack/weights/ ({s}); pass --model <name> or run interactively on a terminal", .{found_list});
            return error.ModelChoiceNeeded;
        };
        if (!pk.is_tty) {
            setDiag(diag, "multiple weight packages installed in .quickpack/weights/ ({s}); pass --model <name> or run interactively on a terminal", .{found_list});
            return error.ModelChoiceNeeded;
        }
        const items = try allocator.alloc(qterm.ChoiceItem, weights.len);
        defer allocator.free(items);
        for (weights, 0..) |name, idx| {
            items[idx] = .{
                .label = name,
                .detail = ".quickpack/weights",
                .selectable = true,
            };
        }
        const sections = [_]qterm.ChoiceSection{
            .{ .heading = "Installed weight packages", .items = items },
        };
        // Picker saves nothing; asks each time (#1455).
        const picked = try readPick(pk, "Choose a weight package", &sections, 0, diag);
        break :blk weights[picked.item_index];
    };

    var pkg = qpl.resolvePackage(allocator, io, opts.project_dir, .weight, chosen) catch |err| {
        setDiag(diag, "failed to open weight package '{s}' ({s}): {f}", .{ chosen, @errorName(err), qpl.errorHintFor(err, opts.scope) });
        return err;
    };
    defer pkg.deinit(allocator);
    const dir_copy = try allocator.dupe(u8, pkg.root_path);
    errdefer allocator.free(dir_copy);
    const name_copy = try allocator.dupe(u8, pkg.name);
    return .{
        .model_dir = dir_copy,
        .package_name = name_copy,
        .from_qpk = true,
    };
}

test "error-path: resolveProjectModel" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "local_weights");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data =
        \\package:
        \\  name: ep-tok
        \\  version: 0.1.0
        \\weights:
        \\  w-pack:
        \\    source: hf://org/w-pack@1111111111111111111111111111111111111111
        \\    optional: true
        \\    endpoints: [cuda]
        \\    size: 20 GiB
        \\  tok-pack:
        \\    source: hf://org/tok-pack@2222222222222222222222222222222222222222
        \\    optional: true
        \\    size: 12 MiB
        \\
        ,
    });
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);
    const proj_dir = try std.fs.path.join(gpa, &.{ root_abs, "proj" });
    defer gpa.free(proj_dir);
    const local_dir = try std.fs.path.join(gpa, &.{ root_abs, "local_weights" });
    defer gpa.free(local_dir);
    const tok_dir_path = try std.fs.path.join(gpa, &.{ proj_dir, ".quickpack/weights/tok-pack" });
    defer gpa.free(tok_dir_path);

    const Installer = struct {
        var target_dir: []const u8 = "";
        fn install(_: Allocator, io_in: std.Io, _: qpl.Scope, _: []const u8, _: []const u8, _: ?[]const u8) anyerror!void {
            try std.Io.Dir.cwd().createDirPath(io_in, target_dir);
        }
        fn qpkVersion(a: Allocator, _: std.Io) anyerror!QpkVersionOutput {
            const exe = try a.dupe(u8, "qpk");
            errdefer a.free(exe);
            return .{ .exe = exe, .answer = try a.dupe(u8, "qpk " ++ QPK_MIN_VERSION ++ "\n") };
        }
    };
    Installer.target_dir = tok_dir_path;

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, pdir: []const u8, ldir: []const u8, tdir: []const u8) !void {
            defer std.Io.Dir.cwd().deleteTree(std.testing.io, tdir) catch {};
            var diag: Diagnostic = .{};
            // 1. Off-TTY combined weight + tokenizer refusal path.
            if (resolveProjectModel(a, std.testing.io, .{
                .scope = .project,
                .project_dir = pdir,
                .recipe_weight = "w-pack",
                .recipe_tokenizer = "tok-pack",
                .recipe_label = "cuda/sm120",
                .endpoint = "cuda",
                .picker = null,
            }, &diag)) |res_val| {
                var res = res_val;
                res.deinit(a);
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ModelPackMissing => {},
                else => return err,
            }

            // 2. TTY tokenizer-only install path via attachRecipeTokenizer + installAndResolvePack.
            var r = std.Io.Reader.fixed("y\n");
            var out_buf: [2048]u8 = undefined;
            var w = std.Io.Writer.fixed(&out_buf);
            var res = try resolveProjectModel(a, std.testing.io, .{
                .scope = .project,
                .project_dir = pdir,
                .model_arg = ldir,
                .recipe_tokenizer = "tok-pack",
                .recipe_label = "cuda/sm120",
                .picker = .{ .reader = &r, .writer = &w, .is_tty = true },
                .install_weight_fn = Installer.install,
                .qpk_version_fn = Installer.qpkVersion,
            }, &diag);
            defer res.deinit(a);
            try std.testing.expectEqualStrings("tok-pack", res.tokenizer_package_name.?);
        }
    }.body, .{ proj_dir, local_dir, tok_dir_path });
    try std.testing.expect(runs >= 2);
}
