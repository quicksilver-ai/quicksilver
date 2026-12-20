// SPDX-License-Identifier: Apache-2.0
//! AST-based rule engine for `src/zigcheck/`.
//!
//! Every rule operates on `std.zig.Ast` after validating UTF-8 / NUL / size (`ZC-BYTES`),
//! `.invalid` tokens + `Ast.parse` errors + `string_literal.parseAlloc` escapes (`ZC-PARSE`),
//! and computed `@field` / `@errorFromInt` sites (`ZC-COMPUTED`).
//!
//! Child traversal goes exclusively through `ast.children`, and `names_only_in_owners`
//! operates exclusively over `ast.collectNameTokens` (complete by construction).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const walk = @import("walk.zig");
const ast = @import("ast.zig");

pub const decodeIdent = ast.decodeIdent;
pub const decodeStringNode = ast.decodeStringNode;

fn ruleTargetDecls(rule: root.Rule) []const []const u8 {
    return switch (rule) {
        .forbid_names_in_decls => |s| s.decls,
        .no_self_after_rmw => |s| s.decls,
        else => &.{},
    };
}

fn rowExtraOwnerCount(row: root.Row) usize {
    return switch (row.rule) {
        .untrusted_git_subcommands => |spec| spec.verify_owners.len + spec.listing_owners.len + spec.clone_owners.len + spec.excluded_sites.len,
        else => 0,
    };
}

fn rowExtraOwnerAt(row: root.Row, idx: usize) root.Site {
    const spec = row.rule.untrusted_git_subcommands;
    var i = idx;
    if (i < spec.verify_owners.len) return spec.verify_owners[i];
    i -= spec.verify_owners.len;
    if (i < spec.listing_owners.len) return spec.listing_owners[i];
    i -= spec.listing_owners.len;
    if (i < spec.clone_owners.len) return spec.clone_owners[i];
    i -= spec.clone_owners.len;
    return spec.excluded_sites[i];
}

pub const StringOccurrence = struct {
    rel_path: []u8,
    line: u32,
    col: u32,
    decl: []u8,
    raw_value: []u8,
    resolved_value: ?[]u8,

    fn deinit(self: *StringOccurrence, allocator: std.mem.Allocator) void {
        allocator.free(self.rel_path);
        allocator.free(self.decl);
        allocator.free(self.raw_value);
        if (self.resolved_value) |rv| allocator.free(rv);
    }
};

pub const ExportedModule = struct {
    mod_name: []u8,
    build_file: []u8,
    decl: []u8,
    root_path: []u8,
    root_line: u32,
    root_col: u32,

    fn deinit(self: *ExportedModule, allocator: std.mem.Allocator) void {
        allocator.free(self.mod_name);
        allocator.free(self.build_file);
        allocator.free(self.decl);
        allocator.free(self.root_path);
    }
};

/// Mutable cross-file state tracking matched scopes, seen owners, seen rule target decls,
/// allowlist hit counts, and cross-file string/import data for `strings_only_in_owners`.
pub const RunState = struct {
    row_file_hits: []usize,
    owner_seen: [][]bool,
    rule_decl_seen: [][]bool,
    extra_owner_seen: [][]bool,
    allow_hits: [][]u32,
    computed_hits: []u32,
    root_dir: ?[]const u8 = null,
    io: ?std.Io = null,
    walked_files: std.StringHashMapUnmanaged(void) = .empty,
    /// Non-test relative `@import("...zig")` edges (used to build `core_closure`).
    relative_imports: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]u8)) = .empty,
    /// All relative `@import("...zig")` edges including `test {}` blocks (used to detect alias roots).
    relative_imports_all: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]u8)) = .empty,
    exported_modules: std.ArrayListUnmanaged(ExportedModule) = .empty,
    owner_dep_modules: []std.StringHashMapUnmanaged(void),
    derived_strings: []std.StringHashMapUnmanaged(void),
    string_occurrences: []std.ArrayListUnmanaged(StringOccurrence),

    pub fn init(
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
    ) !RunState {
        const row_file_hits = try allocator.alloc(usize, rows.len);
        errdefer allocator.free(row_file_hits);
        @memset(row_file_hits, 0);

        const owner_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(owner_seen);
        var init_owners: usize = 0;
        errdefer for (owner_seen[0..init_owners]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            owner_seen[i] = try allocator.alloc(bool, row.owners.len);
            @memset(owner_seen[i], false);
            init_owners += 1;
        }

        const rule_decl_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(rule_decl_seen);
        var init_rule_decls: usize = 0;
        errdefer for (rule_decl_seen[0..init_rule_decls]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            const decls = ruleTargetDecls(row.rule);
            rule_decl_seen[i] = try allocator.alloc(bool, decls.len);
            @memset(rule_decl_seen[i], false);
            init_rule_decls += 1;
        }

        const extra_owner_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(extra_owner_seen);
        var init_extra: usize = 0;
        errdefer for (extra_owner_seen[0..init_extra]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            extra_owner_seen[i] = try allocator.alloc(bool, rowExtraOwnerCount(row));
            @memset(extra_owner_seen[i], false);
            init_extra += 1;
        }

        const allow_hits = try allocator.alloc([]u32, rows.len);
        errdefer allocator.free(allow_hits);
        var init_allows: usize = 0;
        errdefer for (allow_hits[0..init_allows]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            allow_hits[i] = try allocator.alloc(u32, row.allow.len);
            @memset(allow_hits[i], 0);
            init_allows += 1;
        }

        const computed_hits = try allocator.alloc(u32, computed_allow.len);
        errdefer allocator.free(computed_hits);
        @memset(computed_hits, 0);

        const derived_strings = try allocator.alloc(std.StringHashMapUnmanaged(void), rows.len);
        errdefer allocator.free(derived_strings);
        for (derived_strings) |*m| m.* = .empty;

        const owner_dep_modules = try allocator.alloc(std.StringHashMapUnmanaged(void), rows.len);
        errdefer allocator.free(owner_dep_modules);
        for (owner_dep_modules) |*m| m.* = .empty;

        const string_occurrences = try allocator.alloc(std.ArrayListUnmanaged(StringOccurrence), rows.len);
        errdefer allocator.free(string_occurrences);
        for (string_occurrences) |*l| l.* = .empty;

        return .{
            .row_file_hits = row_file_hits,
            .owner_seen = owner_seen,
            .rule_decl_seen = rule_decl_seen,
            .extra_owner_seen = extra_owner_seen,
            .allow_hits = allow_hits,
            .computed_hits = computed_hits,
            .owner_dep_modules = owner_dep_modules,
            .derived_strings = derived_strings,
            .string_occurrences = string_occurrences,
        };
    }

    pub fn deinit(self: *RunState, allocator: std.mem.Allocator) void {
        allocator.free(self.row_file_hits);
        for (self.owner_seen) |s| allocator.free(s);
        allocator.free(self.owner_seen);
        for (self.rule_decl_seen) |s| allocator.free(s);
        allocator.free(self.rule_decl_seen);
        for (self.extra_owner_seen) |s| allocator.free(s);
        allocator.free(self.extra_owner_seen);
        for (self.allow_hits) |s| allocator.free(s);
        allocator.free(self.allow_hits);
        allocator.free(self.computed_hits);
        var wf_it = self.walked_files.keyIterator();
        while (wf_it.next()) |k| allocator.free(k.*);
        self.walked_files.deinit(allocator);
        var ri_it = self.relative_imports.iterator();
        while (ri_it.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            for (entry.value_ptr.items) |p| allocator.free(p);
            entry.value_ptr.deinit(allocator);
        }
        self.relative_imports.deinit(allocator);
        var ria_it = self.relative_imports_all.iterator();
        while (ria_it.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            for (entry.value_ptr.items) |p| allocator.free(p);
            entry.value_ptr.deinit(allocator);
        }
        self.relative_imports_all.deinit(allocator);
        for (self.exported_modules.items) |*em| em.deinit(allocator);
        self.exported_modules.deinit(allocator);
        for (self.owner_dep_modules) |*m| {
            var it = m.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            m.deinit(allocator);
        }
        allocator.free(self.owner_dep_modules);
        for (self.derived_strings) |*m| {
            var it = m.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            m.deinit(allocator);
        }
        allocator.free(self.derived_strings);
        for (self.string_occurrences) |*list| {
            for (list.items) |*occ| occ.deinit(allocator);
            list.deinit(allocator);
        }
        allocator.free(self.string_occurrences);
    }

    fn isKnownRepoFile(self: *const RunState, allocator: std.mem.Allocator, rel_path: []const u8) bool {
        if (self.walked_files.contains(rel_path)) return true;
        const rdir = self.root_dir orelse return false;
        const io_val = self.io orelse return false;
        const full = std.fmt.allocPrint(allocator, "{s}/{s}", .{ rdir, rel_path }) catch return false;
        defer allocator.free(full);
        _ = std.Io.Dir.cwd().statFile(io_val, full, .{ .follow_symlinks = false }) catch return false;
        return true;
    }

    fn consumeAllowInFinalize(
        self: *RunState,
        row_i: usize,
        row: root.Row,
        rel_path: []const u8,
        cur_decl: []const u8,
        hit_name: []const u8,
    ) bool {
        for (row.allow, 0..) |a, ai| {
            if (!siteMatches(rel_path, cur_decl, a.site)) continue;
            if (a.name) |want_name| {
                if (!std.mem.eql(u8, hit_name, want_name)) continue;
            }
            self.allow_hits[row_i][ai] += 1;
            if (self.allow_hits[row_i][ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn evalStringsOnlyInOwners(
        self: *RunState,
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        report: *root.Report,
    ) !void {
        for (rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .strings_only_in_owners => |s| s,
                else => continue,
            };

            if ((spec.derive_suffixes.len > 0 and self.derived_strings[ri].count() == 0) or
                (self.derived_strings[ri].count() == 0 and spec.extra.len == 0))
            {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "row '{s}' owners yielded zero string literals matching derive_suffixes",
                    .{row.id},
                );
                defer allocator.free(msg);
                const owner_path = if (row.owners.len > 0) row.owners[0].path else ".";
                const owner_decl = if (row.owners.len > 0) (row.owners[0].decl orelse "") else "";
                try report.addFinding(allocator, owner_path, 1, 1, "ZC-SCOPE", msg, owner_decl);
                continue;
            }

            var core_closure: std.StringHashMapUnmanaged(void) = .empty;
            defer core_closure.deinit(allocator);
            if (spec.forbid_alias_roots_from) |root_file| {
                var queue: std.ArrayListUnmanaged([]const u8) = .empty;
                defer queue.deinit(allocator);
                try core_closure.put(allocator, root_file, {});
                try queue.append(allocator, root_file);
                var q_idx: usize = 0;
                while (q_idx < queue.items.len) : (q_idx += 1) {
                    const cur = queue.items[q_idx];
                    if (self.relative_imports.get(cur)) |imps| {
                        for (imps.items) |imp_path| {
                            const gop = try core_closure.getOrPut(allocator, imp_path);
                            if (!gop.found_existing) {
                                try queue.append(allocator, imp_path);
                            }
                        }
                    }
                }
            }

            const DepOwner = struct {
                build_file: []const u8,
                decl: []const u8,
                line: u32,
                col: u32,

                fn allows(self_do: @This(), occ: StringOccurrence) bool {
                    if (std.mem.eql(u8, occ.rel_path, self_do.build_file) and
                        std.mem.eql(u8, occ.decl, self_do.decl) and
                        occ.line == self_do.line and
                        occ.col == self_do.col)
                    {
                        return true;
                    }
                    if (!std.mem.eql(u8, std.fs.path.basename(occ.rel_path), "build.zig")) {
                        if (std.mem.lastIndexOfScalar(u8, self_do.build_file, '/')) |slash| {
                            const pkg_prefix = self_do.build_file[0 .. slash + 1];
                            if (std.mem.startsWith(u8, occ.rel_path, pkg_prefix)) return true;
                        }
                    }
                    return false;
                }
            };
            var dep_derived: std.StringHashMapUnmanaged(DepOwner) = .empty;
            defer dep_derived.deinit(allocator);
            if (spec.derive_dep_modules) {
                var dm_it = self.owner_dep_modules[ri].keyIterator();
                while (dm_it.next()) |mod_name_ptr| {
                    const mod_name = mod_name_ptr.*;
                    var matched_provider = false;
                    for (self.exported_modules.items) |em| {
                        if (!std.mem.eql(u8, em.mod_name, mod_name)) continue;
                        matched_provider = true;
                        try dep_derived.put(allocator, em.root_path, .{
                            .build_file = em.build_file,
                            .decl = em.decl,
                            .line = em.root_line,
                            .col = em.root_col,
                        });
                    }
                    if (!matched_provider) {
                        const msg = try std.fmt.allocPrint(
                            allocator,
                            "row '{s}' owner requested dependency module '{s}' with no matching addModule provider",
                            .{ row.id, mod_name },
                        );
                        defer allocator.free(msg);
                        const owner_path = if (row.owners.len > 0) row.owners[0].path else ".";
                        const owner_decl = if (row.owners.len > 0) (row.owners[0].decl orelse "") else "";
                        try report.addFinding(allocator, owner_path, 1, 1, "ZC-SCOPE", msg, owner_decl);
                    }
                }
            }

            for (self.string_occurrences[ri].items) |occ| {
                const has_dir = std.mem.indexOfScalar(u8, occ.rel_path, '/') != null;
                const is_explicit_rel = std.mem.startsWith(u8, occ.raw_value, "./") or
                    std.mem.startsWith(u8, occ.raw_value, "../");
                const is_local_subpkg_file = has_dir and !is_explicit_rel and
                    occ.resolved_value != null and
                    self.isKnownRepoFile(allocator, occ.resolved_value.?);

                var matched_literal: ?[]const u8 = null;
                var matched_dep_owner: ?DepOwner = null;
                if (is_local_subpkg_file) {
                    const rv = occ.resolved_value.?;
                    if (self.derived_strings[ri].contains(rv) or listContains(spec.extra, rv)) {
                        matched_literal = rv;
                    } else if (dep_derived.get(rv)) |do| {
                        if (!do.allows(occ)) {
                            matched_literal = rv;
                            matched_dep_owner = do;
                        }
                    }
                } else {
                    if (self.derived_strings[ri].contains(occ.raw_value) or listContains(spec.extra, occ.raw_value)) {
                        matched_literal = occ.raw_value;
                    } else if (dep_derived.get(occ.raw_value)) |do| {
                        if (!do.allows(occ)) {
                            matched_literal = occ.raw_value;
                            matched_dep_owner = do;
                        }
                    } else if (occ.resolved_value) |rv| {
                        if (self.derived_strings[ri].contains(rv) or listContains(spec.extra, rv)) {
                            matched_literal = rv;
                        } else if (dep_derived.get(rv)) |do| {
                            if (!do.allows(occ)) {
                                matched_literal = rv;
                                matched_dep_owner = do;
                            }
                        }
                    }
                }

                if (matched_literal) |hit| {
                    if (self.consumeAllowInFinalize(ri, row, occ.rel_path, occ.decl, hit)) continue;
                    const msg = if (matched_dep_owner) |do|
                        try std.fmt.allocPrint(
                            allocator,
                            "path literal '{s}' is owned exclusively by package '{s}' ({s})",
                            .{ hit, do.build_file, row.id },
                        )
                    else
                        try std.fmt.allocPrint(
                            allocator,
                            "path literal '{s}' is owned exclusively by {s} owners",
                            .{ hit, row.id },
                        );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, occ.rel_path, occ.line, occ.col, row.id, msg, occ.decl);
                    continue;
                }

                if (spec.forbid_alias_roots_from != null and std.mem.endsWith(u8, occ.raw_value, ".zig")) {
                    const target_path = if (is_local_subpkg_file or is_explicit_rel)
                        (occ.resolved_value orelse occ.raw_value)
                    else if (self.relative_imports_all.contains(occ.raw_value))
                        occ.raw_value
                    else if (occ.resolved_value) |rv|
                        rv
                    else
                        occ.raw_value;

                    if (self.relative_imports_all.contains(target_path)) {
                        var visited: std.StringHashMapUnmanaged(void) = .empty;
                        defer visited.deinit(allocator);
                        var tqueue: std.ArrayListUnmanaged([]const u8) = .empty;
                        defer tqueue.deinit(allocator);
                        try visited.put(allocator, target_path, {});
                        try tqueue.append(allocator, target_path);
                        var alias_target: ?[]const u8 = null;
                        var tq_idx: usize = 0;
                        while (tq_idx < tqueue.items.len and alias_target == null) : (tq_idx += 1) {
                            const cur = tqueue.items[tq_idx];
                            if (self.relative_imports_all.get(cur)) |cur_imps| {
                                for (cur_imps.items) |imp| {
                                    if (core_closure.contains(imp)) {
                                        alias_target = imp;
                                        break;
                                    }
                                    const gop = try visited.getOrPut(allocator, imp);
                                    if (!gop.found_existing) {
                                        try tqueue.append(allocator, imp);
                                    }
                                }
                            }
                        }
                        if (alias_target) |core_imp| {
                            if (self.consumeAllowInFinalize(ri, row, occ.rel_path, occ.decl, target_path)) continue;
                            const msg = try std.fmt.allocPrint(
                                allocator,
                                "module root '{s}' bypasses {s} owner via relative @import of core file '{s}'",
                                .{ target_path, row.id, core_imp },
                            );
                            defer allocator.free(msg);
                            try report.addFinding(allocator, occ.rel_path, occ.line, occ.col, row.id, msg, occ.decl);
                        }
                    }
                }
            }
        }
    }

    /// Evaluates cross-file `strings_only_in_owners` rules, then emits `ZC-SCOPE` for empty scopes,
    /// unseen owners, or unseen rule target decls (preventing `forbid_names_in_decls` and
    /// `no_self_after_rmw` from failing open on renames), and `ZC-STALE` for allowlist entries
    /// whose hit count fell below `count`.
    pub fn finalize(
        self: *RunState,
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
        report: *root.Report,
    ) !void {
        try self.evalStringsOnlyInOwners(allocator, rows, report);
        for (rows, 0..) |row, ri| {
            const scope_path = if (row.scope.len > 0 and row.scope[0].len > 0) row.scope[0] else ".";
            if (self.row_file_hits[ri] == 0) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' scope matched zero files", .{row.id});
                defer allocator.free(msg);
                try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, "");
            }
            for (row.owners, 0..) |owner, oi| {
                if (!self.owner_seen[ri][oi]) {
                    const msg = if (owner.decl) |d|
                        try std.fmt.allocPrint(allocator, "row '{s}' owner declaration '{s}' not found", .{ row.id, d })
                    else
                        try std.fmt.allocPrint(allocator, "row '{s}' owner path not found", .{row.id});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, owner.path, 1, 1, "ZC-SCOPE", msg, owner.decl orelse "");
                }
            }
            for (ruleTargetDecls(row.rule), 0..) |target_decl, di| {
                if (!self.rule_decl_seen[ri][di]) {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "row '{s}' target declaration '{s}' not found",
                        .{ row.id, target_decl },
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, target_decl);
                }
            }
            for (0..rowExtraOwnerCount(row)) |ei| {
                if (!self.extra_owner_seen[ri][ei]) {
                    const owner = rowExtraOwnerAt(row, ei);
                    const msg = if (owner.decl) |d|
                        try std.fmt.allocPrint(allocator, "row '{s}' owner declaration '{s}' not found", .{ row.id, d })
                    else
                        try std.fmt.allocPrint(allocator, "row '{s}' owner path not found", .{row.id});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, owner.path, 1, 1, "ZC-SCOPE", msg, owner.decl orelse "");
                }
            }
            for (row.allow, 0..) |a, ai| {
                if (self.allow_hits[ri][ai] < a.count) {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "row '{s}' allow entry has {d} hit(s), expected {d} (remover: {s})",
                        .{ row.id, self.allow_hits[ri][ai], a.count, a.remover },
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, a.site.path, 1, 1, "ZC-STALE", msg, a.site.decl orelse "");
                }
            }
        }
        for (computed_allow, 0..) |a, ai| {
            if (self.computed_hits[ai] < a.count) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "ZC-COMPUTED allow entry has {d} hit(s), expected {d} (remover: {s})",
                    .{ self.computed_hits[ai], a.count, a.remover },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, a.site.path, 1, 1, "ZC-STALE", msg, a.site.decl orelse "");
            }
        }
    }
};

const AddModuleRoot = struct {
    path: []u8,
    tok: Ast.TokenIndex,
};

fn extractAddModuleRoot(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    opts_node: Ast.Node.Index,
) !?AddModuleRoot {
    const unwrapped = ast.unwrapNameExpr(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse return null;
    for (si.ast.fields) |val_node| {
        const val_first = tree.firstToken(val_node);
        if (val_first < 2) continue;
        if (tree.tokenTag(val_first - 1) != .equal) continue;
        const field_tok = val_first - 2;
        if (tree.tokenTag(field_tok) != .identifier) continue;
        const field_name = try ast.decodeIdent(allocator, tree.tokenSlice(field_tok));
        defer allocator.free(field_name);
        if (!std.mem.eql(u8, field_name, "root_source_file")) continue;
        const rhs = ast.unwrapNameExpr(tree, val_node);
        var cbuf: [1]Ast.Node.Index = undefined;
        const str_node = if (tree.fullCall(&cbuf, rhs)) |call| blk: {
            if (call.ast.params.len < 1) return null;
            break :blk ast.unwrapNameExpr(tree, call.ast.params[0]);
        } else rhs;
        if (try ast.decodeStringNode(allocator, tree, str_node)) |decoded| {
            return .{
                .path = decoded,
                .tok = tree.nodeMainToken(str_node),
            };
        }
        return null;
    }
    return null;
}

fn isTestFilePath(rel_path: []const u8) bool {
    const base = if (std.mem.lastIndexOfScalar(u8, rel_path, '/')) |idx| rel_path[idx + 1 ..] else rel_path;
    return base.len >= 9 and std.ascii.eqlIgnoreCase(base[base.len - 9 ..], "_test.zig");
}

fn pathInScope(rel_path: []const u8, scope: []const []const u8) bool {
    for (scope) |prefix| {
        if (prefix.len == 0) return true;
        if (std.mem.eql(u8, rel_path, prefix)) return true;
        if (std.mem.endsWith(u8, prefix, "/")) {
            if (std.mem.startsWith(u8, rel_path, prefix)) return true;
        } else if (std.mem.startsWith(u8, rel_path, prefix) and rel_path.len > prefix.len and rel_path[prefix.len] == '/') {
            return true;
        }
    }
    return false;
}

/// Exact single-file match (F7): a `Site.path` always names one file, never a folder prefix.
fn sitePathMatches(rel_path: []const u8, site_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, site_path);
}

fn declMatches(cur_decl: []const u8, target_decl: []const u8) bool {
    if (std.mem.eql(u8, cur_decl, target_decl)) return true;
    if (target_decl.len > 0 and std.mem.startsWith(u8, cur_decl, target_decl) and
        cur_decl.len > target_decl.len and cur_decl[target_decl.len] == '.')
    {
        return true;
    }
    return false;
}

fn siteMatches(rel_path: []const u8, cur_decl: []const u8, site: root.Site) bool {
    if (!sitePathMatches(rel_path, site.path)) return false;
    if (site.decl) |d| return declMatches(cur_decl, d);
    return true;
}

fn listContains(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn endsWithAny(value: []const u8, suffixes: []const []const u8) bool {
    for (suffixes) |sfx| {
        if (std.mem.endsWith(u8, value, sfx)) return true;
    }
    return false;
}

/// Resolves a relative POSIX path `literal` against `dirname(file_rel_path)`.
/// Returns `null` if `literal` is empty, absolute (`/`), or escapes above repo root via `..`.
pub fn resolveRepoRelPath(allocator: std.mem.Allocator, file_rel_path: []const u8, literal: []const u8) !?[]u8 {
    if (literal.len == 0 or literal[0] == '/') return null;
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer segs.deinit(allocator);

    if (std.mem.lastIndexOfScalar(u8, file_rel_path, '/')) |slash| {
        var dir_it = std.mem.splitScalar(u8, file_rel_path[0..slash], '/');
        while (dir_it.next()) |seg| {
            if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
            try segs.append(allocator, seg);
        }
    }

    var it = std.mem.splitScalar(u8, literal, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segs.items.len == 0) return null;
            _ = segs.pop();
            continue;
        }
        try segs.append(allocator, seg);
    }

    if (segs.items.len == 0) return null;
    return try std.mem.join(allocator, "/", segs.items);
}

fn positionInList(list: []const ast.Position, pos: ast.Position) bool {
    for (list) |p| {
        if (p == pos) return true;
    }
    return false;
}

fn matchersMatch(matchers: []const root.NameMatcher, name: []const u8) bool {
    for (matchers) |m| {
        if (m.matches(name)) return true;
    }
    return false;
}

fn lineColFromOffset(bytes: []const u8, offset: usize) struct { line: u32, col: u32 } {
    var line: u32 = 1;
    var col: u32 = 1;
    const lim = @min(offset, bytes.len);
    for (bytes[0..lim]) |ch| {
        if (ch == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    return .{ .line = line, .col = col };
}

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{ .line = @intCast(loc.line + 1), .col = @intCast(loc.column + 1) };
}

fn isContainerDeclTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => true,
        else => false,
    };
}

const Walker = struct {
    const FrameAction = struct {
        pop_decl: bool = false,
        restore_in_test: ?bool = null,
        is_container_members: bool = false,
        container_arg: ?Ast.Node.Index = null,
    };

    const TypeAliasDecl = struct {
        name: []const u8,
        rhs: Ast.Node.Index,
    };

    const PubFnDecl = struct {
        proto_node: Ast.Node.Index,
        body_node: ?Ast.Node.Index,
        name_tok: Ast.TokenIndex,
        fn_name: []const u8,
        decl_path: []const u8,
        is_file_scope: bool,
        in_test: bool,
    };

    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    is_test_file: bool,
    tree: *const Ast,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
    has_builtin_rule: bool = false,
    has_name_rule: bool = false,
    has_position_rule: bool = false,
    has_fn_requires_rule: bool = false,
    has_no_self_after_rmw_rule: bool = false,
    has_untrusted_git_rule: bool = false,
    has_string_rule: bool = false,
    has_alias_root_rule: bool = false,
    has_dep_module_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    frame_stack: std.ArrayListUnmanaged(FrameAction) = .empty,
    in_test: bool = false,
    // Per-token context tables populated when `has_name_rule or has_untrusted_git_rule`.
    decl_names: std.ArrayListUnmanaged([]const u8) = .empty,
    tok_decl_id: []u32 = &.{},
    tok_in_test: []bool = &.{},
    // Collected for `fn_requires` when `has_fn_requires_rule == true`.
    type_aliases: std.ArrayListUnmanaged(TypeAliasDecl) = .empty,
    pub_fns: std.ArrayListUnmanaged(PubFnDecl) = .empty,
    // Collected for `no_self_after_rmw` when `has_no_self_after_rmw_rule == true`.
    all_fns: std.ArrayListUnmanaged(PubFnDecl) = .empty,

    fn initTokenTables(self: *Walker) !void {
        if (!self.has_name_rule and !self.has_untrusted_git_rule) return;
        try self.decl_names.append(self.scratch, "");
        self.tok_decl_id = try self.scratch.alloc(u32, self.tree.tokens.len);
        @memset(self.tok_decl_id, 0);
        self.tok_in_test = try self.scratch.alloc(bool, self.tree.tokens.len);
        @memset(self.tok_in_test, false);
    }

    fn deinit(self: *Walker) void {
        self.decl_stack.deinit(self.scratch);
        self.frame_stack.deinit(self.scratch);
        self.decl_names.deinit(self.scratch);
        self.type_aliases.deinit(self.scratch);
        self.pub_fns.deinit(self.scratch);
        self.all_fns.deinit(self.scratch);
    }

    fn currentDeclAlloc(self: *const Walker) ![]u8 {
        if (self.decl_stack.items.len == 0) return self.allocator.dupe(u8, "");
        return std.mem.join(self.allocator, ".", self.decl_stack.items);
    }

    fn stampTokenSpan(self: *Walker, node: Ast.Node.Index, mark_test: bool, mark_decl: bool) !void {
        if ((!self.has_name_rule and !self.has_untrusted_git_rule) or self.tree.tokens.len == 0) return;
        const first: usize = @intCast(self.tree.firstToken(node));
        const last_raw: usize = @intCast(self.tree.lastToken(node));
        if (first >= self.tree.tokens.len) return;
        const end = @min(last_raw + 1, self.tree.tokens.len);
        if (first >= end) return;

        if (mark_test) {
            @memset(self.tok_in_test[first..end], true);
        }
        if (mark_decl) {
            const joined = if (self.decl_stack.items.len == 0)
                ""
            else
                try std.mem.join(self.scratch, ".", self.decl_stack.items);
            const id: u32 = @intCast(self.decl_names.items.len);
            try self.decl_names.append(self.scratch, joined);
            @memset(self.tok_decl_id[first..end], id);
        }
    }

    fn pushDecl(self: *Walker, name: []const u8, node: Ast.Node.Index) !void {
        const copy = try self.scratch.dupe(u8, name);
        try self.decl_stack.append(self.scratch, copy);
        if (self.has_decl_owners) try self.markOwnersSeen();
        try self.stampTokenSpan(node, false, true);
    }

    fn popDecl(self: *Walker) void {
        _ = self.decl_stack.pop();
    }

    fn markOwnersSeen(self: *Walker) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        for (self.rows, 0..) |row, ri| {
            for (row.owners, 0..) |owner, oi| {
                if (self.state.owner_seen[ri][oi]) continue;
                if (owner.decl) |d| {
                    if (sitePathMatches(self.rel_path, owner.path) and std.mem.eql(u8, cur_decl, d)) {
                        self.state.owner_seen[ri][oi] = true;
                    }
                } else if (sitePathMatches(self.rel_path, owner.path)) {
                    self.state.owner_seen[ri][oi] = true;
                }
            }
            if (self.rowActiveHere(ri, self.in_test)) {
                switch (row.rule) {
                    .forbid_names_in_decls => |spec| {
                        for (spec.decls, 0..) |d, di| {
                            if (!self.state.rule_decl_seen[ri][di] and std.mem.eql(u8, cur_decl, d)) {
                                self.state.rule_decl_seen[ri][di] = true;
                            }
                        }
                    },
                    else => {},
                }
            }
            for (0..rowExtraOwnerCount(row)) |ei| {
                if (self.state.extra_owner_seen[ri][ei]) continue;
                const owner = rowExtraOwnerAt(row, ei);
                if (owner.decl) |d| {
                    if (sitePathMatches(self.rel_path, owner.path) and std.mem.eql(u8, cur_decl, d)) {
                        self.state.extra_owner_seen[ri][ei] = true;
                    }
                } else if (sitePathMatches(self.rel_path, owner.path)) {
                    self.state.extra_owner_seen[ri][ei] = true;
                }
            }
        }
    }

    fn rowActiveHere(self: *const Walker, row_i: usize, in_test: bool) bool {
        const row = self.rows[row_i];
        if (!pathInScope(self.rel_path, row.scope)) return false;
        if (!row.include_tests and (self.is_test_file or in_test)) return false;
        return true;
    }

    fn isOwnedHere(self: *const Walker, row: root.Row, cur_decl: []const u8) bool {
        for (row.owners) |owner| {
            if (siteMatches(self.rel_path, cur_decl, owner)) return true;
        }
        return false;
    }

    fn consumeAllow(self: *Walker, row_i: usize, cur_decl: []const u8, hit_name: ?[]const u8) bool {
        const row = self.rows[row_i];
        for (row.allow, 0..) |a, ai| {
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            if (a.name) |want_name| {
                const got = hit_name orelse continue;
                if (!std.mem.eql(u8, got, want_name)) continue;
            }
            self.state.allow_hits[row_i][ai] += 1;
            if (self.state.allow_hits[row_i][ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn consumeComputedAllow(self: *Walker, cur_decl: []const u8, builtin_name: []const u8) bool {
        for (self.computed_allow, 0..) |a, ai| {
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            if (a.name) |want_name| {
                if (!std.mem.eql(u8, builtin_name, want_name)) continue;
            }
            self.state.computed_hits[ai] += 1;
            if (self.state.computed_hits[ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn emitRowHitAtDecl(
        self: *Walker,
        row_i: usize,
        tok: Ast.TokenIndex,
        cur_decl: []const u8,
        hit_name: ?[]const u8,
        msg: []const u8,
    ) !void {
        if (self.isOwnedHere(self.rows[row_i], cur_decl)) return;
        if (self.consumeAllow(row_i, cur_decl, hit_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.rows[row_i].id, msg, cur_decl);
    }

    fn emitRowHit(
        self: *Walker,
        row_i: usize,
        tok: Ast.TokenIndex,
        hit_name: ?[]const u8,
        msg: []const u8,
    ) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        try self.emitRowHitAtDecl(row_i, tok, cur_decl, hit_name, msg);
    }

    fn emitComputedHit(self: *Walker, tok: Ast.TokenIndex, builtin_name: []const u8, msg: []const u8) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        if (self.consumeComputedAllow(cur_decl, builtin_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, "ZC-COMPUTED", msg, cur_decl);
    }

    pub fn enter(self: *Walker, node: Ast.Node.Index) !bool {
        const tree = self.tree;
        const tag = tree.nodeTag(node);
        const main_tok = tree.nodeMainToken(node);

        const container_scope = if (self.frame_stack.items.len == 0)
            true
        else blk: {
            const parent = self.frame_stack.items[self.frame_stack.items.len - 1];
            break :blk parent.is_container_members and
                (parent.container_arg == null or parent.container_arg.? != node);
        };

        var action: FrameAction = .{};

        switch (tag) {
            .root => {
                action.is_container_members = true;
            },
            .test_decl => {
                const pair = tree.nodeData(node).opt_token_and_node;
                action.restore_in_test = self.in_test;
                self.in_test = true;
                try self.stampTokenSpan(node, true, false);

                if (pair[0].unwrap()) |name_tok| {
                    const raw = tree.tokenSlice(name_tok);
                    if (tree.tokenTag(name_tok) == .string_literal) {
                        const decoded = try std.zig.string_literal.parseAlloc(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label, node);
                    } else {
                        const decoded = try ast.decodeIdent(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label, node);
                    }
                } else {
                    try self.pushDecl("test", node);
                }
                action.pop_decl = true;
            },
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(node).?;
                const name_tok = vd.ast.mut_token + 1;
                const var_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(name_tok));
                defer self.allocator.free(var_name);

                const init_is_container = if (vd.ast.init_node.unwrap()) |init_n|
                    isContainerDeclTag(tree.nodeTag(init_n))
                else
                    false;

                if (self.has_fn_requires_rule and container_scope and !self.in_test and
                    tree.tokenTag(vd.ast.mut_token) == .keyword_const)
                {
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        if (!init_is_container) {
                            const alias_copy = try self.scratch.dupe(u8, var_name);
                            try self.type_aliases.append(self.scratch, .{ .name = alias_copy, .rhs = init_n });
                        }
                    }
                }

                if (container_scope or init_is_container) {
                    try self.pushDecl(var_name, node);
                    action.pop_decl = true;
                }
            },
            .fn_decl => {
                const pair = tree.nodeData(node).node_and_node;
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, pair[0]).?;
                const is_file_scope = self.decl_stack.items.len == 0;
                if (fp.name_token) |ntok| {
                    const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    try self.pushDecl(fn_name, node);
                    action.pop_decl = true;

                    if (self.has_fn_requires_rule and fp.visib_token != null and
                        tree.tokenTag(fp.visib_token.?) == .keyword_pub)
                    {
                        const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                        try self.pub_fns.append(self.scratch, .{
                            .proto_node = pair[0],
                            .body_node = pair[1],
                            .name_tok = ntok,
                            .fn_name = try self.scratch.dupe(u8, fn_name),
                            .decl_path = decl_path,
                            .is_file_scope = is_file_scope,
                            .in_test = self.in_test,
                        });
                    }
                    if (self.has_no_self_after_rmw_rule) {
                        const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                        try self.all_fns.append(self.scratch, .{
                            .proto_node = pair[0],
                            .body_node = pair[1],
                            .name_tok = ntok,
                            .fn_name = try self.scratch.dupe(u8, fn_name),
                            .decl_path = decl_path,
                            .is_file_scope = is_file_scope,
                            .in_test = self.in_test,
                        });
                    }
                }
            },
            .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, node).?;
                const is_file_scope = self.decl_stack.items.len == 0;
                if (fp.name_token) |ntok| {
                    if (container_scope) {
                        const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                        defer self.allocator.free(fn_name);
                        try self.pushDecl(fn_name, node);
                        action.pop_decl = true;

                        if (self.has_fn_requires_rule and fp.visib_token != null and
                            tree.tokenTag(fp.visib_token.?) == .keyword_pub)
                        {
                            const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                            try self.pub_fns.append(self.scratch, .{
                                .proto_node = node,
                                .body_node = null,
                                .name_tok = ntok,
                                .fn_name = try self.scratch.dupe(u8, fn_name),
                                .decl_path = decl_path,
                                .is_file_scope = is_file_scope,
                                .in_test = self.in_test,
                            });
                        }
                    }
                }
            },
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            .tagged_union,
            .tagged_union_trailing,
            .tagged_union_two,
            .tagged_union_two_trailing,
            .tagged_union_enum_tag,
            .tagged_union_enum_tag_trailing,
            => {
                action.is_container_members = true;
                action.container_arg = ast.containerArg(tree, node);
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = tree.tokenSlice(main_tok);
                var pbuf: [2]Ast.Node.Index = undefined;
                const params = tree.builtinCallParams(&pbuf, node) orelse &.{};

                // 1. `no_builtin` rule check.
                if (self.has_builtin_rule) {
                    for (self.rows, 0..) |row, ri| {
                        if (!self.rowActiveHere(ri, self.in_test)) continue;
                        switch (row.rule) {
                            .no_builtin => |list| {
                                if (listContains(list, bname)) {
                                    const msg = try std.fmt.allocPrint(self.allocator, "forbidden builtin '{s}'", .{bname});
                                    defer self.allocator.free(msg);
                                    try self.emitRowHit(ri, main_tok, bname, msg);
                                }
                            },
                            .names_only_in_owners, .no_binop_on_field, .fn_requires, .forbid_names_in_decls, .no_self_after_rmw, .untrusted_git_subcommands, .strings_only_in_owners => {},
                        }
                    }
                }

                // 1b. Collect relative `@import("...zig")` edges for `strings_only_in_owners.forbid_alias_roots_from`.
                // Non-test edges expand `core_closure` from `forbid_alias_roots_from`; all edges
                // (including `test {}` blocks) check whether a candidate module root aliases core.
                if (self.has_alias_root_rule and std.mem.eql(u8, bname, "@import") and params.len >= 1) {
                    const imp_node = ast.unwrapNameExpr(tree, params[0]);
                    if (try ast.decodeStringNode(self.allocator, tree, imp_node)) |imp_str| {
                        defer self.allocator.free(imp_str);
                        if (std.mem.endsWith(u8, imp_str, ".zig")) {
                            if (try resolveRepoRelPath(self.allocator, self.rel_path, imp_str)) |resolved| {
                                errdefer self.allocator.free(resolved);
                                const gop_all = try self.state.relative_imports_all.getOrPut(self.allocator, self.rel_path);
                                if (!gop_all.found_existing) {
                                    gop_all.key_ptr.* = try self.allocator.dupe(u8, self.rel_path);
                                    gop_all.value_ptr.* = .empty;
                                }
                                try gop_all.value_ptr.append(self.allocator, resolved);
                                if (!self.in_test) {
                                    const resolved_copy = try self.allocator.dupe(u8, resolved);
                                    errdefer self.allocator.free(resolved_copy);
                                    const gop = try self.state.relative_imports.getOrPut(self.allocator, self.rel_path);
                                    if (!gop.found_existing) {
                                        gop.key_ptr.* = try self.allocator.dupe(u8, self.rel_path);
                                        gop.value_ptr.* = .empty;
                                    }
                                    try gop.value_ptr.append(self.allocator, resolved_copy);
                                }
                            }
                        }
                    }
                }

                // 2. Non-literal argument in any builtin name position (or `@errorFromInt`) -> ZC-COMPUTED.
                // Uses `ast.builtinNamePosition` (exhaustive over `std.zig.BuiltinFn.Tag`) and the
                // same `ast.unwrapNameExpr` helper as `ast.collectNameTokens`.
                switch (ast.builtinNamePosition(bname)) {
                    .none => {},
                    .always => {
                        const msg = try std.fmt.allocPrint(self.allocator, "computed {s} is forbidden without allow entry", .{bname});
                        defer self.allocator.free(msg);
                        try self.emitComputedHit(main_tok, bname, msg);
                    },
                    .arg => |arg_idx| {
                        if (arg_idx < params.len) {
                            const name_node = ast.unwrapNameExpr(tree, params[arg_idx]);
                            if (try ast.decodeStringNode(self.allocator, tree, name_node)) |decoded| {
                                self.allocator.free(decoded);
                            } else {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} name is forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                    .options_name => |arg_idx| {
                        if (arg_idx < params.len) {
                            if (!try ast.optionsNameIsLiteral(self.allocator, tree, params[arg_idx])) {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} name is forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                    .name_slice_arg => |arg_idx| {
                        if (arg_idx < params.len) {
                            if (!try ast.nameSliceIsAllLiteral(self.allocator, tree, params[arg_idx])) {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} field names are forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                if (self.has_dep_module_rule) {
                    var cbuf: [1]Ast.Node.Index = undefined;
                    if (tree.fullCall(&cbuf, node)) |call| {
                        if (tree.nodeTag(call.ast.fn_expr) == .field_access) {
                            const rhs_tok = tree.nodeData(call.ast.fn_expr).node_and_token[1];
                            const method_name = tree.tokenSlice(rhs_tok);
                            if (std.mem.eql(u8, method_name, "addModule") and call.ast.params.len >= 2) {
                                const name_node = ast.unwrapNameExpr(tree, call.ast.params[0]);
                                if (try ast.decodeStringNode(self.allocator, tree, name_node)) |mod_name| {
                                    errdefer self.allocator.free(mod_name);
                                    if (try extractAddModuleRoot(self.allocator, tree, call.ast.params[1])) |root_hit| {
                                        defer self.allocator.free(root_hit.path);
                                        const resolved_root = if (std.mem.indexOfScalar(u8, self.rel_path, '/') != null)
                                            (try resolveRepoRelPath(self.allocator, self.rel_path, root_hit.path)) orelse try self.allocator.dupe(u8, root_hit.path)
                                        else
                                            try self.allocator.dupe(u8, root_hit.path);
                                        errdefer self.allocator.free(resolved_root);
                                        const build_copy = try self.allocator.dupe(u8, self.rel_path);
                                        errdefer self.allocator.free(build_copy);
                                        const decl_copy = try self.currentDeclAlloc();
                                        errdefer self.allocator.free(decl_copy);
                                        const rlc = tokenLineCol(tree, root_hit.tok);
                                        try self.state.exported_modules.append(self.allocator, .{
                                            .mod_name = mod_name,
                                            .build_file = build_copy,
                                            .decl = decl_copy,
                                            .root_path = resolved_root,
                                            .root_line = rlc.line,
                                            .root_col = rlc.col,
                                        });
                                    } else {
                                        self.allocator.free(mod_name);
                                    }
                                }
                            } else if (std.mem.eql(u8, method_name, "module") and call.ast.params.len >= 1) {
                                const name_node = ast.unwrapNameExpr(tree, call.ast.params[0]);
                                if (try ast.decodeStringNode(self.allocator, tree, name_node)) |mod_name| {
                                    defer self.allocator.free(mod_name);
                                    const cur_decl = try self.currentDeclAlloc();
                                    defer self.allocator.free(cur_decl);
                                    for (self.rows, 0..) |row, ri| {
                                        const spec = switch (row.rule) {
                                            .strings_only_in_owners => |s| s,
                                            else => continue,
                                        };
                                        if (!spec.derive_dep_modules) continue;
                                        if (!self.isOwnedHere(row, cur_decl)) continue;
                                        const gop = try self.state.owner_dep_modules[ri].getOrPut(self.allocator, mod_name);
                                        if (!gop.found_existing) {
                                            gop.key_ptr.* = try self.allocator.dupe(u8, mod_name);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            .string_literal, .multiline_string_literal => {
                if (self.has_string_rule) {
                    if (try ast.decodeStringNode(self.allocator, tree, node)) |decoded| {
                        defer self.allocator.free(decoded);
                        const cur_decl = try self.currentDeclAlloc();
                        defer self.allocator.free(cur_decl);
                        const lc = tokenLineCol(tree, main_tok);
                        for (self.rows, 0..) |row, ri| {
                            const spec = switch (row.rule) {
                                .strings_only_in_owners => |s| s,
                                else => continue,
                            };
                            if (self.isOwnedHere(row, cur_decl)) {
                                if (endsWithAny(decoded, spec.derive_suffixes)) {
                                    const canonical = if (std.mem.indexOfScalar(u8, self.rel_path, '/') != null)
                                        (try resolveRepoRelPath(self.allocator, self.rel_path, decoded)) orelse try self.allocator.dupe(u8, decoded)
                                    else
                                        try self.allocator.dupe(u8, decoded);
                                    errdefer self.allocator.free(canonical);
                                    const gop = try self.state.derived_strings[ri].getOrPut(self.allocator, canonical);
                                    if (gop.found_existing) {
                                        self.allocator.free(canonical);
                                    } else {
                                        gop.key_ptr.* = canonical;
                                    }
                                }
                                continue;
                            }
                            if (!self.rowActiveHere(ri, self.in_test)) continue;
                            const track = endsWithAny(decoded, spec.derive_suffixes) or
                                listContains(spec.extra, decoded) or
                                (spec.forbid_alias_roots_from != null and std.mem.endsWith(u8, decoded, ".zig"));
                            if (!track) continue;

                            const rel_copy = try self.allocator.dupe(u8, self.rel_path);
                            errdefer self.allocator.free(rel_copy);
                            const decl_copy = try self.allocator.dupe(u8, cur_decl);
                            errdefer self.allocator.free(decl_copy);
                            const raw_copy = try self.allocator.dupe(u8, decoded);
                            errdefer self.allocator.free(raw_copy);
                            const resolved = try resolveRepoRelPath(self.allocator, self.rel_path, decoded);
                            errdefer if (resolved) |rv| self.allocator.free(rv);
                            try self.state.string_occurrences[ri].append(self.allocator, .{
                                .rel_path = rel_copy,
                                .line = lc.line,
                                .col = lc.col,
                                .decl = decl_copy,
                                .raw_value = raw_copy,
                                .resolved_value = resolved,
                            });
                        }
                    }
                }
            },
            else => {},
        }

        try self.frame_stack.append(self.scratch, action);
        return true;
    }

    pub fn exit(self: *Walker, _: Ast.Node.Index) !void {
        const action = self.frame_stack.pop().?;
        if (action.pop_decl) self.popDecl();
        if (action.restore_in_test) |prev| self.in_test = prev;
    }

    fn evalNameRules(self: *Walker) !void {
        if (!self.has_name_rule) return;
        var tokens = try ast.collectNameTokens(self.scratch, self.tree);
        defer tokens.deinit(self.scratch);

        var pm_opt: ?ast.ParentMap = if (self.has_position_rule)
            try ast.buildParents(self.scratch, self.tree)
        else
            null;
        defer if (pm_opt) |*pm| pm.deinit(self.scratch);

        for (tokens.items) |nt| {
            const tok_idx: usize = @intCast(nt.tok);
            const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
            const cur_decl = if (tok_idx < self.tok_decl_id.len)
                self.decl_names.items[self.tok_decl_id[tok_idx]]
            else
                "";

            for (self.rows, 0..) |row, ri| {
                if (!self.rowActiveHere(ri, in_test)) continue;
                switch (row.rule) {
                    .names_only_in_owners => |spec| {
                        if (matchersMatch(spec.names, nt.name) and !matchersMatch(spec.exclude, nt.name)) {
                            const msg = try std.fmt.allocPrint(self.allocator, "forbidden name '{s}' outside owner", .{nt.name});
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                        }
                    },
                    .no_binop_on_field => |spec| {
                        if (listContains(spec.fields, nt.name)) {
                            const pos = ast.tokenPosition(self.tree, &pm_opt.?, nt.tok);
                            if (!positionInList(spec.passing_positions, pos)) {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden field '{s}' in non-passing position '{s}'",
                                    .{ nt.name, @tagName(pos) },
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                            }
                        }
                    },
                    .forbid_names_in_decls => |spec| {
                        var in_target_decl = false;
                        for (spec.decls) |target_decl| {
                            if (declMatches(cur_decl, target_decl)) {
                                in_target_decl = true;
                                break;
                            }
                        }
                        if (in_target_decl and matchersMatch(spec.names, nt.name)) {
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "forbidden name '{s}' inside restricted declaration '{s}'",
                                .{ nt.name, cur_decl },
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                        }
                    },
                    .no_builtin, .fn_requires, .no_self_after_rmw, .untrusted_git_subcommands, .strings_only_in_owners => {},
                }
            }
        }
    }

    fn evalNoSelfAfterRmwRules(self: *Walker) !void {
        if (!self.has_no_self_after_rmw_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .no_self_after_rmw => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (!row.include_tests and self.is_test_file) continue;

            for (self.all_fns.items) |f| {
                if (!row.include_tests and f.in_test) continue;
                const matched_idx: ?usize = for (spec.decls, 0..) |d, di| {
                    if (std.mem.eql(u8, f.decl_path, d)) break di;
                } else null;
                const di = matched_idx orelse continue;
                const body = f.body_node orelse continue;
                self.state.rule_decl_seen[ri][di] = true;

                var sbuf: [2]Ast.Node.Index = undefined;
                const stmts = self.tree.blockStatements(&sbuf, body) orelse continue;

                var rmw_idx: ?usize = null;
                for (stmts, 0..) |stmt, si| {
                    if (subtreeContainsMethodAccess(self.tree, stmt, spec.rmw_method)) {
                        rmw_idx = si;
                        break;
                    }
                }
                const rmw_si = rmw_idx orelse {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "release function '{s}' missing atomic RMW '{s}'",
                        .{ f.decl_path, spec.rmw_method },
                    );
                    defer self.allocator.free(msg);
                    try self.emitRowHitAtDecl(ri, f.name_tok, f.decl_path, spec.rmw_method, msg);
                    continue;
                };

                // Pre-RMW tightening: forbid `defer`/`errdefer` capturing `self` (which would run
                // after the RMW!) and forbid aliasing `self` (`const h = self`).
                for (stmts[0..rmw_si]) |pre_stmt| {
                    const tag = self.tree.nodeTag(pre_stmt);
                    if (tag == .@"defer" or tag == .@"errdefer") {
                        if (findFirstIdentInSubtree(self.tree, pre_stmt, spec.receiver)) |bad_tok| {
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "forbidden defer/errdefer referencing '{s}' before release RMW",
                                .{spec.receiver},
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                        }
                    } else if (self.tree.fullVarDecl(pre_stmt)) |vd| {
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            if (self.tree.nodeTag(init_n) == .identifier and
                                std.mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(init_n)), spec.receiver))
                            {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden alias of '{s}' before release RMW",
                                    .{spec.receiver},
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, self.tree.nodeMainToken(init_n), f.decl_path, spec.receiver, msg);
                            }
                        }
                    }
                }

                const start_after = rmw_si + 1;

                for (stmts[start_after..]) |stmt| {
                    if (self.tree.fullIf(stmt)) |full_if| {
                        if (isDropGuardCondition(self.tree, full_if.ast.cond_expr, spec.drop_guard_var)) {
                            // Sole-drop branch (`if (prev_refs == 1) { ... }`): allow `then_expr`
                            // ONLY up to the `drop_fn` call (nothing may touch `self` after `drop_fn`
                            // frees the Hold!), and still forbid `self` in `cond_expr` / `else_expr`.
                            if (findFirstIdentInSubtree(self.tree, full_if.ast.cond_expr, spec.receiver)) |bad_tok| {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden '{s}' access in post-RMW condition",
                                    .{spec.receiver},
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                            }
                            var drop_sbuf: [2]Ast.Node.Index = undefined;
                            if (self.tree.blockStatements(&drop_sbuf, full_if.ast.then_expr)) |then_stmts| {
                                var saw_drop = false;
                                for (then_stmts) |ts| {
                                    if (saw_drop) {
                                        if (findFirstIdentInSubtree(self.tree, ts, spec.receiver)) |bad_tok| {
                                            const msg = try std.fmt.allocPrint(
                                                self.allocator,
                                                "forbidden '{s}' access after drop_fn inside sole-drop branch",
                                                .{spec.receiver},
                                            );
                                            defer self.allocator.free(msg);
                                            try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                                        }
                                    } else if (subtreeContainsMethodAccess(self.tree, ts, "drop_fn")) {
                                        saw_drop = true;
                                    }
                                }
                            }
                            if (full_if.ast.else_expr.unwrap()) |else_node| {
                                if (findFirstIdentInSubtree(self.tree, else_node, spec.receiver)) |bad_tok| {
                                    const msg = try std.fmt.allocPrint(
                                        self.allocator,
                                        "forbidden '{s}' access in post-RMW else branch",
                                        .{spec.receiver},
                                    );
                                    defer self.allocator.free(msg);
                                    try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                                }
                            }
                            continue;
                        }
                    }

                    if (findFirstIdentInSubtree(self.tree, stmt, spec.receiver)) |bad_tok| {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "forbidden '{s}' access after release RMW outside '{s} == 1' drop branch",
                            .{ spec.receiver, spec.drop_guard_var },
                        );
                        defer self.allocator.free(msg);
                        try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                    }
                }
            }
        }
    }

    fn evalFnRequiresRules(self: *Walker) !void {
        if (!self.has_fn_requires_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .fn_requires => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (!row.include_tests and self.is_test_file) continue;

            // Fixed-point same-file alias closure starting from `spec.param_type`.
            var known_names: std.ArrayListUnmanaged([]const u8) = .empty;
            defer known_names.deinit(self.scratch);
            try known_names.append(self.scratch, spec.param_type);

            var changed = true;
            while (changed) {
                changed = false;
                for (self.type_aliases.items) |ta| {
                    if (listContains(known_names.items, ta.name)) continue;
                    if (try subtreeMentionsAnyName(self.scratch, self.tree, ta.rhs, known_names.items)) {
                        try known_names.append(self.scratch, ta.name);
                        changed = true;
                    }
                }
            }

            const outcomes = try self.scratch.alloc(FnOutcome, self.pub_fns.items.len);
            defer self.scratch.free(outcomes);
            @memset(outcomes, .not_selected);

            // Phase 1: parameter classification (fail-closed) and body form check.
            for (self.pub_fns.items, 0..) |pfn, fi| {
                if (!row.include_tests and pfn.in_test) continue;

                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = self.tree.fullFnProto(&pbuf, pfn.proto_node).?;
                var it = fp.iterate(self.tree);
                var has_canonical = false;
                var enc_param_name: ?[]const u8 = null;
                var param_fail_msg: ?[]const u8 = null;

                while (it.next()) |param| {
                    if (param.anytype_ellipsis3) |at_tok| {
                        if (self.tree.tokenTag(at_tok) == .keyword_anytype) {
                            param_fail_msg = "pub fn parameter uses 'anytype' (fail-closed for fn_requires)";
                            break;
                        }
                    }
                    if (param.type_expr) |texpr| {
                        if (try isCanonicalMutPtrTo(self.scratch, self.tree, texpr, spec.param_type)) {
                            has_canonical = true;
                            if (param.name_token) |pname_tok| {
                                enc_param_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(pname_tok));
                            }
                        } else if (try subtreeMentionsAnyName(self.scratch, self.tree, texpr, known_names.items)) {
                            param_fail_msg = try std.fmt.allocPrint(
                                self.scratch,
                                "pub fn parameter uses non-canonical or aliased form of '*{s}'",
                                .{spec.param_type},
                            );
                            break;
                        }
                    }
                }

                if (param_fail_msg) |msg| {
                    outcomes[fi] = .{ .fail = msg };
                    continue;
                }
                if (!has_canonical) continue;

                const body_node = pfn.body_node orelse {
                    outcomes[fi] = .{ .fail = "bodyless pub fn cannot run required validation call" };
                    continue;
                };
                outcomes[fi] = try classifyFnRequiresBody(
                    self.scratch,
                    self.tree,
                    body_node,
                    enc_param_name,
                    spec,
                );
            }

            // Phase 2: resolve same-file forwards transitively with cycle detection and emit findings.
            for (self.pub_fns.items, 0..) |pfn, fi| {
                const final_fail: ?[]const u8 = switch (outcomes[fi]) {
                    .not_selected, .valid_direct => null,
                    .fail => |msg| msg,
                    .forward_only, .valid_with_guard => |target_name| blk: {
                        const visited = try self.scratch.alloc(bool, self.pub_fns.items.len);
                        defer self.scratch.free(visited);
                        @memset(visited, false);
                        visited[fi] = true;

                        var cur_target: []const u8 = target_name;
                        while (true) {
                            const target_idx = findFileScopePubFn(self.pub_fns.items, cur_target) orelse {
                                break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "forward target '{s}' is not a file-scope checked pub fn",
                                    .{cur_target},
                                );
                            };
                            if (visited[target_idx]) {
                                break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "cyclic forward chain involving '{s}'",
                                    .{cur_target},
                                );
                            }
                            visited[target_idx] = true;
                            switch (outcomes[target_idx]) {
                                .valid_direct => break :blk null,
                                .not_selected => break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "forward target '{s}' is not selected by fn_requires",
                                    .{cur_target},
                                ),
                                .fail => break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "forward target '{s}' fails fn_requires",
                                    .{cur_target},
                                ),
                                .forward_only, .valid_with_guard => |next_target| {
                                    cur_target = next_target;
                                },
                            }
                        }
                    },
                };

                if (final_fail) |msg| {
                    try self.emitRowHitAtDecl(ri, pfn.name_tok, pfn.decl_path, pfn.fn_name, msg);
                }
            }
        }
    }

    fn evalUntrustedGitRules(self: *Walker) !void {
        if (!self.has_untrusted_git_rule) return;

        var pm = try ast.buildParents(self.scratch, self.tree);
        defer pm.deinit(self.scratch);

        var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer stack.deinit(self.scratch);
        var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer child_buf.deinit(self.scratch);

        try stack.append(self.scratch, .root);
        while (stack.pop()) |n| {
            switch (self.tree.nodeTag(n)) {
                .enum_literal => {
                    const tok = self.tree.nodeMainToken(n);
                    const lit_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(tok));
                    const tok_idx: usize = @intCast(tok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, lit_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        if (try checkUntrustedGitEnumLiteral(self.scratch, self.tree, &pm, n, self.rel_path, cur_decl, spec)) |fail_msg| {
                            try self.emitRowHitAtDecl(ri, tok, cur_decl, lit_name, fail_msg);
                        }
                    }
                },
                .field_access => {
                    const ftok = self.tree.nodeData(n).node_and_token[1];
                    const field_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(ftok));
                    const tok_idx: usize = @intCast(ftok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, field_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        try self.emitRowHitAtDecl(
                            ri,
                            ftok,
                            cur_decl,
                            field_name,
                            "untrusted git tool row must use a direct enum literal (field access spelling is forbidden)",
                        );
                    }
                },
                .identifier => {
                    const tok = self.tree.nodeMainToken(n);
                    const ident_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(tok));
                    const tok_idx: usize = @intCast(tok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, ident_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        try self.emitRowHitAtDecl(
                            ri,
                            tok,
                            cur_decl,
                            ident_name,
                            "untrusted git tool row must use a direct enum literal (bare identifier spelling is forbidden)",
                        );
                    }
                },
                .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                    const btok = self.tree.nodeMainToken(n);
                    const bname = self.tree.tokenSlice(btok);
                    if (std.mem.eql(u8, bname, "@field")) {
                        var pbuf: [2]Ast.Node.Index = undefined;
                        const params = self.tree.builtinCallParams(&pbuf, n) orelse &.{};
                        if (params.len >= 2) {
                            const inner = ast.unwrapNameExpr(self.tree, params[1]);
                            if (try ast.decodeStringNode(self.scratch, self.tree, inner)) |field_name| {
                                const tok_idx: usize = @intCast(btok);
                                const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                                const cur_decl = if (tok_idx < self.tok_decl_id.len)
                                    self.decl_names.items[self.tok_decl_id[tok_idx]]
                                else
                                    "";

                                for (self.rows, 0..) |row, ri| {
                                    const spec = switch (row.rule) {
                                        .untrusted_git_subcommands => |s| s,
                                        else => continue,
                                    };
                                    if (!self.rowActiveHere(ri, in_test)) continue;
                                    if (!listContains(spec.tool_rows, field_name)) continue;
                                    if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                                    try self.emitRowHitAtDecl(
                                        ri,
                                        btok,
                                        cur_decl,
                                        field_name,
                                        "untrusted git tool row must use a direct enum literal (@field spelling is forbidden)",
                                    );
                                }
                            }
                        }
                    }
                },
                else => {},
            }

            const kids = try ast.children(self.tree, n, &child_buf, self.scratch);
            var ci: usize = kids.len;
            while (ci > 0) {
                ci -= 1;
                try stack.append(self.scratch, kids[ci]);
            }
        }
    }
};

fn siteListMatches(rel_path: []const u8, cur_decl: []const u8, sites: []const root.Site) bool {
    for (sites) |site| {
        if (siteMatches(rel_path, cur_decl, site)) return true;
    }
    return false;
}

const GitArgsSlice = struct {
    elements: []const Ast.Node.Index,
    is_dynamic: bool,
};

fn findFieldInitValue(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    opts_node: Ast.Node.Index,
    want_field: []const u8,
) !?Ast.Node.Index {
    const unwrapped = ast.unwrapParens(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse return null;
    for (si.ast.fields) |val_node| {
        const val_first = tree.firstToken(val_node);
        if (val_first < 2) continue;
        if (tree.tokenTag(val_first - 1) != .equal) continue;
        const field_tok = val_first - 2;
        if (tree.tokenTag(field_tok) != .identifier) continue;
        const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(field_tok));
        if (std.mem.eql(u8, field_name, want_field)) return val_node;
    }
    return null;
}

fn extractDynamicArrayListInitialSlice(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    pm: *const ast.ParentMap,
    call_node: Ast.Node.Index,
    var_name: []const u8,
) !?[]const Ast.Node.Index {
    // Walk up to the enclosing fn_decl body.
    var cur = call_node;
    var fn_body: ?Ast.Node.Index = null;
    while (pm.parents[@intFromEnum(cur)].unwrap()) |p| {
        if (tree.nodeTag(p) == .fn_decl) {
            fn_body = tree.nodeData(p).node_and_node[1];
            break;
        }
        cur = p;
    }
    const body = fn_body orelse return null;
    const call_tok = tree.firstToken(call_node);

    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    var saw_empty_decl = false;
    var first_slice_tok: ?Ast.TokenIndex = null;
    var first_slice_elems: ?[]const Ast.Node.Index = null;

    try stack.append(scratch, body);
    while (stack.pop()) |n| {
        const n_first = tree.firstToken(n);
        if (n_first >= call_tok) continue;

        switch (tree.nodeTag(n)) {
            .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(n).?;
                const vname = try ast.decodeIdent(scratch, tree.tokenSlice(vd.ast.mut_token + 1));
                if (std.mem.eql(u8, vname, var_name)) {
                    const init_n = vd.ast.init_node.unwrap() orelse return null;
                    const unwrapped = ast.unwrapParens(tree, init_n);
                    if (tree.nodeTag(unwrapped) == .enum_literal) {
                        const ename = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(unwrapped)));
                        if (std.mem.eql(u8, ename, "empty")) saw_empty_decl = true;
                    }
                }
            },
            .assign => {
                const pair = tree.nodeData(n).node_and_node;
                const lhs = ast.unwrapParens(tree, pair[0]);
                if (tree.nodeTag(lhs) == .identifier) {
                    const lname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(lhs)));
                    if (std.mem.eql(u8, lname, var_name)) return null;
                }
            },
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const c = tree.fullCall(&cbuf, n).?;
                const callee = ast.unwrapParens(tree, c.ast.fn_expr);
                if (tree.nodeTag(callee) == .field_access) {
                    const pair = tree.nodeData(callee).node_and_token;
                    const base = ast.unwrapParens(tree, pair[0]);
                    if (tree.nodeTag(base) == .identifier) {
                        const bname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
                        if (std.mem.eql(u8, bname, var_name)) {
                            const mname = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
                            if (std.mem.eql(u8, mname, "deinit")) {
                                // ignore defer var.deinit(...)
                            } else if (std.mem.eql(u8, mname, "appendSlice")) {
                                if (first_slice_tok == null or n_first < first_slice_tok.?) {
                                    if (c.ast.params.len == 0) return null;
                                    const slice_arg = ast.unwrapNameSlice(tree, c.ast.params[c.ast.params.len - 1]);
                                    var abuf: [2]Ast.Node.Index = undefined;
                                    const ai = tree.fullArrayInit(&abuf, slice_arg) orelse return null;
                                    const elems_copy = try scratch.dupe(Ast.Node.Index, ai.ast.elements);
                                    first_slice_tok = n_first;
                                    first_slice_elems = elems_copy;
                                }
                            } else if (std.mem.eql(u8, mname, "append")) {
                                // Only allowed strictly after the proven leading appendSlice.
                                if (first_slice_tok == null or n_first < first_slice_tok.?) return null;
                            } else {
                                // Any mutating/clearing method fails closed.
                                return null;
                            }
                        }
                    }
                }
            },
            else => {},
        }

        const kids = try ast.children(tree, n, &child_buf, scratch);
        var ci: usize = kids.len;
        while (ci > 0) {
            ci -= 1;
            try stack.append(scratch, kids[ci]);
        }
    }

    if (!saw_empty_decl) return null;
    return first_slice_elems;
}

fn checkUntrustedGitEnumLiteral(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    pm: *const ast.ParentMap,
    lit_node: Ast.Node.Index,
    rel_path: []const u8,
    cur_decl: []const u8,
    spec: root.UntrustedGitSubcommands,
) !?[]const u8 {
    // Climb past grouped_expression to find direct enclosing call.
    var arg_node = lit_node;
    while (pm.parents[@intFromEnum(arg_node)].unwrap()) |p| {
        if (tree.nodeTag(p) == .grouped_expression) {
            arg_node = p;
        } else break;
    }
    const call_node = pm.parents[@intFromEnum(arg_node)].unwrap() orelse
        return "untrusted git tool row must be passed directly to tools.run/runVoid with a literal options struct";

    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, call_node) orelse
        return "untrusted git tool row must be passed directly to tools.run/runVoid with a literal options struct";

    var arg_idx: ?usize = null;
    for (call.ast.params, 0..) |param, idx| {
        if (param == arg_node) {
            arg_idx = idx;
            break;
        }
    }
    const row_idx = arg_idx orelse
        return "untrusted git tool row must be passed directly as a call argument";
    if (row_idx + 1 >= call.ast.params.len) {
        return "untrusted git call missing options struct argument";
    }

    const opts_node = call.ast.params[row_idx + 1];
    const git_args_val = (try findFieldInitValue(scratch, tree, opts_node, "git_args")) orelse
        return "untrusted git call options must be a literal struct init with .git_args";

    const unwrapped_args = ast.unwrapNameSlice(tree, git_args_val);
    var abuf: [2]Ast.Node.Index = undefined;
    const parsed_args: GitArgsSlice = if (tree.fullArrayInit(&abuf, unwrapped_args)) |ai|
        .{ .elements = try scratch.dupe(Ast.Node.Index, ai.ast.elements), .is_dynamic = false }
    else if (tree.nodeTag(unwrapped_args) == .field_access) blk_dyn: {
        const pair = tree.nodeData(unwrapped_args).node_and_token;
        const base = ast.unwrapParens(tree, pair[0]);
        const field = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
        if (tree.nodeTag(base) != .identifier or !std.mem.eql(u8, field, "items")) {
            return "untrusted git .git_args must be a literal tuple/array or proven ArrayList.items";
        }
        const vname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
        const elems = (try extractDynamicArrayListInitialSlice(scratch, tree, pm, call_node, vname)) orelse
            return "cannot statically prove untrusted git subcommand from dynamic .git_args";
        break :blk_dyn .{ .elements = elems, .is_dynamic = true };
    } else {
        return "untrusted git .git_args must be a literal tuple/array or proven ArrayList.items";
    };

    var subcmd_opt: ?[]const u8 = null;
    for (parsed_args.elements) |elem| {
        const inner = ast.unwrapNameExpr(tree, elem);
        const s = (try ast.decodeStringNode(scratch, tree, inner)) orelse
            return "untrusted git subcommand must be a string literal";
        if (listContains(spec.allowed_leading_flags, s)) continue;
        subcmd_opt = s;
        break;
    }
    const subcmd = subcmd_opt orelse return "empty untrusted git .git_args";

    if (listContains(spec.verify_subcommands, subcmd)) {
        if (!siteListMatches(rel_path, cur_decl, spec.verify_owners)) {
            return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is only allowed in verifyCheckout", .{subcmd});
        }
        return null;
    }
    if (listContains(spec.listing_subcommands, subcmd)) {
        if (!siteListMatches(rel_path, cur_decl, spec.listing_owners)) {
            return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is only allowed in GitListingCache", .{subcmd});
        }
        return null;
    }
    if (std.mem.eql(u8, subcmd, "clone")) {
        if (!siteListMatches(rel_path, cur_decl, spec.clone_owners)) {
            return "untrusted git 'clone' is only allowed in fetchCheckout";
        }
        if (parsed_args.is_dynamic or parsed_args.elements.len < 2) {
            return "untrusted git 'clone' must use a literal .git_args targeting staging";
        }
        const dst = ast.unwrapParens(tree, parsed_args.elements[parsed_args.elements.len - 1]);
        if (tree.nodeTag(dst) != .identifier) {
            return try std.fmt.allocPrint(scratch, "untrusted git 'clone' must target staging identifier '{s}'", .{spec.clone_target_ident});
        }
        const dst_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(dst)));
        if (!std.mem.eql(u8, dst_name, spec.clone_target_ident)) {
            return try std.fmt.allocPrint(scratch, "untrusted git 'clone' must target staging identifier '{s}', not '{s}'", .{ spec.clone_target_ident, dst_name });
        }
        return null;
    }
    if (listContains(spec.allowed_subcommands, subcmd)) {
        return null;
    }
    return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is not in the allowlist", .{subcmd});
}

fn findFileScopePubFn(pub_fns: []const Walker.PubFnDecl, name: []const u8) ?usize {
    for (pub_fns, 0..) |pfn, idx| {
        if (pfn.is_file_scope and std.mem.eql(u8, pfn.fn_name, name)) return idx;
    }
    return null;
}

/// Checks whether `texpr` is literally `*<param_type>` (mutable single-item pointer, no qualifiers,
/// no module prefix, no alias).
fn isCanonicalMutPtrTo(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    texpr: Ast.Node.Index,
    param_type: []const u8,
) !bool {
    const unwrapped = ast.unwrapParens(tree, texpr);
    const pt = tree.fullPtrType(unwrapped) orelse return false;
    if (pt.size != .one) return false;
    if (pt.const_token != null or pt.volatile_token != null or pt.allowzero_token != null) return false;
    if (pt.ast.sentinel != .none or pt.ast.align_node != .none or pt.ast.addrspace_node != .none) return false;
    if (pt.ast.bit_range_start != .none or pt.ast.bit_range_end != .none) return false;
    const child = ast.unwrapParens(tree, pt.ast.child_type);
    if (tree.nodeTag(child) != .identifier) return false;
    const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(child)));
    return std.mem.eql(u8, decoded, param_type);
}

/// Iteratively checks whether any identifier, field_access name, or `@field` string literal
/// inside `root_node` matches any name in `names`.
fn subtreeMentionsAnyName(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    root_node: Ast.Node.Index,
    names: []const []const u8,
) !bool {
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, root_node);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .identifier => {
                const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (listContains(names, decoded)) return true;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(names, decoded)) return true;
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (listContains(names, decoded)) return true;
                        }
                    }
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(scratch, kids[i]);
        }
    }
    return false;
}

/// Checks if `node` is `return f(...)` or `return try f(...)` where `f` is a bare `.identifier`.
fn extractBareReturnCall(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]const u8 {
    if (tree.nodeTag(node) != .@"return") return null;
    const val_node = tree.nodeData(node).opt_node.unwrap() orelse return null;
    var expr = ast.unwrapParens(tree, val_node);
    if (tree.nodeTag(expr) == .@"try") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).node);
    }
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, expr) orelse return null;
    const callee = ast.unwrapParens(tree, call.ast.fn_expr);
    if (tree.nodeTag(callee) != .identifier) return null;
    return try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
}

/// Checks if `node` is `if (...) return [try] f(...);` or `if (...) { return [try] f(...); }`
/// with no `else` branch and a bare `.identifier` callee `f`.
fn extractLeadingGuardForward(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]const u8 {
    const full_if = tree.fullIf(node) orelse return null;
    if (full_if.ast.else_expr != .none) return null;
    const then_n = full_if.ast.then_expr;
    if (try extractBareReturnCall(scratch, tree, then_n)) |target| return target;
    var bbuf: [2]Ast.Node.Index = undefined;
    if (tree.blockStatements(&bbuf, then_n)) |stmts| {
        if (stmts.len == 1) {
            return try extractBareReturnCall(scratch, tree, stmts[0]);
        }
    }
    return null;
}

/// Matches a dotted callee like `"op_contract.validate"` literally (no aliases).
fn calleeMatchesDotted(scratch: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index, want: []const u8) !bool {
    const expr = ast.unwrapParens(tree, fn_expr);
    if (std.mem.indexOfScalar(u8, want, '.')) |dot| {
        const want_base = want[0..dot];
        const want_field = want[dot + 1 ..];
        if (tree.nodeTag(expr) != .field_access) return false;
        const pair = tree.nodeData(expr).node_and_token;
        const base = ast.unwrapParens(tree, pair[0]);
        if (tree.nodeTag(base) != .identifier) return false;
        const base_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
        const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
        return std.mem.eql(u8, base_name, want_base) and std.mem.eql(u8, field_name, want_field);
    } else {
        if (tree.nodeTag(expr) != .identifier) return false;
        const name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(expr)));
        return std.mem.eql(u8, name, want);
    }
}

const CallStmtMatch = struct {
    bound_var: ?[]const u8,
    call_node: Ast.Node.Index,
};

/// Unwraps `call(...)`, `try call(...)`, `const x = call(...)`, or `const x = try call(...)`.
fn unwrapCallStatement(scratch: std.mem.Allocator, tree: *const Ast, stmt: Ast.Node.Index) !?CallStmtMatch {
    var bound_var: ?[]const u8 = null;
    var expr = stmt;
    switch (tree.nodeTag(stmt)) {
        .local_var_decl, .simple_var_decl, .aligned_var_decl, .global_var_decl => {
            const vd = tree.fullVarDecl(stmt) orelse return null;
            if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return null;
            bound_var = try ast.decodeIdent(scratch, tree.tokenSlice(vd.ast.mut_token + 1));
            expr = vd.ast.init_node.unwrap() orelse return null;
        },
        else => {},
    }
    expr = ast.unwrapParens(tree, expr);
    if (tree.nodeTag(expr) == .@"try") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).node);
    }
    var cbuf: [1]Ast.Node.Index = undefined;
    if (tree.fullCall(&cbuf, expr) == null) return null;
    return .{ .bound_var = bound_var, .call_node = expr };
}

/// True iff `stmt` is a pure local `const` binding allowed between a route call and `validate`
/// (e.g. `const facts: op_contract.Facts(...) = .init(.{ ... });` or `const scalars = .{ ... };`).
/// Rejects `var`, control-flow statements, arbitrary calls (only `.init` and `.facts` allowed),
/// references to `enc_param_name`, forbidden route predicates, and `.vt.kind`.
fn isPurePreValidateConst(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    enc_param_name: ?[]const u8,
    forbidden_after: []const []const u8,
) !bool {
    const vd = tree.fullVarDecl(stmt) orelse return false;
    if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return false;
    const init_n = vd.ast.init_node.unwrap() orelse return false;

    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, init_n);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .@"return",
            .@"break",
            .@"continue",
            .@"while",
            .while_simple,
            .while_cont,
            .@"for",
            .for_simple,
            .@"switch",
            .switch_comma,
            .@"defer",
            .@"errdefer",
            .@"asm",
            .asm_simple,
            => return false,
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, n).?;
                const callee = ast.unwrapParens(tree, call.ast.fn_expr);
                const allowed_call = switch (tree.nodeTag(callee)) {
                    .enum_literal => blk: {
                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                        break :blk std.mem.eql(u8, nm, "init");
                    },
                    .field_access => blk: {
                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeData(callee).node_and_token[1]));
                        if (std.mem.eql(u8, nm, "init") or std.mem.eql(u8, nm, "facts")) break :blk true;
                        break :blk try calleeMatchesDotted(scratch, tree, callee, "op_contract.Facts");
                    },
                    else => false,
                };
                if (!allowed_call) return false;
            },
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (enc_param_name) |ep| {
                    if (std.mem.eql(u8, nm, ep)) return false;
                }
                if (listContains(forbidden_after, nm)) return false;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(forbidden_after, nm)) return false;
                if (try isVtAccess(scratch, tree, n)) return false;
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(scratch, kids[i]);
        }
    }
    return true;
}

fn isVtAccess(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !bool {
    if (tree.nodeTag(node) != .field_access) return false;
    const field_tok = tree.nodeData(node).node_and_token[1];
    const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(field_tok));
    return std.mem.eql(u8, field_name, "vt");
}

fn isSwitchOnVarRoute(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index, v_name: []const u8) !bool {
    const sw = tree.fullSwitch(node) orelse return false;
    const cond = ast.unwrapParens(tree, sw.ast.condition);
    if (tree.nodeTag(cond) != .field_access) return false;
    const pair = tree.nodeData(cond).node_and_token;
    const base = ast.unwrapParens(tree, pair[0]);
    if (tree.nodeTag(base) != .identifier) return false;
    const base_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
    const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
    return std.mem.eql(u8, base_name, v_name) and std.mem.eql(u8, field_name, "route");
}

fn subtreeHasForbiddenPredicate(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    root_node: Ast.Node.Index,
    forbidden: []const []const u8,
    forbid_vt: bool,
) !bool {
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, root_node);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (listContains(forbidden, nm)) return true;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(forbidden, nm)) return true;
                if (forbid_vt and try isVtAccess(scratch, tree, n)) return true;
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (listContains(forbidden, decoded)) return true;
                            if (forbid_vt and (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind"))) return true;
                        }
                    }
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var ci: usize = kids.len;
        while (ci > 0) {
            ci -= 1;
            try stack.append(scratch, kids[ci]);
        }
    }
    return false;
}

const FnOutcome = union(enum) {
    not_selected,
    valid_direct,
    forward_only: []const u8,
    valid_with_guard: []const u8,
    fail: []const u8,
};

fn classifyFnRequiresBody(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    body_node: Ast.Node.Index,
    enc_param_name: ?[]const u8,
    spec: root.FnRequires,
) !FnOutcome {
    var bbuf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&bbuf, body_node) orelse return .{ .fail = "function body is not a block" };
    if (stmts.len == 0) return .{ .fail = "empty function body; missing required validation call" };

    // Form 2: single-statement bare forward `return [try] f(...)`.
    if (stmts.len == 1) {
        if (try extractBareReturnCall(scratch, tree, stmts[0])) |target| {
            return .{ .forward_only = target };
        }
    }

    // Form 3: optional leading guarded forward `if (...) return [try] f(...);`.
    var idx: usize = 0;
    var guard_target: ?[]const u8 = null;
    if (try extractLeadingGuardForward(scratch, tree, stmts[0])) |target| {
        const full_if = tree.fullIf(stmts[0]).?;
        if (try subtreeHasForbiddenPredicate(scratch, tree, full_if.ast.cond_expr, spec.forbidden_after, spec.forbid_vt_kind_after)) {
            return .{ .fail = "leading guard condition uses forbidden route predicate or '.vt'" };
        }
        guard_target = target;
        idx = 1;
    }

    // Form 1 step 1: optional leading route call from `spec.before`.
    var route_var: ?[]const u8 = null;
    if (idx < stmts.len and spec.before.len > 0) {
        if (try unwrapCallStatement(scratch, tree, stmts[idx])) |cm| {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cm.call_node).?;
            const callee = ast.unwrapParens(tree, call.ast.fn_expr);
            if (tree.nodeTag(callee) == .identifier) {
                const cname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                if (listContains(spec.before, cname)) {
                    route_var = cm.bound_var;
                    idx += 1;
                }
            }
        }
    }

    // Form 1 step 2: optional pure `const` bindings (e.g. `const facts = ...;`) before `spec.first`.
    while (idx < stmts.len) {
        if (try unwrapCallStatement(scratch, tree, stmts[idx])) |cm| {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cm.call_node).?;
            if (try calleeMatchesDotted(scratch, tree, call.ast.fn_expr, spec.first)) break;
        }
        if (try isPurePreValidateConst(scratch, tree, stmts[idx], enc_param_name, spec.forbidden_after)) {
            idx += 1;
        } else {
            break;
        }
    }

    // Form 1 step 3: required literal call `spec.first` (`op_contract.validate`).
    if (idx >= stmts.len) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "missing required leading call '{s}'", .{spec.first}) };
    }
    const first_match = (try unwrapCallStatement(scratch, tree, stmts[idx])) orelse {
        return .{ .fail = try std.fmt.allocPrint(scratch, "must start with required call '{s}' or a bare same-file forward", .{spec.first}) };
    };
    var fcbuf: [1]Ast.Node.Index = undefined;
    const first_call = tree.fullCall(&fcbuf, first_match.call_node).?;
    if (!try calleeMatchesDotted(scratch, tree, first_call.ast.fn_expr, spec.first)) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "must start with required call '{s}' or a bare same-file forward", .{spec.first}) };
    }

    // If a `before` route call bound a variable `r`, verify arg 1 of `validate` is literally `r`.
    if (route_var) |rname| {
        if (first_call.ast.params.len < 2) {
            return .{ .fail = "validate call missing route argument" };
        }
        const route_arg = ast.unwrapParens(tree, first_call.ast.params[1]);
        if (tree.nodeTag(route_arg) != .identifier) {
            return .{ .fail = "validate route argument must be the route variable bound by the route function" };
        }
        const arg_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(route_arg)));
        if (!std.mem.eql(u8, arg_name, rname)) {
            return .{ .fail = "validate route argument does not match route variable bound by the route function" };
        }
    }

    if (spec.require_route_switch and first_match.bound_var == null) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "'{s}' result must be bound (const v = ...) for switch (v.route)", .{spec.first}) };
    }
    idx += 1;

    // Form 1 step 4: post-validate body checks (no forbidden predicates, no .vt.kind, single switch(v.route)).
    var top_route_switches: usize = 0;
    var total_route_switches: usize = 0;
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    for (stmts[idx..]) |post_stmt| {
        if (spec.require_route_switch) {
            if (try isSwitchOnVarRoute(scratch, tree, post_stmt, first_match.bound_var.?)) {
                top_route_switches += 1;
            }
        }
        stack.clearRetainingCapacity();
        try stack.append(scratch, post_stmt);
        while (stack.pop()) |n| {
            switch (tree.nodeTag(n)) {
                .identifier => {
                    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                    if (listContains(spec.forbidden_after, nm)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ nm, spec.first }) };
                    }
                },
                .field_access => {
                    const ftok = tree.nodeData(n).node_and_token[1];
                    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                    if (listContains(spec.forbidden_after, nm)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ nm, spec.first }) };
                    }
                    if (spec.forbid_vt_kind_after and try isVtAccess(scratch, tree, n)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden '.vt' / '.vt.kind' read after '{s}'", .{spec.first}) };
                    }
                },
                .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                    const bname = tree.tokenSlice(tree.nodeMainToken(n));
                    if (std.mem.eql(u8, bname, "@field")) {
                        var pbuf: [2]Ast.Node.Index = undefined;
                        const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                        if (params.len >= 2) {
                            const inner = ast.unwrapNameExpr(tree, params[1]);
                            if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                                if (listContains(spec.forbidden_after, decoded)) {
                                    return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ decoded, spec.first }) };
                                }
                                if (spec.forbid_vt_kind_after and (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind"))) {
                                    return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden '.vt.kind' read via @field after '{s}'", .{spec.first}) };
                                }
                            }
                        }
                    }
                },
                .@"switch", .switch_comma => {
                    if (spec.require_route_switch) {
                        if (try isSwitchOnVarRoute(scratch, tree, n, first_match.bound_var.?)) {
                            total_route_switches += 1;
                        }
                    }
                },
                else => {},
            }
            const kids = try ast.children(tree, n, &child_buf, scratch);
            var ci: usize = kids.len;
            while (ci > 0) {
                ci -= 1;
                try stack.append(scratch, kids[ci]);
            }
        }
    }

    if (spec.require_route_switch) {
        if (total_route_switches != 1 or top_route_switches != 1) {
            return .{ .fail = try std.fmt.allocPrint(
                scratch,
                "post-validate body must dispatch via exactly one top-level switch ({s}.route) (found {d} top-level, {d} total)",
                .{ first_match.bound_var.?, top_route_switches, total_route_switches },
            ) };
        }
    }

    if (guard_target) |gt| return .{ .valid_with_guard = gt };
    return .valid_direct;
}

/// Validates raw file bytes, tokenizes/parses with `std.zig.Ast`, decodes all string/quoted-ident
/// escapes, and runs every active row + `ZC-COMPUTED` over the parsed tree.
pub fn checkBytes(
    allocator: std.mem.Allocator,
    rel_path: []const u8,
    bytes: []const u8,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
) !void {
    report.files_checked += 1;

    // 1. ZC-BYTES: size, NUL byte, valid UTF-8.
    if (bytes.len > walk.MAX_FILE_BYTES) {
        try report.addFinding(allocator, rel_path, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
        return;
    }
    if (std.mem.indexOfScalar(u8, bytes, 0)) |nul_pos| {
        const lc = lineColFromOffset(bytes, nul_pos);
        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-BYTES", "NUL byte in Zig source file", "");
        return;
    }
    if (!std.unicode.utf8ValidateSlice(bytes)) {
        try report.addFinding(allocator, rel_path, 1, 1, "ZC-BYTES", "invalid UTF-8 sequence in Zig source file", "");
        return;
    }

    // Record walked file path for `strings_only_in_owners` sub-package path resolution.
    {
        const gop = try state.walked_files.getOrPut(allocator, rel_path);
        if (!gop.found_existing) {
            gop.key_ptr.* = try allocator.dupe(u8, rel_path);
        }
    }

    // Record scope hits and file-level owners for this path before parsing.
    const is_test_file = isTestFilePath(rel_path);
    for (rows, 0..) |row, ri| {
        if (pathInScope(rel_path, row.scope)) {
            if (row.include_tests or !is_test_file) {
                state.row_file_hits[ri] += 1;
            }
        }
        for (row.owners, 0..) |owner, oi| {
            if (owner.decl == null and sitePathMatches(rel_path, owner.path)) {
                state.owner_seen[ri][oi] = true;
            }
        }
        for (0..rowExtraOwnerCount(row)) |ei| {
            const owner = rowExtraOwnerAt(row, ei);
            if (owner.decl == null and sitePathMatches(rel_path, owner.path)) {
                state.extra_owner_seen[ri][ei] = true;
            }
        }
    }

    const source_z = try allocator.allocSentinel(u8, bytes.len, 0);
    defer allocator.free(source_z);
    @memcpy(source_z, bytes);

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    // 2. ZC-PARSE: parse with `std.zig.Ast`.
    // Input is this repo's compiled Zig source; a parser crash exits nonzero, so it is never a false pass.
    var tree = try Ast.parse(scratch, source_z, .{ .mode = .zig });

    // 3. ZC-PARSE: single-pass token validation for `.invalid` tokens and string/quoted-ident escapes.
    // Report at most ONE `ZC-PARSE` finding per file (first error + total count) to avoid flooding.
    var token_err_count: usize = 0;
    var first_err_tok: Ast.TokenIndex = 0;
    var first_err_msg: []const u8 = "";
    for (0..tree.tokens.len) |ti_usize| {
        const ti: Ast.TokenIndex = @intCast(ti_usize);
        const ttag = tree.tokenTag(ti);
        if (ttag == .invalid) {
            if (token_err_count == 0) {
                first_err_tok = ti;
                first_err_msg = "invalid lexical token in Zig source";
            }
            token_err_count += 1;
        } else if (ttag == .string_literal) {
            const raw = tree.tokenSlice(ti);
            if (std.mem.indexOfScalar(u8, raw, '\\') != null) {
                _ = std.zig.string_literal.parseAlloc(scratch, raw) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        if (token_err_count == 0) {
                            first_err_tok = ti;
                            first_err_msg = "invalid escape sequence in string literal";
                        }
                        token_err_count += 1;
                    },
                };
            }
        } else if (ttag == .identifier) {
            const raw = tree.tokenSlice(ti);
            if (raw.len >= 2 and raw[0] == '@' and raw[1] == '"') {
                _ = std.zig.string_literal.parseAlloc(scratch, raw[1..]) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        if (token_err_count == 0) {
                            first_err_tok = ti;
                            first_err_msg = "invalid escape sequence in quoted identifier";
                        }
                        token_err_count += 1;
                    },
                };
            }
        }
    }
    if (token_err_count > 0) {
        const lc = tokenLineCol(&tree, first_err_tok);
        if (token_err_count == 1) {
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", first_err_msg, "");
        } else {
            const msg = try std.fmt.allocPrint(allocator, "{s} (+ {d} more parse error(s))", .{ first_err_msg, token_err_count - 1 });
            defer allocator.free(msg);
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
        }
        return;
    }

    if (tree.errors.len > 0) {
        const first = tree.errors[0];
        const lc = tokenLineCol(&tree, first.token);
        const msg = if (tree.errors.len == 1)
            try std.fmt.allocPrint(allocator, "Zig parse error: {s}", .{@tagName(first.tag)})
        else
            try std.fmt.allocPrint(allocator, "Zig parse error: {s} (+ {d} more parse error(s))", .{ @tagName(first.tag), tree.errors.len - 1 });
        defer allocator.free(msg);
        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
        return;
    }

    var has_builtin_rule = false;
    var has_name_rule = false;
    var has_position_rule = false;
    var has_fn_requires_rule = false;
    var has_no_self_after_rmw_rule = false;
    var has_untrusted_git_rule = false;
    var has_string_rule = false;
    var has_alias_root_rule = false;
    var has_dep_module_rule = false;
    var has_decl_owners = false;
    const is_build_zig = std.mem.eql(u8, std.fs.path.basename(rel_path), "build.zig");
    for (rows) |row| {
        for (row.owners) |owner| {
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
            if (row.rule == .strings_only_in_owners and sitePathMatches(rel_path, owner.path)) {
                has_string_rule = true;
            }
        }
        if (row.rule == .strings_only_in_owners) {
            const spec = row.rule.strings_only_in_owners;
            if (spec.forbid_alias_roots_from != null) has_alias_root_rule = true;
            if (spec.derive_dep_modules and is_build_zig) has_dep_module_rule = true;
        }
        for (0..rowExtraOwnerCount(row)) |ei| {
            const owner = rowExtraOwnerAt(row, ei);
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
        }
        if (!pathInScope(rel_path, row.scope)) continue;
        if (!row.include_tests and is_test_file) continue;
        switch (row.rule) {
            .no_builtin => has_builtin_rule = true,
            .names_only_in_owners => has_name_rule = true,
            .forbid_names_in_decls => {
                has_name_rule = true;
                has_decl_owners = true;
            },
            .no_binop_on_field => {
                has_name_rule = true;
                has_position_rule = true;
            },
            .fn_requires => has_fn_requires_rule = true,
            .no_self_after_rmw => has_no_self_after_rmw_rule = true,
            .untrusted_git_subcommands => has_untrusted_git_rule = true,
            .strings_only_in_owners => has_string_rule = true,
        }
    }

    // 5. Walk AST via `ast.children`, evaluate builtin + ZC-COMPUTED rules, then name/position/fn_requires/rmw/untrusted_git rules.
    var walker: Walker = .{
        .allocator = allocator,
        .scratch = scratch,
        .rel_path = rel_path,
        .is_test_file = is_test_file,
        .tree = &tree,
        .rows = rows,
        .computed_allow = computed_allow,
        .state = state,
        .report = report,
        .has_builtin_rule = has_builtin_rule,
        .has_name_rule = has_name_rule,
        .has_position_rule = has_position_rule,
        .has_fn_requires_rule = has_fn_requires_rule,
        .has_no_self_after_rmw_rule = has_no_self_after_rmw_rule,
        .has_untrusted_git_rule = has_untrusted_git_rule,
        .has_string_rule = has_string_rule,
        .has_alias_root_rule = has_alias_root_rule,
        .has_dep_module_rule = has_dep_module_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.initTokenTables();
    try ast.walk(scratch, &tree, &walker, Walker);
    try walker.evalNameRules();
    try walker.evalFnRequiresRules();
    try walker.evalNoSelfAfterRmwRules();
    try walker.evalUntrustedGitRules();
}

fn subtreeContainsMethodAccess(tree: *const Ast, node: Ast.Node.Index, method_name: []const u8) bool {
    const first: usize = @intCast(tree.firstToken(node));
    const last: usize = @intCast(tree.lastToken(node));
    if (first >= tree.tokens.len) return false;
    const end = @min(last + 1, tree.tokens.len);
    var ti: usize = first;
    while (ti + 1 < end) : (ti += 1) {
        if (tree.tokenTag(@intCast(ti)) == .period and tree.tokenTag(@intCast(ti + 1)) == .identifier) {
            if (std.mem.eql(u8, tree.tokenSlice(@intCast(ti + 1)), method_name)) return true;
        }
    }
    return false;
}

fn findFirstIdentInSubtree(tree: *const Ast, node: Ast.Node.Index, ident_name: []const u8) ?Ast.TokenIndex {
    const first: usize = @intCast(tree.firstToken(node));
    const last: usize = @intCast(tree.lastToken(node));
    if (first >= tree.tokens.len) return null;
    const end = @min(last + 1, tree.tokens.len);
    var ti: usize = first;
    while (ti < end) : (ti += 1) {
        const tok: Ast.TokenIndex = @intCast(ti);
        if (tree.tokenTag(tok) == .identifier) {
            // Skip `.field` names (`x.self`) — only match standalone identifier references.
            if (ti > 0 and tree.tokenTag(@intCast(ti - 1)) == .period) continue;
            if (std.mem.eql(u8, tree.tokenSlice(tok), ident_name)) return tok;
        }
    }
    return null;
}

fn isDropGuardCondition(tree: *const Ast, cond: Ast.Node.Index, var_name: []const u8) bool {
    if (tree.nodeTag(cond) != .equal_equal) return false;
    const pair = tree.nodeData(cond).node_and_node;
    const lhs = pair[0];
    const rhs = pair[1];
    const lhs_var = tree.nodeTag(lhs) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), var_name);
    const rhs_one = tree.nodeTag(rhs) == .number_literal and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(rhs)), "1");
    if (lhs_var and rhs_one) return true;
    const rhs_var = tree.nodeTag(rhs) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(rhs)), var_name);
    const lhs_one = tree.nodeTag(lhs) == .number_literal and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), "1");
    return rhs_var and lhs_one;
}
