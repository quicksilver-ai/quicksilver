// SPDX-License-Identifier: Apache-2.0
//! Single Zig source checker built on `std.zig.Ast`.
//!
//! Parses every walked `.zig` file with `std.zig.Ast`, evaluates rules declared as rows in
//! `table.zig`, and fails closed on parse errors, `.invalid` tokens, invalid string escapes,
//! symlinked directories or `.zig` files, non-UTF-8 / NUL / >16 MiB bytes, unreadable entries,
//! unallowlisted computed `@field` names / `@errorFromInt`, empty scopes, missing owners, and
//! stale allowlist entries.

const std = @import("std");

pub const walk = @import("walk.zig");
pub const rules = @import("rules.zig");
pub const table = @import("table.zig");

/// Identifies a file and optional dotted declaration path (e.g. `"Ledger.complete"`).
pub const Site = struct {
    path: []const u8,
    decl: ?[]const u8 = null,
};

/// Shrink-only allowlist entry keyed by file and declaration path (never line numbers).
pub const Allow = struct {
    site: Site,
    name: ?[]const u8 = null,
    count: u32 = 1,
    reason: []const u8,
    remover: []const u8,
};

/// Name matcher for `names_only_in_owners`:
/// - `name`: bare identifier, dotted suffix (`"ops.deinit"`), or declaration pattern
///   (`"parse*Yaml"`, `"validate*"`, where `*` is 1+ identifier chars starting with `[A-Z]`).
/// - `arg`: when set, matches only a call whose callee matches `name` and passes `arg`.
pub const Name = struct {
    name: []const u8,
    arg: ?[]const u8 = null,
};

/// Configuration for `catch_must_propagate`.
pub const Propagate = struct {
    /// Last names of callees whose errors must propagate (`null` = every catch/error-if in scope).
    callees: ?[]const []const u8 = null,
    /// Named error-mapper functions allowed in `return mapper(e, ...)`.
    mappers: []const []const u8 = &.{},
};

/// Syntactic rule kinds evaluated over `std.zig.Ast`.
pub const Rule = union(enum) {
    no_builtin: []const []const u8,
    names_only_in_owners: []const Name,
    catch_must_propagate: Propagate,
    no_index_by_field: []const []const u8,
};

/// One owner-rule row in `table.zig`.
pub const Row = struct {
    id: []const u8,
    added_by: []const u8,
    /// Path prefixes (e.g. `"src/"`, `"packages/quickdevice/"`, `""` for entire repo).
    scope: []const []const u8,
    owners: []const Site = &.{},
    allow: []const Allow = &.{},
    /// `test` decls and `*_test.zig` / `*_tests.zig` files are skipped by default.
    include_tests: bool = false,
    /// Advisory lint marker when the primary guarantee is a compile-time form.
    lint: bool = false,
    rule: Rule,
};

/// Single diagnostic reported as `path:line:col: ROW-ID: message [decl Foo.bar]`.
pub const Finding = struct {
    path: []u8,
    line: u32,
    col: u32,
    row_id: []u8,
    message: []u8,
    decl: []u8,

    pub fn deinit(self: *Finding, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.row_id);
        allocator.free(self.message);
        allocator.free(self.decl);
    }

    pub fn formatLine(self: *const Finding, allocator: std.mem.Allocator) ![]u8 {
        if (self.decl.len > 0) {
            return std.fmt.allocPrint(allocator, "{s}:{d}:{d}: {s}: {s} [decl {s}]", .{
                self.path,
                self.line,
                self.col,
                self.row_id,
                self.message,
                self.decl,
            });
        }
        return std.fmt.allocPrint(allocator, "{s}:{d}:{d}: {s}: {s}", .{
            self.path,
            self.line,
            self.col,
            self.row_id,
            self.message,
        });
    }
};

/// Aggregate result of checking one file or an entire tree.
pub const Report = struct {
    findings: std.ArrayListUnmanaged(Finding) = .empty,
    files_checked: usize = 0,

    pub fn deinit(self: *Report, allocator: std.mem.Allocator) void {
        for (self.findings.items) |*f| f.deinit(allocator);
        self.findings.deinit(allocator);
    }

    pub fn addFinding(
        self: *Report,
        allocator: std.mem.Allocator,
        path: []const u8,
        line: u32,
        col: u32,
        row_id: []const u8,
        message: []const u8,
        decl: []const u8,
    ) !void {
        const p_copy = try allocator.dupe(u8, path);
        errdefer allocator.free(p_copy);
        const id_copy = try allocator.dupe(u8, row_id);
        errdefer allocator.free(id_copy);
        const msg_copy = try allocator.dupe(u8, message);
        errdefer allocator.free(msg_copy);
        const decl_copy = try allocator.dupe(u8, decl);
        errdefer allocator.free(decl_copy);
        try self.findings.append(allocator, .{
            .path = p_copy,
            .line = line,
            .col = col,
            .row_id = id_copy,
            .message = msg_copy,
            .decl = decl_copy,
        });
    }
};

/// Checks a single in-memory source string against `rows` and `computed_allow`.
pub fn checkSource(
    allocator: std.mem.Allocator,
    rel_path: []const u8,
    source: []const u8,
    rows: []const Row,
    computed_allow: []const Allow,
) !Report {
    var report: Report = .{};
    errdefer report.deinit(allocator);

    var state = try rules.RunState.init(allocator, rows, computed_allow);
    defer state.deinit(allocator);

    try rules.checkBytes(allocator, rel_path, source, rows, computed_allow, &state, &report);
    try state.finalize(allocator, rows, computed_allow, &report);
    return report;
}

/// Walks `root_dir`, checks every `.zig` file against `rows` and `computed_allow`, and enforces
/// `ZC-SCOPE` / `ZC-STALE` across the whole tree.
pub fn checkTree(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    rows: []const Row,
    computed_allow: []const Allow,
) !Report {
    return checkTreeWithOptions(allocator, io, root_dir, .{}, rows, computed_allow);
}

/// Walks `root_dir` with explicit `walk.WalkOptions`.
pub fn checkTreeWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    opts: walk.WalkOptions,
    rows: []const Row,
    computed_allow: []const Allow,
) !Report {
    var report: Report = .{};
    errdefer report.deinit(allocator);

    var files = try walk.collectZigFiles(allocator, io, root_dir, opts, &report);
    defer {
        for (files.items) |*f| f.deinit(allocator);
        files.deinit(allocator);
    }

    var state = try rules.RunState.init(allocator, rows, computed_allow);
    defer state.deinit(allocator);

    for (files.items) |f| {
        try rules.checkBytes(allocator, f.rel_path, f.bytes, rows, computed_allow, &state, &report);
    }
    try state.finalize(allocator, rows, computed_allow, &report);
    return report;
}
