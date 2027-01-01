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
pub const ast = @import("ast.zig");
pub const rules = @import("rules.zig");
pub const ep1 = @import("ep1.zig");
pub const table = @import("table.zig");
pub const resolved_graph = @import("resolved_graph.zig");
pub const kernel_coverage = @import("kernel_coverage.zig");
pub const import_closure = @import("import_closure.zig");
pub const zon_paths = @import("zon_paths.zig");
pub const mlx_attribution = @import("mlx_attribution.zig");
pub const vendored_json = @import("vendored_json.zig");
pub const roots = @import("roots.zig");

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
    /// For `std_path_gate` (`FS-N`) denied paths: when true, permits type positions instead of callee-only.
    allow_type: bool = false,
    reason: []const u8,
    remover: []const u8,
};

/// Names that a rule does not check in one file, however often they occur there. `std.Build` also covers
/// `std.Build.Step`. Every other name in the file is still checked. A name that no longer occurs is `ZC-STALE`.
pub const Except = struct {
    path: []const u8,
    names: []const []const u8,
    reason: []const u8,

    pub const build_program = "a build or CI program: it runs on the build host, and no package ships it";
    pub const consumer_test = "a test program that uses the packages as a consumer does";
};

/// Declaration-name matcher for `names_only_in_owners`.
pub const NameMatcher = union(enum) {
    exact: []const u8,
    prefix: []const u8,
    /// Matches `prefix` followed by at least one identifier char whose first char is ASCII uppercase
    /// (e.g. `.camel_prefix = "validate"` matches `validateRope`, not `validate`).
    camel_prefix: []const u8,
    suffix: []const u8,

    pub fn matches(self: NameMatcher, name: []const u8) bool {
        return switch (self) {
            .exact => |s| std.mem.eql(u8, name, s),
            .prefix => |s| std.mem.startsWith(u8, name, s),
            .camel_prefix => |s| name.len > s.len and std.mem.startsWith(u8, name, s) and std.ascii.isUpper(name[s.len]),
            .suffix => |s| std.mem.endsWith(u8, name, s),
        };
    }
};

pub const NamesOnlyInOwners = struct {
    names: []const NameMatcher,
    /// Optional exclusion matchers for unrelated identifier families (e.g. `*_SCHEMA_VERSION`, `*_ABI_VERSION`).
    exclude: []const NameMatcher = &.{},
    /// When true, only function declarations (`fn <name>`) outside owners are forbidden;
    /// callers and `const` re-exports remain allowed everywhere.
    fn_decls_only: bool = false,
    /// Optional method names (`<expr>.<name>(...)`, `T.<name>(...)`, `@field(<expr>, "<name>")(...)`)
    /// forbidden outside owners without colliding with unrelated field accesses (e.g. `buf.raw`) or locals.
    method_calls: []const []const u8 = &.{},
};

/// Inverted position-based rule: every occurrence of a listed field name (from `ast.collectNameTokens`)
/// outside owners is a hit unless its `ast.tokenPosition` is in `passing_positions`.
pub const NoBinopOnField = struct {
    fields: []const []const u8,
    passing_positions: []const ast.Position = &.{ .container_field_decl, .struct_init_field_name },
};

/// Forbids listed name tokens anywhere inside the specified dotted declarations (and their
/// nested declarations), e.g. forbidding `*Runtime` in late-path structs (`OG-2b`) or host
/// callback names / `g_mu` inside `withOwner` sections (`OG-1b`).
pub const ForbidNamesInDecls = struct {
    decls: []const []const u8,
    names: []const NameMatcher,
};

/// Enforces Teardown Clause 3 (`OG-4`): inside each listed release function, no statement after
/// the atomic release RMW (`rmw_method` on `receiver`) may reference `receiver` except inside
/// the sole-drop branch `if (<drop_guard_var> == 1) { ... }`.
pub const NoSelfAfterRmw = struct {
    decls: []const []const u8,
    rmw_method: []const u8 = "fetchSub",
    receiver: []const u8 = "self",
    drop_guard_var: []const u8 = "prev_refs",
};

/// Enforces an allowlist of git subcommands on untrusted-git tool calls (`.git_untrusted_meta`
/// and `.git_untrusted_fetch`), confining `rev-parse` to `verifyCheckout`, `ls-remote` to the
/// listing owner, and `clone` to `fetchCheckout` targeting the staging directory identifier.
pub const UntrustedGitSubcommands = struct {
    tool_rows: []const []const u8,
    allowed_subcommands: []const []const u8,
    verify_owners: []const Site,
    verify_subcommands: []const []const u8,
    listing_owners: []const Site,
    listing_subcommands: []const []const u8,
    clone_owners: []const Site,
    clone_target_ident: []const u8,
    allowed_leading_flags: []const []const u8 = &.{"--literal-pathspecs"},
    excluded_sites: []const Site = &.{},
};

/// Receiver-aware call and extern-symbol rule for colliding names that cannot be matched
/// by bare identifier without colliding with safe APIs (e.g. `fsopen.openFile`, `fsopen.openDir`).
pub const ReceiverAwareCalls = struct {
    /// Module name whose `@import("<module>")` aliases are allowed as direct receivers of
    /// `owner_module_methods` (e.g. `"fsopen"`).
    allowed_import_module: []const u8,
    /// Method/function names allowed ONLY when accessed directly on an unshadowed tracked
    /// `@import(allowed_import_module)` alias (or direct `@import(allowed_import_module)`).
    /// Any other `.name`, bare `name`, or `@field(recv, "name")` outside owners is a hit.
    owner_module_methods: []const []const u8 = &.{},
};

/// Classification of an entry in `ALLOWED_STD_PATHS` for `StdPathGate` (`FS-N`).
pub const StdPathKind = enum {
    /// Path and everything below it are free in any position (binding included).
    subtree,
    /// Exact path only, only as a direct callee or in a type position; cannot be bound.
    member,
    /// Exact parent + last-segment prefix, with `member` position rules.
    member_prefix,
    /// Exact path only, only in a type position (parameter, field, return, or annotation).
    type,
    /// Type or constant namespace that is free at this path and everything below it.
    constant,
    /// Governed by another zigcheck row (`owner_row_id`): free at that row's owners and
    /// allow-row sites (matched by `allow_name` or last segment), and a finding of that row
    /// everywhere else.
    owned,
};

pub const StdPathEntry = struct {
    /// Dotted path after `std.` (e.g. `"mem"`, `"Io"`, `"c.pthread_"`, `"c.getenv"`).
    path: []const u8,
    kind: StdPathKind,
    /// For `.owned` only: target zigcheck row ID (e.g. `"ENV-1a"`, `"ENV-1b"`, `"PLG-DLOPEN"`).
    owner_row_id: ?[]const u8 = null,
    /// For `.owned` only: optional allow-row / owner-name override when the owning row keys on
    /// an ancestor segment rather than the last segment of `path` (e.g. `"DynLib"` for
    /// `DynLib.open`, `"Environ"` for `process.Environ.Map` / `Map.init` / `createMap`).
    /// Defaults to the last dot-separated segment of `path`.
    allow_name: ?[]const u8 = null,
    /// For `.owned` only: when true, only type positions are permitted.
    type_only: bool = false,
    /// For `.owned` only: when true, value positions are permitted. Needed solely for global
    /// environment variables (`std.c.environ`, `std.os.environ`, `std.testing.environ`) that are
    /// read as values rather than called or referenced as types.
    allow_value: bool = false,
};

/// Deny-by-default gate over all `std.*` references outside `packages/fsopen` (`FS-N`, #755).
pub const StdPathGate = struct {
    allowed_paths: []const StdPathEntry,
};

/// D5 owner row for `ExternGate` (`FS-N5` / `OBJC-POOL-1`): allows extern declarations in `path`
/// whose symbol name matches either the `names_only_in_owners` list of `plg_row_id` or one of
/// `prefixes` (and optionally restricted to declarations under `decl`).
/// An owner row with 0 hits fails with `ZC-STALE`.
pub const ExternOwnerRow = struct {
    path: []const u8,
    plg_row_id: ?[]const u8 = null,
    /// Optional declaration path prefix (e.g. `"c_raw"`, `"c_ffi"`, `"raw_pool"`).
    decl: []const u8 = "",
    /// Symbol-name prefixes allowed when `plg_row_id` is null.
    prefixes: []const []const u8 = &.{},
    /// When true, `pub extern` declarations matching this owner row are permitted (e.g. `metal.zig`).
    allow_pub: bool = false,
    /// When true and `decl` is non-empty, the enclosing container declaration named `decl` must not be `pub`.
    forbid_pub_container: bool = false,
};

/// Whole-repository deny-by-default gate over every `extern` symbol declaration (`extern "..." fn|var|const`,
/// bare `extern fn|var|const`) and `@extern(...)` (`FS-N5`, #755 rev 2.2; `OBJC-POOL-1`, #906).
/// `extern struct`, `extern union`, and `extern enum` are layout types and not sites.
pub const ExternGate = struct {
    exempt_prefixes: []const []const u8 = &.{},
    /// When non-empty, only extern symbols matching one of these prefixes are checked by this row.
    /// Unnamed extern fn declarations and non-literal `@extern` `.name` still fail closed.
    match_prefixes: []const []const u8 = &.{},
    owner_rows: []const ExternOwnerRow = &.{},
};

/// Restricts member access on `@import(mod)` aliases (and direct `@import(mod).x`) to approved
/// member-name prefixes (types/constants only, never called), refusing fn-decl access,
/// non-literal `@field`, and alias escapes outside `@hasDecl` / `@typeInfo` (`OBJC-POOL-2`, #906).
pub const ImportMemberGate = struct {
    import_modules: []const []const u8,
    allowed_member_prefixes: []const []const u8,
};

/// One callee checked by `LiteralArg` (0-based argument index of the required struct literal).
pub const LiteralArgCallee = struct {
    name: []const u8,
    arg_index: usize,
};

/// Requires every call to listed `<alias>.<callee>(...)` (where `<alias>` is bound to
/// `@import(import_module)`) to pass a literal struct initializer at `arg_index` with a literal
/// enum tag for `tag_field`. Fails closed if `@import(import_module)` escapes, is shadowed,
/// or if `<alias>.<callee>` is taken as a function value or accessed via `@field`.
/// Tags in `audited_tags` emit allowlistable hits keyed by the tag name.
pub const LiteralArg = struct {
    import_module: []const u8,
    callees: []const LiteralArgCallee,
    tag_field: []const u8 = "source",
    /// Optional struct type name accepted in typed struct literals (e.g. `"Policy"` for
    /// `fsopen.Policy{ ... }`). Anonymous `.{ ... }` is always accepted.
    struct_type_name: ?[]const u8 = null,
    /// Enum tag names that require an allowlist entry (keyed by the tag name).
    audited_tags: []const []const u8 = &.{},
    /// Enum tag names permitted without an allowlist entry. When non-empty, any tag not in
    /// `audited_tags` or `allowed_tags` fails closed.
    allowed_tags: []const []const u8 = &.{},
    /// Module member names (e.g. `"statFollow"`) that unconditionally follow symlinks without
    /// taking a `Policy` argument. Every direct call requires an allowlist entry keyed by the
    /// callee name; taking one as a function value or escaping via `@field` fails closed.
    audited_callees: []const []const u8 = &.{},
};

/// Forbids error-handling forms (`catch`, error-union `if`/`while` `else |err|` branches, and
/// switch arms inside them) that can complete without returning an error (QP-OR-2).
///
/// Exempts `catch {}` on direct calls whose callee name is in `cleanup_callees` (best-effort
/// deletes and closes where an error cannot change a decision).
pub const NoErrorDroppingHandlers = struct {
    cleanup_callees: []const []const u8 = &.{},
};

/// Matches decoded string literals against exact values, prefixes, and/or suffixes (optionally ASCII
/// case-insensitive), confining matching literals to the row's declared owners (#366 Proof Test 9, #306 PS-6).
pub const StringsMatchOnlyInOwners = struct {
    exact: []const []const u8 = &.{},
    prefixes: []const []const u8 = &.{},
    suffixes: []const []const u8 = &.{},
    /// Anywhere in the string. `ignore_case` holds here too.
    contains: []const []const u8 = &.{},
    ignore_case: bool = false,
};

/// Forbids calling or accessing listed methods (e.g. `.writer`, `.writePositional`,
/// `.writePositionalAll`) on the result of listed factory calls (e.g. `stdout`, `stderr`),
/// whether chained directly (`std.Io.File.stdout().writer(...)`), via a local alias
/// (`const out = std.Io.File.stdout(); out.writer(...)`), or via `@field(...)` (#1075).
pub const NoMethodOnCallResult = struct {
    factory_callees: []const []const u8,
    forbidden_methods: []const []const u8,
};

/// Forbids direct field access (`p.<field>`, `@field(p, ...)`) or dereference (`p.*`) on
/// `*const` / `?*const` pointers to listed plugin ABI struct types outside declared owners
/// (`PLG-COPYIN`, #896), forcing plugin-to-host reads through `plugin_boundary.copyIn`.
pub const NoPtrFieldAccessOnAbiTypes = struct {
    abi_type_names: []const []const u8,
};

/// Forbids a hardcoded integer literal (e.g. `1024`) as a threadgroup launch size in
/// `launchThreadgroups`/`launchThreads`/`dispatchThreadgroups`/`dispatchThreads` or `tg_x`/`tg2`
/// launch-size bindings outside declared owners (#1293 follow-up).
pub const NoLiteralLaunchSize = struct {
    forbidden_value: u64 = 1024,
};

/// Forbids a call of a listed callee whose argument at `arg_index` names one of `arg_names`, as an
/// identifier (`m.MANIFEST_FILE`) or as a whole string literal. It does not follow a local alias.
pub const NoCallWithArg = struct {
    callees: []const LiteralArgCallee,
    arg_names: []const []const u8,
};

/// Enforces Rule EP-1 (error-path test coverage, test-root listing, and shrink-only uncovered
/// ratchet) across one package scope.
pub const ErrorPathCoverage = struct {
    package_name: []const u8,
    test_roots: []const []const u8,
    test_support: []const []const u8 = &.{},
    uncovered: []const Site = &.{},
};

/// Syntactic rule kinds evaluated over `std.zig.Ast`.
pub const Rule = union(enum) {
    no_builtin: []const []const u8,
    no_embed_suffixes: []const []const u8,
    names_only_in_owners: NamesOnlyInOwners,
    align_only_names: []const []const u8,
    strings_only_in_owners: []const []const u8,
    strings_match_only_in_owners: StringsMatchOnlyInOwners,
    no_binop_on_field: NoBinopOnField,
    forbid_names_in_decls: ForbidNamesInDecls,
    no_self_after_rmw: NoSelfAfterRmw,
    untrusted_git_subcommands: UntrustedGitSubcommands,
    receiver_aware_calls: ReceiverAwareCalls,
    literal_arg: LiteralArg,
    std_path_gate: StdPathGate,
    extern_gate: ExternGate,
    import_member_gate: ImportMemberGate,
    no_inline_asm: void,
    no_error_dropping_handlers: NoErrorDroppingHandlers,
    no_method_on_call_result: NoMethodOnCallResult,
    no_ptr_field_access_on_abi_types: NoPtrFieldAccessOnAbiTypes,
    /// Forbids raw `*` / `*%` / `*|*` inside `.len` comparisons and `for (a..b)` range bounds
    /// outside owners so shape-product guards go through a checked helper (#1140).
    no_raw_mul_in_len_guard: void,
    no_literal_launch_size: NoLiteralLaunchSize,
    no_call_with_arg: NoCallWithArg,
    no_unrecorded_neg_one_return: void,
    /// Forbids `@intCast` / `@bitCast` of an offset- or stride-named operand into a slice index,
    /// `@as(usize, ...)`, a `usize` local or a `usize` call argument outside owners (HV-1, #1457).
    no_offset_to_unsigned_index: void,
    /// Forbids `x.field = .{ ... try ... }` and `x.* = .{ ... try ... }`. The literal is written in place, so an
    /// optional or a union can already be set when the `try` fails, and a cleanup then frees garbage (QP-LIT-1).
    no_try_in_assigned_literal: void,
    error_path_coverage: ErrorPathCoverage,
};

/// One owner-rule row in `table.zig`.
pub const Row = struct {
    id: []const u8,
    added_by: []const u8,
    /// Path prefixes. A general rule has `""`, the entire repo, and names its exceptions in `except`: a list of
    /// folders loses a file that moves to another folder (#1644).
    scope: []const []const u8,
    owners: []const Site = &.{},
    allow: []const Allow = &.{},
    except: []const Except = &.{},
    /// `test` blocks are skipped by default; filenames (such as `*_test.zig`) are never exempted.
    include_tests: bool = false,
    /// Advisory lint marker when the primary guarantee is a compile-time form.
    lint: bool = false,
    rule: Rule,
};

/// The one scope matcher for rows and their entries. `""` matches every path. An entry that ends in `/` matches every
/// path below it. Any other entry matches that exact path or a path below it, never a longer name: `src/foo` does not
/// match `src/foobar.zig`.
pub fn pathInScope(rel_path: []const u8, scope: []const []const u8) bool {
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

pub const TreeOptions = struct {
    walk: walk.WalkOptions = .{},
    /// `root_dir` is the whole Quicksilver repository, so `MU-2` and `MLX-ATTR` run and report a missing input file.
    /// A fixture tree passes false. It is never derived from the files found: a moved file must not turn a check off.
    whole_repo: bool = true,
};

/// Walks `root_dir`, checks every `.zig` file against `rows` and `computed_allow`, and enforces
/// `ZC-SCOPE` / `ZC-STALE` across the whole tree.
pub fn checkTreeWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    opts: TreeOptions,
    rows: []const Row,
    computed_allow: []const Allow,
) !Report {
    var report: Report = .{};
    errdefer report.deinit(allocator);

    var tree = try walk.collectTree(allocator, io, root_dir, opts.walk, &report);
    defer tree.deinit(allocator);

    var state = try rules.RunState.init(allocator, rows, computed_allow);
    defer state.deinit(allocator);
    state.each_path_entry = true;

    for (tree.files.items) |f| {
        try rules.checkBytes(allocator, f.rel_path, f.bytes, rows, computed_allow, &state, &report);
    }
    try state.finalize(allocator, rows, computed_allow, &report);
    if (opts.whole_repo) try kernel_coverage.checkRepoFiles(allocator, tree.files.items, &report);
    if (opts.whole_repo) try import_closure.checkRepoFiles(allocator, tree.files.items, &report);
    try zon_paths.checkTreeMetadata(allocator, &tree, &report);
    if (opts.whole_repo) try mlx_attribution.checkRepoTree(allocator, tree.attr_files.items, tree.mlx_kernel_names.items, tree.all_dirs.items, &report);
    if (opts.whole_repo) try checkRoots(allocator, tree.all_dirs.items, opts.walk.extra_skip_root_dir, &report);
    try vendored_json.checkMaterializedMlxServe(allocator, io, root_dir, &report);
    return report;
}

const ROOTS_TSV = "tools/zigcheck/roots.tsv";

/// `ZC-ROOT`: every top-level folder that holds a walked file is a row of `roots.tsv`, every row is such a folder,
/// and the skipped toolchain folder is not a row.
fn checkRoots(allocator: std.mem.Allocator, all_dirs: []const []const u8, skip_root_dir: ?[]const u8, report: *Report) !void {
    if (skip_root_dir) |s| if (roots.kindOf(s) != null) {
        const msg = try std.fmt.allocPrint(allocator, "the run skips '{s}' as a toolchain folder, but " ++ ROOTS_TSV ++ " lists it", .{s});
        defer allocator.free(msg);
        try report.addFinding(allocator, s, 1, 1, "ZC-ROOT", msg, "");
    };
    for (all_dirs) |d| {
        if (std.mem.indexOfScalar(u8, d, '/') != null or roots.kindOf(d) != null) continue;
        const msg = try std.fmt.allocPrint(allocator, "top-level folder '{s}' is not in " ++ ROOTS_TSV ++ "; add it with its kind, or to .gitignore if it holds no sources", .{d});
        defer allocator.free(msg);
        try report.addFinding(allocator, d, 1, 1, "ZC-ROOT", msg, "");
    }
    for (roots.all) |r| {
        for (all_dirs) |d| {
            if (std.mem.eql(u8, d, r.name)) break;
        } else {
            const msg = try std.fmt.allocPrint(allocator, ROOTS_TSV ++ " lists '{s}', which holds no file", .{r.name});
            defer allocator.free(msg);
            try report.addFinding(allocator, ROOTS_TSV, 1, 1, "ZC-ROOT", msg, "");
        }
    }
}

test "ZC-ROOT: an unlisted top-level folder and a row without a folder are findings" {
    const a = std.testing.allocator;
    var dirs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer dirs.deinit(a);
    for (roots.all) |r| try dirs.append(a, r.name);
    try dirs.append(a, "packages/quickpack");
    {
        var rep: Report = .{};
        defer rep.deinit(a);
        try checkRoots(a, dirs.items, "zig-x86_64-linux-0.17.1", &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
    {
        var rep: Report = .{};
        defer rep.deinit(a);
        try checkRoots(a, dirs.items, "tools", &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("tools", rep.findings.items[0].path);
    }
    try dirs.append(a, "zz unlisted");
    _ = dirs.orderedRemove(0);
    var rep: Report = .{};
    defer rep.deinit(a);
    try checkRoots(a, dirs.items, null, &rep);
    try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
    try std.testing.expectEqualStrings("zz unlisted", rep.findings.items[0].path);
    try std.testing.expectEqualStrings(ROOTS_TSV, rep.findings.items[1].path);
}

test "error-path: checkRoots" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            var rep: Report = .{};
            defer rep.deinit(a);
            try checkRoots(a, &.{ "zz unlisted", "tools" }, "tools", &rep);
        }
    }.f, .{});
    try std.testing.expect(runs >= 2);
}

pub const PackageUncovered = struct {
    package_name: []const u8,
    entries: std.ArrayListUnmanaged(ep1.UncoveredEntry),

    pub fn deinit(self: *PackageUncovered, allocator: std.mem.Allocator) void {
        for (self.entries.items) |*e| e.deinit(allocator);
        self.entries.deinit(allocator);
    }
};

/// Walks `root_dir` and collects all currently uncovered EP-1 units per package, sorted by
/// `(path, decl)` for generating `tools/zigcheck/ep1_uncovered.zig`.
pub fn listUncoveredWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    opts: walk.WalkOptions,
    rows: []const Row,
    computed_allow: []const Allow,
) !std.ArrayListUnmanaged(PackageUncovered) {
    var report: Report = .{};
    defer report.deinit(allocator);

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

    var out: std.ArrayListUnmanaged(PackageUncovered) = .empty;
    errdefer {
        for (out.items) |*p| p.deinit(allocator);
        out.deinit(allocator);
    }
    try ep1.finalize(allocator, rows, &state.ep1_state, &report, &out);
    return out;
}

test "error-path: listUncoveredWithOptions" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "pkg/src");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg/src/a.zig",
        .data = "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator) !void { _ = al; }\n",
    });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, root_path: []const u8, test_io: std.Io) !void {
            const rows = [_]Row{.{
                .id = "EP-1-root-test",
                .added_by = "#962",
                .scope = &.{"pkg/src/"},
                .rule = .{
                    .error_path_coverage = .{
                        .package_name = "pkg",
                        .test_roots = &.{"pkg/src/a.zig"},
                        .uncovered = &.{},
                    },
                },
            }};
            var pkgs = try listUncoveredWithOptions(a, test_io, root_path, .{}, &rows, &.{});
            defer {
                for (pkgs.items) |*p| p.deinit(a);
                pkgs.deinit(a);
            }
        }
    }.runCheck, .{ dir_path, io });
    try std.testing.expect(runs >= 5);
}
