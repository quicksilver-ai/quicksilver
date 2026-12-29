// SPDX-License-Identifier: Apache-2.0

//! `qsrv check-abi` (#2146): checks that `qsrv` can use an engine library, without weights or a server.
//!
//! The checks run in a child process, so a plugin that crashes, exits or hangs is a failed check. The child
//! writes one JSON line per check, in the order of `Id`. A missing line is the check that ended it.

const std = @import("std");
const fsopen = @import("fsopen");
const pb = @import("plugin_boundary");
const qe = @import("quickengine");
const qd = @import("quickdevice");
const engine_host = @import("engine_host.zig");
const recipes = @import("recipes.zig");

const Allocator = std.mem.Allocator;
const EngineLibrary = engine_host.EngineLibrary;

pub const WORKER_COMMAND = "check-abi-worker";
const REGISTERED_COUNT_SYMBOL = "qs_engine_registered_model_count";
const MAX_WORKER_OUTPUT: usize = 4 << 20;

pub const Id = enum {
    load,
    symbol,
    table,
    small_table,
    budget_hook,
    model_registered,
    options,
    open_missing_model,
    open_bad_options,
    recipes,
};

pub const Status = enum { pass, fail, skip };

pub const Check = struct {
    id: Id,
    status: Status,
    detail: []const u8,
};

pub const Report = struct {
    schema: []const u8 = "qsrv.check_abi.v1",
    library: []const u8,
    /// "v2", "mlx_serve_engine_v1", or null if the library offers neither.
    abi: ?[]const u8,
    ok: bool,
    checks: []const Check,
};

pub const WorkerArgs = struct {
    library: []const u8,
    /// Empty for a library that was given by its path.
    package_dir: []const u8,
    backend: []const u8,
    /// An empty folder, used as a model folder without a model.
    empty_dir: []const u8,
    timeout_s: u32,
};

const WorkerLine = struct {
    check: Check,
    abi: ?[]const u8,
};

// ── Parent ───────────────────────────────────────────────────────────────────

/// Runs the checks in a child of this program. `arena` owns the report.
pub fn run(io: std.Io, arena: Allocator, self_exe: []const u8, library: []const u8, package_dir: ?[]const u8, backend: ?[]const u8, timeout_s: u32) !Report {
    const empty_dir = try fsopen.makeTempDir(arena, "/tmp", "qsrv-check-abi-");
    defer fsopen.deleteRelTreeBestEffort(arena, empty_dir);

    var child = try std.process.spawn(io, .{
        .argv = &.{
            self_exe,
            WORKER_COMMAND,
            library,
            package_dir orelse "",
            backend orelse "",
            empty_dir,
            try std.fmt.allocPrint(arena, "{d}", .{timeout_s}),
        },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .inherit,
    });
    var rbuf: [4096]u8 = undefined;
    var reader = child.stdout.?.reader(io, &rbuf);
    const out = reader.interface.allocRemaining(arena, .limited(MAX_WORKER_OUTPUT)) catch |err| {
        child.kill(io);
        return err;
    };
    const term = try child.wait(io);

    const ids = comptime std.enums.values(Id);
    var checks: std.ArrayList(Check) = .empty;
    var abi: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, out, '\n');
    while (checks.items.len < ids.len) {
        const text = lines.next() orelse break;
        const line = std.json.parseFromSliceLeaky(WorkerLine, arena, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break,
        };
        if (line.check.id != ids[checks.items.len]) break;
        abi = line.abi;
        try checks.append(arena, line.check);
    }
    if (checks.items.len < ids.len) {
        const why = switch (term) {
            .exited => |code| try std.fmt.allocPrint(arena, "the plugin ended the process with exit code {d}", .{code}),
            .signal => |sig| if (sig == .ALRM)
                try std.fmt.allocPrint(arena, "the plugin did not return within {d} s", .{timeout_s})
            else
                try std.fmt.allocPrint(arena, "the plugin crashed (signal {d})", .{@backingInt(sig)}),
            else => "the plugin stopped the process",
        };
        try checks.append(arena, .{ .id = ids[checks.items.len], .status = .fail, .detail = why });
        for (ids[checks.items.len..]) |id| {
            try checks.append(arena, .{ .id = id, .status = .skip, .detail = "not run: an earlier check ended the process" });
        }
    }

    var ok = true;
    for (checks.items) |c| ok = ok and c.status != .fail;
    return .{ .library = library, .abi = abi, .ok = ok, .checks = checks.items };
}

pub fn writeReport(w: *std.Io.Writer, arena: Allocator, report: *const Report, json: bool) !void {
    if (json) {
        try std.json.Stringify.value(report.*, .{}, w);
        return w.writeByte('\n');
    }
    try w.print("qsrv check-abi: {s} (ABI {s})\n", .{
        try recipes.escapeTerminalControls(arena, report.library),
        report.abi orelse "unknown",
    });
    var failed: usize = 0;
    var skipped: usize = 0;
    for (report.checks) |c| {
        const label = switch (c.status) {
            .pass => "ok",
            .fail => "FAIL",
            .skip => "skip",
        };
        failed += @intFromBool(c.status == .fail);
        skipped += @intFromBool(c.status == .skip);
        try w.print("  {s:<5} {s:<19} {s}\n", .{ label, @tagName(c.id), try recipes.escapeTerminalControls(arena, c.detail) });
    }
    try w.print("{d} passed, {d} failed, {d} skipped\n", .{ report.checks.len - failed - skipped, failed, skipped });
}

// ── Child ────────────────────────────────────────────────────────────────────

const Worker = struct {
    arena: Allocator,
    io: std.Io,
    args: WorkerArgs,
    out: *std.Io.Writer,
    abi: ?[]const u8 = null,

    fn report(self: *Worker, id: Id, status: Status, comptime fmt: []const u8, args: anytype) !void {
        const text = try std.fmt.allocPrint(self.arena, fmt, args);
        const line: WorkerLine = .{
            .abi = self.abi,
            .check = .{
                .id = id,
                .status = status,
                .detail = if (std.unicode.utf8ValidateSlice(text)) text else "the reason is not valid UTF-8",
            },
        };
        try std.json.Stringify.value(line, .{}, self.out);
        try self.out.writeByte('\n');
        try self.out.flush();
        // The next check has the whole limit again.
        _ = std.c.alarm(self.args.timeout_s);
    }

    fn skipAll(self: *Worker, ids: []const Id, why: []const u8) !void {
        for (ids) |id| try self.report(id, .skip, "{s}", .{why});
    }

    fn checkLibrary(self: *Worker) !?qe.OptionsSchema {
        var why: qe.OptionsDiagnostic = .{};
        var library = EngineLibrary.load(self.arena, self.args.library, null) catch |err| {
            switch (err) {
                error.OutOfMemory => return err,
                error.HostOsTooOld => try self.report(.load, .fail, "the library {s}", .{EngineLibrary.lastLoadError()}),
                else => try self.report(.load, .fail, "the library does not load: {s}", .{EngineLibrary.lastLoadError()}),
            }
            try self.skipAll(&.{ .symbol, .table, .small_table, .budget_hook, .model_registered, .options, .open_missing_model, .open_bad_options }, "the library did not load");
            return null;
        };
        try self.report(.load, .pass, "the library loads", .{});

        const abi_opt: ?engine_host.PluginAbi = library.findAbi(&why) catch null;
        var table_opt: ?engine_host.PluginTable = null;
        if (abi_opt) |abi| {
            self.abi = switch (abi) {
                .v2 => "v2",
                .v1_compat => qe.legacy_mlx_serve_symbol,
            };
            try self.report(.symbol, .pass, "{s}", .{switch (abi) {
                .v2 => qe.init_symbol,
                .v1_compat => qe.legacy_mlx_serve_symbol ++ ", which qsrv serves through its compatibility reader",
            }});
            table_opt = library.readTable(abi, &why) catch null;
            if (table_opt != null) {
                try self.report(.table, .pass, "size, version and functions are right", .{});
            } else {
                try self.report(.table, .fail, "{s}", .{why.message()});
            }
            switch (abi) {
                .v2 => |init_fn| try self.checkSmallTable(init_fn),
                .v1_compat => try self.report(.small_table, .skip, "this ABI has no init function", .{}),
            }
        } else {
            try self.report(.symbol, .fail, "{s}", .{why.message()});
            try self.skipAll(&.{ .table, .small_table }, "there is no engine table");
        }

        if (library.budgetSetter(&why)) |setter| {
            if (setter != null) {
                try self.report(.budget_hook, .pass, "qsrv can set the memory budget", .{});
            } else {
                try self.report(.budget_hook, .skip, "the library has no qs_ext_set_memory_budget", .{});
            }
        } else |_| try self.report(.budget_hook, .fail, "{s}; qsrv refuses it with --memory-budget-mb", .{why.message()});

        try self.checkRegistered(library, table_opt);

        var schema: ?qe.OptionsSchema = null;
        if (library.readOptionsSchema(self.arena, &why)) |list| {
            schema = list;
            if (list) |s| {
                try self.report(.options, .pass, "{d} options", .{s.options.len});
            } else {
                try self.report(.options, .skip, "the library has no " ++ qe.OPTIONS_SCHEMA_SYMBOL, .{});
            }
        } else |err| {
            if (err == error.OutOfMemory) return err;
            try self.report(.options, .fail, "{s}", .{why.message()});
        }

        if (table_opt == null) {
            try self.skipAll(&.{ .open_missing_model, .open_bad_options }, "there is no engine table");
            return schema;
        }
        const missing = try std.fs.path.join(self.arena, &.{ self.args.empty_dir, "missing" });
        try self.checkRefusals(.open_missing_model, library, &.{
            .{ .name = "a missing model folder", .cfg = .{ .model_dir = missing } },
            .{ .name = "an empty model folder", .cfg = .{ .model_dir = self.args.empty_dir } },
        });
        try self.checkRefusals(.open_bad_options, library, &.{
            .{ .name = "options that are not JSON", .cfg = .{ .model_dir = missing, .options_json = "{\"" } },
            .{ .name = "an unknown option", .cfg = .{ .model_dir = missing, .options_json = "{\"qsrv_check_abi_unknown\":1}" } },
        });
        return schema;
    }

    /// `init` must refuse a table that is too small and write nothing past `cap`.
    fn checkSmallTable(self: *Worker, init_fn: qe.EnginePluginInitV2Fn) !void {
        const canary: u8 = 0xa5;
        for ([_]u32{ 0, @sizeOf(qe.Engine) - 8 }) |cap| {
            var table: [@sizeOf(qe.Engine)]u8 align(@alignOf(qe.Engine)) = @splat(canary);
            var written: u32 = 0;
            const rc = init_fn(@ptrCast(&table), cap, &written);
            if (rc == 0) return self.report(.small_table, .fail, qe.init_symbol ++ " accepts a table of {d} bytes; it must refuse less than {d}", .{ cap, @sizeOf(qe.Engine) });
            if (!std.mem.allEqual(u8, table[cap..], canary)) {
                return self.report(.small_table, .fail, qe.init_symbol ++ " writes past the end of a table of {d} bytes", .{cap});
            }
        }
        try self.report(.small_table, .pass, "a table that is too small is refused", .{});
    }

    fn checkRegistered(self: *Worker, library: EngineLibrary, table: ?engine_host.PluginTable) !void {
        if (table == null) return self.report(.model_registered, .skip, "there is no engine table", .{});
        const sym = pb.lookupSymbol(library.image, REGISTERED_COUNT_SYMBOL);
        if (table.? != .v2 or sym == null or !pb.acceptCode(library.image, @intFromPtr(sym.?))) {
            return self.report(.model_registered, .skip, "the library does not use quickengine's model registry", .{});
        }
        const count_fn: *const fn () callconv(.c) usize = @ptrCast(@alignCast(sym.?));
        const n = count_fn();
        if (n == 0) return self.report(.model_registered, .fail, "no model is registered; call qs_engine_register_model before " ++ qe.init_symbol ++ " returns", .{});
        try self.report(.model_registered, .pass, "{d} registered", .{n});
    }

    const OpenCase = struct { name: []const u8, cfg: engine_host.OpenConfig };

    fn checkRefusals(self: *Worker, id: Id, library: EngineLibrary, cases: []const OpenCase) !void {
        var reason: []const u8 = "";
        for (cases) |case| {
            var verdict: qe.Verdict = .{};
            const opened = engine_host.EngineHost.openLibrary(self.arena, library, case.cfg, 0, &verdict, null, null);
            if (opened) |host_val| {
                var host = host_val;
                host.close();
                return self.report(id, .fail, "open accepts {s}", .{case.name});
            } else |err| switch (err) {
                error.OutOfMemory => return err,
                error.EngineOpenFailed => {},
                else => return self.report(id, .fail, "open accepts {s}, then qsrv refuses the engine ({s})", .{ case.name, @errorName(err) }),
            }
            reason = try self.arena.dupe(u8, verdict.whySlice());
            const problem: ?[]const u8 = if (std.mem.eql(u8, reason, qe.Verdict.invalid_why))
                "a verdict that has an unknown code or a reason without an end"
            else if (verdict.isOk())
                "the code QS_VERDICT_OK"
            else if (reason.len == 0)
                "no reason"
            else if (!std.unicode.utf8ValidateSlice(reason))
                "a reason that is not UTF-8"
            else
                null;
            if (problem) |p| return self.report(id, .fail, "open refuses {s} with {s}", .{ case.name, p });
        }
        try self.report(id, .pass, "refused: {s}", .{reason});
    }

    fn checkRecipes(self: *Worker, schema: ?*const qe.OptionsSchema) !void {
        if (self.args.package_dir.len == 0) return self.report(.recipes, .skip, "a library path has no package; run it in the package folder or give the package name", .{});

        var conflict: qd.devmatch.SealConflict = undefined;
        var detail: ?[]u8 = null;
        const set = recipes.loadServeRecipeSetWithEmbeddedDetail(self.arena, self.io, &.{}, self.args.package_dir, null, &conflict, &detail, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return self.report(.recipes, .fail, "{s} ({s})", .{ detail orelse "the recipes do not load", @errorName(err) });
        };

        var with_options: usize = 0;
        for (set.recipes) |r| {
            var diag: recipes.Diagnostic = .{};
            const serve = recipes.parseServeBlock(self.arena, r.payload_raw, r.path, &diag) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return self.report(.recipes, .fail, "{s}: {s}", .{ r.path, diag.message() });
            };
            const options = serve.engine_options_json orelse continue;
            // Another backend can have another library, with other options.
            if (r.target.endpoint) |ep| if (!std.mem.eql(u8, ep, self.args.backend)) continue;
            const list = schema orelse continue;
            var why: qe.OptionsDiagnostic = .{};
            qe.validateOptionsJson(self.arena, list, options, &why) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return self.report(.recipes, .fail, "{s}: {s}", .{ r.path, why.message() });
            };
            with_options += 1;
        }

        var ignored: std.ArrayList(u8) = .empty;
        for (set.skipped, 0..) |s, i| try ignored.print(self.arena, "{s}{s}", .{ if (i == 0) "; ignored: " else ", ", s.path });
        try self.report(.recipes, if (set.recipes.len == 0) .skip else .pass, "{d} recipes read; engine options checked in {d}, for {s} only{s}", .{
            set.recipes.len, with_options, self.args.backend, ignored.items,
        });
    }
};

/// The child's program. It does not return to code that a plugin's exit handlers could disturb.
pub fn runWorker(io: std.Io, arena: Allocator, args: WorkerArgs) !noreturn {
    // What the plugin prints to stdout goes to stderr. Only the report uses the pipe.
    const report_fd = std.c.dup(std.posix.STDOUT_FILENO);
    if (report_fd < 0 or std.c.dup2(std.posix.STDERR_FILENO, std.posix.STDOUT_FILENO) < 0) return error.DupFailed;

    // The limit of each check: SIGALRM ends the process. A parent can have left it ignored.
    std.posix.sigaction(.ALRM, &.{ .handler = .{ .handler = std.posix.SIG.DFL }, .mask = std.posix.sigemptyset(), .flags = 0 }, null);
    _ = std.c.alarm(args.timeout_s);

    var buf: [4096]u8 = undefined;
    var out = fsopen.asInheritFile(report_fd).writerStreaming(io, &buf);
    var worker: Worker = .{ .arena = arena, .io = io, .args = args, .out = &out.interface };
    const schema = try worker.checkLibrary();
    try worker.checkRecipes(if (schema) |*s| s else null);
    std.c._exit(0);
}
