// SPDX-License-Identifier: Apache-2.0

//! `qsrv check-abi` (#2146): checks that `qsrv` can use an engine library, without weights or a server.
//!
//! The checks run in a child process, so a plugin that crashes, exits or hangs is a failed check. The child
//! writes `started`, then one JSON line per check, in the order of `Id`. A missing line is the check that ended it.
//! It is an error of `qsrv`, and no failed check, if `started` is missing or the child says `stopped`.
//! The parent keeps the time limit, because a plugin can block signals in its own process.

const std = @import("std");
const fsopen = @import("fsopen");
const pb = @import("plugin_boundary");
const qe = @import("quickengine");
const qd = @import("quickdevice");
const qsyaml = @import("qsyaml");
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
};

const WorkerLine = union(enum) {
    /// From here on, plugin code can end the child.
    started,
    checked: struct { check: Check, abi: ?[]const u8 },
    /// An error of the child itself, not of the plugin.
    stopped,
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
        },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .inherit,
    });
    const reading = readChecks(io, arena, child.stdout.?.handle, timeout_s);
    // Not `Child.kill`: it sends SIGTERM, which a plugin can block. A child that has ended keeps its own status.
    std.posix.kill(child.id.?, .KILL) catch |err| switch (err) {
        error.ProcessNotFound => {},
        else => return err,
    };
    const term = try child.wait(io);
    const read = try reading;
    if (!read.started) return error.ChecksStopped;

    const ids = comptime std.enums.values(Id);
    var checks = read.checks;
    if (checks.items.len < ids.len) {
        const why = if (read.timed_out)
            try std.fmt.allocPrint(arena, "the plugin did not return within {d} s", .{timeout_s})
        else switch (term) {
            .exited => |code| try std.fmt.allocPrint(arena, "the plugin ended the process with exit code {d}", .{code}),
            .signal => |sig| try std.fmt.allocPrint(arena, "the plugin crashed (signal {d})", .{@backingInt(sig)}),
            else => "the plugin stopped the process",
        };
        try checks.append(arena, .{ .id = ids[checks.items.len], .status = .fail, .detail = why });
        for (ids[checks.items.len..]) |id| {
            try checks.append(arena, .{ .id = id, .status = .skip, .detail = "not run: an earlier check ended the process" });
        }
    }

    var ok = true;
    for (checks.items) |c| ok = ok and c.status != .fail;
    return .{ .library = library, .abi = read.abi, .ok = ok, .checks = checks.items };
}

const Read = struct {
    started: bool = false,
    checks: std.ArrayList(Check) = .empty,
    abi: ?[]const u8 = null,
    timed_out: bool = false,
};

/// Reads the child's lines until each check has one, the pipe ends, or `timeout_s` passes without a new line.
fn readChecks(io: std.Io, arena: Allocator, fd: std.posix.fd_t, timeout_s: u32) !Read {
    const ids = comptime std.enums.values(Id);
    const limit_ns = @as(i96, timeout_s) * std.time.ns_per_s;
    var read: Read = .{};
    var text: std.ArrayList(u8) = .empty;
    var line_start: usize = 0;
    var deadline_ns = std.Io.Clock.awake.now(io).nanoseconds + limit_ns;
    while (true) {
        while (std.mem.indexOfScalarPos(u8, text.items, line_start, '\n')) |line_end| {
            const line = qsyaml.json.parseFromSliceLeaky(WorkerLine, arena, text.items[line_start..line_end], .{ .allocate = .alloc_always }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return read,
            };
            line_start = line_end + 1;
            deadline_ns = std.Io.Clock.awake.now(io).nanoseconds + limit_ns;
            const checked = switch (line) {
                .started => {
                    read.started = true;
                    continue;
                },
                .checked => |c| c,
                .stopped => return error.ChecksStopped,
            };
            if (checked.check.id != ids[read.checks.items.len]) return read;
            read.abi = checked.abi;
            try read.checks.append(arena, checked.check);
            if (read.checks.items.len == ids.len) return read;
        }

        const left_ns = @max(0, deadline_ns - std.Io.Clock.awake.now(io).nanoseconds);
        const left_ms = std.math.lossyCast(i32, @divFloor(left_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms));
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        if (try std.posix.poll(&pfd, left_ms) == 0) {
            if (left_ms > 0) continue;
            read.timed_out = true;
            return read;
        }
        var buf: [4096]u8 = undefined;
        const n = try std.posix.read(fd, &buf);
        if (n == 0) return read;
        if (text.items.len + n > MAX_WORKER_OUTPUT) return error.StreamTooLong;
        try text.appendSlice(arena, buf[0..n]);
    }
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

fn writeLine(out: *std.Io.Writer, line: WorkerLine) !void {
    try std.json.Stringify.value(line, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}

const Worker = struct {
    arena: Allocator,
    io: std.Io,
    args: WorkerArgs,
    out: *std.Io.Writer,
    abi: ?[]const u8 = null,

    fn report(self: *Worker, id: Id, status: Status, comptime fmt: []const u8, args: anytype) !void {
        const text = try std.fmt.allocPrint(self.arena, fmt, args);
        try writeLine(self.out, .{ .checked = .{
            .abi = self.abi,
            .check = .{
                .id = id,
                .status = status,
                .detail = if (std.unicode.utf8ValidateSlice(text)) text else "the reason is not valid UTF-8",
            },
        } });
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

/// Runs every check and writes one line for each to `out`.
fn runChecks(io: std.Io, arena: Allocator, args: WorkerArgs, out: *std.Io.Writer) !void {
    var worker: Worker = .{ .arena = arena, .io = io, .args = args, .out = out };
    const schema = try worker.checkLibrary();
    try worker.checkRecipes(if (schema) |*s| s else null);
}

/// `runChecks` between `started` and, for an error, `stopped`.
fn writeChecks(io: std.Io, arena: Allocator, args: WorkerArgs, out: *std.Io.Writer) !void {
    try writeLine(out, .started);
    runChecks(io, arena, args, out) catch |err| {
        try writeLine(out, .stopped);
        return err;
    };
}

/// The child's program. It does not return to code that a plugin's exit handlers could disturb.
pub fn runWorker(io: std.Io, arena: Allocator, args: WorkerArgs) noreturn {
    // What the plugin prints to stdout goes to stderr. Only the report uses the pipe.
    const report_fd = std.c.dup(std.posix.STDOUT_FILENO);
    if (report_fd < 0 or std.c.dup2(std.posix.STDERR_FILENO, std.posix.STDOUT_FILENO) < 0) {
        std.debug.print("qsrv check-abi: cannot redirect the plugin's output\n", .{});
        std.c._exit(1);
    }

    var buf: [4096]u8 = undefined;
    var out = fsopen.asInheritFile(report_fd).writerStreaming(io, &buf);
    writeChecks(io, arena, args, &out.interface) catch |err| {
        std.debug.print("qsrv check-abi: the checks stopped ({s})\n", .{@errorName(err)});
        std.c._exit(1);
    };
    std.c._exit(0);
}

test "error-path: runChecks, writeReport" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "empty");
    try tmp.dir.createDirPath(io, "recipes/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/default.yaml",
        .data = "recipe:\n  schema: 2\ntarget:\n  arch: arm64\nserve:\n  engine_options:\n    warm: true\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "engine.c", .data =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include <string.h>
        \\size_t qs_engine_options_schema_v1(uint8_t* out, size_t cap) {
        \\    static const char list[] = "{\"schema\":1,\"options\":[{\"name\":\"warm\",\"type\":\"boolean\",\"default\":true,\"help\":\"Warm up.\"}]}";
        \\    if (out && cap >= sizeof(list) - 1) memcpy(out, list, sizeof(list) - 1);
        \\    return sizeof(list) - 1;
        \\}
        \\typedef struct { uint8_t code; uint8_t pad0[3]; uint8_t why[4097]; uint8_t pad1[3]; } Verdict;
        \\static void* refuse_open(const void* open, void* info, Verdict* out) {
        \\    (void)open; (void)info;
        \\    memset(out, 0, sizeof(*out));
        \\    out->code = 4;
        \\    strcpy((char*)out->why, "no model");
        \\    return NULL;
        \\}
        \\static void unused(void) {}
        \\typedef struct { uint32_t size; uint32_t version; void* slots[19]; } Engine;
        \\int qs_engine_plugin_init_v2(Engine* out, uint32_t cap, uint32_t* written) {
        \\    if (cap < sizeof(*out)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = sizeof(*out);
        \\    out->version = 2;
        \\    for (int i = 0; i < 9; i++) out->slots[i] = i == 6 ? NULL : (void*)unused;
        \\    out->slots[2] = (void*)refuse_open;
        \\    *written = sizeof(*out);
        \\    return 0;
        \\}
        \\
    });
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(dir);
    const source = try std.fs.path.join(gpa, &.{ dir, "engine.c" });
    defer gpa.free(source);
    const library = try std.fs.path.join(gpa, &.{ dir, "libengine.so" });
    defer gpa.free(library);
    const empty = try std.fs.path.join(gpa, &.{ dir, "empty" });
    defer gpa.free(empty);
    const cc = try std.process.run(gpa, io, .{ .argv = &.{ "cc", "-shared", "-fPIC", source, "-o", library } });
    defer gpa.free(cc.stdout);
    defer gpa.free(cc.stderr);
    errdefer std.debug.print("{s}\n", .{cc.stderr});
    try std.testing.expect(cc.term == .exited and cc.term.exited == 0);

    const args: WorkerArgs = .{ .library = library, .package_dir = dir, .backend = "metal", .empty_dir = empty };
    _ = try qsgate.run(struct {
        fn go(a: Allocator, worker_args: WorkerArgs) !void {
            var arena_state = std.heap.ArenaAllocator.init(a);
            defer arena_state.deinit();
            const arena = arena_state.allocator();
            var buf: [16 * 1024]u8 = undefined;
            var out = std.Io.Writer.fixed(&buf);
            try runChecks(std.testing.io, arena, worker_args, &out);
            // Memory that ran out is an error of the run, never a failed check of the plugin.
            try std.testing.expectEqual(std.enums.values(Id).len, std.mem.count(u8, out.buffered(), "\n"));
            try std.testing.expect(std.mem.indexOf(u8, out.buffered(), "\"fail\"") == null);

            const report: Report = .{ .library = "lib\n.so", .abi = "v2", .ok = false, .checks = &.{
                .{ .id = .load, .status = .fail, .detail = "bad\x1b text" },
            } };
            for ([_]bool{ false, true }) |json| {
                out = .fixed(&buf);
                try writeReport(&out, arena, &report, json);
                try std.testing.expect(std.mem.indexOfScalar(u8, out.buffered(), 0x1b) == null);
            }
        }
    }.go, .{args});
}

test "error-path: run" {
    _ = try @import("qsgate").run(struct {
        fn go(a: Allocator) !void {
            var arena_state = std.heap.ArenaAllocator.init(a);
            defer arena_state.deinit();
            _ = run(std.testing.io, arena_state.allocator(), "/nonexistent/qsrv", "lib.so", null, null, 1) catch |err| switch (err) {
                error.FileNotFound => return,
                else => return err,
            };
            return error.TestUnexpectedResult;
        }
    }.go, .{});
}

test "a child that ends before it has started is no failed check" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    try std.testing.expectError(error.ChecksStopped, run(std.testing.io, arena_state.allocator(), "/usr/bin/false", "lib.so", null, null, 30));
}

test "error-path: readChecks" {
    const line = "{\"started\":{}}\n{\"checked\":{\"check\":{\"id\":\"load\",\"status\":\"pass\",\"detail\":\"a\\nb\"},\"abi\":\"v2\"}}\n";
    const Case = struct { text: []const u8, checks: usize, want: enum { ended, timed_out, stopped }, close: bool };
    for ([_]Case{
        .{ .text = line, .checks = 1, .want = .ended, .close = true },
        .{ .text = line, .checks = 1, .want = .timed_out, .close = false },
        .{ .text = line ++ "{\"stopped\":{}}\n", .checks = 1, .want = .stopped, .close = false },
        // Not a line of the child, and a line out of order.
        .{ .text = line ++ "{}\n", .checks = 1, .want = .ended, .close = false },
        .{ .text = line ++ line, .checks = 1, .want = .ended, .close = false },
        // The end of the line is missing.
        .{ .text = line[0 .. line.len - 1], .checks = 0, .want = .ended, .close = true },
    }) |case| {
        _ = try @import("qsgate").run(struct {
            fn go(a: Allocator, c: Case) !void {
                var arena_state = std.heap.ArenaAllocator.init(a);
                defer arena_state.deinit();
                var fds: [2]std.posix.fd_t = undefined;
                try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&fds));
                defer _ = std.c.close(fds[0]);
                const written = std.c.write(fds[1], c.text.ptr, c.text.len);
                if (c.close) _ = std.c.close(fds[1]);
                defer if (!c.close) {
                    _ = std.c.close(fds[1]);
                };
                try std.testing.expectEqual(@as(isize, @intCast(c.text.len)), written);

                const read = readChecks(std.testing.io, arena_state.allocator(), fds[0], 0) catch |err| switch (err) {
                    error.ChecksStopped => return std.testing.expect(c.want == .stopped),
                    else => return err,
                };
                try std.testing.expect(c.want != .stopped and read.started);
                try std.testing.expectEqual(c.want == .timed_out, read.timed_out);
                try std.testing.expectEqual(c.checks, read.checks.items.len);
                if (c.checks > 0) try std.testing.expectEqualStrings("a\nb", read.checks.items[0].detail);
            }
        }.go, .{case});
    }
}

test "error-path: writeChecks" {
    var none = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const args: WorkerArgs = .{ .library = "lib.so", .package_dir = "", .backend = "", .empty_dir = "" };
    var buf: [64]u8 = undefined;
    var out = std.Io.Writer.fixed(&buf);
    try std.testing.expectError(error.OutOfMemory, writeChecks(std.testing.io, none.allocator(), args, &out));
    try std.testing.expectEqualStrings("{\"started\":{}}\n{\"stopped\":{}}\n", out.buffered());
}
