// SPDX-License-Identifier: Apache-2.0

//! `qsrv` (`quickserve`) CLI entrypoint.

const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");
const qt = @import("quicktok");
const qs = @import("quickserve");

var g_sig_write_fd: std.atomic.Value(std.posix.fd_t) = .init(-1);

fn handleSignal(_: std.posix.SIG) callconv(.c) void {
    const fd = g_sig_write_fd.load(.acquire);
    if (fd >= 0) {
        const byte = [_]u8{1};
        _ = std.c.write(fd, &byte, 1);
    }
}

fn signalWatcherMain(read_fd: std.posix.fd_t, srv: *qs.HttpServer) void {
    var buf: [16]u8 = undefined;
    while (true) {
        const rc = std.c.read(read_fd, &buf, buf.len);
        if (rc > 0) {
            srv.stop();
            return;
        }
        if (rc == 0) return;
        const errno = std.posix.errno(rc);
        if (errno == .INTR) continue;
        return;
    }
}

fn defaultQuicktokLibName() []const u8 {
    return if (builtin.os.tag == .macos) "libquicktok.dylib" else "libquicktok.so";
}

fn openQuicktokLibrary(allocator: std.mem.Allocator, explicit_path: ?[]const u8, argv0: ?[]const u8) qt.OpenError!qt.Library {
    if (explicit_path) |p| {
        return qt.Library.open(p);
    }
    const lib_name = defaultQuicktokLibName();
    if (argv0) |exe| {
        if (std.fs.path.dirname(exe)) |exe_dir| {
            // 1. Sibling of `qsrv` (e.g. packaged bundle)
            if (std.fs.path.join(allocator, &.{ exe_dir, lib_name })) |sibling| {
                defer allocator.free(sibling);
                if (qt.Library.open(sibling)) |lib| return lib else |err| switch (err) {
                    error.LibraryLoadFailed => {},
                    else => return err,
                }
            } else |_| {}
            // 2. `../lib/libquicktok.{dylib,so}` (standard `zig-out/bin/qsrv` + `zig-out/lib/...` layout)
            if (std.fs.path.join(allocator, &.{ exe_dir, "..", "lib", lib_name })) |parent_lib| {
                defer allocator.free(parent_lib);
                if (qt.Library.open(parent_lib)) |lib| return lib else |err| switch (err) {
                    error.LibraryLoadFailed => {},
                    else => return err,
                }
            } else |_| {}
        }
    }
    // 3. System / dynamic linker search path (`DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH` / rpath).
    return qt.Library.open(lib_name);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayList([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| {
        try arg_list.append(gpa, a);
    }

    const argv0: ?[]const u8 = if (arg_list.items.len > 0) arg_list.items[0] else null;
    const cli_args = if (arg_list.items.len > 1) arg_list.items[1..] else &.{};
    const parsed = qs.cli.parseArgs(cli_args) catch |err| {
        std.debug.print("qsrv: {s}\n\n{s}", .{ @errorName(err), qs.cli.USAGE });
        std.process.exit(2);
    };
    if (parsed.help) {
        std.debug.print("{s}", .{qs.cli.USAGE});
        return;
    }

    // Load single-owner host tokenizer/template runtime (`libquicktok`) before opening the engine (D7).
    var qt_lib = openQuicktokLibrary(gpa, parsed.quicktok_lib_path, argv0) catch |err| {
        std.debug.print(
            "qsrv: failed to load quicktok runtime ({s}); pass --quicktok-lib <path-to-{s}>\n",
            .{ @errorName(err), defaultQuicktokLibName() },
        );
        std.process.exit(1);
    };
    defer qt_lib.close();

    var qt_tok = qt.Tokenizer.openModelDir(gpa, &qt_lib, parsed.model_dir) catch |err| {
        const detail = qt_lib.lastErrorAlloc(gpa) catch "";
        defer if (detail.len > 0) gpa.free(detail);
        std.debug.print("qsrv: failed to open tokenizer from '{s}' ({s}): {s}\n", .{ parsed.model_dir, @errorName(err), detail });
        std.process.exit(1);
    };
    defer qt_tok.deinit();

    var default_tpl: ?qt.Template = null;
    defer if (default_tpl) |*t| t.deinit();
    var tool_use_tpl: ?qt.Template = null;
    defer if (tool_use_tpl) |*t| t.deinit();
    var chat_tpl_holder: qs.ChatTemplate = undefined;
    var template_status: qs.TemplateStatus = .unavailable;

    if (parsed.chat_template_path) |tpl_path| {
        // Explicit `--chat-template` fails closed at startup if unallowlisted or invalid (D4).
        default_tpl = qt.Template.openFileForModelDir(gpa, &qt_lib, tpl_path, parsed.model_dir) catch |err| {
            const detail = qt_lib.lastErrorAlloc(gpa) catch "";
            defer if (detail.len > 0) gpa.free(detail);
            std.debug.print("qsrv: failed to open --chat-template '{s}' ({s}): {s}\n", .{ tpl_path, @errorName(err), detail });
            std.process.exit(1);
        };
        chat_tpl_holder = qs.ChatTemplate.initQuicktok(&default_tpl.?, null);
        template_status = .{ .available = &chat_tpl_holder };
    } else if (parsed.chat_template_variant) |variant| {
        // Explicit `--chat-template-variant` fails closed at startup if missing or unallowlisted (D4).
        default_tpl = qt.Template.openModelDir(gpa, &qt_lib, parsed.model_dir, variant) catch |err| {
            const detail = qt_lib.lastErrorAlloc(gpa) catch "";
            defer if (detail.len > 0) gpa.free(detail);
            std.debug.print("qsrv: failed to open chat template variant '{s}' from '{s}' ({s}): {s}\n", .{ variant, parsed.model_dir, @errorName(err), detail });
            std.process.exit(1);
        };
        chat_tpl_holder = qs.ChatTemplate.initQuicktok(&default_tpl.?, null);
        template_status = .{ .available = &chat_tpl_holder };
    } else {
        if (qt.Template.openModelDir(gpa, &qt_lib, parsed.model_dir, null)) |tpl| {
            default_tpl = tpl;
            var tool_use_refused = false;
            if (qt.Template.openModelDir(gpa, &qt_lib, parsed.model_dir, "tool_use")) |tu_tpl| {
                tool_use_tpl = tu_tpl;
            } else |tu_err| switch (tu_err) {
                error.TemplateNotFound => {},
                error.TemplateNotAllowlisted => {
                    const detail = qt_lib.lastErrorAlloc(gpa) catch "";
                    defer if (detail.len > 0) gpa.free(detail);
                    std.log.warn("qsrv: model '{s}' tool_use chat template refused by allowlist ({s}); /v1/chat/completions disabled", .{ parsed.model_dir, detail });
                    tool_use_refused = true;
                },
                else => {
                    std.debug.print("qsrv: failed to load tool_use chat template from '{s}' ({s})\n", .{ parsed.model_dir, @errorName(tu_err) });
                    std.process.exit(1);
                },
            }
            if (tool_use_refused) {
                template_status = .not_allowlisted;
            } else {
                chat_tpl_holder = qs.ChatTemplate.initQuicktok(
                    &default_tpl.?,
                    if (tool_use_tpl != null) &tool_use_tpl.? else null,
                );
                template_status = .{ .available = &chat_tpl_holder };
            }
        } else |err| switch (err) {
            error.TemplateNotFound => {
                template_status = .unavailable;
            },
            error.TemplateNotAllowlisted => {
                const detail = qt_lib.lastErrorAlloc(gpa) catch "";
                defer if (detail.len > 0) gpa.free(detail);
                std.log.warn("qsrv: model '{s}' chat template refused by allowlist ({s}); /v1/chat/completions disabled", .{ parsed.model_dir, detail });
                template_status = .not_allowlisted;
            },
            else => {
                const detail = qt_lib.lastErrorAlloc(gpa) catch "";
                defer if (detail.len > 0) gpa.free(detail);
                std.debug.print("qsrv: failed to open chat template from '{s}' ({s}): {s}\n", .{ parsed.model_dir, @errorName(err), detail });
                std.process.exit(1);
            },
        }
    }

    const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    const open_cfg: qs.OpenConfig = .{
        .model_dir = parsed.model_dir,
        .context = parsed.context,
        .max_concurrent = parsed.max_concurrent,
        .served_model_name = parsed.served_model_name,
    };

    var verdict: qe.Verdict = .{};
    var host = if (std.mem.eql(u8, parsed.engine, "builtin"))
        qs.EngineHost.open(gpa, &qe.qs_engine_v1, open_cfg, created, &verdict) catch |err| {
            std.debug.print("qsrv: failed to open builtin engine ({s}): {s}\n", .{ @errorName(err), qe.items(u8, verdict.why) });
            std.process.exit(1);
        }
    else
        qs.EngineHost.openDynamic(gpa, parsed.engine, open_cfg, created, &verdict) catch |err| {
            std.debug.print("qsrv: failed to open engine '{s}' ({s}): {s}\n", .{ parsed.engine, @errorName(err), qe.items(u8, verdict.why) });
            std.process.exit(1);
        };
    defer host.close();

    var tok = qs.Tokenizer.initQuicktok(&qt_tok);
    defer tok.deinit();

    const sampling_defaults: qs.openai.SamplingDefaults = if (parsed.use_generation_config) blk: {
        var bad_param: ?[]const u8 = null;
        const d = qs.openai.loadGenerationConfig(gpa, parsed.model_dir, host.info.vocab_size, &bad_param) catch |err| {
            if (bad_param) |field| {
                std.debug.print("qsrv: invalid '{s}' in generation_config.json from '{s}' ({s})\n", .{ field, parsed.model_dir, @errorName(err) });
            } else {
                std.debug.print("qsrv: failed to load generation_config.json from '{s}' ({s})\n", .{ parsed.model_dir, @errorName(err) });
            }
            std.process.exit(1);
        };
        if (qs.openai.checkDefaultsAgainstCaps(host.info.caps, d)) |cap_verdict| {
            std.debug.print("qsrv: generation_config.json requires unsupported engine capability: {s}\n", .{qe.items(u8, cap_verdict.why)});
            std.process.exit(1);
        }
        break :blk d;
    } else .{};

    var server = qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = parsed.host,
        .port = parsed.port,
        .max_connections = parsed.max_connections,
        .max_body_bytes = parsed.max_body_bytes,
        .api_key = parsed.api_key,
        .sampling_defaults = sampling_defaults,
        .chat_template = template_status,
    }) catch |err| {
        std.debug.print("qsrv: failed to bind {s}:{d} ({s})\n", .{ parsed.host, parsed.port, @errorName(err) });
        std.process.exit(1);
    };

    // Async-signal-safe self-pipe triggers `server.stop()` from a normal thread context.
    var pipe_fds: [2]std.posix.fd_t = .{ -1, -1 };
    var watcher_thread: ?std.Thread = null;
    if (@hasDecl(std.posix, "sigaction") and std.c.pipe(&pipe_fds) == 0) {
        g_sig_write_fd.store(pipe_fds[1], .release);
        watcher_thread = std.Thread.spawn(.{}, signalWatcherMain, .{ pipe_fds[0], &server }) catch null;
        if (watcher_thread != null) {
            const sa: std.posix.Sigaction = .{
                .handler = .{ .handler = handleSignal },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(std.posix.SIG.INT, &sa, null);
            std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
        }
    }
    defer {
        g_sig_write_fd.store(-1, .release);
        if (pipe_fds[1] >= 0) _ = std.c.close(pipe_fds[1]);
        if (watcher_thread) |wt| wt.join();
        if (pipe_fds[0] >= 0) _ = std.c.close(pipe_fds[0]);
        server.deinit();
    }

    std.log.info("qsrv listening on http://{s}:{d} (model={s})", .{
        parsed.host,
        server.boundPort(),
        host.servedModelName(),
    });
    server.serve();
}
