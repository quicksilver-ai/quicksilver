//! `qsrv` (`quickserve`) CLI entrypoint.

const std = @import("std");
const qe = @import("quickengine");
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

    const cli_args = if (arg_list.items.len > 1) arg_list.items[1..] else &.{};
    const parsed = qs.cli.parseArgs(cli_args) catch |err| {
        std.debug.print("qsrv: {s}\n\n{s}", .{ @errorName(err), qs.cli.USAGE });
        std.process.exit(2);
    };
    if (parsed.help) {
        std.debug.print("{s}", .{qs.cli.USAGE});
        return;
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

    var tok = qs.Tokenizer.init(&host) catch |err| {
        std.debug.print("qsrv: engine does not provide a tokenizer ({s})\n", .{@errorName(err)});
        std.process.exit(1);
    };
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
