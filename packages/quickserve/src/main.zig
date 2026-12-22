// SPDX-License-Identifier: Apache-2.0

//! `qsrv` (`quickserve`) CLI entrypoint.

const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");
const qt = @import("quicktok");
const qd = @import("quickdevice");
const qpl = @import("quickpack_lookup");
const qterm = @import("quickterm");
const qsenv = @import("qsenv");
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

fn isTty() bool {
    return qterm.stdinIsTty() and qterm.isTty(std.Io.File.stderr().handle);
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

    var env_diag: qsenv.ParseDiagnostic = .{};
    const env_cfg = qsenv.Config.initForImageFromEnv(.qsrv, &env_diag) catch {
        std.debug.print("qsrv: invalid environment variable '{s}'='{s}' (expected {s})\n", .{
            env_diag.var_name,
            env_diag.raw_value,
            env_diag.expected,
        });
        std.process.exit(2);
    };

    const cli_args = if (arg_list.items.len > 1) arg_list.items[1..] else &.{};
    const cmd = qs.cli.parseCommand(cli_args) catch |err| {
        std.debug.print("qsrv: {s}\n\n{s}", .{ @errorName(err), qs.cli.USAGE });
        std.process.exit(2);
    };

    var stdin_buf: [1024]u8 = undefined;
    var stdin_reader = std.Io.File.stdin().reader(io, &stdin_buf);
    var stderr_buf: [4096]u8 = undefined;
    var stderr_writer = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    var stdout_buf: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writerStreaming(io, &stdout_buf);

    const picker_io: qs.recipes.PickerIo = .{
        .reader = &stdin_reader.interface,
        .writer = &stderr_writer.interface,
        .is_tty = isTty(),
    };

    switch (cmd) {
        .recipe_show => |show_args| {
            if (show_args.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }
            var backend_res = qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = ".",
                .home_dir = env_cfg.get(.home),
                .engine_arg = show_args.engine,
                .env_endpoint = env_cfg.get(.endpoint),
                .probe_options = .{
                    .home = env_cfg.get(.home),
                    .overlay_path = env_cfg.get(.quickdevice_file),
                },
                .picker = picker_io,
            }) catch |err| {
                std.debug.print("qsrv: failed to resolve backend/lock ({s}): {s}\n", .{
                    @errorName(err),
                    qpl.errorHint(err),
                });
                std.process.exit(1);
            };
            defer backend_res.deinit(gpa);

            var conflict: qd.devmatch.SealConflict = undefined;
            var load_detail: ?[]u8 = null;
            defer if (load_detail) |d| gpa.free(d);
            const embedded_recipes: []const qd.RecipeBuffer = if (std.mem.eql(u8, show_args.engine, "builtin"))
                qs.recipes.builtinRecipeBuffers()
            else
                &.{};
            var rset = qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, embedded_recipes, backend_res.engine_package_dir, ".", &conflict, &load_detail) catch |err| {
                if (load_detail) |detail| {
                    std.debug.print("qsrv: failed to load serving recipes ({s}): {s}\n", .{ @errorName(err), detail });
                } else {
                    std.debug.print("qsrv: failed to load serving recipes ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            };
            defer rset.deinit(gpa);

            const gen_cfg_defaults: ?qs.openai.PartialSamplingDefaults = if (show_args.use_generation_config) blk: {
                var bad_param: ?[]const u8 = null;
                break :blk qs.openai.loadGenerationConfigPartial(gpa, show_args.model_dir, 0, &bad_param) catch |err| {
                    if (bad_param) |field| {
                        std.debug.print("qsrv: invalid '{s}' in generation_config.json from '{s}' ({s})\n", .{ field, show_args.model_dir, @errorName(err) });
                    } else {
                        std.debug.print("qsrv: failed to load generation_config.json from '{s}' ({s})\n", .{ show_args.model_dir, @errorName(err) });
                    }
                    std.process.exit(1);
                };
            } else null;

            const forced_recipe = show_args.recipe orelse env_cfg.get(.qsrv_recipe);
            var rdiag: qs.recipes.Diagnostic = .{};
            var resolved = qs.recipes.resolveServeConfig(gpa, .{
                .device = &backend_res.resolution.profile,
                .backend = backend_res.resolution.backend,
                .backend_rule = @tagName(backend_res.resolution.rule),
                .overlay_note = backend_res.resolution.overlay_note,
                .set = &rset,
                .forced_recipe = forced_recipe,
                .variant = show_args.variant,
                .generation_config_defaults = gen_cfg_defaults,
                .flags = .{
                    .context = show_args.context,
                    .max_concurrent = show_args.max_concurrent,
                    .memory_budget_mb = show_args.memory_budget_mb,
                    .engine_options_json = show_args.engine_options,
                    .defaults_json = show_args.defaults,
                },
                .picker = null,
            }, &rdiag) catch |err| {
                std.debug.print("qsrv: recipe resolution failed ({s}): {s}\n", .{ @errorName(err), rdiag.message() });
                std.process.exit(1);
            };
            defer resolved.deinit(gpa);

            try qs.recipes.formatRecipeShow(gpa, &stdout_writer.interface, &backend_res.resolution.profile, &resolved, show_args.json);
            try stdout_writer.interface.flush();
            return;
        },
        .serve, .bench => {
            const is_bench = (cmd == .bench);
            const parsed: qs.cli.CliArgs = switch (cmd) {
                .serve => |s| s,
                .bench => |b| b.serve,
                .recipe_show => unreachable,
            };
            const bench_workloads_dir: ?[]const u8 = switch (cmd) {
                .bench => |b| b.workloads_dir,
                else => null,
            };
            const bench_warmup: qs.bench.WarmupMode = switch (cmd) {
                .bench => |b| b.warmup,
                else => .full,
            };
            const show_help: bool = switch (cmd) {
                .serve => |s| s.help,
                .bench => |b| b.help,
                .recipe_show => unreachable,
            };
            if (show_help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }

            // Fail fast on malformed/mismatched/non-greedy workloads before loading the engine.
            var workloads_opt: ?qs.bench.WorkloadSet = if (bench_workloads_dir) |wdir| blk: {
                var wdiag: qs.bench.LoadDiagnostic = .{};
                break :blk qs.bench.loadWorkloads(gpa, wdir, parsed.max_body_bytes, &wdiag) catch |err| {
                    std.debug.print("qsrv bench: failed to load workloads from '{s}' ({s}): {s}\n", .{
                        wdir,
                        @errorName(err),
                        wdiag.message(),
                    });
                    std.process.exit(1);
                };
            } else null;
            defer if (workloads_opt) |*ws| ws.deinit(gpa);

            var backend_res = qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = ".",
                .home_dir = env_cfg.get(.home),
                .engine_arg = parsed.engine,
                .env_endpoint = env_cfg.get(.endpoint),
                .probe_options = .{
                    .home = env_cfg.get(.home),
                    .overlay_path = env_cfg.get(.quickdevice_file),
                },
                .picker = picker_io,
            }) catch |err| {
                std.debug.print("qsrv: failed to resolve backend/lock ({s}): {s}\n", .{
                    @errorName(err),
                    qpl.errorHint(err),
                });
                std.process.exit(1);
            };
            defer backend_res.deinit(gpa);

            var conflict: qd.devmatch.SealConflict = undefined;
            var load_detail: ?[]u8 = null;
            defer if (load_detail) |d| gpa.free(d);
            const embedded_recipes: []const qd.RecipeBuffer = if (std.mem.eql(u8, parsed.engine, "builtin"))
                qs.recipes.builtinRecipeBuffers()
            else
                &.{};
            var rset = qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, embedded_recipes, backend_res.engine_package_dir, ".", &conflict, &load_detail) catch |err| {
                if (load_detail) |detail| {
                    std.debug.print("qsrv: failed to load serving recipes ({s}): {s}\n", .{ @errorName(err), detail });
                } else {
                    std.debug.print("qsrv: failed to load serving recipes ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            };
            defer rset.deinit(gpa);

            const gen_cfg_defaults: ?qs.openai.PartialSamplingDefaults = if (parsed.use_generation_config) blk: {
                var bad_param: ?[]const u8 = null;
                break :blk qs.openai.loadGenerationConfigPartial(gpa, parsed.model_dir, 0, &bad_param) catch |err| {
                    if (bad_param) |field| {
                        std.debug.print("qsrv: invalid '{s}' in generation_config.json from '{s}' ({s})\n", .{ field, parsed.model_dir, @errorName(err) });
                    } else {
                        std.debug.print("qsrv: failed to load generation_config.json from '{s}' ({s})\n", .{ parsed.model_dir, @errorName(err) });
                    }
                    std.process.exit(1);
                };
            } else null;

            const forced_recipe = parsed.recipe orelse env_cfg.get(.qsrv_recipe);
            var rdiag: qs.recipes.Diagnostic = .{};
            var resolved = qs.recipes.resolveServeConfig(gpa, .{
                .device = &backend_res.resolution.profile,
                .backend = backend_res.resolution.backend,
                .backend_rule = @tagName(backend_res.resolution.rule),
                .overlay_note = backend_res.resolution.overlay_note,
                .set = &rset,
                .forced_recipe = forced_recipe,
                .variant = parsed.variant,
                .generation_config_defaults = gen_cfg_defaults,
                .flags = .{
                    .context = if (parsed.context_set) parsed.context else null,
                    .max_concurrent = if (parsed.max_concurrent_set) parsed.max_concurrent else null,
                    .memory_budget_mb = parsed.memory_budget_mb,
                    .engine_options_json = parsed.engine_options,
                    .defaults_json = parsed.defaults,
                },
                .picker = picker_io,
            }, &rdiag) catch |err| {
                std.debug.print("qsrv: recipe resolution failed ({s}): {s}\n", .{ @errorName(err), rdiag.message() });
                std.process.exit(1);
            };
            defer resolved.deinit(gpa);

            qs.recipes.formatStartupLine(gpa, &stderr_writer.interface, &resolved) catch {};
            stderr_writer.interface.flush() catch {};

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

            if (is_bench and template_status != .available) {
                std.debug.print("qsrv bench: an allowlisted chat template is required (status={s}); pass --chat-template <path>\n", .{@tagName(template_status)});
                std.process.exit(1);
            }

            const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
            const open_cfg: qs.OpenConfig = .{
                .model_dir = parsed.model_dir,
                .context = resolved.context,
                .max_concurrent = resolved.max_concurrent,
                .memory_budget = resolved.memoryBudgetBytes(),
                .settings_json = "", // Reserved per #827; engine options go strictly via options_json.
                .options_json = resolved.options_json,
                .served_model_name = parsed.served_model_name,
            };

            const diag_clock = qs.diag.Clock.monotonic();
            const engine_lib_path: ?[]const u8 = if (std.mem.eql(u8, parsed.engine, "builtin"))
                null
            else
                backend_res.engine_library_path orelse parsed.engine;

            var verdict: qe.Verdict = .{};
            const t_load_start = diag_clock.nowNs(io);
            var host = if (engine_lib_path) |lib_p|
                qs.EngineHost.openDynamic(gpa, lib_p, open_cfg, created, &verdict) catch |err| {
                    std.debug.print("qsrv: failed to open engine '{s}' ({s}): {s}\n", .{ lib_p, @errorName(err), qe.items(u8, verdict.why) });
                    std.process.exit(1);
                }
            else
                qs.EngineHost.open(gpa, &qe.qs_engine_v1, open_cfg, created, &verdict) catch |err| {
                    std.debug.print("qsrv: failed to open builtin engine ({s}): {s}\n", .{ @errorName(err), qe.items(u8, verdict.why) });
                    std.process.exit(1);
                };
            const t_load_end = diag_clock.nowNs(io);
            defer host.close();

            // Compute engine/binary SHA-256 after the load timer stops.
            const sha_opt: ?[64]u8 = if (engine_lib_path) |lib_p|
                qs.diag.hashBinaryFileSha256Hex(gpa, lib_p)
            else if (argv0) |exe|
                qs.diag.hashExecutableSha256Hex(gpa, exe, env_cfg.get(.path))
            else
                null;
            const fp_after_load = qs.diag.readFootprint();
            const load_s: f64 = if (t_load_end >= t_load_start)
                @as(f64, @floatFromInt(t_load_end - t_load_start)) / 1_000_000_000.0
            else
                0.0;

            var diag_sink = qs.diag.LogSink.stderr();
            diag_sink.writeStartupReport(io, .{
                .engine = engine_lib_path orelse parsed.engine,
                .sha256_hex = if (sha_opt) |*sh| sh[0..] else null,
                .abi_version = host.table.version,
                .name = qe.items(u8, host.info.name),
                .version = qe.items(u8, host.info.version),
                .model_dir = parsed.model_dir,
                .context_window = host.info.context_window,
                .max_concurrent = host.info.max_concurrent,
                .caps = host.info.caps,
                .load_s = load_s,
                .footprint_bytes = fp_after_load.current_bytes,
                .engine_says = qe.items(u8, host.info.startup),
            });

            var tok = qs.Tokenizer.initQuicktok(&qt_tok);
            defer tok.deinit();

            const sampling_defaults = resolved.sampling_defaults;

            if (qs.recipes.validateResolvedAgainstVocab(&resolved, host.info.vocab_size)) |vb| {
                std.debug.print("qsrv: invalid '{s}'={d} from {s} (exceeds model vocab_size {d})\n", .{
                    vb.field,
                    vb.value,
                    vb.source,
                    vb.vocab_size,
                });
                std.process.exit(1);
            }

            if (qs.openai.checkDefaultsAgainstCaps(host.info.caps, sampling_defaults)) |cap_verdict| {
                std.debug.print("qsrv: resolved sampling defaults require unsupported engine capability: {s}\n", .{qe.items(u8, cap_verdict.why)});
                std.process.exit(1);
            }

            if (is_bench) {
                const bench_tpl = switch (template_status) {
                    .available => |t| t,
                    else => unreachable,
                };
                var run_diag: qs.bench.LoadDiagnostic = .{};
                var report = qs.bench.runBench(
                    io,
                    gpa,
                    &host,
                    &tok,
                    bench_tpl,
                    &workloads_opt.?,
                    .{
                        .sampling_defaults = sampling_defaults,
                        .warmup = bench_warmup,
                        .clock = diag_clock,
                        .footprint = qs.diag.FootprintReader.system(),
                        .diag_sink = &diag_sink,
                        .out_writer = &stdout_writer.interface,
                    },
                    &run_diag,
                ) catch |err| {
                    std.debug.print("qsrv bench: failed ({s}): {s}\n", .{ @errorName(err), run_diag.message() });
                    std.process.exit(1);
                };
                defer report.deinit(gpa);
                return;
            }

            var server = qs.HttpServer.bind(gpa, io, &host, &tok, .{
                .host = parsed.host,
                .port = parsed.port,
                .max_connections = parsed.max_connections,
                .max_body_bytes = parsed.max_body_bytes,
                .api_key = parsed.api_key,
                .sampling_defaults = sampling_defaults,
                .chat_template = template_status,
                .diag_clock = diag_clock,
                .diag_sink = &diag_sink,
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

            diag_sink.writeListeningLine(io, parsed.host, server.boundPort());
            server.serve();
        },
    }
}
