// SPDX-License-Identifier: Apache-2.0

//! `qsrv` (`quickserve`) CLI entrypoint.

const std = @import("std");
const qe = @import("quickengine");
const qt = @import("quicktok");
const qd = @import("quickdevice");
const qpl = @import("quickpack_lookup");
const Program = @import("quickpack_program").Program;
const qterm = @import("quickterm");
const qsenv = @import("qsenv");
const qs = @import("quickserve");
const qsrv_build_opts = @import("qsrv_build_opts");

var g_sig_write_fd: std.atomic.Value(std.posix.fd_t) = .init(-1);
var g_sig_count: std.atomic.Value(u32) = .init(0);
var g_argv0: ?[]const u8 = null;

fn runQpkInstallWeight(
    allocator: std.mem.Allocator,
    io: std.Io,
    scope: qpl.Scope,
    project_dir: []const u8,
    weight_name: []const u8,
    endpoint: ?[]const u8,
) anyerror!void {
    const qpk_exe = try qs.diag.findSiblingExeAlloc(allocator, g_argv0, "qpk");
    defer allocator.free(qpk_exe);

    var args_buf: [7][]const u8 = undefined;
    const qpk_args = qs.recipes.buildQpkInstallWeightArgv(&args_buf, qpk_exe, scope, weight_name, endpoint);

    var qpk = try Program.start(io, .user, .{
        .argv = qpk_args,
        .cwd = .{ .path = project_dir },
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    defer qpk.deinit();
    switch (try qpk.wait(null)) {
        .exited => |code| if (code != 0) return error.WeightInstallFailed,
        else => return error.WeightInstallFailed,
    }
}

const QPK_VERSION_TIMEOUT_S = 10;

fn readQpkVersion(allocator: std.mem.Allocator, io: std.Io) anyerror!qs.recipes.QpkVersionOutput {
    const qpk_exe = try qs.diag.findSiblingExeAlloc(allocator, g_argv0, "qpk");
    errdefer allocator.free(qpk_exe);

    // qpk prints its version on stderr.
    var qpk = try Program.start(io, .work, .{
        .argv = &.{ qpk_exe, "--version" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .pipe,
    });
    defer qpk.deinit();
    const deadline = qpk.now() + QPK_VERSION_TIMEOUT_S * std.time.ns_per_s;
    const stderr = qpk.process.stderr.?.handle;
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    while (len < buf.len) {
        const left_ms = @divTrunc(deadline - qpk.now(), std.time.ns_per_ms);
        if (left_ms <= 0) return error.QpkVersionFailed;
        var fds: [2]std.posix.pollfd = undefined;
        fds[0] = .{ .fd = stderr, .events = std.posix.POLL.IN, .revents = 0 };
        if (qpk.poll(&fds, left_ms) == 0) continue;
        const n = try std.posix.read(stderr, buf[len..]);
        if (n == 0) break;
        len += n;
    }
    const term = qpk.wait(deadline) catch return error.QpkVersionFailed;
    switch (term) {
        .exited => |code| if (code != 0) return error.QpkVersionFailed,
        else => return error.QpkVersionFailed,
    }
    return .{ .exe = qpk_exe, .answer = try allocator.dupe(u8, buf[0..len]) };
}

fn leafRecipeLabel(resolved: *const qs.recipes.ResolvedServe) ?[]const u8 {
    if (resolved.chain.len == 0) return null;
    return resolved.chain[resolved.chain.len - 1].name;
}

fn readOptionsSchemaOrExit(gpa: std.mem.Allocator, library: *qs.EngineLibrary, lib_path: []const u8) ?qe.OptionsSchema {
    var diag: qe.OptionsDiagnostic = .{};
    return library.readOptionsSchema(gpa, &diag) catch |err| {
        std.debug.print("qsrv: engine '{s}' has an invalid option list ({s}): {s}\n", .{ lib_path, @errorName(err), diag.message() });
        std.process.exit(1);
    };
}

/// Time from the first stop signal until qsrv ends itself when a request or a thread still hangs. Later than
/// `DEFAULT_SHUTDOWN_DRAIN_MS`, in which every connection to a client ends (#1969).
const STOP_LIMIT_S: c_uint = 15;

/// Lives until the process ends: its thread may still wait for a reader of stderr then.
var g_log_queue: qs.diag.LogQueue = undefined;

/// SIGALRM, `STOP_LIMIT_S` after the first stop signal. A signal needs no thread or lock that could hang too.
fn handleStopLimit(_: std.posix.SIG) callconv(.c) void {
    const line = std.fmt.comptimePrint("qsrv: stop took longer than {d} s; ending with unfinished requests\n", .{STOP_LIMIT_S});
    // Only if stderr takes the line at once.
    var pfd = [_]std.posix.pollfd{.{ .fd = std.posix.STDERR_FILENO, .events = std.posix.POLL.OUT, .revents = 0 }};
    const ready = std.posix.poll(&pfd, 0) catch 0;
    if (ready > 0 and (pfd[0].revents & std.posix.POLL.OUT) != 0) {
        _ = std.c.write(std.posix.STDERR_FILENO, line, line.len);
    }
    std.c._exit(1);
}

fn handleSignal(sig: std.posix.SIG) callconv(.c) void {
    const prev = g_sig_count.fetchAdd(1, .acq_rel);
    if (prev == 0) {
        _ = std.c.alarm(STOP_LIMIT_S);
        const fd = g_sig_write_fd.load(.acquire);
        if (fd >= 0) {
            const byte = [_]u8{1};
            _ = std.c.write(fd, &byte, 1);
        }
    } else {
        // Second SIGINT/SIGTERM during graceful drain forces immediate exit (POSIX 128 + signo).
        const code: c_int = 128 + @as(c_int, @intCast(@backingInt(sig)));
        std.c._exit(code);
    }
}

/// Set by SIGINT and SIGTERM during `qsrv kl-eval`, which then stops its server and removes its temporary folder.
var g_kl_cancel: std.atomic.Value(bool) = .init(false);

fn handleKlCancel(_: std.posix.SIG) callconv(.c) void {
    g_kl_cancel.store(true, .release);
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

fn isTty() bool {
    return qterm.stdinIsTty() and qterm.isTty(std.Io.File.stderr().handle);
}

const builtin = @import("builtin");

fn probeOptionsFromEnv(env_cfg: qsenv.Config) qd.ProbeOptions {
    return .{
        .overlays = .{
            .home = env_cfg.get(.home),
            .env_file = env_cfg.get(.quickdevice_file),
        },
        .visible_devices = .{
            .rocr = env_cfg.get(.rocr_visible_devices),
            .hip = env_cfg.get(.hip_visible_devices),
            .cuda = env_cfg.get(.cuda_visible_devices),
            .cuda_device_order = env_cfg.get(.cuda_device_order),
        },
    };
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
    g_argv0 = argv0;

    // Ask the OS once for the running executable path (used by `qsrv bench` and the
    // builtin engine startup SHA-256 without searching `PATH` or CWD, #1821).
    const self_exe_res = std.process.executablePathAlloc(io, gpa);
    defer if (self_exe_res) |p| gpa.free(p) else |_| {};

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
        std.debug.print("qsrv: {s}\n\n{s}", .{ qs.cli.formatParseError(err), qs.cli.USAGE });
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
        .version => {
            var vbuf: [160]u8 = undefined;
            const vline = try qs.cli.formatVersionLine(&vbuf, qsrv_build_opts.version, qsrv_build_opts.git_commit);
            try stdout_writer.interface.writeAll(vline);
            try stdout_writer.interface.flush();
            return;
        },
        .recipe_show, .recipe_help => |show_args| {
            if (show_args.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }
            var backend_diag: qs.recipes.Diagnostic = .{};
            var backend_res = qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = ".",
                .home_dir = env_cfg.get(.home),
                .quickpack_home = env_cfg.get(.quickpack_home),
                .engine_arg = show_args.engine,
                .engine_explicit = show_args.engine_set,
                .env_endpoint = env_cfg.get(.endpoint),
                .probe_options = probeOptionsFromEnv(env_cfg),
                .picker = picker_io,
                .diag = &backend_diag,
                .require_built_engine = false,
            }) catch |err| {
                if (backend_diag.message().len > 0) {
                    std.debug.print("qsrv: {s}\n", .{backend_diag.message()});
                } else {
                    std.debug.print("qsrv: failed to resolve backend/lock ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            };
            defer backend_res.deinit(gpa);
            try qs.recipes.writeUserPackagesLine(&stderr_writer.interface, &backend_res);

            var conflict: qd.devmatch.SealConflict = undefined;
            var load_detail: ?[]u8 = null;
            defer if (load_detail) |d| gpa.free(d);
            const embedded_recipes: []const qd.RecipeBuffer = if (backend_res.is_builtin_engine)
                qs.recipes.builtinRecipeBuffers()
            else
                &.{};
            var rset = qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, embedded_recipes, backend_res.engine_package_dir, backend_res.effective_project_dir, &conflict, &load_detail, &stderr_writer.interface) catch |err| {
                stderr_writer.interface.flush() catch {};
                var err_buf: [1024]u8 = undefined;
                std.debug.print("{s}\n", .{qs.recipes.formatRecipeLoadFailure(&err_buf, err, load_detail)});
                std.process.exit(1);
            };
            stderr_writer.interface.flush() catch {};
            defer rset.deinit(gpa);

            const forced_recipe = show_args.recipe orelse env_cfg.get(.qsrv_recipe);
            const env_mb_raw = env_cfg.get(.qsrv_memory_budget_mb);
            const env_memory_budget_mb: ?u64 = if (env_mb_raw > 0) env_mb_raw else null;
            var rdiag: qs.recipes.Diagnostic = .{};
            var resolved = qs.recipes.resolveServeConfig(gpa, .{
                .device = &backend_res.resolution.profile,
                .backend = backend_res.resolution.backend,
                .backend_rule = @tagName(backend_res.resolution.rule),
                .overlay_note = backend_res.resolution.overlay_note,
                .set = &rset,
                .forced_recipe = forced_recipe,
                .variant = show_args.variant,
                .generation_config_defaults = null,
                .env_memory_budget_mb = env_memory_budget_mb,
                .flags = .{
                    .context = show_args.context,
                    .max_concurrent = show_args.max_concurrent,
                    .memory_budget_mb = show_args.memory_budget_mb,
                    .engine_options_json = show_args.engine_options,
                    .defaults_json = show_args.defaults,
                },
                .picker = null,
                .no_engine_package = backend_res.is_builtin_engine and !show_args.engine_set,
            }, &rdiag) catch |err| {
                std.debug.print("qsrv: recipe resolution failed ({s}): {s}\n", .{ @errorName(err), rdiag.message() });
                std.process.exit(1);
            };
            defer resolved.deinit(gpa);

            if (show_args.use_generation_config) {
                var model_diag: qs.recipes.Diagnostic = .{};
                var model_res = qs.recipes.resolveProjectModel(gpa, io, .{
                    .project_dir = backend_res.effective_project_dir,
                    .scope = backend_res.scope,
                    .model_arg = if (show_args.model_set) show_args.model_dir else null,
                    .recipe_weight = resolved.weight,
                    .recipe_weight_candidates = resolved.weight_candidates,
                    .recipe_tokenizer = resolved.tokenizer,
                    .require_tokenizer = false,
                    .memory_budget_bytes = resolved.memoryBudgetBytes(),
                    .memory_budget_hint = resolved.memoryBudgetHint(),
                    .recipe_label = leafRecipeLabel(&resolved),
                    .engine_package_dir = backend_res.engine_package_dir,
                    .endpoint = backend_res.resolution.backend,
                    .picker = null,
                    .install_weight_fn = null,
                }, &model_diag) catch |err| {
                    if (model_diag.message().len > 0) {
                        std.debug.print("qsrv: {s}\n", .{model_diag.message()});
                    } else {
                        std.debug.print("qsrv: failed to resolve model ({s})\n", .{@errorName(err)});
                    }
                    std.process.exit(1);
                };
                defer model_res.deinit(gpa);

                var bad_param: ?[]const u8 = null;
                const gc_defaults = qs.openai.loadGenerationConfigPartial(gpa, model_res.model_dir, 0, &bad_param) catch |err| {
                    if (bad_param) |field| {
                        std.debug.print("qsrv: invalid '{s}' in generation_config.json from '{s}' ({s})\n", .{ field, model_res.model_dir, @errorName(err) });
                    } else {
                        std.debug.print("qsrv: failed to load generation_config.json from '{s}' ({s})\n", .{ model_res.model_dir, @errorName(err) });
                    }
                    std.process.exit(1);
                };
                const re_resolved = qs.recipes.resolveServeConfig(gpa, .{
                    .device = &backend_res.resolution.profile,
                    .backend = backend_res.resolution.backend,
                    .backend_rule = @tagName(backend_res.resolution.rule),
                    .overlay_note = backend_res.resolution.overlay_note,
                    .set = &rset,
                    .forced_recipe = forced_recipe,
                    .variant = show_args.variant,
                    .generation_config_defaults = gc_defaults,
                    .env_memory_budget_mb = env_memory_budget_mb,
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
                resolved.deinit(gpa);
                resolved = re_resolved;
            }

            if (cmd == .recipe_show) {
                try qs.recipes.formatRecipeShow(gpa, &stdout_writer.interface, &backend_res.resolution.profile, &resolved, show_args.json);
                try stdout_writer.interface.flush();
                return;
            }

            var schema: ?qe.OptionsSchema = null;
            defer if (schema) |*s| s.deinit();
            const option_list: qs.recipes.EngineOptionList = blk: {
                if (backend_res.is_builtin_engine) break :blk .none;
                const lib_path = backend_res.engine_library_path orelse
                    if (backend_res.engine_package_dir == null) show_args.engine else break :blk .{ .not_built = backend_res.scope };
                var library = qs.EngineLibrary.load(gpa, lib_path, null) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => break :blk .load_failed,
                };
                schema = readOptionsSchemaOrExit(gpa, &library, lib_path);
                break :blk if (schema) |*s| .{ .listed = s } else .none;
            };
            try qs.recipes.formatRecipeHelp(gpa, &stdout_writer.interface, &resolved, option_list, show_args.json);
            try stdout_writer.interface.flush();
            return;
        },
        .check_abi_worker => |w| {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            qs.check_abi.runWorker(io, arena.allocator(), w);
        },
        .check_abi => |c| {
            if (c.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }
            var arena_state = std.heap.ArenaAllocator.init(gpa);
            defer arena_state.deinit();
            const arena = arena_state.allocator();

            var library = c.engine orelse "";
            var package_dir: ?[]const u8 = null;
            var backend: ?[]const u8 = null;
            if (c.engine == null or !qs.recipes.isDirectLibraryPath(c.engine.?)) {
                var backend_diag: qs.recipes.Diagnostic = .{};
                const res = qs.recipes.resolveProjectBackend(arena, io, .{
                    .project_dir = ".",
                    .home_dir = env_cfg.get(.home),
                    .quickpack_home = env_cfg.get(.quickpack_home),
                    .engine_arg = c.engine orelse qs.cli.DEFAULT_ENGINE,
                    .engine_explicit = c.engine != null,
                    .env_endpoint = env_cfg.get(.endpoint),
                    .probe_options = .{ .overlays = .{
                        .home = env_cfg.get(.home),
                        .env_file = env_cfg.get(.quickdevice_file),
                    } },
                    .picker = picker_io,
                    .diag = &backend_diag,
                }) catch |err| {
                    if (backend_diag.message().len > 0) {
                        std.debug.print("qsrv check-abi: cannot find the engine ({s}): {s}\n", .{ @errorName(err), backend_diag.message() });
                    } else {
                        std.debug.print("qsrv check-abi: cannot find the engine ({s})\n", .{@errorName(err)});
                    }
                    std.process.exit(1);
                };
                library = res.engine_library_path orelse {
                    std.debug.print("qsrv check-abi: this folder has no model package; pass --engine <pkg|path>\n", .{});
                    std.process.exit(1);
                };
                package_dir = res.engine_package_dir;
                backend = res.resolution.backend;
            }

            const self_exe = self_exe_res catch |err| {
                std.debug.print("qsrv check-abi: cannot find the qsrv executable ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            const report = qs.check_abi.run(io, arena, self_exe, library, package_dir, backend, c.timeout_s) catch |err| {
                std.debug.print("qsrv check-abi: cannot run the checks ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            try qs.check_abi.writeReport(&stdout_writer.interface, arena, &report, c.json);
            try stdout_writer.interface.flush();
            if (!report.ok) std.process.exit(1);
            return;
        },
        .bench => |b| {
            if (b.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }
            if (builtin.os.tag != .macos) {
                // The cool gate, the empty-box wait, the memory guard and the peak-memory column are the macOS forms
                // of the harness's; Linux has others, not ported yet.
                std.debug.print("qsrv bench: runs on macOS only (the Linux forms of the harness's checks are not ported)\n", .{});
                std.process.exit(1);
            }
            var wdiag: qs.bench.LoadDiagnostic = .{};
            var workloads = (if (b.prompts_dir) |dir|
                qs.bench.loadWorkloads(gpa, dir, qs.bench.MAX_BODY_BYTES, &wdiag)
            else
                qs.bench.loadBuiltinWorkloads(gpa, &wdiag)) catch |err| {
                std.debug.print("qsrv bench: cannot load the prompts ({s}): {s}\n", .{ @errorName(err), wdiag.message() });
                std.process.exit(1);
            };
            defer workloads.deinit(gpa);

            const self_exe = self_exe_res catch |err| {
                std.debug.print("qsrv bench: cannot find the qsrv executable ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            const flags = try qs.cli.benchServerFlags(gpa, cli_args[1..]);
            defer gpa.free(flags);
            const server_argv = try gpa.alloc([]const u8, flags.len + 1);
            defer gpa.free(server_argv);
            server_argv[0] = self_exe;
            @memcpy(server_argv[1..], flags);

            qs.bench.runCell(io, gpa, &workloads, .{
                .server_argv = server_argv,
                .user = .{ .quickpack_home = env_cfg.get(.quickpack_home), .home = env_cfg.get(.home) },
                .sampling_json = b.sampling orelse qs.bench.GREEDY_SAMPLING,
                .settings_json = b.settings,
                .json_path = b.json_path orelse "bench.json",
                .runs_dir = b.runs_dir orelse "bench-runs",
                .guard_gib = b.guard_gib,
                .valid_require = b.valid_require,
                .valid_forbid = b.valid_forbid,
                .drafter = b.drafter orelse .none,
            }, &stdout_writer.interface, &stderr_writer.interface) catch |err| {
                std.debug.print("qsrv bench: stopped ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            return;
        },
        .kl_eval => |k| {
            if (k.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }
            const self_exe = self_exe_res catch |err| {
                std.debug.print("qsrv kl-eval: cannot find the qsrv executable ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            const ref_argv = try k.ref.serverArgv(gpa, self_exe);
            defer gpa.free(ref_argv);
            const cand_argv = try k.cand.serverArgv(gpa, self_exe);
            defer gpa.free(cand_argv);
            const sa: std.posix.Sigaction = .{
                .handler = .{ .handler = handleKlCancel },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(std.posix.SIG.INT, &sa, null);
            std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
            var why: qs.kl_eval.Refusal = .{};
            qs.kl_eval.run(io, gpa, .{
                .ref_argv = ref_argv,
                .cand_argv = cand_argv,
                .prompt_file = k.prompt_file,
                .tokens = k.tokens orelse qs.kl_eval.DEFAULT_TOKENS,
                .top_k = k.top_k orelse qs.kl_eval.DEFAULT_TOP_K,
                .json = k.json,
                .out_path = k.out_path,
            }, &g_kl_cancel, &stdout_writer.interface, &stderr_writer.interface, &why) catch |err| {
                const message = if (err == error.Refused) why.message() else @errorName(err);
                std.debug.print("qsrv kl-eval: no result: {s}\n", .{message});
                std.process.exit(1);
            };
            return;
        },
        .serve => |parsed| {
            if (parsed.help) {
                std.debug.print("{s}", .{qs.cli.USAGE});
                return;
            }

            var loaded_api_key: ?[]u8 = null;
            defer if (loaded_api_key) |k| {
                @memset(k, 0);
                gpa.free(k);
            };
            const effective_api_key: ?[]const u8 = if (parsed.api_key_file) |key_path| blk: {
                var key_diag: qs.api_key.Diagnostic = .{};
                const loaded = qs.api_key.loadFileAlloc(gpa, key_path, &key_diag) catch {
                    std.debug.print("qsrv: {s}\n", .{key_diag.message()});
                    std.process.exit(1);
                };
                loaded_api_key = loaded;
                break :blk loaded;
            } else parsed.api_key;

            const diag_clock = qs.diag.Clock.monotonic();
            const t_proc_start = diag_clock.nowNs(io);

            var backend_diag: qs.recipes.Diagnostic = .{};
            const t_device_start = diag_clock.nowNs(io);
            var backend_res = qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = ".",
                .home_dir = env_cfg.get(.home),
                .quickpack_home = env_cfg.get(.quickpack_home),
                .engine_arg = parsed.engine,
                .engine_explicit = parsed.engine_set,
                .env_endpoint = env_cfg.get(.endpoint),
                .probe_options = probeOptionsFromEnv(env_cfg),
                .picker = picker_io,
                .diag = &backend_diag,
            }) catch |err| {
                if (backend_diag.message().len > 0) {
                    std.debug.print("qsrv: {s}\n", .{backend_diag.message()});
                } else {
                    std.debug.print("qsrv: failed to resolve backend/lock ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            };
            defer backend_res.deinit(gpa);
            const t_after_device = diag_clock.nowNs(io);
            try qs.recipes.writeUserPackagesLine(&stderr_writer.interface, &backend_res);

            var conflict: qd.devmatch.SealConflict = undefined;
            var load_detail: ?[]u8 = null;
            defer if (load_detail) |d| gpa.free(d);
            const embedded_recipes: []const qd.RecipeBuffer = if (backend_res.is_builtin_engine)
                qs.recipes.builtinRecipeBuffers()
            else
                &.{};
            var rset = qs.recipes.loadServeRecipeSetWithEmbeddedDetail(gpa, io, embedded_recipes, backend_res.engine_package_dir, backend_res.effective_project_dir, &conflict, &load_detail, &stderr_writer.interface) catch |err| {
                stderr_writer.interface.flush() catch {};
                var err_buf: [1024]u8 = undefined;
                std.debug.print("{s}\n", .{qs.recipes.formatRecipeLoadFailure(&err_buf, err, load_detail)});
                std.process.exit(1);
            };
            stderr_writer.interface.flush() catch {};
            defer rset.deinit(gpa);

            const forced_recipe = parsed.recipe orelse env_cfg.get(.qsrv_recipe);
            const env_mb_raw = env_cfg.get(.qsrv_memory_budget_mb);
            const env_memory_budget_mb: ?u64 = if (env_mb_raw > 0) env_mb_raw else null;
            var rdiag: qs.recipes.Diagnostic = .{};
            var resolved = qs.recipes.resolveServeConfig(gpa, .{
                .device = &backend_res.resolution.profile,
                .backend = backend_res.resolution.backend,
                .backend_rule = @tagName(backend_res.resolution.rule),
                .overlay_note = backend_res.resolution.overlay_note,
                .set = &rset,
                .forced_recipe = forced_recipe,
                .variant = parsed.variant,
                .generation_config_defaults = null,
                .env_memory_budget_mb = env_memory_budget_mb,
                .flags = .{
                    .context = if (parsed.context_set) parsed.context else null,
                    .max_concurrent = if (parsed.max_concurrent_set) parsed.max_concurrent else null,
                    .memory_budget_mb = parsed.memory_budget_mb,
                    .engine_options_json = parsed.engine_options,
                    .defaults_json = parsed.defaults,
                },
                .picker = picker_io,
                .no_engine_package = backend_res.is_builtin_engine and !parsed.engine_set,
            }, &rdiag) catch |err| {
                if (err == error.EndOfStream) {
                    std.debug.print("qsrv: {s}\n", .{rdiag.message()});
                } else {
                    std.debug.print("qsrv: recipe resolution failed ({s}): {s}\n", .{ @errorName(err), rdiag.message() });
                }
                std.process.exit(1);
            };
            defer resolved.deinit(gpa);
            const t_after_recipe = diag_clock.nowNs(io);

            const engine_lib_path: ?[]const u8 = if (backend_res.is_builtin_engine)
                null
            else
                backend_res.engine_library_path orelse parsed.engine;

            // Refuse a wrong engine option before a weight pack is installed or loaded (#1656).
            var engine_library: ?qs.EngineLibrary = null;
            if (engine_lib_path) |lib_p| {
                engine_library = qs.EngineLibrary.load(gpa, lib_p, io) catch |err| {
                    const why = qs.EngineLibrary.lastLoadError();
                    if (err == error.HostOsTooOld) {
                        std.debug.print("qsrv: engine '{s}' {s}\n", .{ lib_p, why });
                    } else {
                        std.debug.print("qsrv: failed to open engine '{s}' ({s})\n", .{ lib_p, @errorName(err) });
                        if (why.len > 0) std.debug.print("qsrv: dlopen: {s}\n", .{why});
                    }
                    std.process.exit(1);
                };
                var schema = readOptionsSchemaOrExit(gpa, &engine_library.?, lib_p);
                if (schema) |*s| {
                    defer s.deinit();
                    var odiag: qs.recipes.Diagnostic = .{};
                    qs.recipes.checkEngineOptions(gpa, s, &resolved, &stderr_writer.interface, &odiag) catch |err| {
                        stderr_writer.interface.flush() catch {};
                        std.debug.print("qsrv: {s} ({s}); `qsrv recipe help` lists the options\n", .{ odiag.message(), @errorName(err) });
                        std.process.exit(1);
                    };
                    try stderr_writer.interface.flush();
                } else if (resolved.tokenizer) |tok_name| {
                    std.debug.print(
                        "qsrv: recipe sets serve.tokenizer ('{s}'), but engine '{s}' does not declare an options schema with 'tokenizer_dir' (update the engine or omit serve.tokenizer)\n",
                        .{ tok_name, lib_p },
                    );
                    std.process.exit(1);
                }
            }
            const t_after_options = diag_clock.nowNs(io);

            var model_diag: qs.recipes.Diagnostic = .{};
            var model_res = qs.recipes.resolveProjectModel(gpa, io, .{
                .project_dir = backend_res.effective_project_dir,
                .scope = backend_res.scope,
                .model_arg = if (parsed.model_set) parsed.model_dir else null,
                .recipe_weight = resolved.weight,
                .recipe_weight_candidates = resolved.weight_candidates,
                .recipe_tokenizer = resolved.tokenizer,
                .memory_budget_bytes = resolved.memoryBudgetBytes(),
                .memory_budget_hint = resolved.memoryBudgetHint(),
                .recipe_label = leafRecipeLabel(&resolved),
                .engine_package_dir = backend_res.engine_package_dir,
                .endpoint = backend_res.resolution.backend,
                .picker = picker_io,
                .install_weight_fn = runQpkInstallWeight,
                .qpk_version_fn = readQpkVersion,
            }, &model_diag) catch |err| {
                if (model_diag.message().len > 0) {
                    std.debug.print("qsrv: {s}\n", .{model_diag.message()});
                } else {
                    std.debug.print("qsrv: failed to resolve model ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            };
            defer model_res.deinit(gpa);
            const resolved_model_dir = model_res.model_dir;

            if (parsed.use_generation_config) {
                var bad_param: ?[]const u8 = null;
                const gc_defaults = qs.openai.loadGenerationConfigPartial(gpa, resolved_model_dir, 0, &bad_param) catch |err| {
                    if (bad_param) |field| {
                        std.debug.print("qsrv: invalid '{s}' in generation_config.json from '{s}' ({s})\n", .{ field, resolved_model_dir, @errorName(err) });
                    } else {
                        std.debug.print("qsrv: failed to load generation_config.json from '{s}' ({s})\n", .{ resolved_model_dir, @errorName(err) });
                    }
                    std.process.exit(1);
                };
                const pinned_leaf = if (forced_recipe == null and parsed.variant == null) leafRecipeLabel(&resolved) else forced_recipe;
                const re_resolved = qs.recipes.resolveServeConfig(gpa, .{
                    .device = &backend_res.resolution.profile,
                    .backend = backend_res.resolution.backend,
                    .backend_rule = @tagName(backend_res.resolution.rule),
                    .overlay_note = backend_res.resolution.overlay_note,
                    .set = &rset,
                    .forced_recipe = pinned_leaf,
                    .variant = if (pinned_leaf != null) null else parsed.variant,
                    .generation_config_defaults = gc_defaults,
                    .env_memory_budget_mb = env_memory_budget_mb,
                    .flags = .{
                        .context = if (parsed.context_set) parsed.context else null,
                        .max_concurrent = if (parsed.max_concurrent_set) parsed.max_concurrent else null,
                        .memory_budget_mb = parsed.memory_budget_mb,
                        .engine_options_json = parsed.engine_options,
                        .defaults_json = parsed.defaults,
                    },
                    .picker = null,
                }, &rdiag) catch |err| {
                    std.debug.print("qsrv: recipe resolution failed ({s}): {s}\n", .{ @errorName(err), rdiag.message() });
                    std.process.exit(1);
                };
                resolved.deinit(gpa);
                resolved = re_resolved;
            }

            qs.recipes.formatStartupLine(gpa, &stderr_writer.interface, &resolved) catch {};
            stderr_writer.interface.flush() catch {};
            const t_after_model = diag_clock.nowNs(io);

            const resolved_tokenizer_dir = model_res.effectiveTokenizerDir();
            if (model_res.tokenizer_package_name) |tok_pkg| {
                std.debug.print("qsrv: tokenizer pack: {s} ({s})\n", .{ tok_pkg, resolved_tokenizer_dir });
            }

            // Load single-owner pure-Zig host tokenizer/template runtime before opening the engine (D7).
            var qt_tok = qt.Tokenizer.openModelDir(io, gpa, resolved_tokenizer_dir) catch |err| {
                const detail = qt.lastErrorAlloc(gpa) catch "";
                defer if (detail.len > 0) gpa.free(detail);
                const msg = qs.tokenizer.formatOpenModelDirErrorAlloc(gpa, resolved_tokenizer_dir, err, detail) catch null;
                defer if (msg) |m| gpa.free(m);
                if (msg) |m| {
                    std.debug.print("{s}\n", .{m});
                } else {
                    std.debug.print("qsrv: failed to open tokenizer from '{s}' ({s}): {s}\n", .{ resolved_tokenizer_dir, @errorName(err), detail });
                }
                std.process.exit(1);
            };
            defer qt_tok.deinit();
            const t_after_tok = diag_clock.nowNs(io);

            const template_places: qs.tokenizer.ChatTemplates.Places = .{
                .model_dir = resolved_tokenizer_dir,
                .engine_dir = backend_res.engine_package_dir,
                .file = parsed.chat_template_path,
                .variant = parsed.chat_template_variant,
            };
            var templates = switch (qs.tokenizer.ChatTemplates.open(gpa, template_places)) {
                .ok => |t| t,
                .failed => |failure| {
                    std.debug.print("qsrv: {s}\n", .{failure.message()});
                    std.process.exit(1);
                },
            };
            defer templates.deinit();
            const chat_tpl_holder = templates.chatTemplate();
            const template_status: qs.TemplateStatus = if (chat_tpl_holder) |*tpl| .{ .available = tpl } else .unavailable;

            var start_line_buf: [2048]u8 = undefined;
            std.debug.print("qsrv: {s}\n", .{templates.startLine(&start_line_buf, template_places)});
            if (templates.default) |t| if (t.notice.len > 0) std.debug.print("qsrv: {s}\n", .{t.notice});
            if (templates.tool_use) |t| if (t.notice.len > 0) std.debug.print("qsrv: tool_use template: {s}\n", .{t.notice});

            const t_after_tpl = diag_clock.nowNs(io);

            const effective_options_json: []u8 = qs.recipes.buildEffectiveOptionsJsonAlloc(
                gpa,
                resolved.options_json,
                model_res.tokenizer_dir,
                parsed.prompt_logits_dump,
            ) catch |err| {
                std.debug.print("qsrv: failed to encode engine options ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            defer gpa.free(effective_options_json);

            const effective_max_concurrent: u32 = if (parsed.prompt_logits_dump) |dump_path| blk_mc: {
                std.debug.print(
                    "qsrv: --prompt-logits-dump enabled (diagnostic): forcing max_concurrent=1; writing prompt logits to '{s}'\n",
                    .{dump_path},
                );
                break :blk_mc 1;
            } else resolved.max_concurrent;

            const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
            const open_cfg: qs.OpenConfig = .{
                .model_dir = resolved_model_dir,
                .context = resolved.context,
                .max_concurrent = effective_max_concurrent,
                .memory_budget = resolved.memoryBudgetBytes(),
                .memory_budget_hint = resolved.memoryBudgetHint(),
                .settings_json = "", // Reserved per #827; engine options go strictly via options_json.
                .options_json = effective_options_json,
                .served_model_name = parsed.served_model_name,
            };

            var verdict: qe.Verdict = .{};
            var open_timing: qs.EngineHost.OpenTiming = .{};
            const t_open_start = diag_clock.nowNs(io);
            const t_load_start = t_open_start - if (engine_library) |l| l.dlopen_ns else 0;
            var host = if (engine_library) |library|
                qs.EngineHost.openLibrary(gpa, library, open_cfg, created, &verdict, io, &open_timing) catch |err| {
                    const w = &stderr_writer.interface;
                    w.print("qsrv: failed to open engine '{s}' ({s}): ", .{ engine_lib_path.?, @errorName(err) }) catch {};
                    qs.recipes.writeOpenRefusal(w, &resolved, verdict.whySlice()) catch {};
                    w.writeByte('\n') catch {};
                    w.flush() catch {};
                    std.process.exit(1);
                }
            else blk_open: {
                const h = qs.EngineHost.open(gpa, &qe.builtin_engine, open_cfg, created, &verdict) catch |err| {
                    std.debug.print("qsrv: failed to open builtin engine ({s}): {s}\n", .{ @errorName(err), verdict.whySlice() });
                    std.process.exit(1);
                };
                const t_builtin_end = diag_clock.nowNs(io);
                open_timing.open_ns = if (t_builtin_end >= t_load_start) t_builtin_end - t_load_start else 0;
                break :blk_open h;
            };
            const t_load_end = diag_clock.nowNs(io);
            defer host.close();

            if (parsed.prompt_logits_dump != null and !host.info.caps.prompt_logprobs) {
                std.debug.print("qsrv: engine does not support --prompt-logits-dump (missing Caps.prompt_logprobs)\n", .{});
                std.process.exit(1);
            }

            // Compute engine/binary SHA-256 after the load timer stops.
            // For the built-in engine, hash the running executable path from the OS (#1821)
            // instead of searching `PATH` or falling back to CWD.
            const sha_opt: ?[64]u8 = if (engine_lib_path) |lib_p|
                qs.diag.hashBinaryFileSha256Hex(gpa, lib_p)
            else if (self_exe_res) |self_p|
                qs.diag.hashBinaryFileSha256Hex(gpa, self_p)
            else |_|
                null;
            const fp_after_load = qs.diag.readFootprint();
            const t_after_sha = diag_clock.nowNs(io);
            const load_s: f64 = if (t_load_end >= t_load_start)
                @as(f64, @floatFromInt(t_load_end - t_load_start)) / 1_000_000_000.0
            else
                0.0;

            const startup_tool_calls: []const u8 = switch (template_status) {
                .available => |tpl| tpl.toolDialect(true).startupLabel(true),
                .unavailable => qs.tokenizer.ToolDialect.none.startupLabel(false),
            };
            const effective_max_connections = qs.http_server.resolveMaxConnections(
                if (parsed.max_connections_set) parsed.max_connections else null,
                host.info.max_concurrent,
            );
            const request_mem_limits = qs.request_memory.resolveLimits(
                parsed.request_memory_mb,
                parsed.request_memory_total_mb,
                parsed.max_body_bytes,
            );

            var diag_sink = qs.diag.LogSink.stderr();
            diag_sink.writeStartupReport(io, .{
                .engine = engine_lib_path orelse backend_res.selected_engine_name orelse parsed.engine,
                .sha256_hex = if (sha_opt) |*sh| sh[0..] else null,
                .abi_version = host.abiVersion(),
                .name = host.info.nameSlice(),
                .version = host.info.versionSlice(),
                .model_dir = resolved_model_dir,
                .context_window = host.info.context_window,
                .max_concurrent = host.info.max_concurrent,
                .max_concurrent_auto_requested = (effective_max_concurrent == 0),
                .max_connections = effective_max_connections,
                .request_memory_per_mb = request_mem_limits.perRequestMb(),
                .request_memory_total_mb = request_mem_limits.totalMb(),
                .request_memory_body_mb = request_mem_limits.bodyMb(),
                .caps = host.info.caps,
                .load_s = load_s,
                .footprint_bytes = fp_after_load.current_bytes,
                .tool_calls = startup_tool_calls,
                .engine_says = host.info.startupSlice(),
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

            if (qs.openai.checkDefaultsAgainstCaps(host.info.caps, sampling_defaults)) |refused| {
                std.debug.print("qsrv: the sampling defaults (from --defaults, the recipe or generation_config.json) are refused: {s}\n", .{refused.message});
                std.process.exit(1);
            }

            var server = qs.HttpServer.bind(gpa, io, &host, &tok, .{
                .host = parsed.host,
                .port = parsed.port,
                .max_connections = effective_max_connections,
                .max_body_bytes = parsed.max_body_bytes,
                .request_memory_per_mb = parsed.request_memory_mb,
                .request_memory_total_mb = parsed.request_memory_total_mb,
                .api_key = effective_api_key,
                .allow_origins = parsed.allowOrigins(),
                .sampling_defaults = sampling_defaults,
                .chat_template = template_status,
                .diag_clock = diag_clock,
                .diag_sink = &diag_sink,
                .prompt_logits_dump_enabled = parsed.prompt_logits_dump != null,
            }) catch |err| {
                var err_buf: [256]u8 = undefined;
                std.debug.print("{s}\n", .{qs.HttpServer.formatBindError(&err_buf, parsed.host, parsed.port, err)});
                std.process.exit(1);
            };

            // Async-signal-safe self-pipe triggers `server.stop()` from a normal thread context.
            var pipe_fds: [2]std.posix.fd_t = .{ -1, -1 };
            var watcher_thread: ?std.Thread = null;
            if (@hasDecl(std.posix, "sigaction")) {
                const pipe_rc = std.c.pipe(&pipe_fds);
                if (pipe_rc != 0) {
                    std.debug.print("qsrv: cannot set up the stop signals: pipe failed ({t}); without them SIGINT and SIGTERM end qsrv at once, with no drain. If the open-file limit is reached, raise it (ulimit -n).\n", .{std.posix.errno(pipe_rc)});
                    std.process.exit(1);
                }
                g_sig_count.store(0, .release);
                g_sig_write_fd.store(pipe_fds[1], .release);
                watcher_thread = std.Thread.spawn(.{}, signalWatcherMain, .{ pipe_fds[0], &server }) catch |err| {
                    std.debug.print("qsrv: cannot set up the stop signals: cannot start their thread ({s}); without them SIGINT and SIGTERM end qsrv at once, with no drain\n", .{@errorName(err)});
                    std.process.exit(1);
                };
                const stop_limit: std.posix.Sigaction = .{
                    .handler = .{ .handler = handleStopLimit },
                    .mask = std.posix.sigemptyset(),
                    .flags = 0,
                };
                std.posix.sigaction(std.posix.SIG.ALRM, &stop_limit, null);
                const sa: std.posix.Sigaction = .{
                    .handler = .{ .handler = handleSignal },
                    .mask = std.posix.sigemptyset(),
                    .flags = 0,
                };
                std.posix.sigaction(std.posix.SIG.INT, &sa, null);
                std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
            }
            defer {
                g_sig_write_fd.store(-1, .release);
                if (pipe_fds[1] >= 0) _ = std.c.close(pipe_fds[1]);
                if (watcher_thread) |wt| wt.join();
                if (pipe_fds[0] >= 0) _ = std.c.close(pipe_fds[0]);
                server.deinit();
            }

            const t_ready = diag_clock.nowNs(io);
            diag_sink.writeListeningLine(io, parsed.host, server.boundPort());
            diag_sink.writeStartupTimingLine(io, .{
                .device_ms = qs.diag.elapsedMsNs(t_device_start, t_after_device),
                .recipe_ms = qs.diag.elapsedMsNs(t_after_device, t_after_recipe),
                .model_ms = qs.diag.elapsedMsNs(t_after_options, t_after_model),
                .tok_ms = qs.diag.elapsedMsNs(t_after_model, t_after_tok),
                .tpl_ms = qs.diag.elapsedMsNs(t_after_tok, t_after_tpl),
                .dlopen_ms = qs.diag.elapsedMsNs(0, open_timing.dlopen_ns),
                .open_ms = qs.diag.elapsedMsNs(0, open_timing.open_ns),
                .sha_ms = qs.diag.elapsedMsNs(t_load_end, t_after_sha),
                .bind_ms = qs.diag.elapsedMsNs(t_after_sha, t_ready),
                .ready_ms = qs.diag.elapsedMsNs(t_proc_start, t_ready),
            });
            g_log_queue = .{ .io = io };
            g_log_queue.start(&diag_sink) catch |err| {
                std.debug.print("qsrv: cannot start the log thread ({s})\n", .{@errorName(err)});
                std.process.exit(1);
            };
            server.serve();
            // No request is left, so nothing can hang any more.
            _ = std.c.alarm(0);
            g_log_queue.close(1_000);
        },
    }
}
