// SPDX-License-Identifier: Apache-2.0
//! Row family `tl` (TL-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "TL-1",
        .added_by = "TL-Z",
        .scope = &.{""},
        .except = &.{
            .{ .path = "build.zig", .names = &.{"argv"}, .reason = root.Except.build_program },
            .{ .path = "scripts/build_graph_audit.zig", .names = &.{"argv"}, .reason = root.Except.build_program },
            .{ .path = "packages/quickgroup-catalog/src/qs_aot.zig", .names = &.{ "argv", "spawn" }, .reason = root.Except.build_program },
        },
        .owners = &.{
            .{ .path = "packages/quickpack/src/tools.zig" },
            .{ .path = "packages/quickpack/src/program.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "runOne" },
                .name = "argv",
                .count = 6,
                .reason = "qsrv bench starts a fresh qsrv server child per run (env HOME=<run folder>, this executable and the user's server flags), as the shared harness does",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "runOne" },
                .name = "spawn",
                .count = 2,
                .reason = "qsrv bench starts the memory timeline thread and the memory guard thread",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "startChild" },
                .name = "argv",
                .count = 3,
                .reason = "qsrv bench and qsrv kl-eval start this same executable as their server child",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "startChild" },
                .name = "spawn",
                .count = 2,
                .reason = "starts the server child and the threads that drain its two log pipes",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "Server.start" },
                .name = "argv",
                .count = 2,
                .reason = "qsrv kl-eval starts this same executable as its server child",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval.zig", .decl = "dumpSide" },
                .name = "argv",
                .count = 3,
                .reason = "qsrv kl-eval adds --prompt-logits-dump to the flags of its server child",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "argv",
                .count = 2,
                .reason = "test: the /bin/sh child that stands in for each qsrv",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/kl_eval_tests.zig", .decl = "runWith" },
                .name = "spawn",
                .count = 2,
                .reason = "test: the thread of the loopback stub server, and the thread that interrupts the run",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "Running" },
                .name = "Child",
                .count = 1,
                .reason = "qsrv bench keeps its own server child to stop and reap it",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "exchange" },
                .name = "spawn",
                .count = 1,
                .reason = "a watchdog thread limits each /health poll (the harness's curl -m 2) and each request of qsrv kl-eval",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_run.zig", .decl = "sendChat" },
                .name = "spawn",
                .count = 1,
                .reason = "qsrv bench ends a request idle past the harness client's limit with a watchdog thread",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_box.zig", .decl = "tool" },
                .name = "argv",
                .count = 3,
                .reason = "qsrv bench reads the box as the harness's run1 does: pgrep, memory_pressure, sysctl, vm_stat and ioreg",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_box.zig", .decl = "tool" },
                .name = "spawn",
                .count = 1,
                .reason = "qsrv bench reads the box as the harness's run1 does: pgrep, memory_pressure, sysctl, vm_stat and ioreg",
                .remover = "none: benchmark harness port outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/check_abi.zig", .decl = "run" },
                .name = "argv",
                .count = 1,
                .reason = "qsrv check-abi runs its checks in a child of this same executable, so a plugin that crashes or hangs is a failed check (#2146)",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/check_abi.zig", .decl = "run" },
                .name = "spawn",
                .count = 1,
                .reason = "qsrv check-abi runs its checks in a child of this same executable, so a plugin that crashes or hangs is a failed check (#2146)",
                .remover = "none: child process lifecycle",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub.start" },
                .name = "spawn",
                .count = 1,
                .reason = "test: the loopback stub server that stands in for a qsrv child's HTTP side",
                .remover = "none: benchmark harness port tests",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/bench_tests.zig", .decl = "Stub.end" },
                .name = "spawn",
                .count = 1,
                .reason = "test: the time limit on the loopback stub server",
                .remover = "none: benchmark harness port tests",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "MetalToolchain.resolveWithVerifier" },
                .name = "argv",
                .count = 1,
                .reason = "runs scripts/fetch-pinned.sh --verify to validate pinned Metal toolchain",
                .remover = "none: dev/build validator tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "validateMetallibWithToolchain" },
                .name = "argv",
                .count = 2,
                .reason = "runs pinned metal-readobj and metal-nm to validate metallib artifacts",
                .remover = "none: dev/build validator tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "extractAirWithToolchain" },
                .name = "argv",
                .count = 1,
                .reason = "runs pinned metal-objcopy to extract AIR bitcode from metallib",
                .remover = "none: dev/build validator tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/validators.zig", .decl = "compileSmokeMetallibForTest" },
                .name = "argv",
                .count = 2,
                .reason = "compiles smoke Metal fixture with pinned metal/metallib tools for validator tests",
                .remover = "none: test helper outside quickpack",
            },
            .{
                .site = .{ .path = "tools/zigcheck/walk.zig", .decl = "listGitSources" },
                .name = "argv",
                .count = 1,
                .reason = "std-only static checker asks git ls-files which files are sources",
                .remover = "none: zigcheck std-only walker",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/quant_admit_rows.zig", .decl = "main" },
                .name = "spawn",
                .count = 1,
                .reason = "the quantized admission row runner runs each row in its own process, so a row that aborts on an older build fails alone",
                .remover = "none: test harness tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/quant_admit_rows.zig", .decl = "main" },
                .name = "argv",
                .count = 1,
                .reason = "the quantized admission row runner re-runs itself with --row <id>",
                .remover = "none: test harness tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/test/expect_compile_fail.zig", .decl = "runExpectFail" },
                .name = "argv",
                .count = 3,
                .reason = "compile-fail test harness invokes zig build/test and asserts failure",
                .remover = "none: test harness tool outside quickpack",
            },
            .{
                .site = .{ .path = "tools/package_deps_check.zig", .decl = "StepCache.hasStep" },
                .name = "argv",
                .count = 1,
                .reason = "build-time A2 package-deps-check invokes zig build -l to verify build steps (#905)",
                .remover = "none: dev/build checker tool outside quickpack",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "runCmd" },
                .name = "argv",
                .count = 4,
                .reason = "zero-overhead IR verification harness runs compiler commands",
                .remover = "none: test harness tool outside quickpack",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "verifyPinnedMetalToolchain" },
                .name = "argv",
                .count = 1,
                .reason = "zero-overhead harness invokes scripts/fetch-pinned.sh --verify",
                .remover = "none: test harness tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runXcrunCandidate" },
                .name = "argv",
                .count = 1,
                .reason = "single-owner Metal SDK resolver runs verified developer-dir xcrun",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runMetalCompile" },
                .name = "argv",
                .count = 1,
                .reason = "single-owner Metal compiler runner invokes verified metal binary with -isysroot",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "main" },
                .name = "spawn",
                .count = 1,
                .reason = "differential oracle runner spawns Ruby Psych process",
                .remover = "none: test oracle tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "main" },
                .name = "argv",
                .count = 1,
                .reason = "differential oracle runner passes argv to Ruby Psych process",
                .remover = "none: test oracle tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "argv",
                .count = 1,
                .reason = "C-ABI symbol audit build tool runs nm against built library",
                .remover = "none: build audit tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "inBackground" },
                .name = "spawn",
                .count = 1,
                .reason = "compiles pipelines off the caller's thread via std.Thread.spawn (not a child process)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/prewarm.zig", .decl = "startWithItems" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns one QOS_CLASS_UTILITY background pre-warm worker thread via std.Thread.spawn (not a child process, #1477)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/runtime.zig", .decl = "EngineRuntime.openInSlot" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns library-owned worker thread via std.Thread.spawn (not a child process)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickengine/src/close_contract.zig", .decl = "CloseContract.Call.start" },
                .name = "spawn",
                .count = 1,
                .reason = "test: a close or a cancel on a thread of its own, via std.Thread.spawn (not a child process)",
                .remover = "none: std.Thread.spawn test thread",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.serve" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns bounded HTTP connection worker thread via std.Thread.spawn (not a child process)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/http_server.zig", .decl = "HttpServer.refuse" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns a bounded thread that finishes a refused connection via std.Thread.spawn (not a child process, #1969)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/diag.zig", .decl = "LogQueue.start" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns the one thread that writes the log via std.Thread.spawn (not a child process, #1969)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "ConnServer.startNamed" },
                .name = "spawn",
                .count = 1,
                .reason = "test-only server thread uses std.Thread.spawn (not a child process)",
                .remover = "none: test-only helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "main" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns async-signal-safe shutdown watcher thread via std.Thread.spawn (not a child process)",
                .remover = "none: std.Thread.spawn signal watcher",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "runQpkInstallWeight" },
                .name = "argv",
                .count = 1,
                .reason = "passes qpk install --weight <name> [--endpoint <ep>] argv after explicit TTY [y/N] confirmation (#1456)",
                .remover = "none: qsrv delegates weight installs to qpk",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/main.zig", .decl = "readQpkVersion" },
                .name = "argv",
                .count = 1,
                .reason = "reads qpk --version of the qpk that installs a weight pack, and refuses one older than qsrv needs (#2090)",
                .remover = "none: qsrv delegates weight installs to qpk",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/quicktok_tests.zig", .decl = "thinkSubmit" },
                .name = "spawn",
                .count = 1,
                .reason = "test-only engine sends its tokens slowly from a std.Thread (not a child process)",
                .remover = "none: test-only fake engine helper",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/tests.zig", .decl = "fakeOpen" },
                .name = "spawn",
                .count = 1,
                .reason = "test-only fake engine worker thread uses std.Thread.spawn (not a child process)",
                .remover = "none: test-only fake engine helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "hashTreeFdMode" },
                .name = "spawn",
                .count = 1,
                .reason = "spawns per-file SHA-256 worker threads via std.Thread.spawn inside single tree-hash owner (not a child process)",
                .remover = "none: std.Thread.spawn worker thread",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "LoopbackHttp.start" },
                .name = "spawn",
                .count = 1,
                .reason = "test-only loopback HTTP server helper uses std.Thread.spawn",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "buildTestArchive" },
                .name = "spawn",
                .count = 1,
                .reason = "test-only fixture builder spawns tar to construct test archives",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "buildTestArchive" },
                .name = "argv",
                .count = 1,
                .reason = "test-only fixture builder passes tar argv to construct test archives",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/objc_no_env_neg_check.zig", .decl = "runFixture" },
                .name = "argv",
                .count = 7,
                .reason = "negative compile-check tool invokes zig cc on Objective-C fixture",
                .remover = "none: build negative-check tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/cabi_audit_tool.zig", .decl = "main" },
                .name = "argv",
                .count = 1,
                .reason = "C-ABI symbol audit build tool runs nm against libquicksilver",
                .remover = "none: build audit tool outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "fork" },
                .name = "fork",
                .count = 1,
                .reason = "test-only extern fork declaration for post-fork lifecycle safety test",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/registry_lifecycle_tests.zig", .decl = "compileSharedCExtra" },
                .name = "argv",
                .count = 1,
                .reason = "test-only fixture compiler invokes zig cc to build test shared libraries",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "FileLoadPool.ensureStartedLocked" },
                .name = "spawn",
                .count = 1,
                .reason = "std.Thread.spawn for parallel pread file-load worker pool (#1422), not a child process",
                .remover = "none: in-process OS worker threads",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/completer.zig", .decl = "Completer.start" },
                .name = "spawn",
                .count = 1,
                .reason = "std.Thread.spawn for the completion thread of one CUDA or RDNA stream (#309, #2099), not a child process",
                .remover = "none: in-process OS worker thread",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "spawn" },
                    .{ .exact = "Child" },
                    .{ .exact = "argv" },
                    .{ .exact = "RunOptions" },
                    .{ .exact = "SpawnOptions" },
                    .{ .exact = "ReplaceOptions" },
                    .{ .exact = "processSpawn" },
                    .{ .exact = "processReplace" },
                    .{ .exact = "execve" },
                    .{ .exact = "execveZ" },
                    .{ .exact = "execvpeZ" },
                    .{ .exact = "execvpeZ_expandArg0" },
                    .{ .exact = "execv" },
                    .{ .exact = "execvp" },
                    .{ .exact = "execvpe" },
                    .{ .exact = "execl" },
                    .{ .exact = "execlp" },
                    .{ .exact = "execle" },
                    .{ .exact = "fexecve" },
                    .{ .exact = "execveat" },
                    .{ .exact = "fork" },
                    .{ .exact = "vfork" },
                    .{ .exact = "clone3" },
                    .{ .exact = "posix_spawn" },
                    .{ .exact = "posix_spawnp" },
                    .{ .exact = "popen" },
                    .{ .exact = "_popen" },
                },
            },
        },
    },
    .{
        .id = "TL-2",
        .added_by = "#2028",
        .scope = &.{ "packages/quickpack/", "packages/quickserve/" },
        .owners = &.{
            .{ .path = "packages/quickpack/src/program.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "pgid" },
                    .{ .exact = "setpgid" },
                    .{ .exact = "setpgrp" },
                    .{ .exact = "setsid" },
                    .{ .exact = "getpgrp" },
                    .{ .exact = "killpg" },
                    .{ .exact = "tcgetpgrp" },
                    .{ .exact = "tcsetpgrp" },
                },
            },
        },
    },
};

test "live row TL-2: only program.zig sets the process group and the terminal of a program" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const NO_ALLOW = @import("../tests.zig").NO_ALLOW;
    const a = std.testing.allocator;
    const only = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "TL-2")) break [_]zc.Row{row};
    } else return error.MissingTlRow;
    const bad = [_][]const u8{
        "pub fn f(start: anytype) void { start(.{ .pgid = 0 }); }\n",
        "extern \"c\" fn setpgid(p: c_int, g: c_int) c_int;\npub fn f() void { _ = setpgid(0, 0); }\n",
        "extern \"c\" fn tcsetpgrp(fd: c_int, g: c_int) c_int;\npub fn f() void { _ = tcsetpgrp(0, 0); }\n",
    };
    for ([_]struct { []const u8, bool }{
        .{ "packages/quickpack/src/tools.zig", true },
        .{ "packages/quickserve/src/main.zig", true },
        .{ "packages/quickpack/src/program.zig", false },
    }) |case| {
        for (bad) |code| {
            var state = try zc.rules.RunState.init(a, &only, NO_ALLOW);
            defer state.deinit(a);
            var report: zc.Report = .{};
            defer report.deinit(a);
            try zc.rules.checkBytes(a, case[0], code, &only, NO_ALLOW, &state, &report);
            try std.testing.expectEqual(case[1], report.findings.items.len > 0);
        }
    }
}

test "live row TL-1: kill unauthorized process-spawn entry points" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const a = std.testing.allocator;
    // TL-1: every process-spawn entry point (std.process.spawn, std.process.run, std.process.Child /
    // Child.init, std.process.replace, processSpawn, execve, fork, posix_spawn, popen, and @field
    // indirections) is caught outside packages/quickpack/src/tools.zig, in the same package and in the core,
    // while allowed inside the sole owner packages/quickpack/src/tools.zig.
    {
        var tl_row: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "TL-1")) tl_row = row;
        }
        const tl = tl_row orelse return error.MissingTlRow;
        try std.testing.expectEqual(@as(usize, 2), tl.owners.len);
        try std.testing.expectEqualStrings("packages/quickpack/src/tools.zig", tl.owners[0].path);
        try std.testing.expectEqualStrings("packages/quickpack/src/program.zig", tl.owners[1].path);
        for (tl.owners) |owner| try std.testing.expect(owner.decl == null);
        try std.testing.expectEqualDeep(@as([]const []const u8, &.{""}), tl.scope);
        const tl_rows = [_]zc.Row{tl};

        const bad_spawns = [_][]const u8{
            "const std = @import(\"std\");\npub fn f(io: std.Io) !void { _ = try std.process.spawn(io, .{ .argv = &.{\"sh\"} }); }\n",
            "const std = @import(\"std\");\npub fn f(a: std.mem.Allocator, io: std.Io) !void { _ = try std.process.run(a, io, .{ .argv = &.{\"sh\"} }); }\n",
            "const std = @import(\"std\");\npub fn f(a: std.mem.Allocator) void { _ = std.process.Child.init(&.{\"sh\"}, a); }\n",
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = std.process.replace(io, .{ .argv = &.{\"sh\"} }); }\n",
            "pub fn f(opts: anytype) void { _ = opts.processSpawn; }\n",
            "extern \"c\" fn execve(p: [*:0]const u8, a: anytype, e: anytype) c_int;\npub fn f() void { _ = execve; }\n",
            "pub fn f(x: anytype) void { _ = x.execveZ; }\n",
            "pub fn f(x: anytype) void { _ = x.execvpeZ; }\n",
            "pub fn f(x: anytype) void { _ = x.execvpeZ_expandArg0; }\n",
            "extern \"c\" fn fork() c_int;\npub fn f() void { _ = fork(); }\n",
            "extern \"c\" fn clone3() c_long;\npub fn f() void { _ = clone3(); }\n",
            "extern \"c\" fn posix_spawn() c_int;\npub fn f() void { _ = posix_spawn(); }\n",
            "extern \"c\" fn popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;\npub fn f() void { _ = popen; }\n",
            "extern \"c\" fn _popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;\npub fn f() void { _ = _popen; }\n",
            "const std = @import(\"std\");\npub fn f() void { _ = @field(std.process, \"spawn\"); }\n",
            "const std = @import(\"std\");\npub fn f() void { _ = @field(std.process, \"Child\"); }\n",
        };
        const target_paths = [_][]const u8{
            "packages/quickpack/src/rogue_spawn.zig",
            "packages/quicksilver-core/rogue_spawn.zig",
        };
        for (target_paths) |tpath| {
            for (bad_spawns) |src_code| {
                var st = try zc.rules.RunState.init(a, &tl_rows, NO_ALLOW);
                defer st.deinit(a);
                var rep: zc.Report = .{};
                defer rep.deinit(a);
                try zc.rules.checkBytes(a, tpath, src_code, &tl_rows, NO_ALLOW, &st, &rep);
                try std.testing.expect(rep.findings.items.len >= 1);
                for (rep.findings.items) |f| {
                    try std.testing.expectEqualStrings("TL-1", f.row_id);
                }
            }
        }

        // Same spawn forms inside the sole owner packages/quickpack/src/tools.zig produce 0 findings.
        for (bad_spawns) |src_code| {
            var st_ok = try zc.rules.RunState.init(a, &tl_rows, NO_ALLOW);
            defer st_ok.deinit(a);
            var rep_ok: zc.Report = .{};
            defer rep_ok.deinit(a);
            try zc.rules.checkBytes(a, "packages/quickpack/src/tools.zig", src_code, &tl_rows, NO_ALLOW, &st_ok, &rep_ok);
            try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
        }
    }
}
