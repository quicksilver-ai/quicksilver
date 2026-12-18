//! Test runner of `quicksilver-caveat-test` (`zig build caveat-tests -- OUT`). It runs the GPU
//! caveat probes the way Zig's default runner does, and writes their results to OUT as
//! `quickproof/caveat-tests/v1`: the file Audit.lean reads as QP_CAVEAT_TESTS, and its only source
//! of caveat test results. A probe's test id is its name between "gpu: " and " —". In a GitHub
//! Actions run each result carries the run's `same_ci_run` provenance; anywhere else it carries
//! none, so the audit counts nothing from it.
const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;

pub const std_options: std.Options = .{ .logFn = log };

var log_err_count: usize = 0;

pub const Provenance = struct {
    kind: []const u8 = "same_ci_run",
    run_id: []const u8,
    commit_sha: []const u8,
    workflow_identity: []const u8,
};

pub const Result = struct {
    test_id: []const u8,
    status: []const u8,
    reason: ?[]const u8 = null,
    provenance: ?Provenance,
};

/// The test id in a test's name: the text between "gpu: " and " —", made of ASCII letters,
/// digits, '_' and ':' only.
pub fn testId(name: []const u8) ?[]const u8 {
    const tag = "test.gpu: ";
    const start = (std.mem.indexOf(u8, name, tag) orelse return null) + tag.len;
    const len = std.mem.indexOf(u8, name[start..], " \u{2014}") orelse return null;
    const id = name[start..][0..len];
    if (id.len == 0) return null;
    for (id) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != ':') return null;
    return id;
}

/// The results file.
pub fn render(gpa: std.mem.Allocator, results: []const Result) ![]u8 {
    return std.json.Stringify.valueAlloc(gpa, .{ .schema = "quickproof/caveat-tests/v1", .tests = results }, .{
        .whitespace = .indent_2,
        .emit_null_optional_fields = false,
    });
}

pub fn main(init: std.process.Init.Minimal) void {
    run(init) catch |err| std.process.fatal("caveat test runner: {t}", .{err});
}

fn run(init: std.process.Init.Minimal) !void {
    const gpa = std.heap.page_allocator;
    const args = try init.args.toSlice(gpa);
    if (args.len != 2) std.process.fatal("usage: {s} OUT", .{args[0]});
    const env = init.environ;
    const provenance: ?Provenance = if (env.getPosix("GITHUB_RUN_ID")) |run_id| .{
        .run_id = run_id,
        .commit_sha = env.getPosix("GITHUB_SHA") orelse return error.GithubShaMissing,
        .workflow_identity = env.getPosix("GITHUB_WORKFLOW_REF") orelse return error.GithubWorkflowRefMissing,
    } else null;

    var results: std.ArrayList(Result) = .empty;
    var failed = false;
    for (builtin.test_functions, 0..) |t, i| {
        const id = testId(t.name) orelse std.process.fatal("test '{s}' has no test id (gpu: <id> \u{2014} ...)", .{t.name});
        testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
        testing.io_instance = .init(testing.allocator, .{ .argv0 = .init(init.args), .environ = init.environ });
        testing.log_level = .warn;
        testing.environ = init.environ;
        log_err_count = 0;
        std.debug.print("{d}/{d} {s}...", .{ i + 1, builtin.test_functions.len, t.name });
        var status: []const u8 = "passed";
        var reason: ?[]const u8 = null;
        if (t.func()) |_| {} else |err| switch (err) {
            error.SkipZigTest => {
                status = "unverified";
                reason = "skipped";
            },
            else => {
                status = "failed";
                reason = @errorName(err);
                if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
            },
        }
        testing.io_instance.deinit();
        const leaked = testing.allocator_instance.deinit() != 0;
        if (std.mem.eql(u8, status, "passed") and leaked) {
            status = "failed";
            reason = "leaked memory";
        } else if (std.mem.eql(u8, status, "passed") and log_err_count != 0) {
            status = "failed";
            reason = "logged errors";
        }
        std.debug.print("{s}\n", .{status});
        failed = failed or std.mem.eql(u8, status, "failed");
        try results.append(gpa, .{ .test_id = id, .status = status, .reason = reason, .provenance = provenance });
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = try render(gpa, results.items) });
    if (failed) std.process.exit(1);
}

fn log(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    if (@backingInt(level) <= @backingInt(std.log.Level.err)) log_err_count +|= 1;
    if (@backingInt(level) <= @backingInt(testing.log_level)) {
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): " ++ format ++ "\n", args);
    }
}

test "testId reads the id between \"gpu: \" and the dash, and nothing else" {
    try testing.expectEqualStrings("caveat:nan_rmsnorm", testId("gpu_tests.test.gpu: caveat:nan_rmsnorm \u{2014} RMSNorm NaN").?);
    try testing.expectEqualStrings("caveat:float_law_l1_mul_one", testId("test.gpu: caveat:float_law_l1_mul_one \u{2014} x").?);
    try testing.expect(testId("gpu_tests.test.gpu: rmsNorm (M=16, H=2048) accuracy") == null);
    try testing.expect(testId("gpu_tests.test.gpu: caveat:nan - ascii dash") == null);
    try testing.expect(testId("gpu_tests.test.gpu:  \u{2014} empty") == null);
    try testing.expect(testId("gpu_tests.test.gpu: caveat:n\u{e9}an \u{2014} non-ASCII") == null);
    try testing.expect(testId("gpu_tests.test.cpu: caveat:x \u{2014} not a GPU test") == null);
}

test "render writes the file Audit.lean reads (the same golden file test_audit_ledger.sh audits)" {
    const prov: Provenance = .{
        .run_id = "run-20261217",
        .commit_sha = "0123456789abcdef0123456789abcdef01234567",
        .workflow_identity = "quicksilver-ai/quicksilver/.github/workflows/verdict.yml@refs/heads/main",
    };
    const results = [_]Result{
        .{ .test_id = "caveat:nan_rmsnorm", .status = "passed", .provenance = prov },
        .{ .test_id = "caveat:precision_rmsnorm_H8192", .status = "passed", .provenance = prov },
        .{ .test_id = "caveat:air_fmuladd_fusion", .status = "passed", .provenance = prov },
        .{ .test_id = "caveat:air_subnormal_flush", .status = "passed", .provenance = prov },
    };
    const got = try render(testing.allocator, &results);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(@embedFile("caveat_tests_golden.json"), got);
}

test "render: a failed or skipped probe keeps its reason, and no provenance outside CI" {
    const results = [_]Result{
        .{ .test_id = "caveat:a", .status = "failed", .reason = "TestUnexpectedResult", .provenance = null },
        .{ .test_id = "caveat:b", .status = "unverified", .reason = "skipped", .provenance = null },
    };
    const got = try render(testing.allocator, &results);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(
        \\{
        \\  "schema": "quickproof/caveat-tests/v1",
        \\  "tests": [
        \\    {
        \\      "test_id": "caveat:a",
        \\      "status": "failed",
        \\      "reason": "TestUnexpectedResult"
        \\    },
        \\    {
        \\      "test_id": "caveat:b",
        \\      "status": "unverified",
        \\      "reason": "skipped"
        \\    }
        \\  ]
        \\}
    , got);
}
