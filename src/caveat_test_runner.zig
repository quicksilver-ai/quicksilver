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

/// The device the probes ran on (lead ruling 1797606094328): the GPU's name as Metal reports it,
/// the OS build, and the CPU brand the host reports (a VM's own view when it runs in one). A field
/// that cannot be read is left out; nothing is typed in.
pub const Device = struct {
    name: ?[]const u8 = null,
    os_build: ?[]const u8 = null,
    host_chip: ?[]const u8 = null,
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
pub fn render(gpa: std.mem.Allocator, device: Device, results: []const Result) ![]u8 {
    return std.json.Stringify.valueAlloc(gpa, .{ .schema = "quickproof/caveat-tests/v1", .device = device, .tests = results }, .{
        .whitespace = .indent_2,
        .emit_null_optional_fields = false,
    });
}

/// The run's `same_ci_run` provenance: GITHUB_RUN_ID, GITHUB_SHA and GITHUB_WORKFLOW_REF all set
/// and non-empty, or none of them set (outside CI: no provenance). Anything between stops the run
/// before a test runs, so no file is written.
fn readProvenance(env: std.process.Environ) !?Provenance {
    const run_id = env.getPosix("GITHUB_RUN_ID");
    const sha = env.getPosix("GITHUB_SHA");
    const workflow = env.getPosix("GITHUB_WORKFLOW_REF");
    if (run_id == null and sha == null and workflow == null) return null;
    for ([_]?[:0]const u8{ run_id, sha, workflow }) |v| {
        if (v == null or v.?.len == 0) return error.GithubProvenanceIncomplete;
    }
    return .{ .run_id = run_id.?, .commit_sha = sha.?, .workflow_identity = workflow.? };
}

fn readDevice(gpa: std.mem.Allocator) Device {
    if (builtin.os.tag != .macos) return .{};
    return .{
        .name = metalName(),
        .os_build = sysctlString(gpa, "kern.osversion"),
        .host_chip = sysctlString(gpa, "machdep.cpu.brand_string"),
    };
}

fn sysctlString(gpa: std.mem.Allocator, name: [*:0]const u8) ?[]const u8 {
    var len: usize = 0;
    if (std.c.sysctlbyname(name, null, &len, null, 0) != 0 or len == 0) return null;
    const buf = gpa.alloc(u8, len) catch return null;
    if (std.c.sysctlbyname(name, buf.ptr, &len, null, 0) != 0) return null;
    return std.mem.sliceTo(buf[0..len], 0);
}

/// `MTLCreateSystemDefaultDevice().name`, through the Objective-C runtime, loaded at run time so a
/// runner binary without Metal still links.
fn metalName() ?[]const u8 {
    const metal = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    const create: *const fn () callconv(.c) ?*anyopaque = @ptrCast(@alignCast(std.c.dlsym(metal, "MTLCreateSystemDefaultDevice") orelse return null));
    const sel: *const fn ([*:0]const u8) callconv(.c) ?*anyopaque = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null));
    const send = std.c.dlsym(objc, "objc_msgSend") orelse return null;
    const msg: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque = @ptrCast(@alignCast(send));
    const utf8: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?[*:0]const u8 = @ptrCast(@alignCast(send));
    const ns_name = msg(create() orelse return null, sel("name")) orelse return null;
    return std.mem.span(utf8(ns_name, sel("UTF8String")) orelse return null);
}

pub fn main(init: std.process.Init.Minimal) void {
    run(init) catch |err| std.process.fatal("caveat test runner: {t}", .{err});
}

fn run(init: std.process.Init.Minimal) !void {
    const gpa = std.heap.page_allocator;
    const args = try init.args.toSlice(gpa);
    if (args.len != 2) std.process.fatal("usage: {s} OUT", .{args[0]});
    const provenance = try readProvenance(init.environ);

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
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[1], .data = try render(gpa, readDevice(gpa), results.items) });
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
    const device: Device = .{ .name = "Apple Paravirtual device", .os_build = "26B123", .host_chip = "Apple M5 Max (Virtual)" };
    const got = try render(testing.allocator, device, &results);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(@embedFile("caveat_tests_golden.json"), got);
}

test "render: a failed or skipped probe keeps its reason, and no provenance outside CI" {
    const results = [_]Result{
        .{ .test_id = "caveat:a", .status = "failed", .reason = "TestUnexpectedResult", .provenance = null },
        .{ .test_id = "caveat:b", .status = "unverified", .reason = "skipped", .provenance = null },
    };
    const got = try render(testing.allocator, .{}, &results);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(
        \\{
        \\  "schema": "quickproof/caveat-tests/v1",
        \\  "device": {},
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
