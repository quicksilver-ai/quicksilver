// SPDX-License-Identifier: Apache-2.0
//! CLI wrapper over `validators.zig` — build-time lint for AOT metallib artifacts (VL-E1 #249).
//! Resolves Apple's pinned Metal toolchain strictly through `scripts/ci/fetch-pinned.sh --verify metal-toolchain`.
//! Reports concrete parsed facts on stdout. Never prints "OK" or any precision/bit-exact verdict.
//! Usage:
//!   qs-kg-validate metallib <file> <entries_csv>
//!   qs-kg-validate parse-verify   (reads raw 6-field TSV record from stdin, emits named key=value lines)

const std = @import("std");
const metal_verify_record = @import("metal_verify_record");
const validators = @import("validators.zig");

const MAX_VERIFY_STDIN_BYTES: usize = 16 * 1024;

fn usage() noreturn {
    std.debug.print(
        "usage:\n" ++
            "  qs-kg-validate metallib <file> <entries_csv>\n" ++
            "  qs-kg-validate parse-verify\n",
        .{},
    );
    std.process.exit(2);
}

fn readStdinBounded(allocator: std.mem.Allocator, io: std.Io, max_bytes: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const stdin_file = std.Io.File.stdin();
    var chunk: [4096]u8 = undefined;
    while (true) {
        var iov = [_][]u8{&chunk};
        const n = stdin_file.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        if (out.items.len + n > max_bytes) return error.StreamTooLong;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

fn fail(mode: []const u8, err: anyerror) noreturn {
    if (err == validators.ValidationError.ToolMissing) {
        std.debug.print("[qs-kg-validate] status=unverified mode={s} error={s} (Apple Metal toolchain unavailable)\n", .{ mode, @errorName(err) });
        std.process.exit(3);
    }
    std.debug.print("[qs-kg-validate] status=failed mode={s} error={s}\n", .{ mode, @errorName(err) });
    std.process.exit(1);
}

/// Split `entries_csv` on `,`, refusing empty items (`""`, `"a,,b"`, `",a"`, `"a,"`) and counts
/// exceeding `validators.MAX_ENTRIES`.
pub fn parseEntriesCsv(csv: []const u8, buf: *[validators.MAX_ENTRIES][]const u8) validators.ValidationError![]const []const u8 {
    if (csv.len == 0) return validators.ValidationError.MissingEntryPoint;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |e| {
        if (e.len == 0) return validators.ValidationError.MissingEntryPoint;
        if (count == buf.len) return validators.ValidationError.TooManyEntries;
        buf[count] = e;
        count += 1;
    }
    return buf[0..count];
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) usage();
    const mode = args[1];
    if (std.mem.eql(u8, mode, "parse-verify")) {
        if (args.len != 2) usage();
        const raw = readStdinBounded(allocator, init.io, MAX_VERIFY_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(raw);
        const rec = metal_verify_record.parse(raw) catch |err| fail(mode, err);
        const formatted = try metal_verify_record.formatNamedFields(allocator, rec);
        defer allocator.free(formatted);
        try std.Io.File.stdout().writeStreamingAll(init.io, formatted);
        return;
    }
    if (!std.mem.eql(u8, mode, "metallib")) {
        std.debug.print("unknown mode: {s}\n", .{mode});
        std.process.exit(2);
    }
    if (args.len != 4) usage();

    const path = args[2];
    const entry = args[3];

    var entry_buf: [validators.MAX_ENTRIES][]const u8 = undefined;
    const entries = parseEntriesCsv(entry, &entry_buf) catch |err| fail(mode, err);

    var report = validators.validateMetallibFile(allocator, init.io, path, .{
        .entry_names = entries,
    }) catch |err| fail(mode, err);
    defer report.deinit(allocator);

    const hex = std.fmt.bytesToHex(report.sha256, .lower);
    const out_line = try std.fmt.allocPrint(
        allocator,
        "[qs-kg-validate] status=parsed mode=metallib entries={s} symbols={d} metal_version={s} sha256={s}\n",
        .{ entry, report.defined_symbol_count, report.metal_version, hex },
    );
    defer allocator.free(out_line);
    try std.Io.File.stdout().writeStreamingAll(init.io, out_line);
}

test "validate_cli: parseEntriesCsv rejects empty items and overflow" {
    var buf: [validators.MAX_ENTRIES][]const u8 = undefined;
    const ok = try parseEntriesCsv("a,b", &buf);
    try std.testing.expectEqual(@as(usize, 2), ok.len);
    try std.testing.expectEqualStrings("a", ok[0]);
    try std.testing.expectEqualStrings("b", ok[1]);

    try std.testing.expectError(validators.ValidationError.MissingEntryPoint, parseEntriesCsv("", &buf));
    try std.testing.expectError(validators.ValidationError.MissingEntryPoint, parseEntriesCsv(",", &buf));
    try std.testing.expectError(validators.ValidationError.MissingEntryPoint, parseEntriesCsv("a,,b", &buf));
    try std.testing.expectError(validators.ValidationError.MissingEntryPoint, parseEntriesCsv(",a", &buf));
    try std.testing.expectError(validators.ValidationError.MissingEntryPoint, parseEntriesCsv("a,", &buf));

    var many_csv: [validators.MAX_ENTRIES * 2 + 1]u8 = undefined;
    for (0..validators.MAX_ENTRIES + 1) |idx| {
        many_csv[idx * 2] = 'x';
        if (idx < validators.MAX_ENTRIES) many_csv[idx * 2 + 1] = ',';
    }
    try std.testing.expectError(validators.ValidationError.TooManyEntries, parseEntriesCsv(&many_csv, &buf));
}

test "validate_cli: CLI exit codes 0, 1, 2, 3 and stdout/stderr separation" {
    const builtin = @import("builtin");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cli_path = @import("kg_cli_test_opts").validate_cli_path;
    const fetch_pinned_path = @import("kg_val_opts").fetch_pinned_path;

    // Exit 2: unknown mode and wrong argument count (including old 4-arg form).
    {
        const r1 = try std.process.run(allocator, io, .{
            .argv = &.{ cli_path, "ptx", "a", "b" },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r1.stdout);
        defer allocator.free(r1.stderr);
        try std.testing.expect(r1.term == .exited and r1.term.exited == 2);

        const r2 = try std.process.run(allocator, io, .{
            .argv = &.{ cli_path, "metallib", "a", "b", "32023.921" },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r2.stdout);
        defer allocator.free(r2.stderr);
        try std.testing.expect(r2.term == .exited and r2.term.exited == 2);
    }

    // Exit 1: malformed entries CSV (`a,,b`).
    {
        const r_csv = try std.process.run(allocator, io, .{
            .argv = &.{ cli_path, "metallib", "/usr/bin/true", "a,,b" },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r_csv.stdout);
        defer allocator.free(r_csv.stderr);
        try std.testing.expect(r_csv.term == .exited and r_csv.term.exited == 1);
        try std.testing.expect(std.mem.indexOf(u8, r_csv.stderr, "MissingEntryPoint") != null);
    }

    if (fetch_pinned_path.len == 0 or !std.fs.path.isAbsolute(fetch_pinned_path)) {
        const r_unconf = try std.process.run(allocator, io, .{
            .argv = &.{ cli_path, "metallib", "/usr/bin/true", "k" },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r_unconf.stdout);
        defer allocator.free(r_unconf.stderr);
        try std.testing.expect(r_unconf.term == .exited and r_unconf.term.exited == 1);
        try std.testing.expect(std.mem.indexOf(u8, r_unconf.stderr, "MetalToolchainVersionMismatch") != null);
        return;
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "dummy.metallib", .data = "not-a-metallib" });
    const dummy_path = try tmp.dir.realPathFileAlloc(io, "dummy.metallib", allocator);
    defer allocator.free(dummy_path);

    // CWD independence: a planted relative scripts/ci/fetch-pinned.sh in the caller's CWD is never run.
    if (builtin.os.tag == .macos) {
        try tmp.dir.createDirPath(io, "hostile/scripts/ci");
        const hostile_abs = try tmp.dir.realPathFileAlloc(io, "hostile", allocator);
        defer allocator.free(hostile_abs);
        const planted_body = try std.fmt.allocPrint(allocator, "#!/bin/sh\ntouch '{s}/planted_ran'\nprintf '{s}/m\\t{s}/ml\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ hostile_abs, hostile_abs, hostile_abs, hostile_abs });
        defer allocator.free(planted_body);
        try tmp.dir.writeFile(io, .{ .sub_path = "hostile/scripts/ci/fetch-pinned.sh", .data = planted_body, .flags = .{ .permissions = .executable_file } });
        const cli_abs = try std.Io.Dir.cwd().realPathFileAlloc(io, cli_path, allocator);
        defer allocator.free(cli_abs);
        const r_cwd = try std.process.run(allocator, io, .{
            .argv = &.{ "/bin/sh", "-c", "cd \"$1\" && exec \"$2\" metallib \"$3\" k", "--", hostile_abs, cli_abs, dummy_path },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r_cwd.stdout);
        defer allocator.free(r_cwd.stderr);
        try std.testing.expect(r_cwd.term == .exited and r_cwd.term.exited == 1);
        try std.testing.expect(std.mem.indexOf(u8, r_cwd.stderr, "InvalidMetallib") != null);
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "hostile/planted_ran", .{}));
    }

    // Exit 3: absent toolchain (`env -u CI DEVELOPER_DIR=/nonexistent` on macOS, or non-macOS host).
    {
        const r3 = try std.process.run(allocator, io, .{
            .argv = &.{ "/usr/bin/env", "-u", "CI", "DEVELOPER_DIR=/nonexistent", cli_path, "metallib", dummy_path, "k" },
            .stdout_limit = .limited(4096),
            .stderr_limit = .limited(4096),
        });
        defer allocator.free(r3.stdout);
        defer allocator.free(r3.stderr);
        try std.testing.expect(r3.term == .exited and r3.term.exited == 3);
        try std.testing.expectEqual(@as(usize, 0), r3.stdout.len);
        try std.testing.expect(std.mem.indexOf(u8, r3.stderr, "status=unverified") != null);
    }

    if (builtin.os.tag != .macos) return;

    // Exit 1 on non-metallib and Exit 0 with stdout facts on real compiled metallib.
    var tc = try validators.MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);
    const mtlb_path = try validators.compileSmokeMetallibForTest(allocator, io, &tc, &tmp);
    defer allocator.free(mtlb_path);

    const r1 = try std.process.run(allocator, io, .{
        .argv = &.{ cli_path, "metallib", dummy_path, "qs_common_smoke_bf16" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    });
    defer allocator.free(r1.stdout);
    defer allocator.free(r1.stderr);
    try std.testing.expect(r1.term == .exited and r1.term.exited == 1);
    try std.testing.expectEqual(@as(usize, 0), r1.stdout.len);
    try std.testing.expect(std.mem.indexOf(u8, r1.stderr, "InvalidMetallib") != null);

    const r0 = try std.process.run(allocator, io, .{
        .argv = &.{ cli_path, "metallib", mtlb_path, "qs_common_smoke_bf16,qs_common_smoke_identity_bf16" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    });
    defer allocator.free(r0.stdout);
    defer allocator.free(r0.stderr);
    try std.testing.expect(r0.term == .exited and r0.term.exited == 0);
    try std.testing.expect(std.mem.indexOf(u8, r0.stdout, "[qs-kg-validate] status=parsed mode=metallib") != null);
    try std.testing.expect(std.mem.indexOf(u8, r0.stdout, "symbols=3") != null);
}

test "validate_cli: parse-verify conforms to metal_verify_record single-owner rules" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cli_path = @import("kg_cli_test_opts").validate_cli_path;

    for (metal_verify_record.conformance_cases) |tc| {
        var child = try std.process.spawn(io, .{
            .argv = &.{ cli_path, "parse-verify" },
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
        });
        if (tc.input.len > 0) {
            try child.stdin.?.writeStreamingAll(io, tc.input);
        }
        child.stdin.?.close(io);
        child.stdin = null;

        var stdout_buf: std.ArrayList(u8) = .empty;
        defer stdout_buf.deinit(allocator);
        var chunk: [4096]u8 = undefined;
        while (true) {
            var iov = [_][]u8{&chunk};
            const n = child.stdout.?.readStreaming(io, &iov) catch |err| switch (err) {
                error.EndOfStream => break,
                else => return err,
            };
            if (n == 0) break;
            try stdout_buf.appendSlice(allocator, chunk[0..n]);
        }

        var stderr_buf: std.ArrayList(u8) = .empty;
        defer stderr_buf.deinit(allocator);
        while (true) {
            var iov = [_][]u8{&chunk};
            const n = child.stderr.?.readStreaming(io, &iov) catch |err| switch (err) {
                error.EndOfStream => break,
                else => return err,
            };
            if (n == 0) break;
            try stderr_buf.appendSlice(allocator, chunk[0..n]);
        }

        const term = try child.wait(io);
        if (tc.expected_error) |want_err| {
            try std.testing.expect(term == .exited and term.exited == 1);
            try std.testing.expectEqual(@as(usize, 0), stdout_buf.items.len);
            try std.testing.expect(std.mem.indexOf(u8, stderr_buf.items, @errorName(want_err)) != null);
        } else {
            try std.testing.expect(term == .exited and term.exited == 0);
            try std.testing.expectEqual(@as(usize, 0), stderr_buf.items.len);
            try std.testing.expectEqualStrings(
                "metal_bin=/tc/bin/metal\n" ++
                    "metallib_bin=/tc/bin/metallib\n" ++
                    "admitted_ver=32023.922\n" ++
                    "full_ver=32023.922.4\n" ++
                    "installed_dir=/tc/bin\n" ++
                    "developer_dir=/dev/dir\n",
                stdout_buf.items,
            );
        }
    }
}
