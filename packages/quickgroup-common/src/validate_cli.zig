// SPDX-License-Identifier: Apache-2.0
//! CLI wrapper over `validators.zig` — build-time lint for AOT metallib artifacts (VL-E1 #249).
//! Resolves Apple's pinned Metal toolchain strictly through `scripts/ci/fetch-pinned.sh --verify metal-toolchain`.
//! Reports concrete parsed facts on stdout. Never prints "OK" or any precision/bit-exact verdict.
//! Usage:
//!   qs-kg-validate metallib <file> <entries_csv>
//!   qs-kg-validate embedded-metallibs <macos_version> (reads a built library from stdin, checks every metallib in it, prints how many)
//!   qs-kg-validate parse-verify   (reads raw 6-field TSV record from stdin, emits named key=value lines)
//!   qs-kg-validate metal-sdk <developer_dir> (resolves absolute macOS SDK path via single-owner metal_cli)
//!   qs-kg-validate metal-compile <metal_bin> <sdk_path> <std_flag> <air|ll> <src> <out> [-- <extra_flags...>]
//!   qs-kg-validate readobj-flags  (prints the single-owner pinned `llvm-readobj` flag list, one per line)
//!   qs-kg-validate list-contracts (reads asm_contracts.tsv from stdin, validates all rows, prints rel_paths)
//!   qs-kg-validate parse-contract <rel_path> (reads asm_contracts.tsv from stdin, emits named key=value lines)
//!   qs-kg-validate relobj <chip>  (reads `llvm-readobj $(qs-kg-validate readobj-flags) -` from stdin)
//!   qs-kg-validate cpp-relobj <chip> <entries_csv> (validates standalone C++ ET_REL object from stdin)
//!   qs-kg-validate hsaco <entry> <chip> <lds_bytes> <kernarg_bytes> <vgpr_count> <wave_size> <math_mode> <fp_spec> <sgpr_inputs> <vgpr_inputs> [--sgpr-count <n>] [--cpp-ref-stdin <extra_entries_csv>]
//!                  (reads `llvm-readobj $(qs-kg-validate readobj-flags) -` from stdin; with `--cpp-ref-stdin`, stdin is `<hsaco_json>\0<cpp_relobj_json>`)

const std = @import("std");
const metal_verify_record = @import("metal_verify_record");
const validators = @import("validators.zig");
const hsaco = @import("hsaco_validator.zig");

const MAX_VERIFY_STDIN_BYTES: usize = 16 * 1024;
const MAX_CONTRACTS_STDIN_BYTES: usize = 1024 * 1024;
const MAX_READOBJ_STDIN_BYTES: usize = 32 * 1024 * 1024;
const MAX_LIBRARY_STDIN_BYTES: usize = 1024 * 1024 * 1024;

fn usage() noreturn {
    std.debug.print(
        "usage:\n" ++
            "  qs-kg-validate metallib <file> <entries_csv>\n" ++
            "  qs-kg-validate embedded-metallibs <macos_version>\n" ++
            "  qs-kg-validate parse-verify\n" ++
            "  qs-kg-validate metal-sdk <developer_dir>\n" ++
            "  qs-kg-validate metal-compile <metal_bin> <sdk_path> <std_flag> <air|ll> <src> <out> [-- <extra_flags...>]\n" ++
            "  qs-kg-validate readobj-flags\n" ++
            "  qs-kg-validate list-contracts\n" ++
            "  qs-kg-validate parse-contract <rel_path>\n" ++
            "  qs-kg-validate relobj <chip>\n" ++
            "  qs-kg-validate cpp-relobj <chip> <entries_csv>\n" ++
            "  qs-kg-validate hsaco <entry> <chip> <lds_bytes> <kernarg_bytes> <vgpr_count> <wave_size> <math_mode> <fp_spec> <sgpr_inputs> <vgpr_inputs> [--sgpr-count <n>] [--cpp-ref-stdin <extra_entries_csv>]\n",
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
    if (std.mem.eql(u8, mode, "metal-sdk")) {
        if (args.len != 3) usage();
        const sdk_path = metal_verify_record.cli.resolveSdkPath(allocator, init.io, args[2]) catch |err| fail(mode, err);
        defer allocator.free(sdk_path);
        const line = try std.fmt.allocPrint(allocator, "{s}\n", .{sdk_path});
        defer allocator.free(line);
        try std.Io.File.stdout().writeStreamingAll(init.io, line);
        return;
    }
    if (std.mem.eql(u8, mode, "metal-compile")) {
        if (args.len < 8) usage();
        const metal_bin = args[2];
        const sdk_path = args[3];
        const std_flag = args[4];
        const kind_str = args[5];
        const src_path = args[6];
        const out_path = args[7];
        const output_kind: metal_verify_record.cli.MetalCompileOutput = if (std.mem.eql(u8, kind_str, "air"))
            .air_object
        else if (std.mem.eql(u8, kind_str, "ll"))
            .llvm_ir
        else
            usage();
        var extra_flags: []const []const u8 = &.{};
        if (args.len > 8) {
            if (!std.mem.eql(u8, args[8], "--")) usage();
            extra_flags = args[9..];
        }
        const res = metal_verify_record.cli.runMetalCompile(allocator, init.io, .{
            .metal_bin = metal_bin,
            .flags = .{
                .sdk_path = sdk_path,
                .std_flag = std_flag,
                .opt_flag = "-O2",
                .extra_flags = extra_flags,
            },
            .output_kind = output_kind,
            .src_path = src_path,
            .out_path = out_path,
        }, null) catch |err| fail(mode, err);
        defer res.deinit(allocator);
        if (res.stdout.len > 0) {
            try std.Io.File.stdout().writeStreamingAll(init.io, res.stdout);
        }
        if (res.stderr.len > 0) {
            try std.Io.File.stderr().writeStreamingAll(init.io, res.stderr);
        }
        if (res.exit_code) |code| {
            if (code != 0) std.process.exit(code);
            return;
        }
        std.process.exit(1);
    }
    if (std.mem.eql(u8, mode, "readobj-flags")) {
        if (args.len != 2) usage();
        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(allocator);
        for (hsaco.READOBJ_FLAGS) |fl| {
            try out_buf.appendSlice(allocator, fl);
            try out_buf.append(allocator, '\n');
        }
        try std.Io.File.stdout().writeStreamingAll(init.io, out_buf.items);
        return;
    }
    if (std.mem.eql(u8, mode, "list-contracts")) {
        if (args.len != 2) usage();
        const raw = readStdinBounded(allocator, init.io, MAX_CONTRACTS_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(raw);
        const rows = hsaco.parseAsmContractsAlloc(allocator, raw) catch |err| fail(mode, err);
        defer allocator.free(rows);
        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(allocator);
        for (rows) |r| {
            try out_buf.appendSlice(allocator, r.rel_path);
            try out_buf.append(allocator, '\n');
        }
        try std.Io.File.stdout().writeStreamingAll(init.io, out_buf.items);
        return;
    }
    if (std.mem.eql(u8, mode, "parse-contract")) {
        if (args.len != 3) usage();
        const target_rel = args[2];
        const raw = readStdinBounded(allocator, init.io, MAX_CONTRACTS_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(raw);
        const c = hsaco.lookupAsmContract(allocator, raw, target_rel) catch |err| fail(mode, err);
        var fp_buf: [64]u8 = undefined;
        var sgpr_buf: [128]u8 = undefined;
        var sgpr_count_buf: [16]u8 = undefined;
        const sgpr_count_str: []const u8 = if (c.sgpr_count) |sc|
            std.fmt.bufPrint(&sgpr_count_buf, "{d}", .{sc}) catch unreachable
        else
            "-";
        const formatted = try std.fmt.allocPrint(
            allocator,
            "chip={s}\nentry={s}\nlds_bytes={d}\nkernarg_bytes={d}\nvgpr_count={d}\nsgpr_count={s}\nwave_size={d}\nfp_mode={s}\nsgpr_inputs={s}\nvgpr_inputs={s}\n",
            .{
                c.chip,
                c.entry,
                c.lds_bytes,
                c.kernarg_bytes,
                c.vgpr_count,
                sgpr_count_str,
                c.wave_size,
                c.fp_mode.formatSpec(&fp_buf),
                c.sgpr_inputs.formatSpec(&sgpr_buf),
                c.vgpr_inputs.name(),
            },
        );
        defer allocator.free(formatted);
        try std.Io.File.stdout().writeStreamingAll(init.io, formatted);
        return;
    }
    if (std.mem.eql(u8, mode, "relobj")) {
        if (args.len != 3) usage();
        const chip = args[2];
        const raw = readStdinBounded(allocator, init.io, MAX_READOBJ_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(raw);
        const report = hsaco.validateRelocatableObjectJson(allocator, raw, chip) catch |err| fail(mode, err);
        const out_line = try std.fmt.allocPrint(
            allocator,
            "[qs-kg-validate] status=parsed mode=relobj chip={s} flag={s} abi_version={d}\n",
            .{ chip, report.chip_flag, report.abi_version },
        );
        defer allocator.free(out_line);
        try std.Io.File.stdout().writeStreamingAll(init.io, out_line);
        return;
    }
    if (std.mem.eql(u8, mode, "cpp-relobj")) {
        if (args.len != 4) usage();
        const chip = args[2];
        var entry_buf: [hsaco.MAX_EXTRA_ENTRIES][]const u8 = undefined;
        const entries = parseEntriesCsv(args[3], &entry_buf) catch |err| fail(mode, err);
        const raw = readStdinBounded(allocator, init.io, MAX_READOBJ_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(raw);
        var report = hsaco.validateCppRelocatableObjectJson(allocator, raw, chip, entries) catch |err| fail(mode, err);
        defer report.deinit(allocator);
        const out_line = try std.fmt.allocPrint(
            allocator,
            "[qs-kg-validate] status=parsed mode=cpp-relobj chip={s} flag={s} abi_version={d} kernels={d}\n",
            .{ chip, report.chip_flag, report.abi_version, report.kernels.len },
        );
        defer allocator.free(out_line);
        try std.Io.File.stdout().writeStreamingAll(init.io, out_line);
        return;
    }
    if (std.mem.eql(u8, mode, "hsaco")) {
        if (args.len < 12 or args.len > 16 or (args.len % 2) != 0) usage();
        const entry = args[2];
        const chip = args[3];
        const lds_bytes = std.fmt.parseInt(u32, args[4], 10) catch fail(mode, hsaco.HsacoError.MalformedContract);
        const kernarg_bytes = std.fmt.parseInt(u32, args[5], 10) catch fail(mode, hsaco.HsacoError.MalformedContract);
        const vgpr_count = std.fmt.parseInt(u32, args[6], 10) catch fail(mode, hsaco.HsacoError.MalformedContract);
        const wave_size = std.fmt.parseInt(u32, args[7], 10) catch fail(mode, hsaco.HsacoError.MalformedContract);
        const math_mode_str = args[8];
        if (!std.mem.eql(u8, math_mode_str, "precise")) {
            fail(mode, hsaco.HsacoError.MalformedContract);
        }
        const require_precise = true;
        const fp_mode = hsaco.parseFpModeSpec(args[9]) catch |err| fail(mode, err);
        const sgpr_inputs = hsaco.SgprInputs.parse(args[10]) catch |err| fail(mode, err);
        const vgpr_inputs = hsaco.VgprWorkitemDims.parse(args[11]) catch |err| fail(mode, err);

        var extra_buf: [hsaco.MAX_EXTRA_ENTRIES][]const u8 = undefined;
        var extras: []const []const u8 = &.{};
        var with_cpp_ref = false;
        var sgpr_count: ?u32 = null;
        var ai: usize = 12;
        while (ai < args.len) : (ai += 2) {
            if (std.mem.eql(u8, args[ai], "--cpp-ref-stdin")) {
                if (with_cpp_ref) usage();
                extras = parseEntriesCsv(args[ai + 1], &extra_buf) catch |err| fail(mode, err);
                with_cpp_ref = true;
            } else if (std.mem.eql(u8, args[ai], "--sgpr-count")) {
                if (sgpr_count != null) usage();
                sgpr_count = std.fmt.parseInt(u32, args[ai + 1], 10) catch fail(mode, hsaco.HsacoError.MalformedContract);
            } else {
                usage();
            }
        }

        const raw_all = readStdinBounded(allocator, init.io, MAX_READOBJ_STDIN_BYTES * 2) catch |err| fail(mode, err);
        defer allocator.free(raw_all);

        var raw_hsaco: []const u8 = raw_all;
        var cpp_ref_slice: ?[]const u8 = null;
        if (with_cpp_ref) {
            const sep = std.mem.indexOfScalar(u8, raw_all, 0) orelse fail(mode, hsaco.HsacoError.MissingCppReference);
            if (std.mem.indexOfScalarPos(u8, raw_all, sep + 1, 0) != null) fail(mode, hsaco.HsacoError.MalformedJson);
            raw_hsaco = raw_all[0..sep];
            cpp_ref_slice = raw_all[sep + 1 ..];
        } else {
            if (std.mem.indexOfScalar(u8, raw_all, 0) != null) fail(mode, hsaco.HsacoError.MalformedJson);
        }

        const contract: hsaco.AsmKernelContract = .{
            .rel_path = "<stdin>",
            .chip = chip,
            .entry = entry,
            .lds_bytes = lds_bytes,
            .kernarg_bytes = kernarg_bytes,
            .vgpr_count = vgpr_count,
            .sgpr_count = sgpr_count,
            .wave_size = wave_size,
            .fp_mode = fp_mode,
            .sgpr_inputs = sgpr_inputs,
            .vgpr_inputs = vgpr_inputs,
        };
        const report = hsaco.validateHsacoJson(allocator, raw_hsaco, contract, require_precise, cpp_ref_slice, extras) catch |err| fail(mode, err);
        const out_line = try std.fmt.allocPrint(
            allocator,
            "[qs-kg-validate] status=parsed mode=hsaco entry={s} chip={s} flag={s} abi_version={d} fn_bytes={d} lds={d} kernarg={d} vgprs={d} wave={d} math_mode={s} extras={d} notes={d}\n",
            .{
                report.entry,
                chip,
                report.chip_flag,
                report.abi_version,
                report.fn_size_bytes,
                report.kd.group_segment_fixed_size,
                report.kd.kernarg_size,
                report.kd.vgpr_count_hw,
                if (report.kd.enable_wavefront_size32) @as(u32, 32) else @as(u32, 64),
                math_mode_str,
                report.extra_entries_verified,
                report.metadata_note_count,
            },
        );
        defer allocator.free(out_line);
        try std.Io.File.stdout().writeStreamingAll(init.io, out_line);
        return;
    }
    if (std.mem.eql(u8, mode, "embedded-metallibs")) {
        if (args.len != 3) usage();
        const cli = metal_verify_record.cli;
        const bytes = readStdinBounded(allocator, init.io, MAX_LIBRARY_STDIN_BYTES) catch |err| fail(mode, err);
        defer allocator.free(bytes);
        var failure: cli.EmbeddedMetallibFailure = .{};
        const found = cli.verifyEmbeddedMetallibs(bytes, args[2], &failure) catch |err| {
            var ver_buf: [16]u8 = undefined;
            std.debug.print("[qs-kg-validate] metallib at offset {d}: macOS version {s}, expected {s}\n", .{
                failure.offset,
                if (failure.platform_version) |v| v.formatBuf(&ver_buf) else "unreadable",
                args[2],
            });
            fail(mode, err);
        };
        if (found == 0) fail(mode, error.NoEmbeddedMetallib);
        const line = try std.fmt.allocPrint(allocator, "{d}\n", .{found});
        defer allocator.free(line);
        try std.Io.File.stdout().writeStreamingAll(init.io, line);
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

test "validate_cli: relobj and hsaco stdin modes accept recorded 19.1.1 fixtures and fail closed on ET_DYN / mutants" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cli_path = @import("kg_cli_test_opts").validate_cli_path;

    const runWithStdin = struct {
        fn call(
            alloc: std.mem.Allocator,
            io_ctx: std.Io,
            argv: []const []const u8,
            stdin_bytes: []const u8,
        ) !struct { code: u8, stdout: []u8, stderr: []u8 } {
            var child = try std.process.spawn(io_ctx, .{
                .argv = argv,
                .stdin = .pipe,
                .stdout = .pipe,
                .stderr = .pipe,
            });
            if (stdin_bytes.len > 0) {
                try child.stdin.?.writeStreamingAll(io_ctx, stdin_bytes);
            }
            child.stdin.?.close(io_ctx);
            child.stdin = null;

            var out_buf: std.ArrayList(u8) = .empty;
            errdefer out_buf.deinit(alloc);
            var err_buf: std.ArrayList(u8) = .empty;
            errdefer err_buf.deinit(alloc);
            var chunk: [4096]u8 = undefined;
            while (true) {
                var iov = [_][]u8{&chunk};
                const n = child.stdout.?.readStreaming(io_ctx, &iov) catch |err| switch (err) {
                    error.EndOfStream => break,
                    else => return err,
                };
                if (n == 0) break;
                try out_buf.appendSlice(alloc, chunk[0..n]);
            }
            while (true) {
                var iov = [_][]u8{&chunk};
                const n = child.stderr.?.readStreaming(io_ctx, &iov) catch |err| switch (err) {
                    error.EndOfStream => break,
                    else => return err,
                };
                if (n == 0) break;
                try err_buf.appendSlice(alloc, chunk[0..n]);
            }
            const term = try child.wait(io_ctx);
            const code: u8 = switch (term) {
                .exited => |c| c,
                else => 255,
            };
            return .{
                .code = code,
                .stdout = try out_buf.toOwnedSlice(alloc),
                .stderr = try err_buf.toOwnedSlice(alloc),
            };
        }
    }.call;

    const rel_json = @embedFile("fixtures/smoke_et_rel_gfx1151.readobj.json");
    const dyn_json = @embedFile("fixtures/smoke_et_dyn_gfx1151.readobj.json");
    const asm_json = @embedFile("fixtures/asm_fixture_gfx1151.readobj.json");
    const comb_json = @embedFile("fixtures/combined_fixture_smoke_gfx1151.readobj.json");

    // 0. readobj-flags prints the exact validator-owned 12-flag list.
    {
        const r_fl = try runWithStdin(allocator, io, &.{ cli_path, "readobj-flags" }, "");
        defer allocator.free(r_fl.stdout);
        defer allocator.free(r_fl.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_fl.code);
        try std.testing.expect(std.mem.indexOf(u8, r_fl.stdout, "--program-headers\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_fl.stdout, "--dynamic-table\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_fl.stdout, "--gnu-hash-table\n") != null);
    }

    // 1. relobj and cpp-relobj accept ET_REL and refuse ET_DYN.
    {
        const r_ok = try runWithStdin(allocator, io, &.{ cli_path, "relobj", "gfx1151" }, rel_json);
        defer allocator.free(r_ok.stdout);
        defer allocator.free(r_ok.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_ok.code);
        try std.testing.expect(std.mem.indexOf(u8, r_ok.stdout, "mode=relobj chip=gfx1151") != null);

        const r_cpp = try runWithStdin(allocator, io, &.{
            cli_path,
            "cpp-relobj",
            "gfx1151",
            "qs_common_smoke_bf16,qs_common_smoke_identity_bf16,qs_common_smoke_sync_u32",
        }, rel_json);
        defer allocator.free(r_cpp.stdout);
        defer allocator.free(r_cpp.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_cpp.code);
        try std.testing.expect(std.mem.indexOf(u8, r_cpp.stdout, "mode=cpp-relobj chip=gfx1151") != null);

        const r_dyn = try runWithStdin(allocator, io, &.{ cli_path, "relobj", "gfx1151" }, dyn_json);
        defer allocator.free(r_dyn.stdout);
        defer allocator.free(r_dyn.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_dyn.code);
        try std.testing.expect(std.mem.indexOf(u8, r_dyn.stderr, "NotRelocatableObject") != null);
    }

    // 2. hsaco accepts standalone asm and combined asm+C++ (with --cpp-ref-stdin), and rejects mutants.
    const comb_with_ref = comb_json ++ "\x00" ++ rel_json;
    {
        const r_st = try runWithStdin(allocator, io, &.{
            cli_path,
            "hsaco",
            "qs_asm_fixture_noop",
            "gfx1151",
            "4096",
            "32",
            "16",
            "32",
            "precise",
            "r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0",
            "kernarg_ptr,wg_id_x",
            "x",
        }, asm_json);
        defer allocator.free(r_st.stdout);
        defer allocator.free(r_st.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_st.code);
        try std.testing.expect(std.mem.indexOf(u8, r_st.stdout, "entry=qs_asm_fixture_noop") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_st.stdout, "math_mode=precise extras=0 notes=0") != null);

        const r_ok = try runWithStdin(allocator, io, &.{
            cli_path,
            "hsaco",
            "qs_asm_fixture_noop",
            "gfx1151",
            "4096",
            "32",
            "16",
            "32",
            "precise",
            "r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0",
            "kernarg_ptr,wg_id_x",
            "x",
            "--cpp-ref-stdin",
            "qs_common_smoke_bf16,qs_common_smoke_identity_bf16,qs_common_smoke_sync_u32",
        }, comb_with_ref);
        defer allocator.free(r_ok.stdout);
        defer allocator.free(r_ok.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_ok.code);
        try std.testing.expect(std.mem.indexOf(u8, r_ok.stdout, "entry=qs_asm_fixture_noop") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_ok.stdout, "math_mode=precise extras=3 notes=1") != null);

        const r_bad_fp = try runWithStdin(allocator, io, &.{
            cli_path,
            "hsaco",
            "qs_asm_fixture_noop",
            "gfx1151",
            "4096",
            "32",
            "16",
            "32",
            "precise",
            "r32=0,r16=0,d32=3,d16=3,ieee=1,dx10=0",
            "kernarg_ptr,wg_id_x",
            "x",
        }, asm_json);
        defer allocator.free(r_bad_fp.stdout);
        defer allocator.free(r_bad_fp.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_bad_fp.code);
        try std.testing.expect(std.mem.indexOf(u8, r_bad_fp.stderr, "FpModeMismatch") != null);

        const r_non_prec = try runWithStdin(allocator, io, &.{
            cli_path,
            "hsaco",
            "qs_asm_fixture_noop",
            "gfx1151",
            "4096",
            "32",
            "16",
            "32",
            "precise",
            "r32=0,r16=0,d32=0,d16=3,ieee=0,dx10=0",
            "kernarg_ptr,wg_id_x",
            "x",
        }, asm_json);
        defer allocator.free(r_non_prec.stdout);
        defer allocator.free(r_non_prec.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_non_prec.code);
        try std.testing.expect(std.mem.indexOf(u8, r_non_prec.stderr, "NonPreciseFpMode") != null);

        const r_fast = try runWithStdin(allocator, io, &.{
            cli_path,
            "hsaco",
            "qs_asm_fixture_noop",
            "gfx1151",
            "4096",
            "32",
            "16",
            "32",
            "fast",
            "r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0",
            "kernarg_ptr,wg_id_x",
            "x",
        }, asm_json);
        defer allocator.free(r_fast.stdout);
        defer allocator.free(r_fast.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_fast.code);
        try std.testing.expect(std.mem.indexOf(u8, r_fast.stderr, "MalformedContract") != null);

        for ([_][]const u8{ "4294967289", "4294967292", "4294967295" }) |huge_vgpr| {
            const r_vgpr = try runWithStdin(allocator, io, &.{
                cli_path,
                "hsaco",
                "qs_asm_fixture_noop",
                "gfx1151",
                "4096",
                "32",
                huge_vgpr,
                "32",
                "precise",
                "r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0",
                "kernarg_ptr,wg_id_x",
                "x",
            }, asm_json);
            defer allocator.free(r_vgpr.stdout);
            defer allocator.free(r_vgpr.stderr);
            try std.testing.expectEqual(@as(u8, 1), r_vgpr.code);
            try std.testing.expect(std.mem.indexOf(u8, r_vgpr.stderr, "VgprCountMismatch") != null);
        }
    }

    // 3. Single-owner contract parser CLI (`list-contracts`, `parse-contract`).
    {
        const tsv = hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
            "kernels/gfx1151/qs_asm_fixture.s\tgfx1151\tqs_asm_fixture_noop\t4096\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n" ++
            "kernels/gfx942/qs_asm_fixture.s\tgfx942\tqs_asm_fixture_noop\t4096\t32\t16\t24\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
        const r_list = try runWithStdin(allocator, io, &.{ cli_path, "list-contracts" }, tsv);
        defer allocator.free(r_list.stdout);
        defer allocator.free(r_list.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_list.code);
        try std.testing.expectEqualStrings("kernels/gfx1151/qs_asm_fixture.s\nkernels/gfx942/qs_asm_fixture.s\n", r_list.stdout);

        const trav_tsv = hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
            "../../etc/x.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
        const r_trav = try runWithStdin(allocator, io, &.{ cli_path, "list-contracts" }, trav_tsv);
        defer allocator.free(r_trav.stdout);
        defer allocator.free(r_trav.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_trav.code);
        try std.testing.expect(std.mem.indexOf(u8, r_trav.stderr, "MalformedContract") != null);

        const huge_tsv = hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
            "kernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t4294967295\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
        const r_huge_list = try runWithStdin(allocator, io, &.{ cli_path, "list-contracts" }, huge_tsv);
        defer allocator.free(r_huge_list.stdout);
        defer allocator.free(r_huge_list.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_huge_list.code);
        try std.testing.expect(std.mem.indexOf(u8, r_huge_list.stderr, "MalformedContract") != null);

        const r_huge_parse = try runWithStdin(allocator, io, &.{ cli_path, "parse-contract", "kernels/gfx1151/a.s" }, huge_tsv);
        defer allocator.free(r_huge_parse.stdout);
        defer allocator.free(r_huge_parse.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_huge_parse.code);
        try std.testing.expect(std.mem.indexOf(u8, r_huge_parse.stderr, "MalformedContract") != null);

        const space_tsv = hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
            "kernels/gfx1151/a.s\tgfx1151\ta b\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
        const r_space = try runWithStdin(allocator, io, &.{ cli_path, "parse-contract", "kernels/gfx1151/a.s" }, space_tsv);
        defer allocator.free(r_space.stdout);
        defer allocator.free(r_space.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_space.code);
        try std.testing.expect(std.mem.indexOf(u8, r_space.stderr, "MalformedContract") != null);

        const r_parse = try runWithStdin(allocator, io, &.{ cli_path, "parse-contract", "kernels/gfx1151/qs_asm_fixture.s" }, tsv);
        defer allocator.free(r_parse.stdout);
        defer allocator.free(r_parse.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_parse.code);
        try std.testing.expectEqualStrings(
            "chip=gfx1151\nentry=qs_asm_fixture_noop\nlds_bytes=4096\nkernarg_bytes=32\nvgpr_count=16\nsgpr_count=-\nwave_size=32\nfp_mode=r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\nsgpr_inputs=kernarg_ptr,wg_id_x\nvgpr_inputs=x\n",
            r_parse.stdout,
        );

        const r_parse_942 = try runWithStdin(allocator, io, &.{ cli_path, "parse-contract", "kernels/gfx942/qs_asm_fixture.s" }, tsv);
        defer allocator.free(r_parse_942.stdout);
        defer allocator.free(r_parse_942.stderr);
        try std.testing.expectEqual(@as(u8, 0), r_parse_942.code);
        try std.testing.expectEqualStrings(
            "chip=gfx942\nentry=qs_asm_fixture_noop\nlds_bytes=4096\nkernarg_bytes=32\nvgpr_count=16\nsgpr_count=24\nwave_size=64\nfp_mode=r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\nsgpr_inputs=kernarg_ptr,wg_id_x\nvgpr_inputs=x\n",
            r_parse_942.stdout,
        );

        const r_miss = try runWithStdin(allocator, io, &.{ cli_path, "parse-contract", "kernels/gfx1151/missing.s" }, tsv);
        defer allocator.free(r_miss.stdout);
        defer allocator.free(r_miss.stderr);
        try std.testing.expectEqual(@as(u8, 1), r_miss.code);
        try std.testing.expect(std.mem.indexOf(u8, r_miss.stderr, "ContractNotFound") != null);
    }
}

test "validate_cli: metal-sdk and metal-compile enforce -isysroot via single-owner metal_cli" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cli_path = @import("kg_cli_test_opts").validate_cli_path;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    try tmp.dir.createDirPath(io, "mock_dev/usr/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "mock_dev/usr/bin/xcrun",
        .data = "#!/bin/sh\nif [ \"$1\" = \"-sdk\" ] && [ \"$2\" = \"macosx\" ] && [ \"$3\" = \"--show-sdk-path\" ]; then\n  printf '/mock/MacOSX.sdk\\n'\n  exit 0\nfi\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "mock_metal",
        .data = "#!/bin/sh\nprintf '%s\\n' \"$@\"\n",
        .flags = .{ .permissions = .executable_file },
    });

    const dev_dir = try std.fs.path.join(allocator, &.{ tmp_abs, "mock_dev" });
    defer allocator.free(dev_dir);
    const mock_metal = try std.fs.path.join(allocator, &.{ tmp_abs, "mock_metal" });
    defer allocator.free(mock_metal);

    // 1. metal-sdk resolves absolute SDK path and rejects relative developer_dir.
    const r_sdk = try std.process.run(allocator, io, .{
        .argv = &.{ cli_path, "metal-sdk", dev_dir },
    });
    defer allocator.free(r_sdk.stdout);
    defer allocator.free(r_sdk.stderr);
    try std.testing.expect(r_sdk.term == .exited and r_sdk.term.exited == 0);
    try std.testing.expectEqualStrings("/mock/MacOSX.sdk\n", r_sdk.stdout);

    const r_bad_dev = try std.process.run(allocator, io, .{
        .argv = &.{ cli_path, "metal-sdk", "rel/dev" },
    });
    defer allocator.free(r_bad_dev.stdout);
    defer allocator.free(r_bad_dev.stderr);
    try std.testing.expect(r_bad_dev.term == .exited and r_bad_dev.term.exited == 1);
    try std.testing.expect(std.mem.indexOf(u8, r_bad_dev.stderr, "InvalidDeveloperDir") != null);

    // 2. metal-compile passes -isysroot <sdk> and refuses relative sdk_path.
    const r_comp = try std.process.run(allocator, io, .{
        .argv = &.{
            cli_path,
            "metal-compile",
            mock_metal,
            "/mock/MacOSX.sdk",
            "-std=metal4.0",
            "ll",
            "in.metal",
            "out.ll",
            "--",
            "-I/inc",
        },
    });
    defer allocator.free(r_comp.stdout);
    defer allocator.free(r_comp.stderr);
    try std.testing.expect(r_comp.term == .exited and r_comp.term.exited == 0);
    try std.testing.expect(std.mem.indexOf(u8, r_comp.stdout, "-isysroot\n/mock/MacOSX.sdk\n-std=metal4.0\n-O2\n-I/inc\n-S\n-emit-llvm\nin.metal\n-o\nout.ll\n") != null);

    const r_bad_sdk = try std.process.run(allocator, io, .{
        .argv = &.{
            cli_path,
            "metal-compile",
            mock_metal,
            "rel/sdk",
            "-std=metal3.2",
            "air",
            "in.metal",
            "out.air",
        },
    });
    defer allocator.free(r_bad_sdk.stdout);
    defer allocator.free(r_bad_sdk.stderr);
    try std.testing.expect(r_bad_sdk.term == .exited and r_bad_sdk.term.exited == 1);
    try std.testing.expect(std.mem.indexOf(u8, r_bad_sdk.stderr, "InvalidSdkPath") != null);
}
