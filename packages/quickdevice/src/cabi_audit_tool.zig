// SPDX-License-Identifier: Apache-2.0
//! Build-time verifier for the `libquickdevice` C-ABI last-error contract.
//!
//! Runs as part of `zig build quickdevice-test` and standalone `packages/quickdevice` `zig build test`:
//!   1. Audits `c_abi.zig` with `cabi_error.auditExports()` (enforcing `infallible_symbols`,
//!      `exported_symbols`, `forbid_at_export`, and `Err` Slot binding).
//!   2. Audits every other non-test `.zig` file in `packages/quickdevice/src/` with
//!      `cabi_error.auditNonExportModule()` so no sibling module can ship an unaudited `export`.
//!   3. Audits `include/quickdevice.h` with `cabi_error.auditHeaderDeclarations()` so the public
//!      C header matches `c_abi.exported_symbols` 1-to-1.
//!   4. Runs `nm -gP` on the freshly built `libquickdevice.{dylib,so}` binary and audits its
//!      defined global text symbols with `cabi_error.auditNmPortableOutput()` so any exported C
//!      function from any Zig, C, or Objective-C object fails closed immediately.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");
const qd = @import("quickdevice");

fn readFileZ(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![:0]u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(
        io,
        path,
        allocator,
        .limited(4 * 1024 * 1024),
        .of(u8),
        0,
    );
}

fn isAllowedExportOrToolFile(name: []const u8) bool {
    return std.mem.eql(u8, name, "c_abi.zig") or
        std.mem.eql(u8, name, "tests.zig");
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    const args = arg_list.items;
    if (args.len != 5) {
        std.debug.print("usage: cabi-audit-tool <lib_path> <c_abi_zig> <header_h> <src_dir>\n", .{});
        std.process.exit(1);
    }
    const lib_path = args[1];
    const c_abi_path = args[2];
    const header_path = args[3];
    const src_dir = args[4];

    // 1. Audit c_abi.zig exports and infallible allowlist.
    const c_abi_src = try readFileZ(gpa, io, c_abi_path);
    defer gpa.free(c_abi_src);
    const report = cabi_error.auditExports(gpa, c_abi_src, .{
        .slot_ident = "Err",
        .getter_name = "qs_device_last_error",
        .expected_exports = &qd.c_abi.exported_symbols,
        .infallible_exports = &qd.c_abi.infallible_symbols,
        .forbid_at_export = true,
    }) catch |err| {
        std.debug.print("cabi-audit FAIL ({s}): {s}\n", .{ c_abi_path, @errorName(err) });
        std.process.exit(1);
    };
    if (report.export_count != qd.c_abi.exported_symbols.len) {
        std.debug.print("cabi-audit FAIL: export count mismatch ({d} != {d})\n", .{
            report.export_count,
            qd.c_abi.exported_symbols.len,
        });
        std.process.exit(1);
    }

    // 2. Audit every other non-test `.zig` file in `src_dir` for rogue `export` / `@export`.
    var dir = try std.Io.Dir.cwd().openDir(io, src_dir, .{ .iterate = true });
    defer dir.close(io);
    var dir_it = dir.iterate();
    while (try dir_it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;
        if (isAllowedExportOrToolFile(entry.name)) continue;

        const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ src_dir, entry.name });
        defer gpa.free(full_path);
        const mod_src = try readFileZ(gpa, io, full_path);
        defer gpa.free(mod_src);
        cabi_error.auditNonExportModule(mod_src) catch |err| {
            std.debug.print("cabi-audit FAIL ({s}): unaudited export ({s})\n", .{ full_path, @errorName(err) });
            std.process.exit(1);
        };
    }

    // 3. Audit C header prototype parity with `exported_symbols`.
    const header_src = try std.Io.Dir.cwd().readFileAlloc(io, header_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(header_src);
    _ = cabi_error.auditHeaderDeclarations(gpa, header_src, "qs_device_", &qd.c_abi.exported_symbols) catch |err| {
        std.debug.print("cabi-audit FAIL ({s}): header mismatch ({s})\n", .{ header_path, @errorName(err) });
        std.process.exit(1);
    };

    // 4. Audit the built shared library's actual exported symbol table via POSIX `nm`.
    // On Linux ELF, `-D` inspects `.dynsym` (the actual exported shared-library ABI table);
    // on macOS Mach-O, `nm -gP` inspects the global export table directly.
    const nm_argv: []const []const u8 = if (builtin.os.tag == .linux)
        &.{ "nm", "-D", "-gP", lib_path }
    else
        &.{ "nm", "-gP", lib_path };
    const nm_res = std.process.run(gpa, io, .{
        .argv = nm_argv,
        .stdout_limit = .limited(8 * 1024 * 1024),
        .stderr_limit = .limited(1 * 1024 * 1024),
    }) catch |err| {
        std.debug.print("cabi-audit FAIL: unable to run nm on {s}: {s}\n", .{ lib_path, @errorName(err) });
        std.process.exit(1);
    };
    defer gpa.free(nm_res.stdout);
    defer gpa.free(nm_res.stderr);
    switch (nm_res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("cabi-audit FAIL: nm exited {d} on {s}: {s}\n", .{ code, lib_path, nm_res.stderr });
            std.process.exit(1);
        },
        else => {
            std.debug.print("cabi-audit FAIL: nm terminated abnormally on {s}\n", .{lib_path});
            std.process.exit(1);
        },
    }
    var offending: []const u8 = "";
    _ = cabi_error.auditNmPortableOutput(gpa, nm_res.stdout, .{
        .strip_leading_underscore = (builtin.os.tag == .macos),
        .expected_exports = &qd.c_abi.exported_symbols,
        .out_offending_symbol = &offending,
    }) catch |err| {
        std.debug.print("cabi-audit FAIL ({s}): artifact symbol table mismatch ({s}: '{s}')\n", .{
            lib_path,
            @errorName(err),
            offending,
        });
        std.process.exit(1);
    };
}
