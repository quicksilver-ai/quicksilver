// SPDX-License-Identifier: Apache-2.0
//! Build-time verifier for the `libquicksilver` (`qs_*` / `qs_backend_*` / `qs_ext_*`) C-ABI
//! last-error contract.
//!
//! Runs as part of `zig build test`:
//!   1. Audits `src/mlx_compat/c_abi.zig` with `cabi_error.auditExports()` (enforcing
//!      `exported_symbols`, `infallible_symbols`, `Err` Slot binding, and zero local `threadlocal`).
//!   2. Audits every `.zig` file in `src/ext/` with `cabi_error.auditNonExportModule()` so no
//!      module under `src/ext/` can ship an unaudited `export` or `@export`.
//!   3. Audits `include/quicksilver_ext.h` (all `qs_*` prototypes, covering `qs_ext_*`, `qs_mlx_*`,
//!      and any future `qs_*` family, plus comptime C-vs-Zig return/arg signature parity),
//!      `include/quicksilver_backend.h` (`qs_backend_*`), and `include/quicksilver.h`
//!      (`qs_abi_version`, `qs_version_string`) with `cabi_error.auditHeaderDeclarations()` 1-to-1
//!      against `c_abi.zig`.
//!   4. Runs `nm -gP` (macOS) / `nm -D -gP` (Linux) on the freshly built `libquicksilver.{dylib,so}`
//!      and audits its defined global text symbols with `cabi_error.auditNmPortableOutput()` so any
//!      unaudited exported C function from any Zig, C, or Objective-C object fails closed.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");
const c_abi = @import("c_abi");
const qs = @import("quicksilver");
const ext_h_c = @import("quicksilver_ext_c");

/// Comptime ABI signature check between a `translate-c` type from `include/quicksilver_ext.h`
/// and the corresponding Zig `callconv(.c)` export parameter or return type.
fn abiTypesMatch(comptime CType: type, comptime ZType: type) bool {
    if (CType == ZType) return true;
    const ci = @typeInfo(CType);
    const zi = @typeInfo(ZType);

    // Unwrap optional pointer on either side (`?*T` / `?[*:0]T` vs `[*c]T` / `?*anyopaque`).
    if (ci == .optional and zi == .optional) {
        return abiTypesMatch(ci.optional.child, zi.optional.child);
    }
    if (ci == .optional and @typeInfo(ci.optional.child) == .pointer and zi == .pointer) {
        return abiTypesMatch(ci.optional.child, ZType);
    }
    if (zi == .optional and @typeInfo(zi.optional.child) == .pointer and ci == .pointer) {
        return abiTypesMatch(CType, zi.optional.child);
    }

    // Integers must match exact signedness and bit width (`size_t` != `uint32_t`, `int` != `uint32_t`).
    if (ci == .int and zi == .int) {
        return ci.int.signedness == zi.int.signedness and ci.int.bits == zi.int.bits;
    }

    // Pointers must match constness and pointee ABI type.
    if (ci == .pointer and zi == .pointer) {
        if (ci.pointer.attrs.@"const" != zi.pointer.attrs.@"const") return false;
        const cc = ci.pointer.child;
        const zc = zi.pointer.child;
        if (cc == anyopaque or zc == anyopaque) {
            return cc == anyopaque and zc == anyopaque;
        }
        // C `char*` translates to `[*c]u8` (or `[*c]i8` on signed-char targets).
        if ((cc == u8 or cc == i8) and (zc == u8 or zc == i8)) return true;
        // Extern structs from separate translation units (`ext_h_c.QsOpDesc` vs `qs.ext.QsOpDesc`).
        const cci = @typeInfo(cc);
        const zci = @typeInfo(zc);
        if (cci == .@"struct" and zci == .@"struct") {
            return cci.@"struct".layout == .@"extern" and
                zci.@"struct".layout == .@"extern" and
                @sizeOf(cc) == @sizeOf(zc) and
                @alignOf(cc) == @alignOf(zc);
        }
        return abiTypesMatch(cc, zc);
    }

    return false;
}

fn checkSig(comptime name: []const u8, comptime c_fn: anytype, comptime z_fn: anytype) []const u8 {
    const c_info = @typeInfo(@TypeOf(c_fn)).@"fn";
    const z_info = @typeInfo(@TypeOf(z_fn)).@"fn";
    const c_ret = c_info.return_type orelse void;
    const z_ret = z_info.return_type orelse void;
    if (!abiTypesMatch(c_ret, z_ret)) {
        @compileError("ext-cabi-audit: return type mismatch for " ++ name);
    }
    if (c_info.param_types.len != z_info.param_types.len) {
        @compileError("ext-cabi-audit: parameter count mismatch for " ++ name);
    }
    for (c_info.param_types, z_info.param_types) |cp, zp| {
        if (!abiTypesMatch(cp.?, zp.?)) {
            @compileError("ext-cabi-audit: parameter type mismatch for " ++ name);
        }
    }
    return name;
}

comptime {
    @setEvalBranchQuota(50_000);
    // Enforce exact C-header vs Zig-export signature parity for every prototype in
    // `include/quicksilver_ext.h` (all 19 `qs_ext_*` and 4 `qs_mlx_*` entries, no computed @field).
    const checked_names = [_][]const u8{
        checkSig("qs_ext_init_backend", ext_h_c.qs_ext_init_backend, c_abi.qs_ext_init_backend),
        checkSig("qs_ext_shutdown", ext_h_c.qs_ext_shutdown, c_abi.qs_ext_shutdown),
        checkSig("qs_ext_last_error", ext_h_c.qs_ext_last_error, c_abi.qs_ext_last_error),
        checkSig("qs_ext_set_math_order", ext_h_c.qs_ext_set_math_order, c_abi.qs_ext_set_math_order),
        checkSig("qs_ext_get_math_order", ext_h_c.qs_ext_get_math_order, c_abi.qs_ext_get_math_order),
        checkSig("qs_mlx_prewarm_pool", ext_h_c.qs_mlx_prewarm_pool, qs.mlx.qs_mlx_prewarm_pool),
        checkSig("qs_mlx_commit_residency", ext_h_c.qs_mlx_commit_residency, qs.mlx.qs_mlx_commit_residency),
        checkSig("qs_mlx_set_stream_cb_dispatches", ext_h_c.qs_mlx_set_stream_cb_dispatches, qs.mlx.qs_mlx_set_stream_cb_dispatches),
        checkSig("qs_mlx_fast_metal_kernel_set_write_mask", ext_h_c.qs_mlx_fast_metal_kernel_set_write_mask, c_abi.qs_mlx_fast_metal_kernel_set_write_mask),
        checkSig("qs_ext_arena_create", ext_h_c.qs_ext_arena_create, c_abi.qs_ext_arena_create),
        checkSig("qs_ext_arena_destroy", ext_h_c.qs_ext_arena_destroy, c_abi.qs_ext_arena_destroy),
        checkSig("qs_ext_arena_reset", ext_h_c.qs_ext_arena_reset, c_abi.qs_ext_arena_reset),
        checkSig("qs_ext_arena_used", ext_h_c.qs_ext_arena_used, c_abi.qs_ext_arena_used),
        checkSig("qs_ext_arena_high_water", ext_h_c.qs_ext_arena_high_water, c_abi.qs_ext_arena_high_water),
        checkSig("qs_ext_graph_create", ext_h_c.qs_ext_graph_create, c_abi.qs_ext_graph_create),
        checkSig("qs_ext_graph_destroy", ext_h_c.qs_ext_graph_destroy, c_abi.qs_ext_graph_destroy),
        checkSig("qs_ext_graph_cmd_count", ext_h_c.qs_ext_graph_cmd_count, c_abi.qs_ext_graph_cmd_count),
        checkSig("qs_ext_register_op", ext_h_c.qs_ext_register_op, c_abi.qs_ext_register_op),
        checkSig("qs_ext_freeze", ext_h_c.qs_ext_freeze, c_abi.qs_ext_freeze),
        checkSig("qs_ext_has_op", ext_h_c.qs_ext_has_op, c_abi.qs_ext_has_op),
        checkSig("qs_ext_invoke_op", ext_h_c.qs_ext_invoke_op, c_abi.qs_ext_invoke_op),
        checkSig("qs_ext_list_ops", ext_h_c.qs_ext_list_ops, c_abi.qs_ext_list_ops),
        checkSig("qs_ext_op_count", ext_h_c.qs_ext_op_count, c_abi.qs_ext_op_count),
    };
    if (checked_names.len != c_abi.ext_header_symbols.len) {
        @compileError("ext-cabi-audit: checked_names count does not match c_abi.ext_header_symbols");
    }
    for (c_abi.ext_header_symbols) |expected| {
        var found = false;
        for (checked_names) |checked| {
            if (std.mem.eql(u8, expected, checked)) {
                found = true;
                break;
            }
        }
        if (!found) {
            @compileError("ext-cabi-audit: symbol in c_abi.ext_header_symbols missing from checkSig list: " ++ expected);
        }
    }
}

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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    const args = arg_list.items;
    if (args.len != 7 and !(args.len == 8 and std.mem.eql(u8, args[7], "--mlx-abi"))) {
        std.debug.print(
            "usage: ext-cabi-audit <lib_path> <c_abi_zig> <quicksilver_h> <quicksilver_ext_h> <quicksilver_backend_h> <ext_src_dir> [--mlx-abi]\n",
            .{},
        );
        std.process.exit(1);
    }
    const lib_path = args[1];
    const c_abi_path = args[2];
    const umbrella_h = args[3];
    const ext_h = args[4];
    const backend_h = args[5];
    const ext_src_dir = args[6];
    const allow_mlx_abi = args.len == 8;

    // 1. Audit `src/mlx_compat/c_abi.zig` exports and infallible allowlist.
    // Note: `forbid_at_export` is false solely because `c_abi.zig` conditionally `@export`s the
    // optional `-Dexport-mlx-abi=true` drop-in `mlx_*` table; step 4 enforces exact symbol parity
    // on the compiled default `libquicksilver` artifact.
    const c_abi_src = try readFileZ(gpa, io, c_abi_path);
    defer gpa.free(c_abi_src);
    const report = cabi_error.auditExports(gpa, c_abi_src, .{
        .slot_ident = "Err",
        .getter_name = "qs_ext_last_error",
        .expected_exports = &c_abi.exported_symbols,
        .infallible_exports = &c_abi.infallible_symbols,
        .forbid_at_export = false,
    }) catch |err| {
        std.debug.print("ext-cabi-audit FAIL ({s}): {s}\n", .{ c_abi_path, @errorName(err) });
        std.process.exit(1);
    };
    if (report.export_count != c_abi.exported_symbols.len) {
        std.debug.print("ext-cabi-audit FAIL: export count mismatch ({d} != {d})\n", .{
            report.export_count,
            c_abi.exported_symbols.len,
        });
        std.process.exit(1);
    }

    // 2. Audit every `.zig` file in `src/ext/` for rogue `export` / `@export`.
    var dir = try std.Io.Dir.cwd().openDir(io, ext_src_dir, .{ .iterate = true });
    defer dir.close(io);
    var dir_it = dir.iterate();
    while (try dir_it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;

        const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ ext_src_dir, entry.name });
        defer gpa.free(full_path);
        const mod_src = try readFileZ(gpa, io, full_path);
        defer gpa.free(mod_src);
        cabi_error.auditNonExportModule(mod_src) catch |err| {
            std.debug.print("ext-cabi-audit FAIL ({s}): unaudited export ({s})\n", .{ full_path, @errorName(err) });
            std.process.exit(1);
        };
    }

    // 3. Audit C header prototype parity 1-to-1 with `c_abi.zig`.
    {
        const hdr = try std.Io.Dir.cwd().readFileAlloc(io, ext_h, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(hdr);
        _ = cabi_error.auditHeaderDeclarations(gpa, hdr, "qs_", &c_abi.ext_header_symbols) catch |err| {
            std.debug.print("ext-cabi-audit FAIL ({s}): header mismatch ({s})\n", .{ ext_h, @errorName(err) });
            std.process.exit(1);
        };
    }
    {
        const hdr = try std.Io.Dir.cwd().readFileAlloc(io, backend_h, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(hdr);
        _ = cabi_error.auditHeaderDeclarations(gpa, hdr, "qs_backend_", &c_abi.backend_header_symbols) catch |err| {
            std.debug.print("ext-cabi-audit FAIL ({s}): header mismatch ({s})\n", .{ backend_h, @errorName(err) });
            std.process.exit(1);
        };
    }
    {
        const hdr = try std.Io.Dir.cwd().readFileAlloc(io, umbrella_h, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(hdr);
        const umbrella_syms = [_][]const u8{ "qs_abi_version", "qs_version_string" };
        _ = cabi_error.auditHeaderDeclarations(gpa, hdr, "qs_", &umbrella_syms) catch |err| {
            std.debug.print("ext-cabi-audit FAIL ({s}): header mismatch ({s})\n", .{ umbrella_h, @errorName(err) });
            std.process.exit(1);
        };
    }

    // 4. Audit the built shared library's actual exported symbol table via POSIX `nm`.
    const nm_argv: []const []const u8 = if (builtin.os.tag == .linux)
        &.{ "nm", "-D", "-gP", lib_path }
    else
        &.{ "nm", "-gP", lib_path };
    const nm_res = std.process.run(gpa, io, .{
        .argv = nm_argv,
        .stdout_limit = .limited(8 * 1024 * 1024),
        .stderr_limit = .limited(1 * 1024 * 1024),
    }) catch |err| {
        std.debug.print("ext-cabi-audit FAIL: unable to run nm on {s}: {s}\n", .{ lib_path, @errorName(err) });
        std.process.exit(1);
    };
    defer gpa.free(nm_res.stdout);
    defer gpa.free(nm_res.stderr);
    switch (nm_res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("ext-cabi-audit FAIL: nm exited {d} on {s}: {s}\n", .{ code, lib_path, nm_res.stderr });
            std.process.exit(1);
        },
        else => {
            std.debug.print("ext-cabi-audit FAIL: nm terminated abnormally on {s}\n", .{lib_path});
            std.process.exit(1);
        },
    }
    // Ruled temporary allowlist (#396, Part of #296): `c_abi.mlx_helper_symbols` covers the three
    // `qs_mlx_*` exports defined in `src/mlx_compat/mlx.zig` until the mlx.zig lane adopts `cabi_error`.
    // When `--mlx-abi` is passed, audit the `-Dexport-mlx-abi=true` artifact: every defined global
    // symbol (text OR data) must be an expected `qs_*` export or an `mlx_*` export, so linker
    // artifacts such as `___dso_handle` / `__mh_dylib_header` or stray exports fail closed (#863).
    var offending: []const u8 = "";
    const mlx_prefixes = [_][]const u8{"mlx_"};
    const required_mlx_sentinels = [_][]const u8{ "mlx_empty", "mlx_slice_update_inplace", "mlx_add" };
    const expected_syms: []const []const u8 = if (allow_mlx_abi) blk: {
        var combined = try gpa.alloc([]const u8, c_abi.exported_symbols.len + required_mlx_sentinels.len);
        @memcpy(combined[0..c_abi.exported_symbols.len], &c_abi.exported_symbols);
        @memcpy(combined[c_abi.exported_symbols.len..], &required_mlx_sentinels);
        break :blk combined;
    } else &c_abi.exported_symbols;
    defer if (allow_mlx_abi) gpa.free(expected_syms);

    _ = cabi_error.auditNmPortableOutput(gpa, nm_res.stdout, .{
        .strip_leading_underscore = (builtin.os.tag == .macos),
        .expected_exports = expected_syms,
        .allowed_extra_symbols = &c_abi.mlx_helper_symbols,
        .allowed_prefixes = if (allow_mlx_abi) &mlx_prefixes else &.{},
        .out_offending_symbol = &offending,
    }) catch |err| {
        std.debug.print("ext-cabi-audit FAIL ({s}): artifact symbol table mismatch ({s}: '{s}')\n", .{
            lib_path,
            @errorName(err),
            offending,
        });
        std.process.exit(1);
    };
}
