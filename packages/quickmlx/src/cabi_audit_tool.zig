// SPDX-License-Identifier: Apache-2.0
//! Build-time verifier for the `libquicksilver` (`qs_*` / `qs_backend_*` / `qs_ext_*`) C-ABI
//! last-error contract.
//!
//! Runs as part of `zig build test`:
//!   1. Audits `src/c_abi.zig` and `packages/quickmlx/src/c_abi.zig` with `cabi_error.auditExports()`
//!      (enforcing each file's symbol list and infallible list, `Err` Slot binding, and zero local
//!      `threadlocal`).
//!   2. Audits every `.zig` file in `packages/quicksilver-core/ext/` with `cabi_error.auditNonExportModule()` so no
//!      module under `packages/quicksilver-core/ext/` can ship an unaudited `export` or `@export`.
//!   3. Audits `include/quicksilver_ext.h` (all `qs_*` prototypes, covering `qs_ext_*`, `qs_mlx_*`,
//!      and any future `qs_*` family, plus comptime C-vs-Zig return/arg signature parity),
//!      `packages/quicksilver-core/include/quicksilver_backend.h` (`qs_backend_*`), and `include/quicksilver.h`
//!      (`qs_abi_version`, `qs_version_string`) with `cabi_error.auditHeaderDeclarations()` 1-to-1
//!      against the two files.
//!   4. Runs `nm -gP` (macOS) / `nm -D -gP` (Linux) on the freshly built `libquicksilver.{dylib,so}`
//!      and audits its defined global text symbols with `cabi_error.auditNmPortableOutput()` so any
//!      unaudited exported C function from any Zig, C, or Objective-C object fails closed.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");
const c_abi = @import("c_abi");
const mlx_c_abi = @import("mlx_c_abi");
const ext_h_c = @import("quicksilver_ext_c");

/// Comptime ABI signature check between a `translate-c` type from `include/quicksilver_ext.h`
/// and the corresponding Zig `callconv(.c)` export parameter or return type.
/// Compares extern structs field by field (count, name, effective alignment, and field ABI types,
/// including `callconv(.c)` function pointers) with cycle detection for self-referential structs.
fn abiTypesMatch(comptime CType: type, comptime ZType: type) bool {
    return abiTypesMatchImpl(CType, ZType, &.{});
}

fn abiTypesMatchImpl(comptime CType: type, comptime ZType: type, comptime seen: []const [2]type) bool {
    if (CType == ZType) return true;
    inline for (seen) |pair| {
        if (pair[0] == CType and pair[1] == ZType) return true;
    }

    const ci = @typeInfo(CType);
    const zi = @typeInfo(ZType);

    // Unwrap optional pointer on either side (`?*T` / `?[*:0]T` vs `[*c]T` / `?*anyopaque`).
    if (ci == .optional and zi == .optional) {
        return abiTypesMatchImpl(ci.optional.child, zi.optional.child, seen);
    }
    if (ci == .optional and @typeInfo(ci.optional.child) == .pointer and zi == .pointer) {
        return abiTypesMatchImpl(ci.optional.child, ZType, seen);
    }
    if (zi == .optional and @typeInfo(zi.optional.child) == .pointer and ci == .pointer) {
        return abiTypesMatchImpl(CType, zi.optional.child, seen);
    }

    // Integers must match exact signedness and bit width (`size_t` != `uint32_t`, `int` != `uint32_t`).
    if (ci == .int and zi == .int) {
        return ci.int.signedness == zi.int.signedness and ci.int.bits == zi.int.bits;
    }

    // Fixed-size C arrays (`int32_t shape[8]`, `uint8_t _pad[6]`).
    if (ci == .array and zi == .array) {
        return ci.array.len == zi.array.len and
            abiTypesMatchImpl(ci.array.child, zi.array.child, seen);
    }

    // Function types (`callconv(.c)` callback pointers such as `QsOpInvokeFn` / `QsOpDeinitFn`).
    if (ci == .@"fn" and zi == .@"fn") {
        if (!std.meta.eql(ci.@"fn".attrs.@"callconv", zi.@"fn".attrs.@"callconv")) return false;
        if (ci.@"fn".attrs.varargs != zi.@"fn".attrs.varargs) return false;
        const c_ret = ci.@"fn".return_type orelse void;
        const z_ret = zi.@"fn".return_type orelse void;
        if (!abiTypesMatchImpl(c_ret, z_ret, seen)) return false;
        if (ci.@"fn".param_types.len != zi.@"fn".param_types.len) return false;
        inline for (ci.@"fn".param_types, zi.@"fn".param_types) |cp, zp| {
            if (!abiTypesMatchImpl(cp.?, zp.?, seen)) return false;
        }
        return true;
    }

    // Extern structs from separate translation units (`ext_h_c.QsOpDesc` vs `qs.ext.QsOpDesc`):
    // compare layout, size, alignment, field count, field names, effective field alignment, and
    // every field type. Because C `extern struct` field offsets are a deterministic function of
    // declaration order and each field's size and alignment, matching all of these guarantees
    // identical byte layout without computed `@offsetOf`.
    if (ci == .@"struct" and zi == .@"struct") {
        const cs = ci.@"struct";
        const zs = zi.@"struct";
        if (cs.layout != .@"extern" or zs.layout != .@"extern") return false;
        if (@sizeOf(CType) != @sizeOf(ZType) or @alignOf(CType) != @alignOf(ZType)) return false;
        if (cs.field_names.len != zs.field_names.len) return false;
        const next_seen = seen ++ &[_][2]type{.{ CType, ZType }};
        inline for (
            cs.field_names,
            cs.field_types,
            cs.field_attrs,
            zs.field_names,
            zs.field_types,
            zs.field_attrs,
        ) |cn, ct, ca, zn, zt, za| {
            if (!std.mem.eql(u8, cn, zn)) return false;
            const c_align = ca.@"align" orelse @alignOf(ct);
            const z_align = za.@"align" orelse @alignOf(zt);
            if (c_align != z_align) return false;
            if (!abiTypesMatchImpl(ct, zt, next_seen)) return false;
        }
        return true;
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
        return abiTypesMatchImpl(cc, zc, seen);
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
    @setEvalBranchQuota(100_000);
    // Enforce exact C-header vs Zig-export signature parity for every prototype in
    // `include/quicksilver_ext.h` (all 19 `qs_ext_*` and 4 `qs_mlx_*` entries, no computed @field).
    const checked_names = [_][]const u8{
        checkSig("qs_ext_init_backend", ext_h_c.qs_ext_init_backend, mlx_c_abi.runtime_exports.qs_ext_init_backend),
        checkSig("qs_ext_shutdown", ext_h_c.qs_ext_shutdown, mlx_c_abi.runtime_exports.qs_ext_shutdown),
        checkSig("qs_ext_last_error", ext_h_c.qs_ext_last_error, c_abi.qs_ext_last_error),
        checkSig("qs_ext_set_math_order", ext_h_c.qs_ext_set_math_order, c_abi.qs_ext_set_math_order),
        checkSig("qs_ext_get_math_order", ext_h_c.qs_ext_get_math_order, c_abi.qs_ext_get_math_order),
        checkSig("qs_ext_set_memory_budget", ext_h_c.qs_ext_set_memory_budget, c_abi.qs_ext_set_memory_budget),
        checkSig("qs_mlx_prewarm_pool", ext_h_c.qs_mlx_prewarm_pool, mlx_c_abi.qs_mlx_prewarm_pool),
        checkSig("qs_mlx_commit_residency", ext_h_c.qs_mlx_commit_residency, mlx_c_abi.qs_mlx_commit_residency),
        checkSig("qs_mlx_set_stream_cb_dispatches", ext_h_c.qs_mlx_set_stream_cb_dispatches, mlx_c_abi.qs_mlx_set_stream_cb_dispatches),
        checkSig("qs_mlx_fast_metal_kernel_set_write_mask", ext_h_c.qs_mlx_fast_metal_kernel_set_write_mask, mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask),
        checkSig("qs_mlx_fast_metal_kernel_set_math_mode", ext_h_c.qs_mlx_fast_metal_kernel_set_math_mode, mlx_c_abi.qs_mlx_fast_metal_kernel_set_math_mode),
        checkSig("qs_mlx_fast_gated_delta_update_states", ext_h_c.qs_mlx_fast_gated_delta_update_states, mlx_c_abi.qs_mlx_fast_gated_delta_update_states),
        checkSig("qs_mlx_set_enable_tf32", ext_h_c.qs_mlx_set_enable_tf32, mlx_c_abi.qs_mlx_set_enable_tf32),
        checkSig("qs_mlx_get_enable_tf32", ext_h_c.qs_mlx_get_enable_tf32, mlx_c_abi.qs_mlx_get_enable_tf32),
        checkSig("qs_mlx_set_enable_int8_qmm", ext_h_c.qs_mlx_set_enable_int8_qmm, mlx_c_abi.qs_mlx_set_enable_int8_qmm),
        checkSig("qs_mlx_get_enable_int8_qmm", ext_h_c.qs_mlx_get_enable_int8_qmm, mlx_c_abi.qs_mlx_get_enable_int8_qmm),
        checkSig("qs_mlx_kv_alloc_stats", ext_h_c.qs_mlx_kv_alloc_stats, mlx_c_abi.qs_mlx_kv_alloc_stats),
        checkSig("qs_mlx_quantized_matmul_global_scale", ext_h_c.qs_mlx_quantized_matmul_global_scale, mlx_c_abi.qs_mlx_quantized_matmul_global_scale),
        checkSig("qs_mlx_array_writable_data", ext_h_c.qs_mlx_array_writable_data, mlx_c_abi.qs_mlx_array_writable_data),
        checkSig("qs_mlx_empty_exact", ext_h_c.qs_mlx_empty_exact, mlx_c_abi.qs_mlx_empty_exact),
        checkSig("qs_mlx_io_gguf_get_metadata_keys", ext_h_c.qs_mlx_io_gguf_get_metadata_keys, mlx_c_abi.qs_mlx_io_gguf_get_metadata_keys),
        checkSig("qs_ext_arena_create", ext_h_c.qs_ext_arena_create, mlx_c_abi.runtime_exports.qs_ext_arena_create),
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
    if (checked_names.len != mlx_c_abi.ext_header_symbols.len) {
        @compileError("ext-cabi-audit: checked_names count does not match mlx_c_abi.ext_header_symbols");
    }
    for (mlx_c_abi.ext_header_symbols) |expected| {
        var found = false;
        for (checked_names) |checked| {
            if (std.mem.eql(u8, expected, checked)) {
                found = true;
                break;
            }
        }
        if (!found) {
            @compileError("ext-cabi-audit: symbol in mlx_c_abi.ext_header_symbols missing from checkSig list: " ++ expected);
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

/// Audits one C-ABI source file and exits 1 with the file name on any violation.
fn auditCAbiFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8, config: cabi_error.AuditConfig) void {
    const src = readFileZ(gpa, io, path) catch |err| {
        std.debug.print("ext-cabi-audit FAIL ({s}): cannot read: {s}\n", .{ path, @errorName(err) });
        std.process.exit(1);
    };
    defer gpa.free(src);
    const report = cabi_error.auditExports(gpa, src, config) catch |err| {
        std.debug.print("ext-cabi-audit FAIL ({s}): {s}\n", .{ path, @errorName(err) });
        std.process.exit(1);
    };
    if (report.export_count != config.expected_exports.len) {
        std.debug.print("ext-cabi-audit FAIL ({s}): export count mismatch ({d} != {d})\n", .{
            path,
            report.export_count,
            config.expected_exports.len,
        });
        std.process.exit(1);
    }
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
    const math_audit_only = (args.len == 3 and std.mem.eql(u8, args[1], "--math-audit-only"));
    const quickengine_audit = (args.len == 3 and std.mem.eql(u8, args[1], "--quickengine"));
    if (!math_audit_only and !quickengine_audit and args.len != 8 and !(args.len == 9 and std.mem.eql(u8, args[8], "--mlx-abi"))) {
        std.debug.print(
            "usage: ext-cabi-audit <lib_path> <core_c_abi_zig> <mlx_c_abi_zig> <quicksilver_h> <quicksilver_ext_h> <quicksilver_backend_h> <ext_src_dir> [--mlx-abi]\n" ++
                "       ext-cabi-audit --math-audit-only <lib_path>\n" ++
                "       ext-cabi-audit --quickengine <libquickengine_path>\n",
            .{},
        );
        std.process.exit(1);
    }
    const lib_path = if (math_audit_only or quickengine_audit) args[2] else args[1];

    if (!math_audit_only and !quickengine_audit) {
        const core_c_abi_path = args[2];
        const mlx_c_abi_path = args[3];
        const umbrella_h = args[4];
        const ext_h = args[5];
        const backend_h = args[6];
        const ext_src_dir = args[7];

    // 1. Audit the exports and the infallible allowlist of `src/c_abi.zig` and `packages/quickmlx/src/c_abi.zig`.
    // Audit contract for the optional `-Dexport-mlx-abi=true` `mlx_*` table (#396):
    // `forbid_at_export` is false for the MLX file solely so it can conditionally `@export` the drop-in
    // `mlx_*` table (which preserves upstream `mlx-c` error-handler semantics rather than
    // `qs_ext_last_error()`). Every `qs_*` export (including all `qs_mlx_*` helpers) is a
    // `pub export fn` audited here against the symbol lists of its file, and
    // step 4 enforces exact symbol-table parity on both default and `--mlx-abi` artifacts
    // with zero extra allowlisted symbols.
    auditCAbiFile(gpa, io, core_c_abi_path, .{
        .getter_name = "qs_ext_last_error",
        .expected_exports = &c_abi.exported_symbols,
        .infallible_exports = &c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    auditCAbiFile(gpa, io, mlx_c_abi_path, .{
        .getter_name = null,
        .expected_exports = &mlx_c_abi.mlx_exported_symbols,
        .infallible_exports = &mlx_c_abi.mlx_infallible_symbols,
        .forbid_at_export = false,
    });

    // 2. Audit every `.zig` file in `packages/quicksilver-core/ext/` for rogue `export` / `@export`.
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

    // 3. Audit C header prototype parity 1-to-1 with the two files.
    {
        const hdr = try std.Io.Dir.cwd().readFileAlloc(io, ext_h, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(hdr);
        _ = cabi_error.auditHeaderDeclarations(gpa, hdr, "qs_", &mlx_c_abi.ext_header_symbols) catch |err| {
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
    }

    // 4. Audit the built shared library's symbol table via POSIX `nm`:
    //    - pass 0 (default & `--mlx-abi`): global defined exports (`nm -gP` / `nm -D -gP`)
    //    - pass 1 (macOS & `--math-audit-only`): ALL symbols (`nm -P`, including private `t`)
    //      proving no `libm`, complex `compiler_rt`, or Apple SIMD math symbol is defined inside
    //      the dylib (#1484).
    const global_nm_argv: []const []const u8 = if (builtin.os.tag == .linux)
        &.{ "nm", "-D", "-gP", lib_path }
    else
        &.{ "nm", "-gP", lib_path };
    const all_nm_argv: []const []const u8 = &.{ "nm", "-P", lib_path };
    const Pass = struct { check_math: bool, check_quickengine: bool, cmd: []const []const u8 };
    const passes: []const Pass = if (quickengine_audit)
        &.{.{ .check_math = false, .check_quickengine = true, .cmd = global_nm_argv }}
    else if (math_audit_only)
        &.{.{ .check_math = true, .check_quickengine = false, .cmd = all_nm_argv }}
    else if (builtin.os.tag == .macos)
        &.{
            .{ .check_math = false, .check_quickengine = false, .cmd = global_nm_argv },
            .{ .check_math = true, .check_quickengine = false, .cmd = all_nm_argv },
        }
    else
        &.{.{ .check_math = false, .check_quickengine = false, .cmd = global_nm_argv }};

    for (passes) |pass| {
        const nm_res = std.process.run(gpa, io, .{
            .argv = pass.cmd,
            .stdout_limit = .limited(32 * 1024 * 1024),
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
        if (pass.check_quickengine) {
            var qe_offending: []const u8 = "";
            auditQuickengineSymbols(nm_res.stdout, builtin.os.tag == .macos, &qe_offending) catch |err| {
                std.debug.print("ext-cabi-audit FAIL ({s}): quickengine export audit failed ({s}: '{s}')\n", .{
                    lib_path,
                    @errorName(err),
                    qe_offending,
                });
                std.process.exit(1);
            };
        } else if (pass.check_math) {
            var math_offending: []const u8 = "";
            auditNoDefinedMathSymbols(nm_res.stdout, &math_offending) catch |err| {
                std.debug.print("ext-cabi-audit FAIL ({s}): {s}: '{s}'\n", .{
                    lib_path,
                    @errorName(err),
                    math_offending,
                });
                std.process.exit(1);
            };
        } else {
            // Every `qs_*` export (including `qs_mlx_*`) now lives in `c_abi.exported_symbols` with zero
            // `allowed_extra_symbols` (#396). When `--mlx-abi` is passed, audit the `-Dexport-mlx-abi=true`
            // artifact: every defined global symbol (text OR data) must be an expected `qs_*` export in
            // `c_abi.exported_symbols` or a drop-in `mlx_*` export (which keeps upstream `mlx-c`
            // error-handler parity rather than `cabi_error`), so linker artifacts such as `___dso_handle` /
            // `__mh_dylib_header` or stray exports fail closed (#863).
            const allow_mlx_abi = args.len == 9;
            var offending: []const u8 = "";
            const mlx_prefixes = [_][]const u8{"mlx_"};
            const required_mlx_sentinels = [_][]const u8{ "mlx_empty", "mlx_slice_update_inplace", "mlx_add" };
            const expected_syms: []const []const u8 = if (allow_mlx_abi) blk: {
                var combined = try gpa.alloc([]const u8, mlx_c_abi.exported_symbols.len + required_mlx_sentinels.len);
                @memcpy(combined[0..mlx_c_abi.exported_symbols.len], &mlx_c_abi.exported_symbols);
                @memcpy(combined[mlx_c_abi.exported_symbols.len..], &required_mlx_sentinels);
                break :blk combined;
            } else &mlx_c_abi.exported_symbols;
            defer if (allow_mlx_abi) gpa.free(expected_syms);

            _ = cabi_error.auditNmPortableOutput(gpa, nm_res.stdout, .{
                .strip_leading_underscore = (builtin.os.tag == .macos),
                .expected_exports = expected_syms,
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
    }
}

const forbidden_libm_roots = [_][]const u8{
    "sin",   "cos",   "tan",   "asin",  "acos",   "atan",  "atan2",
    "sinh",  "cosh",  "tanh",  "asinh", "acosh",  "atanh", "exp",
    "exp2",  "expm1", "log",   "log2",  "log10",  "log1p", "logb",
    "pow",   "sqrt",  "cbrt",  "hypot", "erf",    "erfc",  "lgamma",
    "tgamma", "fmod", "remainder", "rint", "round", "floor", "ceil",
    "trunc", "fma",   "scalbn", "sincos",
    "csin",  "ccos",  "ctan",  "casin", "cacos",  "catan",
    "csinh", "ccosh", "ctanh", "casinh", "cacosh", "catanh",
    "cexp",  "clog",  "cpow",  "csqrt", "cabs",   "carg",
};

const forbidden_exact_math_symbols = [_][]const u8{
    "__mulsc3",        "__divsc3",       "__muldc3",       "__divdc3",
    "__mulxc3",        "__divxc3",       "__multc3",       "__divtc3",
    "__sincos_stret",  "__sincosf_stret", "__sincospi_stret", "__sincospif_stret",
};

fn isForbiddenMathSymbol(raw_name: []const u8) bool {
    // Mach-O C symbols carry a leading underscore.
    const name = if (raw_name.len > 0 and raw_name[0] == '_') raw_name[1..] else raw_name;
    if (name.len == 0) return false;
    if (std.mem.startsWith(u8, name, "_simd_")) return true;
    for (forbidden_exact_math_symbols) |ex| {
        if (std.mem.eql(u8, name, ex)) return true;
    }
    for (forbidden_libm_roots) |root| {
        if (std.mem.eql(u8, name, root)) return true;
        if (name.len == root.len + 1 and std.mem.startsWith(u8, name, root)) {
            const suf = name[root.len];
            if (suf == 'f' or suf == 'l') return true;
        }
    }
    return false;
}

fn hasUndefinedSymbol(nm_portable_output: []const u8, target: []const u8) bool {
    var lines = std.mem.splitScalar(u8, nm_portable_output, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const sym = toks.next() orelse continue;
        const kind = toks.next() orelse continue;
        if (kind.len == 0) continue;
        if ((kind[0] == 'U' or kind[0] == 'u') and std.mem.eql(u8, sym, target)) return true;
    }
    return false;
}

/// Inspects POSIX `nm -P` output (including local/private-external symbols such as `t`) and
/// returns `error.ForbiddenDefinedMathSymbol` if any defined symbol matches `isForbiddenMathSymbol`.
fn auditNoDefinedMathSymbols(nm_portable_output: []const u8, offending_out: *[]const u8) !void {
    const thunk_suffix = "__thunk";
    var lines = std.mem.splitScalar(u8, nm_portable_output, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const sym = toks.next() orelse continue;
        const kind = toks.next() orelse continue;
        if (kind.len == 0) continue;
        // Undefined ('U'/'u') symbols resolve externally (e.g. from Apple libSystem) and are allowed.
        if (kind[0] == 'U' or kind[0] == 'u') continue;
        // Zig's arm64 Mach-O linker emits local `t <sym>__thunk` range-extension branch islands
        // targeting external `U <sym>` stubs (e.g. `__simd_log_d2__thunk` -> `U __simd_log_d2`).
        // Accept only local `t` thunks whose base symbol is an undefined external reference.
        if (kind[0] == 't' and std.mem.endsWith(u8, sym, thunk_suffix)) {
            const base = sym[0 .. sym.len - thunk_suffix.len];
            if (hasUndefinedSymbol(nm_portable_output, base)) continue;
        }
        if (isForbiddenMathSymbol(sym)) {
            offending_out.* = sym;
            return error.ForbiddenDefinedMathSymbol;
        }
    }
}

test "cabi_audit_tool: auditNoDefinedMathSymbols rejects private/global math defs and allows external libSystem refs" {
    var off: []const u8 = "";
    const clean_nm =
        \\_expf U 0 0
        \\_logf U 0 0
        \\_sinf U 0 0
        \\_cosf U 0 0
        \\___mulsc3 U 0 0
        \\___sincosf_stret U 0 0
        \\__simd_log_f4 U 0 0
        \\__simd_log_f4__thunk t 80 0
        \\___extenddftf2 t 100 0
        \\___extendxftf2 t 200 0
        \\_mlx_add T 300 0
        \\
    ;
    try auditNoDefinedMathSymbols(clean_nm, &off);

    const bad_cases = [_][]const u8{
        "_expf t 100 0\n",
        "_logf t 100 0\n",
        "_sinf t 100 0\n",
        "_cosf t 100 0\n",
        "_pow T 100 0\n",
        "_sinl t 100 0\n",
        "___divsc3 t 100 0\n",
        "___mulsc3 t 100 0\n",
        "___divdc3 t 100 0\n",
        "___muldc3 t 100 0\n",
        "__simd_log_f4 t 100 0\n",
        "__simd_log_f4__thunk t 100 0\n",
        "__simd_log_f4 U 0 0\n__simd_log_f4__thunk T 100 0\n",
        "___sincosf_stret t 100 0\n",
    };
    for (bad_cases) |nm_out| {
        off = "";
        try std.testing.expectError(error.ForbiddenDefinedMathSymbol, auditNoDefinedMathSymbols(nm_out, &off));
        try std.testing.expect(off.len > 0);
    }
}

test "cabi_audit_tool: abiTypesMatch rejects width, signedness, const, field-order, field-type, and fn-ptr mismatches" {
    // Scalar width & signedness mismatches
    try std.testing.expect(!comptime abiTypesMatch(usize, u32));
    try std.testing.expect(!comptime abiTypesMatch(i32, u32));
    try std.testing.expect(comptime abiTypesMatch(c_int, i32));
    try std.testing.expect(comptime abiTypesMatch(usize, usize));

    // Pointer constness mismatch
    try std.testing.expect(!comptime abiTypesMatch(*const u8, *u8));
    try std.testing.expect(!comptime abiTypesMatch(*const anyopaque, *anyopaque));
    try std.testing.expect(comptime abiTypesMatch(?[*:0]const u8, [*c]const u8));

    // Extern struct field-order & field-type mismatches (same size & alignment)
    const A = extern struct {
        min_inputs: u32,
        max_inputs: u32,
        name: ?[*:0]const u8,
        userdata: ?*anyopaque,
    };
    const A_same = extern struct {
        min_inputs: u32,
        max_inputs: u32,
        name: [*c]const u8,
        userdata: ?*anyopaque,
    };
    const A_swapped = extern struct {
        max_inputs: u32,
        min_inputs: u32,
        userdata: ?*anyopaque,
        name: ?[*:0]const u8,
    };
    const A_signed_mismatch = extern struct {
        min_inputs: i32,
        max_inputs: u32,
        name: ?[*:0]const u8,
        userdata: ?*anyopaque,
    };
    try std.testing.expect(comptime abiTypesMatch(*const A, *const A_same));
    try std.testing.expect(!comptime abiTypesMatch(*const A, *const A_swapped));
    try std.testing.expect(!comptime abiTypesMatch(*const A, *const A_signed_mismatch));

    // Self-referential extern struct + fn-pointer field mismatch
    const NodeA = extern struct {
        cb: ?*const fn (*@This(), i32) callconv(.c) c_int,
    };
    const NodeB_ok = extern struct {
        cb: ?*const fn ([*c]@This(), c_int) callconv(.c) i32,
    };
    const NodeB_bad_arg = extern struct {
        cb: ?*const fn (*@This(), u32) callconv(.c) c_int,
    };
    try std.testing.expect(comptime abiTypesMatch(*NodeA, *NodeB_ok));
    try std.testing.expect(!comptime abiTypesMatch(*NodeA, *NodeB_bad_arg));
}

/// Closed export surface of `libquickengine` (#339 Test 5, #896): copy-out v2 init +
/// append-only model registry (`qs_engine_unregister_model` and legacy `qs_engine_v1` absent).
const quickengine_expected_symbols = [_][]const u8{
    "qs_engine_plugin_init_v2",
    "qs_engine_register_model",
    "qs_engine_registered_model_count",
};

fn isQuickengineLinkerMetadata(name: []const u8) bool {
    const ignored = [_][]const u8{
        "_mh_dylib_header",
        "__dso_handle",
        "_edata",
        "_end",
        "__bss_start",
        "_init",
        "_fini",
        "__gmon_start__",
        "_ITM_deregisterTMCloneTable",
        "_ITM_registerTMCloneTable",
        "__cxa_finalize",
    };
    for (ignored) |ign| {
        if (std.mem.eql(u8, name, ign)) return true;
    }
    return false;
}

/// Audits POSIX `nm -gP` / `nm -D -gP` output for `libquickengine.{dylib,so}` (#339 Test 5).
/// Fails closed if any unexpected symbol (including `qs_engine_unregister_model`) is exported
/// or if any expected `quickengine` C-ABI symbol is missing.
fn auditQuickengineSymbols(nm_portable_output: []const u8, strip_leading_underscore: bool, offending_out: *[]const u8) !void {
    var seen: [quickengine_expected_symbols.len]bool = @splat(false);
    var lines = std.mem.splitScalar(u8, nm_portable_output, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const raw_sym = toks.next() orelse continue;
        const kind = toks.next() orelse continue;
        if (kind.len == 0) continue;
        // Skip undefined imports and weak/local non-exported entries.
        if (kind[0] == 'U' or kind[0] == 'u' or kind[0] == 'w' or std.ascii.isLower(kind[0])) continue;
        const sym = if (strip_leading_underscore and raw_sym.len > 0 and raw_sym[0] == '_') raw_sym[1..] else raw_sym;
        if (sym.len == 0 or isQuickengineLinkerMetadata(sym)) continue;
        var matched = false;
        for (quickengine_expected_symbols, 0..) |exp, i| {
            if (std.mem.eql(u8, sym, exp)) {
                seen[i] = true;
                matched = true;
                break;
            }
        }
        if (!matched) {
            offending_out.* = sym;
            return error.UnexpectedQuickengineSymbol;
        }
    }
    for (quickengine_expected_symbols, 0..) |exp, i| {
        if (!seen[i]) {
            offending_out.* = exp;
            return error.MissingQuickengineSymbol;
        }
    }
}

test "cabi_audit_tool (#339 Test 5): auditQuickengineSymbols enforces closed export set and rejects qs_engine_unregister_model" {
    var off: []const u8 = "";
    const clean_macos =
        \\___dso_handle D 1eefa0 0
        \\__mh_dylib_header D 1eefa0 0
        \\_qs_engine_plugin_init_v2 T 134598 0
        \\_qs_engine_register_model T 133904 0
        \\_qs_engine_registered_model_count T 133818 0
        \\_malloc U 0 0
        \\
    ;
    try auditQuickengineSymbols(clean_macos, true, &off);

    const with_unregister =
        \\_qs_engine_plugin_init_v2 T 134598 0
        \\_qs_engine_register_model T 133904 0
        \\_qs_engine_registered_model_count T 133818 0
        \\_qs_engine_unregister_model T 134000 0
        \\
    ;
    off = "";
    try std.testing.expectError(error.UnexpectedQuickengineSymbol, auditQuickengineSymbols(with_unregister, true, &off));
    try std.testing.expectEqualStrings("qs_engine_unregister_model", off);

    const missing_count =
        \\qs_engine_plugin_init_v2 T 200 0
        \\qs_engine_register_model T 300 0
        \\
    ;
    off = "";
    try std.testing.expectError(error.MissingQuickengineSymbol, auditQuickengineSymbols(missing_count, false, &off));
    try std.testing.expectEqualStrings("qs_engine_registered_model_count", off);
}
