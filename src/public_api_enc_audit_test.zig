// SPDX-License-Identifier: Apache-2.0
//! Permanent type-based comptime audit of every `b.addModule` public API (`#1747` PR 2, B1).
//!
//! Invariant: No public declaration reachable through `pub const`s and namespaces from
//! `quicksilver` or any `b.addModule` root may expose:
//!   1. `RawEncoderVTable` (as a type alias, value, struct/union field, or function return type),
//!   2. a `QsBackendVTable` value (as a global/const value, struct/union field, or function return type;
//!      the `QsBackendVTable` type alias itself and `copyOutPluginInit`, which takes a caller-owned
//!      `*const QsBackendVTable` and returns `c_int`, remain allowed), or
//!   3. any callable compute-encoder hook function pointer type (Zig HAL `RawEncVt` or C ABI
//!      `QsBackendVTable` encoder slots).

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");

const hal = qs.backend;
const reg = qs.BackendRegistry;
const RawEncVt = raw_enc.Table(qs.Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const QsBackendVTable = reg.QsBackendVTable;

fn stripOptional(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .optional => |o| o.child,
        else => T,
    };
}

const LIFECYCLE_SHARED_SIG_1 = *const fn (*anyopaque) void;
const LIFECYCLE_SHARED_SIG_2 = *const fn (*anyopaque, *anyopaque) void;

const FORBIDDEN_ENC_HOOK_TYPES = [_]type{
    // Zig HAL raw compute-encoder hook fn pointer types (comptime-verified against RawEncVt below).
    *const fn (*anyopaque, *anyopaque, usize, u32) void,
    *const fn (*anyopaque, [*]const *anyopaque, [*]const usize, u32, u32) qs.Error!void,
    *const fn (*anyopaque, [*]const hal.ReplayCmd, u32, [*]const hal.ReplayBind, u32, ?[*]const u8, usize, ?[*]const hal.ReplayPatchTensor, u32, u8) qs.Error!void,
    *const fn (*anyopaque, *const anyopaque, usize, u32) void,
    *const fn (*anyopaque, usize, u32) void,
    *const fn (*anyopaque, [3]u32, [3]u32) void,
    // C ABI raw compute-encoder hook fn pointer types (from QsBackendVTable).
    *const fn (?*anyopaque, ?*anyopaque) callconv(.c) void,
    *const fn (?*anyopaque, ?*anyopaque, usize, u32) callconv(.c) void,
    *const fn (?*anyopaque, ?[*]const ?*anyopaque, ?[*]const usize, u32, u32) callconv(.c) c_int,
    *const fn (?*anyopaque, ?[*]const hal.ReplayCmd, u32, ?[*]const hal.ReplayBind, u32, ?[*]const u8, usize, ?[*]const hal.ReplayPatchTensor, u32, u8) callconv(.c) c_int,
    *const fn (?*anyopaque, ?*const anyopaque, usize, u32) callconv(.c) void,
    *const fn (?*anyopaque, usize, u32) callconv(.c) void,
    *const fn (?*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
};

// Comptime parity: every non-lifecycle-colliding slot in RawEncVt must appear in FORBIDDEN_ENC_HOOK_TYPES.
comptime {
    const raw_info = @typeInfo(RawEncVt).@"struct";
    for (raw_info.field_types) |ft| {
        const inner = stripOptional(ft);
        if (inner == LIFECYCLE_SHARED_SIG_1 or inner == LIFECYCLE_SHARED_SIG_2) continue;
        if (!isForbiddenEncHookFnPtr(inner)) {
            @compileError("public_api_enc_audit: RawEncVt slot type missing from FORBIDDEN_ENC_HOOK_TYPES: " ++ @typeName(inner));
        }
    }
}

fn isForbiddenEncHookFnPtr(comptime T: type) bool {
    const Inner = stripOptional(T);
    inline for (FORBIDDEN_ENC_HOOK_TYPES) |F| {
        if (Inner == F) return true;
    }
    return false;
}

const Visited = struct {
    ns: [16384]type = undefined,
    ns_len: usize = 0,
    val: [16384]type = undefined,
    val_len: usize = 0,

    fn markNs(self: *Visited, comptime T: type) bool {
        for (self.ns[0..self.ns_len]) |seen| {
            if (seen == T) return false;
        }
        if (self.ns_len >= self.ns.len) @compileError("public_api_enc_audit: namespace visited table overflow");
        self.ns[self.ns_len] = T;
        self.ns_len += 1;
        return true;
    }

    fn markVal(self: *Visited, comptime T: type) bool {
        for (self.val[0..self.val_len]) |seen| {
            if (seen == T) return false;
        }
        if (self.val_len >= self.val.len) @compileError("public_api_enc_audit: value-type visited table overflow");
        self.val[self.val_len] = T;
        self.val_len += 1;
        return true;
    }
};

fn isStdlibNamespace(comptime T: type) bool {
    const name = @typeName(T);
    return std.mem.eql(u8, name, "std") or
        std.mem.startsWith(u8, name, "std.") or
        std.mem.eql(u8, name, "builtin") or
        std.mem.startsWith(u8, name, "builtin.") or
        std.mem.startsWith(u8, name, "atomic.") or
        std.mem.startsWith(u8, name, "array_list.") or
        std.mem.startsWith(u8, name, "hash_map.") or
        std.mem.startsWith(u8, name, "multi_array_list.") or
        std.mem.startsWith(u8, name, "segmented_list.") or
        std.mem.startsWith(u8, name, "doubly_linked_list.") or
        std.mem.startsWith(u8, name, "singly_linked_list.") or
        std.mem.startsWith(u8, name, "priority_queue.") or
        std.mem.startsWith(u8, name, "bounded_array.") or
        std.mem.startsWith(u8, name, "bit_set.") or
        std.mem.startsWith(u8, name, "enums.") or
        std.mem.startsWith(u8, name, "mem.") or
        std.mem.startsWith(u8, name, "heap.") or
        std.mem.startsWith(u8, name, "Io.") or
        std.mem.startsWith(u8, name, "fs.") or
        std.mem.startsWith(u8, name, "os.") or
        std.mem.startsWith(u8, name, "Thread.") or
        std.mem.startsWith(u8, name, "Random.") or
        std.mem.startsWith(u8, name, "json.") or
        std.mem.startsWith(u8, name, "fmt.") or
        std.mem.startsWith(u8, name, "posix.");
}

fn checkForbiddenValueType(comptime T: type, comptime path: []const u8, visited: *Visited) void {
    if (T == RawEncVt) {
        @compileError("public API exposes RawEncoderVTable at " ++ path);
    }
    if (T == QsBackendVTable) {
        @compileError("public API exposes QsBackendVTable value at " ++ path);
    }
    if (isForbiddenEncHookFnPtr(T)) {
        @compileError("public API exposes raw compute-encoder hook function pointer at " ++ path);
    }

    switch (@typeInfo(T)) {
        .optional => |o| checkForbiddenValueType(o.child, path ++ "?", visited),
        .error_union => |eu| checkForbiddenValueType(eu.payload, path ++ "!", visited),
        .pointer => |p| {
            if (p.child != anyopaque) {
                checkForbiddenValueType(p.child, path ++ "*", visited);
            }
        },
        .array => |a| checkForbiddenValueType(a.child, path ++ "[]", visited),
        .@"fn" => |f| {
            if (f.return_type) |Ret| {
                checkForbiddenValueType(Ret, path ++ "() -> return", visited);
            }
        },
        .@"struct" => |s| {
            if (!visited.markVal(T)) return;
            inline for (s.field_names, s.field_types) |fname, FType| {
                checkForbiddenValueType(FType, path ++ "." ++ fname, visited);
            }
            walkNamespace(T, path, visited);
        },
        .@"union" => |u| {
            if (!visited.markVal(T)) return;
            inline for (u.field_names, u.field_types) |fname, FType| {
                checkForbiddenValueType(FType, path ++ "." ++ fname, visited);
            }
            walkNamespace(T, path, visited);
        },
        .@"enum", .@"opaque" => {
            walkNamespace(T, path, visited);
        },
        else => {},
    }
}

fn inspectDecl(
    comptime V: type,
    comptime Ns: type,
    comptime dname: [:0]const u8,
    comptime decl_path: []const u8,
    visited: *Visited,
) void {
    if (V == type) {
        walkNamespace(@field(Ns, dname), decl_path, visited);
    } else if (@typeInfo(V) == .@"fn") {
        const fn_info = @typeInfo(V).@"fn";
        if (fn_info.return_type) |Ret| {
            checkForbiddenValueType(Ret, decl_path ++ "() -> return", visited);
        }
    } else {
        checkForbiddenValueType(V, decl_path, visited);
    }
}

fn walkNamespace(comptime Ns: type, comptime path: []const u8, visited: *Visited) void {
    if (Ns == RawEncVt) {
        @compileError("public API exports RawEncoderVTable type at " ++ path);
    }
    if (comptime isStdlibNamespace(Ns)) return;
    const decl_names = switch (@typeInfo(Ns)) {
        .@"struct" => |s| s.decl_names,
        .@"enum" => |e| e.decl_names,
        .@"union" => |u| u.decl_names,
        .@"opaque" => |o| o.decl_names,
        else => return,
    };
    if (!visited.markNs(Ns)) return;

    inline for (decl_names) |dname| {
        // `backend.metal.c` already fails closed via `@compileError` outside `builtin.is_test`.
        if (Ns == hal.metal and comptime std.mem.eql(u8, dname, "c")) continue;
        const decl_path = path ++ "." ++ dname;
        inspectDecl(@TypeOf(@field(Ns, dname)), Ns, dname, decl_path, visited);
    }
}

/// Comptime-assert that `Root` and every namespace reachable through its `pub` declarations
/// expose no `RawEncoderVTable`, no `QsBackendVTable` value, and no raw encoder hook fn pointer.
pub fn assertModuleClean(comptime Root: type, comptime root_name: []const u8) void {
    comptime {
        @setEvalBranchQuota(10_000_000);
        var visited: Visited = .{};
        walkNamespace(Root, root_name, &visited);
    }
}
