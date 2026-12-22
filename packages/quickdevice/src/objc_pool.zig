// SPDX-License-Identifier: Apache-2.0
//! Single-owner Objective-C autorelease-pool call boundary (`objc_pool`, #906).
//!
//! Every Zig-to-ObjC/Metal C entry point call routes through `objc_pool.Caller(Raw, hot_names)`:
//! - `.call(.fn_name, args)` pushes an autorelease pool, defers pop, and invokes `Raw.fn_name`.
//! - `.hot(.fn_name, args)` invokes `Raw.fn_name` without a pool and is comptime-restricted to
//!   the exact `hot_names` slice (each checked zero-autorelease by the GPU runtime test).
//! - On non-macOS targets, no `objc_*` extern declarations are emitted.

const std = @import("std");
const builtin = @import("builtin");

const is_macos = builtin.os.tag == .macos;

const raw_pool = if (is_macos) struct {
    extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
    extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
} else struct {};

fn isInList(comptime list: []const []const u8, comptime target: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, target)) return true;
    }
    return false;
}

fn hasRawDecl(comptime Raw: type, comptime target: []const u8) bool {
    for (@typeInfo(Raw).@"struct".decl_names) |dname| {
        if (std.mem.eql(u8, dname, target)) return true;
    }
    return false;
}

/// Returns a call-boundary namespace wrapping `Raw`'s `pub` function declarations.
/// Every `hot_names_arg` entry is verified at comptime to be a distinct `fn` decl on `Raw`.
pub fn Caller(comptime Raw: type, comptime hot_names_arg: []const []const u8) type {
    return struct {
        pub const hot_names: []const []const u8 = hot_names_arg;

        comptime {
            for (hot_names, 0..) |h, i| {
                if (!hasRawDecl(Raw, h)) {
                    @compileError("objc_pool.Caller: hot_names entry '" ++ h ++ "' is not a decl of Raw");
                }
                for (hot_names[0..i]) |prev| {
                    if (std.mem.eql(u8, prev, h)) {
                        @compileError("objc_pool.Caller: duplicate hot_names entry '" ++ h ++ "'");
                    }
                }
                _ = Bound(h).RetType;
            }
        }

        pub const Name = std.meta.DeclEnum(Raw);

        fn Bound(comptime field_name: []const u8) type {
            return struct {
                pub const func = @field(Raw, field_name);
                pub const RetType = blk: {
                    const info = @typeInfo(@TypeOf(func));
                    if (info != .@"fn") {
                        @compileError("objc_pool.Caller: '" ++ field_name ++ "' is not a function declaration");
                    }
                    break :blk info.@"fn".return_type.?;
                };
            };
        }

        /// Calls a non-hot ObjC/Metal C entry point inside a drained `@autoreleasepool`.
        /// Refuses at comptime if `name` is listed in `hot_names`.
        pub fn call(comptime name: Name, args: anytype) Bound(@tagName(name)).RetType {
            comptime {
                if (isInList(hot_names, @tagName(name))) {
                    @compileError("objc_pool.Caller.call: '" ++ @tagName(name) ++ "' is on hot_names; use .hot() instead");
                }
            }
            const pool = if (comptime is_macos) raw_pool.objc_autoreleasePoolPush() else null;
            defer if (comptime is_macos) raw_pool.objc_autoreleasePoolPop(pool);
            return @call(.auto, Bound(@tagName(name)).func, args);
        }

        /// Calls an explicitly allowlisted hot per-dispatch entry point without a pool.
        /// Refuses at comptime if `name` is not listed in `hot_names`.
        pub inline fn hot(comptime name: Name, args: anytype) Bound(@tagName(name)).RetType {
            comptime {
                if (!isInList(hot_names, @tagName(name))) {
                    @compileError("objc_pool.Caller.hot: '" ++ @tagName(name) ++ "' is not on hot_names; use .call() instead");
                }
            }
            return @call(.auto, Bound(@tagName(name)).func, args);
        }
    };
}

/// Test-only access to the raw ObjC autorelease pool push/pop primitives for the §6 runtime
/// autorelease measurement harness. Refused outside test builds.
pub fn pushForTest() ?*anyopaque {
    comptime {
        if (!builtin.is_test) @compileError("objc_pool.pushForTest is test-only");
    }
    if (comptime !is_macos) return null;
    return raw_pool.objc_autoreleasePoolPush();
}

pub fn popForTest(pool: ?*anyopaque) void {
    comptime {
        if (!builtin.is_test) @compileError("objc_pool.popForTest is test-only");
    }
    if (comptime !is_macos) return;
    raw_pool.objc_autoreleasePoolPop(pool);
}

test "objc_pool: Caller dispatches call and hot functions with exact return values" {
    const Mock = struct {
        pub fn add(a: i32, b: i32) i32 {
            return a + b;
        }
        pub fn fastMul(a: i32, b: i32) i32 {
            return a * b;
        }
    };
    const C = Caller(Mock, &.{"fastMul"});
    try std.testing.expectEqual(@as(i32, 7), C.call(.add, .{ 3, 4 }));
    try std.testing.expectEqual(@as(i32, 12), C.hot(.fastMul, .{ 3, 4 }));
}
