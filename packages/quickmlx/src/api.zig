// SPDX-License-Identifier: Apache-2.0
//! Comptime `ErrFrame` entry facade for `quickmlx.mlx` (#1231).
//!
//! Every fallible `mlx_*` / `qs*` entry point opens one stack-owned `ErrFrame` here,
//! covering both C ABI `@export` (`c_abi.zig`) and direct Zig callers (`root.mlx`)
//! while keeping function bodies in `mlx.zig` untouched.

const builtin = @import("builtin");
const std = @import("std");
const raw = @import("mlx.zig");

fn isNonZeroCInt(rc: c_int) bool {
    return rc != 0;
}

fn isIterErr(rc: c_int) bool {
    return rc == raw.MLX_ERR;
}

fn isGgufErr(rc: c_int) bool {
    return rc == raw.MLX_ERR;
}

fn isNullPtr(ptr: anytype) bool {
    return ptr == null;
}

fn isNullHandle(h: anytype) bool {
    return h.ctx == null;
}

fn Wrap(comptime name: []const u8, comptime f: anytype) type {
    const info = @typeInfo(@TypeOf(f)).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    const cc = info.attrs.@"callconv";
    return switch (P.len) {
        0 => struct {
            pub fn call() callconv(cc) R {
                return raw.runApiCInt(name, f, .{});
            }
        },
        1 => struct {
            pub fn call(a0: P[0].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{a0});
            }
        },
        2 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1 });
            }
        },
        3 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2 });
            }
        },
        4 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3 });
            }
        },
        5 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4 });
            }
        },
        6 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5 });
            }
        },
        7 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6 });
            }
        },
        8 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7 });
            }
        },
        9 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8 });
            }
        },
        10 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 });
            }
        },
        11 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 });
            }
        },
        12 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 });
            }
        },
        13 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 });
            }
        },
        14 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13 });
            }
        },
        15 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 });
            }
        },
        16 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?, a15: P[15].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 });
            }
        },
        17 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?, a15: P[15].?, a16: P[16].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16 });
            }
        },
        18 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?, a15: P[15].?, a16: P[16].?, a17: P[17].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17 });
            }
        },
        19 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?, a15: P[15].?, a16: P[16].?, a17: P[17].?, a18: P[18].?) callconv(cc) R {
                return raw.runApiCInt(name, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18 });
            }
        },
        else => @compileError("unsupported arity for " ++ name),
    };
}

fn WrapCheck(comptime name: []const u8, comptime is_err: anytype, comptime require_msg: bool, comptime f: anytype) type {
    const info = @typeInfo(@TypeOf(f)).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    const cc = info.attrs.@"callconv";
    return switch (P.len) {
        0 => struct {
            pub fn call() callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{});
            }
        },
        1 => struct {
            pub fn call(a0: P[0].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{a0});
            }
        },
        2 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1 });
            }
        },
        3 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2 });
            }
        },
        4 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3 });
            }
        },
        5 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4 });
            }
        },
        6 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5 });
            }
        },
        7 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6 });
            }
        },
        8 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7 });
            }
        },
        9 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8 });
            }
        },
        10 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 });
            }
        },
        11 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 });
            }
        },
        12 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11 });
            }
        },
        13 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 });
            }
        },
        14 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13 });
            }
        },
        15 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14 });
            }
        },
        16 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?, a4: P[4].?, a5: P[5].?, a6: P[6].?, a7: P[7].?, a8: P[8].?, a9: P[9].?, a10: P[10].?, a11: P[11].?, a12: P[12].?, a13: P[13].?, a14: P[14].?, a15: P[15].?) callconv(cc) R {
                return raw.runApiCheck(name, is_err, require_msg, f, .{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 });
            }
        },
        else => @compileError("unsupported arity for " ++ name),
    };
}

fn WrapErrorUnion(comptime name: []const u8, comptime f: anytype) type {
    const info = @typeInfo(@TypeOf(f)).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    const cc = info.attrs.@"callconv";
    return switch (P.len) {
        0 => struct {
            pub fn call() callconv(cc) R {
                return raw.runApiErrorUnion(name, f, .{});
            }
        },
        1 => struct {
            pub fn call(a0: P[0].?) callconv(cc) R {
                return raw.runApiErrorUnion(name, f, .{a0});
            }
        },
        2 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?) callconv(cc) R {
                return raw.runApiErrorUnion(name, f, .{ a0, a1 });
            }
        },
        3 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?) callconv(cc) R {
                return raw.runApiErrorUnion(name, f, .{ a0, a1, a2 });
            }
        },
        4 => struct {
            pub fn call(a0: P[0].?, a1: P[1].?, a2: P[2].?, a3: P[3].?) callconv(cc) R {
                return raw.runApiErrorUnion(name, f, .{ a0, a1, a2, a3 });
            }
        },
        else => @compileError("unsupported arity for " ++ name),
    };
}

pub const dtype_rules = raw.dtype_rules;
pub const array_format = raw.array_format;
pub const host_view = raw.host_view;
pub const hostViewOf = raw.hostViewOf;
pub const hostViewWithLayout = raw.hostViewWithLayout;
pub const copyIntoWindow = raw.copyIntoWindow;
pub const host_f64_ops = raw.host_f64_ops;
pub const stock_route = raw.stock_route;
pub const stock_binary = raw.stock_binary;
pub const stock_fused_qmm = raw.stock_fused_qmm;
pub const stock_copy = raw.stock_copy;
pub const stock_reduce = raw.stock_reduce;
pub const stock_sort = raw.stock_sort;
pub const prewarm = raw.prewarm;
pub const compile_fuse = raw.compile_fuse;
pub const kgdag_compiled = raw.kgdag_compiled;
pub const compile_groups = raw.compile_groups;
pub const compile_trace = raw.compile_trace;
pub const compile_kernel = raw.compile_kernel;
pub const waiting = raw.waiting;
pub const order_window = raw.order_window;
pub const abi_order = raw.abi_order;
pub const abi_caller = raw.abi_caller;
pub const MLX_ERR = raw.MLX_ERR;
pub const mlx_array = raw.mlx_array;
pub const mlx_stream = raw.mlx_stream;
pub const mlx_device = raw.mlx_device;
pub const mlx_device_info = raw.mlx_device_info;
pub const mlx_string = raw.mlx_string;
pub const mlx_vector_array = raw.mlx_vector_array;
pub const mlx_vector_string = raw.mlx_vector_string;
pub const mlx_closure = raw.mlx_closure;
pub const mlx_compile_cache = raw.mlx_compile_cache;
pub const mlx_map_string_to_array = raw.mlx_map_string_to_array;
pub const mlx_map_string_to_string = raw.mlx_map_string_to_string;
pub const mlx_map_string_to_array_iterator = raw.mlx_map_string_to_array_iterator;
pub const mlx_map_string_to_string_iterator = raw.mlx_map_string_to_string_iterator;
pub const mlx_fast_metal_kernel = raw.mlx_fast_metal_kernel;
pub const mlx_fast_metal_kernel_config = raw.mlx_fast_metal_kernel_config;
pub const mlx_error_handler_func = raw.mlx_error_handler_func;
pub const mlx_device_type = raw.mlx_device_type;
pub const mlx_dtype = raw.mlx_dtype;
pub const mlx_optional_int = raw.mlx_optional_int;
pub const mlx_optional_float = raw.mlx_optional_float;
pub const mlx_optional_dtype = raw.mlx_optional_dtype;
pub const toQsDType = raw.toQsDType;
pub const fromQsDType = raw.fromQsDType;
pub const op_count = &raw.op_count;
pub const mlx_set_error_handler = raw.mlx_set_error_handler;
pub const installErrorHandler = raw.installErrorHandler;
pub const errorPending = raw.errorPending;
pub const takeError = raw.takeError;
pub const dropLatchedErrorUnless = raw.dropLatchedErrorUnless;
pub const latchErrorForTest = raw.latchErrorForTest;
pub const armLatchingFaultForTest = raw.armLatchingFaultForTest;
pub const latchingFaultFiredForTest = raw.latchingFaultFiredForTest;
pub const check = raw.check;
pub const EPOCH_NONE = raw.EPOCH_NONE;
pub const EPOCH_UNBOUNDED = raw.EPOCH_UNBOUNDED;
pub const RuntimeEpoch = raw.RuntimeEpoch;
pub const TestConstRingDestroyHook = raw.TestConstRingDestroyHook;
pub const setTestConstRingDestroyHookForTest = raw.setTestConstRingDestroyHookForTest;
pub const ConstRingCore = raw.ConstRingCore;
pub const ExternalKind = raw.ExternalKind;
pub const TestAfterFlushHook = raw.TestAfterFlushHook;
pub const setTestAfterFlushHookForTest = raw.setTestAfterFlushHookForTest;
pub const TestAfterHandlerUnlockHook = raw.TestAfterHandlerUnlockHook;
pub const createSharedEventForTest = raw.createSharedEventForTest;
pub const armNextEagerWaitEventForTest = raw.armNextEagerWaitEventForTest;
pub const setTestAfterHandlerUnlockHookForTest = raw.setTestAfterHandlerUnlockHookForTest;
pub const ActiveSession = raw.ActiveSession;
pub const beginSession = raw.beginSession;
pub const endSession = raw.endSession;
pub const currentSession = raw.currentSession;
pub const waitForEpoch = WrapErrorUnion("waitForEpoch", raw.waitForEpoch).call;
pub const syncAll = WrapErrorUnion("syncAll", raw.syncAll).call;
pub const arrayWriteEpoch = raw.arrayWriteEpoch;
pub const getContext = raw.getContext;
pub const createArenaInActiveContext = raw.createArenaInActiveContext;
pub const initBackend = raw.initBackend;
pub const KvAllocStats = raw.KvAllocStats;
pub const kvAllocStats = raw.kvAllocStats;
pub const kv_alloc = raw.kv_alloc;
pub const shutdown = raw.shutdown;
pub const shutdownWithGlobalRegistry = raw.shutdownWithGlobalRegistry;
pub const ArrayBox = raw.ArrayBox;
pub const DEFAULT_GRAPH_CAPTURE_ARENA_BYTES = raw.DEFAULT_GRAPH_CAPTURE_ARENA_BYTES;
pub const DEFAULT_GRAPH_CONST_ARENA_BYTES = raw.DEFAULT_GRAPH_CONST_ARENA_BYTES;
pub const NativeDirectSession = raw.NativeDirectSession;
pub const NativeGraph = raw.NativeGraph;
pub const elemBundle = raw.elemBundle;
pub const elemBundleForTest = raw.elemBundleForTest;
pub const getElemPsoForTest = raw.getElemPsoForTest;
pub const mlx_metal_is_available = Wrap("mlx_metal_is_available", raw.mlx_metal_is_available).call;
pub const mlx_device_new = raw.mlx_device_new;
pub const mlx_device_new_type = raw.mlx_device_new_type;
pub const mlx_device_free = raw.mlx_device_free;
pub const mlx_device_is_available = Wrap("mlx_device_is_available", raw.mlx_device_is_available).call;
pub const mlx_device_get_type = raw.mlx_device_get_type;
pub const mlx_get_default_device = raw.mlx_get_default_device;
pub const mlx_set_default_device = Wrap("mlx_set_default_device", raw.mlx_set_default_device).call;
pub const mlx_device_info_new = WrapCheck("mlx_device_info_new", isNullHandle, true, raw.mlx_device_info_new).call;
pub const mlx_device_info_free = raw.mlx_device_info_free;
pub const mlx_device_info_get = Wrap("mlx_device_info_get", raw.mlx_device_info_get).call;
pub const mlx_device_info_get_string = Wrap("mlx_device_info_get_string", raw.mlx_device_info_get_string).call;
pub const mlx_device_info_get_size = Wrap("mlx_device_info_get_size", raw.mlx_device_info_get_size).call;
pub const mlx_default_gpu_stream_new = raw.mlx_default_gpu_stream_new;
pub const mlx_default_cpu_stream_new = raw.mlx_default_cpu_stream_new;
pub const mlx_stream_new = raw.mlx_stream_new;
pub const mlx_stream_new_device = raw.mlx_stream_new_device;
pub const mlx_stream_set = raw.mlx_stream_set;
pub const mlx_stream_equal = raw.mlx_stream_equal;
pub const mlx_stream_get_device = raw.mlx_stream_get_device;
pub const mlx_stream_free = raw.mlx_stream_free;
pub const mlx_stream_thread_local = raw.mlx_stream_thread_local;
pub const mlx_stream_thread_local_new = raw.mlx_stream_thread_local_new;
pub const mlx_stream_thread_local_set = raw.mlx_stream_thread_local_set;
pub const mlx_stream_thread_local_free = raw.mlx_stream_thread_local_free;
pub const mlx_stream_from_thread_local = Wrap("mlx_stream_from_thread_local", raw.mlx_stream_from_thread_local).call;
pub const noGpuBackend = raw.noGpuBackend;
pub const streamOnGpuDevice = raw.streamOnGpuDevice;
pub const streamIsGpu = raw.streamIsGpu;
pub const gpuStream = raw.gpuStream;
pub const virtualGpu = raw.virtualGpu;
pub const maxBufferLength = raw.maxBufferLength;
pub const maxRecommendedWorkingSet = raw.maxRecommendedWorkingSet;
pub const mlx_eval = Wrap("mlx_eval", raw.mlx_eval).call;
pub const mlx_async_eval = Wrap("mlx_async_eval", raw.mlx_async_eval).call;
pub const mlx_array_eval = Wrap("mlx_array_eval", raw.mlx_array_eval).call;
pub const mlx_synchronize = Wrap("mlx_synchronize", raw.mlx_synchronize).call;
pub const clearCacheFloor = raw.clearCacheFloor;
pub const mlx_clear_cache = raw.mlx_clear_cache;
pub const mlx_set_cache_limit = Wrap("mlx_set_cache_limit", raw.mlx_set_cache_limit).call;
pub const mlx_set_memory_limit = Wrap("mlx_set_memory_limit", raw.mlx_set_memory_limit).call;
pub const mlx_set_wired_limit = Wrap("mlx_set_wired_limit", raw.mlx_set_wired_limit).call;
pub const mlx_get_active_memory = raw.mlx_get_active_memory;
pub const mlx_get_cache_memory = raw.mlx_get_cache_memory;
pub const mlx_get_peak_memory = raw.mlx_get_peak_memory;
pub const mlx_reset_peak_memory = raw.mlx_reset_peak_memory;
pub const prewarmPool = raw.prewarmPool;
pub const qsWideReserve = Wrap("qsWideReserve", raw.qsWideReserve).call;
pub const qsWideReserveStats = raw.qsWideReserveStats;
pub const prewarmPoolSpecs = raw.prewarmPoolSpecs;
pub const topUpPoolSpecs = raw.topUpPoolSpecs;
pub const qs_mlx_prewarm_pool = raw.qs_mlx_prewarm_pool;
pub const makeArrayResident = raw.makeArrayResident;
pub const commitResidency = raw.commitResidency;
pub const qs_mlx_commit_residency = raw.qs_mlx_commit_residency;
pub const setStreamCbDispatches = raw.setStreamCbDispatches;
pub const qs_mlx_set_stream_cb_dispatches = raw.qs_mlx_set_stream_cb_dispatches;
pub const effectiveEnableTf32 = raw.effectiveEnableTf32;
pub const setEnableTf32Override = raw.setEnableTf32Override;
pub const effectiveEnableInt8Qmm = raw.effectiveEnableInt8Qmm;
pub const setEnableInt8QmmOverride = raw.setEnableInt8QmmOverride;
pub const effectiveCompileEnabled = raw.effectiveCompileEnabled;
pub const setCompileEnabledOverride = raw.setCompileEnabledOverride;
pub const mlx_string_new = WrapCheck("mlx_string_new", isNullHandle, true, raw.mlx_string_new).call;
pub const mlx_string_new_data = WrapCheck("mlx_string_new_data", isNullHandle, true, raw.mlx_string_new_data).call;
pub const mlx_string_data = raw.mlx_string_data;
pub const mlx_string_free = raw.mlx_string_free;
pub const mlx_string_set = Wrap("mlx_string_set", raw.mlx_string_set).call;
pub const mlx_version = raw.mlx_version;
pub const mlx_array_tostring = Wrap("mlx_array_tostring", raw.mlx_array_tostring).call;
pub const mlx_array_new = WrapCheck("mlx_array_new", isNullHandle, true, raw.mlx_array_new).call;
pub const mlx_array_free = raw.mlx_array_free;
pub const mlx_array_set = Wrap("mlx_array_set", raw.mlx_array_set).call;
pub const mlx_array_new_data = WrapCheck("mlx_array_new_data", isNullHandle, true, raw.mlx_array_new_data).call;
pub const mlx_array_new_float = WrapCheck("mlx_array_new_float", isNullHandle, true, raw.mlx_array_new_float).call;
pub const mlx_array_new_double = WrapCheck("mlx_array_new_double", isNullHandle, true, raw.mlx_array_new_double).call;
pub const mlx_array_new_float64 = WrapCheck("mlx_array_new_float64", isNullHandle, true, raw.mlx_array_new_float64).call;
pub const mlx_array_new_int = WrapCheck("mlx_array_new_int", isNullHandle, true, raw.mlx_array_new_int).call;
pub const mlx_array_new_bool = WrapCheck("mlx_array_new_bool", isNullHandle, true, raw.mlx_array_new_bool).call;
pub const mlx_array_new_data_managed_payload = WrapCheck("mlx_array_new_data_managed_payload", isNullHandle, true, raw.mlx_array_new_data_managed_payload).call;
pub const qsArrayFromHostMmap = WrapCheck("qsArrayFromHostMmap", isNullHandle, true, raw.qsArrayFromHostMmap).call;
pub const qsArrayAllocUninitialized = WrapCheck("qsArrayAllocUninitialized", isNullHandle, true, raw.qsArrayAllocUninitialized).call;
pub const mlx_array_dtype = raw.mlx_array_dtype;
pub const mlx_array_ndim = raw.mlx_array_ndim;
pub const mlx_array_size = raw.mlx_array_size;
pub const mlx_array_itemsize = raw.mlx_array_itemsize;
pub const mlx_array_nbytes = raw.mlx_array_nbytes;
pub const mlx_array_shape = raw.mlx_array_shape;
pub const mlx_array_strides = raw.mlx_array_strides;
pub const getShape = raw.getShape;
pub const _mlx_array_is_available = raw._mlx_array_is_available;
pub const arrayIsAvailable = raw.arrayIsAvailable;
pub const arrayStridesIfAvailable = raw.arrayStridesIfAvailable;
pub const arrayDataReadOnly = raw.arrayDataReadOnly;
pub const mlx_array_data_raw = WrapCheck("mlx_array_data_raw", isNullPtr, false, raw.mlx_array_data_raw).call;
pub const arrayDataRaw = WrapCheck("arrayDataRaw", isNullPtr, false, raw.arrayDataRaw).call;
pub const mlx_array_data_bool = WrapCheck("mlx_array_data_bool", isNullPtr, false, raw.mlx_array_data_bool).call;
pub const mlx_array_data_float32 = WrapCheck("mlx_array_data_float32", isNullPtr, false, raw.mlx_array_data_float32).call;
pub const mlx_array_data_float64 = WrapCheck("mlx_array_data_float64", isNullPtr, false, raw.mlx_array_data_float64).call;
pub const mlx_array_data_float16 = WrapCheck("mlx_array_data_float16", isNullPtr, false, raw.mlx_array_data_float16).call;
pub const mlx_array_data_int32 = WrapCheck("mlx_array_data_int32", isNullPtr, false, raw.mlx_array_data_int32).call;
pub const mlx_array_data_int64 = WrapCheck("mlx_array_data_int64", isNullPtr, false, raw.mlx_array_data_int64).call;
pub const _mlx_array_is_row_contiguous = raw._mlx_array_is_row_contiguous;
pub const mlx_array_data_uint16 = WrapCheck("mlx_array_data_uint16", isNullPtr, false, raw.mlx_array_data_uint16).call;
pub const mlx_array_data_bfloat16 = WrapCheck("mlx_array_data_bfloat16", isNullPtr, false, raw.mlx_array_data_bfloat16).call;
pub const mlx_array_data_int8 = WrapCheck("mlx_array_data_int8", isNullPtr, false, raw.mlx_array_data_int8).call;
pub const mlx_array_data_uint8 = WrapCheck("mlx_array_data_uint8", isNullPtr, false, raw.mlx_array_data_uint8).call;
pub const mlx_array_data_uint32 = WrapCheck("mlx_array_data_uint32", isNullPtr, false, raw.mlx_array_data_uint32).call;
pub const mlx_array_data_uint64 = WrapCheck("mlx_array_data_uint64", isNullPtr, false, raw.mlx_array_data_uint64).call;
pub const mlx_array_item_float32 = Wrap("mlx_array_item_float32", raw.mlx_array_item_float32).call;
pub const mlx_array_item_float64 = Wrap("mlx_array_item_float64", raw.mlx_array_item_float64).call;
pub const mlx_array_item_int32 = Wrap("mlx_array_item_int32", raw.mlx_array_item_int32).call;
pub const mlx_array_item_bool = Wrap("mlx_array_item_bool", raw.mlx_array_item_bool).call;
pub const asTensor = raw.asTensor;
pub const wrapBorrowedTensor = raw.wrapBorrowedTensor;
pub const fromArenaTensor = raw.fromArenaTensor;
pub const mlx_vector_array_new = WrapCheck("mlx_vector_array_new", isNullHandle, true, raw.mlx_vector_array_new).call;
pub const mlx_vector_array_new_data = WrapCheck("mlx_vector_array_new_data", isNullHandle, true, raw.mlx_vector_array_new_data).call;
pub const mlx_vector_array_new_value = WrapCheck("mlx_vector_array_new_value", isNullHandle, true, raw.mlx_vector_array_new_value).call;
pub const mlx_vector_array_append_value = Wrap("mlx_vector_array_append_value", raw.mlx_vector_array_append_value).call;
pub const mlx_vector_array_size = raw.mlx_vector_array_size;
pub const mlx_vector_array_get = Wrap("mlx_vector_array_get", raw.mlx_vector_array_get).call;
pub const mlx_vector_array_free = raw.mlx_vector_array_free;
pub const mlx_depends = Wrap("mlx_depends", raw.mlx_depends).call;
pub const mlx_vector_string_new = WrapCheck("mlx_vector_string_new", isNullHandle, true, raw.mlx_vector_string_new).call;
pub const mlx_vector_string_new_data = WrapCheck("mlx_vector_string_new_data", isNullHandle, true, raw.mlx_vector_string_new_data).call;
pub const mlx_vector_string_free = raw.mlx_vector_string_free;
pub const mlx_closure_new_func_payload = WrapCheck("mlx_closure_new_func_payload", isNullHandle, true, raw.mlx_closure_new_func_payload).call;
pub const mlx_closure_free = raw.mlx_closure_free;
pub const mlx_closure_apply = WrapCheck("mlx_closure_apply", isNonZeroCInt, false, raw.mlx_closure_apply).call;
pub const mlx_disable_compile = Wrap("mlx_disable_compile", raw.mlx_disable_compile).call;
pub const mlx_enable_compile = Wrap("mlx_enable_compile", raw.mlx_enable_compile).call;
pub const mlx_compile = Wrap("mlx_compile", raw.mlx_compile).call;
pub const mlx_detail_compile_clear_cache = Wrap("mlx_detail_compile_clear_cache", raw.mlx_detail_compile_clear_cache).call;
pub const mlx_map_string_to_array_new = WrapCheck("mlx_map_string_to_array_new", isNullHandle, true, raw.mlx_map_string_to_array_new).call;
pub const mlx_map_string_to_array_free = raw.mlx_map_string_to_array_free;
pub const mlx_map_string_to_array_insert = Wrap("mlx_map_string_to_array_insert", raw.mlx_map_string_to_array_insert).call;
pub const mlx_map_string_to_array_get = WrapCheck("mlx_map_string_to_array_get", isIterErr, true, raw.mlx_map_string_to_array_get).call;
pub const mlx_map_string_to_string_new = WrapCheck("mlx_map_string_to_string_new", isNullHandle, true, raw.mlx_map_string_to_string_new).call;
pub const mlx_map_string_to_string_free = raw.mlx_map_string_to_string_free;
pub const mlx_map_string_to_string_insert = Wrap("mlx_map_string_to_string_insert", raw.mlx_map_string_to_string_insert).call;
pub const mlx_map_string_to_string_get = WrapCheck("mlx_map_string_to_string_get", isIterErr, true, raw.mlx_map_string_to_string_get).call;
pub const mlx_save_safetensors = Wrap("mlx_save_safetensors", raw.mlx_save_safetensors).call;
pub const mlx_map_string_to_array_iterator_new = WrapCheck("mlx_map_string_to_array_iterator_new", isNullHandle, false, raw.mlx_map_string_to_array_iterator_new).call;
pub const mlx_map_string_to_array_iterator_next = WrapCheck("mlx_map_string_to_array_iterator_next", isIterErr, true, raw.mlx_map_string_to_array_iterator_next).call;
pub const mlx_map_string_to_array_iterator_free = raw.mlx_map_string_to_array_iterator_free;
pub const mlx_map_string_to_string_iterator_new = WrapCheck("mlx_map_string_to_string_iterator_new", isNullHandle, false, raw.mlx_map_string_to_string_iterator_new).call;
pub const mlx_map_string_to_string_iterator_next = WrapCheck("mlx_map_string_to_string_iterator_next", isIterErr, true, raw.mlx_map_string_to_string_iterator_next).call;
pub const mlx_map_string_to_string_iterator_free = raw.mlx_map_string_to_string_iterator_free;
pub const pendingFileLoadsLiveForTest = raw.pendingFileLoadsLiveForTest;
pub const isPendingFileLoadForTest = raw.isPendingFileLoadForTest;
pub const mlx_load_safetensors = Wrap("mlx_load_safetensors", raw.mlx_load_safetensors).call;
pub const mlx_load = Wrap("mlx_load", raw.mlx_load).call;
pub const castAnyDispatchCountForTest = raw.castAnyDispatchCountForTest;
pub const castBoxDispatchCountForTest = raw.castBoxDispatchCountForTest;
pub const elemPsoDispatchCountForTest = raw.elemPsoDispatchCountForTest;
pub const copyContigDispatchCountForTest = raw.copyContigDispatchCountForTest;
pub const concatRowsDispatchCountForTest = raw.concatRowsDispatchCountForTest;
pub const lastSliceUpdateOpPlanNdimForTest = raw.lastSliceUpdateOpPlanNdimForTest;
pub const copyBoxDispatchCountForTest = raw.copyBoxDispatchCountForTest;
pub const mlx_reshape = Wrap("mlx_reshape", raw.mlx_reshape).call;
pub const mlx_transpose_axes = Wrap("mlx_transpose_axes", raw.mlx_transpose_axes).call;
pub const mlx_transpose = Wrap("mlx_transpose", raw.mlx_transpose).call;
pub const mlx_swapaxes = Wrap("mlx_swapaxes", raw.mlx_swapaxes).call;
pub const mlx_moveaxis = Wrap("mlx_moveaxis", raw.mlx_moveaxis).call;
pub const mlx_expand_dims_axes = Wrap("mlx_expand_dims_axes", raw.mlx_expand_dims_axes).call;
pub const mlx_expand_dims = Wrap("mlx_expand_dims", raw.mlx_expand_dims).call;
pub const mlx_squeeze_axes = Wrap("mlx_squeeze_axes", raw.mlx_squeeze_axes).call;
pub const mlx_squeeze_axis = Wrap("mlx_squeeze_axis", raw.mlx_squeeze_axis).call;
pub const mlx_squeeze = Wrap("mlx_squeeze", raw.mlx_squeeze).call;
pub const mlx_broadcast_to = Wrap("mlx_broadcast_to", raw.mlx_broadcast_to).call;
pub const mlx_broadcast_arrays = Wrap("mlx_broadcast_arrays", raw.mlx_broadcast_arrays).call;
pub const mlx_meshgrid = Wrap("mlx_meshgrid", raw.mlx_meshgrid).call;
pub const mlx_roll_axes = Wrap("mlx_roll_axes", raw.mlx_roll_axes).call;
pub const mlx_roll_axis = Wrap("mlx_roll_axis", raw.mlx_roll_axis).call;
pub const mlx_roll = Wrap("mlx_roll", raw.mlx_roll).call;
pub const mlx_as_strided = Wrap("mlx_as_strided", raw.mlx_as_strided).call;
pub const mlx_view = Wrap("mlx_view", raw.mlx_view).call;
pub const mlx_contiguous = Wrap("mlx_contiguous", raw.mlx_contiguous).call;
pub const mlx_copy = Wrap("mlx_copy", raw.mlx_copy).call;
pub const mlx_slice = Wrap("mlx_slice", raw.mlx_slice).call;
pub const mlx_slice_update = Wrap("mlx_slice_update", raw.mlx_slice_update).call;
pub const mlx_slice_update_add = Wrap("mlx_slice_update_add", raw.mlx_slice_update_add).call;
pub const mlx_slice_update_max = Wrap("mlx_slice_update_max", raw.mlx_slice_update_max).call;
pub const mlx_slice_update_min = Wrap("mlx_slice_update_min", raw.mlx_slice_update_min).call;
pub const mlx_slice_update_prod = Wrap("mlx_slice_update_prod", raw.mlx_slice_update_prod).call;
pub const mlx_slice_update_inplace = Wrap("mlx_slice_update_inplace", raw.mlx_slice_update_inplace).call;
pub const mlx_slice_update_dynamic = Wrap("mlx_slice_update_dynamic", raw.mlx_slice_update_dynamic).call;
pub const mlx_concatenate_axis = Wrap("mlx_concatenate_axis", raw.mlx_concatenate_axis).call;
pub const qsSliceUpdateDonate = Wrap("qsSliceUpdateDonate", raw.qsSliceUpdateDonate).call;
pub const mlx_stack_axis = Wrap("mlx_stack_axis", raw.mlx_stack_axis).call;
pub const mlx_flatten = Wrap("mlx_flatten", raw.mlx_flatten).call;
pub const mlx_unflatten = Wrap("mlx_unflatten", raw.mlx_unflatten).call;
pub const mlx_median_axes = Wrap("mlx_median_axes", raw.mlx_median_axes).call;
pub const mlx_random_split_num = Wrap("mlx_random_split_num", raw.mlx_random_split_num).call;
pub const mlx_clear_streams = raw.mlx_clear_streams;
pub const mlx_split_sections = Wrap("mlx_split_sections", raw.mlx_split_sections).call;
pub const mlx_split = Wrap("mlx_split", raw.mlx_split).call;
pub const mlx_tile = Wrap("mlx_tile", raw.mlx_tile).call;
pub const mlx_repeat_axis = Wrap("mlx_repeat_axis", raw.mlx_repeat_axis).call;
pub const mlx_repeat = Wrap("mlx_repeat", raw.mlx_repeat).call;
pub const mlx_empty = Wrap("mlx_empty", raw.mlx_empty).call;
pub const qs_mlx_empty_exact = Wrap("qs_mlx_empty_exact", raw.qs_mlx_empty_exact).call;
pub const arrayIsExact = raw.arrayIsExact;
pub const arrayBackingCapacityForTest = raw.arrayBackingCapacityForTest;
pub const mlx_zeros = Wrap("mlx_zeros", raw.mlx_zeros).call;
pub const mlx_zeros_like_dtype = Wrap("mlx_zeros_like_dtype", raw.mlx_zeros_like_dtype).call;
pub const mlx_zeros_like = Wrap("mlx_zeros_like", raw.mlx_zeros_like).call;
pub const mlx_linspace_endpoint = Wrap("mlx_linspace_endpoint", raw.mlx_linspace_endpoint).call;
pub const mlx_linspace = Wrap("mlx_linspace", raw.mlx_linspace).call;
pub const mlx_ones = Wrap("mlx_ones", raw.mlx_ones).call;
pub const mlx_ones_like_dtype = Wrap("mlx_ones_like_dtype", raw.mlx_ones_like_dtype).call;
pub const mlx_ones_like = Wrap("mlx_ones_like", raw.mlx_ones_like).call;
pub const mlx_eye = Wrap("mlx_eye", raw.mlx_eye).call;
pub const mlx_tril = Wrap("mlx_tril", raw.mlx_tril).call;
pub const mlx_triu = Wrap("mlx_triu", raw.mlx_triu).call;
pub const mlx_full = Wrap("mlx_full", raw.mlx_full).call;
pub const mlx_arange = Wrap("mlx_arange", raw.mlx_arange).call;
pub const mlx_pad = Wrap("mlx_pad", raw.mlx_pad).call;
pub const mlx_astype = Wrap("mlx_astype", raw.mlx_astype).call;
pub const computeUnaryV2Grid = raw.computeUnaryV2Grid;
pub const mlx_exp = Wrap("mlx_exp", raw.mlx_exp).call;
pub const mlx_log = Wrap("mlx_log", raw.mlx_log).call;
pub const mlx_log1p = Wrap("mlx_log1p", raw.mlx_log1p).call;
pub const mlx_tanh = Wrap("mlx_tanh", raw.mlx_tanh).call;
pub const mlx_abs = Wrap("mlx_abs", raw.mlx_abs).call;
pub const mlx_sqrt = Wrap("mlx_sqrt", raw.mlx_sqrt).call;
pub const mlx_rsqrt = Wrap("mlx_rsqrt", raw.mlx_rsqrt).call;
pub const mlx_sign = Wrap("mlx_sign", raw.mlx_sign).call;
pub const mlx_negative = Wrap("mlx_negative", raw.mlx_negative).call;
pub const mlx_cos = Wrap("mlx_cos", raw.mlx_cos).call;
pub const mlx_sin = Wrap("mlx_sin", raw.mlx_sin).call;
pub const mlx_square = Wrap("mlx_square", raw.mlx_square).call;
pub const mlx_floor = Wrap("mlx_floor", raw.mlx_floor).call;
pub const mlx_ceil = Wrap("mlx_ceil", raw.mlx_ceil).call;
pub const mlx_log2 = Wrap("mlx_log2", raw.mlx_log2).call;
pub const mlx_erf = Wrap("mlx_erf", raw.mlx_erf).call;
pub const mlx_expm1 = Wrap("mlx_expm1", raw.mlx_expm1).call;
pub const mlx_erfinv = Wrap("mlx_erfinv", raw.mlx_erfinv).call;
pub const mlx_bitwise_invert = Wrap("mlx_bitwise_invert", raw.mlx_bitwise_invert).call;
pub const mlx_isnan = Wrap("mlx_isnan", raw.mlx_isnan).call;
pub const mlx_stop_gradient = Wrap("mlx_stop_gradient", raw.mlx_stop_gradient).call;
pub const mlx_round = Wrap("mlx_round", raw.mlx_round).call;
pub const mlx_logical_not = Wrap("mlx_logical_not", raw.mlx_logical_not).call;
pub const mlx_sigmoid = Wrap("mlx_sigmoid", raw.mlx_sigmoid).call;
pub const mlx_isfinite = Wrap("mlx_isfinite", raw.mlx_isfinite).call;
pub const checkBinaryOpDType = raw.checkBinaryOpDType;
pub const mlx_add = Wrap("mlx_add", raw.mlx_add).call;
pub const mlx_subtract = Wrap("mlx_subtract", raw.mlx_subtract).call;
pub const mlx_multiply = Wrap("mlx_multiply", raw.mlx_multiply).call;
pub const mlx_outer = Wrap("mlx_outer", raw.mlx_outer).call;
pub const mlx_divide = Wrap("mlx_divide", raw.mlx_divide).call;
pub const mlx_floor_divide = Wrap("mlx_floor_divide", raw.mlx_floor_divide).call;
pub const mlx_maximum = Wrap("mlx_maximum", raw.mlx_maximum).call;
pub const mlx_minimum = Wrap("mlx_minimum", raw.mlx_minimum).call;
pub const mlx_logaddexp = Wrap("mlx_logaddexp", raw.mlx_logaddexp).call;
pub const mlx_power = Wrap("mlx_power", raw.mlx_power).call;
pub const mlx_remainder = Wrap("mlx_remainder", raw.mlx_remainder).call;
pub const mlx_bitwise_and = Wrap("mlx_bitwise_and", raw.mlx_bitwise_and).call;
pub const mlx_bitwise_xor = Wrap("mlx_bitwise_xor", raw.mlx_bitwise_xor).call;
pub const mlx_bitwise_or = Wrap("mlx_bitwise_or", raw.mlx_bitwise_or).call;
pub const mlx_left_shift = Wrap("mlx_left_shift", raw.mlx_left_shift).call;
pub const mlx_right_shift = Wrap("mlx_right_shift", raw.mlx_right_shift).call;
pub const mlx_equal = Wrap("mlx_equal", raw.mlx_equal).call;
pub const mlx_greater = Wrap("mlx_greater", raw.mlx_greater).call;
pub const mlx_greater_equal = Wrap("mlx_greater_equal", raw.mlx_greater_equal).call;
pub const mlx_less = Wrap("mlx_less", raw.mlx_less).call;
pub const mlx_less_equal = Wrap("mlx_less_equal", raw.mlx_less_equal).call;
pub const mlx_not_equal = Wrap("mlx_not_equal", raw.mlx_not_equal).call;
pub const mlx_array_equal = Wrap("mlx_array_equal", raw.mlx_array_equal).call;
pub const mlx_logical_and = Wrap("mlx_logical_and", raw.mlx_logical_and).call;
pub const mlx_logical_or = Wrap("mlx_logical_or", raw.mlx_logical_or).call;
pub const mlx_where = Wrap("mlx_where", raw.mlx_where).call;
pub const mlx_clip = Wrap("mlx_clip", raw.mlx_clip).call;
pub const mlx_sum_axis = Wrap("mlx_sum_axis", raw.mlx_sum_axis).call;
pub const mlx_prod_axis = Wrap("mlx_prod_axis", raw.mlx_prod_axis).call;
pub const mlx_mean_axis = Wrap("mlx_mean_axis", raw.mlx_mean_axis).call;
pub const mlx_max_axis = Wrap("mlx_max_axis", raw.mlx_max_axis).call;
pub const mlx_min_axis = Wrap("mlx_min_axis", raw.mlx_min_axis).call;
pub const mlx_all_axis = Wrap("mlx_all_axis", raw.mlx_all_axis).call;
pub const mlx_any_axis = Wrap("mlx_any_axis", raw.mlx_any_axis).call;
pub const mlx_logsumexp_axis = Wrap("mlx_logsumexp_axis", raw.mlx_logsumexp_axis).call;
pub const mlx_max_axes = Wrap("mlx_max_axes", raw.mlx_max_axes).call;
pub const mlx_min_axes = Wrap("mlx_min_axes", raw.mlx_min_axes).call;
pub const mlx_all_axes = Wrap("mlx_all_axes", raw.mlx_all_axes).call;
pub const mlx_prod_axes = Wrap("mlx_prod_axes", raw.mlx_prod_axes).call;
pub const mlx_logsumexp_axes = Wrap("mlx_logsumexp_axes", raw.mlx_logsumexp_axes).call;
pub const mlx_logsumexp = Wrap("mlx_logsumexp", raw.mlx_logsumexp).call;
pub const mlx_sum = Wrap("mlx_sum", raw.mlx_sum).call;
pub const mlx_prod = Wrap("mlx_prod", raw.mlx_prod).call;
pub const mlx_sum_axes = Wrap("mlx_sum_axes", raw.mlx_sum_axes).call;
pub const mlx_mean = Wrap("mlx_mean", raw.mlx_mean).call;
pub const mlx_max = Wrap("mlx_max", raw.mlx_max).call;
pub const mlx_min = Wrap("mlx_min", raw.mlx_min).call;
pub const mlx_all = Wrap("mlx_all", raw.mlx_all).call;
pub const mlx_any = Wrap("mlx_any", raw.mlx_any).call;
pub const mlx_mean_axes = Wrap("mlx_mean_axes", raw.mlx_mean_axes).call;
pub const mlx_any_axes = Wrap("mlx_any_axes", raw.mlx_any_axes).call;
pub const mlx_var_axes = Wrap("mlx_var_axes", raw.mlx_var_axes).call;
pub const mlx_var_axis = Wrap("mlx_var_axis", raw.mlx_var_axis).call;
pub const mlx_var = Wrap("mlx_var", raw.mlx_var).call;
pub const mlx_std_axes = Wrap("mlx_std_axes", raw.mlx_std_axes).call;
pub const mlx_std_axis = Wrap("mlx_std_axis", raw.mlx_std_axis).call;
pub const mlx_std = Wrap("mlx_std", raw.mlx_std).call;
pub const mlx_softmax_axis = Wrap("mlx_softmax_axis", raw.mlx_softmax_axis).call;
pub const mlx_argmax_axis = Wrap("mlx_argmax_axis", raw.mlx_argmax_axis).call;
pub const mlx_argmax = Wrap("mlx_argmax", raw.mlx_argmax).call;
pub const mlx_cumsum_axis = Wrap("mlx_cumsum_axis", raw.mlx_cumsum_axis).call;
pub const mlx_cumsum = Wrap("mlx_cumsum", raw.mlx_cumsum).call;
pub const mlx_cumprod_axis = Wrap("mlx_cumprod_axis", raw.mlx_cumprod_axis).call;
pub const mlx_cumprod = Wrap("mlx_cumprod", raw.mlx_cumprod).call;
pub const mlx_cummax_axis = Wrap("mlx_cummax_axis", raw.mlx_cummax_axis).call;
pub const mlx_take_axis = Wrap("mlx_take_axis", raw.mlx_take_axis).call;
pub const mlx_embed_take_tile = Wrap("mlx_embed_take_tile", raw.mlx_embed_take_tile).call;
pub const mlx_gather = Wrap("mlx_gather", raw.mlx_gather).call;
pub const mlx_take = Wrap("mlx_take", raw.mlx_take).call;
pub const mlx_take_along_axis = Wrap("mlx_take_along_axis", raw.mlx_take_along_axis).call;
pub const mlx_put_along_axis = Wrap("mlx_put_along_axis", raw.mlx_put_along_axis).call;
pub const mlx_scatter_add_axis = Wrap("mlx_scatter_add_axis", raw.mlx_scatter_add_axis).call;
pub const f32BitsToOrderKeyMlx = raw.f32BitsToOrderKeyMlx;
pub const floatToSortKey = raw.floatToSortKey;
pub const mlx_argsort_axis = Wrap("mlx_argsort_axis", raw.mlx_argsort_axis).call;
pub const mlx_argpartition_axis = Wrap("mlx_argpartition_axis", raw.mlx_argpartition_axis).call;
pub const mlx_sort_axis = Wrap("mlx_sort_axis", raw.mlx_sort_axis).call;
pub const mlx_topk_axis = Wrap("mlx_topk_axis", raw.mlx_topk_axis).call;
pub const mlx_topk = Wrap("mlx_topk", raw.mlx_topk).call;
pub const mlx_quantize = Wrap("mlx_quantize", raw.mlx_quantize).call;
pub const mlx_dequantize = Wrap("mlx_dequantize", raw.mlx_dequantize).call;
pub const mlx_quantized_matmul = Wrap("mlx_quantized_matmul", raw.mlx_quantized_matmul).call;
pub const mlx_quantized_matmul_global_scale = Wrap("mlx_quantized_matmul_global_scale", raw.mlx_quantized_matmul_global_scale).call;
pub const mlx_matmul = Wrap("mlx_matmul", raw.mlx_matmul).call;
pub const mlx_addmm = Wrap("mlx_addmm", raw.mlx_addmm).call;
pub const mlx_gather_mm = Wrap("mlx_gather_mm", raw.mlx_gather_mm).call;
pub const mlx_gather_qmm = Wrap("mlx_gather_qmm", raw.mlx_gather_qmm).call;
pub const mlx_conv1d = Wrap("mlx_conv1d", raw.mlx_conv1d).call;
pub const StockNormPlan = raw.StockNormPlan;
pub const chooseStockRmsNorm = raw.chooseStockRmsNorm;
pub const chooseStockLayerNorm = raw.chooseStockLayerNorm;
pub const mlx_fast_rms_norm = Wrap("mlx_fast_rms_norm", raw.mlx_fast_rms_norm).call;
pub const mlx_fast_rope = Wrap("mlx_fast_rope", raw.mlx_fast_rope).call;
pub const mlx_fast_rope_dynamic = Wrap("mlx_fast_rope_dynamic", raw.mlx_fast_rope_dynamic).call;
pub const testRunBlockedSdpaD512 = if (builtin.is_test) Wrap("testRunBlockedSdpaD512", raw.testRunBlockedSdpaD512).call else raw.testRunBlockedSdpaD512;
pub const mlx_fast_scaled_dot_product_attention = Wrap("mlx_fast_scaled_dot_product_attention", raw.mlx_fast_scaled_dot_product_attention).call;
pub const mlx_fast_scaled_dot_product_attention_window = Wrap("mlx_fast_scaled_dot_product_attention_window", raw.mlx_fast_scaled_dot_product_attention_window).call;
pub const mlx_random_seed = raw.mlx_random_seed;
pub const mlx_random_key = Wrap("mlx_random_key", raw.mlx_random_key).call;
pub const mlx_random_split = Wrap("mlx_random_split", raw.mlx_random_split).call;
pub const mlx_random_bits = Wrap("mlx_random_bits", raw.mlx_random_bits).call;
pub const mlx_random_uniform = Wrap("mlx_random_uniform", raw.mlx_random_uniform).call;
pub const mlx_random_normal_broadcast = Wrap("mlx_random_normal_broadcast", raw.mlx_random_normal_broadcast).call;
pub const mlx_random_normal = Wrap("mlx_random_normal", raw.mlx_random_normal).call;
pub const mlx_random_randint = Wrap("mlx_random_randint", raw.mlx_random_randint).call;
pub const mlx_random_categorical = Wrap("mlx_random_categorical", raw.mlx_random_categorical).call;
pub const mlx_fast_metal_kernel_new = WrapCheck("mlx_fast_metal_kernel_new", isNullHandle, true, raw.mlx_fast_metal_kernel_new).call;
pub const setFastMetalKernelWriteMask = raw.setFastMetalKernelWriteMask;
pub const setFastMetalKernelMathMode = raw.setFastMetalKernelMathMode;
pub const getFastMetalKernelWriteMask = raw.getFastMetalKernelWriteMask;
pub const getFastMetalKernelDeclaredWriteInputs = raw.getFastMetalKernelDeclaredWriteInputs;
pub const markFastMetalKernelAppliedForTest = raw.markFastMetalKernelAppliedForTest;
pub const mlx_fast_metal_kernel_free = raw.mlx_fast_metal_kernel_free;
pub const mlx_fast_metal_kernel_config_new = WrapCheck("mlx_fast_metal_kernel_config_new", isNullHandle, true, raw.mlx_fast_metal_kernel_config_new).call;
pub const mlx_fast_metal_kernel_config_free = raw.mlx_fast_metal_kernel_config_free;
pub const mlx_fast_metal_kernel_config_set_grid = Wrap("mlx_fast_metal_kernel_config_set_grid", raw.mlx_fast_metal_kernel_config_set_grid).call;
pub const mlx_fast_metal_kernel_config_set_thread_group = Wrap("mlx_fast_metal_kernel_config_set_thread_group", raw.mlx_fast_metal_kernel_config_set_thread_group).call;
pub const mlx_fast_metal_kernel_config_set_init_value = Wrap("mlx_fast_metal_kernel_config_set_init_value", raw.mlx_fast_metal_kernel_config_set_init_value).call;
pub const mlx_fast_metal_kernel_config_set_verbose = Wrap("mlx_fast_metal_kernel_config_set_verbose", raw.mlx_fast_metal_kernel_config_set_verbose).call;
pub const mlx_fast_metal_kernel_config_add_output_arg = Wrap("mlx_fast_metal_kernel_config_add_output_arg", raw.mlx_fast_metal_kernel_config_add_output_arg).call;
pub const mlx_fast_metal_kernel_config_add_template_arg_int = Wrap("mlx_fast_metal_kernel_config_add_template_arg_int", raw.mlx_fast_metal_kernel_config_add_template_arg_int).call;
pub const mlx_fast_metal_kernel_config_add_template_arg_bool = Wrap("mlx_fast_metal_kernel_config_add_template_arg_bool", raw.mlx_fast_metal_kernel_config_add_template_arg_bool).call;
pub const mlx_fast_metal_kernel_config_add_template_arg_dtype = Wrap("mlx_fast_metal_kernel_config_add_template_arg_dtype", raw.mlx_fast_metal_kernel_config_add_template_arg_dtype).call;
pub const mlx_fast_metal_kernel_apply = Wrap("mlx_fast_metal_kernel_apply", raw.mlx_fast_metal_kernel_apply).call;
pub const mlx_array_new_data_managed = WrapCheck("mlx_array_new_data_managed", isNullHandle, true, raw.mlx_array_new_data_managed).call;
pub const mlx_array_dim = raw.mlx_array_dim;
pub const mlx_dtype_size = raw.mlx_dtype_size;
pub const mlx_array_set_data = Wrap("mlx_array_set_data", raw.mlx_array_set_data).call;
pub const mlx_array_new_float32 = WrapCheck("mlx_array_new_float32", isNullHandle, true, raw.mlx_array_new_float32).call;
pub const mlx_array_data_int16 = WrapCheck("mlx_array_data_int16", isNullPtr, false, raw.mlx_array_data_int16).call;
pub const mlx_device_equal = raw.mlx_device_equal;
pub const mlx_device_set = Wrap("mlx_device_set", raw.mlx_device_set).call;
pub const mlx_device_get_index = Wrap("mlx_device_get_index", raw.mlx_device_get_index).call;
pub const mlx_device_count = Wrap("mlx_device_count", raw.mlx_device_count).call;
pub const mlx_array_set_int = Wrap("mlx_array_set_int", raw.mlx_array_set_int).call;
pub const mlx_array_set_bool = Wrap("mlx_array_set_bool", raw.mlx_array_set_bool).call;
pub const mlx_array_set_float = Wrap("mlx_array_set_float", raw.mlx_array_set_float).call;
pub const mlx_array_set_float32 = Wrap("mlx_array_set_float32", raw.mlx_array_set_float32).call;
pub const mlx_array_item_int8 = Wrap("mlx_array_item_int8", raw.mlx_array_item_int8).call;
pub const mlx_array_item_int16 = Wrap("mlx_array_item_int16", raw.mlx_array_item_int16).call;
pub const mlx_array_item_int64 = Wrap("mlx_array_item_int64", raw.mlx_array_item_int64).call;
pub const mlx_array_item_uint8 = Wrap("mlx_array_item_uint8", raw.mlx_array_item_uint8).call;
pub const mlx_array_item_uint16 = Wrap("mlx_array_item_uint16", raw.mlx_array_item_uint16).call;
pub const mlx_array_item_uint32 = Wrap("mlx_array_item_uint32", raw.mlx_array_item_uint32).call;
pub const mlx_array_item_uint64 = Wrap("mlx_array_item_uint64", raw.mlx_array_item_uint64).call;
pub const mlx_array_item_float16 = Wrap("mlx_array_item_float16", raw.mlx_array_item_float16).call;
pub const mlx_array_item_bfloat16 = Wrap("mlx_array_item_bfloat16", raw.mlx_array_item_bfloat16).call;
pub const mlx_fast_metal_kernel_free_c = raw.mlx_fast_metal_kernel_free_c;
pub const mlx_fast_metal_kernel_config_free_c = raw.mlx_fast_metal_kernel_config_free_c;
pub const mlx_get_default_stream = Wrap("mlx_get_default_stream", raw.mlx_get_default_stream).call;
pub const mlx_set_default_stream = Wrap("mlx_set_default_stream", raw.mlx_set_default_stream).call;
pub const mlx_synchronize_default = Wrap("mlx_synchronize_default", raw.mlx_synchronize_default).call;
pub const mlx_metal_is_nax_available = raw.mlx_metal_is_nax_available;
pub const mlx_fast_layer_norm = Wrap("mlx_fast_layer_norm", raw.mlx_fast_layer_norm).call;
pub const mlx_softmax = Wrap("mlx_softmax", raw.mlx_softmax).call;
pub const mlx_softmax_axes = Wrap("mlx_softmax_axes", raw.mlx_softmax_axes).call;
pub const mlx_random_categorical_shape = Wrap("mlx_random_categorical_shape", raw.mlx_random_categorical_shape).call;
pub const mlx_random_categorical_num_samples = Wrap("mlx_random_categorical_num_samples", raw.mlx_random_categorical_num_samples).call;
pub const mlx_to_fp8 = Wrap("mlx_to_fp8", raw.mlx_to_fp8).call;
pub const mlx_from_fp8 = Wrap("mlx_from_fp8", raw.mlx_from_fp8).call;
pub const mlx_fast_gated_delta_update = Wrap("mlx_fast_gated_delta_update", raw.mlx_fast_gated_delta_update).call;
pub const mlx_fast_gated_delta_update_states = Wrap("mlx_fast_gated_delta_update_states", raw.mlx_fast_gated_delta_update_states).call;
pub const mlx_segmented_mm = Wrap("mlx_segmented_mm", raw.mlx_segmented_mm).call;
pub const mlx_block_masked_mm = Wrap("mlx_block_masked_mm", raw.mlx_block_masked_mm).call;
pub const mlx_qqmm = Wrap("mlx_qqmm", raw.mlx_qqmm).call;
pub const mlx_gather_qqmm = Wrap("mlx_gather_qqmm", raw.mlx_gather_qqmm).call;
pub const slice_a_test = raw.slice_a_test;
pub const streamSubmittedEpochForTest = raw.streamSubmittedEpochForTest;
pub const streamHasOpenCbForTest = raw.streamHasOpenCbForTest;
pub const arrayIsLazyForTest = raw.arrayIsLazyForTest;
pub const arrayWritesTerminalForTest = raw.arrayWritesTerminalForTest;
pub const arrayTensorForTest = raw.arrayTensorForTest;
pub const arrayLogicalStridesForTest = raw.arrayLogicalStridesForTest;
pub const arrayIsResidentForTest = raw.arrayIsResidentForTest;
pub const runtimeResidentBytesForTest = raw.runtimeResidentBytesForTest;
pub const runtimeResidencyBudgetForTest = raw.runtimeResidencyBudgetForTest;
pub const runtimeRecommendedWorkingSetForTest = raw.runtimeRecommendedWorkingSetForTest;
pub const runtimeQueueForTest = raw.runtimeQueueForTest;
pub const runtimeDeviceForTest = raw.runtimeDeviceForTest;
pub const clearPoolCacheForTest = raw.clearPoolCacheForTest;
pub const tinyConstSlotIdxForTest = raw.tinyConstSlotIdxForTest;
pub const validateCustomWriteInputsForTest = raw.validateCustomWriteInputsForTest;
pub const isTinyConstSlotInUseForTest = raw.isTinyConstSlotInUseForTest;
pub const acquireRuntimeLeaseNoWaitForTest = raw.acquireRuntimeLeaseNoWaitForTest;
pub const acquireRuntimeLeaseExistingForTest = raw.acquireRuntimeLeaseExistingForTest;
pub const qsAllocUninit = Wrap("qsAllocUninit", raw.qsAllocUninit).call;

// Exports and helpers of the stock-kernel port (#1369).
pub const stock_gather_qmm = raw.stock_gather_qmm;
pub const stock_matmul_ext = raw.stock_matmul_ext;
pub const random_ext = raw.random_ext;
pub const ops_compositions = raw.ops_compositions;
pub const linalg = raw.linalg;
pub const stock_fft = raw.stock_fft;
pub const stock_slicing = raw.stock_slicing;
pub const mlx_fft_norm = raw.mlx_fft_norm;
pub const mlx_fft_fftn = Wrap("mlx_fft_fftn", raw.mlx_fft_fftn).call;
pub const mlx_fft_ifftn = Wrap("mlx_fft_ifftn", raw.mlx_fft_ifftn).call;
pub const mlx_fft_rfftn = Wrap("mlx_fft_rfftn", raw.mlx_fft_rfftn).call;
pub const mlx_fft_irfftn = Wrap("mlx_fft_irfftn", raw.mlx_fft_irfftn).call;
pub const mlx_random_multivariate_normal = Wrap("mlx_random_multivariate_normal", raw.mlx_random_multivariate_normal).call;
pub const mlx_linalg_cholesky = Wrap("mlx_linalg_cholesky", raw.mlx_linalg_cholesky).call;
pub const mlx_linalg_cholesky_inv = Wrap("mlx_linalg_cholesky_inv", raw.mlx_linalg_cholesky_inv).call;
pub const mlx_linalg_cross = Wrap("mlx_linalg_cross", raw.mlx_linalg_cross).call;
pub const mlx_linalg_det = Wrap("mlx_linalg_det", raw.mlx_linalg_det).call;
pub const mlx_linalg_eig = Wrap("mlx_linalg_eig", raw.mlx_linalg_eig).call;
pub const mlx_linalg_eigh = Wrap("mlx_linalg_eigh", raw.mlx_linalg_eigh).call;
pub const mlx_linalg_eigvals = Wrap("mlx_linalg_eigvals", raw.mlx_linalg_eigvals).call;
pub const mlx_linalg_eigvalsh = Wrap("mlx_linalg_eigvalsh", raw.mlx_linalg_eigvalsh).call;
pub const mlx_linalg_inv = Wrap("mlx_linalg_inv", raw.mlx_linalg_inv).call;
pub const mlx_linalg_lu = Wrap("mlx_linalg_lu", raw.mlx_linalg_lu).call;
pub const mlx_linalg_lu_factor = Wrap("mlx_linalg_lu_factor", raw.mlx_linalg_lu_factor).call;
pub const mlx_linalg_norm = Wrap("mlx_linalg_norm", raw.mlx_linalg_norm).call;
pub const mlx_linalg_norm_l2 = Wrap("mlx_linalg_norm_l2", raw.mlx_linalg_norm_l2).call;
pub const mlx_linalg_norm_matrix = Wrap("mlx_linalg_norm_matrix", raw.mlx_linalg_norm_matrix).call;
pub const mlx_linalg_pinv = Wrap("mlx_linalg_pinv", raw.mlx_linalg_pinv).call;
pub const mlx_linalg_qr = Wrap("mlx_linalg_qr", raw.mlx_linalg_qr).call;
pub const mlx_linalg_slogdet = Wrap("mlx_linalg_slogdet", raw.mlx_linalg_slogdet).call;
pub const mlx_linalg_solve = Wrap("mlx_linalg_solve", raw.mlx_linalg_solve).call;
pub const mlx_linalg_solve_triangular = Wrap("mlx_linalg_solve_triangular", raw.mlx_linalg_solve_triangular).call;
pub const mlx_linalg_svd = Wrap("mlx_linalg_svd", raw.mlx_linalg_svd).call;
pub const mlx_linalg_tri_inv = Wrap("mlx_linalg_tri_inv", raw.mlx_linalg_tri_inv).call;
pub const mlx_allclose = Wrap("mlx_allclose", raw.mlx_allclose).call;
pub const mlx_bartlett = Wrap("mlx_bartlett", raw.mlx_bartlett).call;
pub const mlx_blackman = Wrap("mlx_blackman", raw.mlx_blackman).call;
pub const mlx_concatenate = Wrap("mlx_concatenate", raw.mlx_concatenate).call;
pub const mlx_count_nonzero = Wrap("mlx_count_nonzero", raw.mlx_count_nonzero).call;
pub const mlx_count_nonzero_axes = Wrap("mlx_count_nonzero_axes", raw.mlx_count_nonzero_axes).call;
pub const mlx_count_nonzero_axis = Wrap("mlx_count_nonzero_axis", raw.mlx_count_nonzero_axis).call;
pub const mlx_einsum = Wrap("mlx_einsum", raw.mlx_einsum).call;
pub const mlx_full_like = Wrap("mlx_full_like", raw.mlx_full_like).call;
pub const mlx_hamming = Wrap("mlx_hamming", raw.mlx_hamming).call;
pub const mlx_hanning = Wrap("mlx_hanning", raw.mlx_hanning).call;
pub const mlx_identity = Wrap("mlx_identity", raw.mlx_identity).call;
pub const mlx_inner = Wrap("mlx_inner", raw.mlx_inner).call;
pub const mlx_isclose = Wrap("mlx_isclose", raw.mlx_isclose).call;
pub const mlx_kron = Wrap("mlx_kron", raw.mlx_kron).call;
pub const mlx_number_of_elements = Wrap("mlx_number_of_elements", raw.mlx_number_of_elements).call;
pub const mlx_pad_symmetric = Wrap("mlx_pad_symmetric", raw.mlx_pad_symmetric).call;
pub const mlx_stack = Wrap("mlx_stack", raw.mlx_stack).call;
pub const mlx_tensordot = Wrap("mlx_tensordot", raw.mlx_tensordot).call;
pub const mlx_tensordot_axis = Wrap("mlx_tensordot_axis", raw.mlx_tensordot_axis).call;
pub const mlx_unique = Wrap("mlx_unique", raw.mlx_unique).call;
pub const mlx_unstack = Wrap("mlx_unstack", raw.mlx_unstack).call;
pub const mlx_unstack_axis = Wrap("mlx_unstack_axis", raw.mlx_unstack_axis).call;
pub const mlx_vecdot = Wrap("mlx_vecdot", raw.mlx_vecdot).call;
pub const stock_kernel = raw.stock_kernel;
pub const stock_ternary = raw.stock_ternary;
pub const stock_arange = raw.stock_arange;
pub const stock_logsumexp = raw.stock_logsumexp;
pub const stock_random = raw.stock_random;
pub const stock_searchsorted = raw.stock_searchsorted;
pub const stock_binary_two = raw.stock_binary_two;
pub const stock_cross_entropy = raw.stock_cross_entropy;
pub const fusion_match = raw.fusion_match;
pub const compileInBackground = raw.compileInBackground;
pub const inBackground = raw.inBackground;
pub const stock_scan = raw.stock_scan;
pub const stock_conv = raw.stock_conv;
pub const stock_hadamard = raw.stock_hadamard;
pub const stock_unary = raw.stock_unary;
pub const stock_indexing = raw.stock_indexing;
pub const stock_gated_delta = raw.stock_gated_delta;
pub const stock_sdpa_blocked = raw.stock_sdpa_blocked;
pub const stock_qqmm = raw.stock_qqmm;
pub const mlx_fast_cuda_kernel = raw.mlx_fast_cuda_kernel;
pub const mlx_fast_cuda_kernel_config = raw.mlx_fast_cuda_kernel_config;
pub const mlx_io_reader = raw.mlx_io_reader;
pub const mlx_io_writer = raw.mlx_io_writer;
pub const mlx_io_gguf = raw.mlx_io_gguf;
pub const mlx_io_vtable = raw.mlx_io_vtable;
pub const RandomSequence = raw.RandomSequence;
pub const LayoutFlags = raw.LayoutFlags;
pub const TensorLayout = raw.TensorLayout;
pub const LogicalMeta = raw.LogicalMeta;
pub const LogicalBox = raw.LogicalBox;
pub const ContiguityCheck = raw.ContiguityCheck;
pub const checkContiguityLayout = raw.checkContiguityLayout;
pub const isCpuStream = raw.isCpuStream;
pub const makeComplexOrLogicalViewWithOffset = raw.makeComplexOrLogicalViewWithOffset;
pub const logicalBoxFromArrPub = raw.logicalBoxFromArrPub;
pub const assignLogicalResultPub = raw.assignLogicalResultPub;
pub const arrFromLogicalPub = raw.arrFromLogicalPub;
pub const allocGpuComplex64BoxWithLayout = raw.allocGpuComplex64BoxWithLayout;
pub const allocGpuComplex64Box = raw.allocGpuComplex64Box;
pub const allocHostComplex64BoxPub = raw.allocHostComplex64BoxPub;
pub const allocGpuDeviceBoxWithLayout = raw.allocGpuDeviceBoxWithLayout;
pub const ensureGpuComplex64Box = raw.ensureGpuComplex64Box;
pub const makeHostComplex64Array = raw.makeHostComplex64Array;
pub const encodeComplexOp = raw.encodeComplexOp;
pub const mlx_device_info_get_keys = Wrap("mlx_device_info_get_keys", raw.mlx_device_info_get_keys).call;
pub const mlx_stream_new_thread_unsafe = raw.mlx_stream_new_thread_unsafe;
pub const mlx_synchronize_thread_local = Wrap("mlx_synchronize_thread_local", raw.mlx_synchronize_thread_local).call;
pub const mlx_stream_get_index = Wrap("mlx_stream_get_index", raw.mlx_stream_get_index).call;
pub const mlx_device_tostring = Wrap("mlx_device_tostring", raw.mlx_device_tostring).call;
pub const mlx_stream_tostring = Wrap("mlx_stream_tostring", raw.mlx_stream_tostring).call;
pub const mlx_cuda_is_available = Wrap("mlx_cuda_is_available", raw.mlx_cuda_is_available).call;
pub const mlx_cuda_get_arch_list = Wrap("mlx_cuda_get_arch_list", raw.mlx_cuda_get_arch_list).call;
pub const mlx_fast_cuda_kernel_new = WrapCheck("mlx_fast_cuda_kernel_new", isNullHandle, false, raw.mlx_fast_cuda_kernel_new).call;
pub const mlx_fast_cuda_kernel_free = raw.mlx_fast_cuda_kernel_free;
pub const mlx_fast_cuda_kernel_apply = Wrap("mlx_fast_cuda_kernel_apply", raw.mlx_fast_cuda_kernel_apply).call;
pub const mlx_fast_cuda_kernel_config_new = WrapCheck("mlx_fast_cuda_kernel_config_new", isNullHandle, true, raw.mlx_fast_cuda_kernel_config_new).call;
pub const mlx_fast_cuda_kernel_config_free = raw.mlx_fast_cuda_kernel_config_free;
pub const mlx_fast_cuda_kernel_config_set_grid = Wrap("mlx_fast_cuda_kernel_config_set_grid", raw.mlx_fast_cuda_kernel_config_set_grid).call;
pub const mlx_fast_cuda_kernel_config_set_thread_group = Wrap("mlx_fast_cuda_kernel_config_set_thread_group", raw.mlx_fast_cuda_kernel_config_set_thread_group).call;
pub const mlx_fast_cuda_kernel_config_set_init_value = Wrap("mlx_fast_cuda_kernel_config_set_init_value", raw.mlx_fast_cuda_kernel_config_set_init_value).call;
pub const mlx_fast_cuda_kernel_config_set_verbose = Wrap("mlx_fast_cuda_kernel_config_set_verbose", raw.mlx_fast_cuda_kernel_config_set_verbose).call;
pub const mlx_fast_cuda_kernel_config_add_output_arg = Wrap("mlx_fast_cuda_kernel_config_add_output_arg", raw.mlx_fast_cuda_kernel_config_add_output_arg).call;
pub const mlx_fast_cuda_kernel_config_add_template_arg_int = Wrap("mlx_fast_cuda_kernel_config_add_template_arg_int", raw.mlx_fast_cuda_kernel_config_add_template_arg_int).call;
pub const mlx_fast_cuda_kernel_config_add_template_arg_bool = Wrap("mlx_fast_cuda_kernel_config_add_template_arg_bool", raw.mlx_fast_cuda_kernel_config_add_template_arg_bool).call;
pub const mlx_fast_cuda_kernel_config_add_template_arg_dtype = Wrap("mlx_fast_cuda_kernel_config_add_template_arg_dtype", raw.mlx_fast_cuda_kernel_config_add_template_arg_dtype).call;
pub const mlx_get_memory_limit = Wrap("mlx_get_memory_limit", raw.mlx_get_memory_limit).call;
pub const mlx_get_array_buffer_size = Wrap("mlx_get_array_buffer_size", raw.mlx_get_array_buffer_size).call;
pub const mlx_vector_array_set = Wrap("mlx_vector_array_set", raw.mlx_vector_array_set).call;
pub const mlx_vector_string_size = raw.mlx_vector_string_size;
pub const mlx_vector_string_get = Wrap("mlx_vector_string_get", raw.mlx_vector_string_get).call;
pub const mlx_io_reader_new = WrapCheck("mlx_io_reader_new", isNullHandle, true, raw.mlx_io_reader_new).call;
pub const mlx_io_reader_free = raw.mlx_io_reader_free;
pub const mlx_io_writer_new = WrapCheck("mlx_io_writer_new", isNullHandle, true, raw.mlx_io_writer_new).call;
pub const mlx_io_writer_free = raw.mlx_io_writer_free;
pub const mlx_io_gguf_new = WrapCheck("mlx_io_gguf_new", isNullHandle, true, raw.mlx_io_gguf_new).call;
pub const mlx_io_gguf_free = raw.mlx_io_gguf_free;
pub const mlx_io_gguf_get_keys = Wrap("mlx_io_gguf_get_keys", raw.mlx_io_gguf_get_keys).call;
pub const mlx_io_gguf_get_array = WrapCheck("mlx_io_gguf_get_array", isGgufErr, true, raw.mlx_io_gguf_get_array).call;
pub const mlx_io_gguf_get_metadata_array = WrapCheck("mlx_io_gguf_get_metadata_array", isGgufErr, true, raw.mlx_io_gguf_get_metadata_array).call;
pub const mlx_io_gguf_get_metadata_string = WrapCheck("mlx_io_gguf_get_metadata_string", isGgufErr, true, raw.mlx_io_gguf_get_metadata_string).call;
pub const mlx_io_gguf_get_metadata_vector_string = WrapCheck("mlx_io_gguf_get_metadata_vector_string", isGgufErr, true, raw.mlx_io_gguf_get_metadata_vector_string).call;
pub const mlx_io_gguf_has_metadata_array = WrapCheck("mlx_io_gguf_has_metadata_array", isGgufErr, true, raw.mlx_io_gguf_has_metadata_array).call;
pub const mlx_io_gguf_has_metadata_string = WrapCheck("mlx_io_gguf_has_metadata_string", isGgufErr, true, raw.mlx_io_gguf_has_metadata_string).call;
pub const mlx_io_gguf_has_metadata_vector_string = WrapCheck("mlx_io_gguf_has_metadata_vector_string", isGgufErr, true, raw.mlx_io_gguf_has_metadata_vector_string).call;
pub const mlx_io_gguf_set_array = Wrap("mlx_io_gguf_set_array", raw.mlx_io_gguf_set_array).call;
pub const mlx_io_gguf_set_metadata_array = Wrap("mlx_io_gguf_set_metadata_array", raw.mlx_io_gguf_set_metadata_array).call;
pub const mlx_io_gguf_set_metadata_string = Wrap("mlx_io_gguf_set_metadata_string", raw.mlx_io_gguf_set_metadata_string).call;
pub const mlx_io_gguf_set_metadata_vector_string = Wrap("mlx_io_gguf_set_metadata_vector_string", raw.mlx_io_gguf_set_metadata_vector_string).call;
pub const mlx_load_gguf = Wrap("mlx_load_gguf", raw.mlx_load_gguf).call;
pub const ggufMetadataKeys = Wrap("ggufMetadataKeys", raw.ggufMetadataKeys).call;
pub const mlx_save = Wrap("mlx_save", raw.mlx_save).call;
pub const mlx_save_writer = Wrap("mlx_save_writer", raw.mlx_save_writer).call;
pub const mlx_save_safetensors_writer = Wrap("mlx_save_safetensors_writer", raw.mlx_save_safetensors_writer).call;
pub const mlx_load_safetensors_reader = Wrap("mlx_load_safetensors_reader", raw.mlx_load_safetensors_reader).call;
pub const mlx_load_reader = Wrap("mlx_load_reader", raw.mlx_load_reader).call;
pub const mlx_slice_dynamic = Wrap("mlx_slice_dynamic", raw.mlx_slice_dynamic).call;
pub const mlx_matrix_transpose = Wrap("mlx_matrix_transpose", raw.mlx_matrix_transpose).call;
pub const mlx_atleast_1d = Wrap("mlx_atleast_1d", raw.mlx_atleast_1d).call;
pub const mlx_atleast_2d = Wrap("mlx_atleast_2d", raw.mlx_atleast_2d).call;
pub const mlx_atleast_3d = Wrap("mlx_atleast_3d", raw.mlx_atleast_3d).call;
pub const mlx_flip_axes = Wrap("mlx_flip_axes", raw.mlx_flip_axes).call;
pub const mlx_flip_axis = Wrap("mlx_flip_axis", raw.mlx_flip_axis).call;
pub const mlx_flip = Wrap("mlx_flip", raw.mlx_flip).call;
pub const mlx_diff = Wrap("mlx_diff", raw.mlx_diff).call;
pub const mlx_median_axis = Wrap("mlx_median_axis", raw.mlx_median_axis).call;
pub const mlx_median = Wrap("mlx_median", raw.mlx_median).call;
pub const mlx_tri = Wrap("mlx_tri", raw.mlx_tri).call;
pub const mlx_diagonal = Wrap("mlx_diagonal", raw.mlx_diagonal).call;
pub const mlx_diag = Wrap("mlx_diag", raw.mlx_diag).call;
pub const mlx_trace_axes = Wrap("mlx_trace_axes", raw.mlx_trace_axes).call;
pub const mlx_trace = Wrap("mlx_trace", raw.mlx_trace).call;
pub const mlx_isposinf = Wrap("mlx_isposinf", raw.mlx_isposinf).call;
pub const mlx_isneginf = Wrap("mlx_isneginf", raw.mlx_isneginf).call;
pub const mlx_isinf = Wrap("mlx_isinf", raw.mlx_isinf).call;
pub const mlx_nan_to_num = Wrap("mlx_nan_to_num", raw.mlx_nan_to_num).call;
pub const mlx_tan = Wrap("mlx_tan", raw.mlx_tan).call;
pub const mlx_arcsin = Wrap("mlx_arcsin", raw.mlx_arcsin).call;
pub const mlx_arccos = Wrap("mlx_arccos", raw.mlx_arccos).call;
pub const mlx_arctan = Wrap("mlx_arctan", raw.mlx_arctan).call;
pub const mlx_sinh = Wrap("mlx_sinh", raw.mlx_sinh).call;
pub const mlx_cosh = Wrap("mlx_cosh", raw.mlx_cosh).call;
pub const mlx_arcsinh = Wrap("mlx_arcsinh", raw.mlx_arcsinh).call;
pub const mlx_arccosh = Wrap("mlx_arccosh", raw.mlx_arccosh).call;
pub const mlx_arctanh = Wrap("mlx_arctanh", raw.mlx_arctanh).call;
pub const mlx_log10 = Wrap("mlx_log10", raw.mlx_log10).call;
pub const mlx_reciprocal = Wrap("mlx_reciprocal", raw.mlx_reciprocal).call;
pub const mlx_degrees = Wrap("mlx_degrees", raw.mlx_degrees).call;
pub const mlx_radians = Wrap("mlx_radians", raw.mlx_radians).call;
pub const mlx_trunc = Wrap("mlx_trunc", raw.mlx_trunc).call;
pub const mlx_positive = Wrap("mlx_positive", raw.mlx_positive).call;
pub const mlx_conjugate = Wrap("mlx_conjugate", raw.mlx_conjugate).call;
pub const mlx_real = Wrap("mlx_real", raw.mlx_real).call;
pub const mlx_imag = Wrap("mlx_imag", raw.mlx_imag).call;
pub const mlx_arctan2 = Wrap("mlx_arctan2", raw.mlx_arctan2).call;
pub const mlx_logical_xor = Wrap("mlx_logical_xor", raw.mlx_logical_xor).call;
pub const mlx_argmin_axis = Wrap("mlx_argmin_axis", raw.mlx_argmin_axis).call;
pub const mlx_argmin = Wrap("mlx_argmin", raw.mlx_argmin).call;
pub const mlx_cummax = Wrap("mlx_cummax", raw.mlx_cummax).call;
pub const mlx_cummin_axis = Wrap("mlx_cummin_axis", raw.mlx_cummin_axis).call;
pub const mlx_cummin = Wrap("mlx_cummin", raw.mlx_cummin).call;
pub const mlx_logcumsumexp_axis = Wrap("mlx_logcumsumexp_axis", raw.mlx_logcumsumexp_axis).call;
pub const mlx_logcumsumexp = Wrap("mlx_logcumsumexp", raw.mlx_logcumsumexp).call;
pub const mlx_scatter = Wrap("mlx_scatter", raw.mlx_scatter).call;
pub const mlx_scatter_add = Wrap("mlx_scatter_add", raw.mlx_scatter_add).call;
pub const mlx_scatter_max = Wrap("mlx_scatter_max", raw.mlx_scatter_max).call;
pub const mlx_scatter_min = Wrap("mlx_scatter_min", raw.mlx_scatter_min).call;
pub const mlx_scatter_prod = Wrap("mlx_scatter_prod", raw.mlx_scatter_prod).call;
pub const mlx_masked_scatter = Wrap("mlx_masked_scatter", raw.mlx_masked_scatter).call;
pub const mlx_partition_axis = Wrap("mlx_partition_axis", raw.mlx_partition_axis).call;
pub const mlx_sort = Wrap("mlx_sort", raw.mlx_sort).call;
pub const mlx_argsort = Wrap("mlx_argsort", raw.mlx_argsort).call;
pub const mlx_partition = Wrap("mlx_partition", raw.mlx_partition).call;
pub const mlx_argpartition = Wrap("mlx_argpartition", raw.mlx_argpartition).call;
pub const mlx_conv2d = Wrap("mlx_conv2d", raw.mlx_conv2d).call;
pub const mlx_conv3d = Wrap("mlx_conv3d", raw.mlx_conv3d).call;
pub const mlx_conv_general = Wrap("mlx_conv_general", raw.mlx_conv_general).call;
pub const mlx_conv_transpose1d = Wrap("mlx_conv_transpose1d", raw.mlx_conv_transpose1d).call;
pub const mlx_conv_transpose2d = Wrap("mlx_conv_transpose2d", raw.mlx_conv_transpose2d).call;
pub const mlx_conv_transpose3d = Wrap("mlx_conv_transpose3d", raw.mlx_conv_transpose3d).call;
pub const mlx_hadamard_transform = Wrap("mlx_hadamard_transform", raw.mlx_hadamard_transform).call;
pub const mlx_fft_fftshift = Wrap("mlx_fft_fftshift", raw.mlx_fft_fftshift).call;
pub const mlx_fft_ifftshift = Wrap("mlx_fft_ifftshift", raw.mlx_fft_ifftshift).call;
pub const mlx_fft_fftfreq = Wrap("mlx_fft_fftfreq", raw.mlx_fft_fftfreq).call;
pub const mlx_fft_rfftfreq = Wrap("mlx_fft_rfftfreq", raw.mlx_fft_rfftfreq).call;
pub const mlx_random_bernoulli = Wrap("mlx_random_bernoulli", raw.mlx_random_bernoulli).call;
pub const mlx_random_truncated_normal = Wrap("mlx_random_truncated_normal", raw.mlx_random_truncated_normal).call;
pub const mlx_random_gumbel = Wrap("mlx_random_gumbel", raw.mlx_random_gumbel).call;
pub const mlx_random_laplace = Wrap("mlx_random_laplace", raw.mlx_random_laplace).call;
pub const mlx_random_permutation_arange = Wrap("mlx_random_permutation_arange", raw.mlx_random_permutation_arange).call;
pub const mlx_random_permutation = Wrap("mlx_random_permutation", raw.mlx_random_permutation).call;
pub const mlx_searchsorted = Wrap("mlx_searchsorted", raw.mlx_searchsorted).call;
pub const mlx_divmod = Wrap("mlx_divmod", raw.mlx_divmod).call;
pub const mlx_fast_cross_entropy = Wrap("mlx_fast_cross_entropy", raw.mlx_fast_cross_entropy).call;
pub const mlx_metal_set_metallib_path = Wrap("mlx_metal_set_metallib_path", raw.mlx_metal_set_metallib_path).call;
pub const mlx_metal_start_capture = Wrap("mlx_metal_start_capture", raw.mlx_metal_start_capture).call;
pub const mlx_metal_stop_capture = Wrap("mlx_metal_stop_capture", raw.mlx_metal_stop_capture).call;
pub const testRunGatedDeltaNonNax = if (builtin.is_test) Wrap("testRunGatedDeltaNonNax", raw.testRunGatedDeltaNonNax).call else raw.testRunGatedDeltaNonNax;

const infallible_cint_decls = [_][]const u8{
    "mlx_fast_cuda_kernel_free",
    "mlx_io_gguf_free",
    "mlx_io_reader_free",
    "mlx_io_writer_free",
    "_mlx_array_is_available",
    "_mlx_array_is_row_contiguous",
    "mlx_array_dim",
    "mlx_array_free",
    "mlx_clear_cache",
    "mlx_clear_streams",
    "mlx_closure_free",
    "mlx_device_free",
    "mlx_device_get_type",
    "mlx_device_info_free",
    "mlx_fast_metal_kernel_config_free",
    "mlx_fast_metal_kernel_free",
    "mlx_get_active_memory",
    "mlx_get_cache_memory",
    "mlx_get_default_device",
    "mlx_get_peak_memory",
    "mlx_map_string_to_array_free",
    "mlx_map_string_to_array_iterator_free",
    "mlx_map_string_to_string_free",
    "mlx_map_string_to_string_iterator_free",
    "mlx_metal_is_nax_available",
    "mlx_random_seed",
    "mlx_reset_peak_memory",
    "mlx_stream_free",
    "mlx_stream_get_device",
    "mlx_stream_set",
    "mlx_stream_thread_local_free",
    "mlx_stream_thread_local_set",
    "mlx_string_free",
    "mlx_vector_array_free",
    "mlx_vector_string_free",
    "mlx_version",
};

const infallible_handle_decls = [_][]const u8{
    "arrFromLogicalPub",
    "gpuStream",
    "mlx_default_cpu_stream_new",
    "mlx_default_gpu_stream_new",
    "mlx_device_new",
    "mlx_device_new_type",
    "mlx_stream_new",
    "mlx_stream_new_device",
    "mlx_stream_new_thread_unsafe",
    "mlx_stream_thread_local_new",
};

const infallible_opt_ptr_decls = [_][]const u8{
    "arrayDataReadOnly",
    "arrayStridesIfAvailable",
    "beginSession",
    "currentSession",
    "logicalBoxFromArrPub",
    "takeError",
};

const non_api_error_union_decls = [_][]const u8{
    "allocGpuComplex64Box",
    "allocGpuComplex64BoxWithLayout",
    "allocGpuDeviceBoxWithLayout",
    "allocHostComplex64BoxPub",
    "asTensor",
    "check",
    "checkBinaryOpDType",
    "chooseStockLayerNorm",
    "chooseStockRmsNorm",
    "copyIntoWindow",
    "createArenaInActiveContext",
    "createSharedEventForTest",
    "effectiveCompileEnabled",
    "effectiveEnableInt8Qmm",
    "effectiveEnableTf32",
    "elemBundle",
    "elemBundleForTest",
    "encodeComplexOp",
    "ensureGpuComplex64Box",
    "fromArenaTensor",
    "getContext",
    "getElemPsoForTest",
    "getFastMetalKernelDeclaredWriteInputs",
    "getFastMetalKernelWriteMask",
    "hostViewOf",
    "hostViewWithLayout",
    "initBackend",
    "kvAllocStats",
    "makeComplexOrLogicalViewWithOffset",
    "makeHostComplex64Array",
    "markFastMetalKernelAppliedForTest",
    "qs_mlx_prewarm_pool",
    "qs_mlx_set_stream_cb_dispatches",
    "setFastMetalKernelMathMode",
    "setFastMetalKernelWriteMask",
    "shutdownWithGlobalRegistry",
    "toQsDType",
    "validateCustomWriteInputsForTest",
    "wrapBorrowedTensor",
};

const internal_helper_decls = [_][]const u8{
    "ErrFrame",
    "clearRecoveredError",
    "compile_host",
    "waiting_host",
    "Lineage",
    "CompiledContiguity",
    "failDeviceBox",
    "failErr",
    "failErrFmt",
    "failOp",
    "failOpErr",
    "failOpInner",
    "failShapeDim",
    "runApiCInt",
    "runApiCheck",
    "runApiErrorUnion",
};

const test_only_cint_decls = [_][]const u8{
    "testRunBlockedSdpaD512",
    "testRunGatedDeltaNonNax",
};

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, name)) return true;
    }
    return false;
}

fn isHandleStruct(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => @hasField(T, "ctx") and @FieldType(T, "ctx") == ?*anyopaque,
        else => false,
    };
}

fn isOptionalPtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .optional => |opt| @typeInfo(opt.child) == .pointer,
        else => false,
    };
}

comptime {
    @setEvalBranchQuota(500000);
    const raw_decls = @typeInfo(raw).@"struct".decl_names;
    for (infallible_cint_decls) |name| if (!inList(raw_decls, name)) @compileError("stale infallible_cint_decls entry: " ++ name);
    for (infallible_handle_decls) |name| if (!inList(raw_decls, name)) @compileError("stale infallible_handle_decls entry: " ++ name);
    for (infallible_opt_ptr_decls) |name| if (!inList(raw_decls, name)) @compileError("stale infallible_opt_ptr_decls entry: " ++ name);
    for (non_api_error_union_decls) |name| if (!inList(raw_decls, name)) @compileError("stale non_api_error_union_decls entry: " ++ name);

    for (raw_decls) |dname| {
        if (inList(&internal_helper_decls, dname)) continue;
        if (!@hasDecl(@This(), dname)) {
            @compileError("packages/quickmlx/src/api.zig missing re-export for raw." ++ dname);
        }
        switch (@typeInfo(@TypeOf(@field(raw, dname)))) {
            .@"fn" => |finfo| {
                const R = finfo.return_type orelse continue;
                const must_wrap =
                    (R == c_int and !inList(&infallible_cint_decls, dname) and (builtin.is_test or !inList(&test_only_cint_decls, dname))) or
                    (isHandleStruct(R) and !inList(&infallible_handle_decls, dname)) or
                    (isOptionalPtr(R) and !inList(&infallible_opt_ptr_decls, dname)) or
                    (@typeInfo(R) == .error_union and !inList(&non_api_error_union_decls, dname));
                if (must_wrap and &@field(@This(), dname) == &@field(raw, dname)) {
                    @compileError("fallible export raw." ++ dname ++ " must be wrapped via Wrap/WrapCheck/WrapErrorUnion in api.zig");
                }
            },
            else => {},
        }
    }
}
