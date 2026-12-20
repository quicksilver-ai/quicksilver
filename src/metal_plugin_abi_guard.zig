// SPDX-License-Identifier: Apache-2.0
//! Headless Metal backend plugin ABI guard (`zig build metal-plugin-abi-guard`).
//!
//! Loads a built `libquickmetal.dylib` through the HEAD host's `backend.registry.loadBackendPlugin`
//! without creating any Metal device or running GPU work, so it runs safely on headless macOS CI.
//!
//! Usage:
//!   metal-plugin-abi-guard <plugin-path>
//!   metal-plugin-abi-guard --expect-abi-mismatch <plugin-path>

const std = @import("std");
const qs = @import("quicksilver");

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);

    var expect_abi_mismatch = false;
    var end_of_flags = false;
    var path_arg: ?[]const u8 = null;
    for (args[1..]) |arg| {
        if (!end_of_flags and std.mem.eql(u8, arg, "--")) {
            end_of_flags = true;
        } else if (!end_of_flags and std.mem.eql(u8, arg, "--expect-abi-mismatch")) {
            expect_abi_mismatch = true;
        } else if (!end_of_flags and std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("metal-plugin-abi-guard: unknown option '{s}'\n", .{arg});
            std.debug.print("usage: metal-plugin-abi-guard [--expect-abi-mismatch] [--] <plugin-path>\n", .{});
            std.process.exit(2);
        } else if (path_arg == null) {
            path_arg = arg;
        } else {
            std.debug.print("metal-plugin-abi-guard: unexpected argument '{s}'\n", .{arg});
            std.process.exit(2);
        }
    }
    const plugin_path = path_arg orelse {
        std.debug.print("usage: metal-plugin-abi-guard [--expect-abi-mismatch] [--] <plugin-path>\n", .{});
        std.process.exit(2);
    };

    const plugin_path_z = try alloc.dupeSentinel(u8, plugin_path, 0);
    defer alloc.free(plugin_path_z);

    const res = qs.backend.registry.loadBackendPlugin(plugin_path_z);
    if (expect_abi_mismatch) {
        if (res) |_| {
            std.debug.print("metal-plugin-abi-guard: FAIL expected PluginAbiMismatch for '{s}', but plugin loaded\n", .{plugin_path});
            std.process.exit(1);
        } else |err| {
            const detail = qs.backend.registry.lastLoadError();
            if (err == error.PluginAbiMismatch) {
                if (detail.len > 0) {
                    std.debug.print("metal-plugin-abi-guard: PASS refused '{s}' with PluginAbiMismatch ({s})\n", .{ plugin_path, detail });
                } else {
                    std.debug.print("metal-plugin-abi-guard: PASS refused '{s}' with PluginAbiMismatch\n", .{plugin_path});
                }
                return;
            }
            if (detail.len > 0) {
                std.debug.print("metal-plugin-abi-guard: FAIL expected PluginAbiMismatch for '{s}', got {s} ({s})\n", .{ plugin_path, @errorName(err), detail });
            } else {
                std.debug.print("metal-plugin-abi-guard: FAIL expected PluginAbiMismatch for '{s}', got {s}\n", .{ plugin_path, @errorName(err) });
            }
            std.process.exit(1);
        }
    }

    const kind = res catch |err| {
        const detail = qs.backend.registry.lastLoadError();
        if (detail.len > 0) {
            std.debug.print("metal-plugin-abi-guard: FAIL loading '{s}': {s} ({s})\n", .{ plugin_path, @errorName(err), detail });
        } else {
            std.debug.print("metal-plugin-abi-guard: FAIL loading '{s}': {s}\n", .{ plugin_path, @errorName(err) });
        }
        std.process.exit(1);
    };
    if (kind != .metal) {
        std.debug.print("metal-plugin-abi-guard: FAIL expected metal backend kind, got {s}\n", .{@tagName(kind)});
        std.process.exit(1);
    }
    if (!qs.backend.registry.isDynamicallyLoaded(.metal)) {
        std.debug.print("metal-plugin-abi-guard: FAIL metal plugin loaded but not registered\n", .{});
        std.process.exit(1);
    }
    const name = qs.backend.registry.loadedBackendName(.metal) orelse "unknown";
    std.debug.print(
        "metal-plugin-abi-guard: PASS loaded metal plugin name='{s}' host_abi={d}\n",
        .{ name, qs.backend.registry.QS_BACKEND_ABI_VERSION },
    );
}
