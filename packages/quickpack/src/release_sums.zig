// SPDX-License-Identifier: Apache-2.0
//! Single owner of deterministic `SHA256SUMS` formatting and OpenSSL PEM
//! `SHA256SUMS.sig` signing/verification for official Quicksilver releases
//! (shared by `qpk publish` in `publish_release.zig` and `qpk-release-sums`
//! for prebuilt MLX wheels).

const std = @import("std");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const SumEntry = struct {
    name: []const u8,
    sha256: [64]u8,
};

pub const PemSignError = error{
    OutOfMemory,
    ToolNotFound,
    SignFailed,
    VerifyFailed,
};

/// Formats entries into canonical byte-order-sorted `SHA256SUMS` lines
/// (`<64-hex>  <name>\n`).
pub fn formatSha256SumsEntriesAlloc(a: Allocator, entries: []const SumEntry) Allocator.Error![]u8 {
    const order = try a.alloc(usize, entries.len);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, entries, struct {
        fn lessThan(items: []const SumEntry, i: usize, j: usize) bool {
            return std.mem.order(u8, items[i].name, items[j].name) == .lt;
        }
    }.lessThan);

    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;
    for (order) |idx| {
        const entry = entries[idx];
        w.print("{s}  {s}\n", .{ entry.sha256, entry.name }) catch return error.OutOfMemory;
    }
    return aw.toOwnedSlice();
}

/// Signs `sums_path` with OpenSSL SHA-256 PEM private key `key_path` into
/// `sig_path` and, when `release_pem_path` is provided, immediately verifies
/// `sig_path` against `release_pem_path`.
pub fn signAndVerifyPemSums(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    sums_path: []const u8,
    sig_path: []const u8,
    release_pem_path: ?[]const u8,
    tool_env: tools.EnvLookup,
) PemSignError!void {
    var sign_res = tools.run(a, io, .openssl_sign, .{
        .tool_args = &.{ "dgst", "-sha256", "-sign", key_path, "-out", sig_path, sums_path },
        .env_lookup = tool_env,
    }) catch |err| return switch (err) {
        tools.Error.OutOfMemory => error.OutOfMemory,
        tools.Error.ToolNotFound => error.ToolNotFound,
        else => error.SignFailed,
    };
    defer sign_res.deinit(a);
    if (sign_res.status != .exited or sign_res.status.exited != 0) {
        std.debug.print("release-sums: failed to sign SHA256SUMS: {s}\n", .{std.mem.trim(u8, sign_res.stderr, " \t\r\n")});
        return error.SignFailed;
    }

    if (release_pem_path) |pub_path| {
        var ver_res = tools.run(a, io, .openssl_sign, .{
            .tool_args = &.{ "dgst", "-sha256", "-verify", pub_path, "-signature", sig_path, sums_path },
            .env_lookup = tool_env,
        }) catch |err| return switch (err) {
            tools.Error.OutOfMemory => error.OutOfMemory,
            tools.Error.ToolNotFound => error.ToolNotFound,
            else => error.VerifyFailed,
        };
        defer ver_res.deinit(a);
        if (ver_res.status != .exited or ver_res.status.exited != 0) {
            std.debug.print("release-sums: SHA256SUMS.sig failed verification against release.pem\n", .{});
            return error.VerifyFailed;
        }
    }
}

test "formatSha256SumsEntriesAlloc sorts entries bytewise" {
    const a = std.testing.allocator;
    const sha_a: [64]u8 = .{'a'} ** 64;
    const sha_b: [64]u8 = .{'b'} ** 64;
    const out = try formatSha256SumsEntriesAlloc(a, &.{
        .{ .name = "z.whl", .sha256 = sha_b },
        .{ .name = "a.whl", .sha256 = sha_a },
    });
    defer a.free(out);
    try std.testing.expectEqualStrings(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  a.whl\n" ++
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  z.whl\n",
        out,
    );
}
