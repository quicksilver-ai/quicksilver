// SPDX-License-Identifier: Apache-2.0
//! Single owner of deterministic `SHA256SUMS` formatting and OpenSSL PEM
//! `SHA256SUMS.sig` signing/verification for official Quicksilver releases
//! (shared by `qpk publish` in `publish_release.zig` and `qpk-release-sums`
//! for prebuilt MLX wheels).

const std = @import("std");
const qsgate = @import("qsgate");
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

/// Safe single-component filename check for `qpk-release-sums` asset arguments.
/// Permits `+` (required by PEP 440 local version identifiers such as
/// `mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl`), while still
/// refusing path separators, `..`, a leading `-`, control bytes, whitespace,
/// or any non-ASCII/punctuation byte outside `[A-Za-z0-9._+-]`.
pub fn isSafeSumsAssetName(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (name[0] == '-') return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '.' or c == '-' or c == '_' or c == '+';
        if (!ok) return false;
    }
    return true;
}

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
    log_prefix: []const u8,
    tool_env: tools.EnvLookup,
) PemSignError!void {
    var sign_res = tools.runRequired(a, io, .openssl_sign, .{
        .tool_args = &.{ "dgst", "-sha256", "-sign", key_path, "-out", sig_path, sums_path },
        .env_lookup = tool_env,
    }, "{s}: failed to sign SHA256SUMS", .{log_prefix}) catch |err| return switch (err) {
        tools.Error.OutOfMemory => error.OutOfMemory,
        tools.Error.ToolNotFound => error.ToolNotFound,
        else => error.SignFailed,
    };
    sign_res.deinit(a);

    if (release_pem_path) |pub_path| {
        var ver_res = tools.runRequired(a, io, .openssl_sign, .{
            .tool_args = &.{ "dgst", "-sha256", "-verify", pub_path, "-signature", sig_path, sums_path },
            .env_lookup = tool_env,
        }, "{s}: SHA256SUMS.sig failed verification against release.pem", .{log_prefix}) catch |err| return switch (err) {
            tools.Error.OutOfMemory => error.OutOfMemory,
            tools.Error.ToolNotFound => error.ToolNotFound,
            else => error.VerifyFailed,
        };
        ver_res.deinit(a);
    }
}

test "isSafeSumsAssetName accepts PEP 440 + wheel names and rejects unsafe paths" {
    try std.testing.expect(isSafeSumsAssetName("mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl"));
    try std.testing.expect(isSafeSumsAssetName("mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl.meta.json"));
    try std.testing.expect(isSafeSumsAssetName("provenance.json"));
    try std.testing.expect(!isSafeSumsAssetName(""));
    try std.testing.expect(!isSafeSumsAssetName("."));
    try std.testing.expect(!isSafeSumsAssetName(".."));
    try std.testing.expect(!isSafeSumsAssetName("-flag.whl"));
    try std.testing.expect(!isSafeSumsAssetName("dir/file.whl"));
    try std.testing.expect(!isSafeSumsAssetName("a..b.whl"));
    try std.testing.expect(!isSafeSumsAssetName("bad\nname.whl"));
    try std.testing.expect(!isSafeSumsAssetName("bad\x00name.whl"));
    try std.testing.expect(!isSafeSumsAssetName("bad name.whl"));
}

test "formatSha256SumsEntriesAlloc sorts entries bytewise" {
    const a = std.testing.allocator;
    const sha_a: [64]u8 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".*;
    const sha_b: [64]u8 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".*;
    const out = try formatSha256SumsEntriesAlloc(a, &.{
        .{ .name = "mlx-0.33.0+quicksilver.1-cp313-cp313-macosx_27_0_arm64.whl", .sha256 = sha_b },
        .{ .name = "mlx-0.33.0+quicksilver.1-cp311-cp311-macosx_27_0_arm64.whl", .sha256 = sha_a },
    });
    defer a.free(out);
    try std.testing.expectEqualStrings(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  mlx-0.33.0+quicksilver.1-cp311-cp311-macosx_27_0_arm64.whl\n" ++
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  mlx-0.33.0+quicksilver.1-cp313-cp313-macosx_27_0_arm64.whl\n",
        out,
    );
}

test "error-path: formatSha256SumsEntriesAlloc, signAndVerifyPemSums" {
    const io = std.testing.io;
    const sha_a: [64]u8 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".*;
    const sha_b: [64]u8 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".*;
    const entries = [_]SumEntry{
        .{ .name = "z.whl", .sha256 = sha_b },
        .{ .name = "a.whl", .sha256 = sha_a },
    };

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, items: []const SumEntry) !void {
            const out = try formatSha256SumsEntriesAlloc(alloc, items);
            defer alloc.free(out);
            if (signAndVerifyPemSums(
                alloc,
                io_h,
                "/nonexistent/key.pem",
                "/nonexistent/SHA256SUMS",
                "/nonexistent/SHA256SUMS.sig",
                "/nonexistent/release.pem",
                "qpk-release-sums",
                .{ .path_override = "/nonexistent" },
            )) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
        }
    }.body, .{ io, &entries });
    try std.testing.expect(runs > 0);
}

test "a failed openssl keeps the names SignFailed and VerifyFailed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = "x\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.pem", .data = "not a key\n" });
    const sums = try std.fmt.allocPrint(a, "{s}/SHA256SUMS", .{dir});
    defer a.free(sums);
    const sig = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{dir});
    defer a.free(sig);
    const bad = try std.fmt.allocPrint(a, "{s}/bad.pem", .{dir});
    defer a.free(bad);
    const key = try std.fmt.allocPrint(a, "{s}/key.pem", .{dir});
    defer a.free(key);
    const env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin" };

    try std.testing.expectError(error.SignFailed, signAndVerifyPemSums(a, io, bad, sums, sig, null, "test", env));
    var gen = try tools.run(a, io, .openssl_sign, .{ .tool_args = &.{ "genrsa", "-out", key, "2048" }, .env_lookup = env });
    defer gen.deinit(a);
    try std.testing.expect(tools.exitedZero(gen));
    try signAndVerifyPemSums(a, io, key, sums, sig, null, "test", env);
    try std.testing.expectError(error.VerifyFailed, signAndVerifyPemSums(a, io, key, sums, sig, bad, "test", env));
}
