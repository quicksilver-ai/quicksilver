// SPDX-License-Identifier: Apache-2.0
//! Non-shipped release helper (`zig build qpk-release-sums`) exposing the single
//! `release_sums.zig` owner of `SHA256SUMS` and OpenSSL PEM `SHA256SUMS.sig`
//! to non-`qpk publish` release workflows (such as prebuilt MLX wheels).
//!
//! Usage:
//!   qpk-release-sums --dir <dist> [--sign-key <pem> --release-pem <pem>] <file1> [<file2> ...]

const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const publish_release = @import("publish_release.zig");
const release_sums = @import("release_sums.zig");
const tools = @import("tools.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);

    var dist_dir_path: ?[]const u8 = null;
    var sign_key_path: ?[]const u8 = null;
    var release_pem_path: ?[]const u8 = null;
    var file_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer file_names.deinit(gpa);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArgs;
            dist_dir_path = args[i];
        } else if (std.mem.eql(u8, arg, "--sign-key")) {
            i += 1;
            if (i >= args.len) return error.InvalidArgs;
            sign_key_path = args[i];
        } else if (std.mem.eql(u8, arg, "--release-pem")) {
            i += 1;
            if (i >= args.len) return error.InvalidArgs;
            release_pem_path = args[i];
        } else if (std.mem.startsWith(u8, arg, "--")) {
            std.debug.print("qpk-release-sums: unknown flag '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else {
            try file_names.append(gpa, arg);
        }
    }

    const dir_path = dist_dir_path orelse {
        std.debug.print("usage: qpk-release-sums --dir <dist> [--sign-key <pem> --release-pem <pem>] <file...>\n", .{});
        return error.InvalidArgs;
    };
    if (file_names.items.len == 0) {
        std.debug.print("qpk-release-sums: at least one asset filename is required\n", .{});
        return error.InvalidArgs;
    }
    if (sign_key_path != null and release_pem_path == null) {
        std.debug.print("qpk-release-sums: --sign-key requires --release-pem\n", .{});
        return error.InvalidArgs;
    }

    var dist_dir = try publish_release.openTypedDir(gpa, dir_path, false);
    defer dist_dir.close();

    var entries: std.ArrayListUnmanaged(release_sums.SumEntry) = .empty;
    defer entries.deinit(gpa);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);

    for (file_names.items) |name| {
        if (!manifest.isSafeReleaseAssetName(name)) {
            std.debug.print("qpk-release-sums: unsafe asset filename '{s}'\n", .{name});
            return error.InvalidArgs;
        }
        if (std.mem.eql(u8, name, "SHA256SUMS") or std.mem.eql(u8, name, "SHA256SUMS.sig")) {
            continue;
        }
        const gop = try seen.getOrPut(gpa, name);
        if (gop.found_existing) continue;

        var f = fsopen.openFile(gpa, dist_dir.fd, name, .{
            .source = .project,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| {
            std.debug.print("qpk-release-sums: cannot open '{s}': {s}\n", .{ name, @errorName(err) });
            return err;
        };
        defer f.close();
        const hex = try fsopen.sha256StreamHex(&f);
        try entries.append(gpa, .{ .name = name, .sha256 = hex });
    }

    const sums_txt = try release_sums.formatSha256SumsEntriesAlloc(gpa, entries.items);
    defer gpa.free(sums_txt);
    try fsopen.replaceFile(gpa, dist_dir.fd, "SHA256SUMS", sums_txt, .{
        .source = .project,
        .max_bytes = 0,
    });

    if (sign_key_path) |key_path| {
        const sums_path = try std.fmt.allocPrint(gpa, "{s}/SHA256SUMS", .{dir_path});
        defer gpa.free(sums_path);
        const sig_path = try std.fmt.allocPrint(gpa, "{s}/SHA256SUMS.sig", .{dir_path});
        defer gpa.free(sig_path);
        const tool_env: tools.EnvLookup = .{
            .path_override = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
        };
        try release_sums.signAndVerifyPemSums(
            gpa,
            io,
            key_path,
            sums_path,
            sig_path,
            release_pem_path,
            tool_env,
        );
    }
}
