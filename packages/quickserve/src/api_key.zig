// SPDX-License-Identifier: Apache-2.0

//! Private API key file loader (`--api-key-file`) for `quickserve` (`qsrv`).
//!
//! Single owner for reading the Bearer API key from a file via `fsopen`:
//! - Opens the file via `fsopen.openFile` (`Source.output`: follows parent dirs, refuses
//!   symlink leaves via `O_NOFOLLOW`, enforces regular file and size bound on the opened fd).
//! - Verifies on the opened fd's `fstat` mode that the file is not readable or writable by group or others.
//! - Returns the first line without trailing `\n` or `\r\n`, refusing empty first lines.
//! - Never places key bytes in any diagnostic or error message.

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const MAX_API_KEY_FILE_BYTES: usize = 64 * 1024;

pub const Error = error{
    ApiKeyFileMissing,
    ApiKeyFileNotRegular,
    ApiKeyFileIsSymlink,
    ApiKeyFileInsecurePermissions,
    ApiKeyFileEmpty,
    ApiKeyFileTooLarge,
    ApiKeyFileAccessDenied,
    ApiKeyFileOpenFailed,
    OutOfMemory,
};

pub const Diagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    fn set(self: ?*Diagnostic, comptime fmt: []const u8, args: anytype) void {
        const d = self orelse return;
        const written = std.fmt.bufPrint(&d.buf, fmt, args) catch |err| switch (err) {
            error.NoSpaceLeft => d.buf[0..],
        };
        d.len = written.len;
    }
};

/// Loads the Bearer API key from the first line of `path` (without trailing `\r\n` or `\n`).
/// Caller owns the returned slice and should wipe it before freeing.
pub fn loadFileAlloc(allocator: Allocator, path: []const u8, diag_out: ?*Diagnostic) Error![]u8 {
    var file = fsopen.openFile(allocator, fsopen.CWD, path, .{
        .source = .output,
        .max_bytes = MAX_API_KEY_FILE_BYTES,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NotFound => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' does not exist", .{path});
            return error.ApiKeyFileMissing;
        },
        fsopen.Error.IsSymlink => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' must not be a symbolic link", .{path});
            return error.ApiKeyFileIsSymlink;
        },
        fsopen.Error.NotRegular => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' is not a regular file", .{path});
            return error.ApiKeyFileNotRegular;
        },
        fsopen.Error.TooLarge => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' exceeds {d} bytes", .{ path, MAX_API_KEY_FILE_BYTES });
            return error.ApiKeyFileTooLarge;
        },
        fsopen.Error.AccessDenied => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' cannot be opened (permission denied)", .{path});
            return error.ApiKeyFileAccessDenied;
        },
        else => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' could not be opened ({s})", .{ path, @errorName(err) });
            return error.ApiKeyFileOpenFailed;
        },
    };
    defer file.close();

    // Check permissions on the opened file descriptor's fstat mode: refuse if readable or writable by group or others.
    if ((file.mode & 0o066) != 0) {
        Diagnostic.set(
            diag_out,
            "--api-key-file '{s}' is readable or writable by group or others (mode 0o{o:0>3}); run chmod 600 '{s}'",
            .{ path, file.mode & 0o777, path },
        );
        return error.ApiKeyFileInsecurePermissions;
    }

    const raw = fsopen.readFdAlloc(allocator, file.fd, MAX_API_KEY_FILE_BYTES) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.TooLarge => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' exceeds {d} bytes", .{ path, MAX_API_KEY_FILE_BYTES });
            return error.ApiKeyFileTooLarge;
        },
        else => {
            Diagnostic.set(diag_out, "--api-key-file '{s}' could not be read ({s})", .{ path, @errorName(err) });
            return error.ApiKeyFileOpenFailed;
        },
    };
    defer {
        @memset(raw, 0);
        allocator.free(raw);
    }

    const nl = std.mem.indexOfScalar(u8, raw, '\n') orelse raw.len;
    var first_line = raw[0..nl];
    if (first_line.len > 0 and first_line[first_line.len - 1] == '\r') {
        first_line = first_line[0 .. first_line.len - 1];
    }
    if (first_line.len == 0) {
        Diagnostic.set(diag_out, "--api-key-file '{s}' is empty", .{path});
        return error.ApiKeyFileEmpty;
    }

    return try allocator.dupe(u8, first_line);
}

test "error-path: loadFileAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "secret.key", .data = "test-key-ep1\n" });
    const key_path = try tmp.dir.realPathFileAlloc(io, "secret.key", gpa);
    defer gpa.free(key_path);
    const key_z = try gpa.dupeSentinel(u8, key_path, 0);
    defer gpa.free(key_z);
    const c_chmod = struct {
        extern "c" fn chmod(path: [*:0]const u8, m: std.c.mode_t) c_int;
    }.chmod;
    try std.testing.expectEqual(@as(c_int, 0), c_chmod(key_z.ptr, 0o600));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, path: []const u8) !void {
            var diag: Diagnostic = .{};
            const loaded = try loadFileAlloc(a, path, &diag);
            defer {
                @memset(loaded, 0);
                a.free(loaded);
            }
            try std.testing.expectEqualStrings("test-key-ep1", loaded);
        }
    }.body, .{key_path});
    try std.testing.expect(runs >= 2);
}
