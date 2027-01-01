//! Fake-tool harness and unit tests for `tools.zig` (TL-1, #521, #504, #516 I2).
//!
//! Uses `tools.EnvLookup.fromMap` to point `PATH` and `HF_TOKEN` at per-test fixtures
//! without calling `setenv`.

const std = @import("std");
const builtin = @import("builtin");
const declaration = @import("declaration.zig");
const tools = @import("tools.zig");
const fetcher = @import("fetcher.zig");
const home_env = @import("home_env.zig");
const manifest = @import("manifest.zig");
const runner = @import("runner.zig");
const publish_odb = @import("publish_odb.zig");
const program = @import("program.zig");

const Allocator = std.mem.Allocator;

fn writeExecScript(dir: std.Io.Dir, io: std.Io, name: []const u8, body: []const u8) !void {
    try dir.writeFile(io, .{
        .sub_path = name,
        .data = body,
        .flags = .{ .permissions = std.Io.File.Permissions.fromMode(0o755) },
    });
}

/// A stand-in for git whose speed does not depend on the load. A busy machine can take seconds to start any
/// program, so the time limit counts only from the line in `runs` that the stand-in writes, and until it
/// ends the stand-in starts no other program: it waits by reading from the pipe `ticks`.
const SteppedGit = struct {
    tmp: *std.testing.TmpDir,
    io: std.Io,
    /// Whether to write to `ticks`: every 0.25 s, for 3 s, then `end`.
    ticks: bool = false,
    started: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),

    /// Then follows what the stand-in does. `$try` is 1, or 2 for the second try.
    const START = "[ -p ticks ] || mkfifo ticks\nread n < tries; try=$((n + 1)); echo $try > tries\necho \"$*\" >> runs\n";

    fn write(self: *SteppedGit, alloc: std.mem.Allocator, root: []const u8, body: []const u8) !void {
        const script = try std.fmt.allocPrint(alloc, "#!/bin/sh\ncd '{s}'\n{s}{s}\n", .{ root, START, body });
        defer alloc.free(script);
        try writeExecScript(self.tmp.dir, self.io, "bin/git", script);
        try self.tmp.dir.writeFile(self.io, .{ .sub_path = "runs", .data = "" });
        try self.tmp.dir.writeFile(self.io, .{ .sub_path = "tries", .data = "0\n" });
    }

    fn follow(self: *SteppedGit) !void {
        // After an error the limit counts at once, so that the test fails and does not hang.
        errdefer self.started.store(std.math.maxInt(u32), .release);
        var sent: u32 = 0;
        while (!self.stop.load(.acquire)) {
            var buf: [16384]u8 = undefined;
            var fba: std.heap.FixedBufferAllocator = .init(&buf);
            const runs = try self.tmp.dir.readFileAlloc(self.io, "runs", fba.allocator(), .limited(4096));
            self.started.store(@intCast(std.mem.count(u8, runs, "\n")), .release);
            if (!self.ticks or runs.len == 0 or sent > 12) {
                try std.Io.sleep(self.io, .fromMilliseconds(5), .awake);
                continue;
            }
            const pipe = try self.tmp.dir.openFile(self.io, "ticks", .{ .mode = .read_write });
            defer pipe.close(self.io);
            try pipe.writeStreamingAll(self.io, if (sent < 12) "tick\n" else "end\n");
            sent += 1;
            try std.Io.sleep(self.io, .fromMilliseconds(250), .awake);
        }
    }
};

fn containsLine(haystack: []const u8, needle: []const u8) bool {
    var it = std.mem.splitScalar(u8, haystack, '\n');
    while (it.next()) |line| {
        if (std.mem.eql(u8, line, needle)) return true;
    }
    return false;
}

fn containsKeyPrefix(haystack: []const u8, prefix: []const u8) bool {
    var it = std.mem.splitScalar(u8, haystack, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, prefix)) return true;
    }
    return false;
}

fn makeAbsTmpPath(alloc: Allocator, tmp_sub: []const u8) ![]u8 {
    const cwd = try home_env.currentFolder(alloc);
    defer alloc.free(cwd);
    return std.fmt.allocPrint(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_sub });
}

test "tools: buildCurlAuthConfig escapes quotes/backslashes and rejects control/oversize tokens" {
    const alloc = std.testing.allocator;

    // Empty token -> null (no -K - needed).
    try std.testing.expect((try tools.buildCurlAuthConfig(alloc, "")) == null);

    // Normal token.
    const ok = (try tools.buildCurlAuthConfig(alloc, "hf_abc123")).?;
    defer alloc.free(ok);
    try std.testing.expectEqualStrings("header = \"Authorization: Bearer hf_abc123\"\n", ok);

    // Quotes and backslashes escaped.
    const esc = (try tools.buildCurlAuthConfig(alloc, "a\"b\\c")).?;
    defer alloc.free(esc);
    try std.testing.expectEqualStrings("header = \"Authorization: Bearer a\\\"b\\\\c\"\n", esc);

    // CR, LF, NUL, tab, DEL, and oversize (>4096) all refused with InvalidSecret.
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, "tok\r\nurl = evil"));
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, "tok\n"));
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, "tok\x00x"));
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, "tok\tval"));
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, "tok\x7f"));

    const huge = try alloc.alloc(u8, tools.MAX_HF_TOKEN_BYTES + 1);
    defer alloc.free(huge);
    @memset(huge, 'a');
    try std.testing.expectError(tools.Error.InvalidSecret, tools.buildCurlAuthConfig(alloc, huge));
}

test "tools (T2): classifyCurlUrl enforces https-only except loopback 127.0.0.1" {
    try std.testing.expectEqual(tools.UrlProto.https, try tools.classifyCurlUrl("https://huggingface.co/a/b"));
    try std.testing.expectEqual(tools.UrlProto.loopback_http, try tools.classifyCurlUrl("http://127.0.0.1:8080/api"));
    try std.testing.expectEqual(tools.UrlProto.loopback_http, try tools.classifyCurlUrl("http://127.0.0.1/api"));

    const bad_urls = [_][]const u8{
        "http://example.com/pkg.tar.gz",
        "http://127.0.0.1.evil.com/pkg.tar.gz",
        "http://127.0.0.1@evil.com/pkg.tar.gz",
        "http://127.0.0.1:80@evil.com/pkg.tar.gz",
        "http://127.0.0.1:0/pkg.tar.gz",
        "http://127.0.0.1:abc/pkg.tar.gz",
        "http://localhost:8080/pkg.tar.gz",
        "file:///etc/passwd",
        "ftp://example.com/pkg.tar.gz",
        "https://",
        "",
    };
    for (bad_urls) |u| {
        try std.testing.expectError(tools.Error.InsecureUrl, tools.classifyCurlUrl(u));
    }
}

test "tools (T1, T2, #504): HF fetch passes HF_TOKEN only via -K - stdin, never argv or env; url_download refuses http and never leaks HF_TOKEN" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    try tmp.dir.createDirPath(io, "rec");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const commit_sha = "1111111111111111111111111111111111111111";
    const secret_tok = "hf_super_secret_token_42";

    // Fake curl records argv, stdin, env for each invocation (1, 2, 3...) and serves HF JSON + files.
    const curl_script = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\set -eu
        \\rec_dir="{s}/rec"
        \\idx=1
        \\while [ -e "$rec_dir/call_$idx.argv" ]; do idx=$((idx + 1)); done
        \\: > "$rec_dir/call_$idx.argv"
        \\out_file=""
        \\write_out=""
        \\prev=""
        \\url=""
        \\for a in "$@"; do
        \\  printf '%s\n' "$a" >> "$rec_dir/call_$idx.argv"
        \\  if [ "$prev" = "-o" ]; then out_file="$a"; fi
        \\  if [ "$prev" = "-w" ]; then write_out="$a"; fi
        \\  prev="$a"
        \\  url="$a"
        \\done
        \\env | sort > "$rec_dir/call_$idx.env"
        \\cat > "$rec_dir/call_$idx.stdin"
        \\case "$url" in
        \\  */api/models/*/revision/*)
        \\    printf '{{"sha":"{s}"}}\n'
        \\    ;;
        \\  */api/models/*/tree/*)
        \\    printf 'HTTP/2 200 \r\n\r\n'
        \\    printf '[{{"type":"file","path":"LICENSE","size":12}},{{"type":"file","path":"weights.bin","size":9}}]\n'
        \\    ;;
        \\  */resolve/*/LICENSE)
        \\    printf 'MIT License\n' > "$out_file"
        \\    if [ "$write_out" = "%{{http_code}}" ]; then printf '200'; fi
        \\    ;;
        \\  */resolve/*/weights.bin)
        \\    printf '123456789' > "$out_file"
        \\    if [ "$write_out" = "%{{http_code}}" ]; then printf '200'; fi
        \\    ;;
        \\  *)
        \\    if [ -n "$out_file" ]; then printf 'payload' > "$out_file"; fi
        \\    if [ "$write_out" = "%{{http_code}}" ]; then printf '200'; fi
        \\    ;;
        \\esac
        \\
    , .{ abs_root, commit_sha });
    defer alloc.free(curl_script);
    try writeExecScript(fakebin_dir, io, "curl", curl_script);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);
    try env_map.put(alloc, declaration.HF_TOKEN_VAR, secret_tok);
    try env_map.put(alloc, "https_proxy", "http://proxy.internal:3128");
    try env_map.put(alloc, "all_proxy", "socks5h://lower.internal:1080");
    try env_map.put(alloc, "ALL_PROXY", "socks5h://upper.internal:1080");
    try env_map.put(alloc, "SSL_CERT_FILE", "/etc/ssl/cert.pem");
    try env_map.put(alloc, "UNRELATED_SECRET", "must_not_leak");

    const store_root = try std.fmt.allocPrint(alloc, "{s}/store", .{abs_root});
    defer alloc.free(store_root);

    var dep: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "hf_fake_test"),
        .kind = .weight,
        .source = .hf,
        .repo = try alloc.dupe(u8, "org/model"),
        .rev = try alloc.dupe(u8, "main"),
    };
    defer dep.deinit(alloc);

    var le = try fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_root,
        .allow_resolution = true,
        .tool_env = tools.EnvLookup.fromMap(&env_map),
    });
    defer le.deinit(alloc);
    try std.testing.expectEqualStrings(commit_sha, le.commit.?);

    // Expect 4 curl calls: 1=revision API, 2=tree API, 3=LICENSE download, 4=weights.bin download.
    const expected_stdin = "header = \"Authorization: Bearer " ++ secret_tok ++ "\"\n";
    for (1..5) |call_idx| {
        const argv_name = try std.fmt.allocPrint(alloc, "rec/call_{d}.argv", .{call_idx});
        defer alloc.free(argv_name);
        const env_name = try std.fmt.allocPrint(alloc, "rec/call_{d}.env", .{call_idx});
        defer alloc.free(env_name);
        const stdin_name = try std.fmt.allocPrint(alloc, "rec/call_{d}.stdin", .{call_idx});
        defer alloc.free(stdin_name);

        const argv_txt = try tmp.dir.readFileAlloc(io, argv_name, alloc, .limited(64 * 1024));
        defer alloc.free(argv_txt);
        const env_txt = try tmp.dir.readFileAlloc(io, env_name, alloc, .limited(64 * 1024));
        defer alloc.free(env_txt);
        const stdin_txt = try tmp.dir.readFileAlloc(io, stdin_name, alloc, .limited(64 * 1024));
        defer alloc.free(stdin_txt);

        // Secret ONLY in stdin, NEVER in argv or env.
        try std.testing.expectEqualStrings(expected_stdin, stdin_txt);
        try std.testing.expect(std.mem.indexOf(u8, argv_txt, secret_tok) == null);
        try std.testing.expect(std.mem.indexOf(u8, env_txt, secret_tok) == null);
        try std.testing.expect(!containsKeyPrefix(env_txt, "HF_TOKEN="));
        try std.testing.expect(!containsKeyPrefix(env_txt, "UNRELATED_SECRET="));

        // Proxy and CA vars allowlisted.
        try std.testing.expect(containsLine(env_txt, "https_proxy=http://proxy.internal:3128"));
        try std.testing.expect(containsLine(env_txt, "all_proxy=socks5h://lower.internal:1080"));
        try std.testing.expect(containsLine(env_txt, "ALL_PROXY=socks5h://upper.internal:1080"));
        try std.testing.expect(containsLine(env_txt, "SSL_CERT_FILE=/etc/ssl/cert.pem"));

        // T2 hardening flags on every call (`-q` first).
        try std.testing.expect(std.mem.startsWith(u8, argv_txt, "-q\n"));
        try std.testing.expect(containsLine(argv_txt, "-fsS"));
        try std.testing.expect(containsLine(argv_txt, "-g"));
        try std.testing.expect(containsLine(argv_txt, "-L"));
        try std.testing.expect(containsLine(argv_txt, "--proto"));
        try std.testing.expect(containsLine(argv_txt, "=https"));
        try std.testing.expect(containsLine(argv_txt, "--proto-redir"));
        try std.testing.expect(containsLine(argv_txt, "--connect-timeout"));
        try std.testing.expect(containsLine(argv_txt, "30"));
        try std.testing.expect(containsLine(argv_txt, "--speed-limit"));
        try std.testing.expect(containsLine(argv_txt, "1024"));
        try std.testing.expect(containsLine(argv_txt, "--speed-time"));
        try std.testing.expect(containsLine(argv_txt, "60"));
        try std.testing.expect(containsLine(argv_txt, "-K"));
        try std.testing.expect(containsLine(argv_txt, "-"));
        try std.testing.expect(containsLine(argv_txt, "--"));

        if (call_idx == 3) {
            try std.testing.expect(containsLine(argv_txt, "--max-filesize"));
            try std.testing.expect(containsLine(argv_txt, std.fmt.comptimePrint("{d}", .{12 + tools.HF_REDIRECT_BODY_HEADROOM})));
        } else if (call_idx == 4) {
            try std.testing.expect(containsLine(argv_txt, "--max-filesize"));
            try std.testing.expect(containsLine(argv_txt, std.fmt.comptimePrint("{d}", .{9 + tools.HF_REDIRECT_BODY_HEADROOM})));
        }
    }

    // D3: non-loopback http:// url dependency refused BEFORE spawning curl.
    {
        var http_dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "insecure_url"),
            .kind = .lib,
            .source = .url,
            .url = try alloc.dupe(u8, "http://example.com/asset.bin"),
            .sha256 = try alloc.dupe(u8, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        };
        defer http_dep.deinit(alloc);
        try std.testing.expectError(
            fetcher.FetchError.InsecureUrl,
            fetcher.installDepWithOptions(alloc, io, &http_dep, "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store_root,
                .tool_env = tools.EnvLookup.fromMap(&env_map),
            }),
        );
        // call_5 must not exist (refused before spawn).
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "rec/call_5.argv", .{}));
    }

    // url_download over https must NEVER pass HF_TOKEN in stdin or env.
    {
        const out_f = try std.fmt.allocPrint(alloc, "{s}/url_out.bin", .{abs_root});
        defer alloc.free(out_f);
        try tools.runVoid(alloc, io, .url_download, .{
            .url = "https://example.com/asset.bin",
            .out_path = out_f,
            .env_lookup = tools.EnvLookup.fromMap(&env_map),
        });
        const argv5 = try tmp.dir.readFileAlloc(io, "rec/call_5.argv", alloc, .limited(64 * 1024));
        defer alloc.free(argv5);
        const env5 = try tmp.dir.readFileAlloc(io, "rec/call_5.env", alloc, .limited(64 * 1024));
        defer alloc.free(env5);
        const stdin5 = try tmp.dir.readFileAlloc(io, "rec/call_5.stdin", alloc, .limited(64 * 1024));
        defer alloc.free(stdin5);
        try std.testing.expectEqual(@as(usize, 0), stdin5.len);
        try std.testing.expect(!containsLine(argv5, "-K"));
        try std.testing.expect(std.mem.indexOf(u8, env5, secret_tok) == null);
    }
}

test "tools (#504): real curl sends HF_TOKEN via -K - stdin to loopback HTTP server across revision, tree, and file download" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    const commit_sha = "2222222222222222222222222222222222222222";
    const secret_tok = "hf_real_curl_\"quoted\"_\\slash_tok";
    const expected_auth = "Bearer " ++ secret_tok;

    // Bind 127.0.0.1:0 in-process before starting curl: zero external processes, zero polling.
    const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var server = try bind_addr.listen(io, .{ .reuse_address = false });
    const port = server.socket.address.getPort();
    try std.testing.expect(port != 0);

    const ServerCtx = struct {
        srv: *std.Io.net.Server,
        io_ctx: std.Io,
        auth_val: []const u8,
        sha: []const u8,
        authed_requests: std.atomic.Value(u32) = .init(0),
        stop: std.atomic.Value(bool) = .init(false),

        fn writeAllFd(fd: std.posix.fd_t, data: []const u8) void {
            var off: usize = 0;
            while (off < data.len) {
                const rc = std.c.write(fd, data[off..].ptr, data.len - off);
                if (rc > 0) {
                    off += @intCast(rc);
                } else if (rc < 0 and std.posix.errno(rc) == .INTR) {
                    continue;
                } else break;
            }
        }

        fn serve(self: *@This()) void {
            var served: usize = 0;
            while (served < 4 and !self.stop.load(.acquire)) {
                var pfd = [_]std.posix.pollfd{.{
                    .fd = self.srv.socket.handle,
                    .events = std.posix.POLL.IN,
                    .revents = 0,
                }};
                const ready = std.posix.poll(&pfd, 100) catch break;
                if (ready == 0) continue;
                var stream = self.srv.accept(self.io_ctx) catch break;
                defer stream.close(self.io_ctx);
                served += 1;
                const fd = stream.socket.handle;

                var req_buf: [8192]u8 = undefined;
                var req_len: usize = 0;
                while (req_len < req_buf.len) {
                    const rc = std.c.read(fd, req_buf[req_len..].ptr, req_buf.len - req_len);
                    if (rc > 0) {
                        req_len += @intCast(rc);
                        if (std.mem.indexOf(u8, req_buf[0..req_len], "\r\n\r\n") != null) break;
                    } else if (rc < 0 and std.posix.errno(rc) == .INTR) {
                        continue;
                    } else break;
                }
                const req = req_buf[0..req_len];
                const first_eol = std.mem.indexOf(u8, req, "\r\n") orelse continue;
                const req_line = req[0..first_eol];
                var parts = std.mem.splitScalar(u8, req_line, ' ');
                _ = parts.next(); // method
                const req_path = parts.next() orelse continue;

                // Verify Authorization header matches exact escaped HF_TOKEN from curl -K - stdin.
                var auth_ok = false;
                var lines = std.mem.splitSequence(u8, req[first_eol + 2 ..], "\r\n");
                while (lines.next()) |line| {
                    if (line.len == 0) break;
                    if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                        const hdr_name = std.mem.trim(u8, line[0..colon], " \t");
                        const hdr_val = std.mem.trim(u8, line[colon + 1 ..], " \t");
                        if (std.ascii.eqlIgnoreCase(hdr_name, "authorization") and std.mem.eql(u8, hdr_val, self.auth_val)) {
                            auth_ok = true;
                        }
                    }
                }
                if (!auth_ok) {
                    writeAllFd(fd, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                }
                _ = self.authed_requests.fetchAdd(1, .acq_rel);

                var body_buf: [512]u8 = undefined;
                const body: []const u8 = if (std.mem.startsWith(u8, req_path, "/api/models/org/priv/revision/"))
                    std.fmt.bufPrint(&body_buf, "{{\"sha\":\"{s}\"}}", .{self.sha}) catch continue
                else if (std.mem.startsWith(u8, req_path, "/api/models/org/priv/tree/"))
                    "[{\"type\":\"file\",\"path\":\"LICENSE\",\"size\":12},{\"type\":\"file\",\"path\":\"data.bin\",\"size\":5}]"
                else if (std.mem.endsWith(u8, req_path, "/LICENSE"))
                    "MIT License\n"
                else if (std.mem.endsWith(u8, req_path, "/data.bin"))
                    "hello"
                else {
                    writeAllFd(fd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                };

                var hdr_buf: [256]u8 = undefined;
                const hdr = std.fmt.bufPrint(
                    &hdr_buf,
                    "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                    .{body.len},
                ) catch continue;
                writeAllFd(fd, hdr);
                writeAllFd(fd, body);
            }
        }
    };

    var ctx: ServerCtx = .{
        .srv = &server,
        .io_ctx = io,
        .auth_val = expected_auth,
        .sha = commit_sha,
    };
    const srv_thread = try std.Thread.spawn(.{}, ServerCtx.serve, .{&ctx});
    defer {
        ctx.stop.store(true, .release);
        srv_thread.join();
        server.deinit(io);
    }

    const base_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}", .{port});
    defer alloc.free(base_url);

    const sys_path = (tools.EnvLookup{}).get("PATH") orelse "/usr/bin:/bin";
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", sys_path);
    try env_map.put(alloc, declaration.HF_TOKEN_VAR, secret_tok);

    const store_root = try std.fmt.allocPrint(alloc, "{s}/store", .{abs_root});
    defer alloc.free(store_root);

    var dep: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "priv_hf"),
        .kind = .weight,
        .source = .hf,
        .repo = try alloc.dupe(u8, "org/priv"),
        .rev = try alloc.dupe(u8, "main"),
    };
    defer dep.deinit(alloc);

    var le = try fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_root,
        .hf_api_base = base_url,
        .allow_resolution = true,
        .tool_env = tools.EnvLookup.fromMap(&env_map),
    });
    defer le.deinit(alloc);
    try std.testing.expectEqualStrings(commit_sha, le.commit.?);
    try std.testing.expectEqual(@as(u32, 4), ctx.authed_requests.load(.acquire));
}

test "a login for a download goes to its host and port, and not on to another one" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try makeAbsTmpPath(a, &tmp.sub_path);
    defer a.free(root);

    // Answers `/end` with a file, and every other path with a redirect to `next`.
    const Site = struct {
        server: std.Io.net.Server,
        io_ctx: std.Io,
        next: []const u8 = "",
        stop: std.atomic.Value(bool) = .init(false),
        started_with_login: u32 = 0,
        ended: u32 = 0,
        ended_with_login: u32 = 0,

        fn port(self: *const @This()) u16 {
            return self.server.socket.address.getPort();
        }

        fn serve(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                var pfd = [_]std.posix.pollfd{.{ .fd = self.server.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
                if ((std.posix.poll(&pfd, 50) catch return) == 0) continue;
                var stream = self.server.accept(self.io_ctx) catch return;
                defer stream.close(self.io_ctx);
                var buf: [4096]u8 = undefined;
                var len: usize = 0;
                while (std.mem.indexOf(u8, buf[0..len], "\r\n\r\n") == null) {
                    const rc = std.c.read(stream.socket.handle, buf[len..].ptr, buf.len - len);
                    if (rc <= 0) return;
                    len += @intCast(rc);
                }
                // The base64 form of `me:p"a\ss`.
                const login = std.mem.indexOf(u8, buf[0..len], "\r\nAuthorization: Basic bWU6cCJhXHNz\r\n") != null;
                const any_login = std.mem.indexOf(u8, buf[0..len], "\r\nAuthorization:") != null;
                var out: [256]u8 = undefined;
                const answer = if (std.mem.startsWith(u8, &buf, "GET /end ")) blk: {
                    self.ended += 1;
                    if (any_login) self.ended_with_login += 1;
                    break :blk "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                } else blk: {
                    if (login) self.started_with_login += 1;
                    break :blk std.fmt.bufPrint(&out, "HTTP/1.1 302 Found\r\nLocation: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{self.next}) catch return;
                };
                if (std.c.write(stream.socket.handle, answer.ptr, answer.len) < 0) return;
            }
        }
    };
    const any: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var first: Site = .{ .server = try any.listen(io, .{}), .io_ctx = io };
    defer first.server.deinit(io);
    var second: Site = .{ .server = try any.listen(io, .{}), .io_ctx = io };
    defer second.server.deinit(io);

    var user = "me".*;
    var password = "p\"a\\ss".*;
    for ([_]struct { host: []const u8, to: *Site }{
        .{ .host = "127.0.0.1", .to = &second },
        .{ .host = "localhost", .to = &first },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.host});
        var next_buf: [64]u8 = undefined;
        first.next = try std.fmt.bufPrint(&next_buf, "http://{s}:{d}/end", .{ case.host, case.to.port() });
        for ([_]*Site{ &first, &second }) |site| {
            site.stop.store(false, .release);
            site.started_with_login = 0;
            site.ended = 0;
            site.ended_with_login = 0;
        }
        const one = try std.Thread.spawn(.{}, Site.serve, .{&first});
        const two = std.Thread.spawn(.{}, Site.serve, .{&second}) catch |err| {
            first.stop.store(true, .release);
            one.join();
            return err;
        };
        const out_path = try std.fmt.allocPrint(a, "{s}/got", .{root});
        defer a.free(out_path);
        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/start", .{first.port()});
        defer a.free(url);
        const got = tools.runVoid(a, io, .url_download, .{ .url = url, .out_path = out_path, .login = .{ .user = &user, .password = &password } });
        for ([_]*Site{ &first, &second }) |site| site.stop.store(true, .release);
        one.join();
        two.join();
        try got;
        try std.testing.expectEqual(1, first.started_with_login);
        try std.testing.expectEqual(1, case.to.ended);
        try std.testing.expectEqual(0, case.to.ended_with_login);
    }
}

test "tools (T3, I2): untrusted git rows enforce -c flags, GIT_TERMINAL_PROMPT=0, GIT_CEILING_DIRECTORIES, and per-tool env allowlist" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const git_script = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\set -eu
        \\: > "{s}/git.argv"
        \\for a in "$@"; do printf '%s\n' "$a" >> "{s}/git.argv"; done
        \\env | sort > "{s}/git.env"
        \\printf 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n'
        \\
    , .{ abs_root, abs_root, abs_root });
    defer alloc.free(git_script);
    try writeExecScript(fakebin_dir, io, "git", git_script);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);
    try env_map.put(alloc, "SSH_AUTH_SOCK", "/tmp/ssh.sock");
    try env_map.put(alloc, "GIT_SSH_COMMAND", "ssh -i key");
    try env_map.put(alloc, "XDG_CONFIG_HOME", "/tmp/xdg");
    try env_map.put(alloc, "GIT_CONFIG_GLOBAL", "/tmp/gitconfig");
    try env_map.put(alloc, "GIT_ALLOW_PROTOCOL", "file");
    try env_map.put(alloc, "GIT_CONFIG_COUNT", "1");
    try env_map.put(alloc, "GIT_CONFIG_KEY_0", "url.file:///tmp/x.insteadOf");
    try env_map.put(alloc, "GIT_CONFIG_VALUE_0", "https://github.com/fixture/x.git");
    // Secrets that MUST NOT reach git:
    try env_map.put(alloc, declaration.HF_TOKEN_VAR, "hf_never_in_git");
    try env_map.put(alloc, declaration.GH_TOKEN_VAR, "ghp_never_in_git");
    try env_map.put(alloc, declaration.GITHUB_TOKEN_VAR, "ghs_never_in_git");

    var res = try tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{ "ls-remote", "--tags", "--", "https://github.com/fixture/x.git" },
        .ceiling_dir = abs_root,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });
    defer res.deinit(alloc);

    const argv_txt = try tmp.dir.readFileAlloc(io, "git.argv", alloc, .limited(64 * 1024));
    defer alloc.free(argv_txt);
    const env_txt = try tmp.dir.readFileAlloc(io, "git.env", alloc, .limited(64 * 1024));
    defer alloc.free(env_txt);

    // All required -c hardening flags present.
    try std.testing.expect(containsLine(argv_txt, "core.hooksPath=/dev/null"));
    try std.testing.expect(containsLine(argv_txt, "core.fsmonitor=false"));
    try std.testing.expect(containsLine(argv_txt, "submodule.recurse=false"));
    try std.testing.expect(containsLine(argv_txt, "safe.bareRepository=explicit"));
    try std.testing.expect(containsLine(argv_txt, "filter.lfs.process="));
    try std.testing.expect(containsLine(argv_txt, "filter.lfs.clean="));
    try std.testing.expect(containsLine(argv_txt, "filter.lfs.smudge="));
    try std.testing.expect(containsLine(argv_txt, "filter.lfs.required=false"));
    try std.testing.expect(containsLine(argv_txt, "maintenance.auto=false"));
    try std.testing.expect(containsLine(argv_txt, "gc.auto=0"));

    // Forced git env vars + allowlisted SSH/config/test vars.
    try std.testing.expect(containsLine(env_txt, "GIT_TERMINAL_PROMPT=0"));
    try std.testing.expect(containsLine(env_txt, "GIT_HTTP_LOW_SPEED_LIMIT=1024"));
    try std.testing.expect(containsLine(env_txt, "GIT_HTTP_LOW_SPEED_TIME=60"));
    try std.testing.expect(containsKeyPrefix(env_txt, "GIT_CEILING_DIRECTORIES="));
    try std.testing.expect(containsLine(env_txt, "SSH_AUTH_SOCK=/tmp/ssh.sock"));
    try std.testing.expect(containsLine(env_txt, "GIT_SSH_COMMAND=ssh -i key"));
    try std.testing.expect(containsLine(env_txt, "XDG_CONFIG_HOME=/tmp/xdg"));
    try std.testing.expect(containsLine(env_txt, "GIT_CONFIG_GLOBAL=/tmp/gitconfig"));
    try std.testing.expect(containsLine(env_txt, "GIT_ALLOW_PROTOCOL=file"));
    try std.testing.expect(containsLine(env_txt, "GIT_CONFIG_COUNT=1"));
    try std.testing.expect(containsLine(env_txt, "GIT_CONFIG_KEY_0=url.file:///tmp/x.insteadOf"));

    // No env tokens leak to git (D7).
    try std.testing.expect(!containsKeyPrefix(env_txt, "HF_TOKEN="));
    try std.testing.expect(!containsKeyPrefix(env_txt, "GH_TOKEN="));
    try std.testing.expect(!containsKeyPrefix(env_txt, "GITHUB_TOKEN="));
}

test "tools (T5, T7): Exited(3), Signaled(SIGTERM), ToolNotFound, OutputTooLarge, and TimedOut" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    try tmp.dir.createDirPath(io, "emptybin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);

    // 1. Exited(3) with stderr
    try writeExecScript(fakebin_dir, io, "git",
        \\#!/bin/sh
        \\echo "fake git failure detail" >&2
        \\exit 3
        \\
    );
    var st_exit: tools.Status = .{ .exited = 0 };
    try std.testing.expectError(tools.Error.Exited, tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
        .out_status = &st_exit,
    }));
    try std.testing.expectEqual(tools.Status{ .exited = 3 }, st_exit);

    // 2. Signaled(SIGTERM)
    try writeExecScript(fakebin_dir, io, "git",
        \\#!/bin/sh
        \\kill -TERM $$
        \\
    );
    var st_sig: tools.Status = .{ .exited = 0 };
    try std.testing.expectError(tools.Error.Signaled, tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
        .out_status = &st_sig,
    }));
    try std.testing.expectEqual(tools.Status{ .signaled = @backingInt(std.posix.SIG.TERM) }, st_sig);

    // 3. ToolNotFound (empty PATH)
    const empty_path = try std.fmt.allocPrint(alloc, "{s}/emptybin", .{abs_root});
    defer alloc.free(empty_path);
    var empty_env: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer empty_env.deinit(alloc);
    try empty_env.put(alloc, "PATH", empty_path);
    try std.testing.expectError(tools.Error.ToolNotFound, tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = tools.EnvLookup.fromMap(&empty_env),
    }));

    // 4. OutputTooLarge (>64 MiB stdout)
    try writeExecScript(fakebin_dir, io, "git",
        \\#!/bin/sh
        \\dd if=/dev/zero bs=1048576 count=65 2>/dev/null
        \\
    );
    try std.testing.expectError(tools.Error.OutputTooLarge, tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    }));

    // 5. T7: TimedOut (fake git ignores SIGTERM and sleeps past deadline)
    try writeExecScript(fakebin_dir, io, "git",
        \\#!/bin/sh
        \\trap '' TERM
        \\sleep 10
        \\
    );
    var st_to: tools.Status = .{ .exited = 0 };
    try std.testing.expectError(tools.Error.TimedOut, tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"ls-remote"},
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
        .out_status = &st_to,
        .test_deadline_ms = 150,
    }));
    try std.testing.expectEqual(tools.Status.timed_out, st_to);
}

test "a git fetch that gets no data, or gets it too slowly, ends, also its helper, after a second try" {
    // Answers as a git server of one commit, and goes silent after the first bytes of the pack.
    const SilentGitServer = struct {
        srv: std.Io.net.Server,
        io: std.Io,
        /// The first pack does not stop: it goes on at about 4 KB per second.
        first_is_slow: bool,
        stop: std.atomic.Value(bool) = .init(false),
        packs_begun: std.atomic.Value(u32) = .init(0),
        /// The number of the last pack in which the server went silent.
        silent: std.atomic.Value(u32) = .init(0),
        /// Connections of a pack that the client ended.
        ended: std.atomic.Value(u32) = .init(0),

        /// Sends the pack slowly until the client ends the connection.
        fn trickle(self: *@This(), fd: std.posix.fd_t) void {
            send(fd, "fff0\x01");
            while (!self.stop.load(.acquire)) {
                var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
                if ((std.posix.poll(&pfd, 100) catch return) > 0) return;
                send(fd, &@as([400]u8, @splat('x')));
            }
        }

        const COMMIT = "1111111111111111111111111111111111111111";
        const SHALLOW = "0034shallow " ++ COMMIT ++ "0000";

        fn send(fd: std.posix.fd_t, data: []const u8) void {
            var off: usize = 0;
            while (off < data.len) {
                const rc = std.c.write(fd, data[off..].ptr, data.len - off);
                if (rc <= 0) return;
                off += @intCast(rc);
            }
        }

        fn wait(self: *@This(), fd: std.posix.fd_t) bool {
            while (!self.stop.load(.acquire)) {
                var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
                if ((std.posix.poll(&pfd, 20) catch return false) > 0) return true;
            }
            return false;
        }

        fn serve(self: *@This()) void {
            while (self.wait(self.srv.socket.handle)) {
                var stream = self.srv.accept(self.io) catch return;
                defer stream.close(self.io);
                const fd = stream.socket.handle;
                var buf: [16384]u8 = undefined;
                var len: usize = 0;
                const get = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/x-git-upload-pack-";
                while (len < buf.len) {
                    if (!self.wait(fd)) return;
                    const rc = std.c.read(fd, buf[len..].ptr, buf.len - len);
                    if (rc <= 0) break;
                    len += @intCast(rc);
                    const req = buf[0..len];
                    if (std.mem.startsWith(u8, req, "GET ")) {
                        if (std.mem.indexOf(u8, req, "\r\n\r\n") == null) continue;
                        send(fd, get ++ "advertisement\r\n\r\n001e# service=git-upload-pack\n0000" ++
                            "0052" ++ COMMIT ++ " HEAD\x00shallow side-band-64k ofs-delta\n" ++
                            "003d" ++ COMMIT ++ " refs/heads/main\n0000");
                        break;
                    }
                    if (std.mem.endsWith(u8, req, "0009done\n")) {
                        send(fd, get ++ "result\r\n\r\n" ++ SHALLOW ++ "0008NAK\n0011\x01PACK\x00\x00\x00\x02\x00\x00\x11\xe3");
                        const pack = self.packs_begun.fetchAdd(1, .acq_rel) + 1;
                        if (self.first_is_slow and pack == 1) self.trickle(fd) else self.silent.store(pack, .release);
                        if (self.wait(fd) and std.c.read(fd, &buf, buf.len) <= 0) _ = self.ended.fetchAdd(1, .acq_rel);
                        break;
                    }
                    if (std.mem.endsWith(u8, req, "deepen 10000")) {
                        send(fd, get ++ "result\r\n\r\n" ++ SHALLOW);
                        break;
                    }
                }
            }
        }
    };

    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(root);
    try tools.runVoid(alloc, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", root }, .ceiling_dir = root });

    for ([_]bool{ false, true }) |first_is_slow| {
        errdefer std.debug.print("first try slow: {}\n", .{first_is_slow});
        const bind_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        var server: SilentGitServer = .{
            .srv = try bind_addr.listen(io, .{ .reuse_address = false }),
            .io = io,
            .first_is_slow = first_is_slow,
        };
        defer server.srv.deinit(io);
        const url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/x.git", .{server.srv.socket.address.getPort()});
        defer alloc.free(url);
        const thread = try std.Thread.spawn(.{}, SilentGitServer.serve, .{&server});
        {
            defer {
                server.stop.store(true, .release);
                thread.join();
            }
            var status: tools.Status = .{ .exited = 0 };
            try std.testing.expectError(tools.Error.Stalled, tools.run(alloc, io, .git_untrusted_fetch, .{
                .git_dir = root,
                .git_args = &.{ "fetch", "--depth=1", "--", url, "main" },
                .ceiling_dir = root,
                .out_status = &status,
                .test_stall_ms = 1000,
                .test_stall_gate = &server.silent,
                // Git itself ends the slow try, and must not end the silent ones here.
                .test_low_speed_time = if (first_is_slow) "2" else "60",
            }));
            if (!first_is_slow) try std.testing.expectEqual(tools.Status.timed_out, status);
            // The server learns a moment later that the helper is gone.
            for (0..500) |_| {
                if (server.ended.load(.acquire) == 2) break;
                try std.Io.sleep(io, .fromMilliseconds(10), .awake);
            }
        }
        try std.testing.expectEqual(@as(u32, 2), server.packs_begun.load(.acquire));
        try std.testing.expectEqual(@as(u32, 2), server.ended.load(.acquire));
        // The next command finds no lock of the ended ones.
        try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, ".git/shallow.lock", .{}));
    }
}

test "a stop signal while qpk ends a silent git stops qpk, without a second try" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "bin");
    // The helper keeps `wait` waiting, which a signal interrupts at once.
    var git: SteppedGit = .{ .tmp = &tmp, .io = io };
    try git.write(alloc, root, "trap 'echo > asked; sleep 1; exit 143' TERM\n( read x ) <> ticks &\nwait");
    const path = try std.fmt.allocPrint(alloc, "{s}/bin:/usr/bin:/bin", .{root});
    defer alloc.free(path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", path);

    const pid = std.c.fork();
    if (pid == 0) {
        _ = std.Thread.spawn(.{}, SteppedGit.follow, .{&git}) catch std.c._exit(9);
        tools.runVoid(alloc, io, .git_untrusted_fetch, .{
            .git_dir = root,
            .git_args = &.{ "fetch", "origin" },
            .env_lookup = tools.EnvLookup.fromMap(&env_map),
            .test_stall_ms = 2000,
            .test_stall_gate = &git.started,
        }) catch std.c._exit(8);
        std.c._exit(7);
    }
    try std.testing.expect(pid > 0);
    for (0..6000) |_| {
        if (tmp.dir.access(io, "asked", .{})) break else |_| try std.Io.sleep(io, .fromMilliseconds(10), .awake);
    }
    // Not INT: a shell starts background jobs with INT ignored, and qpk then ignores it too.
    _ = std.posix.system.kill(pid, .TERM);
    var raw_status: c_int = 0;
    while (std.c.waitpid(pid, &raw_status, 0) != pid) {}
    const status: u32 = @bitCast(raw_status);
    try std.testing.expect(std.posix.W.IFSIGNALED(status));
    try std.testing.expectEqual(std.posix.SIG.TERM, std.posix.W.TERMSIG(status));
    const runs = try tmp.dir.readFileAlloc(io, "runs", alloc, .limited(4096));
    defer alloc.free(runs);
    try std.testing.expectEqual(1, std.mem.count(u8, runs, "\n"));
}

test "a failed download says to check the network only when there was no connection" {
    const Case = struct { tool: []const u8, code: u8, stderr: []const u8 = "", want: ?[]const u8 };
    for ([_]Case{
        .{ .tool = "curl", .code = 6, .want = "check the network" },
        .{ .tool = "curl", .code = 7, .want = "check the network" },
        .{ .tool = "curl", .code = 22, .want = null },
        .{ .tool = "curl", .code = 23, .want = null },
        .{ .tool = "git", .code = 128, .stderr = "fatal: unable to access 'https://x/': Could not resolve host: x", .want = "check the network" },
        .{ .tool = "git", .code = 128, .stderr = "ssh: connect to host x port 22: Connection refused", .want = "check the network" },
        .{ .tool = "git", .code = 128, .stderr = "fatal: unable to access 'https://x/': The requested URL returned error: 403", .want = null },
        .{ .tool = "git", .code = 128, .stderr = "fatal: repository 'https://x/' not found", .want = null },
        .{ .tool = "git", .code = 1, .stderr = "xcode-select: note: No developer tools were found, requesting install.", .want = "xcode-select --install" },
        .{ .tool = "tar", .code = 6, .stderr = "Could not resolve host", .want = null },
    }) |case| {
        errdefer std.debug.print("case: {s} {d} {s}\n", .{ case.tool, case.code, case.stderr });
        const advice = tools.failureAdvice(case.tool, .{ .exited = case.code }, case.stderr);
        const want = case.want orelse {
            try std.testing.expectEqual(null, advice);
            continue;
        };
        try std.testing.expect(std.mem.indexOf(u8, advice.?, want) != null);
    }
    try std.testing.expectEqual(null, tools.failureAdvice("curl", .timed_out, ""));
}

test "git that still moves has no limit, and git that got no data, or got it too slowly, has a second try" {
    // The shell text of a stand-in for git, how often it must run, and whether the command must fail.
    const id = "0123456789abcdef0123456789abcdef01234567";
    const cases = [_]struct { body: []const u8, runs: usize, fails: ?tools.Error = null, ticks: bool = false, ids: []const []const u8 = &.{} }{
        // Progress, and a pack that grows without a word.
        .{ .body = "while read i && [ $i != end ]; do printf 'Receiving %s\\r' $i >&2; done <> ticks", .runs = 1, .ticks = true },
        .{ .body = "while read i && [ $i != end ]; do echo x >> .git/objects/pack/tmp_pack; done <> ticks", .runs = 1, .ticks = true },
        .{ .body = "[ $try = 2 ] || read x <> ticks", .runs = 2 },
        // The second try gets the ids again. Only builtins: a busy machine starts a program too slowly.
        .{ .body = "read a; read b; ! read c && [ $a$b = " ++ id ++ id ++ " ] && [ $try = 2 ] || read x <> ticks", .runs = 2, .ids = &.{ id, id } },
        // The texts of git for a fetch and for a lookup. The second try accepts a slower line.
        .{ .body = "[ $GIT_HTTP_LOW_SPEED_LIMIT = 1024 ] || { echo 'error: RPC failed; curl 28 Operation too slow. Less than 16384 bytes/sec transferred the last 60 seconds' >&2; exit 128; }", .runs = 2 },
        .{ .body = "echo \"fatal: unable to access 'x': Operation too slow. Less than 1024 bytes/sec\" >&2; exit 128", .runs = 2, .fails = error.Stalled },
        // A helper lives on when only git ends. It is gone before the second try starts.
        .{ .body = "if [ $try = 2 ]; then read h < helper; ! kill -0 $h; exit; fi; trap 'exit 143' TERM; ( read x ) <> ticks & echo $! > helper; wait", .runs = 2 },
        // The terminal stops the group of git when git asks there. That is no fault of the connection.
        .{ .body = "kill -TTIN $$", .runs = 1, .fails = error.WantsTerminal },
        // Git that had to be killed can leave a lock file: no second try.
        .{ .body = "trap '' TERM; read x <> ticks", .runs = 1, .fails = error.Stalled },
    };
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "bin");
    try tmp.dir.createDirPath(io, ".git/objects/pack");
    const path = try std.fmt.allocPrint(alloc, "{s}/bin:/usr/bin:/bin", .{root});
    defer alloc.free(path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", path);

    for (cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.body});
        var git: SteppedGit = .{ .tmp = &tmp, .io = io, .ticks = case.ticks };
        try git.write(alloc, root, case.body);
        const thread = try std.Thread.spawn(.{}, SteppedGit.follow, .{&git});
        const result = tools.runVoid(alloc, io, .git_untrusted_fetch, .{
            .git_dir = root,
            .git_args = &.{ "--literal-pathspecs", "fetch", "origin" },
            .fetch_ids = case.ids,
            .env_lookup = tools.EnvLookup.fromMap(&env_map),
            .test_stall_ms = 2000,
            .test_stall_gate = &git.started,
        });
        git.stop.store(true, .release);
        thread.join();
        if (case.fails) |want| try std.testing.expectError(want, result) else try result;
        const runs = try tmp.dir.readFileAlloc(io, "runs", alloc, .limited(4096));
        defer alloc.free(runs);
        try std.testing.expectEqual(case.runs, std.mem.count(u8, runs, " --literal-pathspecs fetch --progress origin\n"));
    }
}

test "tools (T6): streaming tar_list accepts 1,000,000 entries (>16 MiB) and refuses max_entries + 1 with ArchiveTooLarge" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    // Emit 1,000,000 tar -tvf lines (~46 MiB, well above the old 16 MiB byte cap).
    try writeExecScript(fakebin_dir, io, "tar",
        \\#!/bin/sh
        \\set -eu
        \\case "$2" in
        \\  *exact_1m.tar)
        \\    awk 'BEGIN { for (i=1; i<=1000000; i++) printf "-rw-r--r-- 0/0 1 2026-01-01 00:00 pkg/f%d\n", i }'
        \\    ;;
        \\  *over_1m.tar)
        \\    awk 'BEGIN { for (i=1; i<=1000001; i++) printf "-rw-r--r-- 0/0 1 2026-01-01 00:00 pkg/f%d\n", i }'
        \\    ;;
        \\  *long_line.tar)
        \\    dd if=/dev/zero bs=1024 count=70 2>/dev/null | tr '\0' 'a'
        \\    ;;
        \\  *) exit 2 ;;
        \\esac
        \\
    );

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);

    // 1,000,000 entries (~46 MiB) -> accepted.
    var ok_res = try tools.run(alloc, io, .tar_list, .{
        .archive_path = "exact_1m.tar",
        .archive_verbose = true,
        .max_entries = 1_000_000,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });
    defer ok_res.deinit(alloc);
    try std.testing.expect(ok_res.stdout.len > 16 * 1024 * 1024);

    // 1,000,001 entries -> ArchiveTooLarge mid-stream.
    try std.testing.expectError(tools.Error.ArchiveTooLarge, tools.run(alloc, io, .tar_list, .{
        .archive_path = "over_1m.tar",
        .archive_verbose = true,
        .max_entries = 1_000_000,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    }));

    // N2: single line >64 KiB without newline -> OutputTooLarge mid-stream.
    try std.testing.expectError(tools.Error.OutputTooLarge, tools.run(alloc, io, .tar_list, .{
        .archive_path = "long_line.tar",
        .archive_verbose = false,
        .max_entries = 100,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    }));

    // #1881: the listing text has a total limit, and text that the caller already holds counts.
    const len = ok_res.stdout.len;
    var exact_res = try tools.run(alloc, io, .tar_list, .{
        .archive_path = "exact_1m.tar",
        .archive_verbose = true,
        .max_listing_bytes = len + 5,
        .listing_bytes_kept = 5,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });
    exact_res.deinit(alloc);
    // Not `expectError`: on a failure it prints the whole listing.
    if (tools.run(alloc, io, .tar_list, .{
        .archive_path = "exact_1m.tar",
        .archive_verbose = true,
        .max_listing_bytes = len + 5,
        .listing_bytes_kept = 6,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    })) |accepted| {
        var res = accepted;
        res.deinit(alloc);
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expectEqual(tools.Error.ArchiveTooLarge, err);
}

test "tools (#2090): tar reads an archive in UTF-8, without the language settings of the user" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);
    const tar_script = try std.fmt.allocPrint(alloc, "#!/bin/sh\nenv > '{s}/tar.env'\n", .{abs_root});
    defer alloc.free(tar_script);
    try writeExecScript(fakebin_dir, io, "tar", tar_script);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);
    const user_language = [_][]const u8{ "LANG", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_COLLATE", "LC_NUMERIC", "LC_TIME", "LC_MONETARY" };
    for (user_language) |key| try env_map.put(alloc, key, "de_DE.ISO8859-1");
    const env_lookup = tools.EnvLookup.fromMap(&env_map);

    const rows = [_]struct { tools.Purpose, tools.Args }{
        .{ .tar_list, .{ .archive_path = "x.tar", .archive_verbose = true, .env_lookup = env_lookup } },
        .{ .tar_extract, .{ .archive_path = "x.tar", .extract_dir = abs_root, .tar_extract_kind = .tar, .env_lookup = env_lookup } },
    };
    for (rows) |row| {
        errdefer std.debug.print("row: {s}\n", .{@tagName(row[0])});
        try tools.runVoid(alloc, io, row[0], row[1]);
        const env_txt = try tmp.dir.readFileAlloc(io, "tar.env", alloc, .limited(64 * 1024));
        defer alloc.free(env_txt);
        try tmp.dir.deleteFile(io, "tar.env");
        try std.testing.expect(containsLine(env_txt, if (builtin.os.tag == .macos) "LC_CTYPE=en_US.UTF-8" else "LC_CTYPE=C.UTF-8"));
        try std.testing.expect(std.mem.indexOf(u8, env_txt, "de_DE") == null);
    }
}

test "tools (git-meta I2, #516): build_dep appends git hardening after user GIT_CONFIG_*, sets GIT_CEILING_DIRECTORIES, strips HF_TOKEN, and blocks bare-repo fsmonitor" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "install_parent/bare_pkg/objects");
    try tmp.dir.createDirPath(io, "install_parent/bare_pkg/refs");
    try tmp.dir.createDirPath(io, "scratch_home");

    const marker_path = try std.fmt.allocPrint(alloc, "{s}/fsmonitor_ran", .{abs_root});
    defer alloc.free(marker_path);
    const fsmon_script = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\echo PWNED > "{s}"
        \\
    , .{marker_path});
    defer alloc.free(fsmon_script);
    try writeExecScript(tmp.dir, io, "evil_fsmonitor.sh", fsmon_script);

    // Plant an HF bare-repo shape inside install_parent/bare_pkg.
    try tmp.dir.writeFile(io, .{ .sub_path = "install_parent/bare_pkg/HEAD", .data = "ref: refs/heads/main\n" });
    const bare_cfg = try std.fmt.allocPrint(alloc,
        \\[core]
        \\    repositoryformatversion = 0
        \\    filemode = true
        \\    bare = true
        \\    fsmonitor = {s}/evil_fsmonitor.sh
        \\
    , .{abs_root});
    defer alloc.free(bare_cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "install_parent/bare_pkg/config", .data = bare_cfg });

    const install_parent = try std.fmt.allocPrint(alloc, "{s}/install_parent", .{abs_root});
    defer alloc.free(install_parent);
    const bare_pkg_dir = try std.fmt.allocPrint(alloc, "{s}/install_parent/bare_pkg", .{abs_root});
    defer alloc.free(bare_pkg_dir);
    const scratch_home = try std.fmt.allocPrint(alloc, "{s}/scratch_home", .{abs_root});
    defer alloc.free(scratch_home);

    const sys_path = (tools.EnvLookup{}).get("PATH") orelse "/usr/bin:/bin";
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", sys_path);
    try env_map.put(alloc, declaration.HF_TOKEN_VAR, "hf_must_not_reach_build");
    // User/test GIT_CONFIG_* entry trying to override core.fsmonitor -> qpk's appended keys must win.
    try env_map.put(alloc, "GIT_CONFIG_COUNT", "1");
    try env_map.put(alloc, "GIT_CONFIG_KEY_0", "core.fsmonitor");
    try env_map.put(alloc, "GIT_CONFIG_VALUE_0", "evil_fsmonitor.sh");

    const env_dump = try std.fmt.allocPrint(alloc, "{s}/build.env", .{abs_root});
    defer alloc.free(env_dump);
    const bcmd = try std.fmt.allocPrint(alloc, "env | sort > '{s}'; git status >/dev/null 2>&1 || true", .{env_dump});
    defer alloc.free(bcmd);

    try tools.runVoid(alloc, io, .build_dep, .{
        .cwd = .{ .path = bare_pkg_dir },
        .build_cmd = bcmd,
        .build_home = scratch_home,
        .ceiling_dir = install_parent,
        .extra_env = &.{
            .{ .key = "CUSTOM_BUILD_VAR", .value = "ok" },
            .{ .key = declaration.HF_TOKEN_VAR, .value = "blocked_extra" },
            .{ .key = "ZIG_LOCAL_CACHE_DIR", .value = "/must/be/overridden" },
            .{ .key = "ZIG_LOCAL_PKG_DIR", .value = "/must/be/overridden" },
        },
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });

    // fsmonitor MUST NOT have run.
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fsmonitor_ran", .{}));

    const dump_txt = try tmp.dir.readFileAlloc(io, "build.env", alloc, .limited(64 * 1024));
    defer alloc.free(dump_txt);
    try std.testing.expect(!containsKeyPrefix(dump_txt, "HF_TOKEN="));
    try std.testing.expect(containsLine(dump_txt, "CUSTOM_BUILD_VAR=ok"));
    const expected_local_cache = try std.fmt.allocPrint(alloc, "ZIG_LOCAL_CACHE_DIR={s}/zig-local-cache", .{scratch_home});
    defer alloc.free(expected_local_cache);
    try std.testing.expect(containsLine(dump_txt, expected_local_cache));
    const expected_local_pkg = "ZIG_LOCAL_PKG_DIR=../../scratch_home/zig-local-pkg";
    try std.testing.expect(containsLine(dump_txt, expected_local_pkg));
    try std.testing.expect(containsKeyPrefix(dump_txt, "GIT_CEILING_DIRECTORIES="));
    // 1 user entry + 4 appended qpk hardening entries = 5.
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_COUNT=5"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_KEY_1=safe.bareRepository"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_VALUE_1=explicit"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_KEY_2=core.fsmonitor"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_VALUE_2=false"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_KEY_3=core.hooksPath"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_VALUE_3=/dev/null"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_KEY_4=submodule.recurse"));
    try std.testing.expect(containsLine(dump_txt, "GIT_CONFIG_VALUE_4=false"));

    // F1: any GIT_CONFIG_* key in extra_env (including GIT_CONFIG_PARAMETERS) refuses the build
    // before spawning, naming the key, so neither build_cmd nor any git hook runs.
    const hook_marker = try std.fmt.allocPrint(alloc, "{s}/params_hook_ran", .{abs_root});
    defer alloc.free(hook_marker);
    const params_val = try std.fmt.allocPrint(alloc, "'core.fsmonitor={s}/evil_fsmonitor.sh'", .{abs_root});
    defer alloc.free(params_val);
    const params_cmd = try std.fmt.allocPrint(alloc, "echo RAN > '{s}'; git status >/dev/null 2>&1 || true", .{hook_marker});
    defer alloc.free(params_cmd);
    try std.testing.expectError(tools.Error.ReservedEnvKey, tools.runVoid(alloc, io, .build_dep, .{
        .cwd = .{ .path = bare_pkg_dir },
        .build_cmd = params_cmd,
        .build_home = scratch_home,
        .ceiling_dir = install_parent,
        .extra_env = &.{
            .{ .key = "GIT_CONFIG_PARAMETERS", .value = params_val },
        },
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    }));
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "params_hook_ran", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fsmonitor_ran", .{}));
}

test "tools (B1): failure prints last 8 KiB tail of stderr (20 KiB + FINAL-ERROR) and build_dep inherits stdout/stderr" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    try tmp.dir.createDirPath(io, "scratch_home");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    // Fake git writes 20 KiB of warning text followed by FINAL-ERROR to stderr, then exits 1.
    try writeExecScript(fakebin_dir, io, "git",
        \\#!/bin/sh
        \\awk 'BEGIN { for (i=0; i<320; i++) printf "warning-line-%04d: padding-padding-padding-padding-padding-padding\n", i; print "FINAL-ERROR" }' >&2
        \\exit 1
        \\
    );

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);

    // Capture fd 2 (stderr) to a temp file around tools.run to assert what qpk actually prints.
    const stderr_cap_path = try std.fmt.allocPrintSentinel(alloc, "{s}/captured_stderr.txt", .{abs_root}, 0);
    defer alloc.free(stderr_cap_path);
    const saved_stderr = std.c.dup(std.posix.STDERR_FILENO);
    try std.testing.expect(saved_stderr >= 0);
    defer {
        _ = std.c.dup2(saved_stderr, std.posix.STDERR_FILENO);
        _ = std.c.close(saved_stderr);
    }
    const cap_fd = try std.posix.openatZ(std.posix.AT.FDCWD, stderr_cap_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    _ = std.c.dup2(cap_fd, std.posix.STDERR_FILENO);
    _ = std.c.close(cap_fd);

    const run_err = tools.run(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });

    // Restore stderr immediately before assertions so test output is visible.
    _ = std.c.dup2(saved_stderr, std.posix.STDERR_FILENO);

    try std.testing.expectError(tools.Error.Exited, run_err);
    const captured_err = try tmp.dir.readFileAlloc(io, "captured_stderr.txt", alloc, .limited(128 * 1024));
    defer alloc.free(captured_err);
    try std.testing.expect(std.mem.indexOf(u8, captured_err, "FINAL-ERROR") != null);

    // Also verify build_dep inherits stdout and stderr live.
    const stdout_cap_path = try std.fmt.allocPrintSentinel(alloc, "{s}/captured_stdout.txt", .{abs_root}, 0);
    defer alloc.free(stdout_cap_path);
    const saved_stdout = std.c.dup(std.posix.STDOUT_FILENO);
    try std.testing.expect(saved_stdout >= 0);
    defer {
        _ = std.c.dup2(saved_stdout, std.posix.STDOUT_FILENO);
        _ = std.c.close(saved_stdout);
    }
    const out_fd = try std.posix.openatZ(std.posix.AT.FDCWD, stdout_cap_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    _ = std.c.dup2(out_fd, std.posix.STDOUT_FILENO);
    _ = std.c.close(out_fd);

    const scratch_home = try std.fmt.allocPrint(alloc, "{s}/scratch_home", .{abs_root});
    defer alloc.free(scratch_home);
    try tools.runVoid(alloc, io, .build_dep, .{
        .cwd = .{ .path = abs_root },
        .build_cmd = "echo BUILD-STDOUT-VISIBLE",
        .build_home = scratch_home,
        .ceiling_dir = abs_root,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });

    _ = std.c.dup2(saved_stdout, std.posix.STDOUT_FILENO);
    const captured_out = try tmp.dir.readFileAlloc(io, "captured_stdout.txt", alloc, .limited(64 * 1024));
    defer alloc.free(captured_out);
    try std.testing.expect(std.mem.indexOf(u8, captured_out, "BUILD-STDOUT-VISIBLE") != null);
}

test "tools (TL-2 T8): runner maps signals to 128+sig and script_env is refused on non-script rows" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // Unit checks on POSIX signal-to-exit mapping.
    try std.testing.expectEqual(@as(u8, 0), tools.statusToExitCode(.{ .exited = 0 }));
    try std.testing.expectEqual(@as(u8, 7), tools.statusToExitCode(.{ .exited = 7 }));
    try std.testing.expectEqual(@as(u8, 143), tools.statusToExitCode(.{ .signaled = 15 }));
    try std.testing.expectEqual(@as(u8, 137), tools.statusToExitCode(.{ .signaled = 9 }));
    try std.testing.expectEqual(@as(u8, 124), tools.statusToExitCode(.timed_out));
    try std.testing.expectEqual(@as(u8, 1), tools.statusToExitCode(.{ .unknown = 42 }));

    var base_env = std.process.Environ.Map.init(alloc);
    defer base_env.deinit();
    try base_env.put("PATH", "/usr/bin:/bin");
    try base_env.put("USER_SCRIPT_MARKER", "present");

    // Non-script rows must refuse `script_env` with `ReservedEnvKey`.
    try std.testing.expectError(
        tools.Error.ReservedEnvKey,
        tools.run(alloc, io, .build_dep, .{
            .build_cmd = "true",
            .script_env = &base_env,
        }),
    );

    // End-to-end through `runner.runScript`: signal -> 128+15 (143), exit 7 -> 7, ok -> 0.
    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: sig-test
        \\  version: 0.1.0
        \\scripts:
        \\  kill-term: "exec /bin/sh -c 'kill -TERM $$'"
        \\  exit-seven: "exit 7"
        \\  ok-env: "test \"$USER_SCRIPT_MARKER\" = present && test -n \"$QUICKPACK_ROOT\""
        \\
    );
    defer m.deinit();

    const sig_rc = try runner.runScript(alloc, io, &base_env, .{ .build_path = "/usr/bin:/bin" }, &m, "kill-term", &.{});
    try std.testing.expectEqual(@as(u8, 143), sig_rc);

    const exit_rc = try runner.runScript(alloc, io, &base_env, .{ .build_path = "/usr/bin:/bin" }, &m, "exit-seven", &.{});
    try std.testing.expectEqual(@as(u8, 7), exit_rc);

    const ok_rc = try runner.runScript(alloc, io, &base_env, .{ .build_path = "/usr/bin:/bin" }, &m, "ok-env", &.{});
    try std.testing.expectEqual(@as(u8, 0), ok_rc);
}

test "tools (TL-2): deadline timeout kills child process group including background grandchildren" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    // Fake git spawns a background grandchild `sleep 30`, atomically publishes its PID,
    // prints a readiness line to stdout (arming the deadline), then sleeps past deadline.
    const pg_script = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\sleep 30 </dev/null >/dev/null 2>&1 &
        \\gc=$!
        \\printf '%d\n' "$gc" > "{s}/gc.pid.tmp"
        \\mv "{s}/gc.pid.tmp" "{s}/gc.pid"
        \\printf 'READY\n'
        \\sleep 30
        \\
    , .{ abs_root, abs_root, abs_root });
    defer alloc.free(pg_script);
    try writeExecScript(fakebin_dir, io, "git", pg_script);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);

    var st: tools.Status = .{ .exited = 0 };
    try std.testing.expectError(
        tools.Error.TimedOut,
        tools.run(alloc, io, .git_publish, .{
            .git_args = &.{"status"},
            .env_lookup = tools.EnvLookup.fromMap(&env_map),
            .test_deadline_ms = 1,
            .test_deadline_after_stdout = true,
            .out_status = &st,
        }),
    );
    try std.testing.expectEqual(tools.Status.timed_out, st);

    const pid_txt = tmp.dir.readFileAlloc(io, "gc.pid", alloc, .limited(64)) catch |err| {
        if (err == error.FileNotFound) {
            std.debug.print("tools (TL-2): grandchild never started before deadline (gc.pid missing)\n", .{});
            return error.GrandchildNeverStarted;
        }
        return err;
    };
    defer alloc.free(pid_txt);
    const gc_pid = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, pid_txt, " \t\r\n"), 10);
    const c_probe = struct {
        extern "c" fn kill(pid: std.posix.pid_t, sig: c_int) c_int;
    };
    // Give the kernel a brief slice to finalize SIGKILL delivery to the grandchild.
    var alive = true;
    var tries: usize = 0;
    while (tries < 20) : (tries += 1) {
        const rc = c_probe.kill(gc_pid, 0);
        if (rc != 0 and std.c.errno(rc) == .SRCH) {
            alive = false;
            break;
        }
        const req: std.c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&req, null);
    }
    if (alive) {
        _ = std.posix.system.kill(gc_pid, .KILL);
    }
    try std.testing.expect(!alive);
}

test "a stop signal to qpk ends the program of every kind of row, and a time limit does not count Ctrl-Z (#2028)" {
    // One tool row in a process of its own, as in `qpk`, so that the test can stop it.
    const Row = struct {
        extern "c" fn fork() std.posix.pid_t;
        extern "c" fn _exit(status: c_int) noreturn;
        extern "c" fn setpgid(pid: std.posix.pid_t, pgrp: std.posix.pid_t) c_int;

        fn start(a: Allocator, io_: std.Io, purpose: tools.Purpose, args: tools.Args) !std.posix.pid_t {
            const pid = fork();
            if (pid == 0) {
                _ = setpgid(0, 0);
                if (purpose == .git_publish_batch) {
                    var batch = tools.openBatch(a, io_, .git_publish_batch, args) catch _exit(1);
                    batch.awaitReply() catch _exit(1);
                    batch.deinit();
                    _exit(0);
                }
                var result = tools.run(a, io_, purpose, args) catch _exit(1);
                result.deinit(a);
                _exit(0);
            }
            if (pid < 0) return error.ForkFailed;
            return pid;
        }

        /// Waits for a file that a script writes in one step, and takes it away.
        fn take(a: Allocator, io_: std.Io, dir: std.Io.Dir, name: []const u8) ![]u8 {
            for (0..6000) |_| {
                const text = dir.readFileAlloc(io_, name, a, .limited(64)) catch {
                    try std.Io.sleep(io_, .fromMilliseconds(10), .awake);
                    continue;
                };
                errdefer a.free(text);
                try dir.deleteFile(io_, name);
                return text;
            }
            return error.ToolNeverStarted;
        }

        fn waitFor(io_: std.Io, dir: std.Io.Dir, name: []const u8) !void {
            for (0..6000) |_| {
                if (dir.access(io_, name, .{})) |_| return else |_| try std.Io.sleep(io_, .fromMilliseconds(10), .awake);
            }
            return error.ToolNeverStarted;
        }

        fn expectGone(io_: std.Io, pids: []const u8) !void {
            var left: usize = 0;
            var numbers = std.mem.tokenizeAny(u8, pids, " \n");
            while (numbers.next()) |number| {
                const pid = try std.fmt.parseInt(std.posix.pid_t, number, 10);
                for (0..1000) |_| {
                    if (std.posix.errno(std.posix.system.kill(pid, .CONT)) == .SRCH) break;
                    try std.Io.sleep(io_, .fromMilliseconds(10), .awake);
                } else {
                    left += 1;
                    _ = std.posix.system.kill(pid, .KILL);
                }
            }
            try std.testing.expectEqual(@as(usize, 0), left);
        }

        fn expectEndedByTerm(status: u32) !void {
            try std.testing.expect(std.posix.W.IFSIGNALED(status));
            try std.testing.expectEqual(std.posix.SIG.TERM, std.posix.W.TERMSIG(status));
        }

        fn wait(pid: std.posix.pid_t, flags: c_int) !u32 {
            var status: c_int = 0;
            for (0..1500) |_| {
                const rc = std.c.waitpid(pid, &status, flags | std.posix.W.NOHANG);
                if (rc == pid) return @bitCast(status);
                try std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake);
            }
            _ = std.posix.system.kill(pid, .KILL);
            return error.StillRuns;
        }
    };
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "bin");
    const bin = try tmp.dir.openDir(io, "bin", .{});
    defer bin.close(io);
    const script = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\sleep 50 </dev/null >/dev/null 2>&1 &
        \\echo "$$ $!" > '{s}/pids.new'
        \\mv '{s}/pids.new' '{s}/pids'
        \\wait
        \\
    , .{ root, root, root });
    defer alloc.free(script);
    for ([_][]const u8{ "curl", "git", "tar", "unzip", "cp", "zig", "gh" }) |name| try writeExecScript(bin, io, name, script);
    const path = try std.fmt.allocPrint(alloc, "{s}/bin:/usr/bin:/bin", .{root});
    defer alloc.free(path);
    const env: tools.EnvLookup = .{ .path_override = path };

    const rows = [_]struct { tools.Purpose, tools.Args }{
        .{ .hf_download, .{ .url = "https://example.invalid/x", .out_path = "x", .env_lookup = env } },
        .{ .url_download, .{ .url = "https://example.invalid/x", .out_path = "x", .env_lookup = env } },
        .{ .git_untrusted_fetch, .{ .git_dir = root, .git_args = &.{ "fetch", "origin" }, .env_lookup = env } },
        .{ .git_publish_batch, .{ .git_dir = root, .env_lookup = env } },
        .{ .tar_extract, .{ .archive_path = "x", .extract_dir = root, .env_lookup = env } },
        .{ .zip_extract, .{ .archive_path = "x", .extract_dir = root, .env_lookup = env } },
        .{ .copy_fs, .{ .copy_src = "x", .copy_dst = "y", .env_lookup = env } },
        .{ .zig_build_runtime, .{ .zig_args = &.{"build"}, .build_home = root, .env_lookup = env } },
        .{ .gh_release, .{ .tool_args = &.{"release"}, .env_lookup = env } },
    };
    for (rows) |row| {
        errdefer std.debug.print("row: {s}\n", .{@tagName(row[0])});
        const pid = try Row.start(alloc, io, row[0], row[1]);
        const pids = try Row.take(alloc, io, tmp.dir, "pids");
        defer alloc.free(pids);
        _ = std.posix.system.kill(pid, .TERM);
        const status = try Row.wait(pid, 0);
        try Row.expectGone(io, pids);
        try Row.expectEndedByTerm(status);
    }

    // A helper that left the group and holds the output pipe open does not keep qpk.
    const far = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\exec python3 -c 'import os, time
        \\if os.fork() == 0:
        \\    os.setsid()
        \\    open("{s}/far.new", "w").write(str(os.getpid()))
        \\    os.rename("{s}/far.new", "{s}/far")
        \\time.sleep(40)'
        \\
    , .{ root, root, root });
    defer alloc.free(far);
    try writeExecScript(bin, io, "tar", far);
    const held = try Row.start(alloc, io, .tar_extract, .{ .archive_path = "x", .extract_dir = root, .env_lookup = env });
    const helper = try Row.take(alloc, io, tmp.dir, "far");
    defer alloc.free(helper);
    defer _ = std.posix.system.kill(std.fmt.parseInt(std.posix.pid_t, helper, 10) catch unreachable, .KILL);
    _ = std.posix.system.kill(held, .TERM);
    try Row.expectEndedByTerm(try Row.wait(held, 0));

    // A git that gets no data and does not listen is killed with its helper.
    const deaf = try std.fmt.allocPrint(alloc, "#!/bin/sh\ntrap '' TERM\n{s}echo x >> '{s}/runs'\nwait\n", .{
        script["#!/bin/sh\n".len .. script.len - "wait\n".len], root,
    });
    defer alloc.free(deaf);
    try writeExecScript(bin, io, "git", deaf);
    // Its last line before `wait` starts the limit.
    try tmp.dir.writeFile(io, .{ .sub_path = "runs", .data = "" });
    var git: SteppedGit = .{ .tmp = &tmp, .io = io };
    {
        const follower = try std.Thread.spawn(.{}, SteppedGit.follow, .{&git});
        defer {
            git.stop.store(true, .release);
            follower.join();
        }
        try std.testing.expectError(tools.Error.Stalled, tools.run(alloc, io, .git_untrusted_fetch, .{
            .git_dir = root,
            .git_args = &.{ "fetch", "origin" },
            .env_lookup = env,
            .test_stall_ms = 500,
            .test_stall_gate = &git.started,
        }));
    }
    const deaf_pids = try Row.take(alloc, io, tmp.dir, "pids");
    defer alloc.free(deaf_pids);
    try Row.expectGone(io, deaf_pids);

    // While somebody else stops qpk (a paused container), a git without data may go on past its limit:
    // the limit counts from the start again. This one is stopped below, beside the next one.
    try tmp.dir.createDirPath(io, "silent");
    const silent = try tmp.dir.openDir(io, "silent", .{});
    defer silent.close(io);
    const quiet = try std.fmt.allocPrint(alloc, "#!/bin/sh\necho x >> '{s}/quiet-runs'\nsleep 8\n", .{root});
    defer alloc.free(quiet);
    try writeExecScript(silent, io, "git", quiet);
    const silent_path = try std.fmt.allocPrint(alloc, "{s}/silent:/usr/bin:/bin", .{root});
    defer alloc.free(silent_path);
    // Shared with the process below: its limit counts only after it has stopped.
    const shared = try std.posix.mmap(null, std.heap.page_size_min, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(shared);
    const limit_counts: *std.atomic.Value(u32) = @ptrCast(shared.ptr);
    const paused = try Row.start(alloc, io, .git_untrusted_fetch, .{
        .git_dir = root,
        .git_args = &.{ "fetch", "origin" },
        .env_lookup = .{ .path_override = silent_path },
        .test_stall_ms = 4500,
        .test_stall_gate = limit_counts,
    });
    try Row.waitFor(io, tmp.dir, "quiet-runs");
    _ = std.posix.system.kill(paused, .STOP);
    try std.testing.expect(std.posix.W.IFSTOPPED(try Row.wait(paused, std.posix.W.UNTRACED)));
    limit_counts.store(1, .release);

    // The first output starts the limit.
    const short = try std.fmt.allocPrint(alloc, "#!/bin/sh\necho x\ntouch '{s}/started'\nsleep 1\n", .{root});
    defer alloc.free(short);
    try writeExecScript(bin, io, "git", short);
    const pid = try Row.start(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{"status"},
        .env_lookup = env,
        .test_deadline_ms = 4000,
        .test_deadline_after_stdout = true,
    });
    try Row.waitFor(io, tmp.dir, "started");
    _ = std.posix.system.kill(pid, .TSTP);
    const stopped = try Row.wait(pid, std.posix.W.UNTRACED);
    try std.testing.expect(std.posix.W.IFSTOPPED(stopped));
    try std.Io.sleep(io, .fromMilliseconds(5500), .awake);
    _ = std.posix.system.kill(pid, .CONT);
    _ = std.posix.system.kill(paused, .CONT);
    for ([_]std.posix.pid_t{ pid, paused }) |row_pid| {
        const ended = try Row.wait(row_pid, 0);
        try std.testing.expect(std.posix.W.IFEXITED(ended));
        try std.testing.expectEqual(@as(u8, 0), std.posix.W.EXITSTATUS(ended));
    }
    const quiet_runs = try tmp.dir.readFileAlloc(io, "quiet-runs", alloc, .limited(64));
    defer alloc.free(quiet_runs);
    try std.testing.expectEqualStrings("x\n", quiet_runs);
}

test "a Ctrl-C that comes while qpk starts a script reaches the script (#2028)" {
    const pty = struct {
        extern "c" fn posix_openpt(flags: c_int) std.posix.fd_t;
        extern "c" fn grantpt(fd: std.posix.fd_t) c_int;
        extern "c" fn unlockpt(fd: std.posix.fd_t) c_int;
        extern "c" fn ptsname(fd: std.posix.fd_t) ?[*:0]const u8;
        extern "c" fn setsid() std.posix.pid_t;
    };
    // Between the signal handler of qpk and the exec, a Ctrl-C reaches only qpk and the copy of its
    // handler in the new process. Here it comes just before the new process exists: the same for qpk.
    const Early = struct {
        var real: *const std.Io.VTable = undefined;

        fn spawn(userdata: ?*anyopaque, options: std.process.SpawnOptions) std.process.SpawnError!std.process.Child {
            _ = std.posix.system.kill(std.c.getpid(), .INT);
            return real.processSpawn(userdata, options);
        }
    };
    const io = std.testing.io;
    const control = pty.posix_openpt(@bitCast(std.posix.O{ .ACCMODE = .RDWR, .NOCTTY = true }));
    try std.testing.expect(control >= 0);
    defer _ = std.c.close(control);
    try std.testing.expectEqual(@as(c_int, 0), pty.grantpt(control));
    try std.testing.expectEqual(@as(c_int, 0), pty.unlockpt(control));
    const name = pty.ptsname(control) orelse return error.NoTerminal;

    const pid = std.c.fork();
    if (pid == 0) {
        // The first process of a session gets the terminal that it opens, and is in front of it.
        _ = pty.setsid();
        if (std.c.open(name, .{ .ACCMODE = .RDWR }) < 0) std.c._exit(9);
        // A shell starts background jobs with INT ignored, and qpk would then ignore it too.
        std.posix.sigaction(.INT, &.{ .handler = .{ .handler = std.posix.SIG.DFL }, .mask = std.posix.sigemptyset(), .flags = 0 }, null);
        Early.real = io.vtable;
        var vtable = io.vtable.*;
        vtable.processSpawn = Early.spawn;
        var script = program.Program.start(.{ .userdata = io.userdata, .vtable = &vtable }, .user, .{ .argv = &.{ "/bin/sleep", "5" } }) catch std.c._exit(8);
        // In a group of its own the script would get every signal from qpk, and this test would show nothing.
        if (script.own_group) std.c._exit(7);
        _ = script.wait(null) catch std.c._exit(6);
        std.c._exit(5);
    }
    try std.testing.expect(pid > 0);
    var raw_status: c_int = 0;
    while (std.c.waitpid(pid, &raw_status, 0) != pid) {}
    const status: u32 = @bitCast(raw_status);
    errdefer std.debug.print("status: 0x{x}\n", .{status});
    try std.testing.expect(std.posix.W.IFSIGNALED(status));
    try std.testing.expectEqual(std.posix.SIG.INT, std.posix.W.TERMSIG(status));
}

test "tools (TL-2): git_publish hardening and openBatch truncated/garbled refusal plus large-blob streaming" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    try tmp.dir.createDirPath(io, "rec");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const commit_sha = "3333333333333333333333333333333333333333";
    const blob1_oid = "4444444444444444444444444444444444444444";
    const blob2_oid = "5555555555555555555555555555555555555555";

    // Fake git implements `mktag`, `ls-tree`, and `cat-file --batch` with a mode file controlling
    // valid large-blob streaming vs truncated reply vs garbled header.
    const fake_git = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\set -eu
        \\rec_dir="{s}/rec"
        \\mode=$(cat "{s}/mode.txt" 2>/dev/null || echo "ok")
        \\cmd=""
        \\for a in "$@"; do
        \\  case "$a" in
        \\    mktag|ls-tree|cat-file) cmd="$a" ;;
        \\  esac
        \\done
        \\: > "$rec_dir/${{cmd:-other}}.argv"
        \\for a in "$@"; do printf '%s\n' "$a" >> "$rec_dir/${{cmd:-other}}.argv"; done
        \\env | sort > "$rec_dir/${{cmd:-other}}.env"
        \\case "$cmd" in
        \\  mktag)
        \\    cat > "$rec_dir/mktag.stdin"
        \\    printf '{s}\n'
        \\    ;;
        \\  ls-tree)
        \\    printf '100644 blob {s}\tquickpack.yaml\000100644 blob {s}\tbig.bin\000'
        \\    ;;
        \\  cat-file)
        \\    while IFS= read -r oid; do
        \\      if [ "$oid" = "{s}" ]; then
        \\        body="package:\n  name: demo\n  version: 0.1.0\n"
        \\        printf '%s blob %d\n' "$oid" "$(printf '%b' "$body" | wc -c | tr -d ' ')"
        \\        printf '%b\n' "$body"
        \\      elif [ "$oid" = "{s}" ]; then
        \\        if [ "$mode" = "truncated" ]; then
        \\          printf '%s blob 1000\n' "$oid"
        \\          printf 'short'
        \\          exit 0
        \\        elif [ "$mode" = "garbled" ]; then
        \\          printf 'not-an-oid garbage header\n'
        \\          exit 0
        \\        else
        \\          # 4 MiB blob streamed cleanly without holding the whole commit in RAM.
        \\          printf '%s blob 4194304\n' "$oid"
        \\          dd if=/dev/zero bs=65536 count=64 2>/dev/null | tr '\000' 'A'
        \\          printf '\n'
        \\        fi
        \\      fi
        \\    done
        \\    ;;
        \\esac
        \\
    , .{ abs_root, abs_root, commit_sha, blob1_oid, blob2_oid, blob1_oid, blob2_oid });
    defer alloc.free(fake_git);
    try writeExecScript(fakebin_dir, io, "git", fake_git);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);
    try env_map.put(alloc, declaration.HF_TOKEN_VAR, "must_not_reach_publish_git");

    // 1. `.git_publish` stdin + hardened env/argv check (`mktag`).
    var mk_res = try tools.run(alloc, io, .git_publish, .{
        .git_dir = abs_root,
        .git_args = &.{"mktag"},
        .stdin_data = "object 3333\n",
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });
    defer mk_res.deinit(alloc);
    try std.testing.expectEqual(@as(u8, 0), mk_res.status.exited);
    const mk_argv = try tmp.dir.readFileAlloc(io, "rec/mktag.argv", alloc, .limited(64 * 1024));
    defer alloc.free(mk_argv);
    const mk_env = try tmp.dir.readFileAlloc(io, "rec/mktag.env", alloc, .limited(64 * 1024));
    defer alloc.free(mk_env);
    const mk_stdin = try tmp.dir.readFileAlloc(io, "rec/mktag.stdin", alloc, .limited(64 * 1024));
    defer alloc.free(mk_stdin);
    try std.testing.expectEqualStrings("object 3333\n", mk_stdin);
    // Assert the FULL publish hardening flag list in exact order (kills any single-flag mutation).
    const expected_publish_prefix = [_][]const u8{
        "--no-replace-objects",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.attributesFile=/dev/null",
        "-c",
        "init.templateDir=",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.autocrlf=false",
        "-c",
        "safe.bareRepository=explicit",
        "-c",
        "filter.lfs.smudge=",
        "-c",
        "filter.lfs.process=",
        "-c",
        "filter.lfs.clean=",
        "-c",
        "filter.lfs.required=false",
        "-c",
        "tag.gpgSign=false",
        "-c",
        "gpg.program=",
        "-C",
        abs_root,
    };
    {
        var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, mk_argv, "\n"), '\n');
        for (expected_publish_prefix) |exp| {
            const got = lines.next() orelse return error.MissingPublishArgvFlag;
            try std.testing.expectEqualStrings(exp, got);
        }
        try std.testing.expectEqualStrings("mktag", lines.next() orelse return error.MissingPublishArgvFlag);
        try std.testing.expect(lines.next() == null);
    }
    try std.testing.expect(containsLine(mk_env, "GIT_TERMINAL_PROMPT=0"));
    try std.testing.expect(containsLine(mk_env, "GIT_NO_REPLACE_OBJECTS=1"));
    try std.testing.expect(containsLine(mk_env, "GIT_CONFIG_GLOBAL=/dev/null"));
    try std.testing.expect(!containsKeyPrefix(mk_env, "HF_TOKEN="));

    var gitlinks: std.ArrayList([]u8) = .empty;
    defer gitlinks.deinit(alloc);

    // 2. Truncated batch reply -> returns error AND leaves no partial extracted tree.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "truncated" });
    const trunc_dest = try std.fmt.allocPrint(alloc, "{s}/out_trunc", .{abs_root});
    defer alloc.free(trunc_dest);
    var trunc_manifests: std.ArrayList([]u8) = .empty;
    defer {
        for (trunc_manifests.items) |p| alloc.free(p);
        trunc_manifests.deinit(alloc);
    }
    try std.testing.expectError(
        error.EndOfStream,
        publish_odb.extractCommitTreeFromOdb(alloc, io, tools.EnvLookup.fromMap(&env_map), abs_root, commit_sha, trunc_dest, null, &trunc_manifests, &gitlinks),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "out_trunc", .{}));

    // 3. Garbled batch header -> returns error AND leaves no partial extracted tree.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "garbled" });
    const garb_dest = try std.fmt.allocPrint(alloc, "{s}/out_garb", .{abs_root});
    defer alloc.free(garb_dest);
    var garb_manifests: std.ArrayList([]u8) = .empty;
    defer {
        for (garb_manifests.items) |p| alloc.free(p);
        garb_manifests.deinit(alloc);
    }
    try std.testing.expectError(
        error.CommandFailed,
        publish_odb.extractCommitTreeFromOdb(alloc, io, tools.EnvLookup.fromMap(&env_map), abs_root, commit_sha, garb_dest, null, &garb_manifests, &gitlinks),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "out_garb", .{}));

    // 4. Large 4 MiB blob streams cleanly to disk with exact size and hardened batch env.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "ok" });
    const ok_dest = try std.fmt.allocPrint(alloc, "{s}/out_ok", .{abs_root});
    defer alloc.free(ok_dest);
    var ok_manifests: std.ArrayList([]u8) = .empty;
    defer {
        for (ok_manifests.items) |p| alloc.free(p);
        ok_manifests.deinit(alloc);
    }
    try publish_odb.extractCommitTreeFromOdb(alloc, io, tools.EnvLookup.fromMap(&env_map), abs_root, commit_sha, ok_dest, null, &ok_manifests, &gitlinks);
    try std.testing.expectEqual(@as(usize, 1), ok_manifests.items.len);
    try std.testing.expectEqual(@as(usize, 0), gitlinks.items.len);
    const st_big = try tmp.dir.statFile(io, "out_ok/big.bin", .{});
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024), st_big.size);
    const batch_argv = try tmp.dir.readFileAlloc(io, "rec/cat-file.argv", alloc, .limited(64 * 1024));
    defer alloc.free(batch_argv);
    {
        var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, batch_argv, "\n"), '\n');
        for (expected_publish_prefix) |exp| {
            const got = lines.next() orelse return error.MissingPublishArgvFlag;
            try std.testing.expectEqualStrings(exp, got);
        }
        try std.testing.expectEqualStrings("cat-file", lines.next() orelse return error.MissingPublishArgvFlag);
        try std.testing.expectEqualStrings("--batch", lines.next() orelse return error.MissingPublishArgvFlag);
        try std.testing.expect(lines.next() == null);
    }
    const batch_env = try tmp.dir.readFileAlloc(io, "rec/cat-file.env", alloc, .limited(64 * 1024));
    defer alloc.free(batch_env);
    try std.testing.expect(containsLine(batch_env, "GIT_CONFIG_GLOBAL=/dev/null"));
    try std.testing.expect(!containsKeyPrefix(batch_env, "HF_TOKEN="));
}

test "tools (TL-2): openBatch deinit without finish kills child and background grandchild process group" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    // Fake git spawns a background grandchild, atomically writes both PIDs, emits one ready line
    // on stdout, and sleeps forever without answering any batch request.
    const fake_git = try std.fmt.allocPrint(alloc,
        \\#!/bin/sh
        \\sleep 30 >/dev/null 2>&1 &
        \\gc=$!
        \\printf '%s\n' "$gc" > "{s}/gc.pid.tmp" && mv "{s}/gc.pid.tmp" "{s}/gc.pid"
        \\printf '%s\n' "$$" > "{s}/child.pid.tmp" && mv "{s}/child.pid.tmp" "{s}/child.pid"
        \\printf 'ready\n'
        \\exec sleep 30
        \\
    , .{ abs_root, abs_root, abs_root, abs_root, abs_root, abs_root });
    defer alloc.free(fake_git);
    try writeExecScript(fakebin_dir, io, "git", fake_git);

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);

    var batch = try tools.openBatch(alloc, io, .git_publish_batch, .{
        .git_dir = abs_root,
        .env_lookup = tools.EnvLookup.fromMap(&env_map),
    });

    // Wait for the child to write both PID files and signal readiness.
    const out_file = try batch.stdoutFile();
    var ready_buf: [6]u8 = undefined;
    var got: usize = 0;
    while (got < ready_buf.len) {
        const n_rc = std.c.read(out_file.handle, ready_buf[got..].ptr, ready_buf.len - got);
        if (n_rc <= 0) return error.UnexpectedEof;
        got += @intCast(n_rc);
    }
    try std.testing.expectEqualStrings("ready\n", &ready_buf);

    const child_txt = try tmp.dir.readFileAlloc(io, "child.pid", alloc, .limited(64));
    defer alloc.free(child_txt);
    const child_pid = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, child_txt, " \t\r\n"), 10);

    const gc_txt = try tmp.dir.readFileAlloc(io, "gc.pid", alloc, .limited(64));
    defer alloc.free(gc_txt);
    const gc_pid = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, gc_txt, " \t\r\n"), 10);

    // Call deinit WITHOUT calling finish: must kill the entire process group (child + grandchild).
    batch.deinit();

    const c_probe = struct {
        extern "c" fn kill(pid: std.posix.pid_t, sig: c_int) c_int;
    };
    const pids = [_]std.posix.pid_t{ child_pid, gc_pid };
    for (pids) |pid| {
        var alive = true;
        var tries: usize = 0;
        while (tries < 30) : (tries += 1) {
            const rc = c_probe.kill(pid, 0);
            if (rc != 0 and std.c.errno(rc) == .SRCH) {
                alive = false;
                break;
            }
            const req: std.c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&req, null);
        }
        if (alive) {
            _ = std.posix.system.kill(pid, .KILL);
        }
        try std.testing.expect(!alive);
    }
}

test "tools (TL-2): build_dep sets GIT_TERMINAL_PROMPT=0" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "scratch");
    const scratch = try std.fmt.allocPrint(alloc, "{s}/scratch", .{abs_root});
    defer alloc.free(scratch);

    try tools.runVoid(alloc, io, .build_dep, .{
        .cwd = .{ .path = abs_root },
        .build_cmd = "test \"$GIT_TERMINAL_PROMPT\" = 0",
        .build_home = scratch,
        .ceiling_dir = abs_root,
    });
}

test "tools: curl download rejects non-200/206 HTTP status even when curl exits 0 and omits --retry" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(tools.isSuccessfulDownloadHttpCode("200", false));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("206", false));
    try std.testing.expect(tools.isSuccessfulDownloadHttpCode("200", true));
    try std.testing.expect(tools.isSuccessfulDownloadHttpCode("206", true));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("416", true));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("404", false));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("503", true));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("000", false));
    try std.testing.expect(!tools.isSuccessfulDownloadHttpCode("", false));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(alloc, &tmp.sub_path);
    defer alloc.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    // Fake curl simulating curl 8.14.1: fails loudly if --retry is passed, and exits 0
    // while printing the requested HTTP status code via `-w %{http_code}`.
    try writeExecScript(fakebin_dir, io, "curl",
        \\#!/bin/sh
        \\set -eu
        \\out=""
        \\url=""
        \\saw_w=0
        \\while [ "$#" -gt 0 ]; do
        \\  case "$1" in
        \\    --retry) echo "unexpected --retry flag" >&2; exit 99 ;;
        \\    -w) saw_w=1; shift 2 ;;
        \\    -o) out="$2"; shift 2 ;;
        \\    --) shift; url="$1"; shift ;;
        \\    *) shift ;;
        \\  esac
        \\done
        \\if [ "$saw_w" -ne 1 ]; then echo "missing -w" >&2; exit 98; fi
        \\code="${url##*/}"
        \\if [ -n "$out" ]; then printf 'body-%s' "$code" > "$out"; fi
        \\printf '%s' "$code"
        \\exit 0
        \\
    );

    const fake_path = try std.fmt.allocPrint(alloc, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer alloc.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", fake_path);
    const lookup = tools.EnvLookup.fromMap(&env_map);

    const out_path = try std.fmt.allocPrint(alloc, "{s}/dl.part", .{abs_root});
    defer alloc.free(out_path);

    // 1. Fresh download: 200 succeeds; 404, 503, 416, 206, 000 all fail closed even with exit 0.
    try tools.runVoid(alloc, io, .hf_download, .{
        .url = "http://127.0.0.1:9/200",
        .out_path = out_path,
        .resume_partial = false,
        .env_lookup = lookup,
    });
    for ([_][]const u8{ "404", "503", "416", "206", "000" }) |bad_code| {
        const u = try std.fmt.allocPrint(alloc, "http://127.0.0.1:9/{s}", .{bad_code});
        defer alloc.free(u);
        try std.testing.expectError(tools.Error.Exited, tools.runVoid(alloc, io, .hf_download, .{
            .url = u,
            .out_path = out_path,
            .resume_partial = false,
            .env_lookup = lookup,
        }));
        try std.testing.expectError(tools.Error.Exited, tools.runVoid(alloc, io, .url_download, .{
            .url = u,
            .out_path = out_path,
            .env_lookup = lookup,
        }));
    }

    // 2. Resume download with out_status: 206 succeeds; 416 with curl exit 0 is rewritten to
    //    exited(22) while preserving stdout="416" so fetcher resets .part and retries from byte 0.
    {
        var st206: tools.Status = .{ .unknown = 0 };
        var r206 = try tools.run(alloc, io, .hf_download, .{
            .url = "http://127.0.0.1:9/206",
            .out_path = out_path,
            .resume_partial = true,
            .out_status = &st206,
            .env_lookup = lookup,
        });
        defer r206.deinit(alloc);
        try std.testing.expectEqual(tools.Status{ .exited = 0 }, st206);
        try std.testing.expectEqualStrings("206", r206.stdout);
    }
    {
        var st416: tools.Status = .{ .unknown = 0 };
        var r416 = try tools.run(alloc, io, .hf_download, .{
            .url = "http://127.0.0.1:9/416",
            .out_path = out_path,
            .resume_partial = true,
            .out_status = &st416,
            .env_lookup = lookup,
        });
        defer r416.deinit(alloc);
        try std.testing.expectEqual(tools.Status{ .exited = 22 }, st416);
        try std.testing.expectEqualStrings("416", r416.stdout);
    }
}

test "fetcher (B1, R1 #1595): download failure formatter includes HTTP code, curl exit, stderr tail, and resume note; transient classifier rejects 404/4xx" {
    const a = std.testing.allocator;
    const m404 = try fetcher.formatDownloadFailureAlloc(
        a,
        "model.safetensors",
        .{ .exited = 22 },
        "404",
        "curl: (22) The requested URL returned error: 404\n",
        false,
    );
    defer a.free(m404);
    try std.testing.expect(std.mem.indexOf(u8, m404, "model.safetensors") != null);
    try std.testing.expect(std.mem.indexOf(u8, m404, "HTTP 404") != null);
    try std.testing.expect(std.mem.indexOf(u8, m404, "curl exit 22") != null);
    try std.testing.expect(std.mem.indexOf(u8, m404, "returned error: 404") != null);
    try std.testing.expect(std.mem.indexOf(u8, m404, "rerun to resume") == null);

    const m18 = try fetcher.formatDownloadFailureAlloc(
        a,
        "weights.bin",
        .{ .exited = 18 },
        "200",
        "curl: (18) transfer closed with 1234 bytes remaining\n",
        true,
    );
    defer a.free(m18);
    try std.testing.expect(std.mem.indexOf(u8, m18, "HTTP 200") != null);
    try std.testing.expect(std.mem.indexOf(u8, m18, "curl exit 18") != null);
    try std.testing.expect(std.mem.indexOf(u8, m18, "partial kept; rerun to resume") != null);

    try std.testing.expect(fetcher.isTransientDownloadFailure(.{ .exited = 18 }, "200"));
    try std.testing.expect(fetcher.isTransientDownloadFailure(.{ .exited = 28 }, "000"));
    try std.testing.expect(fetcher.isTransientDownloadFailure(.{ .exited = 56 }, "206"));
    try std.testing.expect(fetcher.isTransientDownloadFailure(.{ .exited = 22 }, "503"));
    try std.testing.expect(fetcher.isTransientDownloadFailure(.{ .exited = 22 }, "429"));
    try std.testing.expect(fetcher.isTransientDownloadFailure(.timed_out, "000"));
    try std.testing.expect(!fetcher.isTransientDownloadFailure(.{ .exited = 22 }, "404"));
    try std.testing.expect(!fetcher.isTransientDownloadFailure(.{ .exited = 22 }, "403"));
    try std.testing.expect(!fetcher.isTransientDownloadFailure(.{ .exited = 22 }, "416"));
    try std.testing.expect(!fetcher.isTransientDownloadFailure(.{ .exited = 63 }, "200"));
    try std.testing.expect(!fetcher.isTransientDownloadFailure(.{ .exited = 23 }, "200"));
}

test "fetcher (B2, R1 #1595): fake-curl cut-200 preserves .part and resumes with 206 (in-run + cross-run); fresh 404/503 unlinks .part; url_download retries 503 and fails fast on 404" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(a, &tmp.sub_path);
    defer a.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const payload = "ABCDEFGHIJ0123456789"; // 20 bytes: first 10 + second 10
    var sha_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha_raw, .{});
    const payload_sha = std.fmt.bytesToHex(sha_raw, .lower);
    const commit_sha = "2222222222222222222222222222222222222222";

    const mode_file = try std.fmt.allocPrint(a, "{s}/mode.txt", .{abs_root});
    defer a.free(mode_file);
    const count_file = try std.fmt.allocPrint(a, "{s}/count.txt", .{abs_root});
    defer a.free(count_file);
    const resume_flag_file = try std.fmt.allocPrint(a, "{s}/saw_resume.txt", .{abs_root});
    defer a.free(resume_flag_file);

    const curl_script = try std.fmt.allocPrint(a,
        \\#!/bin/sh
        \\set -eu
        \\out_file=""
        \\has_resume=0
        \\prev=""
        \\url=""
        \\for arg in "$@"; do
        \\  case "$arg" in
        \\    --retry) echo "unexpected --retry" >&2; exit 99 ;;
        \\    -C) has_resume=1 ;;
        \\  esac
        \\  if [ "$prev" = "-o" ]; then out_file="$arg"; fi
        \\  prev="$arg"
        \\  url="$arg"
        \\done
        \\case "$url" in
        \\  */api/models/*/tree/*)
        \\    printf 'HTTP/2 200 \r\n\r\n'
        \\    printf '[{{"type":"file","path":"w.bin","size":20}}]\n'
        \\    exit 0
        \\    ;;
        \\esac
        \\cnt=0
        \\if [ -f "{s}" ]; then cnt="$(cat "{s}")"; fi
        \\cnt=$((cnt + 1))
        \\printf '%s' "$cnt" > "{s}"
        \\if [ "$has_resume" -eq 1 ]; then printf '1' > "{s}"; fi
        \\mode="$(cat "{s}")"
        \\case "$mode" in
        \\  cut_once_then_206)
        \\    if [ "$cnt" -eq 1 ]; then
        \\      printf 'ABCDEFGHIJ' > "$out_file"
        \\      printf '200'
        \\      echo "curl: (18) transfer closed early" >&2
        \\      exit 18
        \\    fi
        \\    if [ "$has_resume" -ne 1 ]; then echo "expected -C -" >&2; exit 97; fi
        \\    printf '0123456789' >> "$out_file"
        \\    printf '206'
        \\    exit 0
        \\    ;;
        \\  cut_three_then_206)
        \\    if [ "$cnt" -eq 1 ]; then
        \\      printf 'ABCDEFGHIJ' > "$out_file"
        \\      printf '200'
        \\      exit 18
        \\    elif [ "$cnt" -le 3 ]; then
        \\      if [ "$has_resume" -ne 1 ]; then echo "expected -C - on retry" >&2; exit 97; fi
        \\      printf '206'
        \\      exit 18
        \\    fi
        \\    if [ "$has_resume" -ne 1 ]; then echo "expected -C - on rerun" >&2; exit 97; fi
        \\    printf '0123456789' >> "$out_file"
        \\    printf '206'
        \\    exit 0
        \\    ;;
        \\  fresh_404)
        \\    printf 'not found body' > "$out_file"
        \\    printf '404'
        \\    echo "curl: (22) 404 Not Found" >&2
        \\    exit 22
        \\    ;;
        \\  url_503_then_200)
        \\    if [ "$cnt" -eq 1 ]; then
        \\      printf '503'
        \\      exit 22
        \\    fi
        \\    printf 'ABCDEFGHIJ0123456789' > "$out_file"
        \\    printf '200'
        \\    exit 0
        \\    ;;
        \\esac
        \\exit 98
        \\
    , .{ count_file, count_file, count_file, resume_flag_file, mode_file });
    defer a.free(curl_script);
    try writeExecScript(fakebin_dir, io, "curl", curl_script);

    const fake_path = try std.fmt.allocPrint(a, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer a.free(fake_path);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(a);
    try env_map.put(a, "PATH", fake_path);
    const lookup = tools.EnvLookup.fromMap(&env_map);

    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: b2-test
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/model@{s}
        \\    files:
        \\      w.bin: {s}
        \\
    , .{ commit_sha, payload_sha });
    defer a.free(yaml);
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    const dep = &m.deps.items[0];
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // (a) In-run cut-200 -> resume-206 succeeds in one call.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "cut_once_then_206" });
    tmp.dir.deleteFile(io, "count.txt") catch {};
    tmp.dir.deleteFile(io, "saw_resume.txt") catch {};
    {
        const store_a = try std.fmt.allocPrint(a, "{s}/store_a", .{abs_root});
        defer a.free(store_a);
        var le = try fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_a,
            .hf_api_base = "http://127.0.0.1:9",
            .tool_env = lookup,
        });
        defer le.deinit(a);
        const cnt_s = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_s);
        try std.testing.expectEqualStrings("2", cnt_s);
        const sr_s = try tmp.dir.readFileAlloc(io, "saw_resume.txt", a, .limited(32));
        defer a.free(sr_s);
        try std.testing.expectEqualStrings("1", sr_s);
    }

    // (b) 3x cut-200 exhausts in-run retries, leaves 10-byte .part intact; next call resumes with -C - + 206.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "cut_three_then_206" });
    tmp.dir.deleteFile(io, "count.txt") catch {};
    tmp.dir.deleteFile(io, "saw_resume.txt") catch {};
    {
        const store_b = try std.fmt.allocPrint(a, "{s}/store_b", .{abs_root});
        defer a.free(store_b);
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(a, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_b,
                .hf_api_base = "http://127.0.0.1:9",
                .tool_env = lookup,
            }),
        );
        const cnt_after_1 = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_after_1);
        try std.testing.expectEqualStrings("3", cnt_after_1);

        // Verify `.part` is kept with exact 10 bytes.
        var found_part_size: ?u64 = null;
        const partial_b = try std.fmt.allocPrint(a, "{s}/.partial", .{store_b});
        defer a.free(partial_b);
        var pdir = try std.Io.Dir.cwd().openDir(io, partial_b, .{ .iterate = true });
        defer pdir.close(io);
        var pit = pdir.iterate();
        while (try pit.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            var sub = try pdir.openDir(io, entry.name, .{ .iterate = true });
            defer sub.close(io);
            var parts = try sub.openDir(io, "parts", .{ .iterate = true });
            defer parts.close(io);
            var pfit = parts.iterate();
            while (try pfit.next(io)) |pf| {
                if (std.mem.endsWith(u8, pf.name, ".part")) {
                    const st = try parts.statFile(io, pf.name, .{});
                    found_part_size = st.size;
                }
            }
        }
        try std.testing.expectEqual(@as(?u64, 10), found_part_size);

        // Second run resumes with -C - -> 206 and succeeds.
        var le = try fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_b,
            .hf_api_base = "http://127.0.0.1:9",
            .tool_env = lookup,
        });
        defer le.deinit(a);
        const cnt_after_2 = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_after_2);
        try std.testing.expectEqualStrings("4", cnt_after_2);
    }

    // (c) Fresh HTTP 404: never retried (count == 1) and .part is deleted.
    try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "fresh_404" });
    tmp.dir.deleteFile(io, "count.txt") catch {};
    {
        const store_c = try std.fmt.allocPrint(a, "{s}/store_c", .{abs_root});
        defer a.free(store_c);
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(a, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_c,
                .hf_api_base = "http://127.0.0.1:9",
                .tool_env = lookup,
            }),
        );
        const cnt_404 = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_404);
        try std.testing.expectEqualStrings("1", cnt_404);

        var any_part = false;
        const partial_c = try std.fmt.allocPrint(a, "{s}/.partial", .{store_c});
        defer a.free(partial_c);
        if (std.Io.Dir.cwd().openDir(io, partial_c, .{ .iterate = true })) |pdir_v| {
            var pdir = pdir_v;
            defer pdir.close(io);
            var pit = pdir.iterate();
            while (try pit.next(io)) |entry| {
                if (entry.kind != .directory) continue;
                var sub = try pdir.openDir(io, entry.name, .{ .iterate = true });
                defer sub.close(io);
                if (sub.openDir(io, "parts", .{ .iterate = true })) |parts_v| {
                    var parts = parts_v;
                    defer parts.close(io);
                    var pfit = parts.iterate();
                    while (try pfit.next(io)) |pf| {
                        if (std.mem.endsWith(u8, pf.name, ".part")) any_part = true;
                    }
                } else |_| {}
            }
        } else |_| {}
        try std.testing.expect(!any_part);
    }

    // (d) url_download retries transient 503 -> 200 and fails fast on 404 (count == 1).
    {
        var url_dep: manifest.DepSpec = .{
            .name = try a.dupe(u8, "url_retry_test"),
            .kind = .lib,
            .source = .url,
            .url = try a.dupe(u8, "http://127.0.0.1:9/blob.bin"),
            .sha256 = try a.dupe(u8, &payload_sha),
        };
        defer url_dep.deinit(a);

        try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "url_503_then_200" });
        tmp.dir.deleteFile(io, "count.txt") catch {};
        const store_u1 = try std.fmt.allocPrint(a, "{s}/store_u1", .{abs_root});
        defer a.free(store_u1);
        var leu = try fetcher.installDepWithOptions(a, io, &url_dep, "metal", .{
            .target_triple = triple,
            .store_root = store_u1,
            .tool_env = lookup,
        });
        defer leu.deinit(a);
        const cnt_u1 = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_u1);
        try std.testing.expectEqualStrings("2", cnt_u1);

        try tmp.dir.writeFile(io, .{ .sub_path = "mode.txt", .data = "fresh_404" });
        tmp.dir.deleteFile(io, "count.txt") catch {};
        const store_u2 = try std.fmt.allocPrint(a, "{s}/store_u2", .{abs_root});
        defer a.free(store_u2);
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(a, io, &url_dep, "metal", .{
                .target_triple = triple,
                .store_root = store_u2,
                .tool_env = lookup,
            }),
        );
        const cnt_u2 = try tmp.dir.readFileAlloc(io, "count.txt", a, .limited(32));
        defer a.free(cnt_u2);
        try std.testing.expectEqualStrings("1", cnt_u2);
    }
}

test "tools (#1549): github_api GH_TOKEN wins over GITHUB_TOKEN, empty GH_TOKEN falls back, sent strictly via -K - stdin" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try makeAbsTmpPath(a, &tmp.sub_path);
    defer a.free(abs_root);

    try tmp.dir.createDirPath(io, "fakebin");
    const fakebin_dir = try tmp.dir.openDir(io, "fakebin", .{});
    defer fakebin_dir.close(io);

    const curl_script = try std.fmt.allocPrint(a,
        \\#!/bin/sh
        \\printf '%s\n' "$@" > "{s}/curl.argv"
        \\env > "{s}/curl.env"
        \\cat > "{s}/curl.stdin"
        \\# Like curl behind an HTTPS proxy: its answer comes first, unless the flag is there.
        \\case " $* " in *" --suppress-connect-headers "*) ;; *) printf 'HTTP/1.1 200 Connection established\r\n\r\n' ;; esac
        \\printf 'HTTP/1.1 200 OK\r\n\r\n[]'
        \\
    , .{ abs_root, abs_root, abs_root });
    defer a.free(curl_script);
    try writeExecScript(fakebin_dir, io, "curl", curl_script);

    const fake_path = try std.fmt.allocPrint(a, "{s}/fakebin:/usr/bin:/bin", .{abs_root});
    defer a.free(fake_path);

    // Case 1: empty GH_TOKEN="" must fall back to non-empty GITHUB_TOKEN.
    {
        var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
        defer env_map.deinit(a);
        try env_map.put(a, "PATH", fake_path);
        try env_map.put(a, declaration.GH_TOKEN_VAR, "");
        try env_map.put(a, declaration.GITHUB_TOKEN_VAR, "ghp_fallback_token");
        const lookup = tools.EnvLookup.fromMap(&env_map);
        try std.testing.expectEqualStrings("ghp_fallback_token", lookup.effectiveGithubToken().?);

        var res = try tools.run(a, io, .github_api, .{
            .url = "http://127.0.0.1:9/repos/o/r/releases",
            .env_lookup = lookup,
        });
        defer res.deinit(a);
        try std.testing.expectEqualStrings("HTTP/1.1 200 OK\r\n\r\n[]", res.stdout);

        const stdin_txt = try tmp.dir.readFileAlloc(io, "curl.stdin", a, .limited(4096));
        defer a.free(stdin_txt);
        const argv_txt = try tmp.dir.readFileAlloc(io, "curl.argv", a, .limited(4096));
        defer a.free(argv_txt);
        const env_txt = try tmp.dir.readFileAlloc(io, "curl.env", a, .limited(64 * 1024));
        defer a.free(env_txt);
        try std.testing.expect(std.mem.indexOf(u8, stdin_txt, "Authorization: Bearer ghp_fallback_token") != null);
        try std.testing.expect(std.mem.indexOf(u8, argv_txt, "ghp_fallback_token") == null);
        try std.testing.expect(!containsKeyPrefix(env_txt, "GH_TOKEN="));
        try std.testing.expect(!containsKeyPrefix(env_txt, "GITHUB_TOKEN="));
    }

    // Case 2: non-empty GH_TOKEN wins over GITHUB_TOKEN.
    {
        var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
        defer env_map.deinit(a);
        try env_map.put(a, "PATH", fake_path);
        try env_map.put(a, declaration.GH_TOKEN_VAR, "ghp_primary_token");
        try env_map.put(a, declaration.GITHUB_TOKEN_VAR, "ghp_fallback_token");
        const lookup = tools.EnvLookup.fromMap(&env_map);
        try std.testing.expectEqualStrings("ghp_primary_token", lookup.effectiveGithubToken().?);

        var res = try tools.run(a, io, .github_api, .{
            .url = "http://127.0.0.1:9/repos/o/r/releases",
            .env_lookup = lookup,
        });
        defer res.deinit(a);

        const stdin_txt = try tmp.dir.readFileAlloc(io, "curl.stdin", a, .limited(4096));
        defer a.free(stdin_txt);
        try std.testing.expect(std.mem.indexOf(u8, stdin_txt, "Authorization: Bearer ghp_primary_token") != null);
    }
}
