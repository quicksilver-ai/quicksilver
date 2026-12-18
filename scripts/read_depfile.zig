//! Single-owner reader of compiler -MMD -MF depfiles using Zig std.Build.Cache.DepTokenizer.
//! Usage: read_depfile <depfile> <source_path> [--exclude-root <dir> ...]
const std = @import("std");
const DepTokenizer = std.Build.Cache.DepTokenizer;

fn lessThanStrings(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn isUnderRoot(path: []const u8, root: []const u8) bool {
    if (root.len == 0) return false;
    if (std.mem.eql(u8, path, root)) return true;
    return std.mem.startsWith(u8, path, root) and path.len > root.len and path[root.len] == '/';
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const cwd = std.Io.Dir.cwd();

    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args_it.deinit();
    _ = args_it.next();

    const dep_path = args_it.next() orelse {
        std.debug.print("[quicksilver] ERROR: read_depfile requires <depfile> <source_path>\n", .{});
        std.process.exit(2);
    };
    const src_path = args_it.next() orelse {
        std.debug.print("[quicksilver] ERROR: read_depfile requires <depfile> <source_path>\n", .{});
        std.process.exit(2);
    };

    var exclude_roots: std.ArrayList([]u8) = .empty;
    defer {
        for (exclude_roots.items) |r| allocator.free(r);
        exclude_roots.deinit(allocator);
    }

    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--exclude-root")) {
            const raw_root = args_it.next() orelse {
                std.debug.print("[quicksilver] ERROR: --exclude-root requires a directory path\n", .{});
                std.process.exit(2);
            };
            if (raw_root.len == 0) continue;
            const resolved = cwd.realPathFileAlloc(io, raw_root, allocator) catch {
                std.debug.print("[quicksilver] ERROR: cannot resolve --exclude-root '{s}'\n", .{raw_root});
                std.process.exit(1);
            };
            defer allocator.free(resolved);
            const trimmed = std.mem.trimEnd(u8, resolved, "/");
            if (trimmed.len > 0) {
                try exclude_roots.append(allocator, try allocator.dupe(u8, trimmed));
            }
        } else {
            std.debug.print("[quicksilver] ERROR: read_depfile unknown argument '{s}'\n", .{arg});
            std.process.exit(2);
        }
    }

    const src_real_z = cwd.realPathFileAlloc(io, src_path, allocator) catch {
        std.debug.print("[quicksilver] ERROR: cannot resolve shader source path '{s}'\n", .{src_path});
        std.process.exit(1);
    };
    defer allocator.free(src_real_z);
    const src_real: []const u8 = src_real_z;

    const dep_bytes = cwd.readFileAlloc(io, dep_path, allocator, .limited(16 * 1024 * 1024)) catch {
        std.debug.print("[quicksilver] ERROR: cannot read compiler depfile '{s}'\n", .{dep_path});
        std.process.exit(1);
    };
    defer allocator.free(dep_bytes);

    var tokenizer: DepTokenizer = .{ .bytes = dep_bytes };
    var resolved_buf: std.ArrayList(u8) = .empty;
    defer resolved_buf.deinit(allocator);

    var out: std.ArrayList([]u8) = .empty;
    defer {
        for (out.items) |item| allocator.free(item);
        out.deinit(allocator);
    }

    var target_count: usize = 0;
    while (tokenizer.next()) |token| {
        switch (token) {
            .target, .target_must_resolve => {
                target_count += 1;
                if (target_count > 1) {
                    std.debug.print("[quicksilver] ERROR: compiler depfile contains multiple rules: {s}\n", .{dep_path});
                    std.process.exit(1);
                }
            },
            .prereq, .prereq_must_resolve => {
                if (target_count == 0) {
                    std.debug.print("[quicksilver] ERROR: compiler depfile has prerequisite before target: {s}\n", .{dep_path});
                    std.process.exit(1);
                }
                const raw_prereq: []const u8 = switch (token) {
                    .prereq => |b| b,
                    .prereq_must_resolve => blk: {
                        resolved_buf.clearRetainingCapacity();
                        try token.resolve(allocator, &resolved_buf);
                        break :blk resolved_buf.items;
                    },
                    else => unreachable,
                };
                if (raw_prereq.len == 0) continue;
                if (std.mem.indexOfAny(u8, raw_prereq, "#$") != null) {
                    std.debug.print("[quicksilver] ERROR: depfile prerequisite path cannot round-trip through Zig DepTokenizer: {s}\n", .{raw_prereq});
                    std.process.exit(1);
                }
                const real_z = cwd.realPathFileAlloc(io, raw_prereq, allocator) catch {
                    std.debug.print("[quicksilver] ERROR: compiler depfile references missing or unrepresentable prerequisite: {s}\n", .{raw_prereq});
                    std.process.exit(1);
                };
                defer allocator.free(real_z);
                const real_path: []const u8 = real_z;

                if (std.mem.indexOfAny(u8, real_path, "#$") != null) {
                    std.debug.print("[quicksilver] ERROR: depfile prerequisite path cannot round-trip through Zig DepTokenizer: {s}\n", .{real_path});
                    std.process.exit(1);
                }
                if (std.mem.eql(u8, real_path, src_real)) continue;
                var excluded = false;
                for (exclude_roots.items) |root| {
                    if (isUnderRoot(real_path, root)) {
                        excluded = true;
                        break;
                    }
                }
                if (excluded) continue;

                const st = cwd.statFile(io, real_path, .{}) catch {
                    std.debug.print("[quicksilver] ERROR: cannot stat compiler depfile prerequisite: {s}\n", .{real_path});
                    std.process.exit(1);
                };
                if (st.kind != .file) {
                    std.debug.print("[quicksilver] ERROR: compiler depfile prerequisite is not a regular file: {s}\n", .{real_path});
                    std.process.exit(1);
                }

                var seen = false;
                for (out.items) |existing| {
                    if (std.mem.eql(u8, existing, real_path)) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    try out.append(allocator, try allocator.dupe(u8, real_path));
                }
            },
            else => {
                std.debug.print("[quicksilver] ERROR: malformed compiler depfile '{s}': {f}\n", .{ dep_path, token });
                std.process.exit(1);
            },
        }
    }

    if (target_count == 0) {
        std.debug.print("[quicksilver] ERROR: malformed compiler depfile (missing target): {s}\n", .{dep_path});
        std.process.exit(1);
    }

    std.mem.sort([]u8, out.items, {}, lessThanStrings);
    var out_buf: std.ArrayList(u8) = .empty;
    defer out_buf.deinit(allocator);
    for (out.items) |item| {
        try out_buf.appendSlice(allocator, item);
        try out_buf.append(allocator, '\n');
    }
    try std.Io.File.stdout().writeStreamingAll(io, out_buf.items);
}
