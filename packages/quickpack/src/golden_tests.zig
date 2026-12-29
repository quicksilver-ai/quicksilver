//! Golden vectors captured on origin/main before the store-owner conversion
//! (#336 PR 1). They pin the sha256-tree-v2 digest and THIRD_PARTY_NOTICES.md
//! bytes so the handle-based readers must stay byte-identical.

const std = @import("std");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");

const posix_c = struct {
    extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
    extern "c" fn chmod(path: [*:0]const u8, mode: std.c.mode_t) c_int;
};

fn chmodPath(a: std.mem.Allocator, path: []const u8, mode: std.c.mode_t) !void {
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(z.ptr, mode));
}

fn symlinkPath(a: std.mem.Allocator, target: []const u8, path: []const u8) !void {
    const tz = try a.dupeSentinel(u8, target, 0);
    defer a.free(tz);
    const pz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pz);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.symlink(tz.ptr, pz.ptr));
}

fn join(a: std.mem.Allocator, base: []const u8, rel: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ base, rel });
}

fn buildTreeFixture(a: std.mem.Allocator, io: std.Io, root: []const u8, tmp: *std.testing.TmpDir) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    const pkg = try std.fmt.allocPrint(a, "{s}/tree", .{root});
    try cwd.createDirPath(io, pkg);
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/file.txt", .data = "hello\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/run.sh", .data = "#!/bin/sh\necho ok\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/empty", .data = "" });
    for ([_][]const u8{ "locked", "open", "open/nested", "vendor/.git/hooks" }) |rel| {
        const dir = try join(a, pkg, rel);
        defer a.free(dir);
        try cwd.createDirPath(io, dir);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/open/nested/data.bin", .data = "\x00\x01\x02nested\n" });
    const link_rel = try join(a, pkg, "link-rel");
    defer a.free(link_rel);
    try symlinkPath(a, "file.txt", link_rel);
    const link_dangling = try join(a, pkg, "link-dangling");
    defer a.free(link_dangling);
    try symlinkPath(a, "missing/target", link_dangling);
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/vendor/.git/hooks/post-checkout", .data = "#!/bin/sh\necho hook\n" });
    const modes = [_]struct { rel: []const u8, mode: std.c.mode_t }{
        .{ .rel = "file.txt", .mode = 0o644 },
        .{ .rel = "run.sh", .mode = 0o755 },
        .{ .rel = "empty", .mode = 0o644 },
        .{ .rel = "open", .mode = 0o755 },
        .{ .rel = "locked", .mode = 0o700 },
        .{ .rel = "open/nested", .mode = 0o755 },
        .{ .rel = "open/nested/data.bin", .mode = 0o644 },
        .{ .rel = "vendor", .mode = 0o755 },
        .{ .rel = "vendor/.git", .mode = 0o755 },
        .{ .rel = "vendor/.git/hooks", .mode = 0o755 },
        .{ .rel = "vendor/.git/hooks/post-checkout", .mode = 0o644 },
    };
    for (modes) |m| {
        const full = try join(a, pkg, m.rel);
        defer a.free(full);
        try chmodPath(a, full, m.mode);
    }
    return pkg;
}

const GOLDEN_TREE_DIGEST =
    "d1bbaf1ad46b0f9138526544d562038301d5dd0f7694f8b0a45cd889b316df28";

const GOLDEN_NOTICES =
    \\# Third-Party Software Notices
    \\
    \\Generated automatically by `quickpack` (`qpk`) for **golden-app@0.4.0**.
    \\
    \\## Summary
    \\
    \\| Package | Version | SPDX License | Scope | Source | SHA-256 |
    \\| --- | --- | --- | --- | --- | --- |
    \\| `alpha` | `1.2.3` | `MIT` | direct | `git+https://example.org/alpha.git@main` | `0123456789abcdef` |
    \\| `beta` | `1.2.3` | `Apache-2.0` | transitive | `path:../beta` | `1111111111111111` |
    \\| `delta` | `1.2.3` | `BSD-3-Clause` | direct | `url:https://example.org/delta.tar.gz` | `3333333333333333` |
    \\| `gamma` | `1.2.3` | `UNKNOWN` | direct | `path:../gamma` | `2222222222222222` |
    \\
    \\---
    \\
    \\## alpha
    \\
    \\- Kind: `kernels` (direct)
    \\- Version: `1.2.3`
    \\- SPDX License: `MIT`
    \\- Source: `git+https://example.org/alpha.git@main`
    \\- Commit: `0123456789abcdef0123456789abcdef01234567`
    \\- Content SHA-256: `0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef`
    \\- Attribution:
    \\  - Copyright (c) 2026 Alpha Authors
    \\
    \\### LICENSE
    \\
    \\```text
    \\MIT License
    \\Copyright (c) 2026 Alpha Authors
    \\Permission is hereby granted, free of charge, without restriction.
    \\```
    \\
    \\## beta
    \\
    \\- Kind: `libs` (transitive)
    \\- Version: `1.2.3`
    \\- SPDX License: `Apache-2.0`
    \\- Source: `path:../beta`
    \\- Content SHA-256: `1111111111111111111111111111111111111111111111111111111111111111`
    \\- Attribution:
    \\  - Copyright 2026 Beta Authors
    \\
    \\### NOTICE
    \\
    \\```text
    \\Beta Component
    \\Copyright 2026 Beta Authors
    \\```
    \\
    \\### LICENSE
    \\
    \\```text
    \\Apache License
    \\Version 2.0, January 2004
    \\```
    \\
    \\## delta
    \\
    \\- Kind: `weights` (direct)
    \\- Version: `1.2.3`
    \\- SPDX License: `BSD-3-Clause`
    \\- Source: `url:https://example.org/delta.tar.gz`
    \\- Content SHA-256: `3333333333333333333333333333333333333333333333333333333333333333`
    \\
    \\## gamma
    \\
    \\- Kind: `backends` (direct)
    \\- Version: `1.2.3`
    \\- SPDX License: `UNKNOWN`
    \\- Source: `path:../gamma`
    \\- Content SHA-256: `2222222222222222222222222222222222222222222222222222222222222222`
    \\- Attribution:
    \\  - Copyright (c) 2026 Gamma Authors
    \\
    \\### COPYING
    \\
    \\```text
    \\Copyright (c) 2026 Gamma Authors
    \\Redistribution in source and binary forms is permitted.
    \\```
    \\
;

test "golden: sha256-tree-v2 digest is byte-identical" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const pkg = try buildTreeFixture(a, io, root, &tmp);
    defer a.free(pkg);
    const digest = try fetcher.sha256Path(a, pkg);
    try std.testing.expectEqualStrings(GOLDEN_TREE_DIGEST, &digest);
}

test "golden: THIRD_PARTY_NOTICES.md output is byte-identical" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "store/kernels/alpha");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/kernels/alpha/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Alpha Authors\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.createDirPath(io, "store/libs/beta");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/beta/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/beta/NOTICE",
        .data = "Beta Component\nCopyright 2026 Beta Authors\n",
    });
    try tmp.dir.createDirPath(io, "store/backends/gamma");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/backends/gamma/COPYING",
        .data = "Copyright (c) 2026 Gamma Authors\nRedistribution in source and binary forms is permitted.\n",
    });
    try tmp.dir.createDirPath(io, "store/kernels/alpha");
    try tmp.dir.createDirPath(io, "store/backends/gamma");
    try tmp.dir.createDirPath(io, "store/weights/delta");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/weights/delta/quickpack.yaml",
        .data = "package:\n  name: delta\n  version: 1.2.3\n  license: BSD-3-Clause\n",
    });
    const store = try std.fmt.allocPrint(a, "{s}/store", .{root});
    defer a.free(store);
    const d0 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const entries = [_]struct {
        name: []const u8,
        kind: manifest.DepKind,
        resolved: []const u8,
        commit: ?[]const u8,
        transitive: bool,
        sha: []const u8,
    }{
        .{ .name = "beta", .kind = .lib, .resolved = "path:../beta", .commit = null, .transitive = true, .sha = "1111111111111111111111111111111111111111111111111111111111111111" },
        .{ .name = "alpha", .kind = .kernel, .resolved = "git+https://example.org/alpha.git@main", .commit = "0123456789abcdef0123456789abcdef01234567", .transitive = false, .sha = d0 },
        .{ .name = "gamma", .kind = .backend, .resolved = "path:../gamma", .commit = null, .transitive = false, .sha = "2222222222222222222222222222222222222222222222222222222222222222" },
        .{ .name = "delta", .kind = .weight, .resolved = "url:https://example.org/delta.tar.gz", .commit = null, .transitive = false, .sha = "3333333333333333333333333333333333333333333333333333333333333333" },
    };
    for (entries) |e| {
        try lf.entries.append(a, .{
            .name = try a.dupe(u8, e.name),
            .kind = e.kind,
            .source = .path,
            .resolved = try a.dupe(u8, e.resolved),
            .base_identity_sha256 = try a.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ d0),
            .commit = if (e.commit) |c| try a.dupe(u8, c) else null,
            .sha256 = try a.dupe(u8, e.sha),
            .edges = blk: {
                var list: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
                try list.append(a, .{
                    .from = try a.dupe(u8, if (e.transitive) "alpha" else "root:golden-app"),
                    .want = try a.dupe(u8, "^1.0.0"),
                    .tag = try a.dupe(u8, "v1.2.3"),
                });
                break :blk list;
            },
        });
    }
    const store_mod = @import("store.zig");
    var opened_st = try store_mod.Store.openRoot(a, store);
    defer opened_st.deinit(a);
    const notices = try lf.generateNotices(a, io, &opened_st.ok, "golden-app", "0.4.0");
    defer a.free(notices);
    try std.testing.expectEqualStrings(GOLDEN_NOTICES, notices);
}

const GOLDEN_CITATIONS =
    \\# Citations
    \\
    \\Generated automatically by `quickpack` (`qpk`) for **golden-app@0.4.0**.
    \\
    \\## Summary
    \\
    \\| Package | Version | Kind | Scope | Source | Citation Source |
    \\| --- | --- | --- | --- | --- | --- |
    \\| `alpha` | `1.2.3` | `kernels` | direct | `git+https://example.org/alpha.git@main` | `CITATION.cff` |
    \\| `beta` | `1.2.3` | `libs` | transitive | `path:../beta` | `README.md (BibTeX)` |
    \\| `delta` | `1.2.3` | `weights` | direct | `url:https://example.org/delta.tar.gz` | `quickpack.yaml` |
    \\| `gamma` | `1.2.3` | `backends` | direct | `path:../gamma` | `fallback` |
    \\
    \\---
    \\
    \\## alpha
    \\
    \\- Kind: `kernels` (direct)
    \\- Version: `1.2.3`
    \\- Source: `git+https://example.org/alpha.git@main`
    \\- Commit: `0123456789abcdef0123456789abcdef01234567`
    \\- Content SHA-256: `0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef`
    \\
    \\### CITATION.cff
    \\
    \\```yaml
    \\cff-version: 1.2.0
    \\title: Alpha Kernels
    \\```
    \\
    \\## beta
    \\
    \\- Kind: `libs` (transitive)
    \\- Version: `1.2.3`
    \\- Source: `path:../beta`
    \\- Content SHA-256: `1111111111111111111111111111111111111111111111111111111111111111`
    \\
    \\### BibTeX (`README.md`)
    \\
    \\```bibtex
    \\@article{beta2026,
    \\  title = {Beta Library},
    \\  year = {2026}
    \\}
    \\```
    \\
    \\## delta
    \\
    \\- Kind: `weights` (direct)
    \\- Version: `1.2.3`
    \\- Source: `url:https://example.org/delta.tar.gz`
    \\- Content SHA-256: `3333333333333333333333333333333333333333333333333333333333333333`
    \\
    \\### Citation (`quickpack.yaml`)
    \\
    \\```text
    \\Delta Authors (2026). Delta Weights.
    \\```
    \\
    \\### BibTeX (`quickpack.yaml`)
    \\
    \\```bibtex
    \\@misc{delta2026, title={Delta Weights}}
    \\```
    \\
    \\## gamma
    \\
    \\- Kind: `backends` (direct)
    \\- Version: `1.2.3`
    \\- Source: `path:../gamma`
    \\- Content SHA-256: `2222222222222222222222222222222222222222222222222222222222222222`
    \\
    \\### Reference (auto-generated)
    \\
    \\```bibtex
    \\@software{gamma,
    \\  title = {gamma},
    \\  version = {1.2.3},
    \\  url = {path:../gamma},
    \\  note = {Kind: backends; SHA-256: 2222222222222222}
    \\}
    \\```
    \\
;

test "golden: CITATIONS.md output is byte-identical" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "store/kernels/alpha");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/kernels/alpha/CITATION.cff",
        .data = "cff-version: 1.2.0\ntitle: Alpha Kernels\n",
    });
    try tmp.dir.createDirPath(io, "store/libs/beta");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/beta/README.md",
        .data = "# Beta\n\n```bibtex\n@article{beta2026,\n  title = {Beta Library},\n  year = {2026}\n}\n```\n",
    });
    try tmp.dir.createDirPath(io, "store/backends/gamma");
    // A dependency's own generated CITATIONS.md rollup must NEVER be re-ingested as an input.
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/backends/gamma/CITATIONS.md",
        .data = "# Citations\n\nGenerated automatically by `quickpack` (`qpk`) for **gamma@1.2.3**.\n\n## transitive-nested\n",
    });
    try tmp.dir.createDirPath(io, "store/weights/delta");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/weights/delta/quickpack.yaml",
        .data = "package:\n  name: delta\n  version: 1.2.3\n  license: BSD-3-Clause\n  citation: \"Delta Authors (2026). Delta Weights.\"\n  bibtex: \"@misc{delta2026, title={Delta Weights}}\"\n",
    });
    const store_path = try std.fmt.allocPrint(a, "{s}/store", .{root});
    defer a.free(store_path);
    const d0 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const entries = [_]struct {
        name: []const u8,
        kind: manifest.DepKind,
        resolved: []const u8,
        commit: ?[]const u8,
        transitive: bool,
        sha: []const u8,
    }{
        .{ .name = "beta", .kind = .lib, .resolved = "path:../beta", .commit = null, .transitive = true, .sha = "1111111111111111111111111111111111111111111111111111111111111111" },
        .{ .name = "alpha", .kind = .kernel, .resolved = "git+https://example.org/alpha.git@main", .commit = "0123456789abcdef0123456789abcdef01234567", .transitive = false, .sha = d0 },
        .{ .name = "gamma", .kind = .backend, .resolved = "path:../gamma", .commit = null, .transitive = false, .sha = "2222222222222222222222222222222222222222222222222222222222222222" },
        .{ .name = "delta", .kind = .weight, .resolved = "url:https://example.org/delta.tar.gz", .commit = null, .transitive = false, .sha = "3333333333333333333333333333333333333333333333333333333333333333" },
    };
    for (entries) |e| {
        try lf.entries.append(a, .{
            .name = try a.dupe(u8, e.name),
            .kind = e.kind,
            .source = .path,
            .resolved = try a.dupe(u8, e.resolved),
            .base_identity_sha256 = try a.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ d0),
            .commit = if (e.commit) |c| try a.dupe(u8, c) else null,
            .sha256 = try a.dupe(u8, e.sha),
            .edges = blk: {
                var list: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
                try list.append(a, .{
                    .from = try a.dupe(u8, if (e.transitive) "alpha" else "root:golden-app"),
                    .want = try a.dupe(u8, "^1.0.0"),
                    .tag = try a.dupe(u8, "v1.2.3"),
                });
                break :blk list;
            },
        });
    }
    const store_mod = @import("store.zig");
    var opened_st = try store_mod.Store.openRoot(a, store_path);
    defer opened_st.deinit(a);
    const citations = try lf.generateCitations(a, io, &opened_st.ok, "golden-app", "0.4.0", null);
    defer a.free(citations);
    try std.testing.expectEqualStrings(GOLDEN_CITATIONS, citations);
}
