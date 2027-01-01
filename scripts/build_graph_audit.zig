// SPDX-License-Identifier: Apache-2.0
//! Resolved build-graph auditor (single semantic owner for MG-1).
//!
//! Walks the configured Zig `std.Build` graph in memory (`b.top_level_steps`, `b.modules`,
//! `Step.Compile`, `Step.TranslateC`, `Step.WriteFile`, `Step.Run`, `Module.{owner,
//! root_source_file, import_table, link_objects, include_dirs}`), canonicalizes every source and
//! include path via `realPathFileAlloc`, traces `.generated` paths back to their producing step
//! (failing closed as `INCOMPLETE` on any untraceable or unresolvable path), and emits a sorted
//! canonical-path manifest for `zigcheck --resolved-graph <tsv>`'s multi-seed `@import` closure.

const std = @import("std");
const Step = std.Build.Step;
const Module = std.Build.Module;
const LazyPath = std.Build.LazyPath;
const Configuration = std.Build.Configuration;

/// An explicit replacement root for a non-Quicksilver dependency already declared in the
/// consumer's `build.zig.zon` (for example `-Dmlx-serve-kit=<path>` or `-Dturbonax=<path>`).
/// Each entry must match a declared non-Quicksilver entry in `b.available_deps` (never adding a
/// new root) and must not resolve inside Quicksilver or contain a `.name = .quicksilver` zon.
pub const DepRootOverride = struct {
    dep_name: []const u8,
    root: LazyPath,
};

pub const ConsumerAuditOptions = struct {
    override_dep_roots: []const DepRootOverride = &.{},
    step_name: []const u8 = "qs-graph-audit",
};

pub const UnconfiguredTestFilter = struct {
    rel_path: []const u8,
    filter: []const u8,
};

pub const CoreAuthorized = struct {
    /// Core root builder (`b` inside `build.zig`).
    core_builder: *std.Build,
    /// Exact `*Module` pointers created inside `quicksilverModules` (R0, TSan, host).
    modules: []const *Module,
    /// Exact `*Module` pointers for the authorized `quicksilver` root modules (R0, TSan, host)
    /// that compile `qs_metal.m` on macOS (must carry `-include <qs_no_env.h>`).
    root_modules: []const *Module,
    /// Exact `*Step.TranslateC` pointers created inside `quicksilverModules` (`qs_metal.h`).
    translate_c_steps: []const *Step.TranslateC,
    /// Poison header `LazyPath` (`packages/quickdevice/src/c/qs_no_env.h`).
    poison_header: LazyPath,
    /// CLI `-Dqs-filter` slice passed to `build.zig`, used to distinguish developer CLI
    /// test narrowing from hard-coded fixed filters on `Step.Compile.filters`.
    cli_filters: []const []const u8 = &.{},
    /// Top-level gate step names whose reachable `Step.Run` -> `Step.Compile(.@"test")` nodes
    /// are emitted as `TEST_ROOT` rows for resolved-graph `T-REACH` verification.
    test_gate_steps: []const []const u8 = &.{},
    /// Top-level steps that build or start the GPU test programs. Each program is emitted as a `GPU_PROGRAM` row:
    /// the GPU step of ci.yml must start it.
    gpu_program_steps: []const []const u8 = &.{},
    /// Repo-relative file paths or directory prefixes (trailing `/`) whose test targets are
    /// inactive in this configure invocation (inactive `-D` option, target OS, or absent optional
    /// vendor adapter). Emitted as `TEST_UNCONFIGURED` rows only while inactive.
    unconfigured_test_paths: []const []const u8 = &.{},
    /// Individual fixed-filter test cases skipped in this configure invocation (e.g., macOS-only
    /// cases inside a multi-OS fixed-filter file). Emitted as `TEST_UNCONFIGURED_FILTER` rows.
    unconfigured_test_filters: []const UnconfiguredTestFilter = &.{},
    /// Optional single root-level directory name to skip when walking the repo (e.g., an
    /// unpacked CI Zig toolchain directory under the repo root).
    skip_root_dir: ?[]const u8 = null,
    /// Step name (defaults to `"mg1-graph-audit"`).
    step_name: []const u8 = "mg1-graph-audit",
};

const TraceKind = enum {
    source,
    include_dir,
};

const TracedOrigin = struct {
    path: []const u8,
    via_dep_builder: ?*std.Build = null,
    from_generated: bool = false,
};

const TraceResult = struct {
    origins: std.ArrayListUnmanaged(TracedOrigin) = .empty,
    inline_only: bool = false,
};

const Collector = struct {
    b: *std.Build,
    qs_builder: ?*std.Build = null,
    arena: std.mem.Allocator,
    io: std.Io,
    visited_steps: std.AutoHashMapUnmanaged(*Step, void) = .empty,
    visited_modules: std.AutoHashMapUnmanaged(*Module, void) = .empty,
    visited_tcs: std.AutoHashMapUnmanaged(*Step.TranslateC, void) = .empty,
    modules: std.ArrayListUnmanaged(*Module) = .empty,
    tcs: std.ArrayListUnmanaged(*Step.TranslateC) = .empty,
    errors: std.ArrayListUnmanaged([]const u8) = .empty,

    fn failf(self: *Collector, comptime fmt: []const u8, args: anytype) void {
        const msg = std.fmt.allocPrint(self.arena, fmt, args) catch @panic("OOM");
        self.errors.append(self.arena, msg) catch @panic("OOM");
    }

    fn walkAll(self: *Collector) void {
        var queue: std.ArrayListUnmanaged(*Step) = .empty;
        for (self.b.top_level_steps.values()) |tls| {
            self.enqueueStep(&queue, &tls.step);
        }
        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const st = queue.items[qi];
            switch (st.tag) {
                .compile => {
                    const c: *Step.Compile = @fieldParentPtr("step", st);
                    self.walkModule(c.root_module);
                },
                .translate_c => {
                    const tc: *Step.TranslateC = @fieldParentPtr("step", st);
                    self.recordTranslateC(tc);
                },
                .run => {
                    const run: *Step.Run = @fieldParentPtr("step", st);
                    for (run.argv.items) |arg| {
                        if (arg == .artifact) {
                            self.walkModule(arg.artifact.artifact.root_module);
                        }
                    }
                },
                else => {},
            }
            for (st.dependencies.items) |dep| {
                self.enqueueStep(&queue, dep);
            }
        }
        for (self.b.modules.values()) |mod| {
            self.walkModule(mod);
        }
    }

    fn enqueueStep(self: *Collector, queue: *std.ArrayListUnmanaged(*Step), st: *Step) void {
        const gop = self.visited_steps.getOrPut(self.arena, st) catch @panic("OOM");
        if (!gop.found_existing) {
            queue.append(self.arena, st) catch @panic("OOM");
        }
    }

    fn recordTranslateC(self: *Collector, tc: *Step.TranslateC) void {
        const gop = self.visited_tcs.getOrPut(self.arena, tc) catch @panic("OOM");
        if (!gop.found_existing) {
            self.tcs.append(self.arena, tc) catch @panic("OOM");
        }
    }

    fn walkModule(self: *Collector, mod: *Module) void {
        const gop = self.visited_modules.getOrPut(self.arena, mod) catch @panic("OOM");
        if (gop.found_existing) return;
        self.modules.append(self.arena, mod) catch @panic("OOM");
        for (mod.import_table.values()) |child| {
            self.walkModule(child);
        }
        for (mod.link_objects.items) |lo| {
            if (lo == .other_step) {
                self.walkModule(lo.other_step.root_module);
            }
        }
        for (mod.include_dirs.items) |inc| {
            if (inc == .other_step) {
                self.walkModule(inc.other_step.root_module);
            }
        }
    }

    fn canonicalizeCachePath(self: *Collector, root: std.Build.Cache.Path, sub_path: []const u8) ?[]const u8 {
        const joined = root.join(self.arena, sub_path) catch @panic("OOM");
        const rel = if (joined.sub_path.len == 0) "." else joined.sub_path;
        return joined.root_dir.handle.realPathFileAlloc(self.io, rel, self.arena) catch null;
    }

    fn canonicalizeCwdPath(self: *Collector, raw_path: []const u8) ?[]const u8 {
        const p = if (raw_path.len == 0) "." else raw_path;
        return std.Io.Dir.cwd().realPathFileAlloc(self.io, p, self.arena) catch null;
    }

    fn traceLazyPath(
        self: *Collector,
        lp: LazyPath,
        owner: *std.Build,
        kind: TraceKind,
        context_label: []const u8,
        out: *TraceResult,
        seen_gen: *std.AutoHashMapUnmanaged(usize, void),
        from_generated: bool,
    ) void {
        switch (lp) {
            .src_path => |sp| {
                if (self.canonicalizeCachePath(sp.owner.root, sp.sub_path)) |real| {
                    out.origins.append(self.arena, .{
                        .path = real,
                        .via_dep_builder = if (sp.owner != owner) sp.owner else null,
                        .from_generated = from_generated,
                    }) catch @panic("OOM");
                } else {
                    self.failf("INCOMPLETE: {s}: cannot resolve src_path '{s}'", .{ context_label, sp.sub_path });
                }
            },
            .dependency => |dep| {
                if (self.canonicalizeCachePath(dep.dependency.builder.root, dep.sub_path)) |real| {
                    out.origins.append(self.arena, .{
                        .path = real,
                        .via_dep_builder = dep.dependency.builder,
                        .from_generated = from_generated,
                    }) catch @panic("OOM");
                } else {
                    self.failf("INCOMPLETE: {s}: cannot resolve dependency path '{s}'", .{ context_label, dep.sub_path });
                }
            },
            .cwd_relative => |rel| {
                if (self.canonicalizeCwdPath(rel)) |real| {
                    out.origins.append(self.arena, .{
                        .path = real,
                        .via_dep_builder = null,
                        .from_generated = from_generated,
                    }) catch @panic("OOM");
                } else {
                    self.failf("INCOMPLETE: {s}: cannot resolve cwd_relative path '{s}'", .{ context_label, rel });
                }
            },
            .relative => |r| switch (r.base) {
                .cwd => {
                    if (self.canonicalizeCwdPath(r.sub_path)) |real| {
                        out.origins.append(self.arena, .{
                            .path = real,
                            .via_dep_builder = null,
                            .from_generated = from_generated,
                        }) catch @panic("OOM");
                    } else {
                        self.failf("INCOMPLETE: {s}: cannot resolve relative cwd path '{s}'", .{ context_label, r.sub_path });
                    }
                },
                .build_root => {
                    if (self.canonicalizeCachePath(owner.root, r.sub_path)) |real| {
                        out.origins.append(self.arena, .{
                            .path = real,
                            .via_dep_builder = null,
                            .from_generated = from_generated,
                        }) catch @panic("OOM");
                    } else {
                        self.failf("INCOMPLETE: {s}: cannot resolve build_root path '{s}'", .{ context_label, r.sub_path });
                    }
                },
                .zig_lib, .zig_exe, .libc_runtimes => {
                    // Zig toolchain stdlib/binary/runtimes are outside any repo module graph.
                    out.inline_only = true;
                },
                .local_cache,
                .global_cache,
                .install_prefix,
                .install_lib,
                .install_bin,
                .install_include,
                .deployed_prefix,
                .deployed_lib,
                .deployed_bin,
                .deployed_include,
                => {
                    self.failf("INCOMPLETE: {s}: untraceable relative path (base={s}, sub='{s}')", .{ context_label, @tagName(r.base), r.sub_path });
                },
            },
            .generated => |g| {
                const idx: usize = @backingInt(g.index);
                if (idx >= self.b.graph.generated_files.items.len) {
                    self.failf("INCOMPLETE: {s}: generated file index {d} out of range", .{ context_label, idx });
                    return;
                }
                const gop = seen_gen.getOrPut(self.arena, idx) catch @panic("OOM");
                if (gop.found_existing) return;
                const producer: *Step = self.b.graph.generated_files.items[idx];
                switch (producer.tag) {
                    .write_file => {
                        const wf: *Step.WriteFile = @fieldParentPtr("step", producer);
                        const before = out.origins.items.len;
                        for (wf.copies.items) |cp| {
                            self.traceLazyPath(cp.src_file, wf.step.owner, kind, context_label, out, seen_gen, true);
                        }
                        for (wf.directories.items) |dir| {
                            self.traceLazyPath(dir.src_path, wf.step.owner, kind, context_label, out, seen_gen, true);
                        }
                        if (out.origins.items.len == before and wf.embeds.items.len > 0) {
                            out.inline_only = true;
                        } else if (out.origins.items.len == before and wf.copies.items.len == 0 and wf.directories.items.len == 0) {
                            self.failf("INCOMPLETE: {s}: WriteFile step '{s}' has no traceable inputs or embeds", .{ context_label, wf.step.name });
                        }
                    },
                    .options => {
                        out.inline_only = true;
                    },
                    .translate_c => {
                        const tc: *Step.TranslateC = @fieldParentPtr("step", producer);
                        self.recordTranslateC(tc);
                        self.traceLazyPath(tc.source, tc.step.owner, .source, context_label, out, seen_gen, true);
                    },
                    .run => {
                        const run: *Step.Run = @fieldParentPtr("step", producer);
                        // Trace input LazyPath arguments (`argv[1..]`, skipping `argv[0]` tool binary
                        // so invoking a Quicksilver CLI tool on a plugin's own input is permitted).
                        var traced_any = false;
                        for (run.argv.items, 0..) |arg, ai| {
                            if (ai == 0 and arg == .artifact) continue;
                            switch (arg) {
                                .lazy_path => |dlp| {
                                    traced_any = true;
                                    self.traceLazyPath(dlp.lazy_path, run.step.owner, kind, context_label, out, seen_gen, true);
                                },
                                .decorated_directory => |dd| {
                                    // Quicksilver's own AOT identity step passes bare `.cache_root`
                                    // (`--hash-cache-dir=.cache_root`) as a scratch hash-cache dir.
                                    // Non-empty subpaths and non-Quicksilver builders still fail closed.
                                    if (self.qs_builder != null and
                                        run.step.owner == self.qs_builder.? and
                                        dd.lazy_path == .relative and
                                        dd.lazy_path.relative.base == .local_cache and
                                        dd.lazy_path.relative.sub_path.len == 0)
                                    {
                                        continue;
                                    }
                                    traced_any = true;
                                    self.traceLazyPath(dd.lazy_path, run.step.owner, kind, context_label, out, seen_gen, true);
                                },
                                .file_content => |fc| {
                                    traced_any = true;
                                    self.traceLazyPath(fc.lazy_path, run.step.owner, kind, context_label, out, seen_gen, true);
                                },
                                else => {},
                            }
                        }
                        if (!traced_any) {
                            // A Run step with zero traceable source inputs (e.g. invoking an
                            // in-tree codegen binary like `qs-fusion-gen` with only scalar flags
                            // and output paths) is owned by `run.step.owner`.
                            if (self.canonicalizeCachePath(run.step.owner.root, "")) |owner_real| {
                                out.origins.append(self.arena, .{
                                    .path = owner_real,
                                    .via_dep_builder = if (run.step.owner != owner) run.step.owner else null,
                                    .from_generated = true,
                                }) catch @panic("OOM");
                            } else {
                                self.failf("INCOMPLETE: {s}: cannot resolve Run step owner root for '{s}'", .{ context_label, run.step.name });
                            }
                        }
                    },
                    else => {
                        self.failf(
                            "INCOMPLETE: {s}: untraceable generated producer '{s}' (tag={s})",
                            .{ context_label, producer.name, @tagName(producer.tag) },
                        );
                    },
                }
            },
        }
    }
};

fn pathIsInside(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, child, parent)) return true;
    if (parent.len == 0) return false;
    if (parent[parent.len - 1] == '/') {
        return std.mem.startsWith(u8, child, parent);
    }
    return child.len > parent.len and std.mem.startsWith(u8, child, parent) and child[parent.len] == '/';
}

fn pathIsInsideAny(child: []const u8, parents: []const []const u8) bool {
    for (parents) |parent| {
        if (pathIsInside(child, parent)) return true;
    }
    return false;
}

/// Folders of public C headers in the Quicksilver repository. `quicksilver_backend.h` lies in the folder
/// of the core package.
const PUBLIC_INCLUDE_DIRS = [_][]const u8{ "include", "packages/quicksilver-core/include" };

fn dirIsQuicksilverPackage(io: std.Io, arena: std.mem.Allocator, dir_path: []const u8) bool {
    const zon_path = std.fs.path.join(arena, &.{ dir_path, "build.zig.zon" }) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, zon_path, arena, .limited(64 * 1024)) catch return false;
    return std.mem.indexOf(u8, bytes, ".name = .quicksilver") != null or
        std.mem.indexOf(u8, bytes, ".name = \"quicksilver\"") != null;
}

fn dirHasQuicksilverZon(io: std.Io, arena: std.mem.Allocator, start_path: []const u8) bool {
    var cur: []const u8 = start_path;
    var depth: usize = 0;
    while (depth < 16) : (depth += 1) {
        const zon_path = std.fs.path.join(arena, &.{ cur, "build.zig.zon" }) catch return false;
        if (std.Io.Dir.cwd().readFileAlloc(io, zon_path, arena, .limited(64 * 1024))) |bytes| {
            if (std.mem.indexOf(u8, bytes, ".name = .quicksilver") != null or
                std.mem.indexOf(u8, bytes, ".name = \"quicksilver\"") != null)
            {
                return true;
            }
            return false;
        } else |_| {}
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
    return false;
}

/// Returns true if any ancestor directory strictly below `owner_root_real` (stopping BEFORE
/// `owner_root_real` itself) contains a `build.zig.zon` declaring `.name = .quicksilver`.
/// Walks through intermediate subpackage `.zon`s so vendored `deps/quicksilver/packages/qsenv/...`
/// is caught just like `deps/quicksilver/packages/quicksilver-core/root.zig`, while an in-tree consumer whose own
/// `owner_root_real` lives under Quicksilver's repo root is never misclassified.
fn hasNestedQuicksilverZonInsideRoot(
    io: std.Io,
    arena: std.mem.Allocator,
    start_path: []const u8,
    owner_root_real: []const u8,
) bool {
    var cur: []const u8 = start_path;
    var depth: usize = 0;
    while (depth < 32) : (depth += 1) {
        if (std.mem.eql(u8, cur, owner_root_real)) return false;
        if (!pathIsInside(cur, owner_root_real)) return false;
        if (dirIsQuicksilverPackage(io, arena, cur)) return true;
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
    return false;
}

fn formatErrorsAndFailStep(b: *std.Build, prefix: []const u8, errors: []const []const u8) *Step {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    out.appendSlice(b.allocator, prefix) catch @panic("OOM");
    for (errors) |e| {
        out.appendSlice(b.allocator, "\n  - ") catch @panic("OOM");
        out.appendSlice(b.allocator, e) catch @panic("OOM");
    }
    const fail = b.addFail(out.items);
    return &fail.step;
}

fn sortUniqueStrings(arena: std.mem.Allocator, map: *const std.StringHashMapUnmanaged(void)) [][]const u8 {
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    var it = map.keyIterator();
    while (it.next()) |k| list.append(arena, k.*) catch @panic("OOM");
    std.mem.sort([]const u8, list.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    return list.items;
}

const TestReachManifest = struct {
    repo_root_real: []const u8,
    skip_root_dir: ?[]const u8 = null,
    test_root_rows: []const []const u8,
    unconfigured_paths: []const []const u8,
    unconfigured_filter_rows: []const []const u8,
    gpu_programs: []const []const u8,
};

fn writeManifestAndRunZigcheck(
    b: *std.Build,
    zigcheck_exe: *Step.Compile,
    core_roots: *const std.StringHashMapUnmanaged(void),
    non_core_roots: *const std.StringHashMapUnmanaged(void),
    test_reach: ?TestReachManifest,
    manifest_name: []const u8,
) *Step {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    const sorted_core = sortUniqueStrings(b.allocator, core_roots);
    const sorted_non_core = sortUniqueStrings(b.allocator, non_core_roots);
    for (sorted_core) |p| {
        buf.appendSlice(b.allocator, "CORE_ROOT\t") catch @panic("OOM");
        buf.appendSlice(b.allocator, p) catch @panic("OOM");
        buf.append(b.allocator, '\n') catch @panic("OOM");
    }
    for (sorted_non_core) |p| {
        if (core_roots.contains(p)) continue;
        buf.appendSlice(b.allocator, "NON_CORE_ROOT\t") catch @panic("OOM");
        buf.appendSlice(b.allocator, p) catch @panic("OOM");
        buf.append(b.allocator, '\n') catch @panic("OOM");
    }
    if (test_reach) |tr| {
        buf.appendSlice(b.allocator, "REPO_ROOT\t") catch @panic("OOM");
        buf.appendSlice(b.allocator, tr.repo_root_real) catch @panic("OOM");
        buf.append(b.allocator, '\n') catch @panic("OOM");
        if (tr.skip_root_dir) |skip| {
            buf.appendSlice(b.allocator, "SKIP_ROOT_DIR\t") catch @panic("OOM");
            buf.appendSlice(b.allocator, skip) catch @panic("OOM");
            buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (tr.test_root_rows) |row| {
            buf.appendSlice(b.allocator, row) catch @panic("OOM");
            buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (tr.unconfigured_paths) |p| {
            buf.appendSlice(b.allocator, "TEST_UNCONFIGURED\t") catch @panic("OOM");
            buf.appendSlice(b.allocator, p) catch @panic("OOM");
            buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (tr.unconfigured_filter_rows) |row| {
            buf.appendSlice(b.allocator, row) catch @panic("OOM");
            buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (tr.gpu_programs) |name| {
            buf.appendSlice(b.allocator, "GPU_PROGRAM\t") catch @panic("OOM");
            buf.appendSlice(b.allocator, name) catch @panic("OOM");
            buf.append(b.allocator, '\n') catch @panic("OOM");
        }
    }
    const wf = b.addWriteFiles();
    const manifest_lp = wf.add(manifest_name, buf.items);
    const run = b.addRunArtifact(zigcheck_exe);
    run.addArg("--resolved-graph");
    run.addFileArg(manifest_lp);
    // Re-check live repository `.zig` files even when the build graph manifest bytes are unchanged.
    run.has_side_effects = true;
    return &run.step;
}

fn isPathUnderRoot(path: []const u8, root_real: []const u8) bool {
    if (std.mem.eql(u8, path, root_real)) return true;
    return std.mem.startsWith(u8, path, root_real) and
        path.len > root_real.len and
        path[root_real.len] == '/';
}

/// The names of all programs that `auth.gpu_program_steps` build or start. The walk stops at a program, so the tools that build it do not count.
fn collectGpuPrograms(b: *std.Build, col: *Collector, auth: CoreAuthorized) []const []const u8 {
    var names: std.StringHashMapUnmanaged(void) = .empty;
    var visited: std.AutoHashMapUnmanaged(*Step, void) = .empty;
    var queue: std.ArrayListUnmanaged(*Step) = .empty;
    for (auth.gpu_program_steps) |step_name| {
        const tls = b.top_level_steps.get(step_name) orelse {
            col.failf("INCOMPLETE: GPU program step '{s}' is not registered in b.top_level_steps", .{step_name});
            continue;
        };
        queue.append(b.allocator, &tls.step) catch @panic("OOM");
    }
    var qi: usize = 0;
    while (qi < queue.items.len) : (qi += 1) {
        const st = queue.items[qi];
        if ((visited.getOrPut(b.allocator, st) catch @panic("OOM")).found_existing) continue;
        if (st.tag == .compile) {
            const c: *Step.Compile = @fieldParentPtr("step", st);
            if (c.kind == .exe or c.kind.isTest()) names.put(b.allocator, c.name, {}) catch @panic("OOM");
            continue;
        }
        if (st.tag == .run) {
            const run: *Step.Run = @fieldParentPtr("step", st);
            for (run.argv.items) |arg| {
                if (arg == .artifact) queue.append(b.allocator, &arg.artifact.artifact.step) catch @panic("OOM");
            }
        }
        queue.appendSlice(b.allocator, st.dependencies.items) catch @panic("OOM");
    }
    if (auth.gpu_program_steps.len > 0 and names.count() == 0) col.failf("INCOMPLETE: the GPU test steps build no program", .{});
    return sortUniqueStrings(b.allocator, &names);
}

fn collectTestReachManifest(
    b: *std.Build,
    col: *Collector,
    auth: CoreAuthorized,
    core_root_real: []const u8,
) TestReachManifest {
    var test_root_set: std.StringHashMapUnmanaged(void) = .empty;
    var unconfigured_set: std.StringHashMapUnmanaged(void) = .empty;
    var unconfigured_filter_set: std.StringHashMapUnmanaged(void) = .empty;

    for (auth.unconfigured_test_paths) |p| {
        if (p.len == 0 or std.mem.indexOfAny(u8, p, "\t\r\n") != null) {
            col.failf("INCOMPLETE: invalid unconfigured_test_paths entry '{s}'", .{p});
            continue;
        }
        unconfigured_set.put(b.allocator, p, {}) catch @panic("OOM");
    }
    for (auth.unconfigured_test_filters) |uf| {
        if (uf.rel_path.len == 0 or uf.filter.len == 0 or
            std.mem.indexOfAny(u8, uf.rel_path, "\t\r\n") != null or
            std.mem.indexOfAny(u8, uf.filter, "\t\r\n") != null)
        {
            col.failf("INCOMPLETE: invalid unconfigured_test_filters entry", .{});
            continue;
        }
        const line = b.fmt("TEST_UNCONFIGURED_FILTER\t{s}\t{s}", .{ uf.rel_path, uf.filter });
        unconfigured_filter_set.put(b.allocator, line, {}) catch @panic("OOM");
    }

    for (auth.test_gate_steps) |gate_name| {
        const tls = b.top_level_steps.get(gate_name) orelse {
            col.failf("INCOMPLETE: T-REACH gate step '{s}' is not registered in b.top_level_steps", .{gate_name});
            continue;
        };

        var visited: std.AutoHashMapUnmanaged(*Step, void) = .empty;
        var queue: std.ArrayListUnmanaged(*Step) = .empty;
        visited.put(b.allocator, &tls.step, {}) catch @panic("OOM");
        queue.append(b.allocator, &tls.step) catch @panic("OOM");

        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const st = queue.items[qi];
            if (st.tag == .run) {
                const run: *Step.Run = @fieldParentPtr("step", st);
                for (run.argv.items) |arg| {
                    if (arg != .artifact) continue;
                    const c: *Step.Compile = arg.artifact.artifact;
                    if (!c.kind.isTest()) continue;

                    const rsf = c.root_module.root_source_file orelse {
                        col.failf("INCOMPLETE: T-REACH test step '{s}' under gate '{s}' has null root_source_file", .{ c.name, gate_name });
                        continue;
                    };
                    var tr: TraceResult = .{};
                    var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                    col.traceLazyPath(rsf, c.root_module.owner, .source, "test.root_source_file", &tr, &sg, false);
                    var resolved_root: ?[]const u8 = null;
                    for (tr.origins.items) |o| {
                        if (std.mem.endsWith(u8, o.path, ".zig")) {
                            resolved_root = o.path;
                            break;
                        }
                    }
                    const root_real = resolved_root orelse {
                        col.failf("INCOMPLETE: T-REACH test step '{s}' under gate '{s}' has untraceable root_source_file", .{ c.name, gate_name });
                        continue;
                    };

                    const owner_real = col.canonicalizeCachePath(c.root_module.owner.root, "") orelse core_root_real;
                    const owner_rel: []const u8 = if (std.mem.eql(u8, owner_real, core_root_real))
                        "."
                    else if (isPathUnderRoot(owner_real, core_root_real))
                        owner_real[core_root_real.len + 1 ..]
                    else
                        owner_real;
                    const mod_label = b.fmt("{s}:{s}", .{ owner_rel, c.name });

                    const is_cli_filter = blk: {
                        if (auth.cli_filters.len == 0 or c.filters.len != auth.cli_filters.len) break :blk false;
                        for (c.filters, auth.cli_filters) |a_f, b_f| {
                            if (!std.mem.eql(u8, a_f, b_f)) break :blk false;
                        }
                        break :blk true;
                    };

                    // Also recognize runtime `--qs-test-filter <name>` arguments passed to
                    // `scripts/ci/filtered_test_runner.zig` so single-binary fresh-process suites
                    // keep exact per-case T-REACH proof coverage (failing closed if a case is dropped).
                    var runner_filters: std.ArrayListUnmanaged([]const u8) = .empty;
                    var ri: usize = 0;
                    while (ri + 1 < run.argv.items.len) : (ri += 1) {
                        const a = run.argv.items[ri];
                        const b_arg = run.argv.items[ri + 1];
                        if (a == .bytes and std.mem.eql(u8, a.bytes, "--qs-test-filter") and b_arg == .bytes) {
                            runner_filters.append(b.allocator, b_arg.bytes) catch @panic("OOM");
                            ri += 1;
                        }
                    }

                    var row_buf: std.ArrayListUnmanaged(u8) = .empty;
                    row_buf.appendSlice(b.allocator, "TEST_ROOT\t") catch @panic("OOM");
                    row_buf.appendSlice(b.allocator, gate_name) catch @panic("OOM");
                    row_buf.append(b.allocator, '\t') catch @panic("OOM");
                    row_buf.appendSlice(b.allocator, mod_label) catch @panic("OOM");
                    row_buf.append(b.allocator, '\t') catch @panic("OOM");
                    row_buf.appendSlice(b.allocator, root_real) catch @panic("OOM");
                    if (runner_filters.items.len > 0) {
                        row_buf.appendSlice(b.allocator, "\tfixed") catch @panic("OOM");
                        for (runner_filters.items) |flt| {
                            if (flt.len == 0 or std.mem.indexOfAny(u8, flt, "\t\r\n") != null) {
                                col.failf("INCOMPLETE: T-REACH test step '{s}' has invalid --qs-test-filter string", .{c.name});
                                continue;
                            }
                            row_buf.append(b.allocator, '\t') catch @panic("OOM");
                            row_buf.appendSlice(b.allocator, flt) catch @panic("OOM");
                        }
                    } else if (c.filters.len == 0 or is_cli_filter) {
                        row_buf.appendSlice(b.allocator, "\tunfiltered") catch @panic("OOM");
                    } else {
                        row_buf.appendSlice(b.allocator, "\tfixed") catch @panic("OOM");
                        for (c.filters) |flt| {
                            if (flt.len == 0 or std.mem.indexOfAny(u8, flt, "\t\r\n") != null) {
                                col.failf("INCOMPLETE: T-REACH test step '{s}' has invalid filter string", .{c.name});
                                continue;
                            }
                            row_buf.append(b.allocator, '\t') catch @panic("OOM");
                            row_buf.appendSlice(b.allocator, flt) catch @panic("OOM");
                        }
                    }
                    test_root_set.put(b.allocator, row_buf.items, {}) catch @panic("OOM");
                }
            }
            for (st.dependencies.items) |dep| {
                const gop = visited.getOrPut(b.allocator, dep) catch @panic("OOM");
                if (!gop.found_existing) {
                    queue.append(b.allocator, dep) catch @panic("OOM");
                }
            }
        }
    }

    return .{
        .repo_root_real = core_root_real,
        .skip_root_dir = auth.skip_root_dir,
        .test_root_rows = sortUniqueStrings(b.allocator, &test_root_set),
        .unconfigured_paths = sortUniqueStrings(b.allocator, &unconfigured_set),
        .unconfigured_filter_rows = sortUniqueStrings(b.allocator, &unconfigured_filter_set),
        .gpu_programs = collectGpuPrograms(b, col, auth),
    };
}

/// Audits the core Quicksilver build graph:
/// - Every canonical core root (`packages/quicksilver-core/root.zig`, `quickformats`,
///   `quickgroup_llm`, `qs_metal.m`, `qs_metal.h`) is compiled exclusively by `quicksilverModules`.
/// - Every canonical package-owned leaf (`fsopen`, `qsenv`, `qsgate`, `qsyaml`, `cabi_error`,
///   `devmatch`, `quickdevice`, `quickgroup_common_header`, `qd_metal.m`) is compiled exclusively
///   by its owning package `build.zig` (at most once per `*std.Build` instance).
/// - On macOS, every authorized `quicksilver` root compiling `qs_metal.m` passes `-include` with
///   the canonical `qs_no_env.h` poison header.
/// - Emits a canonical-path manifest to `zigcheck --resolved-graph` for multi-seed alias closure.
pub fn addCoreGraphAudit(
    b: *std.Build,
    auth: CoreAuthorized,
    zigcheck_exe: *Step.Compile,
) *Step {
    var col: Collector = .{
        .b = b,
        .qs_builder = auth.core_builder,
        .arena = b.allocator,
        .io = b.graph.io,
    };
    col.walkAll();

    const core_root_real = col.canonicalizeCachePath(auth.core_builder.root, "") orelse {
        col.failf("INCOMPLETE: cannot resolve core build root", .{});
        return formatErrorsAndFailStep(b, "MG-1 core graph audit failed:", col.errors.items);
    };
    const poison_real = blk: {
        var tr: TraceResult = .{};
        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
        col.traceLazyPath(auth.poison_header, auth.core_builder, .source, "poison_header", &tr, &sg, false);
        if (tr.origins.items.len == 0) {
            col.failf("INCOMPLETE: cannot resolve poison header qs_no_env.h", .{});
            return formatErrorsAndFailStep(b, "MG-1 core graph audit failed:", col.errors.items);
        }
        break :blk tr.origins.items[0].path;
    };

    var auth_mod_set: std.AutoHashMapUnmanaged(*Module, void) = .empty;
    for (auth.modules) |m| auth_mod_set.put(b.allocator, m, {}) catch @panic("OOM");
    var auth_root_set: std.AutoHashMapUnmanaged(*Module, void) = .empty;
    for (auth.root_modules) |m| auth_root_set.put(b.allocator, m, {}) catch @panic("OOM");
    var auth_tc_set: std.AutoHashMapUnmanaged(*Step.TranslateC, void) = .empty;
    for (auth.translate_c_steps) |tc| auth_tc_set.put(b.allocator, tc, {}) catch @panic("OOM");

    // Classify every canonical path from `auth.modules`:
    // - root-owned (`m.owner == auth.core_builder`): only `auth_mod_set` may compile it.
    // - package-owned (`m.owner != auth.core_builder`): only a module whose `owner.root` matches
    //   that leaf package's canonical root may compile it (at most once per `*std.Build`).
    var root_owned_zig: std.StringHashMapUnmanaged(void) = .empty;
    var root_owned_c: std.StringHashMapUnmanaged(void) = .empty;
    var root_owned_h: std.StringHashMapUnmanaged(void) = .empty;
    var pkg_owned_zig: std.StringHashMapUnmanaged([]const u8) = .empty;
    var pkg_owned_c: std.StringHashMapUnmanaged([]const u8) = .empty;
    var all_core_zig_roots: std.StringHashMapUnmanaged(void) = .empty;

    for (auth.modules) |m| {
        const m_owner_real = col.canonicalizeCachePath(m.owner.root, "") orelse {
            col.failf("INCOMPLETE: cannot resolve authorized module owner root", .{});
            continue;
        };
        const is_root_owned = (m.owner == auth.core_builder);
        if (m.root_source_file) |rsf| {
            var tr: TraceResult = .{};
            var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
            col.traceLazyPath(rsf, m.owner, .source, "authorized.root_source_file", &tr, &sg, false);
            for (tr.origins.items) |o| {
                if (o.from_generated and !std.mem.endsWith(u8, o.path, ".zig")) continue;
                if (std.mem.endsWith(u8, o.path, ".zig")) {
                    all_core_zig_roots.put(b.allocator, o.path, {}) catch @panic("OOM");
                    if (is_root_owned) {
                        root_owned_zig.put(b.allocator, o.path, {}) catch @panic("OOM");
                    } else {
                        pkg_owned_zig.put(b.allocator, o.path, m_owner_real) catch @panic("OOM");
                    }
                }
            }
        }
        for (m.link_objects.items) |lo| {
            switch (lo) {
                .c_source_file => |csf| {
                    var tr: TraceResult = .{};
                    var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                    col.traceLazyPath(csf.file, m.owner, .source, "authorized.c_source_file", &tr, &sg, false);
                    for (tr.origins.items) |o| {
                        if (is_root_owned) {
                            root_owned_c.put(b.allocator, o.path, {}) catch @panic("OOM");
                        } else {
                            pkg_owned_c.put(b.allocator, o.path, m_owner_real) catch @panic("OOM");
                        }
                    }
                },
                .c_source_files => |csfs| {
                    for (csfs.files) |rel_f| {
                        const joined = csfs.root.join(b.allocator, rel_f) catch @panic("OOM");
                        var tr: TraceResult = .{};
                        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                        col.traceLazyPath(joined, m.owner, .source, "authorized.c_source_files", &tr, &sg, false);
                        for (tr.origins.items) |o| {
                            if (is_root_owned) {
                                root_owned_c.put(b.allocator, o.path, {}) catch @panic("OOM");
                            } else {
                                pkg_owned_c.put(b.allocator, o.path, m_owner_real) catch @panic("OOM");
                            }
                        }
                    }
                },
                .other_step, .system_lib => {}, // .other_step root_module is walked by Collector.walkModule
                .static_path, .assembly_file, .win32_resource_file => {
                    col.failf("INCOMPLETE: unsupported authorized link_object kind '{s}' in core build graph", .{@tagName(lo)});
                },
            }
        }
    }
    for (auth.translate_c_steps) |tc| {
        var tr: TraceResult = .{};
        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
        col.traceLazyPath(tc.source, tc.step.owner, .source, "authorized.translate_c", &tr, &sg, false);
        for (tr.origins.items) |o| {
            root_owned_h.put(b.allocator, o.path, {}) catch @panic("OOM");
        }
    }

    // Positive canary: verify traversal found canonical `packages/quicksilver-core/root.zig` (and `packages/quicksilver-core/c/qs_metal.m` on macOS).
    const expected_root_zig = col.canonicalizeCachePath(auth.core_builder.root, "packages/quicksilver-core/root.zig");
    if (col.modules.items.len == 0 or expected_root_zig == null or !all_core_zig_roots.contains(expected_root_zig.?)) {
        col.failf("INCOMPLETE: MG-1 canary failed — canonical packages/quicksilver-core/root.zig not observed in core build graph", .{});
    }
    if (b.graph.host.result.os.tag == .macos) {
        const expected_metal_m = col.canonicalizeCachePath(auth.core_builder.root, "packages/quicksilver-core/c/qs_metal.m");
        if (expected_metal_m == null or !root_owned_c.contains(expected_metal_m.?)) {
            col.failf("INCOMPLETE: MG-1 canary failed — canonical packages/quicksilver-core/c/qs_metal.m not observed on macOS", .{});
        }
    }

    // Track per-(builder, pkg_owned_path) uniqueness so even a leaf package cannot declare its own leaf twice.
    const BuilderPathKey = struct { builder: *std.Build, path: []const u8 };
    const BuilderPathCtx = struct {
        pub fn hash(_: @This(), k: BuilderPathKey) u64 {
            var h = std.hash.Wyhash.init(@intFromPtr(k.builder));
            h.update(k.path);
            return h.final();
        }
        pub fn eql(_: @This(), a: BuilderPathKey, b_k: BuilderPathKey) bool {
            return a.builder == b_k.builder and std.mem.eql(u8, a.path, b_k.path);
        }
    };
    var seen_pkg_leaf: std.HashMapUnmanaged(BuilderPathKey, *Module, BuilderPathCtx, 80) = .empty;

    var non_core_zig_roots: std.StringHashMapUnmanaged(void) = .empty;

    // `packages/quicksilver-core/build.zig` is the one place that makes a core, also when a user takes the core as a package of its own.
    const core_pkg_real = col.canonicalizeCachePath(auth.core_builder.root, "packages/quicksilver-core") orelse {
        col.failf("INCOMPLETE: cannot resolve the folder of the core package", .{});
        return formatErrorsAndFailStep(b, "MG-1 core graph audit failed:", col.errors.items);
    };

    for (col.modules.items) |mod| {
        const mod_owner_real = col.canonicalizeCachePath(mod.owner.root, "") orelse {
            col.failf("INCOMPLETE: cannot resolve owner root for visited module", .{});
            continue;
        };
        const is_core_pkg_mod = std.mem.eql(u8, mod_owner_real, core_pkg_real);
        const is_auth_mod = is_core_pkg_mod or auth_mod_set.contains(mod);

        if (mod.root_source_file) |rsf| {
            var tr: TraceResult = .{};
            var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
            col.traceLazyPath(rsf, mod.owner, .source, "module.root_source_file", &tr, &sg, false);
            for (tr.origins.items) |o| {
                if (root_owned_zig.contains(o.path) and !is_auth_mod) {
                    col.failf("MG-1: duplicate module compiling core-owned root '{s}' outside quicksilverModules", .{o.path});
                } else if (pkg_owned_zig.get(o.path)) |expected_pkg_root| {
                    if (!std.mem.eql(u8, mod_owner_real, expected_pkg_root)) {
                        col.failf(
                            "MG-1: module owned by '{s}' hand-declares package leaf '{s}' (owned exclusively by '{s}')",
                            .{ mod_owner_real, o.path, expected_pkg_root },
                        );
                    } else {
                        const gop = seen_pkg_leaf.getOrPut(b.allocator, .{ .builder = mod.owner, .path = o.path }) catch @panic("OOM");
                        if (gop.found_existing and gop.value_ptr.* != mod) {
                            col.failf("MG-1: package '{s}' declares duplicate module for leaf '{s}'", .{ expected_pkg_root, o.path });
                        } else {
                            gop.value_ptr.* = mod;
                        }
                    }
                } else if (std.mem.endsWith(u8, o.path, ".zig") and !is_auth_mod and !o.from_generated) {
                    non_core_zig_roots.put(b.allocator, o.path, {}) catch @panic("OOM");
                }
            }
        }

        // Check C / ObjC sources on every module.
        for (mod.link_objects.items) |lo| {
            switch (lo) {
                .c_source_file => |csf| {
                    var tr: TraceResult = .{};
                    var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                    col.traceLazyPath(csf.file, mod.owner, .source, "module.c_source_file", &tr, &sg, false);
                    for (tr.origins.items) |o| {
                        if (root_owned_c.contains(o.path) and !is_auth_mod) {
                            col.failf("MG-1: duplicate C/ObjC source '{s}' compiled outside quicksilverModules", .{o.path});
                        } else if (pkg_owned_c.get(o.path)) |expected_pkg_root| {
                            if (!std.mem.eql(u8, mod_owner_real, expected_pkg_root)) {
                                col.failf(
                                    "MG-1: module owned by '{s}' compiles '{s}' (owned exclusively by '{s}')",
                                    .{ mod_owner_real, o.path, expected_pkg_root },
                                );
                            }
                        }
                        if ((auth_root_set.contains(mod) or is_core_pkg_mod) and root_owned_c.contains(o.path)) {
                            if (!flagsIncludePoisonHeader(&col, csf.flags, poison_real)) {
                                col.failf("MG-1: authorized core module compiling '{s}' is missing -include '{s}'", .{ o.path, poison_real });
                            }
                        }
                    }
                },
                .c_source_files => |csfs| {
                    for (csfs.files) |rel_f| {
                        const joined = csfs.root.join(b.allocator, rel_f) catch @panic("OOM");
                        var tr: TraceResult = .{};
                        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                        col.traceLazyPath(joined, mod.owner, .source, "module.c_source_files", &tr, &sg, false);
                        for (tr.origins.items) |o| {
                            if (root_owned_c.contains(o.path) and !is_auth_mod) {
                                col.failf("MG-1: duplicate C/ObjC source '{s}' compiled outside quicksilverModules", .{o.path});
                            } else if (pkg_owned_c.get(o.path)) |expected_pkg_root| {
                                if (!std.mem.eql(u8, mod_owner_real, expected_pkg_root)) {
                                    col.failf(
                                        "MG-1: module owned by '{s}' compiles '{s}' (owned exclusively by '{s}')",
                                        .{ mod_owner_real, o.path, expected_pkg_root },
                                    );
                                }
                            }
                        }
                    }
                },
                .other_step, .system_lib => {}, // .other_step root_module is walked by Collector.walkModule
                .static_path, .assembly_file, .win32_resource_file => {
                    col.failf("INCOMPLETE: unsupported module link_object kind '{s}' in core build graph", .{@tagName(lo)});
                },
            }
        }
    }

    for (col.tcs.items) |tc| {
        if (auth_tc_set.contains(tc)) continue;
        if (col.canonicalizeCachePath(tc.step.owner.root, "")) |owner_real| {
            if (std.mem.eql(u8, owner_real, core_pkg_real)) continue;
        }
        var tr: TraceResult = .{};
        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
        col.traceLazyPath(tc.source, tc.step.owner, .source, "translate_c.source", &tr, &sg, false);
        for (tr.origins.items) |o| {
            if (root_owned_h.contains(o.path)) {
                col.failf("MG-1: duplicate TranslateC for core header '{s}' outside quicksilverModules", .{o.path});
            }
        }
    }

    const test_reach_opt: ?TestReachManifest = if (auth.test_gate_steps.len > 0)
        collectTestReachManifest(b, &col, auth, core_root_real)
    else
        null;

    const step = b.step(auth.step_name, "Verify resolved core module graph ownership, alias closure, and T-REACH test reachability");
    if (col.errors.items.len > 0) {
        step.dependOn(formatErrorsAndFailStep(b, "MG-1 core resolved-graph audit failed:", col.errors.items));
        return step;
    }

    const run_zc = writeManifestAndRunZigcheck(b, zigcheck_exe, &all_core_zig_roots, &non_core_zig_roots, test_reach_opt, "core_resolved_graph.tsv");
    step.dependOn(run_zc);
    return step;
}

fn flagsIncludePoisonHeader(col: *Collector, flags: []const []const u8, poison_real: []const u8) bool {
    var i: usize = 0;
    while (i < flags.len) : (i += 1) {
        if (std.mem.eql(u8, flags[i], "-include") and i + 1 < flags.len) {
            if (col.canonicalizeCwdPath(flags[i + 1])) |real| {
                if (std.mem.eql(u8, real, poison_real)) return true;
            }
            i += 1;
        }
    }
    return false;
}

/// Audits an external consumer's resolved build graph (`plugins/qwen4_hint8/build.zig`,
/// `tests/consumer/build.zig`, etc.) using containment + multi-seed `@import` closure:
/// - Every consumer-owned module's compiled sources (`root_source_file`, `CSourceFile`/`CSourceFiles`,
///   `TranslateC.source`, and traced `WriteFile`/`Run` input paths) must resolve inside the
///   consumer's own `b.root` or a declared non-Quicksilver `build.zig.zon` dependency (including
///   validated `override_dep_roots` that replace an already-declared non-Quicksilver dep and do
///   not point at Quicksilver).
/// - `include_dirs` follow the same containment rule, except the folders in `PUBLIC_INCLUDE_DIRS`
///   (public C `.h` headers only).
/// - When `qs_dep != null`, invokes `qs_dep.artifact("zigcheck") --resolved-graph <tsv>` to
///   verify no consumer module root transitively `@import`s any file in any core/leaf closure.
/// - Fails closed (`INCOMPLETE`) on any unresolvable path, untraceable generated producer, or
///   failed canary. Attach the returned step to your default test/install step.
pub fn addConsumerGraphAudit(
    b: *std.Build,
    qs_dep: ?*std.Build.Dependency,
    opts: ConsumerAuditOptions,
) *Step {
    var col: Collector = .{
        .b = b,
        .qs_builder = if (qs_dep) |qd| qd.builder else null,
        .arena = b.allocator,
        .io = b.graph.io,
    };
    col.walkAll();

    const owner_root_real = col.canonicalizeCachePath(b.root, "") orelse {
        col.failf("INCOMPLETE: cannot resolve consumer build root", .{});
        return formatErrorsAndFailStep(b, "MG-1 consumer graph audit failed:", col.errors.items);
    };

    var qs_root_real: ?[]const u8 = null;
    var qs_include_reals: std.ArrayListUnmanaged([]const u8) = .empty;
    var auth_qs_builders: std.AutoHashMapUnmanaged(*std.Build, void) = .empty;
    var all_core_zig_roots: std.StringHashMapUnmanaged(void) = .empty;

    if (qs_dep) |qd| {
        qs_root_real = col.canonicalizeCachePath(qd.builder.root, "") orelse blk: {
            col.failf("INCOMPLETE: cannot resolve quicksilver dependency root", .{});
            break :blk null;
        };
        if (qs_root_real != null) {
            for (PUBLIC_INCLUDE_DIRS) |rel| {
                const real = col.canonicalizeCachePath(qd.builder.root, rel) orelse continue;
                qs_include_reals.append(b.allocator, real) catch @panic("OOM");
            }
        }
        auth_qs_builders.put(b.allocator, qd.builder, {}) catch @panic("OOM");
        // Collect every builder owned by quicksilver and its transitive leaf packages from all exported modules.
        var qmods: std.ArrayListUnmanaged(*Module) = .empty;
        var qseen: std.AutoHashMapUnmanaged(*Module, void) = .empty;
        for (qd.builder.modules.values()) |exp_mod| {
            const gop = qseen.getOrPut(b.allocator, exp_mod) catch @panic("OOM");
            if (!gop.found_existing) qmods.append(b.allocator, exp_mod) catch @panic("OOM");
        }
        var qi: usize = 0;
        while (qi < qmods.items.len) : (qi += 1) {
            const qm = qmods.items[qi];
            auth_qs_builders.put(b.allocator, qm.owner, {}) catch @panic("OOM");
            if (qm.root_source_file) |rsf| {
                var tr: TraceResult = .{};
                var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                col.traceLazyPath(rsf, qm.owner, .source, "qs_dep.root_source_file", &tr, &sg, false);
                for (tr.origins.items) |o| {
                    if (std.mem.endsWith(u8, o.path, ".zig") and !o.from_generated) {
                        all_core_zig_roots.put(b.allocator, o.path, {}) catch @panic("OOM");
                    }
                }
            }
            for (qm.import_table.values()) |child| {
                const gop = qseen.getOrPut(b.allocator, child) catch @panic("OOM");
                if (!gop.found_existing) qmods.append(b.allocator, child) catch @panic("OOM");
            }
        }
    }

    // Validate `override_dep_roots`: each must replace an already-declared non-Quicksilver dep in `b.available_deps`
    // and must not resolve inside Quicksilver or contain a `.name = .quicksilver` zon.
    var allowed_override_roots: std.ArrayListUnmanaged([]const u8) = .empty;
    for (opts.override_dep_roots) |ov| {
        if (std.mem.eql(u8, ov.dep_name, "quicksilver")) {
            col.failf("MG-1: override_dep_roots may not override 'quicksilver'", .{});
            continue;
        }
        var declared = false;
        for (b.available_deps) |entry| {
            if (std.mem.eql(u8, entry[0], ov.dep_name)) {
                declared = true;
                break;
            }
        }
        if (!declared) {
            col.failf("MG-1: override_dep_roots entry '{s}' is not declared in consumer build.zig.zon", .{ov.dep_name});
            continue;
        }
        var tr: TraceResult = .{};
        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
        col.traceLazyPath(ov.root, b, .include_dir, "override_dep_roots", &tr, &sg, false);
        for (tr.origins.items) |o| {
            if (qs_root_real) |qr| {
                if (pathIsInside(o.path, qr) or pathIsInside(qr, o.path)) {
                    col.failf("MG-1: override_dep_roots '{s}' resolves to Quicksilver root '{s}'", .{ ov.dep_name, o.path });
                    continue;
                }
            }
            if (dirHasQuicksilverZon(b.graph.io, b.allocator, o.path)) {
                col.failf("MG-1: override_dep_roots '{s}' points into a Quicksilver checkout '{s}'", .{ ov.dep_name, o.path });
                continue;
            }
            allowed_override_roots.append(b.allocator, o.path) catch @panic("OOM");
        }
    }

    // Positive canary: verify non-empty module traversal and (when `qs_dep != null`) canonical `packages/quicksilver-core/root.zig`.
    if (col.modules.items.len == 0) {
        col.failf("INCOMPLETE: MG-1 consumer canary failed — zero modules observed in build graph", .{});
    }
    if (qs_dep) |qd| {
        const expected_qs_root_zig = col.canonicalizeCachePath(qd.builder.root, "packages/quicksilver-core/root.zig");
        if (expected_qs_root_zig == null or !all_core_zig_roots.contains(expected_qs_root_zig.?)) {
            col.failf("INCOMPLETE: MG-1 consumer canary failed — canonical quicksilver packages/quicksilver-core/root.zig not observed", .{});
        }
    }

    var non_core_zig_roots: std.StringHashMapUnmanaged(void) = .empty;

    for (col.modules.items) |mod| {
        if (auth_qs_builders.contains(mod.owner)) {
            // Authorized Quicksilver / leaf-package module; record any `.zig` root into core closure.
            if (mod.root_source_file) |rsf| {
                var tr: TraceResult = .{};
                var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                col.traceLazyPath(rsf, mod.owner, .source, "qs.module.root_source_file", &tr, &sg, false);
                for (tr.origins.items) |o| {
                    if (std.mem.endsWith(u8, o.path, ".zig") and !o.from_generated) {
                        all_core_zig_roots.put(b.allocator, o.path, {}) catch @panic("OOM");
                    }
                }
            }
            continue;
        }

        // Consumer-owned (or non-Quicksilver dep) module: enforce containment against `mod.owner.root`.
        const mod_owner_real = col.canonicalizeCachePath(mod.owner.root, "") orelse {
            col.failf("INCOMPLETE: cannot resolve owner root for visited consumer module", .{});
            continue;
        };
        if (mod.root_source_file) |rsf| {
            var tr: TraceResult = .{};
            var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
            col.traceLazyPath(rsf, mod.owner, .source, "consumer.root_source_file", &tr, &sg, false);
            for (tr.origins.items) |o| {
                checkConsumerOrigin(
                    &col,
                    o,
                    mod_owner_real,
                    qs_root_real,
                    &.{},
                    &auth_qs_builders,
                    allowed_override_roots.items,
                    "module root_source_file",
                );
                if (std.mem.endsWith(u8, o.path, ".zig") and !o.from_generated) {
                    non_core_zig_roots.put(b.allocator, o.path, {}) catch @panic("OOM");
                }
            }
        }

        for (mod.link_objects.items) |lo| {
            switch (lo) {
                .c_source_file => |csf| {
                    var tr: TraceResult = .{};
                    var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                    col.traceLazyPath(csf.file, mod.owner, .source, "consumer.c_source_file", &tr, &sg, false);
                    for (tr.origins.items) |o| {
                        checkConsumerOrigin(
                            &col,
                            o,
                            mod_owner_real,
                            qs_root_real,
                            &.{},
                            &auth_qs_builders,
                            allowed_override_roots.items,
                            "C/ObjC source",
                        );
                    }
                },
                .c_source_files => |csfs| {
                    for (csfs.files) |rel_f| {
                        const joined = csfs.root.join(b.allocator, rel_f) catch @panic("OOM");
                        var tr: TraceResult = .{};
                        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                        col.traceLazyPath(joined, mod.owner, .source, "consumer.c_source_files", &tr, &sg, false);
                        for (tr.origins.items) |o| {
                            checkConsumerOrigin(
                                &col,
                                o,
                                mod_owner_real,
                                qs_root_real,
                                &.{},
                                &auth_qs_builders,
                                allowed_override_roots.items,
                                "C/ObjC source",
                            );
                        }
                    }
                },
                .other_step, .system_lib => {}, // .other_step root_module is walked by Collector.walkModule
                .static_path, .assembly_file, .win32_resource_file => {
                    col.failf("INCOMPLETE: unsupported consumer link_object kind '{s}' in consumer build graph", .{@tagName(lo)});
                },
            }
        }

        for (mod.include_dirs.items) |inc| {
            const inc_lp: ?LazyPath = switch (inc) {
                .path => |p| p,
                .path_system => |p| p,
                .path_after => |p| p,
                .embed_path => |p| p,
                else => null,
            };
            if (inc_lp) |lp| {
                var tr: TraceResult = .{};
                var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                col.traceLazyPath(lp, mod.owner, .include_dir, "consumer.include_dir", &tr, &sg, false);
                for (tr.origins.items) |o| {
                    checkConsumerOrigin(
                        &col,
                        o,
                        mod_owner_real,
                        qs_root_real,
                        qs_include_reals.items,
                        &auth_qs_builders,
                        allowed_override_roots.items,
                        "include_dir",
                    );
                }
            }
        }
    }

    for (col.tcs.items) |tc| {
        if (auth_qs_builders.contains(tc.step.owner)) continue;
        const tc_owner_real = col.canonicalizeCachePath(tc.step.owner.root, "") orelse {
            col.failf("INCOMPLETE: cannot resolve owner root for TranslateC step", .{});
            continue;
        };
        {
            var tr: TraceResult = .{};
            var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
            col.traceLazyPath(tc.source, tc.step.owner, .source, "consumer.translate_c.source", &tr, &sg, false);
            for (tr.origins.items) |o| {
                checkConsumerOrigin(
                    &col,
                    o,
                    tc_owner_real,
                    qs_root_real,
                    qs_include_reals.items,
                    &auth_qs_builders,
                    allowed_override_roots.items,
                    "TranslateC source",
                );
            }
        }
        for (tc.include_dirs.items) |inc| {
            const inc_lp: ?LazyPath = switch (inc) {
                .path => |p| p,
                .path_system => |p| p,
                .path_after => |p| p,
                .embed_path => |p| p,
                else => null,
            };
            if (inc_lp) |lp| {
                var tr: TraceResult = .{};
                var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
                col.traceLazyPath(lp, tc.step.owner, .include_dir, "consumer.translate_c.include_dir", &tr, &sg, false);
                for (tr.origins.items) |o| {
                    checkConsumerOrigin(
                        &col,
                        o,
                        tc_owner_real,
                        qs_root_real,
                        qs_include_reals.items,
                        &auth_qs_builders,
                        allowed_override_roots.items,
                        "TranslateC include_dir",
                    );
                }
            }
        }
    }
    _ = owner_root_real;

    const step = b.step(opts.step_name, "Verify consumer build graph containment and Quicksilver alias closure");
    if (col.errors.items.len > 0) {
        step.dependOn(formatErrorsAndFailStep(b, "MG-1 consumer resolved-graph audit failed:", col.errors.items));
        return step;
    }

    if (qs_dep) |qd| {
        const zc_exe = qd.artifact("zigcheck");
        const run_zc = writeManifestAndRunZigcheck(b, zc_exe, &all_core_zig_roots, &non_core_zig_roots, null, "consumer_resolved_graph.tsv");
        step.dependOn(run_zc);
    }
    return step;
}

fn checkConsumerOrigin(
    col: *Collector,
    origin: TracedOrigin,
    owner_root_real: []const u8,
    qs_root_real: ?[]const u8,
    qs_include_reals: []const []const u8,
    auth_qs_builders: *const std.AutoHashMapUnmanaged(*std.Build, void),
    allowed_override_roots: []const []const u8,
    what: []const u8,
) void {
    // 1. Explicit non-Quicksilver zon dependency (`turbonax.path(...)`, `mlx_serve_kit.path(...)`).
    if (origin.via_dep_builder) |dep_b| {
        if (auth_qs_builders.contains(dep_b)) {
            if (pathIsInsideAny(origin.path, qs_include_reals)) return;
            col.failf("MG-1: consumer {s} '{s}' reaches directly into Quicksilver dependency (use dep.module(\"quicksilver\") instead)", .{ what, origin.path });
            return;
        }
        // Check dep_b isn't itself a Quicksilver checkout.
        if (qs_root_real) |qr| {
            if (pathIsInside(origin.path, qr)) {
                if (pathIsInsideAny(origin.path, qs_include_reals)) return;
                col.failf("MG-1: consumer {s} '{s}' resolves inside Quicksilver root", .{ what, origin.path });
                return;
            }
        }
        if (dirHasQuicksilverZon(col.io, col.arena, origin.path)) {
            col.failf("MG-1: consumer {s} '{s}' points into a Quicksilver checkout", .{ what, origin.path });
            return;
        }
        return;
    }

    // 2. Inside Quicksilver root? When `origin.path` lies inside `qs_root_real`, allow it ONLY if:
    //    (a) `origin.path` is under one of `qs_include_reals`, the folders in `PUBLIC_INCLUDE_DIRS`
    //        (empty except for include_dir / TranslateC calls), OR
    //    (b) `owner_root_real` is strictly inside `qs_root_real` (an in-tree consumer such as
    //        `tests/consumer/`) AND `origin.path` stays inside `owner_root_real` (still checked
    //        below for nested Quicksilver packages and by `zigcheck --resolved-graph` for alias roots).
    //    This refuses a vendored/submodule Quicksilver copy inside `owner_root_real` (e.g.
    //    `deps/quicksilver/packages/quicksilver-core/root.zig`) even when `origin.path` is inside both roots.
    const owner_strictly_inside_qs = if (qs_root_real) |qr|
        (!std.mem.eql(u8, owner_root_real, qr) and pathIsInside(owner_root_real, qr))
    else
        false;
    if (qs_root_real) |qr| {
        if (pathIsInside(origin.path, qr)) {
            if (pathIsInsideAny(origin.path, qs_include_reals)) return;
            if (!(owner_strictly_inside_qs and pathIsInside(origin.path, owner_root_real))) {
                col.failf("MG-1: consumer {s} '{s}' resolves inside Quicksilver root '{s}'", .{ what, origin.path, qr });
                return;
            }
        }
    }

    // 3. Inside consumer's own package root? Refuse if any ancestor strictly below `owner_root_real`
    //    is a vendored/nested Quicksilver checkout (catches `deps/quicksilver/...` even under
    //    `-Dquicksilver=false` where `qs_root_real` is null, or a second vendored copy).
    if (pathIsInside(origin.path, owner_root_real)) {
        const same_as_qs = if (qs_root_real) |qr| std.mem.eql(u8, owner_root_real, qr) else false;
        if (!same_as_qs) {
            if (hasNestedQuicksilverZonInsideRoot(col.io, col.arena, origin.path, owner_root_real)) {
                col.failf(
                    "MG-1: consumer {s} '{s}' resolves inside a nested Quicksilver checkout under '{s}'",
                    .{ what, origin.path, owner_root_real },
                );
                return;
            }
            return;
        }
    }

    // 4. Inside one of the validated non-Quicksilver `override_dep_roots`?
    for (allowed_override_roots) |ov_root| {
        if (pathIsInside(origin.path, ov_root)) return;
    }

    // 5. Otherwise fails containment (catches `.cwd_relative = "../../../quicksilver/..."`,
    //    second checkouts, `MC`/`ME1`/`ME2`, `b.pathJoin`, and `-Dquicksilver=false` escapes).
    col.failf(
        "MG-1: consumer {s} '{s}' escapes package root '{s}' (not inside owner root or any declared non-Quicksilver dependency)",
        .{ what, origin.path, owner_root_real },
    );
}

// ── Single-Owner Quickpack Path Generator & Checker (#1114) ──────────────────

pub const QpkBackendSpec = struct {
    /// Section name in `packages/quickpack/qpk-paths.tsv` (e.g. `"metal_files"`, `"cuda_files"`).
    section: []const u8,
    /// Top-level Zig build step name (e.g. `"quickmetal"`, `"quickcuda"`).
    step_name: []const u8,
    /// Repo-relative plugin entry source file (positive canary).
    plugin_src: []const u8,
    /// True only for the Metal backend (enforces Metal AOT precompile canaries).
    is_metal: bool,
};

pub const QpkPathsOptions = struct {
    /// All modular backend plugin specs derived from `backend_catalog.ENTRIES`.
    backend_specs: []const QpkBackendSpec,
    /// Repo-relative path to the single root-owned generated TSV file.
    output_rel: []const u8 = "packages/quickpack/qpk-paths.tsv",
    /// Top-level step that writes `output_rel`.
    gen_step_name: []const u8 = "qpk-paths-gen",
    /// Top-level step that verifies `output_rel` matches the live build graph.
    check_step_name: []const u8 = "qpk-paths-check",
};

const QPK_PATHS_REGEN_CMD = "zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast";

/// Fixed root-level policy entries that cannot be discovered from the build graph or `.zon` deps:
/// the root build files themselves and the license-policy third-party attribution notice.
const FIXED_METAL_ROOT_FILES = [_][]const u8{
    "build.zig",
    "build.zig.zon",
    "LICENSE",
    "THIRD-PARTY-MLX.txt",
};

const QpkPathsCollector = struct {
    b: *std.Build,
    arena: std.mem.Allocator,
    io: std.Io,
    repo_root_real: []const u8,

    step_queue: std.ArrayListUnmanaged(*Step) = .empty,
    visited_steps: std.AutoHashMapUnmanaged(*Step, void) = .empty,
    mod_queue: std.ArrayListUnmanaged(*Module) = .empty,
    visited_modules: std.AutoHashMapUnmanaged(*Module, void) = .empty,
    seen_gen: std.AutoHashMapUnmanaged(usize, void) = .empty,
    scanned_c_files: std.StringHashMapUnmanaged(void) = .empty,
    scanned_zig_files: std.StringHashMapUnmanaged(void) = .empty,

    /// Canonical absolute paths observed inside `repo_root_real` (files and directories).
    observed_files: std.StringHashMapUnmanaged(void) = .empty,
    /// Repo-relative paths that must be covered by the final `metal_files` set.
    required_rel_paths: std.StringHashMapUnmanaged(void) = .empty,
    /// Repo-relative directories (e.g. `dirname(root_source_file)`, `dirname(c_source)`) that
    /// must be covered by a directory entry in `metal_files`.
    required_rel_dirs: std.StringHashMapUnmanaged(void) = .empty,

    errors: std.ArrayListUnmanaged([]const u8) = .empty,

    fn failf(self: *QpkPathsCollector, comptime fmt: []const u8, args: anytype) void {
        const msg = std.fmt.allocPrint(self.arena, fmt, args) catch @panic("OOM");
        self.errors.append(self.arena, msg) catch @panic("OOM");
    }

    fn enqueueStep(self: *QpkPathsCollector, st: *Step) void {
        const gop = self.visited_steps.getOrPut(self.arena, st) catch @panic("OOM");
        if (!gop.found_existing) {
            self.step_queue.append(self.arena, st) catch @panic("OOM");
        }
    }

    fn enqueueModule(self: *QpkPathsCollector, mod: *Module) void {
        const gop = self.visited_modules.getOrPut(self.arena, mod) catch @panic("OOM");
        if (!gop.found_existing) {
            self.mod_queue.append(self.arena, mod) catch @panic("OOM");
        }
    }

    fn canonicalizeCachePath(self: *QpkPathsCollector, root: std.Build.Cache.Path, sub_path: []const u8) ?[]const u8 {
        const joined = root.join(self.arena, sub_path) catch @panic("OOM");
        const rel = if (joined.sub_path.len == 0) "." else joined.sub_path;
        return joined.root_dir.handle.realPathFileAlloc(self.io, rel, self.arena) catch null;
    }

    fn canonicalizeCwdPath(self: *QpkPathsCollector, raw_path: []const u8) ?[]const u8 {
        const p = if (raw_path.len == 0) "." else raw_path;
        return std.Io.Dir.cwd().realPathFileAlloc(self.io, p, self.arena) catch null;
    }

    fn repoRelFromReal(self: *QpkPathsCollector, real_path: []const u8) ?[]const u8 {
        if (!pathIsInside(real_path, self.repo_root_real)) return null;
        if (std.mem.eql(u8, real_path, self.repo_root_real)) return "";
        const prefix_len = if (self.repo_root_real[self.repo_root_real.len - 1] == '/')
            self.repo_root_real.len
        else
            self.repo_root_real.len + 1;
        if (real_path.len <= prefix_len) return "";
        return real_path[prefix_len..];
    }

    fn recordRealPath(self: *QpkPathsCollector, real_path: []const u8, require_parent_dir: bool) void {
        const rel = self.repoRelFromReal(real_path) orelse return;
        if (rel.len == 0) return;
        // Generated artifacts inside `.zig-cache` or `zig-out` are build outputs, not source inputs.
        if (std.mem.startsWith(u8, rel, ".zig-cache/") or std.mem.eql(u8, rel, ".zig-cache") or
            std.mem.startsWith(u8, rel, "zig-out/") or std.mem.eql(u8, rel, "zig-out"))
        {
            return;
        }
        self.observed_files.put(self.arena, rel, {}) catch @panic("OOM");
        self.required_rel_paths.put(self.arena, rel, {}) catch @panic("OOM");
        if (require_parent_dir) {
            if (std.fs.path.dirname(rel)) |dir| {
                if (dir.len > 0) {
                    self.required_rel_dirs.put(self.arena, dir, {}) catch @panic("OOM");
                }
            }
        }
    }

    fn traceLazyPath(
        self: *QpkPathsCollector,
        lp: LazyPath,
        owner: *std.Build,
        context_label: []const u8,
        require_parent_dir: bool,
        scan_c_includes: bool,
    ) void {
        switch (lp) {
            .src_path => |sp| {
                if (self.canonicalizeCachePath(sp.owner.root, sp.sub_path)) |real| {
                    self.recordRealPath(real, require_parent_dir);
                    if (scan_c_includes) self.scanCQuoteIncludes(real);
                } else {
                    self.failf("INCOMPLETE: {s}: cannot resolve src_path '{s}'", .{ context_label, sp.sub_path });
                }
            },
            .dependency => |dep| {
                if (self.canonicalizeCachePath(dep.dependency.builder.root, dep.sub_path)) |real| {
                    self.recordRealPath(real, require_parent_dir);
                    if (scan_c_includes) self.scanCQuoteIncludes(real);
                } else {
                    self.failf("INCOMPLETE: {s}: cannot resolve dependency path '{s}'", .{ context_label, dep.sub_path });
                }
            },
            .cwd_relative => |rel| {
                if (self.canonicalizeCwdPath(rel)) |real| {
                    self.recordRealPath(real, require_parent_dir);
                    if (scan_c_includes) self.scanCQuoteIncludes(real);
                } else {
                    // External SDK paths on non-macOS hosts are outside the repo; fail closed if
                    // it points inside the repo or is relative.
                    if (!std.fs.path.isAbsolute(rel) or pathIsInside(rel, self.repo_root_real)) {
                        self.failf("INCOMPLETE: {s}: cannot resolve cwd_relative path '{s}'", .{ context_label, rel });
                    }
                }
            },
            .relative => |r| switch (r.base) {
                .cwd => {
                    if (self.canonicalizeCwdPath(r.sub_path)) |real| {
                        self.recordRealPath(real, require_parent_dir);
                        if (scan_c_includes) self.scanCQuoteIncludes(real);
                    } else {
                        self.failf("INCOMPLETE: {s}: cannot resolve relative cwd path '{s}'", .{ context_label, r.sub_path });
                    }
                },
                .build_root => {
                    if (self.canonicalizeCachePath(owner.root, r.sub_path)) |real| {
                        self.recordRealPath(real, require_parent_dir);
                        if (scan_c_includes) self.scanCQuoteIncludes(real);
                    } else {
                        self.failf("INCOMPLETE: {s}: cannot resolve relative build_root path '{s}'", .{ context_label, r.sub_path });
                    }
                },
                .zig_lib, .zig_exe, .libc_runtimes => {},
                .local_cache,
                .global_cache,
                .install_prefix,
                .install_lib,
                .install_bin,
                .install_include,
                .deployed_prefix,
                .deployed_lib,
                .deployed_bin,
                .deployed_include,
                => {
                    self.failf("INCOMPLETE: {s}: untraceable relative path (base={s}, sub='{s}')", .{ context_label, @tagName(r.base), r.sub_path });
                },
            },
            .generated => |g| {
                const idx: usize = @intFromEnum(g.index);
                if (idx >= self.b.graph.generated_files.items.len) {
                    self.failf("INCOMPLETE: {s}: generated file index {d} out of range", .{ context_label, idx });
                    return;
                }
                // Always enqueue the producer step into the step worklist so post-build()
                // module-implied dependencies (Zig 0.17 Serialize.zig) are walked too.
                const producer: *Step = self.b.graph.generated_files.items[idx];
                self.enqueueStep(producer);
                const gop = self.seen_gen.getOrPut(self.arena, idx) catch @panic("OOM");
                if (gop.found_existing) return;
                switch (producer.tag) {
                    .write_file, .options, .translate_c, .run => {},
                    else => {
                        self.failf(
                            "INCOMPLETE: {s}: untraceable generated producer '{s}' (tag={s})",
                            .{ context_label, producer.name, @tagName(producer.tag) },
                        );
                    },
                }
            },
        }
    }

    fn scanCFlags(self: *QpkPathsCollector, flags: []const []const u8) void {
        var i: usize = 0;
        while (i < flags.len) : (i += 1) {
            const fl = flags[i];
            var candidate: ?[]const u8 = null;
            if ((std.mem.eql(u8, fl, "-include") or std.mem.eql(u8, fl, "-I") or std.mem.eql(u8, fl, "-isystem")) and i + 1 < flags.len) {
                candidate = flags[i + 1];
                i += 1;
            } else if (std.mem.startsWith(u8, fl, "-I") and fl.len > 2) {
                candidate = fl[2..];
            } else if (std.mem.startsWith(u8, fl, "-isystem") and fl.len > "-isystem".len) {
                candidate = fl["-isystem".len..];
            } else if (std.mem.startsWith(u8, fl, "-include") and fl.len > "-include".len) {
                candidate = fl["-include".len..];
            }
            if (candidate) |raw| {
                if (self.canonicalizeCwdPath(raw)) |real| {
                    if (pathIsInside(real, self.repo_root_real)) {
                        self.recordRealPath(real, false);
                        if (std.mem.endsWith(u8, real, ".h") or std.mem.endsWith(u8, real, ".hpp")) {
                            self.scanCQuoteIncludes(real);
                        }
                    }
                }
            }
        }
    }

    fn scanCQuoteIncludes(self: *QpkPathsCollector, real_file: []const u8) void {
        if (!pathIsInside(real_file, self.repo_root_real)) return;
        const gop = self.scanned_c_files.getOrPut(self.arena, real_file) catch @panic("OOM");
        if (gop.found_existing) return;
        const bytes = std.Io.Dir.cwd().readFileAlloc(self.io, real_file, self.arena, .limited(2 * 1024 * 1024)) catch return;
        const base_dir = std.fs.path.dirname(real_file) orelse return;
        var lines = std.mem.splitScalar(u8, bytes, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (!std.mem.startsWith(u8, trimmed, "#")) continue;
            const after_hash = std.mem.trimStart(u8, trimmed[1..], " \t");
            if (!std.mem.startsWith(u8, after_hash, "include")) continue;
            const after_inc = after_hash["include".len..];
            if (after_inc.len == 0 or (after_inc[0] != ' ' and after_inc[0] != '\t' and after_inc[0] != '"')) continue;
            const rest = std.mem.trimStart(u8, after_inc, " \t");
            if (rest.len < 3 or rest[0] != '"') continue;
            const end_q = std.mem.indexOfScalarPos(u8, rest, 1, '"') orelse continue;
            const inc_rel = rest[1..end_q];
            if (inc_rel.len == 0) continue;
            const joined = std.fs.path.join(self.arena, &.{ base_dir, inc_rel }) catch @panic("OOM");
            if (self.canonicalizeCwdPath(joined)) |inc_real| {
                if (pathIsInside(inc_real, self.repo_root_real)) {
                    self.recordRealPath(inc_real, true);
                    self.scanCQuoteIncludes(inc_real);
                }
            }
        }
    }

    fn drain(self: *QpkPathsCollector) void {
        var si: usize = 0;
        var mi: usize = 0;
        while (si < self.step_queue.items.len or mi < self.mod_queue.items.len) {
            while (si < self.step_queue.items.len) : (si += 1) {
                const st = self.step_queue.items[si];
                self.processStep(st);
            }
            while (mi < self.mod_queue.items.len) : (mi += 1) {
                const mod = self.mod_queue.items[mi];
                self.processModule(mod);
            }
        }
    }

    fn processStep(self: *QpkPathsCollector, st: *Step) void {
        switch (st.tag) {
            .compile => {
                const c: *Step.Compile = @fieldParentPtr("step", st);
                self.enqueueModule(c.root_module);
            },
            .translate_c => {
                const tc: *Step.TranslateC = @fieldParentPtr("step", st);
                self.traceLazyPath(tc.source, tc.step.owner, "translate_c.source", true, true);
                for (tc.include_dirs.items) |inc| {
                    switch (inc) {
                        .path, .path_system, .path_after, .embed_path => |p| {
                            self.traceLazyPath(p, tc.step.owner, "translate_c.include_dir", false, false);
                        },
                        .other_step => |other| self.enqueueModule(other.root_module),
                        else => {},
                    }
                }
            },
            .run => {
                const run: *Step.Run = @fieldParentPtr("step", st);
                // Walk ALL argv entries including argv[0] `.artifact` (e.g. `qs-aot`, `qs-fusion-gen`).
                for (run.argv.items) |arg| {
                    switch (arg) {
                        .artifact => |art| {
                            self.enqueueModule(art.artifact.root_module);
                        },
                        .lazy_path => |dlp| {
                            self.traceLazyPath(dlp.lazy_path, run.step.owner, "run.argv.lazy_path", false, false);
                        },
                        .decorated_directory => |dd| {
                            if (run.step.owner == self.b and
                                dd.lazy_path == .relative and
                                dd.lazy_path.relative.base == .local_cache and
                                dd.lazy_path.relative.sub_path.len == 0)
                            {
                                continue;
                            }
                            self.traceLazyPath(dd.lazy_path, run.step.owner, "run.argv.decorated_directory", false, false);
                        },
                        .file_content => |fc| {
                            self.traceLazyPath(fc.lazy_path, run.step.owner, "run.argv.file_content", false, false);
                        },
                        else => {},
                    }
                }
                // Trace explicit `addFileInput` dependencies (e.g. `scripts/ci/pins.tsv`).
                for (run.file_inputs.items) |fi| {
                    self.traceLazyPath(fi, run.step.owner, "run.file_inputs", false, false);
                }
            },
            .write_file => {
                const wf: *Step.WriteFile = @fieldParentPtr("step", st);
                for (wf.copies.items) |cp| {
                    self.traceLazyPath(cp.src_file, wf.step.owner, "write_file.copy", false, false);
                }
                for (wf.directories.items) |dir| {
                    self.traceLazyPath(dir.src_path, wf.step.owner, "write_file.directory", false, false);
                }
                if (wf.copies.items.len == 0 and wf.directories.items.len == 0) {
                    if (wf.embeds.items.len == 0) {
                        self.failf("INCOMPLETE: WriteFile step '{s}' has no traceable inputs or embeds", .{wf.step.name});
                    } else {
                        const sb = wf.step.owner.graph.wip_configuration.string_bytes.items;
                        for (wf.embeds.items) |emb| {
                            const emb_bytes = sb[emb.contents.index..][0..emb.contents.len];
                            if (std.mem.indexOf(u8, emb_bytes, self.repo_root_real) != null) {
                                self.failf(
                                    "INCOMPLETE: WriteFile step '{s}' embeds a raw repo path string (use LazyPath instead)",
                                    .{wf.step.name},
                                );
                            }
                        }
                    }
                }
            },
            .options => {
                const opt: *Step.Options = @fieldParentPtr("step", st);
                for (opt.files.items) |nf| {
                    self.traceLazyPath(nf.path, opt.step.owner, "options.files", false, false);
                }
                for (opt.directories.items) |nd| {
                    self.traceLazyPath(nd.path, opt.step.owner, "options.directories", false, false);
                }
                for (opt.untracked_paths.items) |np| {
                    self.traceLazyPath(np.path, opt.step.owner, "options.untracked_paths", false, false);
                }
                if (std.mem.indexOf(u8, opt.contents.items, self.repo_root_real) != null) {
                    self.failf(
                        "INCOMPLETE: Options step '{s}' bakes a raw repo path string into generated Zig options",
                        .{opt.step.name},
                    );
                }
            },
            else => {},
        }
        for (st.dependencies.items) |dep| {
            self.enqueueStep(dep);
        }
    }

    fn processModule(self: *QpkPathsCollector, mod: *Module) void {
        if (mod.root_source_file) |rsf| {
            // `scripts/*.zig` root modules are traced file-by-file
            // (recursively following relative `@import("*.zig")` and `@embedFile(...)`) so
            // sibling imports are captured without pulling in all of `scripts/`.
            const is_scripts_root = switch (rsf) {
                .src_path => |sp| std.mem.startsWith(u8, sp.sub_path, "scripts/"),
                else => false,
            };
            self.traceLazyPath(rsf, mod.owner, "module.root_source_file", !is_scripts_root, false);
            if (is_scripts_root) {
                if (self.canonicalizeCachePath(rsf.src_path.owner.root, rsf.src_path.sub_path)) |real_root| {
                    scanZigImportsRecursive(self, real_root);
                }
            }
        }
        for (mod.import_table.values()) |child| {
            self.enqueueModule(child);
        }
        for (mod.link_objects.items) |lo| {
            switch (lo) {
                .c_source_file => |csf| {
                    self.traceLazyPath(csf.file, mod.owner, "module.c_source_file", true, true);
                    self.scanCFlags(csf.flags);
                },
                .c_source_files => |csfs| {
                    for (csfs.files) |rel_f| {
                        const joined = csfs.root.join(self.arena, rel_f) catch @panic("OOM");
                        self.traceLazyPath(joined, mod.owner, "module.c_source_files", true, true);
                    }
                    self.scanCFlags(csfs.flags);
                },
                .other_step => |other| self.enqueueModule(other.root_module),
                .system_lib => {},
                .static_path, .assembly_file, .win32_resource_file => {
                    self.failf("INCOMPLETE: unsupported link_object kind '{s}' on quickmetal graph", .{@tagName(lo)});
                },
            }
        }
        for (mod.include_dirs.items) |inc| {
            switch (inc) {
                .path, .path_system, .path_after, .embed_path => |p| {
                    self.traceLazyPath(p, mod.owner, "module.include_dir", false, false);
                },
                .other_step => |other| self.enqueueModule(other.root_module),
                .config_header_step => |ch| self.enqueueStep(&ch.step),
                else => {},
            }
        }
    }
};

fn isSafeRelSubdir(rel: []const u8) bool {
    if (rel.len == 0 or rel[0] == '/' or rel[0] == '-') return false;
    for (rel) |c| {
        if (c == 0 or c == '\\' or c == ':' or c < 0x20 or c == 0x7f) return false;
    }
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
        const trimmed = std.mem.trimEnd(u8, seg, ". ");
        if (std.ascii.eqlIgnoreCase(trimmed, ".git")) return false;
    }
    return true;
}

fn normalizeJoinedRelPath(arena: std.mem.Allocator, base_dir: []const u8, rel: []const u8) ?[]const u8 {
    if (rel.len == 0 or rel[0] == '/') return null;
    var parts: std.ArrayListUnmanaged([]const u8) = .empty;
    if (base_dir.len > 0) {
        var bit = std.mem.splitScalar(u8, base_dir, '/');
        while (bit.next()) |seg| {
            if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
            parts.append(arena, seg) catch @panic("OOM");
        }
    }
    var rit = std.mem.splitScalar(u8, rel, '/');
    while (rit.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len == 0) return null; // Escapes repo root.
            _ = parts.pop();
        } else {
            parts.append(arena, seg) catch @panic("OOM");
        }
    }
    if (parts.items.len == 0) return null;
    const joined = std.mem.join(arena, "/", parts.items) catch @panic("OOM");
    if (!isSafeRelSubdir(joined)) return null;
    return joined;
}

fn collectZonClosure(
    col: *QpkPathsCollector,
    start_zon_rel: []const u8,
    include_start_dir: bool,
    check_root_paths: bool,
    out_dirs: *std.StringHashMapUnmanaged(void),
) void {
    var active: std.StringHashMapUnmanaged(void) = .empty;
    var visited: std.StringHashMapUnmanaged(void) = .empty;
    if (include_start_dir) {
        if (std.fs.path.dirname(start_zon_rel)) |sd| {
            if (sd.len > 0) {
                out_dirs.put(col.arena, sd, {}) catch @panic("OOM");
            }
        }
    }
    walkZonRecursive(col, start_zon_rel, check_root_paths, &active, &visited, out_dirs);
}

fn walkZonRecursive(
    col: *QpkPathsCollector,
    zon_rel: []const u8,
    check_root_paths: bool,
    active: *std.StringHashMapUnmanaged(void),
    visited: *std.StringHashMapUnmanaged(void),
    out_dirs: *std.StringHashMapUnmanaged(void),
) void {
    if (active.contains(zon_rel)) {
        col.failf("qpk-paths: cycle detected in build.zig.zon dependencies at '{s}'", .{zon_rel});
        return;
    }
    if (visited.contains(zon_rel)) return;

    const real_zon = col.canonicalizeCachePath(col.b.root, zon_rel) orelse {
        col.failf("qpk-paths: cannot resolve '{s}'", .{zon_rel});
        return;
    };
    if (!pathIsInside(real_zon, col.repo_root_real)) {
        col.failf("qpk-paths: '{s}' escapes repo root ('{s}')", .{ zon_rel, real_zon });
        return;
    }

    const bytes = std.Io.Dir.cwd().readFileAlloc(col.io, real_zon, col.arena, .limited(512 * 1024)) catch {
        col.failf("qpk-paths: failed to read '{s}'", .{zon_rel});
        return;
    };
    if (std.mem.indexOfScalar(u8, bytes, 0) != null) {
        col.failf("qpk-paths: NUL byte in '{s}'", .{zon_rel});
        return;
    }
    const bytes_z = col.arena.dupeSentinel(u8, bytes, 0) catch @panic("OOM");
    var ast = std.zig.Ast.parse(col.arena, bytes_z, .{ .mode = .zon }) catch @panic("OOM");
    defer ast.deinit(col.arena);
    var zoir = std.zig.ZonGen.generate(col.arena, ast, .{ .parse_str_lits = true }) catch @panic("OOM");
    defer zoir.deinit(col.arena);
    if (zoir.hasCompileErrors()) {
        col.failf("qpk-paths: ZON parse error in '{s}'", .{zon_rel});
        return;
    }

    active.put(col.arena, zon_rel, {}) catch @panic("OOM");
    defer _ = active.remove(zon_rel);
    visited.put(col.arena, zon_rel, {}) catch @panic("OOM");

    const base_dir = std.fs.path.dirname(zon_rel) orelse "";
    var direct_eager_deps: std.ArrayListUnmanaged([]const u8) = .empty;
    var root_paths_list: std.ArrayListUnmanaged([]const u8) = .empty;

    const root_node = std.zig.Zoir.Node.Index.root.get(&zoir);
    if (root_node != .struct_literal) {
        col.failf("qpk-paths: '{s}' root must be a struct literal", .{zon_rel});
        return;
    }
    const sl = root_node.struct_literal;
    for (sl.names, 0..) |name_nt, idx| {
        const fname = name_nt.get(&zoir);
        const val_node = sl.vals.at(@intCast(idx)).get(&zoir);
        if (check_root_paths and std.mem.eql(u8, fname, "paths")) {
            switch (val_node) {
                .array_literal => |arr| {
                    for (0..arr.len) |pi| {
                        const elem = arr.at(@intCast(pi)).get(&zoir);
                        if (elem == .string_literal) {
                            root_paths_list.append(col.arena, col.arena.dupe(u8, elem.string_literal) catch @panic("OOM")) catch @panic("OOM");
                        }
                    }
                },
                else => {},
            }
        } else if (std.mem.eql(u8, fname, "dependencies")) {
            switch (val_node) {
                .empty_literal => {},
                .struct_literal => |deps_sl| {
                    for (deps_sl.names, 0..) |dep_nt, di| {
                        const dep_name = dep_nt.get(&zoir);
                        const dep_val = deps_sl.vals.at(@intCast(di)).get(&zoir);
                        if (dep_val != .struct_literal) {
                            col.failf("qpk-paths: dependency '{s}' in '{s}' must be a struct literal", .{ dep_name, zon_rel });
                            continue;
                        }
                        var is_lazy = false;
                        var dep_path: ?[]const u8 = null;
                        for (dep_val.struct_literal.names, 0..) |k_nt, ki| {
                            const k = k_nt.get(&zoir);
                            const v = dep_val.struct_literal.vals.at(@intCast(ki)).get(&zoir);
                            if (std.mem.eql(u8, k, "lazy") and v == .true) {
                                is_lazy = true;
                            } else if (std.mem.eql(u8, k, "path") and v == .string_literal) {
                                dep_path = v.string_literal;
                            }
                        }
                        if (is_lazy) continue;
                        const raw_p = dep_path orelse continue; // `.url`-only dep needs no repo files.
                        const norm = normalizeJoinedRelPath(col.arena, base_dir, raw_p) orelse {
                            col.failf("qpk-paths: unsafe or escaping path '{s}' for dep '{s}' in '{s}'", .{ raw_p, dep_name, zon_rel });
                            continue;
                        };
                        const real_dep_dir = col.canonicalizeCachePath(col.b.root, norm) orelse {
                            col.failf("qpk-paths: missing path dependency directory '{s}' (from '{s}')", .{ norm, zon_rel });
                            continue;
                        };
                        if (!pathIsInside(real_dep_dir, col.repo_root_real)) {
                            col.failf("qpk-paths: dependency '{s}' resolves outside repo root ('{s}')", .{ norm, real_dep_dir });
                            continue;
                        }
                        out_dirs.put(col.arena, norm, {}) catch @panic("OOM");
                        direct_eager_deps.append(col.arena, norm) catch @panic("OOM");

                        const child_zon = std.fmt.allocPrint(col.arena, "{s}/build.zig.zon", .{norm}) catch @panic("OOM");
                        if (col.canonicalizeCachePath(col.b.root, child_zon) != null) {
                            walkZonRecursive(col, child_zon, false, active, visited, out_dirs);
                        }
                    }
                },
                else => {
                    col.failf("qpk-paths: .dependencies in '{s}' must be a struct literal", .{zon_rel});
                },
            }
        }
    }

    if (check_root_paths) {
        for (direct_eager_deps.items) |dep_rel| {
            var covered = false;
            for (root_paths_list.items) |rp| {
                const trimmed = std.mem.trimEnd(u8, rp, "/");
                if (pathIsInside(dep_rel, trimmed)) {
                    covered = true;
                    break;
                }
            }
            if (!covered) {
                col.failf("qpk-paths: eager root dep '{s}' is not covered by build.zig.zon .paths", .{dep_rel});
            }
        }
    }
}

fn scanZigImportsRecursive(col: *QpkPathsCollector, real_file: []const u8) void {
    if (!pathIsInside(real_file, col.repo_root_real)) return;
    const gop = col.scanned_zig_files.getOrPut(col.arena, real_file) catch @panic("OOM");
    if (gop.found_existing) return;

    const bytes = std.Io.Dir.cwd().readFileAlloc(col.io, real_file, col.arena, .limited(2 * 1024 * 1024)) catch {
        col.failf("INCOMPLETE: failed to read Zig file '{s}'", .{real_file});
        return;
    };
    const bytes_z = col.arena.dupeSentinel(u8, bytes, 0) catch @panic("OOM");
    var ast = std.zig.Ast.parse(col.arena, bytes_z, .{ .mode = .zig }) catch @panic("OOM");
    defer ast.deinit(col.arena);
    if (ast.errors.len > 0) {
        col.failf("INCOMPLETE: AST parse errors in '{s}'", .{real_file});
        return;
    }
    const base_dir = std.fs.path.dirname(real_file) orelse return;
    const tok_tags = ast.tokens.items(.tag);
    var ti: usize = 0;
    while (ti + 3 < tok_tags.len) : (ti += 1) {
        if (tok_tags[ti] != .builtin) continue;
        const bname = ast.tokenSlice(@intCast(ti));
        const is_import = std.mem.eql(u8, bname, "@import");
        const is_embed = !is_import and std.mem.eql(u8, bname, "@embedFile");
        if (!is_import and !is_embed) continue;
        if (tok_tags[ti + 1] != .l_paren or tok_tags[ti + 2] != .string_literal) continue;
        const lit_slice = ast.tokenSlice(@intCast(ti + 2));
        const parsed = std.zig.string_literal.parseAlloc(col.arena, lit_slice) catch continue;
        if (parsed.len == 0) continue;

        if (is_import) {
            if (!std.mem.endsWith(u8, parsed, ".zig")) continue;
            const joined = std.fs.path.join(col.arena, &.{ base_dir, parsed }) catch @panic("OOM");
            const target_real = col.canonicalizeCwdPath(joined) orelse {
                col.failf("INCOMPLETE: {s}: @import(\"{s}\") cannot be resolved", .{ real_file, parsed });
                continue;
            };
            if (!pathIsInside(target_real, col.repo_root_real)) {
                col.failf("INCOMPLETE: {s}: @import(\"{s}\") escapes repo root", .{ real_file, parsed });
                continue;
            }
            const target_rel = col.repoRelFromReal(target_real) orelse continue;
            const under_scripts = std.mem.startsWith(u8, target_rel, "scripts/");
            col.recordRealPath(target_real, !under_scripts);
            if (under_scripts) {
                scanZigImportsRecursive(col, target_real);
            }
        } else {
            // @embedFile("<path>"): follow relative files inside repo_root (named anonymous
            // imports like `@embedFile("qpk_paths_tsv")` have no path separator or dot).
            const joined = std.fs.path.join(col.arena, &.{ base_dir, parsed }) catch @panic("OOM");
            if (col.canonicalizeCwdPath(joined)) |target_real| {
                if (!pathIsInside(target_real, col.repo_root_real)) {
                    col.failf("INCOMPLETE: {s}: @embedFile(\"{s}\") escapes repo root", .{ real_file, parsed });
                    continue;
                }
                col.recordRealPath(target_real, false);
            } else if (std.mem.indexOfAny(u8, parsed, "/.") != null) {
                col.failf("INCOMPLETE: {s}: @embedFile(\"{s}\") cannot be resolved", .{ real_file, parsed });
            }
        }
    }
}

fn collectBuildZigImports(col: *QpkPathsCollector) void {
    const real_bz = col.canonicalizeCachePath(col.b.root, "build.zig") orelse {
        col.failf("INCOMPLETE: cannot resolve root build.zig", .{});
        return;
    };
    scanZigImportsRecursive(col, real_bz);
}

fn collapseMetalEntry(col: *QpkPathsCollector, rel: []const u8) ?[]const u8 {
    for (FIXED_METAL_ROOT_FILES) |fixed| {
        if (std.mem.eql(u8, rel, fixed)) return fixed;
    }
    if (std.mem.eql(u8, rel, "include") or std.mem.startsWith(u8, rel, "include/")) return "include";
    if (std.mem.startsWith(u8, rel, "packages/backends/")) {
        const rest = rel["packages/backends/".len..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
        if (slash == 0) {
            col.failf("qpk-paths: unexpected bare packages/backends/ path '{s}'", .{rel});
            return null;
        }
        return rel[0 .. "packages/backends/".len + slash];
    }
    if (std.mem.startsWith(u8, rel, "packages/")) {
        const rest = rel["packages/".len..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
        if (slash == 0) {
            col.failf("qpk-paths: unexpected bare packages/ path '{s}'", .{rel});
            return null;
        }
        return rel[0 .. "packages/".len + slash];
    }
    if (std.mem.startsWith(u8, rel, "scripts/") and rel.len > "scripts/".len) {
        return rel;
    }
    col.failf("qpk-paths: traced repo path '{s}' is outside {{include, packages, scripts}}", .{rel});
    return null;
}

fn isStrictlyInsideRel(child: []const u8, parent: []const u8) bool {
    return child.len > parent.len and std.mem.startsWith(u8, child, parent) and child[parent.len] == '/';
}

fn collapseNestedAndSort(arena: std.mem.Allocator, set: *const std.StringHashMapUnmanaged(void)) [][]const u8 {
    const sorted = sortUniqueStrings(arena, set);
    var out: std.ArrayListUnmanaged([]const u8) = .empty;
    for (sorted) |cand| {
        var nested = false;
        for (out.items) |prev| {
            if (isStrictlyInsideRel(cand, prev)) {
                nested = true;
                break;
            }
        }
        if (!nested) out.append(arena, cand) catch @panic("OOM");
    }
    return out.items;
}

const RenderedBackendSection = struct {
    section: []const u8,
    paths: []const []const u8,
};

fn collapsePackageClosureEntry(col: *QpkPathsCollector, rel: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, rel, "LICENSE") or std.mem.eql(u8, rel, "THIRD-PARTY-MLX.txt")) return rel;
    if (std.mem.startsWith(u8, rel, "packages/backends/")) {
        const rest = rel["packages/backends/".len..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
        if (slash == 0) return null;
        return rel[0 .. "packages/backends/".len + slash];
    }
    if (std.mem.startsWith(u8, rel, "packages/")) {
        const rest = rel["packages/".len..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
        if (slash == 0) return null;
        return rel[0 .. "packages/".len + slash];
    }
    if (std.mem.startsWith(u8, rel, "scripts/") and rel.len > "scripts/".len) {
        return rel;
    }
    col.failf("qpk-paths: package closure path '{s}' is outside {{packages, scripts, LICENSE, THIRD-PARTY-MLX.txt}}", .{rel});
    return null;
}

/// A neighbour from which the package uses some modules. The closure takes the files of these modules
/// and `fixed`, not the folder, so that a user does not get sources that nothing builds.
const PartialNeighbour = struct {
    dir: []const u8,
    module_roots: []const []const u8,
    fixed: []const []const u8,
};

const QSRV_QUICKPACK: PartialNeighbour = .{
    .dir = "packages/quickpack",
    .module_roots = &.{ "packages/quickpack/src/lookup.zig", "packages/quickpack/src/program.zig" },
    .fixed = &.{
        "packages/quickpack/build.zig",
        "packages/quickpack/build.zig.zon",
        "packages/quickpack/qpk-paths.tsv",
        "packages/quickpack/quickpack.yaml",
        "packages/quickpack/release-keys.pub",
    },
};

/// Adds `start_rel` and every file that it reaches with `@import("<file>.zig")` or `@embedFile("<path>")`.
fn addModuleFiles(col: *QpkPathsCollector, start_rel: []const u8, set: *std.StringHashMapUnmanaged(void)) void {
    var queue: std.ArrayListUnmanaged([]const u8) = .empty;
    queue.append(col.arena, start_rel) catch @panic("OOM");
    set.put(col.arena, start_rel, {}) catch @panic("OOM");
    var next: usize = 0;
    while (next < queue.items.len) : (next += 1) {
        const rel = queue.items[next];
        const real = col.canonicalizeCachePath(col.b.root, rel) orelse {
            col.failf("qpk-paths: module file '{s}' does not exist", .{rel});
            continue;
        };
        if (!pathIsInside(real, col.repo_root_real)) {
            col.failf("qpk-paths: module file '{s}' escapes repo root", .{rel});
            continue;
        }
        if (!std.mem.endsWith(u8, rel, ".zig")) continue;
        const bytes = std.Io.Dir.cwd().readFileAlloc(col.io, real, col.arena, .limited(2 * 1024 * 1024)) catch {
            col.failf("qpk-paths: failed to read '{s}'", .{rel});
            continue;
        };
        const bytes_z = col.arena.dupeSentinel(u8, bytes, 0) catch @panic("OOM");
        var ast = std.zig.Ast.parse(col.arena, bytes_z, .{ .mode = .zig }) catch @panic("OOM");
        defer ast.deinit(col.arena);
        if (ast.errors.len > 0) {
            col.failf("qpk-paths: AST parse error in '{s}'", .{rel});
            continue;
        }
        const tags = ast.tokens.items(.tag);
        for (tags, 0..) |tag, ti| {
            if (tag != .builtin or ti + 2 >= tags.len) continue;
            if (tags[ti + 1] != .l_paren or tags[ti + 2] != .string_literal) continue;
            const builtin_name = ast.tokenSlice(@intCast(ti));
            const is_import = std.mem.eql(u8, builtin_name, "@import");
            if (!is_import and !std.mem.eql(u8, builtin_name, "@embedFile")) continue;
            const name = std.zig.string_literal.parseAlloc(col.arena, ast.tokenSlice(@intCast(ti + 2))) catch continue;
            // A name without a path is a module that build.zig gives, not a file.
            if (is_import and !std.mem.endsWith(u8, name, ".zig")) continue;
            if (!is_import and std.mem.indexOfAny(u8, name, "/.") == null) continue;
            const target = normalizeJoinedRelPath(col.arena, std.fs.path.dirname(rel) orelse "", name) orelse {
                col.failf("qpk-paths: '{s}' in '{s}' escapes repo root", .{ name, rel });
                continue;
            };
            const gop = set.getOrPut(col.arena, target) catch @panic("OOM");
            if (!gop.found_existing) queue.append(col.arena, target) catch @panic("OOM");
        }
    }
}

/// The path in `packages/quicktok/build.zig` that exists only where `qpk` installed the package, so the repository has no file to list.
fn isInstalledTreePath(path: []const u8) bool {
    return std.mem.eql(u8, path, "../../.quickpack/libs/mlx_serve_text");
}

/// Derives the complete same-commit repository file closure for a standalone package
/// (`packages/<pkg>/build.zig.zon`) by walking its transitive `.zon` path dependencies
/// AND scanning every visited package's `build.zig` AST for `"../..."` relative sibling
/// / repo-root paths (excluding runtime `.quickpack/` adapter staging dirs).
fn collectPackageClosureFiles(
    col: *QpkPathsCollector,
    start_zon_rel: []const u8,
    partial: []const PartialNeighbour,
) [][]const u8 {
    var set: std.StringHashMapUnmanaged(void) = .empty;
    collectZonClosure(col, start_zon_rel, true, false, &set);

    var scanned_builds: std.StringHashMapUnmanaged(void) = .empty;
    var progress = true;
    while (progress) {
        progress = false;
        const snapshot = sortUniqueStrings(col.arena, &set);
        for (snapshot) |dir_rel| {
            if (!std.mem.startsWith(u8, dir_rel, "packages/")) continue;
            if (scanned_builds.contains(dir_rel)) continue;
            scanned_builds.put(col.arena, dir_rel, {}) catch @panic("OOM");

            const bz_rel = std.fmt.allocPrint(col.arena, "{s}/build.zig", .{dir_rel}) catch @panic("OOM");
            const real_bz = col.canonicalizeCachePath(col.b.root, bz_rel) orelse continue;
            if (!pathIsInside(real_bz, col.repo_root_real)) continue;
            const bytes = std.Io.Dir.cwd().readFileAlloc(col.io, real_bz, col.arena, .limited(2 * 1024 * 1024)) catch {
                col.failf("qpk-paths: failed to read '{s}'", .{bz_rel});
                continue;
            };
            const bytes_z = col.arena.dupeSentinel(u8, bytes, 0) catch @panic("OOM");
            var ast = std.zig.Ast.parse(col.arena, bytes_z, .{ .mode = .zig }) catch @panic("OOM");
            defer ast.deinit(col.arena);
            if (ast.errors.len > 0) {
                col.failf("qpk-paths: AST parse error in '{s}'", .{bz_rel});
                continue;
            }
            const tok_tags = ast.tokens.items(.tag);
            for (tok_tags, 0..) |tag, ti| {
                if (tag != .string_literal) continue;
                const lit_slice = ast.tokenSlice(@intCast(ti));
                const parsed = std.zig.string_literal.parseAlloc(col.arena, lit_slice) catch continue;
                if (!std.mem.startsWith(u8, parsed, "../")) continue;
                if (isInstalledTreePath(parsed)) continue;
                const norm = normalizeJoinedRelPath(col.arena, dir_rel, parsed) orelse {
                    col.failf("qpk-paths: relative path '{s}' in '{s}' escapes repo root", .{ parsed, bz_rel });
                    continue;
                };
                if (std.mem.eql(u8, norm, ".quickpack") or std.mem.startsWith(u8, norm, ".quickpack/")) continue;
                const real_target = col.canonicalizeCachePath(col.b.root, norm) orelse {
                    col.failf("qpk-paths: missing relative target '{s}' referenced by '{s}'", .{ norm, bz_rel });
                    continue;
                };
                if (!pathIsInside(real_target, col.repo_root_real)) {
                    col.failf("qpk-paths: target '{s}' in '{s}' escapes repo root", .{ norm, bz_rel });
                    continue;
                }
                const collapsed = collapsePackageClosureEntry(col, norm) orelse continue;
                if (!set.contains(collapsed)) {
                    set.put(col.arena, collapsed, {}) catch @panic("OOM");
                    progress = true;
                    if (std.mem.startsWith(u8, collapsed, "packages/")) {
                        const child_zon = std.fmt.allocPrint(col.arena, "{s}/build.zig.zon", .{collapsed}) catch @panic("OOM");
                        if (col.canonicalizeCachePath(col.b.root, child_zon) != null) {
                            collectZonClosure(col, child_zon, false, false, &set);
                        }
                    }
                }
            }
        }
    }

    for (partial) |neighbour| {
        if (!set.remove(neighbour.dir)) {
            col.failf("qpk-paths: '{s}' does not use '{s}' any more", .{ start_zon_rel, neighbour.dir });
            continue;
        }
        for (neighbour.module_roots) |module_root| addModuleFiles(col, module_root, &set);
        for (neighbour.fixed) |rel| {
            if (col.canonicalizeCachePath(col.b.root, rel) == null) col.failf("qpk-paths: missing file '{s}'", .{rel});
            set.put(col.arena, rel, {}) catch @panic("OOM");
        }
    }

    for ([_][]const u8{ "LICENSE", "THIRD-PARTY-MLX.txt" }) |fixed| {
        if (col.canonicalizeCachePath(col.b.root, fixed) == null) {
            col.failf("qpk-paths: missing fixed root license file '{s}'", .{fixed});
        }
        set.put(col.arena, fixed, {}) catch @panic("OOM");
    }
    return collapseNestedAndSort(col.arena, &set);
}

fn renderQpkPathsTsv(
    arena: std.mem.Allocator,
    backend_sections: []const RenderedBackendSection,
    qpk_packages: []const []const u8,
    qpk_archive: []const []const u8,
    package_sections: []const RenderedBackendSection,
) []const u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    out.appendSlice(arena,
        \\# Generated by: zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast
        \\# Single owner: scripts/build_graph_audit.zig (do not edit by hand).
        \\# Columns: section<TAB>path
        \\
    ) catch @panic("OOM");
    for (backend_sections) |sec| {
        for (sec.paths) |p| {
            out.appendSlice(arena, sec.section) catch @panic("OOM");
            out.append(arena, '\t') catch @panic("OOM");
            out.appendSlice(arena, p) catch @panic("OOM");
            out.append(arena, '\n') catch @panic("OOM");
        }
    }
    for (qpk_packages) |p| {
        out.appendSlice(arena, "qpk_packages\t") catch @panic("OOM");
        out.appendSlice(arena, p) catch @panic("OOM");
        out.append(arena, '\n') catch @panic("OOM");
    }
    for (qpk_archive) |p| {
        out.appendSlice(arena, "qpk_archive\t") catch @panic("OOM");
        out.appendSlice(arena, p) catch @panic("OOM");
        out.append(arena, '\n') catch @panic("OOM");
    }
    for (package_sections) |sec| {
        for (sec.paths) |p| {
            out.appendSlice(arena, sec.section) catch @panic("OOM");
            out.append(arena, '\t') catch @panic("OOM");
            out.appendSlice(arena, p) catch @panic("OOM");
            out.append(arena, '\n') catch @panic("OOM");
        }
    }
    return out.items;
}

fn formatTsvDiff(arena: std.mem.Allocator, output_rel: []const u8, expected: []const u8, actual: []const u8) []const u8 {
    var exp_set: std.StringHashMapUnmanaged(void) = .empty;
    var act_set: std.StringHashMapUnmanaged(void) = .empty;
    var eit = std.mem.splitScalar(u8, expected, '\n');
    while (eit.next()) |line| {
        if (line.len > 0) exp_set.put(arena, line, {}) catch @panic("OOM");
    }
    var ait = std.mem.splitScalar(u8, actual, '\n');
    while (ait.next()) |line| {
        if (line.len > 0) act_set.put(arena, line, {}) catch @panic("OOM");
    }
    var msg: std.ArrayListUnmanaged(u8) = .empty;
    msg.appendSlice(arena, "qpk-paths-check: ") catch @panic("OOM");
    msg.appendSlice(arena, output_rel) catch @panic("OOM");
    msg.appendSlice(arena, " is out of date with the configured build graph.\nRun:\n  ") catch @panic("OOM");
    msg.appendSlice(arena, QPK_PATHS_REGEN_CMD) catch @panic("OOM");
    msg.appendSlice(arena, "\n") catch @panic("OOM");
    for (sortUniqueStrings(arena, &exp_set)) |line| {
        if (!act_set.contains(line)) {
            msg.appendSlice(arena, "  + ") catch @panic("OOM");
            msg.appendSlice(arena, line) catch @panic("OOM");
            msg.append(arena, '\n') catch @panic("OOM");
        }
    }
    for (sortUniqueStrings(arena, &act_set)) |line| {
        if (!exp_set.contains(line)) {
            msg.appendSlice(arena, "  - ") catch @panic("OOM");
            msg.appendSlice(arena, line) catch @panic("OOM");
            msg.append(arena, '\n') catch @panic("OOM");
        }
    }
    return msg.items;
}

fn collectBackendSection(
    b: *std.Build,
    repo_root_real: []const u8,
    spec: QpkBackendSpec,
    root_zon_dirs: *const std.StringHashMapUnmanaged(void),
    errors: *std.ArrayListUnmanaged([]const u8),
) [][]const u8 {
    var col: QpkPathsCollector = .{
        .b = b,
        .arena = b.allocator,
        .io = b.graph.io,
        .repo_root_real = repo_root_real,
    };

    // 1. Seeded build-graph walk from this backend's top-level step (no `b.modules` sweep).
    if (b.top_level_steps.get(spec.step_name)) |tls| {
        col.enqueueStep(&tls.step);
        col.drain();
    } else {
        col.failf("INCOMPLETE: backend top-level step '{s}' not found in build graph", .{spec.step_name});
    }

    // 2. Positive canaries: fail closed as INCOMPLETE if traversal misses a class.
    const shared_canaries = [_][]const u8{
        "packages/quickformats/src/root.zig",
        spec.plugin_src,
        "packages/quicksilver-core/root.zig",
        "packages/quicksilver-core/include/quicksilver_backend.h",
    };
    for (shared_canaries) |canary| {
        if (!col.observed_files.contains(canary)) {
            col.failf(
                "INCOMPLETE: qpk-paths canary '{s}' not observed on '{s}' graph",
                .{ canary, spec.step_name },
            );
        }
    }
    if (spec.is_metal) {
        const metal_canaries = [_][]const u8{
            "packages/quickgroup-catalog/src/qs_aot.zig",
            "scripts/ci/pins.tsv",
            "scripts/ci/fetch-pinned.sh",
            "packages/quicksilver-core/c/qs_metal.m",
        };
        for (metal_canaries) |canary| {
            if (!col.observed_files.contains(canary)) {
                col.failf(
                    "INCOMPLETE: qpk-paths canary '{s}' not observed on '{s}' graph (run with -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast)",
                    .{ canary, spec.step_name },
                );
            }
        }
    }

    // 3. Root build.zig top-level `@import("*.zig")` AST scan.
    collectBuildZigImports(&col);

    // 4. Merge root `build.zig.zon` eager closure.
    {
        var it = root_zon_dirs.keyIterator();
        while (it.next()) |k| {
            col.required_rel_paths.put(b.allocator, k.*, {}) catch @panic("OOM");
        }
    }

    // 5. Collapse traced paths + fixed 3-entry root policy set into `<backend>_files`.
    var set: std.StringHashMapUnmanaged(void) = .empty;
    for (FIXED_METAL_ROOT_FILES) |fixed| {
        if (col.canonicalizeCachePath(b.root, fixed) == null) {
            col.failf("qpk-paths: missing fixed root file '{s}'", .{fixed});
        }
        set.put(b.allocator, fixed, {}) catch @panic("OOM");
    }
    {
        var it = col.required_rel_paths.keyIterator();
        while (it.next()) |k| {
            if (collapseMetalEntry(&col, k.*)) |collapsed| {
                set.put(b.allocator, collapsed, {}) catch @panic("OOM");
            }
        }
    }
    const files = collapseNestedAndSort(b.allocator, &set);

    // Assert every entry exists, passes safe-subdir, excludes `packages/quickpack`, and covers
    // every required source directory (`dirname` of Zig/C sources).
    for (files) |entry| {
        if (!isSafeRelSubdir(entry)) {
            col.failf("qpk-paths: unsafe {s} entry '{s}'", .{ spec.section, entry });
        }
        if (std.mem.eql(u8, entry, "packages/quickpack")) {
            col.failf("qpk-paths: packages/quickpack must not appear in {s}", .{spec.section});
        }
        if (col.canonicalizeCachePath(b.root, entry) == null) {
            col.failf("qpk-paths: {s} entry '{s}' does not exist on disk", .{ spec.section, entry });
        }
    }
    {
        var dit = col.required_rel_dirs.keyIterator();
        while (dit.next()) |dir_ptr| {
            var covered = false;
            for (files) |entry| {
                if (pathIsInside(dir_ptr.*, entry)) {
                    covered = true;
                    break;
                }
            }
            if (!covered) {
                col.failf("qpk-paths: required source directory '{s}' is not covered by {s}", .{ dir_ptr.*, spec.section });
            }
        }
    }
    for (col.errors.items) |err_msg| {
        errors.append(b.allocator, err_msg) catch @panic("OOM");
    }
    return files;
}

/// Registers `qpk-paths-gen` and `qpk-paths-check` on the root build.
///
/// Limitations (documented per #1114 design):
/// - Configure-time filesystem reads that fall back silently when absent (`hasLocalFile`,
///   `addBuiltinRecipesModule`'s `catch continue`, `realPathFileAlloc ... catch ""`) are not
///   edges in the `std.Build` graph and remain checked by the staged `zig build --help` pass.
pub fn addQpkPathsSteps(b: *std.Build, opts: QpkPathsOptions) void {
    const gen_step = b.step(opts.gen_step_name, "Regenerate packages/quickpack/qpk-paths.tsv from the build graph and build.zig.zon closures");
    const check_step = b.step(opts.check_step_name, "Verify packages/quickpack/qpk-paths.tsv matches the configured build graph and build.zig.zon closures");

    const repo_root_real = blk: {
        const joined = b.root.join(b.allocator, "") catch @panic("OOM");
        const rel = if (joined.sub_path.len == 0) "." else joined.sub_path;
        break :blk joined.root_dir.handle.realPathFileAlloc(b.graph.io, rel, b.allocator) catch null;
    };
    if (repo_root_real == null) {
        const fail = b.addFail("INCOMPLETE: qpk-paths cannot resolve core repo root");
        gen_step.dependOn(&fail.step);
        check_step.dependOn(&fail.step);
        return;
    }

    var col: QpkPathsCollector = .{
        .b = b,
        .arena = b.allocator,
        .io = b.graph.io,
        .repo_root_real = repo_root_real.?,
    };

    // Transitive non-lazy `.zon` closure of root `build.zig.zon` (+ root `.paths` check).
    var root_zon_dirs: std.StringHashMapUnmanaged(void) = .empty;
    collectZonClosure(&col, "build.zig.zon", false, true, &root_zon_dirs);

    // Collect one build-graph-derived file list per backend plugin in `opts.backend_specs`.
    var backend_sections: std.ArrayListUnmanaged(RenderedBackendSection) = .empty;
    for (opts.backend_specs) |spec| {
        const paths = collectBackendSection(b, repo_root_real.?, spec, &root_zon_dirs, &col.errors);
        backend_sections.append(b.allocator, .{
            .section = spec.section,
            .paths = paths,
        }) catch @panic("OOM");
    }

    // Transitive non-lazy `.zon` closure of `packages/quickpack/build.zig.zon`.
    var qpk_pkg_set: std.StringHashMapUnmanaged(void) = .empty;
    collectZonClosure(&col, "packages/quickpack/build.zig.zon", true, false, &qpk_pkg_set);
    const qpk_packages = collapseNestedAndSort(b.allocator, &qpk_pkg_set);

    var qpk_arch_set: std.StringHashMapUnmanaged(void) = .empty;
    for ([_][]const u8{ "build.zig", "build.zig.zon", "LICENSE", "THIRD-PARTY-MLX.txt", "scripts/install-qpk.sh", opts.output_rel }) |p| {
        qpk_arch_set.put(b.allocator, p, {}) catch @panic("OOM");
    }
    for (qpk_packages) |p| {
        qpk_arch_set.put(b.allocator, p, {}) catch @panic("OOM");
    }
    const qpk_archive = collapseNestedAndSort(b.allocator, &qpk_arch_set);

    // Files that a source install of a package needs beside its own folder, at one commit (#1784).
    const package_sections = [_]RenderedBackendSection{
        .{ .section = "quickdevice_files", .paths = collectPackageClosureFiles(&col, "packages/quickdevice/build.zig.zon", &.{}) },
        .{ .section = "qsrv_files", .paths = collectPackageClosureFiles(&col, "packages/quickserve/build.zig.zon", &.{QSRV_QUICKPACK}) },
    };

    if (col.errors.items.len > 0) {
        const fail_step = formatErrorsAndFailStep(b, "qpk-paths audit failed:", col.errors.items);
        gen_step.dependOn(fail_step);
        check_step.dependOn(fail_step);
        return;
    }

    const rendered = renderQpkPathsTsv(b.allocator, backend_sections.items, qpk_packages, qpk_archive, &package_sections);

    // Wire `qpk-paths-gen`: writes `packages/quickpack/qpk-paths.tsv` only when explicitly invoked.
    const wf = b.addWriteFiles();
    const gen_lp = wf.add("qpk-paths.tsv", rendered);
    const upd = b.addUpdateSourceFiles();
    upd.addCopyFileToSource(gen_lp, opts.output_rel);
    gen_step.dependOn(&upd.step);

    // Wire `qpk-paths-check`: fails closed on missing file or any byte diff.
    const disk_bytes = b.root.root_dir.handle.readFileAlloc(b.graph.io, opts.output_rel, b.allocator, .limited(256 * 1024)) catch {
        const msg = std.fmt.allocPrint(
            b.allocator,
            "qpk-paths-check: missing {s}. Run:\n  {s}",
            .{ opts.output_rel, QPK_PATHS_REGEN_CMD },
        ) catch @panic("OOM");
        check_step.dependOn(&b.addFail(msg).step);
        return;
    };
    if (!std.mem.eql(u8, disk_bytes, rendered)) {
        const msg = formatTsvDiff(b.allocator, opts.output_rel, rendered, disk_bytes);
        check_step.dependOn(&b.addFail(msg).step);
    }
}

pub const NamedExtraModule = struct {
    name: []const u8,
    mod: *Module,
};

pub const PackageGraphImportsOptions = struct {
    step_name: []const u8 = "package-graph-imports",
    /// Extra modules to walk in addition to `b.top_level_steps` and `b.modules`
    /// (for configure-only coverage of option-gated modules).
    extra_modules: []const *Module = &.{},
    /// Extra named exports `(name -> mod)` to record if not already in `b.modules`.
    extra_named: []const NamedExtraModule = &.{},
    /// Placeholder modules representing external adapters (emitted as `<external>`).
    external_modules: []const *Module = &.{},
};

pub const PackageGraphImportsResult = struct {
    step: *Step,
    imports_tsv: LazyPath,
};

fn toRepoRelOrExternal(repo_root_real: []const u8, abs_path: []const u8) []const u8 {
    if (std.mem.eql(u8, abs_path, repo_root_real)) return ".";
    if (pathIsInside(abs_path, repo_root_real)) {
        const prefix_len = if (repo_root_real.len > 0 and repo_root_real[repo_root_real.len - 1] == '/')
            repo_root_real.len
        else
            repo_root_real.len + 1;
        const rel = abs_path[prefix_len..];
        if (std.mem.startsWith(u8, rel, ".quickpack/") or std.mem.eql(u8, rel, ".quickpack")) {
            return "<external>";
        }
        return rel;
    }
    return "<external>";
}

fn recordImportEdgeRows(
    b: *std.Build,
    col: *Collector,
    repo_root_real: []const u8,
    external_set: *const std.AutoHashMapUnmanaged(*Module, void),
    rows: *std.StringHashMapUnmanaged(void),
    import_name: []const u8,
    target_mod: *Module,
) void {
    const appendRow = struct {
        fn put(a: std.mem.Allocator, r: *std.StringHashMapUnmanaged(void), name: []const u8, target: []const u8, from_gen: bool) void {
            const line = std.fmt.allocPrint(a, "{s}\t{s}\t{d}", .{ name, target, @as(u8, if (from_gen) 1 else 0) }) catch @panic("OOM");
            r.put(a, line, {}) catch @panic("OOM");
        }
    }.put;

    if (external_set.contains(target_mod)) {
        appendRow(b.allocator, rows, import_name, "<external>", true);
        return;
    }

    const rsf = target_mod.root_source_file orelse return;
    if (rsf == .generated) {
        const idx: usize = @backingInt(rsf.generated.index);
        if (idx < b.graph.generated_files.items.len) {
            const producer: *Step = b.graph.generated_files.items[idx];
            if (producer.tag == .options) {
                appendRow(b.allocator, rows, import_name, "<options>", true);
                return;
            }
        }
    }

    var tr: TraceResult = .{};
    var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
    const is_gen_root = (rsf == .generated);
    col.traceLazyPath(rsf, target_mod.owner, .source, import_name, &tr, &sg, is_gen_root);

    if (tr.origins.items.len == 0) {
        if (tr.inline_only) {
            if (col.canonicalizeCachePath(target_mod.owner.root, "")) |owner_real| {
                appendRow(b.allocator, rows, import_name, toRepoRelOrExternal(repo_root_real, owner_real), true);
            }
        }
        return;
    }

    for (tr.origins.items) |o| {
        const rel = toRepoRelOrExternal(repo_root_real, o.path);
        appendRow(b.allocator, rows, import_name, rel, o.from_generated or is_gen_root);
    }
}

/// Walks the configured root `std.Build` graph and emits a sorted, deduplicated
/// `imports.tsv` mapping every Zig `@import` name to its target source path(s)
/// (or `<options>` / `<external>`) and `from_generated` flag (#905 A1).
pub fn addPackageGraphImports(b: *std.Build, opts: PackageGraphImportsOptions) PackageGraphImportsResult {
    var col: Collector = .{
        .b = b,
        .qs_builder = b,
        .arena = b.allocator,
        .io = b.graph.io,
    };
    col.walkAll();
    for (opts.extra_modules) |m| col.walkModule(m);
    for (opts.extra_named) |ne| col.walkModule(ne.mod);

    var external_set: std.AutoHashMapUnmanaged(*Module, void) = .empty;
    for (opts.external_modules) |m| external_set.put(b.allocator, m, {}) catch @panic("OOM");

    const step = b.step(opts.step_name, "Emit configured Zig import-to-target map (imports.tsv) for package-deps-check (#905)");
    const repo_root_real = col.canonicalizeCachePath(b.root, "") orelse {
        const fail = b.addFail("package-graph-imports: cannot resolve repository root");
        step.dependOn(&fail.step);
        const wf = b.addWriteFiles();
        return .{ .step = step, .imports_tsv = wf.add("imports.tsv", "") };
    };

    var rows: std.StringHashMapUnmanaged(void) = .empty;

    for (col.modules.items) |mod| {
        var it = mod.import_table.iterator();
        while (it.next()) |kv| {
            recordImportEdgeRows(b, &col, repo_root_real, &external_set, &rows, kv.key_ptr.*, kv.value_ptr.*);
        }
    }
    {
        var mit = b.modules.iterator();
        while (mit.next()) |kv| {
            recordImportEdgeRows(b, &col, repo_root_real, &external_set, &rows, kv.key_ptr.*, kv.value_ptr.*);
        }
    }
    for (opts.extra_named) |ne| {
        recordImportEdgeRows(b, &col, repo_root_real, &external_set, &rows, ne.name, ne.mod);
    }

    if (col.errors.items.len > 0) {
        const fail = formatErrorsAndFailStep(b, "package-graph-imports failed:", col.errors.items);
        step.dependOn(fail);
        const wf = b.addWriteFiles();
        return .{ .step = step, .imports_tsv = wf.add("imports.tsv", "") };
    }

    const sorted = sortUniqueStrings(b.allocator, &rows);
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    buf.appendSlice(b.allocator, "# import_name\ttarget_path\tfrom_generated\n") catch @panic("OOM");
    for (sorted) |line| {
        buf.appendSlice(b.allocator, line) catch @panic("OOM");
        buf.append(b.allocator, '\n') catch @panic("OOM");
    }

    const wf = b.addWriteFiles();
    const imports_lp = wf.add("imports.tsv", buf.items);
    const install = b.addInstallFile(imports_lp, "share/package-graph/imports.tsv");
    step.dependOn(&install.step);
    return .{
        .step = step,
        .imports_tsv = imports_lp,
    };
}
