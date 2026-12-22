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
/// is caught just like `deps/quicksilver/src/root.zig`, while an in-tree consumer whose own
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

fn writeManifestAndRunZigcheck(
    b: *std.Build,
    zigcheck_exe: *Step.Compile,
    core_roots: *const std.StringHashMapUnmanaged(void),
    non_core_roots: *const std.StringHashMapUnmanaged(void),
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
    const wf = b.addWriteFiles();
    const manifest_lp = wf.add(manifest_name, buf.items);
    const run = b.addRunArtifact(zigcheck_exe);
    run.addArg("--resolved-graph");
    run.addFileArg(manifest_lp);
    return &run.step;
}

/// Audits the core Quicksilver build graph:
/// - Every canonical core root (`src/root.zig`, `src/op_contract/root.zig`, `quickformats`,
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

    // Positive canary: verify traversal found canonical `src/root.zig` (and `src/c/qs_metal.m` on macOS).
    const expected_root_zig = col.canonicalizeCachePath(auth.core_builder.root, "src/root.zig");
    if (col.modules.items.len == 0 or expected_root_zig == null or !all_core_zig_roots.contains(expected_root_zig.?)) {
        col.failf("INCOMPLETE: MG-1 canary failed — canonical src/root.zig not observed in core build graph", .{});
    }
    if (b.graph.host.result.os.tag == .macos) {
        const expected_metal_m = col.canonicalizeCachePath(auth.core_builder.root, "src/c/qs_metal.m");
        if (expected_metal_m == null or !root_owned_c.contains(expected_metal_m.?)) {
            col.failf("INCOMPLETE: MG-1 canary failed — canonical src/c/qs_metal.m not observed on macOS", .{});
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

    for (col.modules.items) |mod| {
        const is_auth_mod = auth_mod_set.contains(mod);
        const mod_owner_real = col.canonicalizeCachePath(mod.owner.root, "") orelse {
            col.failf("INCOMPLETE: cannot resolve owner root for visited module", .{});
            continue;
        };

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
                        if (auth_root_set.contains(mod) and root_owned_c.contains(o.path)) {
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
        var tr: TraceResult = .{};
        var sg: std.AutoHashMapUnmanaged(usize, void) = .empty;
        col.traceLazyPath(tc.source, tc.step.owner, .source, "translate_c.source", &tr, &sg, false);
        for (tr.origins.items) |o| {
            if (root_owned_h.contains(o.path)) {
                col.failf("MG-1: duplicate TranslateC for core header '{s}' outside quicksilverModules", .{o.path});
            }
        }
    }

    const step = b.step(auth.step_name, "Verify resolved core module graph ownership and multi-seed alias closure");
    _ = core_root_real;
    if (col.errors.items.len > 0) {
        step.dependOn(formatErrorsAndFailStep(b, "MG-1 core resolved-graph audit failed:", col.errors.items));
        return step;
    }

    const run_zc = writeManifestAndRunZigcheck(b, zigcheck_exe, &all_core_zig_roots, &non_core_zig_roots, "core_resolved_graph.tsv");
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
/// - `include_dirs` follow the same containment rule, except `<qs_root>/include` (public C `.h`
///   headers only).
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
    var qs_include_real: ?[]const u8 = null;
    var auth_qs_builders: std.AutoHashMapUnmanaged(*std.Build, void) = .empty;
    var all_core_zig_roots: std.StringHashMapUnmanaged(void) = .empty;

    if (qs_dep) |qd| {
        qs_root_real = col.canonicalizeCachePath(qd.builder.root, "") orelse blk: {
            col.failf("INCOMPLETE: cannot resolve quicksilver dependency root", .{});
            break :blk null;
        };
        if (qs_root_real != null) {
            qs_include_real = col.canonicalizeCachePath(qd.builder.root, "include");
        }
        auth_qs_builders.put(b.allocator, qd.builder, {}) catch @panic("OOM");
        // Collect every builder owned by quicksilver and its transitive leaf packages from `qd.module("quicksilver")`.
        const qs_root_mod = qd.module("quicksilver");
        var qmods: std.ArrayListUnmanaged(*Module) = .empty;
        var qseen: std.AutoHashMapUnmanaged(*Module, void) = .empty;
        qseen.put(b.allocator, qs_root_mod, {}) catch @panic("OOM");
        qmods.append(b.allocator, qs_root_mod) catch @panic("OOM");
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

    // Positive canary: verify non-empty module traversal and (when `qs_dep != null`) canonical `src/root.zig`.
    if (col.modules.items.len == 0) {
        col.failf("INCOMPLETE: MG-1 consumer canary failed — zero modules observed in build graph", .{});
    }
    if (qs_dep) |qd| {
        const expected_qs_root_zig = col.canonicalizeCachePath(qd.builder.root, "src/root.zig");
        if (expected_qs_root_zig == null or !all_core_zig_roots.contains(expected_qs_root_zig.?)) {
            col.failf("INCOMPLETE: MG-1 consumer canary failed — canonical quicksilver src/root.zig not observed", .{});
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
                    null,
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
                            null,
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
                                null,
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
                        qs_include_real,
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
                    qs_include_real,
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
                        qs_include_real,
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
        const run_zc = writeManifestAndRunZigcheck(b, zc_exe, &all_core_zig_roots, &non_core_zig_roots, "consumer_resolved_graph.tsv");
        step.dependOn(run_zc);
    }
    return step;
}

fn checkConsumerOrigin(
    col: *Collector,
    origin: TracedOrigin,
    owner_root_real: []const u8,
    qs_root_real: ?[]const u8,
    qs_include_real: ?[]const u8,
    auth_qs_builders: *const std.AutoHashMapUnmanaged(*std.Build, void),
    allowed_override_roots: []const []const u8,
    what: []const u8,
) void {
    // 1. Explicit non-Quicksilver zon dependency (`turbonax.path(...)`, `mlx_serve_kit.path(...)`).
    if (origin.via_dep_builder) |dep_b| {
        if (auth_qs_builders.contains(dep_b)) {
            if (qs_include_real) |qi| {
                if (pathIsInside(origin.path, qi)) return;
            }
            col.failf("MG-1: consumer {s} '{s}' reaches directly into Quicksilver dependency (use dep.module(\"quicksilver\") instead)", .{ what, origin.path });
            return;
        }
        // Check dep_b isn't itself a Quicksilver checkout.
        if (qs_root_real) |qr| {
            if (pathIsInside(origin.path, qr)) {
                if (qs_include_real) |qi| {
                    if (pathIsInside(origin.path, qi)) return;
                }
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
    //    (a) `qs_include_real` is non-null (include_dir / TranslateC calls only) and `origin.path`
    //        is under Quicksilver's public `include/`, OR
    //    (b) `owner_root_real` is strictly inside `qs_root_real` (an in-tree consumer such as
    //        `tests/consumer/`) AND `origin.path` stays inside `owner_root_real` (still checked
    //        below for nested Quicksilver packages and by `zigcheck --resolved-graph` for alias roots).
    //    This refuses a vendored/submodule Quicksilver copy inside `owner_root_real` (e.g.
    //    `deps/quicksilver/src/root.zig`) even when `origin.path` is inside both roots.
    const owner_strictly_inside_qs = if (qs_root_real) |qr|
        (!std.mem.eql(u8, owner_root_real, qr) and pathIsInside(owner_root_real, qr))
    else
        false;
    if (qs_root_real) |qr| {
        if (pathIsInside(origin.path, qr)) {
            if (qs_include_real) |qi| {
                if (pathIsInside(origin.path, qi)) return;
            }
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
