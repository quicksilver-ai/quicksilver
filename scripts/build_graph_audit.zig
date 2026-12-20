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
                const idx: usize = @intFromEnum(g.index);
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
/// - Every canonical package-owned leaf (`fsopen`, `qsenv`, `qsyaml`, `cabi_error`, `devmatch`,
///   `quickdevice`, `quickgroup_common_header`, `qd_metal.m`) is compiled exclusively by its
///   owning package `build.zig` (at most once per `*std.Build` instance).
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
                .other_step, .system_lib => {},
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
                .other_step, .system_lib => {},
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
