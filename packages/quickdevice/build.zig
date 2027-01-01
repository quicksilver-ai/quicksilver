//! Standalone Zig 0.17.1 build for `quickdevice`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickdevice.{dylib,so}`, `libquickdevice.a`, `bin/quickdevice`, and `include/quickdevice.h`
//! - `zig build shared` -> installs `libquickdevice.{dylib,so}` + C header
//! - `zig build static` -> installs `libquickdevice.a` + C header
//! - `zig build cli`    -> installs `bin/quickdevice` CLI
//! - `zig build test`   -> runs full headless CPU unit tests (0 Metal device calls)

const std = @import("std");

/// Build-script-time access to the single-owner backend extension catalog (#787).
pub const backend_catalog = @import("src/backend_catalog.zig");

/// Single-owner POSIX shell script for repo-root-verified git HEAD resolution
/// (shared by `packages/quickpack/build.zig`, `packages/quickserve/build.zig`, and root `build.zig`).
pub const RESOLVE_GIT_REV_SH = @embedFile("src/resolve-git-rev.sh");

pub const CollectTrackedDirFilesOptions = struct {
    /// Descend recursively into subdirectories and register `b.dependOnDirectoryContents`
    /// on the root directory and every visited subdirectory (Zig's
    /// `dependOnDirectoryContents` is non-recursive).
    recursive: bool = false,
    /// When true, treat `error.FileNotFound` on `sub_path` as an empty listing and
    /// poison the configure cache so creating `sub_path` later re-runs configure.
    allow_missing: bool = false,
};

/// List regular files under `sub_path` (relative to `b.root`) while registering
/// `b.dependOnDirectoryContents` on every directory read so adding, deleting, or
/// renaming files or subdirectories invalidates Zig's cached configure graph (#1591).
///
/// Returned paths are slash-normalized relative to `sub_path` and sorted lexicographically.
pub fn collectTrackedDirFiles(
    b: *std.Build,
    sub_path: []const u8,
    opts: CollectTrackedDirFilesOptions,
) []const []const u8 {
    const clean_sub = std.mem.trimEnd(u8, sub_path, "/");
    const open_sub = if (clean_sub.len == 0) "." else clean_sub;
    const opened = b.root.join(b.allocator, open_sub) catch @panic("OOM");
    var dir = opened.root_dir.handle.openDir(b.graph.io, opened.subPathOrDot(), .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => if (opts.allow_missing) {
            b.graph.poisonCache();
            return &.{};
        } else std.debug.panic("failed to open {s}: {s}", .{ open_sub, @errorName(err) }),
        else => std.debug.panic("failed to open {s}: {s}", .{ open_sub, @errorName(err) }),
    };
    defer dir.close(b.graph.io);

    const has_prefix = clean_sub.len > 0 and !std.mem.eql(u8, clean_sub, ".");
    b.dependOnDirectoryContents(b.path(open_sub));

    var files: std.ArrayList([]const u8) = .empty;
    if (opts.recursive) {
        var walker = dir.walk(b.allocator) catch @panic("OOM");
        defer walker.deinit();
        while (walker.next(b.graph.io) catch |err| std.debug.panic("walk {s} failed: {s}", .{ open_sub, @errorName(err) })) |ent| {
            if (ent.kind != .file and ent.kind != .directory) continue;
            const normalized = b.allocator.dupe(u8, ent.path) catch @panic("OOM");
            for (normalized) |*c| {
                if (c.* == '\\') c.* = '/';
            }
            if (ent.kind == .directory) {
                const dep_path = if (has_prefix) b.fmt("{s}/{s}", .{ clean_sub, normalized }) else normalized;
                b.dependOnDirectoryContents(b.path(dep_path));
            } else {
                files.append(b.allocator, normalized) catch @panic("OOM");
            }
        }
    } else {
        var it = dir.iterate();
        while (it.next(b.graph.io) catch |err| std.debug.panic("iterate {s} failed: {s}", .{ open_sub, @errorName(err) })) |ent| {
            if (ent.kind != .file) continue;
            files.append(b.allocator, b.allocator.dupe(u8, ent.name) catch @panic("OOM")) catch @panic("OOM");
        }
    }

    std.mem.sort([]const u8, files.items, {}, struct {
        fn less(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.less);
    return files.items;
}

fn isKnownBackendShorthand(be: []const u8) bool {
    for (backend_catalog.ALL_BACKEND_SHORTHANDS) |known| {
        if (std.mem.eql(u8, be, known)) return true;
    }
    return false;
}

/// Embeds schema-2 serving recipes under `<recipes_sub_path>/<backend>/*.{yaml,yml}`
/// into a generated Zig module so `qsrv` with `--engine builtin` finds package recipes
/// outside a source checkout while tracking directory listings for configure caching (#824, #1591).
pub fn addBuiltinRecipesModule(
    b: *std.Build,
    recipes_sub_path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const clean_root = std.mem.trimEnd(u8, recipes_sub_path, "/");
    const wf = b.addWriteFiles();
    var paths: std.ArrayList([]const u8) = .empty;

    for (collectTrackedDirFiles(b, clean_root, .{ .recursive = true, .allow_missing = true })) |rel_in_recipes| {
        const slash = std.mem.indexOfScalar(u8, rel_in_recipes, '/') orelse continue;
        const be = rel_in_recipes[0..slash];
        const fname = rel_in_recipes[slash + 1 ..];
        if (std.mem.indexOfScalar(u8, fname, '/') != null) continue;
        if (!isKnownBackendShorthand(be)) continue;
        if (!std.mem.endsWith(u8, fname, ".yaml") and !std.mem.endsWith(u8, fname, ".yml")) continue;

        const src_rel = b.fmt("{s}/{s}", .{ clean_root, rel_in_recipes });
        const embed_rel = b.fmt("recipes/{s}", .{rel_in_recipes});
        _ = wf.addCopyFile(b.path(src_rel), embed_rel);
        paths.append(b.allocator, embed_rel) catch @panic("OOM");
    }

    var src: std.ArrayList(u8) = .empty;
    src.appendSlice(b.allocator,
        \\// Auto-generated by build.zig: embedded schema-2 recipes for `qsrv --engine builtin`.
        \\pub const Entry = struct {
        \\    path: []const u8,
        \\    bytes: []const u8,
        \\};
        \\pub const entries: []const Entry = &.{
        \\
    ) catch @panic("OOM");
    for (paths.items) |rel| {
        const line = b.fmt("    .{{ .path = \"{s}\", .bytes = @embedFile(\"{s}\") }},\n", .{ rel, rel });
        src.appendSlice(b.allocator, line) catch @panic("OOM");
    }
    src.appendSlice(b.allocator, "};\n") catch @panic("OOM");

    const gen_file = wf.add("builtin_recipes.zig", src.items);
    return b.createModule(.{
        .root_source_file = gen_file,
        .target = target,
        .optimize = optimize,
    });
}

/// Single authoritative Objective-C compile flags shared across `.m` translation units
/// outside `qd_observe.m` (notably root `packages/quicksilver-core/c/qs_metal.m`). Forces inclusion of
/// `qs_no_env.h` (no direct env reads) and `qs_no_observe.h` (no direct capability observation).
pub const OBJC_BASE_FLAGS = [_][]const u8{
    "-O2",
    "-fobjc-arc",
    "-Wall",
    "-Wextra",
};

/// Build Objective-C compile flags for the single hardware observer (`qd_observe.m`):
/// forces `-include <qs_no_env.h>` only (without `qs_no_observe.h`).
pub fn objcObserverFlags(
    b: *std.Build,
    header_root: std.Build.Cache.Path,
) []const []const u8 {
    const env_hdr = header_root.joinString(b.allocator, "src/c/qs_no_env.h") catch @panic("OOM");
    return std.mem.concat(b.allocator, []const u8, &.{
        &OBJC_BASE_FLAGS,
        &.{ "-include", env_hdr },
    }) catch @panic("OOM");
}

/// Build the shared Objective-C compile flags with `-include <qs_no_env.h>` and
/// `-include <qs_no_observe.h>` resolved against `header_root` so Zig's C cache scanner
/// and clang find the exact headers in root, standalone package, and external consumer builds.
pub fn objcFlags(
    b: *std.Build,
    header_root: std.Build.Cache.Path,
    header_rel_path: []const u8,
    enable_test_probes: bool,
) []const []const u8 {
    const env_hdr = header_root.joinString(b.allocator, header_rel_path) catch @panic("OOM");
    const obs_hdr = header_root.joinString(b.allocator, "src/c/qs_no_observe.h") catch @panic("OOM");
    const extra: []const []const u8 = if (enable_test_probes)
        &.{ "-include", env_hdr, "-include", obs_hdr, "-DQS_ENABLE_TEST_PROBES=1" }
    else
        &.{ "-include", env_hdr, "-include", obs_hdr };
    return std.mem.concat(b.allocator, []const u8, &.{ &OBJC_BASE_FLAGS, extra }) catch @panic("OOM");
}

/// Build the shared Objective-C compile flags from a `quickdevice` dependency, keeping the
/// `src/c/qs_no_env.h` and `src/c/qs_no_observe.h` paths owned exclusively inside
/// `packages/quickdevice/build.zig`.
pub fn objcFlagsForDep(
    b: *std.Build,
    qdev_dep: *std.Build.Dependency,
    enable_test_probes: bool,
) []const []const u8 {
    return objcFlags(b, qdev_dep.builder.root, "src/c/qs_no_env.h", enable_test_probes);
}

/// Attach the host macOS SDK framework/include/lib paths when targeting a non-native macOS
/// deployment target (e.g. `-Dtarget=aarch64-macos.15.0` for release packaging).
pub fn attachMacosSdkPaths(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos and !target.query.isNative()) {
        const sdk = std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result) orelse
            std.debug.panic(
                "quickdevice: macOS SDK lookup (xcrun --show-sdk-path) failed while configuring non-native macOS target {s}",
                .{target.query.zigTriple(b.allocator) catch "macos"},
            );
        mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "System", "Library", "Frameworks" }) });
        mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr", "include" }) });
        mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr", "lib" }) });
    }
}

/// Single owner for export-controlled shared library linking (#863, Part of #562).
///
/// - Native macOS: compiles a private static archive with `bundle_compiler_rt = false` (so
///   Apple `libSystem` supplies all math / compiler-rt builtins without Zig's private
///   `compiler_rt` shadowing `libm` or `__mulsc3`), plus `ubsan_rt` and the two non-math
///   `__extend*tf2` helpers in `.debug`/`.safe`, and links `lib<name>.dylib` via
///   `/usr/bin/clang -dynamiclib` with `-target <arch>-apple-macos<min>` from
///   `target.result.os.version_range.semver.min` and `-Wl,-exported_symbols_list`, so Zig's
///   Mach-O linker never exports `___dso_handle` or `__mh_dylib_header` and
///   `-Dtarget=aarch64-macos.15.0` preserves `minos 15.0`.
///   All `-framework`/`-weak_framework`/`-Wl,-needed_framework,...`, `-L<lib_path>`,
///   `-l<syslib>`/`-Wl,-weak-l...`/`-Wl,-needed-l...`, `-lobjc`, and `-lc++` linker flags
///   are derived directly from `mod` and its transitive module graph (single owner; zero
///   hand-maintained framework lists). Framework search paths (`-F`) and rpaths (`-rpath`)
///   are not forwarded (SDK frameworks resolve via `-target`).
/// - Linux (ELF): links with `--version-script` exposing only the declared symbol prefixes.
/// - Cross-compiling a macOS target from a non-macOS host falls back to the plain Zig dynamic
///   link (not used in macOS CI or release builds).
pub fn buildExportControlledSharedLib(
    b: *std.Build,
    name: []const u8,
    archive_name: []const u8,
    mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    export_prefixes: []const []const u8,
) std.Build.LazyPath {
    if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos) {
        const archive = b.addLibrary(.{
            .name = archive_name,
            .linkage = .static,
            .root_module = mod,
        });
        archive.bundle_compiler_rt = false;
        if (optimize == .debug or optimize == .safe) archive.bundle_ubsan_rt = true;

        var exp_buf: std.ArrayList(u8) = .empty;
        for (export_prefixes) |pfx| {
            exp_buf.appendSlice(b.allocator, "_") catch @panic("OOM");
            exp_buf.appendSlice(b.allocator, pfx) catch @panic("OOM");
            exp_buf.appendSlice(b.allocator, "*\n") catch @panic("OOM");
        }
        const exp_wf = b.addWriteFiles();
        const exp_file = exp_wf.add(b.fmt("{s}.exports", .{archive_name}), exp_buf.items);

        const arch_arg: []const u8 = switch (target.result.cpu.arch) {
            .aarch64 => "arm64",
            .x86_64 => "x86_64",
            else => @tagName(target.result.cpu.arch),
        };
        const min_os = target.result.os.version_range.semver.min;
        const clang_target = if (min_os.patch != 0)
            b.fmt("{s}-apple-macos{d}.{d}.{d}", .{ arch_arg, min_os.major, min_os.minor, min_os.patch })
        else
            b.fmt("{s}-apple-macos{d}.{d}", .{ arch_arg, min_os.major, min_os.minor });

        const dylib_version = "1.0.0";
        const link_cmd = b.addSystemCommand(&.{
            "/usr/bin/clang",
            "-dynamiclib",
            "-target",
            clang_target,
            "-current_version",
            dylib_version,
            "-compatibility_version",
            dylib_version,
        });
        link_cmd.addPrefixedArtifactArg("-Wl,-force_load,", archive);
        if (optimize == .debug or optimize == .safe) {
            const ubsan_wf = b.addWriteFiles();
            const ubsan_src = ubsan_wf.add("ubsan_float_ext.zig", @embedFile("link/ubsan_float_ext.zig"));
            const ubsan_obj = b.addObject(.{
                .name = "qs_ubsan_float_ext",
                .root_module = b.createModule(.{
                    .root_source_file = ubsan_src,
                    .target = target,
                    .optimize = .fast,
                }),
            });
            ubsan_obj.bundle_compiler_rt = false;
            link_cmd.addArtifactArg(ubsan_obj);
        }
        link_cmd.addPrefixedFileArg("-Wl,-exported_symbols_list,", exp_file);
        link_cmd.addArgs(&.{ "-install_name", b.fmt("@rpath/lib{s}.dylib", .{name}) });

        // Derive macOS frameworks, library search paths (`-L`), system libraries, `-lobjc`, and
        // `-lc++` directly from `mod` and every transitively imported module so linker flags can
        // never drift from `linkFramework` / `addLibraryPath` / `linkSystemLibrary` /
        // `addCSourceFile` declarations.
        const LazyPathT = std.meta.Elem(@TypeOf(mod.lib_paths.items));
        const Collector = struct {
            const FwFlags = struct { needed: bool = false, weak: bool = false };
            const LibFlags = struct { needed: bool = false, weak: bool = false };

            visited: std.AutoHashMapUnmanaged(*const anyopaque, void) = .empty,
            frameworks: std.StringHashMapUnmanaged(FwFlags) = .empty,
            sys_libs: std.StringHashMapUnmanaged(LibFlags) = .empty,
            lib_paths: std.ArrayList(LazyPathT) = .empty,
            seen_cwd_lib_paths: std.StringHashMapUnmanaged(void) = .empty,
            needs_objc: bool = false,
            needs_libcpp: bool = false,

            fn isObjcPath(sub_path: []const u8) bool {
                return std.mem.endsWith(u8, sub_path, ".m") or std.mem.endsWith(u8, sub_path, ".mm");
            }

            fn hasObjcFlags(flags: []const []const u8) bool {
                for (flags) |fl| {
                    if (std.mem.eql(u8, fl, "-fobjc-arc") or std.mem.eql(u8, fl, "-ObjC")) return true;
                }
                return false;
            }

            fn visit(self: *@This(), alloc: std.mem.Allocator, m: anytype) void {
                const key: *const anyopaque = @ptrCast(m);
                const gop = self.visited.getOrPut(alloc, key) catch @panic("OOM");
                if (gop.found_existing) return;

                if (m.link_libcpp == true) self.needs_libcpp = true;

                for (m.lib_paths.items) |lp| {
                    if (lp == .cwd_relative) {
                        const lg = self.seen_cwd_lib_paths.getOrPut(alloc, lp.cwd_relative) catch @panic("OOM");
                        if (lg.found_existing) continue;
                    }
                    self.lib_paths.append(alloc, lp) catch @panic("OOM");
                }

                const fw_keys = m.frameworks.keys();
                const fw_vals = m.frameworks.values();
                for (fw_keys, fw_vals) |fw_name, fw_opts| {
                    const fg = self.frameworks.getOrPut(alloc, fw_name) catch @panic("OOM");
                    if (fg.found_existing) {
                        fg.value_ptr.needed = fg.value_ptr.needed or fw_opts.needed;
                        fg.value_ptr.weak = fg.value_ptr.weak and fw_opts.weak;
                    } else {
                        fg.value_ptr.* = .{ .needed = fw_opts.needed, .weak = fw_opts.weak };
                    }
                }

                for (m.link_objects.items) |lo| {
                    switch (lo) {
                        .system_lib => |sl| {
                            const sg = self.sys_libs.getOrPut(alloc, sl.name) catch @panic("OOM");
                            if (sg.found_existing) {
                                sg.value_ptr.needed = sg.value_ptr.needed or sl.needed;
                                sg.value_ptr.weak = sg.value_ptr.weak and sl.weak;
                            } else {
                                sg.value_ptr.* = .{ .needed = sl.needed, .weak = sl.weak };
                            }
                        },
                        .c_source_file => |csf| {
                            if (csf.language == .objective_c or csf.language == .objective_cpp or hasObjcFlags(csf.flags)) {
                                self.needs_objc = true;
                            } else switch (csf.file) {
                                .src_path => |sp| if (isObjcPath(sp.sub_path)) {
                                    self.needs_objc = true;
                                },
                                .cwd_relative => |p| if (isObjcPath(p)) {
                                    self.needs_objc = true;
                                },
                                else => {},
                            }
                        },
                        .c_source_files => |csfs| {
                            if (csfs.language == .objective_c or csfs.language == .objective_cpp or hasObjcFlags(csfs.flags)) {
                                self.needs_objc = true;
                            } else {
                                for (csfs.files) |rel| {
                                    if (isObjcPath(rel)) {
                                        self.needs_objc = true;
                                        break;
                                    }
                                }
                            }
                        },
                        .other_step => |step| self.visit(alloc, step.root_module),
                        else => {},
                    }
                }

                for (m.import_table.values()) |child| {
                    self.visit(alloc, child);
                }
            }
        };

        var col: Collector = .{};
        col.visit(b.allocator, mod);

        var fw_names: std.ArrayList([]const u8) = .empty;
        var fw_it = col.frameworks.keyIterator();
        while (fw_it.next()) |k| fw_names.append(b.allocator, k.*) catch @panic("OOM");
        const strLess = struct {
            fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.lt;
        std.mem.sort([]const u8, fw_names.items, {}, strLess);
        for (fw_names.items) |fw_name| {
            const flags = col.frameworks.get(fw_name).?;
            if (flags.weak) {
                link_cmd.addArgs(&.{ "-weak_framework", fw_name });
            } else if (flags.needed) {
                link_cmd.addArg(b.fmt("-Wl,-needed_framework,{s}", .{fw_name}));
            } else {
                link_cmd.addArgs(&.{ "-framework", fw_name });
            }
        }

        for (col.lib_paths.items) |lp| {
            link_cmd.addDirectoryArg2(lp, .{ .prefix = "-L" });
        }

        var lib_names: std.ArrayList([]const u8) = .empty;
        var lib_it = col.sys_libs.keyIterator();
        while (lib_it.next()) |k| lib_names.append(b.allocator, k.*) catch @panic("OOM");
        std.mem.sort([]const u8, lib_names.items, {}, strLess);
        for (lib_names.items) |lib_name| {
            const flags = col.sys_libs.get(lib_name).?;
            if (flags.weak) {
                link_cmd.addArg(b.fmt("-Wl,-weak-l{s}", .{lib_name}));
            } else if (flags.needed) {
                link_cmd.addArg(b.fmt("-Wl,-needed-l{s}", .{lib_name}));
            } else {
                link_cmd.addArg(b.fmt("-l{s}", .{lib_name}));
            }
        }
        if (col.needs_objc and !col.sys_libs.contains("objc")) {
            link_cmd.addArg("-lobjc");
        }
        if (col.needs_libcpp and !col.sys_libs.contains("c++")) {
            link_cmd.addArg("-lc++");
        }

        link_cmd.addArg("-o");
        return link_cmd.addOutputFileArg(b.fmt("lib{s}.dylib", .{name}));
    }

    const dyn = b.addLibrary(.{
        .name = name,
        .linkage = .dynamic,
        .root_module = mod,
    });
    if (target.result.os.tag == .linux) {
        var vs_buf: std.ArrayList(u8) = .empty;
        vs_buf.appendSlice(b.allocator, "{\n  global:\n") catch @panic("OOM");
        for (export_prefixes) |pfx| {
            vs_buf.appendSlice(b.allocator, "    ") catch @panic("OOM");
            vs_buf.appendSlice(b.allocator, pfx) catch @panic("OOM");
            vs_buf.appendSlice(b.allocator, "*;\n") catch @panic("OOM");
        }
        vs_buf.appendSlice(b.allocator, "  local:\n    *;\n};\n") catch @panic("OOM");
        const vs_wf = b.addWriteFiles();
        const vs_file = vs_wf.add(b.fmt("{s}.map", .{archive_name}), vs_buf.items);
        dyn.setVersionScript(vs_file);
    }
    return dyn.getEmittedBin();
}

fn attachObserverMetal(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    mod.addIncludePath(b.path("src/c"));
    if (target.result.os.tag == .macos) {
        attachMacosSdkPaths(b, mod, target);
        mod.addCSourceFile(.{
            .file = b.path("src/c/qd_observe.m"),
            .flags = objcObserverFlags(b, b.root),
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
        mod.linkFramework("IOKit", .{});
        mod.linkFramework("CoreFoundation", .{});
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Error-path test gate (`qsgate`: std-only).
    const qsgate_dep = b.dependency("qsgate", .{
        .target = target,
        .optimize = optimize,
    });
    const qsgate_mod = qsgate_dep.module("qsgate");

    // Pure-Zig (std-only, zero libc/Metal) shared C-ABI last-error module (quickdevice + ext).
    const cabi_error_mod = b.addModule("cabi_error", .{
        .root_source_file = b.path("src/cabi_error.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });

    // Zero-import single-owner backend extension catalog module (#787).
    const backend_catalog_mod = b.addModule("backend_catalog", .{
        .root_source_file = b.path("src/backend_catalog.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });

    // Single strict-subset YAML owner (`qsyaml`: std-only).
    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");

    // Leaf environment owner (`qsenv`: std + libc only).
    const qsenv_dep = b.dependency("qsenv", .{
        .target = target,
        .optimize = optimize,
    });
    const qsenv_mod = qsenv_dep.module("qsenv");

    // Pure-Zig (std-only, zero libc/Metal) unified device matcher module.
    const devmatch_mod = b.addModule("devmatch", .{
        .root_source_file = b.path("src/devmatch.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });

    // Leaf filesystem owner (`fsopen`: std + libc only).
    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");

    // Single-owner Objective-C autorelease-pool call boundary (`objc_pool`, #906).
    const objc_pool_mod = b.addModule("objc_pool", .{
        .root_source_file = b.path("src/objc_pool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (target.result.os.tag == .macos) {
        attachMacosSdkPaths(b, objc_pool_mod, target);
        objc_pool_mod.linkFramework("Foundation", .{});
    }

    // Single-owner hardware observer module (`qd_observe`: layout-pinned against qd_observe.h).
    const qd_observe_tc = b.addTranslateC(.{
        .root_source_file = b.path("src/c/qd_observe.h"),
        .target = target,
        .optimize = optimize,
    });
    const qd_observe_c_mod = qd_observe_tc.createModule();
    const qd_observe_mod = b.addModule("qd_observe", .{
        .root_source_file = b.path("src/observe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qd_observe_c", .module = qd_observe_c_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "objc_pool", .module = objc_pool_mod },
        },
    });
    attachObserverMetal(b, qd_observe_mod, target);

    // Pure-Zig (zero I/O, zero ObjC) single-owner hardware capability rule module.
    const capability_mod = b.addModule("capability", .{
        .root_source_file = b.path("src/capability.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qd_observe", .module = qd_observe_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });

    const qd_mod = b.addModule("quickdevice", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qd_observe", .module = qd_observe_mod },
            .{ .name = "capability", .module = capability_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });

    const qd_cabi_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi_lib.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
        },
    });

    const static_lib = b.addLibrary(.{
        .name = "quickdevice",
        .linkage = .static,
        .root_module = qd_cabi_mod,
    });

    const shared_lib_path = buildExportControlledSharedLib(
        b,
        "quickdevice",
        "quickdevice_shared_obj",
        qd_cabi_mod,
        target,
        optimize,
        &.{"qs_device_"},
    );

    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const cli_exe = b.addExecutable(.{
        .name = "quickdevice",
        .root_module = cli_mod,
    });

    // Export the CLI executable and shared library as named lazy paths so dependents
    // (such as `packages/quickpack` and the repo root) do not collide across the three
    // artifacts that share the name `quickdevice`.
    b.addNamedLazyPath("quickdevice-cli", cli_exe.getEmittedBin());
    b.addNamedLazyPath("quickdevice-shared", shared_lib_path);
    b.addNamedLazyPath("quickdevice-header", b.path("include/quickdevice.h"));

    const shared_filename = b.fmt("libquickdevice{s}", .{target.result.dynamicLibSuffix()});
    const install_shared = b.addInstallFileWithDir(shared_lib_path, .lib, shared_filename);
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_cli = b.addInstallArtifact(cli_exe, .{});
    const install_header = b.addInstallFile(b.path("include/quickdevice.h"), "include/quickdevice.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_cli.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickdevice shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickdevice static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const cli_step = b.step("cli", "Build and install the quickdevice CLI binary");
    cli_step.dependOn(&install_cli.step);

    const unit_tests = b.addTest(.{
        .name = "quickdevice-unit-test",
        .root_module = qd_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const c_quickdevice_h = b.addTranslateC(.{
        .root_source_file = b.path("include/quickdevice.h"),
        .target = target,
        .optimize = optimize,
    });
    const suite_mod = b.addModule("quickdevice_tests", .{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "c_quickdevice_h", .module = c_quickdevice_h.createModule() },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickdevice-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const cabi_error_tests = b.addTest(.{
        .name = "cabi-error-unit-test",
        .root_module = cabi_error_mod,
    });
    const run_cabi_error_tests = b.addRunArtifact(cabi_error_tests);

    const devmatch_tests = b.addTest(.{
        .name = "devmatch-unit-test",
        .root_module = devmatch_mod,
    });
    const run_devmatch_tests = b.addRunArtifact(devmatch_tests);

    const objc_pool_tests = b.addTest(.{
        .name = "objc-pool-unit-test",
        .root_module = objc_pool_mod,
    });
    const run_objc_pool_tests = b.addRunArtifact(objc_pool_tests);

    const qd_observe_tests = b.addTest(.{
        .name = "qd-observe-unit-test",
        .root_module = qd_observe_mod,
    });
    const run_qd_observe_tests = b.addRunArtifact(qd_observe_tests);

    const capability_tests = b.addTest(.{
        .name = "capability-unit-test",
        .root_module = capability_mod,
    });
    const run_capability_tests = b.addRunArtifact(capability_tests);

    const cabi_audit_mod = b.addModule("quickdevice_cabi_audit", .{
        .root_source_file = b.path("src/cabi_audit_tool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const cabi_audit_exe = b.addExecutable(.{
        .name = "quickdevice-cabi-audit",
        .root_module = cabi_audit_mod,
    });
    b.addNamedLazyPath("quickdevice-cabi-audit", cabi_audit_exe.getEmittedBin());
    const run_cabi_audit = b.addRunArtifact(cabi_audit_exe);
    run_cabi_audit.addFileArg(shared_lib_path);
    run_cabi_audit.addFileArg(b.path("src/c_abi.zig"));
    run_cabi_audit.addFileArg(b.path("include/quickdevice.h"));
    run_cabi_audit.addDirectoryArg(b.path("src"));

    const test_step = b.step("test", "Run headless CPU unit tests for quickdevice");
    test_step.dependOn(&run_cabi_error_tests.step);
    test_step.dependOn(&run_devmatch_tests.step);
    test_step.dependOn(&run_objc_pool_tests.step);
    test_step.dependOn(&run_qd_observe_tests.step);
    test_step.dependOn(&run_capability_tests.step);
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
    test_step.dependOn(&run_cabi_audit.step);
}
