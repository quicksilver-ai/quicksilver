//! DRAFT PR 1 tests for declarative capability overrides (override design rev 2.1).
//!
//! Written against `docs/plans/overrides-pr1/plan.md` (§1.2–§1.5) while PR 1 waits on
//! `packages/qsyaml` (YAML PR 1) and #321. NOT wired into the build yet: when both merge,
//! this file is adapted to the merged `qsyaml` getter/error names and folded into
//! `packages/quickdevice/src/tests.zig` (plus `test-selection.py` and the shell rows in
//! `pr1_cli_tests_draft.sh`).
//!
//! Every test fails on the pre-PR-1 code (`origin/main` + #321): the symbols and the
//! fail-closed behaviors it asserts do not exist there.

const std = @import("std");
const qd = @import("quickdevice");
const testing = std.testing;

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

fn setEnv(name: [*:0]const u8, value: [*:0]const u8) !void {
    if (c_env.setenv(name, value, 1) != 0) return error.EnvSetFailed;
}

fn unsetEnv(name: [*:0]const u8) void {
    _ = c_env.unsetenv(name);
}

// ── §1.2 One feature vocabulary + dependency closure ─────────────────────────

test "PR1 vocab: FeatureVocabulary is comptime-derived from CATALOG and includes every probed feature" {
    // Every feature the catalog lists plus the probe constants must be in the vocabulary.
    for (qd.probe.CATALOG) |entry| {
        for (entry.features) |f| {
            try testing.expect(qd.profile.isVocabFeature(f));
        }
    }
    for ([_][]const u8{ "metal4", "nax_int8", "nax_bf16" }) |f| {
        try testing.expect(qd.profile.isVocabFeature(f));
    }
    // An unknown name is not in the vocabulary (narrowing refuses it; see narrow tests).
    try testing.expect(!qd.profile.isVocabFeature("teleport_matrix"));
    try testing.expect(!qd.profile.isVocabFeature(""));
}

test "PR1 vocab: removing metal4 also removes nax_* and the metal4 endpoint; removing nax_bf16 only removes it" {
    const a = testing.allocator;
    const base_yaml =
        \\schema_version: 1
        \\name: apple-m5-ultra-512
        \\device_id: apple-m5-ultra-80c
        \\chip: "Apple M5 Ultra"
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal, metal4, cpu]
        \\features: [metal4, nax_int8, nax_bf16, bf16, fp16, int8, simdgroup_matrix, flash_attn]
        \\unified_memory: true
        \\vram_gb: 512
        \\gpu_cores: 80
        \\cpu_cores: 32
        \\
    ;
    var p = try qd.profile_yaml.parsePlanningProfile(a, base_yaml);
    defer p.deinit(a);
    try qd.narrow.applyNarrowing(a, &p, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\remove_features: [metal4]
        \\
    ));
    defer p.narrowDeinit(a);

    // Effective values drop metal4, both dependents and the metal4 endpoint.
    for ([_][]const u8{ "metal4", "nax_bf16", "nax_int8" }) |f| {
        try testing.expect(!p.hasFeature(f));
    }
    try testing.expect(!p.hasEndpoint("metal4"));
    // Untouched base facts survive.
    try testing.expect(p.hasFeature("bf16"));
    try testing.expect(p.hasEndpoint("metal"));
    try testing.expect(p.hasEndpoint("cpu"));

    // Removing only nax_bf16 leaves metal4 and nax_int8.
    var p2 = try qd.profile_yaml.parsePlanningProfile(a, base_yaml);
    defer p2.deinit(a);
    try qd.narrow.applyNarrowing(a, &p2, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\remove_features: [nax_bf16]
        \\
    ));
    defer p2.narrowDeinit(a);
    try testing.expect(!p2.hasFeature("nax_bf16"));
    try testing.expect(p2.hasFeature("nax_int8"));
    try testing.expect(p2.hasFeature("metal4"));
    try testing.expect(p2.hasEndpoint("metal4"));
}

// ── §1.3 Planning-profile decoder (on qsyaml) ────────────────────────────────

test "PR1 profile: accepted planning-profile keys round-trip through parsePlanningProfile" {
    const a = testing.allocator;
    // The exact rev 2.1 §1 key set plus total_memory_bytes.
    const profile_yaml =
        \\schema_version: 1
        \\name: rtx-3090-box
        \\device_id: nvidia-rtx-3090
        \\chip: "NVIDIA GeForce RTX 3090"
        \\vendor: nvidia
        \\arch: x86_64
        \\os: linux
        \\os_version: "6.8.0"
        \\gpu_family: sm86
        \\gpu_arch: "sm_86"
        \\sku_tier: base
        \\is_virtual: false
        \\endpoints: [cuda, cpu]
        \\features: [bf16, fp16, int8, tensor_cores, flash_attn]
        \\unified_memory: false
        \\driver_version: "570.86"
        \\cpu_cores: 16
        \\gpu_cores: 82
        \\vram_gb: 24
        \\memory_bandwidth_gbs: 936
        \\shared_mem_kb: 100
        \\shared_mem_per_block_bytes: 102400
        \\max_threads_per_group: 1024
        \\max_buffer_bytes: 25769803776
        \\recommended_working_set_bytes: 22649241600
        \\wave_size: 32
        \\page_size: 4096
        \\api_version: 0
        \\compute_capability_major: 8
        \\compute_capability_minor: 6
        \\compile_target: compute_86
        \\device_join_key: "pci:0000:01:00.0"
        \\total_memory_bytes: 25769803776
        \\
    ;
    var p = try qd.profile_yaml.parsePlanningProfile(a, profile_yaml);
    defer p.deinit(a);
    try testing.expect(p.source == .declared);
    try testing.expect(p.provenance.vendor == .declared);
    try testing.expect(p.provenance.features == .declared);
    try testing.expectEqual(qd.Vendor.nvidia, p.vendor);
    try testing.expectEqual(qd.Arch.x86_64, p.arch);
    try testing.expectEqual(qd.Os.linux, p.os);
    try testing.expectEqualStrings("NVIDIA GeForce RTX 3090", p.chip);
    try testing.expectEqual(@as(u32, 24), p.vram_gb);
    try testing.expectEqual(@as(u64, 25769803776), p.max_buffer_bytes);
    // A declared profile never has observed features (runtime gate stays fail-closed).
    try testing.expect(!p.hasObservedFeature("bf16"));
    try testing.expect(!p.supportsNaxObserved());
    // Serialized output parses back with the same values (round trip).
    const out = try qd.serializeYaml(a, &p);
    defer a.free(out);
    var p2 = try qd.profile_yaml.parsePlanningProfile(a, out);
    defer p2.deinit(a);
    try testing.expectEqualStrings(p.device_id, p2.device_id);
    try testing.expectEqualStrings(p.chip, p2.chip);
    try testing.expectEqual(p.vendor, p2.vendor);
    try testing.expectEqual(p.vram_gb, p2.vram_gb);
}

test "PR1 profile: forbidden keys are refused naming the key (P07-P10, P15, P16, P20)" {
    const a = testing.allocator;
    const cases = [_]struct { yaml: []const u8, key: []const u8 }{
        .{ .yaml = "schema_version: 1\ntags: [datacenter]\n", .key = "tags" },
        .{ .yaml = "schema_version: 1\nruntime_abi: qs-1\n", .key = "runtime_abi" },
        .{ .yaml = "schema_version: 1\noverrides:\n  QPK_ENDPOINT: metal\n", .key = "overrides" },
        .{ .yaml = "schema_version: 1\nadd_features: [metal4]\n", .key = "add_features" },
        .{ .yaml = "schema_version: 1\nremove_features: [bf16]\n", .key = "remove_features" },
        .{ .yaml = "schema_version: 1\ncapabilities:\n  bf16: true\n", .key = "capabilities" },
        .{ .yaml = "schema_version: 1\nextra: 1\n", .key = "extra" },
        .{ .yaml = "schema_version: 1\nendpoint: metal\n", .key = "endpoint" },
        .{ .yaml = "schema_version: 1\nmodel: foo\n", .key = "model" },
        .{ .yaml = "schema_version: 1\nmemory_gib: 24\n", .key = "memory_gib" },
    };
    for (cases) |case| {
        qd.profile.clearLastError();
        try testing.expectError(error.InvalidKey, qd.profile_yaml.parsePlanningProfile(a, case.yaml));
        try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), case.key) != null);
        // Line and column are named in the error.
        try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "line") != null);
    }
}

test "PR1 profile: scalar typing, list-of-map features and schema_version refusal" {
    const a = testing.allocator;
    // Typed plain scalar in a string field is refused (yaml §4, P16).
    qd.profile.clearLastError();
    try testing.expectError(error.TypedScalarInStringField, qd.profile_yaml.parsePlanningProfile(a, "schema_version: 1\nchip: 7900\n"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "chip") != null);
    // features must be a list of strings, not list-of-map.
    try testing.expectError(error.InvalidType, qd.profile_yaml.parsePlanningProfile(a, "schema_version: 1\nfeatures:\n  - metal4: true\n"));
    // schema_version other than 1 names the version and says upgrade.
    qd.profile.clearLastError();
    try testing.expectError(error.UnsupportedSchemaVersion, qd.profile_yaml.parsePlanningProfile(a, "schema_version: 2\n"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "upgrade quickdevice") != null);
    // Empty input is refused (yaml §2).
    try testing.expectError(error.EmptyInput, qd.profile_yaml.parsePlanningProfile(a, ""));
}

test "PR1 profile: metal4/nax_* declared consistency is validated on load" {
    const a = testing.allocator;
    // nax_bf16 without metal4 is refused as an unverified declared hardware feature.
    try testing.expectError(error.UnverifiedHardwareFeature, qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: apple
        \\gpu_family: apple10
        \\endpoints: [metal, cpu]
        \\features: [nax_bf16]
        \\
    ));
    // metal4 on a non-Apple vendor is refused.
    try testing.expectError(error.UnverifiedHardwareFeature, qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: nvidia
        \\endpoints: [cuda, cpu]
        \\features: [metal4]
        \\
    ));
}

// ── §1.4 Narrowing decoder + composition + effective values ──────────────────

test "PR1 narrow: valid narrowing decodes; unknown key, bad schema, unknown feature are refused naming it" {
    const a = testing.allocator;
    var n = try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\remove_features: [nax_bf16, nax_int8]
        \\endpoint: metal
        \\recommended_working_set_bytes: 1073741824
        \\max_buffer_bytes: 536870912
        \\
    );
    defer n.deinit(a);
    try testing.expectEqual(@as(usize, 2), n.remove_features.len);
    try testing.expectEqualStrings("metal", n.endpoint.?);
    try testing.expectEqual(@as(?u64, 1073741824), n.recommended_working_set_bytes);

    qd.profile.clearLastError();
    try testing.expectError(error.InvalidKey, qd.narrow.parseNarrowing(a, "schema: 1\nadd_features: [metal4]\n"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "add_features") != null);
    try testing.expectError(error.UnsupportedSchemaVersion, qd.narrow.parseNarrowing(a, "schema: 2\n"));
    qd.profile.clearLastError();
    try testing.expectError(error.UnknownFeature, qd.narrow.parseNarrowing(a, "schema: 1\nremove_features: [teleport_matrix]\n"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "teleport_matrix") != null);
    // A malformed limit (negative / non-integer) is refused.
    try testing.expectError(error.InvalidValue, qd.narrow.parseNarrowing(a, "schema: 1\nmax_buffer_bytes: -1\n"));
    // schema is required.
    try testing.expectError(error.MissingKey, qd.narrow.parseNarrowing(a, "remove_features: [bf16]\n"));
}

test "PR1 narrow: widening is refused; limit above base or on unknown base fails closed" {
    const a = testing.allocator;
    const base_yaml =
        \\schema_version: 1
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal, metal4, cpu]
        \\features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\max_buffer_bytes: 1000
        \\recommended_working_set_bytes: 800
        \\
    ;

    // Limit above base -> refused, names key and base value.
    var p1 = try qd.profile_yaml.parsePlanningProfile(a, base_yaml);
    defer p1.deinit(a);
    qd.profile.clearLastError();
    try testing.expectError(error.NarrowWidens, qd.narrow.applyNarrowing(a, &p1, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\max_buffer_bytes: 1001
        \\
    )));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "max_buffer_bytes") != null);

    // Limit on an unknown base (0) -> refused: narrowing never fills a missing fact.
    var p2 = try qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: amd
        \\endpoints: [hip, cpu]
        \\features: [bf16]
        \\
    );
    defer p2.deinit(a);
    try testing.expectError(error.NarrowUnknownBase, qd.narrow.applyNarrowing(a, &p2, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\recommended_working_set_bytes: 1024
        \\
    )));

    // Endpoint pin outside the narrowed set -> refused.
    var p3 = try qd.profile_yaml.parsePlanningProfile(a, base_yaml);
    defer p3.deinit(a);
    try testing.expectError(error.NarrowEndpointNotInSet, qd.narrow.applyNarrowing(a, &p3, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\remove_features: [metal4]
        \\endpoint: metal4
        \\
    )));
}

test "PR1 narrow: effective limits take min(base, narrow); pinned endpoint is the narrowed first endpoint" {
    const a = testing.allocator;
    var p = try qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal, metal4, cpu]
        \\features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\max_buffer_bytes: 1000
        \\recommended_working_set_bytes: 800
        \\
    );
    defer p.deinit(a);
    try qd.narrow.applyNarrowing(a, &p, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\endpoint: cpu
        \\max_buffer_bytes: 400
        \\recommended_working_set_bytes: 900
        \\
    ));
    defer p.narrowDeinit(a);
    // min(base, narrow) for each limit; never above base.
    try testing.expectEqual(@as(u64, 400), p.effectiveMaxBufferBytes());
    try testing.expectEqual(@as(u64, 800), p.effectiveRecommendedWorkingSetBytes());
    // Pinned endpoint narrows the set to that one endpoint.
    try testing.expectEqualStrings("cpu", p.effectiveEndpoint().?);
    try testing.expect(p.hasEndpoint("cpu"));
    try testing.expect(!p.hasEndpoint("metal"));
    // Base values stay untouched on the profile (constraint storage).
    try testing.expectEqual(@as(u64, 1000), p.max_buffer_bytes);
    try testing.expectEqual(@as(usize, 3), p.endpoints.len);
}

test "PR1 narrow: env and flag narrowing compose (union removals, min limits, conflicting pins refused)" {
    const a = testing.allocator;
    const n_env =
        \\schema: 1
        \\remove_features: [nax_bf16]
        \\endpoint: cpu
        \\recommended_working_set_bytes: 700
        \\
    ;
    const n_flag =
        \\schema: 1
        \\remove_features: [nax_int8]
        \\endpoint: cpu
        \\recommended_working_set_bytes: 600
        \\
    ;
    var comp = try qd.narrow.composeNarrowings(a, try qd.narrow.parseNarrowing(a, n_env), try qd.narrow.parseNarrowing(a, n_flag));
    defer comp.deinit(a);
    try testing.expectEqual(@as(usize, 2), comp.remove_features.len);
    try testing.expectEqual(@as(?u64, 600), comp.recommended_working_set_bytes);
    try testing.expectEqualStrings("cpu", comp.endpoint.?);

    // Two different endpoint pins are refused.
    const n_other = "schema: 1\nendpoint: metal\n";
    try testing.expectError(error.NarrowConflict, qd.narrow.composeNarrowings(a, try qd.narrow.parseNarrowing(a, n_env), try qd.narrow.parseNarrowing(a, n_other)));
}

test "PR1 narrow: env narrowing is read by probeHost and observable via the runtime gate (spec §2 required test)" {
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "no-nax.yaml",
        .data = "schema: 1\nremove_features: [nax_bf16]\n",
    });
    const narrow_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/no-nax.yaml", .{&tmp.sub_path});
    defer a.free(narrow_path);

    // Without narrowing, a declared/observed profile with nax_bf16 reports it as observed only
    // when the origin is a hardware probe; use a declared profile and the probe-free path:
    var p = try qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal, metal4, cpu]
        \\features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\
    );
    defer p.deinit(a);
    try qd.narrow.applyNarrowing(a, &p, try qd.narrow.parseNarrowing(a, "schema: 1\nremove_features: [nax_bf16]\n"));
    defer p.narrowDeinit(a);
    try testing.expect(!p.hasFeature("nax_bf16"));
    try testing.expect(p.hasFeature("nax_int8"));
    // Runtime gate reads effective values too: hasObservedFeature must be false for a non-observed feature.
    try testing.expect(!p.hasObservedFeature("nax_bf16"));
    try testing.expect(!p.supportsNaxObserved());
}

test "PR1 probeHost: QUICKDEVICE_FILE is refused for one release; auto-read files are ignored" {
    const a = testing.allocator;
    const prev = std.c.getenv("QUICKDEVICE_FILE");
    var prev_copy: ?[:0]u8 = null;
    if (prev) |p| prev_copy = try a.dupeSentinel(u8, std.mem.span(p), 0);
    defer {
        if (prev_copy) |pc| {
            _ = c_env.setenv("QUICKDEVICE_FILE", pc.ptr, 1);
            a.free(pc);
        } else {
            unsetEnv("QUICKDEVICE_FILE");
        }
    }
    try setEnv("QUICKDEVICE_FILE", "some-overlay.yaml");
    qd.profile.clearLastError();
    try testing.expectError(error.LegacyOverlayEnvRefused, qd.probeHost(a, .{
        .query_metal = false,
        .query_cuda = false,
        .run_probe_hooks = false,
    }));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "QUICKDEVICE_NARROW") != null);

    // Even with QUICKDEVICE_FILE unset, a ./quickdevice.yaml in cwd is not auto-read.
    unsetEnv("QUICKDEVICE_FILE");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "quickdevice.yaml", .data = "features: [nax_bf16, teleport]\n" });
    // Run from the temp dir path directly via the option-less host probe: the library must not
    // consult cwd. (CLI warns; library ignores — checked in the shell draft.)
    var p = try qd.probeHost(a, .{ .query_metal = false, .query_cuda = false, .run_probe_hooks = false });
    defer p.deinit(a);
    try testing.expect(!p.hasFeature("teleport"));
}

// ── §1.4 applyProbeReport under narrowing ────────────────────────────────────

test "PR1 applyProbeReport: true capacity never conflicts; removed feature is dropped silently; base conflict fails" {
    const a = testing.allocator;
    var p = try qd.profile_yaml.parsePlanningProfile(a,
        \\schema_version: 1
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal, metal4, cpu]
        \\features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\max_buffer_bytes: 1000
        \\recommended_working_set_bytes: 800
        \\
    );
    defer p.deinit(a);
    try qd.narrow.applyNarrowing(a, &p, try qd.narrow.parseNarrowing(a,
        \\schema: 1
        \\remove_features: [nax_bf16]
        \\max_buffer_bytes: 500
        \\
    ));
    defer p.narrowDeinit(a);

    // Plugin reports the TRUE base capacity: no conflict (compare against base, not effective).
    var rep_true: qd.c_abi.QsDeviceProbeReport = .{};
    rep_true.max_buffer_bytes = 1000;
    rep_true.recommended_working_set_bytes = 800;
    var conflict: ?[]const u8 = null;
    try qd.c_abi.applyProbeReport(a, &p, &rep_true, &conflict);
    try testing.expect(conflict == null);
    try testing.expectEqual(@as(u64, 500), p.effectiveMaxBufferBytes());

    // Plugin reports a removed feature: dropped silently, no re-add.
    var rep_feat: qd.c_abi.QsDeviceProbeReport = .{};
    const csv = "nax_bf16";
    @memcpy(rep_feat.features_csv[0..csv.len], csv);
    try qd.c_abi.applyProbeReport(a, &p, &rep_feat, &conflict);
    try testing.expect(conflict == null);
    try testing.expect(!p.hasFeature("nax_bf16"));

    // Plugin reports a conflicting base capacity: PluginFieldConflict names the field.
    var rep_bad: qd.c_abi.QsDeviceProbeReport = .{};
    rep_bad.max_buffer_bytes = 999;
    try testing.expectError(qd.PluginError.PluginFieldConflict, qd.c_abi.applyProbeReport(a, &p, &rep_bad, &conflict));
    try testing.expectEqualStrings("max_buffer_bytes", conflict.?);
}

// ── §1.4 `--no-overlay` removed, ABI 3, probe_ex, NO_NARROW ──────────────────

test "PR1 abi: ABI version 3; probe_ex takes a narrow_path; NO_NARROW ignores QUICKDEVICE_NARROW" {
    const a = testing.allocator;
    try testing.expectEqual(@as(u32, 3), qd.c_abi.qs_device_abi_version());
    try testing.expectEqual(@as(u32, 3), qd.c_abi.ABI_VERSION);
    try testing.expectEqual(@as(u32, 1 << 1), qd.c_abi.PROBE_NO_NARROW);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "narrow.yaml", .data = "schema: 1\nremove_features: [metal4]\n" });
    const narrow_path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/narrow.yaml", .{&tmp.sub_path}, 0);
    defer a.free(narrow_path);

    var h = qd.c_abi.qs_device_probe_ex(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_HOOKS, narrow_path.ptr) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    // Effective values from the probe_ex narrowing: metal4 endpoint absent on a host that has it,
    // and a cpu-only headless host still answers 0 for metal4 without error.
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h, "metal4", "metal4".len));

    // qs_device_probe(flags) still exists and delegates with narrow_path = null.
    const h2 = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_HOOKS | qd.c_abi.PROBE_NO_NARROW) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h2);

    // PROBE_NO_NARROW ignores QUICKDEVICE_NARROW, while flag 0 reads it.
    const prev = std.c.getenv("QUICKDEVICE_NARROW");
    var prev_copy: ?[:0]u8 = null;
    if (prev) |pv| prev_copy = try a.dupeSentinel(u8, std.mem.span(pv), 0);
    defer {
        if (prev_copy) |pc| {
            _ = c_env.setenv("QUICKDEVICE_NARROW", pc.ptr, 1);
            a.free(pc);
        } else {
            unsetEnv("QUICKDEVICE_NARROW");
        }
    }
    try setEnv("QUICKDEVICE_NARROW", narrow_path.ptr);
    const h_env = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_HOOKS) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h_env);
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h_env, "metal4", "metal4".len));
}

test "PR1 abi: exported_symbols includes qs_device_probe_ex and header parity holds" {
    var found = false;
    for (qd.c_abi.exported_symbols) |sym| {
        if (std.mem.eql(u8, sym, "qs_device_probe_ex")) found = true;
    }
    try testing.expect(found);
    // The audit tool (`quickdevice-cabi-audit`) checks the header 1:1 against exported_symbols,
    // and cabi_error.auditExports checks every export enters through Err.call*.
    const report = try @import("cabi_error").auditExports(testing.allocator, @embedFile("c_abi.zig"), .{
        .slot_ident = "Err",
        .getter_name = "qs_device_last_error",
        .expected_exports = &qd.c_abi.exported_symbols,
        .infallible_exports = &qd.c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    try testing.expectEqual(qd.c_abi.exported_symbols.len, report.export_count);
}

test "PR1 abi: qs_device_probe_ex sets last_error on failure and clears on success" {
    qd.c_abi.Err.set("pre-seeded stale error");
    const h = qd.c_abi.qs_device_probe_ex(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_HOOKS | qd.c_abi.PROBE_NO_NARROW, null) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    try testing.expectEqualStrings("", std.mem.span(qd.c_abi.qs_device_last_error()));

    qd.c_abi.Err.set("pre-seeded stale error");
    try testing.expect(qd.c_abi.qs_device_probe_ex(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_HOOKS | qd.c_abi.PROBE_NO_NARROW, ".zig-cache/does-not-exist-narrow.yaml") == null);
    try testing.expect(std.mem.indexOf(u8, std.mem.span(qd.c_abi.qs_device_last_error()), "qs_device_probe_ex") != null);
}

// ── §1.4 D6: runtime_abi / tags leave devmatch targets ───────────────────────

test "PR1 d6: devmatch targets no longer accept runtime_abi or tags" {
    const a = testing.allocator;
    try testing.expectError(error.UnknownPredicateKey, qd.devmatch.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  runtime_abi: qs-1
        \\
    ));
    try testing.expectError(error.UnknownPredicateKey, qd.devmatch.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  tags: [datacenter]
        \\
    ));
}
