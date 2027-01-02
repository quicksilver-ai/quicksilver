//! Comprehensive headless CPU unit test suite for `quickdevice`.
//!
//! Runs 100% on CPU (0 Metal device calls — safe on headless CI):
//! - YAML parsing (comments, block/flow lists, nested `overrides`, `device:` wrapper, errors)
//! - Deterministic YAML round-trip & RFC 8259 JSON emission
//! - Declared-over-probed overlay merging (`ProfileOverlay` + `mergeDeclared`)
//! - Hardware fixtures (Apple M5 Ultra 512 GB, AMD RX 9070 XT `gfx1201`, NVIDIA B200 `sm_100`)
//! - Linux `/proc/cpuinfo`, `/proc/meminfo`, and AMD KFD topology parsers
//! - Deterministic `TargetSpec` matching, glob/feature/tag/VRAM/core predicates, and specificity ranking
//! - Pinned C11 ABI struct layout guards and full FFI lifecycle

const std = @import("std");
const qd = @import("quickdevice");
const cabi_error = @import("cabi_error");

test {
    _ = @import("device_file_tests.zig");
}

const M5_ULTRA_YAML =
    \\# Host hardware profile for qualification-host-1
    \\schema_version: 1
    \\name: qualification-host-1
    \\device_id: apple-m5-ultra-80c
    \\chip: "Apple M5 Ultra"
    \\vendor: apple
    \\arch: arm64
    \\os: macos
    \\gpu_family: apple10
    \\endpoints: [metal, metal4, cpu]
    \\gpu_cores: 80
    \\cpu_cores: 32
    \\vram_gb: 512
    \\unified_memory: true
    \\memory_bandwidth_gbs: 1228
    \\shared_mem_kb: 32
    \\max_threads_per_group: 1024
    \\driver_version: "Metal 4.0"
    \\os_version: "26.0"
    \\features:
    \\  - metal4
    \\  - nax_int8
    \\  - nax_bf16
    \\  - simdgroup_matrix
    \\  - bf16
    \\  - int8
    \\  - flash_attn
    \\tags:
    \\  - qualification-host
    \\  - studio
    \\  - headless
    \\  - quant-hint8
    \\overrides:
    \\  QWEN4_TILE_M: "64"
    \\  QUICKSILVER_ENDPOINT: metal
    \\
;

const RDNA4_YAML =
    \\schema_version: 1
    \\name: amd-rx-9070-xt-rdna4
    \\device_id: amd-rx-9070-xt-rdna4
    \\chip: "AMD Radeon RX 9070 XT"
    \\vendor: amd
    \\arch: x86_64
    \\os: linux
    \\gpu_family: gfx1201
    \\endpoints:
    \\  - rdna4
    \\  - hip
    \\  - cpu
    \\gpu_cores: 64
    \\cpu_cores: 16
    \\vram_gb: 16
    \\unified_memory: false
    \\memory_bandwidth_gbs: 640
    \\shared_mem_kb: 64
    \\max_threads_per_group: 1024
    \\driver_version: "ROCm 6.4"
    \\os_version: "6.14.0"
    \\features: [rdna4, wmma_bf16, wmma_fp8, fp8, bf16, int8, wave32, flash_attn]
    \\tags: [workstation, rdna4-dev]
    \\overrides: {}
    \\
;

const CUDA_SM100_YAML =
    \\device:
    \\  schema_version: 1
    \\  name: nvidia-b200
    \\  device_id: nvidia-b200
    \\  chip: "NVIDIA B200"
    \\  vendor: nvidia
    \\  arch: x86_64
    \\  os: linux
    \\  gpu_family: sm_100
    \\  endpoints: [cuda, cpu]
    \\  gpu_cores: 148
    \\  cpu_cores: 64
    \\  vram_gb: 192
    \\  unified_memory: false
    \\  memory_bandwidth_gbs: 8000
    \\  shared_mem_kb: 228
    \\  max_threads_per_group: 1024
    \\  driver_version: "570.86"
    \\  os_version: "6.8.0"
    \\  features: [fp4, fp8, bf16, int8, tma, tensor_cores, flash_attn]
    \\  tags: [datacenter, blackwell]
    \\  overrides:
    \\    CUDA_LAUNCH_BLOCKING: "0"
    \\
;

test "quickdevice.yaml: parse, clone, predicates, JSON, and byte-identical YAML round-trip" {
    const alloc = std.testing.allocator;

    var p = try qd.parseCompleteProfile(alloc, M5_ULTRA_YAML, null);
    defer p.deinit(alloc);

    try std.testing.expectEqual(@as(u32, 1), p.schema_version);
    try std.testing.expectEqualStrings("qualification-host-1", p.name);
    try std.testing.expectEqualStrings("apple-m5-ultra-80c", p.device_id);
    try std.testing.expectEqualStrings("Apple M5 Ultra", p.chip);
    try std.testing.expectEqual(qd.Vendor.apple, p.vendor);
    try std.testing.expectEqual(qd.Arch.arm64, p.arch);
    try std.testing.expectEqual(qd.Os.macos, p.os);
    try std.testing.expectEqualStrings("apple10", p.gpu_family);
    try std.testing.expectEqual(@as(u32, 80), p.gpu_cores);
    try std.testing.expectEqual(@as(u32, 32), p.cpu_cores);
    try std.testing.expectEqual(@as(u32, 512), p.vram_gb);
    try std.testing.expect(p.unified_memory);
    try std.testing.expectEqual(@as(u32, 1228), p.memory_bandwidth_gbs);
    try std.testing.expectEqual(@as(u32, 32), p.shared_mem_kb);
    try std.testing.expectEqual(@as(u32, 1024), p.max_threads_per_group);
    try std.testing.expectEqualStrings("Metal 4.0", p.driver_version);
    try std.testing.expectEqualStrings("26.0", p.os_version);

    try std.testing.expect(p.hasEndpoint("metal"));
    try std.testing.expect(p.hasEndpoint("METAL4"));
    try std.testing.expect(!p.hasEndpoint("cuda"));

    try std.testing.expect(p.hasFeature("nax_int8"));
    try std.testing.expect(p.hasFeature("NAX_BF16"));
    try std.testing.expect(!p.hasFeature("fp4"));

    try std.testing.expect(p.hasTag("qualification-host"));
    try std.testing.expect(p.hasTag("quant-hint8"));
    try std.testing.expect(!p.hasTag("rdna4-dev"));

    try std.testing.expectEqualStrings("64", p.getOverride("QWEN4_TILE_M").?);
    try std.testing.expectEqualStrings("metal", p.getOverride(qd.c_abi.ENDPOINT_VAR).?);

    // Clone independence check.
    var cloned = try p.clone(alloc);
    defer cloned.deinit(alloc);
    try cloned.addTag(alloc, "ephemeral-clone-tag");
    try std.testing.expect(cloned.hasTag("ephemeral-clone-tag"));
    try std.testing.expect(!p.hasTag("ephemeral-clone-tag"));

    // Byte-for-byte YAML round-trip stability.
    const y1 = try qd.serializeYaml(alloc, &p);
    defer alloc.free(y1);
    var p2 = try qd.parseCompleteProfile(alloc, y1, null);
    defer p2.deinit(alloc);
    const y2 = try qd.serializeYaml(alloc, &p2);
    defer alloc.free(y2);
    try std.testing.expectEqualStrings(y1, y2);

    // JSON emission sanity check.
    const json = try qd.toJson(alloc, &p);
    defer alloc.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"device_id\": \"apple-m5-ultra-80c\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"unified_memory\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"QWEN4_TILE_M\": \"64\"") != null);
}

test "quickdevice.yaml: device wrapper, tab rejection, and declared-over-probed merge" {
    const alloc = std.testing.allocator;

    // Tab indentation must be rejected.
    const bad_tab = "device_id: foo\n\tchip: bar\n";
    try std.testing.expectError(qd.YamlError.TabInIndentation, qd.parseCompleteProfile(alloc, bad_tab, null));

    // Unterminated string must be rejected.
    const bad_str = "chip: \"unterminated\n";
    try std.testing.expectError(qd.YamlError.UnterminatedString, qd.parseCompleteProfile(alloc, bad_str, null));

    // Wrapper `device:` works cleanly.
    var b200 = try qd.parseCompleteProfile(alloc, CUDA_SM100_YAML, null);
    defer b200.deinit(alloc);
    try std.testing.expectEqualStrings("nvidia-b200", b200.device_id);
    try std.testing.expectEqualStrings("sm_100", b200.gpu_family);
    try std.testing.expect(b200.hasFeature("fp4"));
    try std.testing.expectEqualStrings("0", b200.getOverride("CUDA_LAUNCH_BLOCKING").?);

    // Declared overlay merges on top of probed baseline without losing untouched probed fields.
    var probed = try qd.parseCompleteProfile(alloc, M5_ULTRA_YAML, null);
    defer probed.deinit(alloc);

    const overlay_yaml =
        \\# User host declaration in ~/.quickdevice/device.yaml
        \\name: qualification-host-prod
        \\vram_gb: 512
        \\add_features: [custom_kernel_v2]
        \\add_tags: [ci-primary, deterministic]
        \\overrides:
        \\  QWEN4_TILE_M: "128"
        \\  MLX_SERVE_DIAG: prompt-logits-dump
        \\
    ;
    var merged = try qd.mergeDeclaredYaml(alloc, &probed, overlay_yaml);
    defer merged.deinit(alloc);

    // Overridden scalar & override map key:
    try std.testing.expectEqualStrings("qualification-host-prod", merged.name);
    try std.testing.expectEqualStrings("128", merged.getOverride("QWEN4_TILE_M").?);
    // Preserved untouched probed fields:
    try std.testing.expectEqualStrings("apple-m5-ultra-80c", merged.device_id);
    try std.testing.expectEqual(@as(u32, 80), merged.gpu_cores);
    try std.testing.expectEqualStrings("metal", merged.getOverride(qd.c_abi.ENDPOINT_VAR).?);
    try std.testing.expectEqualStrings("prompt-logits-dump", merged.getOverride("MLX_SERVE_DIAG").?);
    // Additive features & tags preserved originals + added new ones:
    try std.testing.expect(merged.hasFeature("nax_int8"));
    try std.testing.expect(merged.hasFeature("custom_kernel_v2"));
    try std.testing.expect(merged.hasTag("qualification-host"));
    try std.testing.expect(merged.hasTag("ci-primary"));
    try std.testing.expect(merged.hasTag("deterministic"));
}

test "quickdevice.probe: Linux /proc + AMD KFD RDNA4 parsers, catalog lookup, and headless host probe" {
    const alloc = std.testing.allocator;

    const cpuinfo_sample =
        \\processor       : 0
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\processor       : 1
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\processor       : 2
        \\model name      : AMD Ryzen 9 9950X 16-Core Processor
        \\
    ;
    const cpu = qd.probe.parseProcCpuinfo(cpuinfo_sample);
    try std.testing.expectEqual(@as(u32, 3), cpu.cpu_cores);
    try std.testing.expectEqualStrings("AMD Ryzen 9 9950X 16-Core Processor", cpu.model_name);

    const meminfo_sample =
        \\MemTotal:       65802240 kB
        \\MemFree:        40123456 kB
        \\
    ;
    try std.testing.expectEqual(@as(u32, 63), qd.probe.parseProcMeminfoGb(meminfo_sample));

    const kfd_rdna4_sample =
        \\cpu_cores_count 0
        \\simd_count 256
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\wave_front_size 32
        \\gfx_target_version 120001
        \\
    ;
    const kfd = qd.probe.parseKfdProperties(kfd_rdna4_sample);
    try std.testing.expectEqual(@as(u32, 120001), kfd.gfx_target_version);
    try std.testing.expectEqual(@as(u32, 64), kfd.computeUnits());
    try std.testing.expectEqual(@as(u32, 64), kfd.lds_size_in_kb);

    const fam_rdna4 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, kfd.gfx_target_version);
    defer alloc.free(fam_rdna4);
    try std.testing.expectEqualStrings("gfx1201", fam_rdna4);

    const fam_cdna3 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, 90402);
    defer alloc.free(fam_cdna3);
    try std.testing.expectEqualStrings("gfx942", fam_cdna3);

    // Catalog lookup tests across Apple / AMD / NVIDIA.
    const m5u = qd.probe.lookupCatalogByChip("Apple M5 Ultra").?;
    try std.testing.expectEqualStrings("apple-m5-ultra-80c", m5u.device_id);
    try std.testing.expectEqualStrings("apple10", m5u.gpu_family);
    try std.testing.expectEqual(@as(u32, 80), m5u.default_gpu_cores);

    const rx9070xt = qd.probe.matchCard(0x1002, 0x7550, 64).entry.?;
    try std.testing.expectEqualStrings("amd-rx-9070-xt-rdna4", rx9070xt.device_id);
    try std.testing.expectEqualStrings("gfx1201", rx9070xt.gpu_family);

    const rtx5090 = qd.probe.lookupCatalogByChip("NVIDIA GeForce RTX 5090").?;
    try std.testing.expectEqualStrings("nvidia-rtx-5090", rtx5090.device_id);
    try std.testing.expectEqualStrings("sm_120", rtx5090.gpu_family);

    const gb10 = qd.probe.lookupCatalogByChip("NVIDIA GB10").?;
    try std.testing.expectEqualStrings("nvidia-gb10", gb10.device_id);
    try std.testing.expectEqualStrings("sm_121", gb10.gpu_family);
    try std.testing.expect(gb10.unified_memory);
    try std.testing.expectEqual(@as(u32, 48), gb10.default_gpu_cores);
    const gb10_pci = qd.probe.matchCard(0x10de, 0x2e12, 0).entry.?;
    try std.testing.expectEqualStrings("nvidia-gb10", gb10_pci.device_id);
    const rtx5090_pci = qd.probe.matchCard(0x10de, 0x2b85, 0).entry.?;
    try std.testing.expectEqualStrings("nvidia-rtx-5090", rtx5090_pci.device_id);

    const rtx6000 = qd.probe.lookupCatalogByChip("NVIDIA RTX PRO 6000 Blackwell Workstation Edition").?;
    try std.testing.expectEqualStrings("nvidia-rtx-pro-6000", rtx6000.device_id);
    try std.testing.expectEqualStrings("sm_120", rtx6000.gpu_family);
    try std.testing.expect(!rtx6000.unified_memory);
    try std.testing.expectEqual(@as(u32, 188), rtx6000.default_gpu_cores);
    const rtx6000_pci = qd.probe.matchCard(0x10de, 0x2bb1, 0).entry.?;
    try std.testing.expectEqualStrings("nvidia-rtx-pro-6000", rtx6000_pci.device_id);

    // Live headless host probe (no Metal GPU call, no overlays).
    var host = try qd.probeHost(alloc, .{ .query_metal = false, .overlays = null });
    defer host.deinit(alloc);
    try std.testing.expectEqual(@as(u32, 1), host.schema_version);
    try std.testing.expect(host.hasEndpoint("cpu"));
    try host.checkPresence();
    try std.testing.expectEqual(host.present(.device_id), host.device_id.len > 0);
}

test "quickdevice.matcher: exact match, feature/endpoint mismatches and fallback chain selection" {
    const alloc = std.testing.allocator;

    var m5 = try qd.parseCompleteProfile(alloc, M5_ULTRA_YAML, null);
    defer m5.deinit(alloc);
    var rdna4 = try qd.parseCompleteProfile(alloc, RDNA4_YAML, null);
    defer rdna4.deinit(alloc);
    var b200 = try qd.parseCompleteProfile(alloc, CUDA_SM100_YAML, null);
    defer b200.deinit(alloc);

    // Recipe 1: generic metal root
    const recipe_generic =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\
    ;
    // Recipe 2: Apple10 NAX child of generic-metal
    const recipe_m5_family =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16]
        \\
    ;
    // Recipe 3: Exact M5 Ultra 512 GB studio host child of apple-m5-nax
    const recipe_m5_exact =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  chip: "Apple M5 Ultra"
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\  gpu_cores: 80
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16, simdgroup_matrix, flash_attn]
        \\  required_tags: [qualification-host, quant-hint8]
        \\
    ;
    // Recipe 4: AMD RDNA 4 gfx1201 recipe
    const recipe_rdna4 =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  gpu_family: gfx1201
        \\  endpoint: rdna4
        \\  memory_gb: 16
        \\  unified_memory: false
        \\  required_features: [rdna4, wmma_bf16, fp8]
        \\
    ;
    // Recipe 5: NVIDIA Blackwell sm_100 recipe
    const recipe_sm100 =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\  gpu_family: sm_100
        \\  endpoint: cuda
        \\  memory_gb: 192
        \\  required_features: [fp4, fp8, tma]
        \\  required_tags: [datacenter]
        \\
    ;

    var t_generic = try qd.recipes.parseMatchYamlBuffer(alloc, recipe_generic);
    defer t_generic.deinit(alloc);
    var t_m5_fam = try qd.recipes.parseMatchYamlBuffer(alloc, recipe_m5_family);
    defer t_m5_fam.deinit(alloc);
    var t_m5_exact = try qd.recipes.parseMatchYamlBuffer(alloc, recipe_m5_exact);
    defer t_m5_exact.deinit(alloc);
    var t_rdna4 = try qd.recipes.parseMatchYamlBuffer(alloc, recipe_rdna4);
    defer t_rdna4.deinit(alloc);
    var t_sm100 = try qd.recipes.parseMatchYamlBuffer(alloc, recipe_sm100);
    defer t_sm100.deinit(alloc);

    // Deprecated score is always 0 (no scores in rev 3).
    // Declared M5 profile without probed Metal provenance must NOT match attested NAX targets (#826).
    try std.testing.expectEqual(@as(u32, 0), qd.match(&m5, &t_generic).specificity_score);
    try std.testing.expect(qd.match(&m5, &t_generic).matched);
    try std.testing.expect(!qd.match(&m5, &t_m5_fam).matched);
    try std.testing.expect(!qd.match(&m5, &t_m5_exact).matched);

    // Stamp live Metal provenance on `m5` features to simulate a probed Apple10 NAX Mac.
    for (m5.features_origins.items) |*o| o.* = .metal;
    try std.testing.expect(qd.match(&m5, &t_m5_fam).matched);
    try std.testing.expect(qd.match(&m5, &t_m5_exact).matched);

    const entries = [_]qd.Entry{
        .{ .name = "generic-metal", .fallback = null, .target = t_generic },
        .{ .name = "apple-m5-nax", .fallback = "generic-metal", .target = t_m5_fam },
        .{ .name = "qualification-host-hint8", .fallback = "apple-m5-nax", .target = t_m5_exact },
        .{ .name = "rdna4-gfx1201", .fallback = null, .target = t_rdna4 },
        .{ .name = "cuda-blackwell", .fallback = null, .target = t_sm100 },
    };
    const sealed = try qd.seal(&entries, null);
    try std.testing.expectEqual(@as(?usize, 2), qd.select(sealed, &qd.MatchProfile.fromDeviceProfile(&m5)));
    try std.testing.expectEqual(@as(?usize, 3), qd.select(sealed, &qd.MatchProfile.fromDeviceProfile(&rdna4)));
    try std.testing.expectEqual(@as(?usize, 4), qd.select(sealed, &qd.MatchProfile.fromDeviceProfile(&b200)));

    // Detailed mismatch reasons:
    const bad_chip = qd.match(&rdna4, &t_m5_exact);
    try std.testing.expect(!bad_chip.matched);
    try std.testing.expectEqualStrings("device_id mismatch", bad_chip.mismatch_reason.?);

    const missing_feat_target: qd.TargetSpec = .{
        .features = &.{"fp4"},
    };
    const r_feat = qd.match(&m5, &missing_feat_target);
    try std.testing.expect(!r_feat.matched);
    try std.testing.expectEqualStrings("missing required feature", r_feat.mismatch_reason.?);
    try std.testing.expectEqualStrings("fp4", r_feat.mismatch_detail.?);

    const wrong_mem: qd.TargetSpec = .{ .memory_gb = 64 };
    const r_mem = qd.match(&m5, &wrong_mem);
    try std.testing.expect(!r_mem.matched);
    try std.testing.expectEqualStrings("memory_gb mismatch", r_mem.mismatch_reason.?);
    try std.testing.expectEqualStrings("memory_gb", r_mem.mismatch_detail.?);

    const wrong_cores: qd.TargetSpec = .{ .gpu_cores = 96 };
    const r_cores = qd.match(&rdna4, &wrong_cores);
    try std.testing.expect(!r_cores.matched);
    try std.testing.expectEqualStrings("gpu_cores mismatch", r_cores.mismatch_reason.?);
    try std.testing.expectEqualStrings("gpu_cores", r_cores.mismatch_detail.?);

    const tag_target: qd.TargetSpec = .{
        .tags = &.{"nonexistent-tag"},
    };
    const r_tag = qd.match(&rdna4, &tag_target);
    try std.testing.expect(!r_tag.matched);
    try std.testing.expectEqualStrings("missing required tag", r_tag.mismatch_reason.?);
    try std.testing.expectEqualStrings("nonexistent-tag", r_tag.mismatch_detail.?);
}

test "quickdevice.devmatch (#2215): a number or yes/no mismatch keeps the wanted and the found value" {
    const known: qd.MatchProfile = .{ .memory_gb = 8, .gpu_cores = 64, .cpu_cores = 32, .shared_mem_kb = 128, .unified_memory = false };
    const unknown: qd.MatchProfile = .{};
    const Row = struct { target: qd.TargetSpec, field: []const u8, known: []const u8, unknown: []const u8 };
    const rows = [_]Row{
        .{ .target = .{ .memory_gb = 16 }, .field = "memory_gb", .known = "recipe wants 16, device has 8", .unknown = "recipe wants 16, device value not reported" },
        .{ .target = .{ .gpu_cores = 80 }, .field = "gpu_cores", .known = "recipe wants 80, device has 64", .unknown = "recipe wants 80, device value not reported" },
        .{ .target = .{ .cpu_cores = 24 }, .field = "cpu_cores", .known = "recipe wants 24, device has 32", .unknown = "recipe wants 24, device value not reported" },
        .{ .target = .{ .shared_mem_kb = 64 }, .field = "shared_mem_kb", .known = "recipe wants 64, device has 128", .unknown = "recipe wants 64, device value not reported" },
        .{ .target = .{ .unified_memory = true }, .field = "unified_memory", .known = "recipe wants true, device has false", .unknown = "recipe wants true, device value not reported" },
    };
    for (rows) |row| {
        for ([_]*const qd.MatchProfile{ &known, &unknown }, [_][]const u8{ row.known, row.unknown }, [_][]const u8{ "mismatch", "unknown" }) |device, values, kind| {
            const outcome = qd.devmatch.accepts(device, &row.target);
            try std.testing.expect(!outcome.matched);
            try std.testing.expectEqualStrings(row.field, outcome.mismatch_predicate.?);
            try std.testing.expectEqualStrings(row.field, outcome.mismatch_detail.?);
            var reason_buf: [64]u8 = undefined;
            try std.testing.expectEqualStrings(try std.fmt.bufPrint(&reason_buf, "{s} {s}", .{ row.field, kind }), outcome.mismatch_reason.?);
            var values_buf: [128]u8 = undefined;
            try std.testing.expectEqualStrings(values, try std.fmt.bufPrint(&values_buf, "{f}", .{outcome.mismatch_values.?}));
        }
    }

    const same: qd.TargetSpec = .{ .memory_gb = 8, .gpu_cores = 64, .cpu_cores = 32, .shared_mem_kb = 128, .unified_memory = false };
    try std.testing.expect(qd.devmatch.accepts(&known, &same).matched);
    try std.testing.expect(qd.devmatch.accepts(&known, &.{ .chip = "other" }).mismatch_values == null);
}

test "quickdevice.c_abi: pinned struct layout and full C ABI lifecycle" {
    try std.testing.expectEqual(@as(u32, 2), qd.c_abi.qs_device_abi_version());
    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(qd.c_abi.QsDeviceSummary));
        try std.testing.expectEqual(@as(usize, 32), @sizeOf(qd.c_abi.QsDeviceMatchResult));
    }

    // Load YAML via C ABI.
    const handle = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len).?;
    defer qd.c_abi.qs_device_free(handle);

    // Feature, endpoint, and tag predicates.
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(handle, "nax_int8", "nax_int8".len));
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_feature(handle, "fp4", "fp4".len));
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(handle, "metal4", "metal4".len));
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(handle, "rdna4", "rdna4".len));
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_tag(handle, "qualification-host", "qualification-host".len));

    // Null argument safety.
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(null, "nax_int8", 8));
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(handle, null, 0));

    // Summary POD struct.
    var summary: qd.c_abi.QsDeviceSummary = .{};
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_summary(handle, &summary));
    try std.testing.expectEqual(@as(u32, 40), summary.size);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.apple)), summary.vendor);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Arch.arm64)), summary.arch);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Os.macos)), summary.os);
    try std.testing.expectEqual(@as(u8, 1), summary.unified_memory);
    try std.testing.expectEqual(@as(u32, 80), summary.gpu_cores);
    try std.testing.expectEqual(@as(u32, 512), summary.vram_gb);

    // Serialize YAML & JSON through C ABI.
    var yaml_len: usize = 0;
    const yaml_c = qd.c_abi.qs_device_to_yaml(handle, &yaml_len).?;
    defer qd.c_abi.qs_device_free_string(yaml_c);
    try std.testing.expect(yaml_len > 0);
    try std.testing.expect(std.mem.indexOf(u8, yaml_c[0..yaml_len], "device_id: apple-m5-ultra-80c") != null);

    var json_len: usize = 0;
    const json_c = qd.c_abi.qs_device_to_json(handle, &json_len).?;
    defer qd.c_abi.qs_device_free_string(json_c);
    try std.testing.expect(json_len > 0);
    try std.testing.expect(std.mem.indexOf(u8, json_c[0..json_len], "\"gpu_family\": \"apple10\"") != null);

    // Match YAML recipe through C ABI (both match and mismatch).
    // Active endpoint for M5_ULTRA_YAML (`endpoints: [metal, metal4, cpu]`) is `metal`.
    // Declared YAML handle matches non-attested `simdgroup_matrix` and refuses attested `nax_int8` (#826).
    const ok_recipe =
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  endpoint: metal
        \\  required_features: [simdgroup_matrix]
        \\
    ;
    var mres: qd.c_abi.QsDeviceMatchResult = .{};
    try std.testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, ok_recipe.ptr, ok_recipe.len, &mres),
    );
    try std.testing.expectEqual(@as(u8, 1), mres.matched);
    try std.testing.expectEqual(@as(u32, 0), mres.specificity_score); // deprecated, always 0
    try std.testing.expect(mres.mismatch_reason == null);

    const attested_recipe =
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  endpoint: metal
        \\  required_features: [nax_int8]
        \\
    ;
    try std.testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, attested_recipe.ptr, attested_recipe.len, &mres),
    );
    try std.testing.expectEqual(@as(u8, 0), mres.matched);
    try std.testing.expect(mres.mismatch_reason != null);

    const bad_recipe =
        \\target:
        \\  endpoint: cuda
        \\
    ;
    try std.testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, bad_recipe.ptr, bad_recipe.len, &mres),
    );
    try std.testing.expectEqual(@as(u8, 0), mres.matched);
    try std.testing.expect(mres.mismatch_reason != null);
    try std.testing.expectEqualStrings("endpoint mismatch", mres.mismatch_reason.?[0..mres.mismatch_reason_len]);

    // Old-style glob recipe is refused by the parser through the C ABI.
    const glob_recipe =
        \\target:
        \\  chip: "Apple M5 Ultra*"
        \\
    ;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_match_yaml(handle, glob_recipe.ptr, glob_recipe.len, &mres),
    );

    // Additive select API (schema 2, path-less buffers get identity `buffer/<n>`):
    // disjoint single-recipe targets select the matching buffer for every input permutation.
    const sel_amd =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: amd
        \\  endpoint: rdna4
        \\
    ;
    const sel_nvidia =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\  endpoint: cuda
        \\
    ;
    const sel_apple =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  chip: "Apple M5 Ultra"
        \\  memory_gb: 512
        \\  gpu_cores: 80
        \\
    ;
    const sel_src = [_][]const u8{ sel_amd, sel_nvidia, sel_apple };
    const sel_perms = [_][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    for (sel_perms) |perm| {
        const sel_docs = [_][*]const u8{ sel_src[perm[0]].ptr, sel_src[perm[1]].ptr, sel_src[perm[2]].ptr };
        const sel_lens = [_]usize{ sel_src[perm[0]].len, sel_src[perm[1]].len, sel_src[perm[2]].len };
        var sel_idx: usize = 0;
        var sel_reason: ?[*:0]u8 = null;
        try std.testing.expectEqual(
            @as(c_int, 0),
            qd.c_abi.qs_device_select_yaml(handle, &sel_docs, &sel_lens, sel_docs.len, &sel_idx, &sel_reason),
        );
        try std.testing.expect(sel_reason == null);
        const apple_pos: usize = if (perm[0] == 2) 0 else if (perm[1] == 2) 1 else 2;
        try std.testing.expectEqual(apple_pos, sel_idx);
    }

    // No match: index is SIZE_MAX and the reason names the detected profile.
    const nomatch_doc =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\
    ;
    const nm_docs = [_][*]const u8{nomatch_doc.ptr};
    const nm_lens = [_]usize{nomatch_doc.len};
    var nm_idx: usize = 0;
    var nm_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_select_yaml(handle, &nm_docs, &nm_lens, 1, &nm_idx, &nm_reason),
    );
    try std.testing.expectEqual(std.math.maxInt(usize), nm_idx);
    const nm_text = std.mem.span(nm_reason.?);
    defer qd.c_abi.qs_device_free_string(nm_reason);
    try std.testing.expect(std.mem.indexOf(u8, nm_text, "no recipe matches detected profile") != null);
    try std.testing.expect(std.mem.indexOf(u8, nm_text, "chip=\"Apple M5 Ultra\"") != null);

    // Seal conflict (two off-chain buffers agreeing on everything pinned) names `buffer/0` and `buffer/1`.
    const conflict_a =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\
    ;
    const conflict_b =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  arch: arm64
        \\
    ;
    const cf_docs = [_][*]const u8{ conflict_a.ptr, conflict_b.ptr };
    const cf_lens = [_]usize{ conflict_a.len, conflict_b.len };
    var cf_idx: usize = 0;
    var cf_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.invalid_arg)),
        qd.c_abi.qs_device_select_yaml(handle, &cf_docs, &cf_lens, 2, &cf_idx, &cf_reason),
    );
    const cf_text = std.mem.span(cf_reason.?);
    defer qd.c_abi.qs_device_free_string(cf_reason);
    try std.testing.expect(std.mem.indexOf(u8, cf_text, "AmbiguousOffChain") != null);
    try std.testing.expect(std.mem.indexOf(u8, cf_text, "seal AmbiguousOffChain: buffer/0 conflicts with buffer/1") != null);

    // #826 S1c B1: path-less buffers refuse `extends:` with ExtendsRequiresPath and
    // refuse `recipe.name` with UnexpectedRecipeName (plus top-level `name:` and `fallback:`).
    const ext_buf =
        \\recipe:
        \\  schema: 2
        \\  extends: apple-metal
        \\target:
        \\  vendor: apple
        \\  arch: arm64
        \\
    ;
    const ext_docs = [_][*]const u8{ext_buf.ptr};
    const ext_lens = [_]usize{ext_buf.len};
    var ext_idx: usize = 0;
    var ext_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &ext_docs, &ext_lens, 1, &ext_idx, &ext_reason),
    );
    try std.testing.expect(ext_reason == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "extends needs a recipe path; use file-based loading") != null);

    const named_buf =
        \\recipe:
        \\  name: apple-metal
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\
    ;
    const nb_docs = [_][*]const u8{named_buf.ptr};
    const nb_lens = [_]usize{named_buf.len};
    var nb_idx: usize = 0;
    var nb_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &nb_docs, &nb_lens, 1, &nb_idx, &nb_reason),
    );
    try std.testing.expect(nb_reason == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "UnexpectedRecipeName") != null);

    const top_name_buf = "name: root\nrecipe:\n  schema: 2\ntarget:\n  vendor: apple\n";
    const tn_docs = [_][*]const u8{top_name_buf.ptr};
    const tn_lens = [_]usize{top_name_buf.len};
    var tn_idx: usize = 0;
    var tn_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &tn_docs, &tn_lens, 1, &tn_idx, &tn_reason),
    );
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "UnknownRootKey") != null);

    const fb_buf = "recipe:\n  schema: 2\n  fallback: root\ntarget:\n  vendor: apple\n";
    const fb_docs = [_][*]const u8{fb_buf.ptr};
    const fb_lens = [_]usize{fb_buf.len};
    var fb_idx: usize = 0;
    var fb_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &fb_docs, &fb_lens, 1, &fb_idx, &fb_reason),
    );
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "UnknownRecipeKey") != null);

    // YAML-class R03/R04: inline `recipe:` flow maps and scalars are refused with parse error;
    // a comment after `recipe:` stays accepted.
    const flow_recipe = "recipe: {schema: 2}\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    const fr_docs = [_][*]const u8{flow_recipe.ptr};
    const fr_lens = [_]usize{flow_recipe.len};
    var fr_idx: usize = 0;
    var fr_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &fr_docs, &fr_lens, 1, &fr_idx, &fr_reason),
    );
    try std.testing.expect(fr_reason == null);
    const scalar_recipe = "recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    const sr_docs = [_][*]const u8{scalar_recipe.ptr};
    const sr_lens = [_]usize{scalar_recipe.len};
    var sr_idx: usize = 0;
    var sr_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_select_yaml(handle, &sr_docs, &sr_lens, 1, &sr_idx, &sr_reason),
    );
    try std.testing.expect(sr_reason == null);
    const comment_recipe = "recipe: # comment\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    const cr_docs = [_][*]const u8{comment_recipe.ptr};
    const cr_lens = [_]usize{comment_recipe.len};
    var cr_idx: usize = 0;
    var cr_reason: ?[*:0]u8 = null;
    try std.testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_select_yaml(handle, &cr_docs, &cr_lens, 1, &cr_idx, &cr_reason),
    );
    try std.testing.expectEqual(@as(usize, 0), cr_idx);
    try std.testing.expect(cr_reason == null);

    // Headless C ABI probe (NO_METAL | NO_OVERLAY).
    const probed_h = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(probed_h);
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(probed_h, "cpu", 3));
}

test "Q2 replay standalone targets without host probes or catalog fallback" {
    const a = std.testing.allocator;
    // apple-metal -> apple-nax -> (m5-ultra-512), plus rdna4-gfx1201.
    const parsed_docs = [_][]const u8{
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  required_features: [simdgroup_matrix]
        \\
        ,
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\
        ,
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  chip: "Apple M5 Ultra"
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\  gpu_cores: 80
        \\  unified_memory: true
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\
        ,
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  endpoint: rdna4
        \\  gpu_family: gfx1201
        \\  memory_gb: 16
        \\  required_features: [wmma_bf16]
        \\
        ,
    };
    var parsed: [4]qd.TargetSpec = undefined;
    var filled: usize = 0;
    defer for (parsed[0..filled]) |*p| p.deinit(a);
    for (parsed_docs, 0..) |doc, i| {
        parsed[i] = try qd.recipes.parseMatchYamlBuffer(a, doc);
        filled += 1;
    }
    const entries = [_]qd.Entry{
        .{ .name = "apple-metal", .fallback = null, .target = parsed[0] },
        .{ .name = "apple-nax", .fallback = "apple-metal", .target = parsed[1] },
        .{ .name = "m5-ultra-512", .fallback = "apple-nax", .target = parsed[2] },
        .{ .name = "rdna4-gfx1201", .fallback = null, .target = parsed[3] },
    };
    const sealed = try qd.seal(&entries, null);
    // Declared fixtures without live Metal attestation fall back to apple-metal (index 0)
    // rather than matching attested NAX targets (#826); once Metal-probed, they match NAX/M5.
    const cases = [_]struct { data: []const u8, declared_best: ?usize, probed_best: ?usize }{
        .{ .data = @embedFile("fixtures/apple10.yaml"), .declared_best = 0, .probed_best = 1 },
        .{ .data = @embedFile("fixtures/apple9.yaml"), .declared_best = 0, .probed_best = 0 },
        .{ .data = @embedFile("fixtures/apple-m5-ultra-512.yaml"), .declared_best = 0, .probed_best = 2 },
        .{ .data = @embedFile("fixtures/gfx1201.yaml"), .declared_best = 3, .probed_best = 3 },
        .{ .data = @embedFile("fixtures/unknown.yaml"), .declared_best = null, .probed_best = null },
    };
    for (cases) |case| {
        var p = try qd.parseCompleteProfile(a, case.data, null);
        defer p.deinit(a);
        const view = qd.MatchProfile.fromDeviceProfile(&p);
        try std.testing.expectEqual(case.declared_best, qd.select(sealed, &view));
        const expected_origin: qd.profile.Origin = if (case.declared_best == null) .missing else .declared;
        try std.testing.expectEqual(expected_origin, p.provenance.device_id);
        for (p.features_origins.items) |*o| o.* = .metal;
        const probed_view = qd.MatchProfile.fromDeviceProfile(&p);
        try std.testing.expectEqual(case.probed_best, qd.select(sealed, &probed_view));
    }
}

test "Q2 schema and missing observations fail closed" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "schema_version: 2\n", null));
    try std.testing.expectError(error.UnknownPredicateKey, qd.recipes.parseMatchYamlBuffer(a, "target:\n  runtime_abii: qs-1\n"));
    var p = try qd.parseCompleteProfile(a, @embedFile("fixtures/unknown.yaml"), null);
    defer p.deinit(a);
    const text = try qd.serializeYaml(a, &p);
    defer a.free(text);
    var replay = try qd.parseCompleteProfile(a, text, null);
    defer replay.deinit(a);
    for ([_]qd.TargetSpec{
        .{ .memory_gb = 64 },     .{ .gpu_cores = 8 },        .{ .unified_memory = false },
        .{ .endpoint = "metal" }, .{ .runtime_abi = "qs-1" }, .{ .driver_version = "1" },
    }) |spec| {
        try std.testing.expect(!qd.match(&replay, &spec).matched);
    }
    // Old range/glob targets are refused by the parser.
    for ([_][]const u8{
        "target:\n  max_vram_gb: 64\n",
        "target:\n  min_gpu_cores: 6\n",
        "target:\n  min_driver_version: ROCm 6.9\n",
    }) |doc| {
        try std.testing.expectError(error.RangeNotAllowed, qd.recipes.parseMatchYamlBuffer(a, doc));
    }
    try std.testing.expectError(error.WildcardNotAllowed, qd.recipes.parseMatchYamlBuffer(a, "target:\n  endpoint: \"*\"\n"));
    var catalog: qd.DeviceProfile = .{};
    defer catalog.deinit(a);
    try qd.probe.applyCatalogEntry(a, &catalog, qd.probe.lookupCatalogByChip("Apple M5 Ultra").?);
    try std.testing.expect(!catalog.hasFeature("nax_int8"));
    try std.testing.expect(catalog.vram_gb == 0);
    try std.testing.expect(catalog.provenance.gpu_family == .catalog);
}

test "Q2 exact ABI, rejection details and deterministic selection" {
    const a = std.testing.allocator;
    var p = try qd.parseCompleteProfile(a, @embedFile("fixtures/gfx1201.yaml"), null);
    defer p.deinit(a);
    // gfx1201 fixture now has endpoints [rdna4, hip, cpu], so active endpoint is rdna4.
    var spec = try qd.recipes.parseMatchYamlBuffer(a, "target:\n  runtime_abi: qs-1\n  unified_memory: false\n  endpoint: rdna4\n");
    defer spec.deinit(a);
    try std.testing.expect(qd.match(&p, &spec).matched);
    const wrong = qd.match(&p, &.{ .runtime_abi = "qs-2" });
    try std.testing.expectEqualStrings("runtime_abi mismatch", wrong.mismatch_reason.?);
    try std.testing.expectEqualStrings("qs-2", wrong.mismatch_detail.?);
    // Active endpoint is the first listed endpoint, not any endpoint in the list.
    try std.testing.expect(!qd.match(&p, &.{ .endpoint = "hip" }).matched);
    try std.testing.expect(!qd.match(&p, &.{ .endpoint = "cpu" }).matched);
    // Exact field match with driver_version.
    try std.testing.expect(qd.match(&p, &.{ .driver_version = "ROCm 6.10" }).matched);
    const other = qd.match(&p, &.{ .driver_version = "ROCm 6.9" });
    try std.testing.expect(!other.matched);
    try std.testing.expectEqualStrings("driver_version mismatch", other.mismatch_reason.?);
    try std.testing.expectEqualStrings("ROCm 6.9", other.mismatch_detail.?);
}

test "Q2 overlays keep individual origins and reject conflicting duplicate keys" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "overrides:\n  tile: 32\n  tile: 64\n", null));
    var base = try qd.parseCompleteProfile(a, "features: [first]\noverrides:\n  tile: 32\n", null);
    defer base.deinit(a);
    var ov = try qd.parseOverlayYaml(a, "name: project-tune\noverrides:\n  tile: 64\n");
    defer ov.deinit(a);
    var result = try qd.yaml.mergeFrom(a, &base, &ov, .project);
    defer result.deinit(a);
    try std.testing.expectEqualStrings("64", result.getOverride("tile").?);
    try std.testing.expectEqualStrings("32", base.getOverride("tile").?);
    try std.testing.expect(result.overrides[0].origin == .project);
    try std.testing.expect(result.provenance.name == .project);

    // A project overlay may never forge runtime_abi; operator-controlled origins may declare it.
    var abi_proj_ov = try qd.parseOverlayYaml(a, "runtime_abi: qs-2\n");
    defer abi_proj_ov.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .project));
    var abi_user = try qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .user);
    defer abi_user.deinit(a);
    try std.testing.expectEqualStrings("qs-2", abi_user.runtime_abi);
    try std.testing.expect(abi_user.provenance.runtime_abi == .user);
    var abi_explicit = try qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .explicit);
    defer abi_explicit.deinit(a);
    try std.testing.expectEqualStrings("qs-2", abi_explicit.runtime_abi);
    try std.testing.expect(abi_explicit.provenance.runtime_abi == .explicit);

    // A project overlay may only narrow features; adding unprobed ones is rejected.
    var add_ov = try qd.parseOverlayYaml(a, "add_features: [unprobed]\n");
    defer add_ov.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &base, &add_ov, .project));
    var filter_ov = try qd.parseOverlayYaml(a, "features: [first]\n");
    defer filter_ov.deinit(a);
    var filtered = try qd.yaml.mergeFrom(a, &base, &filter_ov, .project);
    defer filtered.deinit(a);
    try std.testing.expect(filtered.hasFeature("first"));
    const json = try qd.toJson(a, &filtered);
    defer a.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"features\":[\"project\"]") != null);
}

test "Q2 DRM preference is independent of directory enumeration" {
    const vendors = [_]u16{ 0x8086, 0x10de, 0x1002 };
    for ([_][3]u32{ .{ 0, 1, 2 }, .{ 2, 1, 0 }, .{ 2, 0, 1 }, .{ 1, 2, 0 } }) |order| {
        var vendor: u16 = 0;
        var card: u32 = 0;
        for (order) |index| {
            if (qd.probe.preferCard(vendors[index], index, vendor, card)) {
                vendor = vendors[index];
                card = index;
            }
        }
        try std.testing.expectEqual(@as(u32, 1), card);
    }
}

test "T3.8a duplicate scalar keys are rejected" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "name: first\nname: second\n", null));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "vendor: apple\nvendor: amd\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "chip: a\nchip: b\n", null));
}

test "T3.8a exact driver_version predicate" {
    const a = std.testing.allocator;
    var p = try qd.parseCompleteProfile(a, @embedFile("fixtures/gfx1201.yaml"), null);
    defer p.deinit(a);
    try std.testing.expect(qd.match(&p, &.{ .driver_version = "ROCm 6.10" }).matched);
    const other = qd.match(&p, &.{ .driver_version = "ROCm 6.9" });
    try std.testing.expect(!other.matched);
    try std.testing.expectEqualStrings("driver_version mismatch", other.mismatch_reason.?);
    try std.testing.expectEqualStrings("ROCm 6.9", other.mismatch_detail.?);
    try std.testing.expect(!qd.match(&p, &.{ .driver_version = "" }).matched);
}

test "T3.8a non-unknown vendor, arch and OS mismatches are rejected with the wanted value" {
    const a = std.testing.allocator;
    var apple = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple10.yaml"), null);
    defer apple.deinit(a);
    var amd = try qd.parseCompleteProfile(a, @embedFile("fixtures/gfx1201.yaml"), null);
    defer amd.deinit(a);

    const rv = qd.match(&apple, &.{ .vendor = .amd });
    try std.testing.expect(!rv.matched);
    try std.testing.expectEqualStrings("vendor mismatch", rv.mismatch_reason.?);
    try std.testing.expectEqualStrings("amd", rv.mismatch_detail.?);

    const ra = qd.match(&apple, &.{ .arch = .x86_64 });
    try std.testing.expect(!ra.matched);
    try std.testing.expectEqualStrings("arch mismatch", ra.mismatch_reason.?);
    try std.testing.expectEqualStrings("x86_64", ra.mismatch_detail.?);

    const ro = qd.match(&apple, &.{ .os = .linux });
    try std.testing.expect(!ro.matched);
    try std.testing.expectEqualStrings("os mismatch", ro.mismatch_reason.?);
    try std.testing.expectEqualStrings("linux", ro.mismatch_detail.?);

    const rv2 = qd.match(&amd, &.{ .vendor = .nvidia });
    try std.testing.expect(!rv2.matched);
    try std.testing.expectEqualStrings("nvidia", rv2.mismatch_detail.?);

    const ra2 = qd.match(&amd, &.{ .arch = .arm64 });
    try std.testing.expect(!ra2.matched);
    try std.testing.expectEqualStrings("arm64", ra2.mismatch_detail.?);

    const ro2 = qd.match(&amd, &.{ .os = .macos });
    try std.testing.expect(!ro2.matched);
    try std.testing.expectEqualStrings("macos", ro2.mismatch_detail.?);
}

test "T3.8a KFD node picker is independent of enumeration order" {
    const a = std.testing.allocator;
    const props_low: qd.probe.KfdNodeProps = .{
        .gfx_target_version = 120001,
        .simd_count = 256,
        .simd_per_cu = 4,
        .drm_render_minor = 0,
    };
    const props_high: qd.probe.KfdNodeProps = .{
        .gfx_target_version = 90402,
        .simd_count = 512,
        .simd_per_cu = 4,
        .drm_render_minor = 1,
    };
    const props_cpu: qd.probe.KfdNodeProps = .{ .gfx_target_version = 0 };
    const nodes = [_]qd.probe.KfdNodeCandidate{
        .{ .node_index = 3, .props = props_high },
        .{ .node_index = 1, .props = props_low },
        .{ .node_index = 2, .props = props_cpu },
        .{ .node_index = 0, .props = props_cpu },
    };
    const first_pick = qd.probe.pickKfdNode(&nodes).?;
    try std.testing.expectEqual(@as(u32, 1), first_pick.node_index);
    try std.testing.expectEqual(@as(u32, 120001), first_pick.props.gfx_target_version);

    // Reverse, rotate and shuffled listings all pick the lowest numeric node with a gfx target.
    const orders = [_][4]usize{
        .{ 0, 1, 2, 3 },
        .{ 3, 2, 1, 0 },
        .{ 1, 2, 3, 0 },
        .{ 2, 3, 0, 1 },
        .{ 3, 1, 0, 2 },
        .{ 2, 0, 3, 1 },
    };
    for (orders) |order| {
        var replay: [4]qd.probe.KfdNodeCandidate = undefined;
        for (order, 0..) |src_idx, dst| replay[dst] = nodes[src_idx];
        const pick = qd.probe.pickKfdNode(&replay).?;
        try std.testing.expectEqual(@as(u32, 1), pick.node_index);
        try std.testing.expectEqual(@as(u32, 120001), pick.props.gfx_target_version);
    }

    const none = [_]qd.probe.KfdNodeCandidate{
        .{ .node_index = 0, .props = props_cpu },
        .{ .node_index = 4, .props = props_cpu },
    };
    try std.testing.expect(qd.probe.pickKfdNode(&none) == null);
    const fam = try qd.probe.gfxTargetVersionToFamilyAlloc(a, first_pick.props.gfx_target_version);
    defer a.free(fam);
    try std.testing.expectEqualStrings("gfx1201", fam);
}

test "T3.8a all Origin variants are recorded on profiles and emitted in JSON" {
    const a = std.testing.allocator;

    var base: qd.DeviceProfile = .{ .source = .host };
    defer base.deinit(a);
    try qd.probe.applyCatalogEntry(a, &base, qd.probe.lookupCatalogByChip("Apple M5 Ultra").?);
    try std.testing.expect(base.provenance.gpu_family == .catalog);
    try std.testing.expect(base.provenance.memory_bandwidth_gbs == .catalog);
    try std.testing.expect(base.provenance.vendor == .catalog);
    try std.testing.expect(base.provenance.device_id == .catalog);
    try std.testing.expect(base.provenance.runtime_abi == .missing);

    var declared = try qd.parseCompleteProfile(a, "name: Declared Device\n", null);
    defer declared.deinit(a);
    try std.testing.expect(declared.provenance.name == .declared);
    try std.testing.expect(declared.provenance.device_id == .derived);
    var declared_ov = try qd.parseOverlayYaml(a, "gpu_family: apple10\n");
    defer declared_ov.deinit(a);
    var declared_merged = try qd.yaml.mergeFrom(a, &declared, &declared_ov, .declared);
    defer declared_merged.deinit(a);
    try std.testing.expect(declared_merged.provenance.gpu_family == .declared);

    var metal: qd.DeviceProfile = .{};
    defer metal.deinit(a);
    var obs: qd.QdObservation = .{
        .has_unified_memory = 1,
        .max_threadgroup_memory_length = 32 * 1024,
        .max_threads_per_threadgroup = 1024,
        .os_major = 27,
        .os_minor = 0,
        .os_patch = 0,
        .supports_apple7 = 1,
        .supports_apple8 = 1,
        .supports_apple9 = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
        .os_at_least_macos_27 = 1,
    };
    obs.setName("Apple M5 Ultra");
    obs.setArchName("applegpu_g17d");
    try qd.probe.applyMetalProbe(a, &metal, obs);
    try std.testing.expect(metal.provenance.chip == .metal);
    try std.testing.expect(metal.provenance.shared_mem_kb == .metal);
    try std.testing.expect(metal.provenance.max_threads_per_group == .metal);
    try std.testing.expect(metal.provenance.unified_memory == .metal);
    try std.testing.expect(metal.provenance.gpu_family == .metal);
    try std.testing.expect(metal.provenance.driver_version == .derived);
    try std.testing.expectEqual(qd.profile.Origin.derived, metal.featureOrigin("metal4").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, metal.featureOrigin("nax_int8").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, metal.featureOrigin("nax_bf16").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, metal.featureOrigin("bf16").?);

    var user_ov = try qd.parseOverlayYaml(a, "name: user\nvendor: amd\n");
    defer user_ov.deinit(a);
    var user_prof = try qd.yaml.mergeFrom(a, &base, &user_ov, .user);
    defer user_prof.deinit(a);
    var proj_ov = try qd.parseOverlayYaml(a, "name: project\n");
    defer proj_ov.deinit(a);
    var proj_prof = try qd.yaml.mergeFrom(a, &user_prof, &proj_ov, .project);
    defer proj_prof.deinit(a);
    var env_ov = try qd.parseOverlayYaml(a, "name: env\n");
    defer env_ov.deinit(a);
    var env_prof = try qd.yaml.mergeFrom(a, &proj_prof, &env_ov, .environment);
    defer env_prof.deinit(a);
    var exp_ov = try qd.parseOverlayYaml(a, "name: explicit\n");
    defer exp_ov.deinit(a);
    var exp_prof = try qd.yaml.mergeFrom(a, &env_prof, &exp_ov, .explicit);
    defer exp_prof.deinit(a);
    try std.testing.expect(user_prof.provenance.name == .user);
    try std.testing.expect(proj_prof.provenance.name == .project);
    try std.testing.expect(env_prof.provenance.name == .environment);
    try std.testing.expect(exp_prof.provenance.name == .explicit);
    try std.testing.expect(exp_prof.provenance.vendor == .user);

    const json = try qd.toJson(a, &metal);
    defer a.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"name\":\"missing\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"chip\":\"metal\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"shared_mem_kb\":\"metal\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"driver_version\":\"derived\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"unified_memory\":\"metal\"") != null);

    const json_catalog = try qd.toJson(a, &base);
    defer a.free(json_catalog);
    try std.testing.expect(std.mem.indexOf(u8, json_catalog, "\"gpu_family\":\"catalog\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_catalog, "\"vendor\":\"catalog\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_catalog, "\"runtime_abi\":\"missing\"") != null);

    const json_user = try qd.toJson(a, &user_prof);
    defer a.free(json_user);
    const json_proj = try qd.toJson(a, &proj_prof);
    defer a.free(json_proj);
    const json_env = try qd.toJson(a, &env_prof);
    defer a.free(json_env);
    const json_exp = try qd.toJson(a, &exp_prof);
    defer a.free(json_exp);
    try std.testing.expect(std.mem.indexOf(u8, json_user, "\"name\":\"user\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_proj, "\"name\":\"project\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_env, "\"name\":\"environment\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_exp, "\"name\":\"explicit\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_exp, "\"vendor\":\"user\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_exp, "\"device_id\":\"catalog\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_exp, "\"gpu_family\":\"catalog\"") != null);
    const json_declared = try qd.toJson(a, &declared_merged);
    defer a.free(json_declared);
    try std.testing.expect(std.mem.indexOf(u8, json_declared, "\"gpu_family\":\"declared\"") != null);

    // probeHost with no overlays and no Metal stamps the probed host fields with `.host`.
    var host = try qd.probeHost(a, .{ .query_metal = false, .overlays = null });
    defer host.deinit(a);
    if (host.arch != .unknown) try std.testing.expect(host.provenance.arch == .host);
    if (host.os != .unknown) try std.testing.expect(host.provenance.os == .host);
    if (host.vendor != .unknown) try std.testing.expect(host.provenance.vendor == .host);
    const json_host = try qd.toJson(a, &host);
    defer a.free(json_host);

    var plugin_prof: qd.DeviceProfile = .{};
    defer plugin_prof.deinit(a);
    try qd.applyProbeReport(a, &plugin_prof, .{ .total_memory_bytes = 32 * 1024 * 1024 * 1024 }, .plugin);
    try std.testing.expect(plugin_prof.provenance.total_memory_bytes == .plugin);
    const json_plugin = try qd.toJson(a, &plugin_prof);
    defer a.free(json_plugin);

    // Every Origin variant name is emitted verbatim in the JSON provenance maps.
    try std.testing.expectEqual(@as(usize, 11), std.enums.values(qd.profile.Origin).len);
    const all_tags = [_][]const u8{
        @tagName(qd.profile.Origin.missing),
        @tagName(qd.profile.Origin.host),
        @tagName(qd.profile.Origin.metal),
        @tagName(qd.profile.Origin.plugin),
        @tagName(qd.profile.Origin.catalog),
        @tagName(qd.profile.Origin.derived),
        @tagName(qd.profile.Origin.declared),
        @tagName(qd.profile.Origin.user),
        @tagName(qd.profile.Origin.project),
        @tagName(qd.profile.Origin.environment),
        @tagName(qd.profile.Origin.explicit),
    };
    for (all_tags) |tag| {
        var found = false;
        for ([_][]const u8{ json, json_catalog, json_user, json_proj, json_env, json_exp, json_declared, json_host, json_plugin }) |doc| {
            if (std.mem.indexOf(u8, doc, tag) != null) found = true;
        }
        try std.testing.expect(found);
    }
}

test "VL-E1 R21: project overlay cannot add unprobed hardware features" {
    const a = std.testing.allocator;
    // Non-NAX profile (Apple M3-class hardware).
    var probed = try qd.parseCompleteProfile(a,
        \\schema_version: 1
        \\device_id: apple-m3-pro
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple9
        \\endpoints: [metal, cpu]
        \\features: [bf16, fp16, simdgroup_matrix]
        \\
    , null);
    defer probed.deinit(a);
    try std.testing.expect(!probed.hasFeature("nax"));

    // A checked-out project shipping quickdevice.yaml with add_features: [nax] must be rejected.
    var elevate = try qd.parseOverlayYaml(a, "add_features: [nax]\n");
    defer elevate.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &elevate, .project));

    // Replacing the feature list with an unprobed capability is also rejected.
    var replace = try qd.parseOverlayYaml(a, "features: [bf16, nax]\n");
    defer replace.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &replace, .project));

    // Appending an unprobed endpoint is rejected.
    var ep = try qd.parseOverlayYaml(a, "add_endpoints: [cuda]\n");
    defer ep.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &ep, .project));

    // Forging identity / capacity fields in a project overlay is rejected.
    var forge = try qd.parseOverlayYaml(a, "chip: Apple M5 Max\ngpu_family: apple10\nvram_gb: 128\n");
    defer forge.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &forge, .project));

    // Narrowing a probed profile is allowed.
    var narrow = try qd.parseOverlayYaml(a, "remove_features: [simdgroup_matrix]\n");
    defer narrow.deinit(a);
    var narrowed = try qd.yaml.mergeFrom(a, &probed, &narrow, .project);
    defer narrowed.deinit(a);
    try std.testing.expect(narrowed.hasFeature("bf16"));
    try std.testing.expect(!narrowed.hasFeature("simdgroup_matrix"));

    // Operator-controlled origins keep their full overlay authority.
    var user = try qd.yaml.mergeFrom(a, &probed, &elevate, .user);
    defer user.deinit(a);
    try std.testing.expect(user.hasFeature("nax"));
    var explicit = try qd.yaml.mergeFrom(a, &probed, &elevate, .explicit);
    defer explicit.deinit(a);
    try std.testing.expect(explicit.hasFeature("nax"));
    var env = try qd.yaml.mergeFrom(a, &probed, &elevate, .environment);
    defer env.deinit(a);
    try std.testing.expect(env.hasFeature("nax"));
}

test "T3.8a probeHost marks values from an explicit overlay with the explicit origin" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "explicit.yaml",
        .data = "name: Explicit Host\nruntime_abi: qs-9\n",
    });
    const overlay_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/explicit.yaml", .{&tmp.sub_path});
    defer a.free(overlay_path);

    var prof = try qd.probeHost(a, .{
        .query_metal = false,
        .overlays = null,
        .explicit_overlay_path = overlay_path,
    });
    defer prof.deinit(a);
    try std.testing.expectEqualStrings("Explicit Host", prof.name);
    try std.testing.expect(prof.provenance.name == .explicit);
    try std.testing.expectEqualStrings("qs-9", prof.runtime_abi);
    try std.testing.expect(prof.provenance.runtime_abi == .explicit);
    if (prof.arch != .unknown) try std.testing.expect(prof.provenance.arch == .host);
}

// ── devmatch Exact-Match & Fallback-Chain Tests (#275 rev 3 / #276) ─────────

test "devmatch rev 3 parse refuses wildcards, ranges, disjunctions, empty values, and bad counts" {
    const a = std.testing.allocator;
    const dm = qd.devmatch;

    // Globs (`*`, `?`) and `default` endpoint are refused everywhere.
    const wildcard_cases = [_][]const u8{
        "target:\n  device_id: \"*\"\n",
        "target:\n  gpu_family: \"apple10*\"\n",
        "target:\n  gpu_family: \"apple1?\"\n",
        "target:\n  chip: \"Apple M5 Ultra*\"\n",
        "target:\n  chip: \"Apple*M5\"\n",
        "target:\n  endpoint: \"*\"\n",
        "target:\n  endpoint: \"rdna4*\"\n",
        "target:\n  endpoint: default\n",
        "target:\n  required_features: [\"nax*\"]\n",
        "target:\n  required_tags: [\"tier?\"]\n",
        "target:\n  runtime_abi: \"qs-*\"\n",
        "target:\n  driver_version: \"ROCm 6.*\"\n",
    };
    for (wildcard_cases) |doc| {
        try std.testing.expectError(error.WildcardNotAllowed, dm.parseTargetYaml(a, doc));
    }

    // All `min_*` and `max_*` range keys are refused.
    const range_cases = [_][]const u8{
        "target:\n  min_vram_gb: 256\n",
        "target:\n  max_vram_gb: 64\n",
        "target:\n  min_memory_gib: 16\n",
        "target:\n  max_memory_gib: 512\n",
        "target:\n  min_gpu_cores: 64\n",
        "target:\n  max_gpu_cores: 80\n",
        "target:\n  min_driver_version: ROCm 6.9\n",
        "target:\n  max_driver_version: ROCm 6.11\n",
        "target:\n  min_wave_size: 32\n",
        "target:\n  max_shared_mem_kb: 64\n",
    };
    for (range_cases) |doc| {
        try std.testing.expectError(error.RangeNotAllowed, dm.parseTargetYaml(a, doc));
    }

    // `devices_any` and plural disjunction lists are refused.
    const disjunction_cases = [_][]const u8{
        "target:\n  devices_any: [m5]\n",
        "target:\n  devices: [m5]\n",
        "target:\n  device: m5\n",
        "target:\n  chips_any: [Apple M5]\n",
        "target:\n  vendors: [apple, amd]\n",
        "target:\n  endpoints_any: [metal, cuda]\n",
        "target:\n  gpu_families_any: [gfx1200, gfx1201]\n",
    };
    for (disjunction_cases) |doc| {
        try std.testing.expectError(error.UnsupportedPredicate, dm.parseTargetYaml(a, doc));
    }

    // Empty values, unknown values, surrounding whitespace, empty lists, empty targets, and zero counts are refused.
    const empty_cases = [_][]const u8{
        "target:\n  chip: \"\"\n",
        "target:\n  chip: unknown\n",
        "target:\n  chip: \" Apple M5 Ultra\"\n",
        "target:\n  chip: \"Apple M5 Ultra \"\n",
        "target:\n  endpoint: unknown\n",
        "target:\n  required_features: []\n",
        "target:\n  required_tags:\n  vendor: apple\n",
    };
    for (empty_cases) |doc| {
        try std.testing.expectError(error.EmptyValue, dm.parseTargetYaml(a, doc));
    }
    try std.testing.expectError(error.EmptyTarget, dm.parseTargetYaml(a, "target: {}\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  fallback: apple-metal\n"));

    for ([_][]const u8{
        "target:\n  memory_gb: 0\n",
        "target:\n  gpu_cores: 0\n",
        "target:\n  cpu_cores: 0\n",
        "target:\n  shared_mem_kb: 0\n",
    }) |doc| {
        try std.testing.expectError(error.InvalidCount, dm.parseTargetYaml(a, doc));
    }

    // Duplicate keys, unknown/unprobed keys (`backend`, `wave_size`), and unknown enums are refused.
    try std.testing.expectError(error.DuplicateConstraint, dm.parseTargetYaml(a, "target:\n  memory_gb: 512\n  vram_gb: 512\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  runtime_abii: qs-1\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  backend: metal\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  wave_size: 32\n"));
    try std.testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  vendor: unknown\n"));
    try std.testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  os: unknown\n"));
    try std.testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  arch: unknown\n"));

    // Single-source memory_gb rounding rule (half-up to nearest GiB).
    try std.testing.expectEqual(@as(u32, 0), dm.bytesToMemoryGb(0));
    try std.testing.expectEqual(@as(u32, 16), dm.bytesToMemoryGb(16 * 1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 512), dm.bytesToMemoryGb(512 * 1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 1), dm.bytesToMemoryGb(512 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 0), dm.bytesToMemoryGb(512 * 1024 * 1024 - 1));
}

test "devmatch rev 3 seal enforces rules 1, 2, 3 and names both entries on failure" {
    const dm = qd.devmatch;
    var conflict: dm.SealConflict = undefined;

    // Duplicate entry name refused.
    try std.testing.expectError(error.DuplicateEntry, dm.seal(&.{
        .{ .name = "dup", .target = .{ .vendor = .apple } },
        .{ .name = "dup", .target = .{ .vendor = .amd } },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.duplicate_entry, conflict.kind);
    try std.testing.expectEqual(@as(usize, 0), conflict.first_index);
    try std.testing.expectEqual(@as(?usize, 1), conflict.second_index);

    // Rule 1: missing fallback refused, naming both child and missing parent.
    try std.testing.expectError(error.MissingFallback, dm.seal(&.{
        .{ .name = "apple-nax", .fallback = "apple-metal", .target = .{ .vendor = .apple } },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.missing_fallback, conflict.kind);
    try std.testing.expectEqualStrings("apple-nax", conflict.first_name);
    try std.testing.expectEqualStrings("apple-metal", conflict.second_name);

    // Rule 1: self-cycle and 3-node cycle refused.
    try std.testing.expectError(error.FallbackCycle, dm.seal(&.{
        .{ .name = "self", .fallback = "self", .target = .{ .vendor = .apple } },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.fallback_cycle, conflict.kind);

    try std.testing.expectError(error.FallbackCycle, dm.seal(&.{
        .{ .name = "a", .fallback = "b", .target = .{ .vendor = .apple } },
        .{ .name = "b", .fallback = "c", .target = .{ .vendor = .apple } },
        .{ .name = "c", .fallback = "a", .target = .{ .vendor = .apple } },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.fallback_cycle, conflict.kind);

    // Rule 2: child missing parent's feature or scalar field refused, naming offending field.
    try std.testing.expectError(error.ChildViolatesParent, dm.seal(&.{
        .{
            .name = "apple-metal",
            .target = .{ .vendor = .apple, .os = .macos, .features = &.{"simdgroup_matrix"} },
        },
        .{
            .name = "apple-nax",
            .fallback = "apple-metal",
            .target = .{ .vendor = .apple, .os = .macos, .gpu_family = "apple10", .features = &.{"nax_int8"} },
        },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.child_violates_parent, conflict.kind);
    try std.testing.expectEqualStrings("apple-nax", conflict.first_name);
    try std.testing.expectEqualStrings("apple-metal", conflict.second_name);
    try std.testing.expectEqualStrings("features", conflict.field.?);

    try std.testing.expectError(error.ChildViolatesParent, dm.seal(&.{
        .{ .name = "parent", .target = .{ .vendor = .apple, .gpu_family = "apple10" } },
        .{ .name = "child", .fallback = "parent", .target = .{ .vendor = .apple, .gpu_family = "apple9" } },
    }, &conflict));
    try std.testing.expectEqualStrings("gpu_family", conflict.field.?);

    // Rule 3: two off-chain entries that can match the same device are refused, naming both.
    try std.testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{
            .name = "apple-nax",
            .target = .{ .vendor = .apple, .gpu_family = "apple10", .features = &.{ "metal4", "nax_int8", "nax_bf16" } },
        },
        .{
            .name = "m5-ultra-512",
            .target = .{ .vendor = .apple, .gpu_family = "apple10", .memory_gb = 512, .gpu_cores = 80 },
        },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.ambiguous_off_chain, conflict.kind);
    try std.testing.expectEqualStrings("apple-nax", conflict.first_name);
    try std.testing.expectEqualStrings("m5-ultra-512", conflict.second_name);

    // Off-chain `os: linux` vs `arch: x86_64` agree (no shared pinned field differs) -> refused.
    try std.testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{ .name = "linux-only", .target = .{ .os = .linux } },
        .{ .name = "x64-only", .target = .{ .arch = .x86_64 } },
    }, &conflict));
    try std.testing.expectEqual(dm.ConflictKind.ambiguous_off_chain, conflict.kind);

    // Siblings differing on a pinned scalar field (`gfx1201` vs `gfx1200`) seal cleanly.
    const rdna_sealed = try dm.seal(&.{
        .{ .name = "rdna4-gfx1201", .target = .{ .vendor = .amd, .gpu_family = "gfx1201", .memory_gb = 16 } },
        .{ .name = "rdna4-gfx1200", .target = .{ .vendor = .amd, .gpu_family = "gfx1200", .memory_gb = 16 } },
    }, null);
    try std.testing.expectEqual(@as(usize, 2), rdna_sealed.entries.len);
}

test "devmatch rev 3 recipe chain, four device results, M16 endpoint rule, M08 ati alias, and selectFiltered" {
    const a = std.testing.allocator;
    const dm = qd.devmatch;

    // Parse target-only YAML specs matching #275 rev 3 section 3 (devmatch.parseTargetYaml is target-only; recipes live in recipes.zig).
    var p_metal = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  required_features: [simdgroup_matrix]
        \\
    );
    defer p_metal.deinit(a);

    var p_nax = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\
    );
    defer p_nax.deinit(a);

    var p_m5 = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  chip: "Apple M5 Ultra"
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\  gpu_cores: 80
        \\  unified_memory: true
        \\  required_features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
        \\
    );
    defer p_m5.deinit(a);

    var p_gfx1201 = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  endpoint: rdna4
        \\  gpu_family: gfx1201
        \\  memory_gb: 16
        \\  required_features: [wmma_bf16]
        \\
    );
    defer p_gfx1201.deinit(a);

    var p_gfx1200 = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  endpoint: rdna4
        \\  gpu_family: gfx1200
        \\  memory_gb: 16
        \\  required_features: [wmma_bf16]
        \\
    );
    defer p_gfx1200.deinit(a);

    const entries = [_]dm.Entry{
        .{ .name = "m5-ultra-512", .fallback = "apple-nax", .target = p_m5.target },
        .{ .name = "rdna4-gfx1201", .fallback = null, .target = p_gfx1201.target },
        .{ .name = "apple-metal", .fallback = null, .target = p_metal.target },
        .{ .name = "rdna4-gfx1200", .fallback = null, .target = p_gfx1200.target },
        .{ .name = "apple-nax", .fallback = "apple-metal", .target = p_nax.target },
    };
    const sealed = try dm.seal(&entries, null);

    // 1. M5 Ultra 512 -> m5-ultra-512, chain [apple-metal, apple-nax, m5-ultra-512] regardless of input order.
    const m5_ultra: dm.MatchProfile = .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .endpoints = &.{ "metal", "metal4", "cpu" },
        .memory_gb = 512,
        .gpu_cores = 80,
        .unified_memory = true,
        .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
        .features_origins = &.{ .metal, .metal, .metal, .metal },
    };
    try std.testing.expectEqual(@as(?usize, 0), dm.select(sealed, &m5_ultra));
    const m5_chain = try dm.chain(a, sealed, &m5_ultra);
    defer a.free(m5_chain);
    try std.testing.expectEqualSlices(usize, &.{ 2, 4, 0 }, m5_chain);

    // 2. M5 Max / generic apple10 -> apple-nax, chain [apple-metal, apple-nax].
    const m5_max: dm.MatchProfile = .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .chip = "Apple M5 Max",
        .gpu_family = "apple10",
        .endpoints = &.{ "metal", "metal4", "cpu" },
        .memory_gb = 128,
        .gpu_cores = 40,
        .unified_memory = true,
        .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
        .features_origins = &.{ .metal, .metal, .metal, .metal },
    };
    try std.testing.expectEqual(@as(?usize, 4), dm.select(sealed, &m5_max));
    const max_chain = try dm.chain(a, sealed, &m5_max);
    defer a.free(max_chain);
    try std.testing.expectEqualSlices(usize, &.{ 2, 4 }, max_chain);

    // 3. M4 (apple9) -> apple-metal, chain [apple-metal].
    const m4: dm.MatchProfile = .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .chip = "Apple M4",
        .gpu_family = "apple9",
        .endpoints = &.{ "metal", "cpu" },
        .memory_gb = 24,
        .gpu_cores = 10,
        .unified_memory = true,
        .features = &.{"simdgroup_matrix"},
    };
    try std.testing.expectEqual(@as(?usize, 2), dm.select(sealed, &m4));

    // 4. gfx1201 (with `ati` vendor alias normalized via Vendor.parse) -> rdna4-gfx1201.
    const gfx1201: dm.MatchProfile = .{
        .vendor = qd.Vendor.parse("ati").?,
        .os = .linux,
        .arch = .x86_64,
        .gpu_family = "gfx1201",
        .endpoints = &.{ "rdna4", "hip", "cpu" },
        .memory_gb = 16,
        .features = &.{"wmma_bf16"},
    };
    try std.testing.expectEqual(qd.Vendor.amd, gfx1201.vendor);
    try std.testing.expectEqual(@as(?usize, 1), dm.select(sealed, &gfx1201));

    // 5. unknown hardware -> null, and formatSummary names detected profile.
    var unk_prof = try qd.parseCompleteProfile(a, @embedFile("fixtures/unknown.yaml"), null);
    defer unk_prof.deinit(a);
    const unk = dm.MatchProfile.fromDeviceProfile(&unk_prof);
    try std.testing.expectEqual(@as(?usize, null), dm.select(sealed, &unk));
    const summary = try unk.formatSummary(a);
    defer a.free(summary);
    try std.testing.expect(std.mem.indexOf(u8, summary, "vendor=unknown") != null);

    // M16: endpoint `cpu` misses apple10 (`endpoints: [metal, metal4, cpu]`), matches with `--endpoint cpu`.
    const cpu_target: dm.Target = .{ .endpoint = "cpu" };
    const m5_dp: qd.DeviceProfile = .{
        .device_id = "apple-m5-max",
        .endpoints = &.{ "metal", "metal4", "cpu" },
    };
    const pure_m5 = try dm.resolveBackend(a, .{}, null, &m5_dp, .{ .provided = &.{ "metal", "cpu" } }, null);
    try std.testing.expectEqualStrings("metal", pure_m5.backend);
    try std.testing.expect(!dm.accepts(&m5_max, &cpu_target).matched);
    try std.testing.expect(dm.acceptsWithEndpoint(&m5_max, "cpu", &cpu_target).matched);

    // selectFiltered: vetoed deepest entry falls back to its parent cleanly (Step 2 #231 model).
    const FilterCtx = struct {
        veto_m5: bool,
        veto_nax: bool,
        fn allow(ctx: @This(), idx: usize) bool {
            if (idx == 0 and ctx.veto_m5) return false;
            if (idx == 4 and ctx.veto_nax) return false;
            return true;
        }
    };
    try std.testing.expectEqual(
        @as(?usize, 4),
        dm.selectFiltered(sealed, &m5_ultra, null, FilterCtx{ .veto_m5 = true, .veto_nax = false }, FilterCtx.allow),
    );
    try std.testing.expectEqual(
        @as(?usize, 2),
        dm.selectFiltered(sealed, &m5_ultra, null, FilterCtx{ .veto_m5 = true, .veto_nax = true }, FilterCtx.allow),
    );
}

test "devmatch rev 3 unknown field fails closed for every matchable field" {
    const dm = qd.devmatch;
    const full_dev: dm.MatchProfile = .{
        .vendor = .apple,
        .device_id = "apple-m5-ultra",
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .memory_gb = 512,
        .gpu_cores = 80,
        .cpu_cores = 32,
        .shared_mem_kb = 32,
        .os = .macos,
        .arch = .arm64,
        .endpoints = &.{"metal"},
        .runtime_abi = "qs-1",
        .driver_version = "Metal 4.1",
        .unified_memory = true,
        .features = &.{"nax_int8"},
        .features_origins = &.{.metal},
        .tags = &.{"workstation"},
    };
    const full_target: dm.Target = .{
        .vendor = .apple,
        .device_id = "apple-m5-ultra",
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .memory_gb = 512,
        .gpu_cores = 80,
        .cpu_cores = 32,
        .shared_mem_kb = 32,
        .os = .macos,
        .arch = .arm64,
        .endpoint = "metal",
        .runtime_abi = "qs-1",
        .driver_version = "Metal 4.1",
        .unified_memory = true,
        .features = &.{"nax_int8"},
        .tags = &.{"workstation"},
    };
    try std.testing.expect(dm.accepts(&full_dev, &full_target).matched);

    const Case = struct { field: []const u8, dev: dm.MatchProfile, target: dm.Target };
    const cases = [_]Case{
        .{ .field = "vendor", .dev = blk: {
            var d = full_dev;
            d.vendor = .unknown;
            break :blk d;
        }, .target = .{ .vendor = .apple } },
        .{ .field = "device_id", .dev = blk: {
            var d = full_dev;
            d.device_id = "";
            break :blk d;
        }, .target = .{ .device_id = "apple-m5-ultra" } },
        .{ .field = "chip", .dev = blk: {
            var d = full_dev;
            d.chip = "";
            break :blk d;
        }, .target = .{ .chip = "Apple M5 Ultra" } },
        .{ .field = "gpu_family", .dev = blk: {
            var d = full_dev;
            d.gpu_family = "";
            break :blk d;
        }, .target = .{ .gpu_family = "apple10" } },
        .{ .field = "memory_gb", .dev = blk: {
            var d = full_dev;
            d.memory_gb = null;
            break :blk d;
        }, .target = .{ .memory_gb = 512 } },
        .{ .field = "gpu_cores", .dev = blk: {
            var d = full_dev;
            d.gpu_cores = null;
            break :blk d;
        }, .target = .{ .gpu_cores = 80 } },
        .{ .field = "cpu_cores", .dev = blk: {
            var d = full_dev;
            d.cpu_cores = null;
            break :blk d;
        }, .target = .{ .cpu_cores = 32 } },
        .{ .field = "shared_mem_kb", .dev = blk: {
            var d = full_dev;
            d.shared_mem_kb = null;
            break :blk d;
        }, .target = .{ .shared_mem_kb = 32 } },
        .{ .field = "os", .dev = blk: {
            var d = full_dev;
            d.os = .unknown;
            break :blk d;
        }, .target = .{ .os = .macos } },
        .{ .field = "arch", .dev = blk: {
            var d = full_dev;
            d.arch = .unknown;
            break :blk d;
        }, .target = .{ .arch = .arm64 } },
        .{ .field = "endpoint", .dev = blk: {
            var d = full_dev;
            d.endpoint = "";
            d.endpoints = &.{};
            break :blk d;
        }, .target = .{ .endpoint = "metal" } },
        .{ .field = "runtime_abi", .dev = blk: {
            var d = full_dev;
            d.runtime_abi = "";
            break :blk d;
        }, .target = .{ .runtime_abi = "qs-1" } },
        .{ .field = "driver_version", .dev = blk: {
            var d = full_dev;
            d.driver_version = "";
            break :blk d;
        }, .target = .{ .driver_version = "Metal 4.1" } },
        .{ .field = "unified_memory", .dev = blk: {
            var d = full_dev;
            d.unified_memory = null;
            break :blk d;
        }, .target = .{ .unified_memory = true } },
        .{ .field = "features", .dev = blk: {
            var d = full_dev;
            d.features = &.{};
            break :blk d;
        }, .target = .{ .features = &.{"nax_int8"} } },
        .{ .field = "tags", .dev = blk: {
            var d = full_dev;
            d.tags = &.{};
            break :blk d;
        }, .target = .{ .tags = &.{"workstation"} } },
    };
    for (cases) |c| {
        const res = dm.accepts(&c.dev, &c.target);
        try std.testing.expect(!res.matched);
        try std.testing.expectEqualStrings(c.field, res.mismatch_predicate.?);
    }
}

test "devmatch rev 3 seal Rules 2 and 3 enforce every single field" {
    const dm = qd.devmatch;
    const base_a: dm.Target = .{
        .vendor = .apple,
        .device_id = "dev-a",
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .memory_gb = 512,
        .gpu_cores = 80,
        .cpu_cores = 32,
        .shared_mem_kb = 32,
        .os = .macos,
        .arch = .arm64,
        .endpoint = "metal",
        .runtime_abi = "qs-1",
        .driver_version = "Metal 4.1",
        .unified_memory = true,
        .features = &.{"nax_int8"},
        .tags = &.{"tier1"},
    };
    const base_b: dm.Target = .{
        .vendor = .amd,
        .device_id = "dev-b",
        .chip = "Radeon RX 9070",
        .gpu_family = "gfx1201",
        .memory_gb = 16,
        .gpu_cores = 64,
        .cpu_cores = 16,
        .shared_mem_kb = 64,
        .os = .linux,
        .arch = .x86_64,
        .endpoint = "rdna4",
        .runtime_abi = "qs-2",
        .driver_version = "ROCm 6.10",
        .unified_memory = false,
        .features = &.{"wmma_bf16"},
        .tags = &.{"discrete"},
    };

    const FieldTag = enum {
        vendor,
        device_id,
        chip,
        gpu_family,
        memory_gb,
        gpu_cores,
        cpu_cores,
        shared_mem_kb,
        os,
        arch,
        endpoint,
        runtime_abi,
        driver_version,
        unified_memory,
        features,
        tags,
    };

    // For every one of the 16 fields: dropping it from child violates Rule 2,
    // altering it on child violates Rule 2, and (for the 14 scalar fields) differing only
    // on that field satisfies Rule 3 while agreeing fails Rule 3.
    for (std.enums.values(FieldTag)) |tag| {
        const parent = base_a;
        var dropped = base_a;
        var altered = base_a;
        var only_a: dm.Target = .{};
        var only_b: dm.Target = .{};
        var is_scalar = true;
        switch (tag) {
            .vendor => {
                dropped.vendor = null;
                altered.vendor = base_b.vendor;
                only_a.vendor = base_a.vendor;
                only_b.vendor = base_b.vendor;
            },
            .device_id => {
                dropped.device_id = null;
                altered.device_id = base_b.device_id;
                only_a.device_id = base_a.device_id;
                only_b.device_id = base_b.device_id;
            },
            .chip => {
                dropped.chip = null;
                altered.chip = base_b.chip;
                only_a.chip = base_a.chip;
                only_b.chip = base_b.chip;
            },
            .gpu_family => {
                dropped.gpu_family = null;
                altered.gpu_family = base_b.gpu_family;
                only_a.gpu_family = base_a.gpu_family;
                only_b.gpu_family = base_b.gpu_family;
            },
            .memory_gb => {
                dropped.memory_gb = null;
                altered.memory_gb = base_b.memory_gb;
                only_a.memory_gb = base_a.memory_gb;
                only_b.memory_gb = base_b.memory_gb;
            },
            .gpu_cores => {
                dropped.gpu_cores = null;
                altered.gpu_cores = base_b.gpu_cores;
                only_a.gpu_cores = base_a.gpu_cores;
                only_b.gpu_cores = base_b.gpu_cores;
            },
            .cpu_cores => {
                dropped.cpu_cores = null;
                altered.cpu_cores = base_b.cpu_cores;
                only_a.cpu_cores = base_a.cpu_cores;
                only_b.cpu_cores = base_b.cpu_cores;
            },
            .shared_mem_kb => {
                dropped.shared_mem_kb = null;
                altered.shared_mem_kb = base_b.shared_mem_kb;
                only_a.shared_mem_kb = base_a.shared_mem_kb;
                only_b.shared_mem_kb = base_b.shared_mem_kb;
            },
            .os => {
                dropped.os = null;
                altered.os = base_b.os;
                only_a.os = base_a.os;
                only_b.os = base_b.os;
            },
            .arch => {
                dropped.arch = null;
                altered.arch = base_b.arch;
                only_a.arch = base_a.arch;
                only_b.arch = base_b.arch;
            },
            .endpoint => {
                dropped.endpoint = null;
                altered.endpoint = base_b.endpoint;
                only_a.endpoint = base_a.endpoint;
                only_b.endpoint = base_b.endpoint;
            },
            .runtime_abi => {
                dropped.runtime_abi = null;
                altered.runtime_abi = base_b.runtime_abi;
                only_a.runtime_abi = base_a.runtime_abi;
                only_b.runtime_abi = base_b.runtime_abi;
            },
            .driver_version => {
                dropped.driver_version = null;
                altered.driver_version = base_b.driver_version;
                only_a.driver_version = base_a.driver_version;
                only_b.driver_version = base_b.driver_version;
            },
            .unified_memory => {
                dropped.unified_memory = null;
                altered.unified_memory = base_b.unified_memory;
                only_a.unified_memory = base_a.unified_memory;
                only_b.unified_memory = base_b.unified_memory;
            },
            .features => {
                dropped.features = &.{};
                altered.features = base_b.features;
                is_scalar = false;
            },
            .tags => {
                dropped.tags = &.{};
                altered.tags = base_b.tags;
                is_scalar = false;
            },
        }

        var conflict: dm.SealConflict = undefined;
        try std.testing.expectError(error.ChildViolatesParent, dm.seal(&.{
            .{ .name = "p", .target = parent },
            .{ .name = "c", .fallback = "p", .target = dropped },
        }, &conflict));
        try std.testing.expectEqualStrings(@tagName(tag), conflict.field.?);

        try std.testing.expectError(error.ChildViolatesParent, dm.seal(&.{
            .{ .name = "p", .target = parent },
            .{ .name = "c", .fallback = "p", .target = altered },
        }, &conflict));
        try std.testing.expectEqualStrings(@tagName(tag), conflict.field.?);

        if (is_scalar) {
            _ = try dm.seal(&.{
                .{ .name = "a", .target = only_a },
                .{ .name = "b", .target = only_b },
            }, null);
            try std.testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
                .{ .name = "a", .target = only_a },
                .{ .name = "b", .target = only_a },
            }, null));
        }
    }
}

// ── Seeded Property Tests (#275 rev 3 §5) ────────────────────────────────────

const EnumField = enum(u8) {
    vendor = 0,
    device_id = 1,
    chip = 2,
    gpu_family = 3,
    memory_gb = 4,
    gpu_cores = 5,
    cpu_cores = 6,
    shared_mem_kb = 7,
    os = 8,
    arch = 9,
    endpoint = 10,
    runtime_abi = 11,
    driver_version = 12,
    unified_memory = 13,
};

fn assignTargetField(t: *qd.devmatch.Target, field: EnumField, val: u1) void {
    switch (field) {
        .vendor => t.vendor = if (val == 0) .apple else .amd,
        .device_id => t.device_id = if (val == 0) "dev-0" else "dev-1",
        .chip => t.chip = if (val == 0) "Apple M5 Ultra" else "Radeon RX 9070",
        .gpu_family => t.gpu_family = if (val == 0) "apple10" else "gfx1201",
        .memory_gb => t.memory_gb = if (val == 0) 16 else 512,
        .gpu_cores => t.gpu_cores = if (val == 0) 64 else 80,
        .cpu_cores => t.cpu_cores = if (val == 0) 16 else 32,
        .shared_mem_kb => t.shared_mem_kb = if (val == 0) 32 else 64,
        .os => t.os = if (val == 0) .macos else .linux,
        .arch => t.arch = if (val == 0) .arm64 else .x86_64,
        .endpoint => t.endpoint = if (val == 0) "metal" else "rdna4",
        .runtime_abi => t.runtime_abi = if (val == 0) "qs-1" else "qs-2",
        .driver_version => t.driver_version = if (val == 0) "Metal 4.1" else "ROCm 6.10",
        .unified_memory => t.unified_memory = (val == 1),
    }
}

fn assignDeviceField(d: *qd.devmatch.MatchProfile, field: EnumField, val: u2) void {
    // 0 = value 0, 1 = value 1, 2 = unknown.
    switch (field) {
        .vendor => d.vendor = switch (val) {
            0 => .apple,
            1 => .amd,
            else => .unknown,
        },
        .device_id => d.device_id = switch (val) {
            0 => "dev-0",
            1 => "dev-1",
            else => "",
        },
        .chip => d.chip = switch (val) {
            0 => "Apple M5 Ultra",
            1 => "Radeon RX 9070",
            else => "",
        },
        .gpu_family => d.gpu_family = switch (val) {
            0 => "apple10",
            1 => "gfx1201",
            else => "",
        },
        .memory_gb => d.memory_gb = switch (val) {
            0 => 16,
            1 => 512,
            else => null,
        },
        .gpu_cores => d.gpu_cores = switch (val) {
            0 => 64,
            1 => 80,
            else => null,
        },
        .cpu_cores => d.cpu_cores = switch (val) {
            0 => 16,
            1 => 32,
            else => null,
        },
        .shared_mem_kb => d.shared_mem_kb = switch (val) {
            0 => 32,
            1 => 64,
            else => null,
        },
        .os => d.os = switch (val) {
            0 => .macos,
            1 => .linux,
            else => .unknown,
        },
        .arch => d.arch = switch (val) {
            0 => .arm64,
            1 => .x86_64,
            else => .unknown,
        },
        .endpoint => d.endpoint = switch (val) {
            0 => "metal",
            1 => "rdna4",
            else => "",
        },
        .runtime_abi => d.runtime_abi = switch (val) {
            0 => "qs-1",
            1 => "qs-2",
            else => "",
        },
        .driver_version => d.driver_version = switch (val) {
            0 => "Metal 4.1",
            1 => "ROCm 6.10",
            else => "",
        },
        .unified_memory => d.unified_memory = switch (val) {
            0 => false,
            1 => true,
            else => null,
        },
    }
}

fn pickDistinctFields(rng: std.Random, comptime k: usize) [k]EnumField {
    var all = [_]EnumField{
        .vendor,        .device_id, .chip, .gpu_family, .memory_gb,   .gpu_cores,      .cpu_cores,
        .shared_mem_kb, .os,        .arch, .endpoint,   .runtime_abi, .driver_version, .unified_memory,
    };
    rng.shuffle(EnumField, &all);
    return all[0..k].*;
}

test "devmatch rev 3 property: rule 2 exactness across all 16 fields (10000 pairs)" {
    const dm = qd.devmatch;
    var prng = std.Random.DefaultPrng.init(0x5153_5245_5633_0003);
    const rng = prng.random();
    const all_feats = [_][]const u8{ "f1", "f2" };
    const all_tags = [_][]const u8{ "t1", "t2" };

    var trial: usize = 0;
    while (trial < 10_000) : (trial += 1) {
        // Pick 3 distinct scalar fields from all 14 + features + tags for this trial's enumerated domain.
        const active_fields = pickDistinctFields(rng, 3);
        var parent: dm.Target = .{};
        var child: dm.Target = .{};

        for (active_fields) |f| {
            if (rng.boolean()) {
                const pv: u1 = rng.int(u1);
                assignTargetField(&parent, f, pv);
                // Child either repeats parent, alters value, or drops field.
                switch (rng.uintLessThan(u8, 4)) {
                    0, 1 => assignTargetField(&child, f, pv),
                    2 => assignTargetField(&child, f, pv ^ 1),
                    else => {},
                }
            } else if (rng.boolean()) {
                assignTargetField(&child, f, rng.int(u1));
            }
        }
        const feat_slices = [_][]const []const u8{ &.{}, all_feats[0..1], all_feats[1..2], all_feats[0..2] };
        const tag_slices = [_][]const []const u8{ &.{}, all_tags[0..1], all_tags[1..2], all_tags[0..2] };
        parent.features = feat_slices[rng.uintLessThan(usize, feat_slices.len)];
        child.features = feat_slices[rng.uintLessThan(usize, feat_slices.len)];
        parent.tags = tag_slices[rng.uintLessThan(usize, tag_slices.len)];
        child.tags = tag_slices[rng.uintLessThan(usize, tag_slices.len)];

        // Enumerate 3^3 * 4 * 4 = 432 devices (values 0, 1, unknown on each active scalar + all feature/tag subsets).
        var counterexample_exists = false;
        var s0: u2 = 0;
        while (s0 < 3) : (s0 += 1) {
            var s1: u2 = 0;
            while (s1 < 3) : (s1 += 1) {
                var s2: u2 = 0;
                while (s2 < 3) : (s2 += 1) {
                    for (feat_slices) |fs| {
                        for (tag_slices) |ts| {
                            var dev: dm.MatchProfile = .{ .features = fs, .tags = ts };
                            assignDeviceField(&dev, active_fields[0], s0);
                            assignDeviceField(&dev, active_fields[1], s1);
                            assignDeviceField(&dev, active_fields[2], s2);
                            if (dm.accepts(&dev, &child).matched and !dm.accepts(&dev, &parent).matched) {
                                counterexample_exists = true;
                            }
                        }
                    }
                }
            }
        }

        const pair = [_]dm.Entry{
            .{ .name = "parent", .target = parent },
            .{ .name = "child", .fallback = "parent", .target = child },
        };
        if (dm.seal(&pair, null)) |_| {
            try std.testing.expect(!counterexample_exists);
        } else |err| {
            try std.testing.expectEqual(error.ChildViolatesParent, err);
            try std.testing.expect(counterexample_exists);
        }
    }
}

test "devmatch rev 3 property: rule 3 exactness across all 14 scalar fields (10000 pairs)" {
    const dm = qd.devmatch;
    var prng = std.Random.DefaultPrng.init(0x5153_5245_5633_0001);
    const rng = prng.random();
    const all_feats = [_][]const u8{ "f1", "f2" };
    const all_tags = [_][]const u8{ "t1", "t2" };

    var trial: usize = 0;
    while (trial < 10_000) : (trial += 1) {
        const active_fields = pickDistinctFields(rng, 5);
        var a_t: dm.Target = .{};
        var b_t: dm.Target = .{};

        for (active_fields) |f| {
            if (rng.boolean()) assignTargetField(&a_t, f, rng.int(u1));
            if (rng.boolean()) assignTargetField(&b_t, f, rng.int(u1));
        }
        const feat_slices = [_][]const []const u8{ &.{}, all_feats[0..1], all_feats[1..2], all_feats[0..2] };
        const tag_slices = [_][]const []const u8{ &.{}, all_tags[0..1], all_tags[1..2], all_tags[0..2] };
        a_t.features = feat_slices[rng.uintLessThan(usize, feat_slices.len)];
        b_t.features = feat_slices[rng.uintLessThan(usize, feat_slices.len)];
        a_t.tags = tag_slices[rng.uintLessThan(usize, tag_slices.len)];
        b_t.tags = tag_slices[rng.uintLessThan(usize, tag_slices.len)];

        const pair = [_]dm.Entry{
            .{ .name = "a", .target = a_t },
            .{ .name = "b", .target = b_t },
        };

        // Enumerate all 2^5 = 32 devices on the 5 active scalar fields (with all features/tags present).
        var witness_exists = false;
        var mask: u5 = 0;
        while (true) : (mask += 1) {
            var dev: dm.MatchProfile = .{ .features = &all_feats, .tags = &all_tags };
            for (active_fields, 0..) |f, bit| {
                const v: u2 = @intCast((mask >> @intCast(bit)) & 1);
                assignDeviceField(&dev, f, v);
            }
            if (dm.accepts(&dev, &a_t).matched and dm.accepts(&dev, &b_t).matched) {
                witness_exists = true;
            }
            if (mask == 31) break;
        }

        if (dm.seal(&pair, null)) |_| {
            try std.testing.expect(!witness_exists);
        } else |err| {
            try std.testing.expectEqual(error.AmbiguousOffChain, err);
            try std.testing.expect(witness_exists);
        }
    }
}

test "devmatch rev 3 property: sealed forest root-path uniqueness & permutation invariance (10000 cases)" {
    const dm = qd.devmatch;
    var prng = std.Random.DefaultPrng.init(0x5153_5245_5633_0002);
    const rng = prng.random();

    const names = [_][]const u8{ "e0", "e1", "e2", "e3", "e4", "e5" };
    const vendors = [_]qd.Vendor{ .apple, .amd, .nvidia };
    const fams = [_][]const u8{ "apple10", "apple9", "gfx1201", "gfx1200" };
    const chips = [_][]const u8{ "Apple M5 Ultra", "Apple M5 Max", "Apple M4", "RX 9070" };
    const mems = [_]u32{ 16, 128, 512 };
    const feats = [_][]const u8{ "f0", "f1", "f2" };

    var trial: usize = 0;
    while (trial < 10_000) : (trial += 1) {
        var entries: [names.len]dm.Entry = undefined;
        var feat_storage: [names.len][3][]const u8 = undefined;
        var count: usize = 0;

        for (0..names.len) |k| {
            var target: dm.Target = .{};
            var fb: ?[]const u8 = null;
            var f_len: usize = 0;

            if (count > 0 and rng.uintLessThan(u8, 3) != 0) {
                const parent_idx = rng.uintLessThan(usize, count);
                fb = entries[parent_idx].name;
                target = entries[parent_idx].target;
                for (entries[parent_idx].target.features) |pf| {
                    feat_storage[count][f_len] = pf;
                    f_len += 1;
                }
            }

            // Refine additional exact fields not yet pinned by parent.
            if (target.vendor == null and rng.boolean()) {
                target.vendor = vendors[rng.uintLessThan(usize, vendors.len)];
            }
            if (target.gpu_family == null and rng.boolean()) {
                target.gpu_family = fams[rng.uintLessThan(usize, fams.len)];
            }
            if (target.chip == null and rng.uintLessThan(u8, 3) == 0) {
                target.chip = chips[rng.uintLessThan(usize, chips.len)];
            }
            if (target.memory_gb == null and rng.uintLessThan(u8, 3) == 0) {
                target.memory_gb = mems[rng.uintLessThan(usize, mems.len)];
            }
            if (rng.boolean()) {
                const f = feats[rng.uintLessThan(usize, feats.len)];
                var dup = false;
                for (feat_storage[count][0..f_len]) |ef| {
                    if (std.mem.eql(u8, ef, f)) dup = true;
                }
                if (!dup) {
                    feat_storage[count][f_len] = f;
                    f_len += 1;
                }
            }
            target.features = feat_storage[count][0..f_len];

            entries[count] = .{
                .name = names[k],
                .fallback = fb,
                .target = target,
            };
            if (dm.seal(entries[0 .. count + 1], null)) |_| {
                count += 1;
            } else |err| {
                try std.testing.expectEqual(error.AmbiguousOffChain, err);
            }
        }

        const active = entries[0..count];
        const sealed = try dm.seal(active, null);

        // Random permutation of sealed set.
        var perm: [names.len]usize = undefined;
        var perm_entries: [names.len]dm.Entry = undefined;
        for (0..count) |i| perm[i] = i;
        rng.shuffle(usize, perm[0..count]);
        for (0..count) |i| perm_entries[i] = active[perm[i]];
        const perm_sealed = try dm.seal(perm_entries[0..count], null);

        // Random filter mask per original entry index.
        var allow_mask: u8 = rng.int(u8);

        for (0..3) |_| {
            var dev_feats: [3][]const u8 = undefined;
            var df_len: usize = 0;
            for (feats) |f| {
                if (rng.boolean()) {
                    dev_feats[df_len] = f;
                    df_len += 1;
                }
            }
            const dev: dm.MatchProfile = .{
                .vendor = if (rng.uintLessThan(u8, 5) == 0) .unknown else vendors[rng.uintLessThan(usize, vendors.len)],
                .gpu_family = if (rng.uintLessThan(u8, 5) == 0) "" else fams[rng.uintLessThan(usize, fams.len)],
                .chip = if (rng.uintLessThan(u8, 4) == 0) "" else chips[rng.uintLessThan(usize, chips.len)],
                .memory_gb = if (rng.uintLessThan(u8, 4) == 0) null else mems[rng.uintLessThan(usize, mems.len)],
                .features = dev_feats[0..df_len],
            };

            var buf1: [names.len]usize = undefined;
            var buf2: [names.len]usize = undefined;
            const ch1 = try dm.chainBuf(sealed, &dev, null, &buf1);
            const ch2 = try dm.chainBuf(perm_sealed, &dev, null, &buf2);

            // Permutation invariance of chain and select.
            try std.testing.expectEqual(ch1.len, ch2.len);
            for (ch1, 0..) |idx, pos| {
                try std.testing.expectEqual(idx, perm[ch2[pos]]);
            }

            const w1 = dm.select(sealed, &dev);
            const w2 = dm.select(perm_sealed, &dev);
            if (ch1.len == 0) {
                try std.testing.expectEqual(@as(?usize, null), w1);
                try std.testing.expectEqual(@as(?usize, null), w2);
                for (active) |*e| try std.testing.expect(!dm.accepts(&dev, &e.target).matched);
            } else {
                try std.testing.expectEqual(ch1[ch1.len - 1], w1.?);
                try std.testing.expectEqual(w1.?, perm[w2.?]);

                // Every matching entry in the entire set MUST lie on `ch1`, and every entry on `ch1` MUST match.
                var match_count: usize = 0;
                for (active, 0..) |*e, idx| {
                    const ok = dm.accepts(&dev, &e.target).matched;
                    var in_chain = false;
                    for (ch1) |cidx| {
                        if (cidx == idx) in_chain = true;
                    }
                    try std.testing.expectEqual(in_chain, ok);
                    if (ok) match_count += 1;
                }
                try std.testing.expectEqual(ch1.len, match_count);

                // Root-to-winner parent links are contiguous.
                try std.testing.expectEqual(@as(?usize, null), sealed.parentOf(ch1[0]));
                for (1..ch1.len) |pos| {
                    try std.testing.expectEqual(@as(?usize, ch1[pos - 1]), sealed.parentOf(ch1[pos]));
                }
            }

            // selectFiltered returns the deepest allowed ancestor on ch1, permutation-invariant.
            const OrigFilter = struct {
                mask: u8,
                fn ok(ctx: @This(), idx: usize) bool {
                    return ((ctx.mask >> @intCast(idx)) & 1) != 0;
                }
            };
            const PermFilter = struct {
                mask: u8,
                map: []const usize,
                fn ok(ctx: @This(), idx: usize) bool {
                    return ((ctx.mask >> @intCast(ctx.map[idx])) & 1) != 0;
                }
            };
            const f1 = dm.selectFiltered(sealed, &dev, null, OrigFilter{ .mask = allow_mask }, OrigFilter.ok);
            const f2 = dm.selectFiltered(perm_sealed, &dev, null, PermFilter{ .mask = allow_mask, .map = perm[0..count] }, PermFilter.ok);
            var expected_f: ?usize = null;
            for (ch1) |idx| {
                if (((allow_mask >> @intCast(idx)) & 1) != 0) expected_f = idx;
            }
            try std.testing.expectEqual(expected_f, f1);
            if (expected_f) |ef| {
                try std.testing.expectEqual(ef, perm[f2.?]);
            } else {
                try std.testing.expectEqual(@as(?usize, null), f2);
            }
            allow_mask ^= 0x55;
        }
    }
}

// ── Shared C-ABI Last-Error Contract (Audit + Per-Export Tests) ─────────────

fn lastErrSlice() []const u8 {
    return std.mem.span(qd.c_abi.qs_device_last_error());
}

fn seedStaleError() void {
    qd.c_abi.Err.set("pre-seeded stale error");
}

test "c_abi: auditExports enforces cabi_error wrapper and infallible allowlist on every quickdevice export" {
    const report = try cabi_error.auditExports(std.testing.allocator, @embedFile("c_abi.zig"), .{
        .slot_ident = "Err",
        .getter_name = "qs_device_last_error",
        .expected_exports = &qd.c_abi.exported_symbols,
        .infallible_exports = &qd.c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    try std.testing.expectEqual(qd.c_abi.exported_symbols.len, report.export_count);
    try std.testing.expect(report.getter_found);
}

test "c_abi last_error: qs_device_last_error reads without clearing and isolates threads" {
    qd.c_abi.Err.clear();
    try std.testing.expectEqualStrings("", lastErrSlice());

    try std.testing.expect(qd.c_abi.qs_device_load_yaml(null, 0) == null);
    const first = lastErrSlice();
    try std.testing.expect(first.len > 0);
    // Repeated reads must never clear the error.
    try std.testing.expectEqualStrings(first, lastErrSlice());

    // A second thread's calls must not mutate or clear this thread's error.
    const Worker = struct {
        fn run() void {
            std.debug.assert(std.mem.span(qd.c_abi.qs_device_last_error()).len == 0);
            _ = qd.c_abi.qs_device_has_feature(null, null, 0);
            std.debug.assert(std.mem.span(qd.c_abi.qs_device_last_error()).len > 0);
            _ = qd.c_abi.qs_device_abi_version();
            std.debug.assert(std.mem.span(qd.c_abi.qs_device_last_error()).len == 0);
        }
    };
    const t = try std.Thread.spawn(.{}, Worker.run, .{});
    t.join();
    try std.testing.expectEqualStrings(first, lastErrSlice());
    qd.c_abi.Err.clear();
}

test "c_abi last_error: qs_device_abi_version clears stale error on entry" {
    seedStaleError();
    try std.testing.expectEqual(qd.c_abi.ABI_VERSION, qd.c_abi.qs_device_abi_version());
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_probe clears on success and qs_device_load_file + probeHost report missing overlay without setenv" {
    seedStaleError();
    const h = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_OVERLAY) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    try std.testing.expectEqualStrings("", lastErrSlice());

    // C ABI last-error failure path via `qs_device_load_file` on a missing path (zero setenv).
    seedStaleError();
    const missing = ".zig-cache/nonexistent-qd-probe-overlay.yaml";
    try std.testing.expect(qd.c_abi.qs_device_load_file(missing.ptr) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_load_file") != null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "read failed") != null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "NotFound") != null);

    // Explicit overlay and env overlay failure checks pass ProbeOptions directly (zero setenv).
    try std.testing.expectError(error.FileNotFound, qd.probeHost(std.testing.allocator, .{
        .query_metal = false,
        .overlays = null,
        .explicit_overlay_path = missing,
    }));
    try std.testing.expectError(error.FileNotFound, qd.probeHost(std.testing.allocator, .{
        .query_metal = false,
        .overlays = .{ .home = null, .env_file = missing },
    }));

    // Whitespace-padded QUICKDEVICE_FILE env overlay path is trimmed before opening (#740).
    var trim_tmp = std.testing.tmpDir(.{});
    defer trim_tmp.cleanup();
    try trim_tmp.dir.writeFile(std.testing.io, .{ .sub_path = "env_overlay.yaml", .data = "name: Trimmed Env Host\n" });
    const padded_overlay = try std.fmt.allocPrint(std.testing.allocator, "  .zig-cache/tmp/{s}/env_overlay.yaml \t\n", .{&trim_tmp.sub_path});
    defer std.testing.allocator.free(padded_overlay);
    var trimmed_prof = try qd.probeHost(std.testing.allocator, .{
        .query_metal = false,
        .overlays = .{ .home = null, .env_file = padded_overlay },
    });
    defer trimmed_prof.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("Trimmed Env Host", trimmed_prof.name);
    try std.testing.expect(trimmed_prof.provenance.name == .environment);
}

test "c_abi last_error: qs_device_load_yaml clears on success and sets error on every failure" {
    seedStaleError();
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expect(qd.c_abi.qs_device_load_yaml(null, 10) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_load_yaml") != null);

    try std.testing.expect(qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, 0) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty") != null);

    const bad = "schema_version: 999\n";
    try std.testing.expect(qd.c_abi.qs_device_load_yaml(bad.ptr, bad.len) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_load_yaml") != null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty") == null);
}

test "c_abi last_error: qs_device_load_file clears on success and sets error on every failure" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "good.yaml", .data = M5_ULTRA_YAML });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "bad.yaml", .data = "schema_version: 999\n" });

    const good_path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/good.yaml", .{&tmp.sub_path}, 0);
    defer a.free(good_path);
    const bad_path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/bad.yaml", .{&tmp.sub_path}, 0);
    defer a.free(bad_path);
    const missing_path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/missing.yaml", .{&tmp.sub_path}, 0);
    defer a.free(missing_path);

    seedStaleError();
    const h = qd.c_abi.qs_device_load_file(good_path.ptr) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free(h);
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expect(qd.c_abi.qs_device_load_file(null) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null path") != null);

    try std.testing.expect(qd.c_abi.qs_device_load_file("") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty path") != null);

    try std.testing.expect(qd.c_abi.qs_device_load_file(missing_path.ptr) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "read failed") != null);

    try std.testing.expect(qd.c_abi.qs_device_load_file(bad_path.ptr) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "parse failed") != null);
}

test "c_abi last_error: qs_device_free clears stale error on null and valid handles" {
    seedStaleError();
    qd.c_abi.qs_device_free(null);
    try std.testing.expectEqualStrings("", lastErrSlice());

    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    seedStaleError();
    qd.c_abi.qs_device_free(h);
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_to_yaml clears on success and sets error on null handle" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var out_len: usize = 123;
    seedStaleError();
    try std.testing.expect(qd.c_abi.qs_device_to_yaml(null, &out_len) == null);
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_to_yaml") != null);

    seedStaleError();
    const s = qd.c_abi.qs_device_to_yaml(h, &out_len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(s);
    try std.testing.expect(out_len > 0);
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_to_json clears on success and sets error on null handle" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var out_len: usize = 123;
    seedStaleError();
    try std.testing.expect(qd.c_abi.qs_device_to_json(null, &out_len) == null);
    try std.testing.expectEqual(@as(usize, 0), out_len);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_to_json") != null);

    seedStaleError();
    const s = qd.c_abi.qs_device_to_json(h, &out_len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(s);
    try std.testing.expect(out_len > 0);
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_free_string clears stale error on null and valid strings" {
    seedStaleError();
    qd.c_abi.qs_device_free_string(null);
    try std.testing.expectEqualStrings("", lastErrSlice());

    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    const s = qd.c_abi.qs_device_to_json(h, null) orelse return error.TestUnexpectedResult;
    seedStaleError();
    qd.c_abi.qs_device_free_string(s);
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_feature clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(null, "bf16", 4));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_feature") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(h, null, 4));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null feature") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(h, "bf16", 0));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty feature") != null);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(h, "bf16", 4));
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_feature(h, "nope", 4));
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_endpoint clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(null, "metal", 5));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_endpoint") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(h, null, 5));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null endpoint") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(h, "metal", 0));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty endpoint") != null);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(h, "metal", 5));
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h, "cuda", 4));
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_tag clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(null, "prod", 4));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_tag") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(h, null, 4));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null tag") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(h, "prod", 0));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty tag") != null);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_tag(h, "studio", 6));
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_tag(h, "missing-tag", 11));
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_get_summary clears on success and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var sum: qd.c_abi.QsDeviceSummary = .{};
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_summary(null, &sum));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null handle") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_summary(h, null));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null output") != null);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_summary(h, &sum));
    try std.testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_match_yaml clears on match/mismatch and sets error on failures" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    const match_yaml = "vendor: apple\n";
    const mismatch_yaml = "vendor: nvidia\n";
    var res: qd.c_abi.QsDeviceMatchResult = .{};
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(null, match_yaml.ptr, match_yaml.len, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null handle") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, null, 1, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null recipe") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, match_yaml.len, null));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null output") != null);

    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, 0, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty recipe") != null);

    const bad_recipe = "min_vram_gb: not-a-number\n";
    try std.testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_match_yaml(h, bad_recipe.ptr, bad_recipe.len, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_match_yaml") != null);

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, match_yaml.len, &res));
    try std.testing.expectEqual(@as(u8, 1), res.matched);
    try std.testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, mismatch_yaml.ptr, mismatch_yaml.len, &res));
    try std.testing.expectEqual(@as(u8, 0), res.matched);
    try std.testing.expectEqualStrings("", lastErrSlice());

    // YAML-class R03/R04/R08 through qs_device_match_yaml: inline `recipe:` flow map and scalar
    // are parse errors, `recipe: # comment` matches, inline `target: {...}` is a parse error with
    // the inline-target message.
    const flow_recipe = "recipe: {name: kid, fallback: apple-metal}\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_match_yaml(h, flow_recipe.ptr, flow_recipe.len, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_match_yaml") != null);

    const scalar_recipe = "recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_match_yaml(h, scalar_recipe.ptr, scalar_recipe.len, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_match_yaml") != null);

    const comment_recipe = "recipe: # comment\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n";
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, comment_recipe.ptr, comment_recipe.len, &res));
    try std.testing.expectEqual(@as(u8, 1), res.matched);
    try std.testing.expectEqualStrings("", lastErrSlice());

    const flow_target = "recipe:\n  schema: 2\ntarget: {vendor: apple, gpu_family: apple10}\n";
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_match_yaml(h, flow_target.ptr, flow_target.len, &res));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "inline target maps are not supported") != null);

    // #826 S1c B3: qs_device_match_yaml and qs_device_select_yaml enforce the same single
    // schema-2 grammar on identical bytes (refusing recipe.name, recipe.fallback, recipe.version,
    // top-level name/fallback/match/env/settings/overrides, target.fallback, and path-less
    // extends:, while matching and mismatching valid schema-2 recipes identically).
    const b3_refused_cases = [_]struct { doc: []const u8, err_tok: []const u8 }{
        .{ .doc = "recipe:\n  name: apple-metal\n  schema: 2\ntarget:\n  vendor: apple\n", .err_tok = "UnexpectedRecipeName" },
        .{ .doc = "recipe:\n  name: apple-metal\n  version: 1\n  fallback: root\ntarget:\n  vendor: apple\n", .err_tok = "UnexpectedRecipeName" },
        .{ .doc = "recipe:\n  schema: 2\n  fallback: root\ntarget:\n  vendor: apple\n", .err_tok = "UnknownRecipeKey" },
        .{ .doc = "recipe:\n  schema: 2\n  version: 1\ntarget:\n  vendor: apple\n", .err_tok = "UnknownRecipeKey" },
        .{ .doc = "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  fallback: root\n", .err_tok = "UnknownPredicateKey" },
        .{ .doc = "name: root\ntarget:\n  vendor: apple\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "fallback: root\ntarget:\n  vendor: apple\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "match:\n  vendor: apple\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "target:\n  vendor: apple\nenv:\n  FOO: bar\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "target:\n  vendor: apple\nsettings:\n  batch: 1\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "target:\n  vendor: apple\noverrides:\n  x: y\n", .err_tok = "UnknownRootKey" },
        .{ .doc = "recipe:\n  schema: 2\n  extends: root\ntarget:\n  vendor: apple\n", .err_tok = "ExtendsRequiresPath" },
    };
    for (b3_refused_cases) |tc| {
        seedStaleError();
        const m_rc = qd.c_abi.qs_device_match_yaml(h, tc.doc.ptr, tc.doc.len, &res);
        try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.parse_err)), m_rc);
        try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), tc.err_tok) != null);

        const s_docs = [_][*]const u8{tc.doc.ptr};
        const s_lens = [_]usize{tc.doc.len};
        var s_idx: usize = 0;
        var s_reason: ?[*:0]u8 = null;
        seedStaleError();
        const s_rc = qd.c_abi.qs_device_select_yaml(h, &s_docs, &s_lens, 1, &s_idx, &s_reason);
        defer if (s_reason != null) qd.c_abi.qs_device_free_string(s_reason);
        try std.testing.expectEqual(m_rc, s_rc);
        try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), tc.err_tok) != null);
    }

    // Pure target-spec with legacy `fallback:` is also refused by qs_device_match_yaml.
    const pure_target_fallback = "target:\n  vendor: apple\n  fallback: root\n";
    seedStaleError();
    try std.testing.expectEqual(
        @as(c_int, @backingInt(qd.c_abi.Status.parse_err)),
        qd.c_abi.qs_device_match_yaml(h, pure_target_fallback.ptr, pure_target_fallback.len, &res),
    );
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "UnknownPredicateKey") != null);

    // Valid schema-2 match and mismatch parity between qs_device_match_yaml and qs_device_select_yaml.
    const b3_parity_cases = [_]struct { doc: []const u8, expect_match: bool }{
        .{ .doc = "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  endpoint: metal\n", .expect_match = true },
        .{ .doc = "recipe:\n  schema: 2\ntarget:\n  vendor: nvidia\n  endpoint: cuda\n", .expect_match = false },
    };
    for (b3_parity_cases) |tc| {
        seedStaleError();
        try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, tc.doc.ptr, tc.doc.len, &res));
        try std.testing.expectEqual(@as(u8, if (tc.expect_match) 1 else 0), res.matched);

        const s_docs = [_][*]const u8{tc.doc.ptr};
        const s_lens = [_]usize{tc.doc.len};
        var s_idx: usize = 999;
        var s_reason: ?[*:0]u8 = null;
        seedStaleError();
        try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_select_yaml(h, &s_docs, &s_lens, 1, &s_idx, &s_reason));
        defer if (s_reason != null) qd.c_abi.qs_device_free_string(s_reason);
        if (tc.expect_match) {
            try std.testing.expectEqual(@as(usize, 0), s_idx);
            try std.testing.expect(s_reason == null);
        } else {
            try std.testing.expectEqual(std.math.maxInt(usize), s_idx);
            try std.testing.expect(s_reason != null);
        }
    }
}

test "c_abi last_error: qs_device_select_yaml clears on success and sets error on failures" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    const match_doc = "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n";
    const docs = [_][*]const u8{match_doc.ptr};
    const lens = [_]usize{match_doc.len};
    var idx: usize = 0;
    var reason: ?[*:0]u8 = null;

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_select_yaml(null, &docs, &lens, 1, &idx, &reason));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_select_yaml") != null);

    const bad_doc = "vendor: apple\n";
    const empty_docs = [_][*]const u8{bad_doc.ptr};
    const empty_lens = [_]usize{0};
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_select_yaml(h, &empty_docs, &empty_lens, 1, &idx, &reason));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_select_yaml") != null);

    const conflict_a = "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n";
    const conflict_b = "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n  arch: arm64\n";
    const cf_docs = [_][*]const u8{ conflict_a.ptr, conflict_b.ptr };
    const cf_lens = [_]usize{ conflict_a.len, conflict_b.len };
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_select_yaml(h, &cf_docs, &cf_lens, 2, &idx, &reason));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_select_yaml") != null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "AmbiguousOffChain") != null);
    try std.testing.expect(reason != null);
    qd.c_abi.qs_device_free_string(reason);
    reason = null;

    seedStaleError();
    try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_select_yaml(h, &docs, &lens, 1, &idx, &reason));
    try std.testing.expectEqual(@as(usize, 0), idx);
    try std.testing.expect(reason == null);
    try std.testing.expectEqualStrings("", lastErrSlice());

    // R08: an inline `target: {...}` map is refused with parse_err and the inline-target message.
    const flow_target = "recipe:\n  schema: 2\ntarget: {vendor: apple, gpu_family: apple10}\n";
    const ft_docs = [_][*]const u8{flow_target.ptr};
    const ft_lens = [_]usize{flow_target.len};
    seedStaleError();
    try std.testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_select_yaml(h, &ft_docs, &ft_lens, 1, &idx, &reason));
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "inline target maps are not supported") != null);
    try std.testing.expect(reason == null);
}

// ── Mapped row tests (#275 rev 3, M13-M21) ───────────────────────────────────

test "M13/M18: schema-2 recipe chain selects m5-ultra-512 on M5 Ultra 512 and apple-nax on apple10" {
    const a = std.testing.allocator;
    const dm = qd.devmatch;

    // Schema-2 fixture chain loaded through the single recipe owner `qd.loadRecipes`.
    // cwd is the repository root under `zig build` or `packages/quickdevice` under standalone build.
    const v2_dir = if (std.Io.Dir.cwd().statFile(std.testing.io, "packages/quickdevice/src/fixtures/recipes/metal/m5-ultra-512.yaml", .{})) |_|
        "packages/quickdevice/src/fixtures/recipes"
    else |_|
        "src/fixtures/recipes";
    var set = try qd.loadRecipes(a, std.testing.io, &.{v2_dir}, "serve", null);
    defer set.deinit(a);

    const idx_metal = set.sealed.findByName("metal/apple-metal").?;
    const idx_nax = set.sealed.findByName("metal/apple-nax").?;
    const idx_m5 = set.sealed.findByName("metal/m5-ultra-512").?;
    const idx_gfx1201 = set.sealed.findByName("rdna4/rdna4-gfx1201").?;

    // M5 Ultra 512 fixture: declared-only falls back to metal/apple-metal (#826); with probed Metal
    // provenance it selects metal/m5-ultra-512 (chain apple-metal -> apple-nax -> m5-ultra-512).
    var m5u = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple-m5-ultra-512.yaml"), null);
    defer m5u.deinit(a);
    try std.testing.expectEqual(@as(?usize, idx_metal), dm.select(set.sealed, &dm.MatchProfile.fromDeviceProfile(&m5u)));
    for (m5u.features_origins.items) |*o| o.* = .metal;
    const m5u_view = dm.MatchProfile.fromDeviceProfile(&m5u);
    try std.testing.expectEqual(@as(?usize, idx_m5), dm.select(set.sealed, &m5u_view));
    const m5u_chain = try dm.chain(a, set.sealed, &m5u_view);
    defer a.free(m5u_chain);
    try std.testing.expectEqualSlices(usize, &.{ idx_metal, idx_nax, idx_m5 }, m5u_chain);

    // Generic apple10: declared-only falls back to metal/apple-metal; with probed Metal -> metal/apple-nax.
    var apple10 = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple10.yaml"), null);
    defer apple10.deinit(a);
    try std.testing.expectEqual(@as(?usize, idx_metal), dm.select(set.sealed, &dm.MatchProfile.fromDeviceProfile(&apple10)));
    for (apple10.features_origins.items) |*o| o.* = .metal;
    const a10_view = dm.MatchProfile.fromDeviceProfile(&apple10);
    try std.testing.expectEqual(@as(?usize, idx_nax), dm.select(set.sealed, &a10_view));
    const a10_chain = try dm.chain(a, set.sealed, &a10_view);
    defer a.free(a10_chain);
    try std.testing.expectEqualSlices(usize, &.{ idx_metal, idx_nax }, a10_chain);

    // apple9 -> metal/apple-metal; gfx1201 -> rdna4/rdna4-gfx1201.
    var apple9 = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple9.yaml"), null);
    defer apple9.deinit(a);
    try std.testing.expectEqual(@as(?usize, idx_metal), dm.select(set.sealed, &dm.MatchProfile.fromDeviceProfile(&apple9)));
    var gfx = try qd.parseCompleteProfile(a, @embedFile("fixtures/gfx1201.yaml"), null);
    defer gfx.deinit(a);
    const gfx_view = dm.MatchProfile.fromDeviceProfile(&gfx);
    try std.testing.expectEqual(@as(?usize, idx_gfx1201), dm.select(set.sealed, &gfx_view));
    const gfx_chain = try dm.chain(a, set.sealed, &gfx_view);
    defer a.free(gfx_chain);
    try std.testing.expectEqualSlices(usize, &.{idx_gfx1201}, gfx_chain);

    // M13: two recipes that both accept the M5 Ultra without being on one chain are refused
    // at seal (naming both), whereas a fallback chain is accepted.
    const unedited_nax =
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_int8, nax_bf16]
        \\
    ;
    const unedited_m5 =
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\  gpu_cores: 80
        \\  required_features: [nax_int8, simdgroup_matrix]
        \\
    ;
    var u_nax = try dm.parseTargetYaml(a, unedited_nax);
    defer u_nax.deinit(a);
    var u_m5 = try dm.parseTargetYaml(a, unedited_m5);
    defer u_m5.deinit(a);
    var conflict: dm.SealConflict = undefined;
    try std.testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{ .name = "apple-nax", .fallback = null, .target = u_nax.target },
        .{ .name = "m5-ultra-512", .fallback = null, .target = u_m5.target },
    }, &conflict));
    try std.testing.expectEqualStrings("apple-nax", conflict.first_name);
    try std.testing.expectEqualStrings("m5-ultra-512", conflict.second_name);
}

test "M14/M15/M16: globs refused, exact endpoint misses sibling endpoint, seal refuses agreeing off-chain" {
    const a = std.testing.allocator;
    const dm = qd.devmatch;

    // M14: wildcard match-all / prefix recipes are refused at parse.
    for ([_][]const u8{
        "target:\n  device_id: \"*\"\n",
        "target:\n  chip: \"*\"\n",
        "target:\n  gpu_family: \"apple1?\"\n",
        "target:\n  required_features: [\"nax_*\"]\n",
        "target:\n  endpoint: default\n",
    }) |doc| {
        try std.testing.expectError(error.WildcardNotAllowed, dm.parseTargetYaml(a, doc));
    }

    // M15: two recipes pinning agreeing fields off-chain are refused naming both.
    var conflict: dm.SealConflict = undefined;
    try std.testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{ .name = "first", .target = .{ .vendor = .apple, .endpoint = "metal" } },
        .{ .name = "second", .target = .{ .vendor = .apple, .arch = .arm64 } },
    }, &conflict));
    try std.testing.expectEqualStrings("first", conflict.first_name);
    try std.testing.expectEqualStrings("second", conflict.second_name);

    // M16: endpoint `cpu` does not match the apple10 fixture (active endpoint is `metal`).
    var apple10 = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple10.yaml"), null);
    defer apple10.deinit(a);
    const view = dm.MatchProfile.fromDeviceProfile(&apple10);
    const cpu_target: dm.Target = .{ .endpoint = "cpu" };
    try std.testing.expect(!dm.accepts(&view, &cpu_target).matched);
    try std.testing.expect(dm.acceptsWithEndpoint(&view, "cpu", &cpu_target).matched);
    // Exact endpoint match: `metal4` is in the list but only `metal` (endpoints[0]) is active.
    try std.testing.expect(!dm.accepts(&view, &.{ .endpoint = "metal4" }).matched);
}

test "M13-M21 selection-rule parity: target-less recipe, naming rule, and capabilities refusal" {
    const a = std.testing.allocator;
    const dm = qd.devmatch;

    // #826 S1c: devmatch.parseTargetYaml is strictly target-only (refuses recipe:, name:,
    // fallback:, match:, env:, inline target: {...}); standalone target documents remain valid.
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "recipe:\n  schema: 2\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "recipe:\n  name: no-target\nenv:\n  TILE: \"16\"\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "env:\n  TILE: \"16\"\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "name: nroot\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "fallback: base\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "match:\n  vendor: apple\n"));
    try std.testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  vendor: apple\n  fallback: base\n"));
    try std.testing.expectError(error.MissingTarget, dm.parseTargetYaml(a, "target: {vendor: apple}\n"));

    var standalone = try dm.parseTargetYaml(a, "vendor: apple\nendpoint: metal\n");
    defer standalone.deinit(a);
    try std.testing.expectEqual(@as(?qd.Vendor, .apple), standalone.target.vendor);
    try std.testing.expectEqualStrings("metal", standalone.target.endpoint.?);

    var wrapped = try dm.parseTargetYaml(a, "target:\n  vendor: apple\n");
    defer wrapped.deinit(a);
    try std.testing.expectEqual(@as(?qd.Vendor, .apple), wrapped.target.vendor);

    // `capabilities:` is refused as a profile key by quickdevice and qpk alike.
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "schema_version: 1\nvendor: apple\ncapabilities: [nax_int8]\n", null));
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "schema_version: 1\nvendor: apple\ncapabilities: {nax_int8: true}\n", null));
    try std.testing.expectError(error.InvalidValue, qd.parseCompleteProfile(a, "schema_version: 1\nvendor: apple\ncapabilities:\n  nax_int8: true\n", null));

    // YAML-class R03/R04/R08/r03 through the single schema-2 owner `recipes.parseMatchYamlBuffer`:
    // inline `recipe:` flow map/scalar and inline `target: {...}` are refused; `recipe: # comment`
    // and 4-space indented schema-2 blocks are accepted; legacy `recipe.name` and `fallback` are refused.
    try std.testing.expectError(error.InvalidYaml, qd.recipes.parseMatchYamlBuffer(a, "recipe: {schema: 2}\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.InvalidYaml, qd.recipes.parseMatchYamlBuffer(a, "recipe: kid\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.MissingTargetSection, qd.recipes.parseMatchYamlBuffer(a, "recipe:\n  schema: 2\ntarget: {vendor: apple, gpu_family: apple10}\n"));
    try std.testing.expectError(error.UnexpectedRecipeName, qd.recipes.parseMatchYamlBuffer(a, "recipe:\n  name: kid\n  schema: 2\ntarget:\n  vendor: apple\n"));
    try std.testing.expectError(error.UnknownRecipeKey, qd.recipes.parseMatchYamlBuffer(a, "recipe:\n  schema: 2\n  fallback: root\ntarget:\n  vendor: apple\n"));
    var comment_recipe = try qd.recipes.parseMatchYamlBuffer(a, "recipe: # comment\n  schema: 2\ntarget:\n  vendor: apple\n");
    defer comment_recipe.deinit(a);
    try std.testing.expectEqual(@as(?qd.Vendor, .apple), comment_recipe.vendor);
    var four_space = try qd.recipes.parseMatchYamlBuffer(a,
        \\recipe:
        \\    schema: 2
        \\target:
        \\    vendor: apple
        \\
    );
    defer four_space.deinit(a);
    try std.testing.expectEqual(@as(?qd.Vendor, .apple), four_space.vendor);
}

test "M19/M08: shared exact-match language and vendor alias normalization" {
    const a = std.testing.allocator;
    _ = a;
    const dm = qd.devmatch;
    // M08: vendor `ati` normalizes to `amd` through Vendor.parse.
    const ati = qd.Vendor.parse("ati").?;
    try std.testing.expectEqual(qd.Vendor.amd, ati);
    const profile: dm.MatchProfile = .{ .vendor = ati, .gpu_family = "gfx1201" };
    try std.testing.expect(dm.accepts(&profile, &.{ .vendor = .amd }).matched);
    // M19: feature/tag/endpoint names are exact (no globs) in the single language.
    const dev: dm.MatchProfile = .{
        .features = &.{ "nax_int8", "nax_bf16" },
        .features_origins = &.{ .metal, .metal },
        .endpoints = &.{"metal"},
    };
    try std.testing.expect(dm.accepts(&dev, &.{ .features = &.{"nax_int8"} }).matched);
    try std.testing.expect(!dm.accepts(&dev, &.{ .features = &.{"nax_bf16_only"} }).matched);
}

test "golden (pre-fsopen): qs_device_load_file and loadOverlayFileIfExists round-trip regular and symlinked typed paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    try tmp.dir.writeFile(io, .{ .sub_path = "profile.yaml", .data = M5_ULTRA_YAML });
    const prof_path = try std.fmt.allocPrint(a, "{s}/profile.yaml", .{root});
    defer a.free(prof_path);
    const prof_path_z = try a.dupeSentinel(u8, prof_path, 0);
    defer a.free(prof_path_z);

    // Symlink to the profile (typed CLI/C-ABI paths follow symlinks).
    const link_path = try std.fmt.allocPrint(a, "{s}/profile-link.yaml", .{root});
    defer a.free(link_path);
    const link_path_z = try a.dupeSentinel(u8, link_path, 0);
    defer a.free(link_path_z);
    const c_sym = struct {
        extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_sym.symlink("profile.yaml", link_path_z.ptr));

    const h1 = qd.c_abi.qs_device_load_file(prof_path_z.ptr) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free(h1);
    const h2 = qd.c_abi.qs_device_load_file(link_path_z.ptr) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free(h2);

    var n1: usize = 0;
    const y1 = qd.c_abi.qs_device_to_yaml(h1, &n1) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(y1);
    var n2: usize = 0;
    const y2 = qd.c_abi.qs_device_to_yaml(h2, &n2) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(y2);
    try std.testing.expectEqualStrings(y1[0..n1], y2[0..n2]);
    try std.testing.expect(std.mem.indexOf(u8, y1[0..n1], "device_id: apple-m5-ultra-80c") != null);

    // Overlay load: regular returns overlay, missing returns null.
    try tmp.dir.writeFile(io, .{ .sub_path = "overlay.yaml", .data = "name: golden-ov\n" });
    const ov_path = try std.fmt.allocPrint(a, "{s}/overlay.yaml", .{root});
    defer a.free(ov_path);
    var ov = (try qd.probe.loadOverlayFileIfExists(a, ov_path)).?;
    defer ov.deinit(a);
    try std.testing.expectEqualStrings("golden-ov", ov.name.?);

    const missing_path = try std.fmt.allocPrint(a, "{s}/does-not-exist.yaml", .{root});
    defer a.free(missing_path);
    try std.testing.expect((try qd.probe.loadOverlayFileIfExists(a, missing_path)) == null);
}

test "fsopen (#368, #425, D01-D03): qs_device_load_file and loadOverlayFileIfExists refuse FIFO and cap+1 oversize" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    // 1. Over-cap profile (> 2 MiB) refused with TooLarge (no silent truncation).
    const big_prof = try a.alloc(u8, 2 * 1024 * 1024 + 32);
    defer a.free(big_prof);
    const hdr = "# ";
    @memcpy(big_prof[0..hdr.len], hdr);
    @memset(big_prof[hdr.len..], 'c');
    const suffix = "\nname: dropped-past-limit\n";
    @memcpy(big_prof[big_prof.len - suffix.len ..], suffix);
    try tmp.dir.writeFile(io, .{ .sub_path = "big_profile.yaml", .data = big_prof });
    const big_prof_path = try std.fmt.allocPrint(a, "{s}/big_profile.yaml", .{root});
    defer a.free(big_prof_path);
    const big_prof_z = try a.dupeSentinel(u8, big_prof_path, 0);
    defer a.free(big_prof_z);
    try std.testing.expect(qd.c_abi.qs_device_load_file(big_prof_z.ptr) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "TooLarge") != null);

    // 2. Over-cap overlay (> 1 MiB) refused with TooLarge (no silent truncation).
    const big_ov = try a.alloc(u8, 1024 * 1024 + 1);
    defer a.free(big_ov);
    @memcpy(big_ov[0..hdr.len], hdr);
    @memset(big_ov[hdr.len..], 'x');
    try tmp.dir.writeFile(io, .{ .sub_path = "big_overlay.yaml", .data = big_ov });
    const big_ov_path = try std.fmt.allocPrint(a, "{s}/big_overlay.yaml", .{root});
    defer a.free(big_ov_path);
    try std.testing.expectError(error.TooLarge, qd.probe.loadOverlayFileIfExists(a, big_ov_path));

    // 3. FIFO refused immediately without hanging in both qs_device_load_file and loadOverlayFileIfExists.
    const fifo_path = try std.fmt.allocPrint(a, "{s}/trap.yaml", .{root});
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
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

    try std.testing.expect(qd.c_abi.qs_device_load_file(fifo_z.ptr) == null);
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "NotRegular") != null);
    try std.testing.expectError(error.NotRegular, qd.probe.loadOverlayFileIfExists(a, fifo_path));
    wctx.done.store(true, .release);
    t.join();
    try std.testing.expect(!wctx.rescued.load(.acquire));
}

test "fsopen (Linux sysfs): probe.readSysfsAttr reads /sys/class/net/lo/address despite PAGE_SIZE st_size" {
    if (@import("builtin").os.tag != .linux) return;
    const a = std.testing.allocator;
    const raw = try qd.probe.readSysfsAttr(a, "/sys/class/net/lo/address");
    defer a.free(raw);
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    try std.testing.expectEqualStrings("00:00:00:00:00:00", trimmed);
}

test "YAML PR 2 (#532): quickdevice and devmatch decode \\b, \\f, and \\uXXXX via qsyaml and stay byte-stable across re-declare" {
    const a = std.testing.allocator;

    // 1. parseCompleteProfile decodes \b, \f, \uXXXX, \/ across scalar fields, lists, and override values.
    const doc =
        \\schema_version: 1
        \\name: "a\bb\fc\u00e9\/d"
        \\chip: "M5\u2603"
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: "apple10\b"
        \\endpoints: ["metal"]
        \\features: ["feat\u0041\b"]
        \\tags: ["t\f1"]
        \\overrides:
        \\  K1: "v\u00e9\f2"
        \\
    ;
    var p = try qd.parseCompleteProfile(a, doc, null);
    defer p.deinit(a);
    try std.testing.expectEqualStrings("a\x08b\x0cc\xc3\xa9/d", p.name);
    try std.testing.expectEqualStrings("M5\xe2\x98\x83", p.chip);
    try std.testing.expectEqualStrings("apple10\x08", p.gpu_family);
    try std.testing.expectEqualStrings("metal", p.endpoints[0]);
    try std.testing.expectEqualStrings("featA\x08", p.features[0]);
    try std.testing.expectEqualStrings("t\x0c1", p.tags[0]);
    try std.testing.expectEqualStrings("v\xc3\xa9\x0c2", p.getOverride("K1").?);

    // 2. Re-declare stability: serialize -> parse -> mutate unrelated tag -> serialize -> parse
    //    must never drift `a\bb` into `a\\bb`.
    const yaml1 = try qd.serializeYaml(a, &p);
    defer a.free(yaml1);
    try std.testing.expect(std.mem.indexOf(u8, yaml1, "name: \"a\\bb\\fc\xc3\xa9/d\"\n") != null);

    var p2 = try qd.parseCompleteProfile(a, yaml1, null);
    defer p2.deinit(a);
    try p2.addTag(a, "t9");
    const yaml2 = try qd.serializeYaml(a, &p2);
    defer a.free(yaml2);
    try std.testing.expect(std.mem.indexOf(u8, yaml2, "name: \"a\\bb\\fc\xc3\xa9/d\"\n") != null);

    var p3 = try qd.parseCompleteProfile(a, yaml2, null);
    defer p3.deinit(a);
    try std.testing.expectEqualStrings(p.name, p3.name);
    try std.testing.expectEqualStrings(p.chip, p3.chip);
    try std.testing.expectEqualStrings(p.gpu_family, p3.gpu_family);
    try std.testing.expectEqualStrings("v\xc3\xa9\x0c2", p3.getOverride("K1").?);
    try std.testing.expect(p3.hasTag("t9"));

    // 3. Exhaustive single-byte representable round-trip through serializeYaml -> parseCompleteProfile.
    for (0..128) |bv| {
        const b: u8 = @intCast(bv);
        const ok = (b >= 0x20 and b <= 0x7E) or b == '\t' or b == '\n' or b == '\r' or b == 0x08 or b == 0x0C;
        const val = [_]u8{ 'x', b, 'y' };
        var probe_p: qd.DeviceProfile = .{};
        defer probe_p.deinit(a);
        try probe_p.setField(a, .name, &val, .declared);
        if (ok) {
            const emitted = try qd.serializeYaml(a, &probe_p);
            defer a.free(emitted);
            var parsed = try qd.parseCompleteProfile(a, emitted, null);
            defer parsed.deinit(a);
            try std.testing.expectEqualStrings(&val, parsed.name);
        } else {
            try std.testing.expectError(error.UnrepresentableScalar, qd.serializeYaml(a, &probe_p));
        }
    }

    // 4. devmatch.parseTargetYaml uses qsyaml.parse: decodes \b, \f, \uXXXX and refuses forbidden escapes.
    var pt = try qd.devmatch.parseTargetYaml(a,
        \\target:
        \\  chip: "M5\f\u00e9\b"
        \\  required_features: ["feat\b1"]
        \\
    );
    defer pt.deinit(a);
    try std.testing.expectEqualStrings("M5\x0c\xc3\xa9\x08", pt.target.chip.?);
    try std.testing.expectEqualStrings("feat\x081", pt.target.features[0]);
    try std.testing.expectError(error.InvalidYaml, qd.devmatch.parseTargetYaml(a, "target:\n  chip: \"a\\u0001b\"\n"));

    // 5. C ABI qs_device_load_yaml + qs_device_to_yaml preserve \b, \f, and \uXXXX cleanly.
    const h = qd.c_abi.qs_device_load_yaml(doc.ptr, doc.len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free(h);
    var out_len: usize = 0;
    const emitted_c = qd.c_abi.qs_device_to_yaml(h, &out_len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(emitted_c);
    try std.testing.expectEqualStrings(yaml1, emitted_c[0..out_len]);
}

test "YAML PR 2 (#530): serializeYaml refuses unrepresentable scalars across every field" {
    const a = std.testing.allocator;
    const bad_values = [_][]const u8{
        "a\x00b",
        "a\x01b",
        "a\x0bb",
        "a\x7fb",
        "a\xffb",
        "a\xc2\x85b",
        "a\xe2\x80\xa8b",
        "a\xef\xbb\xbfb",
    };
    for (bad_values) |bad| {
        // name
        {
            var p: qd.DeviceProfile = .{};
            defer p.deinit(a);
            try p.setField(a, .name, bad, .declared);
            try std.testing.expectError(error.UnrepresentableScalar, qd.serializeYaml(a, &p));
        }
        // feature list element
        {
            var p: qd.DeviceProfile = .{};
            defer p.deinit(a);
            try p.addFeature(a, bad);
            try std.testing.expectError(error.UnrepresentableScalar, qd.serializeYaml(a, &p));
        }
        // override key and override value
        {
            var p: qd.DeviceProfile = .{};
            defer p.deinit(a);
            try p.setOverride(a, bad, "ok");
            try std.testing.expectError(error.UnrepresentableScalar, qd.serializeYaml(a, &p));
        }
        {
            var p: qd.DeviceProfile = .{};
            defer p.deinit(a);
            try p.setOverride(a, "OK_KEY", bad);
            try std.testing.expectError(error.UnrepresentableScalar, qd.serializeYaml(a, &p));
        }
    }
}

test "YAML PR 2 (#377, #424): quickdevice rejects escaped-trailing unterminated quotes, inner quotes, raw controls, and nested overrides blocks via qsyaml" {
    const a = std.testing.allocator;

    // #377: unterminated double- and single-quoted scalars ending in an escaped quote.
    try std.testing.expectError(
        error.UnterminatedString,
        qd.parseCompleteProfile(a, "schema_version: 1\nname: \"abc\\\"\ndevice_id: x\n", null),
    );
    try std.testing.expectError(
        error.UnterminatedString,
        qd.parseCompleteProfile(a, "schema_version: 1\nname: 'abc''\ndevice_id: x\n", null),
    );

    // #424: nested map or over-indented line under overrides: must be refused (never flattened).
    try std.testing.expectError(
        error.InvalidValue,
        qd.parseOverlayYaml(a, "name: x\noverrides:\n  k:\n    nested: v\n"),
    );
    try std.testing.expectError(
        error.InvalidYaml,
        qd.parseOverlayYaml(a, "overrides:\n  k: v\n    k2: v2\n"),
    );

    // #424: inner unescaped quotes and raw forbidden bytes inside quoted scalars refused.
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, "name: \"a\"b\"\n", null));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, "name: 'a'b'\n", null));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, "name: \"a\x00b\"\n", null));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, "name: \"a\x01b\"\n", null));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, "name: \"a\xffb\"\n", null));
}

test "YAML PR 2 (#532): decoded scalar starting with quote and containing backslash is never double-unquoted" {
    const a = std.testing.allocator;
    const expected = [_]u8{ '"', 'q', '\\', 'x', '"' };
    const profile_yaml =
        \\schema_version: 1
        \\name: "\"q\\x\""
        \\
    ;

    // 1. parseOverlayYaml
    var ov = try qd.parseOverlayYaml(a, profile_yaml);
    defer ov.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected, ov.name.?);

    // 2. parseCompleteProfile -> serializeYaml -> parseCompleteProfile round-trip
    var p = try qd.parseCompleteProfile(a, profile_yaml, null);
    defer p.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected, p.name);

    const emitted = try qd.serializeYaml(a, &p);
    defer a.free(emitted);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "name: \"\\\"q\\\\x\\\"\"\n") != null);

    var p2 = try qd.parseCompleteProfile(a, emitted, null);
    defer p2.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected, p2.name);

    // 3. devmatch.parseTargetYaml on a string field
    const target_yaml =
        \\target:
        \\  chip: "\"q\\x\""
        \\
    ;
    var pt = try qd.devmatch.parseTargetYaml(a, target_yaml);
    defer pt.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected, pt.target.chip.?);
}

test "YAML PR 2 (#617 F1): refuse device: wrapper with siblings and unread map/list sections" {
    const a = std.testing.allocator;

    // L1 repro 1: `device:` wrapper combined with sibling root keys must fail closed (InvalidYaml).
    const p_wrapper_sibling =
        \\device:
        \\  name: wrapped
        \\  chip: M5
        \\schema_version: 1
        \\device_id: did
        \\endpoints: [metal]
        \\
    ;
    try std.testing.expectError(error.InvalidYaml, qd.parseOverlayYaml(a, p_wrapper_sibling));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, p_wrapper_sibling, null));

    // L1 repro 2: nested `gpu:`, `memory:`, `host:` sections must fail closed instead of dropping fields.
    const p_sections =
        \\schema_version: 1
        \\name: sec
        \\gpu:
        \\  vendor: apple
        \\  family: apple10
        \\  cores: 40
        \\memory:
        \\  total_gb: 128
        \\host:
        \\  chip: HostChip
        \\
    ;
    try std.testing.expectError(error.InvalidYaml, qd.parseOverlayYaml(a, p_sections));
    try std.testing.expectError(error.InvalidYaml, qd.parseCompleteProfile(a, p_sections, null));

    // Unread root list key and nested `device:` inside `device:` must also fail closed.
    try std.testing.expectError(error.InvalidYaml, qd.parseOverlayYaml(a, "schema_version: 1\nextra_list: [a, b]\n"));
    try std.testing.expectError(error.InvalidYaml, qd.parseOverlayYaml(a, "device:\n  device:\n    name: nested\n"));

    // #620 r3: overlay mode keeps strict plain-null refusal while complete profile mode accepts
    // `overrides: null` and `features: null`; DuplicateKey reports the exact duplicated key without UAF.
    try std.testing.expectError(error.InvalidYaml, qd.parseOverlayYaml(a, "overrides: null\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "features: null\n"));
    var complete_null = try qd.parseCompleteProfile(a, "device_id: ok\nendpoints: [metal]\nfeatures: null\noverrides: null\n", null);
    defer complete_null.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), complete_null.features.len);
    try std.testing.expectEqual(@as(usize, 0), complete_null.overrides.len);

    var dup_diag: qd.ProfileDiagnostic = .{};
    try std.testing.expectError(
        error.InvalidValue,
        qd.parseCompleteProfile(a, "device_id: a\nchip: m5\nchip: m5\n", &dup_diag),
    );
    try std.testing.expectEqualStrings("chip", dup_diag.key());

    var dup_flow_diag: qd.ProfileDiagnostic = .{};
    try std.testing.expectError(
        error.InvalidValue,
        qd.parseCompleteProfile(a, "device_id: a\noverrides: {k1: v1, k1: v2}\n", &dup_flow_diag),
    );
    try std.testing.expectEqualStrings("k1", dup_flow_diag.key());
}

test "quickdevice #340 / #858: applyMetalProbe derives NAX/metal4/bf16 via capability.zig (.derived) and observeHostNax uses capability.naxEligible" {
    const a = std.testing.allocator;

    // 1. Declared-only apple10 YAML fixture has declared features, NOT hardware provenance.
    var declared = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple10.yaml"), null);
    defer declared.deinit(a);
    try std.testing.expect(declared.hasFeature("metal4"));
    try std.testing.expect(declared.hasFeature("nax_int8"));
    try std.testing.expect(declared.hasFeature("nax_bf16"));
    try std.testing.expectEqual(qd.profile.Origin.declared, declared.featureOrigin("metal4").?);
    try std.testing.expectEqual(qd.profile.Origin.declared, declared.featureOrigin("nax_int8").?);

    // 2. M5 (gen 17, Apple10) on macOS 26.2+ derives metal4, nax_int8, nax_bf16, bf16 with .derived origin.
    var obs_m5_262: qd.QdObservation = .{
        .has_unified_memory = 1,
        .os_major = 26,
        .os_minor = 2,
        .os_patch = 0,
        .supports_apple7 = 1,
        .supports_apple8 = 1,
        .supports_apple9 = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
        .os_at_least_macos_27 = 0,
    };
    obs_m5_262.setName("Apple M5");
    obs_m5_262.setArchName("applegpu_g17g");
    var observed: qd.DeviceProfile = .{};
    defer observed.deinit(a);
    try qd.probe.applyMetalProbe(a, &observed, obs_m5_262);
    try std.testing.expect(observed.provenance.gpu_family == .metal);
    try std.testing.expectEqualStrings("apple10", observed.gpu_family);
    try std.testing.expectEqualStrings("Metal 4.0", observed.driver_version);
    try std.testing.expect(observed.provenance.driver_version == .derived);
    try std.testing.expect(observed.hasFeature("metal4"));
    try std.testing.expect(observed.hasFeature("nax_int8"));
    try std.testing.expect(observed.hasFeature("nax_bf16"));
    try std.testing.expect(observed.hasFeature("bf16"));
    try std.testing.expectEqual(qd.profile.Origin.derived, observed.featureOrigin("metal4").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, observed.featureOrigin("nax_int8").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, observed.featureOrigin("nax_bf16").?);
    try std.testing.expectEqual(qd.profile.Origin.derived, observed.featureOrigin("bf16").?);
    try std.testing.expect(qd.observeNaxFromObservation(obs_m5_262));

    // 3. M5 (gen 17, Apple10) on macOS 26.1 has metal4 + bf16, but NO NAX (kills legacy Metal 4 && Apple10 rule).
    var obs_m5_261 = obs_m5_262;
    obs_m5_261.os_minor = 1;
    obs_m5_261.os_at_least_macos_26_2 = 0;
    var observed_261: qd.DeviceProfile = .{};
    defer observed_261.deinit(a);
    try qd.probe.applyMetalProbe(a, &observed_261, obs_m5_261);
    try std.testing.expect(observed_261.hasFeature("metal4"));
    try std.testing.expect(observed_261.hasFeature("bf16"));
    try std.testing.expect(!observed_261.hasFeature("nax_int8"));
    try std.testing.expect(!observed_261.hasFeature("nax_bf16"));
    try std.testing.expect(!qd.observeNaxFromObservation(obs_m5_261));

    // 4. M4 (Apple9) on macOS 26.2+ has metal4 + bf16, NO NAX; spoofed overlay stays .user, not .derived/.metal.
    var obs_m4: qd.QdObservation = .{
        .has_unified_memory = 1,
        .os_major = 26,
        .os_minor = 2,
        .os_patch = 0,
        .supports_apple7 = 1,
        .supports_apple8 = 1,
        .supports_apple9 = 1,
        .supports_apple10 = 0,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
        .os_at_least_macos_27 = 0,
    };
    obs_m4.setName("Apple M4");
    obs_m4.setArchName("applegpu_g16g");
    var non_nax: qd.DeviceProfile = .{};
    defer non_nax.deinit(a);
    try qd.probe.applyMetalProbe(a, &non_nax, obs_m4);
    try std.testing.expect(!non_nax.hasFeature("nax_int8"));
    try std.testing.expect(!qd.observeNaxFromObservation(obs_m4));
    var spoof_ov = try qd.parseOverlayYaml(a,
        \\gpu_family: apple10
        \\add_features: [metal4, nax_int8, nax_bf16]
        \\
    );
    defer spoof_ov.deinit(a);
    var merged = try qd.yaml.mergeFrom(a, &non_nax, &spoof_ov, .user);
    defer merged.deinit(a);
    // #826: overlays may never add an attested feature (`metal4`, `nax_int8`, `nax_bf16`).
    try std.testing.expect(!merged.hasFeature("nax_int8"));
    try std.testing.expect(!merged.hasProbedFeature("nax_int8"));

    // 5. `qd.observeHostNax` keeps the bool-only gate signature (headless comptime check).
    const observer_fn: *const fn (std.mem.Allocator) anyerror!bool = qd.observeHostNax;
    _ = observer_fn;
}

test "#415 (Test 1): round-trip presence over every field in Provenance" {
    const a = std.testing.allocator;

    // 1a. Missing: an empty profile serializes only schema_version (no missing keys emitted)
    //     and parsed back keeps every Provenance field missing.
    {
        var empty: qd.DeviceProfile = .{};
        defer empty.deinit(a);
        const y = try qd.serializeYaml(a, &empty);
        defer a.free(y);
        try std.testing.expectEqualStrings("schema_version: 1\n", y);
        inline for (std.enums.values(qd.ScalarField)) |f| {
            try std.testing.expect(std.mem.indexOf(u8, y, @tagName(f) ++ ":") == null);
        }
        var rt = try qd.parseCompleteProfile(a, y, null);
        defer rt.deinit(a);
        inline for (std.enums.values(qd.ScalarField)) |f| {
            try std.testing.expectEqual(qd.profile.Origin.missing, rt.getOrigin(f));
        }
    }

    // 1b. Real value: setting each field to a real value with .declared provenance round-trips as .declared.
    inline for (std.enums.values(qd.ScalarField)) |f| {
        const FT = qd.profile.ScalarFieldType(f);
        if (FT == bool) {
            for ([_]bool{ false, true }) |bval| {
                var p: qd.DeviceProfile = .{};
                defer p.deinit(a);
                try p.setField(a, f, bval, .declared);
                const y = try qd.serializeYaml(a, &p);
                defer a.free(y);
                var rt = try qd.parseCompleteProfile(a, y, null);
                defer rt.deinit(a);
                try std.testing.expectEqual(qd.profile.Origin.declared, rt.getOrigin(f));
                try std.testing.expectEqual(bval, rt.getField(f));
            }
        } else {
            var p: qd.DeviceProfile = .{};
            defer p.deinit(a);
            if (FT == []const u8) {
                try p.setField(a, f, "real-value", .declared);
            } else if (f == .page_size) {
                try p.setField(a, f, 4096, .declared);
            } else if (FT == u32 or FT == u64) {
                try p.setField(a, f, 42, .declared);
            } else if (FT == qd.Vendor) {
                try p.setField(a, f, .apple, .declared);
            } else if (FT == qd.Arch) {
                try p.setField(a, f, .arm64, .declared);
            } else if (FT == qd.Os) {
                try p.setField(a, f, .macos, .declared);
            } else {
                @compileError("unexpected Provenance field type");
            }
            const y = try qd.serializeYaml(a, &p);
            defer a.free(y);
            var rt = try qd.parseCompleteProfile(a, y, null);
            defer rt.deinit(a);
            try std.testing.expectEqual(qd.profile.Origin.declared, rt.getOrigin(f));
            // #2021: an overlay reads every key that quickdevice writes.
            const empty_base: qd.DeviceProfile = .{ .standalone = true };
            var from_overlay = try qd.yaml.mergeDeclaredYaml(a, &empty_base, y);
            defer from_overlay.deinit(a);
            try std.testing.expectEqual(qd.profile.Origin.declared, from_overlay.getOrigin(f));
        }
    }

    // 1c. Unset values in YAML ("", "unknown", "UNKNOWN", 0, unknown enum) parse back as missing and stay missing.
    inline for (std.enums.values(qd.ScalarField)) |f| {
        const fname = @tagName(f);
        const FT = qd.profile.ScalarFieldType(f);
        const unset_lines: []const []const u8 = if (FT == []const u8)
            &.{ "schema_version: 1\n" ++ fname ++ ": \"\"\n", "schema_version: 1\n" ++ fname ++ ": unknown\n", "schema_version: 1\n" ++ fname ++ ": UNKNOWN\n" }
        else if (FT == u32 or FT == u64)
            &.{"schema_version: 1\n" ++ fname ++ ": 0\n"}
        else if (FT == qd.Vendor or FT == qd.Arch or FT == qd.Os)
            &.{"schema_version: 1\n" ++ fname ++ ": unknown\n"}
        else
            &.{};
        for (unset_lines) |doc| {
            var p = try qd.parseCompleteProfile(a, doc, null);
            defer p.deinit(a);
            try std.testing.expectEqual(qd.profile.Origin.missing, p.getOrigin(f));
            const y = try qd.serializeYaml(a, &p);
            defer a.free(y);
            var rt = try qd.parseCompleteProfile(a, y, null);
            defer rt.deinit(a);
            try std.testing.expectEqual(qd.profile.Origin.missing, rt.getOrigin(f));
        }
    }
}

test "#415 (Test 2): old-format file with unset fields as .user overlay preserves probed base" {
    const a = std.testing.allocator;
    var base: qd.DeviceProfile = .{};
    defer base.deinit(a);
    base.source = .host;
    base.name = try qd.profile.dupStr(a, "Probed Host");
    base.provenance.name = .host;
    base.device_id = try qd.profile.dupStr(a, "probed-host");
    base.provenance.device_id = .host;
    base.chip = try qd.profile.dupStr(a, "Apple M5 Max");
    base.provenance.chip = .host;
    base.vendor = .apple;
    base.provenance.vendor = .host;
    base.arch = .arm64;
    base.provenance.arch = .host;
    base.os = .macos;
    base.provenance.os = .host;
    base.gpu_cores = 40;
    base.provenance.gpu_cores = .host;
    base.vram_gb = 128;
    base.provenance.vram_gb = .host;
    base.os_version = try qd.profile.dupStr(a, "26.2");
    base.provenance.os_version = .host;
    try base.addEndpoint(a, "metal");
    try base.addEndpoint(a, "cpu");
    try base.addFeature(a, "bf16");
    try base.addTag(a, "prod");

    const old_file =
        \\schema_version: 1
        \\chip: ""
        \\gpu_cores: 0
        \\vram_gb: 0
        \\vendor: unknown
        \\os_version: ""
        \\runtime_abi: ""
        \\endpoints: []
        \\features: []
        \\tags: []
        \\overrides: {}
        \\
    ;
    var ov = try qd.parseOverlayYaml(a, old_file);
    defer ov.deinit(a);
    var merged = try qd.yaml.mergeFrom(a, &base, &ov, .user);
    defer merged.deinit(a);

    try std.testing.expectEqualStrings("Apple M5 Max", merged.chip);
    try std.testing.expectEqual(qd.profile.Origin.host, merged.provenance.chip);
    try std.testing.expectEqual(@as(u32, 40), merged.gpu_cores);
    try std.testing.expectEqual(qd.profile.Origin.host, merged.provenance.gpu_cores);
    try std.testing.expectEqual(@as(u32, 128), merged.vram_gb);
    try std.testing.expectEqual(qd.Vendor.apple, merged.vendor);
    try std.testing.expectEqual(qd.profile.Origin.host, merged.provenance.vendor);
    try std.testing.expectEqualStrings("26.2", merged.os_version);
    try std.testing.expect(merged.hasEndpoint("metal"));
    try std.testing.expect(merged.hasEndpoint("cpu"));
    try std.testing.expect(merged.hasFeature("bf16"));
    try std.testing.expect(merged.hasTag("prod"));
}

test "#415 (Test 3): applyMetalProbe stamps vendor provenance as .metal" {
    const a = std.testing.allocator;
    var metal: qd.DeviceProfile = .{};
    defer metal.deinit(a);
    var obs: qd.QdObservation = .{
        .supports_apple10 = 1,
        .has_unified_memory = 1,
    };
    obs.setName("Apple M5 Max");
    try qd.probe.applyMetalProbe(a, &metal, obs);
    try std.testing.expectEqual(qd.Vendor.apple, metal.vendor);
    try std.testing.expectEqual(qd.profile.Origin.metal, metal.provenance.vendor);
}

test "#415 (Test 4): serializeYaml omits missing os_version/driver_version/runtime_abi so provenance stays missing" {
    const a = std.testing.allocator;
    const raw =
        \\schema_version: 1
        \\name: Test Host
        \\device_id: test-host
        \\chip: Test Chip
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple10
        \\endpoints: [metal]
        \\gpu_cores: 40
        \\cpu_cores: 16
        \\vram_gb: 128
        \\unified_memory: true
        \\memory_bandwidth_gbs: 546
        \\shared_mem_kb: 32
        \\max_threads_per_group: 1024
        \\features: [metal4]
        \\tags: []
        \\overrides: {}
        \\
    ;
    var p = try qd.parseCompleteProfile(a, raw, null);
    defer p.deinit(a);
    try std.testing.expectEqual(qd.profile.Origin.missing, p.provenance.os_version);
    try std.testing.expectEqual(qd.profile.Origin.missing, p.provenance.driver_version);
    try std.testing.expectEqual(qd.profile.Origin.missing, p.provenance.runtime_abi);

    const emitted = try qd.serializeYaml(a, &p);
    defer a.free(emitted);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "os_version:") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "driver_version:") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "runtime_abi:") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "tags:") == null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "overrides:") == null);

    var p2 = try qd.parseCompleteProfile(a, emitted, null);
    defer p2.deinit(a);
    try std.testing.expectEqual(qd.profile.Origin.missing, p2.provenance.os_version);
    try std.testing.expectEqual(qd.profile.Origin.missing, p2.provenance.driver_version);
    try std.testing.expectEqual(qd.profile.Origin.missing, p2.provenance.runtime_abi);

    // D2: an explicit empty string in YAML reads back as absent (.missing) and is omitted on write.
    const raw_empty = raw ++ "os_version: \"\"\n";
    var p3 = try qd.parseCompleteProfile(a, raw_empty, null);
    defer p3.deinit(a);
    try std.testing.expectEqual(qd.profile.Origin.missing, p3.provenance.os_version);
    const emitted3 = try qd.serializeYaml(a, &p3);
    defer a.free(emitted3);
    try std.testing.expect(std.mem.indexOf(u8, emitted3, "os_version:") == null);
}

test "#415 (Guard Test 6): applyDeclareFlags stamps .declared provenance and refuses unset flag values (D5)" {
    const a = std.testing.allocator;
    var p: qd.DeviceProfile = .{};
    defer p.deinit(a);
    try qd.applyDeclareFlags(&p, a, .{
        .gpu_cores = 8,
        .vram_gb = 64,
        .chip = "Apple M5",
    }, null);
    try std.testing.expectEqual(@as(u32, 8), p.gpu_cores);
    try std.testing.expectEqual(qd.profile.Origin.declared, p.provenance.gpu_cores);
    try std.testing.expectEqual(@as(u32, 64), p.vram_gb);
    try std.testing.expectEqual(qd.profile.Origin.declared, p.provenance.vram_gb);
    try std.testing.expectEqualStrings("Apple M5", p.chip);
    try std.testing.expectEqual(qd.profile.Origin.declared, p.provenance.chip);

    // Every scalar flag with an unset value must be refused and name the offending flag.
    const bad_cases = [_]struct { flags: qd.DeclareFlags, want_flag: []const u8 }{
        .{ .flags = .{ .gpu_cores = 0 }, .want_flag = "--gpu-cores" },
        .{ .flags = .{ .vram_gb = 0 }, .want_flag = "--vram-gb" },
        .{ .flags = .{ .chip = "" }, .want_flag = "--chip" },
        .{ .flags = .{ .chip = "unknown" }, .want_flag = "--chip" },
        .{ .flags = .{ .name = "" }, .want_flag = "--name" },
        .{ .flags = .{ .device_id = "UNKNOWN" }, .want_flag = "--device-id" },
        .{ .flags = .{ .gpu_family = "" }, .want_flag = "--gpu-family" },
    };
    for (bad_cases) |tc| {
        var bad_flag: []const u8 = "";
        try std.testing.expectError(error.UnsetFlagValue, qd.applyDeclareFlags(&p, a, tc.flags, &bad_flag));
        try std.testing.expectEqualStrings(tc.want_flag, bad_flag);
    }
    // #2090: an override key that is empty, blank or not a C identifier is refused, not dropped or trimmed.
    for ([_][]const u8{ "=1", " =1", "\t=1", " TILE=1", "TILE =1", "1TILE=1" }) |raw| {
        var bad_flag: []const u8 = "";
        try std.testing.expectError(error.InvalidOverrideKey, qd.applyDeclareFlags(&p, a, .{ .overrides = &.{raw} }, &bad_flag));
        try std.testing.expectEqualStrings(raw[0..std.mem.indexOfScalar(u8, raw, '=').?], bad_flag);
    }
    // Refused calls leave the profile untouched and consistent.
    try std.testing.expectEqual(@as(u32, 8), p.gpu_cores);
    try std.testing.expectEqualStrings("Apple M5", p.chip);
    try std.testing.expectEqual(@as(usize, 0), p.overrides.len);
    try p.checkPresence();
}

test "#415 (Guard Test 7): checkPresence and serializeYaml refuse inconsistent literals in both directions" {
    const a = std.testing.allocator;

    // Direction 1: non-unset value with .missing provenance.
    {
        const bad_count: qd.DeviceProfile = .{ .gpu_cores = 16 };
        try std.testing.expectError(error.InconsistentProfile, bad_count.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_count));
    }
    {
        const bad_str: qd.DeviceProfile = .{ .chip = "Apple M5" };
        try std.testing.expectError(error.InconsistentProfile, bad_str.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_str));
    }
    {
        const bad_non_canonical: qd.DeviceProfile = .{ .device_id = "unknown" };
        try std.testing.expectError(error.InconsistentProfile, bad_non_canonical.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_non_canonical));
    }
    {
        const bad_enum: qd.DeviceProfile = .{ .vendor = .apple };
        try std.testing.expectError(error.InconsistentProfile, bad_enum.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_enum));
    }
    {
        const bad_bool: qd.DeviceProfile = .{ .unified_memory = true };
        try std.testing.expectError(error.InconsistentProfile, bad_bool.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_bool));
    }

    // Direction 2: non-missing provenance with unset value.
    {
        var bad_count: qd.DeviceProfile = .{};
        bad_count.provenance.gpu_cores = .declared;
        try std.testing.expectError(error.InconsistentProfile, bad_count.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_count));
    }
    {
        var bad_str: qd.DeviceProfile = .{};
        bad_str.provenance.os_version = .declared;
        try std.testing.expectError(error.InconsistentProfile, bad_str.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_str));
    }
    {
        var bad_unknown_str: qd.DeviceProfile = .{ .device_id = "unknown" };
        bad_unknown_str.provenance.device_id = .derived;
        try std.testing.expectError(error.InconsistentProfile, bad_unknown_str.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_unknown_str));
    }
    {
        var bad_enum: qd.DeviceProfile = .{};
        bad_enum.provenance.vendor = .host;
        try std.testing.expectError(error.InconsistentProfile, bad_enum.checkPresence());
        try std.testing.expectError(error.InconsistentProfile, qd.serializeYaml(a, &bad_enum));
    }

    // C ABI qs_device_to_yaml maps InconsistentProfile to InvalidArg (not OutOfMemory).
    {
        var h: qd.c_abi.QsDeviceHandle = .{ .profile = .{ .gpu_cores = 8 } };
        var out_len: usize = 99;
        try std.testing.expect(qd.c_abi.qs_device_to_yaml(&h, &out_len) == null);
        try std.testing.expectEqual(@as(usize, 0), out_len);
        const err_msg = std.mem.span(qd.c_abi.qs_device_last_error());
        try std.testing.expect(std.mem.indexOf(u8, err_msg, "InconsistentProfile") != null);
    }
}

test "#415 (Guard Test 9): probeHost without metal or overlays satisfies checkPresence cleanly" {
    const a = std.testing.allocator;
    var host = try qd.probeHost(a, .{ .query_metal = false, .overlays = null });
    defer host.deinit(a);
    try host.checkPresence();
    const y = try qd.serializeYaml(a, &host);
    defer a.free(y);
    var rt = try qd.parseCompleteProfile(a, y, null);
    defer rt.deinit(a);
    try rt.checkPresence();
    inline for (std.enums.values(qd.ScalarField)) |f| {
        try std.testing.expectEqual(host.present(f), rt.present(f));
    }
}

test "#826 S1: multi-device probe, simpledrm exclusion, RTX 3090 catalog, and 2-GPU refusal" {
    const a = std.testing.allocator;

    // 1. Strict DRM card name parser: ^card[0-9]+$ only.
    try std.testing.expectEqual(@as(?u32, 0), qd.probe.parseDrmCardIndex("card0"));
    try std.testing.expectEqual(@as(?u32, 12), qd.probe.parseDrmCardIndex("card12"));
    try std.testing.expectEqual(@as(?u32, null), qd.probe.parseDrmCardIndex("card0-DP-1"));
    try std.testing.expectEqual(@as(?u32, null), qd.probe.parseDrmCardIndex("renderD128"));
    try std.testing.expectEqual(@as(?u32, null), qd.probe.parseDrmCardIndex("card"));
    try std.testing.expectEqual(@as(?u32, null), qd.probe.parseDrmCardIndex("card0a"));

    const cpu: qd.probe.CpuInfoParsed = .{ .model_name = "AMD Ryzen 9 9950X", .cpu_cores = 16 };

    // 2. simpledrm (card0) + single AMD gfx1201 (card1): simpledrm excluded, resolves to rdna4 with no prompt.
    const gfx12_card: qd.probe.LinuxDrmCard = .{
        .card_index = 1,
        .pci_slot = "0000:03:00.0",
        .pci_vendor = 0x1002,
        .pci_device = 0x7550,
        .vram_bytes = 16 * 1024 * 1024 * 1024,
        .kfd = .{
            .gfx_target_version = 120001,
            .simd_count = 128,
            .simd_per_cu = 2,
            .lds_size_in_kb = 64,
            .max_waves_per_simd = 16,
            .wave_front_size = 32,
            .drm_render_minor = 128,
        },
    };
    const simpledrm_card: qd.probe.LinuxDrmCard = .{
        .card_index = 0,
        .pci_slot = "0000:00:02.0",
        .pci_vendor = 0x1234, // unbacked virtual/simpledrm device
        .pci_device = 0x1111,
        .vram_bytes = 0,
    };
    {
        var host = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "", .x86_64, &.{ simpledrm_card, gfx12_card });
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), host.gpus.len);
        try std.testing.expectEqualStrings("0000:03:00.0", host.gpus[0].id);
        try std.testing.expectEqualStrings("gfx1201", host.gpus[0].profile.gpu_family);

        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        var res = try qd.resolveDevice(a, std.testing.io, .{
            .provided = &.{ "rdna4", "hip", "cuda", "cpu" },
            .synthetic_host = &host,
        }, &prompt);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("rdna4", res.backend);
        try std.testing.expectEqualStrings("0000:03:00.0", res.device_id);
        try std.testing.expectEqual(qd.SelectionRule.single_device, res.rule);
    }

    // 3. RTX 3090 catalog entry: gpu_family=sm86, chip="NVIDIA GeForce RTX 3090", matches recipes/cuda/sm86-rtx-3090.yaml.
    const rtx3090_card: qd.probe.LinuxDrmCard = .{
        .card_index = 0,
        .pci_slot = "0000:01:00.0",
        .pci_vendor = 0x10de,
        .pci_device = 0x2204,
        .vram_bytes = 24 * 1024 * 1024 * 1024,
    };
    {
        var host = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "570.124", .x86_64, &.{rtx3090_card});
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), host.gpus.len);
        try std.testing.expectEqualStrings("sm86", host.gpus[0].profile.gpu_family);
        try std.testing.expectEqualStrings("NVIDIA GeForce RTX 3090", host.gpus[0].profile.chip);
        try std.testing.expectEqual(@as(u32, 24), host.gpus[0].profile.vram_gb);

        const rtx_recipe_yaml =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: nvidia
            \\  os: linux
            \\  endpoint: cuda
            \\  gpu_family: sm86
            \\  chip: "NVIDIA GeForce RTX 3090"
            \\  memory_gb: 24
            \\
        ;
        var pt = try qd.recipes.parseMatchYamlBuffer(a, rtx_recipe_yaml);
        defer pt.deinit(a);
        try std.testing.expect(qd.match(&host.gpus[0].profile, &pt).matched);
    }

    // 3b. GB10 DGX Spark catalog entry (10de:2e12, sm_121, arm64 unified memory with sysfs vram=0).
    const gb10_card: qd.probe.LinuxDrmCard = .{
        .card_index = 0,
        .pci_slot = "0000:01:00.0",
        .pci_vendor = 0x10de,
        .pci_device = 0x2e12,
        .vram_bytes = 0,
    };
    {
        const spark_cpu: qd.probe.CpuInfoParsed = .{
            .model_name = "NVIDIA Grace",
            .cpu_cores = 20,
        };
        var host = try qd.probe.buildLinuxHostProbeWithMem(a, spark_cpu, "7.0", "580.178", .arm64, 128 * 1024 * 1024 * 1024, &.{gb10_card});
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), host.gpus.len);
        try std.testing.expectEqualStrings("nvidia-gb10", host.gpus[0].profile.device_id);
        try std.testing.expectEqualStrings("NVIDIA GB10", host.gpus[0].profile.chip);
        try std.testing.expectEqualStrings("sm_121", host.gpus[0].profile.gpu_family);
        try std.testing.expect(host.gpus[0].profile.unified_memory);
        try std.testing.expectEqual(@as(u32, 128), host.gpus[0].profile.vram_gb);
        try std.testing.expectEqual(@as(u64, 128 * 1024 * 1024 * 1024), host.gpus[0].profile.total_memory_bytes);

        const gb10_recipe_yaml =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: nvidia
            \\  os: linux
            \\  arch: arm64
            \\  chip: "NVIDIA GB10"
            \\  gpu_family: sm_121
            \\  unified_memory: true
            \\  required_features: [fp4, fp8, bf16, int8, tma, tensor_cores, flash_attn]
            \\
        ;
        var pt = try qd.recipes.parseMatchYamlBuffer(a, gb10_recipe_yaml);
        defer pt.deinit(a);
        try std.testing.expect(qd.match(&host.gpus[0].profile, &pt).matched);
    }

    // 3c. RTX PRO 6000 Blackwell catalog entry (10de:2bb1, sm_120, x86_64 discrete 96 GiB).
    const rtx6000_card: qd.probe.LinuxDrmCard = .{
        .card_index = 2,
        .pci_slot = "0000:01:00.0",
        .pci_vendor = 0x10de,
        .pci_device = 0x2bb1,
        .vram_bytes = 96 * 1024 * 1024 * 1024,
    };
    {
        var host = try qd.probe.buildLinuxHostProbe(a, cpu, "7.0", "580.178", .x86_64, &.{rtx6000_card});
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), host.gpus.len);
        try std.testing.expectEqualStrings("nvidia-rtx-pro-6000", host.gpus[0].profile.device_id);
        try std.testing.expectEqualStrings("NVIDIA RTX PRO 6000 Blackwell", host.gpus[0].profile.chip);
        try std.testing.expectEqualStrings("sm_120", host.gpus[0].profile.gpu_family);
        try std.testing.expect(!host.gpus[0].profile.unified_memory);
        try std.testing.expectEqual(@as(u32, 96), host.gpus[0].profile.vram_gb);

        const rtx6000_recipe_yaml =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: nvidia
            \\  os: linux
            \\  arch: x86_64
            \\  chip: "NVIDIA RTX PRO 6000 Blackwell"
            \\  gpu_family: sm_120
            \\  unified_memory: false
            \\  required_features: [fp4, fp8, bf16, int8, tma, tensor_cores, flash_attn]
            \\
        ;
        var pt = try qd.recipes.parseMatchYamlBuffer(a, rtx6000_recipe_yaml);
        defer pt.deinit(a);
        try std.testing.expect(qd.match(&host.gpus[0].profile, &pt).matched);
    }

    // 3d. Discrete catalog card (RTX 5090, 10de:2b85) and unlisted NVIDIA card (10de:2fff)
    // with sysfs vram_bytes == 0 must not inherit host memory from buildLinuxHostProbeWithMem.
    const discrete_zero_cards = [_]qd.probe.LinuxDrmCard{
        .{
            .card_index = 0,
            .pci_slot = "0000:01:00.0",
            .pci_vendor = 0x10de,
            .pci_device = 0x2b85,
            .vram_bytes = 0,
        },
        .{
            .card_index = 1,
            .pci_slot = "0000:02:00.0",
            .pci_vendor = 0x10de,
            .pci_device = 0x2fff,
            .vram_bytes = 0,
        },
    };
    for (discrete_zero_cards) |card| {
        var host = try qd.probe.buildLinuxHostProbeWithMem(a, cpu, "7.0", "580.178", .x86_64, 128 * 1024 * 1024 * 1024, &.{card});
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), host.gpus.len);
        try std.testing.expect(!host.gpus[0].profile.present(.total_memory_bytes));
        try std.testing.expect(!host.gpus[0].profile.present(.max_buffer_bytes));
    }

    // 4. Two GPU devices with no terminal / no override: refused with BackendChoiceNeeded listing both + override.
    {
        var host = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "570.124", .x86_64, &.{ rtx3090_card, gfx12_card });
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), host.gpus.len);

        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.BackendChoiceNeeded, qd.resolveDevice(a, std.testing.io, .{
            .provided = &.{ "cuda", "rdna4", "hip", "cpu" },
            .synthetic_host = &host,
        }, &prompt));
        try std.testing.expectEqual(@as(usize, 2), prompt.choices.len);
        const msg = try prompt.formatRefusal(a);
        defer a.free(msg);
        try std.testing.expect(std.mem.indexOf(u8, msg, "0000:01:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "0000:03:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "cuda") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "rdna4") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, qd.SelectionRule.env_var.asString()) != null);

        // Candidate rule A (#826): 2 GPUs where only ONE has a provided backend (`provided=["cuda"]`)
        // resolves that single candidate (`cuda` on 0000:01:00.0) with NO prompt.
        var single_cand = try qd.resolveDevice(a, std.testing.io, .{
            .provided = &.{"cuda"},
            .synthetic_host = &host,
        }, &prompt);
        defer single_cand.deinit(a);
        try std.testing.expectEqualStrings("cuda", single_cand.backend);
        try std.testing.expectEqualStrings("0000:01:00.0", single_cand.device_id);
        try std.testing.expectEqual(qd.SelectionRule.single_device, single_cand.rule);
    }
}

test "#826 S1: step-1 refusal, 0-GPU cpu choice, provided validation, and saved choice lifecycle" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cpu: qd.probe.CpuInfoParsed = .{ .model_name = "Test CPU", .cpu_cores = 8 };

    // 1. 0-GPU ruling (#826): 1 runnable candidate (`cpu`) auto-resolves with no prompt;
    //    0 runnable candidates (`provided=["metal"]`) refuses with `--device <profile.yaml>` hint;
    //    GPU backends are never offered on a 0-GPU host; `provided=null` refuses.
    {
        var host0 = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "", .x86_64, &.{});
        defer host0.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), host0.gpus.len);

        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        {
            var res0 = try qd.resolveDevice(a, io, .{
                .provided = &.{"cpu"},
                .synthetic_host = &host0,
            }, &prompt);
            defer res0.deinit(a);
            try std.testing.expectEqualStrings("cpu", res0.backend);
            try std.testing.expectEqualStrings("cpu", res0.device_id);
            try std.testing.expectEqual(qd.SelectionRule.cpu_fallback, res0.rule);
        }
        {
            // Even when package provides metal+cuda+cpu, a 0-GPU host has ONLY 1 runnable candidate (cpu).
            var res0_multi = try qd.resolveDevice(a, io, .{
                .provided = &.{ "metal", "cuda", "cpu" },
                .synthetic_host = &host0,
            }, &prompt);
            defer res0_multi.deinit(a);
            try std.testing.expectEqualStrings("cpu", res0_multi.backend);
            try std.testing.expectEqual(qd.SelectionRule.cpu_fallback, res0_multi.rule);
        }
        {
            // 0-GPU host where package provides ONLY GPU backend (`metal`) -> refused with hint, never offers `metal`.
            try std.testing.expectError(error.NoUsableBackend, qd.resolveDevice(a, io, .{
                .provided = &.{"metal"},
                .synthetic_host = &host0,
            }, &prompt));
            try std.testing.expectEqual(@as(usize, 0), prompt.choices.len);
            const msg = try prompt.formatRefusal(a);
            defer a.free(msg);
            try std.testing.expect(std.mem.indexOf(u8, msg, "--device <profile.yaml>") != null);
        }

        // provided == null refuses 0-GPU and step-3.
        try std.testing.expectError(error.NoUsableBackend, qd.resolveDevice(a, io, .{
            .provided = null,
            .synthetic_host = &host0,
        }, &prompt));

        // Unknown backend name in provided -> InvalidEndpoint.
        try std.testing.expectError(error.InvalidEndpoint, qd.resolveDevice(a, io, .{
            .provided = &.{"rdna3"},
            .synthetic_host = &host0,
        }, &prompt));
    }

    // 2. Step-1 refusal: --endpoint or QUICKSILVER_ENDPOINT unsupported by device or not in provided.
    var m5_info: qd.probe.QdObservation = .{
        .registry_id = 0x1000004a2,
        .recommended_working_set_size = 128 * 1024 * 1024 * 1024,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    m5_info.setName("Apple M5 Max");
    m5_info.setArchName("applegpu_g17s");
    var mac_host = try qd.probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, 128 * 1024 * 1024 * 1024, "26.2", .arm64, &.{m5_info});
    defer mac_host.deinit(a);

    {
        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.UnsupportedEndpoint, qd.resolveDevice(a, io, .{
            .explicit_endpoint = "cuda",
            .provided = &.{ "metal", "cuda", "cpu" },
            .synthetic_host = &mac_host,
        }, &prompt));
        const msg = try prompt.formatRefusal(a);
        defer a.free(msg);
        try std.testing.expect(std.mem.indexOf(u8, msg, "endpoint 'cuda' is not supported by this host's devices [metal]") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "--device <profile.yaml>") != null);

        // 0-GPU host UnsupportedEndpoint also lists [none] and the --device hint.
        var empty_host: qd.probe.HostProbe = .{};
        try std.testing.expectError(error.UnsupportedEndpoint, qd.resolveDevice(a, io, .{
            .explicit_endpoint = "rdna4",
            .provided = &.{ "rdna4", "cpu" },
            .synthetic_host = &empty_host,
        }, &prompt));
        const empty_msg = try prompt.formatRefusal(a);
        defer a.free(empty_msg);
        try std.testing.expect(std.mem.indexOf(u8, empty_msg, "endpoint 'rdna4' is not supported by this host's devices [none]") != null);
        try std.testing.expect(std.mem.indexOf(u8, empty_msg, "--device <profile.yaml>") != null);

        try std.testing.expectError(error.UnsupportedEndpoint, qd.resolveDevice(a, io, .{
            .env_endpoint = "metal",
            .provided = &.{"cpu"},
            .synthetic_host = &mac_host,
        }, &prompt));

        // 1-GPU host whose package provides ONLY `cpu` resolves `cpu` via `cpu_fallback` (#826).
        {
            var res_cpu = try qd.resolveDevice(a, io, .{
                .provided = &.{"cpu"},
                .synthetic_host = &mac_host,
            }, &prompt);
            defer res_cpu.deinit(a);
            try std.testing.expectEqualStrings("cpu", res_cpu.backend);
            try std.testing.expectEqual(qd.SelectionRule.cpu_fallback, res_cpu.rule);
        }

        // provided == null refuses step 3 (single GPU without explicit override).
        try std.testing.expectError(error.NoUsableBackend, qd.resolveDevice(a, io, .{
            .provided = null,
            .synthetic_host = &mac_host,
        }, &prompt));
    }

    // 3. Saved choice: realpath canonicalization, outside .quickpack/, stale & malformed ignored without deletion.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.createDirPath(io, "proj/.quickpack");
    const home_dir = try std.fmt.allocPrint(a, "{s}/home", .{root});
    defer a.free(home_dir);
    const proj_dir = try std.fmt.allocPrint(a, "{s}/proj", .{root});
    defer a.free(proj_dir);
    const proj_link = try std.fmt.allocPrint(a, "{s}/proj-link", .{root});
    defer a.free(proj_link);
    try tmp.dir.symLink(io, "proj", "proj-link", .{ .is_directory = true });

    const rtx_card: qd.probe.LinuxDrmCard = .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .pci_device = 0x2204, .vram_bytes = 24 * 1024 * 1024 * 1024 };
    const amd_card: qd.probe.LinuxDrmCard = .{
        .card_index = 1,
        .pci_slot = "0000:03:00.0",
        .pci_vendor = 0x1002,
        .pci_device = 0x7550,
        .vram_bytes = 16 * 1024 * 1024 * 1024,
        .kfd = .{ .gfx_target_version = 120001, .simd_count = 128, .simd_per_cu = 2, .drm_render_minor = 128 },
    };
    var dual_host = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "570", .x86_64, &.{ rtx_card, amd_card });
    defer dual_host.deinit(a);

    // Save choice via proj_dir; verify path is outside .quickpack/ and matches symlink path.
    try qd.saveBackendChoice(a, io, home_dir, proj_dir, "0000:03:00.0", "hip");
    const path_real = try qd.resolve.choiceFilePathAlloc(a, io, home_dir, proj_dir);
    defer a.free(path_real);
    const path_link = try qd.resolve.choiceFilePathAlloc(a, io, home_dir, proj_link);
    defer a.free(path_link);
    try std.testing.expectEqualStrings(path_real, path_link);
    try std.testing.expect(std.mem.indexOf(u8, path_real, ".quickpack") == null);

    // Removing .quickpack/ (simulating qpk clean) does NOT affect the saved choice.
    try tmp.dir.deleteTree(io, "proj/.quickpack");
    {
        var res = try qd.resolveDevice(a, io, .{
            .project_dir = proj_link,
            .home_dir = home_dir,
            .provided = &.{ "cuda", "rdna4", "hip", "cpu" },
            .synthetic_host = &dual_host,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("hip", res.backend);
        try std.testing.expectEqualStrings("0000:03:00.0", res.device_id);
        try std.testing.expectEqual(qd.SelectionRule.saved_choice, res.rule);
    }

    // Unset HOME skips saved choice cleanly (falls through to BackendChoiceNeeded on 2 GPUs).
    try std.testing.expectError(error.BackendChoiceNeeded, qd.resolveDevice(a, io, .{
        .project_dir = proj_dir,
        .home_dir = null,
        .provided = &.{ "cuda", "rdna4", "hip", "cpu" },
        .synthetic_host = &dual_host,
    }, null));

    // Stale saved choice (device_id not present on host) is ignored without deleting the file.
    try qd.saveBackendChoice(a, io, home_dir, proj_dir, "0000:99:00.0", "cuda");
    try std.testing.expectError(error.BackendChoiceNeeded, qd.resolveDevice(a, io, .{
        .project_dir = proj_dir,
        .home_dir = home_dir,
        .provided = &.{ "cuda", "rdna4", "hip", "cpu" },
        .synthetic_host = &dual_host,
    }, null));
    // File must still exist on disk.
    const stale_stat = try std.Io.Dir.cwd().statFile(io, path_real, .{});
    try std.testing.expect(stale_stat.size > 0);

    // Malformed / unknown backend choice file is ignored cleanly and never deleted.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path_real, .data = "schema_version: 1\ndevice_id: 0000:01:00.0\nbackend: rdna3\n" });
    try std.testing.expect((try qd.loadBackendChoice(a, io, home_dir, proj_dir, false)) == null);
    try std.testing.expectError(error.BackendChoiceNeeded, qd.resolveDevice(a, io, .{
        .project_dir = proj_dir,
        .home_dir = home_dir,
        .provided = &.{ "cuda", "rdna4", "hip", "cpu" },
        .synthetic_host = &dual_host,
    }, null));
    const bad_stat = try std.Io.Dir.cwd().statFile(io, path_real, .{});
    try std.testing.expect(bad_stat.size > 0);
}

test "#826 S1: attested features on NAX vs non-NAX hardware and schema-2 loadRecipes/selectChain" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Live NAX Mac vs live non-NAX Mac.
    var m5_info: qd.probe.QdObservation = .{
        .registry_id = 0x1000004a2,
        .recommended_working_set_size = 128 * 1024 * 1024 * 1024,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    m5_info.setName("Apple M5 Max");
    m5_info.setArchName("applegpu_g17s");
    var nax_mac = try qd.probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, 128 * 1024 * 1024 * 1024, "26.2", .arm64, &.{m5_info});
    defer nax_mac.deinit(a);

    var m4_info: qd.probe.QdObservation = .{
        .registry_id = 0x100000201,
        .recommended_working_set_size = 32 * 1024 * 1024 * 1024,
        .has_unified_memory = 1,
        .supports_apple9 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
    };
    m4_info.setName("Apple M4");
    m4_info.setArchName("applegpu_g16g");
    var non_nax_mac = try qd.probe.buildMacOsHostProbe(a, "Apple M4", 10, 32 * 1024 * 1024 * 1024, "15.4", .arm64, &.{m4_info});
    defer non_nax_mac.deinit(a);

    // 2. Write schema-2 recipes under recipes/metal/ and load via loadRecipes.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "recipes/metal");
    try tmp.dir.createDirPath(io, "recipes/cuda");

    const base_yaml =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  kv_quant: bf16
        \\
    ;
    const nax_yaml =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  gpu_family: apple10
        \\  required_features: [metal4, nax_int8, nax_bf16]
        \\serve:
        \\  kv_quant: int8
        \\  nax: true
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "recipes/metal/default.yaml", .data = base_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "recipes/metal/apple10.yaml", .data = nax_yaml });
    const recipes_dir = try std.fmt.allocPrint(a, "{s}/recipes/metal", .{root});
    defer a.free(recipes_dir);

    var set = try qd.loadRecipes(a, io, &.{recipes_dir}, "serve", null);
    defer set.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), set.recipes.len);
    // Folder recipes/metal/ sets target.endpoint = "metal" automatically.
    for (set.recipes) |r| {
        try std.testing.expectEqualStrings("metal", r.target.endpoint.?);
        try std.testing.expect(r.payload_raw.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, r.payload_raw, "kv_quant:") != null);
        // SHA-256 hex digest is 64 lowercase hex chars.
        for (r.sha256) |ch| try std.testing.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
    }

    // Every spelling of the key that the YAML parser accepts keeps the block, and the next key ends it.
    for ([_][]const u8{ "serve:", "\"serve\":", "'serve':", "serve :" }) |key| {
        errdefer std.debug.print("key {s}\n", .{key});
        const text = try std.fmt.allocPrint(a, "{s}\n  kv_quant: int8\nrecipe:\n  schema: 2\ntarget:\n  vendor: apple\n  os: macos\n  arch: arm64\n", .{key});
        defer a.free(text);
        var one = try qd.loadRecipesWithBuffers(a, io, &.{.{ .path = "recipes/metal/default.yaml", .bytes = text }}, &.{}, "serve", null);
        defer one.deinit(a);
        const want = try std.fmt.allocPrint(a, "{s}\n  kv_quant: int8", .{key});
        defer a.free(want);
        try std.testing.expectEqualStrings(want, one.recipes[0].payload_raw);
    }

    // NAX Mac with no flags matches the full chain [metal/default, metal/apple10].
    {
        var res = try qd.resolveDevice(a, io, .{
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &nax_mac,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("metal", res.backend);
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 2), sel.chain.len);
        try std.testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try std.testing.expectEqualStrings("metal/apple10", set.recipes[sel.chain[1]].name);
    }

    // Non-NAX Mac + declared fixtures/apple10.yaml claiming nax_int8 does NOT match metal/apple10.
    {
        var declared_a10 = try qd.parseCompleteProfile(a, @embedFile("fixtures/apple10.yaml"), null);
        defer declared_a10.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &declared_a10,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 1), sel.chain.len);
        try std.testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try std.testing.expectEqual(@as(usize, 1), sel.mismatches.len);
        try std.testing.expectEqualStrings("metal/apple10", sel.mismatches[0].name);

        // Even forcing `apple10` (bare stem or `metal/apple10`) on non-NAX hardware is refused
        // by attested-feature check, naming the recipe identity and missing observed features (F6).
        var diag: qd.SelectDiagnostic = .{};
        try std.testing.expectError(
            error.AttestedFeatureNotObserved,
            qd.selectChain(a, &set, &res.profile, res.backend, "apple10", null, &diag),
        );
        try std.testing.expectEqualStrings("recipe 'metal/apple10' requires observed metal4, nax_int8, nax_bf16", diag.message());
        // F8: mismatch detail names the feature and its origin ("metal4 (declared)").
        var det_buf: [128]u8 = undefined;
        const det = sel.mismatches[0].outcome.formatDetail(&det_buf).?;
        try std.testing.expectEqualStrings("metal4 (declared)", det);
        try std.testing.expectEqual(qd.Origin.declared, sel.mismatches[0].outcome.mismatch_origin.?);
    }

    // Schema 2 refuses `recipe.name:` (identity comes from path `<backend>/<stem>`, #826 S1c).
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/named.yaml",
        .data =
        \\recipe:
        \\  name: explicit-name
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const bad_name_path = try std.fmt.allocPrint(a, "{s}/recipes/metal/named.yaml", .{root});
    defer a.free(bad_name_path);
    try std.testing.expectError(error.UnexpectedRecipeName, qd.loadRecipes(a, io, &.{bad_name_path}, "serve", null));

    // Folder endpoint disagreement refused (recipes/cuda/ file declaring target.endpoint: metal).
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/cuda/mismatch.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  endpoint: metal
        \\
        ,
    });
    const bad_folder_path = try std.fmt.allocPrint(a, "{s}/recipes/cuda/mismatch.yaml", .{root});
    defer a.free(bad_folder_path);
    try std.testing.expectError(error.FolderEndpointMismatch, qd.loadRecipes(a, io, &.{bad_folder_path}, "serve", null));

    // Unknown root key refused; schema: 1 refused.
    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/bad-root.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\bogus_root:
        \\  x: 1
        \\
        ,
    });
    const bad_root_path = try std.fmt.allocPrint(a, "{s}/recipes/metal/bad-root.yaml", .{root});
    defer a.free(bad_root_path);
    try std.testing.expectError(error.UnknownRootKey, qd.loadRecipes(a, io, &.{bad_root_path}, "serve", null));

    try tmp.dir.writeFile(io, .{
        .sub_path = "recipes/metal/bad-schema.yaml",
        .data =
        \\recipe:
        \\  schema: 1
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const bad_schema_path = try std.fmt.allocPrint(a, "{s}/recipes/metal/bad-schema.yaml", .{root});
    defer a.free(bad_schema_path);
    try std.testing.expectError(error.UnsupportedRecipeSchema, qd.loadRecipes(a, io, &.{bad_schema_path}, "serve", null));
}

test "#826 S1 R11: @variant recipe filenames, sealing, and variant selection" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dm = qd.devmatch;

    // 1. validateRecipeName accepts single '@' separator and rejects malformed variants.
    try dm.validateRecipeName("apple10@long-context");
    try dm.validateRecipeName("apple10-m5-ultra-512@low_mem.v1");
    try std.testing.expectError(error.InvalidName, dm.validateRecipeName("@long-context"));
    try std.testing.expectError(error.InvalidName, dm.validateRecipeName("apple10@"));
    try std.testing.expectError(error.InvalidName, dm.validateRecipeName("a@b@c"));
    try std.testing.expectError(error.InvalidName, dm.validateRecipeName("apple10@-bad"));
    try std.testing.expectError(error.InvalidName, dm.validateRecipeName("apple10@a..b"));

    // 2. Plain + multiple @variant files with identical target: seal cleanly together.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "vrecipes/metal");

    try tmp.dir.writeFile(io, .{
        .sub_path = "vrecipes/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\serve:
        \\  context: 8192
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "vrecipes/metal/apple10.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  required_features: [nax_int8]
        \\serve:
        \\  context: 32768
        \\
        ,
    });
    // Variant extending plain apple10 with identical target:.
    try tmp.dir.writeFile(io, .{
        .sub_path = "vrecipes/metal/apple10@long-context.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: apple10
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  required_features: [nax_int8]
        \\serve:
        \\  context: 131072
        \\
        ,
    });
    // Second independent variant extending default with identical target: to apple10.
    try tmp.dir.writeFile(io, .{
        .sub_path = "vrecipes/metal/apple10@low-mem.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: default
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  required_features: [nax_int8]
        \\serve:
        \\  context: 4096
        \\
        ,
    });

    const vdir = try std.fmt.allocPrint(a, "{s}/vrecipes", .{root});
    defer a.free(vdir);

    var set = try qd.loadRecipes(a, io, &.{vdir}, "serve", null);
    defer set.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), set.recipes.len);

    var m5_info: qd.probe.QdObservation = .{
        .registry_id = 0x1000004a2,
        .recommended_working_set_size = 128 * 1024 * 1024 * 1024,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    m5_info.setName("Apple M5 Max");
    m5_info.setArchName("applegpu_g17s");
    var nax_mac = try qd.probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, 128 * 1024 * 1024 * 1024, "26.2", .arm64, &.{m5_info});
    defer nax_mac.deinit(a);

    var res = try qd.resolveDevice(a, io, .{
        .provided = &.{ "metal", "cpu" },
        .synthetic_host = &nax_mac,
    }, null);
    defer res.deinit(a);

    // Without --variant: plain wins ([metal/default, metal/apple10]), NOT @long-context.
    {
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 2), sel.chain.len);
        try std.testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try std.testing.expectEqualStrings("metal/apple10", set.recipes[sel.chain[1]].name);
    }

    // With --variant long-context: selects full chain including plain ancestors.
    {
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, "long-context", null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 3), sel.chain.len);
        try std.testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try std.testing.expectEqualStrings("metal/apple10", set.recipes[sel.chain[1]].name);
        try std.testing.expectEqualStrings("metal/apple10@long-context", set.recipes[sel.chain[2]].name);
        try std.testing.expectEqualStrings("long-context", set.recipes[sel.chain[2]].variant.?);
    }

    // With --variant low-mem: selects [metal/default, metal/apple10@low-mem].
    {
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, "low-mem", null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 2), sel.chain.len);
        try std.testing.expectEqualStrings("metal/default", set.recipes[sel.chain[0]].name);
        try std.testing.expectEqualStrings("metal/apple10@low-mem", set.recipes[sel.chain[1]].name);
    }

    // Unknown/typo variant fails closed with error.VariantNotFound (never falls back to plain).
    try std.testing.expectError(
        error.VariantNotFound,
        qd.selectChain(a, &set, &res.profile, res.backend, null, "long-contxt", null),
    );

    // Forced exact `<backend>/<stem>@<variant>` and unique bare `<stem>@<variant>` both work.
    {
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, "metal/apple10@long-context", null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.forced, sel.rule);
        try std.testing.expectEqual(@as(usize, 3), sel.chain.len);
        try std.testing.expectEqualStrings("metal/apple10@long-context", set.recipes[sel.chain[2]].name);
    }
    {
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, "apple10@long-context", null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.forced, sel.rule);
        try std.testing.expectEqual(@as(usize, 3), sel.chain.len);
        try std.testing.expectEqualStrings("metal/apple10@long-context", set.recipes[sel.chain[2]].name);
    }

    // 3. Same-variant off-chain overlap is still refused by seal (AmbiguousOffChain).
    try tmp.dir.createDirPath(io, "voverlap/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "voverlap/metal/a@dup.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "voverlap/metal/b@dup.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const ov_dir = try std.fmt.allocPrint(a, "{s}/voverlap", .{root});
    defer a.free(ov_dir);
    try std.testing.expectError(error.AmbiguousOffChain, qd.loadRecipes(a, io, &.{ov_dir}, "serve", null));

    // 4. Plain extending a variant and cross-variant extends: are refused (InvalidVariantExtends).
    try tmp.dir.createDirPath(io, "vbadext/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "vbadext/metal/a@v1.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "vbadext/metal/plain.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: a@v1
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const badext_dir = try std.fmt.allocPrint(a, "{s}/vbadext", .{root});
    defer a.free(badext_dir);
    try std.testing.expectError(error.InvalidVariantExtends, qd.loadRecipes(a, io, &.{badext_dir}, "serve", null));

    try tmp.dir.createDirPath(io, "vcross/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "vcross/metal/a@v1.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "vcross/metal/b@v2.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\  extends: a@v1
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const cross_dir = try std.fmt.allocPrint(a, "{s}/vcross", .{root});
    defer a.free(cross_dir);
    try std.testing.expectError(error.InvalidVariantExtends, qd.loadRecipes(a, io, &.{cross_dir}, "serve", null));

    // 5. Malformed '@' filename fails closed with InvalidName.
    try tmp.dir.createDirPath(io, "vbadname/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "vbadname/metal/bad@.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    const badname_dir = try std.fmt.allocPrint(a, "{s}/vbadname", .{root});
    defer a.free(badname_dir);
    try std.testing.expectError(error.InvalidName, qd.loadRecipes(a, io, &.{badname_dir}, "serve", null));

    // 6. Ambiguous bare stem across two backends is refused listing all matches (#826 S1c).
    try tmp.dir.createDirPath(io, "vambig/metal");
    try tmp.dir.createDirPath(io, "vambig/cuda");
    try tmp.dir.writeFile(io, .{
        .sub_path = "vambig/metal/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "vambig/cuda/default.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\
        ,
    });
    const ambig_dir = try std.fmt.allocPrint(a, "{s}/vambig", .{root});
    defer a.free(ambig_dir);
    var aset = try qd.loadRecipes(a, io, &.{ambig_dir}, "serve", null);
    defer aset.deinit(a);
    var adiag: qd.SelectDiagnostic = .{};
    try std.testing.expectError(
        error.AmbiguousRecipeName,
        qd.selectChain(a, &aset, &res.profile, res.backend, "default", null, &adiag),
    );
    try std.testing.expect(std.mem.indexOf(u8, adiag.message(), "cuda/default") != null);
    try std.testing.expect(std.mem.indexOf(u8, adiag.message(), "metal/default") != null);
    // Qualifying with `<backend>/<stem>` disambiguates cleanly.
    var sel_ok = try qd.selectChain(a, &aset, &res.profile, res.backend, "metal/default", null, &adiag);
    defer sel_ok.deinit(a);
    try std.testing.expectEqual(qd.recipes.ChainRule.forced, sel_ok.rule);
    try std.testing.expectEqualStrings("metal/default", aset.recipes[sel_ok.chain[0]].name);
}

test "#826 S1 F6/F7/F8: forced refusal diagnostic, --device file overlay + catalog id, mismatch origin" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var m5_info: qd.probe.QdObservation = .{
        .registry_id = 0x1000004a2,
        .recommended_working_set_size = 128 * 1024 * 1024 * 1024,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    m5_info.setName("Apple M5 Max");
    m5_info.setArchName("applegpu_g17s");
    var nax_mac = try qd.probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, 128 * 1024 * 1024 * 1024, "26.0", .arm64, &.{m5_info});
    defer nax_mac.deinit(a);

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
    var non_nax_mac = try qd.probe.buildMacOsHostProbe(a, "Apple M4", 10, 32 * 1024 * 1024 * 1024, "15.4", .arm64, &.{m4_info});
    defer non_nax_mac.deinit(a);

    // F7a: --device <file> overlays declared fields onto live probe without erasing observed host facts.
    {
        var partial = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\tags: [qualification-host]
            \\
        , null);
        defer partial.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &partial,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &nax_mac,
        }, null);
        defer res.deinit(a);
        // Live observed hardware facts (`device_id`, `vendor`, `chip`, `gpu_family`, `os_version`,
        // `cpu_cores`, `nax_int8` with `.metal`/`.derived` origin) survive when no identity field is
        // declared, while host `os` and `arch` are NEVER copied into a declared profile.
        try std.testing.expectEqualStrings(nax_mac.host_profile.device_id, res.profile.device_id);
        try std.testing.expectEqual(qd.Vendor.apple, res.profile.vendor);
        try std.testing.expectEqualStrings("Apple M5 Max", res.profile.chip);
        try std.testing.expectEqualStrings("apple10", res.profile.gpu_family);
        try std.testing.expectEqual(qd.Os.unknown, res.profile.os);
        try std.testing.expectEqual(qd.Arch.unknown, res.profile.arch);
        try std.testing.expectEqualStrings("26.0", res.profile.os_version);
        try std.testing.expectEqual(@as(u32, 16), res.profile.cpu_cores);
        try std.testing.expect(res.profile.hasProbedFeature("nax_int8"));
        // Overlaid field (`tags`) is present.
        try std.testing.expectEqual(@as(usize, 1), res.profile.tags.len);
        try std.testing.expectEqualStrings("qualification-host", res.profile.tags[0]);
    }

    // F7a-identity-group (same vendor): declaring device_id + gpu_family without chip drops probed chip.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\vendor: apple
            \\device_id: m5-box
            \\gpu_family: apple10
            \\
        , null);
        defer decl.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &decl,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqual(qd.Vendor.apple, res.profile.vendor);
        try std.testing.expectEqualStrings("m5-box", res.profile.device_id);
        try std.testing.expectEqualStrings("apple10", res.profile.gpu_family);
        try std.testing.expectEqualStrings("", res.profile.chip);
        try std.testing.expect(!res.profile.present(.chip));
        // Host capacities survive.
        try std.testing.expectEqual(@as(u32, 10), res.profile.cpu_cores);
    }

    // F7a-identity-group (device_id only): probed vendor, chip, and gpu_family are all dropped.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\device_id: custom-box
            \\
        , null);
        defer decl.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &decl,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("custom-box", res.profile.device_id);
        try std.testing.expectEqual(qd.Vendor.unknown, res.profile.vendor);
        try std.testing.expect(!res.profile.present(.vendor));
        try std.testing.expectEqualStrings("", res.profile.chip);
        try std.testing.expect(!res.profile.present(.chip));
        try std.testing.expectEqualStrings("", res.profile.gpu_family);
        try std.testing.expect(!res.profile.present(.gpu_family));
    }

    // F7a-identity-group (same vendor only, id-less): probed device_id, chip, and gpu_family are all dropped.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\vendor: apple
            \\
        , null);
        defer decl.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &decl,
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqual(qd.Vendor.apple, res.profile.vendor);
        try std.testing.expectEqualStrings("", res.profile.device_id);
        try std.testing.expect(!res.profile.present(.device_id));
        try std.testing.expectEqualStrings("", res.profile.chip);
        try std.testing.expect(!res.profile.present(.chip));
        try std.testing.expectEqualStrings("", res.profile.gpu_family);
        try std.testing.expect(!res.profile.present(.gpu_family));
    }

    // F7a-0gpu: id-less `vendor: nvidia` declared profile on a 0-GPU Linux host (`probed.vendor == .unknown`)
    // MUST NOT inherit the host CPU's `device_id` or `chip`.
    {
        const cpu0: qd.probe.CpuInfoParsed = .{ .model_name = "AMD EPYC 9V45 96-Core Processor", .cpu_cores = 96 };
        var host0 = try qd.probe.buildLinuxHostProbe(a, cpu0, "6.12", "", .x86_64, &.{});
        defer host0.deinit(a);
        var anon_nv = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\vendor: nvidia
            \\endpoints: [cuda]
            \\
        , null);
        defer anon_nv.deinit(a);
        var res = try qd.resolveDevice(a, io, .{
            .declared_profile = &anon_nv,
            .provided = &.{ "cuda", "cpu" },
            .synthetic_host = &host0,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("cuda", res.backend);
        try std.testing.expectEqualStrings("", res.profile.device_id);
        try std.testing.expectEqualStrings("", res.profile.chip);
        try std.testing.expectEqual(qd.Vendor.nvidia, res.profile.vendor);
    }

    // F7b: --device <id> resolves catalog entry and uses its facts; unknown id refused with catalog list.
    {
        var res = try qd.resolveDevice(a, io, .{
            .declared_device_id = "nvidia-rtx-3090",
            .provided = &.{ "cuda", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("cuda", res.backend);
        try std.testing.expectEqualStrings("nvidia-rtx-3090", res.device_id);
        try std.testing.expectEqualStrings("sm86", res.profile.gpu_family);
        try std.testing.expectEqual(@as(u32, 24), res.profile.vram_gb);
        try std.testing.expectEqual(qd.Vendor.nvidia, res.profile.vendor);

        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.UnknownDeviceId, qd.resolveDevice(a, io, .{
            .declared_device_id = "no-such-gpu",
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, &prompt));
        const msg = try prompt.formatRefusal(a);
        defer a.free(msg);
        try std.testing.expect(std.mem.indexOf(u8, msg, "unknown device id 'no-such-gpu'") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "nvidia-rtx-3090") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "apple-m5-max") != null);
    }

    // F6 + F8: forced recipe skips non-attested target checks on NAX Mac, refuses on non-NAX
    // naming recipe + ALL missing observed features; mismatch line names feature + origin.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "f6/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "f6/metal/m5-ultra-512.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\  gpu_family: apple10
        \\  memory_gb: 512
        \\  required_features: [nax_int8, nax_bf16]
        \\serve:
        \\  context: 131072
        \\
        ,
    });
    const f6_dir = try std.fmt.allocPrint(a, "{s}/f6", .{root});
    defer a.free(f6_dir);
    var set = try qd.loadRecipes(a, io, &.{f6_dir}, "serve", null);
    defer set.deinit(a);

    // Forced on 128 GB NAX Mac: skips `memory_gb: 512` check (F6), succeeds because nax_int8/nax_bf16 ARE observed.
    {
        var res = try qd.resolveDevice(a, io, .{
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &nax_mac,
        }, null);
        defer res.deinit(a);
        var diag: qd.SelectDiagnostic = .{};
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, "m5-ultra-512", null, &diag);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.forced, sel.rule);
        try std.testing.expectEqual(@as(usize, 1), sel.chain.len);
        try std.testing.expectEqualStrings("", diag.message());
    }

    // Forced on non-NAX Mac with declared apple-m5-ultra-80c: refuses with exact F6 message naming both features!
    {
        var res = try qd.resolveDevice(a, io, .{
            .declared_device_id = "apple-m5-ultra-80c",
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &non_nax_mac,
        }, null);
        defer res.deinit(a);
        // F8: feature origins appear in resolution (`nax_int8` present with `.declared` origin).
        try std.testing.expectEqual(@as(?qd.Origin, .declared), res.profile.featureOrigin("nax_int8"));

        var diag: qd.SelectDiagnostic = .{};
        try std.testing.expectError(
            error.AttestedFeatureNotObserved,
            qd.selectChain(a, &set, &res.profile, res.backend, "m5-ultra-512", null, &diag),
        );
        try std.testing.expectEqualStrings("recipe 'metal/m5-ultra-512' requires observed nax_int8, nax_bf16", diag.message());

        // Normal (non-forced) selectChain reports mismatch with `"nax_int8 (declared)"` (F8).
        var sel = try qd.selectChain(a, &set, &res.profile, res.backend, null, null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.none, sel.rule);
        try std.testing.expectEqual(@as(usize, 1), sel.mismatches.len);
        var det_buf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("nax_int8 (declared)", sel.mismatches[0].outcome.formatDetail(&det_buf).?);
    }
}

test "quickdevice: slc_exclusive_bytes optional u64 parsing, 0-omission, round-trip, and negative refusals (#483)" {
    const a = std.testing.allocator;

    // 1. Default profile has slc_exclusive_bytes == 0 and provenance == .missing; serializer omits key.
    var base: qd.DeviceProfile = .{};
    defer base.deinit(a);
    try std.testing.expectEqual(@as(u64, 0), base.slc_exclusive_bytes);
    try std.testing.expectEqual(qd.profile.Origin.missing, base.provenance.slc_exclusive_bytes);
    const base_yaml = try qd.serializeYaml(a, &base);
    defer a.free(base_yaml);
    try std.testing.expect(std.mem.indexOf(u8, base_yaml, "slc_exclusive_bytes") == null);

    // 2. Valid non-zero u64 parses cleanly, sets provenance, serializes, and round-trips.
    const slc_yaml =
        \\schema_version: 1
        \\name: m5-test
        \\slc_exclusive_bytes: 100663296
        \\
    ;
    var parsed = try qd.mergeDeclaredYaml(a, &base, slc_yaml);
    defer parsed.deinit(a);
    try std.testing.expectEqual(@as(u64, 100_663_296), parsed.slc_exclusive_bytes);
    try std.testing.expectEqual(qd.profile.Origin.declared, parsed.provenance.slc_exclusive_bytes);

    const emitted = try qd.serializeYaml(a, &parsed);
    defer a.free(emitted);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "slc_exclusive_bytes: 100663296\n") != null);

    var roundtrip = try qd.mergeDeclaredYaml(a, &base, emitted);
    defer roundtrip.deinit(a);
    try std.testing.expectEqual(@as(u64, 100_663_296), roundtrip.slc_exclusive_bytes);

    // 3. Zero parses cleanly as u64 = 0 and is omitted on serialization.
    var parsed_zero = try qd.mergeDeclaredYaml(a, &base, "schema_version: 1\nslc_exclusive_bytes: 0\n");
    defer parsed_zero.deinit(a);
    try std.testing.expectEqual(@as(u64, 0), parsed_zero.slc_exclusive_bytes);
    const emitted_zero = try qd.serializeYaml(a, &parsed_zero);
    defer a.free(emitted_zero);
    try std.testing.expect(std.mem.indexOf(u8, emitted_zero, "slc_exclusive_bytes") == null);

    // 4. Reject negative, float, string, and u64 overflow fail-closed.
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "schema_version: 1\nslc_exclusive_bytes: -1\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "schema_version: 1\nslc_exclusive_bytes: 12.5\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "schema_version: 1\nslc_exclusive_bytes: 96MiB\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "schema_version: 1\nslc_exclusive_bytes: 18446744073709551616\n"));

    // 5. Project overlay cannot elevate slc_exclusive_bytes.
    var proj_ov = try qd.parseOverlayYaml(a, "schema_version: 1\nslc_exclusive_bytes: 67108864\n");
    defer proj_ov.deinit(a);
    try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &base, &proj_ov, .project));
}

test "quickdevice (#962): devmatch resolveBackend checkAllAllocationFailures has no leak" {
    const a = std.testing.allocator;
    const gpus = [_]qd.devmatch.ProbeDeviceView{
        .{
            .id = "gpu0",
            .chip = "Test GPU 0",
            .endpoints = &.{ "rdna4", "hip", "cuda", "metal" },
        },
        .{
            .id = "gpu1",
            .chip = "Test GPU 1",
            .endpoints = &.{ "rdna4", "hip" },
        },
    };
    const host: qd.devmatch.HostProbeView = .{
        .host_chip = "Test Host",
        .gpus = &gpus,
    };
    const provided = [_][]const u8{ "rdna4", "hip", "cuda", "metal" };
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, h: qd.devmatch.HostProbeView, prov: []const []const u8) !void {
            var prompt: qd.devmatch.BackendChoicePrompt = .{};
            defer prompt.deinit(alloc);
            _ = qd.devmatch.resolveBackend(alloc, h, null, null, .{
                .provided = prov,
            }, &prompt) catch |err| switch (err) {
                error.BackendChoiceNeeded => return,
                else => return err,
            };
        }
    };
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ host, &provided });
}

test "quickdevice (#962): probe builders checkAllAllocationFailures have no leaks" {
    const a = std.testing.allocator;

    // 1. gpuEndpointsFromProfile
    {
        var p: qd.DeviceProfile = .{ .schema_version = qd.CURRENT_SCHEMA_VERSION, .source = .host };
        defer p.deinit(a);
        try p.addEndpoint(a, "rdna4");
        try p.addEndpoint(a, "hip");
        try p.addEndpoint(a, "cuda");
        try p.addEndpoint(a, "metal");
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, prof_ptr: *const qd.DeviceProfile) !void {
                const eps = try qd.probe.gpuEndpointsFromProfile(alloc, prof_ptr);
                qd.profile.freeStrList(alloc, eps);
            }
        };
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{&p});
    }

    // 2. buildLinuxHostProbe (gpus.len > 0 -> clone + toOwnedSlice)
    {
        const cards = [_]qd.probe.LinuxDrmCard{
            .{
                .card_index = 0,
                .pci_slot = "0000:01:00.0",
                .pci_vendor = 0x10de,
                .pci_device = 0x2900,
                .vram_bytes = 192 * 1024 * 1024 * 1024,
            },
        };
        const cpu_info: qd.probe.CpuInfoParsed = .{
            .model_name = "Test CPU",
            .cpu_cores = 16,
        };
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, ci: qd.probe.CpuInfoParsed, c: []const qd.probe.LinuxDrmCard) !void {
                var hp = try qd.probe.buildLinuxHostProbe(alloc, ci, "6.8", "560.0", .x86_64, c);
                hp.deinit(alloc);
            }
        };
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ cpu_info, &cards });
    }

    // 3. buildMacOsHostProbe (metal_devs empty -> fallback clone + allocPrint + append + toOwnedSlice)
    {
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator) !void {
                var hp = try qd.probe.buildMacOsHostProbe(alloc, "Apple M4 Max", 16, 128 * 1024 * 1024 * 1024, "15.0", .arm64, &.{});
                hp.deinit(alloc);
            }
        };
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{});
    }
}

test "quickdevice (#962): recipes loadRecipes and selectChain checkAllAllocationFailures" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "rdir/metal");
    try tmp.dir.writeFile(io, .{
        .sub_path = "rdir/metal/apple.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: apple
        \\serve:
        \\  context: 4096
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "rdir/loose-ignored.yaml",
        .data = "legacy: true\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "nvidia.yaml",
        .data =
        \\recipe:
        \\  schema: 2
        \\target:
        \\  vendor: nvidia
        \\serve:
        \\  context: 4096
        \\
        ,
    });
    const rdir_path = try std.fmt.allocPrint(a, "{s}/rdir", .{root});
    defer a.free(rdir_path);
    const nv_path = try std.fmt.allocPrint(a, "{s}/nvidia.yaml", .{root});
    defer a.free(nv_path);
    const paths = [_][]const u8{ rdir_path, nv_path };

    // 1. loadRecipes with both directory and file paths
    {
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, io_arg: std.Io, ps: []const []const u8) !void {
                var set = try qd.loadRecipes(alloc, io_arg, ps, "serve", null);
                set.deinit(alloc);
            }
        };
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ io, &paths });
    }

    // 2. selectChain with 1 matched recipe and 1 mismatched recipe
    {
        var set = try qd.loadRecipes(a, io, &paths, "serve", null);
        defer set.deinit(a);
        var dev = try qd.parseCompleteProfile(a, M5_ULTRA_YAML, null);
        defer dev.deinit(a);

        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, s: *const qd.recipes.RecipeSet, d: *const qd.DeviceProfile) !void {
                var sel = try qd.selectChain(alloc, s, d, "metal", null, null, null);
                sel.deinit(alloc);
            }
        };
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ &set, &dev });
    }
}

test "probeLinux (#962): failing allocator across fake sysfs DRM card has no slot_allocs leak" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "proc");
    try tmp.dir.createDirPath(io, "sys/class/drm/card0/device");
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/vendor", .data = "0x10de\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/device", .data = "0x2684\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/uevent", .data = "PCI_SLOT_NAME=0000:01:00.0\n" });

    const proc_root = try std.fmt.allocPrint(a, "{s}/proc", .{root});
    defer a.free(proc_root);
    const sys_root = try std.fmt.allocPrint(a, "{s}/sys", .{root});
    defer a.free(sys_root);

    const roots: qd.probe.LinuxProbeRoots = .{
        .proc_root = proc_root,
        .sys_root = sys_root,
        .allow_non_linux_for_test = true,
    };

    var fail_index: usize = 0;
    var saw_oom = false;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const res = qd.probe.probeLinux(failing.allocator(), roots);
        if (res) |hp_val| {
            var hp = hp_val;
            const gpus_len = hp.gpus.len;
            hp.deinit(failing.allocator());
            if (!failing.has_induced_failure) {
                try std.testing.expectEqual(@as(usize, 1), gpus_len);
                break;
            }
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            saw_oom = true;
        }
    }
    try std.testing.expect(saw_oom);
}

test "#826 S1c: macOS probe gpu_cores matches shipped m5-ultra-512 target, C ABI selectChain, and refusal wording" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. F1: macOS probe fills gpu_cores from live QdObservation (.host origin), matching shipped
    //    `recipes/metal/apple10-m5-ultra-512.yaml` target requirements against a probe-shaped profile (not a declared fixture).
    {
        var ultra_obs: qd.probe.QdObservation = .{
            .registry_id = 0x100000512,
            .recommended_working_set_size = 512 * 1024 * 1024 * 1024,
            .max_threadgroup_memory_length = 32 * 1024,
            .max_threads_per_threadgroup = 1024,
            .gpu_cores = 80,
            .os_major = 26,
            .os_minor = 2,
            .has_unified_memory = 1,
            .supports_apple7 = 1,
            .supports_apple8 = 1,
            .supports_apple9 = 1,
            .supports_apple10 = 1,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = 1,
            .os_at_least_macos_26 = 1,
            .os_at_least_macos_26_2 = 1,
        };
        ultra_obs.setName("Apple M5 Ultra");
        ultra_obs.setArchName("applegpu_g17d");
        var ultra_host = try qd.probe.buildMacOsHostProbe(
            a,
            "Apple M5 Ultra",
            32,
            512 * 1024 * 1024 * 1024,
            "26.2",
            .arm64,
            &.{ultra_obs},
        );
        defer ultra_host.deinit(a);
        try std.testing.expectEqual(@as(u32, 80), ultra_host.host_profile.gpu_cores);
        try std.testing.expectEqual(qd.Origin.host, ultra_host.host_profile.getOrigin(.gpu_cores));

        // Load the actual schema-2 fixture chain (including `chip: "Apple M5 Ultra"`, `gpu_cores: 80`,
        // `memory_gb: 512`, `simdgroup_matrix`, and NAX features) from disk so changes to the target
        // file are exercised directly against a probe-shaped profile (#826 S1c F1).
        const v2_dir = if (std.Io.Dir.cwd().statFile(std.testing.io, "packages/quickdevice/src/fixtures/recipes/metal/m5-ultra-512.yaml", .{})) |_|
            "packages/quickdevice/src/fixtures/recipes/metal"
        else |_|
            "src/fixtures/recipes/metal";
        var set = try qd.loadRecipes(a, std.testing.io, &.{v2_dir}, "serve", null);
        defer set.deinit(a);
        var sel = try qd.selectChain(a, &set, &ultra_host.host_profile, "metal", null, null, null);
        defer sel.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel.rule);
        try std.testing.expectEqual(@as(usize, 3), sel.chain.len);
        try std.testing.expectEqualStrings("metal/m5-ultra-512", set.recipes[sel.chain[sel.chain.len - 1]].name);

        // With 40 GPU cores (M5 Max), the 80-core M5 Ultra target does NOT match (falls back to apple-nax).
        ultra_obs.gpu_cores = 40;
        var max_host = try qd.probe.buildMacOsHostProbe(
            a,
            "Apple M5 Max",
            16,
            512 * 1024 * 1024 * 1024,
            "26.2",
            .arm64,
            &.{ultra_obs},
        );
        defer max_host.deinit(a);
        try std.testing.expectEqual(@as(u32, 40), max_host.host_profile.gpu_cores);
        var sel_max = try qd.selectChain(a, &set, &max_host.host_profile, "metal", null, null, null);
        defer sel_max.deinit(a);
        try std.testing.expectEqual(qd.recipes.ChainRule.matched, sel_max.rule);
        try std.testing.expectEqual(@as(usize, 2), sel_max.chain.len);
        try std.testing.expectEqualStrings("metal/apple-nax", set.recipes[sel_max.chain[sel_max.chain.len - 1]].name);
    }

    // 2. F4 + B1: C ABI `qs_device_select_yaml` routes through `loadRecipesFromBuffers` + `selectChain`
    //    using the single schema-2 grammar (`buffer/<n>` identity, refusing `recipe.name` and `extends:`,
    //    and refusing unattested NAX features on declared profiles).
    {
        const declared_m5 =
            \\schema_version: 1
            \\device_id: apple-m5
            \\vendor: apple
            \\os: macos
            \\arch: arm64
            \\gpu_family: apple10
            \\endpoints: [metal]
            \\features: [metal4, nax_int8, simdgroup_matrix]
            \\
        ;
        const h = qd.c_abi.qs_device_load_yaml(declared_m5.ptr, declared_m5.len).?;
        defer qd.c_abi.qs_device_free(h);

        // Single-recipe selection: unattested NAX recipe does not match a declared profile.
        const nax_v2 =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: apple
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\  required_features: [simdgroup_matrix, metal4, nax_int8]
            \\
        ;
        const nax_docs = [_][*]const u8{nax_v2.ptr};
        const nax_lens = [_]usize{nax_v2.len};
        var nax_idx: usize = 0;
        var nax_reason: ?[*:0]u8 = null;
        try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_select_yaml(h, &nax_docs, &nax_lens, 1, &nax_idx, &nax_reason));
        defer if (nax_reason != null) qd.c_abi.qs_device_free_string(nax_reason);
        try std.testing.expectEqual(std.math.maxInt(usize), nax_idx);
        try std.testing.expect(nax_reason != null);

        // Disjoint single-recipe buffers select the matching non-NAX Apple recipe (`buffer/1`).
        const amd_v2 =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: amd
            \\  endpoint: rdna4
            \\
        ;
        const apple_v2 =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: apple
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\  required_features: [simdgroup_matrix]
            \\
        ;
        const docs = [_][*]const u8{ amd_v2.ptr, apple_v2.ptr };
        const lens = [_]usize{ amd_v2.len, apple_v2.len };
        var idx: usize = 0;
        var reason: ?[*:0]u8 = null;
        try std.testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_select_yaml(h, &docs, &lens, docs.len, &idx, &reason));
        defer if (reason != null) qd.c_abi.qs_device_free_string(reason);
        try std.testing.expectEqual(@as(usize, 1), idx);
        try std.testing.expect(reason == null);
    }

    // 3. UnsupportedEndpoint vs BackendChoiceNeeded refusal wording (#826 S1c).
    {
        var m4_obs: qd.probe.QdObservation = .{
            .registry_id = 0x100000100,
            .recommended_working_set_size = 32 * 1024 * 1024 * 1024,
            .has_unified_memory = 1,
            .supports_apple9 = 1,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = 1,
        };
        m4_obs.setName("Apple M4");
        m4_obs.setArchName("applegpu_g16g");
        var mac_host = try qd.probe.buildMacOsHostProbe(a, "Apple M4", 10, 32 * 1024 * 1024 * 1024, "15.4", .arm64, &.{m4_obs});
        defer mac_host.deinit(a);

        // UnsupportedEndpoint prints the `--device` hint and list, NEVER "Specify --endpoint".
        var prompt_u: qd.BackendChoicePrompt = .{};
        defer prompt_u.deinit(a);
        try std.testing.expectError(
            error.UnsupportedEndpoint,
            qd.resolveDevice(a, io, .{
                .explicit_endpoint = "cuda",
                .provided = &.{ "metal", "cuda" },
                .synthetic_host = &mac_host,
            }, &prompt_u),
        );
        const msg_u = try prompt_u.formatRefusal(a);
        defer a.free(msg_u);
        try std.testing.expect(std.mem.indexOf(u8, msg_u, "pass --device <profile.yaml>") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg_u, "Specify --endpoint") == null);

        // BackendChoiceNeeded (2 GPU devices) keeps the "Specify --endpoint" line.
        const cpu: qd.probe.CpuInfoParsed = .{ .model_name = "AMD EPYC", .cpu_cores = 16 };
        const cards = [_]qd.probe.LinuxDrmCard{
            .{ .card_index = 0, .pci_vendor = 0x10de, .pci_device = 0x2204, .vram_bytes = 24 * 1024 * 1024 * 1024, .pci_slot = "0000:01:00.0" },
            .{ .card_index = 1, .pci_vendor = 0x1002, .pci_device = 0x7550, .vram_bytes = 16 * 1024 * 1024 * 1024, .pci_slot = "0000:02:00.0" },
        };
        var multi = try qd.probe.buildLinuxHostProbe(a, cpu, "6.12", "", .x86_64, &cards);
        defer multi.deinit(a);
        var prompt_c: qd.BackendChoicePrompt = .{};
        defer prompt_c.deinit(a);
        try std.testing.expectError(
            error.BackendChoiceNeeded,
            qd.resolveDevice(a, io, .{
                .provided = &.{ "cuda", "rdna4", "hip" },
                .synthetic_host = &multi,
            }, &prompt_c),
        );
        const msg_c = try prompt_c.formatRefusal(a);
        defer a.free(msg_c);
        try std.testing.expect(std.mem.indexOf(u8, msg_c, "Specify --endpoint") != null);
    }

    // 4. #366/#687 Proof Test 11: C ABI qs_device_load_file refuses any path ending in quickdevice.yaml
    //    (case-insensitive), even when holding the narrowing template.
    {
        var tmp_ov = std.testing.tmpDir(.{});
        defer tmp_ov.cleanup();
        const ov_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp_ov.sub_path});
        defer a.free(ov_root);
        try tmp_ov.dir.writeFile(io, .{
            .sub_path = "quickdevice.yaml",
            .data = "schema_version: 1\noverrides: {}\n",
        });
        const ov_path = try std.fmt.allocPrint(a, "{s}/quickdevice.yaml", .{ov_root});
        defer a.free(ov_path);
        const ov_path_z = try a.dupeSentinel(u8, ov_path, 0);
        defer a.free(ov_path_z);

        try std.testing.expect(qd.c_abi.qs_device_load_file(ov_path_z.ptr) == null);
        const err_str = std.mem.span(qd.c_abi.qs_device_last_error());
        try std.testing.expect(std.mem.indexOf(u8, err_str, "narrowing project overlay") != null);

        // Also check isProjectOverlayName case-insensitivity and userOverlayPath absolute HOME guard.
        try std.testing.expect(qd.isProjectOverlayName("quickdevice.yaml"));
        try std.testing.expect(qd.isProjectOverlayName("sub/QuickDevice.YAML"));
        try std.testing.expect(!qd.isProjectOverlayName("device.yaml"));
        try std.testing.expect((try qd.userOverlayPath(a, ".")) == null);
        try std.testing.expect((try qd.userOverlayPath(a, "relative/home")) == null);
        const abs_u = (try qd.userOverlayPath(a, "/tmp/h")).?;
        defer a.free(abs_u);
        try std.testing.expectEqualStrings("/tmp/h/.quickdevice/device.yaml", abs_u);
    }
}

test "#306 slice A (P55/M32): discrete Metal vram_gb derives from total memory, never working set" {
    const a = std.testing.allocator;
    var p: qd.DeviceProfile = .{ .source = .host };
    defer p.deinit(a);

    var obs: qd.probe.QdObservation = .{
        .memory_size_bytes = 64 * 1024 * 1024 * 1024,
        .recommended_working_set_size = 48 * 1024 * 1024 * 1024,
        .max_buffer_length = 32 * 1024 * 1024 * 1024,
        .has_unified_memory = 0,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
    };
    obs.setName("Discrete Metal GPU");
    try qd.probe.applyMetalProbe(a, &p, obs);

    // P55/M32: vram_gb must be derived from total addressable memory (64 GiB),
    // never from recommended_working_set_size (48 GiB).
    try std.testing.expectEqual(@as(u32, 64), p.vram_gb);
    try std.testing.expectEqual(qd.Origin.derived, p.getOrigin(.vram_gb));
    try std.testing.expectEqual(@as(u64, 64 * 1024 * 1024 * 1024), p.total_memory_bytes);
    try std.testing.expectEqual(qd.Origin.host, p.getOrigin(.total_memory_bytes));
    try std.testing.expectEqual(@as(u64, 48 * 1024 * 1024 * 1024), p.recommended_working_set_bytes);
    try std.testing.expectEqual(qd.Origin.metal, p.getOrigin(.recommended_working_set_bytes));
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024 * 1024), p.max_buffer_bytes);
    try std.testing.expectEqual(qd.Origin.metal, p.getOrigin(.max_buffer_bytes));
    try std.testing.expect(!p.standalone);
    try p.checkPresence();
}

test "#306 slice A: macOS + Linux (KFD APU vs discrete DRM) single-source page & memory facts" {
    const a = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;

    // Single-owner page-size validation and derivedWorkingSet (7/8 of total).
    try std.testing.expect(qd.isValidPageSize(4096));
    try std.testing.expect(qd.isValidPageSize(16384));
    try std.testing.expect(qd.isValidPageSize(65536));
    try std.testing.expect(!qd.isValidPageSize(0));
    try std.testing.expect(!qd.isValidPageSize(2048));
    try std.testing.expect(!qd.isValidPageSize(12288));
    try std.testing.expect(!qd.isValidPageSize(131072));
    try std.testing.expect(qd.isValidPageSize(qd.hostPageSize()));
    try std.testing.expectEqual(@as(u64, 0), qd.derivedWorkingSet(0));
    try std.testing.expectEqual(@as(u64, 14 * gib), qd.derivedWorkingSet(16 * gib));
    try std.testing.expectEqual(@as(u64, 112 * gib), qd.derivedWorkingSet(128 * gib));

    // macOS unified probe stamps page_size, total_memory_bytes, max_buffer_bytes, recommended_working_set_bytes.
    var mac_obs: qd.probe.QdObservation = .{
        .registry_id = 0x100000123,
        .memory_size_bytes = 128 * gib,
        .max_buffer_length = 96 * gib,
        .recommended_working_set_size = 104 * gib,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    mac_obs.setName("Apple M5 Max");
    mac_obs.setArchName("applegpu_g17s");
    var mac_host = try qd.probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, 128 * gib, "26.2", .arm64, &.{mac_obs});
    defer mac_host.deinit(a);
    try std.testing.expectEqual(qd.hostPageSize(), mac_host.host_profile.page_size);
    try std.testing.expectEqual(qd.Origin.host, mac_host.host_profile.getOrigin(.page_size));
    try std.testing.expectEqual(@as(u64, 128 * gib), mac_host.host_profile.total_memory_bytes);
    try std.testing.expectEqual(qd.Origin.host, mac_host.host_profile.getOrigin(.total_memory_bytes));
    try std.testing.expectEqual(@as(u32, 128), mac_host.host_profile.vram_gb);
    try std.testing.expectEqual(qd.Origin.derived, mac_host.host_profile.getOrigin(.vram_gb));
    try std.testing.expectEqual(@as(u64, 96 * gib), mac_host.host_profile.max_buffer_bytes);
    try std.testing.expectEqual(qd.Origin.metal, mac_host.host_profile.getOrigin(.max_buffer_bytes));
    try std.testing.expectEqual(@as(u64, 104 * gib), mac_host.host_profile.recommended_working_set_bytes);
    try std.testing.expectEqual(qd.Origin.metal, mac_host.host_profile.getOrigin(.recommended_working_set_bytes));
    try std.testing.expect(!mac_host.host_profile.standalone);

    // Linux KFD APU uses /proc/meminfo MemTotal (128 GiB), NOT the 512 MiB UMA carveout in DRM.
    const kfd_apu_props = qd.probe.parseKfdProperties(
        \\drm_render_minor 128
        \\gfx_target_version 110501
        \\cpu_cores_count 16
        \\simd_count 160
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\
    );
    try std.testing.expect(kfd_apu_props.isApu());
    const mem_bytes = qd.parseProcMeminfoBytes("MemTotal:       134217728 kB\nMemFree:        100000000 kB\n");
    try std.testing.expectEqual(@as(u64, 128 * gib), mem_bytes);
    var apu_host = try qd.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 16, .model_name = "AMD Ryzen AI Max" },
        "6.14.0",
        "",
        .x86_64,
        mem_bytes,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:c4:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x1586,
            .vram_bytes = 512 * 1024 * 1024, // 512 MiB BIOS carveout must be ignored for APU
            .kfd = kfd_apu_props,
        }},
    );
    defer apu_host.deinit(a);
    try std.testing.expectEqual(qd.hostPageSize(), apu_host.host_profile.page_size);
    try std.testing.expect(apu_host.host_profile.unified_memory);
    try std.testing.expectEqual(@as(u64, 128 * gib), apu_host.host_profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u32, 128), apu_host.host_profile.vram_gb);
    try std.testing.expectEqual(@as(u64, 128 * gib), apu_host.host_profile.max_buffer_bytes);
    try std.testing.expectEqual(qd.Origin.derived, apu_host.host_profile.getOrigin(.max_buffer_bytes));
    try std.testing.expectEqual(@as(u64, 112 * gib), apu_host.host_profile.recommended_working_set_bytes);
    try std.testing.expectEqual(qd.Origin.derived, apu_host.host_profile.getOrigin(.recommended_working_set_bytes));
    try std.testing.expect(!apu_host.host_profile.standalone);

    // Linux discrete AMD DRM uses DRM mem_info_vram_total (16 GiB), NOT host MemTotal (64 GiB).
    const kfd_disc_props = qd.probe.parseKfdProperties(
        \\drm_render_minor 128
        \\gfx_target_version 120001
        \\cpu_cores_count 0
        \\simd_count 256
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\
    );
    try std.testing.expect(!kfd_disc_props.isApu());
    var disc_host = try qd.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 16, .model_name = "AMD Ryzen 9" },
        "6.14.0",
        "",
        .x86_64,
        64 * gib,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:01:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x7550,
            .vram_bytes = 16 * gib,
            .kfd = kfd_disc_props,
        }},
    );
    defer disc_host.deinit(a);
    try std.testing.expect(!disc_host.host_profile.unified_memory);
    try std.testing.expectEqual(@as(u64, 16 * gib), disc_host.host_profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u32, 16), disc_host.host_profile.vram_gb);
    try std.testing.expectEqual(@as(u64, 16 * gib), disc_host.host_profile.max_buffer_bytes);
    try std.testing.expectEqual(@as(u64, 14 * gib), disc_host.host_profile.recommended_working_set_bytes);

    // Unknown capacity facts stay `.missing` (never filled from catalog), and a KFD APU whose
    // /proc/meminfo MemTotal is 0 leaves vram_gb missing instead of falling back to the 512 MiB
    // DRM UMA carveout.
    var unknown_cap = try qd.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 8, .model_name = "CPU" },
        "6.14.0",
        "",
        .x86_64,
        0,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:01:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x7550,
            .vram_bytes = 0,
            .kfd = kfd_disc_props,
        }},
    );
    defer unknown_cap.deinit(a);
    try std.testing.expect(!unknown_cap.host_profile.present(.total_memory_bytes));
    try std.testing.expect(!unknown_cap.host_profile.present(.vram_gb));
    try std.testing.expect(!unknown_cap.host_profile.present(.max_buffer_bytes));
    try std.testing.expect(!unknown_cap.host_profile.present(.recommended_working_set_bytes));

    var apu_no_meminfo = try qd.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 16, .model_name = "AMD Ryzen AI Max" },
        "6.14.0",
        "",
        .x86_64,
        0,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:c4:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x1586,
            .vram_bytes = 512 * 1024 * 1024,
            .kfd = kfd_apu_props,
        }},
    );
    defer apu_no_meminfo.deinit(a);
    try std.testing.expect(!apu_no_meminfo.host_profile.present(.total_memory_bytes));
    try std.testing.expect(!apu_no_meminfo.host_profile.present(.vram_gb));
    try std.testing.expectEqual(@as(u32, 0), apu_no_meminfo.host_profile.vram_gb);
    try std.testing.expect(!apu_no_meminfo.host_profile.present(.max_buffer_bytes));
    try std.testing.expect(!apu_no_meminfo.host_profile.present(.recommended_working_set_bytes));
}

test "#306 slice A: overlay rules (page_size never overridden, narrow-only capacities keep probe origin + narrowed_by, standalone flag)" {
    const a = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;

    var probed: qd.DeviceProfile = .{ .source = .host };
    defer probed.deinit(a);
    try probed.setField(a, .vendor, .apple, .host);
    try probed.setField(a, .os, .macos, .host);
    try probed.setField(a, .arch, .arm64, .host);
    try probed.setField(a, .page_size, 16384, .host);
    try probed.setField(a, .total_memory_bytes, 128 * gib, .host);
    try probed.setField(a, .vram_gb, 128, .derived);
    try probed.setField(a, .max_buffer_bytes, 64 * gib, .metal);
    try probed.setField(a, .recommended_working_set_bytes, 96 * gib, .metal);
    try probed.addEndpointWithOrigin(a, "metal", .metal);

    // 1. Differing page_size fails on user/env/explicit/declared overlays; invalid page_size fails at parse.
    for ([_]qd.Origin{ .user, .environment, .explicit, .declared }) |orig| {
        var ov_bad_ps = try qd.parseOverlayYaml(a, "page_size: 4096\n");
        defer ov_bad_ps.deinit(a);
        try std.testing.expectError(error.OverlayPageSizeMismatch, qd.yaml.mergeFrom(a, &probed, &ov_bad_ps, orig));
    }
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "page_size: 2048\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "page_size: 12288\n"));
    try std.testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "page_size: 131072\n"));
    {
        var ov_proj_ps = try qd.parseOverlayYaml(a, "page_size: 4096\n");
        defer ov_proj_ps.deinit(a);
        try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &ov_proj_ps, .project));
    }
    // Equal page_size is a no-op keeping `.host` origin.
    {
        var ov_same_ps = try qd.parseOverlayYaml(a, "page_size: 16384\n");
        defer ov_same_ps.deinit(a);
        var m = try qd.yaml.mergeFrom(a, &probed, &ov_same_ps, .user);
        defer m.deinit(a);
        try std.testing.expectEqual(@as(u64, 16384), m.page_size);
        try std.testing.expectEqual(qd.Origin.host, m.getOrigin(.page_size));
    }

    // 2. total_memory_bytes can never be changed (higher or lower) by overlay, and vram_gb on
    //    a non-standalone base with total_memory_bytes must match bytesToMemoryGb(total).
    {
        var ov_hi = try qd.parseOverlayYaml(a, "total_memory_bytes: 274877906944\n");
        defer ov_hi.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_hi, .user));
        var ov_lo = try qd.parseOverlayYaml(a, "total_memory_bytes: 68719476736\n");
        defer ov_lo.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_lo, .user));

        var ov_vram_hi = try qd.parseOverlayYaml(a, "vram_gb: 512\n");
        defer ov_vram_hi.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_vram_hi, .user));
        var ov_vram_lo = try qd.parseOverlayYaml(a, "vram_gb: 64\n");
        defer ov_vram_lo.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_vram_lo, .environment));

        var ov_vram_eq = try qd.parseOverlayYaml(a, "vram_gb: 128\n");
        defer ov_vram_eq.deinit(a);
        var m_vram = try qd.yaml.mergeFrom(a, &probed, &ov_vram_eq, .user);
        defer m_vram.deinit(a);
        try std.testing.expectEqual(@as(u32, 128), m_vram.vram_gb);
        try std.testing.expectEqual(qd.Origin.derived, m_vram.getOrigin(.vram_gb));
    }

    // 3. Narrowing max_buffer_bytes & recommended_working_set_bytes keeps probe origin and records `narrowed_by` (R1).
    {
        var ov_user = try qd.parseOverlayYaml(a,
            \\max_buffer_bytes: 34359738368
            \\recommended_working_set_bytes: 68719476736
            \\
        );
        defer ov_user.deinit(a);
        var after_user = try qd.yaml.mergeFrom(a, &probed, &ov_user, .user);
        defer after_user.deinit(a);
        try std.testing.expectEqual(@as(u64, 32 * gib), after_user.max_buffer_bytes);
        try std.testing.expectEqual(qd.Origin.metal, after_user.getOrigin(.max_buffer_bytes));
        try std.testing.expectEqual(qd.Origin.user, after_user.narrowed_by.max_buffer_bytes);
        try std.testing.expectEqual(@as(u64, 64 * gib), after_user.recommended_working_set_bytes);
        try std.testing.expectEqual(qd.Origin.metal, after_user.getOrigin(.recommended_working_set_bytes));
        try std.testing.expectEqual(qd.Origin.user, after_user.narrowed_by.recommended_working_set_bytes);
        try std.testing.expect(!after_user.standalone);
        try after_user.checkPresence();

        // Project overlay may further narrow (32G -> 16G), never widen back to 48G.
        var ov_proj_narrow = try qd.parseOverlayYaml(a, "max_buffer_bytes: 17179869184\n");
        defer ov_proj_narrow.deinit(a);
        var after_proj = try qd.yaml.mergeFrom(a, &after_user, &ov_proj_narrow, .project);
        defer after_proj.deinit(a);
        try std.testing.expectEqual(@as(u64, 16 * gib), after_proj.max_buffer_bytes);
        try std.testing.expectEqual(qd.Origin.metal, after_proj.getOrigin(.max_buffer_bytes));
        try std.testing.expectEqual(qd.Origin.project, after_proj.narrowed_by.max_buffer_bytes);

        var ov_proj_widen = try qd.parseOverlayYaml(a, "max_buffer_bytes: 51539607552\n");
        defer ov_proj_widen.deinit(a);
        try std.testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &after_user, &ov_proj_widen, .project));
    }

    // 4. Widening on operator overlay refuses with OverlayCapacityElevation.
    {
        var ov_widen_mb = try qd.parseOverlayYaml(a, "max_buffer_bytes: 137438953472\n");
        defer ov_widen_mb.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_widen_mb, .user));
        var ov_widen_ws = try qd.parseOverlayYaml(a, "recommended_working_set_bytes: 137438953472\n");
        defer ov_widen_ws.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &probed, &ov_widen_ws, .environment));
    }

    // 5. Overlay cannot fill missing capacity facts on a probed profile.
    {
        var partial: qd.DeviceProfile = .{ .source = .host };
        defer partial.deinit(a);
        try partial.setField(a, .vendor, .apple, .host);
        try partial.setField(a, .os, .macos, .host);

        var ov_ps = try qd.parseOverlayYaml(a, "page_size: 16384\n");
        defer ov_ps.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &partial, &ov_ps, .user));

        var ov_tm = try qd.parseOverlayYaml(a, "total_memory_bytes: 68719476736\n");
        defer ov_tm.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &partial, &ov_tm, .user));

        var ov_mb = try qd.parseOverlayYaml(a, "max_buffer_bytes: 34359738368\n");
        defer ov_mb.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &partial, &ov_mb, .user));

        var ov_ws = try qd.parseOverlayYaml(a, "recommended_working_set_bytes: 34359738368\n");
        defer ov_ws.deinit(a);
        try std.testing.expectError(error.OverlayCapacityElevation, qd.yaml.mergeFrom(a, &partial, &ov_ws, .user));
    }

    // 6. Standalone declared profiles are marked `standalone = true`, round-trip YAML/JSON, and catalogEntryToProfile sets standalone.
    {
        const standalone_yaml =
            \\schema_version: 1
            \\device_id: offline-m5-ultra
            \\vendor: apple
            \\os: macos
            \\arch: arm64
            \\page_size: 16384
            \\total_memory_bytes: 549755813888
            \\max_buffer_bytes: 412316860416
            \\recommended_working_set_bytes: 481036337152
            \\endpoints: [metal]
            \\
        ;
        var sp = try qd.parseCompleteProfile(a, standalone_yaml, null);
        defer sp.deinit(a);
        try std.testing.expect(sp.standalone);
        try std.testing.expectEqual(@as(u64, 16384), sp.page_size);
        try std.testing.expectEqual(@as(u64, 512 * gib), sp.total_memory_bytes);
        try std.testing.expectEqual(@as(u64, 384 * gib), sp.max_buffer_bytes);
        try std.testing.expectEqual(@as(u64, 448 * gib), sp.recommended_working_set_bytes);

        const emitted = try qd.serializeYaml(a, &sp);
        defer a.free(emitted);
        var reparsed = try qd.parseCompleteProfile(a, emitted, null);
        defer reparsed.deinit(a);
        try std.testing.expect(reparsed.standalone);
        try std.testing.expectEqual(sp.page_size, reparsed.page_size);
        try std.testing.expectEqual(sp.total_memory_bytes, reparsed.total_memory_bytes);
        try std.testing.expectEqual(sp.max_buffer_bytes, reparsed.max_buffer_bytes);
        try std.testing.expectEqual(sp.recommended_working_set_bytes, reparsed.recommended_working_set_bytes);

        const json = try qd.toJson(a, &sp);
        defer a.free(json);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"page_size\": 16384") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"standalone\": true") != null);
        try std.testing.expect(std.mem.indexOf(u8, json, "\"narrowed_by\":") != null);

        // Merging a standalone identity-changing profile onto a live probe preserves planning and marks standalone.
        var planned = try qd.yaml.mergeDeclaredProfile(a, &probed, &sp);
        defer planned.deinit(a);
        try std.testing.expect(planned.standalone);
        try std.testing.expectEqualStrings("offline-m5-ultra", planned.device_id);
        try std.testing.expectEqual(@as(u64, 512 * gib), planned.total_memory_bytes);

        // Catalog entry profiles are standalone.
        var cat_prof = try qd.catalogEntryToProfile(a, &qd.CATALOG[0]);
        defer cat_prof.deinit(a);
        try std.testing.expect(cat_prof.standalone);
    }

    // 7. checkPresence refuses invalid page_size or dangling narrowed_by.
    {
        var bad_ps: qd.DeviceProfile = .{};
        bad_ps.page_size = 12345;
        bad_ps.provenance.page_size = .host;
        try std.testing.expectError(error.InconsistentProfile, bad_ps.checkPresence());

        var bad_nb: qd.DeviceProfile = .{};
        bad_nb.narrowed_by.max_buffer_bytes = .user;
        try std.testing.expectError(error.InconsistentProfile, bad_nb.checkPresence());
    }
}

test "#306 slice A: probeLinux reads /proc/meminfo for KFD APU and mem_info_vram_total for discrete DRM" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const gib: u64 = 1024 * 1024 * 1024;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    try tmp.dir.createDirPath(io, "proc/sys/kernel");
    try tmp.dir.createDirPath(io, "sys/class/kfd/kfd/topology/nodes/1");
    try tmp.dir.createDirPath(io, "sys/class/kfd/kfd/topology/nodes/2");
    try tmp.dir.createDirPath(io, "sys/class/drm/card0/device/drm/renderD128");
    try tmp.dir.createDirPath(io, "sys/class/drm/card1/device/drm/renderD129");

    try tmp.dir.writeFile(io, .{ .sub_path = "proc/cpuinfo", .data = "processor : 0\nmodel name : AMD Ryzen\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proc/sys/kernel/osrelease", .data = "6.14.0\n" });
    // 128 GiB host MemTotal
    try tmp.dir.writeFile(io, .{ .sub_path = "proc/meminfo", .data = "MemTotal:       134217728 kB\n" });

    // card0: KFD APU node 1 (cpu_cores_count=16) with 512 MiB UMA carveout in DRM
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/vendor", .data = "0x1002\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/device", .data = "0x1586\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/mem_info_vram_total", .data = "536870912\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card0/device/uevent", .data = "PCI_SLOT_NAME=0000:c4:00.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sys/class/kfd/kfd/topology/nodes/1/properties",
        .data = "drm_render_minor 128\ngfx_target_version 110501\ncpu_cores_count 16\nsimd_count 160\nsimd_per_cu 4\n",
    });

    // card1: discrete AMD GPU node 2 (cpu_cores_count=0) with 16 GiB VRAM in DRM
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card1/device/vendor", .data = "0x1002\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card1/device/device", .data = "0x7550\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card1/device/mem_info_vram_total", .data = "17179869184\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/drm/card1/device/uevent", .data = "PCI_SLOT_NAME=0000:01:00.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sys/class/kfd/kfd/topology/nodes/2/properties",
        .data = "drm_render_minor 129\ngfx_target_version 120001\ncpu_cores_count 0\nsimd_count 256\nsimd_per_cu 4\n",
    });

    const proc_root = try std.fmt.allocPrint(a, "{s}/proc", .{root});
    defer a.free(proc_root);
    const sys_root = try std.fmt.allocPrint(a, "{s}/sys", .{root});
    defer a.free(sys_root);

    var hp = try qd.probe.probeLinux(a, .{
        .proc_root = proc_root,
        .sys_root = sys_root,
        .allow_non_linux_for_test = true,
    });
    defer hp.deinit(a);

    const apu = hp.findGpuById("0000:c4:00.0").?;
    try std.testing.expectEqual(@as(u64, 128 * gib), apu.profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u64, 128 * gib), apu.profile.max_buffer_bytes);
    try std.testing.expectEqual(@as(u64, 112 * gib), apu.profile.recommended_working_set_bytes);
    try std.testing.expectEqual(@as(u32, 128), apu.profile.vram_gb);

    const disc = hp.findGpuById("0000:01:00.0").?;
    try std.testing.expectEqual(@as(u64, 16 * gib), disc.profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u64, 16 * gib), disc.profile.max_buffer_bytes);
    try std.testing.expectEqual(@as(u64, 14 * gib), disc.profile.recommended_working_set_bytes);
    try std.testing.expectEqual(@as(u32, 16), disc.profile.vram_gb);
}

test "mergeDeclaredProfile: neither same-platform nor cross-vendor branch copies host os or arch" {
    const a = std.testing.allocator;
    const io = std.testing.io;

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
    var mac_host = try qd.probe.buildMacOsHostProbe(a, "Apple M4", 10, 32 * 1024 * 1024 * 1024, "15.4", .arm64, &.{m4_info});
    defer mac_host.deinit(a);

    // 1. Same-platform branch (identity declared, no os/arch): os and arch stay .unknown / .missing.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\vendor: apple
            \\device_id: m4-no-os
            \\endpoints: [metal]
            \\
        , null);
        defer decl.deinit(a);
        var merged = try qd.yaml.mergeDeclaredProfile(a, &mac_host.host_profile, &decl);
        defer merged.deinit(a);
        try std.testing.expectEqual(qd.Os.unknown, merged.os);
        try std.testing.expectEqual(qd.Arch.unknown, merged.arch);
        try std.testing.expectEqual(qd.Origin.missing, merged.getOrigin(.os));
        try std.testing.expectEqual(qd.Origin.missing, merged.getOrigin(.arch));
    }

    // 2. Same-platform branch (no identity declared, e.g. tags only): os and arch still stay .unknown / .missing.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\tags: [qualification-host]
            \\
        , null);
        defer decl.deinit(a);
        var merged = try qd.yaml.mergeDeclaredProfile(a, &mac_host.host_profile, &decl);
        defer merged.deinit(a);
        try std.testing.expectEqual(qd.Os.unknown, merged.os);
        try std.testing.expectEqual(qd.Arch.unknown, merged.arch);
        try std.testing.expectEqual(qd.Origin.missing, merged.getOrigin(.os));
        try std.testing.expectEqual(qd.Origin.missing, merged.getOrigin(.arch));
    }

    // 3. Cross-vendor branch (catalog nvidia-h100 on a Mac): os and arch stay .unknown / .missing.
    {
        var res = try qd.resolveDevice(a, io, .{
            .declared_device_id = "nvidia-h100",
            .provided = &.{ "cuda", "cpu" },
            .synthetic_host = &mac_host,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqualStrings("cuda", res.backend);
        try std.testing.expectEqual(qd.Os.unknown, res.profile.os);
        try std.testing.expectEqual(qd.Arch.unknown, res.profile.arch);
        try std.testing.expectEqual(qd.Origin.missing, res.profile.getOrigin(.os));
        try std.testing.expectEqual(qd.Origin.missing, res.profile.getOrigin(.arch));
    }

    // 4. Cross-vendor partial declaration (os declared, arch omitted): os kept, arch stays .unknown.
    {
        var decl = try qd.parseCompleteProfile(a,
            \\schema_version: 1
            \\vendor: nvidia
            \\os: linux
            \\endpoints: [cuda]
            \\
        , null);
        defer decl.deinit(a);
        var merged = try qd.yaml.mergeDeclaredProfile(a, &mac_host.host_profile, &decl);
        defer merged.deinit(a);
        try std.testing.expectEqual(qd.Os.linux, merged.os);
        try std.testing.expectEqual(qd.Origin.declared, merged.getOrigin(.os));
        try std.testing.expectEqual(qd.Arch.unknown, merged.arch);
        try std.testing.expectEqual(qd.Origin.missing, merged.getOrigin(.arch));
    }

    // 5. Explicit declared os/arch (Apple catalog id and explicit file) are preserved as .declared.
    {
        var res = try qd.resolveDevice(a, io, .{
            .declared_device_id = "apple-m4",
            .provided = &.{ "metal", "cpu" },
            .synthetic_host = &mac_host,
        }, null);
        defer res.deinit(a);
        try std.testing.expectEqual(qd.Os.macos, res.profile.os);
        try std.testing.expectEqual(qd.Arch.arm64, res.profile.arch);
        try std.testing.expectEqual(qd.Origin.declared, res.profile.getOrigin(.os));
        try std.testing.expectEqual(qd.Origin.declared, res.profile.getOrigin(.arch));
    }
}

test "#866: qs_device_load_yaml and qs_device_load_file refuse overlay keys and retired aliases with matching diagnostics" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const overlay_doc = "schema_version: 1\nendpoints: [metal]\nadd_features: [nax_int8]\n";
    const alias_doc = "schema_version: 1\nid: apple-m5\nendpoints: [metal]\n";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(tmp_root);
    try tmp.dir.writeFile(io, .{ .sub_path = "overlay_bad.yaml", .data = overlay_doc });
    try tmp.dir.writeFile(io, .{ .sub_path = "alias_bad.yaml", .data = alias_doc });

    const cases = [_]struct {
        doc: []const u8,
        file: []const u8,
        want_key: []const u8,
        want_tok: []const u8,
    }{
        .{ .doc = overlay_doc, .file = "overlay_bad.yaml", .want_key = "add_features", .want_tok = "overlay" },
        .{ .doc = alias_doc, .file = "alias_bad.yaml", .want_key = "id", .want_tok = "device_id" },
    };

    for (cases) |c| {
        try std.testing.expect(qd.c_abi.qs_device_load_yaml(c.doc.ptr, c.doc.len) == null);
        const yaml_err = try a.dupe(u8, lastErrSlice());
        defer a.free(yaml_err);
        try std.testing.expect(std.mem.indexOf(u8, yaml_err, c.want_key) != null);
        try std.testing.expect(std.mem.indexOf(u8, yaml_err, c.want_tok) != null);

        const fpath_z = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ tmp_root, c.file }, 0);
        defer a.free(fpath_z);
        try std.testing.expect(qd.c_abi.qs_device_load_file(fpath_z.ptr) == null);
        const file_err = try a.dupe(u8, lastErrSlice());
        defer a.free(file_err);
        try std.testing.expect(std.mem.indexOf(u8, file_err, c.want_key) != null);
        try std.testing.expect(std.mem.indexOf(u8, file_err, c.want_tok) != null);

        // Both loaders surface the same `(key: reason)` diagnostic tail from parseCompleteProfile.
        const yaml_tail = yaml_err[std.mem.indexOf(u8, yaml_err, "parse failed").?..];
        const file_tail = file_err[std.mem.indexOf(u8, file_err, "parse failed").?..];
        try std.testing.expectEqualStrings(file_tail, yaml_tail);
    }
}

test "#866: toJson emits every ScalarField key and matches Provenance names" {
    const a = std.testing.allocator;
    var p = try qd.profile.testProfile(a, .{
        .name = "M5 Max",
        .device_id = "apple-m5-max",
        .chip = "Apple M5 Max",
        .vendor = qd.Vendor.apple,
        .arch = qd.Arch.arm64,
        .os = qd.Os.macos,
        .gpu_family = "apple10",
        .gpu_cores = @as(u32, 40),
        .cpu_cores = @as(u32, 16),
        .vram_gb = @as(u32, 128),
        .page_size = @as(u64, 16384),
        .total_memory_bytes = @as(u64, 128 * 1024 * 1024 * 1024),
        .max_buffer_bytes = @as(u64, 64 * 1024 * 1024 * 1024),
        .recommended_working_set_bytes = @as(u64, 96 * 1024 * 1024 * 1024),
        .unified_memory = true,
        .memory_bandwidth_gbs = @as(u32, 546),
        .shared_mem_kb = @as(u32, 32),
        .slc_exclusive_bytes = @as(u64, 67_108_864),
        .max_threads_per_group = @as(u32, 1024),
        .driver_version = "metal-4.0",
        .runtime_abi = "metal4",
        .os_version = "26.2",
        .endpoints = &[_][]const u8{"metal"},
    }, .declared);
    defer p.deinit(a);

    const json_text = try qd.toJson(a, &p);
    defer a.free(json_text);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_text, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    inline for (std.enums.values(qd.profile.ScalarField)) |f| {
        const fname = @tagName(f);
        try std.testing.expect(obj.contains(fname));
    }
    try std.testing.expectEqual(@as(i64, 67_108_864), obj.get("slc_exclusive_bytes").?.integer);
}

test "applyMetalProbe (#301 G6): uncataloged Apple7+ GPU derives simdgroup_matrix and matches apple-metal" {
    const a = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;
    var obs: qd.observe.QdObservation = .{
        .registry_id = 0x200000456,
        .memory_size_bytes = 64 * gib,
        .max_buffer_length = 48 * gib,
        .recommended_working_set_size = 52 * gib,
        .has_unified_memory = 1,
        .supports_apple7 = 1,
        .supports_apple8 = 1,
        .supports_apple9 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    // Chip name intentionally NOT in static catalog so simdgroup_matrix must come from live observation.
    obs.setName("Apple Custom Silicon");
    obs.setArchName("applegpu_g16g");

    var p = qd.DeviceProfile{};
    defer p.deinit(a);
    try qd.probe.applyMetalProbe(a, &p, obs);

    try std.testing.expect(p.hasFeature("simdgroup_matrix"));
    try std.testing.expectEqual(qd.Origin.derived, p.featureOrigin("simdgroup_matrix"));
    try std.testing.expect(p.hasFeature("bf16"));

    // Non-Apple / family-0 paravirtual GPU does NOT receive simdgroup_matrix.
    var pv_obs: qd.observe.QdObservation = .{};
    pv_obs.setName("Apple Paravirtual device");
    var pv_p = qd.DeviceProfile{};
    defer pv_p.deinit(a);
    try qd.probe.applyMetalProbe(a, &pv_p, pv_obs);
    try std.testing.expect(!pv_p.hasFeature("simdgroup_matrix"));
}

test "quickdevice.c_abi (#337 C7 #5): translate-c quickdevice.h layouts, constants, and enums match Zig owners" {
    const c_qd = @import("c_quickdevice_h");
    comptime {
        const ZSum = qd.c_abi.QsDeviceSummary;
        const CSum = c_qd.QsDeviceSummary;
        if (@sizeOf(ZSum) != @sizeOf(CSum) or @alignOf(ZSum) != @alignOf(CSum)) {
            @compileError("QsDeviceSummary size/align mismatch between quickdevice.h and c_abi.zig");
        }
        const zsum_info = @typeInfo(ZSum).@"struct";
        const csum_info = @typeInfo(CSum).@"struct";
        if (zsum_info.field_names.len != 13 or csum_info.field_names.len != 13) {
            @compileError("QsDeviceSummary field count mismatch");
        }
        for (zsum_info.field_names, zsum_info.field_types, csum_info.field_names, csum_info.field_types) |zn, zt, cn, ct| {
            if (!std.mem.eql(u8, zn, cn)) @compileError("QsDeviceSummary field name mismatch: " ++ zn);
            if (@sizeOf(zt) != @sizeOf(ct)) @compileError("QsDeviceSummary field size mismatch: " ++ zn);
        }
        std.debug.assert(@offsetOf(ZSum, "size") == @offsetOf(CSum, "size"));
        std.debug.assert(@offsetOf(ZSum, "schema_version") == @offsetOf(CSum, "schema_version"));
        std.debug.assert(@offsetOf(ZSum, "vendor") == @offsetOf(CSum, "vendor"));
        std.debug.assert(@offsetOf(ZSum, "arch") == @offsetOf(CSum, "arch"));
        std.debug.assert(@offsetOf(ZSum, "os") == @offsetOf(CSum, "os"));
        std.debug.assert(@offsetOf(ZSum, "unified_memory") == @offsetOf(CSum, "unified_memory"));
        std.debug.assert(@offsetOf(ZSum, "gpu_cores") == @offsetOf(CSum, "gpu_cores"));
        std.debug.assert(@offsetOf(ZSum, "cpu_cores") == @offsetOf(CSum, "cpu_cores"));
        std.debug.assert(@offsetOf(ZSum, "vram_gb") == @offsetOf(CSum, "vram_gb"));
        std.debug.assert(@offsetOf(ZSum, "memory_bandwidth_gbs") == @offsetOf(CSum, "memory_bandwidth_gbs"));
        std.debug.assert(@offsetOf(ZSum, "shared_mem_kb") == @offsetOf(CSum, "shared_mem_kb"));
        std.debug.assert(@offsetOf(ZSum, "max_threads_per_group") == @offsetOf(CSum, "max_threads_per_group"));
        std.debug.assert(@offsetOf(ZSum, "reserved") == @offsetOf(CSum, "reserved"));

        const ZMat = qd.c_abi.QsDeviceMatchResult;
        const CMat = c_qd.QsDeviceMatchResult;
        if (@sizeOf(ZMat) != @sizeOf(CMat) or @alignOf(ZMat) != @alignOf(CMat)) {
            @compileError("QsDeviceMatchResult size/align mismatch between quickdevice.h and c_abi.zig");
        }
        const zmat_info = @typeInfo(ZMat).@"struct";
        const cmat_info = @typeInfo(CMat).@"struct";
        if (zmat_info.field_names.len != 6 or cmat_info.field_names.len != 6) {
            @compileError("QsDeviceMatchResult field count mismatch");
        }
        for (zmat_info.field_names, zmat_info.field_types, cmat_info.field_names, cmat_info.field_types) |zn, zt, cn, ct| {
            if (!std.mem.eql(u8, zn, cn)) @compileError("QsDeviceMatchResult field name mismatch: " ++ zn);
            if (@sizeOf(zt) != @sizeOf(ct)) @compileError("QsDeviceMatchResult field size mismatch: " ++ zn);
        }
        std.debug.assert(@offsetOf(ZMat, "size") == @offsetOf(CMat, "size"));
        std.debug.assert(@offsetOf(ZMat, "specificity_score") == @offsetOf(CMat, "specificity_score"));
        std.debug.assert(@offsetOf(ZMat, "matched") == @offsetOf(CMat, "matched"));
        std.debug.assert(@offsetOf(ZMat, "reserved") == @offsetOf(CMat, "reserved"));
        std.debug.assert(@offsetOf(ZMat, "mismatch_reason") == @offsetOf(CMat, "mismatch_reason"));
        std.debug.assert(@offsetOf(ZMat, "mismatch_reason_len") == @offsetOf(CMat, "mismatch_reason_len"));
    }

    try std.testing.expectEqual(@as(u32, qd.c_abi.ABI_VERSION), @as(u32, c_qd.QS_DEVICE_ABI_VERSION));
    try std.testing.expectEqual(@as(u32, qd.c_abi.PROBE_DEFAULT), @as(u32, c_qd.QS_DEVICE_PROBE_DEFAULT));
    try std.testing.expectEqual(@as(u32, qd.c_abi.PROBE_NO_METAL), @as(u32, c_qd.QS_DEVICE_PROBE_NO_METAL));
    try std.testing.expectEqual(@as(u32, qd.c_abi.PROBE_NO_OVERLAY), @as(u32, c_qd.QS_DEVICE_PROBE_NO_OVERLAY));

    try std.testing.expectEqual(@as(usize, 6), @typeInfo(qd.c_abi.Status).@"enum".field_names.len);
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.ok)), @as(c_int, c_qd.QS_DEVICE_OK));
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.invalid_arg)), @as(c_int, c_qd.QS_DEVICE_ERR_INVALID_ARG));
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.parse_err)), @as(c_int, c_qd.QS_DEVICE_ERR_PARSE));
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.io_err)), @as(c_int, c_qd.QS_DEVICE_ERR_IO));
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.nomem)), @as(c_int, c_qd.QS_DEVICE_ERR_NOMEM));
    try std.testing.expectEqual(@as(c_int, @backingInt(qd.c_abi.Status.probe_err)), @as(c_int, c_qd.QS_DEVICE_ERR_PROBE));

    try std.testing.expectEqual(@as(usize, 5), @typeInfo(qd.Vendor).@"enum".field_names.len);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.unknown)), @as(u8, @intCast(c_qd.QS_VENDOR_UNKNOWN)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.apple)), @as(u8, @intCast(c_qd.QS_VENDOR_APPLE)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.amd)), @as(u8, @intCast(c_qd.QS_VENDOR_AMD)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.nvidia)), @as(u8, @intCast(c_qd.QS_VENDOR_NVIDIA)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Vendor.intel)), @as(u8, @intCast(c_qd.QS_VENDOR_INTEL)));

    try std.testing.expectEqual(@as(usize, 3), @typeInfo(qd.Arch).@"enum".field_names.len);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Arch.unknown)), @as(u8, @intCast(c_qd.QS_ARCH_UNKNOWN)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Arch.arm64)), @as(u8, @intCast(c_qd.QS_ARCH_ARM64)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Arch.x86_64)), @as(u8, @intCast(c_qd.QS_ARCH_X86_64)));

    try std.testing.expectEqual(@as(usize, 4), @typeInfo(qd.Os).@"enum".field_names.len);
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Os.unknown)), @as(u8, @intCast(c_qd.QS_OS_UNKNOWN)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Os.macos)), @as(u8, @intCast(c_qd.QS_OS_MACOS)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Os.linux)), @as(u8, @intCast(c_qd.QS_OS_LINUX)));
    try std.testing.expectEqual(@as(u8, @backingInt(qd.Os.windows)), @as(u8, @intCast(c_qd.QS_OS_WINDOWS)));
}

test "quickdevice: Strix Halo gfx1151 KFD topology, catalog entry, and fixture" {
    const a = std.testing.allocator;
    const kfd_halo_sample =
        \\cpu_cores_count 16
        \\simd_count 160
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\gfx_target_version 110501
        \\wave_front_size 32
    ;
    const kfd = qd.probe.parseKfdProperties(kfd_halo_sample);
    try std.testing.expectEqual(@as(u32, 110501), kfd.gfx_target_version);
    try std.testing.expectEqual(@as(u32, 40), kfd.computeUnits());
    try std.testing.expectEqual(@as(u32, 64), kfd.lds_size_in_kb);
    try std.testing.expect(kfd.isApu());

    const fam = try qd.probe.gfxTargetVersionToFamilyAlloc(a, kfd.gfx_target_version);
    defer a.free(fam);
    try std.testing.expectEqualStrings("gfx1151", fam);

    const entry = qd.probe.matchCard(0x1002, 0x1586, kfd.computeUnits()).entry orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("amd-strix-halo-gfx1151", entry.device_id);
    try std.testing.expect(entry.unified_memory);
    try std.testing.expectEqual(@as(u32, 40), entry.default_gpu_cores);

    var p = try qd.parseCompleteProfile(a, @embedFile("fixtures/gfx1151.yaml"), null);
    defer p.deinit(a);
    try std.testing.expectEqualStrings("gfx1151", p.gpu_family);
    try std.testing.expect(p.unified_memory);
    try std.testing.expect(p.hasEndpoint("rdna4"));
    try std.testing.expect(p.hasFeature("rdna35"));
    try std.testing.expect(p.hasFeature("wmma_int8"));

    // Real Linux KFD 6.x Strix Halo split-node topology: GPU node has `cpu_cores_count 0`,
    // `simd_count 80`, `simd_per_cu 2`, `gfx_target_version 110501`, and BIOS VRAM carve-out
    // of 512 MiB while unified host RAM is 128 GiB. Catalog sets `unified_memory = true`, and
    // `total_memory_bytes` must follow the resolved profile field rather than capping at 512 MiB.
    const kfd_split_halo = qd.probe.parseKfdProperties(
        \\cpu_cores_count 0
        \\simd_count 80
        \\simd_per_cu 2
        \\lds_size_in_kb 64
        \\gfx_target_version 110501
        \\drm_render_minor 128
        \\wave_front_size 32
    );
    try std.testing.expect(!kfd_split_halo.isApu());
    try std.testing.expectEqual(@as(u32, 40), kfd_split_halo.computeUnits());

    const host_128g: u64 = 128 * 1024 * 1024 * 1024;
    const vram_512m: u64 = 512 * 1024 * 1024;
    // Row 1: PCI catalog match (0x1002:0x1586) with split-node KFD topology.
    var hp = try qd.probe.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 32, .model_name = "AMD RYZEN AI MAX+ 395" },
        "6.14",
        "",
        .x86_64,
        host_128g,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:c4:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x1586,
            .vram_bytes = vram_512m,
            .kfd = kfd_split_halo,
        }},
    );
    defer hp.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), hp.gpus.len);
    try std.testing.expect(hp.gpus[0].profile.unified_memory);
    try std.testing.expectEqual(host_128g, hp.gpus[0].profile.total_memory_bytes);
    try std.testing.expect(qd.effectiveAllocCeiling(&hp.gpus[0].profile) >= 96 * 1024 * 1024 * 1024);

    // Row 2: Unknown PCI device ID falling back to gfx-family catalog (`gfx1151`) with split-node KFD.
    var hp_fam = try qd.probe.buildLinuxHostProbeWithMem(
        a,
        .{ .cpu_cores = 32, .model_name = "AMD RYZEN AI MAX+ 395" },
        "6.14",
        "",
        .x86_64,
        host_128g,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:c4:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0xFFFF,
            .vram_bytes = vram_512m,
            .kfd = kfd_split_halo,
        }},
    );
    defer hp_fam.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), hp_fam.gpus.len);
    try std.testing.expect(hp_fam.gpus[0].profile.unified_memory);
    try std.testing.expectEqual(host_128g, hp_fam.gpus[0].profile.total_memory_bytes);
}

test "quickdevice (#1629): unreadable entry or stat failure inside recipes folder fails closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const sample_yaml =
        \\recipe:
        \\  schema: 2
        \\  description: "Unsearchable backend folder probe"
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\serve:
        \\  context_window: 4096
        \\
    ;
    try tmp.dir.createDirPath(io, "recipes/metal");
    try tmp.dir.writeFile(io, .{ .sub_path = "recipes/metal/demo.yaml", .data = sample_yaml });

    const recipes_dir = try std.fs.path.join(a, &.{ root_abs, "recipes" });
    defer a.free(recipes_dir);

    // 1. Any allocation failure (including inside `statNoFollow`) must return `OutOfMemory`,
    // never silently drop `demo.yaml` and return an empty `RecipeSet`.
    try std.testing.checkAllAllocationFailures(a, struct {
        fn run(alloc: std.mem.Allocator, io_arg: std.Io, rdir: []const u8) !void {
            var set = try qd.recipes.loadRecipes(alloc, io_arg, &.{rdir}, "serve", null);
            defer set.deinit(alloc);
            try std.testing.expectEqual(@as(usize, 1), set.recipes.len);
        }
    }.run, .{ io, recipes_dir });

    // 2. Unsearchable backend folder (0o444, +r-x): fails closed with AccessDenied and records `failed_path`.
    if (std.c.geteuid() != 0) {
        const metal_dir_z = try std.fmt.allocPrintSentinel(a, "{s}/metal", .{recipes_dir}, 0);
        defer a.free(metal_dir_z);

        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(metal_dir_z.ptr, 0o444));
        defer _ = std.c.chmod(metal_dir_z.ptr, 0o755);

        var failed_path: ?[]u8 = null;
        defer if (failed_path) |p| a.free(p);
        try std.testing.expectError(
            error.AccessDenied,
            qd.recipes.loadRecipesWithDetail(a, io, &.{recipes_dir}, "serve", null, null, &failed_path),
        );
        try std.testing.expect(failed_path != null);
        try std.testing.expect(std.mem.endsWith(u8, failed_path.?, "recipes/metal"));
    }
}

test "quickdevice (#1741): RDNA 4 gfx12 catalog and KFD probe report wmma_int8" {
    const a = std.testing.allocator;

    // 1. All RDNA 4 built-in catalog entries (gfx1201 + gfx1200) declare wmma_int8.
    for ([_][]const u8{
        "amd-rx-9070-xt-rdna4",
        "amd-rx-9070-rdna4",
        "amd-r9700-rdna4",
        "amd-rx-9060-xt-rdna4",
    }) |dev_id| {
        const entry = qd.probe.findCatalogEntryById(dev_id) orelse return error.TestUnexpectedResult;
        var cp = try qd.probe.catalogEntryToProfile(a, entry);
        defer cp.deinit(a);
        try std.testing.expect(cp.hasFeature("rdna4"));
        try std.testing.expect(cp.hasFeature("wmma_bf16"));
        try std.testing.expect(cp.hasFeature("wmma_fp8"));
        try std.testing.expect(cp.hasFeature("wmma_int8"));
        try std.testing.expect(cp.hasFeature("wave32"));
    }

    // 2. KFD gfx1201 probe with catalog-matched PCI (RX 9070 XT) reports wmma_int8.
    const cpu: qd.probe.CpuInfoParsed = .{ .cpu_cores = 16, .model_name = "AMD Ryzen 9 9950X" };
    const kfd_gfx1201 = qd.probe.parseKfdProperties(
        \\cpu_cores_count 0
        \\simd_count 128
        \\simd_per_cu 2
        \\lds_size_in_kb 64
        \\gfx_target_version 120001
        \\drm_render_minor 128
        \\wave_front_size 32
    );
    var hp_1201 = try qd.probe.buildLinuxHostProbeWithMem(
        a,
        cpu,
        "6.12",
        "",
        .x86_64,
        64 * 1024 * 1024 * 1024,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:03:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0x7550,
            .vram_bytes = 16 * 1024 * 1024 * 1024,
            .kfd = kfd_gfx1201,
        }},
    );
    defer hp_1201.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), hp_1201.gpus.len);
    try std.testing.expectEqualStrings("gfx1201", hp_1201.gpus[0].profile.gpu_family);
    try std.testing.expect(hp_1201.gpus[0].profile.hasFeature("rdna4"));
    try std.testing.expect(hp_1201.gpus[0].profile.hasFeature("wmma_bf16"));
    try std.testing.expect(hp_1201.gpus[0].profile.hasFeature("wmma_fp8"));
    try std.testing.expect(hp_1201.gpus[0].profile.hasFeature("wmma_int8"));
    try std.testing.expect(hp_1201.gpus[0].profile.hasFeature("wave32"));

    // 3. KFD gfx12 probe path WITHOUT any catalog match (unknown PCI + gfx1202) independently emits wmma_int8.
    const kfd_gfx12_uncataloged = qd.probe.parseKfdProperties(
        \\cpu_cores_count 0
        \\simd_count 128
        \\simd_per_cu 2
        \\lds_size_in_kb 64
        \\gfx_target_version 120002
        \\drm_render_minor 128
        \\wave_front_size 32
    );
    var hp_uncat = try qd.probe.buildLinuxHostProbeWithMem(
        a,
        cpu,
        "6.12",
        "",
        .x86_64,
        64 * 1024 * 1024 * 1024,
        &.{.{
            .card_index = 0,
            .pci_slot = "0000:04:00.0",
            .pci_vendor = 0x1002,
            .pci_device = 0xFFFF,
            .vram_bytes = 32 * 1024 * 1024 * 1024,
            .kfd = kfd_gfx12_uncataloged,
        }},
    );
    defer hp_uncat.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), hp_uncat.gpus.len);
    try std.testing.expectEqualStrings("gfx1202", hp_uncat.gpus[0].profile.gpu_family);
    try std.testing.expect(hp_uncat.gpus[0].profile.hasFeature("rdna4"));
    try std.testing.expect(hp_uncat.gpus[0].profile.hasFeature("wmma_bf16"));
    try std.testing.expect(hp_uncat.gpus[0].profile.hasFeature("wmma_fp8"));
    try std.testing.expect(hp_uncat.gpus[0].profile.hasFeature("wmma_int8"));
    try std.testing.expect(hp_uncat.gpus[0].profile.hasFeature("wave32"));
}

/// What KFD reports for a real Radeon AI PRO R9700, without the values that belong to one machine.
const r9700_kfd =
    \\gfx_target_version 120001
    \\vendor_id 4098
    \\device_id 30033
    \\simd_count 128
    \\array_count 8
    \\simd_arrays_per_engine 2
    \\cu_per_simd_array 8
    \\simd_per_cu 2
    \\wave_front_size 32
    \\lds_size_in_kb 64
    \\max_waves_per_simd 16
    \\
;

fn probeOneCard(a: std.mem.Allocator, pci_vendor: u16, pci_device: u16, vram_bytes: u64, kfd_text: ?[]const u8) !qd.probe.HostProbe {
    const cpu: qd.probe.CpuInfoParsed = .{ .cpu_cores = 16, .model_name = "AMD Ryzen 9 9950X" };
    return qd.probe.buildLinuxHostProbeWithMem(a, cpu, "6.12", "", .x86_64, 64 << 30, &.{.{
        .card_index = 0,
        .pci_slot = "0000:03:00.0",
        .pci_vendor = pci_vendor,
        .pci_device = pci_device,
        .vram_bytes = vram_bytes,
        .kfd = if (kfd_text) |t| qd.probe.parseKfdProperties(t) else null,
    }});
}

test "probe: a card gets a model name only from its PCI ID and its compute units" {
    const a = std.testing.allocator;
    const gfx1201 = "gfx_target_version 120001\nsimd_per_cu 2\nsimd_count ";
    const gfx1200 = "gfx_target_version 120000\nsimd_per_cu 2\nsimd_count ";
    const Row = struct {
        vendor: u16 = 0x1002,
        device: u16,
        kfd: ?[]const u8,
        chip: []const u8,
        device_id: []const u8,
        bandwidth: u32 = 0,
        endpoint: []const u8 = "rdna4",
        note: []const u8 = "",
    };
    for ([_]Row{
        .{ .device = 0x7551, .kfd = r9700_kfd, .chip = "AMD Radeon AI PRO R9700", .device_id = "amd-r9700-rdna4", .bandwidth = 640 },
        .{ .device = 0x7550, .kfd = gfx1201 ++ "128\n", .chip = "AMD Radeon RX 9070 XT", .device_id = "amd-rx-9070-xt-rdna4", .bandwidth = 640 },
        .{ .device = 0x7550, .kfd = gfx1201 ++ "112\n", .chip = "AMD Radeon RX 9070", .device_id = "amd-rx-9070-rdna4", .bandwidth = 640 },
        .{ .device = 0x7590, .kfd = gfx1200 ++ "64\n", .chip = "AMD Radeon RX 9060 XT", .device_id = "amd-rx-9060-xt-rdna4", .bandwidth = 320 },
        // The PCI ID is in the catalog, but no entry has this number of compute units.
        .{ .device = 0x7550, .kfd = gfx1201 ++ "96\n", .chip = "AMD gfx1201 GPU", .device_id = "amd-gfx1201-gpu", .note = "the card 1002:7550 with 48 compute units is not in the device catalog; it is used as 'AMD gfx1201 GPU'" },
        .{ .device = 0x7590, .kfd = gfx1200 ++ "56\n", .chip = "AMD gfx1200 GPU", .device_id = "amd-gfx1200-gpu", .note = "the card 1002:7590 with 28 compute units is not in the device catalog; it is used as 'AMD gfx1200 GPU'" },
        // The PCI ID is not in the catalog. gfx1202 is in no entry at all.
        .{ .device = 0xfffe, .kfd = gfx1201 ++ "128\n", .chip = "AMD gfx1201 GPU", .device_id = "amd-gfx1201-gpu", .note = "the card 1002:fffe with 64 compute units is not in the device catalog; it is used as 'AMD gfx1201 GPU'" },
        .{ .device = 0xfffe, .kfd = gfx1200 ++ "64\n", .chip = "AMD gfx1200 GPU", .device_id = "amd-gfx1200-gpu", .note = "the card 1002:fffe with 32 compute units is not in the device catalog; it is used as 'AMD gfx1200 GPU'" },
        .{ .device = 0xfffe, .kfd = "gfx_target_version 120002\n", .chip = "AMD gfx1202 GPU", .device_id = "amd-gfx1202-gpu", .note = "the card 1002:fffe is not in the device catalog; it is used as 'AMD gfx1202 GPU'" },
        // Without KFD data the compute units are unknown: two entries fit 0x7550, and one fits 0x7551.
        .{ .device = 0x7550, .kfd = null, .chip = "AMD gfx1201 GPU", .device_id = "amd-gfx1201-gpu", .note = "the card 1002:7550 can be one of these: amd-rx-9070-xt-rdna4, amd-rx-9070-rdna4; it is used as 'AMD gfx1201 GPU'. To name it, set device_id in ~/.quickdevice/device.yaml" },
        .{ .device = 0x7551, .kfd = null, .chip = "AMD Radeon AI PRO R9700", .device_id = "amd-r9700-rdna4", .bandwidth = 640 },
        .{ .device = 0xfffe, .kfd = null, .chip = "AMD GPU", .device_id = "amd-gpu", .endpoint = "hip", .note = "the card 1002:fffe is not in the device catalog; it is used as 'AMD GPU'" },
        .{ .vendor = 0x10de, .device = 0xfffe, .kfd = null, .chip = "NVIDIA GPU", .device_id = "nvidia-gpu", .endpoint = "cuda", .note = "the card 10de:fffe is not in the device catalog; it is used as 'NVIDIA GPU'" },
    }) |row| {
        var host = try probeOneCard(a, row.vendor, row.device, 32 << 30, row.kfd);
        defer host.deinit(a);
        const gpu = &host.gpus[0];
        const p = &gpu.profile;
        try std.testing.expectEqualStrings(row.chip, p.chip);
        try std.testing.expectEqualStrings(row.device_id, p.device_id);
        try std.testing.expectEqualStrings(row.device_id, p.name);
        try std.testing.expectEqual(row.bandwidth, p.memory_bandwidth_gbs);
        try std.testing.expectEqual(row.bandwidth > 0, p.present(.memory_bandwidth_gbs));
        try std.testing.expectEqual(@as(u32, 32), p.vram_gb);
        try std.testing.expectEqualStrings(row.endpoint, gpu.endpoints[0]);
        if (std.mem.eql(u8, row.endpoint, "rdna4")) try std.testing.expect(p.hasFeature("wmma_bf16"));
        try std.testing.expectEqualStrings(row.note, gpu.catalog_note);
        try std.testing.expectEqual(row.note.len > 0, qd.probe.needsCatalogNote(gpu));

        // A device file that names the card ends the note.
        try p.setField(a, .device_id, "amd-rx-9070-rdna4", .user);
        try std.testing.expect(!qd.probe.needsCatalogNote(gpu));
    }
}

test "probe: the R9700 has its own memory size, and the gfx1201 recipe still fits a 16 GB card" {
    const a = std.testing.allocator;
    const recipe: qd.TargetSpec = .{ .vendor = .amd, .os = .linux, .gpu_family = "gfx1201", .memory_gb = 16, .features = &.{"wmma_bf16"} };

    var r9700 = try probeOneCard(a, 0x1002, 0x7551, 34208743424, r9700_kfd);
    defer r9700.deinit(a);
    try std.testing.expectEqual(@as(u32, 32), r9700.gpus[0].profile.vram_gb);
    try std.testing.expectEqual(@as(u32, 64), r9700.gpus[0].profile.gpu_cores);
    try std.testing.expect(!qd.match(&r9700.gpus[0].profile, &recipe).matched);

    // The recipe asks for the chip and not for a model, so it also fits a card without a model name.
    for ([_]u16{ 0x7550, 0xfffe }) |device| {
        var host = try probeOneCard(a, 0x1002, device, 16 << 30, r9700_kfd);
        defer host.deinit(a);
        try std.testing.expect(qd.match(&host.gpus[0].profile, &recipe).matched);
    }
}

test "probe: wave32 or wave64 is what the driver reports" {
    const a = std.testing.allocator;
    // 0x7550 is in the catalog with wave32, 0xfffe is not in the catalog.
    for ([_]u16{ 0x7550, 0xfffe }) |device| {
        inline for (.{ .{ "wave_front_size 32\n", true }, .{ "wave_front_size 64\n", false }, .{ "", true } }) |row| {
            var host = try probeOneCard(a, 0x1002, device, 16 << 30, row[0] ++ "simd_count 128\nsimd_per_cu 2\ngfx_target_version 120001\n");
            defer host.deinit(a);
            const p = &host.gpus[0].profile;
            try std.testing.expectEqual(row[1], p.hasFeature("wave32"));
            try std.testing.expectEqual(!row[1], p.hasFeature("wave64"));
        }
    }
}

test "probe: a card without a model name survives every failed allocation" {
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, kfd_text: ?[]const u8) !void {
            var host = try probeOneCard(alloc, 0x1002, 0x7550, 16 << 30, kfd_text);
            defer host.deinit(alloc);
            var copy = try host.gpus[0].clone(alloc);
            defer copy.deinit(alloc);
            try std.testing.expectEqualStrings(host.gpus[0].catalog_note, copy.catalog_note);
        }
    };
    for ([_]?[]const u8{ null, "simd_count 96\nsimd_per_cu 2\ngfx_target_version 120001\n" }) |kfd_text| {
        try std.testing.checkAllAllocationFailures(std.testing.allocator, Scenario.run, .{kfd_text});
    }
}

test "resolveDevice (#1817): bad env endpoint and overlay path populate choice_out.message" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var empty_host: qd.probe.HostProbe = .{};
    {
        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.UnsupportedEndpoint, qd.resolveDevice(a, io, .{
            .env_endpoint = "bogus",
            .provided = &.{ "metal", "cuda", "cpu" },
            .synthetic_host = &empty_host,
        }, &prompt));
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, qd.devmatch.endpoint_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "bogus") != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "metal") != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "cuda") != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "cpu") != null);
    }

    {
        var failed_ov: qd.probe.FailedOverlay = .{};
        defer failed_ov.deinit(a);
        try std.testing.expectError(error.FileNotFound, qd.probe.probeHostDevices(a, .{
            .overlays = .{ .home = null, .env_file = "/nope.yaml" },
            .query_metal = false,
            .failed_overlay = &failed_ov,
        }));
        try std.testing.expectEqual(qd.Origin.environment, failed_ov.source);
        try std.testing.expectEqualStrings("/nope.yaml", failed_ov.path);
    }

    {
        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.FileNotFound, qd.resolveDevice(a, io, .{
            .probe_options = .{ .overlays = .{ .home = null, .env_file = "/nope.yaml" }, .query_metal = false },
        }, &prompt));
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, qd.devmatch.quickdevice_file_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "/nope.yaml") != null);
    }

    {
        var prompt: qd.BackendChoicePrompt = .{};
        defer prompt.deinit(a);
        try std.testing.expectError(error.ProjectOverlayNotCompleteProfile, qd.resolveDevice(a, io, .{
            .probe_options = .{ .overlays = .{ .home = null, .env_file = "/tmp/quickdevice.yaml" }, .query_metal = false },
        }, &prompt));
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, qd.devmatch.quickdevice_file_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt.message, "/tmp/quickdevice.yaml") != null);
    }
}

test "#2021: a key that is not read is refused in each overlay file, and the message names the file and the key" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "home/.quickdevice");
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    defer a.free(home);
    const env_file = try std.fmt.allocPrint(a, "{s}/env.yaml", .{root});
    defer a.free(env_file);

    // `./quickdevice.yaml` is read from the working directory.
    const orig_cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(orig_cwd);
    const root_z = try a.dupeSentinel(u8, root, 0);
    defer a.free(root_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(root_z.ptr));
    defer _ = std.c.chdir(orig_cwd.ptr);

    const Case = struct { text: []const u8, key: []const u8, says: []const u8 };
    const cases = [_]Case{
        .{ .text = "recommended_working_set_byte: 68719476736\n", .key = "'recommended_working_set_byte'", .says = "unknown key" },
        .{ .text = "memory_gb: 64\n", .key = "'memory_gb'", .says = "use vram_gb" },
        .{ .text = "device: apple-m5\n", .key = "'device'", .says = "use device_id" },
    };
    const files = [_]struct { sub_path: []const u8, shown: []const u8 }{
        .{ .sub_path = "home/.quickdevice/device.yaml", .shown = "/home/.quickdevice/device.yaml'" },
        .{ .sub_path = "quickdevice.yaml", .shown = "'./quickdevice.yaml'" },
        .{ .sub_path = "env.yaml", .shown = "/env.yaml'" },
    };
    for (files) |file| {
        for (cases) |c| {
            try tmp.dir.writeFile(io, .{ .sub_path = file.sub_path, .data = c.text });
            defer tmp.dir.deleteFile(io, file.sub_path) catch {};
            var prompt: qd.BackendChoicePrompt = .{};
            defer prompt.deinit(a);
            const is_env = std.mem.eql(u8, file.sub_path, "env.yaml");
            if (qd.resolveDevice(a, io, .{ .probe_options = .{
                .query_metal = false,
                .overlays = .{ .home = home, .env_file = if (is_env) env_file else null },
            } }, &prompt)) |res| {
                var r = res;
                r.deinit(a);
                std.debug.print("accepted {s}: {s}", .{ file.sub_path, c.text });
                return error.TestUnexpectedResult;
            } else |err| try std.testing.expect(err == error.InvalidValue or err == error.InvalidYaml);
            for ([_][]const u8{ file.shown, c.key, c.says }) |want| {
                if (std.mem.indexOf(u8, prompt.message, want) == null) {
                    std.debug.print("no {s} in: {s}\n", .{ want, prompt.message });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // The C interface gives the same text as its last error.
    try tmp.dir.writeFile(io, .{ .sub_path = "quickdevice.yaml", .data = cases[0].text });
    seedStaleError();
    try std.testing.expect(qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL) == null);
    for ([_][]const u8{ "qs_device_probe: ", "'./quickdevice.yaml'", cases[0].key, "unknown key" }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), want) != null);
    }
}

test "visible_devices (#2439): AMD KFD order, ROCR+HIP composition, NVIDIA PCI order, different NVIDIA refusal, UUID & nonexistent index" {
    comptime _ = qd.visible_devices;
    const a = std.testing.allocator;

    // 1. Two identical AMD R9700 GPUs whose DRM order (card0=02:00.0, card1=01:00.0) is opposite
    //    to KFD topology node order (node 2 for card0, node 1 for card1).
    {
        const kfd_r9700: qd.probe.KfdNodeProps = .{
            .gfx_target_version = 120001,
            .simd_count = 128,
            .simd_per_cu = 2,
            .lds_size_in_kb = 64,
            .drm_render_minor = 128,
        };
        const cards = [_]qd.LinuxDrmCard{
            .{ .card_index = 0, .pci_slot = "0000:02:00.0", .pci_vendor = 0x1002, .pci_device = 0x7551, .vram_bytes = 32 * 1024 * 1024 * 1024, .kfd = kfd_r9700, .kfd_node_index = 2 },
            .{ .card_index = 1, .pci_slot = "0000:01:00.0", .pci_vendor = 0x1002, .pci_device = 0x7551, .vram_bytes = 32 * 1024 * 1024 * 1024, .kfd = kfd_r9700, .kfd_node_index = 1 },
        };
        var host = try qd.buildLinuxHostProbeWithMem(a, .{}, "6.12.0", "", .x86_64, 64 * 1024 * 1024 * 1024, &cards);
        defer host.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), host.gpus.len);
        try std.testing.expectEqual(@as(u32, 2), host.vendor_gpu_counts.amd);

        // ROCR_VISIBLE_DEVICES=0 picks KFD node 1 (0000:01:00.0), not DRM card0 (0000:02:00.0).
        var diag: qd.VisibleDeviceDiagnostic = .{};
        var f0 = try qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "0" }, &diag);
        defer f0.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), f0.gpus.len);
        try std.testing.expectEqual(@as(u32, 1), f0.vendor_gpu_counts.amd);
        try std.testing.expectEqualStrings("0000:01:00.0", f0.gpus[0].id);

        // ROCR_VISIBLE_DEVICES=1 picks KFD node 2 (0000:02:00.0).
        var f1 = try qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "1" }, &diag);
        defer f1.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), f1.gpus.len);
        try std.testing.expectEqualStrings("0000:02:00.0", f1.gpus[0].id);

        // HIP_VISIBLE_DEVICES=1 alone picks KFD node 2 (0000:02:00.0).
        var fh = try qd.visible_devices.cloneAndApply(a, &host, .{ .hip = "1" }, &diag);
        defer fh.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), fh.gpus.len);
        try std.testing.expectEqualStrings("0000:02:00.0", fh.gpus[0].id);

        // Composition: ROCR=1,0 then HIP=0 picks KFD node 2 (0000:02:00.0); HIP=1 picks KFD node 1.
        var fc = try qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "1,0", .hip = "1" }, &diag);
        defer fc.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), fc.gpus.len);
        try std.testing.expectEqualStrings("0000:01:00.0", fc.gpus[0].id);

        // Out-of-range HIP after ROCR narrowing fails closed (never empty).
        try std.testing.expectError(
            error.InvalidVisibleDevice,
            qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "1", .hip = "1" }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.visible_devices.hip_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "0..0") != null);

        // Nonexistent index fails closed (never empty).
        try std.testing.expectError(
            error.InvalidVisibleDevice,
            qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "2" }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.visible_devices.rocr_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "0..1") != null);

        // GPU-<uuid> fails with an explicit unsupported-UUID message, NOT "invalid".
        try std.testing.expectError(
            error.InvalidVisibleDevice,
            qd.visible_devices.cloneAndApply(a, &host, .{ .rocr = "GPU-deadbeef1234" }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "UUID") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "does not yet resolve") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "invalid") == null);
    }

    // 2. Two identical NVIDIA RTX 5090 GPUs ordered by PCI bus ID ascending regardless of DRM order.
    {
        const cards = [_]qd.LinuxDrmCard{
            .{ .card_index = 0, .pci_slot = "0000:08:00.0", .pci_vendor = 0x10de, .pci_device = 0x2b85, .vram_bytes = 32 * 1024 * 1024 * 1024 },
            .{ .card_index = 1, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .pci_device = 0x2b85, .vram_bytes = 32 * 1024 * 1024 * 1024 },
        };
        var host = try qd.buildLinuxHostProbeWithMem(a, .{}, "6.12.0", "570.0", .x86_64, 64 * 1024 * 1024 * 1024, &cards);
        defer host.deinit(a);
        var diag: qd.VisibleDeviceDiagnostic = .{};

        var nv0 = try qd.visible_devices.cloneAndApply(a, &host, .{ .cuda = "0" }, &diag);
        defer nv0.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), nv0.gpus.len);
        try std.testing.expectEqual(@as(u32, 1), nv0.vendor_gpu_counts.nvidia);
        try std.testing.expectEqualStrings("0000:01:00.0", nv0.gpus[0].id);

        var nv1 = try qd.visible_devices.cloneAndApply(a, &host, .{ .cuda = "1" }, &diag);
        defer nv1.deinit(a);
        try std.testing.expectEqualStrings("0000:08:00.0", nv1.gpus[0].id);

        try std.testing.expectError(
            error.InvalidVisibleDevice,
            qd.visible_devices.cloneAndApply(a, &host, .{ .cuda = "GPU-12345678" }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "UUID") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "does not yet resolve") != null);
    }

    // 3. Two different NVIDIA GPUs (RTX 4090 + RTX 5090): CUDA_VISIBLE_DEVICES requires
    //    CUDA_DEVICE_ORDER=PCI_BUS_ID to avoid FASTEST_FIRST vs PCI mismatch.
    {
        const cards = [_]qd.LinuxDrmCard{
            .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .pci_device = 0x2684, .vram_bytes = 24 * 1024 * 1024 * 1024 },
            .{ .card_index = 1, .pci_slot = "0000:02:00.0", .pci_vendor = 0x10de, .pci_device = 0x2b85, .vram_bytes = 32 * 1024 * 1024 * 1024 },
        };
        var host = try qd.buildLinuxHostProbeWithMem(a, .{}, "6.12.0", "570.0", .x86_64, 64 * 1024 * 1024 * 1024, &cards);
        defer host.deinit(a);
        var diag: qd.VisibleDeviceDiagnostic = .{};

        // Without CUDA_DEVICE_ORDER=PCI_BUS_ID -> refused naming CUDA_DEVICE_ORDER=PCI_BUS_ID.
        try std.testing.expectError(
            error.InvalidVisibleDevice,
            qd.visible_devices.cloneAndApply(a, &host, .{ .cuda = "1" }, &diag),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "CUDA_DEVICE_ORDER=PCI_BUS_ID") != null);

        // With CUDA_DEVICE_ORDER=PCI_BUS_ID -> succeeds and selects PCI-ordered card 1 (RTX 5090).
        var ok = try qd.visible_devices.cloneAndApply(a, &host, .{ .cuda = "1", .cuda_device_order = "PCI_BUS_ID" }, &diag);
        defer ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), ok.gpus.len);
        try std.testing.expectEqualStrings("0000:02:00.0", ok.gpus[0].id);
        try std.testing.expectEqualStrings("nvidia-rtx-5090", ok.gpus[0].profile.device_id);
    }

    // 4. resolveAmdRuntimeOrdinals matrix (single owner for src/device.zig BackendConfig.flags).
    {
        const r0 = qd.resolveAmdRuntimeOrdinals(null, null);
        try std.testing.expectEqual(qd.AmdOrdinalValue.any, r0.kfd);
        try std.testing.expectEqual(@as(?u8, null), r0.aql_from_hip);

        const r1 = qd.resolveAmdRuntimeOrdinals("1", null);
        try std.testing.expectEqual(qd.AmdOrdinalValue{ .ordinal = 1 }, r1.kfd);
        try std.testing.expectEqual(@as(?u8, null), r1.aql_from_hip);

        const r2 = qd.resolveAmdRuntimeOrdinals(null, "1");
        try std.testing.expectEqual(qd.AmdOrdinalValue{ .ordinal = 1 }, r2.kfd);
        try std.testing.expectEqual(@as(?u8, 1), r2.aql_from_hip);

        const r3 = qd.resolveAmdRuntimeOrdinals("2,0", "1");
        try std.testing.expectEqual(qd.AmdOrdinalValue{ .ordinal = 0 }, r3.kfd);
        try std.testing.expectEqual(@as(?u8, 1), r3.aql_from_hip);

        const r4 = qd.resolveAmdRuntimeOrdinals("0,0,2", "1");
        try std.testing.expectEqual(qd.AmdOrdinalValue{ .ordinal = 2 }, r4.kfd);
        try std.testing.expectEqual(@as(?u8, 1), r4.aql_from_hip);

        const r5 = qd.resolveAmdRuntimeOrdinals("1", "1");
        try std.testing.expectEqual(qd.AmdOrdinalValue.invalid_hip, r5.kfd);

        const r6 = qd.resolveAmdRuntimeOrdinals("GPU-abc", null);
        try std.testing.expectEqual(qd.AmdOrdinalValue.non_numeric, r6.kfd);

        const r7 = qd.resolveAmdRuntimeOrdinals(null, "GPU-abc");
        try std.testing.expectEqual(qd.AmdOrdinalValue.invalid_hip, r7.kfd);

        const r8 = qd.resolveAmdRuntimeOrdinals("", null);
        try std.testing.expectEqual(qd.AmdOrdinalValue.invalid_empty_rocr, r8.kfd);

        const r9 = qd.resolveAmdRuntimeOrdinals(null, "");
        try std.testing.expectEqual(qd.AmdOrdinalValue.invalid_empty_hip, r9.kfd);
    }

    // 5. Set-but-empty visibility variables fail closed naming the variable (probe / qsrv path).
    {
        const empty_kfd: qd.probe.KfdNodeProps = .{
            .gfx_target_version = 120001,
            .simd_count = 128,
            .simd_per_cu = 2,
            .lds_size_in_kb = 64,
            .drm_render_minor = 128,
        };
        const amd_cards = [_]qd.LinuxDrmCard{
            .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x1002, .pci_device = 0x7551, .vram_bytes = 32 * 1024 * 1024 * 1024, .kfd = empty_kfd, .kfd_node_index = 1 },
        };
        var amd_host = try qd.buildLinuxHostProbeWithMem(a, .{}, "6.12.0", "", .x86_64, 64 * 1024 * 1024 * 1024, &amd_cards);
        defer amd_host.deinit(a);
        var diag: qd.VisibleDeviceDiagnostic = .{};

        try std.testing.expectError(error.InvalidVisibleDevice, qd.visible_devices.cloneAndApply(a, &amd_host, .{ .rocr = "" }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.devmatch.rocr_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "set but empty") != null);

        try std.testing.expectError(error.InvalidVisibleDevice, qd.visible_devices.cloneAndApply(a, &amd_host, .{ .hip = "" }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.devmatch.hip_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "set but empty") != null);

        const nv_cards = [_]qd.LinuxDrmCard{
            .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .pci_device = 0x2684, .vram_bytes = 24 * 1024 * 1024 * 1024 },
        };
        var nv_host = try qd.buildLinuxHostProbeWithMem(a, .{}, "6.12.0", "570.0", .x86_64, 64 * 1024 * 1024 * 1024, &nv_cards);
        defer nv_host.deinit(a);

        try std.testing.expectError(error.InvalidVisibleDevice, qd.visible_devices.cloneAndApply(a, &nv_host, .{ .cuda = "" }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.devmatch.cuda_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "set but empty") != null);
    }

    // 6. Missing KFD node index (2+ AMD GPUs) or missing PCI bus ID (2+ NVIDIA GPUs) fails closed
    //    when a visibility variable is set rather than silently keeping DRM probe order.
    {
        var p_amd = try qd.testProfile(a, .{
            .name = "amd-r9700-rdna4",
            .vendor = .amd,
            .arch = .x86_64,
            .os = .linux,
            .chip = "AMD Radeon AI PRO R9700",
            .gpu_family = "gfx1201",
            .vram_gb = @as(u32, 32),
            .endpoints = @as([]const []const u8, &.{"rdna4"}),
        }, .host);
        defer p_amd.deinit(a);
        var p_amd2 = try p_amd.clone(a);
        defer p_amd2.deinit(a);
        var amd_gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = p_amd, .endpoints = &.{"rdna4"}, .kfd_node_index = 1 },
            .{ .id = "0000:02:00.0", .profile = p_amd2, .endpoints = &.{"rdna4"}, .kfd_node_index = null },
        };
        const amd_missing_kfd: qd.HostProbe = .{
            .host_profile = p_amd,
            .gpus = &amd_gpus,
            .vendor_gpu_counts = .{ .amd = 2 },
        };
        var diag: qd.VisibleDeviceDiagnostic = .{};
        try std.testing.expectError(error.InvalidVisibleDevice, qd.visible_devices.cloneAndApply(a, &amd_missing_kfd, .{ .rocr = "0" }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.devmatch.rocr_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "KFD") != null);

        var p_nv = try qd.testProfile(a, .{
            .name = "nvidia-rtx-4090",
            .vendor = .nvidia,
            .arch = .x86_64,
            .os = .linux,
            .chip = "NVIDIA RTX 4090",
            .gpu_family = "sm_89",
            .vram_gb = @as(u32, 24),
            .endpoints = @as([]const []const u8, &.{"cuda"}),
        }, .host);
        defer p_nv.deinit(a);
        var p_nv2 = try p_nv.clone(a);
        defer p_nv2.deinit(a);
        var nv_gpus = [_]qd.ProbedGpu{
            .{ .id = "0000:01:00.0", .profile = p_nv, .endpoints = &.{"cuda"} },
            .{ .id = "not-a-pci-key", .profile = p_nv2, .endpoints = &.{"cuda"} },
        };
        const nv_missing_pci: qd.HostProbe = .{
            .host_profile = p_nv,
            .gpus = &nv_gpus,
            .vendor_gpu_counts = .{ .nvidia = 2 },
        };
        try std.testing.expectError(error.InvalidVisibleDevice, qd.visible_devices.cloneAndApply(a, &nv_missing_pci, .{ .cuda = "0" }, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), qd.devmatch.cuda_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "PCI") != null);
    }
}
