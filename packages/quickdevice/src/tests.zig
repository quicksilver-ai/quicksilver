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

const testing = std.testing;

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
    const alloc = testing.allocator;

    var p = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
    defer p.deinit(alloc);

    try testing.expectEqual(@as(u32, 1), p.schema_version);
    try testing.expectEqualStrings("qualification-host-1", p.name);
    try testing.expectEqualStrings("apple-m5-ultra-80c", p.device_id);
    try testing.expectEqualStrings("Apple M5 Ultra", p.chip);
    try testing.expectEqual(qd.Vendor.apple, p.vendor);
    try testing.expectEqual(qd.Arch.arm64, p.arch);
    try testing.expectEqual(qd.Os.macos, p.os);
    try testing.expectEqualStrings("apple10", p.gpu_family);
    try testing.expectEqual(@as(u32, 80), p.gpu_cores);
    try testing.expectEqual(@as(u32, 32), p.cpu_cores);
    try testing.expectEqual(@as(u32, 512), p.vram_gb);
    try testing.expect(p.unified_memory);
    try testing.expectEqual(@as(u32, 1228), p.memory_bandwidth_gbs);
    try testing.expectEqual(@as(u32, 32), p.shared_mem_kb);
    try testing.expectEqual(@as(u32, 1024), p.max_threads_per_group);
    try testing.expectEqualStrings("Metal 4.0", p.driver_version);
    try testing.expectEqualStrings("26.0", p.os_version);

    try testing.expect(p.hasEndpoint("metal"));
    try testing.expect(p.hasEndpoint("METAL4"));
    try testing.expect(!p.hasEndpoint("cuda"));

    try testing.expect(p.hasFeature("nax_int8"));
    try testing.expect(p.hasFeature("NAX_BF16"));
    try testing.expect(!p.hasFeature("fp4"));

    try testing.expect(p.hasTag("qualification-host"));
    try testing.expect(p.hasTag("quant-hint8"));
    try testing.expect(!p.hasTag("rdna4-dev"));

    try testing.expectEqualStrings("64", p.getOverride("QWEN4_TILE_M").?);
    try testing.expectEqualStrings("metal", p.getOverride("QUICKSILVER_ENDPOINT").?);

    // Clone independence check.
    var cloned = try p.clone(alloc);
    defer cloned.deinit(alloc);
    try cloned.addTag(alloc, "ephemeral-clone-tag");
    try testing.expect(cloned.hasTag("ephemeral-clone-tag"));
    try testing.expect(!p.hasTag("ephemeral-clone-tag"));

    // Byte-for-byte YAML round-trip stability.
    const y1 = try qd.serializeYaml(alloc, &p);
    defer alloc.free(y1);
    var p2 = try qd.parseProfileYaml(alloc, y1);
    defer p2.deinit(alloc);
    const y2 = try qd.serializeYaml(alloc, &p2);
    defer alloc.free(y2);
    try testing.expectEqualStrings(y1, y2);

    // JSON emission sanity check.
    const json = try qd.toJson(alloc, &p);
    defer alloc.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"device_id\": \"apple-m5-ultra-80c\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"unified_memory\": true") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"QWEN4_TILE_M\": \"64\"") != null);
}

test "quickdevice.yaml: device wrapper, tab rejection, and declared-over-probed merge" {
    const alloc = testing.allocator;

    // Tab indentation must be rejected.
    const bad_tab = "device_id: foo\n\tchip: bar\n";
    try testing.expectError(qd.YamlError.TabInIndentation, qd.parseProfileYaml(alloc, bad_tab));

    // Unterminated string must be rejected.
    const bad_str = "chip: \"unterminated\n";
    try testing.expectError(qd.YamlError.UnterminatedString, qd.parseProfileYaml(alloc, bad_str));

    // Wrapper `device:` works cleanly.
    var b200 = try qd.parseProfileYaml(alloc, CUDA_SM100_YAML);
    defer b200.deinit(alloc);
    try testing.expectEqualStrings("nvidia-b200", b200.device_id);
    try testing.expectEqualStrings("sm_100", b200.gpu_family);
    try testing.expect(b200.hasFeature("fp4"));
    try testing.expectEqualStrings("0", b200.getOverride("CUDA_LAUNCH_BLOCKING").?);

    // Declared overlay merges on top of probed baseline without losing untouched probed fields.
    var probed = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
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
    try testing.expectEqualStrings("qualification-host-prod", merged.name);
    try testing.expectEqualStrings("128", merged.getOverride("QWEN4_TILE_M").?);
    // Preserved untouched probed fields:
    try testing.expectEqualStrings("apple-m5-ultra-80c", merged.device_id);
    try testing.expectEqual(@as(u32, 80), merged.gpu_cores);
    try testing.expectEqualStrings("metal", merged.getOverride("QUICKSILVER_ENDPOINT").?);
    try testing.expectEqualStrings("prompt-logits-dump", merged.getOverride("MLX_SERVE_DIAG").?);
    // Additive features & tags preserved originals + added new ones:
    try testing.expect(merged.hasFeature("nax_int8"));
    try testing.expect(merged.hasFeature("custom_kernel_v2"));
    try testing.expect(merged.hasTag("qualification-host"));
    try testing.expect(merged.hasTag("ci-primary"));
    try testing.expect(merged.hasTag("deterministic"));
}

test "quickdevice.probe: Linux /proc + AMD KFD RDNA4 parsers, catalog lookup, and headless host probe" {
    const alloc = testing.allocator;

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
    try testing.expectEqual(@as(u32, 3), cpu.cpu_cores);
    try testing.expectEqualStrings("AMD Ryzen 9 9950X 16-Core Processor", cpu.model_name);

    const meminfo_sample =
        \\MemTotal:       65802240 kB
        \\MemFree:        40123456 kB
        \\
    ;
    try testing.expectEqual(@as(u32, 63), qd.probe.parseProcMeminfoGb(meminfo_sample));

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
    try testing.expectEqual(@as(u32, 120001), kfd.gfx_target_version);
    try testing.expectEqual(@as(u32, 64), kfd.computeUnits());
    try testing.expectEqual(@as(u32, 64), kfd.lds_size_in_kb);

    const fam_rdna4 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, kfd.gfx_target_version);
    defer alloc.free(fam_rdna4);
    try testing.expectEqualStrings("gfx1201", fam_rdna4);

    const fam_cdna3 = try qd.probe.gfxTargetVersionToFamilyAlloc(alloc, 90402);
    defer alloc.free(fam_cdna3);
    try testing.expectEqualStrings("gfx942", fam_cdna3);

    // Catalog lookup tests across Apple / AMD / NVIDIA.
    const m5u = qd.probe.lookupCatalogByChip("Apple M5 Ultra").?;
    try testing.expectEqualStrings("apple-m5-ultra-80c", m5u.device_id);
    try testing.expectEqualStrings("apple10", m5u.gpu_family);
    try testing.expectEqual(@as(u32, 80), m5u.default_gpu_cores);

    const rx9070xt = qd.probe.lookupCatalogByPci(0x1002, 0x7550).?;
    try testing.expectEqualStrings("amd-rx-9070-xt-rdna4", rx9070xt.device_id);
    try testing.expectEqualStrings("gfx1201", rx9070xt.gpu_family);

    const rtx5090 = qd.probe.lookupCatalogByChip("NVIDIA GeForce RTX 5090").?;
    try testing.expectEqualStrings("nvidia-rtx-5090", rtx5090.device_id);
    try testing.expectEqualStrings("sm_100", rtx5090.gpu_family);

    // Live headless host probe (no Metal GPU call, no overlays).
    var host = try qd.probeHost(alloc, .{ .query_metal = false, .load_overlays = false });
    defer host.deinit(alloc);
    try testing.expectEqual(@as(u32, 1), host.schema_version);
    try testing.expect(host.hasEndpoint("cpu"));
    try testing.expect(host.device_id.len > 0);
}

test "quickdevice.matcher: glob, feature, VRAM, core, endpoint matching and deterministic specificity" {
    const alloc = testing.allocator;

    var m5 = try qd.parseProfileYaml(alloc, M5_ULTRA_YAML);
    defer m5.deinit(alloc);
    var rdna4 = try qd.parseProfileYaml(alloc, RDNA4_YAML);
    defer rdna4.deinit(alloc);
    var b200 = try qd.parseProfileYaml(alloc, CUDA_SM100_YAML);
    defer b200.deinit(alloc);

    // Recipe 1: generic metal fallback
    const recipe_generic =
        \\recipe: generic-metal
        \\target:
        \\  vendor: apple
        \\  endpoint: metal
        \\env:
        \\  QS_PRESET: generic
        \\
    ;
    // Recipe 2: Apple Silicon M5 family glob with NAX + VRAM floor
    const recipe_m5_family =
        \\recipe: apple-m5-nax
        \\target:
        \\  device_id: "apple-m5-*"
        \\  gpu_family: "apple1*"
        \\  endpoints_any: [metal4, metal]
        \\  min_vram_gb: 128
        \\  min_gpu_cores: 40
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16]
        \\
    ;
    // Recipe 3: Exact M5 Ultra 512 GB studio host with required tag
    const recipe_m5_exact =
        \\recipe: qualification-host-hint8
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  chip: "Apple M5 Ultra"
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  gpu_family: apple10
        \\  endpoint: metal4
        \\  min_vram_gb: 512
        \\  max_vram_gb: 1024
        \\  min_gpu_cores: 80
        \\  unified_memory: true
        \\  required_features: [nax_int8, nax_bf16, flash_attn]
        \\  required_tags: [qualification-host, quant-hint8]
        \\
    ;
    // Recipe 4: AMD RDNA 4 gfx1201 recipe
    const recipe_rdna4 =
        \\recipe: rdna4-gfx1201
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  gpu_family: "gfx120*"
        \\  endpoint: rdna4
        \\  min_vram_gb: 16
        \\  max_vram_gb: 32
        \\  min_gpu_cores: 56
        \\  unified_memory: false
        \\  required_features: [rdna4, wmma_bf16, fp8]
        \\
    ;
    // Recipe 5: NVIDIA Blackwell sm_100 recipe
    const recipe_sm100 =
        \\recipe: cuda-blackwell
        \\target:
        \\  vendor: nvidia
        \\  gpu_family: sm_100
        \\  endpoint: cuda
        \\  min_vram_gb: 80
        \\  required_features: [fp4, fp8, tma]
        \\  required_tags: [datacenter]
        \\
    ;

    var s_generic = try qd.parseTargetSpecFromYaml(alloc, recipe_generic);
    defer s_generic.deinit(alloc);
    var s_m5_fam = try qd.parseTargetSpecFromYaml(alloc, recipe_m5_family);
    defer s_m5_fam.deinit(alloc);
    var s_m5_exact = try qd.parseTargetSpecFromYaml(alloc, recipe_m5_exact);
    defer s_m5_exact.deinit(alloc);
    var s_rdna4 = try qd.parseTargetSpecFromYaml(alloc, recipe_rdna4);
    defer s_rdna4.deinit(alloc);
    var s_sm100 = try qd.parseTargetSpecFromYaml(alloc, recipe_sm100);
    defer s_sm100.deinit(alloc);

    // Specificity ordering on M5 Ultra: exact > m5_family > generic
    const r_gen = qd.match(&m5, &s_generic);
    const r_fam = qd.match(&m5, &s_m5_fam);
    const r_ex = qd.match(&m5, &s_m5_exact);
    try testing.expect(r_gen.matched);
    try testing.expect(r_fam.matched);
    try testing.expect(r_ex.matched);
    try testing.expect(r_ex.specificity_score > r_fam.specificity_score);
    try testing.expect(r_fam.specificity_score > r_gen.specificity_score);

    const all_specs = [_]qd.TargetSpec{ s_generic, s_m5_fam, s_m5_exact, s_rdna4, s_sm100 };
    try testing.expectEqual(@as(?usize, 2), qd.selectBestTarget(&m5, &all_specs));
    try testing.expectEqual(@as(?usize, 3), qd.selectBestTarget(&rdna4, &all_specs));
    try testing.expectEqual(@as(?usize, 4), qd.selectBestTarget(&b200, &all_specs));

    // Detailed mismatch reasons:
    const bad_vram = qd.match(&rdna4, &s_m5_exact);
    try testing.expect(!bad_vram.matched);
    try testing.expectEqualStrings("device_id mismatch", bad_vram.mismatch_reason.?);

    var missing_feat_spec: qd.TargetSpec = .{
        .required_features = &.{"fp4"},
    };
    const r_feat = qd.match(&m5, &missing_feat_spec);
    try testing.expect(!r_feat.matched);
    try testing.expectEqualStrings("missing required feature", r_feat.mismatch_reason.?);
    try testing.expectEqualStrings("fp4", r_feat.mismatch_detail.?);

    var max_vram_spec: qd.TargetSpec = .{
        .max_vram_gb = 64,
    };
    const r_maxv = qd.match(&m5, &max_vram_spec);
    try testing.expect(!r_maxv.matched);
    try testing.expectEqualStrings("vram_gb above max_vram_gb", r_maxv.mismatch_reason.?);
    try testing.expectEqualStrings("max_vram_gb", r_maxv.mismatch_detail.?);

    const r_minv = qd.match(&rdna4, &.{ .min_vram_gb = 32 });
    try testing.expect(!r_minv.matched);
    try testing.expectEqualStrings("vram_gb below min_vram_gb", r_minv.mismatch_reason.?);
    try testing.expectEqualStrings("min_vram_gb", r_minv.mismatch_detail.?);

    const r_minc = qd.match(&rdna4, &.{ .min_gpu_cores = 96 });
    try testing.expect(!r_minc.matched);
    try testing.expectEqualStrings("gpu_cores below min_gpu_cores", r_minc.mismatch_reason.?);
    try testing.expectEqualStrings("min_gpu_cores", r_minc.mismatch_detail.?);

    var tag_spec: qd.TargetSpec = .{
        .required_tags = &.{"nonexistent-tag"},
    };
    const r_tag = qd.match(&rdna4, &tag_spec);
    try testing.expect(!r_tag.matched);
    try testing.expectEqualStrings("missing required tag", r_tag.mismatch_reason.?);
    try testing.expectEqualStrings("nonexistent-tag", r_tag.mismatch_detail.?);
}

test "quickdevice.c_abi: pinned struct layout and full C ABI lifecycle" {
    try testing.expectEqual(@as(u32, 1), qd.c_abi.qs_device_abi_version());
    if (@sizeOf(usize) == 8) {
        try testing.expectEqual(@as(usize, 40), @sizeOf(qd.c_abi.QsDeviceSummary));
        try testing.expectEqual(@as(usize, 32), @sizeOf(qd.c_abi.QsDeviceMatchResult));
    }

    // Load YAML via C ABI.
    const handle = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len).?;
    defer qd.c_abi.qs_device_free(handle);

    // Feature, endpoint, and tag predicates.
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(handle, "nax_int8", "nax_int8".len));
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_feature(handle, "fp4", "fp4".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(handle, "metal4", "metal4".len));
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(handle, "rdna4", "rdna4".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_tag(handle, "qualification-host", "qualification-host".len));

    // Null argument safety.
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(null, "nax_int8", 8));
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(handle, null, 0));

    // Summary POD struct.
    var summary: qd.c_abi.QsDeviceSummary = .{};
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_summary(handle, &summary));
    try testing.expectEqual(@as(u32, 40), summary.size);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Vendor.apple)), summary.vendor);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Arch.arm64)), summary.arch);
    try testing.expectEqual(@as(u8, @intFromEnum(qd.Os.macos)), summary.os);
    try testing.expectEqual(@as(u8, 1), summary.unified_memory);
    try testing.expectEqual(@as(u32, 80), summary.gpu_cores);
    try testing.expectEqual(@as(u32, 512), summary.vram_gb);

    // Serialize YAML & JSON through C ABI.
    var yaml_len: usize = 0;
    const yaml_c = qd.c_abi.qs_device_to_yaml(handle, &yaml_len).?;
    defer qd.c_abi.qs_device_free_string(yaml_c);
    try testing.expect(yaml_len > 0);
    try testing.expect(std.mem.indexOf(u8, yaml_c[0..yaml_len], "device_id: apple-m5-ultra-80c") != null);

    var json_len: usize = 0;
    const json_c = qd.c_abi.qs_device_to_json(handle, &json_len).?;
    defer qd.c_abi.qs_device_free_string(json_c);
    try testing.expect(json_len > 0);
    try testing.expect(std.mem.indexOf(u8, json_c[0..json_len], "\"gpu_family\": \"apple10\"") != null);

    // Match YAML recipe through C ABI (both match and mismatch).
    const ok_recipe =
        \\target:
        \\  device_id: apple-m5-ultra-80c
        \\  endpoint: metal4
        \\  required_features: [nax_int8]
        \\
    ;
    var mres: qd.c_abi.QsDeviceMatchResult = .{};
    try testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, ok_recipe.ptr, ok_recipe.len, &mres),
    );
    try testing.expectEqual(@as(u8, 1), mres.matched);
    try testing.expect(mres.specificity_score >= 1320);
    try testing.expect(mres.mismatch_reason == null);

    const bad_recipe =
        \\target:
        \\  endpoint: cuda
        \\
    ;
    try testing.expectEqual(
        @as(c_int, 0),
        qd.c_abi.qs_device_match_yaml(handle, bad_recipe.ptr, bad_recipe.len, &mres),
    );
    try testing.expectEqual(@as(u8, 0), mres.matched);
    try testing.expect(mres.mismatch_reason != null);
    try testing.expectEqualStrings("endpoint mismatch", mres.mismatch_reason.?[0..mres.mismatch_reason_len]);

    // Headless C ABI probe (NO_METAL | NO_OVERLAY).
    const probed_h = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(probed_h);
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(probed_h, "cpu", 3));
}

test "Q2 replay standalone targets without host probes or catalog fallback" {
    const targets = [_]qd.TargetSpec{
        .{ .vendor = .apple, .os = .macos, .arch = .arm64, .endpoint = "metal", .required_features = &.{"simdgroup_matrix"} },
        .{ .vendor = .apple, .gpu_family = "apple10", .endpoint = "metal", .required_features = &.{ "metal4", "nax_int8", "nax_bf16" } },
        .{ .vendor = .amd, .os = .linux, .endpoint = "rdna4", .gpu_family = "gfx120*", .min_vram_gb = 16, .required_features = &.{"wmma_bf16"} },
    };
    const cases = [_]struct { data: []const u8, best: ?usize }{
        .{ .data = @embedFile("fixtures/apple10.yaml"), .best = 1 },
        .{ .data = @embedFile("fixtures/apple9.yaml"), .best = 0 },
        .{ .data = @embedFile("fixtures/gfx1201.yaml"), .best = 2 },
        .{ .data = @embedFile("fixtures/unknown.yaml"), .best = null },
    };
    for (cases) |case| {
        var p = try qd.parseProfileYaml(testing.allocator, case.data);
        defer p.deinit(testing.allocator);
        try testing.expectEqual(case.best, qd.selectBestTarget(&p, &targets));
        try testing.expect(p.provenance.device_id == .declared);
    }
}

test "Q2 schema and missing observations fail closed" {
    const a = testing.allocator;
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "schema_version: 2\n"));
    try testing.expectError(error.InvalidValue, qd.parseTargetSpecFromYaml(a, "target:\n  runtime_abii: qs-1\n"));
    var p = try qd.parseProfileYaml(a, @embedFile("fixtures/unknown.yaml"));
    defer p.deinit(a);
    const text = try qd.serializeYaml(a, &p);
    defer a.free(text);
    var replay = try qd.parseProfileYaml(a, text);
    defer replay.deinit(a);
    for ([_]qd.TargetSpec{
        .{ .max_vram_gb = 64 }, .{ .min_gpu_cores = 0 }, .{ .unified_memory = false },
        .{ .endpoint = "*" }, .{ .runtime_abi = "qs-1" }, .{ .min_driver_version = "1" },
    }) |spec| {
        try testing.expect(!qd.match(&replay, &spec).matched);
    }
    var catalog: qd.DeviceProfile = .{};
    defer catalog.deinit(a);
    try qd.probe.applyCatalogEntry(a, &catalog, qd.probe.lookupCatalogByChip("Apple M5 Ultra").?);
    try testing.expect(!catalog.hasFeature("nax_int8"));
    try testing.expect(catalog.vram_gb == 0);
    try testing.expect(catalog.provenance.gpu_family == .catalog);
}

test "Q2 exact ABI, numeric driver floors, rejection details and explicit ties" {
    const a = testing.allocator;
    var p = try qd.parseProfileYaml(a, @embedFile("fixtures/gfx1201.yaml"));
    defer p.deinit(a);
    var spec = try qd.parseTargetSpecFromYaml(a, "target:\n  runtime_abi: qs-1\n  min_driver_version: ROCm 6.9\n  unified_memory: false\n");
    defer spec.deinit(a);
    try testing.expect(qd.match(&p, &spec).matched);
    const wrong = qd.match(&p, &.{ .runtime_abi = "qs-2" });
    try testing.expectEqualStrings("runtime_abi mismatch", wrong.mismatch_reason.?);
    try testing.expectEqualStrings("qs-2", wrong.mismatch_detail.?);
    for ([_][]const u8{ "ROCm 6.11", "CUDA 6.1", "6.x", "6..2" }) |floor| {
        try testing.expect(!qd.match(&p, &.{ .min_driver_version = floor }).matched);
    }
    const os: qd.TargetSpec = .{ .os = .linux };
    const arch: qd.TargetSpec = .{ .arch = .x86_64 };
    try testing.expectEqual(@as(?usize, 0), qd.selectBestTarget(&p, &.{ os, arch }));
    try testing.expectEqual(@as(?usize, 0), qd.selectBestTarget(&p, &.{ arch, os }));
}

test "Q2 overlays keep individual origins and reject conflicting duplicate keys" {
    const a = testing.allocator;
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "overrides:\n  tile: 32\n  tile: 64\n"));
    var base = try qd.parseProfileYaml(a, "features: [first]\noverrides:\n  tile: 32\n");
    defer base.deinit(a);
    var ov = try qd.parseOverlayYaml(a, "runtime_abi: qs-2\nadd_features: [second]\noverrides:\n  tile: 64\n");
    defer ov.deinit(a);
    var result = try qd.yaml.mergeFrom(a, &base, &ov, .project);
    defer result.deinit(a);
    try testing.expectEqualStrings("64", result.getOverride("tile").?);
    try testing.expectEqualStrings("32", base.getOverride("tile").?);
    try testing.expect(result.overrides[0].origin == .project);
    try testing.expect(result.provenance.runtime_abi == .project);
    const json = try qd.toJson(a, &result);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"features\":[\"declared\",\"project\"]") != null);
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
        try testing.expectEqual(@as(u32, 1), card);
    }
}

test "T3.8a duplicate scalar keys are rejected" {
    const a = testing.allocator;
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "name: first\nname: second\n"));
    try testing.expectError(error.InvalidValue, qd.parseOverlayYaml(a, "vendor: apple\nvendor: amd\n"));
    try testing.expectError(error.InvalidValue, qd.parseProfileYaml(a, "chip: a\nchip: b\n"));
}

test "T3.8a exact driver_version predicate" {
    const a = testing.allocator;
    var p = try qd.parseProfileYaml(a, @embedFile("fixtures/gfx1201.yaml"));
    defer p.deinit(a);
    try testing.expect(qd.match(&p, &.{ .driver_version = "ROCm 6.10" }).matched);
    const other = qd.match(&p, &.{ .driver_version = "ROCm 6.9" });
    try testing.expect(!other.matched);
    try testing.expectEqualStrings("driver_version mismatch", other.mismatch_reason.?);
    try testing.expectEqualStrings("ROCm 6.9", other.mismatch_detail.?);
    try testing.expect(!qd.match(&p, &.{ .driver_version = "" }).matched);
}

test "T3.8a non-unknown vendor, arch and OS mismatches are rejected with the wanted value" {
    const a = testing.allocator;
    var apple = try qd.parseProfileYaml(a, @embedFile("fixtures/apple10.yaml"));
    defer apple.deinit(a);
    var amd = try qd.parseProfileYaml(a, @embedFile("fixtures/gfx1201.yaml"));
    defer amd.deinit(a);

    const rv = qd.match(&apple, &.{ .vendor = .amd });
    try testing.expect(!rv.matched);
    try testing.expectEqualStrings("vendor mismatch", rv.mismatch_reason.?);
    try testing.expectEqualStrings("amd", rv.mismatch_detail.?);

    const ra = qd.match(&apple, &.{ .arch = .x86_64 });
    try testing.expect(!ra.matched);
    try testing.expectEqualStrings("arch mismatch", ra.mismatch_reason.?);
    try testing.expectEqualStrings("x86_64", ra.mismatch_detail.?);

    const ro = qd.match(&apple, &.{ .os = .linux });
    try testing.expect(!ro.matched);
    try testing.expectEqualStrings("os mismatch", ro.mismatch_reason.?);
    try testing.expectEqualStrings("linux", ro.mismatch_detail.?);

    const rv2 = qd.match(&amd, &.{ .vendor = .nvidia });
    try testing.expect(!rv2.matched);
    try testing.expectEqualStrings("nvidia", rv2.mismatch_detail.?);

    const ra2 = qd.match(&amd, &.{ .arch = .arm64 });
    try testing.expect(!ra2.matched);
    try testing.expectEqualStrings("arm64", ra2.mismatch_detail.?);

    const ro2 = qd.match(&amd, &.{ .os = .macos });
    try testing.expect(!ro2.matched);
    try testing.expectEqualStrings("macos", ro2.mismatch_detail.?);
}

test "T3.8a KFD node picker is independent of enumeration order" {
    const a = testing.allocator;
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
    try testing.expectEqual(@as(u32, 1), first_pick.node_index);
    try testing.expectEqual(@as(u32, 120001), first_pick.props.gfx_target_version);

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
        try testing.expectEqual(@as(u32, 1), pick.node_index);
        try testing.expectEqual(@as(u32, 120001), pick.props.gfx_target_version);
    }

    const none = [_]qd.probe.KfdNodeCandidate{
        .{ .node_index = 0, .props = props_cpu },
        .{ .node_index = 4, .props = props_cpu },
    };
    try testing.expect(qd.probe.pickKfdNode(&none) == null);
    const fam = try qd.probe.gfxTargetVersionToFamilyAlloc(a, first_pick.props.gfx_target_version);
    defer a.free(fam);
    try testing.expectEqualStrings("gfx1201", fam);
}

test "T3.8a all Origin variants are recorded on profiles and emitted in JSON" {
    const a = testing.allocator;

    var base: qd.DeviceProfile = .{ .source = .host };
    defer base.deinit(a);
    try qd.probe.applyCatalogEntry(a, &base, qd.probe.lookupCatalogByChip("Apple M5 Ultra").?);
    try testing.expect(base.provenance.gpu_family == .catalog);
    try testing.expect(base.provenance.memory_bandwidth_gbs == .catalog);
    try testing.expect(base.provenance.vendor == .catalog);
    try testing.expect(base.provenance.device_id == .catalog);
    try testing.expect(base.provenance.runtime_abi == .missing);

    var declared = try qd.parseProfileYaml(a, "name: Declared Device\n");
    defer declared.deinit(a);
    try testing.expect(declared.provenance.name == .declared);
    try testing.expect(declared.provenance.device_id == .derived);
    var declared_ov = try qd.parseOverlayYaml(a, "gpu_family: apple10\n");
    defer declared_ov.deinit(a);
    var declared_merged = try qd.yaml.mergeFrom(a, &declared, &declared_ov, .declared);
    defer declared_merged.deinit(a);
    try testing.expect(declared_merged.provenance.gpu_family == .declared);

    var metal: qd.DeviceProfile = .{};
    defer metal.deinit(a);
    var minfo: qd.probe.QdMetalInfo = std.mem.zeroes(qd.probe.QdMetalInfo);
    const metal_name = "Apple M5 Ultra";
    @memcpy(minfo.name[0..metal_name.len], metal_name);
    minfo.has_unified_memory = 1;
    minfo.max_threadgroup_memory_length = 32 * 1024;
    minfo.max_threads_per_threadgroup = 1024;
    minfo.language_version = (4 << 16) | 1;
    minfo.apple_family = 10;
    minfo.supports_metal4 = 1;
    minfo.supports_nax = 1;
    minfo.supports_bfloat = 1;
    try qd.probe.applyMetalProbe(a, &metal, minfo);
    try testing.expect(metal.provenance.chip == .metal);
    try testing.expect(metal.provenance.shared_mem_kb == .metal);
    try testing.expect(metal.provenance.max_threads_per_group == .metal);
    try testing.expect(metal.provenance.unified_memory == .metal);
    try testing.expect(metal.provenance.driver_version == .derived);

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
    try testing.expect(user_prof.provenance.name == .user);
    try testing.expect(proj_prof.provenance.name == .project);
    try testing.expect(env_prof.provenance.name == .environment);
    try testing.expect(exp_prof.provenance.name == .explicit);
    try testing.expect(exp_prof.provenance.vendor == .user);

    const json = try qd.toJson(a, &metal);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"name\":\"missing\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"chip\":\"metal\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"shared_mem_kb\":\"metal\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"driver_version\":\"derived\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"unified_memory\":\"metal\"") != null);

    const json_catalog = try qd.toJson(a, &base);
    defer a.free(json_catalog);
    try testing.expect(std.mem.indexOf(u8, json_catalog, "\"gpu_family\":\"catalog\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_catalog, "\"vendor\":\"catalog\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_catalog, "\"runtime_abi\":\"missing\"") != null);

    const json_user = try qd.toJson(a, &user_prof);
    defer a.free(json_user);
    const json_proj = try qd.toJson(a, &proj_prof);
    defer a.free(json_proj);
    const json_env = try qd.toJson(a, &env_prof);
    defer a.free(json_env);
    const json_exp = try qd.toJson(a, &exp_prof);
    defer a.free(json_exp);
    try testing.expect(std.mem.indexOf(u8, json_user, "\"name\":\"user\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_proj, "\"name\":\"project\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_env, "\"name\":\"environment\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_exp, "\"name\":\"explicit\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_exp, "\"vendor\":\"user\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_exp, "\"device_id\":\"catalog\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_exp, "\"gpu_family\":\"catalog\"") != null);
    const json_declared = try qd.toJson(a, &declared_merged);
    defer a.free(json_declared);
    try testing.expect(std.mem.indexOf(u8, json_declared, "\"gpu_family\":\"declared\"") != null);

    // probeHost with no overlays and no Metal stamps the probed host fields with `.host`.
    var host = try qd.probeHost(a, .{ .query_metal = false, .load_overlays = false });
    defer host.deinit(a);
    if (host.arch != .unknown) try testing.expect(host.provenance.arch == .host);
    if (host.os != .unknown) try testing.expect(host.provenance.os == .host);
    if (host.vendor != .unknown) try testing.expect(host.provenance.vendor == .host);
    const json_host = try qd.toJson(a, &host);
    defer a.free(json_host);

    // Every Origin variant name is emitted verbatim in the JSON provenance maps.
    try testing.expectEqual(@as(usize, 10), std.enums.values(qd.profile.Origin).len);
    const all_tags = [_][]const u8{
        @tagName(qd.profile.Origin.missing),
        @tagName(qd.profile.Origin.host),
        @tagName(qd.profile.Origin.metal),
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
        for ([_][]const u8{ json, json_catalog, json_user, json_proj, json_env, json_exp, json_declared, json_host }) |doc| {
            if (std.mem.indexOf(u8, doc, tag) != null) found = true;
        }
        try testing.expect(found);
    }
}

test "T3.8a probeHost marks values from an explicit overlay with the explicit origin" {
    const a = testing.allocator;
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
        .load_overlays = false,
        .explicit_overlay_path = overlay_path,
    });
    defer prof.deinit(a);
    try testing.expectEqualStrings("Explicit Host", prof.name);
    try testing.expect(prof.provenance.name == .explicit);
    try testing.expectEqualStrings("qs-9", prof.runtime_abi);
    try testing.expect(prof.provenance.runtime_abi == .explicit);
    if (prof.arch != .unknown) try testing.expect(prof.provenance.arch == .host);
}

// ── devmatch Unified Partial-Order Matcher Tests (#275 / #276) ───────────────

test "devmatch parse refuses wildcards, devices_any, conflicting forms, empty sets, bad bounds, and unmarked empty" {
    const a = testing.allocator;
    const dm = qd.devmatch;

    // M14: bare `*`, `?`, interior `*`, multiple `*`, empty string, unknown, default endpoint.
    const invalid_patterns = [_][]const u8{
        "target:\n  device_id: \"*\"\n",
        "target:\n  gpu_family: \"apple1?\"\n",
        "target:\n  chip: \"Apple*M5\"\n",
        "target:\n  chip: \"Apple M5**\"\n",
        "target:\n  chip: \"\"\n",
        "target:\n  chip: unknown\n",
        "target:\n  endpoint: \"*\"\n",
        "target:\n  endpoint: \"rdna4*\"\n",
        "target:\n  endpoint: \"rdna?\"\n",
        "target:\n  endpoint: default\n",
        "target:\n  endpoint: unknown\n",
        "target:\n  required_features: [\"nax*\"]\n",
        "target:\n  required_tags: [\"tier?\"]\n",
        "target:\n  runtime_abi: \"qs-*\"\n",
    };
    for (invalid_patterns) |doc| {
        try testing.expectError(error.InvalidPattern, dm.parseTargetYaml(a, doc));
    }

    // `devices` / `devices_any` refused (cross-field disjunction).
    try testing.expectError(error.UnsupportedPredicate, dm.parseTargetYaml(a, "target:\n  devices: [m5]\n"));
    try testing.expectError(error.UnsupportedPredicate, dm.parseTargetYaml(a, "target:\n  devices_any: [m5]\n"));
    try testing.expectError(error.UnsupportedPredicate, dm.parseTargetYaml(a, "target:\n  device: m5\n"));

    // Both singular and `*_any` in one file refused.
    const conflicting = [_][]const u8{
        "target:\n  chip: Apple M5\n  chips_any: [Apple M4]\n",
        "target:\n  vendor: apple\n  vendors: [amd]\n",
        "target:\n  arch: arm64\n  arches_any: [x86_64]\n",
        "target:\n  os: macos\n  oses: [linux]\n",
        "target:\n  backend: metal\n  backends_any: [cuda]\n",
        "target:\n  gpu_family: apple10\n  gpu_families: [apple9]\n",
        "target:\n  endpoint: metal\n  endpoints_any: [cuda]\n",
        "target:\n  device_id: m5\n  device_ids: [m4]\n",
        "target:\n  wave_size: 32\n  min_wave_size: 16\n",
        "target:\n  shared_mem_kb: 32\n  max_shared_mem_kb: 64\n",
        "target:\n  driver_version: ROCm 6.10\n  min_driver_version: CUDA 6.9\n",
    };
    for (conflicting) |doc| {
        try testing.expectError(error.ConflictingConstraint, dm.parseTargetYaml(a, doc));
    }

    // Empty flow sets and empty block sets refused.
    const empty_sets = [_][]const u8{
        "target:\n  chips_any: []\n",
        "target:\n  vendors_any: []\n",
        "target:\n  required_features: []\n",
        "target:\n  required_tags:\n  vendor: apple\n",
        "target:\n  endpoints_any:\n",
    };
    for (empty_sets) |doc| {
        try testing.expectError(error.EmptyConstraint, dm.parseTargetYaml(a, doc));
    }

    // Inverted numeric and driver bounds refused (`min > max`).
    const bad_intervals = [_][]const u8{
        "target:\n  min_vram_gb: 256\n  max_vram_gb: 64\n",
        "target:\n  min_gpu_cores: 80\n  max_gpu_cores: 40\n",
        "target:\n  min_shared_mem_kb: 64\n  max_shared_mem_kb: 32\n",
        "target:\n  min_wave_size: 64\n  max_wave_size: 32\n",
        "target:\n  min_driver_version: ROCm 6.11\n  max_driver_version: ROCm 6.9\n",
        "target:\n  driver_version: ROCm 6.10\n  min_driver_version: ROCm 6.11\n",
    };
    for (bad_intervals) |doc| {
        try testing.expectError(error.InvalidInterval, dm.parseTargetYaml(a, doc));
    }

    // Bad driver syntax refused at parse time.
    for ([_][]const u8{
        "target:\n  min_driver_version: \"6.x\"\n",
        "target:\n  min_driver_version: \"6..2\"\n",
        "target:\n  driver_version: unknown\n",
    }) |doc| {
        try testing.expectError(error.InvalidDriverVersion, dm.parseTargetYaml(a, doc));
    }

    // Unknown predicate keys and bad enums refused.
    try testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  runtime_abii: qs-1\n"));
    try testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  vendor: unknown\n"));
    try testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  backend: vulkan\n"));

    // Empty predicate requires `fallback: true`.
    try testing.expectError(error.FallbackRequired, dm.parseTargetYaml(a, "target: {}\n"));
    try testing.expectError(error.FallbackRequired, dm.parseTargetYaml(a, "target:\n  fallback: false\n"));
    var fb = try dm.parseTargetYaml(a, "target:\n  fallback: true\n");
    defer fb.deinit(a);
    try testing.expect(fb.isEmpty());
    try testing.expect(fb.fallback);
    try testing.expectEqual(@as(u8, 0), fb.tier());
}

test "devmatch M16 resolveDeviceEndpoint and single active endpoint semantics" {
    const a = testing.allocator;
    const dm = qd.devmatch;

    var apple10_prof = try qd.parseProfileYaml(a, @embedFile("fixtures/apple10.yaml"));
    defer apple10_prof.deinit(a);
    const apple10 = dm.MatchProfile.fromDeviceProfile(&apple10_prof);

    // Primary endpoint comes from `endpoints[0]` (`metal`), never `cpu` in `endpoints[2]`.
    try testing.expectEqualStrings("metal", dm.resolveDeviceEndpoint(null, &apple10));
    try testing.expectEqualStrings("cpu", dm.resolveDeviceEndpoint("cpu", &apple10));

    var cpu_pred = try dm.parseTargetYaml(a, "target:\n  endpoint: cpu\n");
    defer cpu_pred.deinit(a);
    try testing.expect(!dm.accepts(&apple10, &cpu_pred).matched);
    try testing.expect(dm.acceptsWithEndpoint(&apple10, "cpu", &cpu_pred).matched);

    // `-` hierarchy for endpoints: `rdna4` accepts `rdna4` and `rdna4-gfx1201`, not `rdna40`.
    var rdna4_pred = try dm.parseTargetYaml(a, "target:\n  endpoint: rdna4\n");
    defer rdna4_pred.deinit(a);
    var rdna4_sub_pred = try dm.parseTargetYaml(a, "target:\n  endpoint: rdna4-gfx1201\n");
    defer rdna4_sub_pred.deinit(a);

    try testing.expect(dm.contains(&rdna4_pred, &rdna4_sub_pred));
    try testing.expect(!dm.contains(&rdna4_sub_pred, &rdna4_pred));
    try testing.expect(dm.strictlyInside(&rdna4_sub_pred, &rdna4_pred));

    const dev_sub: dm.MatchProfile = .{ .endpoint = "rdna4-gfx1201" };
    const dev_other: dm.MatchProfile = .{ .endpoint = "rdna40" };
    try testing.expect(dm.accepts(&dev_sub, &rdna4_pred).matched);
    try testing.expect(!dm.accepts(&dev_other, &rdna4_pred).matched);
}

test "devmatch M13 unedited apple-nax vs m5-ultra-512 refused at seal; edited set selects m5-ultra-512" {
    const a = testing.allocator;
    const dm = qd.devmatch;

    // Unedited apple-nax (tier 2) and unedited m5-ultra-512 (tier 2, incomparable features + vram)
    // must be refused at seal time, naming both conflicting candidates.
    var unedited_nax = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  required_features:
        \\    - metal4
        \\    - nax_int8
        \\    - nax_bf16
        \\
    );
    defer unedited_nax.deinit(a);

    var unedited_m5 = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  endpoint: metal
        \\  gpu_family: apple10*
        \\  min_vram_gb: 256
        \\  min_gpu_cores: 64
        \\  unified_memory: true
        \\  required_features:
        \\    - metal4
        \\    - nax_int8
        \\
    );
    defer unedited_m5.deinit(a);

    var conflict: dm.TieConflict = undefined;
    const unedited_cands = [_]dm.Candidate{
        .{ .predicate = unedited_nax, .name = "apple-nax" },
        .{ .predicate = unedited_m5, .name = "m5-ultra-512" },
    };
    try testing.expectError(error.AmbiguousTie, dm.seal(&unedited_cands, &conflict));
    try testing.expectEqual(@as(usize, 0), conflict.first_index);
    try testing.expectEqual(@as(usize, 1), conflict.second_index);
    try testing.expectEqualStrings("apple-nax", conflict.first_name);
    try testing.expectEqualStrings("m5-ultra-512", conflict.second_name);
    try testing.expectEqual(@as(u8, 2), conflict.tier);

    // Edited recipe set (per #275 section 4) seals cleanly and ranks deterministically.
    var apple_metal = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  required_features:
        \\    - simdgroup_matrix
        \\
    );
    defer apple_metal.deinit(a);

    var apple_nax = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  os: macos
        \\  arch: arm64
        \\  endpoint: metal
        \\  gpu_family: apple10
        \\  required_features:
        \\    - metal4
        \\    - nax_int8
        \\    - nax_bf16
        \\    - simdgroup_matrix
        \\
    );
    defer apple_nax.deinit(a);

    var m5_ultra = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: apple
        \\  arch: arm64
        \\  os: macos
        \\  endpoint: metal
        \\  chip: "Apple M5 Ultra*"
        \\  gpu_family: apple10
        \\  min_vram_gb: 256
        \\  min_gpu_cores: 64
        \\  unified_memory: true
        \\  required_features:
        \\    - metal4
        \\    - nax_int8
        \\    - nax_bf16
        \\    - simdgroup_matrix
        \\
    );
    defer m5_ultra.deinit(a);

    var rdna4 = try dm.parseTargetYaml(a,
        \\target:
        \\  vendor: amd
        \\  os: linux
        \\  arch: x86_64
        \\  endpoint: rdna4
        \\  gpu_family: gfx120*
        \\  min_vram_gb: 16
        \\  required_features:
        \\    - wmma_bf16
        \\
    );
    defer rdna4.deinit(a);

    // Verify strict nesting chain: m5_ultra (tier 3) ⊂ apple_nax (tier 2) ⊂ apple_metal (tier 1).
    try testing.expect(dm.strictlyInside(&apple_nax, &apple_metal));
    try testing.expect(dm.strictlyInside(&m5_ultra, &apple_nax));
    try testing.expect(dm.outranks(&m5_ultra, &apple_nax));
    try testing.expect(dm.outranks(&apple_nax, &apple_metal));
    try testing.expect(dm.outranks(&m5_ultra, &apple_metal));

    const cands = [_]dm.Candidate{
        .{ .predicate = apple_metal, .name = "apple-metal" },
        .{ .predicate = apple_nax, .name = "apple-nax" },
        .{ .predicate = m5_ultra, .name = "m5-ultra-512" },
        .{ .predicate = rdna4, .name = "rdna4-gfx1201" },
    };
    const sealed = try dm.seal(&cands, null);

    const m5_dev: dm.MatchProfile = .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .endpoints = &.{ "metal", "metal4", "cpu" },
        .vram_gb = 512,
        .gpu_cores = 80,
        .unified_memory = true,
        .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
    };
    try testing.expectEqual(@as(?usize, 2), dm.select(sealed, &m5_dev));

    // M20: chain is least-specific-first regardless of input order, ending with select(device).
    const order = try dm.chain(a, sealed, &m5_dev);
    defer a.free(order);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, order);

    // Reverse input order produces the exact same canonical chain (by candidate name).
    const rev_cands = [_]dm.Candidate{
        .{ .predicate = rdna4, .name = "rdna4-gfx1201" },
        .{ .predicate = m5_ultra, .name = "m5-ultra-512" },
        .{ .predicate = apple_nax, .name = "apple-nax" },
        .{ .predicate = apple_metal, .name = "apple-metal" },
    };
    const rev_sealed = try dm.seal(&rev_cands, null);
    const rev_order = try dm.chain(a, rev_sealed, &m5_dev);
    defer a.free(rev_order);
    try testing.expectEqual(@as(usize, 3), rev_order.len);
    try testing.expectEqualStrings("apple-metal", rev_cands[rev_order[0]].name);
    try testing.expectEqualStrings("apple-nax", rev_cands[rev_order[1]].name);
    try testing.expectEqualStrings("m5-ultra-512", rev_cands[rev_order[2]].name);
    try testing.expectEqual(rev_order[2], dm.select(rev_sealed, &m5_dev).?);
}

test "devmatch M15 containment tie rules and M06/M08 Step 2 readiness" {
    const dm = qd.devmatch;

    // M15: `Apple M5 Max*` strictly inside `Apple M5*`, order-independent.
    const m5_any: dm.Predicate = .{ .chip = &.{dm.StringPattern.prefix("Apple M5")} };
    const m5_max: dm.Predicate = .{ .chip = &.{dm.StringPattern.prefix("Apple M5 Max")} };
    try testing.expect(dm.strictlyInside(&m5_max, &m5_any));

    const dev_m5_max: dm.MatchProfile = .{ .chip = "Apple M5 Max" };
    const s1 = try dm.seal(&.{
        .{ .predicate = m5_any, .name = "m5" },
        .{ .predicate = m5_max, .name = "m5-max" },
    }, null);
    try testing.expectEqual(@as(?usize, 1), dm.select(s1, &dev_m5_max));
    const s2 = try dm.seal(&.{
        .{ .predicate = m5_max, .name = "m5-max" },
        .{ .predicate = m5_any, .name = "m5" },
    }, null);
    try testing.expectEqual(@as(?usize, 0), dm.select(s2, &dev_m5_max));

    // Identical and incomparable overlapping pairs at same tier with equal priority are refused at seal.
    var conflict: dm.TieConflict = undefined;
    try testing.expectError(error.AmbiguousTie, dm.seal(&.{
        .{ .predicate = m5_any, .name = "dup-a" },
        .{ .predicate = m5_any, .name = "dup-b" },
    }, &conflict));
    try testing.expectEqualStrings("dup-a", conflict.first_name);
    try testing.expectEqualStrings("dup-b", conflict.second_name);

    const only_linux: dm.Predicate = .{ .os = dm.OsSet.one(.linux) };
    const only_x64: dm.Predicate = .{ .arch = dm.ArchSet.one(.x86_64) };
    try testing.expectError(error.AmbiguousTie, dm.seal(&.{
        .{ .predicate = only_linux, .name = "linux" },
        .{ .predicate = only_x64, .name = "x86_64" },
    }, &conflict));
    try testing.expectEqual(@as(u8, 0), conflict.tier);

    // M06: A (tier 3, strictly inside B), B (tier 3), C (tier 2) -> A wins across all permutations;
    // selectWithRunnerUp returns A then B.
    const cand_a: dm.Candidate = .{
        .predicate = .{
            .chip = &.{dm.StringPattern.prefix("Apple M5 Max")},
            .vram_gb = dm.Interval.atLeast(64),
            .backend = dm.BackendSet.one(.metal),
            .shared_mem_kb = dm.Interval.atLeast(32),
            .wave_size = dm.Interval.exact(32),
        },
        .name = "A",
    };
    const cand_b: dm.Candidate = .{
        .predicate = .{
            .chip = &.{dm.StringPattern.prefix("Apple M5")},
            .vram_gb = dm.Interval.atLeast(32),
            .backend = dm.BackendSet.one(.metal),
        },
        .name = "B",
    };
    const cand_c: dm.Candidate = .{
        .predicate = .{
            .gpu_family = &.{dm.StringPattern.exact("apple10")},
            .backend = dm.BackendSet.one(.metal),
        },
        .priority = 100, // higher priority at lower tier MUST NOT beat tier 3
        .name = "C",
    };
    const cand_fb: dm.Candidate = .{
        .predicate = .{ .fallback = true },
        .priority = 999,
        .name = "fallback",
    };

    const dev_m06: dm.MatchProfile = .{
        .vendor = .apple,
        .chip = "Apple M5 Max",
        .gpu_family = "apple10",
        .backend = .metal,
        .vram_gb = 128,
        .shared_mem_kb = 32,
        .wave_size = 32,
    };
    const m06_sealed = try dm.seal(&.{ cand_fb, cand_c, cand_b, cand_a }, null);
    const res = dm.selectWithRunnerUp(m06_sealed, &dev_m06, null);
    try testing.expectEqual(@as(?usize, 3), res.winner);
    try testing.expectEqual(@as(?usize, 2), res.runner_up);

    // Unknown wave_size (null) never satisfies a constrained wave_size interval.
    var dev_no_wave = dev_m06;
    dev_no_wave.wave_size = null;
    try testing.expect(!dm.accepts(&dev_no_wave, &cand_a.predicate).matched);
    try testing.expectEqual(@as(?usize, 2), dm.select(m06_sealed, &dev_no_wave));

    // Pinned candidate wins over higher-tier unpinned candidates; priority and contract_minor break same-frontier ties.
    const pinned_fb: dm.Candidate = .{
        .predicate = .{ .fallback = true },
        .pinned = true,
        .name = "pinned-fallback",
    };
    const pinned_sealed = try dm.seal(&.{ cand_a, pinned_fb }, null);
    try testing.expectEqual(@as(?usize, 1), dm.select(pinned_sealed, &dev_m06));

    // M08: vendor alias `ati` normalizes to `.amd`.
    try testing.expectEqual(qd.Vendor.amd, qd.Vendor.parse("ati").?);
}

// ── Seeded 10,000-Case Property Test (#275 §6) ───────────────────────────────

const PropScratch = struct {
    const dev_id_pats = [_]qd.devmatch.StringPattern{
        qd.devmatch.StringPattern.exact("apple-m5-ultra"),
        qd.devmatch.StringPattern.prefix("apple-m5"),
        qd.devmatch.StringPattern.exact("amd-gfx1201"),
        qd.devmatch.StringPattern.prefix("amd-gfx12"),
    };
    const chip_pats = [_]qd.devmatch.StringPattern{
        qd.devmatch.StringPattern.exact("Apple M5 Ultra"),
        qd.devmatch.StringPattern.prefix("Apple M5"),
        qd.devmatch.StringPattern.prefix("Apple M"),
        qd.devmatch.StringPattern.exact("Radeon RX 9070"),
    };
    const fam_pats = [_]qd.devmatch.StringPattern{
        qd.devmatch.StringPattern.exact("apple10"),
        qd.devmatch.StringPattern.prefix("apple"),
        qd.devmatch.StringPattern.exact("gfx1201"),
        qd.devmatch.StringPattern.prefix("gfx120"),
    };
    const endpoints = [_][]const u8{ "metal", "rdna4", "rdna4-gfx1201", "cuda", "cpu" };
    const abis = [_][]const u8{ "qs-1", "qs-2" };
    const drivers = [_][]const u8{ "ROCm 6.9", "ROCm 6.10", "ROCm 6.11", "Metal 4.0", "Metal 4.1", "6.10" };
    const feats = [_][]const u8{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix", "wmma_bf16" };
    const tags = [_][]const u8{ "tier1", "workstation", "discrete" };

    const dev_ids = [_][]const u8{ "", "apple-m5-ultra", "apple-m5-max", "amd-gfx1201", "amd-gfx1200", "other" };
    const chips = [_][]const u8{ "", "Apple M5 Ultra", "Apple M5 Max", "Apple M4", "Radeon RX 9070", "UnknownChip" };
    const fams = [_][]const u8{ "", "apple10", "apple9", "gfx1201", "gfx1200", "sm_89" };
    const dev_eps = [_][]const u8{ "", "metal", "rdna4", "rdna4-gfx1201", "rdna40", "cuda", "cpu" };
    const dev_abis = [_][]const u8{ "", "qs-1", "qs-2", "qs-3" };
    const dev_drivers = [_][]const u8{ "", "ROCm 6.8", "ROCm 6.9", "ROCm 6.10", "ROCm 6.12", "Metal 4.1", "6.10", "bad" };

    fn randPredicate(
        rng: std.Random,
        pat_buf: *[12]qd.devmatch.StringPattern,
        str_buf: *[12][]const u8,
    ) qd.devmatch.Predicate {
        const dm = qd.devmatch;
        var p: dm.Predicate = .{};
        var pb: usize = 0;
        var sb: usize = 0;

        // Low probability per field so predicates overlap frequently and exercise rich partial orders.
        if (rng.uintLessThan(u8, 6) == 0) {
            const count: usize = 1 + rng.uintLessThan(usize, 2);
            const start = pb;
            for (0..count) |_| {
                pat_buf[pb] = dev_id_pats[rng.uintLessThan(usize, dev_id_pats.len)];
                pb += 1;
            }
            p.device_id = pat_buf[start..pb];
        }
        if (rng.uintLessThan(u8, 5) == 0) {
            const count: usize = 1 + rng.uintLessThan(usize, 2);
            const start = pb;
            for (0..count) |_| {
                pat_buf[pb] = chip_pats[rng.uintLessThan(usize, chip_pats.len)];
                pb += 1;
            }
            p.chip = pat_buf[start..pb];
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            const count: usize = 1 + rng.uintLessThan(usize, 2);
            const start = pb;
            for (0..count) |_| {
                pat_buf[pb] = fam_pats[rng.uintLessThan(usize, fam_pats.len)];
                pb += 1;
            }
            p.gpu_family = pat_buf[start..pb];
        }
        if (rng.uintLessThan(u8, 3) == 0) {
            p.vendor.mask = 1 + rng.uintLessThan(u8, 15); // non-empty subset of 4 vendors
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            p.arch.mask = 1 + rng.uintLessThan(u8, 3);
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            p.os.mask = 1 + rng.uintLessThan(u8, 7);
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            p.backend.mask = 1 + rng.uintLessThan(u8, 31);
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            const count: usize = 1 + rng.uintLessThan(usize, 2);
            const start = sb;
            for (0..count) |_| {
                str_buf[sb] = endpoints[rng.uintLessThan(usize, endpoints.len)];
                sb += 1;
            }
            p.endpoint = str_buf[start..sb];
        }
        if (rng.uintLessThan(u8, 6) == 0) {
            p.runtime_abi = abis[rng.uintLessThan(usize, abis.len)];
        }
        if (rng.uintLessThan(u8, 5) == 0) {
            const raw = drivers[rng.uintLessThan(usize, drivers.len)];
            p.driver = switch (rng.uintLessThan(u8, 3)) {
                0 => dm.DriverRange.exact(raw) catch unreachable,
                1 => dm.DriverRange.atLeast(raw) catch unreachable,
                else => dm.DriverRange.atMost(raw) catch unreachable,
            };
        }
        if (rng.uintLessThan(u8, 4) == 0) {
            const vals = [_]u32{ 16, 32, 64, 128, 256, 512 };
            const a_v = vals[rng.uintLessThan(usize, vals.len)];
            const b_v = vals[rng.uintLessThan(usize, vals.len)];
            p.vram_gb = switch (rng.uintLessThan(u8, 3)) {
                0 => dm.Interval.atLeast(a_v),
                1 => dm.Interval.atMost(b_v),
                else => dm.Interval.between(@min(a_v, b_v), @max(a_v, b_v)),
            };
        }
        if (rng.uintLessThan(u8, 5) == 0) {
            const vals = [_]u32{ 16, 32, 64 };
            const v = vals[rng.uintLessThan(usize, vals.len)];
            p.wave_size = if (rng.boolean()) dm.Interval.exact(v) else dm.Interval.atLeast(v);
        }
        if (rng.uintLessThan(u8, 5) == 0) {
            p.unified_memory = rng.boolean();
        }
        if (rng.uintLessThan(u8, 3) == 0) {
            const count: usize = 1 + rng.uintLessThan(usize, 2);
            const start = sb;
            for (0..count) |_| {
                str_buf[sb] = feats[rng.uintLessThan(usize, feats.len)];
                sb += 1;
            }
            p.features = str_buf[start..sb];
        }
        if (rng.uintLessThan(u8, 5) == 0) {
            const start = sb;
            str_buf[sb] = tags[rng.uintLessThan(usize, tags.len)];
            sb += 1;
            p.tags = str_buf[start..sb];
        }
        if (p.isEmpty()) p.fallback = true;
        return p;
    }

    fn randDevice(
        rng: std.Random,
        feat_buf: *[5][]const u8,
        tag_buf: *[3][]const u8,
    ) qd.devmatch.MatchProfile {
        var f_len: usize = 0;
        for (feats) |f| {
            if (rng.boolean()) {
                feat_buf[f_len] = f;
                f_len += 1;
            }
        }
        var t_len: usize = 0;
        for (tags) |t| {
            if (rng.boolean()) {
                tag_buf[t_len] = t;
                t_len += 1;
            }
        }
        const vrams = [_]?u32{ null, 16, 32, 64, 128, 256, 512 };
        const waves = [_]?u32{ null, 16, 32, 64 };
        const ums = [_]?bool{ null, false, true };
        return .{
            .device_id = dev_ids[rng.uintLessThan(usize, dev_ids.len)],
            .chip = chips[rng.uintLessThan(usize, chips.len)],
            .gpu_family = fams[rng.uintLessThan(usize, fams.len)],
            .vendor = @enumFromInt(rng.uintLessThan(u8, 5)),
            .arch = @enumFromInt(rng.uintLessThan(u8, 3)),
            .os = @enumFromInt(rng.uintLessThan(u8, 4)),
            .backend = @enumFromInt(rng.uintLessThan(u8, 6)),
            .endpoint = dev_eps[rng.uintLessThan(usize, dev_eps.len)],
            .runtime_abi = dev_abis[rng.uintLessThan(usize, dev_abis.len)],
            .driver_version = dev_drivers[rng.uintLessThan(usize, dev_drivers.len)],
            .vram_gb = vrams[rng.uintLessThan(usize, vrams.len)],
            .gpu_cores = vrams[rng.uintLessThan(usize, vrams.len)],
            .shared_mem_kb = waves[rng.uintLessThan(usize, waves.len)],
            .wave_size = waves[rng.uintLessThan(usize, waves.len)],
            .unified_memory = ums[rng.uintLessThan(usize, ums.len)],
            .features = feat_buf[0..f_len],
            .tags = tag_buf[0..t_len],
        };
    }
};

test "devmatch seeded 10000-case property test (containment, partial order, seal, permutation invariance)" {
    const dm = qd.devmatch;
    var prng = std.Random.DefaultPrng.init(0x5153_4445_564D_4154);
    const rng = prng.random();

    const N_CANDS = 6;
    const N_DEVS = 4;

    var trial: usize = 0;
    while (trial < 10_000) : (trial += 1) {
        var pat_bufs: [N_CANDS][12]dm.StringPattern = undefined;
        var str_bufs: [N_CANDS][12][]const u8 = undefined;
        var cands: [N_CANDS]dm.Candidate = undefined;
        var sealed_len: usize = 0;

        for (0..N_CANDS) |k| {
            const pred = PropScratch.randPredicate(rng, &pat_bufs[k], &str_bufs[k]);
            try pred.validate();

            // Irreflexivity of `outranks` and reflexivity of `contains`/`overlaps`.
            try testing.expect(!dm.outranks(&pred, &pred));
            try testing.expect(dm.contains(&pred, &pred));
            try testing.expect(dm.overlaps(&pred, &pred));

            cands[sealed_len] = .{
                .predicate = pred,
                .priority = rng.intRangeAtMost(i32, 0, 2),
                .contract_minor = rng.uintLessThan(u16, 2),
                .pinned = rng.uintLessThan(u8, 8) == 0,
                .name = "c",
            };
            // Only keep candidate if the growing set stays sealed.
            if (dm.seal(cands[0 .. sealed_len + 1], null)) |_| {
                sealed_len += 1;
            } else |err| {
                try testing.expectEqual(error.AmbiguousTie, err);
            }
        }

        const active = cands[0..sealed_len];
        const sealed = try dm.seal(active, null);

        // Check partial-order axioms across all pairs & triples.
        for (active, 0..) |*a, i| {
            for (active, 0..) |*b, j| {
                if (dm.contains(&b.predicate, &a.predicate)) {
                    // Containment never contradicts identity tier.
                    try testing.expect(a.predicate.tier() >= b.predicate.tier());
                }
                if (dm.outranks(&a.predicate, &b.predicate)) {
                    try testing.expect(!dm.outranks(&b.predicate, &a.predicate));
                    for (active) |*c| {
                        if (dm.outranks(&b.predicate, &c.predicate)) {
                            try testing.expect(dm.outranks(&a.predicate, &c.predicate));
                        }
                    }
                }
                _ = i;
                _ = j;
            }
        }

        // Build a random permutation of `active`.
        var perm: [N_CANDS]usize = undefined;
        var perm_cands: [N_CANDS]dm.Candidate = undefined;
        for (0..sealed_len) |i| perm[i] = i;
        rng.shuffle(usize, perm[0..sealed_len]);
        for (0..sealed_len) |i| perm_cands[i] = active[perm[i]];
        const perm_sealed = try dm.seal(perm_cands[0..sealed_len], null);

        // Test against N_DEVS random devices per trial (40,000 device evaluations total).
        for (0..N_DEVS) |_| {
            var feat_buf: [5][]const u8 = undefined;
            var tag_buf: [3][]const u8 = undefined;
            const dev = PropScratch.randDevice(rng, &feat_buf, &tag_buf);

            var acc: [N_CANDS]bool = undefined;
            for (active, 0..) |*c, i| {
                acc[i] = dm.accepts(&dev, &c.predicate).matched;
            }

            // Containment & overlap soundness against `accepts`.
            for (active, 0..) |*a, i| {
                for (active, 0..) |*b, j| {
                    if (dm.contains(&b.predicate, &a.predicate) and acc[i]) {
                        try testing.expect(acc[j]);
                    }
                    if (acc[i] and acc[j]) {
                        try testing.expect(dm.overlaps(&a.predicate, &b.predicate));
                    }
                }
            }

            const winner = dm.select(sealed, &dev);
            const perm_winner = dm.select(perm_sealed, &dev);

            // Permutation invariance of `select`.
            if (winner) |w| {
                try testing.expect(acc[w]);
                try testing.expect(perm_winner != null);
                try testing.expectEqual(w, perm[perm_winner.?]);

                // Maximality: no accepting candidate with the same pinned status outranks winner.
                const any_pinned = active[w].pinned;
                for (active, 0..) |*other, j| {
                    if (!acc[j]) continue;
                    if (any_pinned and !other.pinned) continue;
                    if (!any_pinned) try testing.expect(!other.pinned);
                    try testing.expect(!dm.outranks(&other.predicate, &active[w].predicate));
                }
            } else {
                try testing.expect(perm_winner == null);
                for (acc[0..sealed_len]) |ok| try testing.expect(!ok);
            }

            // Chain invariants: topological in `≻`, ends with `select`, permutation-invariant.
            var out1: [N_CANDS]usize = undefined;
            var scr1: [N_CANDS]usize = undefined;
            var out2: [N_CANDS]usize = undefined;
            var scr2: [N_CANDS]usize = undefined;
            const ch1 = try dm.chainBuf(sealed, &dev, null, &out1, &scr1);
            const ch2 = try dm.chainBuf(perm_sealed, &dev, null, &out2, &scr2);

            try testing.expectEqual(ch1.len, ch2.len);
            if (ch1.len > 0) {
                try testing.expectEqual(winner.?, ch1[ch1.len - 1]);
            }
            for (ch1, 0..) |idx_a, pos_a| {
                try testing.expectEqual(idx_a, perm[ch2[pos_a]]);
                for (ch1[pos_a + 1 ..]) |idx_b| {
                    if (active[idx_a].pinned == active[idx_b].pinned) {
                        try testing.expect(!dm.outranks(&active[idx_a].predicate, &active[idx_b].predicate));
                    }
                }
            }
        }
    }
}
