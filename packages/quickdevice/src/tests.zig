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
    try testing.expectEqualStrings("sm_120", rtx5090.gpu_family);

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
    try testing.expectEqual(@as(u32, 2), qd.c_abi.qs_device_abi_version());
    if (@sizeOf(usize) == 8) {
        try testing.expectEqual(@as(usize, 40), @sizeOf(qd.c_abi.QsDeviceSummary));
        try testing.expectEqual(@as(usize, 32), @sizeOf(qd.c_abi.QsDeviceMatchResult));
        try testing.expectEqual(@as(usize, 48), @sizeOf(qd.c_abi.QsDeviceCapabilities));
        try testing.expectEqual(@as(usize, 864), @sizeOf(qd.c_abi.QsDeviceProbeReport));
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
    var ov = try qd.parseOverlayYaml(a, "name: project-tune\noverrides:\n  tile: 64\n");
    defer ov.deinit(a);
    var result = try qd.yaml.mergeFrom(a, &base, &ov, .project);
    defer result.deinit(a);
    try testing.expectEqualStrings("64", result.getOverride("tile").?);
    try testing.expectEqualStrings("32", base.getOverride("tile").?);
    try testing.expect(result.overrides[0].origin == .project);
    try testing.expect(result.provenance.name == .project);

    // A project overlay may never forge runtime_abi; operator-controlled origins may declare it.
    var abi_proj_ov = try qd.parseOverlayYaml(a, "runtime_abi: qs-2\n");
    defer abi_proj_ov.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .project));
    var abi_user = try qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .user);
    defer abi_user.deinit(a);
    try testing.expectEqualStrings("qs-2", abi_user.runtime_abi);
    try testing.expect(abi_user.provenance.runtime_abi == .user);
    var abi_explicit = try qd.yaml.mergeFrom(a, &base, &abi_proj_ov, .explicit);
    defer abi_explicit.deinit(a);
    try testing.expectEqualStrings("qs-2", abi_explicit.runtime_abi);
    try testing.expect(abi_explicit.provenance.runtime_abi == .explicit);

    // A project overlay may only narrow features; adding unprobed ones is rejected.
    var add_ov = try qd.parseOverlayYaml(a, "add_features: [unprobed]\n");
    defer add_ov.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &base, &add_ov, .project));
    var filter_ov = try qd.parseOverlayYaml(a, "features: [first]\n");
    defer filter_ov.deinit(a);
    var filtered = try qd.yaml.mergeFrom(a, &base, &filter_ov, .project);
    defer filtered.deinit(a);
    try testing.expect(filtered.hasFeature("first"));
    const json = try qd.toJson(a, &filtered);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"features\":[\"project\"]") != null);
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

    // Probe synthetic CUDA, KFD, and plugin origins so all 13 Origin variants are verified.
    var cuda_prof: qd.DeviceProfile = .{};
    defer cuda_prof.deinit(a);
    var cinfo: qd.cuda_probe.CudaProbeInfo = .{
        .has_cc_major = true,
        .has_cc_minor = true,
        .cc_major = 12,
        .cc_minor = 1,
        .warp_size = 32,
        .total_mem_bytes = 128 * 1024 * 1024 * 1024,
        .has_integrated = true,
        .integrated = true,
    };
    const cname = "NVIDIA GB10";
    @memcpy(cinfo.name_buf[0..cname.len], cname);
    cinfo.name_len = cname.len;
    try qd.cuda_probe.applyCudaProbe(a, &cuda_prof, cinfo, 0);
    const json_cuda = try qd.toJson(a, &cuda_prof);
    defer a.free(json_cuda);

    var kfd_prof: qd.DeviceProfile = .{};
    defer kfd_prof.deinit(a);
    try qd.probe.applyKfdNode(a, &kfd_prof, .{
        .cpu_cores_count = 32,
        .gfx_target_version = 110501,
        .simd_count = 160,
        .simd_per_cu = 4,
        .lds_size_in_kb = 64,
        .wave_front_size = 32,
    }, 128 * 1024 * 1024 * 1024);
    const json_kfd = try qd.toJson(a, &kfd_prof);
    defer a.free(json_kfd);

    const PluginHook = struct {
        fn run(alloc: std.mem.Allocator, p: *qd.DeviceProfile, _: ?*anyopaque) anyerror!void {
            try p.setCompileTarget(alloc, "plugin_target");
        }
    };
    qd.clearProbeHooksForTest();
    defer qd.clearProbeHooksForTest();
    try qd.registerProbeHook(&PluginHook.run, null);
    var plugin_prof = try qd.probeHost(a, .{
        .query_metal = false,
        .query_cuda = false,
        .load_overlays = false,
        .run_probe_hooks = true,
    });
    defer plugin_prof.deinit(a);
    const json_plugin = try qd.toJson(a, &plugin_prof);
    defer a.free(json_plugin);

    // Every Origin variant name is emitted verbatim in the JSON provenance maps.
    try testing.expectEqual(@as(usize, 13), std.enums.values(qd.profile.Origin).len);
    const all_tags = [_][]const u8{
        @tagName(qd.profile.Origin.missing),
        @tagName(qd.profile.Origin.host),
        @tagName(qd.profile.Origin.metal),
        @tagName(qd.profile.Origin.cuda),
        @tagName(qd.profile.Origin.kfd),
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
        for ([_][]const u8{ json, json_catalog, json_user, json_proj, json_env, json_exp, json_declared, json_host, json_cuda, json_kfd, json_plugin }) |doc| {
            if (std.mem.indexOf(u8, doc, tag) != null) found = true;
        }
        try testing.expect(found);
    }
}

test "VL-E1 R21: project overlay cannot add unprobed hardware features" {
    const a = testing.allocator;
    // Non-NAX profile (Apple M3-class hardware).
    var probed = try qd.parseProfileYaml(a,
        \\schema_version: 1
        \\device_id: apple-m3-pro
        \\vendor: apple
        \\arch: arm64
        \\os: macos
        \\gpu_family: apple9
        \\endpoints: [metal, cpu]
        \\features: [bf16, fp16, simdgroup_matrix]
        \\
    );
    defer probed.deinit(a);
    try testing.expect(!probed.hasFeature("nax"));

    // A checked-out project shipping quickdevice.yaml with add_features: [nax] must be rejected.
    var elevate = try qd.parseOverlayYaml(a, "add_features: [nax]\n");
    defer elevate.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &elevate, .project));

    // Replacing the feature list with an unprobed capability is also rejected.
    var replace = try qd.parseOverlayYaml(a, "features: [bf16, nax]\n");
    defer replace.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &replace, .project));

    // Appending an unprobed endpoint is rejected.
    var ep = try qd.parseOverlayYaml(a, "add_endpoints: [cuda]\n");
    defer ep.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &ep, .project));

    // Forging identity / capacity fields in a project overlay is rejected.
    var forge = try qd.parseOverlayYaml(a, "chip: Apple M5 Max\ngpu_family: apple10\nvram_gb: 128\n");
    defer forge.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &probed, &forge, .project));

    // Narrowing a probed profile is allowed.
    var narrow = try qd.parseOverlayYaml(a, "remove_features: [simdgroup_matrix]\n");
    defer narrow.deinit(a);
    var narrowed = try qd.yaml.mergeFrom(a, &probed, &narrow, .project);
    defer narrowed.deinit(a);
    try testing.expect(narrowed.hasFeature("bf16"));
    try testing.expect(!narrowed.hasFeature("simdgroup_matrix"));

    // Operator-controlled origins keep their full overlay authority for ordinary capabilities,
    // while hardware-gated NAX remains refused across all overlay origins (#296 D09).
    try testing.expectError(error.InvalidValue, qd.yaml.mergeFrom(a, &probed, &elevate, .user));
    try testing.expectError(error.InvalidValue, qd.yaml.mergeFrom(a, &probed, &elevate, .explicit));
    try testing.expectError(error.InvalidValue, qd.yaml.mergeFrom(a, &probed, &elevate, .environment));

    var op_ov = try qd.parseOverlayYaml(a, "add_features: [fp8]\n");
    defer op_ov.deinit(a);
    var user = try qd.yaml.mergeFrom(a, &probed, &op_ov, .user);
    defer user.deinit(a);
    try testing.expect(user.hasFeature("fp8"));
    var explicit = try qd.yaml.mergeFrom(a, &probed, &op_ov, .explicit);
    defer explicit.deinit(a);
    try testing.expect(explicit.hasFeature("fp8"));
    var env = try qd.yaml.mergeFrom(a, &probed, &op_ov, .environment);
    defer env.deinit(a);
    try testing.expect(env.hasFeature("fp8"));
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

// ── devmatch Exact-Match & Fallback-Chain Tests (#275 rev 3 / #276) ─────────

test "devmatch rev 3 parse refuses wildcards, ranges, disjunctions, empty values, and bad counts" {
    const a = testing.allocator;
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
        try testing.expectError(error.WildcardNotAllowed, dm.parseTargetYaml(a, doc));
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
        try testing.expectError(error.RangeNotAllowed, dm.parseTargetYaml(a, doc));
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
        try testing.expectError(error.UnsupportedPredicate, dm.parseTargetYaml(a, doc));
    }

    // Empty values, unknown values, surrounding whitespace, empty lists, empty targets, and zero counts are refused.
    const empty_cases = [_][]const u8{
        "target:\n  chip: \"\"\n",
        "target:\n  chip: unknown\n",
        "target:\n  chip: \" Apple M5 Ultra\"\n",
        "target:\n  chip: \"Apple M5 Ultra \"\n",
        "target:\n  endpoint: unknown\n",
        "target:\n  fallback: \"\"\n  vendor: apple\n",
        "target:\n  fallback:\n  vendor: apple\n",
        "fallback:\ntarget:\n  vendor: apple\n",
        "recipe:\n  name: demo\n  fallback:\ntarget:\n  vendor: apple\n",
        "recipe:\n  name:\ntarget:\n  vendor: apple\n",
        "recipe:\n  name: \" demo\"\ntarget:\n  vendor: apple\n",
        "target:\n  required_features: []\n",
        "target:\n  required_tags:\n  vendor: apple\n",
    };
    for (empty_cases) |doc| {
        try testing.expectError(error.EmptyValue, dm.parseTargetYaml(a, doc));
    }
    try testing.expectError(error.EmptyTarget, dm.parseTargetYaml(a, "target: {}\n"));
    try testing.expectError(error.EmptyTarget, dm.parseTargetYaml(a, "target:\n  fallback: apple-metal\n"));

    for ([_][]const u8{
        "target:\n  memory_gb: 0\n",
        "target:\n  gpu_cores: 0\n",
        "target:\n  cpu_cores: 0\n",
        "target:\n  shared_mem_kb: 0\n",
    }) |doc| {
        try testing.expectError(error.InvalidCount, dm.parseTargetYaml(a, doc));
    }

    // Duplicate keys, unknown/unprobed keys (`backend`, `wave_size`), and unknown enums are refused.
    try testing.expectError(error.DuplicateConstraint, dm.parseTargetYaml(a, "target:\n  memory_gb: 512\n  vram_gb: 512\n"));
    try testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  runtime_abii: qs-1\n"));
    try testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  backend: metal\n"));
    try testing.expectError(error.UnknownPredicateKey, dm.parseTargetYaml(a, "target:\n  wave_size: 32\n"));
    try testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  vendor: unknown\n"));
    try testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  os: unknown\n"));
    try testing.expectError(error.InvalidEnumValue, dm.parseTargetYaml(a, "target:\n  arch: unknown\n"));

    // Single-source memory_gb rounding rule (half-up to nearest GiB).
    try testing.expectEqual(@as(u32, 0), dm.bytesToMemoryGb(0));
    try testing.expectEqual(@as(u32, 16), dm.bytesToMemoryGb(16 * 1024 * 1024 * 1024));
    try testing.expectEqual(@as(u32, 512), dm.bytesToMemoryGb(512 * 1024 * 1024 * 1024));
    try testing.expectEqual(@as(u32, 1), dm.bytesToMemoryGb(512 * 1024 * 1024));
    try testing.expectEqual(@as(u32, 0), dm.bytesToMemoryGb(512 * 1024 * 1024 - 1));
}

test "devmatch rev 3 seal enforces rules 1, 2, 3 and names both entries on failure" {
    const dm = qd.devmatch;
    var conflict: dm.SealConflict = undefined;

    // Duplicate entry name refused.
    try testing.expectError(error.DuplicateEntry, dm.seal(&.{
        .{ .name = "dup", .target = .{ .vendor = .apple } },
        .{ .name = "dup", .target = .{ .vendor = .amd } },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.duplicate_entry, conflict.kind);
    try testing.expectEqual(@as(usize, 0), conflict.first_index);
    try testing.expectEqual(@as(?usize, 1), conflict.second_index);

    // Rule 1: missing fallback refused, naming both child and missing parent.
    try testing.expectError(error.MissingFallback, dm.seal(&.{
        .{ .name = "apple-nax", .fallback = "apple-metal", .target = .{ .vendor = .apple } },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.missing_fallback, conflict.kind);
    try testing.expectEqualStrings("apple-nax", conflict.first_name);
    try testing.expectEqualStrings("apple-metal", conflict.second_name);

    // Rule 1: self-cycle and 3-node cycle refused.
    try testing.expectError(error.FallbackCycle, dm.seal(&.{
        .{ .name = "self", .fallback = "self", .target = .{ .vendor = .apple } },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.fallback_cycle, conflict.kind);

    try testing.expectError(error.FallbackCycle, dm.seal(&.{
        .{ .name = "a", .fallback = "b", .target = .{ .vendor = .apple } },
        .{ .name = "b", .fallback = "c", .target = .{ .vendor = .apple } },
        .{ .name = "c", .fallback = "a", .target = .{ .vendor = .apple } },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.fallback_cycle, conflict.kind);

    // Rule 2: child missing parent's feature or scalar field refused, naming offending field.
    try testing.expectError(error.ChildViolatesParent, dm.seal(&.{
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
    try testing.expectEqual(dm.ConflictKind.child_violates_parent, conflict.kind);
    try testing.expectEqualStrings("apple-nax", conflict.first_name);
    try testing.expectEqualStrings("apple-metal", conflict.second_name);
    try testing.expectEqualStrings("features", conflict.field.?);

    try testing.expectError(error.ChildViolatesParent, dm.seal(&.{
        .{ .name = "parent", .target = .{ .vendor = .apple, .gpu_family = "apple10" } },
        .{ .name = "child", .fallback = "parent", .target = .{ .vendor = .apple, .gpu_family = "apple9" } },
    }, &conflict));
    try testing.expectEqualStrings("gpu_family", conflict.field.?);

    // Rule 3: two off-chain entries that can match the same device are refused, naming both.
    try testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{
            .name = "apple-nax",
            .target = .{ .vendor = .apple, .gpu_family = "apple10", .features = &.{ "metal4", "nax_int8", "nax_bf16" } },
        },
        .{
            .name = "m5-ultra-512",
            .target = .{ .vendor = .apple, .gpu_family = "apple10", .memory_gb = 512, .gpu_cores = 80 },
        },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.ambiguous_off_chain, conflict.kind);
    try testing.expectEqualStrings("apple-nax", conflict.first_name);
    try testing.expectEqualStrings("m5-ultra-512", conflict.second_name);

    // Off-chain `os: linux` vs `arch: x86_64` agree (no shared pinned field differs) -> refused.
    try testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
        .{ .name = "linux-only", .target = .{ .os = .linux } },
        .{ .name = "x64-only", .target = .{ .arch = .x86_64 } },
    }, &conflict));
    try testing.expectEqual(dm.ConflictKind.ambiguous_off_chain, conflict.kind);

    // Siblings differing on a pinned scalar field (`gfx1201` vs `gfx1200`) seal cleanly.
    const rdna_sealed = try dm.seal(&.{
        .{ .name = "rdna4-gfx1201", .target = .{ .vendor = .amd, .gpu_family = "gfx1201", .memory_gb = 16 } },
        .{ .name = "rdna4-gfx1200", .target = .{ .vendor = .amd, .gpu_family = "gfx1200", .memory_gb = 16 } },
    }, null);
    try testing.expectEqual(@as(usize, 2), rdna_sealed.entries.len);
}

test "devmatch rev 3 recipe chain, four device results, M16 endpoint rule, M08 ati alias, and selectFiltered" {
    const a = testing.allocator;
    const dm = qd.devmatch;

    // Parse full YAML recipes matching #275 rev 3 section 3.
    var p_metal = try dm.parseTargetYaml(a,
        \\recipe:
        \\  name: apple-metal
        \\  version: 1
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
        \\recipe:
        \\  name: apple-nax
        \\  version: 1
        \\target:
        \\  fallback: apple-metal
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
        \\recipe:
        \\  name: m5-ultra-512
        \\  version: 1
        \\target:
        \\  fallback: apple-nax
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
        \\recipe:
        \\  name: rdna4-gfx1201
        \\  version: 1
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
        \\recipe:
        \\  name: rdna4-gfx1200
        \\  version: 1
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
        .{ .name = p_m5.name.?, .fallback = p_m5.fallback, .target = p_m5.target },
        .{ .name = p_gfx1201.name.?, .fallback = p_gfx1201.fallback, .target = p_gfx1201.target },
        .{ .name = p_metal.name.?, .fallback = p_metal.fallback, .target = p_metal.target },
        .{ .name = p_gfx1200.name.?, .fallback = p_gfx1200.fallback, .target = p_gfx1200.target },
        .{ .name = p_nax.name.?, .fallback = p_nax.fallback, .target = p_nax.target },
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
    };
    try testing.expectEqual(@as(?usize, 0), dm.select(sealed, &m5_ultra));
    const m5_chain = try dm.chain(a, sealed, &m5_ultra);
    defer a.free(m5_chain);
    try testing.expectEqualSlices(usize, &.{ 2, 4, 0 }, m5_chain);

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
    };
    try testing.expectEqual(@as(?usize, 4), dm.select(sealed, &m5_max));
    const max_chain = try dm.chain(a, sealed, &m5_max);
    defer a.free(max_chain);
    try testing.expectEqualSlices(usize, &.{ 2, 4 }, max_chain);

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
    try testing.expectEqual(@as(?usize, 2), dm.select(sealed, &m4));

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
    try testing.expectEqual(qd.Vendor.amd, gfx1201.vendor);
    try testing.expectEqual(@as(?usize, 1), dm.select(sealed, &gfx1201));

    // 5. unknown hardware -> null, and formatSummary names detected profile.
    var unk_prof = try qd.parseProfileYaml(a, @embedFile("fixtures/unknown.yaml"));
    defer unk_prof.deinit(a);
    const unk = dm.MatchProfile.fromDeviceProfile(&unk_prof);
    try testing.expectEqual(@as(?usize, null), dm.select(sealed, &unk));
    const summary = try unk.formatSummary(a);
    defer a.free(summary);
    try testing.expect(std.mem.indexOf(u8, summary, "vendor=unknown") != null);

    // M16: endpoint `cpu` misses apple10 (`endpoints: [metal, metal4, cpu]`), matches with `--endpoint cpu`.
    const cpu_target: dm.Target = .{ .endpoint = "cpu" };
    try testing.expectEqualStrings("metal", dm.resolveDeviceEndpoint(null, &m5_max));
    try testing.expect(!dm.accepts(&m5_max, &cpu_target).matched);
    try testing.expect(dm.acceptsWithEndpoint(&m5_max, "cpu", &cpu_target).matched);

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
    try testing.expectEqual(
        @as(?usize, 4),
        dm.selectFiltered(sealed, &m5_ultra, null, FilterCtx{ .veto_m5 = true, .veto_nax = false }, FilterCtx.allow),
    );
    try testing.expectEqual(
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
    try testing.expect(dm.accepts(&full_dev, &full_target).matched);

    const Case = struct { field: []const u8, dev: dm.MatchProfile, target: dm.Target };
    const cases = [_]Case{
        .{ .field = "vendor", .dev = blk: { var d = full_dev; d.vendor = .unknown; break :blk d; }, .target = .{ .vendor = .apple } },
        .{ .field = "device_id", .dev = blk: { var d = full_dev; d.device_id = ""; break :blk d; }, .target = .{ .device_id = "apple-m5-ultra" } },
        .{ .field = "chip", .dev = blk: { var d = full_dev; d.chip = ""; break :blk d; }, .target = .{ .chip = "Apple M5 Ultra" } },
        .{ .field = "gpu_family", .dev = blk: { var d = full_dev; d.gpu_family = ""; break :blk d; }, .target = .{ .gpu_family = "apple10" } },
        .{ .field = "memory_gb", .dev = blk: { var d = full_dev; d.memory_gb = null; break :blk d; }, .target = .{ .memory_gb = 512 } },
        .{ .field = "gpu_cores", .dev = blk: { var d = full_dev; d.gpu_cores = null; break :blk d; }, .target = .{ .gpu_cores = 80 } },
        .{ .field = "cpu_cores", .dev = blk: { var d = full_dev; d.cpu_cores = null; break :blk d; }, .target = .{ .cpu_cores = 32 } },
        .{ .field = "shared_mem_kb", .dev = blk: { var d = full_dev; d.shared_mem_kb = null; break :blk d; }, .target = .{ .shared_mem_kb = 32 } },
        .{ .field = "os", .dev = blk: { var d = full_dev; d.os = .unknown; break :blk d; }, .target = .{ .os = .macos } },
        .{ .field = "arch", .dev = blk: { var d = full_dev; d.arch = .unknown; break :blk d; }, .target = .{ .arch = .arm64 } },
        .{ .field = "endpoint", .dev = blk: { var d = full_dev; d.endpoint = ""; d.endpoints = &.{}; break :blk d; }, .target = .{ .endpoint = "metal" } },
        .{ .field = "runtime_abi", .dev = blk: { var d = full_dev; d.runtime_abi = ""; break :blk d; }, .target = .{ .runtime_abi = "qs-1" } },
        .{ .field = "driver_version", .dev = blk: { var d = full_dev; d.driver_version = ""; break :blk d; }, .target = .{ .driver_version = "Metal 4.1" } },
        .{ .field = "unified_memory", .dev = blk: { var d = full_dev; d.unified_memory = null; break :blk d; }, .target = .{ .unified_memory = true } },
        .{ .field = "features", .dev = blk: { var d = full_dev; d.features = &.{}; break :blk d; }, .target = .{ .features = &.{"nax_int8"} } },
        .{ .field = "tags", .dev = blk: { var d = full_dev; d.tags = &.{}; break :blk d; }, .target = .{ .tags = &.{"workstation"} } },
    };
    for (cases) |c| {
        const res = dm.accepts(&c.dev, &c.target);
        try testing.expect(!res.matched);
        try testing.expectEqualStrings(c.field, res.mismatch_predicate.?);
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
        try testing.expectError(error.ChildViolatesParent, dm.seal(&.{
            .{ .name = "p", .target = parent },
            .{ .name = "c", .fallback = "p", .target = dropped },
        }, &conflict));
        try testing.expectEqualStrings(@tagName(tag), conflict.field.?);

        try testing.expectError(error.ChildViolatesParent, dm.seal(&.{
            .{ .name = "p", .target = parent },
            .{ .name = "c", .fallback = "p", .target = altered },
        }, &conflict));
        try testing.expectEqualStrings(@tagName(tag), conflict.field.?);

        if (is_scalar) {
            _ = try dm.seal(&.{
                .{ .name = "a", .target = only_a },
                .{ .name = "b", .target = only_b },
            }, null);
            try testing.expectError(error.AmbiguousOffChain, dm.seal(&.{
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
        .vendor => d.vendor = switch (val) { 0 => .apple, 1 => .amd, else => .unknown },
        .device_id => d.device_id = switch (val) { 0 => "dev-0", 1 => "dev-1", else => "" },
        .chip => d.chip = switch (val) { 0 => "Apple M5 Ultra", 1 => "Radeon RX 9070", else => "" },
        .gpu_family => d.gpu_family = switch (val) { 0 => "apple10", 1 => "gfx1201", else => "" },
        .memory_gb => d.memory_gb = switch (val) { 0 => 16, 1 => 512, else => null },
        .gpu_cores => d.gpu_cores = switch (val) { 0 => 64, 1 => 80, else => null },
        .cpu_cores => d.cpu_cores = switch (val) { 0 => 16, 1 => 32, else => null },
        .shared_mem_kb => d.shared_mem_kb = switch (val) { 0 => 32, 1 => 64, else => null },
        .os => d.os = switch (val) { 0 => .macos, 1 => .linux, else => .unknown },
        .arch => d.arch = switch (val) { 0 => .arm64, 1 => .x86_64, else => .unknown },
        .endpoint => d.endpoint = switch (val) { 0 => "metal", 1 => "rdna4", else => "" },
        .runtime_abi => d.runtime_abi = switch (val) { 0 => "qs-1", 1 => "qs-2", else => "" },
        .driver_version => d.driver_version = switch (val) { 0 => "Metal 4.1", 1 => "ROCm 6.10", else => "" },
        .unified_memory => d.unified_memory = switch (val) { 0 => false, 1 => true, else => null },
    }
}

fn pickDistinctFields(rng: std.Random, comptime k: usize) [k]EnumField {
    var all = [_]EnumField{
        .vendor, .device_id, .chip, .gpu_family, .memory_gb, .gpu_cores, .cpu_cores,
        .shared_mem_kb, .os, .arch, .endpoint, .runtime_abi, .driver_version, .unified_memory,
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
            try testing.expect(!counterexample_exists);
        } else |err| {
            try testing.expectEqual(error.ChildViolatesParent, err);
            try testing.expect(counterexample_exists);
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
            try testing.expect(!witness_exists);
        } else |err| {
            try testing.expectEqual(error.AmbiguousOffChain, err);
            try testing.expect(witness_exists);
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
                try testing.expectEqual(error.AmbiguousOffChain, err);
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
            try testing.expectEqual(ch1.len, ch2.len);
            for (ch1, 0..) |idx, pos| {
                try testing.expectEqual(idx, perm[ch2[pos]]);
            }

            const w1 = dm.select(sealed, &dev);
            const w2 = dm.select(perm_sealed, &dev);
            if (ch1.len == 0) {
                try testing.expectEqual(@as(?usize, null), w1);
                try testing.expectEqual(@as(?usize, null), w2);
                for (active) |*e| try testing.expect(!dm.accepts(&dev, &e.target).matched);
            } else {
                try testing.expectEqual(ch1[ch1.len - 1], w1.?);
                try testing.expectEqual(w1.?, perm[w2.?]);

                // Every matching entry in the entire set MUST lie on `ch1`, and every entry on `ch1` MUST match.
                var match_count: usize = 0;
                for (active, 0..) |*e, idx| {
                    const ok = dm.accepts(&dev, &e.target).matched;
                    var in_chain = false;
                    for (ch1) |cidx| {
                        if (cidx == idx) in_chain = true;
                    }
                    try testing.expectEqual(in_chain, ok);
                    if (ok) match_count += 1;
                }
                try testing.expectEqual(ch1.len, match_count);

                // Root-to-winner parent links are contiguous.
                try testing.expectEqual(@as(?usize, null), sealed.parentOf(ch1[0]));
                for (1..ch1.len) |pos| {
                    try testing.expectEqual(@as(?usize, ch1[pos - 1]), sealed.parentOf(ch1[pos]));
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
            try testing.expectEqual(expected_f, f1);
            if (expected_f) |ef| {
                try testing.expectEqual(ef, perm[f2.?]);
            } else {
                try testing.expectEqual(@as(?usize, null), f2);
            }
            allow_mask ^= 0x55;
        }
    }
}

// ── Shared C-ABI Last-Error Contract (Audit + Per-Export Tests) ─────────────

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

fn lastErrSlice() []const u8 {
    return std.mem.span(qd.c_abi.qs_device_last_error());
}

fn seedStaleError() void {
    qd.c_abi.Err.set("pre-seeded stale error");
}

test "c_abi: auditExports enforces cabi_error wrapper and infallible allowlist on every quickdevice export" {
    const report = try cabi_error.auditExports(testing.allocator, @embedFile("c_abi.zig"), .{
        .slot_ident = "Err",
        .getter_name = "qs_device_last_error",
        .expected_exports = &qd.c_abi.exported_symbols,
        .infallible_exports = &qd.c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    try testing.expectEqual(qd.c_abi.exported_symbols.len, report.export_count);
    try testing.expect(report.getter_found);
}

test "c_abi last_error: qs_device_last_error reads without clearing and isolates threads" {
    qd.c_abi.Err.clear();
    try testing.expectEqualStrings("", lastErrSlice());

    try testing.expect(qd.c_abi.qs_device_load_yaml(null, 0) == null);
    const first = lastErrSlice();
    try testing.expect(first.len > 0);
    // Repeated reads must never clear the error.
    try testing.expectEqualStrings(first, lastErrSlice());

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
    try testing.expectEqualStrings(first, lastErrSlice());
    qd.c_abi.Err.clear();
}

test "c_abi last_error: qs_device_abi_version clears stale error on entry" {
    seedStaleError();
    try testing.expectEqual(qd.c_abi.ABI_VERSION, qd.c_abi.qs_device_abi_version());
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_probe clears on success and sets error on failure" {
    seedStaleError();
    const h = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_OVERLAY) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    try testing.expectEqualStrings("", lastErrSlice());

    // Trigger a deterministic overlay failure without calling Metal.
    const prev_env = std.c.getenv("QUICKDEVICE_FILE");
    var prev_copy: ?[:0]u8 = null;
    if (prev_env) |p| prev_copy = try testing.allocator.dupeSentinel(u8, std.mem.span(p), 0);
    defer {
        if (prev_copy) |pc| {
            _ = c_env.setenv("QUICKDEVICE_FILE", pc.ptr, 1);
            testing.allocator.free(pc);
        } else {
            _ = c_env.unsetenv("QUICKDEVICE_FILE");
        }
    }
    try testing.expectEqual(@as(c_int, 0), c_env.setenv("QUICKDEVICE_FILE", ".zig-cache/nonexistent-qd-probe-overlay.yaml", 1));
    seedStaleError();
    try testing.expect(qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_probe") != null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "FileNotFound") != null);
}

test "c_abi last_error: qs_device_load_yaml clears on success and sets error on every failure" {
    seedStaleError();
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expect(qd.c_abi.qs_device_load_yaml(null, 10) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_load_yaml") != null);

    try testing.expect(qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, 0) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty") != null);

    const bad = "schema_version: 999\n";
    try testing.expect(qd.c_abi.qs_device_load_yaml(bad.ptr, bad.len) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_load_yaml") != null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty") == null);
}

test "c_abi last_error: qs_device_load_file clears on success and sets error on every failure" {
    const a = testing.allocator;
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
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expect(qd.c_abi.qs_device_load_file(null) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null path") != null);

    try testing.expect(qd.c_abi.qs_device_load_file("") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty path") != null);

    try testing.expect(qd.c_abi.qs_device_load_file(missing_path.ptr) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "read failed") != null);

    try testing.expect(qd.c_abi.qs_device_load_file(bad_path.ptr) == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "parse failed") != null);
}

test "c_abi last_error: qs_device_free clears stale error on null and valid handles" {
    seedStaleError();
    qd.c_abi.qs_device_free(null);
    try testing.expectEqualStrings("", lastErrSlice());

    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    seedStaleError();
    qd.c_abi.qs_device_free(h);
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_to_yaml clears on success and sets error on null handle" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var out_len: usize = 123;
    seedStaleError();
    try testing.expect(qd.c_abi.qs_device_to_yaml(null, &out_len) == null);
    try testing.expectEqual(@as(usize, 0), out_len);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_to_yaml") != null);

    seedStaleError();
    const s = qd.c_abi.qs_device_to_yaml(h, &out_len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(s);
    try testing.expect(out_len > 0);
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_to_json clears on success and sets error on null handle" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var out_len: usize = 123;
    seedStaleError();
    try testing.expect(qd.c_abi.qs_device_to_json(null, &out_len) == null);
    try testing.expectEqual(@as(usize, 0), out_len);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_to_json") != null);

    seedStaleError();
    const s = qd.c_abi.qs_device_to_json(h, &out_len) orelse return error.TestUnexpectedResult;
    defer qd.c_abi.qs_device_free_string(s);
    try testing.expect(out_len > 0);
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_free_string clears stale error on null and valid strings" {
    seedStaleError();
    qd.c_abi.qs_device_free_string(null);
    try testing.expectEqualStrings("", lastErrSlice());

    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);
    const s = qd.c_abi.qs_device_to_json(h, null) orelse return error.TestUnexpectedResult;
    seedStaleError();
    qd.c_abi.qs_device_free_string(s);
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_feature clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(null, "bf16", 4));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_feature") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(h, null, 4));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null feature") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_feature(h, "bf16", 0));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty feature") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(h, "bf16", 4));
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_feature(h, "nope", 4));
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_endpoint clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(null, "metal", 5));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_endpoint") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(h, null, 5));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null endpoint") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_endpoint(h, "metal", 0));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty endpoint") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(h, "metal", 5));
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h, "cuda", 4));
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_tag clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(null, "prod", 4));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_tag") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(h, null, 4));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null tag") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_tag(h, "prod", 0));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty tag") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_tag(h, "studio", 6));
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_tag(h, "missing-tag", 11));
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_get_summary clears on success and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var sum: qd.c_abi.QsDeviceSummary = .{};
    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_summary(null, &sum));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null handle") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_summary(h, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null output") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_summary(h, &sum));
    try testing.expectEqualStrings("", lastErrSlice());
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
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(null, match_yaml.ptr, match_yaml.len, &res));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null handle") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, null, 1, &res));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null recipe") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, match_yaml.len, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null output") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, 0, &res));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty recipe") != null);

    const bad_recipe = "min_vram_gb: not-a-number\n";
    try testing.expectEqual(@as(c_int, -2), qd.c_abi.qs_device_match_yaml(h, bad_recipe.ptr, bad_recipe.len, &res));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_match_yaml") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, match_yaml.ptr, match_yaml.len, &res));
    try testing.expectEqual(@as(u8, 1), res.matched);
    try testing.expectEqualStrings("", lastErrSlice());

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_match_yaml(h, mismatch_yaml.ptr, mismatch_yaml.len, &res));
    try testing.expectEqual(@as(u8, 0), res.matched);
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_has_observed_feature clears on 0/1 and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_observed_feature(null, "nax_bf16", 8));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_has_observed_feature") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_observed_feature(h, null, 8));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null feature") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_has_observed_feature(h, "nax_bf16", 0));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "empty feature") != null);

    // Declared YAML has nax_bf16 with Origin.declared, not hardware-observed (returns 0 and clears error).
    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_observed_feature(h, "nax_bf16", 8));
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_get_capabilities clears on success and sets error on invalid args" {
    const h = qd.c_abi.qs_device_load_yaml(M5_ULTRA_YAML.ptr, M5_ULTRA_YAML.len) orelse {
        return error.TestUnexpectedResult;
    };
    defer qd.c_abi.qs_device_free(h);

    var caps: qd.c_abi.QsDeviceCapabilities = .{};
    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_capabilities(null, &caps));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null handle") != null);

    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_get_capabilities(h, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "null output") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_capabilities(h, &caps));
    try testing.expectEqualStrings("", lastErrSlice());
}

test "c_abi last_error: qs_device_register_probe_hook and qs_device_unregister_probe_hook clear on ok and set on error" {
    qd.c_abi.clearCHooksForTest();
    defer qd.c_abi.clearCHooksForTest();

    const Dummy = struct {
        fn hook(_: *qd.c_abi.QsDeviceProbeReport, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    // register: null hook fails with error message.
    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_register_probe_hook(null, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_register_probe_hook") != null);

    // unregister: null hook fails with invalid_arg and sets error; missing hook fails with not_found and sets error.
    seedStaleError();
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_unregister_probe_hook(null, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "qs_device_unregister_probe_hook") != null);

    seedStaleError();
    try testing.expectEqual(@as(c_int, -6), qd.c_abi.qs_device_unregister_probe_hook(&Dummy.hook, null));
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "pre-seeded") == null);
    try testing.expect(std.mem.indexOf(u8, lastErrSlice(), "not registered") != null);

    // register succeeds and clears stale error.
    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_register_probe_hook(&Dummy.hook, null));
    try testing.expectEqualStrings("", lastErrSlice());

    // unregister succeeds and clears stale error.
    seedStaleError();
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_unregister_probe_hook(&Dummy.hook, null));
    try testing.expectEqualStrings("", lastErrSlice());

    // Direct Zig probeHost clears stale errors on entry/success too.
    seedStaleError();
    var p = try qd.probeHost(testing.allocator, .{
        .query_metal = false,
        .query_cuda = false,
        .run_probe_hooks = false,
        .load_overlays = false,
    });
    defer p.deinit(testing.allocator);
    try testing.expectEqualStrings("", qd.profile.getLastError());
}

test "Q1 (#296 D09 / REPEAT): single-owner NAX gating across Metal, hooks, overlays, and declared YAML" {
    const a = testing.allocator;

    // 1. Apple9 (M4) on macOS 26 with Metal 4 must NOT gain NAX even if supports_nax bit is set.
    var m4: qd.DeviceProfile = .{};
    defer m4.deinit(a);
    var m4_info: qd.probe.QdMetalInfo = std.mem.zeroes(qd.probe.QdMetalInfo);
    const m4_name = "Apple M4 Max";
    @memcpy(m4_info.name[0..m4_name.len], m4_name);
    const m4_arch = "applegpu_g16c";
    @memcpy(m4_info.architecture[0..m4_arch.len], m4_arch);
    m4_info.registry_id = 0x10000042a;
    m4_info.max_buffer_length = 96 * 1024 * 1024 * 1024;
    m4_info.recommended_working_set_size = 96 * 1024 * 1024 * 1024;
    m4_info.max_threadgroup_memory_length = 32 * 1024;
    m4_info.max_threads_per_threadgroup = 1024;
    m4_info.wave_size = 32;
    m4_info.language_version = (4 << 16) | 0;
    m4_info.apple_family = 9;
    m4_info.has_unified_memory = 1;
    m4_info.supports_metal4 = 1;
    m4_info.supports_nax = 1;
    m4_info.supports_bfloat = 1;
    try qd.probe.applyMetalProbe(a, &m4, m4_info);

    try testing.expect(m4.hasFeature("metal4"));
    try testing.expect(m4.hasObservedFeature("metal4"));
    try testing.expect(m4.hasFeature("bf16"));
    try testing.expect(!m4.hasFeature("nax_int8"));
    try testing.expect(!m4.hasFeature("nax_bf16"));
    try testing.expect(!m4.supportsNaxObserved());
    try testing.expectEqualStrings("apple9", m4.gpu_family);
    try testing.expectEqualStrings("applegpu_g16c", m4.gpu_arch);
    try testing.expect(m4.provenance.gpu_arch == .metal);
    try testing.expect(m4.provenance.wave_size == .derived);
    try testing.expect(m4.provenance.is_virtual == .derived);
    try testing.expectEqual(qd.SkuTier.max, m4.sku_tier);
    try testing.expectEqualStrings("msl4.0", m4.compile_target);
    try testing.expectEqualStrings("metal:0x10000042a", m4.device_join_key);
    try testing.expectEqual(@as(u32, 32), m4.wave_size);
    try testing.expectEqual(@as(u32, 32 * 1024), m4.shared_mem_per_block_bytes);
    try testing.expectEqual(@as(u64, 96 * 1024 * 1024 * 1024), m4.max_buffer_bytes);
    try testing.expectEqual(@as(u32, (4 << 16) | 0), m4.api_version);
    try testing.expectEqual(@as(u16, 4), m4.apiMajor());
    try testing.expectEqual(@as(u16, 0), m4.apiMinor());

    // 2. Apple10 (M5) with API 4.0 but supports_metal4 == 0 must NOT gain NAX (kills supports_metal4 mutation).
    var m5_no_m4: qd.DeviceProfile = .{};
    defer m5_no_m4.deinit(a);
    var m5_no_m4_info = m4_info;
    @memset(&m5_no_m4_info.name, 0);
    @memset(&m5_no_m4_info.architecture, 0);
    const m5_name = "Apple M5 Ultra";
    @memcpy(m5_no_m4_info.name[0..m5_name.len], m5_name);
    m5_no_m4_info.apple_family = 10;
    m5_no_m4_info.supports_metal4 = 0;
    m5_no_m4_info.supports_nax = 1;
    m5_no_m4_info.language_version = (4 << 16) | 0;
    try qd.probe.applyMetalProbe(a, &m5_no_m4, m5_no_m4_info);
    try testing.expect(!m5_no_m4.hasFeature("metal4"));
    try testing.expect(!m5_no_m4.hasFeature("nax_int8"));
    try testing.expect(!m5_no_m4.hasFeature("nax_bf16"));
    try testing.expect(!m5_no_m4.supportsNaxObserved());
    // When MTLDevice.architecture.name is absent, derived arch is labelled `.derived` (Finding 6).
    try testing.expectEqualStrings("applegpu_g17d", m5_no_m4.gpu_arch);
    try testing.expect(m5_no_m4.provenance.gpu_arch == .derived);

    // 3. Apple10 (M5 Ultra) WITH Metal 4 enables hardware-observed NAX.
    var m5: qd.DeviceProfile = .{};
    defer m5.deinit(a);
    var m5_info = m5_no_m4_info;
    m5_info.supports_metal4 = 1;
    m5_info.language_version = (4 << 16) | 0;
    try qd.probe.applyMetalProbe(a, &m5, m5_info);
    try testing.expect(m5.hasFeature("nax_int8"));
    try testing.expect(m5.hasFeature("nax_bf16"));
    try testing.expect(m5.hasObservedFeature("nax_bf16"));
    try testing.expect(m5.supportsNaxObserved());
    try testing.expectEqual(qd.SkuTier.ultra, m5.sku_tier);

    // 3b. Regression test (Round-2 Blocking 1 + #272 VL-E1 R21): Metal-probed M5 and M4 Metal 4
    // profiles serialized by `quickdevice init` and merged back as operator-controlled overlay
    // (`.user`) MUST succeed and preserve `.metal` observed origins on metal4 / nax_*. Under
    // `.project`, full identity/capacity dumps are refused (`UntrustedOverlayElevation`), while a
    // narrowing `.project` overlay keeping observed metal4/nax_bf16 succeeds and preserves `.metal`.
    const m5_yaml = try qd.serializeYaml(a, &m5);
    defer a.free(m5_yaml);
    var m5_ov = try qd.parseOverlayYaml(a, m5_yaml);
    defer m5_ov.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &m5, &m5_ov, .project));
    var m5_roundtrip = try qd.yaml.mergeFrom(a, &m5, &m5_ov, .user);
    defer m5_roundtrip.deinit(a);
    try testing.expect(m5_roundtrip.hasObservedFeature("metal4"));
    try testing.expect(m5_roundtrip.hasObservedFeature("nax_bf16"));
    try testing.expect(m5_roundtrip.supportsNaxObserved());

    var m5_proj_narrow = try qd.parseOverlayYaml(a, "features: [metal4, nax_bf16, bf16]\nendpoints: [metal, metal4]\n");
    defer m5_proj_narrow.deinit(a);
    var m5_proj_rt = try qd.yaml.mergeFrom(a, &m5, &m5_proj_narrow, .project);
    defer m5_proj_rt.deinit(a);
    try testing.expect(m5_proj_rt.hasObservedFeature("metal4"));
    try testing.expect(m5_proj_rt.hasObservedFeature("nax_bf16"));
    try testing.expect(m5_proj_rt.supportsNaxObserved());

    const m4_yaml = try qd.serializeYaml(a, &m4);
    defer a.free(m4_yaml);
    var m4_ov = try qd.parseOverlayYaml(a, m4_yaml);
    defer m4_ov.deinit(a);
    var m4_roundtrip = try qd.yaml.mergeFrom(a, &m4, &m4_ov, .user);
    defer m4_roundtrip.deinit(a);
    try testing.expect(m4_roundtrip.hasObservedFeature("metal4"));
    try testing.expect(!m4_roundtrip.hasFeature("nax_bf16"));

    // Kills n02: `add_features` restating an already-observed gated feature under `.user`
    // preserves `.metal` origin (while `.project` refuses `add_features`).
    var m5_add_ov = try qd.parseOverlayYaml(a, "add_features: [metal4, nax_bf16]\nadd_endpoints: [metal4]\n");
    defer m5_add_ov.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &m5, &m5_add_ov, .project));
    var m5_add_rt = try qd.yaml.mergeFrom(a, &m5, &m5_add_ov, .user);
    defer m5_add_rt.deinit(a);
    try testing.expect(m5_add_rt.hasObservedFeature("metal4"));
    try testing.expect(m5_add_rt.hasObservedFeature("nax_bf16"));

    // Kills n08: `endpoints: [metal4]` overlay on a non-Metal4 profile is refused by owner
    // even under operator-controlled `.user` origin (and by `.project` as UntrustedOverlayElevation).
    var ep_m4_ov = try qd.parseOverlayYaml(a, "endpoints: [metal, metal4]\n");
    defer ep_m4_ov.deinit(a);
    try testing.expectError(error.UntrustedOverlayElevation, qd.yaml.mergeFrom(a, &m5_no_m4, &ep_m4_ov, .project));
    try testing.expectError(qd.YamlError.InvalidValue, qd.yaml.mergeFrom(a, &m5_no_m4, &ep_m4_ov, .user));

    // Kills n10: findPluginFieldConflict detects removal of observed feature OR observed endpoint.
    var m5_stripped_feat = try m5.clone(a);
    defer m5_stripped_feat.deinit(a);
    try m5_stripped_feat.replaceFeatures(a, &.{"bf16"});
    try testing.expectEqualStrings("features", qd.probe.findPluginFieldConflict(&m5, &m5_stripped_feat).?);

    var m5_stripped_ep = try m5.clone(a);
    defer m5_stripped_ep.deinit(a);
    try m5_stripped_ep.replaceEndpoints(a, &.{"metal"});
    try testing.expectEqualStrings("endpoints", qd.probe.findPluginFieldConflict(&m5, &m5_stripped_ep).?);

    // 3c. Direct owner Rule B test (kills family >= 10 mutation in profile.zig).
    var m4_direct = try m4.clone(a);
    defer m4_direct.deinit(a);
    m4_direct.source = .metal;
    try testing.expectError(error.UnverifiedHardwareFeature, m4_direct.addFeature(a, "nax_bf16"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "nax_bf16") != null);

    // Default DeviceProfile has `.missing` source and refuses gated features/endpoints.
    var fresh: qd.DeviceProfile = .{};
    defer fresh.deinit(a);
    try testing.expectError(error.UnverifiedHardwareFeature, fresh.addFeature(a, "nax_bf16"));
    try testing.expectError(error.UnverifiedHardwareFeature, fresh.addEndpoint(a, "metal4"));

    // 4. Rule A: C hook, Zig hook, and overlays MUST refuse unverified nax_* and metal4.
    var bad_rep: qd.c_abi.QsDeviceProbeReport = .{};
    const bad_csv = "nax_bf16";
    @memcpy(bad_rep.features_csv[0..bad_csv.len], bad_csv);
    try testing.expectError(qd.PluginError.UnverifiedHardwareFeature, qd.c_abi.applyProbeReport(a, &m4, &bad_rep, null));
    try testing.expect(!m4.hasFeature("nax_bf16"));

    var zig_target = try m4.clone(a);
    defer zig_target.deinit(a);
    zig_target.source = .plugin;
    try testing.expectError(error.UnverifiedHardwareFeature, zig_target.addFeature(a, "nax_int8"));

    var zig_no_m4 = try m5_no_m4.clone(a);
    defer zig_no_m4.deinit(a);
    zig_no_m4.source = .plugin;
    try testing.expectError(error.UnverifiedHardwareFeature, zig_no_m4.addEndpoint(a, "metal4"));
    try testing.expectError(error.UnverifiedHardwareFeature, zig_no_m4.addFeature(a, "metal4"));

    // Both `features:` and `add_features:` on existing profile are refused directly by profile.zig owner.
    try testing.expectError(qd.YamlError.InvalidValue, qd.mergeDeclaredYaml(a, &m4, "features: [nax_bf16]\n"));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "nax_bf16") != null);
    try testing.expectError(qd.YamlError.InvalidValue, qd.mergeDeclaredYaml(a, &m4, "add_features: [nax_bf16]\n"));
    var user_ov = try qd.parseOverlayYaml(a, "add_features: [nax_int8]\n");
    defer user_ov.deinit(a);
    try testing.expectError(qd.YamlError.InvalidValue, qd.yaml.mergeFrom(a, &m4, &user_ov, .user));
    var repl_ov = try qd.parseOverlayYaml(a, "features: [nax_bf16]\n");
    defer repl_ov.deinit(a);
    try testing.expectError(qd.YamlError.InvalidValue, qd.yaml.mergeFrom(a, &m4, &repl_ov, .explicit));

    // 5. Rule C (Option 1): standalone declared YAML rejects inconsistent nax_*,
    // and valid apple10+metal4 declared YAML stays `.declared` (supportsNaxObserved() == false).
    const bad_apple9_yaml =
        \\schema_version: 1
        \\vendor: apple
        \\gpu_family: apple9
        \\features: [metal4, nax_bf16]
        \\
    ;
    try testing.expectError(qd.YamlError.InvalidValue, qd.parseProfileYaml(a, bad_apple9_yaml));
    try testing.expect(qd.c_abi.qs_device_load_yaml(bad_apple9_yaml.ptr, bad_apple9_yaml.len) == null);
    try testing.expect(std.mem.span(qd.c_abi.qs_device_last_error()).len > 0);

    const bad_no_m4_yaml =
        \\schema_version: 1
        \\vendor: apple
        \\gpu_family: apple10
        \\features: [nax_bf16]
        \\
    ;
    try testing.expectError(qd.YamlError.InvalidValue, qd.parseProfileYaml(a, bad_no_m4_yaml));

    const apple10_yaml = @embedFile("fixtures/apple10.yaml");
    var declared_m5 = try qd.parseProfileYaml(a, apple10_yaml);
    defer declared_m5.deinit(a);
    try testing.expect(declared_m5.hasFeature("nax_bf16"));
    try testing.expect(!declared_m5.hasObservedFeature("nax_bf16"));
    try testing.expect(!declared_m5.supportsNaxObserved());
    const h_dec = qd.c_abi.qs_device_load_yaml(apple10_yaml.ptr, apple10_yaml.len).?;
    defer qd.c_abi.qs_device_free(h_dec);
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(h_dec, "nax_bf16", "nax_bf16".len));
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_observed_feature(h_dec, "nax_bf16", "nax_bf16".len));
}

test "Q1 (#296 D10): Apple GPU arch distinguishes base/Pro/Max/Ultra suffixes and refuses apple9 guess" {
    try testing.expectEqual(qd.SkuTier.base, qd.SkuTier.inferFromChip("Apple M4"));
    try testing.expectEqual(qd.SkuTier.pro, qd.SkuTier.inferFromChip("Apple M4 Pro"));
    try testing.expectEqual(qd.SkuTier.max, qd.SkuTier.inferFromChip("Apple M4 Max"));
    try testing.expectEqual(qd.SkuTier.ultra, qd.SkuTier.inferFromChip("Apple M5 Ultra"));
    try testing.expectEqual(qd.SkuTier.unknown, qd.SkuTier.inferFromChip("NVIDIA GB10"));

    try testing.expectEqualStrings("applegpu_g17g", qd.probe.deriveAppleGpuArch("Apple M5", 10, .base));
    try testing.expectEqualStrings("applegpu_g17s", qd.probe.deriveAppleGpuArch("Apple M5 Pro", 10, .pro));
    try testing.expectEqualStrings("applegpu_g17c", qd.probe.deriveAppleGpuArch("Apple M5 Max", 10, .max));
    try testing.expectEqualStrings("applegpu_g17d", qd.probe.deriveAppleGpuArch("Apple M5 Ultra", 10, .ultra));
    try testing.expectEqualStrings("applegpu_g16g", qd.probe.deriveAppleGpuArch("Apple M4", 9, .base));
    try testing.expectEqualStrings("applegpu_g16s", qd.probe.deriveAppleGpuArch("Apple M4 Pro", 9, .pro));
    try testing.expectEqualStrings("applegpu_g16c", qd.probe.deriveAppleGpuArch("Apple M4 Max", 9, .max));
    try testing.expectEqualStrings("applegpu_g15g", qd.probe.deriveAppleGpuArch("Apple M3", 9, .base));
    try testing.expectEqualStrings("applegpu_g14d", qd.probe.deriveAppleGpuArch("Apple M2 Ultra", 8, .ultra));
    try testing.expectEqualStrings("applegpu_g13c", qd.probe.deriveAppleGpuArch("Apple M1 Max", 7, .max));
    // apple_family == 9 without an M3/M4 chip string must NOT guess g16 vs g15.
    try testing.expectEqualStrings("", qd.probe.deriveAppleGpuArch("Apple GPU", 9, .unknown));
}

test "Q1 (#296 D17-D25): CUDA driver probe mock covers GB10, RTX 3090, H100, failed queries, and dlopen/dlsym" {
    const a = testing.allocator;

    const MockState = struct {
        var init_rc: c_int = 0;
        var name: []const u8 = "NVIDIA GB10";
        var driver_ver: c_int = 13000;
        var total_mem: usize = 128 * 1024 * 1024 * 1024;
        var cc_major: c_int = 12;
        var cc_minor: c_int = 1;
        var fail_cc_minor: bool = false;
        var fail_warp_size: bool = false;
        var fail_integrated: bool = false;
        var sm_count: c_int = 48;
        var shared_mem: c_int = 48 * 1024;
        var integrated: c_int = 1;
        var pageable: c_int = 1;
        var managed: c_int = 1;
        var pci_dom: c_int = 0;
        var pci_bus: c_int = 0;
        var pci_dev: c_int = 0;

        fn cuInit(_: u32) callconv(.c) c_int {
            return init_rc;
        }
        fn cuDeviceGet(out: *c_int, ord: c_int) callconv(.c) c_int {
            out.* = ord;
            return 0;
        }
        fn cuDriverGetVersion(out: *c_int) callconv(.c) c_int {
            out.* = driver_ver;
            return 0;
        }
        fn cuDeviceGetName(buf: [*]u8, len: c_int, _: c_int) callconv(.c) c_int {
            const cap: usize = @intCast(len);
            const n = @min(name.len, cap - 1);
            @memcpy(buf[0..n], name[0..n]);
            buf[n] = 0;
            return 0;
        }
        fn cuDeviceGetAttribute(out: *c_int, attr: c_int, _: c_int) callconv(.c) c_int {
            if (attr == qd.cuda_probe.CU_DEVICE_ATTRIBUTE_WARP_SIZE and fail_warp_size) return 1;
            if (attr == qd.cuda_probe.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR and fail_cc_minor) return 1;
            if (attr == qd.cuda_probe.CU_DEVICE_ATTRIBUTE_INTEGRATED and fail_integrated) return 1;
            out.* = switch (attr) {
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => shared_mem,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_WARP_SIZE => 32,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => sm_count,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => cc_major,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => cc_minor,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_INTEGRATED => integrated,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING => 1,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS => pageable,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS => managed,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID => pci_dom,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_PCI_BUS_ID => pci_bus,
                qd.cuda_probe.CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID => pci_dev,
                else => return 1,
            };
            return 0;
        }
        fn cuDeviceTotalMem(out: *usize, _: c_int) callconv(.c) c_int {
            out.* = total_mem;
            return 0;
        }
    };

    const api: qd.cuda_probe.DriverApi = .{
        .cuInit = &MockState.cuInit,
        .cuDeviceGet = &MockState.cuDeviceGet,
        .cuDriverGetVersion = &MockState.cuDriverGetVersion,
        .cuDeviceGetName = &MockState.cuDeviceGetName,
        .cuDeviceGetAttribute = &MockState.cuDeviceGetAttribute,
        .cuDeviceTotalMem_v2 = &MockState.cuDeviceTotalMem,
    };

    // Case 1: NVIDIA GB10 (unified memory via integrated=1 alone; pageable/managed=0 kills signal-drop mutation).
    MockState.pageable = 0;
    MockState.managed = 0;
    MockState.integrated = 1;
    const gb10_int = qd.cuda_probe.queryDriver(&api, 0).?;
    var gb10_p1: qd.DeviceProfile = .{};
    defer gb10_p1.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &gb10_p1, gb10_int, 0);
    try testing.expect(gb10_p1.unified_memory);
    try testing.expect(gb10_p1.provenance.unified_memory == .cuda);
    try testing.expect(gb10_p1.provenance.recommended_working_set_bytes == .derived);

    // Case 1b: Unified memory via coherent pageable+managed on sm_121 alone (integrated=0).
    MockState.integrated = 0;
    MockState.pageable = 1;
    MockState.managed = 1;
    const gb10_info = qd.cuda_probe.queryDriver(&api, 0).?;
    var gb10: qd.DeviceProfile = .{};
    defer gb10.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &gb10, gb10_info, 0);
    try testing.expectEqual(qd.Vendor.nvidia, gb10.vendor);
    try testing.expectEqualStrings("NVIDIA GB10", gb10.chip);
    try testing.expectEqualStrings("sm_121", gb10.gpu_family);
    try testing.expectEqualStrings("compute_121", gb10.compile_target);
    try testing.expectEqualStrings("CUDA 13.0", gb10.driver_version);
    try testing.expectEqualStrings("ordinal:0", gb10.device_join_key);
    try testing.expect(gb10.unified_memory);
    try testing.expect(gb10.provenance.unified_memory == .derived);
    try testing.expectEqual(@as(u32, 128), gb10.vram_gb);
    try testing.expectEqual(@as(u32, 48), gb10.shared_mem_kb);
    try testing.expectEqual(@as(u32, 48 * 1024), gb10.shared_mem_per_block_bytes);
    try testing.expectEqual(@as(u32, 32), gb10.wave_size);
    try testing.expectEqual(@as(u16, 12), gb10.compute_capability_major);
    try testing.expectEqual(@as(u16, 1), gb10.compute_capability_minor);
    try testing.expect(gb10.hasFeature("fp4"));
    try testing.expect(gb10.hasFeature("tma"));
    try testing.expect(!gb10.hasFeature("flash_attn"));
    try testing.expect(gb10.hasObservedFeature("pageable_memory_access"));
    try testing.expect(!gb10.hasObservedFeature("fp4")); // CC-derived feature -> `.derived`
    try testing.expect(gb10.hasEndpoint("cuda"));
    try testing.expect(gb10.provenance.gpu_family == .cuda);

    // Case 1c: Failed WARP_SIZE and CC_MINOR queries must NOT fabricate wave_size=32 or sm_120 (Finding 4).
    MockState.fail_warp_size = true;
    MockState.fail_cc_minor = true;
    MockState.fail_integrated = true;
    MockState.total_mem = 0;
    const partial_info = qd.cuda_probe.queryDriver(&api, 0).?;
    var partial: qd.DeviceProfile = .{};
    defer partial.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &partial, partial_info, 128 * 1024 * 1024 * 1024);
    try testing.expectEqual(@as(u32, 0), partial.wave_size);
    try testing.expect(partial.provenance.wave_size == .missing);
    try testing.expectEqualStrings("", partial.gpu_family);
    try testing.expectEqualStrings("", partial.compile_target);
    try testing.expect(partial.provenance.compute_capability_major == .missing);
    try testing.expect(partial.provenance.unified_memory == .missing);
    MockState.fail_warp_size = false;
    MockState.fail_cc_minor = false;
    MockState.fail_integrated = false;

    // Host-RAM unified fallback gets `.host` provenance (Finding 4).
    MockState.integrated = 1;
    MockState.total_mem = 0;
    const unified_host_info = qd.cuda_probe.queryDriver(&api, 0).?;
    var unified_host: qd.DeviceProfile = .{};
    defer unified_host.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &unified_host, unified_host_info, 128 * 1024 * 1024 * 1024);
    try testing.expectEqual(@as(u32, 128), unified_host.vram_gb);
    try testing.expect(unified_host.provenance.vram_gb == .host);
    try testing.expect(unified_host.provenance.max_buffer_bytes == .host);
    try testing.expect(unified_host.provenance.recommended_working_set_bytes == .derived);

    // Case 2: Discrete RTX 3090 (sm_86, PCI join key, no fp8/tma).
    MockState.name = "NVIDIA GeForce RTX 3090";
    MockState.driver_ver = 12080;
    MockState.total_mem = 24 * 1024 * 1024 * 1024;
    MockState.cc_major = 8;
    MockState.cc_minor = 6;
    MockState.sm_count = 82;
    MockState.integrated = 0;
    MockState.pageable = 0;
    MockState.managed = 0;
    MockState.pci_bus = 1;
    MockState.pci_dev = 0;
    const rtx_info = qd.cuda_probe.queryDriver(&api, 0).?;
    var rtx: qd.DeviceProfile = .{};
    defer rtx.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &rtx, rtx_info, 0);
    try testing.expect(!rtx.unified_memory);
    try testing.expectEqualStrings("sm_86", rtx.gpu_family);
    try testing.expectEqualStrings("compute_86", rtx.compile_target);
    try testing.expectEqualStrings("pci:0000:01:00.0", rtx.device_join_key);
    try testing.expectEqual(@as(u32, 24), rtx.vram_gb);
    try testing.expectEqual(@as(u32, 48), rtx.shared_mem_kb);
    try testing.expectEqual(@as(u32, 48 * 1024), rtx.shared_mem_per_block_bytes);
    try testing.expect(rtx.hasFeature("bf16"));
    try testing.expect(!rtx.hasFeature("fp8"));
    try testing.expect(!rtx.hasFeature("tma"));

    // Case 2b: Discrete H100 (sm_90, fp8 + tma, no fp4).
    MockState.name = "NVIDIA H100 80GB HBM3";
    MockState.driver_ver = 12080;
    MockState.total_mem = 80 * 1024 * 1024 * 1024;
    MockState.cc_major = 9;
    MockState.cc_minor = 0;
    MockState.sm_count = 132;
    MockState.integrated = 0;
    MockState.pci_bus = 3;
    MockState.pci_dev = 0;
    const h100_info = qd.cuda_probe.queryDriver(&api, 0).?;
    var h100: qd.DeviceProfile = .{};
    defer h100.deinit(a);
    try qd.cuda_probe.applyCudaProbe(a, &h100, h100_info, 0);
    try testing.expect(!h100.unified_memory);
    try testing.expectEqualStrings("sm_90", h100.gpu_family);
    try testing.expectEqualStrings("compute_90", h100.compile_target);
    try testing.expectEqualStrings("pci:0000:03:00.0", h100.device_join_key);
    try testing.expectEqual(@as(u32, 80), h100.vram_gb);
    try testing.expectEqual(@as(u32, 48), h100.shared_mem_kb);
    try testing.expect(h100.hasFeature("fp8"));
    try testing.expect(h100.hasFeature("tma"));
    try testing.expect(!h100.hasFeature("fp4"));

    // Case 3: Failed cuInit returns null cleanly.
    MockState.init_rc = 100;
    try testing.expect(qd.cuda_probe.queryDriver(&api, 0) == null);
    MockState.init_rc = 0;

    // Case 4: probeWithLoader tests dlopen == null, missing dlsym symbol (with dlclose), and success.
    const MockDl = struct {
        var dummy_handle: u8 = 0;
        var close_count: usize = 0;
        var fail_open: bool = false;
        var missing_sym: ?[]const u8 = null;

        fn dlopen(_: [*:0]const u8) ?*anyopaque {
            if (fail_open) return null;
            return @ptrCast(&dummy_handle);
        }
        fn dlsym(_: *anyopaque, sym_z: [*:0]const u8) ?*anyopaque {
            const sym = std.mem.span(sym_z);
            if (missing_sym) |m| {
                if (std.mem.eql(u8, sym, m)) return null;
            }
            if (std.mem.eql(u8, sym, "cuInit")) return @ptrCast(@constCast(&MockState.cuInit));
            if (std.mem.eql(u8, sym, "cuDeviceGet")) return @ptrCast(@constCast(&MockState.cuDeviceGet));
            if (std.mem.eql(u8, sym, "cuDriverGetVersion")) return @ptrCast(@constCast(&MockState.cuDriverGetVersion));
            if (std.mem.eql(u8, sym, "cuDeviceGetName")) return @ptrCast(@constCast(&MockState.cuDeviceGetName));
            if (std.mem.eql(u8, sym, "cuDeviceGetAttribute")) return @ptrCast(@constCast(&MockState.cuDeviceGetAttribute));
            if (std.mem.eql(u8, sym, "cuDeviceTotalMem_v2")) return @ptrCast(@constCast(&MockState.cuDeviceTotalMem));
            return null;
        }
        fn dlclose(_: *anyopaque) void {
            close_count += 1;
        }
    };
    const loader: qd.cuda_probe.DlLoader = .{
        .dlopen_fn = &MockDl.dlopen,
        .dlsym_fn = &MockDl.dlsym,
        .dlclose_fn = &MockDl.dlclose,
    };

    var p_dl: qd.DeviceProfile = .{};
    defer p_dl.deinit(a);
    MockDl.close_count = 0;
    MockDl.fail_open = true;
    try testing.expect(!try qd.cuda_probe.probeWithLoader(a, &p_dl, 0, loader));
    try testing.expectEqual(@as(usize, 0), MockDl.close_count);

    MockDl.fail_open = false;
    MockDl.missing_sym = "cuDeviceTotalMem_v2";
    try testing.expect(!try qd.cuda_probe.probeWithLoader(a, &p_dl, 0, loader));
    try testing.expectEqual(@as(usize, 1), MockDl.close_count);

    MockDl.missing_sym = null;
    try testing.expect(try qd.cuda_probe.probeWithLoader(a, &p_dl, 0, loader));
    try testing.expectEqual(@as(usize, 2), MockDl.close_count);
    try testing.expectEqualStrings("sm_90", p_dl.gpu_family);

    // `/proc/driver/nvidia/gpus/*/information` parser.
    const nv_proc =
        \\Model:           NVIDIA GB10
        \\IRQ:             42
        \\Bus Location:    0000:01:00.0
        \\
    ;
    const parsed_nv = qd.cuda_probe.parseNvidiaGpuInfo(nv_proc);
    try testing.expectEqualStrings("NVIDIA GB10", parsed_nv.model);
    try testing.expectEqualStrings("0000:01:00.0", parsed_nv.bus_location);
}

test "Q1 (#296 D21 & Finding 1): catalog chip-match safety and per-block shared_mem_kb parity" {
    const a = testing.allocator;

    // Finding 1: substring traps must NEVER misclassify NVIDIA GPUs as Apple or base-SKU variants.
    const h100_cat = qd.probe.lookupCatalogByChip("NVIDIA H100 80GB HBM3").?;
    try testing.expectEqual(qd.Vendor.nvidia, h100_cat.vendor);
    try testing.expectEqualStrings("nvidia-h100", h100_cat.device_id);
    try testing.expect(qd.probe.lookupCatalogByChip("NVIDIA A100-SXM4-80GB") == null);
    try testing.expect(qd.probe.lookupCatalogByChip("NVIDIA GeForce RTX 3090 Ti") == null);
    try testing.expect(qd.probe.lookupCatalogByChipForVendor("Apple M4 Max", .nvidia) == null);

    // Pure CUDA sysfs catalog enrichment tests (kills CUDA chip-fallback mutation).
    const MockSysfs = struct {
        var vendor_s: ?[]const u8 = null;
        var device_s: ?[]const u8 = null;
        fn read(alloc: std.mem.Allocator, path: []const u8) ?[]u8 {
            if (std.mem.endsWith(u8, path, "/vendor")) {
                const s = vendor_s orelse return null;
                return alloc.dupe(u8, s) catch null;
            }
            if (std.mem.endsWith(u8, path, "/device")) {
                const s = device_s orelse return null;
                return alloc.dupe(u8, s) catch null;
            }
            return null;
        }
    };
    var cuda_p: qd.DeviceProfile = .{ .source = .cuda };
    defer cuda_p.deinit(a);
    try cuda_p.setChip(a, "NVIDIA H100 80GB HBM3");
    try cuda_p.setDeviceJoinKey(a, "pci:0000:03:00.0");
    cuda_p.vendor = .nvidia;
    cuda_p.provenance.vendor = .cuda;
    // Missing sysfs files must NOT fall back to chip-name lookup.
    MockSysfs.vendor_s = null;
    MockSysfs.device_s = null;
    try testing.expect(!try qd.probe.enrichCudaFromSysfs(a, &cuda_p, &MockSysfs.read));
    try testing.expectEqualStrings("", cuda_p.device_id);
    // Non-NVIDIA PCI vendor must NOT enrich NVIDIA profile.
    MockSysfs.vendor_s = "0x1002\n";
    MockSysfs.device_s = "0x7550\n";
    try testing.expect(!try qd.probe.enrichCudaFromSysfs(a, &cuda_p, &MockSysfs.read));
    try testing.expectEqualStrings("", cuda_p.device_id);
    // Exact NVIDIA PCI vendor:device enriches cleanly without overwriting live chip.
    MockSysfs.vendor_s = "0x10de\n";
    MockSysfs.device_s = "0x2330\n";
    try testing.expect(try qd.probe.enrichCudaFromSysfs(a, &cuda_p, &MockSysfs.read));
    try testing.expectEqualStrings("nvidia-h100", cuda_p.device_id);
    try testing.expectEqualStrings("NVIDIA H100 80GB HBM3", cuda_p.chip);

    // Pure macOS catalog enrichment respects vendor restriction (kills macOS vendor-drop mutation).
    var mac_wrong: qd.DeviceProfile = .{ .source = .host, .vendor = .apple };
    defer mac_wrong.deinit(a);
    try mac_wrong.setChip(a, "NVIDIA H100");
    try qd.probe.enrichMacOsFromCatalog(a, &mac_wrong);
    try testing.expectEqualStrings("", mac_wrong.device_id);

    var mac_ok: qd.DeviceProfile = .{ .source = .host, .vendor = .apple };
    defer mac_ok.deinit(a);
    try mac_ok.setChip(a, "Apple M4 Max");
    try qd.probe.enrichMacOsFromCatalog(a, &mac_ok);
    try testing.expectEqualStrings("apple-m4-max", mac_ok.device_id);

    // Finding 5 (D21): catalog and live CUDA probe agree on per-block shared_mem_kb (48) & bytes (49152).
    for ([_][]const u8{ "GB10", "B200", "H100", "RTX 5090", "RTX 4090", "RTX 3090" }) |chip| {
        const entry = qd.probe.lookupCatalogByChipForVendor(chip, .nvidia).?;
        var p_cat: qd.DeviceProfile = .{};
        defer p_cat.deinit(a);
        try qd.probe.applyCatalogEntry(a, &p_cat, entry);
        try testing.expectEqual(@as(u32, 48), p_cat.shared_mem_kb);
        try testing.expectEqual(@as(u32, 48 * 1024), p_cat.shared_mem_per_block_bytes);
        try testing.expectEqual(@as(u32, 32), p_cat.wave_size);

        var p_live: qd.DeviceProfile = .{};
        defer p_live.deinit(a);
        try qd.cuda_probe.applyCudaProbe(a, &p_live, .{
            .shared_mem_per_block_bytes = 48 * 1024,
            .warp_size = 32,
        }, 0);
        try testing.expectEqual(p_live.shared_mem_kb, p_cat.shared_mem_kb);
        try testing.expectEqual(p_live.shared_mem_per_block_bytes, p_cat.shared_mem_per_block_bytes);
    }
}

test "Q1: KFD Strix Halo gfx1151 APU, non-gfx1151 APU, PCI/drm_render join keys, and ARM64 cpuinfo" {
    const a = testing.allocator;

    const arm_cpuinfo =
        \\processor       : 0
        \\BogoMIPS        : 2000.00
        \\processor       : 1
        \\Model           : NVIDIA Grace-Blackwell GB10
        \\
    ;
    const cpu = qd.probe.parseProcCpuinfo(arm_cpuinfo);
    try testing.expectEqual(@as(u32, 2), cpu.cpu_cores);
    try testing.expectEqualStrings("NVIDIA Grace-Blackwell GB10", cpu.model_name);

    const mem128_kib = "MemTotal:       134217728 kB\n";
    const mem128_bytes = qd.probe.parseProcMeminfoBytes(mem128_kib);
    try testing.expectEqual(@as(u64, 128 * 1024 * 1024 * 1024), mem128_bytes);
    try testing.expectEqual(@as(u32, 128), qd.bytesToMemoryGb(mem128_bytes));
    try testing.expectEqual(@as(u32, 0), qd.bytesToMemoryGb(0));

    // Strix Halo gfx1151 with KFD domain + location_id -> `pci:0000:c4:00.0` (Finding 7).
    const kfd_strix =
        \\cpu_cores_count 32
        \\drm_render_minor 128
        \\domain 0
        \\location_id 50176
        \\simd_count 160
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\wave_front_size 32
        \\gfx_target_version 110501
        \\
    ;
    const kfd = qd.probe.parseKfdProperties(kfd_strix);
    try testing.expect(kfd.isApu());
    try testing.expectEqual(@as(u32, 40), kfd.computeUnits());

    var p: qd.DeviceProfile = .{};
    defer p.deinit(a);
    try qd.probe.applyKfdNode(a, &p, kfd, mem128_bytes);
    try testing.expectEqual(qd.Vendor.amd, p.vendor);
    try testing.expectEqualStrings("gfx1151", p.gpu_family);
    try testing.expectEqualStrings("gfx1151", p.compile_target);
    try testing.expect(p.unified_memory);
    try testing.expectEqual(@as(u32, 128), p.vram_gb);
    try testing.expectEqual(@as(u64, mem128_bytes), p.max_buffer_bytes);
    try testing.expectEqual(@as(u32, 64 * 1024), p.shared_mem_per_block_bytes);
    try testing.expectEqual(@as(u32, 32), p.wave_size);
    try testing.expect(p.hasEndpoint("hip"));
    try testing.expect(p.hasFeature("rdna35"));
    try testing.expect(p.hasFeature("wmma_bf16"));
    try testing.expectEqualStrings("pci:0000:c4:00.0", p.device_join_key);
    try testing.expect(p.provenance.gpu_family == .kfd);

    // KFD without location_id uses `drm_render:<minor>` (never `ordinal:128`, Finding 7).
    var kfd_no_loc = kfd;
    kfd_no_loc.location_id = 0;
    var p_drm: qd.DeviceProfile = .{};
    defer p_drm.deinit(a);
    try qd.probe.applyKfdNode(a, &p_drm, kfd_no_loc, mem128_bytes);
    try testing.expectEqualStrings("drm_render:128", p_drm.device_join_key);

    // Non-gfx1151 APU (e.g. Phoenix gfx1103 with cpu_cores_count > 0) kills KFD APU mutation.
    const kfd_phoenix = qd.probe.parseKfdProperties(
        \\cpu_cores_count 16
        \\drm_render_minor 128
        \\simd_count 48
        \\simd_per_cu 4
        \\lds_size_in_kb 64
        \\wave_front_size 32
        \\gfx_target_version 110003
        \\
    );
    try testing.expect(kfd_phoenix.isApu());
    var p_phx: qd.DeviceProfile = .{};
    defer p_phx.deinit(a);
    try qd.probe.applyKfdNode(a, &p_phx, kfd_phoenix, 64 * 1024 * 1024 * 1024);
    try testing.expect(p_phx.unified_memory);
    try testing.expectEqual(@as(u32, 64), p_phx.vram_gb);

    // Discrete gfx1201 with cpu_cores_count == 0 is NOT an APU.
    const kfd_disc: qd.probe.KfdNodeProps = .{ .cpu_cores_count = 0, .gfx_target_version = 120001 };
    try testing.expect(!kfd_disc.isApu());
}

test "Q1: GB10 and gfx1151 fixtures round-trip YAML, C ABI capabilities, and join keys" {
    const a = testing.allocator;

    for ([_][]const u8{
        @embedFile("fixtures/gb10.yaml"),
        @embedFile("fixtures/gfx1151.yaml"),
    }) |fixture| {
        var p = try qd.parseProfileYaml(a, fixture);
        defer p.deinit(a);
        const y1 = try qd.serializeYaml(a, &p);
        defer a.free(y1);
        var p2 = try qd.parseProfileYaml(a, y1);
        defer p2.deinit(a);
        const y2 = try qd.serializeYaml(a, &p2);
        defer a.free(y2);
        try testing.expectEqualStrings(y1, y2);
        try testing.expectEqual(@as(u32, 32), p2.wave_size);
        try testing.expectEqual(@as(u32, 4096), p2.page_size);
        try testing.expect(p2.unified_memory);
        try testing.expectEqual(@as(u32, 128), p2.vram_gb);
        try testing.expect(p2.compile_target.len > 0);
        try testing.expect(p2.device_join_key.len > 0);
    }

    // C ABI capabilities struct & layout checks.
    const gb10_yaml = @embedFile("fixtures/gb10.yaml");
    const h = qd.c_abi.qs_device_load_yaml(gb10_yaml.ptr, gb10_yaml.len).?;
    defer qd.c_abi.qs_device_free(h);
    var caps: qd.c_abi.QsDeviceCapabilities = .{};
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_capabilities(h, &caps));
    try testing.expectEqual(@as(u32, 48), caps.size);
    try testing.expectEqual(@as(u32, 32), caps.wave_size);
    try testing.expectEqual(@as(u64, 137438953472), caps.max_buffer_bytes);
    try testing.expectEqual(@as(u32, 49152), caps.shared_mem_per_block_bytes);
    try testing.expectEqual(@as(u32, 4096), caps.page_size);
    try testing.expectEqual(@as(u16, 12), caps.compute_capability_major);
    try testing.expectEqual(@as(u16, 1), caps.compute_capability_minor);

    // Join key parser (metal, pci, drm_render, ordinal, empty).
    switch (qd.parseJoinKey("metal:0x10000042a")) {
        .metal_registry_id => |id| try testing.expectEqual(@as(u64, 0x10000042a), id),
        else => return error.UnexpectedJoinKey,
    }
    switch (qd.parseJoinKey("pci:0000:c4:00.0")) {
        .pci_bus_id => |bus| try testing.expectEqualStrings("0000:c4:00.0", bus),
        else => return error.UnexpectedJoinKey,
    }
    switch (qd.parseJoinKey("drm_render:128")) {
        .drm_render_minor => |minor| try testing.expectEqual(@as(u32, 128), minor),
        else => return error.UnexpectedJoinKey,
    }
    switch (qd.parseJoinKey("ordinal:3")) {
        .ordinal => |ord| try testing.expectEqual(@as(u32, 3), ord),
        else => return error.UnexpectedJoinKey,
    }
    try testing.expect(qd.parseJoinKey("") == .none);
}

test "Q1 (#296 D33/D34): out-of-tree probe hooks fill missing fields, reject conflicts, and unregister cleanly" {
    const a = testing.allocator;
    qd.c_abi.clearCHooksForTest();
    defer qd.c_abi.clearCHooksForTest();

    // Hook fills only fields that are `.missing` on a headless NO_METAL/NO_CUDA probe.
    const TestHook = struct {
        fn probeCb(report: *qd.c_abi.QsDeviceProbeReport, _: ?*anyopaque) callconv(.c) c_int {
            report.api_version = (2 << 16) | 3;
            const ep = "custom_ext";
            @memcpy(report.endpoint[0..ep.len], ep);
            const feats = "ext_bf16, ext_wmma";
            @memcpy(report.features_csv[0..feats.len], feats);
            const ct = "gfx_custom";
            @memcpy(report.compile_target[0..ct.len], ct);
            const jk = "ordinal:0";
            @memcpy(report.device_join_key[0..jk.len], jk);
            return 0;
        }
    };

    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_register_probe_hook(&TestHook.probeCb, null));

    const h_with = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(h_with);
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_endpoint(h_with, "custom_ext", "custom_ext".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(h_with, "ext_bf16", "ext_bf16".len));
    try testing.expectEqual(@as(c_int, 1), qd.c_abi.qs_device_has_feature(h_with, "ext_wmma", "ext_wmma".len));
    var caps: qd.c_abi.QsDeviceCapabilities = .{};
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_get_capabilities(h_with, &caps));
    try testing.expectEqual(@as(u32, (2 << 16) | 3), caps.api_version);

    // PROBE_NO_HOOKS skips registered plugin hooks cleanly.
    const h_no = qd.c_abi.qs_device_probe(
        qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY | qd.c_abi.PROBE_NO_HOOKS,
    ).?;
    defer qd.c_abi.qs_device_free(h_no);
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h_no, "custom_ext", "custom_ext".len));

    // Explicit overlay overrides plugin-probed compile_target.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "override.yaml",
        .data = "compile_target: explicit_override\n",
    });
    const ov_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/override.yaml", .{&tmp.sub_path});
    defer a.free(ov_path);
    var p = try qd.probeHost(a, .{
        .query_metal = false,
        .query_cuda = false,
        .load_overlays = false,
        .run_probe_hooks = true,
        .explicit_overlay_path = ov_path,
    });
    defer p.deinit(a);
    try testing.expectEqualStrings("explicit_override", p.compile_target);
    try testing.expect(p.provenance.compile_target == .explicit);
    try testing.expect(p.provenance.api_version == .plugin);

    // Unregister removes hook cleanly; second unregister returns NOT_FOUND (-6), null returns -1.
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_unregister_probe_hook(&TestHook.probeCb, null));
    try testing.expectEqual(@as(c_int, -6), qd.c_abi.qs_device_unregister_probe_hook(&TestHook.probeCb, null));
    try testing.expectEqual(@as(c_int, -1), qd.c_abi.qs_device_unregister_probe_hook(null, null));

    const h_after = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(h_after);
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_has_endpoint(h_after, "custom_ext", "custom_ext".len));

    // Finding 2 & Survivor 4: C hook overwriting detected string OR scalar fails closed and names field.
    var detected: qd.DeviceProfile = .{ .source = .host };
    defer detected.deinit(a);
    try detected.setChip(a, "Apple M4 Max");
    detected.vendor = .apple;
    detected.provenance.vendor = .host;
    detected.wave_size = 32;
    detected.provenance.wave_size = .cuda;

    var conflict_rep: qd.c_abi.QsDeviceProbeReport = .{};
    const fake_chip = "Apple M5 Ultra";
    @memcpy(conflict_rep.chip[0..fake_chip.len], fake_chip);
    var conflict_field: ?[]const u8 = null;
    try testing.expectError(
        qd.PluginError.PluginFieldConflict,
        qd.c_abi.applyProbeReport(a, &detected, &conflict_rep, &conflict_field),
    );
    try testing.expectEqualStrings("chip", conflict_field.?);
    try testing.expectEqualStrings("Apple M4 Max", detected.chip);

    var scalar_rep: qd.c_abi.QsDeviceProbeReport = .{ .wave_size = 64 };
    try testing.expectError(
        qd.PluginError.PluginFieldConflict,
        qd.c_abi.applyProbeReport(a, &detected, &scalar_rep, &conflict_field),
    );
    try testing.expectEqualStrings("wave_size", conflict_field.?);
    try testing.expectEqual(@as(u32, 32), detected.wave_size);

    // Live C probe with conflicting hook returns NULL AND populates qs_device_last_error() with field name.
    // On hosts without a `/proc/cpuinfo` model name (e.g. Linux ARM64), SeedChipHook ensures
    // `chip` is already populated before the conflicting hook runs; on macOS and Linux x86_64
    // `chip` is already `.host` so SeedChipHook is a no-op.
    {
        const SeedChipHook = struct {
            fn run(alloc: std.mem.Allocator, prof: *qd.DeviceProfile, _: ?*anyopaque) anyerror!void {
                if (prof.provenance.chip == .missing) {
                    try prof.setChip(alloc, "Seeded Host Chip");
                }
            }
        };
        try qd.registerProbeHook(&SeedChipHook.run, null);
        defer _ = qd.unregisterProbeHook(&SeedChipHook.run, null);

        const ConflictCHook = struct {
            fn cb(report: *qd.c_abi.QsDeviceProbeReport, _: ?*anyopaque) callconv(.c) c_int {
                const fake = "Forged GPU 9999";
                @memcpy(report.chip[0..fake.len], fake);
                return 0;
            }
        };
        try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_register_probe_hook(&ConflictCHook.cb, null));
        try testing.expect(qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY) == null);
        try testing.expect(std.mem.indexOf(u8, std.mem.span(qd.c_abi.qs_device_last_error()), "chip") != null);
        try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_unregister_probe_hook(&ConflictCHook.cb, null));

        // Survivors 5 & 6 + n09, n12, n13: clear last error before EACH assertion so stale text cannot mask a missing error.
        const ZigConflictHook = struct {
            fn run(alloc: std.mem.Allocator, prof: *qd.DeviceProfile, _: ?*anyopaque) anyerror!void {
                try prof.setChip(alloc, "Tampered Zig Chip");
            }
        };
        qd.profile.clearLastError();
        try qd.registerProbeHook(&ZigConflictHook.run, null);
        try testing.expectError(qd.PluginError.PluginFieldConflict, qd.probeHost(a, .{
            .query_metal = false,
            .query_cuda = false,
            .load_overlays = false,
            .run_probe_hooks = true,
        }));
        try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "chip") != null);
        try testing.expect(qd.unregisterProbeHook(&ZigConflictHook.run, null));
    }

    const ZigRawNaxHook = struct {
        fn run(alloc: std.mem.Allocator, prof: *qd.DeviceProfile, _: ?*anyopaque) anyerror!void {
            // Bypass addFeature to verify runRegisteredProbeHooks post-check catches raw tampering.
            const raw = try alloc.alloc([]const u8, prof.features.len + 1);
            if (prof.features.len > 0) {
                @memcpy(raw[0..prof.features.len], prof.features);
                alloc.free(prof.features);
            }
            raw[prof.features.len] = try alloc.dupe(u8, "nax_bf16");
            prof.features = raw;
        }
    };
    qd.profile.clearLastError();
    try qd.registerProbeHook(&ZigRawNaxHook.run, null);
    try testing.expectError(qd.PluginError.UnverifiedHardwareFeature, qd.probeHost(a, .{
        .query_metal = false,
        .query_cuda = false,
        .load_overlays = false,
        .run_probe_hooks = true,
    }));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "nax_bf16") != null);
    try testing.expect(qd.unregisterProbeHook(&ZigRawNaxHook.run, null));

    // Kills n09: Zig hook raw-struct tamper injecting `metal4` endpoint caught by post-check.
    const ZigRawMetal4EpHook = struct {
        fn run(alloc: std.mem.Allocator, prof: *qd.DeviceProfile, _: ?*anyopaque) anyerror!void {
            const raw = try alloc.alloc([]const u8, prof.endpoints.len + 1);
            if (prof.endpoints.len > 0) {
                @memcpy(raw[0..prof.endpoints.len], prof.endpoints);
                alloc.free(prof.endpoints);
            }
            raw[prof.endpoints.len] = try alloc.dupe(u8, "metal4");
            prof.endpoints = raw;
        }
    };
    qd.profile.clearLastError();
    try qd.registerProbeHook(&ZigRawMetal4EpHook.run, null);
    try testing.expectError(qd.PluginError.UnverifiedHardwareFeature, qd.probeHost(a, .{
        .query_metal = false,
        .query_cuda = false,
        .load_overlays = false,
        .run_probe_hooks = true,
    }));
    try testing.expect(std.mem.indexOf(u8, qd.profile.getLastError(), "metal4") != null);
    try testing.expect(qd.unregisterProbeHook(&ZigRawMetal4EpHook.run, null));

    // Round-3 Blocking 2 (S3): a hook that unregisters itself during probeHost MUST NOT deadlock,
    // and must NOT run on the subsequent probe.
    const SelfUnregHook = struct {
        var calls: usize = 0;
        var unreg_rc: c_int = -99;
        fn cb(_: *qd.c_abi.QsDeviceProbeReport, _: ?*anyopaque) callconv(.c) c_int {
            calls += 1;
            unreg_rc = qd.c_abi.qs_device_unregister_probe_hook(&cb, null);
            return 1; // skip report
        }
    };
    SelfUnregHook.calls = 0;
    SelfUnregHook.unreg_rc = -99;
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_register_probe_hook(&SelfUnregHook.cb, null));
    const h_s3_1 = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(h_s3_1);
    try testing.expectEqual(@as(usize, 1), SelfUnregHook.calls);
    try testing.expectEqual(@as(c_int, 0), SelfUnregHook.unreg_rc);
    const h_s3_2 = qd.c_abi.qs_device_probe(qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY).?;
    defer qd.c_abi.qs_device_free(h_s3_2);
    try testing.expectEqual(@as(usize, 1), SelfUnregHook.calls);

    // Round-2 Blocking 4: unregister MUST block until an in-flight probe hook finishes,
    // with defer release+join so a regression fails the test instead of hanging the suite.
    const SyncCtx = struct {
        entered: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        release: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        unreg_started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        unreg_done: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        unreg_rc: c_int = -99,

        fn blockingHook(_: *qd.c_abi.QsDeviceProbeReport, ctx_raw: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw.?));
            self.entered.store(true, .release);
            while (!self.release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
            return 1; // skip report
        }

        fn probeThread(_: *@This()) void {
            const h = qd.c_abi.qs_device_probe(
                qd.c_abi.PROBE_NO_METAL | qd.c_abi.PROBE_NO_CUDA | qd.c_abi.PROBE_NO_OVERLAY,
            );
            if (h) |handle| qd.c_abi.qs_device_free(handle);
        }

        fn unregThread(self: *@This()) void {
            self.unreg_started.store(true, .release);
            self.unreg_rc = qd.c_abi.qs_device_unregister_probe_hook(&blockingHook, self);
            self.unreg_done.store(true, .release);
        }
    };
    var sync_ctx: SyncCtx = .{};
    try testing.expectEqual(@as(c_int, 0), qd.c_abi.qs_device_register_probe_hook(&SyncCtx.blockingHook, &sync_ctx));
    var joined_probe = false;
    var joined_unreg = false;
    const t_probe = try std.Thread.spawn(.{}, SyncCtx.probeThread, .{&sync_ctx});
    defer {
        sync_ctx.release.store(true, .release);
        if (!joined_probe) t_probe.join();
    }
    while (!sync_ctx.entered.load(.acquire)) std.atomic.spinLoopHint();

    const t_unreg = try std.Thread.spawn(.{}, SyncCtx.unregThread, .{&sync_ctx});
    defer {
        sync_ctx.release.store(true, .release);
        if (!joined_unreg) t_unreg.join();
    }
    while (!sync_ctx.unreg_started.load(.acquire)) std.atomic.spinLoopHint();
    var spin: usize = 0;
    while (spin < 50_000) : (spin += 1) {
        try testing.expect(!sync_ctx.unreg_done.load(.acquire));
        std.atomic.spinLoopHint();
    }
    sync_ctx.release.store(true, .release);
    t_probe.join();
    joined_probe = true;
    t_unreg.join();
    joined_unreg = true;
    try testing.expect(sync_ctx.unreg_done.load(.acquire));
    try testing.expectEqual(@as(c_int, 0), sync_ctx.unreg_rc);

    // Hook filling a genuinely missing chip on an empty profile succeeds and normalizeIdentity updates device_id.
    var empty_p: qd.DeviceProfile = .{};
    defer empty_p.deinit(a);
    var fill_rep: qd.c_abi.QsDeviceProbeReport = .{};
    const new_chip = "Custom Accelerator X1";
    @memcpy(fill_rep.chip[0..new_chip.len], new_chip);
    fill_rep.wave_size = 64;
    try qd.c_abi.applyProbeReport(a, &empty_p, &fill_rep, &conflict_field);
    try testing.expect(conflict_field == null);
    try empty_p.normalizeIdentity(a);
    try testing.expectEqualStrings("Custom Accelerator X1", empty_p.chip);
    try testing.expectEqualStrings("custom-accelerator-x1", empty_p.device_id);
    try testing.expectEqual(@as(u32, 64), empty_p.wave_size);
    try testing.expect(empty_p.provenance.chip == .plugin);
}
