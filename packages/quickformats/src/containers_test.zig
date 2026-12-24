//! Headless tests for the pure `std`-only container parsers in `src/containers/`.

const std = @import("std");
const qf = @import("quickformats");
const safetensors_meta = qf.containers.safetensors_meta;
const config_json = qf.config_json;
const manifest = qf.manifest;

test "safetensors_meta: header metadata, shapes, FP8 dtypes and bounds" {
    const alloc = std.testing.allocator;

    const hdr =
        \\{"__metadata__":{"format":"pt","quant":"hint4l","note":"ok"},"w":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},"s":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}
    ;
    var buf: [8 + hdr.len + 12]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0);

    var header = try safetensors_meta.parseHeader(alloc, &buf);
    defer header.deinit();

    try std.testing.expectEqual(@as(usize, 2), header.tensors.len);
    try std.testing.expectEqualStrings("pt", header.getMetadata("format").?);
    try std.testing.expectEqualStrings("hint4l", header.getMetadata("quant").?);
    try std.testing.expectEqualStrings("ok", header.getMetadata("note").?);
    try std.testing.expect(header.getMetadata("absent") == null);

    const w = header.getTensor("w").?;
    try std.testing.expectEqual(safetensors_meta.DTypeTag.f8_e4m3, w.dtype);
    try std.testing.expect(w.dtype.isFp8());
    try std.testing.expect(w.dtype.isFloat());
    try std.testing.expectEqual(@as(usize, 1), w.dtype.byteSize());
    try std.testing.expectEqual(@as(u64, 4), w.byteLen());
    try std.testing.expectEqual(@as(u64, 2), w.shape[0]);
    try std.testing.expectEqual(@as(u64, 2), w.shape[1]);
    try std.testing.expectEqual(@as(u64, 8 + hdr.len), header.data_base_offset);

    const s = header.getTensor("s").?;
    try std.testing.expectEqual(safetensors_meta.DTypeTag.float32, s.dtype);
    try std.testing.expect(s.dtype.isFloat());
    try std.testing.expect(!s.dtype.isFp8());

    try std.testing.expectEqualStrings("F8_E5M2", safetensors_meta.DTypeTag.f8_e5m2.name());
    try std.testing.expect(safetensors_meta.DTypeTag.parse("F8_E5M2") != null);
    try std.testing.expect(safetensors_meta.DTypeTag.parse("BFLOAT") == null);

    // F8 payload must be 1 byte per element: 4 elements cannot span 8 bytes.
    const bad = "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var bad_buf: [8 + bad.len + 8]u8 = undefined;
    std.mem.writeInt(u64, bad_buf[0..8], bad.len, .little);
    @memcpy(bad_buf[8 .. 8 + bad.len], bad);
    @memset(bad_buf[8 + bad.len ..], 0);
    try std.testing.expectError(safetensors_meta.Error.InvalidShape, safetensors_meta.parseHeader(alloc, &bad_buf));

    // Non-object __metadata__ and non-string metadata values are rejected.
    for ([_][]const u8{
        "{\"__metadata__\":[\"x\"],\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        "{\"__metadata__\":{\"k\":1},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
    }) |text| {
        try std.testing.expectError(
            safetensors_meta.Error.InvalidHeader,
            safetensors_meta.parseHeaderJson(alloc, text, 1),
        );
    }

    // A null __metadata__, which stock MLX writes for empty metadata, is no metadata.
    var no_meta = try safetensors_meta.parseHeaderJson(alloc, "{\"__metadata__\":null,\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1);
    defer no_meta.deinit();
    try std.testing.expectEqual(@as(usize, 1), no_meta.tensors.len);
    try std.testing.expect(no_meta.getMetadata("format") == null);
}

test "safetensors_meta: F8_E8M0 is a 1-byte non-FP8 tag and parseHeaderMax bounds the header length" {
    const alloc = std.testing.allocator;
    const e8 = safetensors_meta.DTypeTag.parse("F8_E8M0").?;
    try std.testing.expectEqual(safetensors_meta.DTypeTag.f8_e8m0, e8);
    try std.testing.expectEqualStrings("F8_E8M0", e8.name());
    try std.testing.expectEqual(@as(usize, 1), e8.byteSize());
    try std.testing.expect(!e8.isFp8());

    const hdr = "{\"e\":{\"dtype\":\"F8_E8M0\",\"shape\":[3],\"data_offsets\":[0,3]}}";
    var buf: [8 + hdr.len + 3]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0x7f);

    var header = try safetensors_meta.parseHeaderMax(alloc, &buf, hdr.len);
    defer header.deinit();
    try std.testing.expectEqual(safetensors_meta.DTypeTag.f8_e8m0, header.getTensor("e").?.dtype);
    try std.testing.expectError(safetensors_meta.Error.InvalidHeader, safetensors_meta.parseHeaderMax(alloc, &buf, hdr.len - 1));
}

test "config_json: MLX quantization wins over quantization_config and parses per-layer overrides" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "quantization": {
        \\    "group_size": 64,
        \\    "bits": 4,
        \\    "mode": "affine",
        \\    "model.layers.0.self_attn.q_proj": {"group_size": 128, "bits": 8, "mode": "affine"},
        \\    "model.layers.1.mlp.down_proj": false,
        \\    "model.layers.2.mlp.down_proj": {},
        \\    "model.layers.3.mlp.down_proj": null,
        \\    "model.layers.4.mlp.down_proj": true
        \\  },
        \\  "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
        \\}
    ;
    var cfg = try config_json.Config.parse(alloc, json);
    defer cfg.deinit();
    try std.testing.expectEqual(config_json.QuantMethod.mlx, cfg.method());
    try std.testing.expect(cfg.fp8 == null);
    const mlx = cfg.mlx.?;
    try std.testing.expectEqual(@as(?u32, 4), mlx.bits);
    try std.testing.expectEqual(@as(?u32, 64), mlx.group_size);
    try std.testing.expectEqualStrings("affine", mlx.mode.?);

    const q = mlx.layerOverride("model.layers.0.self_attn.q_proj").?;
    try std.testing.expectEqual(config_json.MlxLayerKind.quantized, q.kind);
    try std.testing.expectEqual(@as(?u32, 8), q.bits);
    try std.testing.expectEqual(@as(?u32, 128), q.group_size);
    try std.testing.expectEqualStrings("affine", q.mode.?);

    try std.testing.expectEqual(config_json.MlxLayerKind.unquantized, mlx.layerOverride("model.layers.1.mlp.down_proj").?.kind);
    try std.testing.expectEqual(config_json.MlxLayerKind.unquantized, mlx.layerOverride("model.layers.2.mlp.down_proj").?.kind);
    try std.testing.expectEqual(config_json.MlxLayerKind.unquantized, mlx.layerOverride("model.layers.3.mlp.down_proj").?.kind);
    try std.testing.expectEqual(config_json.MlxLayerKind.inherit, mlx.layerOverride("model.layers.4.mlp.down_proj").?.kind);
    try std.testing.expect(mlx.layerOverride("model.layers.9.mlp.down_proj") == null);
}

test "config_json: FP8 128x128 F32 and 32x32 ue8m0 block configs" {
    const alloc = std.testing.allocator;
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128],"activation_scheme":"dynamic"}}
        );
        defer cfg.deinit();
        try std.testing.expectEqual(config_json.QuantMethod.fp8, cfg.method());
        const fp8 = cfg.fp8.?;
        try std.testing.expect(fp8.has128x128Blocks());
        try std.testing.expect(!fp8.has32x32Blocks());
        try std.testing.expect(!fp8.usesUe8m0Scales());
        try std.testing.expectEqualStrings("f32", fp8.scale_fmt);
        try std.testing.expectEqualStrings("dynamic", fp8.activation_scheme.?);
    }
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{"quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"}}
        );
        defer cfg.deinit();
        const fp8 = cfg.fp8.?;
        try std.testing.expect(fp8.has32x32Blocks());
        try std.testing.expect(fp8.usesUe8m0Scales());
        try std.testing.expectEqualStrings("fp4", fp8.expert_dtype.?);
    }
    // Malformed block size is rejected.
    try std.testing.expectError(
        config_json.Error.InvalidConfig,
        config_json.Config.parse(alloc, "{\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128]}}"),
    );
}

test "config_json: GPTQ, AWQ, compressed-tensors and bitsandbytes blocks" {
    const alloc = std.testing.allocator;
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128,"desc_act":true,"sym":true,"checkpoint_format":"gptq_v2"}}
        );
        defer cfg.deinit();
        try std.testing.expectEqual(config_json.QuantMethod.gptq, cfg.method());
        const g = cfg.gptq.?;
        try std.testing.expectEqual(@as(?u32, 4), g.bits);
        try std.testing.expectEqual(@as(?u32, 128), g.group_size);
        try std.testing.expect(g.desc_act.?);
        try std.testing.expect(g.sym.?);
        try std.testing.expect(g.isV2());
    }
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{"quantization_config":{"quant_method":"awq","bits":4,"group_size":128,"zero_point":true,"version":"gemm"}}
        );
        defer cfg.deinit();
        try std.testing.expectEqual(config_json.QuantMethod.awq, cfg.method());
        const awq = cfg.awq.?;
        try std.testing.expectEqual(@as(?u32, 4), awq.bits);
        try std.testing.expect(awq.zero_point.?);
        try std.testing.expectEqualStrings("gemm", awq.version.?);
    }
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{
            \\  "quantization_config": {
            \\    "quant_method": "compressed-tensors",
            \\    "ignore": ["lm_head"],
            \\    "config_groups": {
            \\      "group_0": {
            \\        "targets": ["Linear"],
            \\        "weights": {"num_bits": 8, "type": "int", "symmetric": true, "strategy": "block", "block_structure": [128, 128]},
            \\        "input_activations": {"num_bits": 8, "type": "int", "symmetric": true, "dynamic": true}
            \\      }
            \\    }
            \\  }
            \\}
        );
        defer cfg.deinit();
        try std.testing.expectEqual(config_json.QuantMethod.compressed_tensors, cfg.method());
        const ct = cfg.compressed_tensors.?;
        try std.testing.expectEqual(@as(usize, 1), ct.groups.len);
        try std.testing.expectEqualStrings("group_0", ct.groups[0].name);
        const w = ct.groups[0].weights.?;
        try std.testing.expectEqual(@as(?u32, 8), w.num_bits);
        try std.testing.expectEqualStrings("int", w.type.?);
        try std.testing.expect(w.symmetric.?);
        try std.testing.expectEqualStrings("block", w.strategy.?);
        try std.testing.expectEqualSlices(u32, &.{ 128, 128 }, w.block_structure.?);
        try std.testing.expect(ct.groups[0].input_activations != null);
        try std.testing.expectEqual(@as(usize, 1), ct.ignore.len);
        try std.testing.expectEqualStrings("lm_head", ct.ignore[0]);
    }
    {
        var cfg = try config_json.Config.parse(alloc,
            \\{"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_use_double_quant":true}}
        );
        defer cfg.deinit();
        try std.testing.expectEqual(config_json.QuantMethod.bitsandbytes, cfg.method());
        const bnb = cfg.bitsandbytes.?;
        try std.testing.expect(bnb.load_in_4bit.?);
        try std.testing.expectEqualStrings("nf4", bnb.bnb_4bit_quant_type.?);
        try std.testing.expect(bnb.bnb_4bit_use_double_quant.?);
    }
}

test "config_json: HINT pack blocks parse from top level or text_config and ignore provenance keys" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "model_type": "example_text",
        \\  "text_config": {
        \\    "hint8_quant": {"format": "I8-H256-B256F", "hadamard": 256, "block_size": 256, "bf16_scales": false, "hint8_scale": "f32", "pack_name": "h8", "tool_commit": "abc", "alphas": [1, 2]},
        \\    "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4l-g16", "trunk_layout": "I8-H256-RF", "expert_layout": "L4G16-H256-B256F", "emit_as_hint8": false, "hadamard": 256, "block_size": 256, "bf16_scales": false, "hint8_scale": "f32", "pack_name": "p4", "counts": [3]},
        \\    "hint8_trunk": {"format": "I8-H256-RF", "file": "hint8/trunk.safetensors", "sites": ["wq_b", "wo_b"], "layers": 20, "convert": "hint8-rf-retrofit/1"},
        \\    "ple_ngram_quant": {"format": "L4G16-B128F", "row_width": 128, "row_bytes": 72, "lut": "HINT4_LUT_G16", "lut_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "rotation": "none", "rows": 100, "shards": 2},
        \\    "ple_ngram_table": {"repo": "example/ple", "dir": "ple", "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}
        \\  }
        \\}
    ;
    var cfg = try config_json.Config.parse(alloc, json);
    defer cfg.deinit();
    try std.testing.expectEqual(config_json.QuantMethod.hint, cfg.method());
    const h8 = cfg.hint8_quant.?;
    try std.testing.expectEqualStrings("I8-H256-B256F", h8.format.?);
    try std.testing.expectEqual(@as(?u32, 256), h8.hadamard);
    try std.testing.expectEqual(@as(?u32, 256), h8.block_size);
    try std.testing.expectEqual(false, h8.bf16_scales.?);
    try std.testing.expectEqualStrings("f32", h8.hint8_scale.?);
    try std.testing.expectEqualStrings("h8", h8.pack_name.?);

    const h4 = cfg.hint4l_quant.?;
    try std.testing.expectEqualStrings("hint8", h4.trunk_format.?);
    try std.testing.expectEqualStrings("hint4l-g16", h4.expert_format.?);
    try std.testing.expectEqualStrings("I8-H256-RF", h4.trunk_layout.?);
    try std.testing.expectEqualStrings("L4G16-H256-B256F", h4.expert_layout.?);
    try std.testing.expectEqual(false, h4.emit_as_hint8.?);

    const trunk = cfg.hint8_trunk.?;
    try std.testing.expectEqualStrings("I8-H256-RF", trunk.format.?);
    try std.testing.expectEqualStrings("hint8/trunk.safetensors", trunk.file.?);
    try std.testing.expectEqual(@as(usize, 2), trunk.sites.?.len);
    try std.testing.expectEqualStrings("wo_b", trunk.sites.?[1]);
    try std.testing.expectEqual(@as(?u32, 20), trunk.layers);
    try std.testing.expectEqualStrings("hint8-rf-retrofit/1", trunk.convert.?);

    const ple = cfg.ple_ngram_quant.?;
    try std.testing.expectEqualStrings("L4G16-B128F", ple.format.?);
    try std.testing.expectEqual(@as(?u32, 128), ple.row_width);
    try std.testing.expectEqual(@as(?u32, 72), ple.row_bytes);
    try std.testing.expectEqualStrings("HINT4_LUT_G16", ple.lut.?);
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", ple.lut_sha256.?);
    try std.testing.expectEqual(@as(?u64, 100), ple.rows);
    try std.testing.expectEqual(@as(?u32, 2), ple.shards);

    const table = cfg.ple_ngram_table.?;
    try std.testing.expectEqualStrings("example/ple", table.repo.?);
    try std.testing.expectEqualStrings("ple", table.dir.?);
    try std.testing.expectEqualStrings("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", table.sha256.?);

    // Malformed known field: bad lut_sha256 digest.
    try std.testing.expectError(
        config_json.Error.InvalidConfig,
        config_json.Config.parse(alloc, "{\"ple_ngram_quant\":{\"lut_sha256\":\"zz\"}}"),
    );
    // Layers may also be a list on hint8_trunk.
    var cfg2 = try config_json.Config.parse(alloc, "{\"hint8_trunk\":{\"layers\":[0,1,2]}}");
    defer cfg2.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, cfg2.hint8_trunk.?.layers_list.?);
}

test "manifest: per-tensor override manifests validate fields and reject unknown keys" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "version": 1,
        \\  "format": "I8-H256-B256F",
        \\  "pack_name": "example-pack",
        \\  "tensors": {
        \\    "model.layers.0.mlp.down_proj.weight": {
        \\      "format": "L4G16-H256-B256F",
        \\      "group_size": 16,
        \\      "block_size": 256,
        \\      "scale_dtype": "f32",
        \\      "orientation": "col_major_nn",
        \\      "storage": "split_tensors",
        \\      "transform": "fwht_256",
        \\      "zero_point": "symmetric",
        \\      "pack_order": "interleaved8",
        \\      "rate_x8": 35,
        \\      "precision_sensitive": true,
        \\      "version": 1,
        \\      "source_version": 2,
        \\      "scales": "model.layers.0.mlp.down_proj.scales",
        \\      "biases_or_zeros": "model.layers.0.mlp.down_proj.qzeros",
        \\      "super_scales": "model.layers.0.mlp.down_proj.super",
        \\      "g_idx": "model.layers.0.mlp.down_proj.g_idx",
        \\      "quant_map": "model.layers.0.mlp.down_proj.lut"
        \\    },
        \\    "lm_head.weight": {"format": "BF16", "storage": "raw_dense"}
        \\  }
        \\}
    ;
    var parsed = try manifest.parseOverrides(alloc, json);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(u32, 1), parsed.version);
    try std.testing.expectEqual(@as(usize, 2), parsed.tensors.len);

    const t = parsed.get("model.layers.0.mlp.down_proj.weight").?;
    try std.testing.expectEqualStrings("L4G16-H256-B256F", t.format);
    try std.testing.expectEqual(@as(?u32, 16), t.group_size);
    try std.testing.expectEqual(@as(?u32, 256), t.block_size);
    try std.testing.expectEqual(@as(?manifest.ScaleDType, .f32), t.scale_dtype);
    try std.testing.expectEqual(@as(?manifest.Orientation, .col_major_nn), t.orientation);
    try std.testing.expectEqual(manifest.StorageLayout.split_tensors, t.storage.?);
    try std.testing.expectEqual(manifest.TransformKind.fwht_256, t.transform.?);
    try std.testing.expectEqual(manifest.ZeroPointKind.symmetric, t.zero_point.?);
    try std.testing.expectEqual(manifest.PackOrder.interleaved8, t.pack_order.?);
    try std.testing.expectEqual(@as(?u8, 35), t.rate_x8);
    try std.testing.expectEqual(@as(?bool, true), t.precision_sensitive);
    try std.testing.expectEqual(@as(?u32, 1), t.version);
    try std.testing.expectEqual(@as(?u32, 2), t.source_version);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj.scales", t.scales.?);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj.qzeros", t.biases_or_zeros.?);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj.super", t.super_scales.?);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj.g_idx", t.g_idx.?);
    try std.testing.expectEqualStrings("model.layers.0.mlp.down_proj.lut", t.quant_map.?);

    const head = parsed.get("lm_head.weight").?;
    try std.testing.expectEqualStrings("BF16", head.format);
    try std.testing.expectEqual(manifest.StorageLayout.raw_dense, head.storage.?);
    try std.testing.expectEqual(@as(?u32, null), head.group_size);
    try std.testing.expectEqual(@as(?u32, null), head.block_size);
    try std.testing.expectEqual(@as(?manifest.ScaleDType, null), head.scale_dtype);
    try std.testing.expectEqual(@as(?manifest.Orientation, null), head.orientation);
    try std.testing.expectEqual(@as(?bool, null), head.precision_sensitive);
    try std.testing.expectEqual(@as(?u8, null), head.rate_x8);

    // A bare tensor map (no envelope) also parses.
    var bare = try manifest.parseOverrides(alloc,
        \\{"embed_tokens.weight":{"format":"BF16","orientation":"nt"}}
    );
    defer bare.deinit();
    try std.testing.expectEqual(@as(usize, 1), bare.tensors.len);
    try std.testing.expectEqual(@as(?manifest.Orientation, .row_major_nt), bare.get("embed_tokens.weight").?.orientation);

    // Unknown fields, missing format, and bad enum values are rejected.
    const bad_cases = [_]struct { json: []const u8, err: manifest.Error }{
        .{ .json = "{\"tensors\":{\"a\":{\"format\":\"BF16\",\"mystery\":1}}}", .err = manifest.Error.UnknownField },
        .{ .json = "{\"tensors\":{\"a\":{\"group_size\":64}}}", .err = manifest.Error.InvalidFormat },
        .{ .json = "{\"tensors\":{\"a\":{\"format\":\"BF16\",\"orientation\":\"diagonal\"}}}", .err = manifest.Error.InvalidOrientation },
        .{ .json = "{\"tensors\":{\"a\":{\"format\":\"BF16\",\"scale_dtype\":\"int3\"}}}", .err = manifest.Error.InvalidScaleDType },
        .{ .json = "{\"tensors\":{\"a\":{\"format\":\"BF16\",\"group_size\":-1}}}", .err = manifest.Error.InvalidGroupSize },
    };
    for (bad_cases) |case| {
        try std.testing.expectError(case.err, manifest.parseOverrides(alloc, case.json));
    }
}

test "manifest: ple_ngram_table.json descriptor parses and validates digests" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "repo": "example/ple-ngram",
        \\  "rows": 200,
        \\  "shards": 2,
        \\  "total_size": 14400,
        \\  "format": {"format": "L4G16-B128F", "row_width": 128, "row_bytes": 72, "lut": "HINT4_LUT_G16", "lut_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "rotation": "none"},
        \\  "files_sha256": {
        \\    "table-00001.safetensors": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        \\    "table-00002.safetensors": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
        \\  }
        \\}
    ;
    var parsed = try manifest.parsePleNgramTable(alloc, json);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("example/ple-ngram", parsed.repo.?);
    try std.testing.expectEqual(@as(?u64, 200), parsed.rows);
    try std.testing.expectEqual(@as(?u32, 2), parsed.shards);
    try std.testing.expectEqual(@as(?u64, 14400), parsed.total_size);
    try std.testing.expectEqualStrings("L4G16-B128F", parsed.format.format.?);
    try std.testing.expectEqual(@as(?u32, 72), parsed.format.row_bytes);
    try std.testing.expectEqual(@as(usize, 2), parsed.files_sha256.len);
    try std.testing.expectEqualStrings(
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        parsed.digestFor("table-00002.safetensors").?,
    );
    try std.testing.expect(parsed.digestFor("missing.safetensors") == null);

    try std.testing.expectError(
        manifest.Error.InvalidDigest,
        manifest.parsePleNgramTable(alloc, "{\"files_sha256\":{\"a\":\"not-hex\"}}"),
    );
    try std.testing.expectError(
        manifest.Error.UnknownField,
        manifest.parsePleNgramTable(alloc, "{\"files_sha256\":{},\"surprise\":1}"),
    );
}

test "safetensors_meta (#395): single-owner constants and exhaustive DTypeTag literal table" {
    try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), safetensors_meta.MAX_HEADER_BYTES);
    try std.testing.expectEqual(@as(usize, 8), safetensors_meta.MAX_DIMS);
    try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), safetensors_meta.MAX_INDEX_BYTES);
    try std.testing.expectEqualStrings("model.safetensors.index.json", safetensors_meta.INDEX_FILENAME);
    try std.testing.expectEqualStrings("model.safetensors", safetensors_meta.SINGLE_MODEL_FILENAME);

    const expected_tags = [_]struct { tag: safetensors_meta.DTypeTag, name: []const u8, bytes: usize }{
        .{ .tag = .bool_, .name = "BOOL", .bytes = 1 },
        .{ .tag = .uint8, .name = "U8", .bytes = 1 },
        .{ .tag = .int8, .name = "I8", .bytes = 1 },
        .{ .tag = .uint16, .name = "U16", .bytes = 2 },
        .{ .tag = .int16, .name = "I16", .bytes = 2 },
        .{ .tag = .float16, .name = "F16", .bytes = 2 },
        .{ .tag = .bfloat16, .name = "BF16", .bytes = 2 },
        .{ .tag = .f8_e4m3, .name = "F8_E4M3", .bytes = 1 },
        .{ .tag = .f8_e5m2, .name = "F8_E5M2", .bytes = 1 },
        .{ .tag = .f8_e8m0, .name = "F8_E8M0", .bytes = 1 },
        .{ .tag = .uint32, .name = "U32", .bytes = 4 },
        .{ .tag = .int32, .name = "I32", .bytes = 4 },
        .{ .tag = .float32, .name = "F32", .bytes = 4 },
        .{ .tag = .uint64, .name = "U64", .bytes = 8 },
        .{ .tag = .int64, .name = "I64", .bytes = 8 },
        .{ .tag = .float64, .name = "F64", .bytes = 8 },
        .{ .tag = .complex64, .name = "C64", .bytes = 8 },
    };
    try std.testing.expectEqual(std.enums.values(safetensors_meta.DTypeTag).len, expected_tags.len);

    for (std.enums.values(safetensors_meta.DTypeTag)) |tag| {
        var matched = false;
        for (expected_tags) |row| {
            if (row.tag == tag) {
                try std.testing.expectEqualStrings(row.name, tag.name());
                try std.testing.expectEqual(row.bytes, tag.byteSize());
                try std.testing.expectEqual(@as(?safetensors_meta.DTypeTag, tag), safetensors_meta.DTypeTag.parse(row.name));
                matched = true;
                break;
            }
        }
        try std.testing.expect(matched);
    }
    try std.testing.expect(safetensors_meta.DTypeTag.parse("") == null);
    try std.testing.expect(safetensors_meta.DTypeTag.parse("bf16") == null);
}

test "safetensors_meta: parseHeaderMax enforces custom header bound and rejects malformed headers" {
    const alloc = std.testing.allocator;
    // Truncated (< 8 bytes)
    try std.testing.expectError(safetensors_meta.Error.InvalidHeader, safetensors_meta.parseHeaderMax(alloc, "short", 64));
    // Zero-length header
    const zero_hdr = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expectError(safetensors_meta.Error.InvalidHeader, safetensors_meta.parseHeaderMax(alloc, &zero_hdr, 64));
    // Header exceeding caller-supplied max_header_bytes
    var valid_buf: [16]u8 = undefined;
    std.mem.writeInt(u64, valid_buf[0..8], 2, .little);
    @memcpy(valid_buf[8..10], "{}");
    try std.testing.expectError(safetensors_meta.Error.InvalidHeader, safetensors_meta.parseHeaderMax(alloc, valid_buf[0..10], 1));
    // Valid within bound
    var hdr = try safetensors_meta.parseHeaderMax(alloc, valid_buf[0..10], 2);
    defer hdr.deinit();
    try std.testing.expectEqual(@as(usize, 0), hdr.tensors.len);
}
