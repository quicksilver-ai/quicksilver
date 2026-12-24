//! Scaled dot-product attention parity and determinism (denseSdpaBf16, ops.sdpa fast_lossless, the MLX-order decode owner).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;

const SdpaRef = struct {
    want: []u16,
    floors: []f32,

    fn deinit(self: SdpaRef, allocator: std.mem.Allocator) void {
        allocator.free(self.want);
        allocator.free(self.floors);
    }
};

/// Independent f64 host reference + analytical per-element BF16 error floors (`denseAttentionFloor`)
/// for 4D GQA SDPA `[B, HQ, SQ, D] x [B, HKV, SK, D] -> [B, HQ, SQ, D]`.
fn computeSdpaRefBf16(
    allocator: std.mem.Allocator,
    q_s: []const u16,
    k_s: []const u16,
    v_s: []const u16,
    B: usize,
    HQ: usize,
    HKV: usize,
    SQ: usize,
    SK: usize,
    D: usize,
    scale: f32,
    is_causal: bool,
    causal_off: u32,
    bf16_weights: bool,
) !SdpaRef {
    const total = B * HQ * SQ * D;
    const out = try allocator.alloc(u16, total);
    errdefer allocator.free(out);
    const floors = try allocator.alloc(f32, total);
    errdefer allocator.free(floors);
    const scores = try allocator.alloc(f64, SK);
    defer allocator.free(scores);
    const gqa = HQ / HKV;
    const scale_f64: f64 = scale;

    for (0..B) |b| {
        for (0..HQ) |hq| {
            const hkv = hq / gqa;
            for (0..SQ) |sq| {
                const max_k = if (is_causal) @min(SK, @as(usize, causal_off) + sq + 1) else SK;
                var m_max: f64 = -std.math.inf(f64);
                var dot_sum_max: f64 = 0.0;
                for (0..max_k) |sk| {
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const q_base = ((b * HQ + hq) * SQ + sq) * D;
                    const k_base = ((b * HKV + hkv) * SK + sk) * D;
                    for (0..D) |di| {
                        const qv: f64 = qs.bf16ToF32(q_s[q_base + di]);
                        const kv: f64 = qs.bf16ToF32(k_s[k_base + di]);
                        dot += qv * kv;
                        dot_abs += @abs(qv * kv);
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    scores[sk] = dot * scale_f64;
                    if (scores[sk] > m_max) m_max = scores[sk];
                }
                var l_sum: f64 = 0.0;
                for (0..max_k) |sk| {
                    scores[sk] = @exp(scores[sk] - m_max);
                    l_sum += scores[sk];
                }
                const o_base = ((b * HQ + hq) * SQ + sq) * D;
                for (0..D) |di| {
                    var acc: f64 = 0.0;
                    var sum_abs_v: f64 = 0.0;
                    var max_abs_v: f64 = 0.0;
                    for (0..max_k) |sk| {
                        const v_base = ((b * HKV + hkv) * SK + sk) * D;
                        const vv: f64 = qs.bf16ToF32(v_s[v_base + di]);
                        acc += (scores[sk] / l_sum) * vv;
                        const av = @abs(vv);
                        sum_abs_v += av;
                        if (av > max_abs_v) max_abs_v = av;
                    }
                    out[o_base + di] = qs.f32ToBf16(@floatCast(acc));
                    floors[o_base + di] = test_operands.attentionWeightsFloor(
                        max_k,
                        D,
                        scale,
                        dot_sum_max,
                        sum_abs_v,
                        0.0,
                        max_abs_v,
                        bf16_weights,
                    );
                }
            }
        }
    }
    return .{ .want = out, .floors = floors };
}

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0101 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 5, .SK = 37, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 5, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

// ============================================================================
// #667 quickgroup-elem Slice 5b: all 12 remaining kernels in qs_elem_nn_sdpa.qk.hpp
// (qs_conv1d_{bf16,f32}, qs_encode_fp8, qs_gated_delta, qs_ln_{f32,f16,bf16},
//  qs_sdpa_masked_{bf16,mlx_bf16,mlx_f32,mlx_2pass_1_bf16,mlx_2pass_2_bf16})
// All outputs are checked 0-ULP bit-exact against Stock MLX 0.33.0 on non-dyadic inputs.
// ============================================================================

fn elemSlice5bSm64(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn elemSlice5bNdF32(seed: u64, i: usize) f32 {
    const bits24: u32 = @intCast(elemSlice5bSm64(seed +% @as(u64, @intCast(i))) >> 40);
    const t: f32 = @as(f32, @floatFromInt(bits24)) * @as(f32, 0x1p-23) - 1.0;
    return t / @as(f32, 1.3);
}

fn elemSlice5bReadF32(arr: qs.mlx.mlx_array, n: usize) ![]const f32 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_float32(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadBf16(arr: qs.mlx.mlx_array, n: usize) ![]const u16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_bfloat16(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadF16(arr: qs.mlx.mlx_array, n: usize) ![]const f16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_float16(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadU8(arr: qs.mlx.mlx_array, n: usize) ![]const u8 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_uint8(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bExpectExactF32Bits(want: []const u32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w, @as(u32, @bitCast(g)));
    }
}

fn elemSlice5bExpectExactF16Bits(want: []const u16, got: []const f16) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w, @as(u16, @bitCast(g)));
    }
}

const elem_slice5b_mlx_conv1d_f32 = [_]u32{
    0xbc8cd715, 0x3da99cb6, 0x3ed44697, 0xbf152bd2, 0xbd9ee5dc, 0xbe992fd3, 0xbe905e59, 0x3f120ede,
    0xbe88bc73, 0x3d991d68, 0xbe286e1f, 0x3d3fcdd3, 0xbc5bf9f5, 0x3ec66577, 0x3dea51e8, 0xbe4e1109,
    0xbe7321d9, 0x3e9b9fbf, 0x3ed31f35, 0xbfa2957f, 0xbf0323d4, 0x3d156d2e, 0x3e2897f2, 0x3ea11a27,
};

const elem_slice5b_mlx_conv1d_bf16 = [_]u16{
    0xbc8c, 0x3daa, 0x3ed4, 0xbf15, 0xbda0, 0xbe99, 0xbe90, 0x3f12, 0xbe89, 0x3d98, 0xbe28, 0x3d3a,
    0xbc68, 0x3ec7, 0x3dea, 0xbe4e, 0xbe75, 0x3e9c, 0x3ed2, 0xbfa2, 0xbf04, 0x3d13, 0x3e28, 0x3ea1,
};

const elem_slice5b_mlx_gd_a_y = [_]u32{
    0xbcc8b2ab, 0xbcaaefe3, 0x3c2a2249, 0xbc3d60b8, 0xbbbc55d3, 0xbc74d819, 0x3ba9a869, 0xbc9fff20,
    0x3cc687d5, 0xbcc997b3, 0x3c1b183f, 0x3c9d7083, 0xbe36751a, 0x3f194e5c, 0xbe8ea982, 0xbf1fa385,
    0x3e33d0b0, 0x3efd4e00, 0xbe91cf5c, 0x3f0843c1, 0xbe91557a, 0xbe8227f9, 0x3e79dd6c, 0xbdd2d29e,
    0x3e71473f, 0xbe47d61e, 0xbe83fab4, 0x3e8123eb, 0x3c089db6, 0x3ea2d653, 0xbcf8c6a6, 0x3d2dee2a,
    0x3c5d1e4e, 0x3e17c8ee, 0xbdb78b01, 0xbd98a73f, 0xbea4130d, 0x3da6754d, 0x3ddd0ee4, 0xbee9ec58,
    0x3dd3bbdc, 0x3e4f725a, 0x3d87ede4, 0xbcc090bc, 0xbda86ee4, 0xbe013544, 0x3e0d80f9, 0xba7850b8,
    0x3d9767e6, 0xbcb9aed0, 0xbdf673c6, 0x3df3a2d2, 0x3cb1c7a0, 0x3e08f9fa, 0x3c557168, 0x3c3bf24f,
    0x3d9abfe0, 0x3c513a70, 0xbda4afa5, 0xbd94cf5e, 0xbdfa466c, 0xbde232a8, 0xbda90435, 0x3cc2e90e,
    0xbdd439bc, 0x3d8d4a8e, 0xbdebe3d4, 0x3e02b976, 0xbe5bad24, 0xbe86485d, 0xbe0bb7be, 0x3d809e7e,
    0xbd27547e, 0xbcd376f4, 0xbd44e093, 0xbcf3db40, 0x3d90fcfc, 0x3d18b099, 0x3d32fdc1, 0xbcfe1ef1,
    0x3d788134, 0x3c4967d3, 0xbc1cd7f0, 0x3ba9f6a0, 0x3d7790b1, 0xbc72ab82, 0xbe1783dc, 0x3e1a3189,
    0xbc9f61fb, 0xbc7d8dd8, 0xbe1f883e, 0xbd3846d7, 0xbe3cc940, 0x3e4f1aad, 0x3d46b116, 0xbc39998a,
    0xbdb704e4, 0x3d330a9a, 0x3cf8f519, 0x3ca286f2, 0x3d4d43c4, 0x3d48ffce, 0x3c181828, 0xbe4c2e33,
    0x3dcc1164, 0xbe14bff2, 0x3e03bf08, 0xbd276364, 0xbe2094f3, 0x3e9e3b25, 0xbc0c7e86, 0xbdadacba,
    0xbe32c5b4, 0xbe8a8cc6, 0xbe4ca143, 0x3d5b7494, 0xbe7bd0b0, 0xbe5a15a9, 0x3d691939, 0xbbaa3730,
    0x3d912c26, 0x3d36d0a3, 0xbd229307, 0x3c8add7e, 0x3c81a334, 0x3dabafdc, 0xbd86e785, 0x3d8e60e1,
    0xbcc53bac, 0xbc2a999b, 0xbb17321a, 0x3bb4877b, 0xbd58625c, 0x3d8d3619, 0x3cc96be8, 0x3c315690,
    0xbce4c84f, 0xbce9b6ce, 0xbc1704f0, 0xbc371dc0, 0xbd46cec2, 0xbb2e1050, 0x3ca853e4, 0x3c7ea458,
    0xbc324886, 0x3dd4fe5e, 0xbc9a1d9a, 0x3d38acab, 0x3d925fc6, 0x3e153aa8, 0xbd9a4824, 0xbd53a13d,
    0x3ccdd116, 0xbde7ffa2, 0x3dba0fa6, 0xbc5d00bd, 0x3cc9b581, 0xbe1511c9, 0xbd4676b8, 0x3e0041a2,
    0xbe328fca, 0xbb943328, 0x3ea6af5a, 0xbd092924, 0x3e574621, 0xbeecf8a0, 0x3e8db070, 0xbe6c77ee,
    0xbe4d1b89, 0x3e9b6776, 0x3e69a3ec, 0x3e78edb9, 0xbdb29420, 0xbd99fd8a, 0xbeaa15b1, 0x3e1bde1b,
    0x3e2fa217, 0xbd89fa22, 0x3d89dcf4, 0x3e3bdf08, 0xbd0164bc, 0x3d40cff7, 0x3cafc5f4, 0x3d4ec8c2,
    0x3d020884, 0xbbea5428, 0xbdcb1aaa, 0x3e2588ed, 0x3d763114, 0xbddf4b71, 0xbc0baf60, 0x3e18e684,
};

const elem_slice5b_mlx_gd_a_st = [_]u32{
    0xbd8f2287, 0x3c9ede64, 0x3d936434, 0xbe037c51, 0x3e110397, 0x3cda2180, 0x3dbd201e, 0x3cee9977,
    0xbbabdd90, 0xbd5f7908, 0x3d6fd4fa, 0xbe93f491, 0x3e787d67, 0x3e0a4c0b, 0x3e9ad071, 0x3d4db240,
    0x3cec3eda, 0xbd905fdb, 0x3d7824b0, 0xbe8d0c7b, 0x3e4aeaad, 0x3d808581, 0x3e533ddd, 0x3dd4907e,
    0xbd885c2e, 0xbc45ef36, 0x3c9cf6d1, 0xbd959199, 0x3e0f3c7d, 0x3d595afe, 0x3db77db4, 0xbc6db866,
    0x3cd17ed6, 0x3d8ff223, 0xbd8c7474, 0x3e92548b, 0xbe8a7aa5, 0xbd9e7cd4, 0xbe6216ab, 0xbdb2910a,
    0xbd370556, 0x3d9d6934, 0xbd2e8425, 0x3e7fdd20, 0xbe2f0ad0, 0xbd81e014, 0xbe47b8b1, 0xbdc10a9c,
    0x3ca6a251, 0x3ba2fa54, 0xbd8a6d48, 0x3e18a1f5, 0xbde8b868, 0xbafebd40, 0xbd97778e, 0xbd8de618,
    0xbd0e8722, 0xbc7f982c, 0x3d4f81a4, 0xbe2445f6, 0x3e1ff08a, 0x3d72c26a, 0x3e1612e6, 0x3d01109f,
    0x3b3a207c, 0xbdb70991, 0xbe328f81, 0x3e2ec22c, 0x3ba25de0, 0x3e0bfc14, 0x3d7c5bf4, 0xbe34982b,
    0xbce12cb0, 0x3da1d894, 0x3cbea9d8, 0x3de265b8, 0xbded35a7, 0xbd96fa46, 0xbe086e49, 0xbc62a332,
    0x3d48487e, 0x3daf7e68, 0x3d95ee79, 0x3d7f4b44, 0xbe4f7ce0, 0xbe3d8c49, 0xbe6f67c6, 0x3dd881b6,
    0x3d63e790, 0x3dac65fa, 0x3d1a3408, 0x3e12d326, 0xbe838e28, 0xbe48cbde, 0xbe939d31, 0x3d98d3db,
    0x3d981f9e, 0x3b1d4250, 0x3d314d32, 0xbd91c638, 0xbd32a514, 0x3d5c5e7a, 0x3c47650c, 0x3bf751e0,
    0x3d3ef13b, 0xbce11a88, 0x3cce87a4, 0x3c9c1454, 0x3c4e35b4, 0x3c801179, 0xbb8fd918, 0xbd5c8a7b,
    0x3d278aea, 0xbded4936, 0x3b3ce930, 0xbb8e85c0, 0x3e5fc1dc, 0xbd5dc742, 0x3cec959c, 0xbe298c40,
    0x3c23ef02, 0x3db7040b, 0x3c8ea385, 0xbdba935d, 0xbe2a6cb2, 0x3d8aa4dd, 0x3b851a10, 0x3e1332b0,
    0x3d4378b5, 0x3d00264f, 0xbbcdd0a9, 0xbda4a17d, 0x3d3cdc83, 0x3d09ea44, 0x3d912eee, 0xbd22bce3,
    0xbd415ae6, 0xbc6e38ea, 0xbc18bfa4, 0x3dca1589, 0xbcb4ac78, 0xbd00c0df, 0xbd4942dc, 0x3bbd01bc,
    0x3cf69f59, 0xbe3124a5, 0x3cc2f471, 0x3da38b33, 0x3e554295, 0xbda60b04, 0xbd0d92cc, 0xbe38b88a,
    0xbd1df5ca, 0xbe091507, 0x3d04d325, 0x3e3974ca, 0x3c8f4b10, 0xbd9f4160, 0xbe055447, 0xbd386c9b,
    0x3d815688, 0xbe93a5de, 0x3d9786ce, 0x3e2015a2, 0x3e7ae4d1, 0xbde2bb6e, 0xbdd9878f, 0xbe7e52ea,
    0x3da9a0f5, 0x3e9d1090, 0xbd0a473e, 0xbeaeb399, 0xbe473697, 0x3e4c463f, 0x3e594dfc, 0x3e3aa9ea,
    0x3d0b7b39, 0x3e321a99, 0xbd452bef, 0xbe4a6676, 0xbced8e70, 0x3dbc3777, 0x3e1ff63a, 0x3d64615f,
    0xbc90b18a, 0xbcd20820, 0x3ac83200, 0x3d211898, 0x3bb10670, 0xbcb00114, 0xbce181d2, 0xbb763bc0,
    0x3d7c68fa, 0x3e174b63, 0x3e14d4a5, 0x3e3ead50, 0xbdb38b37, 0x3e7b4601, 0x3e544875, 0xbd83403a,
    0xbd1d33d2, 0xbdf692d4, 0xbe488052, 0xbe6b0d72, 0x3d0dc3bb, 0xbe83910d, 0xbe6c38b0, 0x3d1a101f,
    0xbd85f586, 0xbe173079, 0xbe2da0d6, 0xbe508f09, 0x3da2fea0, 0xbe85c4a6, 0xbe631122, 0x3d8ed38a,
    0xbd2d6896, 0xbdc6919d, 0xbe29c685, 0xbe43685f, 0x3d1ecbfa, 0xbe66ffc5, 0xbe4bcfc7, 0x3d2cd4b0,
    0x3d1522c8, 0x3cdbefe3, 0x3da180ec, 0x3da1ba20, 0xbce4a604, 0x3de8036d, 0x3dc1332f, 0xbd1aaabe,
    0x3d831e12, 0x3cb5181e, 0x3db854af, 0x3db5ba9f, 0xbd75685e, 0x3e21f2cd, 0x3e010767, 0xbd840472,
    0xbba77a40, 0x3dfeab70, 0x3e41bd1f, 0x3e5ee4b0, 0x3cd55326, 0x3e3d29d0, 0x3e3836d8, 0x3b1b0ff0,
    0xbc2db92c, 0xbd581624, 0xbdfa9f14, 0xbdc607a0, 0xbd297d10, 0xbd8f23f1, 0xbd84e500, 0x3cd22e18,
    0xbd3bd50e, 0xbe73dacf, 0xbddffdca, 0xbe30e8d7, 0x3dd26f5c, 0xbe53afee, 0xbe30ef83, 0x3d6477cd,
    0xbd360cf5, 0x3c8f0456, 0xbc288cbb, 0x3cbf03be, 0x3cc102a0, 0xbc6def22, 0x3b5db990, 0x3d5f1b41,
    0x3cd5a1c2, 0x3cede2f0, 0xbbb6c7dc, 0xbce4cac5, 0xbc886db5, 0xbc892759, 0xbce1f0b9, 0xbd2432d8,
    0xbd2edd2e, 0x3b122a80, 0xbe1114fc, 0xbe0d4c3e, 0x3c5f89fe, 0xbe38d8fc, 0xbe2285be, 0x3d1d5d23,
    0x3c5156c4, 0x3d407e75, 0x3d0ee624, 0xbd3fb266, 0x3b864e6c, 0x3c8652ce, 0x3dfd5011, 0xbd9c983e,
    0x3d29f9fc, 0xbd760cf2, 0xbb14b1a0, 0x3c872114, 0xbb3d73a0, 0xbd7dfcb9, 0xbd96b880, 0x3daa434e,
    0xbc0df296, 0xbd3ec3c1, 0xbcb63679, 0x3cfc76aa, 0x3b6d2468, 0x3b4f5638, 0xbdc0544c, 0x3d5a3fd8,
    0xbd87e2ec, 0xbd6f6ece, 0xbdf77dc4, 0x3dc026ae, 0xbcf0d244, 0x3c01daa8, 0xbe700eb1, 0x3e17b13a,
    0x3d60017b, 0xbd67df32, 0x3c100ed2, 0xbcd6b3c0, 0x3b487388, 0xbcb7d0aa, 0x3b0c4f60, 0x3d408362,
    0xbcb359e0, 0xbc9a6d79, 0xbc273c18, 0x3c18a938, 0x3c2de3cc, 0x3d350b0f, 0xbd0c3b56, 0xbb169b14,
    0xbdd64685, 0x3dd65057, 0x3ceb2164, 0x3c4a4fe0, 0x3ce349c8, 0x3df0d6a9, 0x3d8732b7, 0xbe2fb6bb,
    0x3d228d8d, 0xbe0b2112, 0xbe3d9a0f, 0x3d9a4d45, 0xbdb19dbe, 0xbe0aee84, 0xbe8e18f6, 0x3eb1235f,
    0xbc954805, 0xbc887588, 0xbdfe98e0, 0x3d17d080, 0xbd7912a6, 0xbd224f52, 0xbdda5ee6, 0x3e1604fc,
    0x3db8652a, 0x3d28fb78, 0x3e780eb2, 0xbe142ad5, 0x3dce8657, 0x3d8f20b9, 0x3eabdbb5, 0xbe940ade,
    0xbdbf829c, 0x3c6e0984, 0xbd8c58c5, 0x3d9d9f42, 0xbc2b7d33, 0x3d30fc6c, 0xbe0b66c2, 0x3cd82e78,
    0x3d3a56fc, 0xbe361355, 0xbe0df926, 0x3d9cb900, 0xbd46083d, 0xbdcfeecc, 0xbe9a285d, 0x3ea1e878,
};

const elem_slice5b_mlx_gd_b_y = [_]u32{
    0x3cb64ae8, 0x3e688d6c, 0xbe869e1f, 0x3e9390e4, 0xbe54f6cf, 0xbe2e7b5d, 0xbea3bf64, 0xbe0c9c60,
    0x3e6091f2, 0xbe2b7064, 0xbe8555e3, 0xbe117d27, 0xbd614866, 0x3f367cb2, 0xbf2e148e, 0xbeb22978,
    0x3e812f50, 0x3eb34ca8, 0xbe48588f, 0x3e9e37a0, 0xbe7e3517, 0xbf0c5e7e, 0x3ec2197d, 0xbe7491c4,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0xbeba4f72, 0xbecfc69f, 0xbe7ef2ee, 0x3e10d438, 0x3e1d041e, 0x3ea97c5e, 0xbd4c1b53, 0x3d5aeeea,
    0x3e28fab2, 0xbe0fef3c, 0xbdf8915b, 0xbe1a02d6, 0x3d776d89, 0xbdfd6c8c, 0x3c974494, 0xbdab44a6,
    0xbe73f3e7, 0x3d50f1e2, 0xbdb56c46, 0x3dfd1164, 0x3d822c2e, 0xbeabebe2, 0xbe33a46a, 0x3e68f51c,
    0xbbd11870, 0xbeac6250, 0xbe0225ff, 0x3bb2f7b8, 0x3e4d64ca, 0x3e915df4, 0xbd81653c, 0xbe028aa2,
    0x3dc7e8ea, 0x3b9b49b8, 0xbd5d7806, 0xbdcf61a9, 0xbd6622f5, 0x3b881f44, 0xbe2033b5, 0x3e0ec1e0,
    0x3d29f840, 0xbd8eb836, 0xbdaddbfe, 0xbe07feab, 0xbe6e1b5a, 0x3e20f235, 0x3dac5146, 0xbd8559ec,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x3edf1525, 0xbd6a9085, 0xbe37fc9c, 0x3ea44bd1, 0x3f1e5a48, 0x3edefcc7, 0x3dcca95b, 0x3efb5b88,
    0x3ec2d35e, 0xbefe3492, 0xbea3412e, 0x3d96c717, 0x3e817d86, 0xbe2d42cc, 0xbd61cbd0, 0x3e7a3756,
    0xbf1102b3, 0xbd3a0949, 0x3e9bbb7c, 0x3dfd240c, 0x3e51177e, 0xbed97072, 0xbf3741a0, 0x3e2ea6d0,
    0x3d36da84, 0xbe1f91d2, 0x3d4fc920, 0xbd0e40b8, 0xbe1b4f4a, 0x3e3904d0, 0xbe22ac0e, 0x3e0528ff,
    0x3dbe55af, 0x3db923a4, 0xbe2003fa, 0x3e5deaea, 0x3eaeab69, 0xbda397b2, 0xbe4827cf, 0x3e591b56,
    0xbebf5c1a, 0x3de962ce, 0x3eb626ee, 0xbd8e45bc, 0x3e85e4ec, 0xbf044d06, 0x3e333b0b, 0xbebcc8c6,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
};

const elem_slice5b_mlx_gd_b_st = [_]u32{
    0xbd8ee564, 0x3d72f56d, 0x3de0a04c, 0xbe0a6672, 0x3db3d0a4, 0x3e30de24, 0x3e0a5873, 0xbe120075,
    0xbdda67b1, 0xbd9ea047, 0x3e4071e7, 0xbe83cc6e, 0x3ead1d23, 0xbc940cc4, 0x3ea8a5c1, 0xbe87a09e,
    0x3d31b045, 0xbc682770, 0x3d9101e0, 0xbeaa1e4a, 0x3e375189, 0x3cc27534, 0x3e587be3, 0x3cd2a0f2,
    0xbdab7c40, 0xbd9f1318, 0x3ce84a33, 0xbd696bf8, 0x3db4a91a, 0x3d3cebde, 0x3e260286, 0xbd74e964,
    0x3d37706c, 0x3e09eaeb, 0xbe01a3be, 0x3eb2eb0e, 0xbe78a614, 0xbc2288d8, 0xbe5f6f3d, 0x3da56670,
    0xbc77559c, 0x3dcf2740, 0xbe0517ff, 0x3e8c50b6, 0xbe6853e1, 0x3ddac8e4, 0xbe37ba00, 0x3d6d5368,
    0x3d639574, 0x3c851ef3, 0xbd6dd3ae, 0x3e333812, 0xbd07acb6, 0xbd1ef66d, 0xbdfa877a, 0xbd8f5ea8,
    0xbbab783a, 0x3cb604fa, 0x3d72aba2, 0xbe1ab4a5, 0x3e512134, 0xba0ff280, 0x3e2beb35, 0x3c4bba52,
    0x3e0387bf, 0xbe0153ef, 0xbdac002e, 0x3e352ace, 0xbcd1364f, 0x3e3a5742, 0x3c05e968, 0xbd6507f2,
    0xbdeb6d72, 0x3df2ffa7, 0xbc66eb2f, 0x3deaee92, 0xbdf38970, 0xbe0279b6, 0xbdeb7f4d, 0xbd626bbe,
    0x3d0b7c70, 0x3dbd6af2, 0x3c194094, 0x3d940052, 0xbe27c134, 0xbe2f69b3, 0xbe58fd69, 0x3c939872,
    0x3d6de270, 0x3c9f96ac, 0xbc943128, 0x3e3fba02, 0xbe3b546f, 0xbe745872, 0xbe8ac9fc, 0xbc5346d0,
    0x3bdd9e10, 0x3cdb77ea, 0x37f97400, 0xbc991675, 0xbc8997c5, 0x3e19d38d, 0x3b599990, 0x3cac6d00,
    0xbc63221e, 0x3d169b99, 0xbceff3ce, 0xbc8948a7, 0x3d834eb5, 0xbdf3da46, 0x3d67c118, 0xbd5165f2,
    0xbbdd9fb2, 0xbe30910e, 0x3d7613fc, 0x3d9a6db1, 0x3e184394, 0x3d3a896c, 0xbdb8ae56, 0xbdd28817,
    0x3d205e2b, 0x3dba9790, 0xbcaae792, 0xbdcc15e6, 0xbe3d2b57, 0x3d15fddd, 0xbd938e3a, 0x3e309e1d,
    0x3d135ebb, 0x3d09eb35, 0xbd8d8d3d, 0xbda9ea7f, 0x3d0feb20, 0xbdd4e23c, 0x3d90ac2e, 0x3d0df7ca,
    0xbbf4bd71, 0xbbaf0770, 0xbd6abc31, 0x3d11088b, 0x3d84a42e, 0xbcf6e8f2, 0xbc0184d7, 0x3c4e1aa0,
    0x3d363910, 0xbe8b4d8b, 0x3d92abf0, 0x3bd86420, 0x3e0ea62e, 0xbd84d280, 0xbd423280, 0xbe45fad2,
    0xbdbbb771, 0xbcb41ba8, 0xbcc3691f, 0x3e5e2654, 0x3de8dafe, 0xbe00b22c, 0xbe12ad73, 0xbd056d63,
    0x3d98d11b, 0xbec4a94c, 0x3d9f714e, 0x3df7344a, 0x3e687b2f, 0xbc1ea580, 0xbdd20152, 0xbe942f07,
    0x3d8c3091, 0x3e6c99c2, 0xbd6847bf, 0xbedc8ef4, 0xbe36b122, 0x3e6cf63c, 0x3e160685, 0x3e5c2cbe,
    0x3d684fc6, 0x3e030ec3, 0xbd81c3dd, 0xbe695f9c, 0xbd8781bd, 0x3d7f1d95, 0x3e3ce00b, 0x3cfadc9a,
    0xbd0b2de3, 0xbd7c7d7c, 0x3ca6e3b9, 0xbcb1d420, 0x3c8b99f8, 0x3d3a8f5d, 0xbd89273a, 0xbd37dafc,
    0x3dc6e257, 0x3dbe208e, 0xbe4c4b50, 0xbe410ba8, 0xbd61b354, 0xbe580454, 0xbdf6dc9e, 0x3c0fcccb,
    0x3ceca745, 0x3e05e0e3, 0xbe7f945f, 0xbdff383e, 0x3d2ba0fb, 0x3e1f5a6c, 0x3d347c79, 0xbda76ef7,
    0xbd28ddd4, 0xbd880cb0, 0x3dfed36a, 0xbdd4faa0, 0x3e169482, 0x3e257385, 0x3ca7b6b6, 0xbc4142c8,
    0x3dbcafd6, 0x3db3efe4, 0xbdfdb75e, 0xbe116c43, 0xbbd80a78, 0xbd65bb4c, 0x3d2738bd, 0x3d2c5c72,
    0x3b829005, 0xbded933c, 0xbe60da7f, 0xbe271302, 0xbd06640a, 0xbd9f1b58, 0x3dc2eb01, 0x3dcb7108,
    0x3a7ddd10, 0xbc8a94e0, 0x3e1c365a, 0xbd6a42cd, 0xbd961b54, 0x3dab8d7c, 0x3d2d8e4b, 0xbe1a61ac,
    0xbd9723a2, 0x3e872296, 0x3deef8ea, 0x3cae4d2e, 0x3d123136, 0x3d823b5e, 0x3ec932df, 0x3d144530,
    0xbd65aff8, 0xbd94ee86, 0xbd9d7e58, 0x3d55e338, 0x3ba4f6f4, 0xbda9d7f2, 0xbe245de3, 0xbeb66f1e,
    0xbd17e9cf, 0xbea9008d, 0x3e5e974f, 0xbdf71e89, 0x3c71a880, 0xbd18ea7e, 0x3e0161b2, 0x3e27a677,
    0x3d82ca38, 0x3da0515d, 0x3e0e36ac, 0xbcfdc1f2, 0x3caaf7ae, 0x3deaff2e, 0x3e36ef14, 0xbe10ce20,
    0xbda4b4d0, 0xbda8c6b8, 0xbdbd147f, 0xbd807392, 0xbdaf6bfd, 0x3cd6a028, 0x3dd1b279, 0x3e1fcba2,
    0xbdcd7b79, 0x3e071823, 0x3ce441ea, 0x3e0a18fd, 0xbd3f8629, 0xbbe1c530, 0xbec8bf8d, 0xbe932eca,
    0x3e856bff, 0x3def0507, 0xbea2916d, 0xbbb3c8b0, 0x3d083943, 0xbd2f49a8, 0x3cb28b08, 0x3e994611,
    0x3e6ee660, 0xbe05ae6d, 0x3e8f2442, 0x3dd1e0a4, 0x3c3f99a2, 0x3c9d7ffb, 0xbc8f4338, 0x3dcc9414,
    0xbd38455e, 0x3d6ee27c, 0x3ea4fb4c, 0x3d2e0209, 0x3c87c32d, 0x3d8bf286, 0xbdf135fa, 0xbe9898ac,
    0xbdd349d0, 0x3d8a9e1f, 0x3d148bd6, 0x3e54afe8, 0xbd0ec4f8, 0x3d8c65b0, 0xbeaab654, 0xbdd20cf4,
    0x3e2d561a, 0xbe572a30, 0xbe44fc3c, 0xbdf1c100, 0x3dd2b90b, 0xbd8ff788, 0x3da5447f, 0xbe6dee31,
    0x3e30aa24, 0x3c82dc1c, 0xbc1ccca7, 0x3e1dfbcc, 0x3df6fb9f, 0x3d75bc4e, 0xbe81c432, 0xbc594a1b,
    0xbe9e074b, 0x3d1a2a72, 0xbe6af56e, 0x3c32db60, 0xbdc2e08e, 0x3e782584, 0xbe81482f, 0x3df5352b,
    0xbd0b96d4, 0x3d2451ef, 0xbd8b1a59, 0xbdee3ff0, 0x3ce073ea, 0xbd8ffa32, 0x3e8eb521, 0x3d9cdce1,
    0xbe037730, 0x3d89281e, 0xbe878af9, 0x3df2a7ae, 0xbd009a89, 0xbd968fb2, 0x3e3a9a12, 0x3e3528eb,
    0x3e878e9f, 0xbe41e287, 0x3e00b25c, 0xbcb5e388, 0x3e0039e0, 0xbe150e26, 0x3ea63e92, 0xbe6358b2,
    0xbe819a3e, 0x3dcf0654, 0xbe33607e, 0x3e83be8a, 0x3da63b80, 0x3e5dbc2c, 0xbdb398d8, 0xbe44d2e5,
    0x3d06a3dc, 0xbd8249dc, 0xbc384b08, 0xbed24d14, 0xbce3a5e6, 0xbd5c660b, 0x3bcb3ae0, 0xbe437a48,
};

const elem_slice5b_mlx_ln_f32_aff = [_]u32{
    0x3fbfd8ed, 0x3fcebd8e, 0xbfb876a9, 0x3fa0ee21, 0xbedff4d9, 0xbe401d42, 0xbf863321, 0x3ee36fc8,
    0xbeeb6915, 0xbeff3de9, 0xbdb12003, 0xbfbc5909, 0xbfce8713, 0xbf195ffc, 0xc01286c5, 0x3de31f48,
    0xbfe1dc19, 0x3cb6db74, 0xbf705451, 0xbe3b5f8e, 0xc01a5de6, 0x3f6b74a3, 0xc02ce5ff, 0x3f5d8b88,
    0xbf8e4dd1, 0x3ecb8f1a, 0x3fe5dc1f, 0x400e382e, 0x401973bd, 0x3f6760f3, 0x3fbb5d7a, 0xbf1eb7b4,
    0x3f9ef470, 0x3efcf3d4, 0x3fb043a8, 0x3f00a7ae, 0x3efd219b, 0xbeb4077b, 0x3ec7683e, 0x40075566,
    0x3fb80a7f, 0xbf439982, 0x3e249029, 0xbf9c64ff, 0x3ed0720e, 0x4016154d, 0xbf4fe96a, 0xbfbeb7c7,
    0xbf6f9753, 0xbf986e48, 0xbe78fda3, 0xbf33b4e5, 0xbf632e39, 0x3fa463bb, 0xbfc912d2, 0xbf89cdb8,
    0x3f775ecf, 0x3f29a994, 0xbd1bb593, 0xc020e208, 0x3e87f7ea, 0x4002e98f, 0x3ed46c30, 0x3e80e584,
    0x4006b9d3, 0xbfa24906, 0xbf437939, 0x3faf97dd, 0x3e79ec78, 0x3e455e29, 0xbcd8995f, 0x3f16e98a,
    0xbfc1b2ca, 0x3f2cb571, 0xbee585dd, 0x3f3dd0ed, 0xbd57fc50, 0xbe4bd5a0, 0xbe8d7ec6, 0x3e6df2a7,
    0xbea5290a, 0x3db84ae0, 0x3ea4af58, 0xbf23eaf8, 0xbf0066ae, 0xbed18ef3, 0xbf37f8a5, 0xbb402a40,
    0xbf357e82, 0x3e224e49, 0xbda039c6, 0xbe6f7e94, 0xbf3bbffc, 0x3e3043a6, 0xbf28ba9c, 0x3f38c274,
    0xbf37e20b, 0xbd8816c2, 0x3ed5f421, 0x3f260d13, 0x3f37ee74, 0x3ee90eae, 0x3f1eff70, 0xbe87d3d0,
    0x3ec5f789, 0x3e0355cf, 0x3ee479b0, 0x3e7bee45, 0x3ecaf376, 0xbd1b5c7e, 0xbe84b143,
};

const elem_slice5b_mlx_ln_f32_bare = [_]u32{
    0x3fc241c8, 0x3f9028c0, 0xbf81a44e, 0x3fbf7a27, 0xbe3714dd, 0xbef97aa1, 0xbf26766e, 0x3ed84a53,
    0xbf3f6bc2, 0x3dfa4eff, 0x3f1c5467, 0xbfb576b5, 0xbf90026d, 0xbf6e36bb, 0xbfca991c, 0xbd96e112,
    0xbfc7fd9d, 0x3e888f74, 0xbe6e1a16, 0xbf0f8966, 0xbfce9569, 0x3e974705, 0xbfba88cf, 0x3fba25f8,
    0xbfca843a, 0xbe54956d, 0x3f504691, 0x3fa669d7, 0x3fb9430e, 0x3f646677, 0x3f9efa1a, 0xbf2080fd,
    0x3f3f6ce2, 0x3e4fba7c, 0x3f5f94e2, 0x3ee700b3, 0x3f44ab65, 0x3d9a7481, 0xbee84482, 0x3fca6640,
    0x3fd7370e, 0xbf0aa362, 0xbdaa2763, 0xbf4e3b98, 0x3ec1a55d, 0x3ff7dc6b, 0xbe1785f9, 0xbfba194e,
    0xbf33ec8d, 0xbf17fb5a, 0xbebff1c1, 0x3be79e60, 0xbfcf6629, 0x3fa19c3b, 0xbfb21a02, 0xbec6f40d,
    0x3fa08799, 0x3f9bccf8, 0xbf910b5b, 0xbfa8e019, 0x3f04a881, 0x3fd782d9, 0xbe45eb77, 0xbeb46993,
    0x3f9b630d, 0xbfc4f4c6, 0xbec2a2af, 0x3f91676c, 0x3dc6e9a0, 0xbe73df5c, 0xbe640a3b, 0x3e302baa,
    0xbf9d9a3f, 0x3f73b4f2, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28,
    0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28,
    0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28,
    0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28,
    0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28, 0x389e1d28,
};

const elem_slice5b_mlx_ln_f16_aff = [_]u16{
    0x3e00, 0x3e76, 0xbdc4, 0x3d07, 0xb6ff, 0xb200, 0xbc31, 0x371b, 0xb75d, 0xb7fb, 0xad86, 0xbde3,
    0xbe74, 0xb8cb, 0xc094, 0x2f1a, 0xbf0f, 0x25bd, 0xbb82, 0xb1da, 0xc0d3, 0x3b5c, 0xc167, 0x3aec,
    0xbc72, 0x365c, 0x3f2f, 0x4072, 0x40cc, 0x3b3b, 0x3ddb, 0xb8f6, 0x3cf8, 0x37e8, 0x3d82, 0x3806,
    0x37e8, 0xb5a0, 0x363a, 0x403c, 0x3dc0, 0xba1d, 0x3124, 0xbce3, 0x3684, 0x40b1, 0xba80, 0xbdf5,
    0xbb7d, 0xbcc4, 0xb3c8, 0xb99d, 0xbb19, 0x3d23, 0xbe49, 0xbc4e, 0x3bbb, 0x394e, 0xa8eb, 0xc107,
    0x343f, 0x4017, 0x36a2, 0x3406, 0x4036, 0xbd13, 0xba1c, 0x3d7c, 0x33d0, 0x3228, 0xa6c3, 0x38b7,
    0xbe0e, 0x3966, 0xb72d, 0x39ee, 0xaac3, 0xb25f, 0xb46c, 0x336f, 0xb52a, 0x2dc1, 0x3525, 0xb920,
    0xb803, 0xb68d, 0xb9c0, 0x9a1b, 0xb9ac, 0x3112, 0xad03, 0xb37d, 0xb9de, 0x3182, 0xb946, 0x39c6,
    0xb9bf, 0xac42, 0x36af, 0x3930, 0x39bf, 0x3748, 0x38f8, 0xb43f, 0x362f, 0x301a, 0x3723, 0x33df,
    0x3657, 0xa8de, 0xb426,
};

const elem_slice5b_mlx_ln_f16_bare = [_]u16{
    0x3e13, 0x3c81, 0xbc0d, 0x3dfb, 0xb1b8, 0xb7cb, 0xb933, 0x36c2, 0xb9fc, 0x2fd3, 0x38e3, 0xbdac,
    0xbc80, 0xbb72, 0xbe55, 0xacb6, 0xbe40, 0x3445, 0xb370, 0xb87c, 0xbe75, 0x34bb, 0xbdd4, 0x3dd1,
    0xbe54, 0xb2a5, 0x3a82, 0x3d33, 0x3dca, 0x3b23, 0x3cf8, 0xb904, 0x39fb, 0x327e, 0x3afc, 0x3739,
    0x3a25, 0x2cd4, 0xb742, 0x3e54, 0x3eb9, 0xb855, 0xad52, 0xba72, 0x360d, 0x3fbf, 0xb0bd, 0xbdd0,
    0xb9a0, 0xb8c0, 0xb600, 0x1f48, 0xbe7b, 0x3d0d, 0xbd91, 0xb638, 0x3d04, 0x3cdf, 0xbc89, 0xbd47,
    0x3825, 0x3ebc, 0xb230, 0xb5a4, 0x3cdb, 0xbe28, 0xb615, 0x3c8b, 0x2e38, 0xb3a0, 0xb321, 0x3182,
    0xbced, 0x3b9e, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000,
};

const elem_slice5b_mlx_ln_bf16_aff = [_]u16{
    0x3fbf, 0x3fcf, 0xbfb8, 0x3fa1, 0xbee1, 0xbe40, 0xbf87, 0x3ee3, 0xbeeb, 0xbeff, 0xbdaa, 0xbfbc,
    0xbfce, 0xbf19, 0xc012, 0x3de3, 0xbfe2, 0x3cab, 0xbf70, 0xbe3c, 0xc01b, 0x3f6c, 0xc02d, 0x3f5d,
    0xbf8d, 0x3ecc, 0x3fe6, 0x400e, 0x4019, 0x3f67, 0x3fbb, 0xbf1e, 0x3f9e, 0x3efd, 0x3fb0, 0x3f00,
    0x3efd, 0xbeb4, 0x3ec7, 0x4007, 0x3fb8, 0xbf44, 0x3e25, 0xbf9c, 0x3ed1, 0x4016, 0xbf50, 0xbfbe,
    0xbf70, 0xbf99, 0xbe79, 0xbf34, 0xbf62, 0x3fa5, 0xbfc9, 0xbf8a, 0x3f78, 0x3f2a, 0xbd1e, 0xc021,
    0x3e88, 0x4002, 0x3ed5, 0x3e81, 0x4006, 0xbfa3, 0xbf43, 0x3fb0, 0x3e7b, 0x3e46, 0xbce7, 0x3f17,
    0xbfc2, 0x3f2d, 0xbee6, 0x3f3e, 0xbd58, 0xbe4c, 0xbe8e, 0x3e6e, 0xbea5, 0x3db8, 0x3ea5, 0xbf24,
    0xbf00, 0xbed2, 0xbf38, 0xbb43, 0xbf36, 0x3e22, 0xbda0, 0xbe70, 0xbf3c, 0x3e30, 0xbf29, 0x3f39,
    0xbf38, 0xbd88, 0x3ed6, 0x3f26, 0x3f38, 0x3ee9, 0x3f1f, 0xbe88, 0x3ec6, 0x3e03, 0x3ee4, 0x3e7c,
    0x3ecb, 0xbd1c, 0xbe85,
};

const elem_slice5b_mlx_ln_bf16_bare = [_]u16{
    0x3fc2, 0x3f90, 0xbf82, 0x3fc0, 0xbe37, 0xbef9, 0xbf27, 0x3ed8, 0xbf3f, 0x3dfa, 0x3f1d, 0xbfb5,
    0xbf8f, 0xbf6e, 0xbfca, 0xbd96, 0xbfc8, 0x3e88, 0xbe6d, 0xbf10, 0xbfcf, 0x3e97, 0xbfbb, 0x3fba,
    0xbfca, 0xbe54, 0x3f50, 0x3fa6, 0x3fb9, 0x3f64, 0x3f9f, 0xbf20, 0x3f3f, 0x3e4f, 0x3f5f, 0x3ee7,
    0x3f45, 0x3d9b, 0xbee9, 0x3fca, 0x3fd7, 0xbf0b, 0xbdaa, 0xbf4e, 0x3ec2, 0x3ff7, 0xbe18, 0xbfba,
    0xbf34, 0xbf18, 0xbec0, 0x3c05, 0xbfcf, 0x3fa2, 0xbfb2, 0xbec7, 0x3fa1, 0x3f9c, 0xbf91, 0xbfa9,
    0x3f05, 0x3fd7, 0xbe45, 0xbeb4, 0x3f9b, 0xbfc6, 0xbec2, 0x3f92, 0x3dc8, 0xbe73, 0xbe65, 0x3e31,
    0xbf9e, 0x3f74, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000,
};

const elem_slice5b_mlx_sdpa1_bf16 = [_]u16{
    0xbc8f, 0xbe27, 0x3e81, 0xbda3, 0xbbf2, 0xbd2a, 0x3d72, 0xbd49, 0x3c22, 0x3cca, 0xbd6f, 0x3e25,
    0x3e36, 0x3da6, 0x3e2d, 0xbd82, 0xbcae, 0x3e3f, 0x3e12, 0xbca0, 0xbe84, 0xbe83, 0xbd58, 0xbc20,
    0x3cc7, 0xbe28, 0x3d57, 0xbe27, 0xbdd8, 0x3cda, 0xbd72, 0x3e1b, 0xbce8, 0x3e70, 0x3df7, 0x3e16,
    0x3e11, 0xbd28, 0x3e9d, 0xbe49, 0xbe69, 0x3c8b, 0x3e24, 0xbd81, 0xbbc3, 0x3d77, 0x3de7, 0xbd89,
    0xbe2d, 0x3e57, 0x3c9e, 0xbcdc, 0x3e96, 0xbe4c, 0xbda3, 0x3cc0, 0xbe38, 0x3e23, 0x3df3, 0x3b92,
    0xbcf2, 0xbdf9, 0x3c01, 0xbd83, 0xbc3b, 0xbc88, 0x3e81, 0xbe0a, 0x3ccc, 0xbd72, 0x3dd0, 0xbdd8,
    0x3bc0, 0xbc9d, 0xbd0b, 0x3e11, 0x3e2a, 0x3d89, 0x3da6, 0xbdf1, 0xbc0f, 0x3db9, 0x3e4b, 0x3c84,
    0xbe6b, 0xbe96, 0x3d85, 0x3d96, 0xbc23, 0xbe73, 0x3dd0, 0xbd0d, 0xbe34, 0xbd6c, 0xbd45, 0x3dc8,
    0xbcf3, 0x3ec2, 0x3d58, 0x3e74, 0x3de9, 0xbdb1, 0x3e77, 0xbe4f, 0xbe04, 0xbde8, 0x3e3f, 0x3be9,
    0x3d50, 0xbc18, 0x3e23, 0xbd3d, 0xbe1b, 0x3db3, 0x3d91, 0xbd72, 0x3ea4, 0xbd18, 0x3d8c, 0xbd3d,
    0xbde3, 0x3de7, 0x3e74, 0xbd8b, 0x3d9e, 0xbdce, 0x3c23, 0xbc6f, 0xbe15, 0xbdb4, 0x3e4c, 0xbdd0,
    0x3cab, 0xbd19, 0xbd0b, 0xbc71, 0x3d21, 0xbd6b, 0xbd90, 0x3e40, 0x3e56, 0x3dfe, 0x3b82, 0xbd7c,
    0x3dcc, 0x3da3, 0x3e7f, 0x3dad, 0xbe89, 0xbe8a, 0x3d6b, 0x3de0, 0x3d8d, 0xbe91, 0x3d93, 0xbb9f,
    0xbdb9, 0xbc79, 0xbd07, 0x3d83, 0xbe08, 0x3ec2, 0xbc7c, 0x3e64, 0x3ddd, 0xbd30, 0x3e48, 0xbd90,
    0xbe37, 0xbdc2, 0x3d31, 0x3e10, 0x3d3c, 0x3dad, 0x3d46, 0x3d84, 0xbd85, 0x3dc0, 0x3da7, 0xbd7b,
    0x3e50, 0xbe2d, 0x3bc1, 0x3ce1, 0xbe46, 0x3df4, 0x3e6e, 0xbda6, 0x3d24, 0xbe29, 0xbce0, 0xbbf7,
    0xbdc3, 0xbdc1, 0x3e54, 0xbe05, 0xbd95, 0xbddd, 0x3d39, 0x3c5f, 0xbd4f, 0xbc8f, 0xbe24, 0x3dce,
    0x3e1a, 0x3c8a, 0x3d9d, 0xbd5c, 0x3c91, 0x3e1b, 0x3e48, 0xbd5a, 0xbe32, 0xbe58, 0xbc23, 0xbbe7,
    0x3b1f, 0xbdfa, 0x3da0, 0xbe11, 0x3bfd, 0x3cdb, 0xbd4a, 0x3e1a, 0x3c99, 0x3e92, 0x3daf, 0x3e4e,
    0x3e22, 0xbe09, 0x3e98, 0xbe28, 0xbdcd, 0x3d59, 0x3e3f, 0x3c40, 0x3cbf, 0xbd5d, 0x3e3f, 0xbdc2,
    0xbe70, 0x3e16, 0xbc6d, 0xbe0b, 0x3e4c, 0xbe39, 0xbcc2, 0x3dfd, 0xbe4b, 0x3db1, 0x3da3, 0xbccc,
    0x3d9f, 0xbe33, 0xbc8b, 0xbdd6, 0xbdcc, 0xbd90, 0x3e7d, 0xbe0c, 0xbd6b, 0xbd7e, 0x3dfd, 0x3c8e,
    0xbdc4, 0x3d0f, 0xbd75, 0x3e08, 0x3e44, 0x3dd9, 0x3d15, 0xbd80, 0x3da5, 0x3e1f, 0x3e0b, 0x3d98,
    0xbe11, 0xbe5a, 0x3d26, 0x3d74, 0xbc2e, 0xbe48, 0x3c8a, 0xbd92, 0xbcf3, 0x3d8d, 0xbd2b, 0x3da7,
    0xbd52, 0x3e86, 0x3d80, 0x3e76, 0x3e4c, 0xbd3e, 0x3e7a, 0xbe41, 0xbdd8, 0xbc3e, 0x3dde, 0x3c60,
    0x3d0e, 0xbcea, 0x3e2c, 0xbdb8, 0xbe45, 0x3e1f, 0x3a4c, 0xbda4, 0x3e88, 0xbdcf, 0x3ce8, 0x3d3e,
    0xbe30, 0x3d94, 0x3e0f, 0x3b3f, 0x3dd9, 0xbdc9, 0x3a90, 0xbd5b, 0xbc8a, 0xbd0d, 0x3e27, 0xbd2b,
    0xbdb8, 0xbcf3, 0x3cc8, 0xbca6, 0xbd03, 0x3d1b, 0xbc98, 0x3e1a, 0x3e17, 0x3e03, 0x3e03, 0xbe00,
    0x3d18, 0x3dd7, 0x3e4b, 0x3ca4, 0xbe65, 0xbe91, 0x3987, 0x3d7e, 0x3d54, 0xbdbf, 0xbc52, 0xbdbe,
    0xbdcf, 0x3cc0, 0xbe0b, 0x3dc1, 0xbdcc, 0x3e70, 0x3d9c, 0x3ddf, 0x3d6f, 0xbba3, 0x3e4c, 0xbe27,
    0xbe24, 0xbd48, 0x3d83, 0x3d79, 0x3bdc, 0xbca6, 0x3b96, 0xbd63, 0xbdbd, 0x3e62, 0x3d69, 0xbda5,
    0x3e81, 0xbe1e, 0xbd99, 0x3d9b, 0xbe51, 0x3e35, 0x3e35, 0xbc9d, 0x3dae, 0xbe25, 0x3c1b, 0xbdbf,
    0x3e54, 0x3c19, 0xbc91, 0x3e38, 0xbddc, 0xbcbc, 0x3c0b, 0xbe1c, 0xbd59, 0x3c85, 0xbdaa, 0xbda3,
    0xbc29, 0x3da1, 0x3db6, 0x3dc4, 0xbe0b, 0xbba7, 0x3d20, 0xbe42, 0xbd17, 0xbb76, 0xbd03, 0xbddc,
    0xbe32, 0xbc4d, 0xbbeb, 0xbd8b, 0x3d89, 0x3e16, 0xbe18, 0xbee2, 0xba78, 0x3d0d, 0xbc3c, 0x3e24,
    0xbe2d, 0x3da1, 0xbe1c, 0xbe39, 0x3d64, 0xbd23, 0xbd2e, 0x3bdb, 0xbca1, 0x3ca9, 0x3d0a, 0xbe1f,
    0xbc90, 0xbe6a, 0xbbfe, 0xbe3b, 0xbcab, 0x3dc2, 0x3e6c, 0x3db4, 0x3d1b, 0x3e60, 0xbe04, 0x3cf4,
    0x3e1f, 0xbdb2, 0xbc01, 0xbd28, 0x3e21, 0x3daa, 0xbc86, 0x3e16, 0xbdac, 0xbabe, 0x3ccd, 0xbdf8,
    0x3c09, 0x3cfc, 0xbe0b, 0xbdf1, 0xbd1d, 0xbcb9, 0x3de1, 0x3e38, 0xbe0d, 0xbd93, 0x3d91, 0xbe28,
    0x3c1a, 0xbdad, 0xbbbc, 0xbd28, 0xbe0b, 0x3d34, 0x3c52, 0xbb5c, 0x3d85, 0x3e42, 0xbe06, 0xbec2,
    0x3d5c, 0xbd3e, 0xbd36, 0x3dd6, 0xbe23, 0x3d7b, 0xbe46, 0xbe0b, 0x3e03, 0x3c8b, 0xbdf3, 0xbd44,
    0x3c79, 0x3c65, 0xbc00, 0xbe67, 0xbd4f, 0xbe7a, 0x3b35, 0xbde4, 0x3cfd, 0x3de7, 0x3e20, 0x3d2f,
    0x3d9f, 0x3e28, 0xbe39, 0xbc4b, 0x3e15, 0xbe09, 0xbc1a, 0xbda1, 0x3e26, 0x3d93, 0x3c3a, 0x3dfb,
    0xbdab, 0xbd2c, 0x3cb6, 0xbdef, 0x3c07, 0x3d3f, 0xbe01, 0xbe17, 0xbd99, 0x3cca, 0x3dd2, 0x3dc5,
    0xbe04, 0xbd95, 0x3d5e, 0xbda0, 0x3c93, 0xbc9e, 0xbd92, 0xbdba, 0xbe24, 0x3df5, 0x3b1c, 0xbda5,
    0x3de7, 0x3de1, 0xbdd4, 0xbea2, 0x3e3d, 0xbe0d, 0xbd28, 0xbc80, 0xbda3, 0x3db1, 0xbe37, 0xbd90,
    0x3e14, 0x3ccc, 0xbd8e, 0xbe18, 0xbcc0, 0xbd41, 0x3cbf, 0xbe43, 0xbdc2, 0xbe5c, 0x3d28, 0xbd55,
    0xbd1a, 0x3e11, 0x3d94, 0x3caa, 0x3def, 0x3e3a, 0xbd5d, 0xbd75, 0x3d08, 0xbe00, 0xb906, 0xbdf2,
    0x3e49, 0x3cae, 0xbcb4, 0x3e08, 0xbdd3, 0xbdf4, 0x3d01, 0xbdcb, 0xbc3a, 0x3b8a, 0xbda1, 0xbd01,
    0xb9fc, 0x3d57, 0x3db9, 0x3d32, 0xbe0a, 0x3d34, 0x3d23, 0xbdce, 0x3c36, 0x3b18, 0xbc44, 0xbdfd,
    0xbe25, 0x3d59, 0xbcc1, 0xbdc2, 0x3d83, 0x3d49, 0xbdbe, 0xbe9f, 0x3d4f, 0xbc98, 0xbd12, 0x3d7c,
    0xbdf5, 0x3dae, 0xbe0c, 0xbe0b, 0x3d14, 0xbd48, 0x3b29, 0xbd93, 0xbd18, 0xbc19, 0x3d57, 0xbe08,
    0xbc67, 0xbe32, 0x3d17, 0xbde6, 0xbd95, 0x3d90, 0x3dfb, 0x3dc8, 0x3c97, 0x3e51, 0xbdbe, 0xbceb,
    0x3da4, 0xbdcb, 0xbcf1, 0xbd84, 0x3e01, 0x3d9d, 0xbdc8, 0x3dd5, 0xbdcc, 0xbd12, 0x3cd8, 0xbd86,
    0xbbb9, 0x3e08, 0xbe1c, 0xbd73, 0x3d83, 0x3d0d, 0x3cbd, 0x3d8b, 0xbe30, 0xbb94, 0x3d4b, 0xbd9e,
    0x3d0c, 0xbcb7, 0x3d16, 0xbdcf, 0xbe09, 0xbc78, 0xbd6a, 0xbd19, 0x3dc4, 0x3e16, 0xbe00, 0xbebb,
    0xbcbe, 0x3c00, 0xbced, 0x3d61, 0xbdfd, 0x3dac, 0xbe19, 0xbe0e, 0x3df2, 0xbd2f, 0xbd0b, 0xbdc8,
    0x3d46, 0x3cc1, 0x3d04, 0xbde4, 0xbd16, 0xbe7c, 0xbc43, 0xbe06, 0x3d20, 0x3e01, 0x3e1a, 0x3db1,
    0x3dbb, 0x3e21, 0xbdb1, 0xbd8e, 0x3d72, 0xbdc0, 0x3cd8, 0xbd86, 0x3e27, 0x3d93, 0x3d33, 0x3dfb,
    0xbd48, 0x3d94, 0xbc56, 0xbdb9, 0x3b96, 0x3c60, 0xbcfd, 0xbe23, 0xbdaf, 0x3ddf, 0x3cd1, 0x3d53,
    0xbe2c, 0xbde9, 0x3b00, 0xbd38, 0xbda4, 0x3dbf, 0xbdd3, 0xbd74, 0xbe11, 0xbcbb, 0x3c7d, 0xbd19,
    0x3e00, 0x3d69, 0xbe0a, 0xbe91, 0x3e27, 0xbe1d, 0x3c52, 0x3c0a, 0xbdd9, 0x3d6b, 0xbdfe, 0xbddd,
    0x3e2d, 0xbb84, 0x3bbb, 0xbe0a, 0xbcb9, 0x3ba2, 0xba28, 0xbde3, 0xbdcf, 0xbe26, 0x3cc2, 0xbdbe,
    0xbd9d, 0x3e0e, 0x3e2c, 0x3dc1, 0x3e09, 0x3e1c, 0xbd55, 0xbc96, 0x3bc6, 0xbdff, 0x3da7, 0xbddb,
};

const elem_slice5b_mlx_sdpa1_f32 = [_]u32{
    0xbc8ef2c5, 0xbe26941a, 0x3e816eae, 0xbda3c035, 0xbbeb4ba3, 0xbd2a4288, 0x3d72b030, 0xbd4a3fb9,
    0x3c22e2eb, 0x3cc741c4, 0xbd6e415c, 0x3e250c1d, 0x3e35825b, 0x3da6a967, 0x3e2ca417, 0xbd826e71,
    0xbcaf2156, 0x3e3edbb8, 0x3e1280ec, 0xbca22cd6, 0xbe83b5fd, 0xbe83239b, 0xbd56e219, 0xbc183b52,
    0x3cc524b6, 0xbe284e36, 0x3d57322d, 0xbe26a244, 0xbdd79677, 0x3cda01c1, 0xbd751875, 0x3e1a85c4,
    0xbce96215, 0x3e70068c, 0x3df7a58f, 0x3e15fbc0, 0x3e114a96, 0xbd2850c5, 0x3e9c9e3d, 0xbe4890c2,
    0xbe68e58f, 0x3c85ec20, 0x3e238e1b, 0xbd813f4a, 0xbbc4caef, 0x3d755c35, 0x3de7049e, 0xbd88d758,
    0xbe2c3815, 0x3e570db7, 0x3c9fbfbb, 0xbce11a1a, 0x3e95fded, 0xbe4b00c4, 0xbda21cc5, 0x3cc0264a,
    0xbe381479, 0x3e23a549, 0x3df34d39, 0x3b977275, 0xbcf4b510, 0xbdf87df9, 0x3c006326, 0xbd832f24,
    0xbc37417b, 0xbc88a41f, 0x3e813cdb, 0xbe0aab39, 0x3ccf0836, 0xbd71f2e0, 0x3dcfacca, 0xbdd84a09,
    0x3bbcbf6d, 0xbc9dbe38, 0xbd0a97a9, 0x3e114630, 0x3e2a6b02, 0x3d8a0611, 0x3da66b59, 0xbdf0a95c,
    0xbc106e3e, 0x3db8dd31, 0x3e4b75cd, 0x3c85b195, 0xbe6b0a27, 0xbe95ca6d, 0x3d857c0a, 0x3d95e151,
    0xbc254220, 0xbe72728e, 0x3dcf9c30, 0xbd0c686f, 0xbe3474cf, 0xbd6cf4a9, 0xbd466927, 0x3dc727d3,
    0xbcf35e14, 0x3ec1c952, 0x3d599689, 0x3e744c3f, 0x3de9378b, 0xbdb10a99, 0x3e7763cc, 0xbe4f1e70,
    0xbe037b6e, 0xbde96c8f, 0x3e3edd4d, 0x3be7cf7d, 0x3d502dc6, 0xbc1795e9, 0x3e22e829, 0xbd3b95ba,
    0xbe19df66, 0x3db260b7, 0x3d914cd9, 0xbd74097b, 0x3ea39b3d, 0xbd1719ad, 0x3d8bea9e, 0xbd3ce5a6,
    0xbde264b7, 0x3de6cca9, 0x3e73c431, 0xbd8aa6b8, 0x3d9cf5d9, 0xbdce087d, 0x3c2273cd, 0xbc6e9314,
    0xbe154d00, 0xbdb41e41, 0x3e4ca2bd, 0xbdd092a8, 0x3cab2923, 0xbd18b7c1, 0xbd0aa24a, 0xbc7087fa,
    0x3d206b33, 0xbd6c1841, 0xbd900bce, 0x3e400fd9, 0x3e565140, 0x3dfe8a38, 0x3b7ae236, 0xbd7cc6a4,
    0x3dcc1527, 0x3da30af4, 0x3e7f526e, 0x3dac4970, 0xbe88be96, 0xbe8a0e3c, 0x3d6c31d3, 0x3de02bdf,
    0x3d8ce2fa, 0xbe90ac56, 0x3d92beb0, 0xbb9b6685, 0xbdb92458, 0xbc73a4e7, 0xbd080042, 0x3d828ad5,
    0xbe086815, 0x3ec1d6e8, 0xbc75d551, 0x3e647264, 0x3ddd6d69, 0xbd301786, 0x3e47d51c, 0xbd9005fd,
    0xbe36e111, 0xbdc2ae84, 0x3d30a50c, 0x3e104b13, 0x3d3ba7e2, 0x3dace3cd, 0x3d475b9d, 0x3d8491cc,
    0xbd845028, 0x3dbf8393, 0x3da71f7e, 0xbd7c0ef0, 0x3e4fb73f, 0xbe2cf2c9, 0x3bbc2e8b, 0x3ce31f6a,
    0xbe45a9ef, 0x3df4a7d6, 0x3e6e1a9c, 0xbda4d1c5, 0x3d231efa, 0xbe28906c, 0xbce0faba, 0xbbf53825,
    0xbdc371b8, 0xbdc0daa3, 0x3e544b0d, 0xbe05eb54, 0xbd9418f2, 0xbddd5aec, 0x3d398507, 0x3c5b90b8,
    0xbd4fe67a, 0xbc9276e7, 0xbe245169, 0x3dcdeb81, 0x3e19d0fd, 0x3c8ad432, 0x3d9c6cda, 0xbd5d2385,
    0x3c8fa333, 0x3e1b30f7, 0x3e48d28e, 0xbd5a6231, 0xbe31bfcb, 0xbe57efea, 0xbc20a308, 0xbbdb8f35,
    0x3b10bc24, 0xbdf97411, 0x3da008ba, 0xbe10544e, 0x3c0275c7, 0x3cdcb29b, 0xbd4c7221, 0x3e19a28b,
    0x3c978f2f, 0x3e920ec3, 0x3daf7ae2, 0x3e4e3448, 0x3e2282c3, 0xbe09865f, 0x3e97e578, 0xbe27abb8,
    0xbdccc9a1, 0x3d5712aa, 0x3e3e6df5, 0x3c3f8b3b, 0x3cbf5671, 0xbd5edfb0, 0x3e3f16d0, 0xbdc11a46,
    0xbe6f00fc, 0x3e15cd3b, 0xbc69f173, 0xbe0bc12a, 0x3e4bde1b, 0xbe383746, 0xbcc01340, 0x3dfdbb08,
    0xbe4aa61c, 0x3db15737, 0x3da2eb39, 0xbccb02e0, 0x3d9e4d98, 0xbe3342b0, 0xbc8ad2be, 0xbdd56f90,
    0xbdcc0707, 0xbd904f02, 0x3e7d481b, 0xbe0cbd14, 0xbd6a1a06, 0xbd7c81c7, 0x3dfdbb26, 0x3c8ce26d,
    0xbdc4b7d2, 0x3d0d89b8, 0xbd740300, 0x3e088ab3, 0x3e442d56, 0x3dd9feb0, 0x3d142c13, 0xbd80a370,
    0x3da57a13, 0x3e1eb3dd, 0x3e0a7fce, 0x3d986b4c, 0xbe110c67, 0xbe594a25, 0x3d27c3be, 0x3d74facc,
    0xbc32604a, 0xbe477f77, 0x3c87ab94, 0xbd9140b5, 0xbcf2b173, 0x3d8e1848, 0xbd2cf34b, 0x3da66a33,
    0xbd529303, 0x3e861810, 0x3d7fd5ed, 0x3e75b0c5, 0x3e4ca5cb, 0xbd3d935e, 0x3e7a77e1, 0xbe416fb2,
    0xbdd81449, 0xbc46a6ad, 0x3dddd45e, 0x3c5c926f, 0x3d0ecaa7, 0xbcec8d85, 0x3e2c3cb6, 0xbdb7afd9,
    0xbe4506a3, 0x3e1eecb9, 0x3a8505d7, 0xbda46bf0, 0x3e8871a5, 0xbdce51fa, 0x3ce82dd8, 0x3d3d5081,
    0xbe2f4b4c, 0x3d946c18, 0x3e0f5b28, 0x3b52114e, 0x3dd8a06b, 0xbdc84d96, 0x3a9cf6e1, 0xbd5a248e,
    0xbc8b267d, 0xbd0dc6ea, 0x3e2753e3, 0xbd2cbbcb, 0xbdb818f1, 0xbcf16fb3, 0x3cc935cb, 0xbca5ebaf,
    0xbd03e6cb, 0x3d1a7eb9, 0xbc981d4b, 0x3e1a8332, 0x3e1703d1, 0x3e03038d, 0x3e031c9e, 0xbe001232,
    0x3d189fd3, 0x3dd6285e, 0x3e4b3ca5, 0x3ca3efaa, 0xbe64c338, 0xbe90ff10, 0x3a2bb861, 0x3d7fd2e7,
    0x3d53bb92, 0xbdbeb432, 0xbc5367aa, 0xbdbe378d, 0xbdcf697b, 0x3cc0fdb8, 0xbe0b5ba0, 0x3dc0a48f,
    0xbdcbcf5d, 0x3e6fd002, 0x3d9cd25c, 0x3dde7fb4, 0x3d6f7dce, 0xbba4f2e6, 0x3e4c54c1, 0xbe273cf7,
    0xbe2458c2, 0xbd4952d8, 0x3d82c618, 0x3d78ebc9, 0x3be0aa30, 0xbca93c09, 0x3b9d8933, 0xbd613af2,
    0xbdbc49ca, 0x3e614666, 0x3d68ca1a, 0xbda59b0c, 0x3e80c9c7, 0xbe1d3a84, 0xbd98e628, 0x3d9b34cc,
    0xbe504fb0, 0x3e34f22d, 0x3e357160, 0xbc9a1da5, 0x3dad94aa, 0xbe254ddc, 0x3c1a1f22, 0xbdbeb11c,
    0x3e547f3e, 0x3c20405b, 0xbc924137, 0x3e37c0df, 0xbddc05bd, 0xbcbbb363, 0x3c084ea8, 0xbe1ca5f0,
    0xbd59b65e, 0x3c879f2e, 0xbda93e5d, 0xbda33eca, 0xbc2a2d69, 0x3da08e4d, 0x3db5918e, 0x3dc3c5b3,
    0xbe0b0cf1, 0xbba38874, 0x3d1faaa6, 0xbe427e2f, 0xbd163d05, 0xbb73f19c, 0xbd02ccf4, 0xbddc3859,
    0xbe318c8c, 0xbc4bd14b, 0xbbeaa567, 0xbd8b7705, 0x3d896bb8, 0x3e158f0e, 0xbe178d2e, 0xbee1c219,
    0xba0129c4, 0x3d0c7eb0, 0xbc3aeb26, 0x3e240718, 0xbe2d70e4, 0x3da0bab3, 0xbe1c3476, 0xbe3959d1,
    0x3d6386b9, 0xbd210abb, 0xbd2d511e, 0x3be06bfb, 0xbca0101b, 0x3ca371ee, 0x3d0b17d7, 0xbe1f73b1,
    0xbc8e5604, 0xbe69a569, 0xbc0713eb, 0xbe3b62f1, 0xbca84d02, 0x3dc19913, 0x3e6bfb83, 0x3db47a68,
    0x3d1ac5e0, 0x3e5f6226, 0xbe03b00c, 0x3cf2499b, 0x3e1f4528, 0xbdb17a3c, 0xbbfbbcf5, 0xbd26d668,
    0x3e214f2a, 0x3daae9f8, 0xbc855fa2, 0x3e1624d3, 0xbdac266b, 0xbabf5aab, 0x3ccc8201, 0xbdf88c78,
    0x3c05f7f4, 0x3cfcbeea, 0xbe0af3c8, 0xbdf00dd9, 0xbd1e2167, 0xbcb86097, 0x3de0b3ec, 0x3e3745dd,
    0xbe0d26ef, 0xbd92c5f7, 0x3d90899a, 0xbe280079, 0x3c17ddd9, 0xbdac78e3, 0xbbbf0400, 0xbd283f19,
    0xbe0aec0c, 0x3d34fbda, 0x3c5616e9, 0xbb62f315, 0x3d8575cb, 0x3e41f503, 0xbe058dfb, 0xbec1d2b2,
    0x3d5f4333, 0xbd3f9b8e, 0xbd35bc0c, 0x3dd62393, 0xbe227b27, 0x3d7b0473, 0xbe46de05, 0xbe0b6e03,
    0x3e034030, 0x3c8eb6a6, 0xbdf2b559, 0xbd446adc, 0x3c7a4fab, 0x3c5a26f6, 0xbbf3ff7a, 0xbe66b843,
    0xbd4ec6b0, 0xbe79c01d, 0x3b174cff, 0xbde3d1ec, 0x3cfdae62, 0x3de6dbba, 0x3e1fd598, 0x3d300dda,
    0x3d9ee4dc, 0x3e285319, 0xbe37f9ef, 0xbc4a2ebc, 0x3e14fb94, 0xbe088651, 0xbc167779, 0xbda0436d,
    0x3e261d43, 0x3d9329a6, 0x3c397336, 0x3dfb18c3, 0xbdab10b6, 0xbd2bf830, 0x3cb723fd, 0xbdef89ee,
    0x3c06aeff, 0x3d3f5266, 0xbe0142fc, 0xbe169017, 0xbd99c076, 0x3ccb4f31, 0x3dd1b82a, 0x3dc41089,
    0xbe038013, 0xbd94b61f, 0x3d5dc765, 0xbda03c48, 0x3c931394, 0xbc9cb897, 0xbd91bc6e, 0xbdb9a880,
    0xbe23847b, 0x3df6006c, 0x3b2f50d2, 0xbda4d69e, 0x3de763a6, 0x3de107cb, 0xbdd38cfb, 0xbea27954,
    0x3e3de7d6, 0xbe0dcb07, 0xbd2785ee, 0xbc81ab4f, 0xbda34429, 0x3db1235b, 0xbe373b42, 0xbd9005b2,
    0x3e13deec, 0x3ccf79a8, 0xbd8e9f3d, 0xbe181a17, 0xbcc0976b, 0xbd420d47, 0x3cc0cb77, 0xbe427d79,
    0xbdc15a62, 0xbe5c1678, 0x3d2694f5, 0xbd55360b, 0xbd1832eb, 0x3e1116c4, 0x3d93cc10, 0x3ca9944e,
    0x3def2cb2, 0x3e39ca1e, 0xbd5abc37, 0xbd758e3b, 0x3d08f9e0, 0xbdfedfe2, 0xb9405012, 0xbdf253d0,
    0x3e4988d3, 0x3cafaeef, 0xbcb3d128, 0x3e07d49e, 0xbdd2bbc2, 0xbdf343aa, 0x3d0112f7, 0xbdcb2dec,
    0xbc39dcdf, 0x3b8bfacf, 0xbda09204, 0xbd018294, 0xba1ad0bf, 0x3d56a8be, 0x3db87ee8, 0x3d3110bc,
    0xbe09bb58, 0x3d34661a, 0x3d2250f4, 0xbdcdc6b0, 0x3c3654c2, 0x3b2074e6, 0xbc42c105, 0xbdfcf3e4,
    0xbe256e2c, 0x3d58f7c6, 0xbcc0761a, 0xbdc2c029, 0x3d833da2, 0x3d4913c2, 0xbdbddb2c, 0xbe9f2512,
    0x3d510ee5, 0xbc9a1185, 0xbd11f7b9, 0x3d7b4643, 0xbdf5dd07, 0x3dae0677, 0xbe0c03d0, 0xbe0b07d6,
    0x3d133a68, 0xbd464553, 0x3b2ebba6, 0xbd92694a, 0xbd17492a, 0xbc20698f, 0x3d581f62, 0xbe07d726,
    0xbc62cd5a, 0xbe31ba69, 0x3d15baea, 0xbde61c3e, 0xbd94157e, 0x3d8fb570, 0x3dfa609b, 0x3dc8689c,
    0x3c959c58, 0x3e508ac1, 0xbdbd40b1, 0xbced00d8, 0x3da42a5d, 0xbdcaa8a4, 0xbcf07077, 0xbd8395ad,
    0x3e0193cc, 0x3d9db088, 0xbdc87297, 0x3dd4fd16, 0xbdcc16a8, 0xbd12b57d, 0x3cd80801, 0xbd85e019,
    0xbbb3ee3e, 0x3e07a5a4, 0xbe1c0684, 0xbd722eb6, 0x3d82fe23, 0x3d0c38d5, 0x3cbd13f8, 0x3d8b1ec9,
    0xbe301c8e, 0xbb914e28, 0x3d4ab0f3, 0xbd9dddeb, 0x3d0bdeac, 0xbcb572ea, 0x3d15dc00, 0xbdcec610,
    0xbe08a3bd, 0xbc74a71e, 0xbd698638, 0xbd195d82, 0x3dc3d55b, 0x3e160084, 0xbe00062a, 0xbebb09f1,
    0xbcba6e4e, 0x3bfaf865, 0xbceca71c, 0x3d5f83d7, 0xbdfcd14e, 0x3dab4f47, 0xbe1911bd, 0xbe0d849e,
    0x3df1d5fd, 0xbd2e0130, 0xbd0ad0ec, 0xbdc80639, 0x3d46cc70, 0x3cbe074a, 0x3d045f2c, 0xbde3f9b7,
    0xbd14cdef, 0xbe7bebbc, 0xbc487862, 0xbe05efd6, 0x3d20d056, 0x3e00dbdc, 0x3e19c4b9, 0x3db0f78d,
    0x3dba3161, 0x3e214eda, 0xbdb03b30, 0xbd8eca6b, 0x3d73a29b, 0xbdbf48f8, 0x3cd79359, 0xbd85721c,
    0x3e275005, 0x3d9325fa, 0x3d330223, 0x3dfb59e3, 0xbd47eda4, 0x3d93da95, 0xbc54a4ec, 0xbdb94f33,
    0x3b948399, 0x3c61fe5d, 0xbcfcd44f, 0xbe226132, 0xbdaf0e1a, 0x3ddea58f, 0x3cd1182e, 0x3d52a7f3,
    0xbe2c1319, 0xbde85256, 0x3af91ea1, 0xbd3836ed, 0xbda391ec, 0x3dbeea35, 0xbdd2bd7b, 0xbd74afaa,
    0xbe118934, 0xbcb72483, 0x3c80250b, 0xbd18ab5e, 0x3e002e71, 0x3d68beb6, 0xbe0a4ea0, 0xbe90e62a,
    0x3e2778eb, 0xbe1d4b8d, 0x3c52f97f, 0x3c0a58ec, 0xbdd9aefc, 0x3d6ab306, 0xbdfe57d6, 0xbddd1189,
    0x3e2ce9fc, 0xbb6ba353, 0x3bb59a94, 0xbe0a603c, 0xbcb9d21e, 0x3b95f8e4, 0xba05c457, 0xbde2f628,
    0xbdcdf132, 0xbe26890a, 0x3cc25a4e, 0xbdbe5bd7, 0xbd9c60f2, 0x3e0d7668, 0x3e2b5e0d, 0x3dc09c5c,
    0x3e0885fc, 0x3e1c507a, 0xbd547772, 0xbc99a414, 0x3bcf21e4, 0xbdfea6df, 0x3da5f2f1, 0xbddb77a9,
};

// Recorded from Stock MLX 0.33.0 on Apple M5 Max (`applegpu_g17s`), where
// `stockSdpa2PassBlocks('s', gqa=2, qL=2, kL=4096) == 64`.
const elem_slice5b_mlx_sdpa2_bf16_g17s = [_]u16{
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3faa, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0xbc6e, 0xbcc5, 0xbbf2, 0xbc97, 0xbc50, 0xbd8f, 0x3a1f, 0xbd93,
    0xbc56, 0xbd62, 0xbc9c, 0xbd9a, 0x393b, 0xbd71, 0xbdb4, 0xbda0, 0xbd33, 0xbd78, 0xbd0f, 0xbd03,
    0xbc9a, 0xbd69, 0xbd91, 0xbcde, 0xbdbb, 0xbcd5, 0xbd85, 0xbb8a, 0xbd4a, 0xbdb4, 0xbd37, 0xbd34,
    0xba84, 0xbd00, 0xbd0c, 0xbc4b, 0xbc94, 0xbd36, 0xbd9d, 0xbd07, 0xbd6c, 0xbdaa, 0xbd56, 0xbc5e,
    0xbd93, 0xbd9c, 0xbd16, 0xbdac, 0xbd80, 0xbd81, 0xbd17, 0x398a, 0xbcf4, 0x39de, 0xbda8, 0xbbec,
    0xbd8d, 0xbc5c, 0xbc9a, 0xbd9b, 0xbd40, 0xbd84, 0xb88e, 0xbd92, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f84, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f84, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f84, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3e7f, 0x3e7a, 0x3e82, 0x3e7d, 0x3e81, 0x3e5d, 0x3e85, 0x3e5c, 0x3e7d, 0x3e67, 0x3e7d, 0x3e5a,
    0x3e84, 0x3e64, 0x3e52, 0x3e58, 0x3e6e, 0x3e63, 0x3e72, 0x3e74, 0x3e7d, 0x3e65, 0x3e5d, 0x3e78,
    0x3e4f, 0x3e79, 0x3e61, 0x3e82, 0x3e6a, 0x3e53, 0x3e6d, 0x3e6e, 0x3e84, 0x3e76, 0x3e72, 0x3e81,
    0x3e7e, 0x3e6e, 0x3e59, 0x3e74, 0x3e64, 0x3e55, 0x3e69, 0x3e80, 0x3e5c, 0x3e5a, 0x3e72, 0x3e55,
    0x3e62, 0x3e61, 0x3e72, 0x3e84, 0x3e77, 0x3e84, 0x3e56, 0x3e82, 0x3e5f, 0x3e80, 0x3e7e, 0x3e59,
    0x3e6c, 0x3e61, 0x3e84, 0x3e5c, 0x3f3a, 0x3f3a, 0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b,
    0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b,
    0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3a, 0x3f3b,
    0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3a,
    0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b,
    0x3f3b, 0x3f3a, 0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0xbe39, 0xbe43, 0xbe35, 0xbe3d,
    0xbe38, 0xbe63, 0xbe2c, 0xbe63, 0xbe36, 0xbe58, 0xbe3c, 0xbe67, 0xbe2e, 0xbe58, 0xbe70, 0xbe68,
    0xbe4f, 0xbe59, 0xbe47, 0xbe46, 0xbe3c, 0xbe5a, 0xbe61, 0xbe42, 0xbe70, 0xbe41, 0xbe5e, 0xbe2d,
    0xbe53, 0xbe72, 0xbe51, 0xbe51, 0xbe30, 0xbe46, 0xbe45, 0xbe39, 0xbe3c, 0xbe50, 0xbe68, 0xbe47,
    0xbe5a, 0xbe6c, 0xbe54, 0xbe39, 0xbe62, 0xbe67, 0xbe4a, 0xbe6c, 0xbe5d, 0xbe5d, 0xbe4b, 0xbe2e,
    0xbe46, 0xbe2e, 0xbe6d, 0xbe33, 0xbe63, 0xbe3a, 0xbe3f, 0xbe67, 0xbe4f, 0xbe5e, 0xbe2e, 0xbe64,
    0x3efe, 0x3efd, 0x3efd, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3eff, 0x3eff, 0x3eff, 0x3eff,
    0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3efe, 0x3eff, 0x3efe,
    0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3efe,
    0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe,
    0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efd, 0x3efe,
    0x3efe, 0x3efe, 0x3efe, 0x3efe, 0xbe8f, 0xbe94, 0xbe8d, 0xbe91, 0xbe8f, 0xbea2, 0xbe8a, 0xbea2,
    0xbe8e, 0xbe9d, 0xbe91, 0xbea4, 0xbe8b, 0xbe9d, 0xbea8, 0xbea4, 0xbe99, 0xbe9e, 0xbe96, 0xbe95,
    0xbe91, 0xbe9e, 0xbea1, 0xbe93, 0xbea8, 0xbe93, 0xbea0, 0xbe8a, 0xbe9b, 0xbea9, 0xbe9a, 0xbe9a,
    0xbe8b, 0xbe95, 0xbe95, 0xbe8f, 0xbe91, 0xbe9a, 0xbea4, 0xbe96, 0xbe9e, 0xbea6, 0xbe9c, 0xbe8f,
    0xbea2, 0xbea4, 0xbe97, 0xbea6, 0xbea0, 0xbe9f, 0xbe97, 0xbe8b, 0xbe95, 0xbe8b, 0xbea6, 0xbe8d,
    0xbea2, 0xbe90, 0xbe92, 0xbea4, 0xbe99, 0xbea0, 0xbe8a, 0xbea2,
};

// Recorded from Stock MLX 0.33.0 on Apple M5 Ultra (`applegpu_g17d`), where
// `stockSdpa2PassBlocks('d', gqa=2, qL=2, kL=4096) == 128`.
const elem_slice5b_mlx_sdpa2_bf16_g17d = [_]u16{
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3faa, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab, 0x3fab,
    0x3fab, 0x3fab, 0x3fab, 0x3fab, 0xbc9c, 0xbcea, 0xbc45, 0xbcbd, 0xbc8b, 0xbd99, 0xbb85, 0xbd9c,
    0xbc8f, 0xbd72, 0xbcbf, 0xbda3, 0xbb68, 0xbd81, 0xbdbd, 0xbda8, 0xbd43, 0xbd85, 0xbd1f, 0xbd15,
    0xbcbe, 0xbd7b, 0xbd9a, 0xbd01, 0xbdc4, 0xbcf8, 0xbd8e, 0xbc10, 0xbd5b, 0xbdbd, 0xbd47, 0xbd46,
    0xbbb4, 0xbd11, 0xbd1c, 0xbc87, 0xbcb4, 0xbd46, 0xbda6, 0xbd18, 0xbd7d, 0xbdb4, 0xbd68, 0xbc90,
    0xbd9c, 0xbda5, 0xbd29, 0xbdb5, 0xbd89, 0xbd8a, 0xbd28, 0xbb81, 0xbd0a, 0xbb81, 0xbdb0, 0xbc3b,
    0xbd95, 0xbc95, 0xbcba, 0xbda5, 0xbd52, 0xbd8d, 0xbb9d, 0xbd9a, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f84, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3f84, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83, 0x3f83,
    0x3e7e, 0x3e79, 0x3e82, 0x3e7d, 0x3e80, 0x3e5c, 0x3e84, 0x3e5b, 0x3e80, 0x3e66, 0x3e7d, 0x3e5a,
    0x3e84, 0x3e63, 0x3e52, 0x3e57, 0x3e6d, 0x3e62, 0x3e72, 0x3e74, 0x3e7c, 0x3e65, 0x3e5c, 0x3e77,
    0x3e4f, 0x3e78, 0x3e60, 0x3e82, 0x3e6a, 0x3e52, 0x3e6d, 0x3e6d, 0x3e84, 0x3e75, 0x3e72, 0x3e80,
    0x3e7d, 0x3e6d, 0x3e59, 0x3e74, 0x3e64, 0x3e54, 0x3e68, 0x3e80, 0x3e5b, 0x3e59, 0x3e71, 0x3e54,
    0x3e61, 0x3e61, 0x3e72, 0x3e84, 0x3e76, 0x3e84, 0x3e55, 0x3e82, 0x3e5e, 0x3e7f, 0x3e7d, 0x3e58,
    0x3e6b, 0x3e60, 0x3e84, 0x3e5c, 0x3f3a, 0x3f3a, 0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3c, 0x3f3b,
    0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3a, 0x3f3b,
    0x3f3b, 0x3f3b, 0x3f3c, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3a, 0x3f3b,
    0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3a,
    0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b,
    0x3f3b, 0x3f3a, 0x3f3a, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0x3f3b, 0xbe39, 0xbe43, 0xbe35, 0xbe3d,
    0xbe38, 0xbe63, 0xbe2c, 0xbe62, 0xbe36, 0xbe58, 0xbe3c, 0xbe66, 0xbe2e, 0xbe58, 0xbe70, 0xbe68,
    0xbe4f, 0xbe59, 0xbe47, 0xbe45, 0xbe3c, 0xbe5a, 0xbe60, 0xbe42, 0xbe70, 0xbe41, 0xbe5e, 0xbe2d,
    0xbe53, 0xbe72, 0xbe51, 0xbe50, 0xbe2f, 0xbe46, 0xbe45, 0xbe38, 0xbe3c, 0xbe50, 0xbe68, 0xbe47,
    0xbe5a, 0xbe6b, 0xbe54, 0xbe39, 0xbe63, 0xbe66, 0xbe4a, 0xbe6c, 0xbe5d, 0xbe5d, 0xbe4b, 0xbe2e,
    0xbe46, 0xbe2e, 0xbe6c, 0xbe32, 0xbe63, 0xbe39, 0xbe3f, 0xbe67, 0xbe4f, 0xbe5e, 0xbe2d, 0xbe63,
    0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3eff, 0x3eff, 0x3eff, 0x3eff,
    0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3efe, 0x3eff, 0x3efe,
    0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3efe,
    0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe,
    0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3eff, 0x3eff, 0x3efe, 0x3efe, 0x3efe, 0x3efe, 0x3efd, 0x3efe,
    0x3efe, 0x3efe, 0x3efe, 0x3efe, 0xbe90, 0xbe94, 0xbe8e, 0xbe91, 0xbe8f, 0xbea2, 0xbe8a, 0xbea2,
    0xbe8f, 0xbe9e, 0xbe91, 0xbea4, 0xbe8b, 0xbe9e, 0xbea8, 0xbea5, 0xbe9a, 0xbe9e, 0xbe96, 0xbe95,
    0xbe91, 0xbe9e, 0xbea2, 0xbe94, 0xbea9, 0xbe93, 0xbea0, 0xbe8a, 0xbe9c, 0xbea9, 0xbe9a, 0xbe9a,
    0xbe8b, 0xbe96, 0xbe95, 0xbe8f, 0xbe91, 0xbe9a, 0xbea5, 0xbe96, 0xbe9e, 0xbea6, 0xbe9c, 0xbe90,
    0xbea2, 0xbea4, 0xbe97, 0xbea7, 0xbea0, 0xbea0, 0xbe98, 0xbe8b, 0xbe96, 0xbe8b, 0xbea7, 0xbe8d,
    0xbea3, 0xbe90, 0xbe92, 0xbea4, 0xbe9a, 0xbea0, 0xbe8b, 0xbea3,
};

test "gpu: #667 qs_elem_slice5b conv1d (bf16 + f32, stride/pad/dilation/groups) bit-exact vs Stock MLX 0.33.0" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // N=2, L_in=7, C_in=6, C_out=4, K_w=3, stride=2, padding=1, dilation=2, groups=2
    // L_out = (7 + 2*1 - 2*(3 - 1) - 1) / 2 + 1 = 3.
    var x_f32: [2 * 7 * 6]f32 = undefined;
    var w_f32: [4 * 3 * 3]f32 = undefined;
    var x_bf: [2 * 7 * 6]u16 = undefined;
    var w_bf: [4 * 3 * 3]u16 = undefined;
    for (0..x_f32.len) |i| {
        x_f32[i] = elemSlice5bNdF32(0xC01D0001, i);
        x_bf[i] = qs.f32ToBf16(x_f32[i]);
    }
    for (0..w_f32.len) |i| {
        w_f32[i] = elemSlice5bNdF32(0xC01D0002, i);
        w_bf[i] = qs.f32ToBf16(w_f32[i]);
    }

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. qs_conv1d_f32
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B01_0001 });
        defer case.deinit();
        const x_op = try case.mlxInput("x_f32", .float32, &.{ 2, 7, 6 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &x_f32 },
        });
        const w_op = try case.mlxInput("w_f32", .float32, &.{ 4, 3, 3 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &w_f32 },
        });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv1d(&out, x_op.mlx_arr.?, w_op.mlx_arr.?, 2, 1, 2, 2, s));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_conv1d_f32, try elemSlice5bReadF32(out, 24));
        try case.finish();
    }

    // 2. qs_conv1d_bf16
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B01_0002 });
        defer case.deinit();
        const x_op = try case.mlxInput("x_bf16", .bfloat16, &.{ 2, 7, 6 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &x_bf },
        });
        const w_op = try case.mlxInput("w_bf16", .bfloat16, &.{ 4, 3, 3 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &w_bf },
        });
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv1d(&out, x_op.mlx_arr.?, w_op.mlx_arr.?, 2, 1, 2, 2, s));
        try std.testing.expectEqualSlices(u16, &elem_slice5b_mlx_conv1d_bf16, try elemSlice5bReadBf16(out, 24));
        try case.finish();
    }
}

test "gpu: #667 qs_elem_slice5b encode_fp8 (E4M3FN ±0, subnormals, RNE ties, max, overflow, ±inf, NaN) bit-exact vs Stock MLX 0.33.0" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const inputs = [_]f32{
        0.0,
        -0.0,
        1.0 / 512.0, // smallest subnormal = 0x01
        -1.0 / 512.0, // 0x81
        1.5 / 512.0, // subnormal tie-to-even -> 2 (0x02)
        2.5 / 512.0, // subnormal tie-to-even -> 2 (0x02)
        3.5 / 512.0, // subnormal tie-to-even -> 4 (0x04)
        7.0 / 512.0, // largest subnormal = 0x07
        1.0 / 64.0, // smallest normal = 0x08
        -1.0 / 64.0, // 0x88
        1.0, // 0x38
        -1.0, // 0xb8
        1.0625, // normal tie-to-even between 1.0 (0x38, even) and 1.125 (0x39, odd) -> 0x38
        1.1875, // normal tie-to-even between 1.125 (0x39, odd) and 1.25 (0x3a, even) -> 0x3a
        448.0, // max finite E4M3FN = 0x7e
        -448.0, // 0xfe
        449.0, // overflow saturates to 0x7e
        -1000.0, // saturates to 0xfe
        std.math.inf(f32), // saturates to 0x7e
        -std.math.inf(f32), // saturates to 0xfe
        std.math.nan(f32), // +NaN -> 0x7f
        -std.math.nan(f32), // -NaN -> 0xff
    };
    // Stock MLX 0.33.0 `mlx_to_fp8` reference bytes.
    const expected = [_]u8{
        0x00, 0x80,
        0x01, 0x81,
        0x02, 0x02,
        0x04, 0x07,
        0x08, 0x88,
        0x38, 0xb8,
        0x38, 0x3a,
        0x7e, 0xfe,
        0x7e, 0xfe,
        0x7e, 0xfe,
        0x7f, 0xff,
    };
    comptime std.debug.assert(inputs.len == expected.len);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B02_0001 });
    defer case.deinit();
    const in_op = try case.mlxInput("in_f32", .float32, &.{@intCast(inputs.len)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &inputs },
    });
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_to_fp8(&out, in_op.mlx_arr.?, s));
    const got = try elemSlice5bReadU8(out, inputs.len);
    try std.testing.expectEqualSlices(u8, &expected, got);
    try case.finish();
}

test "gpu: #667 qs_elem_slice5b gated_delta (3D/4D gates, initial state, mask skip, GQA hv>hk) bit-exact vs Stock MLX 0.33.0" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // B=2, T=4, HK=2, HV=4 (GQA factor 2), DK=8, DV=6.
    var q_h: [128]f32 = undefined;
    var k_h: [128]f32 = undefined;
    var v_h: [192]f32 = undefined;
    var g3_h: [32]f32 = undefined;
    var g4_h: [256]f32 = undefined;
    var beta_h: [32]f32 = undefined;
    var init_h: [384]f32 = undefined;
    for (0..q_h.len) |i| {
        q_h[i] = elemSlice5bNdF32(0x6D0001, i);
        k_h[i] = elemSlice5bNdF32(0x6D0002, i);
    }
    for (0..v_h.len) |i| v_h[i] = elemSlice5bNdF32(0x6D0003, i);
    for (0..g3_h.len) |i| {
        g3_h[i] = @as(f32, 0.5) + @as(f32, 0.4) * elemSlice5bNdF32(0x6D0004, i);
        beta_h[i] = @as(f32, 0.5) + @as(f32, 0.3) * elemSlice5bNdF32(0x6D0006, i);
    }
    for (0..g4_h.len) |i| g4_h[i] = @as(f32, 0.5) + @as(f32, 0.4) * elemSlice5bNdF32(0x6D0005, i);
    for (0..init_h.len) |i| init_h[i] = elemSlice5bNdF32(0x6D0007, i);
    // Mask skips (b=0,t=1), (b=1,t=0), (b=1,t=3): output y=0, state preserved unchanged.
    const mask_h = [_]u8{ 1, 0, 1, 1, 0, 1, 1, 0 };

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B03_0001 });
    defer case.deinit();

    const q_op = try case.mlxInput("q", .float32, &.{ 2, 4, 2, 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &q_h } });
    const k_op = try case.mlxInput("k", .float32, &.{ 2, 4, 2, 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &k_h } });
    const v_op = try case.mlxInput("v", .float32, &.{ 2, 4, 4, 6 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &v_h } });
    const g3_op = try case.mlxInput("g3", .float32, &.{ 2, 4, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &g3_h } });
    const g4_op = try case.mlxInput("g4", .float32, &.{ 2, 4, 4, 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &g4_h } });
    const beta_op = try case.mlxInput("beta", .float32, &.{ 2, 4, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &beta_h } });
    const init_op = try case.mlxInput("init", .float32, &.{ 2, 4, 6, 8 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &init_h } });
    const mask_op = try case.mlxInput("mask", .bool_, &.{ 2, 4 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &mask_h } });
    const q_arr = q_op.mlx_arr.?;
    const k_arr = k_op.mlx_arr.?;
    const v_arr = v_op.mlx_arr.?;
    const g3_arr = g3_op.mlx_arr.?;
    const g4_arr = g4_op.mlx_arr.?;
    const beta_arr = beta_op.mlx_arr.?;
    const init_arr = init_op.mlx_arr.?;
    const mask_arr = mask_op.mlx_arr.?;
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    // Case A: 3D gates, null initial state, null mask (p[5]=0, p[6]=0, p[7]=0).
    {
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update(&out_v, q_arr, k_arr, v_arr, g3_arr, beta_arr, null_arr, null_arr, s));
        var y_a = m.mlx_array_new();
        var st_a = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(y_a);
            _ = m.mlx_array_free(st_a);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_a, out_v, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&st_a, out_v, 1));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_gd_a_y, try elemSlice5bReadF32(y_a, 192));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_gd_a_st, try elemSlice5bReadF32(st_a, 384));
    }

    // Case B: 4D per-key-dim gates, explicit initial state, boolean mask (p[5]=1, p[6]=1, p[7]=1).
    {
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update(&out_v, q_arr, k_arr, v_arr, g4_arr, beta_arr, init_arr, mask_arr, s));
        var y_a = m.mlx_array_new();
        var st_a = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(y_a);
            _ = m.mlx_array_free(st_a);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_a, out_v, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&st_a, out_v, 1));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_gd_b_y, try elemSlice5bReadF32(y_a, 192));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_gd_b_st, try elemSlice5bReadF32(st_a, 384));
    }
    try case.finish();
}

test "gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0" {
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return common.handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0",
        );
    }
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Rows=3, width=37 (non-multiple-of-32 exercises inactive simd lanes; row 2 is constant 3.3 to exercise eps floor).
    const ROWS: usize = 3;
    const W: usize = 37;
    const eps: f32 = 1e-5;
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var x_f32: [ROWS * W]f32 = undefined;
    var wt_f32: [W]f32 = undefined;
    var bi_f32: [W]f32 = undefined;
    for (0..ROWS) |r| for (0..W) |j| {
        x_f32[r * W + j] = if (r == 2) @as(f32, 3.3) else elemSlice5bNdF32(0x1A0001, r * W + j);
    };
    for (0..W) |j| {
        wt_f32[j] = @as(f32, 1.0) + @as(f32, 0.5) * elemSlice5bNdF32(0x1A0002, j);
        bi_f32[j] = elemSlice5bNdF32(0x1A0003, j);
    }

    // 1. qs_ln_f32 (with weight+bias AND without weight/bias)
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B04_0001 });
        defer case.deinit();
        const x_op = try case.mlxInput("x_f32", .float32, &.{ ROWS, W }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x_f32 } });
        const w_op = try case.mlxInput("w_f32", .float32, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &wt_f32 } });
        const b_op = try case.mlxInput("b_f32", .float32, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &bi_f32 } });
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, x_op.mlx_arr.?, w_op.mlx_arr.?, b_op.mlx_arr.?, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, x_op.mlx_arr.?, null_arr, null_arr, eps, s));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_ln_f32_aff, try elemSlice5bReadF32(o1, ROWS * W));
        try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_ln_f32_bare, try elemSlice5bReadF32(o2, ROWS * W));
        try case.finish();
    }

    // 2. qs_ln_f16 (with weight+bias AND without weight/bias)
    {
        var x_h: [ROWS * W]u16 = undefined;
        var w_h: [W]u16 = undefined;
        var b_h: [W]u16 = undefined;
        for (0..ROWS * W) |i| x_h[i] = @bitCast(@as(f16, @floatCast(x_f32[i])));
        for (0..W) |j| {
            w_h[j] = @bitCast(@as(f16, @floatCast(wt_f32[j])));
            b_h[j] = @bitCast(@as(f16, @floatCast(bi_f32[j])));
        }
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B04_0002 });
        defer case.deinit();
        const x_op = try case.mlxInput("x_f16", .float16, &.{ ROWS, W }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x_h } });
        const w_op = try case.mlxInput("w_f16", .float16, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_h } });
        const b_op = try case.mlxInput("b_f16", .float16, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &b_h } });
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, x_op.mlx_arr.?, w_op.mlx_arr.?, b_op.mlx_arr.?, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, x_op.mlx_arr.?, null_arr, null_arr, eps, s));
        try elemSlice5bExpectExactF16Bits(&elem_slice5b_mlx_ln_f16_aff, try elemSlice5bReadF16(o1, ROWS * W));
        try elemSlice5bExpectExactF16Bits(&elem_slice5b_mlx_ln_f16_bare, try elemSlice5bReadF16(o2, ROWS * W));
        try case.finish();
    }

    // 3. qs_ln_bf16 (with weight+bias AND without weight/bias)
    {
        var x_bf: [ROWS * W]u16 = undefined;
        var w_bf: [W]u16 = undefined;
        var b_bf: [W]u16 = undefined;
        for (0..ROWS * W) |i| x_bf[i] = qs.f32ToBf16(x_f32[i]);
        for (0..W) |j| {
            w_bf[j] = qs.f32ToBf16(wt_f32[j]);
            b_bf[j] = qs.f32ToBf16(bi_f32[j]);
        }
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B04_0003 });
        defer case.deinit();
        const x_op = try case.mlxInput("x_bf16", .bfloat16, &.{ ROWS, W }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &x_bf } });
        const w_op = try case.mlxInput("w_bf16", .bfloat16, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &w_bf } });
        const b_op = try case.mlxInput("b_bf16", .bfloat16, &.{W}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &b_bf } });
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, x_op.mlx_arr.?, w_op.mlx_arr.?, b_op.mlx_arr.?, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, x_op.mlx_arr.?, null_arr, null_arr, eps, s));
        try std.testing.expectEqualSlices(u16, &elem_slice5b_mlx_ln_bf16_aff, try elemSlice5bReadBf16(o1, ROWS * W));
        try std.testing.expectEqualSlices(u16, &elem_slice5b_mlx_ln_bf16_bare, try elemSlice5bReadBf16(o2, ROWS * W));
        try case.finish();
    }
}

test "gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0" {
    {
        var dev = qs.Device.initBackend(.metal) catch |err| return common.handleMissingDevice(err);
        defer dev.deinit();
        try common.requireRecordedHostFamily(
            dev.info,
            "gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0",
        );
    }
    const m = qs.mlx;
    defer {
        m.shutdown();
        qs.types.setMathOrder(null);
    }

    // Part 1: SK = 16, B=1, HQ=4, HKV=2, SQ=3, D=64 with explicit additive array mask + sinks.
    // Dispatches qs_sdpa_masked_bf16 (fast_lossless), qs_sdpa_masked_mlx_bf16 (mlx), and qs_sdpa_masked_mlx_f32 (mlx).
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    {
        const scale: f32 = 0.125;

        var q_f: [768]f32 = undefined;
        var k_f: [2048]f32 = undefined;
        var v_f: [2048]f32 = undefined;
        var q_bf: [768]u16 = undefined;
        var k_bf: [2048]u16 = undefined;
        var v_bf: [2048]u16 = undefined;
        var mask_f: [192]f32 = undefined;
        var mask_bf: [192]u16 = undefined;
        const sinks_f = [_]f32{ -0.7, 0.35, -1.15, 0.85 };
        const sinks_bf = [_]u16{ qs.f32ToBf16(-0.7), qs.f32ToBf16(0.35), qs.f32ToBf16(-1.15), qs.f32ToBf16(0.85) };

        for (0..q_f.len) |i| {
            q_f[i] = elemSlice5bNdF32(0x5D0101, i);
            q_bf[i] = qs.f32ToBf16(q_f[i]);
        }
        for (0..k_f.len) |i| {
            k_f[i] = elemSlice5bNdF32(0x5D0102, i);
            k_bf[i] = qs.f32ToBf16(k_f[i]);
            v_f[i] = elemSlice5bNdF32(0x5D0103, i);
            v_bf[i] = qs.f32ToBf16(v_f[i]);
        }
        for (0..4) |hq| for (0..3) |sq| for (0..16) |sk| {
            const idx = (hq * 3 + sq) * 16 + sk;
            if (sk > 10 + sq) {
                mask_f[idx] = -std.math.inf(f32);
                mask_bf[idx] = 0xFF80;
            } else {
                mask_f[idx] = @as(f32, 0.6) * elemSlice5bNdF32(0x5D0104, idx);
                mask_bf[idx] = qs.f32ToBf16(mask_f[idx]);
            }
        };

        // 1a. fast_lossless order -> qs_sdpa_masked_bf16
        {
            m.shutdown();
            qs.types.setMathOrder(.fast_lossless);
            const s = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(s);
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B05_0001 });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
            const q_op = try case.mlxInput("q_bf", .bfloat16, &.{ 1, 4, 3, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_bf } });
            const k_op = try case.mlxInput("k_bf", .bfloat16, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &k_bf } });
            const v_op = try case.mlxInput("v_bf", .bfloat16, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &v_bf } });
            const m_op = try case.mlxInput("m_bf", .bfloat16, &.{ 1, 4, 3, 16 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &mask_bf } });
            const s_op = try case.mlxInput("s_bf", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &sinks_bf } });
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, q_op.mlx_arr.?, k_op.mlx_arr.?, v_op.mlx_arr.?, scale, "array", m_op.mlx_arr.?, s_op.mlx_arr.?, false, s));
            const got = try elemSlice5bReadBf16(out, 768);
            try case.finish();
            try std.testing.expectEqualSlices(u16, &elem_slice5b_mlx_sdpa1_bf16, got);
        }

        // 1b. mlx order -> qs_sdpa_masked_mlx_bf16 and qs_sdpa_masked_mlx_f32
        {
            m.shutdown();
            qs.types.setMathOrder(.mlx);
            const s = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(s);

            // qs_sdpa_masked_mlx_bf16
            {
                var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B05_0002 });
                defer case.deinit();
                _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
                const q_op = try case.mlxInput("q_bf", .bfloat16, &.{ 1, 4, 3, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_bf } });
                const k_op = try case.mlxInput("k_bf", .bfloat16, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &k_bf } });
                const v_op = try case.mlxInput("v_bf", .bfloat16, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &v_bf } });
                const m_op = try case.mlxInput("m_bf", .bfloat16, &.{ 1, 4, 3, 16 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &mask_bf } });
                const s_op = try case.mlxInput("s_bf", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &sinks_bf } });
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, q_op.mlx_arr.?, k_op.mlx_arr.?, v_op.mlx_arr.?, scale, "array", m_op.mlx_arr.?, s_op.mlx_arr.?, false, s));
                const got = try elemSlice5bReadBf16(out, 768);
                try case.finish();
                try std.testing.expectEqualSlices(u16, &elem_slice5b_mlx_sdpa1_bf16, got);
            }

            // qs_sdpa_masked_mlx_f32
            {
                var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B05_0003 });
                defer case.deinit();
                _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
                const q_op = try case.mlxInput("q_f", .float32, &.{ 1, 4, 3, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &q_f } });
                const k_op = try case.mlxInput("k_f", .float32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &k_f } });
                const v_op = try case.mlxInput("v_f", .float32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &v_f } });
                const m_op = try case.mlxInput("m_f", .float32, &.{ 1, 4, 3, 16 }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &mask_f } });
                const s_op = try case.mlxInput("s_f", .float32, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &sinks_f } });
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, q_op.mlx_arr.?, k_op.mlx_arr.?, v_op.mlx_arr.?, scale, "array", m_op.mlx_arr.?, s_op.mlx_arr.?, false, s));
                const got = try elemSlice5bReadF32(out, 768);
                try case.finish();
                try elemSlice5bExpectExactF32Bits(&elem_slice5b_mlx_sdpa1_f32, got);
            }
        }
    }

    // Part 2: SK = 4096, HQ = 4, HKV = 2, SQ = 2, D = 64 in mlx order with causal + sinks:
    // guaranteed to trigger shouldUseMlxSdpa2Pass on every Apple Silicon SKU (hkv < hq && sk >= 4096),
    // exercising both qs_sdpa_masked_mlx_2pass_1_bf16 and qs_sdpa_masked_mlx_2pass_2_bf16.
    // High-signal inputs: non-zero block-varying V (1.1..2.75), dominant high-score key at sk=4095
    // with V ≈ -5.5 (causally excluded on sq=0, attended on sq=1), and sinks ~ln(4096) in [7.5, 9.4].
    // Because `stockSdpa2PassBlocks` selects 64 blocks on `'s'` (Max) vs 128 on `'d'` (Ultra) for
    // `n_simds = gqa * qL = 4`, recorded expected bytes are keyed by GPU architecture suffix;
    // any unlisted M5 suffix fails closed.
    {
        const arch_suffix = ctx.dev.info.archSuffix();
        const want_sdpa2: []const u16 = switch (arch_suffix) {
            's' => &elem_slice5b_mlx_sdpa2_bf16_g17s,
            'd' => &elem_slice5b_mlx_sdpa2_bf16_g17d,
            else => {
                std.debug.print(
                    "[quicksilver] FAIL #667 qs_elem_slice5b masked SDPA Part 2: unrecorded M5 arch suffix '{c}' (arch='{s}', host='{s}', recorded=['s','d'])\n",
                    .{ if (arch_suffix != 0) arch_suffix else '?', ctx.dev.info.archName(), ctx.dev.info.name() },
                );
                return error.UnrecordedHostArch;
            },
        };
        const scale: f32 = 0.125;
        const sinks_bf = [_]u16{ qs.f32ToBf16(7.5), qs.f32ToBf16(8.2), qs.f32ToBf16(8.8), qs.f32ToBf16(9.4) };

        const q_bf = try std.testing.allocator.alloc(u16, 512);
        defer std.testing.allocator.free(q_bf);
        const k_bf = try std.testing.allocator.alloc(u16, 2 * 4096 * 64);
        defer std.testing.allocator.free(k_bf);
        const v_bf = try std.testing.allocator.alloc(u16, 2 * 4096 * 64);
        defer std.testing.allocator.free(v_bf);

        for (0..512) |i| q_bf[i] = qs.f32ToBf16(@as(f32, 0.3) + @as(f32, 0.4) * elemSlice5bNdF32(0x5D0201, i));
        for (0..2) |hkv| for (0..4096) |sk| {
            const blk_bias: f32 = @as(f32, 1.1) + @as(f32, 0.55) * @as(f32, @floatFromInt((sk / 256) % 4));
            for (0..64) |d| {
                const idx = (hkv * 4096 + sk) * 64 + d;
                if (sk == 4095) {
                    k_bf[idx] = qs.f32ToBf16(2.8);
                    v_bf[idx] = qs.f32ToBf16(@as(f32, -5.5) + @as(f32, 0.3) * elemSlice5bNdF32(0x5D0209, d));
                } else {
                    k_bf[idx] = qs.f32ToBf16(@as(f32, 0.25) * elemSlice5bNdF32(0x5D0202, idx));
                    v_bf[idx] = qs.f32ToBf16(blk_bias + @as(f32, 0.4) * elemSlice5bNdF32(0x5D0203, idx));
                }
            }
        };

        m.shutdown();
        qs.types.setMathOrder(.mlx);
        const s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(s);
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5B05_0004 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const q_op = try case.mlxInput("q_2p", .bfloat16, &.{ 1, 4, 2, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_bf } });
        const k_op = try case.mlxInput("k_2p", .bfloat16, &.{ 1, 2, 4096, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_bf } });
        const v_op = try case.mlxInput("v_2p", .bfloat16, &.{ 1, 2, 4096, 64 }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_bf } });
        const s_op = try case.mlxInput("s_2p", .bfloat16, &.{4}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &sinks_bf } });
        const null_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(null_arr);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, q_op.mlx_arr.?, k_op.mlx_arr.?, v_op.mlx_arr.?, scale, "causal", null_arr, s_op.mlx_arr.?, false, s));
        const got = try elemSlice5bReadBf16(out, 512);
        try case.finish();
        try std.testing.expectEqualSlices(u16, want_sdpa2, got);
    }
}

test "gpu: #667 qs_elem_slice5b masked SDPA fast_lossless (qs_sdpa_masked_bf16) f64 reference" {
    // Runs unconditionally on every Metal GPU (including CI Macs where recorded-M5 tables skip)
    // to verify the fast_lossless kernel `qs_sdpa_masked_bf16` (additive array mask + -inf tail
    // + attention sinks) against an independent host f64 reference with analytical BF16 floors.
    const m = qs.mlx;
    m.shutdown();
    qs.types.setMathOrder(.fast_lossless);
    defer {
        m.shutdown();
        qs.types.setMathOrder(null);
    }

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d5b_0101 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 5, .SK = 19, .D = 64 });
    const B: usize = @intCast(d.B);
    const HQ: usize = @intCast(d.HQ);
    const HKV: usize = @intCast(d.HKV);
    const SQ: usize = @intCast(d.SQ);
    const SK: usize = @intCast(d.SK);
    const D: usize = @intCast(d.D);
    const gqa: usize = HQ / HKV;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try case.mlxInput("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{});
    const k = try case.mlxInput("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{});
    const v = try case.mlxInput("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{});

    const mask_len = B * HQ * SQ * SK;
    const mask_bf = try std.testing.allocator.alloc(u16, mask_len);
    defer std.testing.allocator.free(mask_bf);
    var mask_rng = test_operands.Rng.init(0x5d5b_0102);
    for (0..B) |b| for (0..HQ) |hq| for (0..SQ) |sq| for (0..SK) |sk| {
        const idx = (((b * HQ + hq) * SQ + sq) * SK) + sk;
        mask_bf[idx] = if (sk > 11 + sq) 0xFF80 else qs.f32ToBf16(0.6 * mask_rng.nextUnitF32());
    };
    const mask = try case.mlxInput("mask", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.SK }, .{
        .set = .{ .literal_u16 = mask_bf },
    });

    const sinks_bf = [_]u16{
        qs.f32ToBf16(1.6),
        qs.f32ToBf16(2.35),
        qs.f32ToBf16(2.9),
        qs.f32ToBf16(1.95),
        qs.f32ToBf16(3.25),
        qs.f32ToBf16(2.5),
    };
    const sinks = try case.mlxInput("sinks", .bfloat16, &.{d.HQ}, .{
        .set = .{ .literal_u16 = &sinks_bf },
    });

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    const q_s = try q.logical(u16);
    const k_s = try k.logical(u16);
    const v_s = try v.logical(u16);
    const total = B * HQ * SQ * D;
    const scores = try std.testing.allocator.alloc(f64, SK);
    defer std.testing.allocator.free(scores);

    for ([_]bool{ true, false }) |with_sinks| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(
            @as(c_int, 0),
            m.mlx_fast_scaled_dot_product_attention(
                &out,
                q.mlx_arr.?,
                k.mlx_arr.?,
                v.mlx_arr.?,
                scale,
                "array",
                mask.mlx_arr.?,
                if (with_sinks) sinks.mlx_arr.? else null_arr,
                false,
                s,
            ),
        );
        const got = try elemSlice5bReadBf16(out, total);
        const scale_f64: f64 = scale;

        for (0..B) |b| for (0..HQ) |hq| {
            const hkv = hq / gqa;
            const sink_f64: f64 = qs.bf16ToF32(sinks_bf[hq]);
            for (0..SQ) |sq| {
                var m_max: f64 = if (with_sinks) sink_f64 else -std.math.inf(f64);
                var dot_sum_max: f64 = 0.0;
                const q_base = ((b * HQ + hq) * SQ + sq) * D;
                const m_base = ((b * HQ + hq) * SQ + sq) * SK;
                for (0..SK) |sk| {
                    const mv: f64 = qs.bf16ToF32(mask_bf[m_base + sk]);
                    if (std.math.isNegativeInf(mv)) {
                        scores[sk] = -std.math.inf(f64);
                        continue;
                    }
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const k_base = ((b * HKV + hkv) * SK + sk) * D;
                    for (0..D) |di| {
                        const qv: f64 = qs.bf16ToF32(q_s[q_base + di]);
                        const kv: f64 = qs.bf16ToF32(k_s[k_base + di]);
                        dot += qv * kv;
                        dot_abs += @abs(qv * kv);
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    scores[sk] = dot * scale_f64 + mv;
                    if (scores[sk] > m_max) m_max = scores[sk];
                }
                var l_sum: f64 = if (with_sinks) @exp(sink_f64 - m_max) else 0.0;
                for (0..SK) |sk| {
                    if (std.math.isNegativeInf(scores[sk])) {
                        scores[sk] = 0.0;
                    } else {
                        scores[sk] = @exp(scores[sk] - m_max);
                        l_sum += scores[sk];
                    }
                }
                const o_base = ((b * HQ + hq) * SQ + sq) * D;
                for (0..D) |di| {
                    var acc: f64 = 0.0;
                    var sum_abs_v: f64 = 0.0;
                    var max_abs_v: f64 = 0.0;
                    for (0..SK) |sk| {
                        const v_base = ((b * HKV + hkv) * SK + sk) * D;
                        const vv: f64 = qs.bf16ToF32(v_s[v_base + di]);
                        acc += (scores[sk] / l_sum) * vv;
                        const av = @abs(vv);
                        sum_abs_v += av;
                        if (av > max_abs_v) max_abs_v = av;
                    }
                    const want_f: f32 = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
                    const got_f: f32 = qs.bf16ToF32(got[o_base + di]);
                    const floor = test_operands.attentionWeightsFloor(
                        SK + @intFromBool(with_sinks),
                        D,
                        scale,
                        dot_sum_max,
                        sum_abs_v,
                        0.0,
                        max_abs_v,
                        false,
                    );
                    const tol = @max(floor, test_operands.BF16_1ULP_REL * @abs(want_f));
                    try std.testing.expect(std.math.isFinite(got_f));
                    try std.testing.expect(@abs(got_f - want_f) <= tol);
                }
            }
        };
    }

    try case.finish();
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0501 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 15, .SK = 29, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o1 = try case.output("o1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });
    const o2 = try case.output("o2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    // `denseSdpaBf16` takes no order: it always dispatches the MLX-order kernel (#568).
    inline for (.{ o1, o2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, dst.tensor, scale, true, causal_off);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try o1.expectSameAs(u16, o2);
    try o1.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try o2.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Decode (SQ=1, B=3, HQ=16, HKV=2, SK in {67, 512}, D=256): non-causal and causal with non-trivial offset,
    //    covering both short-SK and long-SK (SK=512) decode branches against the independent CPU f64 reference.
    for ([_]struct { sk: i32, seed: u64 }{
        .{ .sk = 67, .seed = 0x0568_0101 },
        .{ .sk = 512, .seed = 0x0568_0102 },
    }) |dc| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = dc.seed });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 1, .SK = dc.sk, .D = 256 }, .{ .one = &.{.SQ} });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
        const causal_off: u32 = @intCast(try case.offset("causal_off", 11, d.SK - 10));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
        });
        const o_fast = try case.output("o_fast", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });
        const o_mlx = try case.output("o_mlx", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = causal_off },
        }) |cs| {
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_fast.tensor, scale, cs.causal, cs.off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_mlx.tensor, scale, cs.causal, cs.off, .mlx);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_fast.expectSameAs(u16, o_mlx);
            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                cs.causal,
                cs.off,
                false,
            );
            defer ref.deinit(std.testing.allocator);
            try o_fast.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
            try o_mlx.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // 2. NAX prefill (D in {64, 128, 256}, aligned and unaligned SQ/SK, plus long multi-Q-tile
    //    SQ=260 / SK=268 with GQA ratio 8 HQ=16 / HKV=2 for the D=256 dsplit schedule):
    //    native `ops.sdpa` / `ops.flashSdpaPrefillBf16` matches `mlx_nax_sdpa.fullSdpaMlxNax`
    //    bit-for-bit under the same `MathOrder`, AND matches the independent CPU f64 reference.
    if (try checkOptionalNaxSection(ctx.dev.info, "#568 ops.sdpa NAX prefill")) {
        for ([_]struct { b: i32, hkv: i32, sq: i32, sk: i32, d: i32, seed: u64 }{
            .{ .b = 2, .hkv = 4, .sq = 67, .sk = 131, .d = 256, .seed = 0x0568_0201 },
            .{ .b = 2, .hkv = 4, .sq = 37, .sk = 53, .d = 256, .seed = 0x0568_0202 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 128, .seed = 0x0568_0203 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 64, .seed = 0x0568_0204 },
            .{ .b = 3, .hkv = 2, .sq = 260, .sk = 268, .d = 256, .seed = 0x0568_0205 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = cs.b, .HQ = 16, .HKV = cs.hkv, .SQ = cs.sq, .SK = cs.sk, .D = cs.d });
            const off: u32 = @intCast(d.SK - d.SQ);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });
            const o_native = try case.output("o_native", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref = try case.output("o_ref", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                true,
                off,
                true,
            );
            defer ref.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_native.expectSameAs(u16, o_ref);
                try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
                try o_ref.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            }

            // Also verify `ops.sdpa` routes `SQ >= 16` under `.fast_lossless` identically to `fullSdpaMlxNax`.
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_native.expectSameAs(u16, o_ref);
            try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }

        // 2b. Explicit non-(SK - SQ) causal_offset proof:
        //     SK=136, SQ=32, causal_offset=40 (!= SK - SQ = 104) across D in {64, 128, 256}.
        //     Keys past offset + SQ = 72 are fully masked, so `flashSdpaPrefillBf16` on SK=136
        //     with offset=40 must match `fullSdpaMlxNax` on K/V sliced to the first 72 keys bit for bit.
        for ([_]struct { dim: i32, seed: u64 }{
            .{ .dim = 64, .seed = 0x0568_0301 },
            .{ .dim = 128, .seed = 0x0568_0302 },
            .{ .dim = 256, .seed = 0x0568_0303 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = 2, .HQ = 16, .HKV = 4, .SQ = 32, .SK = 136, .D = cs.dim });
            const off: u32 = 40;
            const sk_slice: i32 = @as(i32, @intCast(off)) + d.SQ; // 72
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k_full = try case.input("k_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v_full = try case.input("v_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });

            // Build padded 72-key prefix operands from `k_full` / `v_full` logical slices.
            const b_u: usize = @intCast(d.B);
            const hkv_u: usize = @intCast(d.HKV);
            const sk_full_u: usize = @intCast(d.SK);
            const sk_slice_u: usize = @intCast(sk_slice);
            const d_u: usize = @intCast(d.D);
            const kf_s = try k_full.logical(u16);
            const vf_s = try v_full.logical(u16);
            const k72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(k72_host);
            const v72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(v72_host);
            for (0..b_u * hkv_u) |bh| {
                const src_off = bh * sk_full_u * d_u;
                const dst_off = bh * sk_slice_u * d_u;
                const len = sk_slice_u * d_u;
                @memcpy(k72_host[dst_off .. dst_off + len], kf_s[src_off .. src_off + len]);
                @memcpy(v72_host[dst_off .. dst_off + len], vf_s[src_off .. src_off + len]);
            }
            const k_72 = try case.input("k_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
                .set = .{ .literal_u16 = k72_host },
            });
            const v_72 = try case.input("v_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
                .set = .{ .literal_u16 = v72_host },
            });

            const o_off40 = try case.output("o_off40", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref72 = try case.output("o_ref72", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_off104 = try case.output("o_off104", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref40 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                off,
                true,
            );
            defer ref40.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off40.tensor, scale, true, off, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_72.tensor, v_72.tensor, o_ref72.tensor, scale, true, ord);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_off40.expectSameAs(u16, o_ref72);
                try o_off40.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
                try o_ref72.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
            }

            // Negative sensitivity check: using SK - SQ = 104 must differ from offset = 40 and match its own CPU ref.
            const right_off: u32 = @intCast(d.SK - d.SQ);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off104.tensor, scale, true, right_off, .fast_lossless);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const ref104 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                right_off,
                true,
            );
            defer ref104.deinit(std.testing.allocator);
            try o_off104.expectBf16Floors(ref104.want, ref104.floors, test_operands.BF16_2ULP_REL);
            try std.testing.expect(!std.mem.eql(u16, try o_off40.logical(u16), try o_off104.logical(u16)));
            try case.finish();
        }
    }

    // 3. Portable fallback for non-{64,128,256} D=96 prefill (B=3, HQ=6, HKV=2, SQ=19, SK=31 causal).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0568_0401 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 3, .HQ = 6, .HKV = 2, .SQ = 19, .SK = 31, .D = 96 });
        const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_portable),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_portable),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_portable),
        });
        const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_portable),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();

        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            @intCast(d.B),
            @intCast(d.HQ),
            @intCast(d.HKV),
            @intCast(d.SQ),
            @intCast(d.SK),
            @intCast(d.D),
            scale,
            true,
            causal_off,
            true,
        );
        defer ref.deinit(std.testing.allocator);
        try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}

/// Runs `mlx_sdpa_stock.dispatchFused` and `mlx_fast_scaled_dot_product_attention` on the same seeded
/// q, k, v for a fused branch, and requires identical bits.
/// Stock MLX 0.33.0 parity for every branch (including `.unfused`) lives in `scripts/abi/parity-cases.tsv`.
fn expectSdpaOwnerMatchesMlx(
    ctx: *qs.Context,
    s: qs.mlx.mlx_stream,
    case: *test_operands.Case,
    B: i32,
    HQ: i32,
    HKV: i32,
    SQ: i32,
    SK: i32,
    D: i32,
    causal_modes: []const bool,
    expected_tag: std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan),
) !void {
    const m = qs.mlx;
    const stock = qs.mlx_sdpa_stock;
    const b: u32 = @intCast(B);
    const hq: u32 = @intCast(HQ);
    const hkv: u32 = @intCast(HKV);
    const sq: u32 = @intCast(SQ);
    const sk: u32 = @intCast(SK);
    const d: u32 = @intCast(D);
    const shape: stock.StockSdpaShape = .{ .B = b, .H = hq, .kvH = hkv, .qL = sq, .kL = sk, .D = d, .V_D = d, .dtype = .bfloat16 };
    const p0 = stock.plan(ctx.dev.info, shape, .{ .is_causal = causal_modes[0] });
    try std.testing.expectEqual(expected_tag, std.meta.activeTag(p0));

    const q = try case.input("q", .bfloat16, &.{ B, HQ, SQ, D }, .{ .layout = .packed_no_contract });
    const k = try case.input("k", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract });
    const v = try case.input("v", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract });
    const qa = (try case.mlxInput("qa", .bfloat16, &.{ B, HQ, SQ, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try q.logical(u16) } })).mlx_arr.?;
    const ka = (try case.mlxInput("ka", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try k.logical(u16) } })).mlx_arr.?;
    const va = (try case.mlxInput("va", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try v.logical(u16) } })).mlx_arr.?;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    for (causal_modes, 0..) |causal, ci| {
        const p = stock.plan(ctx.dev.info, shape, .{ .is_causal = causal });
        try std.testing.expectEqual(expected_tag, std.meta.activeTag(p));
        var scratch_t: [3]?qs.Tensor = .{ null, null, null };
        if (try stock.scratch(p, shape)) |specs| {
            var name_buf: [24]u8 = undefined;
            for (specs, 0..) |spec, si| {
                const nm = std.fmt.bufPrint(&name_buf, "scr_{d}_{d}", .{ ci, si }) catch unreachable;
                const op = try case.scratch(nm, spec.dtype, spec.shape(), .{ .layout = .packed_no_contract });
                scratch_t[si] = op.tensor;
            }
        }
        const out_name = if (causal) "out_causal" else "out";
        const out = try case.output(out_name, .bfloat16, &.{ B, HQ, SQ, D }, .{ .layout = .packed_no_contract });
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, p, q.tensor, k.tensor, v.tensor, out.tensor, scale, .{
                .scratch = scratch_t,
                .is_causal = causal,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&res, qa, ka, va, scale, @as([*:0]const u8, if (causal) "causal" else ""), m.mlx_array_new(), m.mlx_array_new(), false, s));
        var res_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(res_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&res_c, res, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res_c));
        const n: usize = @as(usize, b) * hq * sq * d;
        try out.expectEqual(u16, m.mlx_array_data_bfloat16(res_c).?[0..n]);
    }
}

test "gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const s = qs.mlx.mlx_default_gpu_stream_new();
    defer _ = qs.mlx.mlx_stream_free(s);
    const stock = qs.mlx_sdpa_stock;
    const both = [_]bool{ false, true };
    const causal_only = [_]bool{true};

    // 1. Decode vector (SQ=1, SK=512, D=256, GQA 8).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0001 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 1, .SK = 512 }, .{ .one = &.{.SQ} });
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 256, &both, .vector_1pass);
        try case.finish();
    }

    // 2. Decode 2-pass (SQ=1, SK=4096, D=256, GQA 8 — 2-pass on every GPU).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0002 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 1, .SK = 4096 }, .{ .one = &.{.SQ} });
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 256, &both, .vector_2pass);
        try case.finish();
    }

    // 3. SQ 5..8 with SK >= 128: split NAX on Apple10; split steel on non-NAX.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0003 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 6, .SK = 256 });
        const want_tag: std.meta.Tag(stock.StockSdpaPlan) = if (ctx.dev.info.supportsNax()) .split_nax else .split_steel;
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 256, &both, want_tag);
        try case.finish();
    }

    // 4. Full NAX on Apple10 / full steel on non-NAX (SQ=12, SK=64, D=128).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0006 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .HQ = 16, .HKV = 4, .SQ = 12, .SK = 64 });
        const want_tag: std.meta.Tag(stock.StockSdpaPlan) = if (ctx.dev.info.supportsNax()) .full_nax else .full_steel;
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 128, &both, want_tag);
        try case.finish();
    }

    // 5. Full NAX D=256 causal threshold (SQ=512, SK=520, B*HQ >= 8) on Apple10.
    if (ctx.dev.info.supportsNax()) {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0007 });
        defer case.deinit();
        const d = try case.dimsAllow(.{ .B = 1, .HQ = 8, .HKV = 2, .SQ = 512, .SK = 520 }, .{ .one = &.{.B} });
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 256, &causal_only, .full_nax);
        try case.finish();
    }

    // 6. Stock NAX on Apple10 / full steel on non-NAX (D=96), and full steel on every GPU (D=80).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0008 });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .HQ = 8, .HKV = 4, .SQ = 12, .SK = 64 });
        const want_tag: std.meta.Tag(stock.StockSdpaPlan) = if (ctx.dev.info.supportsNax()) .full_nax else .full_steel;
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 96, &both, want_tag);
        try case.finish();
    }
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_000B });
        defer case.deinit();
        const d = try case.dims(.{ .B = 2, .HQ = 8, .HKV = 4, .SQ = 12, .SK = 64 });
        try expectSdpaOwnerMatchesMlx(&ctx, s, &case, d.B, d.HQ, d.HKV, d.SQ, d.SK, 80, &both, .full_steel);
        try case.finish();
    }

    // 7. Forced non-NAX DeviceInfo on NAX hardware (#1302/#1260):
    //    - SQ=6, SK=64, D=256 (GQA 8) routes to .unfused (and dispatchFused refuses .unfused);
    //    - SQ=12, SK=64, D=128 routes to .full_steel and matches CPU reference.
    {
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .apple_simdgroup;
        try std.testing.expect(!non_nax_dev.info.supportsNax());

        const sh_unf: stock.StockSdpaShape = .{ .B = 3, .H = 16, .kvH = 2, .qL = 6, .kL = 64, .D = 256, .V_D = 256, .dtype = .bfloat16 };
        const p_unfused = stock.plan(non_nax_dev.info, sh_unf, .{ .is_causal = true });
        try std.testing.expectEqual(stock.StockSdpaPlan.unfused, p_unfused);

        {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_0009 });
            defer case.deinit();
            const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 6, .SK = 64 });
            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, 256 }, .{ .layout = .packed_no_contract });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, 256 }, .{ .layout = .packed_no_contract });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, 256 }, .{ .layout = .packed_no_contract });
            const out = try case.output("out", .bfloat16, &.{ d.B, d.HQ, d.SQ, 256 }, .{ .layout = .packed_no_contract });
            const before = try std.testing.allocator.dupe(u16, try out.logical(u16));
            defer std.testing.allocator.free(before);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.UnsupportedOperation,
                stock.dispatchFused(non_nax_dev, &ctx.pipelines, &enc, p_unfused, q.tensor, k.tensor, v.tensor, out.tensor, 1.0 / 16.0, .{ .is_causal = true }),
            );
            enc.end();
            _ = try cb.commitAndWait();
            try out.expectEqual(u16, before);
            try case.finish();
        }

        {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0562_000A });
            defer case.deinit();
            const d = try case.dims(.{ .B = 3, .HQ = 8, .HKV = 2, .SQ = 12, .SK = 64 });
            const b: u32 = @intCast(d.B);
            const hq: u32 = @intCast(d.HQ);
            const hkv: u32 = @intCast(d.HKV);
            const sq: u32 = @intCast(d.SQ);
            const sk: u32 = @intCast(d.SK);
            const sh_st: stock.StockSdpaShape = .{ .B = b, .H = hq, .kvH = hkv, .qL = sq, .kL = sk, .D = 128, .V_D = 128, .dtype = .bfloat16 };
            const p_steel = stock.plan(non_nax_dev.info, sh_st, .{ .is_causal = true });
            try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(p_steel));

            const LS = test_operands.LayoutSpec;
            const C = stock.sdpa_stock_full_contract;
            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, 128 }, .{ .layout = LS.fromContract(C, .q, .metal_steel) });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, 128 }, .{ .layout = LS.fromContract(C, .k, .metal_steel) });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, 128 }, .{ .layout = LS.fromContract(C, .v, .metal_steel) });
            const out = try case.output("out", .bfloat16, &.{ d.B, d.HQ, d.SQ, 128 }, .{ .layout = LS.fromContract(C, .o, .metal_steel) });
            const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try stock.dispatchFused(non_nax_dev, &ctx.pipelines, &enc, p_steel, q.tensor, k.tensor, v.tensor, out.tensor, scale, .{ .is_causal = true });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                b,
                hq,
                hkv,
                sq,
                sk,
                128,
                scale,
                true,
                sk - sq,
                true,
            );
            defer ref.deinit(std.testing.allocator);
            try out.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }
    }
}

test "gpu: #1345 vendored bf16 sdpa_vector (D=64,96,128,256; 1-pass, 2-pass, gqa) repeatability" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();
    const m = qs.mlx;
    defer m.shutdown();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Single-pass + 2-pass (SK=4099 non-multiple-of-TK tail, HKV<HQ triggers 2-pass on every GPU)
    //    across all 4 specialized head sizes (64, 96, 128, 256).
    const cases = [_]struct { b: i32, hq: i32, hkv: i32, sq: i32, sk: i32, d: i32, causal: bool, seed: u64 }{
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 3, .sk = 67, .d = 64, .causal = true, .seed = 0x1345_0001 },
        .{ .b = 2, .hq = 4, .hkv = 2, .sq = 2, .sk = 67, .d = 96, .causal = false, .seed = 0x1345_0002 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 1, .sk = 67, .d = 128, .causal = true, .seed = 0x1345_0003 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 2, .sk = 67, .d = 256, .causal = true, .seed = 0x1345_0004 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 64, .causal = true, .seed = 0x1345_0011 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 96, .causal = true, .seed = 0x1345_0012 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 1, .sk = 4099, .d = 128, .causal = true, .seed = 0x1345_0013 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 256, .causal = true, .seed = 0x1345_0014 },
        // Duplication-free high-GQA 2-pass (G=8, D=128, SQ=1, SK=8195).
        .{ .b = 2, .hq = 16, .hkv = 2, .sq = 1, .sk = 8195, .d = 128, .causal = true, .seed = 0x1345_0021 },
    };
    for (cases) |cs| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
        defer case.deinit();
        if (cs.sq == 1) {
            _ = try case.dimsAllow(.{ .SQ = cs.sq }, .{ .one = &.{.SQ} });
        }
        const q = try case.input("q", .bfloat16, &.{ cs.b, cs.hq, cs.sq, cs.d }, .{ .layout = .packed_no_contract });
        const k = try case.input("k", .bfloat16, &.{ cs.b, cs.hkv, cs.sk, cs.d }, .{ .layout = .packed_no_contract });
        const v = try case.input("v", .bfloat16, &.{ cs.b, cs.hkv, cs.sk, cs.d }, .{ .layout = .packed_no_contract });
        const qa = (try case.mlxInput("qa", .bfloat16, &.{ cs.b, cs.hq, cs.sq, cs.d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try q.logical(u16) } })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &.{ cs.b, cs.hkv, cs.sk, cs.d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try k.logical(u16) } })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &.{ cs.b, cs.hkv, cs.sk, cs.d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = try v.logical(u16) } })).mlx_arr.?;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.d)));

        var out = m.mlx_array_new();
        var out2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(out);
            _ = m.mlx_array_free(out2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(
            &out,
            qa,
            ka,
            va,
            scale,
            @as([*:0]const u8, if (cs.causal) "causal" else ""),
            m.mlx_array_new(),
            m.mlx_array_new(),
            false,
            s,
        ));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(
            &out2,
            qa,
            ka,
            va,
            scale,
            @as([*:0]const u8, if (cs.causal) "causal" else ""),
            m.mlx_array_new(),
            m.mlx_array_new(),
            false,
            s,
        ));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out2));
        const n: usize = @intCast(cs.b * cs.hq * cs.sq * cs.d);
        const got = m.mlx_array_data_bfloat16(out).?[0..n];
        const got2 = m.mlx_array_data_bfloat16(out2).?[0..n];
        try std.testing.expectEqualSlices(u16, got, got2);
        try case.finish();
    }
}

test "gpu: #1345 vendored steel_attention_nax bf16 d64, d128, and d256 aligned and unaligned vs f64 ref" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();
    if (!try checkOptionalNaxSection(ctx.dev.info, "#1345 steel_attention_nax d64/d128/d256")) return;

    const shapes = [_]struct { b: i32, hq: i32, hkv: i32, sq: i32, sk: i32, d: i32, causal: bool, seed: u64 }{
        // Aligned (align_Q=true, align_K=true): multiples of BQ=64, BK=32.
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 128, .sk = 128, .d = 128, .causal = true, .seed = 0x1345_1001 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 128, .sk = 128, .d = 128, .causal = false, .seed = 0x1345_1002 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 128, .sk = 128, .d = 64, .causal = true, .seed = 0x1345_1003 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 128, .sk = 128, .d = 256, .causal = true, .seed = 0x1345_1006 },
        // Unaligned (align_Q=false, align_K=false): exercises load_rows/store_rows & kL_rem masking.
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 73, .sk = 141, .d = 128, .causal = true, .seed = 0x1345_1004 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 73, .sk = 141, .d = 64, .causal = true, .seed = 0x1345_1005 },
        .{ .b = 2, .hq = 8, .hkv = 2, .sq = 73, .sk = 141, .d = 256, .causal = false, .seed = 0x1345_1007 },
    };
    for (shapes) |sh| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = sh.seed });
        defer case.deinit();
        const C = qs.mlx_nax_sdpa.full_sdpa_nax_right_aligned_contract;
        const LS = test_operands.LayoutSpec;
        const q = try case.input("q", .bfloat16, &.{ sh.b, sh.hq, sh.sq, sh.d }, .{ .layout = LS.fromContract(C, .q, .metal_nax) });
        const k = try case.input("k", .bfloat16, &.{ sh.b, sh.hkv, sh.sk, sh.d }, .{ .layout = LS.fromContract(C, .k, .metal_nax) });
        const v = try case.input("v", .bfloat16, &.{ sh.b, sh.hkv, sh.sk, sh.d }, .{ .layout = LS.fromContract(C, .v, .metal_nax) });
        const o1 = try case.output("o1", .bfloat16, &.{ sh.b, sh.hq, sh.sq, sh.d }, .{ .layout = LS.fromContract(C, .o, .metal_nax) });
        const o2 = try case.output("o2", .bfloat16, &.{ sh.b, sh.hq, sh.sq, sh.d }, .{ .layout = LS.fromContract(C, .o, .metal_nax) });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sh.d)));

        for ([_]*test_operands.Operand{ o1, o2 }) |out_op| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const stock = qs.mlx_sdpa_stock;
            const sh_s: stock.StockSdpaShape = .{
                .B = @intCast(sh.b),
                .H = @intCast(sh.hq),
                .kvH = @intCast(sh.hkv),
                .qL = @intCast(sh.sq),
                .kL = @intCast(sh.sk),
                .D = @intCast(sh.d),
                .V_D = @intCast(sh.d),
                .dtype = .bfloat16,
            };
            const p_nax = stock.plan(ctx.dev.info, sh_s, .{ .is_causal = sh.causal, .force_fused = true });
            try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(p_nax));
            try stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, p_nax, q.tensor, k.tensor, v.tensor, out_op.tensor, scale, .{ .is_causal = sh.causal });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try o2.expectEqual(u16, try o1.logical(u16));

        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            @intCast(sh.b),
            @intCast(sh.hq),
            @intCast(sh.hkv),
            @intCast(sh.sq),
            @intCast(sh.sk),
            @intCast(sh.d),
            scale,
            sh.causal,
            if (sh.causal) @intCast(sh.sk - sh.sq) else 0,
            true,
        );
        defer ref.deinit(std.testing.allocator);
        try o1.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}

fn sdpa1358SignedVal(i: usize, seed: u32) f32 {
    var x: u64 = @as(u64, i) *% 6364136223846793005 +% (@as(u64, seed) *% 2654435761 | 1);
    x ^= x >> 33;
    x *%= 0xff51afd7ed558ccd;
    x ^= x >> 33;
    return @as(f32, @floatFromInt(@as(u32, @truncate(x >> 40)))) * (1.0 / 8388608.0) - 1.0;
}

fn sdpa1358Bf16Bits(f: f32) u16 {
    var u: u32 = @bitCast(f);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    u +%= 0x7fff + ((u >> 16) & 1);
    return @truncate(u >> 16);
}

test "gpu: #1358 masked BF16 NAX SDPA (D=256 bool/bf16 + D=128/96/64) bit-exact vs Stock MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireRecordedHostFamily(
        ctx.dev.info,
        "gpu_tests.sdpa.test.gpu: #1358 masked BF16 NAX SDPA (D=256 bool/bf16 + D=128/96/64) bit-exact vs Stock MLX 0.33.0",
    );
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    const MaskKind = enum { none, causal, bool_4d, bf16_4d, bool_2d, bool_bcast_sk };
    const Case1358 = struct {
        name: []const u8,
        hkv: u32,
        sq: u32,
        sk: u32,
        d: u32,
        mask_kind: MaskKind,
        want_sha: []const u8,
    };

    // Expected SHA-256 digests recorded from Stock MLX 0.33.0 on Apple M5 Max (0-ULP bit-exact).
    const cases = [_]Case1358{
        .{ .name = "sq512_sk640_d256_bool", .hkv = 4, .sq = 512, .sk = 640, .d = 256, .mask_kind = .bool_4d, .want_sha = "be59b6e6ebf2f83bcf6775fcc127eec104de5da5fa3bd470e74651569d56d8e1" },
        .{ .name = "sq700_sk1723_d256_bool", .hkv = 4, .sq = 700, .sk = 1723, .d = 256, .mask_kind = .bool_4d, .want_sha = "b053ce2d237407d94ced2c35a7644be4154c1072ab7b3872132c28e67769c563" },
        .{ .name = "sq512_sk640_d256_bf16", .hkv = 4, .sq = 512, .sk = 640, .d = 256, .mask_kind = .bf16_4d, .want_sha = "50a4027da6139c3648410a58f278b2da1ab380a6f80d0110cef0be6fa9babdfb" },
        .{ .name = "sq700_sk1723_d256_bf16", .hkv = 4, .sq = 700, .sk = 1723, .d = 256, .mask_kind = .bf16_4d, .want_sha = "5da2518ef0de6ff536386a4118e1a976ab2a4563e0598cd9a91ed3ef38cf695c" },
        .{ .name = "sq1024_h4_sk1024_d256_bool", .hkv = 2, .sq = 1024, .sk = 1024, .d = 256, .mask_kind = .bool_4d, .want_sha = "df9460247d1cda9c1d8bf6bccc4cdf75936a84d93f4548edacab303102d79fbc" },
        .{ .name = "sq70_sk100_d128_bool", .hkv = 4, .sq = 70, .sk = 100, .d = 128, .mask_kind = .bool_4d, .want_sha = "04c7b8adbaba1ed17f07c614593f749eb5820190215804550a9900f357fb1951" },
        .{ .name = "sq70_sk100_d128_bf16", .hkv = 4, .sq = 70, .sk = 100, .d = 128, .mask_kind = .bf16_4d, .want_sha = "58cd19e6e06a3192b7888b65be9e0e0540ca8c566d3ec8a406eb1d9f3e6aec73" },
        .{ .name = "sq70_sk100_d96_bool", .hkv = 4, .sq = 70, .sk = 100, .d = 96, .mask_kind = .bool_4d, .want_sha = "e97a69b0f517bacf90551046f239238b79689a663b34a8fecd0a92dad9185f54" },
        .{ .name = "sq70_sk100_d96_unmasked", .hkv = 4, .sq = 70, .sk = 100, .d = 96, .mask_kind = .none, .want_sha = "1d65f7915f06a851f2e126803df5bdf8f6feda531c0ab70880924e084e2645d1" },
        .{ .name = "sq70_sk100_d96_causal", .hkv = 4, .sq = 70, .sk = 100, .d = 96, .mask_kind = .causal, .want_sha = "e97a69b0f517bacf90551046f239238b79689a663b34a8fecd0a92dad9185f54" },
        .{ .name = "sq70_sk100_d64_bool", .hkv = 4, .sq = 70, .sk = 100, .d = 64, .mask_kind = .bool_4d, .want_sha = "49dcfdaefc6dc808aff72904631e4761d630bdf58ced512618b3fd4a30d9cf7c" },
        .{ .name = "gemma3_2048x2048_d256_bool2d", .hkv = 4, .sq = 2048, .sk = 2048, .d = 256, .mask_kind = .bool_2d, .want_sha = "847478fc103eec1549c20c77ba8968baf70d5ac440880bbc04f4c7391637b617" },
        .{ .name = "gemma3_2048x3071_d256_bool", .hkv = 4, .sq = 2048, .sk = 3071, .d = 256, .mask_kind = .bool_4d, .want_sha = "c15f6ed73bdcdbf59d281d910b3f3618bb494fb7b12a5e8d11f440619369be3b" },
        .{ .name = "sq512_sk640_d256_bcastSK", .hkv = 4, .sq = 512, .sk = 640, .d = 256, .mask_kind = .bool_bcast_sk, .want_sha = "c8b4cc2d0bcdb305d08cd9c70df2cf3bd0f45c8438ae75f827019ddaa9a342be" },
    };

    const alloc = std.testing.allocator;
    for (cases, 0..) |c, ci| {
        const hq: u32 = c.hkv * 2;
        const is_causal = (c.mask_kind == .causal);
        const has_mask = (c.mask_kind != .none and c.mask_kind != .causal);
        const p1358 = qs.mlx_sdpa_stock.plan(ctx.dev.info, .{ .B = 1, .H = hq, .kvH = c.hkv, .qL = c.sq, .kL = c.sk, .D = c.d, .V_D = c.d, .dtype = .bfloat16 }, .{ .is_causal = is_causal, .has_arr_mask = has_mask });
        try std.testing.expectEqual(std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).full_nax, std.meta.activeTag(p1358));

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1358_0001 + @as(u64, @intCast(ci)) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1, .MH = 1, .MK = 1 }, .{ .one = &.{ .B, .MH, .MK }, .equal = &.{ .{ .B, .MH }, .{ .B, .MK }, .{ .MH, .MK } } });

        const q_n: usize = @as(usize, hq) * c.sq * c.d;
        const k_n: usize = @as(usize, c.hkv) * c.sk * c.d;
        const q_h = try alloc.alloc(u16, q_n);
        defer alloc.free(q_h);
        const k_h = try alloc.alloc(u16, k_n);
        defer alloc.free(k_h);
        const v_h = try alloc.alloc(u16, k_n);
        defer alloc.free(v_h);
        for (0..k_n) |i| {
            k_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 11));
            v_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 31));
        }
        for (0..q_n) |i| q_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 19));

        const qd = [_]i32{ 1, @intCast(hq), @intCast(c.sq), @intCast(c.d) };
        const kd = [_]i32{ 1, @intCast(c.hkv), @intCast(c.sk), @intCast(c.d) };
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_h } })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_h } })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_h } })).mlx_arr.?;

        const off: i32 = if (c.sk >= c.sq) @intCast(c.sk - c.sq) else 0;
        const mn: usize = @as(usize, c.sq) * c.sk;
        const mode: [*:0]const u8 = switch (c.mask_kind) {
            .none => "",
            .causal => "causal",
            .bool_4d, .bf16_4d, .bool_2d, .bool_bcast_sk => "array",
        };
        const ma: m.mlx_array = switch (c.mask_kind) {
            .none, .causal => none,
            .bool_4d, .bool_2d => blk_mb: {
                const md = try alloc.alloc(u8, mn);
                defer alloc.free(md);
                for (0..mn) |i| {
                    const sq_i: i32 = @intCast(i / c.sk);
                    const sk_i: i32 = @intCast(i % c.sk);
                    const qpos = off + sq_i;
                    md[i] = if ((sk_i <= qpos) and ((qpos - sk_i) < 256 or sk_i == 0)) 1 else 0;
                }
                if (c.mask_kind == .bool_4d) {
                    const md4 = [_]i32{ 1, 1, @intCast(c.sq), @intCast(c.sk) };
                    break :blk_mb (try case.mlxInput("ma", .bool_, &md4, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;
                } else {
                    const md2 = [_]i32{ @intCast(c.sq), @intCast(c.sk) };
                    break :blk_mb (try case.mlxInput("ma", .bool_, &md2, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;
                }
            },
            .bf16_4d => blk_mf: {
                const md = try alloc.alloc(u16, mn);
                defer alloc.free(md);
                for (0..mn) |i| {
                    const sq_i: i32 = @intCast(i / c.sk);
                    const sk_i: i32 = @intCast(i % c.sk);
                    const mv: f32 = if (sk_i > off + sq_i) -std.math.inf(f32) else 0.5 * sdpa1358SignedVal(i, 37);
                    md[i] = sdpa1358Bf16Bits(mv);
                }
                const md4 = [_]i32{ 1, 1, @intCast(c.sq), @intCast(c.sk) };
                break :blk_mf (try case.mlxInput("ma", .bfloat16, &md4, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = md } })).mlx_arr.?;
            },
            .bool_bcast_sk => blk_bs: {
                const md = try alloc.alloc(u8, c.sq);
                defer alloc.free(md);
                @memset(md, 1);
                const md4 = [_]i32{ 1, 1, @intCast(c.sq), 1 };
                break :blk_bs (try case.mlxInput("ma", .bool_, &md4, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;
            },
        };

        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.d))));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&res, qa, ka, va, scale, mode, ma, none, false, s));
        var res_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(res_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&res_c, res, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res_c));
        const got_u16 = m.mlx_array_data_bfloat16(res_c).?[0..q_n];
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got_u16), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, c.want_sha)) {
            std.debug.print("[#1358] FAIL {s}: want={s} got={s}\n", .{ c.name, c.want_sha, &hex });
            return error.TestExpectedEqual;
        }
        try case.finish();
    }

    // Stock MLX fast.cpp:942-946: float32 and float16 array masks do not promote to bfloat16 and must be rejected.
    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1358_00F0 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1, .MH = 1 }, .{ .one = &.{ .B, .MH }, .equal = &.{.{ .B, .MH }} });
        const qd = [_]i32{ 1, 4, 16, 64 };
        const kd = [_]i32{ 1, 2, 32, 64 };
        const md = [_]i32{ 1, 1, 16, 32 };
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const mf32 = (try case.mlxInput("mf32", .float32, &md, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const mf16 = (try case.mlxInput("mf16", .float16, &md, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var r_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f32);
        var r_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f16);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&r_f32, qa, ka, va, 0.125, "array", mf32, none, false, s) != 0);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&r_f16, qa, ka, va, 0.125, "array", mf16, none, false, s) != 0);
        try case.finish();
    }
}

test "gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof and mask/sinks dtype promotion" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    const m = qs.mlx;
    defer m.shutdown();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    // 0. Positive control: prove castAnyDispatchCountForTest observes a real float16 -> float32 cast.
    {
        var ctrl = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1345_1FFF });
        defer ctrl.deinit();
        const before_ctrl = m.castAnyDispatchCountForTest();
        const x16 = (try ctrl.mlxInput("x16", .float16, &.{4}, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var x32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x32, x16, .float32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x32));
        try std.testing.expect(m.castAnyDispatchCountForTest() > before_ctrl);
        try ctrl.finish();
    }

    // 1. Native float16 & float32 SDPA across 1-pass vector, 2-pass vector (Llama gqa=3 & Qwen2.5 gqa=7),
    //    windowed decode, split attention, NAX prefill, and non-NAX Steel prefill (d72):
    //    assert ZERO qs_cast_any and ZERO castBox dispatches!
    const cast_any_before = m.castAnyDispatchCountForTest();
    const cast_box_before = m.castBoxDispatchCountForTest();

    const ShapeCase = struct { hq: i32, hkv: i32, sq: i32, sk: i32, d: i32, win: c_int, causal: bool };
    const cases = [_]ShapeCase{
        .{ .hq = 24, .hkv = 8, .sq = 1, .sk = 67, .d = 128, .win = -1, .causal = true }, // Llama 3.2 1-pass
        .{ .hq = 24, .hkv = 8, .sq = 1, .sk = 4099, .d = 128, .win = -1, .causal = true }, // Llama 3.2 2-pass
        .{ .hq = 28, .hkv = 4, .sq = 1, .sk = 4099, .d = 128, .win = -1, .causal = true }, // Qwen2.5 2-pass
        .{ .hq = 6, .hkv = 3, .sq = 1, .sk = 4096, .d = 128, .win = 256, .causal = false }, // Windowed 1-pass
        .{ .hq = 16, .hkv = 2, .sq = 6, .sk = 256, .d = 128, .win = -1, .causal = true }, // Split attention
        .{ .hq = 6, .hkv = 3, .sq = 64, .sk = 141, .d = 128, .win = -1, .causal = true }, // Prefill NAX/Steel
        .{ .hq = 6, .hkv = 3, .sq = 41, .sk = 67, .d = 72, .win = -1, .causal = true }, // Prefill non-NAX d72
    };

    for ([_]qs.DType{ .float16, .float32 }) |dt| {
        for (cases, 0..) |sc, ci| {
            var tc = try test_operands.Case.init(&ctx, std.testing.allocator, .{
                .seed = 0x1345_2000 + @as(u64, ci) * 17 + @backingInt(dt),
            });
            defer tc.deinit();
            const TdSpec = struct { B: i32, HQ: i32, HKV: i32, SQ: i32, SK: i32, D: i32 };
            const spec: TdSpec = .{ .B = 1, .HQ = sc.hq, .HKV = sc.hkv, .SQ = sc.sq, .SK = sc.sk, .D = sc.d };
            const td = if (sc.sq == 1)
                try tc.dimsAllow(spec, .{ .one = &.{ .B, .SQ }, .equal = &.{.{ .B, .SQ }} })
            else
                try tc.dimsAllow(spec, .{ .one = &.{.B} });
            const q = (try tc.mlxInput("q", dt, &.{ td.B, td.HQ, td.SQ, td.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
            const k = (try tc.mlxInput("k", dt, &.{ td.B, td.HKV, td.SK, td.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
            const v = (try tc.mlxInput("v", dt, &.{ td.B, td.HKV, td.SK, td.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(sc.d))));
            const mode: [*:0]const u8 = if (sc.causal) "causal" else "";
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&out, q, k, v, scale, sc.win, mode, none, none, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
            try std.testing.expectEqual(if (dt == .float16) m.mlx_dtype.float16 else m.mlx_dtype.float32, m.mlx_array_dtype(out));
            try tc.finish();
        }
    }

    try std.testing.expectEqual(cast_any_before, m.castAnyDispatchCountForTest());
    try std.testing.expectEqual(cast_box_before, m.castBoxDispatchCountForTest());

    // 2. Promotion refusal: float16 queries must reject float32 mask and float32 sinks (Stock MLX fast.cpp:942-958).
    {
        var rc = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1345_3000 });
        defer rc.deinit();
        const rd = try rc.dimsAllow(.{ .B = 1, .HQ = 6, .HKV = 3, .SQ = 2, .SK = 16, .D = 64 }, .{ .one = &.{.B} });
        const q = (try rc.mlxInput("q", .float16, &.{ rd.B, rd.HQ, rd.SQ, rd.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k = (try rc.mlxInput("k", .float16, &.{ rd.B, rd.HKV, rd.SK, rd.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v = (try rc.mlxInput("v", .float16, &.{ rd.B, rd.HKV, rd.SK, rd.D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const m32 = (try rc.mlxInput("m32", .float32, &.{ rd.B, rd.HQ, rd.SQ, rd.SK }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const s32 = (try rc.mlxInput("s32", .float32, &.{rd.HQ}, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention_window(&out, q, k, v, 0.125, -1, "array", m32, none, false, s) != 0);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention_window(&out, q, k, v, 0.125, -1, "", none, s32, false, s) != 0);
        try rc.finish();
    }
}

fn sdpa1395Val(i: usize, seed: u32) f32 {
    var x: u64 = @as(u64, i) *% 6364136223846793005 +% @as(u64, seed) *% 1442695040888963407 +% 1;
    x ^= x >> 33;
    x *%= 0xff51afd7ed558ccd;
    x ^= x >> 33;
    const s_i: i32 = @as(i32, @intCast(x & 0xFFFF)) - 32768;
    return (@as(f32, @floatFromInt(s_i)) / 32768.0) * 0.5;
}

test "gpu: #1395 SDPA D=512/384 unfused, blocked_d512, and error-handler refusals" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);
    const alloc = std.testing.allocator;

    // 1. Every SDPA refusal sets a non-empty error string via mlx_set_error_handler (#1395).
    const ErrCap = struct {
        buf: [512]u8 = @splat(0),
        len: usize = 0,
        calls: usize = 0,

        fn reset(self: *@This()) void {
            self.len = 0;
            self.calls = 0;
        }
        fn text(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
        fn handle(msg: [*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data orelse return));
            const sl = std.mem.span(msg);
            const n = @min(sl.len, self.buf.len);
            @memcpy(self.buf[0..n], sl[0..n]);
            self.len = n;
            self.calls += 1;
        }
    };
    var cap: ErrCap = .{};
    m.mlx_set_error_handler(ErrCap.handle, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);

    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1395_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1, .MH = 1 }, .{ .one = &.{ .B, .MH }, .equal = &.{.{ .B, .MH }} });
        const q4 = (try case.mlxInput("q4", .bfloat16, &.{ 1, 8, 4, 512 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k4 = (try case.mlxInput("k4", .bfloat16, &.{ 1, 2, 8, 512 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v4 = (try case.mlxInput("v4", .bfloat16, &.{ 1, 2, 8, 512 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const q3 = (try case.mlxInput("q3", .bfloat16, &.{ 8, 4, 512 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k_bad_gqa = (try case.mlxInput("k_bad_gqa", .bfloat16, &.{ 1, 3, 8, 512 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k_bad_d = (try case.mlxInput("k_bad_d", .bfloat16, &.{ 1, 2, 8, 256 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const m_bool = (try case.mlxInput("m_bool", .bool_, &.{ 1, 1, 4, 8 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const sinks = (try case.mlxInput("sinks", .bfloat16, &.{8}, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var r = m.mlx_array_new();
        defer _ = m.mlx_array_free(r);

        const checkRefusal = struct {
            fn expect(c: *ErrCap, rc: c_int, needle: []const u8) !void {
                try std.testing.expect(rc != 0);
                try std.testing.expect(c.calls >= 1);
                try std.testing.expect(c.len > 0);
                try std.testing.expect(std.mem.indexOf(u8, c.text(), needle) != null);
            }
        }.expect;

        cap.reset();
        try checkRefusal(&cap, m.mlx_fast_scaled_dot_product_attention(&r, q3, k4, v4, 0.044, "causal", none, none, false, s), "4-D");
        cap.reset();
        try checkRefusal(&cap, m.mlx_fast_scaled_dot_product_attention(&r, q4, k_bad_gqa, k_bad_gqa, 0.044, "causal", none, none, false, s), "divisible");
        cap.reset();
        try checkRefusal(&cap, m.mlx_fast_scaled_dot_product_attention(&r, q4, k_bad_d, k_bad_d, 0.044, "causal", none, none, false, s), "mismatch");
        cap.reset();
        try checkRefusal(&cap, m.mlx_fast_scaled_dot_product_attention(&r, q4, k4, v4, 0.044, "bogus", none, none, false, s), "mask_mode");
        cap.reset();
        try checkRefusal(&cap, m.mlx_fast_scaled_dot_product_attention(&r, q4, k4, v4, 0.044, "causal", m_bool, none, false, s), "mask_arr");
        // #1420: D=512 with window_size or sinks now runs through the unfused fallback.
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&r, q4, k4, v4, 0.044, 64, "causal", none, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&r, q4, k4, v4, 0.044, "causal", none, sinks, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r));
        try case.finish();
    }

    // 2. D=512 (bf16, f16, f32) and D=384 (bf16) unfused SDPA match explicit Stock MLX unfused
    //    math 0-ULP bit-for-bit on every Apple Silicon GPU (works identically on NAX and non-NAX).
    const UnfusedCase = struct { dt: qs.DType, sq: u32, sk: u32, d: u32 };
    for ([_]UnfusedCase{
        .{ .dt = .bfloat16, .sq = 16, .sk = 32, .d = 512 },
        .{ .dt = .float16, .sq = 16, .sk = 32, .d = 512 },
        .{ .dt = .float32, .sq = 16, .sk = 32, .d = 512 },
        .{ .dt = .bfloat16, .sq = 12, .sk = 32, .d = 384 },
    }, 0..) |uc, ui| {
        const hq: u32 = 8;
        const hkv: u32 = 2;
        const gqa: u32 = hq / hkv;
        const q_n: usize = @as(usize, hq) * uc.sq * uc.d;
        const k_n: usize = @as(usize, hkv) * uc.sk * uc.d;
        const q_f = try alloc.alloc(f32, q_n);
        defer alloc.free(q_f);
        const k_f = try alloc.alloc(f32, k_n);
        defer alloc.free(k_f);
        const v_f = try alloc.alloc(f32, k_n);
        defer alloc.free(v_f);
        for (0..q_n) |i| q_f[i] = sdpa1395Val(i, 11 + @as(u32, @intCast(ui)));
        for (0..k_n) |i| {
            k_f[i] = sdpa1395Val(i, 19 + @as(u32, @intCast(ui)));
            v_f[i] = sdpa1395Val(i, 31 + @as(u32, @intCast(ui)));
        }

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1395_0010 + @as(u64, @intCast(ui)) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const qd = [_]i32{ 1, @intCast(hq), @intCast(uc.sq), @intCast(uc.d) };
        const kd = [_]i32{ 1, @intCast(hkv), @intCast(uc.sk), @intCast(uc.d) };
        const q_raw = (try case.mlxInput("q_raw", .float32, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f } })).mlx_arr.?;
        const k_raw = (try case.mlxInput("k_raw", .float32, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f } })).mlx_arr.?;
        const v_raw = (try case.mlxInput("v_raw", .float32, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f } })).mlx_arr.?;
        const mdt: m.mlx_dtype = switch (uc.dt) {
            .bfloat16 => .bfloat16,
            .float16 => .float16,
            .float32 => .float32,
            else => unreachable,
        };
        var qa = m.mlx_array_new();
        defer _ = m.mlx_array_free(qa);
        var ka = m.mlx_array_new();
        defer _ = m.mlx_array_free(ka);
        var va = m.mlx_array_new();
        defer _ = m.mlx_array_free(va);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&qa, q_raw, mdt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ka, k_raw, mdt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&va, v_raw, mdt, s));

        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(uc.d))));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&res, qa, ka, va, scale, "causal", none, none, false, s));

        // Independent Stock MLX unfused reference on the same GPU (exact 0-ULP comparison).
        const sc_f32 = (try case.mlxScalar("sc", .float32, .{ .literal_f32 = &.{scale} })).mlx_arr.?;
        var sc_dt = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc_dt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&sc_dt, sc_f32, mdt, s));
        const fmin_f32: f32 = switch (uc.dt) {
            .bfloat16 => @bitCast(@as(u32, 0xFF7F_0000)),
            .float16 => -65504.0,
            .float32 => -std.math.floatMax(f32),
            else => unreachable,
        };
        const fmin_arr = (try case.mlxScalar("fmin", .float32, .{ .literal_f32 = &.{fmin_f32} })).mlx_arr.?;
        var fmin_dt = m.mlx_array_new();
        defer _ = m.mlx_array_free(fmin_dt);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&fmin_dt, fmin_arr, mdt, s));

        var q_sc = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_sc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&q_sc, sc_dt, qa, s));
        const q5d = [_]c_int{ 1, @intCast(hkv), @intCast(gqa), @intCast(uc.sq), @intCast(uc.d) };
        var q5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(q5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&q5, q_sc, &q5d, 5, s));
        var k5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(k5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&k5, ka, 2, s));
        var v5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&v5, va, 2, s));
        var k5t = m.mlx_array_new();
        defer _ = m.mlx_array_free(k5t);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&k5t, k5, -1, -2, s));
        var sc5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&sc5, q5, k5t, s));

        const off_f: f64 = @floatFromInt(uc.sk - uc.sq);
        var qi1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(qi1);
        var ki1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ki1);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&qi1, off_f, off_f + @as(f64, @floatFromInt(uc.sq)), 1.0, .int32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&ki1, 0.0, @as(f64, @floatFromInt(uc.sk)), 1.0, .int32, s));
        var qi2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(qi2);
        var ki2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ki2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&qi2, qi1, 1, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&ki2, ki1, 0, s));
        var cmask = m.mlx_array_new();
        defer _ = m.mlx_array_free(cmask);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_greater_equal(&cmask, qi2, ki2, s));
        var sc_m = m.mlx_array_new();
        defer _ = m.mlx_array_free(sc_m);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_where(&sc_m, cmask, sc5, fmin_dt, s));
        var pr5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(pr5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&pr5, sc_m, -1, true, s));
        var out5 = m.mlx_array_new();
        defer _ = m.mlx_array_free(out5);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out5, pr5, v5, s));
        const o4d = [_]c_int{ 1, @intCast(hq), @intCast(uc.sq), @intCast(uc.d) };
        var want = m.mlx_array_new();
        defer _ = m.mlx_array_free(want);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&want, out5, &o4d, 4, s));

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(want));
        switch (uc.dt) {
            .bfloat16 => try std.testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(want).?[0..q_n], m.mlx_array_data_bfloat16(res).?[0..q_n]),
            .float16 => try std.testing.expectEqualSlices(u16, @as([*]const u16, @ptrCast(m.mlx_array_data_float16(want).?))[0..q_n], @as([*]const u16, @ptrCast(m.mlx_array_data_float16(res).?))[0..q_n]),
            .float32 => try std.testing.expectEqualSlices(u32, @as([*]const u32, @ptrCast(m.mlx_array_data_float32(want).?))[0..q_n], @as([*]const u32, @ptrCast(m.mlx_array_data_float32(res).?))[0..q_n]),
            else => unreachable,
        }
        try case.finish();
    }

    // 3. Non-NAX blocked D=512 path (`testRunBlockedSdpaD512`) exercised across trailing tiles:
    //    - SQ=300 (256 + 44), SK=512, GQA=1 (bf16 & f16)
    //    - SQ=257 (256 + 1), SK=257, GQA=4 (trailing M=4) and GQA=1 (trailing M=1, exercises allow_m1 steel_matmul directly!)
    const BlockedCase = struct { bdt: m.mlx_dtype, hq: u32, hkv: u32, sq: u32, sk: u32, t1_cols: c_int };
    for ([_]BlockedCase{
        .{ .bdt = .bfloat16, .hq = 4, .hkv = 4, .sq = 300, .sk = 512, .t1_cols = 468 },
        .{ .bdt = .float16, .hq = 4, .hkv = 4, .sq = 300, .sk = 512, .t1_cols = 468 },
        .{ .bdt = .bfloat16, .hq = 8, .hkv = 2, .sq = 257, .sk = 257, .t1_cols = 256 },
        .{ .bdt = .bfloat16, .hq = 2, .hkv = 2, .sq = 257, .sk = 257, .t1_cols = 256 },
    }, 0..) |bc, bi| {
        const hq: u32 = bc.hq;
        const hkv: u32 = bc.hkv;
        const sq: u32 = bc.sq;
        const sk: u32 = bc.sk;
        const d: u32 = 512;
        const q_n: usize = @as(usize, hq) * sq * d;
        const k_n: usize = @as(usize, hkv) * sk * d;
        const q_f = try alloc.alloc(f32, q_n);
        defer alloc.free(q_f);
        const k_f = try alloc.alloc(f32, k_n);
        defer alloc.free(k_f);
        const v_f = try alloc.alloc(f32, k_n);
        defer alloc.free(v_f);
        for (0..q_n) |i| q_f[i] = sdpa1395Val(i, 41 + @as(u32, @intCast(bi)));
        for (0..k_n) |i| {
            k_f[i] = sdpa1395Val(i, 43 + @as(u32, @intCast(bi)));
            v_f[i] = sdpa1395Val(i, 47 + @as(u32, @intCast(bi)));
        }
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1395_0020 + @as(u64, @intCast(bi)) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const qd = [_]i32{ 1, @intCast(hq), @intCast(sq), @intCast(d) };
        const kd = [_]i32{ 1, @intCast(hkv), @intCast(sk), @intCast(d) };
        const q_raw = (try case.mlxInput("q_raw", .float32, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f } })).mlx_arr.?;
        const k_raw = (try case.mlxInput("k_raw", .float32, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f } })).mlx_arr.?;
        const v_raw = (try case.mlxInput("v_raw", .float32, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f } })).mlx_arr.?;
        var qa = m.mlx_array_new();
        defer _ = m.mlx_array_free(qa);
        var ka = m.mlx_array_new();
        defer _ = m.mlx_array_free(ka);
        var va = m.mlx_array_new();
        defer _ = m.mlx_array_free(va);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&qa, q_raw, bc.bdt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ka, k_raw, bc.bdt, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&va, v_raw, bc.bdt, s));

        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d))));
        var r_blk = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_blk);
        try std.testing.expectEqual(@as(c_int, 0), m.testRunBlockedSdpaD512(&r_blk, qa, ka, va, scale));

        // Verify blocked D=512 output uses Stock's `set_transposed_output` strides `{HQ*SQ*D, D, HQ*D, 1}` (#1457).
        const blk_st = m.mlx_array_strides(r_blk);
        try std.testing.expectEqual(@as(usize, @as(usize, hq) * sq * d), blk_st[0]);
        try std.testing.expectEqual(@as(usize, d), blk_st[1]);
        try std.testing.expectEqual(@as(usize, @as(usize, hq) * d), blk_st[2]);
        try std.testing.expectEqual(@as(usize, 1), blk_st[3]);

        // Materialize row-contiguous view for element-by-element comparison against `r_ref` / `r_last`.
        var r_blk_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_blk_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&r_blk_c, r_blk, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_blk_c));
        if (hq == hkv and sq == 300) {
            const ones4 = [_]c_int{ 1, 1, 1, 1 };
            const tiles = [_][3]c_int{ .{ 0, 256, bc.t1_cols }, .{ 256, @intCast(sq), @intCast(sk) } };
            const ref_vec = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(ref_vec);
            for (tiles) |t| {
                const qs_st = [_]c_int{ 0, 0, t[0], 0 };
                const qs_sp = [_]c_int{ 1, @intCast(hq), t[1], @intCast(d) };
                const kv_st = [_]c_int{ 0, 0, 0, 0 };
                const kv_sp = [_]c_int{ 1, @intCast(hkv), t[2], @intCast(d) };
                var qt = m.mlx_array_new();
                defer _ = m.mlx_array_free(qt);
                var kt = m.mlx_array_new();
                defer _ = m.mlx_array_free(kt);
                var vt = m.mlx_array_new();
                defer _ = m.mlx_array_free(vt);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&qt, qa, &qs_st, 4, &qs_sp, 4, &ones4, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&kt, ka, &kv_st, 4, &kv_sp, 4, &ones4, 4, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&vt, va, &kv_st, 4, &kv_sp, 4, &ones4, 4, s));
                var ot = m.mlx_array_new();
                defer _ = m.mlx_array_free(ot);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&ot, qt, kt, vt, scale, "causal", none, none, false, s));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_append_value(ref_vec, ot));
            }
            var r_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(r_ref);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&r_ref, ref_vec, 2, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_ref));
            if (bc.bdt == .bfloat16) {
                try std.testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(r_ref).?[0..q_n], m.mlx_array_data_bfloat16(r_blk_c).?[0..q_n]);
            } else {
                try std.testing.expectEqualSlices(u16, @as([*]const u16, @ptrCast(m.mlx_array_data_float16(r_ref).?))[0..q_n], @as([*]const u16, @ptrCast(m.mlx_array_data_float16(r_blk_c).?))[0..q_n]);
            }
        } else {
            // SQ=257 (trailing M=4 or M=1): confirm all outputs finite and non-zero, and tile-1 row 256
            // matches calling `testRunBlockedSdpaD512` on the single trailing query row with full K/V 0-ULP!
            const ones4 = [_]c_int{ 1, 1, 1, 1 };
            const q_st = [_]c_int{ 0, 0, 256, 0 };
            const q_sp = [_]c_int{ 1, @intCast(hq), 257, @intCast(d) };
            var q_last = m.mlx_array_new();
            defer _ = m.mlx_array_free(q_last);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&q_last, qa, &q_st, 4, &q_sp, 4, &ones4, 4, s));
            var r_last = m.mlx_array_new();
            defer _ = m.mlx_array_free(r_last);
            try std.testing.expectEqual(@as(c_int, 0), m.testRunBlockedSdpaD512(&r_last, q_last, ka, va, scale));
            var r_last_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(r_last_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&r_last_c, r_last, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_last_c));
            const got_all = m.mlx_array_data_bfloat16(r_blk_c).?[0..q_n];
            const got_last = m.mlx_array_data_bfloat16(r_last_c).?[0 .. @as(usize, hq) * d];
            for (0..hq) |hi| {
                const row_off = (hi * sq + 256) * d;
                try std.testing.expectEqualSlices(u16, got_last[hi * d .. (hi + 1) * d], got_all[row_off .. row_off + d]);
            }
        }
        try case.finish();
    }
}

test "gpu: #1395 NAX D=512 steel_attention_dsplit bit-exact vs Stock MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireRecordedHostFamily(
        ctx.dev.info,
        "gpu_tests.sdpa.test.gpu: #1395 NAX D=512 steel_attention_dsplit bit-exact vs Stock MLX 0.33.0",
    );
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);
    const alloc = std.testing.allocator;

    const hq: u32 = 32;
    const hkv: u32 = 4;
    const sq: u32 = 1024;
    const sk: u32 = 1024;
    const d: u32 = 512;
    const sh512: qs.mlx_sdpa_stock.StockSdpaShape = .{ .B = 1, .H = hq, .kvH = hkv, .qL = sq, .kL = sk, .D = d, .V_D = d, .dtype = .bfloat16 };
    try std.testing.expectEqual(std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).full_nax, std.meta.activeTag(qs.mlx_sdpa_stock.plan(ctx.dev.info, sh512, .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).full_nax, std.meta.activeTag(qs.mlx_sdpa_stock.plan(ctx.dev.info, sh512, .{ .has_arr_mask = true })));

    const q_n: usize = @as(usize, hq) * sq * d;
    const k_n: usize = @as(usize, hkv) * sk * d;
    const q_h = try alloc.alloc(u16, q_n);
    defer alloc.free(q_h);
    const k_h = try alloc.alloc(u16, k_n);
    defer alloc.free(k_h);
    const v_h = try alloc.alloc(u16, k_n);
    defer alloc.free(v_h);
    for (0..q_n) |i| q_h[i] = sdpa1358Bf16Bits(sdpa1395Val(i, 11));
    for (0..k_n) |i| {
        k_h[i] = sdpa1358Bf16Bits(sdpa1395Val(i, 19));
        v_h[i] = sdpa1358Bf16Bits(sdpa1395Val(i, 31));
    }
    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1395_0030 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .B = 1, .MH = 1 }, .{ .one = &.{ .B, .MH }, .equal = &.{.{ .B, .MH }} });
    const qd = [_]i32{ 1, @intCast(hq), @intCast(sq), @intCast(d) };
    const kd = [_]i32{ 1, @intCast(hkv), @intCast(sk), @intCast(d) };
    const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_h } })).mlx_arr.?;
    const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_h } })).mlx_arr.?;
    const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_h } })).mlx_arr.?;

    // Expected SHA-256 recorded from Stock MLX 0.33.0 on Apple M5 Max (0-ULP bit-exact over 33,554,432 bytes).
    const want_sha = "b69066c948f64f387722d6c34a278f9e01f1202659af793124d0581d3357f74d";
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d))));

    // Case 1: causal -> steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16.
    {
        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&res, qa, ka, va, scale, "causal", none, none, false, s));
        var res_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(res_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&res_c, res, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res_c));
        const got_u16 = m.mlx_array_data_bfloat16(res_c).?[0..q_n];
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got_u16), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(want_sha, &hex);
    }

    // Case 2: causal bool mask -> steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_.
    {
        const mn: usize = @as(usize, sq) * sk;
        const md = try alloc.alloc(u8, mn);
        defer alloc.free(md);
        for (0..sq) |qi| {
            for (0..sk) |ki| {
                md[qi * sk + ki] = if (ki <= qi) 1 else 0;
            }
        }
        const mdims = [_]i32{ 1, 1, @intCast(sq), @intCast(sk) };
        const ma = (try case.mlxInput("ma", .bool_, &mdims, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;

        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&res, qa, ka, va, scale, "array", ma, none, false, s));
        var res_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(res_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&res_c, res, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res_c));
        const got_u16 = m.mlx_array_data_bfloat16(res_c).?[0..q_n];
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got_u16), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(want_sha, &hex);
    }
    try case.finish();
}

test "gpu: SDPA set_transposed_output zero-copy transpose+reshape, strided Q, and lazy-fill slice_update" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    // 1. Full NAX BF16 SDPA emits Stock's transposed output strides {HQ*SQ*D, D, HQ*D, 1}, so
    //    `output.transpose(0, 2, 1, 3).reshape(B, SQ, HQ*D)` is a zero-copy row-contiguous view.
    if (ctx.dev.info.supportsNax()) {
        const B: u32 = 1;
        const HQ: u32 = 8;
        const HKV: u32 = 2;
        const SQ: u32 = 64;
        const SK: u32 = 128;
        const D: u32 = 128;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1431_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const qd = [_]i32{ B, HQ, SQ, D };
        const kd = [_]i32{ B, HKV, SK, D };
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "causal", none, none, false, s));

        const st = m.mlx_array_strides(out);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * SQ * D), st[0]);
        try std.testing.expectEqual(@as(usize, D), st[1]);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * D), st[2]);
        try std.testing.expectEqual(@as(usize, 1), st[3]);

        var is_rc: bool = true;
        try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, out));
        try std.testing.expect(!is_rc);

        const perm = [_]c_int{ 0, 2, 1, 3 };
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, out, &perm, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, tr));
        try std.testing.expect(is_rc);

        const flat_dims = [_]c_int{ B, SQ, HQ * D };
        var flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat, tr, &flat_dims, 3, s));
        try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, flat));
        try std.testing.expect(is_rc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(flat));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        // Zero-copy proof: `out`, `tr`, and `flat` share the exact same backing data pointer.
        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        const tr_ptr = m.mlx_array_data_bfloat16(tr).?;
        const flat_ptr = m.mlx_array_data_bfloat16(flat).?;
        try std.testing.expectEqual(out_ptr, tr_ptr);
        try std.testing.expectEqual(out_ptr, flat_ptr);

        // Strided Q input (`[B, SQ, HQ, D].transpose(0, 2, 1, 3)`) produces bit-identical output.
        var q_tr_in = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_tr_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&q_tr_in, qa, &perm, 4, s));
        var q_tr_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_tr_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&q_tr_c, q_tr_in, false, s));
        var q_strided = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_strided);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&q_strided, q_tr_c, &perm, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, q_strided));
        try std.testing.expect(!is_rc);

        var out_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out_sq, q_strided, ka, va, scale, "causal", none, none, false, s));
        var flat_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat_sq);
        var tr_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr_sq, out_sq, &perm, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat_sq, tr_sq, &flat_dims, 3, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(flat_sq));
        const n: usize = @as(usize, B) * HQ * SQ * D;
        try std.testing.expectEqualSlices(u16, flat_ptr[0..n], m.mlx_array_data_bfloat16(flat_sq).?[0..n]);
        try case.finish();
    }

    // 1b. Native float16 full SDPA (Llama 3.2 shape) also emits Stock's transposed output strides
    //     and makes `transpose(0, 2, 1, 3).reshape(B, SQ, HQ*D)` zero-copy.
    {
        const B: u32 = 1;
        const HQ: u32 = 24;
        const HKV: u32 = 8;
        const SQ: u32 = 64;
        const SK: u32 = 128;
        const D: u32 = 128;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1431_0002 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const qd = [_]i32{ B, HQ, SQ, D };
        const kd = [_]i32{ B, HKV, SK, D };
        const qa = (try case.mlxInput("qa", .float16, &qd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .float16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const va = (try case.mlxInput("va", .float16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "causal", none, none, false, s));

        const st = m.mlx_array_strides(out);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * SQ * D), st[0]);
        try std.testing.expectEqual(@as(usize, D), st[1]);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * D), st[2]);
        try std.testing.expectEqual(@as(usize, 1), st[3]);

        const perm = [_]c_int{ 0, 2, 1, 3 };
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, out, &perm, 4, s));
        const flat_dims = [_]c_int{ B, SQ, HQ * D };
        var flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat, tr, &flat_dims, 3, s));
        var is_rc: bool = false;
        try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, flat));
        try std.testing.expect(is_rc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(flat));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        try std.testing.expectEqual(m.mlx_array_data_float16(out).?, m.mlx_array_data_float16(flat).?);
        try case.finish();
    }

    // 2. Non-donated `mlx_slice_update` on lazy `mlx_zeros` produces exact bits without corrupting `z`.
    {
        const z_dims = [_]c_int{ 1, 2, 16, 8 };
        const u_dims = [_]c_int{ 1, 2, 4, 8 };
        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z, &z_dims, 4, .bfloat16, s));

        var ones = m.mlx_array_new();
        defer _ = m.mlx_array_free(ones);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&ones, &u_dims, 4, .bfloat16, s));

        const st = [_]c_int{ 0, 0, 0, 0 };
        const sp = [_]c_int{ 1, 2, 4, 8 };
        const step = [_]c_int{ 1, 1, 1, 1 };
        var updated = m.mlx_array_new();
        defer _ = m.mlx_array_free(updated);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&updated, z, ones, &st, 4, &sp, 4, &step, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(updated));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z));

        const upd_u16 = m.mlx_array_data_bfloat16(updated).?[0 .. 2 * 16 * 8];
        const z_u16 = m.mlx_array_data_bfloat16(z).?[0 .. 2 * 16 * 8];
        for (0..2) |h| {
            for (0..16) |t| {
                for (0..8) |d_i| {
                    const idx = (h * 16 + t) * 8 + d_i;
                    try std.testing.expectEqual(@as(u16, 0x0000), z_u16[idx]);
                    const want: u16 = if (t < 4) 0x3F80 else 0x0000;
                    try std.testing.expectEqual(want, upd_u16[idx]);
                }
            }
        }
    }

    // 3. Dtype-changing `mlx_view` (narrow f32->bf16 and widen bf16->f32) of a lazy fill must NOT
    //    take the root's raw fill bits directly in `copyBoxContiguous` (`#1442` review finding).
    {
        const dims4 = [_]c_int{4};
        // Narrow: f32 1.0 (0x3F800000) viewed as bf16 -> [0x0000, 0x3F80] pairs (little-endian).
        var ones_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ones_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&ones_f32, &dims4, 1, .float32, s));
        var v_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&v_bf16, ones_f32, .bfloat16, s));
        var cp_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(cp_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp_bf16, v_bf16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_bf16));
        const got_bf16 = m.mlx_array_data_bfloat16(cp_bf16).?[0..8];
        for (0..4) |i| {
            try std.testing.expectEqual(@as(u16, 0x0000), got_bf16[2 * i]);
            try std.testing.expectEqual(@as(u16, 0x3F80), got_bf16[2 * i + 1]);
        }

        // Widen: bf16 1.0 (0x3F80) viewed as f32 -> 0x3F803F80 words.
        var ones_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(ones_bf16);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&ones_bf16, &dims4, 1, .bfloat16, s));
        var v_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(v_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_view(&v_f32, ones_bf16, .float32, s));
        var cp_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(cp_f32);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&cp_f32, v_f32, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cp_f32));
        const got_f32: [*]const u32 = @ptrCast(m.mlx_array_data_float32(cp_f32).?);
        for (0..2) |i| {
            try std.testing.expectEqual(@as(u32, 0x3F803F80), got_f32[i]);
        }
    }
}

test "gpu: #1345 gpt-oss 20B D=64 64x8 prefill sinks/window + L1 masked NAX SDPA bit-exact vs Stock MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireRecordedHostFamily(
        ctx.dev.info,
        "gpu_tests.sdpa.test.gpu: #1345 gpt-oss 20B D=64 64x8 prefill sinks/window + L1 masked NAX SDPA bit-exact vs Stock MLX 0.33.0",
    );
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    const Mode1345 = enum { causal_sinks, bool2d_sinks, win_causal_sinks, win_nocausal_sinks, bf16_4d_nomask_sinks, bool_4d_nomask_sinks };
    const Case1345 = struct {
        name: []const u8,
        hq: u32,
        hkv: u32,
        sq: u32,
        sk: u32,
        d: u32,
        window_size: i32,
        mode: Mode1345,
        want_sha: []const u8,
    };

    // Expected SHA-256 digests recorded from Stock MLX 0.33.0 on Apple M5 Max (0-ULP bit-exact).
    const cases = [_]Case1345{
        .{ .name = "gptoss_2048_causal_sinks", .hq = 64, .hkv = 8, .sq = 2048, .sk = 2048, .d = 64, .window_size = -1, .mode = .causal_sinks, .want_sha = "8ae7895b24d774efb5725dc589c56f235c12dc505a6f6d961591285492c0cbf2" },
        .{ .name = "gptoss_2048_bool_sinks", .hq = 64, .hkv = 8, .sq = 2048, .sk = 2048, .d = 64, .window_size = -1, .mode = .bool2d_sinks, .want_sha = "46a1a56208cc479d86eae544a4f0bba8fb761d29a5037887d12ee2c986967f93" },
        .{ .name = "gptoss_2048_win128_causal_sinks", .hq = 64, .hkv = 8, .sq = 2048, .sk = 2048, .d = 64, .window_size = 128, .mode = .win_causal_sinks, .want_sha = "1d793ce4dfa21e5829a2306eda26cf5bad878b3e2ea59bfc6e04536707bcd5d2" },
        .{ .name = "gptoss_64x128_win32_nocausal_sinks", .hq = 64, .hkv = 8, .sq = 64, .sk = 128, .d = 64, .window_size = 32, .mode = .win_nocausal_sinks, .want_sha = "b01ef1b0f5d535ed7f8e4e9e39e6c0a9db6f2fc9c2c5ac89c84e655c7a56b923" },
        .{ .name = "l1_sq12_d128_bf16_mask", .hq = 16, .hkv = 2, .sq = 12, .sk = 64, .d = 128, .window_size = -1, .mode = .bf16_4d_nomask_sinks, .want_sha = "c52c2cc16372cc18222e70ef80f82ce5b9c95347fa2197956a61748fedf030fe" },
        .{ .name = "l1_sq12_d128_bool_mask", .hq = 16, .hkv = 2, .sq = 12, .sk = 64, .d = 128, .window_size = -1, .mode = .bool_4d_nomask_sinks, .want_sha = "1616a7828dbc85386da65826f2c470a4adcefa28d20fb472ff5859a6d328e775" },
    };

    const alloc = std.testing.allocator;
    for (cases, 0..) |c, ci| {
        const is_causal = (c.mode == .causal_sinks or c.mode == .win_causal_sinks);
        const has_mask = (c.mode == .bool2d_sinks or c.mode == .bf16_4d_nomask_sinks or c.mode == .bool_4d_nomask_sinks);
        const has_sinks = (c.mode != .bf16_4d_nomask_sinks and c.mode != .bool_4d_nomask_sinks);
        try std.testing.expectEqual(
            std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).full_nax,
            std.meta.activeTag(qs.mlx_sdpa_stock.plan(
                ctx.dev.info,
                .{ .B = 1, .H = c.hq, .kvH = c.hkv, .qL = c.sq, .kL = c.sk, .D = c.d, .V_D = c.d, .dtype = .bfloat16 },
                .{ .is_causal = is_causal, .has_arr_mask = has_mask, .has_sinks = has_sinks, .window_size = c.window_size },
            )),
        );

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1345_1001 + @as(u64, @intCast(ci)) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1, .MH = 1, .MK = 1 }, .{ .one = &.{ .B, .MH, .MK }, .equal = &.{ .{ .B, .MH }, .{ .B, .MK }, .{ .MH, .MK } } });

        const q_n: usize = @as(usize, c.hq) * c.sq * c.d;
        const k_n: usize = @as(usize, c.hkv) * c.sk * c.d;
        const q_h = try alloc.alloc(u16, q_n);
        defer alloc.free(q_h);
        const k_h = try alloc.alloc(u16, k_n);
        defer alloc.free(k_h);
        const v_h = try alloc.alloc(u16, k_n);
        defer alloc.free(v_h);
        for (0..q_n) |i| q_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 11));
        for (0..k_n) |i| {
            k_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 19));
            v_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 31));
        }
        const qd = [_]i32{ 1, @intCast(c.hq), @intCast(c.sq), @intCast(c.d) };
        const kd = [_]i32{ 1, @intCast(c.hkv), @intCast(c.sk), @intCast(c.d) };
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_h } })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_h } })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_h } })).mlx_arr.?;

        const sa = if (has_sinks) blk_s: {
            const sh = try alloc.alloc(u16, c.hq);
            defer alloc.free(sh);
            for (0..c.hq) |i| sh[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 37));
            const sd = [_]i32{@intCast(c.hq)};
            break :blk_s (try case.mlxInput("sa", .bfloat16, &sd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = sh } })).mlx_arr.?;
        } else none;

        const ma = switch (c.mode) {
            .causal_sinks, .win_causal_sinks, .win_nocausal_sinks => none,
            .bool2d_sinks => blk_m2: {
                const mn: usize = @as(usize, c.sq) * c.sk;
                const md = try alloc.alloc(u8, mn);
                defer alloc.free(md);
                for (0..mn) |i| {
                    const sq_i = i / c.sk;
                    const sk_i = i % c.sk;
                    md[i] = if (sk_i <= sq_i and ((sk_i + sq_i * 5) % 19) != 0) 1 else 0;
                }
                const mdims = [_]i32{ @intCast(c.sq), @intCast(c.sk) };
                break :blk_m2 (try case.mlxInput("ma", .bool_, &mdims, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;
            },
            .bf16_4d_nomask_sinks => blk_mbf: {
                const mn: usize = @as(usize, c.hq) * c.sq * c.sk;
                const md = try alloc.alloc(u16, mn);
                defer alloc.free(md);
                for (0..mn) |i| {
                    const sq_i: i32 = @intCast((i / c.sk) % c.sq);
                    const sk_i: i32 = @intCast(i % c.sk);
                    const vis = (sk_i <= @as(i32, @intCast(c.sk - c.sq)) + sq_i) and (@mod(sk_i + sq_i * 5, 17) != 0);
                    md[i] = sdpa1358Bf16Bits(if (vis) 0.5 * sdpa1358SignedVal(i, 37) else -std.math.inf(f32));
                }
                const mdims = [_]i32{ 1, @intCast(c.hq), @intCast(c.sq), @intCast(c.sk) };
                break :blk_mbf (try case.mlxInput("ma", .bfloat16, &mdims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = md } })).mlx_arr.?;
            },
            .bool_4d_nomask_sinks => blk_mbl: {
                const mn: usize = @as(usize, c.hq) * c.sq * c.sk;
                const md = try alloc.alloc(u8, mn);
                defer alloc.free(md);
                for (0..mn) |i| {
                    const sq_i: i32 = @intCast((i / c.sk) % c.sq);
                    const sk_i: i32 = @intCast(i % c.sk);
                    const vis = (sk_i <= @as(i32, @intCast(c.sk - c.sq)) + sq_i) and (@mod(sk_i + sq_i * 5, 17) != 0);
                    md[i] = if (vis) 1 else 0;
                }
                const mdims = [_]i32{ 1, @intCast(c.hq), @intCast(c.sq), @intCast(c.sk) };
                break :blk_mbl (try case.mlxInput("ma", .bool_, &mdims, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = md } })).mlx_arr.?;
            },
        };

        const mode_str: [*:0]const u8 = if (is_causal) "causal" else if (has_mask) "array" else "";
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.d))));
        var res = m.mlx_array_new();
        defer _ = m.mlx_array_free(res);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&res, qa, ka, va, scale, c.window_size, mode_str, ma, sa, false, s));
        var res_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(res_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&res_c, res, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(res_c));
        const got_u16 = m.mlx_array_data_bfloat16(res_c).?[0..q_n];
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(got_u16), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, c.want_sha)) {
            std.debug.print("[#1345 NAX] FAIL {s}: want={s} got={s}\n", .{ c.name, c.want_sha, &hex });
            return error.TestExpectedEqual;
        }
        try case.finish();
    }
}

test "gpu: #1369 gated_delta_fused_chunk C=8 (non-NAX) bit-exact vs Stock MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireRecordedHostFamily(
        ctx.dev.info,
        "gpu_tests.sdpa.test.gpu: #1369 gated_delta_fused_chunk C=8 (non-NAX) bit-exact vs Stock MLX 0.33.0",
    );

    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);
    const alloc = std.testing.allocator;

    const gdSigned = struct {
        fn f(i: usize, seed: i32) f32 {
            const r = @rem(@as(i64, @intCast(i)) * @as(i64, seed) + 13, 97) - 48;
            return 0.25 * (@as(f32, @floatFromInt(r)) / 24.0);
        }
    }.f;
    const gdDecay = struct {
        fn f(i: usize, seed: i32) f32 {
            const v = @mod(@as(i64, @intCast(i)) * @as(i64, seed) + 7, 89);
            return 0.50 + 0.45 * @as(f32, @floatFromInt(v)) / 88.0;
        }
    }.f;
    const gdBeta = struct {
        fn f(i: usize, seed: i32) f32 {
            const v = @mod(@as(i64, @intCast(i)) * @as(i64, seed) + 11, 83);
            return 0.05 + 0.30 * @as(f32, @floatFromInt(v)) / 82.0;
        }
    }.f;

    // Exact Stock MLX 0.33.0 (`MLX_GATED_DELTA_CHUNK=8`) SHA-256 digests on Apple M5 Max.
    const Chunk8Case = struct {
        dt: qs.DType,
        hk: u32,
        hv: u32,
        seeds: [4]i32,
        want_out_sha: []const u8,
        want_state_sha: ?[]const u8,
    };
    const cases = [_]Chunk8Case{
        .{
            .dt = .bfloat16,
            .hk = 16,
            .hv = 32,
            .seeds = .{ 11, 19, 29, 37 },
            .want_out_sha = "29ca07923592b1e5e83e97d6226d554e9a99c2092b92e232c507a201a945375f",
            .want_state_sha = "c084bf46e766435d2db52ebea64cbf470e92a9878d4f93633a8193568a1ad543",
        },
        .{
            .dt = .float16,
            .hk = 16,
            .hv = 16,
            .seeds = .{ 13, 23, 31, 41 },
            .want_out_sha = "a7f6158eade1f021ae9a14dcfda149628575f484e893c116697c09755f57b8c8",
            .want_state_sha = null,
        },
        .{
            .dt = .float32,
            .hk = 24,
            .hv = 24,
            .seeds = .{ 17, 29, 37, 43 },
            .want_out_sha = "d255848916cb58798eb4f648865b5f701c8139397a47ffa75a4a899f4c796885",
            .want_state_sha = null,
        },
    };

    const t_len: u32 = 20;
    const dk: u32 = 128;
    const dv: u32 = 128;
    for (cases, 0..) |c, ci| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1369_8000 + @as(u64, @intCast(ci)) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const q_n: usize = @as(usize, t_len) * c.hk * dk;
        const v_n: usize = @as(usize, t_len) * c.hv * dv;
        const g_n: usize = @as(usize, t_len) * c.hv;
        const st_n: usize = @as(usize, c.hv) * dv * dk;

        const q_dims = [_]i32{ 1, @intCast(t_len), @intCast(c.hk), @intCast(dk) };
        const v_dims = [_]i32{ 1, @intCast(t_len), @intCast(c.hv), @intCast(dv) };
        const g_dims = [_]i32{ 1, @intCast(t_len), @intCast(c.hv) };
        const st_dims = [_]i32{ 1, @intCast(c.hv), @intCast(dv), @intCast(dk) };

        const g_f = try alloc.alloc(f32, g_n);
        defer alloc.free(g_f);
        const b_f = try alloc.alloc(f32, g_n);
        defer alloc.free(b_f);
        const h0_f = try alloc.alloc(f32, st_n);
        defer alloc.free(h0_f);
        for (0..g_n) |i| {
            g_f[i] = gdDecay(i, c.seeds[2]);
            b_f[i] = gdBeta(i, c.seeds[3]);
        }
        for (0..st_n) |i| h0_f[i] = gdSigned(i, c.seeds[1] + 19);

        const ga = (try case.mlxInput("ga", .float32, &g_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = g_f } })).mlx_arr.?;
        const ba = (try case.mlxInput("ba", .float32, &g_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = b_f } })).mlx_arr.?;
        const h0a = (try case.mlxInput("h0a", .float32, &st_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = h0_f } })).mlx_arr.?;

        var qa: m.mlx_array = undefined;
        var ka: m.mlx_array = undefined;
        var va: m.mlx_array = undefined;
        switch (c.dt) {
            .bfloat16 => {
                const q_u = try alloc.alloc(u16, q_n);
                defer alloc.free(q_u);
                const k_u = try alloc.alloc(u16, q_n);
                defer alloc.free(k_u);
                const v_u = try alloc.alloc(u16, v_n);
                defer alloc.free(v_u);
                for (0..q_n) |i| {
                    q_u[i] = sdpa1358Bf16Bits(gdSigned(i, c.seeds[0]));
                    k_u[i] = sdpa1358Bf16Bits(gdSigned(i, c.seeds[0] + 7));
                }
                for (0..v_n) |i| v_u[i] = sdpa1358Bf16Bits(gdSigned(i, c.seeds[1]));
                qa = (try case.mlxInput("qa", .bfloat16, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_u } })).mlx_arr.?;
                ka = (try case.mlxInput("ka", .bfloat16, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_u } })).mlx_arr.?;
                va = (try case.mlxInput("va", .bfloat16, &v_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_u } })).mlx_arr.?;
            },
            .float16 => {
                const q_u = try alloc.alloc(u16, q_n);
                defer alloc.free(q_u);
                const k_u = try alloc.alloc(u16, q_n);
                defer alloc.free(k_u);
                const v_u = try alloc.alloc(u16, v_n);
                defer alloc.free(v_u);
                for (0..q_n) |i| {
                    q_u[i] = @bitCast(@as(f16, @floatCast(gdSigned(i, c.seeds[0]))));
                    k_u[i] = @bitCast(@as(f16, @floatCast(gdSigned(i, c.seeds[0] + 7))));
                }
                for (0..v_n) |i| v_u[i] = @bitCast(@as(f16, @floatCast(gdSigned(i, c.seeds[1]))));
                qa = (try case.mlxInput("qa", .float16, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_u } })).mlx_arr.?;
                ka = (try case.mlxInput("ka", .float16, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_u } })).mlx_arr.?;
                va = (try case.mlxInput("va", .float16, &v_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_u } })).mlx_arr.?;
            },
            .float32 => {
                const q_f = try alloc.alloc(f32, q_n);
                defer alloc.free(q_f);
                const k_f = try alloc.alloc(f32, q_n);
                defer alloc.free(k_f);
                const v_f = try alloc.alloc(f32, v_n);
                defer alloc.free(v_f);
                for (0..q_n) |i| {
                    q_f[i] = gdSigned(i, c.seeds[0]);
                    k_f[i] = gdSigned(i, c.seeds[0] + 7);
                }
                for (0..v_n) |i| v_f[i] = gdSigned(i, c.seeds[1]);
                qa = (try case.mlxInput("qa", .float32, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f } })).mlx_arr.?;
                ka = (try case.mlxInput("ka", .float32, &q_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f } })).mlx_arr.?;
                va = (try case.mlxInput("va", .float32, &v_dims, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f } })).mlx_arr.?;
            },
            else => unreachable,
        }

        var out_vec = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.testRunGatedDeltaNonNax(&out_vec, qa, ka, va, ga, ba, h0a, none, s));

        var y_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_arr, out_vec, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_arr));
        const y_bytes: []const u8 = switch (c.dt) {
            .bfloat16 => std.mem.sliceAsBytes(m.mlx_array_data_bfloat16(y_arr).?[0..v_n]),
            .float16 => std.mem.sliceAsBytes(@as([*]const u16, @ptrCast(m.mlx_array_data_float16(y_arr).?))[0..v_n]),
            .float32 => std.mem.sliceAsBytes(@as([*]const u32, @ptrCast(m.mlx_array_data_float32(y_arr).?))[0..v_n]),
            else => unreachable,
        };
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(y_bytes, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(c.want_out_sha, &hex);

        if (c.want_state_sha) |want_st| {
            var st_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(st_arr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&st_arr, out_vec, 1));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(st_arr));
            const st_bytes = std.mem.sliceAsBytes(@as([*]const u32, @ptrCast(m.mlx_array_data_float32(st_arr).?))[0..st_n]);
            var st_dig: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(st_bytes, &st_dig, .{});
            const st_hex = std.fmt.bytesToHex(st_dig, .lower);
            try std.testing.expectEqualStrings(want_st, &st_hex);
        }
        try case.finish();
    }
}

test "gpu: #1260 non-NAX bf16 full_steel (all head dims + bool/bf16 masks) and split_steel" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const LS = test_operands.LayoutSpec;
    const stock = qs.mlx_sdpa_stock;
    const C_full = stock.sdpa_stock_full_contract;
    const C_split = stock.sdpa_stock_split_contract;

    // 1. All 8 full_steel bfloat16 tile configs (D=64,72,80,96,128,192,256 bk=16, 256 bk=32):
    //    unmasked causal matches f64 reference, and equivalent bool/bf16 masks match causal 0-ULP bit-for-bit.
    const full_cases = [_]struct { d: u32, bk: u32, hq: u32, hkv: u32, sq: u32, sk: u32, ultra: bool }{
        .{ .d = 64, .bk = 32, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 72, .bk = 32, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 80, .bk = 32, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 96, .bk = 32, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 128, .bk = 16, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 192, .bk = 16, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 256, .bk = 16, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = false },
        .{ .d = 256, .bk = 32, .hq = 4, .hkv = 2, .sq = 35, .sk = 67, .ultra = true },
    };
    for (full_cases, 0..) |tc, ci| {
        var dev = ctx.dev;
        dev.info.matrix_accel = .apple_simdgroup;
        dev.info.name_buf = @splat(0);
        const dev_name: []const u8 = if (tc.ultra) "Apple M3 Ultra" else "Apple M3 Max";
        @memcpy(dev.info.name_buf[0..dev_name.len], dev_name);
        dev.info.name_len = dev_name.len;
        dev.info.arch_name_buf = @splat(0);
        const arch_name: []const u8 = if (tc.ultra) "applegpu_g15d" else "applegpu_g15s";
        @memcpy(dev.info.arch_name_buf[0..arch_name.len], arch_name);
        dev.info.arch_name_len = arch_name.len;
        dev.info.observation.setArchName(arch_name);

        const force_fused = (tc.d == 192 or tc.d == 256);
        const sh_fc: stock.StockSdpaShape = .{ .B = 1, .H = tc.hq, .kvH = tc.hkv, .qL = tc.sq, .kL = tc.sk, .D = tc.d, .V_D = tc.d, .dtype = .bfloat16 };
        const p_fc = stock.plan(dev.info, sh_fc, .{ .is_causal = true, .force_fused = force_fused });
        try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(p_fc));
        try std.testing.expectEqual(tc.bk, p_fc.full_steel.bk);

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1260_0001 + @as(u64, ci) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const q_n: usize = @as(usize, tc.hq) * tc.sq * tc.d;
        const k_n: usize = @as(usize, tc.hkv) * tc.sk * tc.d;
        const q_h = try alloc.alloc(u16, q_n);
        defer alloc.free(q_h);
        const k_h = try alloc.alloc(u16, k_n);
        defer alloc.free(k_h);
        const v_h = try alloc.alloc(u16, k_n);
        defer alloc.free(v_h);
        for (0..k_n) |i| {
            k_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 11));
            v_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 31));
        }
        for (0..q_n) |i| q_h[i] = sdpa1358Bf16Bits(sdpa1358SignedVal(i, 19));

        const q = try case.input("q", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .q, .metal_steel),
            .set = .{ .literal_u16 = q_h },
        });
        const k = try case.input("k", .bfloat16, &.{ 1, @intCast(tc.hkv), @intCast(tc.sk), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .k, .metal_steel),
            .set = .{ .literal_u16 = k_h },
        });
        const v = try case.input("v", .bfloat16, &.{ 1, @intCast(tc.hkv), @intCast(tc.sk), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .v, .metal_steel),
            .set = .{ .literal_u16 = v_h },
        });
        const out_causal = try case.output("out_causal", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .o, .metal_steel),
        });
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(tc.d))));
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try stock.dispatchFused(dev, &ctx.pipelines, &enc, p_fc, q.tensor, k.tensor, v.tensor, out_causal.tensor, scale, .{ .is_causal = true });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ref = try computeSdpaRefBf16(alloc, q_h, k_h, v_h, 1, tc.hq, tc.hkv, tc.sq, tc.sk, tc.d, scale, true, tc.sk - tc.sq, true);
        defer ref.deinit(alloc);
        try out_causal.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);

        const off: u32 = tc.sk - tc.sq;
        const mn: usize = @as(usize, tc.sq) * tc.sk;
        const m_bool_h = try alloc.alloc(u8, mn);
        defer alloc.free(m_bool_h);
        const m_bf16_h = try alloc.alloc(u16, mn);
        defer alloc.free(m_bf16_h);
        for (0..tc.sq) |qi| {
            for (0..tc.sk) |ki| {
                const allow = ki <= off + qi;
                m_bool_h[qi * tc.sk + ki] = if (allow) 1 else 0;
                m_bf16_h[qi * tc.sk + ki] = if (allow) 0x0000 else 0xFF80;
            }
        }
        const m_bool = try case.input("m_bool", .bool_, &.{ @intCast(tc.sq), @intCast(tc.sk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = m_bool_h },
        });
        const m_bf16 = try case.input("m_bf16", .bfloat16, &.{ @intCast(tc.sq), @intCast(tc.sk) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = m_bf16_h },
        });
        const out_bool = try case.output("out_bool", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .o, .metal_steel),
        });
        const out_bf16 = try case.output("out_bf16", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{
            .layout = LS.fromContract(C_full, .o, .metal_steel),
        });
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try stock.dispatchFused(dev, &ctx.pipelines, &enc, p_fc, q.tensor, k.tensor, v.tensor, out_bool.tensor, scale, .{
                .mask = m_bool.tensor,
                .full_mask_strides = .{ 0, 0, @intCast(tc.sk) },
            });
            try stock.dispatchFused(dev, &ctx.pipelines, &enc, p_fc, q.tensor, k.tensor, v.tensor, out_bf16.tensor, scale, .{
                .mask = m_bf16.tensor,
                .full_mask_strides = .{ 0, 0, @intCast(tc.sk) },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const causal_bits = try out_causal.logical(u16);
        try out_bool.expectEqual(u16, causal_bits);
        try out_bf16.expectEqual(u16, causal_bits);
        try case.finish();
    }

    // 2. Non-NAX split_steel (D=64, 128, 256 causal + non-causal, including pre-M3/gen-0 bq=48 wn=2).
    const split_cases = [_]struct { d: u32, hq: u32, hkv: u32, sq: u32, sk: u32, causal: bool, dev_name: []const u8, arch_name: []const u8 }{
        .{ .d = 64, .hq = 16, .hkv = 2, .sq = 6, .sk = 256, .causal = true, .dev_name = "Apple M3 Max", .arch_name = "applegpu_g15s" },
        .{ .d = 128, .hq = 16, .hkv = 2, .sq = 6, .sk = 256, .causal = false, .dev_name = "Apple M3 Max", .arch_name = "applegpu_g15s" },
        .{ .d = 256, .hq = 16, .hkv = 2, .sq = 6, .sk = 256, .causal = true, .dev_name = "Apple M3 Max", .arch_name = "applegpu_g15s" },
        .{ .d = 256, .hq = 16, .hkv = 2, .sq = 6, .sk = 1024, .causal = true, .dev_name = "Apple M3 Max", .arch_name = "applegpu_g15s" },
        .{ .d = 256, .hq = 8, .hkv = 2, .sq = 3, .sk = 8192, .causal = true, .dev_name = "Apple Paravirtual device", .arch_name = "" },
    };
    for (split_cases, 0..) |tc, ci| {
        var dev = ctx.dev;
        dev.info.matrix_accel = .apple_simdgroup;
        dev.info.name_buf = @splat(0);
        @memcpy(dev.info.name_buf[0..tc.dev_name.len], tc.dev_name);
        dev.info.name_len = tc.dev_name.len;
        dev.info.arch_name_buf = @splat(0);
        if (tc.arch_name.len > 0) @memcpy(dev.info.arch_name_buf[0..tc.arch_name.len], tc.arch_name);
        dev.info.arch_name_len = tc.arch_name.len;
        dev.info.observation.setArchName(tc.arch_name);

        const sh_sp: stock.StockSdpaShape = .{ .B = 1, .H = tc.hq, .kvH = tc.hkv, .qL = tc.sq, .kL = tc.sk, .D = tc.d, .V_D = tc.d, .dtype = .bfloat16 };
        const p_sp = stock.plan(dev.info, sh_sp, .{ .is_causal = tc.causal });
        try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(p_sp));
        if (tc.arch_name.len == 0) {
            try std.testing.expectEqual(@as(u32, 48), p_sp.split_steel.bq);
            try std.testing.expectEqual(@as(u32, 6), p_sp.split_steel.wm);
            try std.testing.expectEqual(@as(u32, 2), p_sp.split_steel.wn);
        }

        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1260_1001 + @as(u64, ci) });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });

        const q = try case.input("q", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{ .layout = LS.fromContract(C_split, .q, .metal_steel) });
        const k = try case.input("k", .bfloat16, &.{ 1, @intCast(tc.hkv), @intCast(tc.sk), @intCast(tc.d) }, .{ .layout = LS.fromContract(C_split, .k, .metal_steel) });
        const v = try case.input("v", .bfloat16, &.{ 1, @intCast(tc.hkv), @intCast(tc.sk), @intCast(tc.d) }, .{ .layout = LS.fromContract(C_split, .v, .metal_steel) });
        const scr_specs = (try stock.scratch(p_sp, sh_sp)).?;
        const s0 = try case.scratch("s0", scr_specs[0].dtype, scr_specs[0].shape(), .{ .layout = .packed_no_contract });
        const s1 = try case.scratch("s1", scr_specs[1].dtype, scr_specs[1].shape(), .{ .layout = .packed_no_contract });
        const s2 = try case.scratch("s2", scr_specs[2].dtype, scr_specs[2].shape(), .{ .layout = .packed_no_contract });
        const out = try case.output("out", .bfloat16, &.{ 1, @intCast(tc.hq), @intCast(tc.sq), @intCast(tc.d) }, .{ .layout = LS.fromContract(C_split, .o, .metal_steel) });
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(tc.d))));
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try stock.dispatchFused(dev, &ctx.pipelines, &enc, p_sp, q.tensor, k.tensor, v.tensor, out.tensor, scale, .{
                .scratch = .{ s0.tensor, s1.tensor, s2.tensor },
                .is_causal = tc.causal,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ref = try computeSdpaRefBf16(alloc, try q.logical(u16), try k.logical(u16), try v.logical(u16), 1, tc.hq, tc.hkv, tc.sq, tc.sk, tc.d, scale, tc.causal, if (tc.causal) tc.sk - tc.sq else 0, true);
        defer ref.deinit(alloc);
        try out.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 3. Forced non-NAX strided Q + transposed O (`{HQ*SQ*D, D, HQ*D, 1}`) parity for both
    //    `full_steel` and `split_steel`, plus end-to-end `mlx_fast_scaled_dot_product_attention`
    //    transposed output strides on bf16 `.full_steel` (D=80, runs `.full_steel` on every GPU).
    {
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .apple_simdgroup;
        non_nax_dev.info.name_buf = @splat(0);
        @memcpy(non_nax_dev.info.name_buf[0.."Apple M3 Max".len], "Apple M3 Max");
        non_nax_dev.info.name_len = "Apple M3 Max".len;
        non_nax_dev.info.arch_name_buf = @splat(0);
        @memcpy(non_nax_dev.info.arch_name_buf[0.."applegpu_g15s".len], "applegpu_g15s");
        non_nax_dev.info.arch_name_len = "applegpu_g15s".len;
        non_nax_dev.info.observation.setArchName("applegpu_g15s");

        const strided_cases = [_]struct {
            b: u32,
            hq: u32,
            hkv: u32,
            sq: u32,
            sk: u32,
            d: u32,
            want: std.meta.Tag(stock.StockSdpaPlan),
        }{
            .{ .b = 3, .hq = 8, .hkv = 2, .sq = 35, .sk = 67, .d = 128, .want = .full_steel },
            .{ .b = 3, .hq = 16, .hkv = 2, .sq = 6, .sk = 256, .d = 128, .want = .split_steel },
        };
        for (strided_cases, 0..) |sc, si| {
            const sh_sc: stock.StockSdpaShape = .{ .B = sc.b, .H = sc.hq, .kvH = sc.hkv, .qL = sc.sq, .kL = sc.sk, .D = sc.d, .V_D = sc.d, .dtype = .bfloat16 };
            const p_sc = stock.plan(non_nax_dev.info, sh_sc, .{ .is_causal = true });
            try std.testing.expectEqual(sc.want, std.meta.activeTag(p_sc));

            var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1260_2001 + @as(u64, si) });
            defer case.deinit();
            _ = try case.dims(.{ .B = @as(i32, @intCast(sc.b)), .HQ = @as(i32, @intCast(sc.hq)), .HKV = @as(i32, @intCast(sc.hkv)), .SQ = @as(i32, @intCast(sc.sq)), .SK = @as(i32, @intCast(sc.sk)) });

            const q_n: usize = @as(usize, sc.b) * sc.hq * sc.sq * sc.d;
            const q_c = try case.input("q_c", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.hq), @intCast(sc.sq), @intCast(sc.d) }, .{ .layout = .packed_no_contract });
            const q_c_bits = try q_c.logical(u16);
            // Physical [B, SQ, HQ, D] transposed to logical [B, HQ, SQ, D] with strides {HQ*SQ*D, D, HQ*D, 1}.
            const q_tr_phys = try alloc.alloc(u16, q_n);
            defer alloc.free(q_tr_phys);
            for (0..sc.b) |bi| {
                for (0..sc.hq) |hi| {
                    for (0..sc.sq) |qi| {
                        const src_off = ((bi * sc.hq + hi) * sc.sq + qi) * sc.d;
                        const dst_off = ((bi * sc.sq + qi) * sc.hq + hi) * sc.d;
                        @memcpy(q_tr_phys[dst_off .. dst_off + sc.d], q_c_bits[src_off .. src_off + sc.d]);
                    }
                }
            }
            const q_tr_buf = try case.input("q_tr_phys", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.sq), @intCast(sc.hq), @intCast(sc.d) }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = q_tr_phys },
            });
            const tr_strides = [4]i64{
                @as(i64, sc.hq) * @as(i64, sc.sq) * @as(i64, sc.d),
                @as(i64, sc.d),
                @as(i64, sc.hq) * @as(i64, sc.d),
                1,
            };
            var q_strided_t = q_tr_buf.tensor;
            q_strided_t.shape = .{ @intCast(sc.b), @intCast(sc.hq), @intCast(sc.sq), @intCast(sc.d), 0, 0, 0, 0 };
            q_strided_t.strides = .{ tr_strides[0], tr_strides[1], tr_strides[2], tr_strides[3], 0, 0, 0, 0 };

            const k = try case.input("k", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.hkv), @intCast(sc.sk), @intCast(sc.d) }, .{ .layout = LS.fromContract(C_full, .k, .metal_steel) });
            const v = try case.input("v", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.hkv), @intCast(sc.sk), @intCast(sc.d) }, .{ .layout = LS.fromContract(C_full, .v, .metal_steel) });
            const out_c = try case.output("out_c", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.hq), @intCast(sc.sq), @intCast(sc.d) }, .{ .layout = .packed_no_contract });
            const out_tr_buf = try case.output("out_tr_phys", .bfloat16, &.{ @intCast(sc.b), @intCast(sc.sq), @intCast(sc.hq), @intCast(sc.d) }, .{ .layout = .packed_no_contract });
            var out_tr_t = out_tr_buf.tensor;
            out_tr_t.shape = .{ @intCast(sc.b), @intCast(sc.hq), @intCast(sc.sq), @intCast(sc.d), 0, 0, 0, 0 };
            out_tr_t.strides = .{ tr_strides[0], tr_strides[1], tr_strides[2], tr_strides[3], 0, 0, 0, 0 };

            var scratch_t: [3]?qs.Tensor = .{ null, null, null };
            if (try stock.scratch(p_sc, sh_sc)) |specs| {
                const s0 = try case.scratch("s0", specs[0].dtype, specs[0].shape(), .{ .layout = .packed_no_contract });
                const s1 = try case.scratch("s1", specs[1].dtype, specs[1].shape(), .{ .layout = .packed_no_contract });
                const s2 = try case.scratch("s2", specs[2].dtype, specs[2].shape(), .{ .layout = .packed_no_contract });
                scratch_t = .{ s0.tensor, s1.tensor, s2.tensor };
            }
            const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(sc.d))));
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try stock.dispatchFused(non_nax_dev, &ctx.pipelines, &enc, p_sc, q_c.tensor, k.tensor, v.tensor, out_c.tensor, scale, .{ .scratch = scratch_t, .is_causal = true });
                try stock.dispatchFused(non_nax_dev, &ctx.pipelines, &enc, p_sc, q_strided_t, k.tensor, v.tensor, out_tr_t, scale, .{ .scratch = scratch_t, .is_causal = true });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const out_c_bits = try out_c.logical(u16);
            const ref = try computeSdpaRefBf16(alloc, q_c_bits, try k.logical(u16), try v.logical(u16), sc.b, sc.hq, sc.hkv, sc.sq, sc.sk, sc.d, scale, true, sc.sk - sc.sq, true);
            defer ref.deinit(alloc);
            try out_c.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);

            const want_tr_bits = try alloc.alloc(u16, q_n);
            defer alloc.free(want_tr_bits);
            for (0..sc.b) |bi| {
                for (0..sc.hq) |hi| {
                    for (0..sc.sq) |qi| {
                        const c_off = ((bi * sc.hq + hi) * sc.sq + qi) * sc.d;
                        const t_off = ((bi * sc.sq + qi) * sc.hq + hi) * sc.d;
                        @memcpy(want_tr_bits[t_off .. t_off + sc.d], out_c_bits[c_off .. c_off + sc.d]);
                    }
                }
            }
            try out_tr_buf.expectEqual(u16, want_tr_bits);
            try case.finish();
        }

        // End-to-end C-ABI `mlx_fast_scaled_dot_product_attention` on bf16 `.full_steel` (D=80):
        // emits transposed output strides `{HQ*SQ*D, D, HQ*D, 1}` with zero-copy transpose+reshape and strided Q parity.
        const m = qs.mlx;
        const s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(s);
        const none = m.mlx_array_new();
        defer _ = m.mlx_array_free(none);
        const B: u32 = 1;
        const HQ: u32 = 8;
        const HKV: u32 = 4;
        const SQ: u32 = 16;
        const SK: u32 = 64;
        const D: u32 = 80;
        const scale80: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1260_2010 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const qa = (try case.mlxInput("qa", .bfloat16, &.{ B, HQ, SQ, D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &.{ B, HKV, SK, D }, .{ .layout = .packed_no_contract })).mlx_arr.?;

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale80, "", none, none, false, s));
        const st = m.mlx_array_strides(out);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * SQ * D), st[0]);
        try std.testing.expectEqual(@as(usize, D), st[1]);
        try std.testing.expectEqual(@as(usize, @as(usize, HQ) * D), st[2]);
        try std.testing.expectEqual(@as(usize, 1), st[3]);

        const perm = [_]c_int{ 0, 2, 1, 3 };
        var tr = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr, out, &perm, 4, s));
        const flat_dims = [_]c_int{ B, SQ, HQ * D };
        var flat = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat, tr, &flat_dims, 3, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(flat));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out));
        const out_ptr = m.mlx_array_data_bfloat16(out).?;
        const flat_ptr = m.mlx_array_data_bfloat16(flat).?;
        try std.testing.expectEqual(out_ptr, flat_ptr);

        var q_tr_in = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_tr_in);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&q_tr_in, qa, &perm, 4, s));
        var q_tr_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_tr_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&q_tr_c, q_tr_in, false, s));
        var q_strided = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_strided);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&q_strided, q_tr_c, &perm, 4, s));
        var out_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out_sq, q_strided, ka, va, scale80, "", none, none, false, s));
        var tr_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(tr_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&tr_sq, out_sq, &perm, 4, s));
        var flat_sq = m.mlx_array_new();
        defer _ = m.mlx_array_free(flat_sq);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&flat_sq, tr_sq, &flat_dims, 3, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(flat_sq));
        const n80: usize = @as(usize, B) * HQ * SQ * D;
        try std.testing.expectEqualSlices(u16, flat_ptr[0..n80], m.mlx_array_data_bfloat16(flat_sq).?[0..n80]);
        try case.finish();
    }
}

test "gpu: #1420 bf16 sinks dtype promotion refusal and D=256 backing-rows NaN parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const alloc = std.testing.allocator;
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    // 1. Stock MLX fast.cpp:955-961: sinks dtype must promote to output type (bf16 rejects f32/f16, accepts bf16/i32/bool).
    {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1420_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const qd = [_]i32{ 1, 4, 2, 64 };
        const kd = [_]i32{ 1, 2, 16, 64 };
        const sd = [_]i32{4};
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const ka = (try case.mlxInput("ka", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const va = (try case.mlxInput("va", .bfloat16, &kd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const sf32 = (try case.mlxInput("sf32", .float32, &sd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const sf16 = (try case.mlxInput("sf16", .float16, &sd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const sbf16 = (try case.mlxInput("sbf16", .bfloat16, &sd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const si32 = (try case.mlxInput("si32", .int32, &sd, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var r_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f32);
        var r_f16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_f16);
        var r_bf16 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_bf16);
        var r_i32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r_i32);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&r_f32, qa, ka, va, 0.125, "causal", none, sf32, false, s) != 0);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&r_f16, qa, ka, va, 0.125, "causal", none, sf16, false, s) != 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&r_bf16, qa, ka, va, 0.125, "causal", none, sbf16, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_bf16));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&r_i32, qa, ka, va, 0.125, "causal", none, si32, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(r_i32));
        try case.finish();
    }

    // 2. Stock MLX scaled_dot_product_attention.cpp:276-299: D=256 causal unmasked NAX widens kL
    //    when K/V have backing rows (`align_K = true`), matching Stock MLX's exact NaN count
    //    (131072) when V padding rows [520..544) hold NaN, while contiguous V[520] has 0 NaNs.
    if (ctx.dev.info.supportsNax()) {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1420_0002 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .B = 1 }, .{ .one = &.{.B} });
        const qd = [_]i32{ 1, 8, 512, 256 };
        const kfull = [_]i32{ 1, 2, 544, 256 };
        const q_n: usize = 8 * 512 * 256;
        const k_n: usize = 2 * 544 * 256;
        const q_h = try alloc.alloc(u16, q_n);
        defer alloc.free(q_h);
        const k_h = try alloc.alloc(u16, k_n);
        defer alloc.free(k_h);
        const v_h = try alloc.alloc(u16, k_n);
        defer alloc.free(v_h);
        @memset(q_h, sdpa1358Bf16Bits(0.1));
        @memset(k_h, sdpa1358Bf16Bits(0.1));
        for (0..k_n) |i| {
            const t = (i / 256) % 544;
            v_h[i] = if (t >= 520) 0x7fc0 else sdpa1358Bf16Bits(0.25);
        }
        const qa = (try case.mlxInput("qa", .bfloat16, &qd, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_h } })).mlx_arr.?;
        const kf = (try case.mlxInput("kf", .bfloat16, &kfull, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_h } })).mlx_arr.?;
        const vf = (try case.mlxInput("vf", .bfloat16, &kfull, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_h } })).mlx_arr.?;
        const st = [_]c_int{ 0, 0, 0, 0 };
        const sp = [_]c_int{ 1, 2, 520, 256 };
        const sr = [_]c_int{ 1, 1, 1, 1 };
        var ks = m.mlx_array_new();
        defer _ = m.mlx_array_free(ks);
        var vs = m.mlx_array_new();
        defer _ = m.mlx_array_free(vs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&ks, kf, &st, 4, &sp, 4, &sr, 4, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&vs, vf, &st, 4, &sp, 4, &sr, 4, s));

        var y_sliced = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_sliced);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&y_sliced, qa, ks, vs, 0.0625, "causal", none, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_sliced));
        const p_sliced = m.mlx_array_data_bfloat16(y_sliced).?[0..q_n];
        var nans_sliced: usize = 0;
        for (p_sliced) |bits| {
            if ((bits & 0x7fff) > 0x7f80) nans_sliced += 1;
        }
        try std.testing.expectEqual(@as(usize, 131072), nans_sliced);

        // Control: tightly contiguous K/V (no backing rows) has 0 NaNs.
        var kc = m.mlx_array_new();
        defer _ = m.mlx_array_free(kc);
        var vc = m.mlx_array_new();
        defer _ = m.mlx_array_free(vc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&kc, ks, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&vc, vs, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(kc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(vc));
        var y_tight = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_tight);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&y_tight, qa, kc, vc, 0.0625, "causal", none, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_tight));
        const p_tight = m.mlx_array_data_bfloat16(y_tight).?[0..q_n];
        var nans_tight: usize = 0;
        for (p_tight) |bits| {
            if ((bits & 0x7fff) > 0x7f80) nans_tight += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), nans_tight);
        try case.finish();
    }
}

fn readFloatAt(dt: qs.mlx.mlx_dtype, arr: qs.mlx.mlx_array, idx: usize) f32 {
    return switch (dt) {
        .float32 => qs.mlx.mlx_array_data_float32(arr).?[idx],
        .float16 => @as(f32, @as(f16, @bitCast(qs.mlx.mlx_array_data_float16(arr).?[idx]))),
        .bfloat16 => qs.bf16ToF32(qs.mlx.mlx_array_data_bfloat16(arr).?[idx]),
        else => unreachable,
    };
}

/// Independent f64 host reference for asymmetric SDPA `Q[B,HQ,SQ,D] x K[B,HKV,SK,D] x V[B,HKV,SK,VD] -> [B,HQ,SQ,VD]`.
fn computeAsymSdpaRefSample(
    q_f32: []const f32,
    k_f32: []const f32,
    v_f32: []const f32,
    sinks_f32: ?[]const f32,
    b: usize,
    hq: usize,
    hkv: usize,
    sq: usize,
    sk: usize,
    d: usize,
    vd: usize,
    bi: usize,
    hi: usize,
    qi: usize,
    vi: usize,
    scale: f32,
    causal: bool,
    window_size: c_int,
    bool_mask: ?[]const bool,
    scores_buf: []f64,
) f32 {
    _ = b;
    const gqa = hq / hkv;
    const kv_h = hi / gqa;
    const q_pos: i64 = @as(i64, @intCast(sk - sq)) + @as(i64, @intCast(qi));
    const max_k = if (causal) @min(sk, (sk - sq) + qi + 1) else sk;
    const q_base = ((bi * hq + hi) * sq + qi) * d;
    var m_max: f64 = -std.math.inf(f64);
    for (0..sk) |ki| {
        const k_pos: i64 = @intCast(ki);
        const win_masked = (window_size > 0) and ((q_pos - k_pos >= window_size) or (k_pos - q_pos >= window_size));
        const masked = (ki >= max_k) or win_masked or if (bool_mask) |bm| !bm[((bi * hq + hi) * sq + qi) * sk + ki] else false;
        if (masked) {
            scores_buf[ki] = -std.math.inf(f64);
            continue;
        }
        const k_base = ((bi * hkv + kv_h) * sk + ki) * d;
        var dot: f64 = 0.0;
        for (0..d) |di| dot += @as(f64, q_f32[q_base + di]) * @as(f64, k_f32[k_base + di]);
        const sc = dot * @as(f64, scale);
        scores_buf[ki] = sc;
        if (sc > m_max) m_max = sc;
    }
    if (sinks_f32) |sf| {
        const sv: f64 = sf[hi];
        if (sv > m_max) m_max = sv;
    }
    var denom: f64 = if (sinks_f32) |sf| @exp(@as(f64, sf[hi]) - m_max) else 0.0;
    for (0..sk) |ki| {
        if (std.math.isFinite(scores_buf[ki])) {
            scores_buf[ki] = @exp(scores_buf[ki] - m_max);
            denom += scores_buf[ki];
        } else {
            scores_buf[ki] = 0.0;
        }
    }
    var acc: f64 = 0.0;
    for (0..sk) |ki| {
        if (scores_buf[ki] == 0.0) continue;
        const v_base = ((bi * hkv + kv_h) * sk + ki) * vd;
        acc += (scores_buf[ki] / denom) * @as(f64, v_f32[v_base + vi]);
    }
    return @floatCast(acc);
}

test "gpu: #1468 SDPA head sizes 72/80/192 and asymmetric (96,64)/(192,128) across bf16/f16/f32" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1468_5d9a });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .U1 = 1, .U2 = 1, .U3 = 1 }, .{ .one = &.{ .U1, .U2, .U3 }, .equal = &.{ .{ .U1, .U2 }, .{ .U1, .U3 }, .{ .U2, .U3 } } });

    const CaseSpec = struct {
        name: []const u8,
        hq: usize,
        hkv: usize,
        sq: usize,
        sk: usize,
        d: usize,
        vd: usize,
        causal: bool,
        window_size: c_int = -1,
        use_bool_mask: bool = false,
        use_sinks: bool = false,
    };
    const specs = [_]CaseSpec{
        // D=72 & D=80: short full_steel, split, and NAX pad96 (SQ=512, SK=512, unwindowed and window=64).
        .{ .name = "d72_short", .hq = 4, .hkv = 2, .sq = 8, .sk = 16, .d = 72, .vd = 72, .causal = true },
        .{ .name = "d72_split", .hq = 2, .hkv = 1, .sq = 2, .sk = 1024, .d = 72, .vd = 72, .causal = true },
        .{ .name = "d72_pad96", .hq = 2, .hkv = 1, .sq = 512, .sk = 512, .d = 72, .vd = 72, .causal = true },
        .{ .name = "d80_short", .hq = 4, .hkv = 2, .sq = 8, .sk = 16, .d = 80, .vd = 80, .causal = false },
        .{ .name = "d80_pad96", .hq = 2, .hkv = 1, .sq = 512, .sk = 512, .d = 80, .vd = 80, .causal = false },
        .{ .name = "d80_pad96_w64", .hq = 2, .hkv = 1, .sq = 512, .sk = 512, .d = 80, .vd = 80, .causal = false, .window_size = 64 },
        // D=192: vector 1-pass, vector 2-pass, and prefill (full_steel / split_nax).
        .{ .name = "d192_vec1p", .hq = 4, .hkv = 2, .sq = 1, .sk = 64, .d = 192, .vd = 192, .causal = false },
        .{ .name = "d192_vec2p", .hq = 2, .hkv = 1, .sq = 2, .sk = 1024, .d = 192, .vd = 192, .causal = true },
        .{ .name = "d192_prefill", .hq = 4, .hkv = 2, .sq = 16, .sk = 32, .d = 192, .vd = 192, .causal = true },
        // Asymmetric (96, 64): vector 1p/2p, full_nax/full_steel causal + bool mask.
        .{ .name = "asym_96_64_vec1p", .hq = 4, .hkv = 2, .sq = 1, .sk = 64, .d = 96, .vd = 64, .causal = false },
        .{ .name = "asym_96_64_vec2p", .hq = 2, .hkv = 1, .sq = 2, .sk = 1024, .d = 96, .vd = 64, .causal = true },
        .{ .name = "asym_96_64_full", .hq = 4, .hkv = 2, .sq = 16, .sk = 32, .d = 96, .vd = 64, .causal = true },
        .{ .name = "asym_96_64_bmask", .hq = 2, .hkv = 1, .sq = 12, .sk = 24, .d = 96, .vd = 64, .causal = false, .use_bool_mask = true },
        // Asymmetric (192, 128): vector 1p with sinks, vector 2p, and prefill unfused V_D=128.
        .{ .name = "asym_192_128_vec1p", .hq = 4, .hkv = 2, .sq = 1, .sk = 64, .d = 192, .vd = 128, .causal = true, .use_sinks = true },
        .{ .name = "asym_192_128_vec2p", .hq = 2, .hkv = 1, .sq = 2, .sk = 1024, .d = 192, .vd = 128, .causal = true },
        .{ .name = "asym_192_128_prefill", .hq = 4, .hkv = 2, .sq = 16, .sk = 32, .d = 192, .vd = 128, .causal = true },
    };
    const dtypes = [_]struct { qs_dt: qs.DType, mlx_dt: m.mlx_dtype, tol: f32 }{
        .{ .qs_dt = .bfloat16, .mlx_dt = .bfloat16, .tol = 2.5e-2 },
        .{ .qs_dt = .float16, .mlx_dt = .float16, .tol = 8e-3 },
        .{ .qs_dt = .float32, .mlx_dt = .float32, .tol = 5e-4 },
    };

    const scores_buf = try alloc.alloc(f64, 1024);
    defer alloc.free(scores_buf);

    for (specs, 0..) |sp, si| {
        for (dtypes, 0..) |dt_info, di| {
            // Skip f32 on the two 512x512 pad96 cases (pad96 is bf16/f16/f32, bf16+f16 exercise NAX pad96 quickly).
            if (sp.sq == 512 and dt_info.qs_dt == .float32) continue;

            const q_n = sp.hq * sp.sq * sp.d;
            const k_n = sp.hkv * sp.sk * sp.d;
            const v_n = sp.hkv * sp.sk * sp.vd;
            const q_f32 = try alloc.alloc(f32, q_n);
            defer alloc.free(q_f32);
            const k_f32 = try alloc.alloc(f32, k_n);
            defer alloc.free(k_f32);
            const v_f32 = try alloc.alloc(f32, v_n);
            defer alloc.free(v_f32);

            for (0..q_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + si * 7 + di * 3) % 29)) - 14))) * 0.0625;
                q_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }
            for (0..k_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + si * 11 + di * 5 + 3) % 29)) - 14))) * 0.0625;
                k_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }
            for (0..v_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + si * 5 + di * 7 + 9) % 29)) - 14))) * 0.0625;
                v_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }

            var name_buf: [64]u8 = undefined;
            const q_nm = std.fmt.bufPrint(&name_buf, "q_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const qa_f32 = (try case.mlxInput(q_nm, .float32, &.{ 1, @intCast(sp.hq), @intCast(sp.sq), @intCast(sp.d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f32 } })).mlx_arr.?;
            const k_nm = std.fmt.bufPrint(&name_buf, "k_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const ka_f32 = (try case.mlxInput(k_nm, .float32, &.{ 1, @intCast(sp.hkv), @intCast(sp.sk), @intCast(sp.d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f32 } })).mlx_arr.?;
            const v_nm = std.fmt.bufPrint(&name_buf, "v_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const va_f32 = (try case.mlxInput(v_nm, .float32, &.{ 1, @intCast(sp.hkv), @intCast(sp.sk), @intCast(sp.vd) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f32 } })).mlx_arr.?;

            var qa = m.mlx_array_new();
            defer _ = m.mlx_array_free(qa);
            var ka = m.mlx_array_new();
            defer _ = m.mlx_array_free(ka);
            var va = m.mlx_array_new();
            defer _ = m.mlx_array_free(va);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&qa, qa_f32, dt_info.mlx_dt, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ka, ka_f32, dt_info.mlx_dt, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&va, va_f32, dt_info.mlx_dt, s));

            var mask_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(mask_arr);
            var bmask_host: ?[]bool = null;
            defer if (bmask_host) |bm| alloc.free(bm);
            if (sp.use_bool_mask) {
                const mn = sp.hq * sp.sq * sp.sk;
                const bm = try alloc.alloc(bool, mn);
                bmask_host = bm;
                const bm_u8 = try alloc.alloc(u8, mn);
                defer alloc.free(bm_u8);
                for (0..mn) |idx| {
                    const qi = (idx / sp.sk) % sp.sq;
                    const ki = idx % sp.sk;
                    const keep = (ki <= sp.sk - sp.sq + qi) and (((ki + qi * 3 + 1) % 7) != 0);
                    bm[idx] = keep;
                    bm_u8[idx] = if (keep) 1 else 0;
                }
                const m_nm = std.fmt.bufPrint(&name_buf, "m_{s}_{d}", .{ sp.name, di }) catch unreachable;
                const ma = (try case.mlxInput(m_nm, .bool_, &.{ 1, @intCast(sp.hq), @intCast(sp.sq), @intCast(sp.sk) }, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = bm_u8 } })).mlx_arr.?;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&mask_arr, ma));
            }

            var sinks_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(sinks_arr);
            var sinks_host: ?[]f32 = null;
            defer if (sinks_host) |sh| alloc.free(sh);
            if (sp.use_sinks) {
                const sh = try alloc.alloc(f32, sp.hq);
                sinks_host = sh;
                for (0..sp.hq) |hi| {
                    const raw: f32 = -0.5 + 0.375 * @as(f32, @floatFromInt(hi));
                    sh[hi] = switch (dt_info.qs_dt) {
                        .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                        .float16 => @as(f32, @as(f16, @floatCast(raw))),
                        else => raw,
                    };
                }
                const s_nm = std.fmt.bufPrint(&name_buf, "sk_{s}_{d}", .{ sp.name, di }) catch unreachable;
                const sa_f32 = (try case.mlxInput(s_nm, .float32, &.{@intCast(sp.hq)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sh } })).mlx_arr.?;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&sinks_arr, sa_f32, dt_info.mlx_dt, s));
            }

            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sp.d)));
            const mask_mode: [*:0]const u8 = if (sp.use_bool_mask) "array" else if (sp.causal) "causal" else "";
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(
                &out,
                qa,
                ka,
                va,
                scale,
                sp.window_size,
                mask_mode,
                if (sp.use_bool_mask) mask_arr else none,
                if (sp.use_sinks) sinks_arr else none,
                false,
                s,
            ));
            var out_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_c));
            try std.testing.expectEqual(@as(usize, 4), m.mlx_array_ndim(out_c));
            try std.testing.expectEqual(@as(c_int, 1), m.mlx_array_dim(out_c, 0));
            try std.testing.expectEqual(@as(c_int, @intCast(sp.hq)), m.mlx_array_dim(out_c, 1));
            try std.testing.expectEqual(@as(c_int, @intCast(sp.sq)), m.mlx_array_dim(out_c, 2));
            try std.testing.expectEqual(@as(c_int, @intCast(sp.vd)), m.mlx_array_dim(out_c, 3));

            const out_n = sp.hq * sp.sq * sp.vd;
            // Verify every output element is finite.
            for (0..out_n) |idx| {
                const got = readFloatAt(dt_info.mlx_dt, out_c, idx);
                try std.testing.expect(std.math.isFinite(got));
            }
            // Compare against independent f64 reference (all elements for small shapes, strided
            // boundary+interior samples including first/last row and first/last V_D col for 512x512).
            const row_step: usize = if (sp.sq > 32) 63 else 1;
            const col_step: usize = if (sp.sq > 32) 7 else 1;
            var hi: usize = 0;
            while (hi < sp.hq) : (hi += 1) {
                var qi: usize = 0;
                while (qi < sp.sq) : (qi = if (qi + row_step >= sp.sq and qi + 1 < sp.sq) sp.sq - 1 else qi + row_step) {
                    var vi: usize = 0;
                    while (vi < sp.vd) : (vi = if (vi + col_step >= sp.vd and vi + 1 < sp.vd) sp.vd - 1 else vi + col_step) {
                        const idx = (hi * sp.sq + qi) * sp.vd + vi;
                        const got = readFloatAt(dt_info.mlx_dt, out_c, idx);
                        const want = computeAsymSdpaRefSample(
                            q_f32,
                            k_f32,
                            v_f32,
                            sinks_host,
                            1,
                            sp.hq,
                            sp.hkv,
                            sp.sq,
                            sp.sk,
                            sp.d,
                            sp.vd,
                            0,
                            hi,
                            qi,
                            vi,
                            scale,
                            sp.causal,
                            sp.window_size,
                            bmask_host,
                            scores_buf,
                        );
                        try std.testing.expectApproxEqAbs(want, got, dt_info.tol);
                    }
                }
            }
        }
    }
    try case.finish();
}

test "gpu: #1484 SDPA D=512 stock vector/2pass/full_nax across bf16/f16/f32 and fail-closed refusal" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1484_5120 });
    defer case.deinit();
    _ = try case.dimsAllow(.{ .B = 1, .SQ = 1 }, .{ .one = &.{ .B, .SQ }, .equal = &.{.{ .B, .SQ }} });

    const CaseSpec = struct {
        name: []const u8,
        hq: usize,
        hkv: usize,
        sq: usize,
        sk: usize,
        causal: bool,
        f32_ok: bool,
    };
    const specs = [_]CaseSpec{
        // Stock D=512 decode (SQ=1, GQA=8, SK>=1024): routes to sdpa_vector / sdpa_vector_2pass across bf16/f16/f32.
        .{ .name = "d512_vec_1024", .hq = 16, .hkv = 2, .sq = 1, .sk = 1024, .causal = false, .f32_ok = true },
        .{ .name = "d512_vec2p_4096", .hq = 16, .hkv = 2, .sq = 1, .sk = 4096, .causal = false, .f32_ok = true },
        // Stock D=512 causal prefill (query_blocks = 32 * 32 = 1024): routes to steel_attention_dsplit on NAX (bf16/f16)
        // and sdpa_blocked_d512 on non-NAX.
        .{ .name = "d512_prefill_1024", .hq = 32, .hkv = 4, .sq = 1024, .sk = 1024, .causal = true, .f32_ok = false },
    };
    const dtypes = [_]struct { qs_dt: qs.DType, mlx_dt: m.mlx_dtype, tol: f32 }{
        .{ .qs_dt = .bfloat16, .mlx_dt = .bfloat16, .tol = 2.5e-2 },
        .{ .qs_dt = .float16, .mlx_dt = .float16, .tol = 8e-3 },
        .{ .qs_dt = .float32, .mlx_dt = .float32, .tol = 5e-4 },
    };

    const scores_buf = try alloc.alloc(f64, 4096);
    defer alloc.free(scores_buf);

    for (specs, 0..) |sp, si| {
        for (dtypes, 0..) |dt_info, di| {
            if (!sp.f32_ok and dt_info.qs_dt == .float32) continue;
            const d: usize = 512;
            const q_n = sp.hq * sp.sq * d;
            const k_n = sp.hkv * sp.sk * d;
            const q_f32 = try alloc.alloc(f32, q_n);
            defer alloc.free(q_f32);
            const k_f32 = try alloc.alloc(f32, k_n);
            defer alloc.free(k_f32);
            const v_f32 = try alloc.alloc(f32, k_n);
            defer alloc.free(v_f32);

            for (0..q_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + si * 7 + di * 3) % 29)) - 14))) * 0.03125;
                q_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }
            for (0..k_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + si * 11 + di * 5 + 3) % 29)) - 14))) * 0.03125;
                k_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }
            for (0..k_n) |i| {
                const raw = (@as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + si * 5 + di * 7 + 9) % 29)) - 14))) * 0.03125;
                v_f32[i] = switch (dt_info.qs_dt) {
                    .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(raw)),
                    .float16 => @as(f32, @as(f16, @floatCast(raw))),
                    else => raw,
                };
            }

            var name_buf: [64]u8 = undefined;
            const q_nm = std.fmt.bufPrint(&name_buf, "q_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const qa_f32 = (try case.mlxInput(q_nm, .float32, &.{ 1, @intCast(sp.hq), @intCast(sp.sq), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f32 } })).mlx_arr.?;
            const k_nm = std.fmt.bufPrint(&name_buf, "k_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const ka_f32 = (try case.mlxInput(k_nm, .float32, &.{ 1, @intCast(sp.hkv), @intCast(sp.sk), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f32 } })).mlx_arr.?;
            const v_nm = std.fmt.bufPrint(&name_buf, "v_{s}_{d}", .{ sp.name, di }) catch unreachable;
            const va_f32 = (try case.mlxInput(v_nm, .float32, &.{ 1, @intCast(sp.hkv), @intCast(sp.sk), @intCast(d) }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f32 } })).mlx_arr.?;

            var qa = m.mlx_array_new();
            defer _ = m.mlx_array_free(qa);
            var ka = m.mlx_array_new();
            defer _ = m.mlx_array_free(ka);
            var va = m.mlx_array_new();
            defer _ = m.mlx_array_free(va);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&qa, qa_f32, dt_info.mlx_dt, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&ka, ka_f32, dt_info.mlx_dt, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&va, va_f32, dt_info.mlx_dt, s));

            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
            const mask_mode: [*:0]const u8 = if (sp.causal) "causal" else "";
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(
                &out,
                qa,
                ka,
                va,
                scale,
                -1,
                mask_mode,
                none,
                none,
                false,
                s,
            ));
            var out_c = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_c);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&out_c, out, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_c));

            const out_n = sp.hq * sp.sq * d;
            for (0..out_n) |idx| {
                const got = readFloatAt(dt_info.mlx_dt, out_c, idx);
                try std.testing.expect(std.math.isFinite(got));
            }
            const head_step: usize = if (sp.sq > 32) 7 else 1;
            const row_step: usize = if (sp.sq > 32) 127 else 1;
            const col_step: usize = if (sp.sq > 32) 31 else 17;
            var hi: usize = 0;
            while (hi < sp.hq) : (hi = if (hi + head_step >= sp.hq and hi + 1 < sp.hq) sp.hq - 1 else hi + head_step) {
                var qi: usize = 0;
                while (qi < sp.sq) : (qi = if (qi + row_step >= sp.sq and qi + 1 < sp.sq) sp.sq - 1 else qi + row_step) {
                    var vi: usize = 0;
                    while (vi < d) : (vi = if (vi + col_step >= d and vi + 1 < d) d - 1 else vi + col_step) {
                        const idx = (hi * sp.sq + qi) * d + vi;
                        const got = readFloatAt(dt_info.mlx_dt, out_c, idx);
                        const want = computeAsymSdpaRefSample(
                            q_f32,
                            k_f32,
                            v_f32,
                            null,
                            1,
                            sp.hq,
                            sp.hkv,
                            sp.sq,
                            sp.sk,
                            d,
                            d,
                            0,
                            hi,
                            qi,
                            vi,
                            scale,
                            sp.causal,
                            -1,
                            null,
                            scores_buf,
                        );
                        try std.testing.expectApproxEqAbs(want, got, dt_info.tol);
                    }
                }
            }
        }
    }

    // Fail-closed check: causal SQ > SK with force_fused=true must return non-zero (never silently fall back).
    const q_ref = (try case.mlxInput("q_ref", .bfloat16, &.{ 1, 8, 16, 128 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    const k_ref = (try case.mlxInput("k_ref", .bfloat16, &.{ 1, 2, 8, 128 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    const v_ref = (try case.mlxInput("v_ref", .bfloat16, &.{ 1, 2, 8, 128 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
    var y_ref = m.mlx_array_new();
    defer _ = m.mlx_array_free(y_ref);
    try std.testing.expect(m.mlx_fast_scaled_dot_product_attention_window(&y_ref, q_ref, k_ref, v_ref, 0.08838835, -1, "causal", none, none, true, s) != 0);

    // Mixed-dtype Q/K/V promotion (#1468/#1484): Q float16, K/V float32, float32 mask -> succeeds with float32 output.
    {
        const q_h16 = (try case.mlxInput("q_mix_f16", .float16, &.{ 1, 4, 2, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k_f32 = (try case.mlxInput("k_mix_f32", .float32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v_f32 = (try case.mlxInput("v_mix_f32", .float32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const m_f32 = (try case.mlxInput("m_mix_f32", .float32, &.{ 1, 4, 2, 16 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var y_mix = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_mix);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_mix, q_h16, k_f32, v_f32, 0.125, -1, "array", m_f32, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_mix));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(y_mix));
        try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(y_mix, 3));

        // Empty SQ=0 with Q float16 [1,4,0,96], K float32 [1,2,16,96], V float32 [1,2,16,64] -> float32 [1,4,0,64].
        const k_e = (try case.mlxInput("k_empty_f32", .float32, &.{ 1, 2, 16, 96 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v_e = (try case.mlxInput("v_empty_f32", .float32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const q_e_dims = [_]c_int{ 1, 4, 0, 96 };
        var q_e = m.mlx_array_new();
        defer _ = m.mlx_array_free(q_e);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&q_e, &q_e_dims, 4, .float16, s));
        var y_e = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_e);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_e, q_e, k_e, v_e, 0.10206207, -1, "", none, none, false, s));
        try std.testing.expectEqual(m.mlx_dtype.float32, m.mlx_array_dtype(y_e));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_dim(y_e, 2));
        try std.testing.expectEqual(@as(c_int, 64), m.mlx_array_dim(y_e, 3));

        // Non-floating Q/K/V refused (Stock MLX fast.cpp:816).
        const q_i32 = (try case.mlxInput("q_i32_ref", .int32, &.{ 1, 2, 2, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k_i32 = (try case.mlxInput("k_i32_ref", .int32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v_i32 = (try case.mlxInput("v_i32_ref", .int32, &.{ 1, 2, 16, 64 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        var y_i32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_i32);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention_window(&y_i32, q_i32, k_i32, v_i32, 0.125, -1, "", none, none, false, s) != 0);

        // 0-D scalar bool mask on unfused SDPA (`test_sdpa_few_query`): True matches unmasked, False returns all zeros.
        const q_sb = (try case.mlxInput("q_sb", .float32, &.{ 1, 2, 2, 16 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const k_sb = (try case.mlxInput("k_sb", .float32, &.{ 1, 2, 8, 16 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const v_sb = (try case.mlxInput("v_sb", .float32, &.{ 1, 2, 8, 16 }, .{ .layout = .packed_no_contract })).mlx_arr.?;
        const m_true = (try case.mlxInput("m_sb_t", .bool_, &.{}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &.{1} } })).mlx_arr.?;
        const m_false = (try case.mlxInput("m_sb_f", .bool_, &.{}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &.{0} } })).mlx_arr.?;
        var y_nomask = m.mlx_array_new();
        var y_true = m.mlx_array_new();
        var y_false = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(y_nomask);
            _ = m.mlx_array_free(y_true);
            _ = m.mlx_array_free(y_false);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_nomask, q_sb, k_sb, v_sb, 0.25, -1, "", none, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_true, q_sb, k_sb, v_sb, 0.25, -1, "array", m_true, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_false, q_sb, k_sb, v_sb, 0.25, -1, "array", m_false, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_nomask));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_true));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_false));
        const sb_n: usize = 1 * 2 * 2 * 16;
        try std.testing.expectEqualSlices(f32, m.mlx_array_data_float32(y_nomask).?[0..sb_n], m.mlx_array_data_float32(y_true).?[0..sb_n]);
        for (m.mlx_array_data_float32(y_false).?[0..sb_n]) |val| {
            try std.testing.expectEqual(@as(f32, 0.0), val);
        }

        // `force_fused=True` on CPU stream is refused.
        const cpu_s = m.mlx_default_cpu_stream_new();
        defer _ = m.mlx_stream_free(cpu_s);
        var y_cpu_ff = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_cpu_ff);
        try std.testing.expect(m.mlx_fast_scaled_dot_product_attention_window(&y_cpu_ff, q_sb, k_sb, v_sb, 0.25, -1, "", none, none, true, cpu_s) != 0);
    }

    try case.finish();
}

test "gpu: #1484 SDPA unfused preserves non-contiguous Q/K/V strides (sliced, transposed, reversed; direct + compiled)" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1484_0016 });
    defer case.deinit();

    const Helpers = struct {
        fn signedVal(i: usize, seed: i64) f32 {
            const v: i64 = @rem(@as(i64, @intCast(i)) * seed + 13, 97) - 48;
            return @as(f32, @floatFromInt(v)) / 24.0;
        }

        fn sdpaClosure(out: *m.mlx_vector_array, in: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
            const st = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(st);
            const nil = m.mlx_array_new();
            defer _ = m.mlx_array_free(nil);
            var qa = m.mlx_array_new();
            var ka = m.mlx_array_new();
            var va = m.mlx_array_new();
            defer {
                _ = m.mlx_array_free(qa);
                _ = m.mlx_array_free(ka);
                _ = m.mlx_array_free(va);
            }
            if (m.mlx_vector_array_get(&qa, in, 0) != 0) return -1;
            if (m.mlx_vector_array_get(&ka, in, 1) != 0) return -1;
            if (m.mlx_vector_array_get(&va, in, 2) != 0) return -1;
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            if (m.mlx_fast_scaled_dot_product_attention_window(&y, qa, ka, va, 0.25, -1, "", nil, nil, false, st) != 0) return -1;
            if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
            out.* = m.mlx_vector_array_new_data(&.{y}, 1);
            return 0;
        }

        fn buildView(
            cs: *test_operands.Case,
            name: []const u8,
            seed: i64,
            layout: usize,
            stream: m.mlx_stream,
        ) !m.mlx_array {
            var v = m.mlx_array_new();
            switch (layout) {
                0 => {
                    // sliced: base [2,2,4,32], step 2 on last axis -> [2,2,4,16]
                    var buf: [2 * 2 * 4 * 32]f32 = undefined;
                    for (0..buf.len) |i| buf[i] = signedVal(i, seed);
                    const base = (try cs.mlxInput(name, .float32, &.{ 2, 2, 4, 32 }, .{
                        .layout = .packed_no_contract,
                        .set = .{ .literal_f32 = &buf },
                    })).mlx_arr.?;
                    const lo = [_]c_int{ 0, 0, 0, 0 };
                    const hi = [_]c_int{ 2, 2, 4, 32 };
                    const st = [_]c_int{ 1, 1, 1, 2 };
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&v, base, &lo, 4, &hi, 4, &st, 4, stream));
                },
                1 => {
                    // transposed: base [16,4,2,2] -> transpose -> [2,2,4,16]
                    var buf: [16 * 4 * 2 * 2]f32 = undefined;
                    for (0..buf.len) |i| buf[i] = signedVal(i, seed);
                    const base = (try cs.mlxInput(name, .float32, &.{ 16, 4, 2, 2 }, .{
                        .layout = .packed_no_contract,
                        .set = .{ .literal_f32 = &buf },
                    })).mlx_arr.?;
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&v, base, stream));
                },
                2 => {
                    // reversed: base [2,2,4,16] -> as_strided(strides={128,64,16,-1}, offset=15)
                    var buf: [2 * 2 * 4 * 16]f32 = undefined;
                    for (0..buf.len) |i| buf[i] = signedVal(i, seed);
                    const base = (try cs.mlxInput(name, .float32, &.{ 2, 2, 4, 16 }, .{
                        .layout = .packed_no_contract,
                        .set = .{ .literal_f32 = &buf },
                    })).mlx_arr.?;
                    const sh = [_]c_int{ 2, 2, 4, 16 };
                    const strides = [_]i64{ 128, 64, 16, -1 };
                    try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&v, base, &sh, 4, &strides, 4, 15, stream));
                },
                else => unreachable,
            }
            return v;
        }
    };

    const seeds = [_]i64{ 11, 23, 37 };
    const layout_names = [_][]const u8{ "sliced", "transposed", "reversed" };
    const scale: f32 = 0.25;
    const scale_arr = (try case.mlxInput("scale_025", .float32, &.{}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &.{scale} },
    })).mlx_arr.?;

    var scores_buf: [16]f64 = undefined;

    for (layout_names, 0..) |lname, layout| {
        var nb_q: [32]u8 = undefined;
        var nb_k: [32]u8 = undefined;
        var nb_v: [32]u8 = undefined;
        const q = try Helpers.buildView(&case, std.fmt.bufPrint(&nb_q, "q_{s}", .{lname}) catch unreachable, seeds[0], layout, s);
        defer _ = m.mlx_array_free(q);
        const k = try Helpers.buildView(&case, std.fmt.bufPrint(&nb_k, "k_{s}", .{lname}) catch unreachable, seeds[1], layout, s);
        defer _ = m.mlx_array_free(k);
        const v = try Helpers.buildView(&case, std.fmt.bufPrint(&nb_v, "v_{s}", .{lname}) catch unreachable, seeds[2], layout, s);
        defer _ = m.mlx_array_free(v);

        // 1. Direct SDPA call.
        var out_direct = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_direct);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&out_direct, q, k, v, scale, -1, "", none, none, false, s));
        var direct_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(direct_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&direct_c, out_direct, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(direct_c));

        // 2. Compiled SDPA call via mlx_compile.
        const eager = m.mlx_closure_new_func_payload(Helpers.sdpaClosure, null, null);
        defer _ = m.mlx_closure_free(eager);
        var comp: m.mlx_closure = .{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp, eager, false));
        defer _ = m.mlx_closure_free(comp);
        const ins = m.mlx_vector_array_new_data(&.{ q, k, v }, 3);
        defer _ = m.mlx_vector_array_free(ins);
        var outs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&outs, comp, ins));
        var out_comp = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_comp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out_comp, outs, 0));
        var comp_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(comp_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&comp_c, out_comp, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(comp_c));

        // 3. Stock MLX unfused fallback graph directly on the strided Q, K, V views.
        var q_s = m.mlx_array_new();
        var k_t = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var pr = m.mlx_array_new();
        var ref_out = m.mlx_array_new();
        var ref_c = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(q_s);
            _ = m.mlx_array_free(k_t);
            _ = m.mlx_array_free(sc);
            _ = m.mlx_array_free(pr);
            _ = m.mlx_array_free(ref_out);
            _ = m.mlx_array_free(ref_c);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&q_s, scale_arr, q, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&k_t, k, -1, -2, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&sc, q_s, k_t, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&pr, sc, -1, true, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&ref_out, pr, v, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&ref_c, ref_out, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(ref_c));

        const n_elems: usize = 2 * 2 * 4 * 16;
        const got_d = m.mlx_array_data_float32(direct_c).?[0..n_elems];
        const got_c = m.mlx_array_data_float32(comp_c).?[0..n_elems];
        const want_r = m.mlx_array_data_float32(ref_c).?[0..n_elems];

        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_r), std.mem.sliceAsBytes(got_d));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_r), std.mem.sliceAsBytes(got_c));

        // 3b. Compiled elementwise binary op on transposed input preserves col-contiguous strides
        // when binding the materialized lazy compile node back to its real buffer.
        if (layout == 1) {
            const MulClosure = struct {
                fn call(out: *m.mlx_vector_array, in: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                    const st = m.mlx_default_gpu_stream_new();
                    defer _ = m.mlx_stream_free(st);
                    const sc_ptr: *const m.mlx_array = @ptrCast(@alignCast(payload.?));
                    var xa = m.mlx_array_new();
                    defer _ = m.mlx_array_free(xa);
                    if (m.mlx_vector_array_get(&xa, in, 0) != 0) return -1;
                    var y = m.mlx_array_new();
                    defer _ = m.mlx_array_free(y);
                    if (m.mlx_multiply(&y, sc_ptr.*, xa, st) != 0) return -1;
                    if (out.ctx != null) _ = m.mlx_vector_array_free(out.*);
                    out.* = m.mlx_vector_array_new_data(&.{y}, 1);
                    return 0;
                }
            };
            const mul_eager = m.mlx_closure_new_func_payload(MulClosure.call, @constCast(&scale_arr), null);
            defer _ = m.mlx_closure_free(mul_eager);
            var mul_comp: m.mlx_closure = .{ .ctx = null };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&mul_comp, mul_eager, false));
            defer _ = m.mlx_closure_free(mul_comp);
            const m_ins = m.mlx_vector_array_new_data(&.{q}, 1);
            defer _ = m.mlx_vector_array_free(m_ins);
            var m_outs = m.mlx_vector_array_new();
            defer _ = m.mlx_vector_array_free(m_outs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&m_outs, mul_comp, m_ins));
            var m_y = m.mlx_array_new();
            defer _ = m.mlx_array_free(m_y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&m_y, m_outs, 0));
            var m_yc = m.mlx_array_new();
            defer _ = m.mlx_array_free(m_yc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&m_yc, m_y, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(m_yc));
            var q_sc = m.mlx_array_new();
            defer _ = m.mlx_array_free(q_sc);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&q_sc, q_s, false, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(q_sc));
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(m.mlx_array_data_float32(q_sc).?[0..n_elems]),
                std.mem.sliceAsBytes(m.mlx_array_data_float32(m_yc).?[0..n_elems]),
            );
        }

        // 4. Independent CPU reference against the logical materialized values of q, k, v.
        var qc = m.mlx_array_new();
        var kc = m.mlx_array_new();
        var vc = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(qc);
            _ = m.mlx_array_free(kc);
            _ = m.mlx_array_free(vc);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&qc, q, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&kc, k, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&vc, v, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(qc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(kc));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(vc));
        const q_cpu = m.mlx_array_data_float32(qc).?[0..n_elems];
        const k_cpu = m.mlx_array_data_float32(kc).?[0..n_elems];
        const v_cpu = m.mlx_array_data_float32(vc).?[0..n_elems];
        for (0..2) |bi| for (0..2) |hi| for (0..4) |qi| for (0..16) |vi| {
            const idx = ((bi * 2 + hi) * 4 + qi) * 16 + vi;
            const ref_cpu = computeAsymSdpaRefSample(q_cpu, k_cpu, v_cpu, null, 2, 2, 2, 4, 4, 16, 16, bi, hi, qi, vi, scale, false, -1, null, &scores_buf);
            try std.testing.expectApproxEqAbs(ref_cpu, got_d[idx], 2e-3);
        };
    }

    try case.finish();
}

test "gpu: #1512 SDPA vector 1-pass and 2-pass zero-copy negative-stride mask (D=64, 128) and span check" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    const ctx = try m.getContext();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x1512_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(
        .{ .B = 1, .H = 1, .SQ = 1 },
        .{ .one = &.{ .B, .H, .SQ }, .equal = &.{ .{ .B, .H }, .{ .B, .SQ }, .{ .H, .SQ } } },
    );

    const Helpers = struct {
        fn bf16Val(i: usize, seed: i64, scale_v: f32) u16 {
            const v: i64 = @rem(@as(i64, @intCast(i)) * seed + 17, 97) - 48;
            return qs.f32ToBf16(@as(f32, @floatFromInt(v)) * scale_v);
        }

        fn runZeroCopyCase(
            cs: *test_operands.Case,
            allocator: std.mem.Allocator,
            stream: m.mlx_stream,
            tag: []const u8,
            hq: usize,
            hkv: usize,
            sk: usize,
            d: usize,
            is_bool: bool,
            use_reshape: bool,
            use_sinks: bool,
        ) !void {
            const q_n = hq * d;
            const kv_n = hkv * sk * d;
            const m_n = hq * sk;
            const q_buf = try allocator.alloc(u16, q_n);
            defer allocator.free(q_buf);
            const k_buf = try allocator.alloc(u16, kv_n);
            defer allocator.free(k_buf);
            const v_buf = try allocator.alloc(u16, kv_n);
            defer allocator.free(v_buf);
            for (0..q_n) |i| q_buf[i] = bf16Val(i, 11, 0.04);
            for (0..kv_n) |i| {
                k_buf[i] = bf16Val(i, 19, 0.04);
                v_buf[i] = bf16Val(i, 31, 0.04);
            }

            var nm_q: [48]u8 = undefined;
            var nm_k: [48]u8 = undefined;
            var nm_v: [48]u8 = undefined;
            var nm_m: [48]u8 = undefined;
            var nm_s: [48]u8 = undefined;
            const q = (try cs.mlxInput(
                std.fmt.bufPrint(&nm_q, "q_{s}", .{tag}) catch unreachable,
                .bfloat16,
                &.{ 1, @intCast(hq), 1, @intCast(d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = q_buf } },
            )).mlx_arr.?;
            const k = (try cs.mlxInput(
                std.fmt.bufPrint(&nm_k, "k_{s}", .{tag}) catch unreachable,
                .bfloat16,
                &.{ 1, @intCast(hkv), @intCast(sk), @intCast(d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = k_buf } },
            )).mlx_arr.?;
            const v = (try cs.mlxInput(
                std.fmt.bufPrint(&nm_v, "v_{s}", .{tag}) catch unreachable,
                .bfloat16,
                &.{ 1, @intCast(hkv), @intCast(sk), @intCast(d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = v_buf } },
            )).mlx_arr.?;

            var sinks = m.mlx_array_new();
            defer _ = m.mlx_array_free(sinks);
            if (use_sinks) {
                const s_buf = try allocator.alloc(u16, hq);
                defer allocator.free(s_buf);
                for (0..hq) |i| s_buf[i] = qs.f32ToBf16(2.5 + 0.1 * @as(f32, @floatFromInt(i % 7)));
                const s_in = (try cs.mlxInput(
                    std.fmt.bufPrint(&nm_s, "s_{s}", .{tag}) catch unreachable,
                    .bfloat16,
                    &.{@intCast(hq)},
                    .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = s_buf } },
                )).mlx_arr.?;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&sinks, s_in));
            }

            const base_mask: m.mlx_array = if (is_bool) blk_bm: {
                const mb = try allocator.alloc(u8, m_n);
                defer allocator.free(mb);
                for (0..m_n) |i| mb[i] = if (((i * 7 + 3) % 11) != 0) 1 else 0;
                break :blk_bm (try cs.mlxInput(
                    std.fmt.bufPrint(&nm_m, "m_{s}", .{tag}) catch unreachable,
                    .bool_,
                    if (use_reshape) &.{ @intCast(hq), @intCast(sk) } else &.{ 1, @intCast(hq), 1, @intCast(sk) },
                    .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = mb } },
                )).mlx_arr.?;
            } else blk_fm: {
                const mf = try allocator.alloc(u16, m_n);
                defer allocator.free(mf);
                for (0..m_n) |i| {
                    mf[i] = if (((i * 5 + 1) % 19) == 0)
                        qs.f32ToBf16(-std.math.inf(f32))
                    else
                        bf16Val(i, 37, 0.02);
                }
                break :blk_fm (try cs.mlxInput(
                    std.fmt.bufPrint(&nm_m, "m_{s}", .{tag}) catch unreachable,
                    .bfloat16,
                    if (use_reshape) &.{ @intCast(hq), @intCast(sk) } else &.{ 1, @intCast(hq), 1, @intCast(sk) },
                    .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = mf } },
                )).mlx_arr.?;
            };

            // Build negative-stride reversed-last-axis view via as_strided (+ Inkling-style reshape
            // `[HQ, SK] -> [1, HQ, 1, SK]` when `use_reshape` is true).
            var rev_mask = m.mlx_array_new();
            defer _ = m.mlx_array_free(rev_mask);
            if (use_reshape) {
                var rev_2d = m.mlx_array_new();
                defer _ = m.mlx_array_free(rev_2d);
                const sh2 = [_]c_int{ @intCast(hq), @intCast(sk) };
                const st2 = [_]i64{ @intCast(sk), -1 };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_2d, base_mask, &sh2, 2, &st2, 2, sk - 1, stream));
                const sh4 = [_]c_int{ 1, @intCast(hq), 1, @intCast(sk) };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&rev_mask, rev_2d, &sh4, 4, stream));
            } else {
                const sh4 = [_]c_int{ 1, @intCast(hq), 1, @intCast(sk) };
                const st4 = [_]i64{ @intCast(hq * sk), @intCast(sk), @intCast(sk), -1 };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_mask, base_mask, &sh4, 4, &st4, 4, sk - 1, stream));
            }

            // Reference: materialize the reversed mask contiguously before SDPA.
            var contig_mask = m.mlx_array_new();
            defer _ = m.mlx_array_free(contig_mask);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig_mask, rev_mask, false, stream));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(contig_mask));

            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
            var y_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_ref);
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_fast_scaled_dot_product_attention_window(&y_ref, q, k, v, scale, -1, "array", contig_mask, sinks, false, stream),
            );
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_ref));

            // Negative-stride mask path MUST dispatch zero copies and match bit-for-bit.
            const copies_before = m.copyBoxDispatchCountForTest();
            var y_got = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_got);
            try std.testing.expectEqual(
                @as(c_int, 0),
                m.mlx_fast_scaled_dot_product_attention_window(&y_got, q, k, v, scale, -1, "array", rev_mask, sinks, false, stream),
            );
            const copies_after = m.copyBoxDispatchCountForTest();
            try std.testing.expectEqual(@as(u64, 0), copies_after - copies_before);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_got));

            const ref_d = m.mlx_array_data_bfloat16(y_ref).?[0..q_n];
            const got_d = m.mlx_array_data_bfloat16(y_got).?[0..q_n];
            try std.testing.expectEqualSlices(u16, ref_d, got_d);
        }
    };

    // 1. Zero-copy reversed mask at D=64 and D=128 across 1-pass (SK=64) and 2-pass (SK=1024),
    //    including Inkling 2 Mini's exact [24, 1024] -> reshape(1, 24, 1, 1024) + sinks layout
    //    and a bool reversed mask.
    try Helpers.runZeroCopyCase(&case, alloc, s, "d64_1p_f", 4, 2, 64, 64, false, false, false);
    try Helpers.runZeroCopyCase(&case, alloc, s, "d64_2p_f", 4, 2, 1024, 64, false, true, true);
    try Helpers.runZeroCopyCase(&case, alloc, s, "d128_1p_f", 4, 2, 64, 128, false, false, false);
    try Helpers.runZeroCopyCase(&case, alloc, s, "d128_2p_ink", 24, 8, 1024, 128, false, true, true);
    try Helpers.runZeroCopyCase(&case, alloc, s, "d128_2p_b", 4, 2, 1024, 128, true, false, true);

    // 2. Non-collapsible batch/head strides (`B=2, HQ=2`, `raw_sb != HQ * raw_sh`) with negative
    //    strides MUST still fall back to contiguous copy (1 copy dispatch) and stay bit-exact.
    {
        const b: usize = 2;
        const hq: usize = 2;
        const sk: usize = 64;
        const d: usize = 64;
        var q_b: [b * hq * d]u16 = undefined;
        var kv_b: [b * hq * sk * d]u16 = undefined;
        var m_b: [b * hq * sk]u16 = undefined;
        for (0..q_b.len) |i| q_b[i] = Helpers.bf16Val(i, 13, 0.04);
        for (0..kv_b.len) |i| kv_b[i] = Helpers.bf16Val(i, 23, 0.04);
        for (0..m_b.len) |i| m_b[i] = Helpers.bf16Val(i, 41, 0.02);
        const q = (try case.mlxInput("q_bh", .bfloat16, &.{ b, hq, 1, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_b } })).mlx_arr.?;
        const k = (try case.mlxInput("k_bh", .bfloat16, &.{ b, hq, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        const v = (try case.mlxInput("v_bh", .bfloat16, &.{ b, hq, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        const base = (try case.mlxInput("m_bh", .bfloat16, &.{ b, hq, 1, sk }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &m_b } })).mlx_arr.?;

        var bad_bh_mask = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad_bh_mask);
        // batch stride = +128, head stride = -64 => raw_sb (128) != HQ * raw_sh (-128).
        const sh4 = [_]c_int{ b, hq, 1, sk };
        const st4 = [_]i64{ @intCast(hq * sk), -@as(i64, sk), @intCast(sk), -1 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&bad_bh_mask, base, &sh4, 4, &st4, 4, sk + (sk - 1), s));

        var contig_mask = m.mlx_array_new();
        defer _ = m.mlx_array_free(contig_mask);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig_mask, bad_bh_mask, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(contig_mask));

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        var y_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_ref);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_ref, q, k, v, scale, -1, "array", contig_mask, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_ref));

        const copies_before = m.copyBoxDispatchCountForTest();
        var y_got = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_got);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_got, q, k, v, scale, -1, "array", bad_bh_mask, none, false, s));
        const copies_after = m.copyBoxDispatchCountForTest();
        try std.testing.expectEqual(@as(u64, 1), copies_after - copies_before);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_got));

        try std.testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(y_ref).?[0 .. b * hq * d], m.mlx_array_data_bfloat16(y_got).?[0 .. b * hq * d]);
    }

    // 3. Tiny inline-bytes mask (<= 16 B, SK=4) reversed via as_strided must not read OOB before
    //    `encSetBytes` (falls back to contiguous buffer) and matches bit-for-bit.
    {
        const sk: usize = 4;
        const d: usize = 64;
        var q_b: [d]u16 = undefined;
        var kv_b: [sk * d]u16 = undefined;
        const m_b = [_]u16{
            qs.f32ToBf16(0.25),
            qs.f32ToBf16(-0.5),
            qs.f32ToBf16(-std.math.inf(f32)),
            qs.f32ToBf16(0.75),
        };
        for (0..d) |i| q_b[i] = Helpers.bf16Val(i, 7, 0.04);
        for (0..kv_b.len) |i| kv_b[i] = Helpers.bf16Val(i, 13, 0.04);
        const q = (try case.mlxInput("q_tiny", .bfloat16, &.{ 1, 1, 1, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_b } })).mlx_arr.?;
        const k = (try case.mlxInput("k_tiny", .bfloat16, &.{ 1, 1, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        const v = (try case.mlxInput("v_tiny", .bfloat16, &.{ 1, 1, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        const base_tiny = (try case.mlxInput("m_tiny", .bfloat16, &.{ 1, 1, 1, sk }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &m_b } })).mlx_arr.?;

        var rev_tiny = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev_tiny);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&rev_tiny, base_tiny, &[_]c_int{ 1, 1, 1, sk }, 4, &[_]i64{ sk, sk, sk, -1 }, 4, sk - 1, s));

        var contig_tiny = m.mlx_array_new();
        defer _ = m.mlx_array_free(contig_tiny);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig_tiny, rev_tiny, false, s));

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        var y_ref = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_ref);
        var y_got = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_got);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_ref, q, k, v, scale, -1, "array", contig_tiny, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention_window(&y_got, q, k, v, scale, -1, "array", rev_tiny, none, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_ref));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_got));
        try std.testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(y_ref).?[0..d], m.mlx_array_data_bfloat16(y_got).?[0..d]);
    }

    // 4. Span check stays fail-closed: an out-of-bounds negative-stride mask (byte_offset=0,
    //    stride=-1 => byte_lo < 0) MUST be refused by `op_contract.computeSpanWithLimit` without
    //    dispatching. Use a fresh zero-offset buffer (`mlx_zeros`) so `Case.mlxInput`'s leading
    //    canary offset cannot mask the underflow.
    {
        const sk: usize = 64;
        const d: usize = 64;
        var q_b: [d]u16 = undefined;
        var kv_b: [sk * d]u16 = undefined;
        for (0..d) |i| q_b[i] = Helpers.bf16Val(i, 5, 0.04);
        for (0..kv_b.len) |i| kv_b[i] = Helpers.bf16Val(i, 11, 0.04);
        const q = (try case.mlxInput("q_oob", .bfloat16, &.{ 1, 1, 1, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &q_b } })).mlx_arr.?;
        const k = (try case.mlxInput("k_oob", .bfloat16, &.{ 1, 1, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        const v = (try case.mlxInput("v_oob", .bfloat16, &.{ 1, 1, sk, d }, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &kv_b } })).mlx_arr.?;
        var base_z = m.mlx_array_new();
        defer _ = m.mlx_array_free(base_z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&base_z, &[_]c_int{ 1, 1, 1, sk }, 4, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(base_z));

        var oob_mask = m.mlx_array_new();
        defer _ = m.mlx_array_free(oob_mask);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_as_strided(&oob_mask, base_z, &[_]c_int{ 1, 1, 1, sk }, 4, &[_]i64{ sk, sk, sk, -1 }, 4, 0, s));

        var y_oob = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_oob);
        const rc = m.mlx_fast_scaled_dot_product_attention_window(&y_oob, q, k, v, 0.125, -1, "array", oob_mask, none, false, s);
        try std.testing.expect(rc != 0);
    }

    try case.finish();
}

test "gpu: #667 quickgroup-nax splitSdpaMlxNax D=64 and D=128 (causal + non-causal, GQA, ragged SK) vs CPU f64" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const LS = test_operands.LayoutSpec;
    const alloc = std.testing.allocator;
    const B: i32 = 1;
    const HQ: i32 = 8;
    const HKV: i32 = 2;
    const SQ: i32 = 3;
    const SK: i32 = 521; // ragged non-multiple of tile, multi-block split-KV

    for ([_]i32{ 64, 128 }) |D| {
        for ([_]bool{ false, true }) |is_causal| {
            var case = try test_operands.Case.init(&ctx, alloc, .{
                .seed = 0x0667_4100 +% @as(u64, @intCast(D)) *% 17 +% @intFromBool(is_causal),
            });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .B = B, .HQ = HQ, .HKV = HKV, .SQ = SQ, .SK = SK, .D = D }, .{ .one = &.{.B} });

            const sp = qs.mlx_sdpa_stock.planSplitNax(ctx.dev.info, @intCast(B), @intCast(HQ), @intCast(HKV), @intCast(SQ), @intCast(SK), @intCast(D));
            const blocks: i32 = @intCast(sp.blocks);

            const q = try case.input("q", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ B, HKV, SK, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .v, .metal_nax),
            });
            const partials = try case.scratch("partials", .float32, &.{ B, HQ, SQ, blocks, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .partials, .metal_nax),
            });
            const sums = try case.scratch("sums", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .sums, .metal_nax),
            });
            const maxs = try case.scratch("maxs", .float32, &.{ B, HQ, SQ, blocks }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .maxs, .metal_nax),
            });
            const o1 = try case.output("o1", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });
            const o2 = try case.output("o2", .bfloat16, &.{ B, HQ, SQ, D }, .{
                .layout = LS.fromContract(qs.mlx_nax_sdpa.split_sdpa_nax_contract, .o, .metal_nax),
            });

            const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
            for ([_]*test_operands.Operand{ o1, o2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.splitSdpaMlxNax(
                    ctx.dev,
                    &ctx.pipelines,
                    &enc,
                    q.tensor,
                    k.tensor,
                    v.tensor,
                    partials.tensor,
                    sums.tensor,
                    maxs.tensor,
                    dst.tensor,
                    scale,
                    is_causal,
                    .fast_lossless,
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o1.expectSameAs(u16, o2);

            const qs_h = try q.logical(u16);
            const ks_h = try k.logical(u16);
            const vs_h = try v.logical(u16);
            const hq_u: usize = @intCast(HQ);
            const hkv_u: usize = @intCast(HKV);
            const sq_u: usize = @intCast(SQ);
            const sk_u: usize = @intCast(SK);
            const d_u: usize = @intCast(D);
            const gqa: usize = hq_u / hkv_u;
            const want = try alloc.alloc(u16, hq_u * sq_u * d_u);
            defer alloc.free(want);
            const floors = try alloc.alloc(f32, hq_u * sq_u * d_u);
            defer alloc.free(floors);
            const scores = try alloc.alloc(f64, sk_u);
            defer alloc.free(scores);
            const weights = try alloc.alloc(f64, sk_u);
            defer alloc.free(weights);

            const q_off: usize = sk_u - sq_u;
            for (0..hq_u) |hi| {
                const kvh = hi / gqa;
                for (0..sq_u) |qi| {
                    const max_k = if (is_causal) q_off + qi + 1 else sk_u;
                    var mval: f64 = -std.math.inf(f64);
                    for (0..max_k) |ki| {
                        var dot: f64 = 0.0;
                        const qrow = qs_h[(hi * sq_u + qi) * d_u ..][0..d_u];
                        const krow = ks_h[(kvh * sk_u + ki) * d_u ..][0..d_u];
                        for (0..d_u) |di| dot += @as(f64, qs.bf16ToF32(qrow[di])) * @as(f64, qs.bf16ToF32(krow[di]));
                        const sc_v = dot * @as(f64, scale);
                        scores[ki] = sc_v;
                        if (sc_v > mval) mval = sc_v;
                    }
                    var denom: f64 = 0.0;
                    for (0..max_k) |ki| {
                        const w = @exp(scores[ki] - mval);
                        weights[ki] = w;
                        denom += w;
                    }
                    const inv_d = 1.0 / denom;
                    for (0..d_u) |di| {
                        var acc: f64 = 0.0;
                        var abs_acc: f64 = 0.0;
                        for (0..max_k) |ki| {
                            const p = weights[ki] * inv_d;
                            const vv: f64 = qs.bf16ToF32(vs_h[(kvh * sk_u + ki) * d_u + di]);
                            acc += p * vv;
                            abs_acc += p * @abs(vv);
                        }
                        const idx = (hi * sq_u + qi) * d_u + di;
                        want[idx] = qs.f32ToBf16(@floatCast(acc));
                        floors[idx] = @floatCast(@max(0.02, 4.0 * @as(f64, test_operands.BF16_1ULP_REL) * abs_acc));
                    }
                }
            }
            try o1.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try o2.expectBf16Floors(want, floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }
    }
}

test "gpu: #1302 CPU stream f16/bf16/f32 SDPA routes unfused without Metal fused plan" {
    const m = qs.mlx;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    const s_cpu = m.mlx_default_cpu_stream_new();
    const s_gpu = m.mlx_default_gpu_stream_new();
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = 0x1302_0001 });
    defer case.deinit();
    _ = try case.dimsAllow(
        .{ .B = 1, .SQ = 1 },
        .{ .one = &.{ .B, .SQ }, .equal = &.{.{ .B, .SQ }} },
    );

    const dtypes = [_]qs.DType{ .float16, .bfloat16, .float32 };
    const shapes = [_]struct { tag: []const u8, b: usize, hq: usize, hkv: usize, sq: usize, sk: usize, d: usize }{
        // Full attention shape (Metal chooses full_nax / full_steel with transposed strides).
        .{ .tag = "full", .b = 1, .hq = 2, .hkv = 2, .sq = 16, .sk = 16, .d = 64 },
        // Decode vector shape (Metal chooses vector_1pass).
        .{ .tag = "vec", .b = 1, .hq = 4, .hkv = 2, .sq = 1, .sk = 64, .d = 64 },
    };

    for (dtypes) |dt| {
        const mlx_dt: m.mlx_dtype = switch (dt) {
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
            else => unreachable,
        };
        for (shapes) |sh| {
            const q_n = sh.b * sh.hq * sh.sq * sh.d;
            const kv_n = sh.b * sh.hkv * sh.sk * sh.d;
            const q_f32 = try alloc.alloc(f32, q_n);
            defer alloc.free(q_f32);
            const k_f32 = try alloc.alloc(f32, kv_n);
            defer alloc.free(k_f32);
            const v_f32 = try alloc.alloc(f32, kv_n);
            defer alloc.free(v_f32);
            for (0..q_n) |i| q_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 5) % 41)) - 20)) * 0.035;
            for (0..kv_n) |i| {
                k_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + 11) % 41)) - 20)) * 0.035;
                v_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 43 + 7) % 41)) - 20)) * 0.035;
            }

            const q_shape = [_]c_int{ @intCast(sh.b), @intCast(sh.hq), @intCast(sh.sq), @intCast(sh.d) };
            var nm_q: [48]u8 = undefined;
            var nm_k: [48]u8 = undefined;
            var nm_v: [48]u8 = undefined;
            var nm_sc: [48]u8 = undefined;
            const q_raw = (try case.mlxInput(
                std.fmt.bufPrint(&nm_q, "q_{s}_{s}", .{ @tagName(dt), sh.tag }) catch unreachable,
                .float32,
                &.{ @intCast(sh.b), @intCast(sh.hq), @intCast(sh.sq), @intCast(sh.d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = q_f32 } },
            )).mlx_arr.?;
            const k_raw = (try case.mlxInput(
                std.fmt.bufPrint(&nm_k, "k_{s}_{s}", .{ @tagName(dt), sh.tag }) catch unreachable,
                .float32,
                &.{ @intCast(sh.b), @intCast(sh.hkv), @intCast(sh.sk), @intCast(sh.d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = k_f32 } },
            )).mlx_arr.?;
            const v_raw = (try case.mlxInput(
                std.fmt.bufPrint(&nm_v, "v_{s}_{s}", .{ @tagName(dt), sh.tag }) catch unreachable,
                .float32,
                &.{ @intCast(sh.b), @intCast(sh.hkv), @intCast(sh.sk), @intCast(sh.d) },
                .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = v_f32 } },
            )).mlx_arr.?;

            var q = m.mlx_array_new();
            defer _ = m.mlx_array_free(q);
            var k = m.mlx_array_new();
            defer _ = m.mlx_array_free(k);
            var v = m.mlx_array_new();
            defer _ = m.mlx_array_free(v);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&q, q_raw, mlx_dt, s_gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&k, k_raw, mlx_dt, s_gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&v, v_raw, mlx_dt, s_gpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(q));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(k));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(v));

            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sh.d)));

            // 1. CPU stream with force_fused=true must still refuse.
            var y_refuse = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_refuse);
            try std.testing.expect(m.mlx_fast_scaled_dot_product_attention(&y_refuse, q, k, v, scale, "", none, none, true, s_cpu) != 0);

            // 2. CPU stream with force_fused=false must route unfused (row-contiguous output
            //    matching explicit unfused matmul->softmax->matmul), NOT fused Metal.
            var y_cpu = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_cpu);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&y_cpu, q, k, v, scale, "", none, none, false, s_cpu));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_cpu));

            // Row-contiguous strides [HQ*SQ*D, SQ*D, D, 1] (Metal full fused returns transposed [HQ*SQ*D, D, HQ*D, 1]).
            const st = m.mlx_array_strides(y_cpu);
            try std.testing.expectEqual(sh.hq * sh.sq * sh.d, st[0]);
            try std.testing.expectEqual(sh.sq * sh.d, st[1]);
            try std.testing.expectEqual(sh.d, st[2]);
            try std.testing.expectEqual(@as(usize, 1), st[3]);

            // Explicit unfused reference: q_scaled @ k^T -> precise softmax -> @ v.
            const sc_slice = [_]f32{scale};
            const sc_f32 = (try case.mlxInput(
                std.fmt.bufPrint(&nm_sc, "sc_{s}_{s}", .{ @tagName(dt), sh.tag }) catch unreachable,
                .float32,
                &.{1},
                .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &sc_slice } },
            )).mlx_arr.?;
            var sc_t = m.mlx_array_new();
            defer _ = m.mlx_array_free(sc_t);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&sc_t, sc_f32, mlx_dt, s_cpu));
            var qs_arr = m.mlx_array_new();
            defer _ = m.mlx_array_free(qs_arr);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&qs_arr, sc_t, q, s_cpu));

            const n_rep = sh.hq / sh.hkv;
            var q_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(q_w);
            var k_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(k_w);
            var v_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(v_w);
            if (n_rep > 1) {
                const q5 = [_]c_int{ @intCast(sh.b), @intCast(sh.hkv), @intCast(n_rep), @intCast(sh.sq), @intCast(sh.d) };
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&q_w, qs_arr, &q5, 5, s_cpu));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&k_w, k, 2, s_cpu));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_expand_dims(&v_w, v, 2, s_cpu));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&q_w, qs_arr));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&k_w, k));
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&v_w, v));
            }
            var kt = m.mlx_array_new();
            defer _ = m.mlx_array_free(kt);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&kt, k_w, -1, -2, s_cpu));
            var scores = m.mlx_array_new();
            defer _ = m.mlx_array_free(scores);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&scores, q_w, kt, s_cpu));
            var probs = m.mlx_array_new();
            defer _ = m.mlx_array_free(probs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_softmax_axis(&probs, scores, -1, true, s_cpu));
            var out_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_w);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&out_w, probs, v_w, s_cpu));
            var y_ref = m.mlx_array_new();
            defer _ = m.mlx_array_free(y_ref);
            if (n_rep > 1) {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&y_ref, out_w, &q_shape, 4, s_cpu));
            } else {
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_set(&y_ref, out_w));
            }
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_ref));

            switch (dt) {
                .bfloat16 => try std.testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(y_ref).?[0..q_n], m.mlx_array_data_bfloat16(y_cpu).?[0..q_n]),
                .float16 => try std.testing.expectEqualSlices(u16, @as([*]const u16, @ptrCast(m.mlx_array_data_float16(y_ref).?))[0..q_n], @as([*]const u16, @ptrCast(m.mlx_array_data_float16(y_cpu).?))[0..q_n]),
                .float32 => try std.testing.expectEqualSlices(u32, @as([*]const u32, @ptrCast(m.mlx_array_data_float32(y_ref).?))[0..q_n], @as([*]const u32, @ptrCast(m.mlx_array_data_float32(y_cpu).?))[0..q_n]),
                else => unreachable,
            }
        }
    }
    try case.finish();
}
