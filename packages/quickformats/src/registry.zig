//! Weight-format registry: the 30 LLM quantization formats, their families,
//! block geometry and bit-rates. Pure `std`-only; no codecs live here.

const std = @import("std");

pub const QuantFamily = enum {
    float_fp8,
    ocp_blackwell,
    hint_hadamard,
    mlx_affine,
    gguf_kquant,
    awq_nf4_bitnet,
    activation,

    pub fn label(self: QuantFamily) []const u8 {
        return switch (self) {
            .float_fp8 => "Float / FP8",
            .ocp_blackwell => "OCP MX / Blackwell",
            .hint_hadamard => "HINT / Hadamard",
            .mlx_affine => "MLX Affine",
            .gguf_kquant => "GGUF / llama.cpp",
            .awq_nf4_bitnet => "AWQ / NF4 / BitNet",
            .activation => "Activation",
        };
    }
};

pub const QuantFormat = enum {
    // Float & FP8
    fp32,
    fp16,
    bf16,
    fp8_e4m3,
    fp8_e5m2,
    // OCP Microscaling & NVIDIA Blackwell
    mxfp8_e4m3,
    mxfp6_e3m2,
    mxfp4,
    nvfp4,
    // HINT / TurboNAX Hadamard-Rotated
    hint8_h256,
    hint4l_g16_h256,
    hint4m_g32_h256,
    // MLX Affine
    mlx_q8_g64,
    mlx_q6_g64,
    mlx_q4_g64,
    mlx_q4_g32,
    mlx_q3_g64,
    mlx_q2_g64,
    // GGUF / llama.cpp & RDNA Q8_1 activations
    gguf_q8_0,
    /// 40-byte F32-scale Q8_1 activation block `{ f32 d, f32 s = d*sum(qs), i8 qs[32] }`
    /// (distinct from GGUF / llama.cpp's 36-byte F16 `Q8_1` `{ f16 d, f16 s, i8 qs[32] }`).
    q8_1_f32,
    gguf_q6_k,
    gguf_q5_k,
    gguf_q4_k,
    gguf_q4_0,
    gguf_q3_k,
    gguf_q2_k,
    gguf_iq4_xs,
    // AWQ / GPTQ, NF4 & BitNet
    awq_int4_g128,
    nf4_g64,
    bitnet_i2_s,

    pub const ALL = std.enums.values(QuantFormat);

    pub fn fromString(s: []const u8) ?QuantFormat {
        // Float / FP8
        if (std.mem.eql(u8, s, "fp32") or std.mem.eql(u8, s, "f32")) return .fp32;
        if (std.mem.eql(u8, s, "fp16") or std.mem.eql(u8, s, "f16")) return .fp16;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8") or std.mem.eql(u8, s, "fp8_e4m3") or std.mem.eql(u8, s, "fp8_e4m3fn")) return .fp8_e4m3;
        if (std.mem.eql(u8, s, "fp8_e5m2")) return .fp8_e5m2;
        // OCP MX / Blackwell
        if (std.mem.eql(u8, s, "mxfp8") or std.mem.eql(u8, s, "mxfp8_e4m3")) return .mxfp8_e4m3;
        if (std.mem.eql(u8, s, "mxfp6") or std.mem.eql(u8, s, "mxfp6_e3m2")) return .mxfp6_e3m2;
        if (std.mem.eql(u8, s, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, s, "nvfp4") or std.mem.eql(u8, s, "fp4")) return .nvfp4;
        // HINT / Hadamard
        if (std.mem.eql(u8, s, "hint8") or std.mem.eql(u8, s, "hint8_h256") or std.mem.eql(u8, s, "i8_h256")) return .hint8_h256;
        if (std.mem.eql(u8, s, "hint4l") or std.mem.eql(u8, s, "hint4l_g16_h256") or std.mem.eql(u8, s, "l4g16_h256")) return .hint4l_g16_h256;
        if (std.mem.eql(u8, s, "hint4m") or std.mem.eql(u8, s, "hint4m_g32_h256") or std.mem.eql(u8, s, "m4g32_h256")) return .hint4m_g32_h256;
        // MLX Affine
        if (std.mem.eql(u8, s, "mlx_q8_g64") or std.mem.eql(u8, s, "q8_g64") or std.mem.eql(u8, s, "mlx_q8")) return .mlx_q8_g64;
        if (std.mem.eql(u8, s, "mlx_q6_g64") or std.mem.eql(u8, s, "q6_g64") or std.mem.eql(u8, s, "mlx_q6")) return .mlx_q6_g64;
        if (std.mem.eql(u8, s, "mlx_q4_g64") or std.mem.eql(u8, s, "q4_g64") or std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "mlx_q4")) return .mlx_q4_g64;
        if (std.mem.eql(u8, s, "mlx_q4_g32") or std.mem.eql(u8, s, "q4_g32")) return .mlx_q4_g32;
        if (std.mem.eql(u8, s, "mlx_q3_g64") or std.mem.eql(u8, s, "q3_g64") or std.mem.eql(u8, s, "mlx_q3")) return .mlx_q3_g64;
        if (std.mem.eql(u8, s, "mlx_q2_g64") or std.mem.eql(u8, s, "q2_g64") or std.mem.eql(u8, s, "mlx_q2")) return .mlx_q2_g64;
        // GGUF / llama.cpp & RDNA Q8_1 activations
        if (std.mem.eql(u8, s, "gguf_q8_0") or std.mem.eql(u8, s, "q8_0") or std.mem.eql(u8, s, "Q8_0")) return .gguf_q8_0;
        if (std.mem.eql(u8, s, "q8_1_f32")) return .q8_1_f32;
        if (std.mem.eql(u8, s, "gguf_q6_k") or std.mem.eql(u8, s, "q6_k") or std.mem.eql(u8, s, "Q6_K")) return .gguf_q6_k;
        if (std.mem.eql(u8, s, "gguf_q5_k") or std.mem.eql(u8, s, "q5_k") or std.mem.eql(u8, s, "q5_k_m") or std.mem.eql(u8, s, "Q5_K_M")) return .gguf_q5_k;
        if (std.mem.eql(u8, s, "gguf_q4_k") or std.mem.eql(u8, s, "q4_k") or std.mem.eql(u8, s, "q4_k_m") or std.mem.eql(u8, s, "Q4_K_M")) return .gguf_q4_k;
        if (std.mem.eql(u8, s, "gguf_q4_0") or std.mem.eql(u8, s, "q4_0") or std.mem.eql(u8, s, "Q4_0")) return .gguf_q4_0;
        if (std.mem.eql(u8, s, "gguf_q3_k") or std.mem.eql(u8, s, "q3_k") or std.mem.eql(u8, s, "q3_k_m") or std.mem.eql(u8, s, "Q3_K_M")) return .gguf_q3_k;
        if (std.mem.eql(u8, s, "gguf_q2_k") or std.mem.eql(u8, s, "q2_k") or std.mem.eql(u8, s, "Q2_K")) return .gguf_q2_k;
        if (std.mem.eql(u8, s, "gguf_iq4_xs") or std.mem.eql(u8, s, "iq4_xs") or std.mem.eql(u8, s, "IQ4_XS")) return .gguf_iq4_xs;
        // AWQ / GPTQ / NF4 / BitNet
        if (std.mem.eql(u8, s, "awq_int4_g128") or std.mem.eql(u8, s, "awq") or std.mem.eql(u8, s, "gptq") or std.mem.eql(u8, s, "int4_g128")) return .awq_int4_g128;
        if (std.mem.eql(u8, s, "nf4_g64") or std.mem.eql(u8, s, "nf4") or std.mem.eql(u8, s, "bnb_nf4")) return .nf4_g64;
        if (std.mem.eql(u8, s, "bitnet_i2_s") or std.mem.eql(u8, s, "bitnet") or std.mem.eql(u8, s, "i2_s") or std.mem.eql(u8, s, "ternary")) return .bitnet_i2_s;
        return null;
    }

    pub fn family(self: QuantFormat) QuantFamily {
        return switch (self) {
            .fp32, .fp16, .bf16, .fp8_e4m3, .fp8_e5m2 => .float_fp8,
            .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4, .nvfp4 => .ocp_blackwell,
            .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256 => .hint_hadamard,
            .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q4_g32, .mlx_q3_g64, .mlx_q2_g64 => .mlx_affine,
            .gguf_q8_0, .gguf_q6_k, .gguf_q5_k, .gguf_q4_k, .gguf_q4_0, .gguf_q3_k, .gguf_q2_k, .gguf_iq4_xs => .gguf_kquant,
            .q8_1_f32 => .activation,
            .awq_int4_g128, .nf4_g64, .bitnet_i2_s => .awq_nf4_bitnet,
        };
    }

    /// Elements per quantization block / super-block.
    pub fn blockSize(self: QuantFormat) usize {
        return switch (self) {
            .fp32, .fp16, .bf16 => 1,
            .fp8_e4m3, .fp8_e5m2 => 128,
            .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4 => 32,
            .nvfp4 => 256,
            .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256 => 256,
            .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q3_g64, .mlx_q2_g64 => 64,
            .mlx_q4_g32 => 32,
            .gguf_q8_0, .q8_1_f32, .gguf_q4_0 => 32,
            .gguf_q6_k, .gguf_q5_k, .gguf_q4_k, .gguf_q3_k, .gguf_q2_k, .gguf_iq4_xs => 256,
            .awq_int4_g128 => 128,
            .nf4_g64 => 64,
            .bitnet_i2_s => 256,
        };
    }

    /// Packed serialized byte size per quantization block.
    pub fn blockBytes(self: QuantFormat) usize {
        return switch (self) {
            .fp32 => 4,
            .fp16, .bf16 => 2,
            .fp8_e4m3, .fp8_e5m2 => 132, // 128 bytes + 4B F32 scale
            .mxfp8_e4m3 => 33, // 32 bytes + 1B E8M0
            .mxfp6_e3m2 => 25, // 24 bytes (32*6/8) + 1B E8M0
            .mxfp4 => 17, // 16 bytes + 1B E8M0
            .nvfp4 => 148, // 128 bytes (256*4/8) + 16B FP8 E4M3 micro-scales + 4B F32 super-scale
            .hint8_h256 => 260, // 256B i8 + 4B F32 scale
            .hint4l_g16_h256 => 140, // 128B nibbles + 8B packed 4-bit moduli (u64 LE) + 4B F32 super-scale
            .hint4m_g32_h256 => 136, // 128B nibbles + 4B packed 4-bit moduli (u32 LE) + 4B F32 super-scale
            .mlx_q8_g64 => 68, // 64B + 2B bf16 scale + 2B bf16 bias
            .mlx_q6_g64 => 52, // 48B + 2B + 2B
            .mlx_q4_g64 => 36, // 32B + 2B + 2B
            .mlx_q4_g32 => 20, // 16B + 2B + 2B
            .mlx_q3_g64 => 28, // 24B + 2B + 2B
            .mlx_q2_g64 => 20, // 16B + 2B + 2B
            .gguf_q8_0 => 34, // 2B f16 d + 32B i8
            .q8_1_f32 => 40, // 4B f32 d + 4B f32 s + 32B i8 qs (distinct from 36B f16 GGUF Q8_1)
            .gguf_q6_k => 210, // 128B ql + 64B qh + 16B scales + 2B f16 d
            .gguf_q5_k => 176, // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
            .gguf_q4_k => 144, // 2B d + 2B dmin + 12B scales + 128B qs
            .gguf_q4_0 => 18, // 2B f16 d + 16B qs
            .gguf_q3_k => 110, // 32B hmask + 64B qs + 12B scales + 2B f16 d
            .gguf_q2_k => 84, // 16B scales + 64B qs + 2B d + 2B dmin
            .gguf_iq4_xs => 136, // 2B f16 d + 2B scales_h + 4B scales_l + 128B qs
            .awq_int4_g128 => 67, // 64B packed nibbles + 2B f16 scale + 1B zp
            .nf4_g64 => 34, // 32B packed nibbles + 2B f16 absmax
            .bitnet_i2_s => 68, // 64B packed 2-bit ternary + 4B F32 gamma
        };
    }

    pub fn bitsPerWeight(self: QuantFormat) f64 {
        return (@as(f64, @floatFromInt(self.blockBytes())) * 8.0) / @as(f64, @floatFromInt(self.blockSize()));
    }

    pub fn name(self: QuantFormat) []const u8 {
        return @tagName(self);
    }
};

/// 2D block-scaled split-tensor weight geometry (distinct from 1D packed `QuantFormat` blocks; #922 PD10).
pub const Block2dFormatSpec = struct {
    name: []const u8,
    block_n: usize,
    block_k: usize,
    elem_bytes: usize,
    scale_bytes: usize,

    pub fn blockElems(self: Block2dFormatSpec) usize {
        return self.block_n * self.block_k;
    }

    pub fn blockBytes(self: Block2dFormatSpec) usize {
        return self.blockElems() * self.elem_bytes + self.scale_bytes;
    }
};

/// DeepSeek / Qwen4 2D 128x128 block-scaled OCP FP8 E4M3FN weights (`[N, K] u8` + `[ceil(N/128), ceil(K/128)] f32`),
/// distinct from 1D 132-byte `QuantFormat.fp8_e4m3`. Single owner for `Fp8Block128Bf16Loader` & `QS_FP8_BLOCK128_{N,K}`.
pub const FP8_E4M3_BLOCK128X128: Block2dFormatSpec = .{
    .name = "fp8_e4m3_block128x128",
    .block_n = 128,
    .block_k = 128,
    .elem_bytes = 1,
    .scale_bytes = 4,
};

/// Wave-2 HINT4XL table-lookup record size: 128B nibbles + 16B u8 group selectors + 4B F32 row scale.
pub const HINT4XL_RECORD_BYTES: usize = 148;
