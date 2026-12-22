//! CPU reference codecs for all `quickformats` registry formats.

pub const common = @import("common.zig");
pub const float_fp8 = @import("float_fp8.zig");
pub const ocp_mx = @import("ocp_mx.zig");
pub const hint = @import("hint.zig");
pub const mlx_affine = @import("mlx_affine.zig");
pub const gguf_codecs = @import("gguf_codecs.zig");
pub const awq_gptq = @import("awq_gptq.zig");
pub const nf4 = @import("nf4.zig");
pub const bitnet = @import("bitnet.zig");
pub const row_codec = @import("row_codec.zig");
pub const grid = @import("grid.zig");

test {
    _ = common;
    _ = float_fp8;
    _ = ocp_mx;
    _ = hint;
    _ = mlx_affine;
    _ = gguf_codecs;
    _ = awq_gptq;
    _ = nf4;
    _ = bitnet;
    _ = row_codec;
    _ = grid;
}
