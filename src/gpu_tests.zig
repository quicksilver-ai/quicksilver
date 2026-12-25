//! Live Apple Silicon Metal + Metal 4.0 NAX GPU verification suite for Quicksilver.
//! Run ONLY on Apple Silicon GPU target hosts (e.g., `qualification-host-1`).
//!
//! New tests go in the matching src/gpu_tests/<area>.zig file. Shared helpers live in src/gpu_tests/common.zig.

comptime {
    _ = @import("gpu_tests/common.zig");
    _ = @import("gpu_tests/device_nax.zig");
    _ = @import("gpu_tests/copy_elem.zig");
    _ = @import("gpu_tests/norm_reduce.zig");
    _ = @import("gpu_tests/matmul.zig");
    _ = @import("gpu_tests/sdpa.zig");
    _ = @import("gpu_tests/runtime.zig");
    _ = @import("gpu_tests/mlx_compat.zig");
    _ = @import("gpu_tests/llm_ext.zig");
    _ = @import("gpu_tests/llm_native.zig");
    _ = @import("gpu_tests/residency.zig");
    _ = @import("gpu_tests/kernels.zig");
    _ = @import("gpu_tests/fusion.zig");
    _ = @import("gpu_tests/fusion_mlx.zig");
    _ = @import("gpu_tests/mlx_compile.zig");
    _ = @import("gpu_tests/fusion_nax_bf16.zig");
    _ = @import("gpu_tests/fusion_nax_int8.zig");
    _ = @import("gpu_tests/fusion_x.zig");
    _ = @import("gpu_tests/fusion_wave2.zig");
    _ = @import("gpu_tests/fusion_wave2b.zig");
    _ = @import("gpu_tests/attn.zig");
    _ = @import("gpu_tests/codec_edge_red.zig");
    _ = @import("gpu_tests/owners.zig");
    _ = @import("gpu_tests/mxfp.zig");
    _ = @import("gpu_tests/nax_mxfp_codecs_parity.zig");
    _ = @import("gpu_tests/ops_matmul_mlx_parity.zig");
    _ = @import("gpu_tests/ops_mlx_parity.zig");
    // MUST remain last so all GPU tests record their live dispatches before MU-2 verifies them.
    _ = @import("gpu_tests/kernel_coverage_gate.zig");
}
