//! Live Apple Silicon Metal + Metal 4.0 NAX GPU verification suite for Quicksilver.
//! Run ONLY on Apple Silicon GPU target hosts (e.g., `qualification-host-1`).
//!
//! New tests go in test/gpu/<area>.zig of the package that they test, for example packages/quickmlx for the `mlx_*`
//! functions or packages/groups/<group> for the kernels of a group. src/gpu_tests/<area>.zig is only for tests that
//! need no package above the core. Shared helpers live in packages/qs_test_support.
//!
//! This root is at the top of the repository because a Zig test binary runs only the tests of its root module, and a
//! module can import files only from its own folder down.

comptime {
    _ = @import("packages/groups/ops/test/gpu/device_nax.zig");
    _ = @import("packages/groups/ops/test/gpu/copy_elem.zig");
    _ = @import("packages/groups/ops/test/gpu/norm_reduce.zig");
    _ = @import("packages/groups/ops/test/gpu/matmul.zig");
    _ = @import("packages/groups/ops/test/gpu/sdpa.zig");
    _ = @import("packages/quickllm/test/gpu/runtime.zig");
    _ = @import("packages/quickmlx/test/gpu/device_info.zig");
    _ = @import("packages/quickmlx/test/gpu/sdpa.zig");
    _ = @import("packages/quickmlx/test/gpu/runtime.zig");
    _ = @import("packages/quickmlx/test/gpu/residency.zig");
    _ = @import("packages/quickmlx/test/gpu/kernels.zig");
    _ = @import("packages/quickmlx/test/gpu/mlx_compat.zig");
    _ = @import("packages/groups/llm/test/gpu/llm_ext.zig");
    _ = @import("packages/groups/llm/test/gpu/llm_native.zig");
    _ = @import("packages/groups/llm/test/gpu/kv_bounds.zig");
    _ = @import("src/gpu_tests/residency.zig");
    _ = @import("packages/groups/common/test/gpu/smoke.zig");
    _ = @import("packages/groups/elem/test/gpu/gather_mm.zig");
    _ = @import("packages/groups/formats/test/gpu/formats.zig");
    _ = @import("packages/groups/llm/test/gpu/argmax_partials.zig");
    _ = @import("packages/groups/nax/test/gpu/nax.zig");
    _ = @import("packages/groups/fusion/test/gpu/standalone.zig");
    _ = @import("packages/quickgroup-catalog/test/gpu/kernels.zig");
    _ = @import("packages/groups/fusion/test/gpu/fusion.zig");
    _ = @import("packages/quickmlx/test/gpu/fusion_mlx.zig");
    _ = @import("packages/quickmlx/test/gpu/mlx_compile.zig");
    _ = @import("packages/groups/nax_bf16/test/gpu/fusion_nax_bf16.zig");
    _ = @import("packages/groups/nax_int8/test/gpu/fusion_nax_int8.zig");
    _ = @import("packages/groups/fusion/test/gpu/fusion_x.zig");
    _ = @import("packages/quickmlx/test/gpu/codec_edge_red.zig");
    _ = @import("packages/groups/common/test/gpu/owners.zig");
    _ = @import("packages/quickmlx/test/gpu/mxfp.zig");
    _ = @import("packages/quickmlx/test/gpu/nax_mxfp_codecs_parity.zig");
    _ = @import("packages/groups/ops/test/gpu/ops_matmul_mlx_parity.zig");
    _ = @import("packages/groups/ops/test/gpu/ops_mlx_parity.zig");
    // MUST remain last so all GPU tests record their live dispatches before MU-2 verifies them.
    _ = @import("src/gpu_tests/kernel_coverage_gate.zig");
}
