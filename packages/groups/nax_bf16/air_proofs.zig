// SPDX-License-Identifier: Apache-2.0
//! Single-owner Metal 4.0 AIR zero-overhead proof registrations for `quickgroup-nax-bf16`.

const fusion = @import("quickgroup_fusion");

pub const Metal4AirProofSpec = fusion.contract.Metal4AirProofSpec;

pub const AIR_PROOFS = [_]Metal4AirProofSpec{
    .{
        .label = "metal4-air-nax-bf16-nt",
        .graph_id = "nax_bf16_gemm_nt_bf16",
        .generated_filename = "nax_bf16_gemm_nt_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_nt_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_nt_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_nt_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16Binding {
        \\    typedef ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::Bf16DenseWeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_nt_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_in, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 2),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_nt_bf16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_in, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i] = qs_f32_to_nbf16(cT[i]);",
        .mut_replacement = "dT[i] = qs_f32_to_nbf16(cT[i] + 1.0f);",
        .file_gen = "zo_nax_bf16_gen.metal",
        .file_dir = "zo_nax_bf16_dir.metal",
        .file_mut = "zo_nax_bf16_mut.metal",
        .ll_gen = "zo_nax_bf16_gen_air.ll",
        .ll_dir = "zo_nax_bf16_dir_air.ll",
        .ll_mut = "zo_nax_bf16_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-q4-g64",
        .graph_id = "nax_bf16_gemm_q4_g64_bf16",
        .generated_filename = "nax_bf16_gemm_q4_g64_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_q4_g64_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_q4_g64_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_q4_g64_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16Q4Binding {
        \\    typedef ::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_q4_g64_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Q4Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Q4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));",
        .mut_replacement = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb) + 1.0f);",
        .file_gen = "zo_nax_bf16_q4_gen.metal",
        .file_dir = "zo_nax_bf16_q4_dir.metal",
        .file_mut = "zo_nax_bf16_q4_mut.metal",
        .ll_gen = "zo_nax_bf16_q4_gen_air.ll",
        .ll_dir = "zo_nax_bf16_q4_dir_air.ll",
        .ll_mut = "zo_nax_bf16_q4_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-q4-g64-residual",
        .graph_id = "nax_bf16_gemm_q4_g64_residual_bf16",
        .generated_filename = "nax_bf16_gemm_q4_g64_residual_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_q4_g64_residual_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_q4_g64_residual_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16Q4ResidualBinding {
        \\    typedef ::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16ResidualAddStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_q4_g64_residual_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_residual, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 5),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Params, qs__params, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_residual, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Q4ResidualBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Q4ResidualBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i] = qs_f32_to_nbf16(cT[i] + float(dT[i]));",
        .mut_replacement = "dT[i] = qs_f32_to_nbf16(cT[i] + float(dT[i]) + 1.0f);",
        .file_gen = "zo_nax_bf16_q4_res_gen.metal",
        .file_dir = "zo_nax_bf16_q4_res_dir.metal",
        .file_mut = "zo_nax_bf16_q4_res_mut.metal",
        .ll_gen = "zo_nax_bf16_q4_res_gen_air.ll",
        .ll_dir = "zo_nax_bf16_q4_res_dir_air.ll",
        .ll_mut = "zo_nax_bf16_q4_res_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-q4-0",
        .graph_id = "nax_bf16_gemm_q4_0_bf16",
        .generated_filename = "nax_bf16_gemm_q4_0_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_q4_0_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_q4_0_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_q4_0_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16Q40Binding {
        \\    typedef ::qs_gen__nax_bf16_gemm_q4_0_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::GgufQ40WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_q4_0_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u8, qs__op_w_blocks, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 2),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_q4_0_bf16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_q4_0_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_blocks, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Q40Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Q40Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dst_lo[j] = qs_f32_to_nbf16(pair.lo);",
        .mut_replacement = "dst_lo[j] = qs_f32_to_nbf16(pair.lo + 1.0f);",
        .file_gen = "zo_nax_bf16_q4_0_gen.metal",
        .file_dir = "zo_nax_bf16_q4_0_dir.metal",
        .file_mut = "zo_nax_bf16_q4_0_mut.metal",
        .ll_gen = "zo_nax_bf16_q4_0_gen_air.ll",
        .ll_dir = "zo_nax_bf16_q4_0_dir_air.ll",
        .ll_mut = "zo_nax_bf16_q4_0_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-fp8-b128",
        .graph_id = "nax_bf16_gemm_fp8_b128_bf16",
        .generated_filename = "nax_bf16_gemm_fp8_b128_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_fp8_b128_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_fp8_b128_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_fp8_b128_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16Fp8B128Binding {
        \\    typedef ::qs_gen__nax_bf16_gemm_fp8_b128_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::Fp8Block128Bf16Loader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_fp8_b128_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u8, qs__op_w_fp8, 1),
        \\    QS_BUF_IN(float, qs__op_w_scales, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_fp8_b128_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_fp8_b128_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_fp8, qs__op_w_scales, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Fp8B128Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Fp8B128Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "qs_f32_to_nbf16(qs_fmt_fp8_e4m3_to_f32(c0.x) * sc),",
        .mut_replacement = "qs_f32_to_nbf16(qs_fmt_fp8_e4m3_to_f32(c0.x) * sc + 1.0f),",
        .file_gen = "zo_nax_bf16_fp8_b128_gen.metal",
        .file_dir = "zo_nax_bf16_fp8_b128_dir.metal",
        .file_mut = "zo_nax_bf16_fp8_b128_mut.metal",
        .ll_gen = "zo_nax_bf16_fp8_b128_gen_air.ll",
        .ll_dir = "zo_nax_bf16_fp8_b128_dir_air.ll",
        .ll_mut = "zo_nax_bf16_fp8_b128_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-narrow-q4-g64",
        .graph_id = "nax_bf16_narrow_q4_g64_bf16",
        .generated_filename = "nax_bf16_narrow_q4_g64_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_narrow_q4_g64_bf16(",
        .gen_fn = "qs_fus__nax_bf16_narrow_q4_g64_bf16",
        .dir_fn = "qs_direct__nax_bf16_narrow_q4_g64_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16NarrowQ4Binding {
        \\    typedef ::qs_gen__nax_bf16_narrow_q4_g64_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_narrow_q4_g64_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_bf16_narrow_q4_g64_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_narrow_q4_g64_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16NarrowDecodeCore::template smem_bytes<QsDirectNaxBf16NarrowQ4Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16NarrowDecodeCore::template run<QsDirectNaxBf16NarrowQ4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));",
        .mut_replacement = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb) + 1.0f);",
        .file_gen = "zo_nax_bf16_narrow_q4_gen.metal",
        .file_dir = "zo_nax_bf16_narrow_q4_dir.metal",
        .file_mut = "zo_nax_bf16_narrow_q4_mut.metal",
        .ll_gen = "zo_nax_bf16_narrow_q4_gen_air.ll",
        .ll_dir = "zo_nax_bf16_narrow_q4_dir_air.ll",
        .ll_mut = "zo_nax_bf16_narrow_q4_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-moe-q4-g64",
        .graph_id = "nax_bf16_moe_q4_g64_bf16",
        .generated_filename = "nax_bf16_moe_q4_g64_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_q4_g64_bf16(",
        .gen_fn = "qs_fus__nax_bf16_moe_q4_g64_bf16",
        .dir_fn = "qs_direct__nax_bf16_moe_q4_g64_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16MoeQ4Binding {
        \\    typedef ::qs_gen__nax_bf16_moe_q4_g64_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_q4_g64_bf16(
        \\    QS_BUF_IN(qs_u32, qs__op_expert_offsets, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_token_indices, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 2),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 6),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_q4_g64_bf16__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_q4_g64_bf16__metal::Bindings qs__b = { qs__op_expert_offsets, qs__op_token_indices, qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MoeCore::template smem_bytes<QsDirectNaxBf16MoeQ4Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCore::template run<QsDirectNaxBf16MoeQ4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));",
        .mut_replacement = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb) + 1.0f);",
        .file_gen = "zo_nax_bf16_moe_q4_gen.metal",
        .file_dir = "zo_nax_bf16_moe_q4_dir.metal",
        .file_mut = "zo_nax_bf16_moe_q4_mut.metal",
        .ll_gen = "zo_nax_bf16_moe_q4_gen_air.ll",
        .ll_dir = "zo_nax_bf16_moe_q4_dir_air.ll",
        .ll_mut = "zo_nax_bf16_moe_q4_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-moe-mxfp4",
        .graph_id = "nax_bf16_moe_mxfp4_bf16",
        .generated_filename = "nax_bf16_moe_mxfp4_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_mxfp4_bf16(",
        .gen_fn = "qs_fus__nax_bf16_moe_mxfp4_bf16",
        .dir_fn = "qs_direct__nax_bf16_moe_mxfp4_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16MoeMxfp4Binding {
        \\    typedef ::qs_gen__nax_bf16_moe_mxfp4_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::Mxfp4WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_mxfp4_bf16(
        \\    QS_BUF_IN(qs_u32, qs__op_expert_offsets, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_token_indices, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 2),
        \\    QS_BUF_IN(qs_u8, qs__op_w_blocks, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_mxfp4_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_mxfp4_bf16__metal::Bindings qs__b = { qs__op_expert_offsets, qs__op_token_indices, qs__op_x_in, qs__op_w_blocks, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MoeCore::template smem_bytes<QsDirectNaxBf16MoeMxfp4Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCore::template run<QsDirectNaxBf16MoeMxfp4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i] = qs_f32_to_nbf16(cT[i]);",
        .mut_replacement = "dT[i] = qs_f32_to_nbf16(cT[i] + 1.0f);",
        .file_gen = "zo_nax_bf16_moe_mxfp4_gen.metal",
        .file_dir = "zo_nax_bf16_moe_mxfp4_dir.metal",
        .file_mut = "zo_nax_bf16_moe_mxfp4_mut.metal",
        .ll_gen = "zo_nax_bf16_moe_mxfp4_gen_air.ll",
        .ll_dir = "zo_nax_bf16_moe_mxfp4_dir_air.ll",
        .ll_mut = "zo_nax_bf16_moe_mxfp4_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-bf16-moe-nt-scatter",
        .graph_id = "nax_bf16_moe_nt_scatter_f32",
        .generated_filename = "nax_bf16_moe_nt_scatter_f32_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_nt_scatter_f32(",
        .gen_fn = "qs_fus__nax_bf16_moe_nt_scatter_f32",
        .dir_fn = "qs_direct__nax_bf16_moe_nt_scatter_f32",
        .direct_tail =
        \\struct QsDirectNaxBf16MoeNtScatterBinding {
        \\    typedef ::qs_gen__nax_bf16_moe_nt_scatter_f32__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::Bf16DenseWeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16MoeWeightedScatterStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_nt_scatter_f32(
        \\    QS_BUF_IN(qs_u32, qs__op_expert_offsets, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_token_indices, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_in, 3),
        \\    QS_BUF_IN(qs_u32, qs__op_scatter_indices, 4),
        \\    QS_BUF_IN(float, qs__op_route_weights, 5),
        \\    QS_BUF_OUT(float, qs__op_y_out, 6),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_nt_scatter_f32__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_nt_scatter_f32__metal::Bindings qs__b = { qs__op_expert_offsets, qs__op_token_indices, qs__op_x_in, qs__op_w_in, qs__op_scatter_indices, qs__op_route_weights, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MoeCore::template smem_bytes<QsDirectNaxBf16MoeNtScatterBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCore::template run<QsDirectNaxBf16MoeNtScatterBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "cT[i] * rw,",
        .mut_replacement = "cT[i] * rw + 1.0f,",
        .file_gen = "zo_nax_bf16_moe_nt_scatter_gen.metal",
        .file_dir = "zo_nax_bf16_moe_nt_scatter_dir.metal",
        .file_mut = "zo_nax_bf16_moe_nt_scatter_mut.metal",
        .ll_gen = "zo_nax_bf16_moe_nt_scatter_gen_air.ll",
        .ll_dir = "zo_nax_bf16_moe_nt_scatter_dir_air.ll",
        .ll_mut = "zo_nax_bf16_moe_nt_scatter_mut_air.ll",
    },
};
