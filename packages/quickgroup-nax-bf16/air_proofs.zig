// SPDX-License-Identifier: Apache-2.0
//! Single-owner Metal 4.0 AIR zero-overhead proof registrations for `quickgroup-nax-bf16`.

const fusion = @import("quickgroup_fusion");

pub const Metal4AirProofSpec = fusion.contract.Metal4AirProofSpec;

pub const AIR_PROOFS = [_]Metal4AirProofSpec{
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
        .label = "metal4-air-nax-bf16-narrow-q4-g64-silu",
        .graph_id = "nax_bf16_narrow_q4_g64_silu_bf16",
        .generated_filename = "nax_bf16_narrow_q4_g64_silu_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_narrow_q4_g64_silu_bf16(",
        .gen_fn = "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16",
        .dir_fn = "qs_direct__nax_bf16_narrow_q4_g64_silu_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16NarrowQ4SiluBinding {
        \\    typedef ::qs_gen__nax_bf16_narrow_q4_g64_silu_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16SiluStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_narrow_q4_g64_silu_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_bf16_narrow_q4_g64_silu_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_narrow_q4_g64_silu_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16NarrowDecodeCore::template smem_bytes<QsDirectNaxBf16NarrowQ4SiluBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16NarrowDecodeCore::template run<QsDirectNaxBf16NarrowQ4SiluBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));",
        .mut_replacement = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb) + 1.0f);",
        .file_gen = "zo_nax_bf16_narrow_q4_silu_gen.metal",
        .file_dir = "zo_nax_bf16_narrow_q4_silu_dir.metal",
        .file_mut = "zo_nax_bf16_narrow_q4_silu_mut.metal",
        .ll_gen = "zo_nax_bf16_narrow_q4_silu_gen_air.ll",
        .ll_dir = "zo_nax_bf16_narrow_q4_silu_dir_air.ll",
        .ll_mut = "zo_nax_bf16_narrow_q4_silu_mut_air.ll",
    },
};
