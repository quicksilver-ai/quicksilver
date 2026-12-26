// SPDX-License-Identifier: Apache-2.0
//! Single-owner Metal 4.0 AIR zero-overhead proof registrations for `quickgroup-nax-int8`.

const fusion = @import("quickgroup_fusion");

pub const Metal4AirProofSpec = fusion.contract.Metal4AirProofSpec;

pub const AIR_PROOFS = [_]Metal4AirProofSpec{
    .{
        .label = "metal4-air-nax-matmul-b256f",
        .graph_id = "nax_gemm_i8_b256f_bf16",
        .generated_filename = "nax_gemm_i8_b256f_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_gemm_i8_b256f_bf16(",
        .gen_fn = "qs_fus__nax_gemm_i8_b256f_bf16",
        .dir_fn = "qs_direct__nax_gemm_i8_b256f_bf16",
        .direct_tail =
        \\struct QsDirectNaxBinding {
        \\    typedef ::qs_gen__nax_gemm_i8_b256f_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
        \\    typedef ::qs_hooks::B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_gemm_i8_b256f_bf16(
        \\    QS_BUF_IN(qs_i8, qs__op_x_q, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
        \\    QS_BUF_IN(float, qs__op_x_s, 2),
        \\    QS_BUF_IN(float, qs__op_w_s, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_gemm_i8_b256f_bf16__metal::Params, p, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_gemm_i8_b256f_bf16__metal::Bindings b;
        \\    b.qs__op_x_q = qs__op_x_q;
        \\    b.qs__op_w_q = qs__op_w_q;
        \\    b.qs__op_x_s = qs__op_x_s;
        \\    b.qs__op_w_s = qs__op_w_s;
        \\    b.qs__op_y_out = qs__op_y_out;
        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxMatmulCore::smem_bytes<QsDirectNaxBinding>()] __attribute__((aligned(16)));
        \\    ::qs_cores::NaxMatmulCore::run<QsDirectNaxBinding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
        .file_gen = "zo_nax_gen.metal",
        .file_dir = "zo_nax_dir.metal",
        .file_mut = "zo_nax_mut.metal",
        .ll_gen = "zo_nax_gen_air.ll",
        .ll_dir = "zo_nax_dir_air.ll",
        .ll_mut = "zo_nax_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-int8-hint4l-g16",
        .graph_id = "nax_int8_gemm_hint4l_g16_bf16",
        .generated_filename = "nax_int8_gemm_hint4l_g16_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemm_hint4l_g16_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemm_hint4l_g16_bf16",
        .dir_fn = "qs_direct__nax_int8_gemm_hint4l_g16_bf16",
        .direct_tail =
        \\struct QsDirectNaxHint4lBinding {
        \\    typedef ::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
        \\    typedef ::qs_hooks::Hint4lG16TgpWeightLoader weight_t;
        \\    typedef ::qs_hooks::B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemm_hint4l_g16_bf16(
        \\    QS_BUF_IN(qs_i8, qs__op_x_q, 0),
        \\    QS_BUF_IN(qs_u8, qs__op_w_packed, 1),
        \\    QS_BUF_IN(qs_u64, qs__op_mscales, 2),
        \\    QS_BUF_IN(float, qs__op_x_s, 3),
        \\    QS_BUF_IN(float, qs__op_w_s, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 5),
        \\    QS_PARAM(::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Params, p, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Bindings b;
        \\    b.qs__op_x_q = qs__op_x_q;
        \\    b.qs__op_w_packed = qs__op_w_packed;
        \\    b.qs__op_mscales = qs__op_mscales;
        \\    b.qs__op_x_s = qs__op_x_s;
        \\    b.qs__op_w_s = qs__op_w_s;
        \\    b.qs__op_y_out = qs__op_y_out;
        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxMatmulCore::smem_bytes<QsDirectNaxHint4lBinding>()] __attribute__((aligned(16)));
        \\    ::qs_cores::NaxMatmulCore::run<QsDirectNaxHint4lBinding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
        .file_gen = "zo_nax_h4_gen.metal",
        .file_dir = "zo_nax_h4_dir.metal",
        .file_mut = "zo_nax_h4_mut.metal",
        .ll_gen = "zo_nax_h4_gen_air.ll",
        .ll_dir = "zo_nax_h4_dir_air.ll",
        .ll_mut = "zo_nax_h4_mut_air.ll",
    },
    .{
        .label = "metal4-air-nax-int8-gemv-hint4l-g16-m1",
        .graph_id = "nax_int8_gemv_hint4l_g16_m1_bf16",
        .generated_filename = "nax_int8_gemv_hint4l_g16_m1_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemv_hint4l_g16_m1_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemv_hint4l_g16_m1_bf16",
        .dir_fn = "qs_direct__nax_int8_gemv_hint4l_g16_m1_bf16",
        .direct_tail =
        \\struct QsDirectNaxGemvHint4lBinding {
        \\    typedef ::qs_gen__nax_int8_gemv_hint4l_g16_m1_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Bf16GemvM1ActLoader act_t;
        \\    typedef ::qs_hooks::Hint4lG16TgpWeightLoader weight_t;
        \\    typedef ::qs_hooks::W8a16B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemv_hint4l_g16_m1_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_rot, 0),
        \\    QS_BUF_IN(qs_u8, qs__op_w_packed, 1),
        \\    QS_BUF_IN(qs_u64, qs__op_mscales, 2),
        \\    QS_BUF_IN(float, qs__op_w_s, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_int8_gemv_hint4l_g16_m1_bf16__metal::Params, p, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemv_hint4l_g16_m1_bf16__metal::Bindings b;
        \\    b.qs__op_x_rot = qs__op_x_rot;
        \\    b.qs__op_w_packed = qs__op_w_packed;
        \\    b.qs__op_mscales = qs__op_mscales;
        \\    b.qs__op_w_s = qs__op_w_s;
        \\    b.qs__op_y_out = qs__op_y_out;
        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxInt8GemvCore::smem_bytes<QsDirectNaxGemvHint4lBinding>()] __attribute__((aligned(16)));
        \\    ::qs_cores::NaxInt8GemvCore::run<QsDirectNaxGemvHint4lBinding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::store_gemv_elem(b, m_row, n_row, N, acc[m]);",
        .mut_replacement = "Store::store_gemv_elem(b, m_row, n_row, N, acc[m] + 1.0f);",
        .file_gen = "zo_nax_gemv_gen.metal",
        .file_dir = "zo_nax_gemv_dir.metal",
        .file_mut = "zo_nax_gemv_mut.metal",
        .ll_gen = "zo_nax_gemv_gen_air.ll",
        .ll_dir = "zo_nax_gemv_dir_air.ll",
        .ll_mut = "zo_nax_gemv_mut_air.ll",
    },
};
