// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_q4_0
.p2align 8
.type k_gemv_q4_0,@function
k_gemv_q4_0:
  s_lshl_b32 s2, s2, 2
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s11, 5
  s_mul_i32 s13, s12, 18
  s_lshr_b32 s12, s11, 8
  s_mul_i32 s14, s2, s13
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_add_u32 s18, s6, s13
  s_addc_u32 s19, s7, 0
  s_add_u32 s20, s18, s13
  s_addc_u32 s21, s19, 0
  s_add_u32 s22, s20, s13
  s_addc_u32 s23, s21, 0
  s_mov_b32 s15, 0
  s_mov_b32 s16, 0x90
  s_mov_b32 s17, 0x140
  s_mov_b32 s26, 0xf0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_lshrrev_b32_e32 v3, 2, v0
  v_mul_lo_u32 v10, v3, 40
  v_mul_lo_u32 v12, v3, 18
  v_and_b32_e32 v6, 3, v0
  v_lshlrev_b32_e32 v6, 2, v6
  v_add_nc_u32_e32 v11, 8, v6
  v_add_nc_u32_e32 v11, v10, v11
  v_add_nc_u32_e32 v13, 2, v6
  v_add_nc_u32_e32 v13, v12, v13
.LK_00009c:
  global_load_b64 v[14:15], v10, s[8:9]
  global_load_b32 v16, v11, s[8:9]
  global_load_b32 v17, v11, s[8:9] offset:16
  global_load_u16 v18, v12, s[6:7]
  global_load_b32 v22, v13, s[6:7]
  global_load_u16 v19, v12, s[18:19]
  global_load_b32 v23, v13, s[18:19]
  global_load_u16 v20, v12, s[20:21]
  global_load_b32 v24, v13, s[20:21]
  global_load_u16 v21, v12, s[22:23]
  global_load_b32 v25, v13, s[22:23]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v26, s26, v22
  v_dot4_i32_iu8 v26, v26, v16, 0 neg_lo:[1,1,0]
  v_lshrrev_b32_e32 v27, 4, v22
  v_and_b32_e32 v27, s26, v27
  v_dot4_i32_iu8 v26, v27, v17, v26 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v26, v26
  v_mul_f32_e32 v26, v14, v26
  v_fmac_f32_e32 v26, -2.0, v15
  v_cvt_f32_f16_e32 v18, v18
  v_fmac_f32_e32 v1, v18, v26
  v_and_b32_e32 v26, s26, v23
  v_dot4_i32_iu8 v26, v26, v16, 0 neg_lo:[1,1,0]
  v_lshrrev_b32_e32 v27, 4, v23
  v_and_b32_e32 v27, s26, v27
  v_dot4_i32_iu8 v26, v27, v17, v26 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v26, v26
  v_mul_f32_e32 v26, v14, v26
  v_fmac_f32_e32 v26, -2.0, v15
  v_cvt_f32_f16_e32 v19, v19
  v_fmac_f32_e32 v2, v19, v26
  v_and_b32_e32 v26, s26, v24
  v_dot4_i32_iu8 v26, v26, v16, 0 neg_lo:[1,1,0]
  v_lshrrev_b32_e32 v27, 4, v24
  v_and_b32_e32 v27, s26, v27
  v_dot4_i32_iu8 v26, v27, v17, v26 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v26, v26
  v_mul_f32_e32 v26, v14, v26
  v_fmac_f32_e32 v26, -2.0, v15
  v_cvt_f32_f16_e32 v20, v20
  v_fmac_f32_e32 v4, v20, v26
  v_and_b32_e32 v26, s26, v25
  v_dot4_i32_iu8 v26, v26, v16, 0 neg_lo:[1,1,0]
  v_lshrrev_b32_e32 v27, 4, v25
  v_and_b32_e32 v27, s26, v27
  v_dot4_i32_iu8 v26, v27, v17, v26 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v26, v26
  v_mul_f32_e32 v26, v14, v26
  v_fmac_f32_e32 v26, -2.0, v15
  v_cvt_f32_f16_e32 v21, v21
  v_fmac_f32_e32 v5, v21, v26
  s_add_u32 s6, s6, s16
  s_addc_u32 s7, s7, 0
  s_add_u32 s18, s18, s16
  s_addc_u32 s19, s19, 0
  s_add_u32 s20, s20, s16
  s_addc_u32 s21, s21, 0
  s_add_u32 s22, s22, s16
  s_addc_u32 s23, s23, 0
  s_add_u32 s8, s8, s17
  s_addc_u32 s9, s9, 0
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc1 .LK_00009c
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v7, 64
  ds_bpermute_b32 v8, v7, v1
  ds_bpermute_b32 v9, v7, v2
  ds_bpermute_b32 v10, v7, v4
  ds_bpermute_b32 v11, v7, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v4, v4, v10
  v_add_f32_e32 v5, v5, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v6, 0
  global_store_b32 v6, v1, s[4:5]
  global_store_b32 v6, v2, s[4:5] offset:4
  global_store_b32 v6, v4, s[4:5] offset:8
  global_store_b32 v6, v5, s[4:5] offset:12
  s_endpgm
.Lk_gemv_q4_0_end:
.size k_gemv_q4_0, .Lk_gemv_q4_0_end-k_gemv_q4_0

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q4_0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 32
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
