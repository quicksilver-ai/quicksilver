// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_df_gemv_q4_0_b8.asm) for gfx1201
// Verified: byte-exact gfx1201 roundtrip + plasm_isa.py gfx1201 verify (LLVM 19.1.1)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_df_gemv_q4_0_b8
.p2align 8
.type k_df_gemv_q4_0_b8,@function
k_df_gemv_q4_0_b8:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshr_b32 s12, s11, 5
  s_mul_i32 s13, s12, 18
  s_lshr_b32 s12, s11, 9
  s_mul_i32 s14, s2, s13
  s_add_co_u32 s6, s6, s14
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s18, s8, s25
  s_add_co_ci_u32 s19, s9, 0
  s_add_co_u32 s20, s18, s25
  s_add_co_ci_u32 s21, s19, 0
  s_add_co_u32 s22, s20, s25
  s_add_co_ci_u32 s23, s21, 0
  s_add_co_u32 s28, s22, s25
  s_add_co_ci_u32 s29, s23, 0
  s_add_co_u32 s30, s28, s25
  s_add_co_ci_u32 s31, s29, 0
  s_add_co_u32 s32, s30, s25
  s_add_co_ci_u32 s33, s31, 0
  s_add_co_u32 s34, s32, s25
  s_add_co_ci_u32 s35, s33, 0
  s_mov_b32 s15, 0
  s_mov_b32 s16, 0x120
  s_mov_b32 s17, 0x280
  s_mov_b32 s26, 0xf0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  v_mov_b32_e32 v48, 0
  v_lshrrev_b32_e32 v3, 1, v0
  v_mul_lo_u32 v10, v3, 40
  v_mul_lo_u32 v12, v3, 18
  v_and_b32_e32 v44, 1, v0
  v_lshlrev_b32_e32 v44, 3, v44
  v_add_nc_u32_e32 v11, 8, v44
  v_add_nc_u32_e32 v11, v10, v11
  v_add_nc_u32_e32 v13, 2, v44
  v_add_nc_u32_e32 v13, v12, v13
.LK_0000d0:
  global_load_u16 v14, v12, s[6:7]
  global_load_b64 v[16:17], v13, s[6:7]
  global_load_b64 v[20:21], v10, s[8:9]
  global_load_b64 v[22:23], v11, s[8:9]
  global_load_b64 v[24:25], v11, s[8:9] offset:16
  global_load_b64 v[26:27], v10, s[18:19]
  global_load_b64 v[28:29], v11, s[18:19]
  global_load_b64 v[30:31], v11, s[18:19] offset:16
  global_load_b64 v[32:33], v10, s[20:21]
  global_load_b64 v[34:35], v11, s[20:21]
  global_load_b64 v[36:37], v11, s[20:21] offset:16
  global_load_b64 v[38:39], v10, s[22:23]
  global_load_b64 v[40:41], v11, s[22:23]
  global_load_b64 v[42:43], v11, s[22:23] offset:16
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v14, v14
  v_lshrrev_b32_e32 v18, 4, v16
  v_and_b32_e32 v18, s26, v18
  v_lshrrev_b32_e32 v19, 4, v17
  v_and_b32_e32 v19, s26, v19
  v_and_b32_e32 v16, s26, v16
  v_and_b32_e32 v17, s26, v17
  v_dot4_i32_iu8 v44, v16, v22, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v23, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v24, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v25, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v20, v44
  v_fmac_f32_e32 v44, -4.0, v21
  v_fmac_f32_e32 v1, v14, v44
  v_dot4_i32_iu8 v44, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v31, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v26, v44
  v_fmac_f32_e32 v44, -4.0, v27
  v_fmac_f32_e32 v2, v14, v44
  v_dot4_i32_iu8 v44, v16, v34, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v35, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v36, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v37, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v32, v44
  v_fmac_f32_e32 v44, -4.0, v33
  v_fmac_f32_e32 v4, v14, v44
  v_dot4_i32_iu8 v44, v16, v40, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v38, v44
  v_fmac_f32_e32 v44, -4.0, v39
  v_fmac_f32_e32 v5, v14, v44
  global_load_b64 v[20:21], v10, s[28:29]
  global_load_b64 v[22:23], v11, s[28:29]
  global_load_b64 v[24:25], v11, s[28:29] offset:16
  global_load_b64 v[26:27], v10, s[30:31]
  global_load_b64 v[28:29], v11, s[30:31]
  global_load_b64 v[30:31], v11, s[30:31] offset:16
  global_load_b64 v[32:33], v10, s[32:33]
  global_load_b64 v[34:35], v11, s[32:33]
  global_load_b64 v[36:37], v11, s[32:33] offset:16
  global_load_b64 v[38:39], v10, s[34:35]
  global_load_b64 v[40:41], v11, s[34:35]
  global_load_b64 v[42:43], v11, s[34:35] offset:16
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v22, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v23, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v24, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v25, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v20, v44
  v_fmac_f32_e32 v44, -4.0, v21
  v_fmac_f32_e32 v45, v14, v44
  v_dot4_i32_iu8 v44, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v31, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v26, v44
  v_fmac_f32_e32 v44, -4.0, v27
  v_fmac_f32_e32 v46, v14, v44
  v_dot4_i32_iu8 v44, v16, v34, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v35, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v36, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v37, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v32, v44
  v_fmac_f32_e32 v44, -4.0, v33
  v_fmac_f32_e32 v47, v14, v44
  v_dot4_i32_iu8 v44, v16, v40, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v38, v44
  v_fmac_f32_e32 v44, -4.0, v39
  v_fmac_f32_e32 v48, v14, v44
  s_add_co_u32 s6, s6, s16
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s8, s8, s17
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s18, s18, s17
  s_add_co_ci_u32 s19, s19, 0
  s_add_co_u32 s20, s20, s17
  s_add_co_ci_u32 s21, s21, 0
  s_add_co_u32 s22, s22, s17
  s_add_co_ci_u32 s23, s23, 0
  s_add_co_u32 s28, s28, s17
  s_add_co_ci_u32 s29, s29, 0
  s_add_co_u32 s30, s30, s17
  s_add_co_ci_u32 s31, s31, 0
  s_add_co_u32 s32, s32, s17
  s_add_co_ci_u32 s33, s33, 0
  s_add_co_u32 s34, s34, s17
  s_add_co_ci_u32 s35, s35, 0
  s_add_co_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc1 .LK_0000d0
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
  v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v48, v48, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v48, v48, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v48, v48, v48 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v48, v48, v48 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  ds_bpermute_b32 v13, v10, v4
  ds_bpermute_b32 v14, v10, v5
  ds_bpermute_b32 v15, v10, v45
  ds_bpermute_b32 v16, v10, v46
  ds_bpermute_b32 v17, v10, v47
  ds_bpermute_b32 v18, v10, v48
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_add_f32_e32 v45, v45, v15
  v_add_f32_e32 v46, v46, v16
  v_add_f32_e32 v47, v47, v17
  v_add_f32_e32 v48, v48, v18
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  v_mov_b32_e32 v10, 0
  global_store_b32 v10, v1, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v2, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v4, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v5, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v45, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v46, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v47, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v48, s[4:5]
  s_endpgm
.Lk_df_gemv_q4_0_b8_end:
.size k_df_gemv_q4_0_b8, .Lk_df_gemv_q4_0_b8_end-k_df_gemv_q4_0_b8

.rodata
.p2align 6
.amdhsa_kernel k_df_gemv_q4_0_b8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
