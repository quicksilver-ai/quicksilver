// SPDX-License-Identifier: Apache-2.0
// Derived from ROCm/plasm 03a86340 (k_gemv_q8.asm + k_gemv_q8_b8_fast.asm ABI) for gfx1201.
// Batched B=8 Q8_0 x Q8_1 GEMV with 0-ULP bit-identical arithmetic and Wave32 reduction order
// to B=1 `k_gemv_q8` (wg=32, 4 lanes/Q8 block = 8 elems/lane, 0 LDS, single weight read).
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_gemv_q8_b8_exact
.p2align 8
.type k_gemv_q8_b8_exact,@function
k_gemv_q8_b8_exact:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshr_b32 s12, s11, 5
  s_mul_i32 s13, s12, 34
  s_lshr_b32 s12, s11, 8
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
  s_mov_b32 s16, 0x110
  s_mov_b32 s17, 0x140
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  v_lshrrev_b32_e32 v9, 2, v0
  v_mul_lo_u32 v10, v9, 40
  v_mul_lo_u32 v12, v9, 34
  v_and_b32_e32 v9, 3, v0
  v_lshlrev_b32_e32 v9, 3, v9
  v_add_nc_u32_e32 v11, 8, v9
  v_add_nc_u32_e32 v11, v10, v11
  v_add_nc_u32_e32 v13, 2, v9
  v_add_nc_u32_e32 v13, v12, v13
.Lloop:
  global_load_u16 v14, v12, s[6:7]
  global_load_b64 v[16:17], v13, s[6:7]
  global_load_b32 v18, v10, s[8:9]
  global_load_b64 v[20:21], v11, s[8:9]
  global_load_b32 v19, v10, s[18:19]
  global_load_b64 v[22:23], v11, s[18:19]
  global_load_b32 v24, v10, s[20:21]
  global_load_b64 v[26:27], v11, s[20:21]
  global_load_b32 v25, v10, s[22:23]
  global_load_b64 v[28:29], v11, s[22:23]
  s_wait_loadcnt 0x0
  global_load_b32 v30, v10, s[28:29]
  global_load_b64 v[32:33], v11, s[28:29]
  global_load_b32 v31, v10, s[30:31]
  global_load_b64 v[34:35], v11, s[30:31]
  global_load_b32 v36, v10, s[32:33]
  global_load_b64 v[38:39], v11, s[32:33]
  global_load_b32 v37, v10, s[34:35]
  global_load_b64 v[40:41], v11, s[34:35]
  v_cvt_f32_f16_e32 v14, v14
  v_dot4_i32_iu8 v42, v16, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v21, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v18
  v_fmac_f32_e32 v1, v43, v42
  v_dot4_i32_iu8 v42, v16, v22, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v23, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v19
  v_fmac_f32_e32 v2, v43, v42
  v_dot4_i32_iu8 v42, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v27, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v24
  v_fmac_f32_e32 v3, v43, v42
  v_dot4_i32_iu8 v42, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v29, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v25
  v_fmac_f32_e32 v4, v43, v42
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v42, v16, v32, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v33, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v30
  v_fmac_f32_e32 v5, v43, v42
  v_dot4_i32_iu8 v42, v16, v34, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v35, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v31
  v_fmac_f32_e32 v6, v43, v42
  v_dot4_i32_iu8 v42, v16, v38, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v39, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v36
  v_fmac_f32_e32 v7, v43, v42
  v_dot4_i32_iu8 v42, v16, v40, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v42, v17, v41, v42 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v42, v42
  v_mul_f32_e32 v43, v14, v37
  v_fmac_f32_e32 v8, v43, v42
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
  s_cbranch_scc1 .Lloop
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v9, 64
  ds_bpermute_b32 v10, v9, v1
  ds_bpermute_b32 v11, v9, v2
  ds_bpermute_b32 v12, v9, v3
  ds_bpermute_b32 v13, v9, v4
  ds_bpermute_b32 v14, v9, v5
  ds_bpermute_b32 v15, v9, v6
  ds_bpermute_b32 v16, v9, v7
  ds_bpermute_b32 v17, v9, v8
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v10
  v_add_f32_e32 v2, v2, v11
  v_add_f32_e32 v3, v3, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_add_f32_e32 v6, v6, v15
  v_add_f32_e32 v7, v7, v16
  v_add_f32_e32 v8, v8, v17
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v2, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v3, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v4, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v5, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v6, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v7, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v9, v8, s[4:5]
  s_endpgm
.Lk_gemv_q8_b8_exact_end:
.size k_gemv_q8_b8_exact, .Lk_gemv_q8_b8_exact_end-k_gemv_q8_b8_exact

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q8_b8_exact
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
