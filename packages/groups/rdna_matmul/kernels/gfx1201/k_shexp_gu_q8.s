// SPDX-License-Identifier: Apache-2.0
// Fused B=1 Q8_0 x Q8_1 shared-expert gate + up + SiLU*up decode GEMV for gfx1201.
// Derived from k_gemv_q8.s (identical v_dot4_i32_iu8 + DPP reduction) and k_shexp_gu_q4_0_b8.s (SiLU*up).
// Kernarg (48 B): +0x00 y_ptr, +0x08 w_gate_ptr, +0x10 w_up_ptr, +0x18 x_q8_1_ptr, +0x20 m, +0x24 k.
// Launch: grid_x = m, wg_x = 32, lds_bytes = 0. Requires k > 0, (k % 256) == 0, m * (k/32) * 34 <= u32::max.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_shexp_gu_q8
.p2align 8
.type k_shexp_gu_q8,@function
k_shexp_gu_q8:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[20:21], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_cmp_ge_u32 s2, s20
  s_cbranch_scc1 .LK_end
  s_lshr_b32 s12, s21, 5
  s_mul_i32 s13, s12, 34
  s_lshr_b32 s12, s21, 8
  s_mul_i32 s14, s2, s13
  s_add_co_u32 s6, s6, s14
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s8, s8, s14
  s_add_co_ci_u32 s9, s9, 0
  s_mov_b32 s15, 0
  s_mov_b32 s16, 0x110
  s_mov_b32 s17, 0x140
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 2, v0
  v_mul_lo_u32 v10, v3, 40
  v_mul_lo_u32 v12, v3, 34
  v_and_b32_e32 v6, 3, v0
  v_lshlrev_b32_e32 v6, 3, v6
  v_add_nc_u32_e32 v11, 8, v6
  v_add_nc_u32_e32 v11, v10, v11
  v_add_nc_u32_e32 v13, 2, v6
  v_add_nc_u32_e32 v13, v12, v13
.LK_loop:
  global_load_b32 v14, v10, s[10:11]
  global_load_b64 v[16:17], v11, s[10:11]
  global_load_u16 v15, v12, s[6:7]
  global_load_b64 v[18:19], v13, s[6:7]
  global_load_u16 v23, v12, s[8:9]
  global_load_b64 v[20:21], v13, s[8:9]
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v22, v18, v16, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v22, v19, v17, v22 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_f16_e32 v15, v15
  v_mul_f32_e32 v15, v15, v14
  v_fmac_f32_e32 v1, v15, v22
  v_dot4_i32_iu8 v22, v20, v16, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v22, v21, v17, v22 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_f16_e32 v23, v23
  v_mul_f32_e32 v23, v23, v14
  v_fmac_f32_e32 v2, v23, v22
  s_add_co_u32 s6, s6, s16
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s8, s8, s16
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s10, s10, s17
  s_add_co_ci_u32 s11, s11, 0
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc1 .LK_loop
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v7, 64
  ds_bpermute_b32 v8, v7, v1
  ds_bpermute_b32 v9, v7, v2
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v3, 0xbfb8aa3b, v1
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v3, 1.0, v3
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v1, v1, v3
  v_mul_f32_e32 v1, v1, v2
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  v_mov_b32_e32 v6, 0
  global_store_b32 v6, v1, s[4:5]
.LK_end:
  s_endpgm
.Lk_shexp_gu_q8_end:
.size k_shexp_gu_q8, .Lk_shexp_gu_q8_end-k_shexp_gu_q8

.rodata
.p2align 6
.amdhsa_kernel k_shexp_gu_q8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 24
    .amdhsa_next_free_sgpr 24
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
