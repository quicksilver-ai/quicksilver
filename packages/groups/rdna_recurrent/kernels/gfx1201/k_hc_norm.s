// SPDX-License-Identifier: Apache-2.0 AND MIT
// Lifted verbatim from ROCm/plasm 63fd4bb (gfx1201 k_hc_norm)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_hc_norm
.p2align 8
.type k_hc_norm,@function
k_hc_norm:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[16:17], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s12, s10, 2
  s_mul_i32 s19, s2, s12
  s_add_co_u32 s4, s4, s19
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s19
  s_add_co_ci_u32 s7, s7, 0
  s_and_b32 s19, s2, 3
  s_mul_i32 s19, s19, s12
  s_add_co_u32 s8, s8, s19
  s_add_co_ci_u32 s9, s9, 0
  s_or_b32 s18, s16, s17
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .L_0060
  s_lshr_b32 s12, s10, 5
  s_mul_i32 s12, s12, 40
  s_mul_i32 s12, s2, s12
  s_add_co_u32 s16, s16, s12
  s_add_co_ci_u32 s17, s17, 0
.L_0060:
  s_mov_b32 s13, 0x100
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
.L_0070:
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .L_00a0
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[6:7]
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v1, v4, v4
  v_add_nc_u32_e32 v2, s13, v2
  s_mov_b32 exec_lo, s14
  s_branch .L_0070
.L_00a0:
  s_mov_b32 exec_lo, s14
  v_lshlrev_b32_e32 v5, 2, v0
  ds_store_b32 v5, v1
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_mov_b32 s15, 0x80
.L_00c4:
  v_cmp_gt_u32_e32 vcc_lo, s15, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .L_00f4
  v_add_nc_u32_e32 v6, s15, v0
  v_lshlrev_b32_e32 v6, 2, v6
  ds_load_b32 v7, v6
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_wait_dscnt 0x0
.L_00f4:
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_lshr_b32 s15, s15, 1
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .L_00c4
  v_mov_b32_e32 v6, 0
  ds_load_b32 v7, v6
  s_wait_dscnt 0x0
  v_cvt_f32_u32_e32 v8, s10
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v7, v7, v8
  v_add_f32_e32 v7, s11, v7
  v_rsq_f32_e32 v7, v7
  v_mov_b32_e32 v2, v0
.L_0134:
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .L_0338
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[6:7]
  global_load_b32 v8, v3, s[8:9]
  s_wait_loadcnt 0x0
  v_mul_f32_e32 v4, v4, v7
  v_mul_f32_e32 v4, v4, v8
  global_store_b32 v3, v4, s[4:5]
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .L_032c
  v_and_b32_e32 v9, 31, v0
  v_lshrrev_b32_e32 v10, 5, v2
  v_readfirstlane_b32 s22, v10
  s_mul_i32 s22, s22, 40
  s_add_co_u32 s20, s16, s22
  s_add_co_ci_u32 s21, s17, 0
  s_mov_b32 s22, 0x7fffffff
  v_and_b32_e32 v10, s22, v4
  v_xor_b32_e32 v11, 16, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v12, v11, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v12
  v_xor_b32_e32 v11, 8, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v12, v11, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v12
  v_xor_b32_e32 v11, 4, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v12, v11, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v12
  v_xor_b32_e32 v11, 2, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v12, v11, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v12
  v_xor_b32_e32 v11, 1, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v12, v11, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v12
  v_mul_f32_e32 v13, 0x3c010204, v10
  v_rcp_f32_e32 v11, v10
  v_mul_f32_e32 v11, 0x42fe0000, v11
  v_cmp_lt_f32_e32 vcc_lo, 0, v10
  v_cndmask_b32_e32 v11, 0, v11, vcc_lo
  v_mul_f32_e32 v12, v4, v11
  v_rndne_f32_e32 v12, v12
  s_mov_b32 s22, 0x42fe0000
  s_mov_b32 s23, 0xc2fe0000
  v_min_num_f32_e32 v12, s22, v12
  v_max_num_f32_e32 v12, s23, v12
  v_cvt_i32_f32_e32 v14, v12
  v_mov_b32_e32 v15, v12
  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v11, 16, v9
  v_lshlrev_b32_e32 v11, 2, v11
  ds_bpermute_b32 v16, v11, v15
  s_wait_dscnt 0x0
  v_add_f32_e32 v15, v15, v16
  v_mul_f32_e32 v15, v13, v15
  s_mov_b32 s22, 0xff
  v_and_b32_e32 v14, s22, v14
  v_lshlrev_b32_e32 v11, 4, v9
  v_add_nc_u32_e32 v12, 4, v11
  v_add_nc_u32_e32 v16, 8, v11
  v_add_nc_u32_e32 v10, 12, v11
  ds_bpermute_b32 v17, v11, v14
  ds_bpermute_b32 v18, v12, v14
  ds_bpermute_b32 v19, v16, v14
  ds_bpermute_b32 v20, v10, v14
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v18, 8, v18
  v_or_b32_e32 v17, v17, v18
  v_lshlrev_b32_e32 v19, 16, v19
  v_or_b32_e32 v17, v17, v19
  v_lshlrev_b32_e32 v20, 24, v20
  v_or_b32_e32 v17, v17, v20
  v_lshlrev_b32_e32 v11, 2, v9
  v_cmp_gt_u32_e32 vcc_lo, 8, v9
  s_and_saveexec_b32 s24, vcc_lo
  global_store_b32 v11, v17, s[20:21] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v9
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b32 v11, v13, s[20:21]
  global_store_b32 v11, v15, s[20:21] offset:4
  s_mov_b32 exec_lo, s24
.L_032c:
  v_add_nc_u32_e32 v2, s13, v2
  s_mov_b32 exec_lo, s14
  s_branch .L_0134
.L_0338:
  s_mov_b32 exec_lo, s14
  s_endpgm
.Lk_hc_norm_end:
.size k_hc_norm, .Lk_hc_norm_end-k_hc_norm
.rodata
.p2align 6
.amdhsa_kernel k_hc_norm
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_kernarg_size 40
  .amdhsa_group_segment_fixed_size 1024
  .amdhsa_wavefront_size32 1
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 24
  .amdhsa_next_free_sgpr 104
.end_amdhsa_kernel
