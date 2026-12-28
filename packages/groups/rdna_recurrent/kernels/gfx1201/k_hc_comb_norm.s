// SPDX-License-Identifier: Apache-2.0 AND MIT
// Lifted verbatim from ROCm/plasm 63fd4bb (gfx1201 k_hc_comb_norm)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_hc_comb_norm
.p2align 8
.type k_hc_comb_norm,@function
k_hc_comb_norm:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshr_b32 s20, s2, 2
  s_and_b32 s21, s2, 3
  s_lshl_b32 s22, s2, 13
  s_add_co_u32 s4, s4, s22
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s16, s16, s22
  s_add_co_ci_u32 s17, s17, 0
  s_mov_b32 s22, 0xa00
  s_mul_i32 s22, s2, s22
  s_add_co_u32 s18, s18, s22
  s_add_co_ci_u32 s19, s19, 0
  s_lshl_b32 s22, s21, 13
  s_add_co_u32 s14, s14, s22
  s_add_co_ci_u32 s15, s15, 0
  s_lshl_b32 s22, s20, 13
  s_add_co_u32 s6, s6, s22
  s_add_co_ci_u32 s7, s7, 0
  s_lshl_b32 s22, s20, 11
  s_lshl_b32 s23, s21, 2
  s_add_co_u32 s22, s22, s23
  s_add_co_u32 s8, s8, s22
  s_add_co_ci_u32 s9, s9, 0
  s_load_b32 s23, s[8:9], 0x0
  s_or_b32 s30, s10, s11
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .L_00a8
  s_lshl_b32 s22, s20, 13
  s_add_co_u32 s10, s10, s22
  s_add_co_ci_u32 s11, s11, 0
  s_lshl_b32 s22, s20, 4
  s_add_co_u32 s12, s12, s22
  s_add_co_ci_u32 s13, s13, 0
  s_load_b32 s31, s[12:13], 0x0
.L_00a8:
  s_wait_kmcnt 0x0
  v_mov_b32_e32 v3, s23
  v_mul_f32_e32 v3, 0x3e800000, v3
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v3, 1.0, v3
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v3, 2.0, v3
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .L_00f0
  v_mov_b32_e32 v4, s31
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v4, v4
.L_00f0:
  v_lshlrev_b32_e32 v1, 2, v0
  v_mov_b32_e32 v2, 0
  global_load_b32 v24, v1, s[4:5]
  global_load_b32 v25, v1, s[4:5] offset:1024
  global_load_b32 v26, v1, s[4:5] offset:2048
  global_load_b32 v27, v1, s[4:5] offset:3072
  global_load_b32 v28, v1, s[4:5] offset:4096
  global_load_b32 v29, v1, s[4:5] offset:5120
  global_load_b32 v30, v1, s[4:5] offset:6144
  global_load_b32 v31, v1, s[4:5] offset:7168
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .L_02ec
  global_load_b32 v8, v1, s[6:7]
  global_load_b32 v9, v1, s[6:7] offset:1024
  global_load_b32 v10, v1, s[6:7] offset:2048
  global_load_b32 v11, v1, s[6:7] offset:3072
  global_load_b32 v12, v1, s[10:11]
  global_load_b32 v13, v1, s[10:11] offset:1024
  global_load_b32 v14, v1, s[10:11] offset:2048
  global_load_b32 v15, v1, s[10:11] offset:3072
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v8, v12, v4
  v_fmac_f32_e32 v24, v8, v3
  global_store_b32 v1, v24, s[4:5]
  v_fmac_f32_e32 v2, v24, v24
  v_fmac_f32_e32 v9, v13, v4
  v_fmac_f32_e32 v25, v9, v3
  global_store_b32 v1, v25, s[4:5] offset:1024
  v_fmac_f32_e32 v2, v25, v25
  v_fmac_f32_e32 v10, v14, v4
  v_fmac_f32_e32 v26, v10, v3
  global_store_b32 v1, v26, s[4:5] offset:2048
  v_fmac_f32_e32 v2, v26, v26
  v_fmac_f32_e32 v11, v15, v4
  v_fmac_f32_e32 v27, v11, v3
  global_store_b32 v1, v27, s[4:5] offset:3072
  v_fmac_f32_e32 v2, v27, v27
  global_load_b32 v8, v1, s[6:7] offset:4096
  global_load_b32 v9, v1, s[6:7] offset:5120
  global_load_b32 v10, v1, s[6:7] offset:6144
  global_load_b32 v11, v1, s[6:7] offset:7168
  global_load_b32 v12, v1, s[10:11] offset:4096
  global_load_b32 v13, v1, s[10:11] offset:5120
  global_load_b32 v14, v1, s[10:11] offset:6144
  global_load_b32 v15, v1, s[10:11] offset:7168
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v8, v12, v4
  v_fmac_f32_e32 v28, v8, v3
  global_store_b32 v1, v28, s[4:5] offset:4096
  v_fmac_f32_e32 v2, v28, v28
  v_fmac_f32_e32 v9, v13, v4
  v_fmac_f32_e32 v29, v9, v3
  global_store_b32 v1, v29, s[4:5] offset:5120
  v_fmac_f32_e32 v2, v29, v29
  v_fmac_f32_e32 v10, v14, v4
  v_fmac_f32_e32 v30, v10, v3
  global_store_b32 v1, v30, s[4:5] offset:6144
  v_fmac_f32_e32 v2, v30, v30
  v_fmac_f32_e32 v11, v15, v4
  v_fmac_f32_e32 v31, v11, v3
  global_store_b32 v1, v31, s[4:5] offset:7168
  v_fmac_f32_e32 v2, v31, v31
  s_branch .L_03f0
.L_02ec:
  global_load_b32 v8, v1, s[6:7]
  global_load_b32 v9, v1, s[6:7] offset:1024
  global_load_b32 v10, v1, s[6:7] offset:2048
  global_load_b32 v11, v1, s[6:7] offset:3072
  global_load_b32 v12, v1, s[6:7] offset:4096
  global_load_b32 v13, v1, s[6:7] offset:5120
  global_load_b32 v14, v1, s[6:7] offset:6144
  global_load_b32 v15, v1, s[6:7] offset:7168
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v24, v8, v3
  global_store_b32 v1, v24, s[4:5]
  v_fmac_f32_e32 v2, v24, v24
  v_fmac_f32_e32 v25, v9, v3
  global_store_b32 v1, v25, s[4:5] offset:1024
  v_fmac_f32_e32 v2, v25, v25
  v_fmac_f32_e32 v26, v10, v3
  global_store_b32 v1, v26, s[4:5] offset:2048
  v_fmac_f32_e32 v2, v26, v26
  v_fmac_f32_e32 v27, v11, v3
  global_store_b32 v1, v27, s[4:5] offset:3072
  v_fmac_f32_e32 v2, v27, v27
  v_fmac_f32_e32 v28, v12, v3
  global_store_b32 v1, v28, s[4:5] offset:4096
  v_fmac_f32_e32 v2, v28, v28
  v_fmac_f32_e32 v29, v13, v3
  global_store_b32 v1, v29, s[4:5] offset:5120
  v_fmac_f32_e32 v2, v29, v29
  v_fmac_f32_e32 v30, v14, v3
  global_store_b32 v1, v30, s[4:5] offset:6144
  v_fmac_f32_e32 v2, v30, v30
  v_fmac_f32_e32 v31, v15, v3
  global_store_b32 v1, v31, s[4:5] offset:7168
  v_fmac_f32_e32 v2, v31, v31
.L_03f0:
  global_load_b32 v32, v1, s[14:15]
  global_load_b32 v33, v1, s[14:15] offset:1024
  global_load_b32 v34, v1, s[14:15] offset:2048
  global_load_b32 v35, v1, s[14:15] offset:3072
  global_load_b32 v36, v1, s[14:15] offset:4096
  global_load_b32 v37, v1, s[14:15] offset:5120
  global_load_b32 v38, v1, s[14:15] offset:6144
  global_load_b32 v39, v1, s[14:15] offset:7168
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 64
  ds_bpermute_b32 v7, v6, v2
  s_wait_dscnt 0x0
  v_add_f32_e32 v2, v2, v7
  v_and_b32_e32 v6, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v6
  s_and_saveexec_b32 s23, vcc_lo
  v_lshrrev_b32_e32 v6, 5, v0
  v_lshlrev_b32_e32 v6, 2, v6
  ds_store_b32 v6, v2
  s_wait_dscnt 0x0
  s_mov_b32 exec_lo, s23
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_and_b32_e32 v6, 7, v0
  v_lshlrev_b32_e32 v6, 2, v6
  ds_load_b32 v7, v6
  s_wait_dscnt 0x0
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v6, 0
  ds_bpermute_b32 v7, v6, v7
  s_wait_loadcnt_dscnt 0x0
  v_mul_f32_e32 v7, 0x3a000000, v7
  v_add_f32_e32 v7, 0x358637bd, v7
  v_rsq_f32_e32 v7, v7
  v_mul_f32_e32 v5, v24, v32
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17]
  v_mov_b32_e32 v6, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v25, v33
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:1024
  s_mov_b32 s22, 0x100
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v26, v34
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:2048
  s_mov_b32 s22, 0x200
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v27, v35
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:3072
  s_mov_b32 s22, 0x300
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v28, v36
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:4096
  s_mov_b32 s22, 0x400
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v29, v37
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:5120
  s_mov_b32 s22, 0x500
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v30, v38
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:6144
  s_mov_b32 s22, 0x600
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  v_mul_f32_e32 v5, v31, v39
  v_mul_f32_e32 v5, v5, v7
  global_store_b32 v1, v5, s[16:17] offset:7168
  s_mov_b32 s22, 0x700
  v_add_nc_u32_e32 v6, s22, v0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v6
  v_readfirstlane_b32 s26, v9
  s_mul_i32 s26, s26, 40
  s_add_co_u32 s24, s18, s26
  s_add_co_ci_u32 s25, s19, 0
  s_mov_b32 s26, 0x7fffffff
  v_and_b32_e32 v9, s26, v5
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 8, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 4, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 2, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_xor_b32_e32 v10, 1, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v11, v10, v9
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v9, v9, v11
  v_mul_f32_e32 v12, 0x3c010204, v9
  v_rcp_f32_e32 v10, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_mul_f32_e32 v11, v5, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s26, 0x42fe0000
  s_mov_b32 s27, 0xc2fe0000
  v_min_num_f32_e32 v11, s26, v11
  v_max_num_f32_e32 v11, s27, v11
  v_cvt_i32_f32_e32 v13, v11
  v_mov_b32_e32 v14, v11
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v10, 16, v8
  v_lshlrev_b32_e32 v10, 2, v10
  ds_bpermute_b32 v15, v10, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v14, v14, v15
  v_mul_f32_e32 v14, v12, v14
  s_mov_b32 s26, 0xff
  v_and_b32_e32 v13, s26, v13
  v_lshlrev_b32_e32 v10, 4, v8
  v_add_nc_u32_e32 v11, 4, v10
  v_add_nc_u32_e32 v15, 8, v10
  v_add_nc_u32_e32 v9, 12, v10
  ds_bpermute_b32 v16, v10, v13
  ds_bpermute_b32 v17, v11, v13
  ds_bpermute_b32 v18, v15, v13
  ds_bpermute_b32 v19, v9, v13
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v16, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v16, v16, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v16, v16, v19
  v_lshlrev_b32_e32 v10, 2, v8
  v_cmp_gt_u32_e32 vcc_lo, 8, v8
  s_and_saveexec_b32 s28, vcc_lo
  global_store_b32 v10, v16, s[24:25] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s29, vcc_lo
  global_store_b32 v10, v12, s[24:25]
  global_store_b32 v10, v14, s[24:25] offset:4
  s_mov_b32 exec_lo, s28
  s_endpgm
.Lk_hc_comb_norm_end:
.size k_hc_comb_norm, .Lk_hc_comb_norm_end-k_hc_comb_norm
.rodata
.p2align 6
.amdhsa_kernel k_hc_comb_norm
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_kernarg_size 64
  .amdhsa_group_segment_fixed_size 1024
  .amdhsa_wavefront_size32 1
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 40
  .amdhsa_next_free_sgpr 104
.end_amdhsa_kernel
