// SPDX-License-Identifier: Apache-2.0 AND MIT
// Modified from ROCm/plasm 63fd4bb (gfx1201 k_lmhead_q4_0_b4_r128): strict lowest-index-wins tie-break in reduction
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_lmhead_q4_0_b4_r128
.p2align 8
.type k_lmhead_q4_0_b4_r128,@function
k_lmhead_q4_0_b4_r128:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s16, s2, 7
  s_cmp_ge_u32 s16, s12
  s_cbranch_scc1 .L_06f8
  s_sub_co_u32 s17, s12, s16
  s_mov_b32 s18, 0x80
  s_cmp_lt_u32 s17, s18
  s_cbranch_scc1 .L_003c
  s_mov_b32 s17, s18
.L_003c:
  s_mov_b32 s20, 0x480
  s_mul_i32 s21, s16, s20
  s_add_co_u32 s8, s8, s21
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s22, s10, s14
  s_add_co_ci_u32 s23, s11, 0
  s_add_co_u32 s24, s22, s14
  s_add_co_ci_u32 s25, s23, 0
  s_add_co_u32 s26, s24, s14
  s_add_co_ci_u32 s27, s25, 0
  v_mul_lo_u32 v1, v0, 18
  v_lshrrev_b32_e32 v2, 5, v0
  v_lshlrev_b32_e32 v2, 11, v2
  v_mul_lo_u32 v3, v0, 40
  global_load_b64 v[16:17], v3, s[10:11]
  global_load_b128 v[18:21], v3, s[10:11] offset:8
  global_load_b128 v[22:25], v3, s[10:11] offset:24
  global_load_b64 v[26:27], v3, s[22:23]
  global_load_b128 v[28:31], v3, s[22:23] offset:8
  global_load_b128 v[32:35], v3, s[22:23] offset:24
  global_load_b64 v[36:37], v3, s[24:25]
  global_load_b128 v[38:41], v3, s[24:25] offset:8
  global_load_b128 v[42:45], v3, s[24:25] offset:24
  global_load_b64 v[46:47], v3, s[26:27]
  global_load_b128 v[48:51], v3, s[26:27] offset:8
  global_load_b128 v[52:55], v3, s[26:27] offset:24
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
  s_wait_loadcnt 0x0
  v_mul_f32_e32 v17, 0xc1000000, v17
  v_mul_f32_e32 v27, 0xc1000000, v27
  v_mul_f32_e32 v37, 0xc1000000, v37
  v_mul_f32_e32 v47, 0xc1000000, v47
  s_mov_b32 s19, 0xf0f0f0f
  s_mov_b32 s18, 0
  s_mov_b32 s29, 0
.L_015c:
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v3, v3
  v_lshrrev_b32_e32 v8, 4, v4
  v_lshrrev_b32_e32 v9, 4, v5
  v_lshrrev_b32_e32 v10, 4, v6
  v_lshrrev_b32_e32 v11, 4, v7
  v_and_b32_e32 v8, s19, v8
  v_and_b32_e32 v9, s19, v9
  v_and_b32_e32 v10, s19, v10
  v_and_b32_e32 v11, s19, v11
  v_and_b32_e32 v4, s19, v4
  v_and_b32_e32 v5, s19, v5
  v_and_b32_e32 v6, s19, v6
  v_and_b32_e32 v7, s19, v7
  v_dot4_i32_iu8 v12, v4, v18, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v4, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v4, v38, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v4, v48, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v5, v19, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v5, v29, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v5, v39, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v5, v49, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v6, v20, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v6, v30, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v6, v40, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v6, v50, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v7, v21, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v7, v31, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v7, v41, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v7, v51, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v8, v22, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v8, v32, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v8, v42, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v8, v52, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v9, v23, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v9, v33, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v9, v43, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v9, v53, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v10, v24, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v10, v34, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v10, v44, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v10, v54, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v11, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v11, v35, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v11, v45, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v11, v55, v15 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_cvt_f32_i32_e32 v13, v13
  v_cvt_f32_i32_e32 v14, v14
  v_cvt_f32_i32_e32 v15, v15
  v_fma_f32 v12, v12, v16, v17
  v_fma_f32 v13, v13, v26, v27
  v_fma_f32 v14, v14, v36, v37
  v_fma_f32 v15, v15, v46, v47
  v_mul_f32_e32 v12, v3, v12
  v_mul_f32_e32 v13, v3, v13
  v_mul_f32_e32 v14, v3, v14
  v_mul_f32_e32 v15, v3, v15
  s_add_co_u32 s18, s18, 1
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc0 .L_0300
  s_add_co_u32 s8, s8, s20
  s_add_co_ci_u32 s9, s9, 0
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
.L_0300:
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v15, v15, v15 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v13
  ds_bpermute_b32 v10, v8, v14
  ds_bpermute_b32 v11, v8, v15
  ds_bpermute_b32 v8, v8, v12
  s_wait_dscnt 0x0
  v_add_f32_e32 v12, v12, v8
  v_add_f32_e32 v13, v13, v9
  v_add_f32_e32 v14, v14, v10
  v_add_f32_e32 v15, v15, v11
  s_and_saveexec_b32 s28, 1
  v_add_nc_u32_e32 v8, s29, v2
  ds_store_b32 v8, v12
  ds_store_b32 v8, v13 offset:4
  ds_store_b32 v8, v14 offset:8
  ds_store_b32 v8, v15 offset:12
  s_mov_b32 exec_lo, s28
  s_add_co_u32 s29, s29, 16
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .L_015c
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_lshlrev_b32_e32 v3, 4, v0
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:4
  ds_load_b32 v6, v3 offset:8
  ds_load_b32 v7, v3 offset:12
  ds_load_b32 v8, v3 offset:2048
  ds_load_b32 v9, v3 offset:2052
  ds_load_b32 v10, v3 offset:2056
  ds_load_b32 v11, v3 offset:2060
  ds_load_b32 v12, v3 offset:1024
  ds_load_b32 v13, v3 offset:1028
  ds_load_b32 v14, v3 offset:1032
  ds_load_b32 v15, v3 offset:1036
  ds_load_b32 v16, v3 offset:3072
  ds_load_b32 v17, v3 offset:3076
  ds_load_b32 v18, v3 offset:3080
  ds_load_b32 v19, v3 offset:3084
  s_wait_dscnt 0x0
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  v_add_f32_e32 v12, v12, v16
  v_add_f32_e32 v13, v13, v17
  v_add_f32_e32 v14, v14, v18
  v_add_f32_e32 v15, v15, v19
  v_mov_b32_e32 v20, 0xf1000000
  v_cmp_gt_u32_e32 vcc_lo, s17, v0
  v_cndmask_b32_e32 v4, v20, v4, vcc_lo
  v_cndmask_b32_e32 v5, v20, v5, vcc_lo
  v_cndmask_b32_e32 v6, v20, v6, vcc_lo
  v_cndmask_b32_e32 v7, v20, v7, vcc_lo
  v_add_nc_u32_e32 v21, 64, v0
  v_cmp_gt_u32_e32 vcc_lo, s17, v21
  v_cndmask_b32_e32 v12, v20, v12, vcc_lo
  v_cndmask_b32_e32 v13, v20, v13, vcc_lo
  v_cndmask_b32_e32 v14, v20, v14, vcc_lo
  v_cndmask_b32_e32 v15, v20, v15, vcc_lo
  v_add_nc_u32_e32 v26, s16, v0
  v_add_nc_u32_e32 v27, s16, v21
  v_cmp_gt_f32_e32 vcc_lo, v12, v4
  v_cndmask_b32_e32 v4, v4, v12, vcc_lo
  v_cndmask_b32_e32 v22, v26, v27, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v13, v5
  v_cndmask_b32_e32 v5, v5, v13, vcc_lo
  v_cndmask_b32_e32 v23, v26, v27, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v6
  v_cndmask_b32_e32 v6, v6, v14, vcc_lo
  v_cndmask_b32_e32 v24, v26, v27, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v15, v7
  v_cndmask_b32_e32 v7, v7, v15, vcc_lo
  v_cndmask_b32_e32 v25, v26, v27, vcc_lo
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_lshlrev_b32_e32 v3, 2, v0
  ds_store_b32 v3, v4
  ds_store_b32 v3, v22 offset:256
  ds_store_b32 v3, v5 offset:512
  ds_store_b32 v3, v23 offset:768
  ds_store_b32 v3, v6 offset:1024
  ds_store_b32 v3, v24 offset:1280
  ds_store_b32 v3, v7 offset:1536
  ds_store_b32 v3, v25 offset:1792
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_mov_b32 s15, 32
.L_056c:
  v_cmp_gt_u32_e32 vcc_lo, s15, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .L_0638
  v_add_nc_u32_e32 v8, s15, v0
  v_lshlrev_b32_e32 v8, 2, v8
  ds_load_b32 v12, v8
  ds_load_b32 v16, v8 offset:256
  ds_load_b32 v13, v8 offset:512
  ds_load_b32 v17, v8 offset:768
  ds_load_b32 v14, v8 offset:1024
  ds_load_b32 v18, v8 offset:1280
  ds_load_b32 v15, v8 offset:1536
  ds_load_b32 v19, v8 offset:1792
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v12, v4
  v_cmp_eq_f32_e64 s29, v12, v4
  v_cmp_lt_u32_e64 s30, v16, v22
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v4, v4, v12, vcc_lo
  v_cndmask_b32_e32 v22, v22, v16, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v13, v5
  v_cmp_eq_f32_e64 s29, v13, v5
  v_cmp_lt_u32_e64 s30, v17, v23
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v5, v5, v13, vcc_lo
  v_cndmask_b32_e32 v23, v23, v17, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v14, v6
  v_cmp_eq_f32_e64 s29, v14, v6
  v_cmp_lt_u32_e64 s30, v18, v24
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v6, v6, v14, vcc_lo
  v_cndmask_b32_e32 v24, v24, v18, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v15, v7
  v_cmp_eq_f32_e64 s29, v15, v7
  v_cmp_lt_u32_e64 s30, v19, v25
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v7, v7, v15, vcc_lo
  v_cndmask_b32_e32 v25, v25, v19, vcc_lo
  ds_store_b32 v3, v4
  ds_store_b32 v3, v22 offset:256
  ds_store_b32 v3, v5 offset:512
  ds_store_b32 v3, v23 offset:768
  ds_store_b32 v3, v6 offset:1024
  ds_store_b32 v3, v24 offset:1280
  ds_store_b32 v3, v7 offset:1536
  ds_store_b32 v3, v25 offset:1792
  s_wait_dscnt 0x0
.L_0638:
  s_mov_b32 exec_lo, s28
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_lshr_b32 s15, s15, 1
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .L_056c
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .L_06f8
  s_lshl_b32 s30, s13, 2
  s_lshl_b32 s29, s2, 2
  v_mov_b32_e32 v3, s29
  global_store_b32 v3, v4, s[4:5]
  global_store_b32 v3, v22, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v5, s[4:5]
  global_store_b32 v3, v23, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v6, s[4:5]
  global_store_b32 v3, v24, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v7, s[4:5]
  global_store_b32 v3, v25, s[6:7]
.L_06f8:
  s_endpgm
.Lk_lmhead_q4_0_b4_r128_end:
.size k_lmhead_q4_0_b4_r128, .Lk_lmhead_q4_0_b4_r128_end-k_lmhead_q4_0_b4_r128
.rodata
.p2align 6
.amdhsa_kernel k_lmhead_q4_0_b4_r128
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_kernarg_size 48
  .amdhsa_group_segment_fixed_size 4096
  .amdhsa_wavefront_size32 1
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 56
  .amdhsa_next_free_sgpr 104
.end_amdhsa_kernel
