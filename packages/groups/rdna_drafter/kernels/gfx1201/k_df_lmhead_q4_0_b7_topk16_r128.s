// SPDX-License-Identifier: Apache-2.0
// Modified from ROCm/plasm 03a86340 (gfx1201 k_df_lmhead_q4_0_b7_topk16_r128): strict lowest-index-wins tie-break in reduction
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_df_lmhead_q4_0_b7_topk16_r128
.p2align 8
.type k_df_lmhead_q4_0_b7_topk16_r128,@function
k_df_lmhead_q4_0_b7_topk16_r128:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s16, s2, 7
  s_cmp_ge_u32 s16, s12
  s_cbranch_scc1 .LK_000890
  s_sub_co_u32 s17, s12, s16
  s_mov_b32 s18, 0x80
  s_cmp_lt_u32 s17, s18
  s_cbranch_scc1 .LK_00003c
  s_mov_b32 s17, s18
.LK_00003c:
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
  s_add_co_u32 s32, s26, s14
  s_add_co_ci_u32 s33, s27, 0
  s_add_co_u32 s34, s32, s14
  s_add_co_ci_u32 s35, s33, 0
  s_add_co_u32 s36, s34, s14
  s_add_co_ci_u32 s37, s35, 0
  v_mul_lo_u32 v1, v0, 18
  v_lshrrev_b32_e32 v2, 5, v0
  v_lshlrev_b32_e32 v2, 12, v2
  v_mul_lo_u32 v16, v0, 40
  v_mov_b32_e32 v17, 0xc1000000
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
  s_mov_b32 s19, 0xf0f0f0f
  s_mov_b32 s18, 0
  s_mov_b32 s29, 0
.LK_0000c8:
  global_load_b64 v[18:19], v16, s[10:11]
  global_load_b128 v[20:23], v16, s[10:11] offset:8
  global_load_b128 v[24:27], v16, s[10:11] offset:24
  global_load_b64 v[28:29], v16, s[22:23]
  global_load_b128 v[30:33], v16, s[22:23] offset:8
  global_load_b128 v[34:37], v16, s[22:23] offset:24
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
  v_dot4_i32_iu8 v12, v4, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v4, v30, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v5, v21, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v5, v31, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v6, v22, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v6, v32, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v7, v23, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v7, v33, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v8, v24, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v8, v34, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v9, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v9, v35, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v10, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v10, v36, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v11, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v11, v37, v13 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_cvt_f32_i32_e32 v13, v13
  v_mul_f32_e32 v19, v17, v19
  v_mul_f32_e32 v29, v17, v29
  v_fma_f32 v12, v12, v18, v19
  v_fma_f32 v13, v13, v28, v29
  v_mul_f32_e32 v12, v3, v12
  v_mul_f32_e32 v13, v3, v13
  global_load_b64 v[18:19], v16, s[24:25]
  global_load_b128 v[20:23], v16, s[24:25] offset:8
  global_load_b128 v[24:27], v16, s[24:25] offset:24
  global_load_b64 v[28:29], v16, s[26:27]
  global_load_b128 v[30:33], v16, s[26:27] offset:8
  global_load_b128 v[34:37], v16, s[26:27] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v14, v4, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v4, v30, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v5, v21, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v5, v31, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v6, v22, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v6, v32, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v7, v23, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v7, v33, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v8, v24, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v8, v34, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v9, v25, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v9, v35, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v10, v26, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v10, v36, v15 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v11, v27, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v15, v11, v37, v15 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v14, v14
  v_cvt_f32_i32_e32 v15, v15
  v_mul_f32_e32 v19, v17, v19
  v_mul_f32_e32 v29, v17, v29
  v_fma_f32 v14, v14, v18, v19
  v_fma_f32 v15, v15, v28, v29
  v_mul_f32_e32 v14, v3, v14
  v_mul_f32_e32 v15, v3, v15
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
  v_mov_b32_e32 v18, 64
  ds_bpermute_b32 v19, v18, v12
  ds_bpermute_b32 v20, v18, v13
  ds_bpermute_b32 v21, v18, v14
  ds_bpermute_b32 v22, v18, v15
  s_wait_dscnt 0x0
  v_add_f32_e32 v12, v12, v19
  v_add_f32_e32 v13, v13, v20
  v_add_f32_e32 v14, v14, v21
  v_add_f32_e32 v15, v15, v22
  s_and_saveexec_b32 s28, 1
  v_add_nc_u32_e32 v18, s29, v2
  ds_store_b32 v18, v12
  ds_store_b32 v18, v13 offset:4
  ds_store_b32 v18, v14 offset:8
  ds_store_b32 v18, v15 offset:12
  s_mov_b32 exec_lo, s28
  global_load_b64 v[18:19], v16, s[32:33]
  global_load_b128 v[20:23], v16, s[32:33] offset:8
  global_load_b128 v[24:27], v16, s[32:33] offset:24
  global_load_b64 v[28:29], v16, s[34:35]
  global_load_b128 v[30:33], v16, s[34:35] offset:8
  global_load_b128 v[34:37], v16, s[34:35] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v4, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v4, v30, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v5, v21, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v5, v31, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v6, v22, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v6, v32, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v7, v23, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v7, v33, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v8, v24, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v8, v34, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v9, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v9, v35, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v10, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v10, v36, v13 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v11, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v13, v11, v37, v13 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_cvt_f32_i32_e32 v13, v13
  v_mul_f32_e32 v19, v17, v19
  v_mul_f32_e32 v29, v17, v29
  v_fma_f32 v12, v12, v18, v19
  v_fma_f32 v13, v13, v28, v29
  v_mul_f32_e32 v12, v3, v12
  v_mul_f32_e32 v13, v3, v13
  global_load_b64 v[18:19], v16, s[36:37]
  global_load_b128 v[20:23], v16, s[36:37] offset:8
  global_load_b128 v[24:27], v16, s[36:37] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v14, v4, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v5, v21, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v6, v22, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v7, v23, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v8, v24, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v9, v25, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v10, v26, v14 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v14, v11, v27, v14 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v14, v14
  v_mul_f32_e32 v19, v17, v19
  v_fma_f32 v14, v14, v18, v19
  v_mul_f32_e32 v14, v3, v14
  s_add_co_u32 s18, s18, 1
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc0 .LK_000564
  s_add_co_u32 s8, s8, s20
  s_add_co_ci_u32 s9, s9, 0
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
.LK_000564:
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v13, v13, v13 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v18, 64
  ds_bpermute_b32 v19, v18, v12
  ds_bpermute_b32 v20, v18, v13
  ds_bpermute_b32 v21, v18, v14
  s_wait_dscnt 0x0
  v_add_f32_e32 v12, v12, v19
  v_add_f32_e32 v13, v13, v20
  v_add_f32_e32 v14, v14, v21
  s_and_saveexec_b32 s28, 1
  v_add_nc_u32_e32 v18, s29, v2
  ds_store_b32 v18, v12 offset:16
  ds_store_b32 v18, v13 offset:20
  ds_store_b32 v18, v14 offset:24
  s_mov_b32 exec_lo, s28
  s_add_co_u32 s29, s29, 32
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .LK_0000c8
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_mov_b32_e32 v20, 0xf1000000
  v_add_nc_u32_e32 v21, 64, v0
  v_lshlrev_b32_e32 v22, 5, v0
  v_lshrrev_b32_e32 v23, 5, v0
  v_lshlrev_b32_e32 v23, 3, v23
  v_and_b32_e32 v24, 31, v0
  v_lshlrev_b32_e32 v25, 2, v24
  v_lshlrev_b32_e32 v26, 2, v0
  v_mov_b32_e32 v27, 0
  s_lshl_b32 s29, s2, 6
  s_add_co_u32 s4, s4, s29
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s29
  s_add_co_ci_u32 s7, s7, 0
  s_lshl_b32 s30, s13, 6
  s_mov_b32 s20, 0
  s_mov_b32 s21, 0
.LK_000674:
  v_add_nc_u32_e32 v3, s21, v22
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:4096
  ds_load_b32 v6, v3 offset:2048
  ds_load_b32 v7, v3 offset:6144
  s_wait_dscnt 0x0
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_cmp_gt_u32_e32 vcc_lo, s17, v0
  v_cndmask_b32_e32 v4, v20, v4, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s17, v21
  v_cndmask_b32_e32 v6, v20, v6, vcc_lo
  s_mov_b32 s22, 0
.LK_0006b8:
  v_mov_b32_e32 v8, v4
  v_mov_b32_e32 v9, v0
  v_cmp_gt_f32_e32 vcc_lo, v6, v8
  v_cndmask_b32_e32 v8, v8, v6, vcc_lo
  v_cndmask_b32_e32 v9, v9, v21, vcc_lo
  v_xor_b32_e32 v10, 64, v25
  ds_bpermute_b32 v11, v10, v8
  ds_bpermute_b32 v12, v10, v9
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v8
  v_cmp_eq_f32_e64 s38, v11, v8
  v_cmp_lt_u32_e64 s39, v12, v9
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v11, vcc_lo
  v_cndmask_b32_e32 v9, v9, v12, vcc_lo
  v_xor_b32_e32 v10, 32, v25
  ds_bpermute_b32 v11, v10, v8
  ds_bpermute_b32 v12, v10, v9
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v8
  v_cmp_eq_f32_e64 s38, v11, v8
  v_cmp_lt_u32_e64 s39, v12, v9
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v11, vcc_lo
  v_cndmask_b32_e32 v9, v9, v12, vcc_lo
  v_xor_b32_e32 v10, 16, v25
  ds_bpermute_b32 v11, v10, v8
  ds_bpermute_b32 v12, v10, v9
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v8
  v_cmp_eq_f32_e64 s38, v11, v8
  v_cmp_lt_u32_e64 s39, v12, v9
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v11, vcc_lo
  v_cndmask_b32_e32 v9, v9, v12, vcc_lo
  v_xor_b32_e32 v10, 8, v25
  ds_bpermute_b32 v11, v10, v8
  ds_bpermute_b32 v12, v10, v9
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v8
  v_cmp_eq_f32_e64 s38, v11, v8
  v_cmp_lt_u32_e64 s39, v12, v9
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v11, vcc_lo
  v_cndmask_b32_e32 v9, v9, v12, vcc_lo
  v_xor_b32_e32 v10, 4, v25
  ds_bpermute_b32 v11, v10, v8
  ds_bpermute_b32 v12, v10, v9
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v8
  v_cmp_eq_f32_e64 s38, v11, v8
  v_cmp_lt_u32_e64 s39, v12, v9
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v11, vcc_lo
  v_cndmask_b32_e32 v9, v9, v12, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v24
  s_and_saveexec_b32 s28, vcc_lo
  ds_store_b32 v23, v8 offset:8192
  ds_store_b32 v23, v9 offset:8196
  s_mov_b32 exec_lo, s28
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  ds_load_b32 v10, v27 offset:8192
  ds_load_b32 v11, v27 offset:8196
  ds_load_b32 v12, v27 offset:8200
  ds_load_b32 v13, v27 offset:8204
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_gt_f32_e32 vcc_lo, v12, v10
  v_cmp_eq_f32_e64 s38, v12, v10
  v_cmp_lt_u32_e64 s39, v13, v11
  s_and_b32 s38, s38, s39
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s38
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v10, v10, v12, vcc_lo
  v_cndmask_b32_e32 v11, v11, v13, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, v11, v0
  v_cndmask_b32_e32 v4, v4, v20, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, v11, v21
  v_cndmask_b32_e32 v6, v6, v20, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_mov_b32_e32 v14, s22
  v_add_nc_u32_e32 v15, s16, v11
  ds_store_b32 v14, v10 offset:8256
  ds_store_b32 v14, v15 offset:8320
  s_mov_b32 exec_lo, s28
  s_add_co_u32 s22, s22, 4
  s_cmp_lt_u32 s22, 64
  s_cbranch_scc1 .LK_0006b8
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_000864
  ds_load_b32 v10, v26 offset:8256
  ds_load_b32 v11, v26 offset:8320
  s_wait_dscnt 0x0
  global_store_b32 v26, v10, s[4:5]
  global_store_b32 v26, v11, s[6:7]
.LK_000864:
  s_mov_b32 exec_lo, s28
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s21, s21, 4
  s_add_co_u32 s20, s20, 1
  s_cmp_lt_u32 s20, 7
  s_cbranch_scc1 .LK_000674
.LK_000890:
  s_endpgm
.Lk_df_lmhead_q4_0_b7_topk16_r128_end:
.size k_df_lmhead_q4_0_b7_topk16_r128, .Lk_df_lmhead_q4_0_b7_topk16_r128_end-k_df_lmhead_q4_0_b7_topk16_r128

.rodata
.p2align 6
.amdhsa_kernel k_df_lmhead_q4_0_b7_topk16_r128
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 8448
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 40
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
