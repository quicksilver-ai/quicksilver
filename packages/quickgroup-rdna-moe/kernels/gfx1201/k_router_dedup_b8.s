// SPDX-License-Identifier: Apache-2.0 AND MIT
// Lifted verbatim from ROCm/plasm 63fd4bb (gfx1201 k_router_dedup_b8)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_router_dedup_b8
.p2align 8
.type k_router_dedup_b8,@function
k_router_dedup_b8:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[24:27], s[0:1], 0x20
  s_load_b32 s28, s[0:1], 0x30
  s_wait_kmcnt 0x0
  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s2, v1
  v_and_b32_e32 v19, 31, v0
  v_lshlrev_b32_e32 v1, 2, v19
  s_cmp_lt_u32 s2, s28
  s_cbranch_scc0 .L_0484
  s_lshl_b32 s12, s2, 5
  s_add_co_u32 s4, s4, s12
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s12
  s_add_co_ci_u32 s7, s7, 0
  s_lshl_b32 s13, s2, 10
  s_add_co_u32 s8, s8, s13
  s_add_co_ci_u32 s9, s9, 0
  global_load_b32 v2, v1, s[8:9]
  global_load_b32 v3, v1, s[8:9] offset:128
  global_load_b32 v4, v1, s[8:9] offset:256
  global_load_b32 v5, v1, s[8:9] offset:384
  global_load_b32 v6, v1, s[8:9] offset:512
  global_load_b32 v7, v1, s[8:9] offset:640
  global_load_b32 v8, v1, s[8:9] offset:768
  global_load_b32 v9, v1, s[8:9] offset:896
  s_wait_loadcnt 0x0
  v_max_num_f32_e32 v10, v2, v3
  v_max_num_f32_e32 v11, v4, v5
  v_max_num_f32_e32 v12, v6, v7
  v_max_num_f32_e32 v13, v8, v9
  v_max_num_f32_e32 v10, v10, v11
  v_max_num_f32_e32 v12, v12, v13
  v_max_num_f32_e32 v10, v10, v12
  v_xor_b32_e32 v16, 16, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v13
  v_xor_b32_e32 v16, 8, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v13
  v_xor_b32_e32 v16, 4, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v13
  v_xor_b32_e32 v16, 2, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v13
  v_xor_b32_e32 v16, 1, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v10, v10, v13
  v_mov_b32_e32 v11, 0
  v_sub_f32_e32 v2, v2, v10
  v_mul_f32_e32 v2, 0x3fb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v11, v11, v2
  v_sub_f32_e32 v3, v3, v10
  v_mul_f32_e32 v3, 0x3fb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v11, v11, v3
  v_sub_f32_e32 v4, v4, v10
  v_mul_f32_e32 v4, 0x3fb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v11, v11, v4
  v_sub_f32_e32 v5, v5, v10
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v11, v11, v5
  v_sub_f32_e32 v6, v6, v10
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v11, v11, v6
  v_sub_f32_e32 v7, v7, v10
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v11, v11, v7
  v_sub_f32_e32 v8, v8, v10
  v_mul_f32_e32 v8, 0x3fb8aa3b, v8
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v11, v11, v8
  v_sub_f32_e32 v9, v9, v10
  v_mul_f32_e32 v9, 0x3fb8aa3b, v9
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v11, v11, v9
  v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v16, 16, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v11
  s_wait_dscnt 0x0
  v_add_f32_e32 v11, v11, v13
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v2, v2, v11
  v_mul_f32_e32 v3, v3, v11
  v_mul_f32_e32 v4, v4, v11
  v_mul_f32_e32 v5, v5, v11
  v_mul_f32_e32 v6, v6, v11
  v_mul_f32_e32 v7, v7, v11
  v_mul_f32_e32 v8, v8, v11
  v_mul_f32_e32 v9, v9, v11
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v17, -1.0
  s_mov_b32 s14, 0
.L_0258:
  v_mov_b32_e32 v10, v2
  v_mov_b32_e32 v11, v19
  v_mov_b32_e32 v12, v19
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v3, v10
  v_cndmask_b32_e32 v10, v10, v3, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v4, v10
  v_cndmask_b32_e32 v10, v10, v4, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v5, v10
  v_cndmask_b32_e32 v10, v10, v5, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v6, v10
  v_cndmask_b32_e32 v10, v10, v6, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v7, v10
  v_cndmask_b32_e32 v10, v10, v7, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v8, v10
  v_cndmask_b32_e32 v10, v10, v8, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v9, v10
  v_cndmask_b32_e32 v10, v10, v9, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_xor_b32_e32 v16, 16, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  ds_bpermute_b32 v14, v16, v11
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_xor_b32_e32 v16, 8, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  ds_bpermute_b32 v14, v16, v11
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_xor_b32_e32 v16, 4, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  ds_bpermute_b32 v14, v16, v11
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_xor_b32_e32 v16, 2, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  ds_bpermute_b32 v14, v16, v11
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_xor_b32_e32 v16, 1, v19
  v_lshlrev_b32_e32 v16, 2, v16
  ds_bpermute_b32 v13, v16, v10
  ds_bpermute_b32 v14, v16, v11
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_readfirstlane_b32 s16, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v19
  s_and_saveexec_b32 s13, vcc_lo
  s_lshl_b32 s15, s14, 2
  v_mov_b32_e32 v18, s15
  global_store_b32 v18, v11, s[4:5]
  global_store_b32 v18, v10, s[6:7]
  s_add_co_u32 s15, s12, s15
  v_mov_b32_e32 v18, s15
  ds_store_b32 v18, v11
  v_add_f32_e32 v15, v15, v10
  s_mov_b32 exec_lo, s13
  v_mov_b32_e32 v12, v19
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v2, v2, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v3, v3, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v4, v4, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v5, v5, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v6, v6, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v7, v7, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v8, v8, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo
  s_add_co_u32 s14, s14, 1
  s_cmp_lt_u32 s14, 8
  s_cbranch_scc1 .L_0258
  v_readfirstlane_b32 s16, v15
  s_wait_storecnt 0x0
  v_cmp_gt_u32_e32 vcc_lo, 8, v19
  s_and_saveexec_b32 s13, vcc_lo
  global_load_b32 v11, v1, s[6:7]
  v_rcp_f32_e32 v10, s16
  s_wait_loadcnt 0x0
  v_mul_f32_e32 v11, v11, v10
  global_store_b32 v1, v11, s[6:7]
  s_mov_b32 exec_lo, s13
.L_0484:
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc0 .L_1678
  v_mov_b32_e32 v2, -1
  v_mov_b32_e32 v3, -1
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_mov_b32 s13, 0
  s_mov_b32 s14, 0
.L_04b8:
  s_lshl_b32 s15, s14, 5
  v_mov_b32_e32 v18, s15
  ds_load_b32 v10, v18
  ds_load_b32 v11, v18 offset:4
  ds_load_b32 v12, v18 offset:8
  ds_load_b32 v13, v18 offset:12
  ds_load_b32 v14, v18 offset:16
  ds_load_b32 v15, v18 offset:20
  ds_load_b32 v16, v18 offset:24
  ds_load_b32 v17, v18 offset:28
  s_lshl_b32 s22, 1, s14
  s_lshl_b32 s23, s14, 2
  s_wait_dscnt 0x0
  v_readfirstlane_b32 s32, v10
  v_readfirstlane_b32 s33, v11
  v_readfirstlane_b32 s34, v12
  v_readfirstlane_b32 s35, v13
  v_readfirstlane_b32 s36, v14
  v_readfirstlane_b32 s37, v15
  v_readfirstlane_b32 s38, v16
  v_readfirstlane_b32 s39, v17
  s_lshl_b32 s21, 0, s23
  v_cmp_eq_u32_e32 vcc_lo, s32, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0550
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_05c0
.L_0550:
  v_cmp_eq_u32_e32 vcc_lo, s32, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0570
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_05c0
.L_0570:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_059c
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s32
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_05c0
.L_059c:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s32
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_05c0:
  s_lshl_b32 s21, 1, s23
  v_cmp_eq_u32_e32 vcc_lo, s33, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_05e4
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_0654
.L_05e4:
  v_cmp_eq_u32_e32 vcc_lo, s33, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0604
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_0654
.L_0604:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_0630
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s33
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_0654
.L_0630:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s33
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_0654:
  s_lshl_b32 s21, 2, s23
  v_cmp_eq_u32_e32 vcc_lo, s34, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0678
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_06e8
.L_0678:
  v_cmp_eq_u32_e32 vcc_lo, s34, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0698
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_06e8
.L_0698:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_06c4
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s34
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_06e8
.L_06c4:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s34
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_06e8:
  s_lshl_b32 s21, 3, s23
  v_cmp_eq_u32_e32 vcc_lo, s35, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_070c
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_077c
.L_070c:
  v_cmp_eq_u32_e32 vcc_lo, s35, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_072c
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_077c
.L_072c:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_0758
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s35
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_077c
.L_0758:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s35
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_077c:
  s_lshl_b32 s21, 4, s23
  v_cmp_eq_u32_e32 vcc_lo, s36, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_07a0
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_0810
.L_07a0:
  v_cmp_eq_u32_e32 vcc_lo, s36, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_07c0
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_0810
.L_07c0:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_07ec
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s36
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_0810
.L_07ec:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s36
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_0810:
  s_lshl_b32 s21, 5, s23
  v_cmp_eq_u32_e32 vcc_lo, s37, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0834
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_08a4
.L_0834:
  v_cmp_eq_u32_e32 vcc_lo, s37, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_0854
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_08a4
.L_0854:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_0880
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s37
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_08a4
.L_0880:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s37
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_08a4:
  s_lshl_b32 s21, 6, s23
  v_cmp_eq_u32_e32 vcc_lo, s38, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_08c8
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_0938
.L_08c8:
  v_cmp_eq_u32_e32 vcc_lo, s38, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_08e8
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_0938
.L_08e8:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_0914
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s38
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_0938
.L_0914:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s38
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_0938:
  s_lshl_b32 s21, 7, s23
  v_cmp_eq_u32_e32 vcc_lo, s39, v2
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_095c
  v_or_b32_e32 v8, s22, v4
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_or_b32_e32 v8, s21, v6
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_branch .L_09cc
.L_095c:
  v_cmp_eq_u32_e32 vcc_lo, s39, v3
  s_cmp_eq_u32 vcc_lo, 0
  s_cbranch_scc1 .L_097c
  v_or_b32_e32 v8, s22, v5
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_or_b32_e32 v8, s21, v7
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_branch .L_09cc
.L_097c:
  s_cmp_lt_u32 s13, 32
  s_cbranch_scc0 .L_09a8
  v_cmp_eq_u32_e32 vcc_lo, s13, v0
  v_mov_b32_e32 v8, s39
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v4, v4, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v6, v6, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
  s_branch .L_09cc
.L_09a8:
  s_and_b32 s17, s13, 31
  v_cmp_eq_u32_e32 vcc_lo, s17, v0
  v_mov_b32_e32 v8, s39
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_mov_b32_e32 v8, s22
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_mov_b32_e32 v8, s21
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  s_add_co_u32 s13, s13, 1
.L_09cc:
  s_add_co_u32 s14, s14, 1
  s_cmp_lt_u32 s14, s28
  s_cbranch_scc1 .L_04b8
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0x99999999
  s_mov_b32 s18, 0x66666666
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 2, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xc3c3c3c3
  s_mov_b32 s18, 0x3c3c3c3c
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xa5a5a5a5
  s_mov_b32 s18, 0x5a5a5a5a
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 4, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xf00ff00f
  s_mov_b32 s18, 0xff00ff0
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 2, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xcc33cc33
  s_mov_b32 s18, 0x33cc33cc
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xaa55aa55
  s_mov_b32 s18, 0x55aa55aa
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 8, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xff0000ff
  s_mov_b32 s18, 0xffff00
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 4, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xf0f00f0f
  s_mov_b32 s18, 0xf0ff0f0
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 2, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xcccc3333
  s_mov_b32 s18, 0x3333cccc
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xaaaa5555
  s_mov_b32 s18, 0x5555aaaa
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 16, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xffff
  s_mov_b32 s18, 0xffff0000
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s18
  s_and_b32 s16, s16, s17
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 8, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xff00ff
  s_mov_b32 s18, 0xff00ff00
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s18
  s_and_b32 s16, s16, s17
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 4, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xf0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s18
  s_and_b32 s16, s16, s17
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 2, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s18
  s_and_b32 s16, s16, s17
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s18
  s_and_b32 s16, s16, s17
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v3, v2
  v_cndmask_b32_e32 v8, v2, v3, vcc_lo
  v_cndmask_b32_e32 v3, v3, v2, vcc_lo
  v_mov_b32_e32 v2, v8
  v_cndmask_b32_e32 v8, v4, v5, vcc_lo
  v_cndmask_b32_e32 v5, v5, v4, vcc_lo
  v_mov_b32_e32 v4, v8
  v_cndmask_b32_e32 v8, v6, v7, vcc_lo
  v_cndmask_b32_e32 v7, v7, v6, vcc_lo
  v_mov_b32_e32 v6, v8
  v_xor_b32_e32 v14, 16, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xffff
  s_mov_b32 s18, 0xffff0000
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 8, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xff00ff
  s_mov_b32 s18, 0xff00ff00
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 4, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0xf0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 2, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  v_xor_b32_e32 v14, 1, v0
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v8, v14, v2
  ds_bpermute_b32 v9, v14, v4
  ds_bpermute_b32 v10, v14, v6
  ds_bpermute_b32 v11, v14, v3
  ds_bpermute_b32 v12, v14, v5
  ds_bpermute_b32 v13, v14, v7
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  s_wait_dscnt 0x0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s15, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, v11, v3
  s_mov_b32 s16, vcc_lo
  s_and_b32 s15, s15, s17
  s_and_b32 s16, s16, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v11, vcc_lo
  v_cndmask_b32_e32 v5, v5, v12, vcc_lo
  v_cndmask_b32_e32 v7, v7, v13, vcc_lo
  global_store_b32 v1, v2, s[10:11]
  global_store_b32 v1, v4, s[24:25]
  global_store_b32 v1, v6, s[26:27]
  global_store_b32 v1, v3, s[10:11] offset:128
  global_store_b32 v1, v5, s[24:25] offset:128
  global_store_b32 v1, v7, s[26:27] offset:128
.L_1678:
  s_endpgm
.Lk_router_dedup_b8_end:
.size k_router_dedup_b8, .Lk_router_dedup_b8_end-k_router_dedup_b8
.rodata
.p2align 6
.amdhsa_kernel k_router_dedup_b8
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_kernarg_size 56
  .amdhsa_group_segment_fixed_size 256
  .amdhsa_wavefront_size32 1
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 24
  .amdhsa_next_free_sgpr 104
.end_amdhsa_kernel
