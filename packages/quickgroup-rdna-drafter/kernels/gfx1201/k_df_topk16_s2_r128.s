// SPDX-License-Identifier: Apache-2.0
// Modified from ROCm/plasm 03a86340 (gfx1201 k_df_topk16_s2_r128): strict lowest-index-wins tie-break in reduction
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_df_topk16_s2_r128
.p2align 8
.type k_df_topk16_s2_r128,@function
k_df_topk16_s2_r128:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s14, s2, 6
  s_add_co_u32 s4, s4, s14
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s14
  s_add_co_ci_u32 s7, s7, 0
  s_lshl_b32 s14, s12, 2
  s_mul_i32 s15, s2, s14
  s_add_co_u32 s8, s8, s15
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s10, s10, s15
  s_add_co_ci_u32 s11, s11, 0
  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_mov_b32_e32 v20, 0xf1000000
  v_and_b32_e32 v21, 31, v0
  v_lshlrev_b32_e32 v22, 2, v21
  v_lshrrev_b32_e32 v23, 5, v0
  v_lshlrev_b32_e32 v23, 2, v23
  v_mov_b32_e32 v24, 0
  s_mov_b32 s16, 0
  s_mov_b32 s17, 0x100
  s_mov_b32 s24, 0x400
.LK_000084:
  v_mov_b32_e32 v1, v20
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, v0
  s_mov_b32 s18, 0
  v_mov_b32_e32 v7, v16
  s_mov_b32 s19, 0
.LK_00009c:
  s_add_co_u32 s23, s18, s24
  s_cmp_lt_u32 s12, s23
  s_cbranch_scc1 .LK_000174
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v27, v4, s[8:9]
  global_load_b32 v28, v4, s[8:9] offset:1024
  global_load_b32 v29, v4, s[8:9] offset:2048
  global_load_b32 v30, v4, s[8:9] offset:3072
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v27, v27, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v1
  v_cndmask_b32_e32 v1, v1, v27, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v28, v28, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v1
  v_cndmask_b32_e32 v1, v1, v28, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v29, v29, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v1
  v_cndmask_b32_e32 v1, v1, v29, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v30, v30, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v1
  v_cndmask_b32_e32 v1, v1, v30, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_add_co_u32 s18, s18, s24
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 8
  s_cbranch_scc1 .LK_00009c
  s_branch .LK_0001d8
.LK_000174:
  s_lshl_b32 s19, s19, 2
.LK_000178:
  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_0001d0
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v5, v5, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_mov_b32 exec_lo, s20
  s_add_co_u32 s18, s18, s17
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 32
  s_cbranch_scc1 .LK_000178
  s_branch .LK_0001d8
.LK_0001d0:
  s_mov_b32 exec_lo, s20
  s_branch .LK_0005a4
.LK_0001d8:
  v_mov_b32_e32 v7, v17
  s_mov_b32 s19, 0
.LK_0001e0:
  s_add_co_u32 s23, s18, s24
  s_cmp_lt_u32 s12, s23
  s_cbranch_scc1 .LK_0002b8
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v27, v4, s[8:9]
  global_load_b32 v28, v4, s[8:9] offset:1024
  global_load_b32 v29, v4, s[8:9] offset:2048
  global_load_b32 v30, v4, s[8:9] offset:3072
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v27, v27, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v1
  v_cndmask_b32_e32 v1, v1, v27, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v28, v28, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v1
  v_cndmask_b32_e32 v1, v1, v28, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v29, v29, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v1
  v_cndmask_b32_e32 v1, v1, v29, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v30, v30, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v1
  v_cndmask_b32_e32 v1, v1, v30, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_add_co_u32 s18, s18, s24
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 8
  s_cbranch_scc1 .LK_0001e0
  s_branch .LK_00031c
.LK_0002b8:
  s_lshl_b32 s19, s19, 2
.LK_0002bc:
  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_000314
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v5, v5, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_mov_b32 exec_lo, s20
  s_add_co_u32 s18, s18, s17
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 32
  s_cbranch_scc1 .LK_0002bc
  s_branch .LK_00031c
.LK_000314:
  s_mov_b32 exec_lo, s20
  s_branch .LK_0005a4
.LK_00031c:
  v_mov_b32_e32 v7, v18
  s_mov_b32 s19, 0
.LK_000324:
  s_add_co_u32 s23, s18, s24
  s_cmp_lt_u32 s12, s23
  s_cbranch_scc1 .LK_0003fc
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v27, v4, s[8:9]
  global_load_b32 v28, v4, s[8:9] offset:1024
  global_load_b32 v29, v4, s[8:9] offset:2048
  global_load_b32 v30, v4, s[8:9] offset:3072
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v27, v27, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v1
  v_cndmask_b32_e32 v1, v1, v27, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v28, v28, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v1
  v_cndmask_b32_e32 v1, v1, v28, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v29, v29, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v1
  v_cndmask_b32_e32 v1, v1, v29, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v30, v30, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v1
  v_cndmask_b32_e32 v1, v1, v30, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_add_co_u32 s18, s18, s24
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 8
  s_cbranch_scc1 .LK_000324
  s_branch .LK_000460
.LK_0003fc:
  s_lshl_b32 s19, s19, 2
.LK_000400:
  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_000458
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v5, v5, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_mov_b32 exec_lo, s20
  s_add_co_u32 s18, s18, s17
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 32
  s_cbranch_scc1 .LK_000400
  s_branch .LK_000460
.LK_000458:
  s_mov_b32 exec_lo, s20
  s_branch .LK_0005a4
.LK_000460:
  v_mov_b32_e32 v7, v19
  s_mov_b32 s19, 0
.LK_000468:
  s_add_co_u32 s23, s18, s24
  s_cmp_lt_u32 s12, s23
  s_cbranch_scc1 .LK_000540
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v27, v4, s[8:9]
  global_load_b32 v28, v4, s[8:9] offset:1024
  global_load_b32 v29, v4, s[8:9] offset:2048
  global_load_b32 v30, v4, s[8:9] offset:3072
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v27, v27, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v1
  v_cndmask_b32_e32 v1, v1, v27, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v28, v28, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v1
  v_cndmask_b32_e32 v1, v1, v28, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v29, v29, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v1
  v_cndmask_b32_e32 v1, v1, v29, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v30, v30, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v1
  v_cndmask_b32_e32 v1, v1, v30, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_add_co_u32 s18, s18, s24
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 8
  s_cbranch_scc1 .LK_000468
  s_branch .LK_0005a4
.LK_000540:
  s_lshl_b32 s19, s19, 2
.LK_000544:
  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_00059c
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v5, v4, s[8:9]
  s_wait_loadcnt 0x0
  v_and_b32_e32 v6, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v5, v5, v20, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_lshrrev_b32_e32 v7, 1, v7
  v_add_nc_u32_e32 v3, s17, v3
  s_mov_b32 exec_lo, s20
  s_add_co_u32 s18, s18, s17
  s_add_co_u32 s19, s19, 1
  s_cmp_lt_u32 s19, 32
  s_cbranch_scc1 .LK_000544
  s_branch .LK_0005a4
.LK_00059c:
  s_mov_b32 exec_lo, s20
  s_branch .LK_0005a4
.LK_0005a4:
  v_xor_b32_e32 v10, 64, v22
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_xor_b32_e32 v10, 32, v22
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_xor_b32_e32 v10, 16, v22
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_xor_b32_e32 v10, 8, v22
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_xor_b32_e32 v10, 4, v22
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s20, vcc_lo
  ds_store_b32 v23, v1
  ds_store_b32 v23, v2 offset:32
  s_mov_b32 exec_lo, s20
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  ds_load_b32 v1, v24
  ds_load_b32 v2, v24 offset:32
  ds_load_b32 v3, v24 offset:4
  ds_load_b32 v4, v24 offset:36
  ds_load_b32 v5, v24 offset:8
  ds_load_b32 v6, v24 offset:40
  ds_load_b32 v7, v24 offset:12
  ds_load_b32 v8, v24 offset:44
  ds_load_b32 v9, v24 offset:16
  ds_load_b32 v10, v24 offset:48
  ds_load_b32 v11, v24 offset:20
  ds_load_b32 v12, v24 offset:52
  ds_load_b32 v13, v24 offset:24
  ds_load_b32 v14, v24 offset:56
  ds_load_b32 v15, v24 offset:28
  ds_load_b32 v25, v24 offset:60
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_gt_f32_e32 vcc_lo, v3, v1
  v_cmp_eq_f32_e64 s25, v3, v1
  v_cmp_lt_u32_e64 s26, v4, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v3, vcc_lo
  v_cndmask_b32_e32 v2, v2, v4, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v5, v1
  v_cmp_eq_f32_e64 s25, v5, v1
  v_cmp_lt_u32_e64 s26, v6, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v5, vcc_lo
  v_cndmask_b32_e32 v2, v2, v6, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v7, v1
  v_cmp_eq_f32_e64 s25, v7, v1
  v_cmp_lt_u32_e64 s26, v8, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v7, vcc_lo
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v9, v1
  v_cmp_eq_f32_e64 s25, v9, v1
  v_cmp_lt_u32_e64 s26, v10, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v9, vcc_lo
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v11, v1
  v_cmp_eq_f32_e64 s25, v11, v1
  v_cmp_lt_u32_e64 s26, v12, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v11, vcc_lo
  v_cndmask_b32_e32 v2, v2, v12, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v13, v1
  v_cmp_eq_f32_e64 s25, v13, v1
  v_cmp_lt_u32_e64 s26, v14, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v13, vcc_lo
  v_cndmask_b32_e32 v2, v2, v14, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v15, v1
  v_cmp_eq_f32_e64 s25, v15, v1
  v_cmp_lt_u32_e64 s26, v25, v2
  s_and_b32 s25, s25, s26
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s25
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v1, v1, v15, vcc_lo
  v_cndmask_b32_e32 v2, v2, v25, vcc_lo
  s_mov_b32 s21, 0xff
  v_and_b32_e32 v3, s21, v2
  v_cmp_eq_u32_e32 vcc_lo, v3, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_0007bc
  v_lshrrev_b32_e32 v4, 8, v2
  v_lshrrev_b32_e32 v5, 5, v4
  v_and_b32_e32 v6, 31, v4
  v_mov_b32_e32 v7, 1
  v_lshlrev_b32_e32 v7, v6, v7
  v_or_b32_e32 v8, v16, v7
  v_cmp_eq_u32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v16, v16, v8, vcc_lo
  v_or_b32_e32 v8, v17, v7
  v_cmp_eq_u32_e32 vcc_lo, 1, v5
  v_cndmask_b32_e32 v17, v17, v8, vcc_lo
  v_or_b32_e32 v8, v18, v7
  v_cmp_eq_u32_e32 vcc_lo, 2, v5
  v_cndmask_b32_e32 v18, v18, v8, vcc_lo
  v_or_b32_e32 v8, v19, v7
  v_cmp_eq_u32_e32 vcc_lo, 3, v5
  v_cndmask_b32_e32 v19, v19, v8, vcc_lo
.LK_0007bc:
  s_mov_b32 exec_lo, s20
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .LK_000800
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[10:11]
  s_wait_loadcnt 0x0
  s_lshl_b32 s22, s16, 2
  v_mov_b32_e32 v5, s22
  global_store_b32 v5, v1, s[4:5]
  global_store_b32 v5, v4, s[6:7]
.LK_000800:
  s_mov_b32 exec_lo, s20
  s_add_co_u32 s16, s16, 1
  s_cmp_lt_u32 s16, 16
  s_cbranch_scc1 .LK_000084
  s_endpgm
.Lk_df_topk16_s2_r128_end:
.size k_df_topk16_s2_r128, .Lk_df_topk16_s2_r128_end-k_df_topk16_s2_r128

.rodata
.p2align 6
.amdhsa_kernel k_df_topk16_s2_r128
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 64
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 40
    .amdhsa_next_free_sgpr 32
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
