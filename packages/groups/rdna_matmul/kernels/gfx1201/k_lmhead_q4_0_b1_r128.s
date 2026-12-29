// SPDX-License-Identifier: Apache-2.0
// Modified from ROCm/plasm 03a86340 (gfx1201 k_lmhead_q4_0_b1_r128): strict lowest-index-wins tie-break in reduction
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_lmhead_q4_0_b1_r128
.p2align 8
.type k_lmhead_q4_0_b1_r128,@function
k_lmhead_q4_0_b1_r128:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s16, s2, 7
  s_cmp_ge_u32 s16, s12
  s_cbranch_scc1 .LK_0002e8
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
  v_mul_lo_u32 v1, v0, 18
  v_lshrrev_b32_e32 v2, 5, v0
  v_lshlrev_b32_e32 v2, 9, v2
  v_mul_lo_u32 v3, v0, 40
  global_load_b64 v[13:14], v3, s[10:11]
  global_load_b128 v[15:18], v3, s[10:11] offset:8
  global_load_b128 v[19:22], v3, s[10:11] offset:24
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
  s_wait_loadcnt 0x0
  v_mul_f32_e32 v14, 0xc1000000, v14
  s_mov_b32 s19, 0xf0f0f0f
  s_mov_b32 s18, 0
  s_mov_b32 s29, 0
.LK_0000c0:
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
  v_dot4_i32_iu8 v12, v4, v15, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v5, v16, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v6, v17, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v7, v18, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v8, v19, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v9, v20, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v10, v21, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v11, v22, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_fma_f32 v12, v12, v13, v14
  v_mul_f32_e32 v12, v3, v12
  s_add_co_u32 s18, s18, 1
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc0 .LK_000174
  s_add_co_u32 s8, s8, s20
  s_add_co_ci_u32 s9, s9, 0
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
.LK_000174:
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v8, v8, v12
  s_wait_dscnt 0x0
  v_add_f32_e32 v12, v12, v8
  s_and_saveexec_b32 s28, 1
  v_add_nc_u32_e32 v8, s29, v2
  ds_store_b32 v8, v12
  s_mov_b32 exec_lo, s28
  s_add_co_u32 s29, s29, 4
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .LK_0000c0
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:512
  ds_load_b32 v6, v3 offset:256
  ds_load_b32 v7, v3 offset:768
  s_wait_dscnt 0x0
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_mov_b32_e32 v8, 0xf1000000
  v_cmp_gt_u32_e32 vcc_lo, s17, v0
  v_cndmask_b32_e32 v4, v8, v4, vcc_lo
  v_add_nc_u32_e32 v9, 64, v0
  v_cmp_gt_u32_e32 vcc_lo, s17, v9
  v_cndmask_b32_e32 v6, v8, v6, vcc_lo
  v_add_nc_u32_e32 v10, s16, v0
  v_add_nc_u32_e32 v11, s16, v9
  v_cmp_gt_f32_e32 vcc_lo, v6, v4
  v_cndmask_b32_e32 v4, v4, v6, vcc_lo
  v_cndmask_b32_e32 v5, v10, v11, vcc_lo
  s_barrier_signal -1
  s_barrier_wait 0xffff
  ds_store_b32 v3, v4
  ds_store_b32 v3, v5 offset:256
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_mov_b32 s15, 32
.LK_00025c:
  v_cmp_gt_u32_e32 vcc_lo, s15, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_0002a4
  v_add_nc_u32_e32 v8, s15, v0
  v_lshlrev_b32_e32 v8, 2, v8
  ds_load_b32 v6, v8
  ds_load_b32 v7, v8 offset:256
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v6, v4
  v_cmp_eq_f32_e64 s29, v6, v4
  v_cmp_lt_u32_e64 s30, v7, v5
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v4, v4, v6, vcc_lo
  v_cndmask_b32_e32 v5, v5, v7, vcc_lo
  ds_store_b32 v3, v4
  ds_store_b32 v3, v5 offset:256
  s_wait_dscnt 0x0
.LK_0002a4:
  s_mov_b32 exec_lo, s28
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_lshr_b32 s15, s15, 1
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_00025c
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_0002e8
  s_lshl_b32 s29, s2, 2
  v_mov_b32_e32 v3, s29
  global_store_b32 v3, v4, s[4:5]
  global_store_b32 v3, v5, s[6:7]
.LK_0002e8:
  s_endpgm
.Lk_lmhead_q4_0_b1_r128_end:
.size k_lmhead_q4_0_b1_r128, .Lk_lmhead_q4_0_b1_r128_end-k_lmhead_q4_0_b1_r128

.rodata
.p2align 6
.amdhsa_kernel k_lmhead_q4_0_b1_r128
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 1024
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 24
    .amdhsa_next_free_sgpr 32
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
