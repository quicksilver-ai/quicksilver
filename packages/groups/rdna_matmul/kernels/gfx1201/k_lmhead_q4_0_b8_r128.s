// SPDX-License-Identifier: Apache-2.0
// Modified from ROCm/plasm 03a86340 (gfx1201 k_lmhead_q4_0_b8_r128): strict lowest-index-wins tie-break in reduction
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_lmhead_q4_0_b8_r128
.p2align 8
.type k_lmhead_q4_0_b8_r128,@function
k_lmhead_q4_0_b8_r128:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshl_b32 s16, s2, 7
  s_cmp_ge_u32 s16, s12
  s_cbranch_scc1 .LK_000c68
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
  s_add_co_u32 s38, s36, s14
  s_add_co_ci_u32 s39, s37, 0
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
.LK_0000d0:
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
  global_load_b64 v[28:29], v16, s[38:39]
  global_load_b128 v[30:33], v16, s[38:39] offset:8
  global_load_b128 v[34:37], v16, s[38:39] offset:24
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
  s_add_co_u32 s18, s18, 1
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc0 .LK_0005e4
  s_add_co_u32 s8, s8, s20
  s_add_co_ci_u32 s9, s9, 0
  global_load_u16 v3, v1, s[8:9]
  global_load_b128 v[4:7], v1, s[8:9] offset:2
.LK_0005e4:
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
  ds_store_b32 v18, v12 offset:16
  ds_store_b32 v18, v13 offset:20
  ds_store_b32 v18, v14 offset:24
  ds_store_b32 v18, v15 offset:28
  s_mov_b32 exec_lo, s28
  s_add_co_u32 s29, s29, 32
  s_cmp_lt_u32 s18, s17
  s_cbranch_scc1 .LK_0000d0
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_lshlrev_b32_e32 v3, 5, v0
  v_mov_b32_e32 v20, 0xf1000000
  v_add_nc_u32_e32 v21, 64, v0
  v_add_nc_u32_e32 v22, s16, v0
  v_add_nc_u32_e32 v23, s16, v21
  ds_load_b32 v4, v3
  ds_load_b32 v5, v3 offset:4
  ds_load_b32 v6, v3 offset:8
  ds_load_b32 v7, v3 offset:12
  ds_load_b32 v24, v3 offset:4096
  ds_load_b32 v25, v3 offset:4100
  ds_load_b32 v26, v3 offset:4104
  ds_load_b32 v27, v3 offset:4108
  ds_load_b32 v28, v3 offset:2048
  ds_load_b32 v29, v3 offset:2052
  ds_load_b32 v30, v3 offset:2056
  ds_load_b32 v31, v3 offset:2060
  ds_load_b32 v32, v3 offset:6144
  ds_load_b32 v33, v3 offset:6148
  ds_load_b32 v34, v3 offset:6152
  ds_load_b32 v35, v3 offset:6156
  s_wait_dscnt 0x0
  v_add_f32_e32 v4, v4, v24
  v_add_f32_e32 v5, v5, v25
  v_add_f32_e32 v6, v6, v26
  v_add_f32_e32 v7, v7, v27
  v_add_f32_e32 v28, v28, v32
  v_add_f32_e32 v29, v29, v33
  v_add_f32_e32 v30, v30, v34
  v_add_f32_e32 v31, v31, v35
  v_cmp_gt_u32_e32 vcc_lo, s17, v0
  v_cndmask_b32_e32 v4, v20, v4, vcc_lo
  v_cndmask_b32_e32 v5, v20, v5, vcc_lo
  v_cndmask_b32_e32 v6, v20, v6, vcc_lo
  v_cndmask_b32_e32 v7, v20, v7, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s17, v21
  v_cndmask_b32_e32 v28, v20, v28, vcc_lo
  v_cndmask_b32_e32 v29, v20, v29, vcc_lo
  v_cndmask_b32_e32 v30, v20, v30, vcc_lo
  v_cndmask_b32_e32 v31, v20, v31, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v4
  v_cndmask_b32_e32 v4, v4, v28, vcc_lo
  v_cndmask_b32_e32 v12, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v5
  v_cndmask_b32_e32 v5, v5, v29, vcc_lo
  v_cndmask_b32_e32 v13, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v6
  v_cndmask_b32_e32 v6, v6, v30, vcc_lo
  v_cndmask_b32_e32 v14, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v31, v7
  v_cndmask_b32_e32 v7, v7, v31, vcc_lo
  v_cndmask_b32_e32 v15, v22, v23, vcc_lo
  ds_load_b32 v8, v3 offset:16
  ds_load_b32 v9, v3 offset:20
  ds_load_b32 v10, v3 offset:24
  ds_load_b32 v11, v3 offset:28
  ds_load_b32 v24, v3 offset:4112
  ds_load_b32 v25, v3 offset:4116
  ds_load_b32 v26, v3 offset:4120
  ds_load_b32 v27, v3 offset:4124
  ds_load_b32 v28, v3 offset:2064
  ds_load_b32 v29, v3 offset:2068
  ds_load_b32 v30, v3 offset:2072
  ds_load_b32 v31, v3 offset:2076
  ds_load_b32 v32, v3 offset:6160
  ds_load_b32 v33, v3 offset:6164
  ds_load_b32 v34, v3 offset:6168
  ds_load_b32 v35, v3 offset:6172
  s_wait_dscnt 0x0
  v_add_f32_e32 v8, v8, v24
  v_add_f32_e32 v9, v9, v25
  v_add_f32_e32 v10, v10, v26
  v_add_f32_e32 v11, v11, v27
  v_add_f32_e32 v28, v28, v32
  v_add_f32_e32 v29, v29, v33
  v_add_f32_e32 v30, v30, v34
  v_add_f32_e32 v31, v31, v35
  v_cmp_gt_u32_e32 vcc_lo, s17, v0
  v_cndmask_b32_e32 v8, v20, v8, vcc_lo
  v_cndmask_b32_e32 v9, v20, v9, vcc_lo
  v_cndmask_b32_e32 v10, v20, v10, vcc_lo
  v_cndmask_b32_e32 v11, v20, v11, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s17, v21
  v_cndmask_b32_e32 v28, v20, v28, vcc_lo
  v_cndmask_b32_e32 v29, v20, v29, vcc_lo
  v_cndmask_b32_e32 v30, v20, v30, vcc_lo
  v_cndmask_b32_e32 v31, v20, v31, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v8
  v_cndmask_b32_e32 v8, v8, v28, vcc_lo
  v_cndmask_b32_e32 v16, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v9
  v_cndmask_b32_e32 v9, v9, v29, vcc_lo
  v_cndmask_b32_e32 v17, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v10
  v_cndmask_b32_e32 v10, v10, v30, vcc_lo
  v_cndmask_b32_e32 v18, v22, v23, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v31, v11
  v_cndmask_b32_e32 v11, v11, v31, vcc_lo
  v_cndmask_b32_e32 v19, v22, v23, vcc_lo
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_lshlrev_b32_e32 v3, 2, v0
  ds_store_b32 v3, v4
  ds_store_b32 v3, v12 offset:256
  ds_store_b32 v3, v5 offset:512
  ds_store_b32 v3, v13 offset:768
  ds_store_b32 v3, v6 offset:1024
  ds_store_b32 v3, v14 offset:1280
  ds_store_b32 v3, v7 offset:1536
  ds_store_b32 v3, v15 offset:1792
  ds_store_b32 v3, v8 offset:2048
  ds_store_b32 v3, v16 offset:2304
  ds_store_b32 v3, v9 offset:2560
  ds_store_b32 v3, v17 offset:2816
  ds_store_b32 v3, v10 offset:3072
  ds_store_b32 v3, v18 offset:3328
  ds_store_b32 v3, v11 offset:3584
  ds_store_b32 v3, v19 offset:3840
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_mov_b32 s15, 32
.LK_00098c:
  v_cmp_gt_u32_e32 vcc_lo, s15, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_000b08
  v_add_nc_u32_e32 v20, s15, v0
  v_lshlrev_b32_e32 v20, 2, v20
  ds_load_b32 v24, v20
  ds_load_b32 v32, v20 offset:256
  ds_load_b32 v25, v20 offset:512
  ds_load_b32 v33, v20 offset:768
  ds_load_b32 v26, v20 offset:1024
  ds_load_b32 v34, v20 offset:1280
  ds_load_b32 v27, v20 offset:1536
  ds_load_b32 v35, v20 offset:1792
  ds_load_b32 v28, v20 offset:2048
  ds_load_b32 v36, v20 offset:2304
  ds_load_b32 v29, v20 offset:2560
  ds_load_b32 v37, v20 offset:2816
  ds_load_b32 v30, v20 offset:3072
  ds_load_b32 v38, v20 offset:3328
  ds_load_b32 v31, v20 offset:3584
  ds_load_b32 v39, v20 offset:3840
  s_wait_dscnt 0x0
  v_cmp_gt_f32_e32 vcc_lo, v24, v4
  v_cmp_eq_f32_e64 s29, v24, v4
  v_cmp_lt_u32_e64 s30, v32, v12
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v4, v4, v24, vcc_lo
  v_cndmask_b32_e32 v12, v12, v32, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v25, v5
  v_cmp_eq_f32_e64 s29, v25, v5
  v_cmp_lt_u32_e64 s30, v33, v13
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v5, v5, v25, vcc_lo
  v_cndmask_b32_e32 v13, v13, v33, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v26, v6
  v_cmp_eq_f32_e64 s29, v26, v6
  v_cmp_lt_u32_e64 s30, v34, v14
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v6, v6, v26, vcc_lo
  v_cndmask_b32_e32 v14, v14, v34, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v7
  v_cmp_eq_f32_e64 s29, v27, v7
  v_cmp_lt_u32_e64 s30, v35, v15
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v7, v7, v27, vcc_lo
  v_cndmask_b32_e32 v15, v15, v35, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v8
  v_cmp_eq_f32_e64 s29, v28, v8
  v_cmp_lt_u32_e64 s30, v36, v16
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v8, v8, v28, vcc_lo
  v_cndmask_b32_e32 v16, v16, v36, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v9
  v_cmp_eq_f32_e64 s29, v29, v9
  v_cmp_lt_u32_e64 s30, v37, v17
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v9, v9, v29, vcc_lo
  v_cndmask_b32_e32 v17, v17, v37, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v10
  v_cmp_eq_f32_e64 s29, v30, v10
  v_cmp_lt_u32_e64 s30, v38, v18
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v10, v10, v30, vcc_lo
  v_cndmask_b32_e32 v18, v18, v38, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v31, v11
  v_cmp_eq_f32_e64 s29, v31, v11
  v_cmp_lt_u32_e64 s30, v39, v19
  s_and_b32 s29, s29, s30
  s_wait_alu depctr_sa_sdst(0)
  s_or_b32 vcc_lo, vcc_lo, s29
  s_wait_alu depctr_sa_sdst(0)
  v_cndmask_b32_e32 v11, v11, v31, vcc_lo
  v_cndmask_b32_e32 v19, v19, v39, vcc_lo
  ds_store_b32 v3, v4
  ds_store_b32 v3, v12 offset:256
  ds_store_b32 v3, v5 offset:512
  ds_store_b32 v3, v13 offset:768
  ds_store_b32 v3, v6 offset:1024
  ds_store_b32 v3, v14 offset:1280
  ds_store_b32 v3, v7 offset:1536
  ds_store_b32 v3, v15 offset:1792
  ds_store_b32 v3, v8 offset:2048
  ds_store_b32 v3, v16 offset:2304
  ds_store_b32 v3, v9 offset:2560
  ds_store_b32 v3, v17 offset:2816
  ds_store_b32 v3, v10 offset:3072
  ds_store_b32 v3, v18 offset:3328
  ds_store_b32 v3, v11 offset:3584
  ds_store_b32 v3, v19 offset:3840
  s_wait_dscnt 0x0
.LK_000b08:
  s_mov_b32 exec_lo, s28
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_lshr_b32 s15, s15, 1
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .LK_00098c
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .LK_000c68
  s_lshl_b32 s30, s13, 2
  s_lshl_b32 s29, s2, 2
  v_mov_b32_e32 v3, s29
  global_store_b32 v3, v4, s[4:5]
  global_store_b32 v3, v12, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v5, s[4:5]
  global_store_b32 v3, v13, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v6, s[4:5]
  global_store_b32 v3, v14, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v7, s[4:5]
  global_store_b32 v3, v15, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v8, s[4:5]
  global_store_b32 v3, v16, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v9, s[4:5]
  global_store_b32 v3, v17, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v10, s[4:5]
  global_store_b32 v3, v18, s[6:7]
  s_add_co_u32 s4, s4, s30
  s_add_co_ci_u32 s5, s5, 0
  s_add_co_u32 s6, s6, s30
  s_add_co_ci_u32 s7, s7, 0
  global_store_b32 v3, v11, s[4:5]
  global_store_b32 v3, v19, s[6:7]
.LK_000c68:
  s_endpgm
.Lk_lmhead_q4_0_b8_r128_end:
.size k_lmhead_q4_0_b8_r128, .Lk_lmhead_q4_0_b8_r128_end-k_lmhead_q4_0_b8_r128

.rodata
.p2align 6
.amdhsa_kernel k_lmhead_q4_0_b8_r128
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 8192
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 40
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
