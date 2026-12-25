// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_shexp_gu_q4_0_b8.asm) for gfx1201
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_shexp_gu_q4_0_b8
.p2align 8
.type k_shexp_gu_q4_0_b8,@function
k_shexp_gu_q4_0_b8:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_mov_b32 s16, s10
  s_mov_b32 s17, s11
  s_mov_b32 s12, 0x480
  s_mul_i32 s13, s2, s12
  s_add_co_u32 s6, s6, s13
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s8, s8, s13
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s18, s16, s25
  s_add_co_ci_u32 s19, s17, 0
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
  s_mov_b32 s26, 0xf0f0f0f
  s_mov_b32 s27, 0xc1000000
  v_mul_lo_u32 v10, v0, 40
  v_mul_lo_u32 v12, v0, 18
  global_load_u16 v14, v12, s[6:7]
  global_load_b128 v[16:19], v12, s[6:7] offset:2
  global_load_b64 v[24:25], v10, s[16:17]
  global_load_b128 v[26:29], v10, s[16:17] offset:8
  global_load_b128 v[30:33], v10, s[16:17] offset:24
  global_load_b64 v[34:35], v10, s[18:19]
  global_load_b128 v[36:39], v10, s[18:19] offset:8
  global_load_b128 v[40:43], v10, s[18:19] offset:24
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v14, v14
  v_lshrrev_b32_e32 v20, 4, v16
  v_lshrrev_b32_e32 v21, 4, v17
  v_lshrrev_b32_e32 v22, 4, v18
  v_lshrrev_b32_e32 v23, 4, v19
  v_and_b32_e32 v20, s26, v20
  v_and_b32_e32 v21, s26, v21
  v_and_b32_e32 v22, s26, v22
  v_and_b32_e32 v23, s26, v23
  v_and_b32_e32 v16, s26, v16
  v_and_b32_e32 v17, s26, v17
  v_and_b32_e32 v18, s26, v18
  v_and_b32_e32 v19, s26, v19
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v1, v14, v44
  global_load_b64 v[24:25], v10, s[20:21]
  global_load_b128 v[26:29], v10, s[20:21] offset:8
  global_load_b128 v[30:33], v10, s[20:21] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v2, v14, v44
  global_load_b64 v[34:35], v10, s[22:23]
  global_load_b128 v[36:39], v10, s[22:23] offset:8
  global_load_b128 v[40:43], v10, s[22:23] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v4, v14, v44
  global_load_b64 v[24:25], v10, s[28:29]
  global_load_b128 v[26:29], v10, s[28:29] offset:8
  global_load_b128 v[30:33], v10, s[28:29] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v5, v14, v44
  global_load_b64 v[34:35], v10, s[30:31]
  global_load_b128 v[36:39], v10, s[30:31] offset:8
  global_load_b128 v[40:43], v10, s[30:31] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v6, v14, v44
  global_load_b64 v[24:25], v10, s[32:33]
  global_load_b128 v[26:29], v10, s[32:33] offset:8
  global_load_b128 v[30:33], v10, s[32:33] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v7, v14, v44
  global_load_b64 v[34:35], v10, s[34:35]
  global_load_b128 v[36:39], v10, s[34:35] offset:8
  global_load_b128 v[40:43], v10, s[34:35] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v8, v14, v44
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v9, v14, v44
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v45, 64
  ds_bpermute_b32 v11, v45, v1
  ds_bpermute_b32 v13, v45, v2
  ds_bpermute_b32 v14, v45, v4
  ds_bpermute_b32 v15, v45, v5
  ds_bpermute_b32 v16, v45, v6
  ds_bpermute_b32 v17, v45, v7
  ds_bpermute_b32 v18, v45, v8
  ds_bpermute_b32 v19, v45, v9
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v4, v4, v14
  v_add_f32_e32 v5, v5, v15
  v_add_f32_e32 v6, v6, v16
  v_add_f32_e32 v7, v7, v17
  v_add_f32_e32 v8, v8, v18
  v_add_f32_e32 v9, v9, v19
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_00064c
  v_mov_b32_e32 v45, 0
  ds_store_b32 v45, v1
  ds_store_b32 v45, v2 offset:4
  ds_store_b32 v45, v4 offset:8
  ds_store_b32 v45, v5 offset:12
  ds_store_b32 v45, v6 offset:16
  ds_store_b32 v45, v7 offset:20
  ds_store_b32 v45, v8 offset:24
  ds_store_b32 v45, v9 offset:28
  s_wait_dscnt 0x0
.LK_00064c:
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000710
  v_mov_b32_e32 v45, 0
  ds_load_b32 v11, v45
  ds_load_b32 v13, v45 offset:4
  ds_load_b32 v14, v45 offset:8
  ds_load_b32 v15, v45 offset:12
  ds_load_b32 v16, v45 offset:16
  ds_load_b32 v17, v45 offset:20
  ds_load_b32 v18, v45 offset:24
  ds_load_b32 v19, v45 offset:28
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v4, v4, v14
  v_add_f32_e32 v5, v5, v15
  v_add_f32_e32 v6, v6, v16
  v_add_f32_e32 v7, v7, v17
  v_add_f32_e32 v8, v8, v18
  v_add_f32_e32 v9, v9, v19
  ds_store_b32 v45, v1 offset:32
  ds_store_b32 v45, v2 offset:36
  ds_store_b32 v45, v4 offset:40
  ds_store_b32 v45, v5 offset:44
  ds_store_b32 v45, v6 offset:48
  ds_store_b32 v45, v7 offset:52
  ds_store_b32 v45, v8 offset:56
  ds_store_b32 v45, v9 offset:60
  s_wait_dscnt 0x0
.LK_000710:
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  global_load_u16 v14, v12, s[8:9]
  global_load_b128 v[16:19], v12, s[8:9] offset:2
  global_load_b64 v[24:25], v10, s[16:17]
  global_load_b128 v[26:29], v10, s[16:17] offset:8
  global_load_b128 v[30:33], v10, s[16:17] offset:24
  global_load_b64 v[34:35], v10, s[18:19]
  global_load_b128 v[36:39], v10, s[18:19] offset:8
  global_load_b128 v[40:43], v10, s[18:19] offset:24
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v14, v14
  v_lshrrev_b32_e32 v20, 4, v16
  v_lshrrev_b32_e32 v21, 4, v17
  v_lshrrev_b32_e32 v22, 4, v18
  v_lshrrev_b32_e32 v23, 4, v19
  v_and_b32_e32 v20, s26, v20
  v_and_b32_e32 v21, s26, v21
  v_and_b32_e32 v22, s26, v22
  v_and_b32_e32 v23, s26, v23
  v_and_b32_e32 v16, s26, v16
  v_and_b32_e32 v17, s26, v17
  v_and_b32_e32 v18, s26, v18
  v_and_b32_e32 v19, s26, v19
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v1, v14, v44
  global_load_b64 v[24:25], v10, s[20:21]
  global_load_b128 v[26:29], v10, s[20:21] offset:8
  global_load_b128 v[30:33], v10, s[20:21] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v2, v14, v44
  global_load_b64 v[34:35], v10, s[22:23]
  global_load_b128 v[36:39], v10, s[22:23] offset:8
  global_load_b128 v[40:43], v10, s[22:23] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v4, v14, v44
  global_load_b64 v[24:25], v10, s[28:29]
  global_load_b128 v[26:29], v10, s[28:29] offset:8
  global_load_b128 v[30:33], v10, s[28:29] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v5, v14, v44
  global_load_b64 v[34:35], v10, s[30:31]
  global_load_b128 v[36:39], v10, s[30:31] offset:8
  global_load_b128 v[40:43], v10, s[30:31] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v6, v14, v44
  global_load_b64 v[24:25], v10, s[32:33]
  global_load_b128 v[26:29], v10, s[32:33] offset:8
  global_load_b128 v[30:33], v10, s[32:33] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v7, v14, v44
  global_load_b64 v[34:35], v10, s[34:35]
  global_load_b128 v[36:39], v10, s[34:35] offset:8
  global_load_b128 v[40:43], v10, s[34:35] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v8, v14, v44
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v9, v14, v44
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v45, 64
  ds_bpermute_b32 v11, v45, v1
  ds_bpermute_b32 v13, v45, v2
  ds_bpermute_b32 v14, v45, v4
  ds_bpermute_b32 v15, v45, v5
  ds_bpermute_b32 v16, v45, v6
  ds_bpermute_b32 v17, v45, v7
  ds_bpermute_b32 v18, v45, v8
  ds_bpermute_b32 v19, v45, v9
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v4, v4, v14
  v_add_f32_e32 v5, v5, v15
  v_add_f32_e32 v6, v6, v16
  v_add_f32_e32 v7, v7, v17
  v_add_f32_e32 v8, v8, v18
  v_add_f32_e32 v9, v9, v19
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000cd4
  v_mov_b32_e32 v45, 0
  ds_store_b32 v45, v1
  ds_store_b32 v45, v2 offset:4
  ds_store_b32 v45, v4 offset:8
  ds_store_b32 v45, v5 offset:12
  ds_store_b32 v45, v6 offset:16
  ds_store_b32 v45, v7 offset:20
  ds_store_b32 v45, v8 offset:24
  ds_store_b32 v45, v9 offset:28
  s_wait_dscnt 0x0
.LK_000cd4:
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000f18
  v_mov_b32_e32 v45, 0
  ds_load_b32 v11, v45
  ds_load_b32 v13, v45 offset:4
  ds_load_b32 v14, v45 offset:8
  ds_load_b32 v15, v45 offset:12
  ds_load_b32 v16, v45 offset:16
  ds_load_b32 v17, v45 offset:20
  ds_load_b32 v18, v45 offset:24
  ds_load_b32 v19, v45 offset:28
  ds_load_b32 v20, v45 offset:32
  ds_load_b32 v21, v45 offset:36
  ds_load_b32 v22, v45 offset:40
  ds_load_b32 v23, v45 offset:44
  ds_load_b32 v24, v45 offset:48
  ds_load_b32 v25, v45 offset:52
  ds_load_b32 v26, v45 offset:56
  ds_load_b32 v27, v45 offset:60
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v4, v4, v14
  v_add_f32_e32 v5, v5, v15
  v_add_f32_e32 v6, v6, v16
  v_add_f32_e32 v7, v7, v17
  v_add_f32_e32 v8, v8, v18
  v_add_f32_e32 v9, v9, v19
  v_mul_f32_e32 v44, 0xbfb8aa3b, v20
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v20, v20, v44
  v_mul_f32_e32 v20, v20, v1
  v_mul_f32_e32 v44, 0xbfb8aa3b, v21
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v21, v21, v44
  v_mul_f32_e32 v21, v21, v2
  v_mul_f32_e32 v44, 0xbfb8aa3b, v22
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v22, v22, v44
  v_mul_f32_e32 v22, v22, v4
  v_mul_f32_e32 v44, 0xbfb8aa3b, v23
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v23, v23, v44
  v_mul_f32_e32 v23, v23, v5
  v_mul_f32_e32 v44, 0xbfb8aa3b, v24
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v24, v24, v44
  v_mul_f32_e32 v24, v24, v6
  v_mul_f32_e32 v44, 0xbfb8aa3b, v25
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v25, v25, v44
  v_mul_f32_e32 v25, v25, v7
  v_mul_f32_e32 v44, 0xbfb8aa3b, v26
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v26, v26, v44
  v_mul_f32_e32 v26, v26, v8
  v_mul_f32_e32 v44, 0xbfb8aa3b, v27
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v44, v44
  v_mul_f32_e32 v27, v27, v44
  v_mul_f32_e32 v27, v27, v9
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v20, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v21, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v22, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v23, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v24, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v25, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v26, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v45, v27, s[4:5]
.LK_000f18:
  s_endpgm
.Lk_shexp_gu_q4_0_b8_end:
.size k_shexp_gu_q4_0_b8, .Lk_shexp_gu_q4_0_b8_end-k_shexp_gu_q4_0_b8

.rodata
.p2align 6
.amdhsa_kernel k_shexp_gu_q4_0_b8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 64
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
