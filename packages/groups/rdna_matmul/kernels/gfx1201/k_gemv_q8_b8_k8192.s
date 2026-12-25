// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b8_k8192.asm) for gfx1201
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_gemv_q8_b8_k8192
.p2align 8
.type k_gemv_q8_b8_k8192,@function
k_gemv_q8_b8_k8192:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_mov_b32 s12, 0x2200
  s_mul_i32 s14, s2, s12
  s_add_co_u32 s6, s6, s14
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s18, s8, s25
  s_add_co_ci_u32 s19, s9, 0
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
  v_mul_lo_u32 v10, v0, 40
  v_mul_lo_u32 v12, v0, 34
  global_load_u16 v14, v12, s[6:7]
  global_load_b128 v[16:19], v12, s[6:7] offset:2
  global_load_b128 v[20:23], v12, s[6:7] offset:18
  global_load_b32 v24, v10, s[8:9]
  global_load_b128 v[26:29], v10, s[8:9] offset:8
  global_load_b128 v[30:33], v10, s[8:9] offset:24
  global_load_b32 v34, v10, s[18:19]
  global_load_b128 v[36:39], v10, s[18:19] offset:8
  global_load_b128 v[40:43], v10, s[18:19] offset:24
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v14, v14
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v45, v14, v24
  v_mul_f32_e32 v1, v45, v44
  global_load_b32 v24, v10, s[20:21]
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
  v_mul_f32_e32 v45, v14, v34
  v_mul_f32_e32 v2, v45, v44
  global_load_b32 v34, v10, s[22:23]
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
  v_mul_f32_e32 v45, v14, v24
  v_mul_f32_e32 v4, v45, v44
  global_load_b32 v24, v10, s[28:29]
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
  v_mul_f32_e32 v45, v14, v34
  v_mul_f32_e32 v5, v45, v44
  global_load_b32 v34, v10, s[30:31]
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
  v_mul_f32_e32 v45, v14, v24
  v_mul_f32_e32 v6, v45, v44
  global_load_b32 v24, v10, s[32:33]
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
  v_mul_f32_e32 v45, v14, v34
  v_mul_f32_e32 v7, v45, v44
  global_load_b32 v34, v10, s[34:35]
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
  v_mul_f32_e32 v45, v14, v24
  v_mul_f32_e32 v8, v45, v44
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v45, v14, v34
  v_mul_f32_e32 v9, v45, v44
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
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  ds_bpermute_b32 v13, v10, v4
  ds_bpermute_b32 v14, v10, v5
  ds_bpermute_b32 v15, v10, v6
  ds_bpermute_b32 v16, v10, v7
  ds_bpermute_b32 v17, v10, v8
  ds_bpermute_b32 v18, v10, v9
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_add_f32_e32 v6, v6, v15
  v_add_f32_e32 v7, v7, v16
  v_add_f32_e32 v8, v8, v17
  v_add_f32_e32 v9, v9, v18
  v_and_b32_e32 v11, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s14, vcc_lo
  v_lshrrev_b32_e32 v10, 5, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_store_b32 v10, v1
  ds_store_b32 v10, v2 offset:32
  ds_store_b32 v10, v4 offset:64
  ds_store_b32 v10, v5 offset:96
  ds_store_b32 v10, v6 offset:128
  ds_store_b32 v10, v7 offset:160
  ds_store_b32 v10, v8 offset:192
  ds_store_b32 v10, v9 offset:224
  s_wait_dscnt 0x0
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_0007c0
  v_and_b32_e32 v10, 7, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32 v1, v10
  ds_load_b32 v2, v10 offset:32
  ds_load_b32 v4, v10 offset:64
  ds_load_b32 v5, v10 offset:96
  ds_load_b32 v6, v10 offset:128
  ds_load_b32 v7, v10 offset:160
  ds_load_b32 v8, v10 offset:192
  ds_load_b32 v9, v10 offset:224
  s_wait_dscnt 0x0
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
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  v_mov_b32_e32 v10, 0
  global_store_b32 v10, v1, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v2, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v4, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v5, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v6, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v7, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v8, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v9, s[4:5]
.LK_0007c0:
  s_endpgm
.Lk_gemv_q8_b8_k8192_end:
.size k_gemv_q8_b8_k8192, .Lk_gemv_q8_b8_k8192_end-k_gemv_q8_b8_k8192

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q8_b8_k8192
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 256
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
