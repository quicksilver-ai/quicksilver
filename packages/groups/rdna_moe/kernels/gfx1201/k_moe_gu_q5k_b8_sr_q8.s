// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_moe_gu_q5k_b8_sr_q8.asm) for gfx1201
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_moe_gu_q5k_b8_sr_q8
.p2align 8
.type k_moe_gu_q5k_b8_sr_q8,@function
k_moe_gu_q5k_b8_sr_q8:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[32:39], s[0:1], 0x20
  s_wait_kmcnt 0x0
  v_lshrrev_b32_e32 v28, 5, v0
  v_readfirstlane_b32 s46, v28
  v_and_b32_e32 v0, 31, v0
  s_lshr_b32 s45, s2, 4
  s_lshl_b32 s45, s45, 2
  s_add_co_u32 s32, s32, s45
  s_add_co_ci_u32 s33, s33, 0
  s_add_co_u32 s34, s34, s45
  s_add_co_ci_u32 s35, s35, 0
  s_add_co_u32 s36, s36, s45
  s_add_co_ci_u32 s37, s37, 0
  s_load_b32 s45, s[32:33], 0x0
  s_load_b32 s40, s[34:35], 0x0
  s_load_b32 s41, s[36:37], 0x0
  s_wait_kmcnt 0x0
  s_cmp_eq_u32 s45, -1
  s_cbranch_scc0 .LK_00006c
  s_endpgm
.LK_00006c:
  s_lshr_b32 s12, s38, 8
  s_lshr_b32 s42, s38, 10
  s_mov_b32 s14, 0xb0
  s_mul_i32 s13, s12, s14
  s_mov_b32 s14, 0x140
  s_mul_i32 s44, s12, s14
  s_and_b32 s43, s2, 15
  s_lshl_b32 s59, s46, 2
  s_lshl_b32 s14, s43, 5
  s_add_co_u32 s15, s14, s59
  s_lshl_b32 s59, s59, 2
  s_mul_i32 s14, s45, s39
  s_mul_i32 s15, s15, s13
  s_add_co_u32 s14, s14, s15
  s_add_co_u32 s16, s6, s14
  s_add_co_ci_u32 s17, s7, 0
  s_add_co_u32 s24, s8, s14
  s_add_co_ci_u32 s25, s9, 0
  s_mov_b32 s50, 0x3f3f3f3f
  s_mov_b32 s51, 0xf0f0f0f
  s_mov_b32 s52, 0x30303030
  s_mov_b32 s55, 0x1010101
  s_mov_b32 s53, 0x2c0
  s_mov_b32 s54, 0x500
  s_mul_i32 s60, s42, s53
  s_sub_co_u32 s60, 0, s60
  s_mul_i32 s61, s42, s54
  s_sub_co_u32 s61, 0, s61
  v_lshrrev_b32_e32 v28, 3, v0
  v_and_b32_e32 v29, 7, v0
  v_lshrrev_b32_e32 v7, 1, v29
  v_and_b32_e32 v30, 1, v29
  s_mov_b32 s14, 0xb0
  v_mul_lo_u32 v1, v28, s14
  v_lshlrev_b32_e32 v31, 4, v29
  v_add_nc_u32_e32 v2, 48, v31
  v_add_nc_u32_e32 v2, v1, v2
  s_mov_b32 s14, 0x140
  v_mul_lo_u32 v3, v28, s14
  s_mov_b32 s14, 0x50
  v_mul_lo_u32 v31, v7, s14
  v_add_nc_u32_e32 v3, v3, v31
  v_lshlrev_b32_e32 v31, 4, v30
  v_add_nc_u32_e32 v4, 8, v31
  v_add_nc_u32_e32 v4, v3, v4
  v_and_b32_e32 v5, 1, v7
  v_lshlrev_b32_e32 v5, 4, v5
  v_add_nc_u32_e32 v6, 8, v5
  s_mov_b32 s58, 0
.LK_000168:
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  s_mov_b32 s47, 0
.LK_0001ac:
  v_and_b32_e32 v8, 1, v0
  v_lshlrev_b32_e32 v8, 4, v8
  v_add_nc_u32_e32 v8, 16, v8
  v_add_nc_u32_e32 v8, v1, v8
  global_load_b128 v[20:23], v1, s[16:17]
  global_load_b128 v[24:27], v2, s[16:17]
  global_load_b128 v[12:15], v8, s[16:17]
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v28, v20
  v_lshrrev_b32_e32 v20, 16, v20
  v_cvt_f32_f16_e32 v29, v20
  v_and_b32_e32 v30, s50, v21
  v_and_b32_e32 v31, s51, v23
  v_lshrrev_b32_e32 v20, 2, v21
  v_and_b32_e32 v20, s52, v20
  v_or_b32_e32 v31, v31, v20
  v_cmp_le_u32_e32 vcc_lo, 2, v7
  v_cndmask_b32_e32 v20, v30, v31, vcc_lo
  v_and_b32_e32 v30, s50, v22
  v_lshrrev_b32_e32 v31, 4, v23
  v_and_b32_e32 v31, s51, v31
  v_lshrrev_b32_e32 v21, 2, v22
  v_and_b32_e32 v21, s52, v21
  v_or_b32_e32 v31, v31, v21
  v_cndmask_b32_e32 v23, v30, v31, vcc_lo
  v_bfe_u32 v21, v20, v5, 8
  v_bfe_u32 v22, v23, v5, 8
  v_bfe_u32 v30, v20, v6, 8
  v_bfe_u32 v31, v23, v6, 8
  v_cvt_f32_u32_e32 v21, v21
  v_cvt_f32_u32_e32 v22, v22
  v_cvt_f32_u32_e32 v30, v30
  v_cvt_f32_u32_e32 v31, v31
  v_mul_f32_e32 v20, v28, v21
  v_mul_f32_e32 v21, v29, v22
  v_mul_f32_e32 v22, v28, v30
  v_mul_f32_e32 v23, v29, v31
  v_lshlrev_b32_e32 v8, 1, v7
  v_add_nc_u32_e32 v9, 1, v8
  v_lshrrev_b32_e32 v28, 4, v24
  v_and_b32_e32 v28, s51, v28
  v_lshrrev_b32_e32 v10, v9, v12
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v28, v28, v10
  v_lshrrev_b32_e32 v29, 4, v25
  v_and_b32_e32 v29, s51, v29
  v_lshrrev_b32_e32 v10, v9, v13
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v29, v29, v10
  v_lshrrev_b32_e32 v30, 4, v26
  v_and_b32_e32 v30, s51, v30
  v_lshrrev_b32_e32 v10, v9, v14
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v30, v30, v10
  v_lshrrev_b32_e32 v31, 4, v27
  v_and_b32_e32 v31, s51, v31
  v_lshrrev_b32_e32 v10, v9, v15
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v31, v31, v10
  v_and_b32_e32 v24, s51, v24
  v_lshrrev_b32_e32 v10, v8, v12
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v24, v24, v10
  v_and_b32_e32 v25, s51, v25
  v_lshrrev_b32_e32 v10, v8, v13
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v25, v25, v10
  v_and_b32_e32 v26, s51, v26
  v_lshrrev_b32_e32 v10, v8, v14
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v26, v26, v10
  v_and_b32_e32 v27, s51, v27
  v_lshrrev_b32_e32 v10, v8, v15
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v27, v27, v10
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0003c8
  global_load_b64 v[8:9], v3, s[10:11]
  global_load_b128 v[12:15], v4, s[10:11]
  global_load_b64 v[10:11], v3, s[10:11] offset:40
  global_load_b128 v[16:19], v4, s[10:11] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v32, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v32, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v32, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v32, -0.5, v17
.LK_0003c8:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000480
  s_mul_i32 s14, s44, 1
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v33, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v33, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v33, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v33, -0.5, v17
.LK_000480:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000538
  s_mul_i32 s14, s44, 2
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v34, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v34, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v34, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v34, -0.5, v17
.LK_000538:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0005f0
  s_mul_i32 s14, s44, 3
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v35, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v35, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v35, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v35, -0.5, v17
.LK_0005f0:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0006a8
  s_mul_i32 s14, s44, 4
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v36, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v36, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v36, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v36, -0.5, v17
.LK_0006a8:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000760
  s_mul_i32 s14, s44, 5
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v37, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v37, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v37, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v37, -0.5, v17
.LK_000760:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000818
  s_mul_i32 s14, s44, 6
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v38, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v38, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v38, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v38, -0.5, v17
.LK_000818:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0008d0
  s_mul_i32 s14, s44, 7
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v39, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v39, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v39, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v39, -0.5, v17
.LK_0008d0:
  v_and_b32_e32 v8, 1, v0
  v_lshlrev_b32_e32 v8, 4, v8
  v_add_nc_u32_e32 v8, 16, v8
  v_add_nc_u32_e32 v8, v1, v8
  global_load_b128 v[20:23], v1, s[24:25]
  global_load_b128 v[24:27], v2, s[24:25]
  global_load_b128 v[12:15], v8, s[24:25]
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v28, v20
  v_lshrrev_b32_e32 v20, 16, v20
  v_cvt_f32_f16_e32 v29, v20
  v_and_b32_e32 v30, s50, v21
  v_and_b32_e32 v31, s51, v23
  v_lshrrev_b32_e32 v20, 2, v21
  v_and_b32_e32 v20, s52, v20
  v_or_b32_e32 v31, v31, v20
  v_cmp_le_u32_e32 vcc_lo, 2, v7
  v_cndmask_b32_e32 v20, v30, v31, vcc_lo
  v_and_b32_e32 v30, s50, v22
  v_lshrrev_b32_e32 v31, 4, v23
  v_and_b32_e32 v31, s51, v31
  v_lshrrev_b32_e32 v21, 2, v22
  v_and_b32_e32 v21, s52, v21
  v_or_b32_e32 v31, v31, v21
  v_cndmask_b32_e32 v23, v30, v31, vcc_lo
  v_bfe_u32 v21, v20, v5, 8
  v_bfe_u32 v22, v23, v5, 8
  v_bfe_u32 v30, v20, v6, 8
  v_bfe_u32 v31, v23, v6, 8
  v_cvt_f32_u32_e32 v21, v21
  v_cvt_f32_u32_e32 v22, v22
  v_cvt_f32_u32_e32 v30, v30
  v_cvt_f32_u32_e32 v31, v31
  v_mul_f32_e32 v20, v28, v21
  v_mul_f32_e32 v21, v29, v22
  v_mul_f32_e32 v22, v28, v30
  v_mul_f32_e32 v23, v29, v31
  v_lshlrev_b32_e32 v8, 1, v7
  v_add_nc_u32_e32 v9, 1, v8
  v_lshrrev_b32_e32 v28, 4, v24
  v_and_b32_e32 v28, s51, v28
  v_lshrrev_b32_e32 v10, v9, v12
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v28, v28, v10
  v_lshrrev_b32_e32 v29, 4, v25
  v_and_b32_e32 v29, s51, v29
  v_lshrrev_b32_e32 v10, v9, v13
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v29, v29, v10
  v_lshrrev_b32_e32 v30, 4, v26
  v_and_b32_e32 v30, s51, v30
  v_lshrrev_b32_e32 v10, v9, v14
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v30, v30, v10
  v_lshrrev_b32_e32 v31, 4, v27
  v_and_b32_e32 v31, s51, v31
  v_lshrrev_b32_e32 v10, v9, v15
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v31, v31, v10
  v_and_b32_e32 v24, s51, v24
  v_lshrrev_b32_e32 v10, v8, v12
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v24, v24, v10
  v_and_b32_e32 v25, s51, v25
  v_lshrrev_b32_e32 v10, v8, v13
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v25, v25, v10
  v_and_b32_e32 v26, s51, v26
  v_lshrrev_b32_e32 v10, v8, v14
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v26, v26, v10
  v_and_b32_e32 v27, s51, v27
  v_lshrrev_b32_e32 v10, v8, v15
  v_and_b32_e32 v10, s55, v10
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32 v27, v27, v10
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000aec
  global_load_b64 v[8:9], v3, s[10:11]
  global_load_b128 v[12:15], v4, s[10:11]
  global_load_b64 v[10:11], v3, s[10:11] offset:40
  global_load_b128 v[16:19], v4, s[10:11] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v40, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v40, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v40, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v40, -0.5, v17
.LK_000aec:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000ba4
  s_mul_i32 s14, s44, 1
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v41, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v41, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v41, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v41, -0.5, v17
.LK_000ba4:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000c5c
  s_mul_i32 s14, s44, 2
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v42, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v42, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v42, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v42, -0.5, v17
.LK_000c5c:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000d14
  s_mul_i32 s14, s44, 3
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v43, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v43, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v43, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v43, -0.5, v17
.LK_000d14:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000dcc
  s_mul_i32 s14, s44, 4
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v44, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v44, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v44, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v44, -0.5, v17
.LK_000dcc:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000e84
  s_mul_i32 s14, s44, 5
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v45, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v45, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v45, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v45, -0.5, v17
.LK_000e84:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000f3c
  s_mul_i32 s14, s44, 6
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v46, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v46, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v46, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v46, -0.5, v17
.LK_000f3c:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000ff4
  s_mul_i32 s14, s44, 7
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b64 v[8:9], v3, s[56:57]
  global_load_b128 v[12:15], v4, s[56:57]
  global_load_b64 v[10:11], v3, s[56:57] offset:40
  global_load_b128 v[16:19], v4, s[56:57] offset:40
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v47, v13, v12
  v_mul_f32_e32 v13, v21, v9
  v_fmac_f32_e32 v47, -0.5, v13
  v_dot4_i32_iu8 v16, v16, v28, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v17, v29, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v18, v30, v16 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v16, v19, v31, v16 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v16, v16
  v_mul_f32_e32 v17, v22, v10
  v_fmac_f32_e32 v47, v17, v16
  v_mul_f32_e32 v17, v23, v11
  v_fmac_f32_e32 v47, -0.5, v17
.LK_000ff4:
  v_add_nc_u32_e32 v1, s53, v1
  v_add_nc_u32_e32 v2, s53, v2
  v_add_nc_u32_e32 v3, s54, v3
  v_add_nc_u32_e32 v4, s54, v4
  s_add_co_u32 s47, s47, 1
  s_cmp_lt_u32 s47, s42
  s_cbranch_scc1 .LK_0001ac
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0010b0
  v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v40, v40, v40 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v40, v40, v40 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v40, v40, v40 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v40, v40, v40 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v32
  ds_bpermute_b32 v10, v8, v40
  s_wait_dscnt 0x0
  v_add_f32_e32 v32, v32, v9
  v_add_f32_e32 v40, v40, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v32
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v32, v8
  v_mul_f32_e32 v8, v8, v40
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8
  s_mov_b32 exec_lo, s14
.LK_0010b0:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001154
  v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v41, v41, v41 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v41, v41, v41 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v41, v41, v41 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v41, v41, v41 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v33
  ds_bpermute_b32 v10, v8, v41
  s_wait_dscnt 0x0
  v_add_f32_e32 v33, v33, v9
  v_add_f32_e32 v41, v41, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v33
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v33, v8
  v_mul_f32_e32 v8, v8, v41
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:128
  s_mov_b32 exec_lo, s14
.LK_001154:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0011f8
  v_add_f32_dpp v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v42, v42, v42 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v42, v42, v42 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v42, v42, v42 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v34
  ds_bpermute_b32 v10, v8, v42
  s_wait_dscnt 0x0
  v_add_f32_e32 v34, v34, v9
  v_add_f32_e32 v42, v42, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v34
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v34, v8
  v_mul_f32_e32 v8, v8, v42
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:256
  s_mov_b32 exec_lo, s14
.LK_0011f8:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00129c
  v_add_f32_dpp v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v43, v43, v43 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v43, v43, v43 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v43, v43, v43 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v35
  ds_bpermute_b32 v10, v8, v43
  s_wait_dscnt 0x0
  v_add_f32_e32 v35, v35, v9
  v_add_f32_e32 v43, v43, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v35
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v35, v8
  v_mul_f32_e32 v8, v8, v43
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:384
  s_mov_b32 exec_lo, s14
.LK_00129c:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001340
  v_add_f32_dpp v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v36
  ds_bpermute_b32 v10, v8, v44
  s_wait_dscnt 0x0
  v_add_f32_e32 v36, v36, v9
  v_add_f32_e32 v44, v44, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v36
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v36, v8
  v_mul_f32_e32 v8, v8, v44
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:512
  s_mov_b32 exec_lo, s14
.LK_001340:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0013e4
  v_add_f32_dpp v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v37
  ds_bpermute_b32 v10, v8, v45
  s_wait_dscnt 0x0
  v_add_f32_e32 v37, v37, v9
  v_add_f32_e32 v45, v45, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v37
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v37, v8
  v_mul_f32_e32 v8, v8, v45
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:640
  s_mov_b32 exec_lo, s14
.LK_0013e4:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001488
  v_add_f32_dpp v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v38
  ds_bpermute_b32 v10, v8, v46
  s_wait_dscnt 0x0
  v_add_f32_e32 v38, v38, v9
  v_add_f32_e32 v46, v46, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v38
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v38, v8
  v_mul_f32_e32 v8, v8, v46
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:768
  s_mov_b32 exec_lo, s14
.LK_001488:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00152c
  v_add_f32_dpp v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v8, 64
  ds_bpermute_b32 v9, v8, v39
  ds_bpermute_b32 v10, v8, v47
  s_wait_dscnt 0x0
  v_add_f32_e32 v39, v39, v9
  v_add_f32_e32 v47, v47, v10
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  v_mul_f32_e32 v8, 0xbfb8aa3b, v39
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v39, v8
  v_mul_f32_e32 v8, v8, v47
  v_mov_b32_e32 v9, s59
  ds_store_b32 v9, v8 offset:896
  s_mov_b32 exec_lo, s14
.LK_00152c:
  s_add_co_u32 s58, s58, 1
  s_cmp_lt_u32 s58, 4
  s_cbranch_scc0 .LK_001560
  s_add_co_u32 s59, s59, 4
  s_add_co_u32 s16, s16, s13
  s_add_co_ci_u32 s17, s17, 0
  s_add_co_u32 s24, s24, s13
  s_add_co_ci_u32 s25, s25, 0
  v_add_nc_u32_e32 v1, s60, v1
  v_add_nc_u32_e32 v2, s60, v2
  v_add_nc_u32_e32 v3, s61, v3
  v_add_nc_u32_e32 v4, s61, v4
  s_branch .LK_000168
.LK_001560:
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .LK_001578
  s_endpgm
.LK_001578:
  s_mul_i32 s46, s43, 40
  v_lshlrev_b32_e32 v1, 2, v0
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001764
  ds_load_b32 v2, v1
  s_wait_dscnt 0x0
  s_and_b32 s48, s41, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_001764:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00195c
  ds_load_b32 v2, v1 offset:128
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 4
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x1400
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_00195c:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001b54
  ds_load_b32 v2, v1 offset:256
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 8
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x2800
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_001b54:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001d4c
  ds_load_b32 v2, v1 offset:384
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 12
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x3c00
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_001d4c:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001f44
  ds_load_b32 v2, v1 offset:512
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 16
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x5000
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_001f44:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00213c
  ds_load_b32 v2, v1 offset:640
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 20
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x6400
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_00213c:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_002334
  ds_load_b32 v2, v1 offset:768
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 24
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x7800
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_002334:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00252c
  ds_load_b32 v2, v1 offset:896
  s_wait_dscnt 0x0
  s_lshr_b32 s48, s41, 28
  s_and_b32 s48, s48, 7
  s_mov_b32 s49, 0x280
  s_mul_i32 s48, s48, s49
  s_add_co_u32 s48, s48, s46
  s_mov_b32 s49, 0x8c00
  s_add_co_u32 s48, s48, s49
  s_add_co_u32 s48, s4, s48
  s_add_co_ci_u32 s49, s5, 0
  v_and_b32_e32 v8, 31, v0
  v_lshrrev_b32_e32 v9, 5, v0
  v_readfirstlane_b32 s52, v9
  s_mul_i32 s52, s52, 40
  s_add_co_u32 s50, s48, s52
  s_add_co_ci_u32 s51, s49, 0
  s_mov_b32 s52, 0x7fffffff
  v_and_b32_e32 v9, s52, v2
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
  v_mul_f32_e32 v11, v2, v10
  v_rndne_f32_e32 v11, v11
  s_mov_b32 s52, 0x42fe0000
  s_mov_b32 s53, 0xc2fe0000
  v_min_num_f32_e32 v11, s52, v11
  v_max_num_f32_e32 v11, s53, v11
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
  s_mov_b32 s52, 0xff
  v_and_b32_e32 v13, s52, v13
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
  s_and_saveexec_b32 s54, vcc_lo
  global_store_b32 v10, v16, s[50:51] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s55, vcc_lo
  global_store_b32 v10, v12, s[50:51]
  global_store_b32 v10, v14, s[50:51] offset:4
  s_mov_b32 exec_lo, s54
.LK_00252c:
  s_endpgm
.Lk_moe_gu_q5k_b8_sr_q8_end:
.size k_moe_gu_q5k_b8_sr_q8, .Lk_moe_gu_q5k_b8_sr_q8_end-k_moe_gu_q5k_b8_sr_q8

.rodata
.p2align 6
.amdhsa_kernel k_moe_gu_q5k_b8_sr_q8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 1024
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 64
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
