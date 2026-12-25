// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_moe_gu_iq4xs_b8_sr_q8.asm) for gfx1201
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_moe_gu_iq4xs_b8_sr_q8
.p2align 8
.type k_moe_gu_iq4xs_b8_sr_q8,@function
k_moe_gu_iq4xs_b8_sr_q8:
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
  s_mov_b32 s14, 0xbfad9881
  s_mov_b32 s15, 0xf6eaddcf
  s_mov_b32 s18, 0x26190d01
  s_mov_b32 s19, 0x71594535
  v_lshrrev_b32_e32 v28, 2, v0
  v_mov_b32_e32 v29, s15
  v_mov_b32_e32 v30, s18
  v_mov_b32_e32 v31, s19
  v_mov_b32_e32 v7, s14
  v_cmp_eq_u32_e32 vcc_lo, 1, v28
  v_cndmask_b32_e32 v7, v7, v29, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 2, v28
  v_cndmask_b32_e32 v7, v7, v30, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 3, v28
  v_cndmask_b32_e32 v7, v7, v31, vcc_lo
  v_and_b32_e32 v28, 3, v0
  v_lshlrev_b32_e32 v28, 3, v28
  v_bfe_u32 v7, v7, v28, 8
  s_lshr_b32 s12, s38, 8
  s_lshr_b32 s42, s38, 10
  s_mov_b32 s14, 0x88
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
  s_mov_b32 s53, 0x220
  s_mov_b32 s54, 0x500
  s_mul_i32 s60, s42, s53
  s_sub_co_u32 s60, 0, s60
  s_mul_i32 s61, s42, s54
  s_sub_co_u32 s61, 0, s61
  v_lshrrev_b32_e32 v28, 3, v0
  v_and_b32_e32 v29, 7, v0
  s_mov_b32 s14, 0x88
  v_mul_lo_u32 v1, v28, s14
  v_lshlrev_b32_e32 v30, 4, v29
  v_add_nc_u32_e32 v2, 8, v30
  v_add_nc_u32_e32 v2, v1, v2
  s_mov_b32 s14, 0x140
  v_mul_lo_u32 v3, v28, s14
  v_mul_lo_u32 v30, v29, 40
  v_add_nc_u32_e32 v3, v3, v30
  v_lshlrev_b32_e32 v4, 2, v29
  v_lshlrev_b32_e32 v5, 1, v29
  v_mov_b32_e32 v6, 32
  s_mov_b32 s58, 0
.LK_000188:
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
.LK_0001cc:
  global_load_b64 v[20:21], v1, s[16:17]
  global_load_b128 v[12:15], v2, s[16:17]
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v16, v20
  v_lshrrev_b32_e32 v17, 16, v20
  v_lshrrev_b32_e32 v18, v4, v21
  v_and_b32_e32 v18, 15, v18
  v_lshrrev_b32_e32 v17, v5, v17
  v_and_b32_e32 v17, 3, v17
  v_lshlrev_b32_e32 v17, 4, v17
  v_or_b32_e32 v18, v18, v17
  v_sub_nc_u32_e32 v18, v18, v6
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32 v20, v16, v18
  v_and_b32_e32 v21, 15, v12
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v12, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v12, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v12, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v24, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v24, v24, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v24, v24, v19
  v_and_b32_e32 v21, 15, v13
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v13, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v13, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v13, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v25, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v25, v25, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v25, v25, v19
  v_and_b32_e32 v21, 15, v14
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v14, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v14, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v14, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v26, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v26, v26, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v26, v26, v19
  v_and_b32_e32 v21, 15, v15
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v15, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v15, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v15, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v27, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v27, v27, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v27, v27, v19
  v_bfe_u32 v21, v12, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v12, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v12, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v12, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v28, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v28, v28, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v28, v28, v19
  v_bfe_u32 v21, v13, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v13, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v13, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v13, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v29, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v29, v29, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v29, v29, v19
  v_bfe_u32 v21, v14, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v14, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v14, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v14, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v30, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v30, v30, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v30, v30, v19
  v_bfe_u32 v21, v15, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v15, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v15, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v15, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v31, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v31, v31, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v31, v31, v19
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0005e4
  global_load_b32 v8, v3, s[10:11]
  global_load_b128 v[12:15], v3, s[10:11] offset:8
  global_load_b128 v[16:19], v3, s[10:11] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v32, v13, v12
.LK_0005e4:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000674
  s_mul_i32 s14, s44, 1
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v33, v13, v12
.LK_000674:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000704
  s_mul_i32 s14, s44, 2
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v34, v13, v12
.LK_000704:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000794
  s_mul_i32 s14, s44, 3
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v35, v13, v12
.LK_000794:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000824
  s_mul_i32 s14, s44, 4
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v36, v13, v12
.LK_000824:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0008b4
  s_mul_i32 s14, s44, 5
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v37, v13, v12
.LK_0008b4:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000944
  s_mul_i32 s14, s44, 6
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v38, v13, v12
.LK_000944:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0009d4
  s_mul_i32 s14, s44, 7
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v39, v13, v12
.LK_0009d4:
  global_load_b64 v[20:21], v1, s[24:25]
  global_load_b128 v[12:15], v2, s[24:25]
  s_wait_loadcnt 0x0
  v_cvt_f32_f16_e32 v16, v20
  v_lshrrev_b32_e32 v17, 16, v20
  v_lshrrev_b32_e32 v18, v4, v21
  v_and_b32_e32 v18, 15, v18
  v_lshrrev_b32_e32 v17, v5, v17
  v_and_b32_e32 v17, 3, v17
  v_lshlrev_b32_e32 v17, 4, v17
  v_or_b32_e32 v18, v18, v17
  v_sub_nc_u32_e32 v18, v18, v6
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32 v20, v16, v18
  v_and_b32_e32 v21, 15, v12
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v12, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v12, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v12, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v24, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v24, v24, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v24, v24, v19
  v_and_b32_e32 v21, 15, v13
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v13, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v13, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v13, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v25, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v25, v25, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v25, v25, v19
  v_and_b32_e32 v21, 15, v14
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v14, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v14, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v14, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v26, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v26, v26, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v26, v26, v19
  v_and_b32_e32 v21, 15, v15
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v15, 8, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v15, 16, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v15, 24, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v27, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v27, v27, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v27, v27, v19
  v_bfe_u32 v21, v12, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v12, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v12, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v12, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v28, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v28, v28, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v28, v28, v19
  v_bfe_u32 v21, v13, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v13, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v13, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v13, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v29, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v29, v29, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v29, v29, v19
  v_bfe_u32 v21, v14, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v14, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v14, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v14, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v30, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v30, v30, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v30, v30, v19
  v_bfe_u32 v21, v15, 4, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v16, v21, v7
  v_bfe_u32 v21, v15, 12, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v17, v21, v7
  v_bfe_u32 v21, v15, 20, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v18, v21, v7
  v_bfe_u32 v21, v15, 28, 4
  v_lshlrev_b32_e32 v21, 2, v21
  ds_bpermute_b32 v19, v21, v7
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v17, 8, v17
  v_or_b32_e32 v31, v16, v17
  v_lshlrev_b32_e32 v18, 16, v18
  v_or_b32_e32 v31, v31, v18
  v_lshlrev_b32_e32 v19, 24, v19
  v_or_b32_e32 v31, v31, v19
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000dec
  global_load_b32 v8, v3, s[10:11]
  global_load_b128 v[12:15], v3, s[10:11] offset:8
  global_load_b128 v[16:19], v3, s[10:11] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v40, v13, v12
.LK_000dec:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000e7c
  s_mul_i32 s14, s44, 1
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v41, v13, v12
.LK_000e7c:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000f0c
  s_mul_i32 s14, s44, 2
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v42, v13, v12
.LK_000f0c:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_000f9c
  s_mul_i32 s14, s44, 3
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v43, v13, v12
.LK_000f9c:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00102c
  s_mul_i32 s14, s44, 4
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v44, v13, v12
.LK_00102c:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0010bc
  s_mul_i32 s14, s44, 5
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v45, v13, v12
.LK_0010bc:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00114c
  s_mul_i32 s14, s44, 6
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v46, v13, v12
.LK_00114c:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0011dc
  s_mul_i32 s14, s44, 7
  s_add_co_u32 s56, s10, s14
  s_add_co_ci_u32 s57, s11, 0
  global_load_b32 v8, v3, s[56:57]
  global_load_b128 v[12:15], v3, s[56:57] offset:8
  global_load_b128 v[16:19], v3, s[56:57] offset:24
  s_wait_loadcnt 0x0
  v_dot4_i32_iu8 v12, v12, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v13, v25, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v14, v26, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v15, v27, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v16, v28, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v17, v29, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v18, v30, v12 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v12, v19, v31, v12 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v12, v12
  v_mul_f32_e32 v13, v20, v8
  v_fmac_f32_e32 v47, v13, v12
.LK_0011dc:
  v_add_nc_u32_e32 v1, s53, v1
  v_add_nc_u32_e32 v2, s53, v2
  v_add_nc_u32_e32 v3, s54, v3
  s_add_co_u32 s47, s47, 1
  s_cmp_lt_u32 s47, s42
  s_cbranch_scc1 .LK_0001cc
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001294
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
.LK_001294:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001338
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
.LK_001338:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0013dc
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
.LK_0013dc:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001480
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
.LK_001480:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001524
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
.LK_001524:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_0015c8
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
.LK_0015c8:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00166c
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
.LK_00166c:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001710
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
.LK_001710:
  s_add_co_u32 s58, s58, 1
  s_cmp_lt_u32 s58, 4
  s_cbranch_scc0 .LK_001740
  s_add_co_u32 s59, s59, 4
  s_add_co_u32 s16, s16, s13
  s_add_co_ci_u32 s17, s17, 0
  s_add_co_u32 s24, s24, s13
  s_add_co_ci_u32 s25, s25, 0
  v_add_nc_u32_e32 v1, s60, v1
  v_add_nc_u32_e32 v2, s60, v2
  v_add_nc_u32_e32 v3, s61, v3
  s_branch .LK_000188
.LK_001740:
  s_wait_dscnt 0x0
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .LK_001758
  s_endpgm
.LK_001758:
  s_mul_i32 s46, s43, 40
  v_lshlrev_b32_e32 v1, 2, v0
  s_and_b32 s14, s40, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001944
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
.LK_001944:
  s_lshr_b32 s14, s40, 1
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001b3c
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
.LK_001b3c:
  s_lshr_b32 s14, s40, 2
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001d34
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
.LK_001d34:
  s_lshr_b32 s14, s40, 3
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_001f2c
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
.LK_001f2c:
  s_lshr_b32 s14, s40, 4
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_002124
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
.LK_002124:
  s_lshr_b32 s14, s40, 5
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00231c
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
.LK_00231c:
  s_lshr_b32 s14, s40, 6
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_002514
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
.LK_002514:
  s_lshr_b32 s14, s40, 7
  s_and_b32 s14, s14, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .LK_00270c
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
.LK_00270c:
  s_endpgm
.Lk_moe_gu_iq4xs_b8_sr_q8_end:
.size k_moe_gu_iq4xs_b8_sr_q8, .Lk_moe_gu_iq4xs_b8_sr_q8_end-k_moe_gu_iq4xs_b8_sr_q8

.rodata
.p2align 6
.amdhsa_kernel k_moe_gu_iq4xs_b8_sr_q8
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
