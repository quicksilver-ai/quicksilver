// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_moe_dn_q5k_b8_pipe.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_moe_dn_q5k_b8_pipe
.p2align 8
.type k_moe_dn_q5k_b8_pipe,@function
k_moe_dn_q5k_b8_pipe:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[28:35], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s40, s6
  s_mov_b32 s41, s7
  s_mov_b32 s17, 0x160
  s_mul_i32 s39, s2, s17
  s_mov_b32 s50, 0x3f3f3f3f
  s_mov_b32 s51, 0xf0f0f0f
  s_mov_b32 s52, 0x30303030
  s_mov_b32 s53, 0xbe800000
  s_mov_b32 s54, 0x1010101
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  v_lshrrev_b32_e32 v40, 4, v0
  v_and_b32_e32 v41, 15, v0
  v_lshrrev_b32_e32 v8, 2, v41
  v_and_b32_e32 v42, 3, v41
  s_mov_b32 s14, 0xb0
  v_mul_lo_u32 v1, v40, s14
  v_lshlrev_b32_e32 v43, 3, v41
  v_add_nc_u32_e32 v2, 48, v43
  v_add_nc_u32_e32 v2, v1, v2
  v_lshlrev_b32_e32 v43, 3, v42
  v_add_nc_u32_e32 v3, 16, v43
  v_add_nc_u32_e32 v3, v1, v3
  s_mov_b32 s14, 0x140
  v_mul_lo_u32 v4, v40, s14
  s_mov_b32 s14, 0x50
  v_mul_lo_u32 v43, v8, s14
  v_add_nc_u32_e32 v4, v4, v43
  v_lshlrev_b32_e32 v43, 3, v42
  v_add_nc_u32_e32 v5, 8, v43
  v_add_nc_u32_e32 v5, v4, v5
  v_and_b32_e32 v6, 1, v8
  v_lshlrev_b32_e32 v6, 4, v6
  v_add_nc_u32_e32 v7, 8, v6
  v_lshlrev_b32_e32 v9, 1, v8
  v_add_nc_u32_e32 v10, 1, v9
  s_load_b32 s35, s[28:29], 0x0
  s_load_b32 s36, s[30:31], 0x0
  s_load_b32 s37, s[32:33], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s35, -1
  s_cbranch_scc1 .LK_000600
  s_mul_i32 s14, s35, s34
  s_add_u32 s6, s40, s14
  s_addc_u32 s7, s41, 0
  s_add_u32 s6, s6, s39
  s_addc_u32 s7, s7, 0
  global_load_b128 v[11:14], v1, s[6:7]
  global_load_b64 v[20:21], v2, s[6:7]
  global_load_b64 v[22:23], v3, s[6:7]
  s_mov_b32 s38, 1
  s_load_b32 s42, s[28:29], 0x4
  s_load_b32 s43, s[30:31], 0x4
  s_load_b32 s44, s[32:33], 0x4
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
.LK_000170:
  v_cvt_f32_f16_e32 v40, v11
  v_lshrrev_b32_e32 v11, 16, v11
  v_cvt_f32_f16_e32 v41, v11
  v_and_b32_e32 v42, s50, v12
  v_and_b32_e32 v43, s51, v14
  v_lshrrev_b32_e32 v11, 2, v12
  v_and_b32_e32 v11, s52, v11
  v_or_b32_e32 v43, v43, v11
  v_cmp_le_u32_e32 vcc_lo, 2, v8
  v_cndmask_b32_e32 v11, v42, v43, vcc_lo
  v_and_b32_e32 v42, s50, v13
  v_lshrrev_b32_e32 v43, 4, v14
  v_and_b32_e32 v43, s51, v43
  v_lshrrev_b32_e32 v12, 2, v13
  v_and_b32_e32 v12, s52, v12
  v_or_b32_e32 v43, v43, v12
  v_cndmask_b32_e32 v14, v42, v43, vcc_lo
  v_bfe_u32 v16, v11, v6, 8
  v_bfe_u32 v17, v14, v6, 8
  v_bfe_u32 v18, v11, v7, 8
  v_bfe_u32 v19, v14, v7, 8
  v_cvt_f32_u32_e32 v16, v16
  v_cvt_f32_u32_e32 v17, v17
  v_cvt_f32_u32_e32 v18, v18
  v_cvt_f32_u32_e32 v19, v19
  v_mul_f32_e32 v16, v40, v16
  v_mul_f32_e32 v17, v41, v17
  v_mul_f32_e32 v18, v40, v18
  v_mul_f32_e32 v19, v41, v19
  v_and_b32_e32 v24, s51, v20
  v_lshrrev_b32_e32 v40, v9, v22
  v_and_b32_e32 v40, s54, v40
  v_lshlrev_b32_e32 v40, 4, v40
  v_or_b32_e32 v24, v24, v40
  v_lshrrev_b32_e32 v26, 4, v20
  v_and_b32_e32 v26, s51, v26
  v_lshrrev_b32_e32 v40, v10, v22
  v_and_b32_e32 v40, s54, v40
  v_lshlrev_b32_e32 v40, 4, v40
  v_or_b32_e32 v26, v26, v40
  v_and_b32_e32 v25, s51, v21
  v_lshrrev_b32_e32 v40, v9, v23
  v_and_b32_e32 v40, s54, v40
  v_lshlrev_b32_e32 v40, 4, v40
  v_or_b32_e32 v25, v25, v40
  v_lshrrev_b32_e32 v27, 4, v21
  v_and_b32_e32 v27, s51, v27
  v_lshrrev_b32_e32 v40, v10, v23
  v_and_b32_e32 v40, s54, v40
  v_lshlrev_b32_e32 v40, 4, v40
  v_or_b32_e32 v27, v27, v40
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000268
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_000268:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00027c
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_00027c:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00028c
  s_add_u32 s45, s45, 1
.LK_00028c:
  s_lshl_b32 s14, s45, 2
  s_lshr_b32 s46, s37, s14
  s_and_b32 s46, s46, 7
  s_lshl_b32 s14, s45, 3
  s_or_b32 s46, s14, s46
  s_lshl_b32 s14, s46, 2
  s_add_u32 s48, s10, s14
  s_addc_u32 s49, s11, 0
  s_load_b32 s47, s[48:49], 0x0
  s_mov_b32 s14, 0x280
  s_mul_i32 s14, s46, s14
  s_add_u32 s48, s8, s14
  s_addc_u32 s49, s9, 0
  global_load_b64 v[28:29], v4, s[48:49]
  global_load_b64 v[36:37], v5, s[48:49]
  global_load_b64 v[30:31], v4, s[48:49] offset:40
  global_load_b64 v[38:39], v5, s[48:49] offset:40
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000344
  s_mul_i32 s14, s42, s34
  s_add_u32 s6, s40, s14
  s_addc_u32 s7, s41, 0
  s_add_u32 s6, s6, s39
  s_addc_u32 s7, s7, 0
  global_load_b128 v[11:14], v1, s[6:7]
  global_load_b64 v[20:21], v2, s[6:7]
  global_load_b64 v[22:23], v3, s[6:7]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(3)
  s_branch .LK_00034c
.LK_000344:
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
.LK_00034c:
  v_dot4_i32_iu8 v40, v36, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v40, v37, v25, v40 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_mul_f32_e32 v41, v16, v28
  v_mul_f32_e32 v42, v41, v40
  v_mul_f32_e32 v41, v17, v29
  v_fmac_f32_e32 v42, s53, v41
  v_dot4_i32_iu8 v40, v38, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v40, v39, v27, v40 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_mul_f32_e32 v41, v18, v30
  v_fmac_f32_e32 v42, v41, v40
  v_mul_f32_e32 v41, v19, v31
  v_fmac_f32_e32 v42, s53, v41
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_0003d4
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_0003bc
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_0003b4
  v_fmac_f32_e32 v32, s47, v42
  s_branch .LK_000408
.LK_0003b4:
  v_fmac_f32_e32 v33, s47, v42
  s_branch .LK_000408
.LK_0003bc:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_0003cc
  v_fmac_f32_e32 v34, s47, v42
  s_branch .LK_000408
.LK_0003cc:
  v_fmac_f32_e32 v35, s47, v42
  s_branch .LK_000408
.LK_0003d4:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_0003f4
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_0003ec
  v_fmac_f32_e32 v44, s47, v42
  s_branch .LK_000408
.LK_0003ec:
  v_fmac_f32_e32 v45, s47, v42
  s_branch .LK_000408
.LK_0003f4:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_000404
  v_fmac_f32_e32 v46, s47, v42
  s_branch .LK_000408
.LK_000404:
  v_fmac_f32_e32 v47, s47, v42
.LK_000408:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .LK_000598
.LK_000418:
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000434
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_000434:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000448
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_000448:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000458
  s_add_u32 s45, s45, 1
.LK_000458:
  s_lshl_b32 s14, s45, 2
  s_lshr_b32 s46, s37, s14
  s_and_b32 s46, s46, 7
  s_lshl_b32 s14, s45, 3
  s_or_b32 s46, s14, s46
  s_lshl_b32 s14, s46, 2
  s_add_u32 s48, s10, s14
  s_addc_u32 s49, s11, 0
  s_load_b32 s47, s[48:49], 0x0
  s_mov_b32 s14, 0x280
  s_mul_i32 s14, s46, s14
  s_add_u32 s48, s8, s14
  s_addc_u32 s49, s9, 0
  global_load_b64 v[28:29], v4, s[48:49]
  global_load_b64 v[36:37], v5, s[48:49]
  global_load_b64 v[30:31], v4, s[48:49] offset:40
  global_load_b64 v[38:39], v5, s[48:49] offset:40
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8 v40, v36, v24, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v40, v37, v25, v40 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_mul_f32_e32 v41, v16, v28
  v_mul_f32_e32 v42, v41, v40
  v_mul_f32_e32 v41, v17, v29
  v_fmac_f32_e32 v42, s53, v41
  v_dot4_i32_iu8 v40, v38, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v40, v39, v27, v40 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_mul_f32_e32 v41, v18, v30
  v_fmac_f32_e32 v42, v41, v40
  v_mul_f32_e32 v41, v19, v31
  v_fmac_f32_e32 v42, s53, v41
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_000554
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_00053c
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_000534
  v_fmac_f32_e32 v32, s47, v42
  s_branch .LK_000588
.LK_000534:
  v_fmac_f32_e32 v33, s47, v42
  s_branch .LK_000588
.LK_00053c:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_00054c
  v_fmac_f32_e32 v34, s47, v42
  s_branch .LK_000588
.LK_00054c:
  v_fmac_f32_e32 v35, s47, v42
  s_branch .LK_000588
.LK_000554:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_000574
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_00056c
  v_fmac_f32_e32 v44, s47, v42
  s_branch .LK_000588
.LK_00056c:
  v_fmac_f32_e32 v45, s47, v42
  s_branch .LK_000588
.LK_000574:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_000584
  v_fmac_f32_e32 v46, s47, v42
  s_branch .LK_000588
.LK_000584:
  v_fmac_f32_e32 v47, s47, v42
.LK_000588:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc0 .LK_000418
.LK_000598:
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000600
  s_mov_b32 s36, s43
  s_mov_b32 s37, s44
  s_add_u32 s38, s38, 1
  s_cmp_lt_u32 s38, 64
  s_cbranch_scc0 .LK_0005f4
  s_lshl_b32 s14, s38, 2
  s_add_u32 s48, s28, s14
  s_addc_u32 s49, s29, 0
  s_load_b32 s42, s[48:49], 0x0
  s_add_u32 s48, s30, s14
  s_addc_u32 s49, s31, 0
  s_load_b32 s43, s[48:49], 0x0
  s_add_u32 s48, s32, s14
  s_addc_u32 s49, s33, 0
  s_load_b32 s44, s[48:49], 0x0
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
  s_branch .LK_000170
.LK_0005f4:
  s_mov_b32 s42, -1
  s_waitcnt vmcnt(0)
  s_branch .LK_000170
.LK_000600:
  v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v40, 64
  ds_bpermute_b32 v24, v40, v32
  ds_bpermute_b32 v25, v40, v33
  ds_bpermute_b32 v26, v40, v34
  ds_bpermute_b32 v27, v40, v35
  ds_bpermute_b32 v28, v40, v44
  ds_bpermute_b32 v29, v40, v45
  ds_bpermute_b32 v30, v40, v46
  ds_bpermute_b32 v31, v40, v47
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v32, v32, v24
  v_add_f32_e32 v33, v33, v25
  v_add_f32_e32 v34, v34, v26
  v_add_f32_e32 v35, v35, v27
  v_add_f32_e32 v44, v44, v28
  v_add_f32_e32 v45, v45, v29
  v_add_f32_e32 v46, v46, v30
  v_add_f32_e32 v47, v47, v31
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s18, s2, 2
  s_add_u32 s4, s4, s18
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v40, 0
  global_store_b32 v40, v32, s[4:5]
  v_add_nc_u32_e32 v15, 0x2000, v40
  global_store_b32 v15, v33, s[4:5]
  v_add_nc_u32_e32 v48, 0x4000, v40
  global_store_b32 v48, v34, s[4:5]
  v_add_nc_u32_e32 v15, 0x6000, v40
  global_store_b32 v15, v35, s[4:5]
  v_add_nc_u32_e32 v48, 0x8000, v40
  global_store_b32 v48, v44, s[4:5]
  v_add_nc_u32_e32 v15, 0xa000, v40
  global_store_b32 v15, v45, s[4:5]
  v_add_nc_u32_e32 v48, 0xc000, v40
  global_store_b32 v48, v46, s[4:5]
  v_add_nc_u32_e32 v15, 0xe000, v40
  global_store_b32 v15, v47, s[4:5]
  s_endpgm
.Lk_moe_dn_q5k_b8_pipe_end:
.size k_moe_dn_q5k_b8_pipe, .Lk_moe_dn_q5k_b8_pipe_end-k_moe_dn_q5k_b8_pipe

.rodata
.p2align 6
.amdhsa_kernel k_moe_dn_q5k_b8_pipe
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 49
    .amdhsa_next_free_sgpr 56
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
