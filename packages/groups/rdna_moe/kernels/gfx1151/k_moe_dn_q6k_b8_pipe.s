// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_moe_dn_q6k_b8_pipe.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_moe_dn_q6k_b8_pipe
.p2align 8
.type k_moe_dn_q6k_b8_pipe,@function
k_moe_dn_q6k_b8_pipe:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[28:35], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s40, s6
  s_mov_b32 s41, s7
  s_mov_b32 s17, 0x1a4
  s_mul_i32 s39, s2, s17
  s_mov_b32 s50, 0xf0f0f0f
  s_mov_b32 s51, 0x3030303
  s_mov_b32 s52, 0x20202020
  s_mov_b32 s53, 0x1f1f1f1f
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_lshrrev_b32_e32 v24, 4, v0
  v_and_b32_e32 v25, 15, v0
  v_lshrrev_b32_e32 v26, 3, v25
  v_lshrrev_b32_e32 v27, 1, v25
  v_and_b32_e32 v27, 3, v27
  v_and_b32_e32 v28, 1, v25
  s_mov_b32 s14, 0xd2
  v_mul_lo_u32 v29, v24, s14
  s_mov_b32 s14, 0xd0
  v_add_nc_u32_e32 v4, s14, v29
  s_mov_b32 s14, 0xc0
  v_add_nc_u32_e32 v3, s14, v29
  v_add_nc_u32_e32 v3, v3, v25
  v_lshlrev_b32_e32 v30, 5, v26
  v_lshlrev_b32_e32 v31, 4, v28
  s_mov_b32 s14, 0x80
  v_add_nc_u32_e32 v2, s14, v29
  v_add_nc_u32_e32 v2, v2, v30
  v_add_nc_u32_e32 v2, v2, v31
  v_lshlrev_b32_e32 v1, 6, v26
  v_and_b32_e32 v30, 1, v27
  v_lshlrev_b32_e32 v30, 5, v30
  v_add_nc_u32_e32 v1, v29, v1
  v_add_nc_u32_e32 v1, v1, v30
  v_add_nc_u32_e32 v1, v1, v31
  v_lshrrev_b32_e32 v6, 1, v27
  v_lshlrev_b32_e32 v6, 2, v6
  v_lshlrev_b32_e32 v7, 1, v27
  s_mov_b32 s14, 0x140
  v_mul_lo_u32 v5, v24, s14
  v_lshlrev_b32_e32 v30, 2, v26
  v_add_nc_u32_e32 v30, v30, v27
  v_mul_lo_u32 v30, v30, 40
  v_add_nc_u32_e32 v5, v5, v30
  v_add_nc_u32_e32 v8, 8, v31
  v_add_nc_u32_e32 v8, v5, v8
  s_load_b32 s35, s[28:29], 0x0
  s_load_b32 s36, s[30:31], 0x0
  s_load_b32 s37, s[32:33], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s35, -1
  s_cbranch_scc1 .LK_000a34
  s_mul_i32 s14, s35, s34
  s_add_u32 s6, s40, s14
  s_addc_u32 s7, s41, 0
  s_add_u32 s6, s6, s39
  s_addc_u32 s7, s7, 0
  global_load_b128 v[12:15], v1, s[6:7]
  global_load_b128 v[16:19], v2, s[6:7]
  global_load_i8 v9, v3, s[6:7]
  global_load_u16 v10, v4, s[6:7]
  s_mov_b32 s38, 1
  s_load_b32 s42, s[28:29], 0x4
  s_load_b32 s43, s[30:31], 0x4
  s_load_b32 s44, s[32:33], 0x4
  s_waitcnt vmcnt(0)
  s_waitcnt lgkmcnt(0)
.LK_0001a8:
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_0001c4
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_0001c4:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_0001d8
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_0001d8:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_0001e8
  s_add_u32 s45, s45, 1
.LK_0001e8:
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
  global_load_b32 v11, v5, s[48:49]
  global_load_b128 v[20:23], v8, s[48:49]
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000288
  s_mul_i32 s14, s42, s34
  s_add_u32 s6, s40, s14
  s_addc_u32 s7, s41, 0
  s_add_u32 s6, s6, s39
  s_addc_u32 s7, s7, 0
  global_load_b128 v[40:43], v1, s[6:7]
  global_load_b128 v[44:47], v2, s[6:7]
  global_load_i8 v26, v3, s[6:7]
  global_load_u16 v27, v4, s[6:7]
.LK_000288:
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32 v9, v10, v9
  v_lshrrev_b32_e32 v12, v6, v12
  v_and_b32_e32 v12, s50, v12
  v_lshrrev_b32_e32 v24, v7, v16
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v12, v12, v24
  v_xor_b32_e32 v24, s52, v12
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v12, s53, v12
  v_or_b32_e32 v12, v12, v24
  v_lshrrev_b32_e32 v13, v6, v13
  v_and_b32_e32 v13, s50, v13
  v_lshrrev_b32_e32 v24, v7, v17
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v13, v13, v24
  v_xor_b32_e32 v24, s52, v13
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v13, s53, v13
  v_or_b32_e32 v13, v13, v24
  v_lshrrev_b32_e32 v14, v6, v14
  v_and_b32_e32 v14, s50, v14
  v_lshrrev_b32_e32 v24, v7, v18
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v14, v14, v24
  v_xor_b32_e32 v24, s52, v14
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v14, s53, v14
  v_or_b32_e32 v14, v14, v24
  v_lshrrev_b32_e32 v15, v6, v15
  v_and_b32_e32 v15, s50, v15
  v_lshrrev_b32_e32 v24, v7, v19
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v15, v15, v24
  v_xor_b32_e32 v24, s52, v15
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v15, s53, v15
  v_or_b32_e32 v15, v15, v24
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000388
  s_waitcnt vmcnt(4)
  s_branch .LK_00038c
.LK_000388:
  s_waitcnt vmcnt(0)
.LK_00038c:
  v_dot4_i32_iu8 v24, v12, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v13, v21, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v14, v22, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v15, v23, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v25, v9, v11
  v_mul_f32_e32 v25, s47, v25
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_0003f8
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_0003e0
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_0003d8
  v_fmac_f32_e32 v32, v25, v24
  s_branch .LK_00042c
.LK_0003d8:
  v_fmac_f32_e32 v33, v25, v24
  s_branch .LK_00042c
.LK_0003e0:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_0003f0
  v_fmac_f32_e32 v34, v25, v24
  s_branch .LK_00042c
.LK_0003f0:
  v_fmac_f32_e32 v35, v25, v24
  s_branch .LK_00042c
.LK_0003f8:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_000418
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_000410
  v_fmac_f32_e32 v36, v25, v24
  s_branch .LK_00042c
.LK_000410:
  v_fmac_f32_e32 v37, v25, v24
  s_branch .LK_00042c
.LK_000418:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_000428
  v_fmac_f32_e32 v38, v25, v24
  s_branch .LK_00042c
.LK_000428:
  v_fmac_f32_e32 v39, v25, v24
.LK_00042c:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .LK_000588
.LK_00043c:
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000458
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_000458:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00046c
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_00046c:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00047c
  s_add_u32 s45, s45, 1
.LK_00047c:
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
  global_load_b32 v11, v5, s[48:49]
  global_load_b128 v[20:23], v8, s[48:49]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8 v24, v12, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v13, v21, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v14, v22, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v15, v23, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v25, v9, v11
  v_mul_f32_e32 v25, s47, v25
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_000544
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_00052c
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_000524
  v_fmac_f32_e32 v32, v25, v24
  s_branch .LK_000578
.LK_000524:
  v_fmac_f32_e32 v33, v25, v24
  s_branch .LK_000578
.LK_00052c:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_00053c
  v_fmac_f32_e32 v34, v25, v24
  s_branch .LK_000578
.LK_00053c:
  v_fmac_f32_e32 v35, v25, v24
  s_branch .LK_000578
.LK_000544:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_000564
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_00055c
  v_fmac_f32_e32 v36, v25, v24
  s_branch .LK_000578
.LK_00055c:
  v_fmac_f32_e32 v37, v25, v24
  s_branch .LK_000578
.LK_000564:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_000574
  v_fmac_f32_e32 v38, v25, v24
  s_branch .LK_000578
.LK_000574:
  v_fmac_f32_e32 v39, v25, v24
.LK_000578:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc0 .LK_00043c
.LK_000588:
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000a34
  s_mov_b32 s36, s43
  s_mov_b32 s37, s44
  s_add_u32 s38, s38, 1
  s_cmp_lt_u32 s38, 64
  s_cbranch_scc0 .LK_0005e4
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
  s_branch .LK_0005ec
.LK_0005e4:
  s_mov_b32 s42, -1
  s_waitcnt vmcnt(0)
.LK_0005ec:
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_000608
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_000608:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00061c
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_00061c:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00062c
  s_add_u32 s45, s45, 1
.LK_00062c:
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
  global_load_b32 v11, v5, s[48:49]
  global_load_b128 v[20:23], v8, s[48:49]
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_0006cc
  s_mul_i32 s14, s42, s34
  s_add_u32 s6, s40, s14
  s_addc_u32 s7, s41, 0
  s_add_u32 s6, s6, s39
  s_addc_u32 s7, s7, 0
  global_load_b128 v[12:15], v1, s[6:7]
  global_load_b128 v[16:19], v2, s[6:7]
  global_load_i8 v9, v3, s[6:7]
  global_load_u16 v10, v4, s[6:7]
.LK_0006cc:
  v_cvt_f32_f16_e32 v27, v27
  v_cvt_f32_i32_e32 v26, v26
  v_mul_f32_e32 v26, v27, v26
  v_lshrrev_b32_e32 v40, v6, v40
  v_and_b32_e32 v40, s50, v40
  v_lshrrev_b32_e32 v24, v7, v44
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v40, v40, v24
  v_xor_b32_e32 v24, s52, v40
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v40, s53, v40
  v_or_b32_e32 v40, v40, v24
  v_lshrrev_b32_e32 v41, v6, v41
  v_and_b32_e32 v41, s50, v41
  v_lshrrev_b32_e32 v24, v7, v45
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v41, v41, v24
  v_xor_b32_e32 v24, s52, v41
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v41, s53, v41
  v_or_b32_e32 v41, v41, v24
  v_lshrrev_b32_e32 v42, v6, v42
  v_and_b32_e32 v42, s50, v42
  v_lshrrev_b32_e32 v24, v7, v46
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v42, v42, v24
  v_xor_b32_e32 v24, s52, v42
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v42, s53, v42
  v_or_b32_e32 v42, v42, v24
  v_lshrrev_b32_e32 v43, v6, v43
  v_and_b32_e32 v43, s50, v43
  v_lshrrev_b32_e32 v24, v7, v47
  v_and_b32_e32 v24, s51, v24
  v_lshlrev_b32_e32 v24, 4, v24
  v_or_b32_e32 v43, v43, v24
  v_xor_b32_e32 v24, s52, v43
  v_and_b32_e32 v24, s52, v24
  v_lshlrev_b32_e32 v25, 1, v24
  v_or_b32_e32 v25, v24, v25
  v_lshlrev_b32_e32 v24, 2, v24
  v_or_b32_e32 v24, v25, v24
  v_and_b32_e32 v43, s53, v43
  v_or_b32_e32 v43, v43, v24
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_0007cc
  s_waitcnt vmcnt(4)
  s_branch .LK_0007d0
.LK_0007cc:
  s_waitcnt vmcnt(0)
.LK_0007d0:
  v_dot4_i32_iu8 v24, v40, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v41, v21, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v42, v22, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v43, v23, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v25, v26, v11
  v_mul_f32_e32 v25, s47, v25
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_00083c
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_000824
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_00081c
  v_fmac_f32_e32 v32, v25, v24
  s_branch .LK_000870
.LK_00081c:
  v_fmac_f32_e32 v33, v25, v24
  s_branch .LK_000870
.LK_000824:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_000834
  v_fmac_f32_e32 v34, v25, v24
  s_branch .LK_000870
.LK_000834:
  v_fmac_f32_e32 v35, v25, v24
  s_branch .LK_000870
.LK_00083c:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_00085c
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_000854
  v_fmac_f32_e32 v36, v25, v24
  s_branch .LK_000870
.LK_000854:
  v_fmac_f32_e32 v37, v25, v24
  s_branch .LK_000870
.LK_00085c:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_00086c
  v_fmac_f32_e32 v38, v25, v24
  s_branch .LK_000870
.LK_00086c:
  v_fmac_f32_e32 v39, v25, v24
.LK_000870:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .LK_0009cc
.LK_000880:
  s_mov_b32 s45, 0
  s_mov_b32 s15, s36
  s_and_b32 s14, s15, 15
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_00089c
  s_add_u32 s45, s45, 4
  s_lshr_b32 s15, s15, 4
.LK_00089c:
  s_and_b32 s14, s15, 3
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_0008b0
  s_add_u32 s45, s45, 2
  s_lshr_b32 s15, s15, 2
.LK_0008b0:
  s_and_b32 s14, s15, 1
  s_cmp_eq_u32 s14, 0
  s_cbranch_scc0 .LK_0008c0
  s_add_u32 s45, s45, 1
.LK_0008c0:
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
  global_load_b32 v11, v5, s[48:49]
  global_load_b128 v[20:23], v8, s[48:49]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8 v24, v40, v20, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v41, v21, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v42, v22, v24 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v24, v43, v23, v24 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32 v25, v26, v11
  v_mul_f32_e32 v25, s47, v25
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc0 .LK_000988
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc0 .LK_000970
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc0 .LK_000968
  v_fmac_f32_e32 v32, v25, v24
  s_branch .LK_0009bc
.LK_000968:
  v_fmac_f32_e32 v33, v25, v24
  s_branch .LK_0009bc
.LK_000970:
  s_cmp_eq_u32 s45, 2
  s_cbranch_scc0 .LK_000980
  v_fmac_f32_e32 v34, v25, v24
  s_branch .LK_0009bc
.LK_000980:
  v_fmac_f32_e32 v35, v25, v24
  s_branch .LK_0009bc
.LK_000988:
  s_cmp_lt_u32 s45, 6
  s_cbranch_scc0 .LK_0009a8
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .LK_0009a0
  v_fmac_f32_e32 v36, v25, v24
  s_branch .LK_0009bc
.LK_0009a0:
  v_fmac_f32_e32 v37, v25, v24
  s_branch .LK_0009bc
.LK_0009a8:
  s_cmp_eq_u32 s45, 6
  s_cbranch_scc0 .LK_0009b8
  v_fmac_f32_e32 v38, v25, v24
  s_branch .LK_0009bc
.LK_0009b8:
  v_fmac_f32_e32 v39, v25, v24
.LK_0009bc:
  s_lshl_b32 s14, 1, s45
  s_xor_b32 s36, s36, s14
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc0 .LK_000880
.LK_0009cc:
  s_cmp_eq_u32 s42, -1
  s_cbranch_scc1 .LK_000a34
  s_mov_b32 s36, s43
  s_mov_b32 s37, s44
  s_add_u32 s38, s38, 1
  s_cmp_lt_u32 s38, 64
  s_cbranch_scc0 .LK_000a28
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
  s_branch .LK_000a30
.LK_000a28:
  s_mov_b32 s42, -1
  s_waitcnt vmcnt(0)
.LK_000a30:
  s_branch .LK_0001a8
.LK_000a34:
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
  v_add_f32_dpp v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v24, 64
  ds_bpermute_b32 v16, v24, v32
  ds_bpermute_b32 v17, v24, v33
  ds_bpermute_b32 v18, v24, v34
  ds_bpermute_b32 v19, v24, v35
  ds_bpermute_b32 v20, v24, v36
  ds_bpermute_b32 v21, v24, v37
  ds_bpermute_b32 v22, v24, v38
  ds_bpermute_b32 v23, v24, v39
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v32, v32, v16
  v_add_f32_e32 v33, v33, v17
  v_add_f32_e32 v34, v34, v18
  v_add_f32_e32 v35, v35, v19
  v_add_f32_e32 v36, v36, v20
  v_add_f32_e32 v37, v37, v21
  v_add_f32_e32 v38, v38, v22
  v_add_f32_e32 v39, v39, v23
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s18, s2, 2
  s_add_u32 s4, s4, s18
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v24, 0
  global_store_b32 v24, v32, s[4:5]
  v_add_nc_u32_e32 v48, 0x2000, v24
  global_store_b32 v48, v33, s[4:5]
  v_add_nc_u32_e32 v49, 0x4000, v24
  global_store_b32 v49, v34, s[4:5]
  v_add_nc_u32_e32 v48, 0x6000, v24
  global_store_b32 v48, v35, s[4:5]
  v_add_nc_u32_e32 v49, 0x8000, v24
  global_store_b32 v49, v36, s[4:5]
  v_add_nc_u32_e32 v48, 0xa000, v24
  global_store_b32 v48, v37, s[4:5]
  v_add_nc_u32_e32 v49, 0xc000, v24
  global_store_b32 v49, v38, s[4:5]
  v_add_nc_u32_e32 v48, 0xe000, v24
  global_store_b32 v48, v39, s[4:5]
  s_endpgm
.Lk_moe_dn_q6k_b8_pipe_end:
.size k_moe_dn_q6k_b8_pipe, .Lk_moe_dn_q6k_b8_pipe_end-k_moe_dn_q6k_b8_pipe

.rodata
.p2align 6
.amdhsa_kernel k_moe_dn_q6k_b8_pipe
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 50
    .amdhsa_next_free_sgpr 56
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
