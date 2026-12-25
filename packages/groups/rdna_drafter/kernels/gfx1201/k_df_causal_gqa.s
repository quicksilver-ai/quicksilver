// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_df_causal_gqa.asm) for gfx1201
// Verified: byte-exact gfx1201 roundtrip + plasm_isa.py gfx1201 verify (LLVM 19.1.1)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_df_causal_gqa
.p2align 8
.type k_df_causal_gqa,@function
k_df_causal_gqa:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_wait_kmcnt 0x0
  v_lshlrev_b32_e32 v1, 2, v0
  s_cmp_eq_u32 s19, -1
  s_cbranch_scc1 .LK_0002d4
  s_and_b32 s34, s2, 7
  s_lshr_b32 s35, s2, 3
  s_lshr_b32 s20, s35, 4
  s_and_b32 s21, s35, 15
  s_lshr_b32 s22, s21, 3
  s_lshl_b32 s23, s35, 9
  s_add_co_u32 s8, s8, s23
  s_add_co_ci_u32 s9, s9, 0
  global_load_b32 v2, v1, s[8:9]
  global_load_b32 v3, v1, s[8:9] offset:128
  global_load_b32 v4, v1, s[8:9] offset:256
  global_load_b32 v5, v1, s[8:9] offset:384
  v_xor_b32_e32 v24, 16, v0
  v_lshlrev_b32_e32 v24, 2, v24
  s_add_co_u32 s24, s19, s20
  s_mov_b32 s25, 0x7ff
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc1 .LK_000098
  s_mov_b32 s24, 0
  s_branch .LK_00009c
.LK_000098:
  s_sub_co_u32 s24, s24, s25
.LK_00009c:
  s_cmp_lt_u32 s24, s18
  s_cbranch_scc0 .LK_0000a8
  s_mov_b32 s24, s18
.LK_0000a8:
  s_cmp_lt_u32 s19, s24
  s_cbranch_scc0 .LK_0000b4
  s_mov_b32 s24, s19
.LK_0000b4:
  s_sub_co_u32 s25, s19, s24
  s_add_co_u32 s26, s25, s20
  s_add_co_u32 s26, s26, 1
  s_lshl_b32 s27, s22, 9
  s_add_co_u32 s10, s10, s27
  s_add_co_ci_u32 s11, s11, 0
  s_add_co_u32 s12, s12, s27
  s_add_co_ci_u32 s13, s13, 0
  s_add_co_u32 s14, s14, s27
  s_add_co_ci_u32 s15, s15, 0
  s_add_co_u32 s16, s16, s27
  s_add_co_ci_u32 s17, s17, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0xff800000
  v_mov_b32_e32 v11, 0
  s_mov_b32 s27, s34
  s_mov_b32 s28, 0x7ff
  s_wait_loadcnt 0x0
  s_cmp_lt_u32 s27, s26
  s_cbranch_scc0 .LK_000264
.LK_000118:
  s_cmp_lt_u32 s27, s25
  s_cbranch_scc0 .LK_000140
  s_add_co_u32 s29, s24, s27
  s_and_b32 s29, s29, s28
  s_lshl_b32 s29, s29, 10
  s_add_co_u32 s30, s14, s29
  s_add_co_ci_u32 s31, s15, 0
  s_add_co_u32 s32, s16, s29
  s_add_co_ci_u32 s33, s17, 0
  s_branch .LK_000158
.LK_000140:
  s_sub_co_u32 s29, s27, s25
  s_lshl_b32 s29, s29, 10
  s_add_co_u32 s30, s10, s29
  s_add_co_ci_u32 s31, s11, 0
  s_add_co_u32 s32, s12, s29
  s_add_co_ci_u32 s33, s13, 0
.LK_000158:
  global_load_b32 v12, v1, s[30:31]
  global_load_b32 v13, v1, s[30:31] offset:128
  global_load_b32 v14, v1, s[30:31] offset:256
  global_load_b32 v15, v1, s[30:31] offset:384
  global_load_b32 v16, v1, s[32:33]
  global_load_b32 v17, v1, s[32:33] offset:128
  global_load_b32 v18, v1, s[32:33] offset:256
  global_load_b32 v19, v1, s[32:33] offset:384
  s_wait_loadcnt 0x4
  v_mul_f32_e32 v20, v2, v12
  v_fmac_f32_e32 v20, v3, v13
  v_fmac_f32_e32 v20, v4, v14
  v_fmac_f32_e32 v20, v5, v15
  v_add_f32_dpp v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v22, v24, v20
  s_wait_dscnt 0x0
  v_add_f32_e32 v20, v20, v22
  v_mul_f32_e32 v20, 0x3db504f3, v20
  v_max_num_f32_e32 v21, v10, v20
  v_sub_f32_e32 v22, v10, v21
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_sub_f32_e32 v23, v20, v21
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23
  v_exp_f32_e32 v23, v23
  v_mov_b32_e32 v10, v21
  v_fma_f32 v11, v11, v22, v23
  v_mul_f32_e32 v6, v6, v22
  v_mul_f32_e32 v7, v7, v22
  v_mul_f32_e32 v8, v8, v22
  v_mul_f32_e32 v9, v9, v22
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v6, v23, v16
  v_fmac_f32_e32 v7, v23, v17
  v_fmac_f32_e32 v8, v23, v18
  v_fmac_f32_e32 v9, v23, v19
  s_add_co_u32 s27, s27, 8
  s_cmp_lt_u32 s27, s26
  s_cbranch_scc1 .LK_000118
.LK_000264:
  s_lshl_b32 s29, s2, 9
  s_add_co_u32 s30, s4, s29
  s_add_co_ci_u32 s31, s5, 0
  global_store_b32 v1, v6, s[30:31]
  global_store_b32 v1, v7, s[30:31] offset:128
  global_store_b32 v1, v8, s[30:31] offset:256
  global_store_b32 v1, v9, s[30:31] offset:384
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_lshl_b32 s28, s2, 3
  s_add_co_u32 s30, s6, s28
  s_add_co_ci_u32 s31, s7, 0
  global_store_b32 v1, v10, s[30:31]
  global_store_b32 v1, v11, s[30:31] offset:4
  s_mov_b32 exec_lo, s29
  s_endpgm
.LK_0002d4:
  s_lshl_b32 s29, s2, 12
  s_add_co_u32 s14, s14, s29
  s_add_co_ci_u32 s15, s15, 0
  s_lshl_b32 s29, s2, 6
  s_add_co_u32 s16, s16, s29
  s_add_co_ci_u32 s17, s17, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0xff800000
  v_mov_b32_e32 v11, 0
  s_mov_b32 s27, 0
  s_mov_b32 s34, 0x200
.LK_000314:
  s_load_b64 s[28:29], s[16:17], 0x0
  s_wait_kmcnt 0x0
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .LK_0003b4
  global_load_b32 v12, v1, s[14:15]
  global_load_b32 v13, v1, s[14:15] offset:128
  global_load_b32 v14, v1, s[14:15] offset:256
  global_load_b32 v15, v1, s[14:15] offset:384
  v_mov_b32_e32 v20, s28
  v_mov_b32_e32 v23, s29
  v_max_num_f32_e32 v21, v10, v20
  v_sub_f32_e32 v22, v10, v21
  v_mul_f32_e32 v22, 0x3fb8aa3b, v22
  v_exp_f32_e32 v22, v22
  v_sub_f32_e32 v20, v20, v21
  v_mul_f32_e32 v20, 0x3fb8aa3b, v20
  v_exp_f32_e32 v20, v20
  v_mov_b32_e32 v10, v21
  v_mul_f32_e32 v11, v11, v22
  v_fmac_f32_e32 v11, v23, v20
  v_mul_f32_e32 v6, v6, v22
  v_mul_f32_e32 v7, v7, v22
  v_mul_f32_e32 v8, v8, v22
  v_mul_f32_e32 v9, v9, v22
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v6, v20, v12
  v_fmac_f32_e32 v7, v20, v13
  v_fmac_f32_e32 v8, v20, v14
  v_fmac_f32_e32 v9, v20, v15
.LK_0003b4:
  s_add_co_u32 s14, s14, s34
  s_add_co_ci_u32 s15, s15, 0
  s_add_co_u32 s16, s16, 8
  s_add_co_ci_u32 s17, s17, 0
  s_add_co_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc1 .LK_000314
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v6, v6, v11
  v_mul_f32_e32 v7, v7, v11
  v_mul_f32_e32 v8, v8, v11
  v_mul_f32_e32 v9, v9, v11
  s_or_b32 s29, s4, s5
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .LK_00042c
  s_lshl_b32 s29, s2, 9
  s_add_co_u32 s30, s4, s29
  s_add_co_ci_u32 s31, s5, 0
  global_store_b32 v1, v6, s[30:31]
  global_store_b32 v1, v7, s[30:31] offset:128
  global_store_b32 v1, v8, s[30:31] offset:256
  global_store_b32 v1, v9, s[30:31] offset:384
.LK_00042c:
  s_or_b32 s29, s6, s7
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .LK_000b24
  s_mov_b32 s29, 0xa0
  s_mul_i32 s29, s2, s29
  s_add_co_u32 s30, s6, s29
  s_add_co_ci_u32 s31, s7, 0
  v_and_b32_e32 v12, 31, v0
  v_lshrrev_b32_e32 v13, 5, v0
  v_readfirstlane_b32 s34, v13
  s_mul_i32 s34, s34, 40
  s_add_co_u32 s32, s30, s34
  s_add_co_ci_u32 s33, s31, 0
  s_mov_b32 s34, 0x7fffffff
  v_and_b32_e32 v13, s34, v6
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 8, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 4, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 2, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 1, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_mul_f32_e32 v16, 0x3c010204, v13
  v_rcp_f32_e32 v14, v13
  v_mul_f32_e32 v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v15, v6, v14
  v_rndne_f32_e32 v15, v15
  s_mov_b32 s34, 0x42fe0000
  s_mov_b32 s35, 0xc2fe0000
  v_min_num_f32_e32 v15, s34, v15
  v_max_num_f32_e32 v15, s35, v15
  v_cvt_i32_f32_e32 v17, v15
  v_mov_b32_e32 v18, v15
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v19, v14, v18
  s_wait_dscnt 0x0
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v18, v16, v18
  s_mov_b32 s34, 0xff
  v_and_b32_e32 v17, s34, v17
  v_lshlrev_b32_e32 v14, 4, v12
  v_add_nc_u32_e32 v15, 4, v14
  v_add_nc_u32_e32 v19, 8, v14
  v_add_nc_u32_e32 v13, 12, v14
  ds_bpermute_b32 v20, v14, v17
  ds_bpermute_b32 v21, v15, v17
  ds_bpermute_b32 v22, v19, v17
  ds_bpermute_b32 v23, v13, v17
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_lshlrev_b32_e32 v22, 16, v22
  v_or_b32_e32 v20, v20, v22
  v_lshlrev_b32_e32 v23, 24, v23
  v_or_b32_e32 v20, v20, v23
  v_lshlrev_b32_e32 v14, 2, v12
  v_cmp_gt_u32_e32 vcc_lo, 8, v12
  s_and_saveexec_b32 s36, vcc_lo
  global_store_b32 v14, v20, s[32:33] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s37, vcc_lo
  global_store_b32 v14, v16, s[32:33]
  global_store_b32 v14, v18, s[32:33] offset:4
  s_mov_b32 exec_lo, s36
  s_add_co_u32 s30, s30, 40
  s_add_co_ci_u32 s31, s31, 0
  v_and_b32_e32 v12, 31, v0
  v_lshrrev_b32_e32 v13, 5, v0
  v_readfirstlane_b32 s34, v13
  s_mul_i32 s34, s34, 40
  s_add_co_u32 s32, s30, s34
  s_add_co_ci_u32 s33, s31, 0
  s_mov_b32 s34, 0x7fffffff
  v_and_b32_e32 v13, s34, v7
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 8, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 4, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 2, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 1, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_mul_f32_e32 v16, 0x3c010204, v13
  v_rcp_f32_e32 v14, v13
  v_mul_f32_e32 v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v15, v7, v14
  v_rndne_f32_e32 v15, v15
  s_mov_b32 s34, 0x42fe0000
  s_mov_b32 s35, 0xc2fe0000
  v_min_num_f32_e32 v15, s34, v15
  v_max_num_f32_e32 v15, s35, v15
  v_cvt_i32_f32_e32 v17, v15
  v_mov_b32_e32 v18, v15
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v19, v14, v18
  s_wait_dscnt 0x0
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v18, v16, v18
  s_mov_b32 s34, 0xff
  v_and_b32_e32 v17, s34, v17
  v_lshlrev_b32_e32 v14, 4, v12
  v_add_nc_u32_e32 v15, 4, v14
  v_add_nc_u32_e32 v19, 8, v14
  v_add_nc_u32_e32 v13, 12, v14
  ds_bpermute_b32 v20, v14, v17
  ds_bpermute_b32 v21, v15, v17
  ds_bpermute_b32 v22, v19, v17
  ds_bpermute_b32 v23, v13, v17
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_lshlrev_b32_e32 v22, 16, v22
  v_or_b32_e32 v20, v20, v22
  v_lshlrev_b32_e32 v23, 24, v23
  v_or_b32_e32 v20, v20, v23
  v_lshlrev_b32_e32 v14, 2, v12
  v_cmp_gt_u32_e32 vcc_lo, 8, v12
  s_and_saveexec_b32 s36, vcc_lo
  global_store_b32 v14, v20, s[32:33] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s37, vcc_lo
  global_store_b32 v14, v16, s[32:33]
  global_store_b32 v14, v18, s[32:33] offset:4
  s_mov_b32 exec_lo, s36
  s_add_co_u32 s30, s30, 40
  s_add_co_ci_u32 s31, s31, 0
  v_and_b32_e32 v12, 31, v0
  v_lshrrev_b32_e32 v13, 5, v0
  v_readfirstlane_b32 s34, v13
  s_mul_i32 s34, s34, 40
  s_add_co_u32 s32, s30, s34
  s_add_co_ci_u32 s33, s31, 0
  s_mov_b32 s34, 0x7fffffff
  v_and_b32_e32 v13, s34, v8
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 8, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 4, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 2, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 1, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_mul_f32_e32 v16, 0x3c010204, v13
  v_rcp_f32_e32 v14, v13
  v_mul_f32_e32 v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v15, v8, v14
  v_rndne_f32_e32 v15, v15
  s_mov_b32 s34, 0x42fe0000
  s_mov_b32 s35, 0xc2fe0000
  v_min_num_f32_e32 v15, s34, v15
  v_max_num_f32_e32 v15, s35, v15
  v_cvt_i32_f32_e32 v17, v15
  v_mov_b32_e32 v18, v15
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v19, v14, v18
  s_wait_dscnt 0x0
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v18, v16, v18
  s_mov_b32 s34, 0xff
  v_and_b32_e32 v17, s34, v17
  v_lshlrev_b32_e32 v14, 4, v12
  v_add_nc_u32_e32 v15, 4, v14
  v_add_nc_u32_e32 v19, 8, v14
  v_add_nc_u32_e32 v13, 12, v14
  ds_bpermute_b32 v20, v14, v17
  ds_bpermute_b32 v21, v15, v17
  ds_bpermute_b32 v22, v19, v17
  ds_bpermute_b32 v23, v13, v17
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_lshlrev_b32_e32 v22, 16, v22
  v_or_b32_e32 v20, v20, v22
  v_lshlrev_b32_e32 v23, 24, v23
  v_or_b32_e32 v20, v20, v23
  v_lshlrev_b32_e32 v14, 2, v12
  v_cmp_gt_u32_e32 vcc_lo, 8, v12
  s_and_saveexec_b32 s36, vcc_lo
  global_store_b32 v14, v20, s[32:33] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s37, vcc_lo
  global_store_b32 v14, v16, s[32:33]
  global_store_b32 v14, v18, s[32:33] offset:4
  s_mov_b32 exec_lo, s36
  s_add_co_u32 s30, s30, 40
  s_add_co_ci_u32 s31, s31, 0
  v_and_b32_e32 v12, 31, v0
  v_lshrrev_b32_e32 v13, 5, v0
  v_readfirstlane_b32 s34, v13
  s_mul_i32 s34, s34, 40
  s_add_co_u32 s32, s30, s34
  s_add_co_ci_u32 s33, s31, 0
  s_mov_b32 s34, 0x7fffffff
  v_and_b32_e32 v13, s34, v9
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 8, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 4, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 2, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_xor_b32_e32 v14, 1, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v15, v14, v13
  s_wait_dscnt 0x0
  v_max_num_f32_e32 v13, v13, v15
  v_mul_f32_e32 v16, 0x3c010204, v13
  v_rcp_f32_e32 v14, v13
  v_mul_f32_e32 v14, 0x42fe0000, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v15, v9, v14
  v_rndne_f32_e32 v15, v15
  s_mov_b32 s34, 0x42fe0000
  s_mov_b32 s35, 0xc2fe0000
  v_min_num_f32_e32 v15, s34, v15
  v_max_num_f32_e32 v15, s35, v15
  v_cvt_i32_f32_e32 v17, v15
  v_mov_b32_e32 v18, v15
  v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v14, 16, v12
  v_lshlrev_b32_e32 v14, 2, v14
  ds_bpermute_b32 v19, v14, v18
  s_wait_dscnt 0x0
  v_add_f32_e32 v18, v18, v19
  v_mul_f32_e32 v18, v16, v18
  s_mov_b32 s34, 0xff
  v_and_b32_e32 v17, s34, v17
  v_lshlrev_b32_e32 v14, 4, v12
  v_add_nc_u32_e32 v15, 4, v14
  v_add_nc_u32_e32 v19, 8, v14
  v_add_nc_u32_e32 v13, 12, v14
  ds_bpermute_b32 v20, v14, v17
  ds_bpermute_b32 v21, v15, v17
  ds_bpermute_b32 v22, v19, v17
  ds_bpermute_b32 v23, v13, v17
  s_wait_dscnt 0x0
  v_lshlrev_b32_e32 v21, 8, v21
  v_or_b32_e32 v20, v20, v21
  v_lshlrev_b32_e32 v22, 16, v22
  v_or_b32_e32 v20, v20, v22
  v_lshlrev_b32_e32 v23, 24, v23
  v_or_b32_e32 v20, v20, v23
  v_lshlrev_b32_e32 v14, 2, v12
  v_cmp_gt_u32_e32 vcc_lo, 8, v12
  s_and_saveexec_b32 s36, vcc_lo
  global_store_b32 v14, v20, s[32:33] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s37, vcc_lo
  global_store_b32 v14, v16, s[32:33]
  global_store_b32 v14, v18, s[32:33] offset:4
  s_mov_b32 exec_lo, s36
.LK_000b24:
  s_endpgm
.Lk_df_causal_gqa_end:
.size k_df_causal_gqa, .Lk_df_causal_gqa_end-k_df_causal_gqa

.rodata
.p2align 6
.amdhsa_kernel k_df_causal_gqa
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 64
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
