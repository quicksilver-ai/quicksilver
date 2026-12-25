// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_hc_up_mix_b8.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_hc_up_mix_b8
.p2align 8
.type k_hc_up_mix_b8,@function
k_hc_up_mix_b8:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s14, v1
  v_and_b32_e32 v3, 31, v0
  s_lshr_b32 s16, s14, 2
  s_and_b32 s17, s14, 3
  s_lshl_b32 s16, s16, 11
  s_lshl_b32 s17, s17, 8
  s_add_u32 s16, s16, s17
  s_add_u32 s10, s10, s16
  s_addc_u32 s11, s11, 0
  v_lshlrev_b32_e32 v10, 2, v3
  global_load_b32 v1, v10, s[10:11]
  global_load_b32 v2, v10, s[10:11] offset:128
  s_lshl_b32 s15, s2, 5
  s_add_u32 s15, s15, s14
  s_mov_b32 s16, 0x110
  s_mul_i32 s16, s15, s16
  s_add_u32 s8, s8, s16
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s16, s15, 2
  s_add_u32 s12, s12, s16
  s_addc_u32 s13, s13, 0
  v_lshrrev_b32_e32 v13, 3, v3
  v_and_b32_e32 v11, 7, v3
  s_mov_b32 s16, 0x88000
  v_mul_lo_u32 v12, s16, v13
  v_mul_lo_u32 v15, v11, 34
  v_add_nc_u32_e32 v12, v12, v15
  global_load_u16 v14, v12, s[8:9]
  global_load_b128 v[16:19], v12, s[8:9] offset:2
  s_waitcnt vmcnt(0)
  s_mov_b32 s18, 0x48
  s_mul_i32 s18, s14, s18
  v_mul_f32_e32 v1, 0x3e800000, v1
  v_mul_f32_e32 v20, 0xbfb8aa3b, v1
  v_exp_f32_e32 v20, v20
  v_add_f32_e32 v20, 1.0, v20
  v_rcp_f32_e32 v20, v20
  v_mul_f32_e32 v1, v1, v20
  s_mov_b32 s20, 0x7fffffff
  v_and_b32_e32 v21, s20, v1
  v_xor_b32_e32 v22, 16, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 8, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 4, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 2, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 1, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_mul_f32_e32 v24, 0x3c010204, v21
  v_rcp_f32_e32 v22, v21
  v_mul_f32_e32 v22, 0x42fe0000, v22
  v_cmp_lt_f32_e32 vcc_lo, 0, v21
  v_cndmask_b32_e32 v22, 0, v22, vcc_lo
  v_mul_f32_e32 v23, v1, v22
  v_rndne_f32_e32 v23, v23
  s_mov_b32 s20, 0x42fe0000
  s_mov_b32 s21, 0xc2fe0000
  v_min_f32_e32 v23, s20, v23
  v_max_f32_e32 v23, s21, v23
  v_cvt_i32_f32_e32 v25, v23
  s_mov_b32 s20, 0xff
  v_and_b32_e32 v25, s20, v25
  v_lshlrev_b32_e32 v22, 4, v3
  v_add_nc_u32_e32 v23, 4, v22
  v_add_nc_u32_e32 v26, 8, v22
  v_add_nc_u32_e32 v27, 12, v22
  ds_bpermute_b32 v28, v22, v25
  ds_bpermute_b32 v29, v23, v25
  ds_bpermute_b32 v30, v26, v25
  ds_bpermute_b32 v31, v27, v25
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v29, 8, v29
  v_or_b32_e32 v28, v28, v29
  v_lshlrev_b32_e32 v30, 16, v30
  v_or_b32_e32 v28, v28, v30
  v_lshlrev_b32_e32 v31, 24, v31
  v_or_b32_e32 v28, v28, v31
  v_lshlrev_b32_e32 v22, 2, v3
  v_add_nc_u32_e32 v22, s18, v22
  v_cmp_gt_u32_e32 vcc_lo, 8, v3
  s_and_saveexec_b32 s22, vcc_lo
  ds_store_b32 v22, v28 offset:4
  v_cmp_eq_u32_e32 vcc_lo, 0, v3
  s_and_saveexec_b32 s23, vcc_lo
  ds_store_b32 v22, v24
  s_mov_b32 exec_lo, s22
  v_mul_f32_e32 v2, 0x3e800000, v2
  v_mul_f32_e32 v20, 0xbfb8aa3b, v2
  v_exp_f32_e32 v20, v20
  v_add_f32_e32 v20, 1.0, v20
  v_rcp_f32_e32 v20, v20
  v_mul_f32_e32 v2, v2, v20
  s_mov_b32 s20, 0x7fffffff
  v_and_b32_e32 v21, s20, v2
  v_xor_b32_e32 v22, 16, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 8, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 4, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 2, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_xor_b32_e32 v22, 1, v3
  v_lshlrev_b32_e32 v22, 2, v22
  ds_bpermute_b32 v23, v22, v21
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v21, v21, v23
  v_mul_f32_e32 v24, 0x3c010204, v21
  v_rcp_f32_e32 v22, v21
  v_mul_f32_e32 v22, 0x42fe0000, v22
  v_cmp_lt_f32_e32 vcc_lo, 0, v21
  v_cndmask_b32_e32 v22, 0, v22, vcc_lo
  v_mul_f32_e32 v23, v2, v22
  v_rndne_f32_e32 v23, v23
  s_mov_b32 s20, 0x42fe0000
  s_mov_b32 s21, 0xc2fe0000
  v_min_f32_e32 v23, s20, v23
  v_max_f32_e32 v23, s21, v23
  v_cvt_i32_f32_e32 v25, v23
  s_mov_b32 s20, 0xff
  v_and_b32_e32 v25, s20, v25
  v_lshlrev_b32_e32 v22, 4, v3
  v_add_nc_u32_e32 v23, 4, v22
  v_add_nc_u32_e32 v26, 8, v22
  v_add_nc_u32_e32 v27, 12, v22
  ds_bpermute_b32 v28, v22, v25
  ds_bpermute_b32 v29, v23, v25
  ds_bpermute_b32 v30, v26, v25
  ds_bpermute_b32 v31, v27, v25
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v29, 8, v29
  v_or_b32_e32 v28, v28, v29
  v_lshlrev_b32_e32 v30, 16, v30
  v_or_b32_e32 v28, v28, v30
  v_lshlrev_b32_e32 v31, 24, v31
  v_or_b32_e32 v28, v28, v31
  v_lshlrev_b32_e32 v22, 2, v3
  v_add_nc_u32_e32 v22, s18, v22
  v_cmp_gt_u32_e32 vcc_lo, 8, v3
  s_and_saveexec_b32 s22, vcc_lo
  ds_store_b32 v22, v28 offset:40
  v_cmp_eq_u32_e32 vcc_lo, 0, v3
  s_and_saveexec_b32 s23, vcc_lo
  ds_store_b32 v22, v24 offset:36
  s_mov_b32 exec_lo, s22
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mul_lo_u32 v10, v11, 36
  global_load_b128 v[20:23], v12, s[8:9] offset:18
  ds_load_b32 v24, v10
  ds_load_b32 v26, v10 offset:4
  ds_load_b32 v27, v10 offset:8
  ds_load_b32 v28, v10 offset:12
  ds_load_b32 v29, v10 offset:16
  ds_load_b32 v30, v10 offset:20
  ds_load_b32 v31, v10 offset:24
  ds_load_b32 v32, v10 offset:28
  ds_load_b32 v33, v10 offset:32
  ds_load_b32 v34, v10 offset:288
  ds_load_b32 v36, v10 offset:292
  ds_load_b32 v37, v10 offset:296
  ds_load_b32 v38, v10 offset:300
  ds_load_b32 v39, v10 offset:304
  ds_load_b32 v40, v10 offset:308
  ds_load_b32 v41, v10 offset:312
  ds_load_b32 v42, v10 offset:316
  ds_load_b32 v43, v10 offset:320
  s_waitcnt vmcnt(0) lgkmcnt(0)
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
  ds_load_b32 v24, v10 offset:576
  ds_load_b32 v26, v10 offset:580
  ds_load_b32 v27, v10 offset:584
  ds_load_b32 v28, v10 offset:588
  ds_load_b32 v29, v10 offset:592
  ds_load_b32 v30, v10 offset:596
  ds_load_b32 v31, v10 offset:600
  ds_load_b32 v32, v10 offset:604
  ds_load_b32 v33, v10 offset:608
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
  ds_load_b32 v34, v10 offset:864
  ds_load_b32 v36, v10 offset:868
  ds_load_b32 v37, v10 offset:872
  ds_load_b32 v38, v10 offset:876
  ds_load_b32 v39, v10 offset:880
  ds_load_b32 v40, v10 offset:884
  ds_load_b32 v41, v10 offset:888
  ds_load_b32 v42, v10 offset:892
  ds_load_b32 v43, v10 offset:896
  s_waitcnt lgkmcnt(0)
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
  ds_load_b32 v24, v10 offset:1152
  ds_load_b32 v26, v10 offset:1156
  ds_load_b32 v27, v10 offset:1160
  ds_load_b32 v28, v10 offset:1164
  ds_load_b32 v29, v10 offset:1168
  ds_load_b32 v30, v10 offset:1172
  ds_load_b32 v31, v10 offset:1176
  ds_load_b32 v32, v10 offset:1180
  ds_load_b32 v33, v10 offset:1184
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
  ds_load_b32 v34, v10 offset:1440
  ds_load_b32 v36, v10 offset:1444
  ds_load_b32 v37, v10 offset:1448
  ds_load_b32 v38, v10 offset:1452
  ds_load_b32 v39, v10 offset:1456
  ds_load_b32 v40, v10 offset:1460
  ds_load_b32 v41, v10 offset:1464
  ds_load_b32 v42, v10 offset:1468
  ds_load_b32 v43, v10 offset:1472
  s_waitcnt lgkmcnt(0)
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
  ds_load_b32 v24, v10 offset:1728
  ds_load_b32 v26, v10 offset:1732
  ds_load_b32 v27, v10 offset:1736
  ds_load_b32 v28, v10 offset:1740
  ds_load_b32 v29, v10 offset:1744
  ds_load_b32 v30, v10 offset:1748
  ds_load_b32 v31, v10 offset:1752
  ds_load_b32 v32, v10 offset:1756
  ds_load_b32 v33, v10 offset:1760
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
  ds_load_b32 v34, v10 offset:2016
  ds_load_b32 v36, v10 offset:2020
  ds_load_b32 v37, v10 offset:2024
  ds_load_b32 v38, v10 offset:2028
  ds_load_b32 v39, v10 offset:2032
  ds_load_b32 v40, v10 offset:2036
  ds_load_b32 v41, v10 offset:2040
  ds_load_b32 v42, v10 offset:2044
  ds_load_b32 v43, v10 offset:2048
  s_waitcnt lgkmcnt(0)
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
  v_lshlrev_b32_e32 v10, 13, v13
  global_load_b32 v20, v10, s[12:13]
  v_add_nc_u32_e32 v35, 0x8000, v10
  global_load_b32 v21, v35, s[12:13]
  v_add_nc_u32_e32 v46, 0x10000, v10
  global_load_b32 v22, v46, s[12:13]
  v_add_nc_u32_e32 v35, 0x18000, v10
  global_load_b32 v23, v35, s[12:13]
  v_add_nc_u32_e32 v46, 0x20000, v10
  global_load_b32 v24, v46, s[12:13]
  v_add_nc_u32_e32 v35, 0x28000, v10
  global_load_b32 v25, v35, s[12:13]
  v_add_nc_u32_e32 v46, 0x30000, v10
  global_load_b32 v26, v46, s[12:13]
  v_add_nc_u32_e32 v35, 0x38000, v10
  global_load_b32 v27, v35, s[12:13]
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
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v44, 0xbfb8aa3b, v1
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v1, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v2
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v2, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v4
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v4, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v5
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v5, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v6
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v6, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v7
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v7, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v8
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v8, v44
  v_mul_f32_e32 v44, 0xbfb8aa3b, v9
  v_exp_f32_e32 v44, v44
  v_add_f32_e32 v44, 1.0, v44
  v_rcp_f32_e32 v9, v44
  v_mov_b32_e32 v10, 32
  v_mov_b32_e32 v11, 64
  s_mov_b32 s16, 0x60
  v_mov_b32_e32 v12, s16
  ds_bpermute_b32 v28, v10, v1
  ds_bpermute_b32 v29, v10, v20
  ds_bpermute_b32 v30, v11, v1
  ds_bpermute_b32 v31, v11, v20
  ds_bpermute_b32 v32, v12, v1
  ds_bpermute_b32 v33, v12, v20
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v20, v1
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v1, v34
  ds_bpermute_b32 v28, v10, v2
  ds_bpermute_b32 v29, v10, v21
  ds_bpermute_b32 v30, v11, v2
  ds_bpermute_b32 v31, v11, v21
  ds_bpermute_b32 v32, v12, v2
  ds_bpermute_b32 v33, v12, v21
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v21, v2
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v2, v34
  ds_bpermute_b32 v28, v10, v4
  ds_bpermute_b32 v29, v10, v22
  ds_bpermute_b32 v30, v11, v4
  ds_bpermute_b32 v31, v11, v22
  ds_bpermute_b32 v32, v12, v4
  ds_bpermute_b32 v33, v12, v22
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v22, v4
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v4, v34
  ds_bpermute_b32 v28, v10, v5
  ds_bpermute_b32 v29, v10, v23
  ds_bpermute_b32 v30, v11, v5
  ds_bpermute_b32 v31, v11, v23
  ds_bpermute_b32 v32, v12, v5
  ds_bpermute_b32 v33, v12, v23
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v23, v5
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v5, v34
  ds_bpermute_b32 v28, v10, v6
  ds_bpermute_b32 v29, v10, v24
  ds_bpermute_b32 v30, v11, v6
  ds_bpermute_b32 v31, v11, v24
  ds_bpermute_b32 v32, v12, v6
  ds_bpermute_b32 v33, v12, v24
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v24, v6
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v6, v34
  ds_bpermute_b32 v28, v10, v7
  ds_bpermute_b32 v29, v10, v25
  ds_bpermute_b32 v30, v11, v7
  ds_bpermute_b32 v31, v11, v25
  ds_bpermute_b32 v32, v12, v7
  ds_bpermute_b32 v33, v12, v25
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v25, v7
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v7, v34
  ds_bpermute_b32 v28, v10, v8
  ds_bpermute_b32 v29, v10, v26
  ds_bpermute_b32 v30, v11, v8
  ds_bpermute_b32 v31, v11, v26
  ds_bpermute_b32 v32, v12, v8
  ds_bpermute_b32 v33, v12, v26
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v26, v8
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v8, v34
  ds_bpermute_b32 v28, v10, v9
  ds_bpermute_b32 v29, v10, v27
  ds_bpermute_b32 v30, v11, v9
  ds_bpermute_b32 v31, v11, v27
  ds_bpermute_b32 v32, v12, v9
  ds_bpermute_b32 v33, v12, v27
  v_mov_b32_e32 v34, 0
  v_fmac_f32_e32 v34, v27, v9
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v34, v29, v28
  v_fmac_f32_e32 v34, v31, v30
  v_fmac_f32_e32 v34, v33, v32
  v_mov_b32_e32 v9, v34
  v_cmp_eq_u32_e32 vcc_lo, 0, v3
  s_and_saveexec_b32 s18, vcc_lo
  v_mul_f32_e32 v1, 0x3e800000, v1
  v_mul_f32_e32 v2, 0x3e800000, v2
  v_mul_f32_e32 v4, 0x3e800000, v4
  v_mul_f32_e32 v5, 0x3e800000, v5
  v_mul_f32_e32 v6, 0x3e800000, v6
  v_mul_f32_e32 v7, 0x3e800000, v7
  v_mul_f32_e32 v8, 0x3e800000, v8
  v_mul_f32_e32 v9, 0x3e800000, v9
  s_lshl_b32 s16, s15, 2
  s_add_u32 s4, s4, s16
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v10, 0
  global_store_b32 v10, v1, s[4:5]
  v_add_nc_u32_e32 v35, 0x2000, v10
  global_store_b32 v35, v2, s[4:5]
  v_add_nc_u32_e32 v46, 0x4000, v10
  global_store_b32 v46, v4, s[4:5]
  v_add_nc_u32_e32 v35, 0x6000, v10
  global_store_b32 v35, v5, s[4:5]
  v_add_nc_u32_e32 v46, 0x8000, v10
  global_store_b32 v46, v6, s[4:5]
  v_add_nc_u32_e32 v35, 0xa000, v10
  global_store_b32 v35, v7, s[4:5]
  v_add_nc_u32_e32 v46, 0xc000, v10
  global_store_b32 v46, v8, s[4:5]
  v_add_nc_u32_e32 v35, 0xe000, v10
  global_store_b32 v35, v9, s[4:5]
  s_lshl_b32 s17, s14, 2
  v_mov_b32_e32 v11, s17
  ds_store_b32 v11, v1 offset:2304
  ds_store_b32 v11, v2 offset:2432
  ds_store_b32 v11, v4 offset:2560
  ds_store_b32 v11, v5 offset:2688
  ds_store_b32 v11, v6 offset:2816
  ds_store_b32 v11, v7 offset:2944
  ds_store_b32 v11, v8 offset:3072
  ds_store_b32 v11, v9 offset:3200
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s18
  s_barrier
  s_cmp_lt_u32 s14, 8
  s_cbranch_scc0 .LK_000fac
  s_lshl_b32 s16, s14, 7
  v_lshlrev_b32_e32 v10, 2, v3
  v_add_nc_u32_e32 v10, s16, v10
  ds_load_b32 v1, v10 offset:2304
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s16, 0xa00
  s_mul_i32 s16, s14, s16
  s_add_u32 s6, s6, s16
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s16, s2, 5
  v_add_nc_u32_e32 v2, s16, v3
  v_and_b32_e32 v10, 31, v0
  v_lshrrev_b32_e32 v11, 5, v2
  v_readfirstlane_b32 s22, v11
  s_mul_i32 s22, s22, 40
  s_add_u32 s20, s6, s22
  s_addc_u32 s21, s7, 0
  s_mov_b32 s22, 0x7fffffff
  v_and_b32_e32 v11, s22, v1
  v_xor_b32_e32 v12, 16, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v13, v12, v11
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v11, v11, v13
  v_xor_b32_e32 v12, 8, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v13, v12, v11
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v11, v11, v13
  v_xor_b32_e32 v12, 4, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v13, v12, v11
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v11, v11, v13
  v_xor_b32_e32 v12, 2, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v13, v12, v11
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v11, v11, v13
  v_xor_b32_e32 v12, 1, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v13, v12, v11
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v11, v11, v13
  v_mul_f32_e32 v14, 0x3c010204, v11
  v_rcp_f32_e32 v12, v11
  v_mul_f32_e32 v12, 0x42fe0000, v12
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_mul_f32_e32 v13, v1, v12
  v_rndne_f32_e32 v13, v13
  s_mov_b32 s22, 0x42fe0000
  s_mov_b32 s23, 0xc2fe0000
  v_min_f32_e32 v13, s22, v13
  v_max_f32_e32 v13, s23, v13
  v_cvt_i32_f32_e32 v15, v13
  v_mov_b32_e32 v16, v13
  v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v16, v16, v16 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v12, 16, v10
  v_lshlrev_b32_e32 v12, 2, v12
  ds_bpermute_b32 v17, v12, v16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_mul_f32_e32 v16, v14, v16
  s_mov_b32 s22, 0xff
  v_and_b32_e32 v15, s22, v15
  v_lshlrev_b32_e32 v12, 4, v10
  v_add_nc_u32_e32 v13, 4, v12
  v_add_nc_u32_e32 v17, 8, v12
  v_add_nc_u32_e32 v11, 12, v12
  ds_bpermute_b32 v18, v12, v15
  ds_bpermute_b32 v19, v13, v15
  ds_bpermute_b32 v20, v17, v15
  ds_bpermute_b32 v21, v11, v15
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v19, 8, v19
  v_or_b32_e32 v18, v18, v19
  v_lshlrev_b32_e32 v20, 16, v20
  v_or_b32_e32 v18, v18, v20
  v_lshlrev_b32_e32 v21, 24, v21
  v_or_b32_e32 v18, v18, v21
  v_lshlrev_b32_e32 v12, 2, v10
  v_cmp_gt_u32_e32 vcc_lo, 8, v10
  s_and_saveexec_b32 s24, vcc_lo
  global_store_b32 v12, v18, s[20:21] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v10
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b32 v12, v14, s[20:21]
  global_store_b32 v12, v16, s[20:21] offset:4
  s_mov_b32 exec_lo, s24
.LK_000fac:
  s_endpgm
.Lk_hc_up_mix_b8_end:
.size k_hc_up_mix_b8, .Lk_hc_up_mix_b8_end-k_hc_up_mix_b8

.rodata
.p2align 6
.amdhsa_kernel k_hc_up_mix_b8
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 3328
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 32
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
