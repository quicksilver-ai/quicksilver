// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Modified from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_gdn_norm_gate_q8.asm): DPP/permlanex16 gfx1151 variant.
// Fast gfx1151 k_gdn_norm_gate_q8: 0-ULP identical to ROCm/plasm k_gdn_norm_gate_q8,
// replacing 36 ds_bpermute waits with v_permlanex16_b32 + DPP + global_store_b8.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.p2align 8
.globl k_gdn_norm_gate_q8
.type k_gdn_norm_gate_q8,@function
k_gdn_norm_gate_q8:
  s_mov_b32 s105, s2
  s_lshr_b32 s2, s105, 5
  s_and_b32 s3, s105, 31
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[18:19], s[0:1], 0x38
  s_mov_b32 s26, 0x76543210
  s_mov_b32 s27, 0xfedcba98
  v_lshlrev_b32_e32 v1, 2, v0
  v_mov_b32_e32 v16, 0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, 0x1400
  s_mul_i32 s20, s2, s20
  s_add_u32 s4, s4, s20
  s_addc_u32 s5, s5, 0
  s_lshl_b32 s20, s2, 15
  s_mov_b32 s21, 0x4000
  s_add_u32 s20, s20, s21
  s_lshl_b32 s22, s3, 9
  s_add_u32 s20, s20, s22
  s_add_u32 s6, s6, s20
  s_addc_u32 s7, s7, 0
  s_mov_b32 s20, 0xc000
  s_mul_i32 s20, s2, s20
  s_add_u32 s20, s20, s22
  s_add_u32 s8, s8, s20
  s_addc_u32 s9, s9, 0
  global_load_b32 v2, v1, s[6:7]
  global_load_b32 v3, v1, s[6:7] offset:128
  global_load_b32 v4, v1, s[6:7] offset:256
  global_load_b32 v5, v1, s[6:7] offset:384
  global_load_b32 v6, v1, s[18:19]
  global_load_b32 v7, v1, s[18:19] offset:128
  global_load_b32 v8, v1, s[18:19] offset:256
  global_load_b32 v9, v1, s[18:19] offset:384
  global_load_b32 v10, v1, s[8:9]
  global_load_b32 v11, v1, s[8:9] offset:128
  global_load_b32 v12, v1, s[8:9] offset:256
  global_load_b32 v13, v1, s[8:9] offset:384
  // Q8_1 base for head s3: s[4:5] + (s3 * 4) * 40 = s[4:5] + s3 * 160
  s_mul_i32 s24, s3, 160
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v14, v2, v2
  v_fmac_f32_e32 v14, v3, v3
  v_fmac_f32_e32 v14, v4, v4
  v_fmac_f32_e32 v14, v5, v5
  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v14, v14, v14 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_permlanex16_b32 v15, v14, s26, s27
  v_add_f32_e32 v14, v14, v15
  v_readfirstlane_b32 s31, v14
  v_mov_b32_e32 v14, s31
  v_mul_f32_e32 v14, 0x3c000000, v14
  v_add_f32_e32 v14, 0x358637bd, v14
  v_rsq_f32_e32 v14, v14
  v_mul_f32_e32 v2, v2, v14
  v_mul_f32_e32 v3, v3, v14
  v_mul_f32_e32 v4, v4, v14
  v_mul_f32_e32 v5, v5, v14
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v3, v3, v7
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_mul_f32_e32 v12, 0xbfb8aa3b, v12
  v_mul_f32_e32 v13, 0xbfb8aa3b, v13
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_exp_f32_e32 v12, v12
  v_exp_f32_e32 v13, v13
  v_add_f32_e32 v10, 1.0, v10
  v_add_f32_e32 v11, 1.0, v11
  v_add_f32_e32 v12, 1.0, v12
  v_add_f32_e32 v13, 1.0, v13
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_rcp_f32_e32 v12, v12
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v2, v2, v10
  v_mul_f32_e32 v3, v3, v11
  v_mul_f32_e32 v4, v4, v12
  v_mul_f32_e32 v5, v5, v13
  // Interleaved 4-block Q8_1 quantization (0-ULP identical to k_gdn_norm_gate_q8)
  v_and_b32_e32 v6, 0x7fffffff, v2
  v_and_b32_e32 v7, 0x7fffffff, v3
  v_and_b32_e32 v8, 0x7fffffff, v4
  v_and_b32_e32 v9, 0x7fffffff, v5
  v_permlanex16_b32 v10, v6, s26, s27
  v_permlanex16_b32 v11, v7, s26, s27
  v_permlanex16_b32 v12, v8, s26, s27
  v_permlanex16_b32 v13, v9, s26, s27
  v_max_f32_e32 v6, v6, v10
  v_max_f32_e32 v7, v7, v11
  v_max_f32_e32 v8, v8, v12
  v_max_f32_e32 v9, v9, v13
  v_max_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  // d = amax * (1/127) in v20, v22, v24, v26; inv = amax > 0 ? 127 * rcp(amax) : 0 in v10..v13
  v_mul_f32_e32 v20, 0x3c010204, v6
  v_mul_f32_e32 v22, 0x3c010204, v7
  v_mul_f32_e32 v24, 0x3c010204, v8
  v_mul_f32_e32 v26, 0x3c010204, v9
  v_rcp_f32_e32 v10, v6
  v_rcp_f32_e32 v11, v7
  v_rcp_f32_e32 v12, v8
  v_rcp_f32_e32 v13, v9
  v_mul_f32_e32 v10, 0x42fe0000, v10
  v_mul_f32_e32 v11, 0x42fe0000, v11
  v_mul_f32_e32 v12, 0x42fe0000, v12
  v_mul_f32_e32 v13, 0x42fe0000, v13
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v11, 0, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v13, 0, v13, vcc_lo
  v_mul_f32_e32 v2, v2, v10
  v_mul_f32_e32 v3, v3, v11
  v_mul_f32_e32 v4, v4, v12
  v_mul_f32_e32 v5, v5, v13
  v_rndne_f32_e32 v2, v2
  v_rndne_f32_e32 v3, v3
  v_rndne_f32_e32 v4, v4
  v_rndne_f32_e32 v5, v5
  v_min_f32_e32 v2, 0x42fe0000, v2
  v_min_f32_e32 v3, 0x42fe0000, v3
  v_min_f32_e32 v4, 0x42fe0000, v4
  v_min_f32_e32 v5, 0x42fe0000, v5
  v_max_f32_e32 v2, 0xc2fe0000, v2
  v_max_f32_e32 v3, 0xc2fe0000, v3
  v_max_f32_e32 v4, 0xc2fe0000, v4
  v_max_f32_e32 v5, 0xc2fe0000, v5
  v_cvt_i32_f32_e32 v10, v2
  v_cvt_i32_f32_e32 v11, v3
  v_cvt_i32_f32_e32 v12, v4
  v_cvt_i32_f32_e32 v13, v5
  // Exact same sum tree order as original: quad 1, quad 2, xmask 4, xmask 8, xor 16
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_permlanex16_b32 v6, v2, s26, s27
  v_permlanex16_b32 v7, v3, s26, s27
  v_permlanex16_b32 v8, v4, s26, s27
  v_permlanex16_b32 v9, v5, s26, s27
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_mul_f32_e32 v21, v20, v2
  v_mul_f32_e32 v23, v22, v3
  v_mul_f32_e32 v25, v24, v4
  v_mul_f32_e32 v27, v26, v5
  global_store_b8 v0, v10, s[4:5] offset:8
  global_store_b8 v0, v11, s[4:5] offset:48
  global_store_b8 v0, v12, s[4:5] offset:88
  global_store_b8 v0, v13, s[4:5] offset:128
  s_mov_b32 exec_lo, 1
  global_store_b64 v16, v[20:21], s[4:5] offset:0
  global_store_b64 v16, v[22:23], s[4:5] offset:40
  global_store_b64 v16, v[24:25], s[4:5] offset:80
  global_store_b64 v16, v[26:27], s[4:5] offset:120
  s_mov_b32 exec_lo, -1
  s_endpgm

.Lfunc_end_k_gdn_norm_gate_q8:
  .size k_gdn_norm_gate_q8, .Lfunc_end_k_gdn_norm_gate_q8 - k_gdn_norm_gate_q8

.rodata
.p2align 6
.amdhsa_kernel k_gdn_norm_gate_q8
  .amdhsa_group_segment_fixed_size 0
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 96
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_wavefront_size32 1
  .amdhsa_ieee_mode 0
  .amdhsa_dx10_clamp 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 28
  .amdhsa_next_free_sgpr 40
.end_amdhsa_kernel
