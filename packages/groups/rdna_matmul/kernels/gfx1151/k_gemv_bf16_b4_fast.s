// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Modified from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_gemv_bf16_b8_fast.asm): 4-token gfx1151 variant.
// Native gfx1151 4-token BF16 GEMV matching k_gemv_bf16_b8_fast reduction order (0-ULP).
// Kernarg (48 B): +0x00 y, +0x08 W (bf16[M][K]), +0x10 x (f32[B][K]),
//   +0x18 M, +0x1c K (K % 1024 == 0), +0x20 y_stride (0 -> write tok 0 only), +0x24 x_stride.
// Launch: grid_x = M, block_x = 128, lds = 64.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_bf16_b4_fast
.p2align 8
.type k_gemv_bf16_b4_fast,@function
k_gemv_bf16_b4_fast:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s11, 10
  s_lshl_b32 s13, s11, 1
  s_mul_i32 s14, s2, s13
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_add_u32 s18, s8, s25
  s_addc_u32 s19, s9, 0
  s_add_u32 s20, s18, s25
  s_addc_u32 s21, s19, 0
  s_add_u32 s22, s20, s25
  s_addc_u32 s23, s21, 0
  s_mov_b32 s15, 0
  s_mov_b32 s16, 0x800
  s_mov_b32 s17, 0x1000
  s_mov_b32 s26, 0xffff0000
  v_lshlrev_b32_e32 v10, 4, v0
  v_lshlrev_b32_e32 v11, 5, v0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
.Lbf16_b4_loop:
  global_load_b128 v[12:15], v10, s[6:7]
  global_load_b128 v[16:19], v11, s[8:9]
  global_load_b128 v[20:23], v11, s[8:9] offset:16
  global_load_b128 v[24:27], v11, s[18:19]
  global_load_b128 v[28:31], v11, s[18:19] offset:16
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v6, 16, v12
  v_and_b32_e32 v7, s26, v12
  v_lshlrev_b32_e32 v8, 16, v13
  v_and_b32_e32 v9, s26, v13
  v_fmac_f32_e32 v1, v6, v16
  v_fmac_f32_e32 v1, v7, v17
  v_fmac_f32_e32 v1, v8, v18
  v_fmac_f32_e32 v1, v9, v19
  v_fmac_f32_e32 v2, v6, v24
  v_fmac_f32_e32 v2, v7, v25
  v_fmac_f32_e32 v2, v8, v26
  v_fmac_f32_e32 v2, v9, v27
  global_load_b128 v[16:19], v11, s[20:21]
  global_load_b128 v[24:27], v11, s[22:23]
  v_lshlrev_b32_e32 v3, 16, v14
  v_and_b32_e32 v12, s26, v14
  v_lshlrev_b32_e32 v13, 16, v15
  v_and_b32_e32 v14, s26, v15
  v_fmac_f32_e32 v1, v3, v20
  v_fmac_f32_e32 v1, v12, v21
  v_fmac_f32_e32 v1, v13, v22
  v_fmac_f32_e32 v1, v14, v23
  v_fmac_f32_e32 v2, v3, v28
  v_fmac_f32_e32 v2, v12, v29
  v_fmac_f32_e32 v2, v13, v30
  v_fmac_f32_e32 v2, v14, v31
  global_load_b128 v[20:23], v11, s[20:21] offset:16
  global_load_b128 v[28:31], v11, s[22:23] offset:16
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v4, v6, v16
  v_fmac_f32_e32 v4, v7, v17
  v_fmac_f32_e32 v4, v8, v18
  v_fmac_f32_e32 v4, v9, v19
  v_fmac_f32_e32 v5, v6, v24
  v_fmac_f32_e32 v5, v7, v25
  v_fmac_f32_e32 v5, v8, v26
  v_fmac_f32_e32 v5, v9, v27
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v3, v20
  v_fmac_f32_e32 v4, v12, v21
  v_fmac_f32_e32 v4, v13, v22
  v_fmac_f32_e32 v4, v14, v23
  v_fmac_f32_e32 v5, v3, v28
  v_fmac_f32_e32 v5, v12, v29
  v_fmac_f32_e32 v5, v13, v30
  v_fmac_f32_e32 v5, v14, v31
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc0 .Lbf16_b4_red
  s_add_u32 s6, s6, s16
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s17
  s_addc_u32 s9, s9, 0
  s_add_u32 s18, s18, s17
  s_addc_u32 s19, s19, 0
  s_add_u32 s20, s20, s17
  s_addc_u32 s21, s21, 0
  s_add_u32 s22, s22, s17
  s_addc_u32 s23, s23, 0
  s_branch .Lbf16_b4_loop
.Lbf16_b4_red:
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
  s_mov_b32 s28, 0x76543210
  s_mov_b32 s29, 0xfedcba98
  v_permlanex16_b32 v11, v1, s28, s29
  v_permlanex16_b32 v12, v2, s28, s29
  v_permlanex16_b32 v13, v4, s28, s29
  v_permlanex16_b32 v14, v5, s28, s29
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_and_b32_e32 v11, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s14, vcc_lo
  v_lshrrev_b32_e32 v10, 5, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_store_b32 v10, v1
  ds_store_b32 v10, v2 offset:16
  ds_store_b32 v10, v4 offset:32
  ds_store_b32 v10, v5 offset:48
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s14
  s_barrier
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .Lbf16_b4_end
  v_and_b32_e32 v10, 3, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32 v1, v10
  ds_load_b32 v2, v10 offset:16
  ds_load_b32 v4, v10 offset:32
  ds_load_b32 v5, v10 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_mov_b32_e32 v10, 0
  global_store_b32 v10, v1, s[4:5]
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lbf16_b4_end
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v2, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v4, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v5, s[4:5]
.Lbf16_b4_end:
  s_endpgm

.Lfunc_end_k_gemv_bf16_b4_fast:
  .size k_gemv_bf16_b4_fast, .Lfunc_end_k_gemv_bf16_b4_fast - k_gemv_bf16_b4_fast

.rodata
.p2align 6
.amdhsa_kernel k_gemv_bf16_b4_fast
  .amdhsa_group_segment_fixed_size 64
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 48
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_wavefront_size32 1
  .amdhsa_ieee_mode 0
  .amdhsa_dx10_clamp 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 32
  .amdhsa_next_free_sgpr 36
.end_amdhsa_kernel
