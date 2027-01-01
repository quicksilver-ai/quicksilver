// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Modified from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_gemv_q5k.asm): 4-stream batched gfx1151 variant.
// Native gfx1151 4-stream batched Q5_K GEMV (0-ULP bit-exact to 4x k_gemv_q5k).
// Reads W_q5k once across all 4 streams (e.g. MTP eh_proj 2048x4096 x 4 HC streams).
// Kernarg (48 B): +0x00 y, +0x08 W, +0x10 x, +0x18 M, +0x1C K, +0x20 y_stride_b, +0x24 x_stride_b, +0x28 n_tok
// Launch: grid_x = M, wg_x = 32, lds = 0.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_q5k_b4
.p2align 8
.type k_gemv_q5k_b4,@function
k_gemv_q5k_b4:
  s_load_b256 s[4:11], s[0:1], 0x0          // s[4:5] y, s[6:7] W, s[8:9] x0, s10 M, s11 K
  s_load_b128 s[36:39], s[0:1], 0x20        // s36 y_stride_b, s37 x_stride_b, s38 n_tok, s39 pad
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s11, 8                    // n_sb = K / 256
  s_mov_b32 s16, 0xb0                       // 176 B / Q5_K sb
  s_mov_b32 s17, 0x140                      // 320 B / 8 Q8_1 blocks
  s_mul_i32 s13, s12, s16                   // row_bytes
  s_mul_i32 s14, s2, s13                    // wg_id * row_bytes
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  // x1, x2, x3 pointers (clamped to x0 if stream >= n_tok)
  s_cmp_gt_u32 s38, 1
  s_cselect_b32 s14, s37, 0
  s_add_u32 s40, s8, s14
  s_addc_u32 s41, s9, 0
  s_cmp_gt_u32 s38, 2
  s_lshl_b32 s14, s37, 1
  s_cselect_b32 s14, s14, 0
  s_add_u32 s42, s8, s14
  s_addc_u32 s43, s9, 0
  s_cmp_gt_u32 s38, 3
  s_mul_i32 s14, s37, 3
  s_cselect_b32 s14, s14, 0
  s_add_u32 s44, s8, s14
  s_addc_u32 s45, s9, 0
  s_mov_b32 s30, 0x3f3f3f3f
  s_mov_b32 s31, 0x0f0f0f0f
  s_mov_b32 s32, 0x30303030
  s_mov_b32 s33, 0xbe000000                 // -0.125f
  s_mov_b32 s34, 0x01010101
  v_mov_b32_e32 v1, 0                       // acc0
  v_mov_b32_e32 v30, 0                      // acc1
  v_mov_b32_e32 v31, 0                      // acc2
  v_mov_b32_e32 v32, 0                      // acc3
  v_mov_b32_e32 v2, 0                       // zero offset
  v_lshlrev_b32_e32 v3, 2, v0               // lane * 4
  v_lshrrev_b32_e32 v25, 3, v0              // grp = lane >> 3 (0..3)
  s_mov_b32 s14, 0x50                       // 80 B = 2 Q8_1 blocks
  v_mul_lo_u32 v21, v25, s14                // grp * 80
  v_and_b32_e32 v26, 7, v0                  // sub = lane & 7
  v_lshlrev_b32_e32 v26, 2, v26             // sub * 4
  v_add_nc_u32_e32 v22, 8, v26
  v_add_nc_u32_e32 v22, v21, v22            // grp * 80 + 8 + sub * 4
  v_and_b32_e32 v23, 1, v25
  v_lshlrev_b32_e32 v23, 4, v23             // (grp & 1) * 16
  v_add_nc_u32_e32 v24, 8, v23              // (grp & 1) * 16 + 8
  v_lshlrev_b32_e32 v27, 1, v25             // grp * 2 (qh bit shift lo)
  v_add_nc_u32_e32 v28, 1, v27              // grp * 2 + 1 (qh bit shift hi)
  s_mov_b32 s15, 0
.Lloop_sb:
  // Load W superblock ONCE + stream 0 & 1 x blocks
  s_load_b128 s[20:23], s[6:7], 0x0
  global_load_b32 v19, v26, s[6:7] offset:16
  global_load_b32 v6, v3, s[6:7] offset:48
  global_load_b64 v[8:9], v21, s[8:9]
  global_load_b32 v7, v22, s[8:9]
  global_load_b64 v[10:11], v21, s[8:9] offset:40
  global_load_b32 v12, v22, s[8:9] offset:40
  global_load_b64 v[34:35], v21, s[40:41]
  global_load_b32 v33, v22, s[40:41]
  global_load_b64 v[36:37], v21, s[40:41] offset:40
  global_load_b32 v38, v22, s[40:41] offset:40
  global_load_b64 v[40:41], v21, s[42:43]
  global_load_b32 v39, v22, s[42:43]
  global_load_b64 v[42:43], v21, s[42:43] offset:40
  global_load_b32 v44, v22, s[42:43] offset:40
  global_load_b64 v[46:47], v21, s[44:45]
  global_load_b32 v45, v22, s[44:45]
  global_load_b64 v[48:49], v21, s[44:45] offset:40
  global_load_b32 v50, v22, s[44:45] offset:40
  s_waitcnt lgkmcnt(0)
  // Unpack scales ONCE for all 4 streams
  v_cvt_f32_f16_e32 v4, s20
  s_lshr_b32 s20, s20, 16
  v_cvt_f32_f16_e32 v5, s20
  s_and_b32 s24, s21, s30
  s_and_b32 s25, s22, s30
  s_and_b32 s26, s23, s31
  s_lshr_b32 s14, s21, 2
  s_and_b32 s14, s14, s32
  s_or_b32 s26, s26, s14
  s_lshr_b32 s27, s23, 4
  s_and_b32 s27, s27, s31
  s_lshr_b32 s14, s22, 2
  s_and_b32 s14, s14, s32
  s_or_b32 s27, s27, s14
  v_mov_b32_e32 v15, s26
  v_mov_b32_e32 v16, s27
  v_cmp_le_u32_e32 vcc_lo, 2, v25
  v_cndmask_b32_e32 v13, s24, v15, vcc_lo
  v_cndmask_b32_e32 v14, s25, v16, vcc_lo
  v_bfe_u32 v15, v13, v23, 8
  v_bfe_u32 v16, v14, v23, 8
  v_bfe_u32 v17, v13, v24, 8
  v_bfe_u32 v18, v14, v24, 8
  v_cvt_f32_u32_e32 v15, v15
  v_cvt_f32_u32_e32 v16, v16
  v_cvt_f32_u32_e32 v17, v17
  v_cvt_f32_u32_e32 v18, v18
  v_mul_f32_e32 v15, v4, v15                // sc_lo = d * sc0
  v_mul_f32_e32 v16, v5, v16                // m_lo  = dmin * m0
  v_mul_f32_e32 v17, v4, v17                // sc_hi = d * sc1
  v_mul_f32_e32 v18, v5, v18                // m_hi  = dmin * m1
  // Wait for W + x0 (12 loads after x0 = vmcnt(12))
  s_waitcnt vmcnt(12)
  // Unpack 5-bit weights ONCE into v13 (lo) and v14 (hi)
  v_and_b32_e32 v13, s31, v6
  v_lshrrev_b32_e32 v29, v27, v19
  v_and_b32_e32 v29, s34, v29
  v_lshlrev_b32_e32 v29, 4, v29
  v_or_b32_e32 v13, v13, v29                // w_lo (4x uint5 packed in bytes)
  v_lshrrev_b32_e32 v14, 4, v6
  v_and_b32_e32 v14, s31, v14
  v_lshrrev_b32_e32 v29, v28, v19
  v_and_b32_e32 v29, s34, v29
  v_lshlrev_b32_e32 v29, 4, v29
  v_or_b32_e32 v14, v14, v29                // w_hi (4x uint5 packed in bytes)

  // Stream 0 (exact k_gemv_q5k arithmetic)
  v_dot4_i32_iu8 v51, v7, v13, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v15, v8
  v_fmac_f32_e32 v1, v52, v51
  v_mul_f32_e32 v52, v16, v9
  v_fmac_f32_e32 v1, s33, v52
  v_dot4_i32_iu8 v51, v12, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v17, v10
  v_fmac_f32_e32 v1, v52, v51
  v_mul_f32_e32 v52, v18, v11
  v_fmac_f32_e32 v1, s33, v52

  // Stream 1
  s_waitcnt vmcnt(8)
  v_dot4_i32_iu8 v51, v33, v13, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v15, v34
  v_fmac_f32_e32 v30, v52, v51
  v_mul_f32_e32 v52, v16, v35
  v_fmac_f32_e32 v30, s33, v52
  v_dot4_i32_iu8 v51, v38, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v17, v36
  v_fmac_f32_e32 v30, v52, v51
  v_mul_f32_e32 v52, v18, v37
  v_fmac_f32_e32 v30, s33, v52

  // Stream 2
  s_waitcnt vmcnt(4)
  v_dot4_i32_iu8 v51, v39, v13, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v15, v40
  v_fmac_f32_e32 v31, v52, v51
  v_mul_f32_e32 v52, v16, v41
  v_fmac_f32_e32 v31, s33, v52
  v_dot4_i32_iu8 v51, v44, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v17, v42
  v_fmac_f32_e32 v31, v52, v51
  v_mul_f32_e32 v52, v18, v43
  v_fmac_f32_e32 v31, s33, v52

  // Stream 3
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8 v51, v45, v13, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v15, v46
  v_fmac_f32_e32 v32, v52, v51
  v_mul_f32_e32 v52, v16, v47
  v_fmac_f32_e32 v32, s33, v52
  v_dot4_i32_iu8 v51, v50, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v51, v51
  v_mul_f32_e32 v52, v17, v48
  v_fmac_f32_e32 v32, v52, v51
  v_mul_f32_e32 v52, v18, v49
  v_fmac_f32_e32 v32, s33, v52

  s_add_u32 s6, s6, s16
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s17
  s_addc_u32 s9, s9, 0
  s_add_u32 s40, s40, s17
  s_addc_u32 s41, s41, 0
  s_add_u32 s42, s42, s17
  s_addc_u32 s43, s43, 0
  s_add_u32 s44, s44, s17
  s_addc_u32 s45, s45, 0
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc1 .Lloop_sb

  // Wave32 reductions (exact k_gemv_q5k order for every stream)
  v_mov_b32_e32 v7, 64
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v8, v7, v1
  v_add_f32_dpp v30, v30, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v30, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v30, v30, v30 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v30, v30, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v9, v7, v30
  v_add_f32_dpp v31, v31, v31 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v31, v31, v31 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v31, v31, v31 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v31, v31, v31 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v10, v7, v31
  v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v11, v7, v32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v30, v30, v9
  v_add_f32_e32 v31, v31, v10
  v_add_f32_e32 v32, v32, v11

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s18, s2, 2
  s_add_u32 s4, s4, s18
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v1, s[4:5]
  s_cmp_le_u32 s38, 1
  s_cbranch_scc1 .Ldone
  s_add_u32 s4, s4, s36
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v30, s[4:5]
  s_cmp_le_u32 s38, 2
  s_cbranch_scc1 .Ldone
  s_add_u32 s4, s4, s36
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v31, s[4:5]
  s_cmp_le_u32 s38, 3
  s_cbranch_scc1 .Ldone
  s_add_u32 s4, s4, s36
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v32, s[4:5]
.Ldone:
  s_endpgm
.Lk_gemv_q5k_b4_end:
.size k_gemv_q5k_b4, .Lk_gemv_q5k_b4_end-k_gemv_q5k_b4

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q5k_b4
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 48
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
.end_amdhsa_kernel
