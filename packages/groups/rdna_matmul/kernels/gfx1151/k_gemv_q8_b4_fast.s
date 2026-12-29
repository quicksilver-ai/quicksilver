// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Translated from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_fast.asm) for gfx1151.
// Verified via plasm_isa.py + LLVM 19.1.1
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_q8_b4_fast
.p2align 8
.type k_gemv_q8_b4_fast,@function
k_gemv_q8_b4_fast:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s11, 5
  s_mul_i32 s13, s12, 34
  s_mul_i32 s14, s2, s13
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_lshr_b32 s12, s11, 11
  s_add_u32 s18, s8, s25
  s_addc_u32 s19, s9, 0
  s_add_u32 s20, s18, s25
  s_addc_u32 s21, s19, 0
  s_add_u32 s22, s20, s25
  s_addc_u32 s23, s21, 0
  s_mov_b32 s15, 0
  s_mov_b32 s16, 0x880
  s_mov_b32 s17, 0xa00
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mul_lo_u32 v10, v0, 40
  v_mul_lo_u32 v12, v0, 34
.LK_00007c:
  global_load_u16 v14, v12, s[6:7]
  global_load_b128 v[16:19], v12, s[6:7] offset:2
  global_load_b128 v[20:23], v12, s[6:7] offset:18
  global_load_b32 v24, v10, s[8:9]
  global_load_b128 v[26:29], v10, s[8:9] offset:8
  global_load_b128 v[30:33], v10, s[8:9] offset:24
  global_load_b32 v34, v10, s[18:19]
  global_load_b128 v[36:39], v10, s[18:19] offset:8
  global_load_b128 v[40:43], v10, s[18:19] offset:24
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v14, v14.l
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
  v_fmac_f32_e32 v1, v45, v44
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
  v_fmac_f32_e32 v2, v45, v44
  global_load_b32 v34, v10, s[22:23]
  global_load_b128 v[36:39], v10, s[22:23] offset:8
  global_load_b128 v[40:43], v10, s[22:23] offset:24
  s_waitcnt vmcnt(0)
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
  v_fmac_f32_e32 v4, v45, v44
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
  v_fmac_f32_e32 v5, v45, v44
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc0 .LK_0002a4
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
  s_branch .LK_00007c
.LK_0002a4:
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
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  ds_bpermute_b32 v13, v10, v4
  ds_bpermute_b32 v14, v10, v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000390
  v_mov_b32_e32 v10, 0
  ds_store_b32 v10, v1
  ds_store_b32 v10, v2 offset:4
  ds_store_b32 v10, v4 offset:8
  ds_store_b32 v10, v5 offset:12
  s_waitcnt lgkmcnt(0)
.LK_000390:
  s_mov_b32 exec_lo, s14
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000434
  v_mov_b32_e32 v10, 0
  ds_load_b32 v11, v10
  ds_load_b32 v12, v10 offset:4
  ds_load_b32 v13, v10 offset:8
  ds_load_b32 v14, v10 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  s_lshl_b32 s17, s2, 2
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v1, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v2, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v4, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v5, s[4:5]
.LK_000434:
  s_endpgm
.Lfunc_end_k_gemv_q8_b4_fast:
.size k_gemv_q8_b4_fast, .Lfunc_end_k_gemv_q8_b4_fast-k_gemv_q8_b4_fast

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q8_b4_fast
    .amdhsa_group_segment_fixed_size 32
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 32
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
.end_amdhsa_kernel
