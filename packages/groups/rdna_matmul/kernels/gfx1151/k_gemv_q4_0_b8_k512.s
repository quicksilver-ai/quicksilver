// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0_b8_k512.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_q4_0_b8_k512
.p2align 8
.type k_gemv_q4_0_b8_k512,@function
k_gemv_q4_0_b8_k512:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s12, 0x240
  s_mul_i32 s13, s2, s12
  s_add_u32 s6, s6, s13
  s_addc_u32 s7, s7, 0
  s_add_u32 s18, s8, s25
  s_addc_u32 s19, s9, 0
  s_add_u32 s20, s18, s25
  s_addc_u32 s21, s19, 0
  s_add_u32 s22, s20, s25
  s_addc_u32 s23, s21, 0
  s_add_u32 s28, s22, s25
  s_addc_u32 s29, s23, 0
  s_add_u32 s30, s28, s25
  s_addc_u32 s31, s29, 0
  s_add_u32 s32, s30, s25
  s_addc_u32 s33, s31, 0
  s_add_u32 s34, s32, s25
  s_addc_u32 s35, s33, 0
  s_mov_b32 s26, 0xf0f0f0f
  s_mov_b32 s27, 0xc1000000
  v_lshrrev_b32_e32 v3, 4, v0
  v_and_b32_e32 v11, 15, v0
  v_mul_lo_u32 v10, v11, 40
  s_mov_b32 s14, 0x120
  v_mul_lo_u32 v12, s14, v3
  v_mul_lo_u32 v13, v11, 18
  v_add_nc_u32_e32 v12, v12, v13
  global_load_u16 v14, v12, s[6:7]
  global_load_b128 v[16:19], v12, s[6:7] offset:2
  global_load_b64 v[24:25], v10, s[8:9]
  global_load_b128 v[26:29], v10, s[8:9] offset:8
  global_load_b128 v[30:33], v10, s[8:9] offset:24
  global_load_b64 v[34:35], v10, s[18:19]
  global_load_b128 v[36:39], v10, s[18:19] offset:8
  global_load_b128 v[40:43], v10, s[18:19] offset:24
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v14, v14
  v_lshrrev_b32_e32 v20, 4, v16
  v_lshrrev_b32_e32 v21, 4, v17
  v_lshrrev_b32_e32 v22, 4, v18
  v_lshrrev_b32_e32 v23, 4, v19
  v_and_b32_e32 v20, s26, v20
  v_and_b32_e32 v21, s26, v21
  v_and_b32_e32 v22, s26, v22
  v_and_b32_e32 v23, s26, v23
  v_and_b32_e32 v16, s26, v16
  v_and_b32_e32 v17, s26, v17
  v_and_b32_e32 v18, s26, v18
  v_and_b32_e32 v19, s26, v19
  v_dot4_i32_iu8 v44, v16, v26, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v27, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v28, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v29, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v30, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v31, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v1, v14, v44
  global_load_b64 v[24:25], v10, s[20:21]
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
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v2, v14, v44
  global_load_b64 v[34:35], v10, s[22:23]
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
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v4, v14, v44
  global_load_b64 v[24:25], v10, s[28:29]
  global_load_b128 v[26:29], v10, s[28:29] offset:8
  global_load_b128 v[30:33], v10, s[28:29] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v5, v14, v44
  global_load_b64 v[34:35], v10, s[30:31]
  global_load_b128 v[36:39], v10, s[30:31] offset:8
  global_load_b128 v[40:43], v10, s[30:31] offset:24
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
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v6, v14, v44
  global_load_b64 v[24:25], v10, s[32:33]
  global_load_b128 v[26:29], v10, s[32:33] offset:8
  global_load_b128 v[30:33], v10, s[32:33] offset:24
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v7, v14, v44
  global_load_b64 v[34:35], v10, s[34:35]
  global_load_b128 v[36:39], v10, s[34:35] offset:8
  global_load_b128 v[40:43], v10, s[34:35] offset:24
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
  v_mul_f32_e32 v44, v24, v44
  v_fmac_f32_e32 v44, s27, v25
  v_mul_f32_e32 v8, v14, v44
  v_dot4_i32_iu8 v44, v16, v36, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v17, v37, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v18, v38, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v19, v39, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v20, v40, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v21, v41, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v22, v42, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8 v44, v23, v43, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_mul_f32_e32 v44, v34, v44
  v_fmac_f32_e32 v44, s27, v35
  v_mul_f32_e32 v9, v14, v44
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
  v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 3
  s_add_u32 s4, s4, s17
  s_addc_u32 s5, s5, 0
  v_lshlrev_b32_e32 v10, 2, v3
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
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v6, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v7, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v8, s[4:5]
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  global_store_b32 v10, v9, s[4:5]
  s_endpgm
.Lk_gemv_q4_0_b8_k512_end:
.size k_gemv_q4_0_b8_k512, .Lk_gemv_q4_0_b8_k512_end-k_gemv_q4_0_b8_k512

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q4_0_b8_k512
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 48
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
