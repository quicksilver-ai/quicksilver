// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_gemv_q5k.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_gemv_q5k
.p2align 8
.type k_gemv_q5k,@function
k_gemv_q5k:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s12, s11, 8
  s_mov_b32 s16, 0xb0
  s_mov_b32 s17, 0x140
  s_mul_i32 s13, s12, s16
  s_mul_i32 s14, s2, s13
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_mov_b32 s30, 0x3f3f3f3f
  s_mov_b32 s31, 0xf0f0f0f
  s_mov_b32 s32, 0x30303030
  s_mov_b32 s33, 0xbe000000
  s_mov_b32 s34, 0x1010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshlrev_b32_e32 v3, 2, v0
  v_lshrrev_b32_e32 v25, 3, v0
  s_mov_b32 s14, 0x50
  v_mul_lo_u32 v21, v25, s14
  v_and_b32_e32 v26, 7, v0
  v_lshlrev_b32_e32 v26, 2, v26
  v_add_nc_u32_e32 v22, 8, v26
  v_add_nc_u32_e32 v22, v21, v22
  v_and_b32_e32 v23, 1, v25
  v_lshlrev_b32_e32 v23, 4, v23
  v_add_nc_u32_e32 v24, 8, v23
  v_lshlrev_b32_e32 v27, 1, v25
  v_add_nc_u32_e32 v28, 1, v27
  s_mov_b32 s15, 0
.LK_0000a4:
  s_load_b128 s[20:23], s[6:7], 0x0
  global_load_b32 v19, v26, s[6:7] offset:16
  global_load_b32 v6, v3, s[6:7] offset:48
  global_load_b64 v[8:9], v21, s[8:9]
  global_load_b32 v7, v22, s[8:9]
  global_load_b64 v[10:11], v21, s[8:9] offset:40
  global_load_b32 v12, v22, s[8:9] offset:40
  s_waitcnt lgkmcnt(0)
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
  v_mul_f32_e32 v15, v4, v15
  v_mul_f32_e32 v16, v5, v16
  v_mul_f32_e32 v17, v4, v17
  v_mul_f32_e32 v18, v5, v18
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v13, s31, v6
  v_lshrrev_b32_e32 v29, v27, v19
  v_and_b32_e32 v29, s34, v29
  v_lshlrev_b32_e32 v29, 4, v29
  v_or_b32_e32 v13, v13, v29
  v_dot4_i32_iu8 v13, v7, v13, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v13, v13
  v_mul_f32_e32 v15, v15, v8
  v_fmac_f32_e32 v1, v15, v13
  v_mul_f32_e32 v16, v16, v9
  v_fmac_f32_e32 v1, s33, v16
  v_lshrrev_b32_e32 v14, 4, v6
  v_and_b32_e32 v14, s31, v14
  v_lshrrev_b32_e32 v29, v28, v19
  v_and_b32_e32 v29, s34, v29
  v_lshlrev_b32_e32 v29, 4, v29
  v_or_b32_e32 v14, v14, v29
  v_dot4_i32_iu8 v14, v12, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v14, v14
  v_mul_f32_e32 v17, v17, v10
  v_fmac_f32_e32 v1, v17, v14
  v_mul_f32_e32 v18, v18, v11
  v_fmac_f32_e32 v1, s33, v18
  s_add_u32 s6, s6, s16
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s17
  s_addc_u32 s9, s9, 0
  s_add_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc1 .LK_0000a4
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v7, 64
  ds_bpermute_b32 v7, v7, v1
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s18, s2, 2
  s_add_u32 s4, s4, s18
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v1, s[4:5]
  s_endpgm
.Lk_gemv_q5k_end:
.size k_gemv_q5k, .Lk_gemv_q5k_end-k_gemv_q5k

.rodata
.p2align 6
.amdhsa_kernel k_gemv_q5k
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
