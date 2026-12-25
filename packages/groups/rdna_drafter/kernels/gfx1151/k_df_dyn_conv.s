// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_df_dyn_conv.asm) for gfx1151
// Verified: byte-exact gfx1201 roundtrip + plasm_isa.py gfx1151 verify (LLVM 19.1.1)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_df_dyn_conv
.p2align 8
.type k_df_dyn_conv,@function
k_df_dyn_conv:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s18, s2, 3
  s_and_b32 s19, s2, 7
  s_lshl_b32 s19, s19, 8
  v_add_nc_u32_e32 v1, s19, v0
  v_lshlrev_b32_e32 v2, 2, v1
  s_lshl_b32 s20, s18, 11
  v_add_nc_u32_e32 v3, s20, v1
  s_lshl_b32 s20, s18, 13
  s_lshl_b32 s21, s16, 14
  s_add_u32 s10, s10, s21
  s_addc_u32 s11, s11, 0
  s_lshl_b32 s21, s18, 11
  s_lshl_b32 s22, s16, 10
  s_add_u32 s21, s21, s22
  s_add_u32 s8, s8, s21
  s_addc_u32 s9, s9, 0
  v_lshrrev_b32_e32 v4, 4, v1
  v_lshlrev_b32_e32 v4, 2, v4
  s_add_u32 s22, s6, s20
  s_addc_u32 s23, s7, 0
  global_load_b32 v5, v2, s[22:23]
  global_load_b32 v6, v2, s[10:11]
  global_load_b32 v7, v4, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v6, v6, v7
  v_mul_f32_e32 v5, v5, v6
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .LK_0000e0
  s_sub_u32 s21, s18, 1
  s_lshl_b32 s21, s21, 13
  s_add_u32 s24, s6, s21
  s_addc_u32 s25, s7, 0
  global_load_b32 v6, v2, s[24:25]
  v_add_nc_u32_e32 v18, 0x2000, v2
  global_load_b32 v7, v18, s[10:11]
  global_load_b32 v8, v4, s[8:9] offset:512
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v7, v7, v8
  v_fmac_f32_e32 v5, v6, v7
.LK_0000e0:
  s_or_b32 s21, s12, s13
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_000108
  s_add_u32 s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_load_b32 v6, v2, s[12:13]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v5, v5, v6
.LK_000108:
  s_or_b32 s21, s4, s5
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_000128
  s_add_u32 s4, s4, s20
  s_addc_u32 s5, s5, 0
  global_store_b32 v2, v5, s[4:5]
.LK_000128:
  s_or_b32 s21, s14, s15
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .LK_0002e4
  v_and_b32_e32 v6, 31, v0
  v_lshrrev_b32_e32 v7, 5, v3
  v_readfirstlane_b32 s22, v7
  s_mul_i32 s22, s22, 40
  s_add_u32 s20, s14, s22
  s_addc_u32 s21, s15, 0
  s_mov_b32 s22, 0x7fffffff
  v_and_b32_e32 v7, s22, v5
  v_xor_b32_e32 v8, 16, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v9, v8, v7
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v7, v7, v9
  v_xor_b32_e32 v8, 8, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v9, v8, v7
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v7, v7, v9
  v_xor_b32_e32 v8, 4, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v9, v8, v7
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v7, v7, v9
  v_xor_b32_e32 v8, 2, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v9, v8, v7
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v7, v7, v9
  v_xor_b32_e32 v8, 1, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v9, v8, v7
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v7, v7, v9
  v_mul_f32_e32 v10, 0x3c010204, v7
  v_rcp_f32_e32 v8, v7
  v_mul_f32_e32 v8, 0x42fe0000, v8
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, 0, v8, vcc_lo
  v_mul_f32_e32 v9, v5, v8
  v_rndne_f32_e32 v9, v9
  s_mov_b32 s22, 0x42fe0000
  s_mov_b32 s23, 0xc2fe0000
  v_min_f32_e32 v9, s22, v9
  v_max_f32_e32 v9, s23, v9
  v_cvt_i32_f32_e32 v11, v9
  v_mov_b32_e32 v12, v9
  v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_xor_b32_e32 v8, 16, v6
  v_lshlrev_b32_e32 v8, 2, v8
  ds_bpermute_b32 v13, v8, v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v12, v12, v13
  v_mul_f32_e32 v12, v10, v12
  s_mov_b32 s22, 0xff
  v_and_b32_e32 v11, s22, v11
  v_lshlrev_b32_e32 v8, 4, v6
  v_add_nc_u32_e32 v9, 4, v8
  v_add_nc_u32_e32 v13, 8, v8
  v_add_nc_u32_e32 v7, 12, v8
  ds_bpermute_b32 v14, v8, v11
  ds_bpermute_b32 v15, v9, v11
  ds_bpermute_b32 v16, v13, v11
  ds_bpermute_b32 v17, v7, v11
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v15, 8, v15
  v_or_b32_e32 v14, v14, v15
  v_lshlrev_b32_e32 v16, 16, v16
  v_or_b32_e32 v14, v14, v16
  v_lshlrev_b32_e32 v17, 24, v17
  v_or_b32_e32 v14, v14, v17
  v_lshlrev_b32_e32 v8, 2, v6
  v_cmp_gt_u32_e32 vcc_lo, 8, v6
  s_and_saveexec_b32 s24, vcc_lo
  global_store_b32 v8, v14, s[20:21] offset:8
  v_cmp_eq_u32_e32 vcc_lo, 0, v6
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b32 v8, v10, s[20:21]
  global_store_b32 v8, v12, s[20:21] offset:4
  s_mov_b32 exec_lo, s24
.LK_0002e4:
  s_endpgm
.Lk_df_dyn_conv_end:
.size k_df_dyn_conv, .Lk_df_dyn_conv_end-k_df_dyn_conv

.rodata
.p2align 6
.amdhsa_kernel k_df_dyn_conv
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 56
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 32
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
