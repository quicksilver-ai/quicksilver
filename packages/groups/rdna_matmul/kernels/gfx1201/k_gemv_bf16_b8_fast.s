// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4/kernels/k_gemv_bf16_b8_fast.asm) for gfx1201
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text
.globl k_gemv_bf16_b8_fast
.p2align 8
.type k_gemv_bf16_b8_fast,@function
k_gemv_bf16_b8_fast:
  s_mov_b32 s2, ttmp9
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[24:25], s[0:1], 0x20
  s_wait_kmcnt 0x0
  s_lshr_b32 s12, s11, 10
  s_lshl_b32 s13, s11, 1
  s_mul_i32 s14, s2, s13
  s_add_co_u32 s6, s6, s14
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s18, s8, s25
  s_add_co_ci_u32 s19, s9, 0
  s_add_co_u32 s20, s18, s25
  s_add_co_ci_u32 s21, s19, 0
  s_add_co_u32 s22, s20, s25
  s_add_co_ci_u32 s23, s21, 0
  s_add_co_u32 s28, s22, s25
  s_add_co_ci_u32 s29, s23, 0
  s_add_co_u32 s30, s28, s25
  s_add_co_ci_u32 s31, s29, 0
  s_add_co_u32 s32, s30, s25
  s_add_co_ci_u32 s33, s31, 0
  s_add_co_u32 s34, s32, s25
  s_add_co_ci_u32 s35, s33, 0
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
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
.LK_0000a8:
  global_load_b128 v[12:15], v10, s[6:7]
  global_load_b128 v[20:23], v11, s[8:9]
  global_load_b128 v[24:27], v11, s[8:9] offset:16
  global_load_b128 v[28:31], v11, s[18:19]
  global_load_b128 v[32:35], v11, s[18:19] offset:16
  s_wait_loadcnt 0x0
  v_lshlrev_b32_e32 v16, 16, v12
  v_and_b32_e32 v17, s26, v12
  v_lshlrev_b32_e32 v18, 16, v13
  v_and_b32_e32 v19, s26, v13
  v_lshlrev_b32_e32 v36, 16, v14
  v_and_b32_e32 v37, s26, v14
  v_lshlrev_b32_e32 v38, 16, v15
  v_and_b32_e32 v39, s26, v15
  v_fmac_f32_e32 v1, v16, v20
  v_fmac_f32_e32 v1, v17, v21
  v_fmac_f32_e32 v1, v18, v22
  v_fmac_f32_e32 v1, v19, v23
  v_fmac_f32_e32 v1, v36, v24
  v_fmac_f32_e32 v1, v37, v25
  v_fmac_f32_e32 v1, v38, v26
  v_fmac_f32_e32 v1, v39, v27
  global_load_b128 v[20:23], v11, s[20:21]
  global_load_b128 v[24:27], v11, s[20:21] offset:16
  v_fmac_f32_e32 v2, v16, v28
  v_fmac_f32_e32 v2, v17, v29
  v_fmac_f32_e32 v2, v18, v30
  v_fmac_f32_e32 v2, v19, v31
  v_fmac_f32_e32 v2, v36, v32
  v_fmac_f32_e32 v2, v37, v33
  v_fmac_f32_e32 v2, v38, v34
  v_fmac_f32_e32 v2, v39, v35
  global_load_b128 v[28:31], v11, s[22:23]
  global_load_b128 v[32:35], v11, s[22:23] offset:16
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v4, v16, v20
  v_fmac_f32_e32 v4, v17, v21
  v_fmac_f32_e32 v4, v18, v22
  v_fmac_f32_e32 v4, v19, v23
  v_fmac_f32_e32 v4, v36, v24
  v_fmac_f32_e32 v4, v37, v25
  v_fmac_f32_e32 v4, v38, v26
  v_fmac_f32_e32 v4, v39, v27
  global_load_b128 v[20:23], v11, s[28:29]
  global_load_b128 v[24:27], v11, s[28:29] offset:16
  v_fmac_f32_e32 v5, v16, v28
  v_fmac_f32_e32 v5, v17, v29
  v_fmac_f32_e32 v5, v18, v30
  v_fmac_f32_e32 v5, v19, v31
  v_fmac_f32_e32 v5, v36, v32
  v_fmac_f32_e32 v5, v37, v33
  v_fmac_f32_e32 v5, v38, v34
  v_fmac_f32_e32 v5, v39, v35
  global_load_b128 v[28:31], v11, s[30:31]
  global_load_b128 v[32:35], v11, s[30:31] offset:16
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v6, v16, v20
  v_fmac_f32_e32 v6, v17, v21
  v_fmac_f32_e32 v6, v18, v22
  v_fmac_f32_e32 v6, v19, v23
  v_fmac_f32_e32 v6, v36, v24
  v_fmac_f32_e32 v6, v37, v25
  v_fmac_f32_e32 v6, v38, v26
  v_fmac_f32_e32 v6, v39, v27
  global_load_b128 v[20:23], v11, s[32:33]
  global_load_b128 v[24:27], v11, s[32:33] offset:16
  v_fmac_f32_e32 v7, v16, v28
  v_fmac_f32_e32 v7, v17, v29
  v_fmac_f32_e32 v7, v18, v30
  v_fmac_f32_e32 v7, v19, v31
  v_fmac_f32_e32 v7, v36, v32
  v_fmac_f32_e32 v7, v37, v33
  v_fmac_f32_e32 v7, v38, v34
  v_fmac_f32_e32 v7, v39, v35
  global_load_b128 v[28:31], v11, s[34:35]
  global_load_b128 v[32:35], v11, s[34:35] offset:16
  s_wait_loadcnt 0x0
  v_fmac_f32_e32 v8, v16, v20
  v_fmac_f32_e32 v8, v17, v21
  v_fmac_f32_e32 v8, v18, v22
  v_fmac_f32_e32 v8, v19, v23
  v_fmac_f32_e32 v8, v36, v24
  v_fmac_f32_e32 v8, v37, v25
  v_fmac_f32_e32 v8, v38, v26
  v_fmac_f32_e32 v8, v39, v27
  v_fmac_f32_e32 v9, v16, v28
  v_fmac_f32_e32 v9, v17, v29
  v_fmac_f32_e32 v9, v18, v30
  v_fmac_f32_e32 v9, v19, v31
  v_fmac_f32_e32 v9, v36, v32
  v_fmac_f32_e32 v9, v37, v33
  v_fmac_f32_e32 v9, v38, v34
  v_fmac_f32_e32 v9, v39, v35
  s_add_co_u32 s15, s15, 1
  s_cmp_lt_u32 s15, s12
  s_cbranch_scc0 .LK_0002fc
  s_add_co_u32 s6, s6, s16
  s_add_co_ci_u32 s7, s7, 0
  s_add_co_u32 s8, s8, s17
  s_add_co_ci_u32 s9, s9, 0
  s_add_co_u32 s18, s18, s17
  s_add_co_ci_u32 s19, s19, 0
  s_add_co_u32 s20, s20, s17
  s_add_co_ci_u32 s21, s21, 0
  s_add_co_u32 s22, s22, s17
  s_add_co_ci_u32 s23, s23, 0
  s_add_co_u32 s28, s28, s17
  s_add_co_ci_u32 s29, s29, 0
  s_add_co_u32 s30, s30, s17
  s_add_co_ci_u32 s31, s31, 0
  s_add_co_u32 s32, s32, s17
  s_add_co_ci_u32 s33, s33, 0
  s_add_co_u32 s34, s34, s17
  s_add_co_ci_u32 s35, s35, 0
  s_branch .LK_0000a8
.LK_0002fc:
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
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v11, v10, v1
  ds_bpermute_b32 v12, v10, v2
  ds_bpermute_b32 v13, v10, v4
  ds_bpermute_b32 v14, v10, v5
  ds_bpermute_b32 v15, v10, v6
  ds_bpermute_b32 v16, v10, v7
  ds_bpermute_b32 v17, v10, v8
  ds_bpermute_b32 v18, v10, v9
  s_wait_dscnt 0x0
  v_add_f32_e32 v1, v1, v11
  v_add_f32_e32 v2, v2, v12
  v_add_f32_e32 v4, v4, v13
  v_add_f32_e32 v5, v5, v14
  v_add_f32_e32 v6, v6, v15
  v_add_f32_e32 v7, v7, v16
  v_add_f32_e32 v8, v8, v17
  v_add_f32_e32 v9, v9, v18
  v_and_b32_e32 v11, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s14, vcc_lo
  v_lshrrev_b32_e32 v10, 5, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_store_b32 v10, v1
  ds_store_b32 v10, v2 offset:16
  ds_store_b32 v10, v4 offset:32
  ds_store_b32 v10, v5 offset:48
  ds_store_b32 v10, v6 offset:64
  ds_store_b32 v10, v7 offset:80
  ds_store_b32 v10, v8 offset:96
  ds_store_b32 v10, v9 offset:112
  s_wait_dscnt 0x0
  s_mov_b32 exec_lo, s14
  s_barrier_signal -1
  s_barrier_wait 0xffff
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .LK_000650
  v_and_b32_e32 v10, 3, v0
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32 v1, v10
  ds_load_b32 v2, v10 offset:16
  ds_load_b32 v4, v10 offset:32
  ds_load_b32 v5, v10 offset:48
  ds_load_b32 v6, v10 offset:64
  ds_load_b32 v7, v10 offset:80
  ds_load_b32 v8, v10 offset:96
  ds_load_b32 v9, v10 offset:112
  s_wait_dscnt 0x0
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s14, vcc_lo
  s_lshl_b32 s17, s2, 2
  s_add_co_u32 s4, s4, s17
  s_add_co_ci_u32 s5, s5, 0
  v_mov_b32_e32 v10, 0
  global_store_b32 v10, v1, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v2, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v4, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v5, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v6, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v7, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v8, s[4:5]
  s_add_co_u32 s4, s4, s24
  s_add_co_ci_u32 s5, s5, 0
  global_store_b32 v10, v9, s[4:5]
.LK_000650:
  s_endpgm
.Lk_gemv_bf16_b8_fast_end:
.size k_gemv_bf16_b8_fast, .Lk_gemv_bf16_b8_fast_end-k_gemv_bf16_b8_fast

.rodata
.p2align 6
.amdhsa_kernel k_gemv_bf16_b8_fast
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 48
    .amdhsa_group_segment_fixed_size 128
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 40
    .amdhsa_next_free_sgpr 40
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
