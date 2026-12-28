// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Modified from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_router_dedup_b8.asm): hand-modified gfx1151 DPP/permlanex16 variant.
// Fast gfx1151 k_router_dedup_b8: 0-ULP identical to ROCm/plasm k_router_dedup_b8 (B=1..8).
// Uses v_permlanex16_b32 + DPP for softmax, top-8, wave32 parallel dedup, and bitonic sort.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.p2align 8
.globl k_router_dedup_b8
.type k_router_dedup_b8,@function
k_router_dedup_b8:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[24:27], s[0:1], 0x20
  s_load_b32 s28, s[0:1], 0x30
  s_mov_b32 s38, 0x76543210
  s_mov_b32 s39, 0xfedcba98
  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s2, v1
  v_and_b32_e32 v19, 31, v0
  v_lshlrev_b32_e32 v1, 2, v19
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s2, s28
  s_cbranch_scc0 .Lrd_barrier
  s_lshl_b32 s12, s2, 5
  s_add_u32 s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_add_u32 s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s13, s2, 10
  s_add_u32 s8, s8, s13
  s_addc_u32 s9, s9, 0
  global_load_b32 v2, v1, s[8:9]
  global_load_b32 v3, v1, s[8:9] offset:128
  global_load_b32 v4, v1, s[8:9] offset:256
  global_load_b32 v5, v1, s[8:9] offset:384
  global_load_b32 v6, v1, s[8:9] offset:512
  global_load_b32 v7, v1, s[8:9] offset:640
  global_load_b32 v8, v1, s[8:9] offset:768
  global_load_b32 v9, v1, s[8:9] offset:896
  s_waitcnt vmcnt(0)
  v_max_f32_e32 v10, v2, v3
  v_max_f32_e32 v11, v4, v5
  v_max_f32_e32 v12, v6, v7
  v_max_f32_e32 v13, v8, v9
  v_max_f32_e32 v10, v10, v11
  v_max_f32_e32 v12, v12, v13
  v_max_f32_e32 v10, v10, v12
  v_permlanex16_b32 v13, v10, s38, s39
  v_max_f32_e32 v10, v10, v13
  v_max_f32_dpp v10, v10, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v10, v10, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  // Exact softmax in original v2..v9 order
  v_mov_b32_e32 v11, 0
  v_sub_f32_e32 v2, v2, v10
  v_mul_f32_e32 v2, 0x3fb8aa3b, v2
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v11, v11, v2
  v_sub_f32_e32 v3, v3, v10
  v_mul_f32_e32 v3, 0x3fb8aa3b, v3
  v_exp_f32_e32 v3, v3
  v_add_f32_e32 v11, v11, v3
  v_sub_f32_e32 v4, v4, v10
  v_mul_f32_e32 v4, 0x3fb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v11, v11, v4
  v_sub_f32_e32 v5, v5, v10
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v11, v11, v5
  v_sub_f32_e32 v6, v6, v10
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v11, v11, v6
  v_sub_f32_e32 v7, v7, v10
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v11, v11, v7
  v_sub_f32_e32 v8, v8, v10
  v_mul_f32_e32 v8, 0x3fb8aa3b, v8
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v11, v11, v8
  v_sub_f32_e32 v9, v9, v10
  v_mul_f32_e32 v9, 0x3fb8aa3b, v9
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v11, v11, v9
  v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v11, v11, v11 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_permlanex16_b32 v13, v11, s38, s39
  v_add_f32_e32 v11, v11, v13
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v2, v2, v11
  v_mul_f32_e32 v3, v3, v11
  v_mul_f32_e32 v4, v4, v11
  v_mul_f32_e32 v5, v5, v11
  v_mul_f32_e32 v6, v6, v11
  v_mul_f32_e32 v7, v7, v11
  v_mul_f32_e32 v8, v8, v11
  v_mul_f32_e32 v9, v9, v11
  // Top-8 loop: collect ids in v20 (lane k), probs in v21 (lane k), w_sum in v15
  v_mov_b32_e32 v15, 0
  v_mov_b32_e32 v17, -1.0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  s_mov_b32 s14, 0
.Lrd_topk:
  v_mov_b32_e32 v10, v2
  v_mov_b32_e32 v11, v19
  v_add_nc_u32_e32 v12, 32, v19
  v_cmp_gt_f32_e32 vcc_lo, v3, v10
  v_cndmask_b32_e32 v10, v10, v3, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v4, v10
  v_cndmask_b32_e32 v10, v10, v4, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v5, v10
  v_cndmask_b32_e32 v10, v10, v5, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v6, v10
  v_cndmask_b32_e32 v10, v10, v6, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v7, v10
  v_cndmask_b32_e32 v10, v10, v7, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v8, v10
  v_cndmask_b32_e32 v10, v10, v8, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_gt_f32_e32 vcc_lo, v9, v10
  v_cndmask_b32_e32 v10, v10, v9, vcc_lo
  v_cndmask_b32_e32 v11, v11, v12, vcc_lo
  v_permlanex16_b32 v13, v10, s38, s39
  v_permlanex16_b32 v14, v11, s38, s39
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s15, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s16, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v14, v11
  s_and_b32 s16, s16, vcc_lo
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_mov_b32_dpp v13, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v14, v11 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s15, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s16, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v14, v11
  s_and_b32 s16, s16, vcc_lo
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_mov_b32_dpp v13, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v14, v11 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s15, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s16, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v14, v11
  s_and_b32 s16, s16, vcc_lo
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_mov_b32_dpp v13, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v14, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s15, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s16, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v14, v11
  s_and_b32 s16, s16, vcc_lo
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_mov_b32_dpp v13, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v14, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s15, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v13, v10
  s_mov_b32 s16, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v14, v11
  s_and_b32 s16, s16, vcc_lo
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v10, v10, v13, vcc_lo
  v_cndmask_b32_e32 v11, v11, v14, vcc_lo
  v_readfirstlane_b32 s16, v11
  v_readfirstlane_b32 s17, v10
  v_writelane_b32 v20, s16, s14
  v_writelane_b32 v21, s17, s14
  v_add_f32_e32 v15, s17, v15
  v_mov_b32_e32 v12, v19
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v2, v2, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v3, v3, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v4, v4, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v5, v5, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v6, v6, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v7, v7, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v8, v8, v17, vcc_lo
  v_add_nc_u32_e32 v12, 32, v12
  v_cmp_eq_u32_e32 vcc_lo, s16, v12
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo
  s_add_u32 s14, s14, 1
  s_cmp_lt_u32 s14, 8
  s_cbranch_scc1 .Lrd_topk
  // Renormalize in registers and store topk_ids, topk_w, and LDS[t*32 + lane*4]
  v_readfirstlane_b32 s16, v15
  v_rcp_f32_e32 v10, s16
  v_mul_f32_e32 v21, v21, v10
  v_add_nc_u32_e32 v18, s12, v1
  v_cmp_gt_u32_e32 vcc_lo, 8, v19
  s_and_saveexec_b32 s13, vcc_lo
  global_store_b32 v1, v20, s[4:5]
  global_store_b32 v1, v21, s[6:7]
  ds_store_b32 v18, v20
  s_mov_b32 exec_lo, s13
.Lrd_barrier:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc0 .Lrd_end

  // Phase 2 (wave 0): dedup + ascending bitonic sort
  s_cmp_gt_u32 s28, 4
  s_cbranch_scc1 .Lrd_b8_dedup

  // === Fast path: n_tok <= 4 (n = n_tok * 8 <= 32 picks -> 100% fits in 1 wave32!) ===
  s_lshl_b32 s17, s28, 3            // n = n_tok * 8 <= 32
  v_mov_b32_e32 v5, -1
  v_cmp_gt_u32_e32 vcc_lo, s17, v19
  s_and_saveexec_b32 s13, vcc_lo
  ds_load_b32 v5, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s13
  v_mov_b32_e32 v6, 64              // min occurrence index
  v_mov_b32_e32 v7, 0               // tok mask
  v_mov_b32_e32 v8, 0               // slot nibbles
  s_add_u32 s14, s17, -1            // k = n-1 .. 0
.Lrd_dk4:
  v_readlane_b32 s20, v5, s14
  s_lshr_b32 s21, s14, 3            // tok
  s_lshl_b32 s22, 1, s21            // 1 << tok
  s_and_b32 s23, s14, 7             // slot
  s_lshl_b32 s30, s21, 2
  s_lshl_b32 s23, s23, s30          // slot << (4*tok)
  v_cmp_eq_u32_e32 vcc_lo, s20, v5
  v_cndmask_b32_e64 v6, v6, s14, vcc_lo
  v_cndmask_b32_e64 v9, 0, s22, vcc_lo
  v_or_b32_e32 v7, v7, v9
  v_cndmask_b32_e64 v9, 0, s23, vcc_lo
  v_or_b32_e32 v8, v8, v9
  s_sub_u32 s14, s14, 1
  s_cmp_lt_i32 s14, 0
  s_cbranch_scc0 .Lrd_dk4
  // Non-first-occurrence lanes become sentinel (0xFFFFFFFF, 0, 0) BEFORE sorting!
  // WAIT A SECOND!! We don't even need mbcnt compaction before bitonic sort because
  // 0xFFFFFFFF sorts to the end automatically!!
  v_cmp_eq_u32_e32 vcc_lo, v6, v19
  v_cndmask_b32_e64 v2, -1, v5, vcc_lo
  v_cndmask_b32_e64 v4, 0, v7, vcc_lo
  v_cndmask_b32_e64 v6, 0, v8, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x99999999
  s_mov_b32 s18, 0x66666666
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xc3c3c3c3
  s_mov_b32 s18, 0x3c3c3c3c
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xa5a5a5a5
  s_mov_b32 s18, 0x5a5a5a5a
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf00ff00f
  s_mov_b32 s18, 0x0ff00ff0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcc33cc33
  s_mov_b32 s18, 0x33cc33cc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaa55aa55
  s_mov_b32 s18, 0x55aa55aa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xff0000ff
  s_mov_b32 s18, 0x00ffff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf0f00f0f
  s_mov_b32 s18, 0x0f0ff0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcccc3333
  s_mov_b32 s18, 0x3333cccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaaaa5555
  s_mov_b32 s18, 0x5555aaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_permlanex16_b32 v8, v2, s38, s39
  v_permlanex16_b32 v9, v4, s38, s39
  v_permlanex16_b32 v10, v6, s38, s39
  s_mov_b32 s17, 0x0000ffff
  s_mov_b32 s18, 0xffff0000
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x00ff00ff
  s_mov_b32 s18, 0xff00ff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x0f0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  // Store entries 0..31 and constant sentinels for 32..63
  global_store_b32 v1, v2, s[10:11]
  global_store_b32 v1, v4, s[24:25]
  global_store_b32 v1, v6, s[26:27]
  v_mov_b32_e32 v3, -1
  v_mov_b32_e32 v5, 0
  global_store_b32 v1, v3, s[10:11] offset:128
  global_store_b32 v1, v5, s[24:25] offset:128
  global_store_b32 v1, v5, s[26:27] offset:128
  s_branch .Lrd_end

  // === General path: n_tok = 5..8 (33..64 picks -> 2 halves in wave32 + 64-elem DPP bitonic sort) ===
.Lrd_b8_dedup:
  s_lshl_b32 s17, s28, 3            // n = n_tok * 8 (40..64)
  ds_load_b32 v2, v1                // picks 0..31
  v_mov_b32_e32 v3, -1
  v_add_nc_u32_e32 v12, 32, v19
  v_cmp_gt_u32_e32 vcc_lo, s17, v12
  s_and_saveexec_b32 s13, vcc_lo
  ds_load_b32 v3, v1 offset:128     // picks 32..n-1
  s_mov_b32 exec_lo, s13
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v13, 128            // min occurrence for low half (0..31)
  v_mov_b32_e32 v14, 128            // min occurrence for high half (32..63)
  v_mov_b32_e32 v4, 0               // mask low
  v_mov_b32_e32 v5, 0               // mask high
  v_mov_b32_e32 v6, 0               // slots low
  v_mov_b32_e32 v7, 0               // slots high
  s_add_u32 s14, s17, -1            // k = n-1 .. 0
.Lrd_dk8:
  s_and_b32 s19, s14, 31
  s_cmp_lt_u32 s14, 32
  s_cbranch_scc0 .Lrd_dk8_hi
  v_readlane_b32 s20, v2, s19
  s_branch .Lrd_dk8_got
.Lrd_dk8_hi:
  v_readlane_b32 s20, v3, s19
.Lrd_dk8_got:
  s_lshr_b32 s21, s14, 3            // tok
  s_lshl_b32 s22, 1, s21            // 1 << tok
  s_and_b32 s23, s14, 7             // slot
  s_lshl_b32 s30, s21, 2
  s_lshl_b32 s23, s23, s30          // slot << (4*tok)
  // Match against low half (v2)
  v_cmp_eq_u32_e32 vcc_lo, s20, v2
  v_cndmask_b32_e64 v13, v13, s14, vcc_lo
  v_cndmask_b32_e64 v9, 0, s22, vcc_lo
  v_or_b32_e32 v4, v4, v9
  v_cndmask_b32_e64 v9, 0, s23, vcc_lo
  v_or_b32_e32 v6, v6, v9
  // Match against high half (v3)
  v_cmp_eq_u32_e32 vcc_lo, s20, v3
  v_cndmask_b32_e64 v14, v14, s14, vcc_lo
  v_cndmask_b32_e64 v9, 0, s22, vcc_lo
  v_or_b32_e32 v5, v5, v9
  v_cndmask_b32_e64 v9, 0, s23, vcc_lo
  v_or_b32_e32 v7, v7, v9
  s_sub_u32 s14, s14, 1
  s_cmp_lt_i32 s14, 0
  s_cbranch_scc0 .Lrd_dk8
  // Keep only first-occurrence lanes (v13 == lane for low, v14 == lane+32 for high)
  v_cmp_eq_u32_e32 vcc_lo, v13, v19
  v_cndmask_b32_e64 v2, -1, v2, vcc_lo
  v_cndmask_b32_e64 v4, 0, v4, vcc_lo
  v_cndmask_b32_e64 v6, 0, v6, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, v14, v12
  v_cndmask_b32_e64 v3, -1, v3, vcc_lo
  v_cndmask_b32_e64 v5, 0, v5, vcc_lo
  v_cndmask_b32_e64 v7, 0, v7, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x99999999
  s_mov_b32 s18, 0x66666666
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x99999999
  s_mov_b32 s18, 0x66666666
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xc3c3c3c3
  s_mov_b32 s18, 0x3c3c3c3c
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xc3c3c3c3
  s_mov_b32 s18, 0x3c3c3c3c
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xa5a5a5a5
  s_mov_b32 s18, 0x5a5a5a5a
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xa5a5a5a5
  s_mov_b32 s18, 0x5a5a5a5a
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf00ff00f
  s_mov_b32 s18, 0x0ff00ff0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf00ff00f
  s_mov_b32 s18, 0x0ff00ff0
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcc33cc33
  s_mov_b32 s18, 0x33cc33cc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcc33cc33
  s_mov_b32 s18, 0x33cc33cc
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaa55aa55
  s_mov_b32 s18, 0x55aa55aa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaa55aa55
  s_mov_b32 s18, 0x55aa55aa
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xff0000ff
  s_mov_b32 s18, 0x00ffff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xff0000ff
  s_mov_b32 s18, 0x00ffff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf0f00f0f
  s_mov_b32 s18, 0x0f0ff0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf0f00f0f
  s_mov_b32 s18, 0x0f0ff0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcccc3333
  s_mov_b32 s18, 0x3333cccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcccc3333
  s_mov_b32 s18, 0x3333cccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaaaa5555
  s_mov_b32 s18, 0x5555aaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaaaa5555
  s_mov_b32 s18, 0x5555aaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_permlanex16_b32 v8, v2, s38, s39
  v_permlanex16_b32 v9, v4, s38, s39
  v_permlanex16_b32 v10, v6, s38, s39
  s_mov_b32 s17, 0x0000ffff
  s_mov_b32 s18, 0xffff0000
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_permlanex16_b32 v8, v3, s38, s39
  v_permlanex16_b32 v9, v5, s38, s39
  v_permlanex16_b32 v10, v7, s38, s39
  s_mov_b32 s17, 0xffff0000
  s_mov_b32 s18, 0x0000ffff
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x00ff00ff
  s_mov_b32 s18, 0xff00ff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xff00ff00
  s_mov_b32 s18, 0x00ff00ff
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x0f0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xf0f0f0f0
  s_mov_b32 s18, 0x0f0f0f0f
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xcccccccc
  s_mov_b32 s18, 0x33333333
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0xaaaaaaaa
  s_mov_b32 s18, 0x55555555
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v3, v2
  v_mov_b32_e32 v8, v2
  v_mov_b32_e32 v9, v4
  v_mov_b32_e32 v10, v6
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  v_cndmask_b32_e32 v4, v4, v5, vcc_lo
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_permlanex16_b32 v8, v2, s38, s39
  v_permlanex16_b32 v9, v4, s38, s39
  v_permlanex16_b32 v10, v6, s38, s39
  s_mov_b32 s17, 0x0000ffff
  s_mov_b32 s18, 0xffff0000
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_permlanex16_b32 v8, v3, s38, s39
  v_permlanex16_b32 v9, v5, s38, s39
  v_permlanex16_b32 v10, v7, s38, s39
  s_mov_b32 s17, 0x0000ffff
  s_mov_b32 s18, 0xffff0000
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x00ff00ff
  s_mov_b32 s18, 0xff00ff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x00ff00ff
  s_mov_b32 s18, 0xff00ff00
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x0f0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x0f0f0f0f
  s_mov_b32 s18, 0xf0f0f0f0
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x33333333
  s_mov_b32 s18, 0xcccccccc
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  v_mov_b32_dpp v8, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v2
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v4, v4, v9, vcc_lo
  v_cndmask_b32_e32 v6, v6, v10, vcc_lo
  v_mov_b32_dpp v8, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  s_mov_b32 s17, 0x55555555
  s_mov_b32 s18, 0xaaaaaaaa
  v_cmp_lt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s15, vcc_lo, s17
  v_cmp_gt_u32_e32 vcc_lo, v8, v3
  s_and_b32 s16, vcc_lo, s18
  s_or_b32 vcc_lo, s15, s16
  v_cndmask_b32_e32 v3, v3, v8, vcc_lo
  v_cndmask_b32_e32 v5, v5, v9, vcc_lo
  v_cndmask_b32_e32 v7, v7, v10, vcc_lo
  global_store_b32 v1, v2, s[10:11]
  global_store_b32 v1, v4, s[24:25]
  global_store_b32 v1, v6, s[26:27]
  global_store_b32 v1, v3, s[10:11] offset:128
  global_store_b32 v1, v5, s[24:25] offset:128
  global_store_b32 v1, v7, s[26:27] offset:128
.Lrd_end:
  s_endpgm

.Lk_router_dedup_b8_end:
  .size k_router_dedup_b8, .Lk_router_dedup_b8_end - k_router_dedup_b8

.rodata
.p2align 6
.amdhsa_kernel k_router_dedup_b8
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_kernarg_size 56
  .amdhsa_group_segment_fixed_size 256
  .amdhsa_wavefront_size32 1
  .amdhsa_next_free_vgpr 24
  .amdhsa_next_free_sgpr 44
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_ieee_mode 0
  .amdhsa_dx10_clamp 0
.end_amdhsa_kernel
