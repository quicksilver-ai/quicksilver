// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Modified from ROCm/plasm 63fd4bb (arch/gfx1201/engines/qwen4/kernels/k_head_pick_toph.asm): register-resident gfx1151 variant.
// Fast register-resident gfx1151 k_head_pick_toph (wg=64, 0-ULP drop-in replacement).
// Holds all 2048 scores in VGPRs v16..v47 (32/thread) and caches pi[0..2047] in LDS (8 KiB):
// zero global loads and zero pv LDS loads inside the toph loop, 1 barrier/pick (vs 7).
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.p2align 8
.globl k_head_pick_toph
.type k_head_pick_toph,@function
k_head_pick_toph:
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b64 s[12:13], s[0:1], 0x20
  s_mov_b32 s24, 0x76543210
  s_mov_b32 s25, 0xfedcba98
  v_mov_b32_e32 v1, 0xf1000000
  v_and_b32_e32 v2, 31, v0
  v_lshrrev_b32_e32 v3, 5, v0
  v_readfirstlane_b32 s22, v3
  s_waitcnt lgkmcnt(0)
  // Advance pointers for workgroup s2 (token)
  s_mul_i32 s14, s2, s12
  s_lshl_b32 s14, s14, 2
  s_add_u32 s4, s4, s14
  s_addc_u32 s5, s5, 0
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_mul_i32 s15, s2, s13
  s_lshl_b32 s15, s15, 2
  s_add_u32 s8, s8, s15
  s_addc_u32 s9, s9, 0
  s_add_u32 s10, s10, s15
  s_addc_u32 s11, s11, 0
  // Load pv[tid + 64*j] into v[16+j] (clamped to -1e30 when >= n_chunks)
  // Also load pi[tid + 64*j] into LDS[0..8191] so winner lookup is 1 ds_load!
  v_lshlrev_b32_e32 v4, 2, v0
  v_add_nc_u32_e32 v15, 0x1000, v4
  s_mov_b32 s16, 0
  // Batch-load all 32 pv[tid + 64*j] (with OOB -> -1e30) and pi into LDS in 4 batches of 8
  s_cmp_ge_u32 s12, 512
  s_cbranch_scc0 .Ltail_b0
  global_load_b32 v16, v4, s[4:5] offset:0
  global_load_b32 v17, v4, s[4:5] offset:256
  global_load_b32 v18, v4, s[4:5] offset:512
  global_load_b32 v19, v4, s[4:5] offset:768
  global_load_b32 v20, v4, s[4:5] offset:1024
  global_load_b32 v21, v4, s[4:5] offset:1280
  global_load_b32 v22, v4, s[4:5] offset:1536
  global_load_b32 v23, v4, s[4:5] offset:1792
  global_load_b32 v48, v4, s[6:7] offset:0
  global_load_b32 v49, v4, s[6:7] offset:256
  global_load_b32 v50, v4, s[6:7] offset:512
  global_load_b32 v51, v4, s[6:7] offset:768
  global_load_b32 v52, v4, s[6:7] offset:1024
  global_load_b32 v53, v4, s[6:7] offset:1280
  global_load_b32 v54, v4, s[6:7] offset:1536
  global_load_b32 v55, v4, s[6:7] offset:1792
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:0
  ds_store_b32 v4, v49 offset:256
  ds_store_b32 v4, v50 offset:512
  ds_store_b32 v4, v51 offset:768
  ds_store_b32 v4, v52 offset:1024
  ds_store_b32 v4, v53 offset:1280
  ds_store_b32 v4, v54 offset:1536
  ds_store_b32 v4, v55 offset:1792
  s_branch .Ldone_b0
.Ltail_b0:
  v_add_nc_u32_e32 v5, 0, v0
  v_mov_b32_e32 v16, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_0
  global_load_b32 v16, v4, s[4:5] offset:0
  global_load_b32 v48, v4, s[6:7] offset:0
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:0
.Lsk_0:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 64, v0
  v_mov_b32_e32 v17, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_1
  global_load_b32 v17, v4, s[4:5] offset:256
  global_load_b32 v49, v4, s[6:7] offset:256
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v49 offset:256
.Lsk_1:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 128, v0
  v_mov_b32_e32 v18, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_2
  global_load_b32 v18, v4, s[4:5] offset:512
  global_load_b32 v50, v4, s[6:7] offset:512
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v50 offset:512
.Lsk_2:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 192, v0
  v_mov_b32_e32 v19, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_3
  global_load_b32 v19, v4, s[4:5] offset:768
  global_load_b32 v51, v4, s[6:7] offset:768
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v51 offset:768
.Lsk_3:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 256, v0
  v_mov_b32_e32 v20, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_4
  global_load_b32 v20, v4, s[4:5] offset:1024
  global_load_b32 v52, v4, s[6:7] offset:1024
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v52 offset:1024
.Lsk_4:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 320, v0
  v_mov_b32_e32 v21, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_5
  global_load_b32 v21, v4, s[4:5] offset:1280
  global_load_b32 v53, v4, s[6:7] offset:1280
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v53 offset:1280
.Lsk_5:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 384, v0
  v_mov_b32_e32 v22, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_6
  global_load_b32 v22, v4, s[4:5] offset:1536
  global_load_b32 v54, v4, s[6:7] offset:1536
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v54 offset:1536
.Lsk_6:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 448, v0
  v_mov_b32_e32 v23, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_7
  global_load_b32 v23, v4, s[4:5] offset:1792
  global_load_b32 v55, v4, s[6:7] offset:1792
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v55 offset:1792
.Lsk_7:
  s_mov_b32 exec_lo, s28
.Ldone_b0:
  s_cmp_ge_u32 s12, 1024
  s_cbranch_scc0 .Ltail_b1
  global_load_b32 v24, v4, s[4:5] offset:2048
  global_load_b32 v25, v4, s[4:5] offset:2304
  global_load_b32 v26, v4, s[4:5] offset:2560
  global_load_b32 v27, v4, s[4:5] offset:2816
  global_load_b32 v28, v4, s[4:5] offset:3072
  global_load_b32 v29, v4, s[4:5] offset:3328
  global_load_b32 v30, v4, s[4:5] offset:3584
  global_load_b32 v31, v4, s[4:5] offset:3840
  global_load_b32 v48, v4, s[6:7] offset:2048
  global_load_b32 v49, v4, s[6:7] offset:2304
  global_load_b32 v50, v4, s[6:7] offset:2560
  global_load_b32 v51, v4, s[6:7] offset:2816
  global_load_b32 v52, v4, s[6:7] offset:3072
  global_load_b32 v53, v4, s[6:7] offset:3328
  global_load_b32 v54, v4, s[6:7] offset:3584
  global_load_b32 v55, v4, s[6:7] offset:3840
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:2048
  ds_store_b32 v4, v49 offset:2304
  ds_store_b32 v4, v50 offset:2560
  ds_store_b32 v4, v51 offset:2816
  ds_store_b32 v4, v52 offset:3072
  ds_store_b32 v4, v53 offset:3328
  ds_store_b32 v4, v54 offset:3584
  ds_store_b32 v4, v55 offset:3840
  s_branch .Ldone_b1
.Ltail_b1:
  v_add_nc_u32_e32 v5, 512, v0
  v_mov_b32_e32 v24, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_8
  global_load_b32 v24, v4, s[4:5] offset:2048
  global_load_b32 v48, v4, s[6:7] offset:2048
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:2048
.Lsk_8:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 576, v0
  v_mov_b32_e32 v25, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_9
  global_load_b32 v25, v4, s[4:5] offset:2304
  global_load_b32 v49, v4, s[6:7] offset:2304
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v49 offset:2304
.Lsk_9:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 640, v0
  v_mov_b32_e32 v26, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_10
  global_load_b32 v26, v4, s[4:5] offset:2560
  global_load_b32 v50, v4, s[6:7] offset:2560
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v50 offset:2560
.Lsk_10:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 704, v0
  v_mov_b32_e32 v27, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_11
  global_load_b32 v27, v4, s[4:5] offset:2816
  global_load_b32 v51, v4, s[6:7] offset:2816
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v51 offset:2816
.Lsk_11:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 768, v0
  v_mov_b32_e32 v28, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_12
  global_load_b32 v28, v4, s[4:5] offset:3072
  global_load_b32 v52, v4, s[6:7] offset:3072
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v52 offset:3072
.Lsk_12:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 832, v0
  v_mov_b32_e32 v29, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_13
  global_load_b32 v29, v4, s[4:5] offset:3328
  global_load_b32 v53, v4, s[6:7] offset:3328
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v53 offset:3328
.Lsk_13:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 896, v0
  v_mov_b32_e32 v30, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_14
  global_load_b32 v30, v4, s[4:5] offset:3584
  global_load_b32 v54, v4, s[6:7] offset:3584
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v54 offset:3584
.Lsk_14:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 960, v0
  v_mov_b32_e32 v31, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_15
  global_load_b32 v31, v4, s[4:5] offset:3840
  global_load_b32 v55, v4, s[6:7] offset:3840
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v55 offset:3840
.Lsk_15:
  s_mov_b32 exec_lo, s28
.Ldone_b1:
  s_cmp_ge_u32 s12, 1536
  s_cbranch_scc0 .Ltail_b2
  global_load_b32 v32, v15, s[4:5] offset:0
  global_load_b32 v33, v15, s[4:5] offset:256
  global_load_b32 v34, v15, s[4:5] offset:512
  global_load_b32 v35, v15, s[4:5] offset:768
  global_load_b32 v36, v15, s[4:5] offset:1024
  global_load_b32 v37, v15, s[4:5] offset:1280
  global_load_b32 v38, v15, s[4:5] offset:1536
  global_load_b32 v39, v15, s[4:5] offset:1792
  global_load_b32 v48, v15, s[6:7] offset:0
  global_load_b32 v49, v15, s[6:7] offset:256
  global_load_b32 v50, v15, s[6:7] offset:512
  global_load_b32 v51, v15, s[6:7] offset:768
  global_load_b32 v52, v15, s[6:7] offset:1024
  global_load_b32 v53, v15, s[6:7] offset:1280
  global_load_b32 v54, v15, s[6:7] offset:1536
  global_load_b32 v55, v15, s[6:7] offset:1792
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:4096
  ds_store_b32 v4, v49 offset:4352
  ds_store_b32 v4, v50 offset:4608
  ds_store_b32 v4, v51 offset:4864
  ds_store_b32 v4, v52 offset:5120
  ds_store_b32 v4, v53 offset:5376
  ds_store_b32 v4, v54 offset:5632
  ds_store_b32 v4, v55 offset:5888
  s_branch .Ldone_b2
.Ltail_b2:
  v_add_nc_u32_e32 v5, 1024, v0
  v_mov_b32_e32 v32, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_16
  global_load_b32 v32, v15, s[4:5] offset:0
  global_load_b32 v48, v15, s[6:7] offset:0
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:4096
.Lsk_16:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1088, v0
  v_mov_b32_e32 v33, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_17
  global_load_b32 v33, v15, s[4:5] offset:256
  global_load_b32 v49, v15, s[6:7] offset:256
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v49 offset:4352
.Lsk_17:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1152, v0
  v_mov_b32_e32 v34, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_18
  global_load_b32 v34, v15, s[4:5] offset:512
  global_load_b32 v50, v15, s[6:7] offset:512
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v50 offset:4608
.Lsk_18:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1216, v0
  v_mov_b32_e32 v35, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_19
  global_load_b32 v35, v15, s[4:5] offset:768
  global_load_b32 v51, v15, s[6:7] offset:768
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v51 offset:4864
.Lsk_19:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1280, v0
  v_mov_b32_e32 v36, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_20
  global_load_b32 v36, v15, s[4:5] offset:1024
  global_load_b32 v52, v15, s[6:7] offset:1024
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v52 offset:5120
.Lsk_20:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1344, v0
  v_mov_b32_e32 v37, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_21
  global_load_b32 v37, v15, s[4:5] offset:1280
  global_load_b32 v53, v15, s[6:7] offset:1280
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v53 offset:5376
.Lsk_21:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1408, v0
  v_mov_b32_e32 v38, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_22
  global_load_b32 v38, v15, s[4:5] offset:1536
  global_load_b32 v54, v15, s[6:7] offset:1536
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v54 offset:5632
.Lsk_22:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1472, v0
  v_mov_b32_e32 v39, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_23
  global_load_b32 v39, v15, s[4:5] offset:1792
  global_load_b32 v55, v15, s[6:7] offset:1792
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v55 offset:5888
.Lsk_23:
  s_mov_b32 exec_lo, s28
.Ldone_b2:
  s_cmp_ge_u32 s12, 2048
  s_cbranch_scc0 .Ltail_b3
  global_load_b32 v40, v15, s[4:5] offset:2048
  global_load_b32 v41, v15, s[4:5] offset:2304
  global_load_b32 v42, v15, s[4:5] offset:2560
  global_load_b32 v43, v15, s[4:5] offset:2816
  global_load_b32 v44, v15, s[4:5] offset:3072
  global_load_b32 v45, v15, s[4:5] offset:3328
  global_load_b32 v46, v15, s[4:5] offset:3584
  global_load_b32 v47, v15, s[4:5] offset:3840
  global_load_b32 v48, v15, s[6:7] offset:2048
  global_load_b32 v49, v15, s[6:7] offset:2304
  global_load_b32 v50, v15, s[6:7] offset:2560
  global_load_b32 v51, v15, s[6:7] offset:2816
  global_load_b32 v52, v15, s[6:7] offset:3072
  global_load_b32 v53, v15, s[6:7] offset:3328
  global_load_b32 v54, v15, s[6:7] offset:3584
  global_load_b32 v55, v15, s[6:7] offset:3840
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:6144
  ds_store_b32 v4, v49 offset:6400
  ds_store_b32 v4, v50 offset:6656
  ds_store_b32 v4, v51 offset:6912
  ds_store_b32 v4, v52 offset:7168
  ds_store_b32 v4, v53 offset:7424
  ds_store_b32 v4, v54 offset:7680
  ds_store_b32 v4, v55 offset:7936
  s_branch .Ldone_b3
.Ltail_b3:
  v_add_nc_u32_e32 v5, 1536, v0
  v_mov_b32_e32 v40, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_24
  global_load_b32 v40, v15, s[4:5] offset:2048
  global_load_b32 v48, v15, s[6:7] offset:2048
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v48 offset:6144
.Lsk_24:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1600, v0
  v_mov_b32_e32 v41, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_25
  global_load_b32 v41, v15, s[4:5] offset:2304
  global_load_b32 v49, v15, s[6:7] offset:2304
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v49 offset:6400
.Lsk_25:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1664, v0
  v_mov_b32_e32 v42, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_26
  global_load_b32 v42, v15, s[4:5] offset:2560
  global_load_b32 v50, v15, s[6:7] offset:2560
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v50 offset:6656
.Lsk_26:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1728, v0
  v_mov_b32_e32 v43, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_27
  global_load_b32 v43, v15, s[4:5] offset:2816
  global_load_b32 v51, v15, s[6:7] offset:2816
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v51 offset:6912
.Lsk_27:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1792, v0
  v_mov_b32_e32 v44, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_28
  global_load_b32 v44, v15, s[4:5] offset:3072
  global_load_b32 v52, v15, s[6:7] offset:3072
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v52 offset:7168
.Lsk_28:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1856, v0
  v_mov_b32_e32 v45, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_29
  global_load_b32 v45, v15, s[4:5] offset:3328
  global_load_b32 v53, v15, s[6:7] offset:3328
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v53 offset:7424
.Lsk_29:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1920, v0
  v_mov_b32_e32 v46, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_30
  global_load_b32 v46, v15, s[4:5] offset:3584
  global_load_b32 v54, v15, s[6:7] offset:3584
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v54 offset:7680
.Lsk_30:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v5, 1984, v0
  v_mov_b32_e32 v47, v1
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lsk_31
  global_load_b32 v47, v15, s[4:5] offset:3840
  global_load_b32 v55, v15, s[6:7] offset:3840
  s_waitcnt vmcnt(0)
  ds_store_b32 v4, v55 offset:7936
.Lsk_31:
  s_mov_b32 exec_lo, s28
.Ldone_b3:
  s_waitcnt lgkmcnt(0)
  s_barrier
  // Main loop: pick s13 winners
  s_mov_b32 s18, 0
.Lpick_loop:
  // Step 1: per-thread max over v16..v47 in ascending index order (strictly greater replaces -> lower idx wins ties)
  v_mov_b32_e32 v5, v16
  v_mov_b32_e32 v6, v0
  v_cmp_gt_f32_e32 vcc_lo, v17, v5
  v_cndmask_b32_e32 v5, v5, v17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v18, v5
  v_cndmask_b32_e32 v5, v5, v18, vcc_lo
  v_add_nc_u32_e32 v7, 128, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v19, v5
  v_cndmask_b32_e32 v5, v5, v19, vcc_lo
  v_add_nc_u32_e32 v7, 192, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v20, v5
  v_cndmask_b32_e32 v5, v5, v20, vcc_lo
  v_add_nc_u32_e32 v7, 256, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v21, v5
  v_cndmask_b32_e32 v5, v5, v21, vcc_lo
  v_add_nc_u32_e32 v7, 320, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v22, v5
  v_cndmask_b32_e32 v5, v5, v22, vcc_lo
  v_add_nc_u32_e32 v7, 384, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v23, v5
  v_cndmask_b32_e32 v5, v5, v23, vcc_lo
  v_add_nc_u32_e32 v7, 448, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v24, v5
  v_cndmask_b32_e32 v5, v5, v24, vcc_lo
  v_add_nc_u32_e32 v7, 512, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v25, v5
  v_cndmask_b32_e32 v5, v5, v25, vcc_lo
  v_add_nc_u32_e32 v7, 576, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v26, v5
  v_cndmask_b32_e32 v5, v5, v26, vcc_lo
  v_add_nc_u32_e32 v7, 640, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v27, v5
  v_cndmask_b32_e32 v5, v5, v27, vcc_lo
  v_add_nc_u32_e32 v7, 704, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v28, v5
  v_cndmask_b32_e32 v5, v5, v28, vcc_lo
  v_add_nc_u32_e32 v7, 768, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v29, v5
  v_cndmask_b32_e32 v5, v5, v29, vcc_lo
  v_add_nc_u32_e32 v7, 832, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v30, v5
  v_cndmask_b32_e32 v5, v5, v30, vcc_lo
  v_add_nc_u32_e32 v7, 896, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v31, v5
  v_cndmask_b32_e32 v5, v5, v31, vcc_lo
  v_add_nc_u32_e32 v7, 960, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v32, v5
  v_cndmask_b32_e32 v5, v5, v32, vcc_lo
  v_add_nc_u32_e32 v7, 1024, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v33, v5
  v_cndmask_b32_e32 v5, v5, v33, vcc_lo
  v_add_nc_u32_e32 v7, 1088, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v34, v5
  v_cndmask_b32_e32 v5, v5, v34, vcc_lo
  v_add_nc_u32_e32 v7, 1152, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v35, v5
  v_cndmask_b32_e32 v5, v5, v35, vcc_lo
  v_add_nc_u32_e32 v7, 1216, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v36, v5
  v_cndmask_b32_e32 v5, v5, v36, vcc_lo
  v_add_nc_u32_e32 v7, 1280, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v37, v5
  v_cndmask_b32_e32 v5, v5, v37, vcc_lo
  v_add_nc_u32_e32 v7, 1344, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v38, v5
  v_cndmask_b32_e32 v5, v5, v38, vcc_lo
  v_add_nc_u32_e32 v7, 1408, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v39, v5
  v_cndmask_b32_e32 v5, v5, v39, vcc_lo
  v_add_nc_u32_e32 v7, 1472, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v40, v5
  v_cndmask_b32_e32 v5, v5, v40, vcc_lo
  v_add_nc_u32_e32 v7, 1536, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v41, v5
  v_cndmask_b32_e32 v5, v5, v41, vcc_lo
  v_add_nc_u32_e32 v7, 1600, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v42, v5
  v_cndmask_b32_e32 v5, v5, v42, vcc_lo
  v_add_nc_u32_e32 v7, 1664, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v43, v5
  v_cndmask_b32_e32 v5, v5, v43, vcc_lo
  v_add_nc_u32_e32 v7, 1728, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v44, v5
  v_cndmask_b32_e32 v5, v5, v44, vcc_lo
  v_add_nc_u32_e32 v7, 1792, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v45, v5
  v_cndmask_b32_e32 v5, v5, v45, vcc_lo
  v_add_nc_u32_e32 v7, 1856, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v46, v5
  v_cndmask_b32_e32 v5, v5, v46, vcc_lo
  v_add_nc_u32_e32 v7, 1920, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v47, v5
  v_cndmask_b32_e32 v5, v5, v47, vcc_lo
  v_add_nc_u32_e32 v7, 1984, v0
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  // Wave32 argmax reduction (exact lower-index tie-breaking)
  v_permlanex16_b32 v8, v5, s24, s25
  v_permlanex16_b32 v9, v6, s24, s25
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_mov_b32_dpp v8, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_mov_b32_dpp v8, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_mov_b32_dpp v8, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_mov_b32_dpp v8, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v5, v5, v8, vcc_lo
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  // Wave 0 & Wave 1 lane 0 write (val, idx) to LDS[8192 + wave*8]
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_lshl_b32 s19, s22, 3
  v_mov_b32_e32 v10, s19
  ds_store_b64 v10, v[5:6] offset:8192
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier
  // All lanes read both wave winners from LDS[8192] & LDS[8200] (broadcast!)
  v_mov_b32_e32 v10, 0
  ds_load_b64 v[5:6], v10 offset:8192
  ds_load_b64 v[8:9], v10 offset:8200
  s_waitcnt lgkmcnt(0)
  s_barrier                             // prevent Wave 1 from overwriting LDS[8200] on next iter before Wave 0 reads it!
  v_cmp_gt_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s19, vcc_lo
  v_cmp_eq_f32_e32 vcc_lo, v8, v5
  s_mov_b32 s20, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v9, v6
  s_and_b32 s20, s20, vcc_lo
  s_or_b32 vcc_lo, s19, s20
  v_cndmask_b32_e32 v6, v6, v9, vcc_lo
  v_readfirstlane_b32 s21, v6           // s21 = global winning chunk index
  // Thread 0 stores out_c[s18] = s21 and out_r[s18] = LDS_pi[s21]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lskip_st
  s_lshl_b32 s19, s21, 2
  v_mov_b32_e32 v11, s19
  ds_load_b32 v12, v11
  s_lshl_b32 s20, s18, 2
  v_mov_b32_e32 v13, s20
  v_mov_b32_e32 v14, s21
  s_waitcnt lgkmcnt(0)
  global_store_b32 v13, v14, s[8:9]
  global_store_b32 v13, v12, s[10:11]
.Lskip_st:
  s_mov_b32 exec_lo, s28
  // Mask winning register in-place (only the owning thread & owning register changes!)
  // s21 = best_idx: owning thread = s21 & 63, owning j = s21 >> 6
  s_and_b32 s19, s21, 63
  s_lshr_b32 s20, s21, 6
  v_cmp_eq_u32_e32 vcc_lo, s19, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lskip_mask
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc0 .Lnm_0
  v_mov_b32_e32 v16, v1
  s_branch .Lskip_mask
.Lnm_0:
  s_cmp_eq_u32 s20, 1
  s_cbranch_scc0 .Lnm_1
  v_mov_b32_e32 v17, v1
  s_branch .Lskip_mask
.Lnm_1:
  s_cmp_eq_u32 s20, 2
  s_cbranch_scc0 .Lnm_2
  v_mov_b32_e32 v18, v1
  s_branch .Lskip_mask
.Lnm_2:
  s_cmp_eq_u32 s20, 3
  s_cbranch_scc0 .Lnm_3
  v_mov_b32_e32 v19, v1
  s_branch .Lskip_mask
.Lnm_3:
  s_cmp_eq_u32 s20, 4
  s_cbranch_scc0 .Lnm_4
  v_mov_b32_e32 v20, v1
  s_branch .Lskip_mask
.Lnm_4:
  s_cmp_eq_u32 s20, 5
  s_cbranch_scc0 .Lnm_5
  v_mov_b32_e32 v21, v1
  s_branch .Lskip_mask
.Lnm_5:
  s_cmp_eq_u32 s20, 6
  s_cbranch_scc0 .Lnm_6
  v_mov_b32_e32 v22, v1
  s_branch .Lskip_mask
.Lnm_6:
  s_cmp_eq_u32 s20, 7
  s_cbranch_scc0 .Lnm_7
  v_mov_b32_e32 v23, v1
  s_branch .Lskip_mask
.Lnm_7:
  s_cmp_eq_u32 s20, 8
  s_cbranch_scc0 .Lnm_8
  v_mov_b32_e32 v24, v1
  s_branch .Lskip_mask
.Lnm_8:
  s_cmp_eq_u32 s20, 9
  s_cbranch_scc0 .Lnm_9
  v_mov_b32_e32 v25, v1
  s_branch .Lskip_mask
.Lnm_9:
  s_cmp_eq_u32 s20, 10
  s_cbranch_scc0 .Lnm_10
  v_mov_b32_e32 v26, v1
  s_branch .Lskip_mask
.Lnm_10:
  s_cmp_eq_u32 s20, 11
  s_cbranch_scc0 .Lnm_11
  v_mov_b32_e32 v27, v1
  s_branch .Lskip_mask
.Lnm_11:
  s_cmp_eq_u32 s20, 12
  s_cbranch_scc0 .Lnm_12
  v_mov_b32_e32 v28, v1
  s_branch .Lskip_mask
.Lnm_12:
  s_cmp_eq_u32 s20, 13
  s_cbranch_scc0 .Lnm_13
  v_mov_b32_e32 v29, v1
  s_branch .Lskip_mask
.Lnm_13:
  s_cmp_eq_u32 s20, 14
  s_cbranch_scc0 .Lnm_14
  v_mov_b32_e32 v30, v1
  s_branch .Lskip_mask
.Lnm_14:
  s_cmp_eq_u32 s20, 15
  s_cbranch_scc0 .Lnm_15
  v_mov_b32_e32 v31, v1
  s_branch .Lskip_mask
.Lnm_15:
  s_cmp_eq_u32 s20, 16
  s_cbranch_scc0 .Lnm_16
  v_mov_b32_e32 v32, v1
  s_branch .Lskip_mask
.Lnm_16:
  s_cmp_eq_u32 s20, 17
  s_cbranch_scc0 .Lnm_17
  v_mov_b32_e32 v33, v1
  s_branch .Lskip_mask
.Lnm_17:
  s_cmp_eq_u32 s20, 18
  s_cbranch_scc0 .Lnm_18
  v_mov_b32_e32 v34, v1
  s_branch .Lskip_mask
.Lnm_18:
  s_cmp_eq_u32 s20, 19
  s_cbranch_scc0 .Lnm_19
  v_mov_b32_e32 v35, v1
  s_branch .Lskip_mask
.Lnm_19:
  s_cmp_eq_u32 s20, 20
  s_cbranch_scc0 .Lnm_20
  v_mov_b32_e32 v36, v1
  s_branch .Lskip_mask
.Lnm_20:
  s_cmp_eq_u32 s20, 21
  s_cbranch_scc0 .Lnm_21
  v_mov_b32_e32 v37, v1
  s_branch .Lskip_mask
.Lnm_21:
  s_cmp_eq_u32 s20, 22
  s_cbranch_scc0 .Lnm_22
  v_mov_b32_e32 v38, v1
  s_branch .Lskip_mask
.Lnm_22:
  s_cmp_eq_u32 s20, 23
  s_cbranch_scc0 .Lnm_23
  v_mov_b32_e32 v39, v1
  s_branch .Lskip_mask
.Lnm_23:
  s_cmp_eq_u32 s20, 24
  s_cbranch_scc0 .Lnm_24
  v_mov_b32_e32 v40, v1
  s_branch .Lskip_mask
.Lnm_24:
  s_cmp_eq_u32 s20, 25
  s_cbranch_scc0 .Lnm_25
  v_mov_b32_e32 v41, v1
  s_branch .Lskip_mask
.Lnm_25:
  s_cmp_eq_u32 s20, 26
  s_cbranch_scc0 .Lnm_26
  v_mov_b32_e32 v42, v1
  s_branch .Lskip_mask
.Lnm_26:
  s_cmp_eq_u32 s20, 27
  s_cbranch_scc0 .Lnm_27
  v_mov_b32_e32 v43, v1
  s_branch .Lskip_mask
.Lnm_27:
  s_cmp_eq_u32 s20, 28
  s_cbranch_scc0 .Lnm_28
  v_mov_b32_e32 v44, v1
  s_branch .Lskip_mask
.Lnm_28:
  s_cmp_eq_u32 s20, 29
  s_cbranch_scc0 .Lnm_29
  v_mov_b32_e32 v45, v1
  s_branch .Lskip_mask
.Lnm_29:
  s_cmp_eq_u32 s20, 30
  s_cbranch_scc0 .Lnm_30
  v_mov_b32_e32 v46, v1
  s_branch .Lskip_mask
.Lnm_30:
  s_cmp_eq_u32 s20, 31
  s_cbranch_scc0 .Lnm_31
  v_mov_b32_e32 v47, v1
  s_branch .Lskip_mask
.Lnm_31:
.Lskip_mask:
  s_mov_b32 exec_lo, s28
  s_add_u32 s18, s18, 1
  s_cmp_lt_u32 s18, s13
  s_cbranch_scc1 .Lpick_loop
  s_endpgm

.Lfunc_end_k_head_pick_toph:
  .size k_head_pick_toph, .Lfunc_end_k_head_pick_toph - k_head_pick_toph

.rodata
.p2align 6
.amdhsa_kernel k_head_pick_toph
  .amdhsa_group_segment_fixed_size 8208
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 48
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_wavefront_size32 1
  .amdhsa_ieee_mode 0
  .amdhsa_dx10_clamp 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_next_free_vgpr 56
  .amdhsa_next_free_sgpr 36
.end_amdhsa_kernel
