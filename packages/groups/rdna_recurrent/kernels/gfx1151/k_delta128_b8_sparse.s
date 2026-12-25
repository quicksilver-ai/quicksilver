// SPDX-License-Identifier: Apache-2.0
// Lifted from ROCm/plasm 03a86340 (arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_delta128_b8_sparse.asm) for gfx1151
// Verified via plasm_isa.py + LLVM 19.1.1 (vopd_llvm19_splits=0)
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_delta128_b8_sparse
.p2align 8
.type k_delta128_b8_sparse,@function
k_delta128_b8_sparse:
  s_mov_b32 s105, s2
  s_lshr_b32 s2, s105, 3
  s_and_b32 s3, s105, 7
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b256 s[12:19], s[0:1], 0x20
  s_add_u32 s48, s0, 64
  s_addc_u32 s49, s1, 0
  s_waitcnt lgkmcnt(0)
  s_load_b64 s[8:9], s[48:49], 0x0
  s_load_b32 s46, s[48:49], 0x8
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s43, s46, 1
  v_lshrrev_b32_e32 v1, 2, v0
  v_lshlrev_b32_e32 v1, 13, v1
  v_and_b32_e32 v3, 3, v0
  v_lshlrev_b32_e32 v3, 4, v3
  v_or_b32_e32 v1, v1, v3
  v_lshlrev_b32_e32 v2, 4, v0
  v_xor_b32_e32 v4, 16, v0
  v_lshlrev_b32_e32 v4, 2, v4
  s_lshl_b32 s32, s2, 16
  s_lshl_b32 s33, s3, 6
  s_add_u32 s32, s32, s33
  s_add_u32 s12, s12, s32
  s_addc_u32 s13, s13, 0
  s_lshl_b32 s26, s2, 2
  s_add_u32 s14, s14, s26
  s_addc_u32 s15, s15, 0
  s_add_u32 s16, s16, s26
  s_addc_u32 s17, s17, 0
  s_load_b32 s29, s[14:15], 0x0
  s_load_b32 s30, s[16:17], 0x0
  s_add_u32 s10, s10, s26
  s_addc_u32 s11, s11, 0
  s_and_b32 s22, s2, 15
  s_lshl_b32 s50, s22, 9
  s_lshl_b32 s23, s2, 9
  s_mov_b32 s31, 0x4000
  s_add_u32 s51, s31, s23
  s_add_u32 s51, s51, s33
  s_waitcnt lgkmcnt(0)
  global_load_b128 v[32:35], v1, s[12:13]
  global_load_b128 v[36:39], v1, s[12:13] offset:512
  global_load_b128 v[40:43], v1, s[12:13] offset:1024
  global_load_b128 v[44:47], v1, s[12:13] offset:1536
  global_load_b128 v[48:51], v1, s[12:13] offset:2048
  global_load_b128 v[52:55], v1, s[12:13] offset:2560
  global_load_b128 v[56:59], v1, s[12:13] offset:3072
  global_load_b128 v[60:63], v1, s[12:13] offset:3584
  v_add_nc_u32_e32 v96, 0x2000, v1
  global_load_b128 v[64:67], v96, s[12:13] offset:-4096
  global_load_b128 v[68:71], v96, s[12:13] offset:-3584
  global_load_b128 v[72:75], v96, s[12:13] offset:-3072
  global_load_b128 v[76:79], v96, s[12:13] offset:-2560
  global_load_b128 v[80:83], v96, s[12:13] offset:-2048
  global_load_b128 v[84:87], v96, s[12:13] offset:-1536
  global_load_b128 v[88:91], v96, s[12:13] offset:-1024
  global_load_b128 v[92:95], v96, s[12:13] offset:-512
  s_mov_b32 s47, 0
.LK_000180:
  s_load_b32 s27, s[10:11], 0x0
  s_load_b32 s28, s[10:11], 0x80
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v6, s27
  v_mul_f32_e32 v6, 0xbfb8aa3b, v6
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 1.0, v6
  v_rcp_f32_e32 v6, v6
  v_mov_b32_e32 v5, s28
  v_add_f32_e32 v5, s29, v5
  v_mul_f32_e32 v7, 0x3fb8aa3b, v5
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v7, 1.0, v7
  v_log_f32_e32 v7, v7
  v_mul_f32_e32 v7, 0x3f317218, v7
  s_mov_b32 s31, 0x41a00000
  v_cmp_lt_f32_e32 vcc_lo, s31, v5
  v_cndmask_b32_e32 v5, v7, v5, vcc_lo
  v_mul_f32_e32 v5, s30, v5
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5
  s_waitcnt vmcnt(0)
  s_add_u32 s24, s8, s50
  s_addc_u32 s25, s9, 0
  global_load_b128 v[12:15], v2, s[24:25]
  v_add_nc_u32_e32 v97, 0x2000, v2
  global_load_b128 v[16:19], v97, s[24:25]
  s_add_u32 s34, s8, s51
  s_addc_u32 s35, s9, 0
  global_load_b128 v[20:23], v3, s[34:35]
  v_mul_f32_e32 v32, v5, v32
  v_mul_f32_e32 v33, v5, v33
  v_mul_f32_e32 v34, v5, v34
  v_mul_f32_e32 v35, v5, v35
  v_mul_f32_e32 v36, v5, v36
  v_mul_f32_e32 v37, v5, v37
  v_mul_f32_e32 v38, v5, v38
  v_mul_f32_e32 v39, v5, v39
  v_mul_f32_e32 v40, v5, v40
  v_mul_f32_e32 v41, v5, v41
  v_mul_f32_e32 v42, v5, v42
  v_mul_f32_e32 v43, v5, v43
  v_mul_f32_e32 v44, v5, v44
  v_mul_f32_e32 v45, v5, v45
  v_mul_f32_e32 v46, v5, v46
  v_mul_f32_e32 v47, v5, v47
  v_mul_f32_e32 v48, v5, v48
  v_mul_f32_e32 v49, v5, v49
  v_mul_f32_e32 v50, v5, v50
  v_mul_f32_e32 v51, v5, v51
  v_mul_f32_e32 v52, v5, v52
  v_mul_f32_e32 v53, v5, v53
  v_mul_f32_e32 v54, v5, v54
  v_mul_f32_e32 v55, v5, v55
  v_mul_f32_e32 v56, v5, v56
  v_mul_f32_e32 v57, v5, v57
  v_mul_f32_e32 v58, v5, v58
  v_mul_f32_e32 v59, v5, v59
  v_mul_f32_e32 v60, v5, v60
  v_mul_f32_e32 v61, v5, v61
  v_mul_f32_e32 v62, v5, v62
  v_mul_f32_e32 v63, v5, v63
  v_mul_f32_e32 v64, v5, v64
  v_mul_f32_e32 v65, v5, v65
  v_mul_f32_e32 v66, v5, v66
  v_mul_f32_e32 v67, v5, v67
  v_mul_f32_e32 v68, v5, v68
  v_mul_f32_e32 v69, v5, v69
  v_mul_f32_e32 v70, v5, v70
  v_mul_f32_e32 v71, v5, v71
  v_mul_f32_e32 v72, v5, v72
  v_mul_f32_e32 v73, v5, v73
  v_mul_f32_e32 v74, v5, v74
  v_mul_f32_e32 v75, v5, v75
  v_mul_f32_e32 v76, v5, v76
  v_mul_f32_e32 v77, v5, v77
  v_mul_f32_e32 v78, v5, v78
  v_mul_f32_e32 v79, v5, v79
  v_mul_f32_e32 v80, v5, v80
  v_mul_f32_e32 v81, v5, v81
  v_mul_f32_e32 v82, v5, v82
  v_mul_f32_e32 v83, v5, v83
  v_mul_f32_e32 v84, v5, v84
  v_mul_f32_e32 v85, v5, v85
  v_mul_f32_e32 v86, v5, v86
  v_mul_f32_e32 v87, v5, v87
  v_mul_f32_e32 v88, v5, v88
  v_mul_f32_e32 v89, v5, v89
  v_mul_f32_e32 v90, v5, v90
  v_mul_f32_e32 v91, v5, v91
  v_mul_f32_e32 v92, v5, v92
  v_mul_f32_e32 v93, v5, v93
  v_mul_f32_e32 v94, v5, v94
  v_mul_f32_e32 v95, v5, v95
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v7, v12, v12
  v_fmac_f32_e32 v7, v13, v13
  v_fmac_f32_e32 v7, v14, v14
  v_fmac_f32_e32 v7, v15, v15
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v10, v10, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v10
  v_readfirstlane_b32 s31, v7
  v_mov_b32_e32 v7, s31
  v_add_f32_e32 v7, 0x358637bd, v7
  v_rsq_f32_e32 v7, v7
  v_mul_f32_e32 v7, 0x3db504f3, v7
  v_mul_f32_e32 v12, v7, v12
  v_mul_f32_e32 v13, v7, v13
  v_mul_f32_e32 v14, v7, v14
  v_mul_f32_e32 v15, v7, v15
  v_mul_f32_e32 v7, v16, v16
  v_fmac_f32_e32 v7, v17, v17
  v_fmac_f32_e32 v7, v18, v18
  v_fmac_f32_e32 v7, v19, v19
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_mov_b32_e32 v10, 64
  ds_bpermute_b32 v10, v10, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v10
  v_readfirstlane_b32 s31, v7
  v_mov_b32_e32 v7, s31
  v_add_f32_e32 v7, 0x358637bd, v7
  v_rsq_f32_e32 v7, v7
  v_mul_f32_e32 v16, v7, v16
  v_mul_f32_e32 v17, v7, v17
  v_mul_f32_e32 v18, v7, v18
  v_mul_f32_e32 v19, v7, v19
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_dpp v8, v16 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v10, v17 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v32
  v_fmac_f32_e32 v25, v8, v33
  v_fmac_f32_e32 v26, v8, v34
  v_fmac_f32_e32 v27, v8, v35
  v_mov_b32_dpp v8, v18 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v36
  v_fmac_f32_e32 v25, v10, v37
  v_fmac_f32_e32 v26, v10, v38
  v_fmac_f32_e32 v27, v10, v39
  v_mov_b32_dpp v10, v19 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v40
  v_fmac_f32_e32 v25, v8, v41
  v_fmac_f32_e32 v26, v8, v42
  v_fmac_f32_e32 v27, v8, v43
  v_mov_b32_dpp v8, v16 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v44
  v_fmac_f32_e32 v25, v10, v45
  v_fmac_f32_e32 v26, v10, v46
  v_fmac_f32_e32 v27, v10, v47
  v_mov_b32_dpp v10, v17 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v48
  v_fmac_f32_e32 v25, v8, v49
  v_fmac_f32_e32 v26, v8, v50
  v_fmac_f32_e32 v27, v8, v51
  v_mov_b32_dpp v8, v18 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v52
  v_fmac_f32_e32 v25, v10, v53
  v_fmac_f32_e32 v26, v10, v54
  v_fmac_f32_e32 v27, v10, v55
  v_mov_b32_dpp v10, v19 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v56
  v_fmac_f32_e32 v25, v8, v57
  v_fmac_f32_e32 v26, v8, v58
  v_fmac_f32_e32 v27, v8, v59
  v_mov_b32_dpp v8, v16 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v60
  v_fmac_f32_e32 v25, v10, v61
  v_fmac_f32_e32 v26, v10, v62
  v_fmac_f32_e32 v27, v10, v63
  v_mov_b32_dpp v10, v17 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v64
  v_fmac_f32_e32 v25, v8, v65
  v_fmac_f32_e32 v26, v8, v66
  v_fmac_f32_e32 v27, v8, v67
  v_mov_b32_dpp v8, v18 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v68
  v_fmac_f32_e32 v25, v10, v69
  v_fmac_f32_e32 v26, v10, v70
  v_fmac_f32_e32 v27, v10, v71
  v_mov_b32_dpp v10, v19 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v72
  v_fmac_f32_e32 v25, v8, v73
  v_fmac_f32_e32 v26, v8, v74
  v_fmac_f32_e32 v27, v8, v75
  v_mov_b32_dpp v8, v16 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v76
  v_fmac_f32_e32 v25, v10, v77
  v_fmac_f32_e32 v26, v10, v78
  v_fmac_f32_e32 v27, v10, v79
  v_mov_b32_dpp v10, v17 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v80
  v_fmac_f32_e32 v25, v8, v81
  v_fmac_f32_e32 v26, v8, v82
  v_fmac_f32_e32 v27, v8, v83
  v_mov_b32_dpp v8, v18 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v10, v84
  v_fmac_f32_e32 v25, v10, v85
  v_fmac_f32_e32 v26, v10, v86
  v_fmac_f32_e32 v27, v10, v87
  v_mov_b32_dpp v10, v19 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v8, v88
  v_fmac_f32_e32 v25, v8, v89
  v_fmac_f32_e32 v26, v8, v90
  v_fmac_f32_e32 v27, v8, v91
  v_fmac_f32_e32 v24, v10, v92
  v_fmac_f32_e32 v25, v10, v93
  v_fmac_f32_e32 v26, v10, v94
  v_fmac_f32_e32 v27, v10, v95
  v_add_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v24, v24, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v28, v4, v24
  ds_bpermute_b32 v29, v4, v25
  ds_bpermute_b32 v30, v4, v26
  ds_bpermute_b32 v31, v4, v27
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v28
  v_add_f32_e32 v25, v25, v29
  v_add_f32_e32 v26, v26, v30
  v_add_f32_e32 v27, v27, v31
  v_sub_f32_e32 v20, v20, v24
  v_sub_f32_e32 v21, v21, v25
  v_sub_f32_e32 v22, v22, v26
  v_sub_f32_e32 v23, v23, v27
  v_mul_f32_e32 v20, v6, v20
  v_mul_f32_e32 v21, v6, v21
  v_mul_f32_e32 v22, v6, v22
  v_mul_f32_e32 v23, v6, v23
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_dpp v8, v16 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v12 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v32, v8, v20
  v_fmac_f32_e32 v33, v8, v21
  v_fmac_f32_e32 v34, v8, v22
  v_fmac_f32_e32 v35, v8, v23
  v_mov_b32_dpp v10, v17 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v13 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v32
  v_fmac_f32_e32 v25, v9, v33
  v_fmac_f32_e32 v26, v9, v34
  v_fmac_f32_e32 v27, v9, v35
  v_fmac_f32_e32 v36, v10, v20
  v_fmac_f32_e32 v37, v10, v21
  v_fmac_f32_e32 v38, v10, v22
  v_fmac_f32_e32 v39, v10, v23
  v_mov_b32_dpp v8, v18 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v14 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v36
  v_fmac_f32_e32 v25, v11, v37
  v_fmac_f32_e32 v26, v11, v38
  v_fmac_f32_e32 v27, v11, v39
  v_fmac_f32_e32 v40, v8, v20
  v_fmac_f32_e32 v41, v8, v21
  v_fmac_f32_e32 v42, v8, v22
  v_fmac_f32_e32 v43, v8, v23
  v_mov_b32_dpp v10, v19 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v15 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v40
  v_fmac_f32_e32 v25, v9, v41
  v_fmac_f32_e32 v26, v9, v42
  v_fmac_f32_e32 v27, v9, v43
  v_fmac_f32_e32 v44, v10, v20
  v_fmac_f32_e32 v45, v10, v21
  v_fmac_f32_e32 v46, v10, v22
  v_fmac_f32_e32 v47, v10, v23
  v_mov_b32_dpp v8, v16 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v12 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v44
  v_fmac_f32_e32 v25, v11, v45
  v_fmac_f32_e32 v26, v11, v46
  v_fmac_f32_e32 v27, v11, v47
  v_fmac_f32_e32 v48, v8, v20
  v_fmac_f32_e32 v49, v8, v21
  v_fmac_f32_e32 v50, v8, v22
  v_fmac_f32_e32 v51, v8, v23
  v_mov_b32_dpp v10, v17 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v13 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v48
  v_fmac_f32_e32 v25, v9, v49
  v_fmac_f32_e32 v26, v9, v50
  v_fmac_f32_e32 v27, v9, v51
  v_fmac_f32_e32 v52, v10, v20
  v_fmac_f32_e32 v53, v10, v21
  v_fmac_f32_e32 v54, v10, v22
  v_fmac_f32_e32 v55, v10, v23
  v_mov_b32_dpp v8, v18 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v14 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v52
  v_fmac_f32_e32 v25, v11, v53
  v_fmac_f32_e32 v26, v11, v54
  v_fmac_f32_e32 v27, v11, v55
  v_fmac_f32_e32 v56, v8, v20
  v_fmac_f32_e32 v57, v8, v21
  v_fmac_f32_e32 v58, v8, v22
  v_fmac_f32_e32 v59, v8, v23
  v_mov_b32_dpp v10, v19 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v15 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v56
  v_fmac_f32_e32 v25, v9, v57
  v_fmac_f32_e32 v26, v9, v58
  v_fmac_f32_e32 v27, v9, v59
  v_fmac_f32_e32 v60, v10, v20
  v_fmac_f32_e32 v61, v10, v21
  v_fmac_f32_e32 v62, v10, v22
  v_fmac_f32_e32 v63, v10, v23
  v_mov_b32_dpp v8, v16 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v12 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v60
  v_fmac_f32_e32 v25, v11, v61
  v_fmac_f32_e32 v26, v11, v62
  v_fmac_f32_e32 v27, v11, v63
  v_fmac_f32_e32 v64, v8, v20
  v_fmac_f32_e32 v65, v8, v21
  v_fmac_f32_e32 v66, v8, v22
  v_fmac_f32_e32 v67, v8, v23
  v_mov_b32_dpp v10, v17 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v13 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v64
  v_fmac_f32_e32 v25, v9, v65
  v_fmac_f32_e32 v26, v9, v66
  v_fmac_f32_e32 v27, v9, v67
  v_fmac_f32_e32 v68, v10, v20
  v_fmac_f32_e32 v69, v10, v21
  v_fmac_f32_e32 v70, v10, v22
  v_fmac_f32_e32 v71, v10, v23
  v_mov_b32_dpp v8, v18 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v14 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v68
  v_fmac_f32_e32 v25, v11, v69
  v_fmac_f32_e32 v26, v11, v70
  v_fmac_f32_e32 v27, v11, v71
  v_fmac_f32_e32 v72, v8, v20
  v_fmac_f32_e32 v73, v8, v21
  v_fmac_f32_e32 v74, v8, v22
  v_fmac_f32_e32 v75, v8, v23
  v_mov_b32_dpp v10, v19 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v15 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v72
  v_fmac_f32_e32 v25, v9, v73
  v_fmac_f32_e32 v26, v9, v74
  v_fmac_f32_e32 v27, v9, v75
  v_fmac_f32_e32 v76, v10, v20
  v_fmac_f32_e32 v77, v10, v21
  v_fmac_f32_e32 v78, v10, v22
  v_fmac_f32_e32 v79, v10, v23
  v_mov_b32_dpp v8, v16 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v12 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v76
  v_fmac_f32_e32 v25, v11, v77
  v_fmac_f32_e32 v26, v11, v78
  v_fmac_f32_e32 v27, v11, v79
  v_fmac_f32_e32 v80, v8, v20
  v_fmac_f32_e32 v81, v8, v21
  v_fmac_f32_e32 v82, v8, v22
  v_fmac_f32_e32 v83, v8, v23
  v_mov_b32_dpp v10, v17 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v13 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v80
  v_fmac_f32_e32 v25, v9, v81
  v_fmac_f32_e32 v26, v9, v82
  v_fmac_f32_e32 v27, v9, v83
  v_fmac_f32_e32 v84, v10, v20
  v_fmac_f32_e32 v85, v10, v21
  v_fmac_f32_e32 v86, v10, v22
  v_fmac_f32_e32 v87, v10, v23
  v_mov_b32_dpp v8, v18 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v9, v14 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v11, v84
  v_fmac_f32_e32 v25, v11, v85
  v_fmac_f32_e32 v26, v11, v86
  v_fmac_f32_e32 v27, v11, v87
  v_fmac_f32_e32 v88, v8, v20
  v_fmac_f32_e32 v89, v8, v21
  v_fmac_f32_e32 v90, v8, v22
  v_fmac_f32_e32 v91, v8, v23
  v_mov_b32_dpp v10, v19 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_mov_b32_dpp v11, v15 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
  v_fmac_f32_e32 v24, v9, v88
  v_fmac_f32_e32 v25, v9, v89
  v_fmac_f32_e32 v26, v9, v90
  v_fmac_f32_e32 v27, v9, v91
  v_fmac_f32_e32 v92, v10, v20
  v_fmac_f32_e32 v93, v10, v21
  v_fmac_f32_e32 v94, v10, v22
  v_fmac_f32_e32 v95, v10, v23
  v_fmac_f32_e32 v24, v11, v92
  v_fmac_f32_e32 v25, v11, v93
  v_fmac_f32_e32 v26, v11, v94
  v_fmac_f32_e32 v27, v11, v95
  s_cmp_eq_u32 s47, 3
  s_cbranch_scc1 .LK_000954
  s_cmp_eq_u32 s47, s43
  s_cbranch_scc0 .LK_000a28
  s_load_b64 s[44:45], s[48:49], 0x38
  s_branch .LK_00095c
.LK_000954:
  s_load_b64 s[44:45], s[48:49], 0x18
.LK_00095c:
  s_waitcnt lgkmcnt(0)
  s_add_u32 s44, s44, s32
  s_addc_u32 s45, s45, 0
  global_store_b128 v1, v[32:35], s[44:45]
  global_store_b128 v1, v[36:39], s[44:45] offset:512
  global_store_b128 v1, v[40:43], s[44:45] offset:1024
  global_store_b128 v1, v[44:47], s[44:45] offset:1536
  global_store_b128 v1, v[48:51], s[44:45] offset:2048
  global_store_b128 v1, v[52:55], s[44:45] offset:2560
  global_store_b128 v1, v[56:59], s[44:45] offset:3072
  global_store_b128 v1, v[60:63], s[44:45] offset:3584
  v_add_nc_u32_e32 v96, 0x2000, v1
  global_store_b128 v96, v[64:67], s[44:45] offset:-4096
  global_store_b128 v96, v[68:71], s[44:45] offset:-3584
  global_store_b128 v96, v[72:75], s[44:45] offset:-3072
  global_store_b128 v96, v[76:79], s[44:45] offset:-2560
  global_store_b128 v96, v[80:83], s[44:45] offset:-2048
  global_store_b128 v96, v[84:87], s[44:45] offset:-1536
  global_store_b128 v96, v[88:91], s[44:45] offset:-1024
  global_store_b128 v96, v[92:95], s[44:45] offset:-512
.LK_000a28:
  s_cmp_eq_u32 s46, 8
  s_cbranch_scc0 .LK_000ac4
  v_add_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v24, v24, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_bpermute_b32 v28, v4, v24
  ds_bpermute_b32 v29, v4, v25
  ds_bpermute_b32 v30, v4, v26
  ds_bpermute_b32 v31, v4, v27
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v28
  v_add_f32_e32 v25, v25, v29
  v_add_f32_e32 v26, v26, v30
  v_add_f32_e32 v27, v27, v31
  s_add_u32 s34, s6, s51
  s_addc_u32 s35, s7, 0
  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s36, vcc_lo
  global_store_b128 v3, v[24:27], s[34:35]
  s_mov_b32 exec_lo, s36
.LK_000ac4:
  s_mov_b32 s31, 0x8000
  s_add_u32 s6, s6, s31
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s31
  s_addc_u32 s9, s9, 0
  s_mov_b32 s31, 0x100
  s_add_u32 s10, s10, s31
  s_addc_u32 s11, s11, 0
  s_add_u32 s47, s47, 1
  s_cmp_lt_u32 s47, s46
  s_cbranch_scc1 .LK_000180
  s_endpgm
.Lk_delta128_b8_sparse_end:
.size k_delta128_b8_sparse, .Lk_delta128_b8_sparse_end-k_delta128_b8_sparse

.rodata
.p2align 6
.amdhsa_kernel k_delta128_b8_sparse
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 128
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 98
    .amdhsa_next_free_sgpr 106
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel
