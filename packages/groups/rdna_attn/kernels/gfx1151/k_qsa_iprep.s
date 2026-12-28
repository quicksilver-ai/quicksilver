// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_iprep.s - k_qsa_iprep (gfx1151): QSA indexer prep for nrows rows at positions p0 .. p0+nrows-1.
//   phase A (tasks (row, head), head 0..3 = indexer q, head 4 = raw k; wave w takes tasks w, w+8, ...):
//     q[row][h] = rope(RMSNorm(iqk[row][h*128 ..]) * q_norm, p0+row)  -> iq_out[row][h]   (f32)
//     k_raw     = f16_rne(iqk[row][512 ..])                              -> IK[p0+row]      (f16)
//                 and the f16-rounded value as f32 in LDS[row]
//   barrier (LDS visible)
//   phase B (wave w = row w): if (p0+w) & 3 == 3, pool block j = (p0+w) >> 2:
//     members m = 4j..4j+3 from LDS when m >= p0 (written by this launch), else from IK (earlier launches),
//     pooled = f16_rne(rope(RMSNorm((((k0 + k1) + k2) + k3) * 0.25) * k_norm, 4j))     -> IP[j]
//   The pooling path never reads an IK row this launch wrote (those come from LDS).
// Lane l owns dims l, l+32, l+64, l+96 (rope pair (l, l+32) in-lane; CUDA rms_norm summation order).
// Kernarg (KA_IP_*, 56 B): +0x00 iqk f32[rows][640]  +0x08 iq_out f32[rows][4][128]  +0x10 IK f16[pos][128]
//   +0x18 IP f16[pos/4][128]  +0x20 q_norm f32[128]  +0x28 k_norm f32[128]  +0x30 u32 p0  +0x34 u32 nrows
// Launch: block 256, lds 4096; nrows 1..8: grid 256 (one workgroup). nrows > 8 (batched, chunked prefill): grid
//   ceil(nrows/8)*256, workgroup g runs rows 8g .. 8g+7 exactly as a launch of its own (p0 + 8g, its iqk / iq_out
//   rows); only valid with p0 % 4 == 0, so every pooled block's members belong to one workgroup.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
// --- inlined qsa_rope.inc ---
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_rope.inc - shared LLVM-asm macros for the QSA kernels (gfx1151, wave32, all 32 lanes active).
// Lane-strided head layout: lane l owns dims l, l+32, l+64, ... so the rope pair (i, i+32), i = l, sits in
// one lane and the RMSNorm partial sum is CUDA rms_norm_f32's with a 32-thread block (ggml-cuda/norm.cu).
//
// Register contract (set up by the kernel before any macro use):
//   s[30:31] = f64 1/(2*pi) = 0x3FC45F306DC9C883      s38 = 0x76543210, s39 = 0xfedcba98 (permlanex16 identity)

// QSA_BFLY v, t: v = sum of v over the 32 lanes, xor butterfly 16, 8, 4, 2, 1 (HIP warp_reduce_sum order).
// Every lane ends with the same value. t is a scratch VGPR.
.macro QSA_BFLY v, t
    v_permlanex16_b32 \t, \v, s38, s39
    v_add_f32       \v, \v, \t
    v_add_f32_dpp   \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
.endm

// QSA_ROPE x0, x1, th, d, c, s, t: rotate the pair (x0, x1) by the f32 angle th (radians, VGPR):
//   turns = fract(f64(th) * 1/(2 pi)) in f64, c = cos(2 pi f32(turns)), s = sin(...),
//   x0 <- x0*c - x1*s,  x1 <- x0*s + x1*c   (one rounding per fma, like HIP's contracted form).
// d is a VGPR pair "v[a:a+1]"; c, s, t are scratch VGPRs; th is clobbered.
.macro QSA_ROPE x0, x1, th, d, c, s, t
    v_cvt_f64_f32   \d, \th
    v_mul_f64       \d, \d, s[30:31]
    v_fract_f64     \d, \d
    v_cvt_f32_f64   \th, \d
    v_cos_f32       \c, \th
    v_sin_f32       \s, \th
    v_mul_f32       \t, \x1, \c
    v_fma_f32       \t, \x0, \s, \t
    v_mul_f32       \th, \x1, \s
    v_fma_f32       \x0, \x0, \c, -\th
    v_mov_b32       \x1, \t
.endm

// QSA_RMS_SCALE acc, inv_n_hex, t: acc = rsq(butterfly(acc) * inv_n + 1e-6) (acc holds the lane's sum of squares)
.macro QSA_RMS_SCALE acc, inv_n, t
    QSA_BFLY \acc, \t
    v_mul_f32       \acc, \inv_n, \acc
    v_add_f32       \acc, 0x358637bd, \acc
    v_rsq_f32       \acc, \acc
.endm

// --- end qsa_rope.inc ---
.text
.globl k_qsa_iprep
.p2align 8
.type k_qsa_iprep,@function
k_qsa_iprep:
    s_load_b256     s[4:11], s[0:1], 0x0          // iqk, iq_out, IK, IP
    s_load_b128     s[12:15], s[0:1], 0x20        // q_norm, k_norm
    s_load_b64      s[16:17], s[0:1], 0x30        // p0, nrows
    s_getpc_b64     s[28:29]
.Lpc:
    s_add_u32       s28, s28, .Ltab-.Lpc
    s_addc_u32      s29, s29, 0
    s_mov_b32       s30, 0x6dc9c883               // f64 1/(2 pi)
    s_mov_b32       s31, 0x3fc45f30
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_lshrrev_b32   v4, 5, v0
    v_readfirstlane_b32 s18, v4                   // wave id 0..7
    v_and_b32       v1, 31, v0                    // lane l
    v_lshlrev_b32   v2, 2, v1                     // l*4
    v_lshlrev_b32   v20, 1, v1                    // l*2
    global_load_b32 v3, v2, s[28:29]              // freq[l]
    s_waitcnt       lgkmcnt(0)
    // Multi-WG batching: WG g owns rows [8g .. min(nrows, 8g+8)).
    // Safe across WGs whenever (p0 & 3) == 0 (all 4 members of each pooled block live in one WG's 8 rows),
    // or for single-WG decode (nrows <= 8, g = 0).
    s_lshl_b32      s32, s2, 3                    // r0 = wg * 8
    s_cmp_ge_u32    s32, s17
    s_cbranch_scc1  .Lend
    s_sub_u32       s17, s17, s32                 // rem = nrows - r0
    s_min_u32       s17, s17, 8                   // local nrows (1..8)
    s_add_u32       s16, s16, s32                 // local p0 = p0 + r0
    s_mul_i32       s33, s32, 2560
    s_add_u32       s4, s4, s33
    s_addc_u32      s5, s5, 0                     // iqk += r0 * 2560
    s_lshl_b32      s33, s32, 11
    s_add_u32       s6, s6, s33
    s_addc_u32      s7, s7, 0                     // iq_out += r0 * 2048
    s_mul_i32       s19, s17, 5                   // tasks = local_nrows * 5
    s_mov_b32       s34, s18                      // task = wave id

.Ltask:
    s_cmp_ge_u32    s34, s19
    s_cbranch_scc1  .Lphase_b
    s_mul_i32       s20, s34, 13108               // row = task / 5 (exact for task < 2000)
    s_lshr_b32      s20, s20, 16
    s_mul_i32       s21, s20, 5
    s_sub_u32       s21, s34, s21                 // head 0..4
    s_add_u32       s22, s16, s20                 // pos = p0 + row
    s_mul_i32       s35, s20, 2560
    s_lshl_b32      s36, s21, 9                   // head*512 (head 4 -> 2048 = raw k)
    s_add_u32       s35, s35, s36
    s_add_u32       s24, s4, s35
    s_addc_u32      s25, s5, 0
    global_load_b32 v8,  v2, s[24:25]
    global_load_b32 v9,  v2, s[24:25] offset:128
    global_load_b32 v10, v2, s[24:25] offset:256
    global_load_b32 v11, v2, s[24:25] offset:384
    s_cmp_eq_u32    s21, 4
    s_cbranch_scc1  .Lkraw

    // ---- indexer q head ----
    global_load_b32 v12, v2, s[12:13]
    global_load_b32 v13, v2, s[12:13] offset:128
    global_load_b32 v14, v2, s[12:13] offset:256
    global_load_b32 v15, v2, s[12:13] offset:384
    s_waitcnt       vmcnt(0)
    v_mul_f32       v4, v8, v8
    v_fmac_f32      v4, v9, v9
    v_fmac_f32      v4, v10, v10
    v_fmac_f32      v4, v11, v11
    QSA_RMS_SCALE   v4, 0x3c000000, v5            // 1/128
    v_mul_f32       v8,  v4, v8
    v_mul_f32       v9,  v4, v9
    v_mul_f32       v10, v4, v10
    v_mul_f32       v11, v4, v11
    v_mul_f32       v8,  v8,  v12
    v_mul_f32       v9,  v9,  v13
    v_mul_f32       v10, v10, v14
    v_mul_f32       v11, v11, v15
    v_cvt_f32_u32   v5, s22
    v_mul_f32       v5, v5, v3
    QSA_ROPE        v8, v9, v5, v[16:17], v6, v7, v4
    s_lshl_b32      s35, s20, 11                  // row*2048
    s_lshl_b32      s36, s21, 9                   // head*512
    s_add_u32       s35, s35, s36
    s_add_u32       s26, s6, s35
    s_addc_u32      s27, s7, 0
    global_store_b32 v2, v8,  s[26:27]
    global_store_b32 v2, v9,  s[26:27] offset:128
    global_store_b32 v2, v10, s[26:27] offset:256
    global_store_b32 v2, v11, s[26:27] offset:384
    s_branch        .Lnext

.Lkraw:
    // ---- raw indexer key: f16 RNE -> IK[pos], f16 value as f32 -> LDS[row] ----
    s_waitcnt       vmcnt(0)
    v_cvt_f16_f32   v12, v8
    v_cvt_f16_f32   v13, v9
    v_cvt_f16_f32   v14, v10
    v_cvt_f16_f32   v15, v11
    s_lshl_b32      s35, s22, 8                   // pos*256 (pos < 2^20)
    s_add_u32       s26, s8, s35
    s_addc_u32      s27, s9, 0
    global_store_b16 v20, v12, s[26:27]
    global_store_b16 v20, v13, s[26:27] offset:64
    global_store_b16 v20, v14, s[26:27] offset:128
    global_store_b16 v20, v15, s[26:27] offset:192
    v_cvt_f32_f16   v8,  v12
    v_cvt_f32_f16   v9,  v13
    v_cvt_f32_f16   v10, v14
    v_cvt_f32_f16   v11, v15
    s_lshl_b32      s35, s20, 9                   // row*512 (LDS row = 128 f32)
    v_add_nc_u32    v21, s35, v2
    ds_store_b32    v21, v8
    ds_store_b32    v21, v9  offset:128
    ds_store_b32    v21, v10 offset:256
    ds_store_b32    v21, v11 offset:384

.Lnext:
    s_add_u32       s34, s34, 8
    s_branch        .Ltask

.Lphase_b:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    s_barrier
    // wave w pools for row w when it completes a block
    s_cmp_ge_u32    s18, s17
    s_cbranch_scc1  .Lend
    s_add_u32       s22, s16, s18                 // pos of row w
    s_and_b32       s35, s22, 3
    s_cmp_eq_u32    s35, 3
    s_cbranch_scc0  .Lend
    s_lshr_b32      s23, s22, 2                   // block j
    global_load_b32 v12, v2, s[14:15]             // k_norm
    global_load_b32 v13, v2, s[14:15] offset:128
    global_load_b32 v14, v2, s[14:15] offset:256
    global_load_b32 v15, v2, s[14:15] offset:384
    s_lshl_b32      s36, s23, 2                   // m = 4j
    s_mov_b32       s37, 0                        // member t
.Lmember:
    s_cmp_ge_u32    s36, s16
    s_cbranch_scc1  .Lfrom_lds
    // m < p0: raw key written by an earlier launch, read IK[m] (f16)
    s_lshl_b32      s35, s36, 8
    s_add_u32       s26, s8, s35
    s_addc_u32      s27, s9, 0
    global_load_u16 v16, v20, s[26:27]
    global_load_u16 v17, v20, s[26:27] offset:64
    global_load_u16 v18, v20, s[26:27] offset:128
    global_load_u16 v19, v20, s[26:27] offset:192
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v16, v16
    v_cvt_f32_f16   v17, v17
    v_cvt_f32_f16   v18, v18
    v_cvt_f32_f16   v19, v19
    s_branch        .Lacc
.Lfrom_lds:
    s_sub_u32       s35, s36, s16
    s_lshl_b32      s35, s35, 9
    v_add_nc_u32    v21, s35, v2
    ds_load_b32     v16, v21
    ds_load_b32     v17, v21 offset:128
    ds_load_b32     v18, v21 offset:256
    ds_load_b32     v19, v21 offset:384
    s_waitcnt       lgkmcnt(0)
.Lacc:
    s_cmp_eq_u32    s37, 0
    s_cbranch_scc0  .Ladd
    v_mov_b32       v8,  v16
    v_mov_b32       v9,  v17
    v_mov_b32       v10, v18
    v_mov_b32       v11, v19
    s_branch        .Lmnext
.Ladd:
    v_add_f32       v8,  v8,  v16                 // ((k0 + k1) + k2) + k3
    v_add_f32       v9,  v9,  v17
    v_add_f32       v10, v10, v18
    v_add_f32       v11, v11, v19
.Lmnext:
    s_add_u32       s36, s36, 1
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, 4
    s_cbranch_scc1  .Lmember

    v_mul_f32       v8,  0x3e800000, v8           // * 0.25 (exact)
    v_mul_f32       v9,  0x3e800000, v9
    v_mul_f32       v10, 0x3e800000, v10
    v_mul_f32       v11, 0x3e800000, v11
    s_waitcnt       vmcnt(0)                      // k_norm
    v_mul_f32       v4, v8, v8
    v_fmac_f32      v4, v9, v9
    v_fmac_f32      v4, v10, v10
    v_fmac_f32      v4, v11, v11
    QSA_RMS_SCALE   v4, 0x3c000000, v5            // 1/128
    v_mul_f32       v8,  v4, v8
    v_mul_f32       v9,  v4, v9
    v_mul_f32       v10, v4, v10
    v_mul_f32       v11, v4, v11
    v_mul_f32       v8,  v8,  v12
    v_mul_f32       v9,  v9,  v13
    v_mul_f32       v10, v10, v14
    v_mul_f32       v11, v11, v15
    s_lshl_b32      s35, s23, 2                   // rope position 4j (first member)
    v_cvt_f32_u32   v5, s35
    v_mul_f32       v5, v5, v3
    QSA_ROPE        v8, v9, v5, v[16:17], v6, v7, v4
    v_cvt_f16_f32   v12, v8
    v_cvt_f16_f32   v13, v9
    v_cvt_f16_f32   v14, v10
    v_cvt_f16_f32   v15, v11
    s_lshl_b32      s35, s23, 8                   // j*256
    s_add_u32       s26, s10, s35
    s_addc_u32      s27, s11, 0
    global_store_b16 v20, v12, s[26:27]
    global_store_b16 v20, v13, s[26:27] offset:64
    global_store_b16 v20, v14, s[26:27] offset:128
    global_store_b16 v20, v15, s[26:27] offset:192
.Lend:
    s_endpgm
.p2align 2
.Ltab:
// --- inlined qsa_rope_tab.inc ---
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_rope_tab.inc - generated by test/gen_rope_tab.py; do not edit.
// f32 rope frequencies powf(theta_scale, i), i = 0..31, theta_scale = powf(1e7, -2/64) = 0x3f1ab32b
    .long 0x3f800000  // i =  0  1.0
    .long 0x3f1ab32b  // i =  1  0.6042963862419128
    .long 0x3ebaf81a  // i =  2  0.3651741147041321
    .long 0x3e61f835  // i =  3  0.22067339718341827
    .long 0x3e088d77  // i =  4  0.1333521455526352
    .long 0x3da50956  // i =  5  0.08058421313762665
    .long 0x3d47763e  // i =  6  0.04869674891233444
    .long 0x3cf11175  // i =  7  0.029427269473671913
    .long 0x3c91ad38  // i =  8  0.017782792448997498
    .long 0x3c301051  // i =  9  0.010746077634394169
    .long 0x3bd4ca13  // i = 10  0.006493815686553717
    .long 0x3b80967d  // i = 11  0.003924189601093531
    .long 0x3b1b690c  // i = 12  0.00237137358635664
    .long 0x3abbd3eb  // i = 13  0.001433012424968183
    .long 0x3a6301e0  // i = 14  0.0008659642189741135
    .long 0x3a092e01  // i = 15  0.0005232990370132029
    .long 0x39a5cb5e  // i = 16  0.00031622772803530097
    .long 0x394860bf  // i = 17  0.00019109527056571096
    .long 0x38f22ce1  // i = 18  0.0001154781857621856
    .long 0x3892587d  // i = 19  6.978304736549035e-05
    .long 0x3830df50  // i = 20  4.216964589431882e-05
    .long 0x37d5c440  // i = 21  2.548296470195055e-05
    .long 0x37812daa  // i = 22  1.5399262338178232e-05
    .long 0x371c1fc2  // i = 23  9.305718776886351e-06
    .long 0x36bcb0bf  // i = 24  5.623412562272279e-06
    .long 0x36640cc4  // i = 25  3.398207809368614e-06
    .long 0x3609cf49  // i = 26  2.053524667644524e-06
    .long 0x35a68e4a  // i = 27  1.240937535840203e-06
    .long 0x35494c54  // i = 28  7.498940703953849e-07
    .long 0x34f34999  // i = 29  4.531582646905008e-07
    .long 0x3493048c  // i = 30  2.738419198067277e-07
    .long 0x3431af42  // i = 31  1.6548167991459195e-07

// --- end qsa_rope_tab.inc ---
.Lk_qsa_iprep_end:
.size k_qsa_iprep, .Lk_qsa_iprep_end-k_qsa_iprep

.rodata
.p2align 6
.amdhsa_kernel k_qsa_iprep
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 56
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 24
    .amdhsa_next_free_sgpr 40
.end_amdhsa_kernel
