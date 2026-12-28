.set QSA_KV_F16, 1
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// qsa_qk_rope.s - k_qsa_qk_rope_kv16 (gfx1151): Q/gate split, Q and K RMSNorm, accurate partial NeoX RoPE, K/V store
// for nrows rows at positions p0 .. p0+nrows-1. Replaces Plasm's k_qk_norm_rope in the QSA path: same math,
// but the rope angle is llama.cpp's f32(f32(p) * powf(theta_scale, i)) reduced in f64 (qwen4_ctx.inc, sec. 1).
//
// One wave32 per (row, head): wg = row*18 + h. h < 16: Q head h; h = 16, 17: KV head h - 16.
// Lane l owns dims l + 32k (k = 0..7): coalesced 128-byte rows, rope pair (l, l+32) in-lane, RMSNorm partial
// sums in CUDA rms_norm order (fma chain over k, then xor butterfly 16..1).
// Kernarg (KA_QR_*, 80 B):
//   +0x00 Q_out f32[rows][16][256]   +0x08 gate_out f32[rows][16][256]   +0x10 Qfull f32[rows][16][512]
//   +0x18 K_in f32[rows][2][256]     +0x20 V_in f32[rows][2][256]
//   +0x28 K_cache f32[pos][2][256]   +0x30 V_cache                         +0x38 q_norm f32[256]
//   +0x40 k_norm f32[256]            +0x48 u32 p0                          +0x4C u32 nrows
// Launch: block 32, grid nrows*18*32, lds 0.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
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
.globl k_qsa_qk_rope_kv16
.p2align 8
.type k_qsa_qk_rope_kv16,@function
k_qsa_qk_rope_kv16:
    s_mov_b32 s2, ttmp9
    s_load_b512     s[4:19], s[0:1], 0x0          // Q_out, gate_out, Qfull, K_in, V_in, K_cache, V_cache, q_norm
    s_load_b128     s[20:23], s[0:1], 0x40        // k_norm, p0, nrows
    s_getpc_b64     s[36:37]
.Lpc:
    s_add_co_u32       s36, s36, .Ltab-.Lpc
    s_add_co_ci_u32      s37, s37, 0
    s_mov_b32       s30, 0x6dc9c883               // f64 1/(2 pi)
    s_mov_b32       s31, 0x3fc45f30
    s_mov_b32       s38, 0x76543210
    s_mov_b32       s39, 0xfedcba98
    v_lshlrev_b32   v1, 2, v0                     // l*4
    v_lshlrev_b32   v2, 4, v0                     // l*16
    global_load_b32 v3, v1, s[36:37]              // freq[l]
    // row = wg / 18 = mul_hi(wg, ceil(2^32 / 18)), exact for every wg < 4.7M (checked; prefill passes up to
    // PF_C*18 WGs; the former (wg*3641) >> 16 was exact only below wg 32777, i.e. 1820 rows), h = wg - row*18
    s_mul_hi_u32    s24, s2, 238609295
    s_mul_i32       s25, s24, 18
    s_sub_co_u32       s25, s2, s25
    s_wait_kmcnt 0
    s_cmp_ge_u32    s24, s23
    s_cbranch_scc1  .Lend
    s_add_co_u32       s26, s22, s24                 // pos = p0 + row
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lkv

    // ---- Q head h: src = Qfull + row*32768 + h*2048, dst = Q_out + row*16384 + h*1024 ----
    s_mul_i32       s40, s24, 32768
    s_lshl_b32      s41, s25, 11
    s_add_co_u32       s40, s40, s41
    s_add_co_u32       s28, s8, s40
    s_add_co_ci_u32      s29, s9, 0
    s_mul_i32       s40, s24, 16384
    s_lshl_b32      s41, s25, 10
    s_add_co_u32       s40, s40, s41
    s_add_co_u32       s32, s4, s40                  // Q_out row/head
    s_add_co_ci_u32      s33, s5, 0
    s_add_co_u32       s42, s6, s40                  // gate_out row/head
    s_add_co_ci_u32      s43, s7, 0
    s_mov_b64       s[34:35], s[18:19]            // q_norm
    // gate: 1 KiB copy, 2 x b128 per lane
    global_load_b128 v[24:27], v2, s[28:29] offset:1024
    global_load_b128 v[28:31], v2, s[28:29] offset:1536
    s_branch        .Lnorm

.Lkv:
    // ---- KV head kvh = h-16: src = K_in + row*2048 + kvh*1024 (F32) ----
    s_sub_co_u32       s41, s25, 16
    s_lshl_b32      s46, s41, 10                  // kvh*1024 (F32 src)
    s_lshl_b32      s40, s24, 11
    s_add_co_u32       s40, s40, s46
    s_add_co_u32       s28, s10, s40
    s_add_co_ci_u32      s29, s11, 0
    s_add_co_u32       s44, s12, s40                 // V_in row/head
    s_add_co_ci_u32      s45, s13, 0
.ifdef QSA_KV_F16
    // F16 cache: dst = K_cache/V_cache + pos*1024 + kvh*512 (64-bit safe)
    s_lshl_b32      s40, s26, 10
    s_lshr_b32      s47, s26, 22
    s_lshl_b32      s41, s41, 9                   // kvh*512
    s_add_co_u32       s40, s40, s41
    s_add_co_ci_u32      s47, s47, 0
    s_add_co_u32       s32, s14, s40                 // K_cache[pos][kvh] (F16)
    s_add_co_ci_u32      s33, s15, s47
    s_add_co_u32       s42, s16, s40                 // V_cache[pos][kvh] (F16)
    s_add_co_ci_u32      s43, s17, s47
.else
    // F32 cache: dst = K_cache/V_cache + pos*2048 + kvh*1024 (pos < 2^20)
    s_lshl_b32      s40, s26, 11
    s_add_co_u32       s40, s40, s46
    s_add_co_u32       s32, s14, s40                 // K_cache[pos][kvh]
    s_add_co_ci_u32      s33, s15, 0
    s_add_co_u32       s42, s16, s40                 // V_cache[pos][kvh]
    s_add_co_ci_u32      s43, s17, 0
.endif
    s_mov_b64       s[34:35], s[20:21]            // k_norm
    global_load_b128 v[24:27], v2, s[44:45]
    global_load_b128 v[28:31], v2, s[44:45] offset:512

.Lnorm:
    global_load_b32 v8,  v1, s[28:29]
    global_load_b32 v9,  v1, s[28:29] offset:128
    global_load_b32 v10, v1, s[28:29] offset:256
    global_load_b32 v11, v1, s[28:29] offset:384
    global_load_b32 v12, v1, s[28:29] offset:512
    global_load_b32 v13, v1, s[28:29] offset:640
    global_load_b32 v14, v1, s[28:29] offset:768
    global_load_b32 v15, v1, s[28:29] offset:896
    global_load_b32 v16, v1, s[34:35]
    global_load_b32 v17, v1, s[34:35] offset:128
    global_load_b32 v18, v1, s[34:35] offset:256
    global_load_b32 v19, v1, s[34:35] offset:384
    global_load_b32 v20, v1, s[34:35] offset:512
    global_load_b32 v21, v1, s[34:35] offset:640
    global_load_b32 v22, v1, s[34:35] offset:768
    global_load_b32 v23, v1, s[34:35] offset:896
    s_wait_loadcnt 0
    // pass-through copy (gate for Q heads, V for KV heads)
.ifdef QSA_KV_F16
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_v_f16
    global_store_b128 v2, v[24:27], s[42:43]
    global_store_b128 v2, v[28:31], s[42:43] offset:512
    s_branch        .Ldo_rms
.Lst_v_f16:
    v_cvt_f16_f32   v24, v24
    v_cvt_f16_f32   v25, v25
    v_cvt_f16_f32   v26, v26
    v_cvt_f16_f32   v27, v27
    v_cvt_f16_f32   v28, v28
    v_cvt_f16_f32   v29, v29
    v_cvt_f16_f32   v30, v30
    v_cvt_f16_f32   v31, v31
    v_pack_b32_f16  v24, v24, v25
    v_pack_b32_f16  v25, v26, v27
    v_pack_b32_f16  v26, v28, v29
    v_pack_b32_f16  v27, v30, v31
    v_lshlrev_b32   v32, 3, v0                    // l * 8
    global_store_b64 v32, v[24:25], s[42:43]
    global_store_b64 v32, v[26:27], s[42:43] offset:256
.Ldo_rms:
.else
    global_store_b128 v2, v[24:27], s[42:43]
    global_store_b128 v2, v[28:31], s[42:43] offset:512
.endif
    // RMSNorm over 256 dims
    v_mul_f32       v4, v8, v8
    v_fmac_f32      v4, v9, v9
    v_fmac_f32      v4, v10, v10
    v_fmac_f32      v4, v11, v11
    v_fmac_f32      v4, v12, v12
    v_fmac_f32      v4, v13, v13
    v_fmac_f32      v4, v14, v14
    v_fmac_f32      v4, v15, v15
    QSA_RMS_SCALE   v4, 0x3b800000, v5            // 1/256
    v_mul_f32       v8,  v4, v8
    v_mul_f32       v9,  v4, v9
    v_mul_f32       v10, v4, v10
    v_mul_f32       v11, v4, v11
    v_mul_f32       v12, v4, v12
    v_mul_f32       v13, v4, v13
    v_mul_f32       v14, v4, v14
    v_mul_f32       v15, v4, v15
    v_mul_f32       v8,  v8,  v16
    v_mul_f32       v9,  v9,  v17
    v_mul_f32       v10, v10, v18
    v_mul_f32       v11, v11, v19
    v_mul_f32       v12, v12, v20
    v_mul_f32       v13, v13, v21
    v_mul_f32       v14, v14, v22
    v_mul_f32       v15, v15, v23
    // rope pair (l, l+32) at pos
    v_cvt_f32_u32   v5, s26
    v_mul_f32       v5, v5, v3                    // theta = f32(pos) * freq[l]
    QSA_ROPE        v8, v9, v5, v[32:33], v6, v7, v4
.ifdef QSA_KV_F16
    s_cmp_ge_u32    s25, 16
    s_cbranch_scc1  .Lst_k_f16
    global_store_b32 v1, v8,  s[32:33]
    global_store_b32 v1, v9,  s[32:33] offset:128
    global_store_b32 v1, v10, s[32:33] offset:256
    global_store_b32 v1, v11, s[32:33] offset:384
    global_store_b32 v1, v12, s[32:33] offset:512
    global_store_b32 v1, v13, s[32:33] offset:640
    global_store_b32 v1, v14, s[32:33] offset:768
    global_store_b32 v1, v15, s[32:33] offset:896
    s_branch        .Lend
.Lst_k_f16:
    v_cvt_f16_f32   v8,  v8
    v_cvt_f16_f32   v9,  v9
    v_cvt_f16_f32   v10, v10
    v_cvt_f16_f32   v11, v11
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_lshlrev_b32   v32, 1, v0                    // l * 2
    global_store_b16 v32, v8,  s[32:33]
    global_store_b16 v32, v9,  s[32:33] offset:64
    global_store_b16 v32, v10, s[32:33] offset:128
    global_store_b16 v32, v11, s[32:33] offset:192
    global_store_b16 v32, v12, s[32:33] offset:256
    global_store_b16 v32, v13, s[32:33] offset:320
    global_store_b16 v32, v14, s[32:33] offset:384
    global_store_b16 v32, v15, s[32:33] offset:448
.else
    global_store_b32 v1, v8,  s[32:33]
    global_store_b32 v1, v9,  s[32:33] offset:128
    global_store_b32 v1, v10, s[32:33] offset:256
    global_store_b32 v1, v11, s[32:33] offset:384
    global_store_b32 v1, v12, s[32:33] offset:512
    global_store_b32 v1, v13, s[32:33] offset:640
    global_store_b32 v1, v14, s[32:33] offset:768
    global_store_b32 v1, v15, s[32:33] offset:896
.endif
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

.Lk_qsa_qk_rope_kv16_end:
.size k_qsa_qk_rope_kv16, .Lk_qsa_qk_rope_kv16_end-k_qsa_qk_rope_kv16

.rodata
.p2align 6
.amdhsa_kernel k_qsa_qk_rope_kv16
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 80
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 34
    .amdhsa_next_free_sgpr 48
.end_amdhsa_kernel
