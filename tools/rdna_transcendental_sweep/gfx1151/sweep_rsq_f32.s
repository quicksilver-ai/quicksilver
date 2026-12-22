// SPDX-License-Identifier: Apache-2.0
// Minimal gfx1151 unary transcendental sweep kernel: v_rsq_f32_e32 over contiguous u32 bit patterns.
//
// Kernarg (16 B):
//   +0x00 u64 out_ptr   (f32[count] written as raw u32 bit patterns)
//   +0x08 u32 base_u32  (first input u32 bit pattern in this chunk)
//   +0x0C u32 count     (number of consecutive u32 bit patterns to evaluate; e.g. 2^24)
// Launch: block_x = 256, grid_x = ceil(count / 256) * 256, lds = 0.
// FP mode matches Qwen4 native kernels: r32=0, r16=0, d32=3, d16=3, ieee=0, dx10=0.
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl k_sweep_rsq_f32
.p2align 8
.type k_sweep_rsq_f32,@function

k_sweep_rsq_f32:
    s_load_b128     s[4:7], s[0:1], 0x0     // s[4:5]=out_ptr, s6=base_u32, s7=count
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s8, s2, 8               // wg_id_x * 256
    v_add_nc_u32    v1, s8, v0              // idx = wg_id_x * 256 + tid
    v_cmp_gt_u32    vcc_lo, s7, v1          // idx < count
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz .Lend
    v_add_nc_u32    v2, s6, v1              // x_u32 = base_u32 + idx
    v_rsq_f32_e32   v3, v2
    v_lshlrev_b32   v4, 2, v1               // byte offset = idx * 4
    global_store_b32 v4, v3, s[4:5]
.Lend:
    s_endpgm
.Lk_sweep_rsq_f32_end:
.size k_sweep_rsq_f32, .Lk_sweep_rsq_f32_end-k_sweep_rsq_f32

.rodata
.p2align 6
.amdhsa_kernel k_sweep_rsq_f32
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 16
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 8
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
