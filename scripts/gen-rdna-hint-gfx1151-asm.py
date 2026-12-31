#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic generator for hand-written gfx1151 (RDNA 3.5 / Strix Halo) ASM kernels:
  - 6  Dense HINT2-8 INT8 WMMA wave-tile kernels (`packages/groups/rdna_matmul/kernels/gfx1151/`):
       qs_rdna_hint_gemm_wmma_b{2,3,4,5,6,8}_i8_w256.s
  - 18 MoE HINT2-8 INT8 WMMA wave-tile kernels (`packages/groups/rdna_moe/kernels/gfx1151/`):
       qs_rdna_hint_moe_{gu,dn}_wmma_b{2,3,4,5,6,8}_i8_w256.s
       qs_rdna_hint_moe_dn_wmma_b{2,3,4,5,6,8}_y16_w256.s
  - 1  Fused GDN conv4+SiLU+scan+norm+gate kernel (`packages/groups/rdna_recurrent/kernels/gfx1151/`):
       pf_gdn_scan_h_hf_f32.s (verbatim HF-order f32-I/O port of pf_gdn_scan_h.s)

Design (Dense & MoE w256):
  - Geometry: BM=128, BN=128, BK=64, double-buffered 32 KiB XOR-swizzled LDS (0 bank conflicts,
    EXACTLY 32,768 B -> 2 WGs/WGP = 16 waves/WGP = 4 waves/SIMD32!).
  - Workgroup: 256 threads (8 waves = 4 in M x 2 in N); each wave computes 2x4 = 8 tiles (32x64).
  - Double-buffered A+B LDS fragments (`v[128..143]`, `v[144..159]`, `v[200..215]`) + VMEM prefetch
    in `v[160..175]` hidden behind 32 back-to-back `v_wmma_i32_16x16x16_iu8` instructions.
  - 216 VGPRs, 64 SGPRs, 0 spills.
  - 0-ULP bit-exact `I8-H256-B256F` parity:
      * B=8: direct `global_load_b128`.
      * B=4: 4 KiB local `.rodata` LUT + `255*t` + `v_bfi_b32` + `v_perm_b32` (0 float/mul ALU).
      * B=3: 2 KiB local `.rodata` LUT + `v_perm_b32` (0 float/mul ALU).
      * B=2: 128 B local `.rodata` LUT + 1 KiB `sel_lut` + `v_perm_b32` (0 float/mul ALU).
      * B=5,6: exact IEEE binary16 half-bits decode (`float_denorm_mode_16_64 = 3`).
      * MoE `y16`: single-rounding `v_fma_mixlo_f16` matching C++ `(__fp16)(acc * rw)`.
"""

import argparse
import hashlib
import math
import os
import re
import struct
import sys

PARAMS = {
    2: dict(blk=64,  ms=20, hi_off=64,  step=1792, off=1536, off_pair=0x06000600, b_off=3,  ks=0x473bda13, kd=0x40b11e12),
    3: dict(blk=96,  ms=16, hi_off=64,  step=672,  off=320,  off_pair=0x01400140, b_off=10, ks=0x46c912d0, kd=0x3fdf467d),
    4: dict(blk=128, ms=16, hi_off=128, step=384,  off=192,  off_pair=0x00c000c0, b_off=13, ks=0x46878358, kd=0x3fa50e0f),
    5: dict(blk=160, ms=16, hi_off=128, step=212,  off=80,   off_pair=0x00500050, b_off=17, ks=0x463f4e55, kd=0x3f67dce4),
    6: dict(blk=192, ms=16, hi_off=128, step=104,  off=40,   off_pair=0x00280028, b_off=18, ks=0x463fbf28, kd=0x3f204cdd),
    8: dict(blk=256, ms=0,  hi_off=0,   step=0,    off=0,    off_pair=0,          b_off=0,  ks=0,          kd=0),
}

UNIT_CONTENT = "backends = hip\nmodes = precise\n"


def rint_rne(x):
    n = math.floor(x + 0.5)
    if (x + 0.5) == n and (n % 2 != 0):
        n -= 1
    return int(n)


def f16_to_f32(u16):
    return struct.unpack("<e", struct.pack("<H", u16))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_hex(val):
    return f"0x{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def hex_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", h))[0]


def fma_f32(a, b, c):
    # Exact IEEE 754 binary32 FMA (Python 3.13 math.fma or exact float64->float32 since f32*f32+f32 fits in f64!)
    if hasattr(math, "fma"):
        return f32(math.fma(float(a), float(b), float(c)))
    return f32(float(a) * float(b) + float(c))


def build_hint2_lut():
    P = PARAMS[2]
    kScale, kShift = hex_to_f32(P["ks"]), hex_to_f32(P["kd"])
    tbl = bytearray(32 * 4)
    for sel in range(32):
        s = f32(float((sel & 3) + P["b_off"]) * kScale)
        d = fma_f32(float(sel >> 2), f32(2.0 * kShift), f32(-7.0 * kShift))
        for code in range(4):
            hbits = ((code & 1) * P["step"] + P["off"]) | ((code & 2) << 14)
            tbl[sel * 4 + code] = rint_rne(fma_f32(f16_to_f32(hbits), s, d)) & 0xFF
    return bytes(tbl)


def build_hint2_sel_lut():
    # Maps 1 byte (4 x 2-bit codes) -> 4-byte v_perm_b32 selector word!
    tbl = bytearray(256 * 4)
    for b in range(256):
        sel = (b & 0x03) | ((b & 0x0C) << 6) | ((b & 0x30) << 12) | ((b & 0xC0) << 18)
        struct.pack_into("<I", tbl, b * 4, sel)
    return bytes(tbl)


def build_hint3_lut():
    P = PARAMS[3]
    kScale, kShift = hex_to_f32(P["ks"]), hex_to_f32(P["kd"])
    tbl = bytearray(256 * 8)
    for sel in range(256):
        s = f32(float((sel & 15) + P["b_off"]) * kScale)
        d = fma_f32(float(sel >> 4), f32(2.0 * kShift), f32(-15.0 * kShift))
        for code in range(8):
            hbits = ((code & 3) * P["step"] + P["off"]) | ((code & 4) << 13)
            tbl[sel * 8 + code] = rint_rne(fma_f32(f16_to_f32(hbits), s, d)) & 0xFF
    return bytes(tbl)


def build_hint4_lut():
    P = PARAMS[4]
    kScale, kShift = hex_to_f32(P["ks"]), hex_to_f32(P["kd"])
    tbl = bytearray(256 * 16)
    for sel in range(256):
        s = f32(float((sel & 15) + P["b_off"]) * kScale)
        d = fma_f32(float(sel >> 4), f32(2.0 * kShift), f32(-15.0 * kShift))
        for code in range(16):
            hbits = ((code & 7) * P["step"] + P["off"]) | ((code & 8) << 12)
            tbl[sel * 16 + code] = rint_rne(fma_f32(f16_to_f32(hbits), s, d)) & 0xFF
    return bytes(tbl)


def emit_local_table(sym, data):
    L = [".p2align 6", f"{sym}:"]
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        ws = [struct.unpack("<I", chunk[j:j + 4])[0] for j in range(0, len(chunk), 4)]
        L.append("    .long " + ", ".join(f"0x{w:08x}" for w in ws))
    return L


def emit_common_unpack_and_gload(e, bits, name, interior_s, mask_m0_s, mask_m1_s, mask_n0_s, mask_n1_s):
    """Return (emit_gload, emit_unpack_and_ds_store, extra_rodata_lines) for `bits in {2,3,4,5,6,8}`."""
    P = PARAMS[bits]
    rodata_lines = []
    pc_cnt = [0]

    def emit_pc_rel(s_lo, s_hi, sym):
        lbl = f".L_{name}_pc_{pc_cnt[0]}"
        pc_cnt[0] += 1
        e(f"    s_getpc_b64 s[{s_lo}:{s_hi}]")
        e(f"{lbl}:")
        e(f"    s_add_u32 s{s_lo}, s{s_lo}, ({sym} - {lbl})")
        e(f"    s_addc_u32 s{s_hi}, s{s_hi}, 0")
    if bits == 2:
        lut_sym = f".L_{name}_h2lut"
        sel_sym = f".L_{name}_h2sel"
        rodata_lines += emit_local_table(lut_sym, build_hint2_lut())
        rodata_lines += emit_local_table(sel_sym, build_hint2_sel_lut())
    elif bits == 3:
        lut_sym = f".L_{name}_h3lut"
        rodata_lines += emit_local_table(lut_sym, build_hint3_lut())
    elif bits == 4:
        lut_sym = f".L_{name}_h4lut"
        rodata_lines += emit_local_table(lut_sym, build_hint4_lut())

    def emit_gload(part):
        off_a = part * 64
        e(f"    global_load_b128 v[160:163], v[176:177], off offset:{off_a}")
        e(f"    global_load_b128 v[164:167], v[178:179], off offset:{off_a}")
        if bits == 8:
            e(f"    global_load_b128 v[168:171], v[180:181], off offset:{off_a}")
            e(f"    global_load_b128 v[172:175], v[182:183], off offset:{off_a}")
        elif bits == 4:
            e(f"    global_load_b64 v[168:169], v[180:181], off offset:{part * 32}")
            e(f"    global_load_b64 v[172:173], v[182:183], off offset:{part * 32}")
            e(f"    global_load_u8 v170, v[194:195], off offset:{part * 4}")
            e(f"    global_load_u8 v174, v[196:197], off offset:{part * 4}")
        elif bits == 2:
            e(f"    global_load_b32 v168, v[180:181], off offset:{part * 16}")
            e(f"    global_load_b32 v172, v[182:183], off offset:{part * 16}")
            e("    v_and_b32 v198, 3, v185")
            e("    v_add_co_u32 v198, vcc_lo, v194, v198")
            e("    v_add_co_ci_u32 v199, vcc_lo, 0, v195, vcc_lo")
            e(f"    global_load_u8 v169, v[198:199], off offset:{part * 4}")
            e("    global_load_b32 v170, v[194:195], off offset:16")
            e("    v_and_b32 v198, 3, v185")
            e("    v_add_co_u32 v198, vcc_lo, v196, v198")
            e("    v_add_co_ci_u32 v199, vcc_lo, 0, v197, vcc_lo")
            e(f"    global_load_u8 v173, v[198:199], off offset:{part * 4}")
            e("    global_load_b32 v174, v[196:197], off offset:16")
        elif bits == 3:
            # wb0/wb1 point to block start (0); sub = part*4 + ld_sub
            # lo: u32 at wb + sub*4 = wb + part*16 + ld_sub*4
            # su: u16 at wb + 64 + sub*2 = wb + 64 + part*8 + ld_sub*2
            # ms: u8  at wm + part*4 (wm already includes +ld_sub!)
            for wb_lo, wb_hi, dst_lo, dst_su in [(180, 181, 168, 169), (182, 183, 172, 173)]:
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 2, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_b32 v{dst_lo}, v[198:199], off offset:{part * 16}")
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 1, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_u16 v{dst_su}, v[198:199], off offset:{64 + part * 8}")
            e(f"    global_load_u8 v170, v[194:195], off offset:{part * 4}")
            e(f"    global_load_u8 v174, v[196:197], off offset:{part * 4}")
        elif bits == 5:
            # lo: b64 at wb + part*32 + ld_sub*8; hi: u16 at wb + 128 + part*8 + ld_sub*2; ms: u8 at wm + part*4
            for wb_lo, wb_hi, dst_lo, dst_hi in [(180, 181, 168, 170), (182, 183, 172, 174)]:
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 3, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_b64 v[{dst_lo}:{dst_lo+1}], v[198:199], off offset:{part * 32}")
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 1, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_u16 v{dst_hi}, v[198:199], off offset:{128 + part * 8}")
            e(f"    global_load_u8 v171, v[194:195], off offset:{part * 4}")
            e(f"    global_load_u8 v175, v[196:197], off offset:{part * 4}")
        elif bits == 6:
            # lo: b64 at wb + part*32 + ld_sub*8; hi: b32 at wb + 128 + part*16 + ld_sub*4; ms: u8 at wm + part*4
            for wb_lo, wb_hi, dst_lo, dst_hi in [(180, 181, 168, 170), (182, 183, 172, 174)]:
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 3, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_b64 v[{dst_lo}:{dst_lo+1}], v[198:199], off offset:{part * 32}")
                e("    v_and_b32 v198, 3, v185")
                e("    v_lshlrev_b32 v198, 2, v198")
                e(f"    v_add_co_u32 v198, vcc_lo, v{wb_lo}, v198")
                e(f"    v_add_co_ci_u32 v199, vcc_lo, 0, v{wb_hi}, vcc_lo")
                e(f"    global_load_b32 v{dst_hi}, v[198:199], off offset:{128 + part * 16}")
            e(f"    global_load_u8 v171, v[194:195], off offset:{part * 4}")
            e(f"    global_load_u8 v175, v[196:197], off offset:{part * 4}")

    def emit_unpack_b4_pair():
        emit_pc_rel(56, 57, lut_sym)
        e("    v_lshlrev_b32 v132, 4, v170")
        e("    v_lshlrev_b32 v133, 4, v174")
        e("    global_load_b128 v[128:131], v132, s[56:57]")
        e("    global_load_b128 v[152:155], v133, s[56:57]")
        e("    s_mov_b32 s58, 0x0f0f0f0f")
        e("    s_mov_b32 s59, 0x08080808")
        e("    s_mov_b32 s55, 0x07070707")
        for dst, src in [(134, 168), (136, 169), (138, 172), (140, 173)]:
            e(f"    v_and_b32 v{dst}, s58, v{src}")
            e(f"    v_lshrrev_b32 v{dst+1}, 4, v{src}")
            e(f"    v_and_b32 v{dst+1}, s58, v{dst+1}")
        e("    s_waitcnt vmcnt(0)")
        for base_v, l0, l1, l2, l3, out_b in [(134, 128, 129, 130, 131, 200), (138, 152, 153, 154, 155, 204)]:
            for k in range(4):
                sv = base_v + k
                e(f"    v_and_b32 v142, s59, v{sv}")
                e(f"    v_and_b32 v143, s55, v{sv}")
                e("    v_lshrrev_b32 v144, 3, v142")
                e("    v_lshlrev_b32 v145, 8, v144")
                e("    v_sub_nc_u32 v144, v145, v144")
                e(f"    v_perm_b32 v146, v{l1}, v{l0}, v{sv}")
                e(f"    v_perm_b32 v147, v{l3}, v{l2}, v143")
                e(f"    v_bfi_b32 v{sv}, v144, v147, v146")
            e(f"    v_perm_b32 v{out_b+0}, v{base_v+1}, v{base_v+0}, 0x05010400")
            e(f"    v_perm_b32 v{out_b+1}, v{base_v+1}, v{base_v+0}, 0x07030602")
            e(f"    v_perm_b32 v{out_b+2}, v{base_v+3}, v{base_v+2}, 0x05010400")
            e(f"    v_perm_b32 v{out_b+3}, v{base_v+3}, v{base_v+2}, 0x07030602")

    def emit_unpack_b2_pair(part):
        # 128-byte LUT + 1 KiB sel_lut: issue ALL 4 lut loads + ALL 8 sel loads back-to-back, then 8 v_perm_b32!
        emit_pc_rel(56, 57, lut_sym)
        emit_pc_rel(58, 59, sel_sym)

        e("    v_and_b32 v128, 3, v185")
        if part > 0:
            e(f"    v_add_nc_u32 v128, {part * 4}, v128")
        e("    v_lshlrev_b32 v128, 1, v128")
        e("    v_add_nc_u32 v129, 1, v128")
        for ms_v, hi_v, l_dst0, l_dst1 in [(169, 170, 130, 131), (173, 174, 132, 133)]:
            e(f"    v_lshrrev_b32 v134, v128, v{hi_v}")
            e("    v_and_b32 v134, 1, v134")
            e(f"    v_and_b32 v135, 15, v{ms_v}")
            e("    v_lshl_or_b32 v135, v134, 4, v135")
            e("    v_lshlrev_b32 v135, 2, v135")
            e(f"    global_load_b32 v{l_dst0}, v135, s[56:57]")
            e(f"    v_lshrrev_b32 v134, v129, v{hi_v}")
            e("    v_and_b32 v134, 1, v134")
            e(f"    v_lshrrev_b32 v135, 4, v{ms_v}")
            e("    v_lshl_or_b32 v135, v134, 4, v135")
            e("    v_lshlrev_b32 v135, 2, v135")
            e(f"    global_load_b32 v{l_dst1}, v135, s[56:57]")

        # Load 8 perm4 selector words from 1 KiB L0-cached sel_lut!
        # Byte mapping of lo: [0..7]=w0..3, [16..23]=w4..7, [8..15]=w8..11, [24..31]=w12..15
        for base_dst, lo_v in [(136, 168), (140, 172)]:
            for idx_b, sh in enumerate([0, 16, 8, 24]):
                e(f"    v_bfe_u32 v134, v{lo_v}, {sh}, 8")
                e("    v_lshlrev_b32 v134, 2, v134")
                e(f"    global_load_b32 v{base_dst + idx_b}, v134, s[58:59]")

        e("    s_waitcnt vmcnt(0)")
        e("    v_perm_b32 v200, 0, v130, v136")
        e("    v_perm_b32 v201, 0, v130, v137")
        e("    v_perm_b32 v202, 0, v131, v138")
        e("    v_perm_b32 v203, 0, v131, v139")
        e("    v_perm_b32 v204, 0, v132, v140")
        e("    v_perm_b32 v205, 0, v132, v141")
        e("    v_perm_b32 v206, 0, v133, v142")
        e("    v_perm_b32 v207, 0, v133, v143")

    def emit_unpack_b3_pair():
        # 2 KiB local .text constant-pool LUT (256 x 8B) + single v_perm_b32 per 4 weights (ZERO float/mul/bfi!)
        emit_pc_rel(56, 57, lut_sym)
        e("    v_lshlrev_b32 v132, 3, v170")
        e("    v_lshlrev_b32 v133, 3, v174")
        e("    global_load_b64 v[128:129], v132, s[56:57]")
        e("    global_load_b64 v[130:131], v133, s[56:57]")
        # Build 4-byte 3-bit code vectors (0..7 per byte) for b0 (v168=lo, v169=su) and b1 (v172=lo, v173=su)
        # Bit layout of lo (32b):
        #   w0..w3:   bits 0..7   (2b each), signs: su bits 0..3
        #   w4..w7:   bits 16..23 (2b each), signs: su bits 4..7
        #   w8..w11:  bits 8..15  (2b each), signs: su bits 8..11
        #   w12..w15: bits 24..31 (2b each), signs: su bits 12..15
        for dst_base, lo_v, su_v in [(136, 168, 169), (140, 172, 173)]:
            for idx_b, (lo_sh, su_sh) in enumerate([(0, 0), (16, 4), (8, 8), (24, 12)]):
                # Extract 4 x 2-bit mags into bytes 0..3
                if lo_sh == 0:
                    lv = f"v{lo_v}"
                else:
                    e(f"    v_lshrrev_b32 v134, {lo_sh}, v{lo_v}")
                    lv = "v134"
                e(f"    v_and_b32 v{dst_base+idx_b}, 0x03, {lv}")
                e(f"    v_and_b32 v135, 0x0c, {lv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 6, v{dst_base+idx_b}")
                e(f"    v_and_b32 v135, 0x30, {lv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 12, v{dst_base+idx_b}")
                e(f"    v_and_b32 v135, 0xc0, {lv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 18, v{dst_base+idx_b}")
                # Add 4 x 1-bit sign into bit 2 of each byte (0x04 << 0,8,16,24)
                if su_sh == 0:
                    sv = f"v{su_v}"
                else:
                    e(f"    v_lshrrev_b32 v134, {su_sh}, v{su_v}")
                    sv = "v134"
                e(f"    v_and_b32 v135, 1, {sv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 2, v{dst_base+idx_b}")
                e(f"    v_and_b32 v135, 2, {sv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 9, v{dst_base+idx_b}")
                e(f"    v_and_b32 v135, 4, {sv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 16, v{dst_base+idx_b}")
                e(f"    v_and_b32 v135, 8, {sv}")
                e(f"    v_lshl_or_b32 v{dst_base+idx_b}, v135, 23, v{dst_base+idx_b}")
        e("    s_waitcnt vmcnt(0)")
        for k in range(4):
            e(f"    v_perm_b32 v{200+k}, v129, v128, v{136+k}")
        for k in range(4):
            e(f"    v_perm_b32 v{204+k}, v131, v130, v{140+k}")

    def emit_unpack_b56_one(wlo_v, whi_v, hi_v, sel_v, out_base):
        """Exact 0-ULP HINT5 / HINT6 v2 half-bits decoder (fdenormal-fp-math=ieee)."""
        ks_hex = f"0x{P['ks']:08x}"
        k2d_hex = f32_hex(2.0 * hex_to_f32(P["kd"]))
        km15d_hex = f32_hex(-15.0 * hex_to_f32(P["kd"]))
        off_hex = f"0x{P['off_pair']:08x}"
        e(f"    s_mov_b32 s56, {k2d_hex}")
        e(f"    s_mov_b32 s57, {off_hex}")
        e(f"    v_and_b32 v130, 15, v{sel_v}")
        e(f"    v_add_nc_u32 v130, {P['b_off']}, v130")
        e("    v_cvt_f32_u32 v128, v130")
        e(f"    v_mul_f32 v128, {ks_hex}, v128")
        e(f"    v_lshrrev_b32 v131, 4, v{sel_v}")
        e("    v_cvt_f32_u32 v129, v131")
        e(f"    v_fma_f32 v129, v129, s56, {km15d_hex}")

        e("    s_mov_b32 s58, 0x000f000f")
        if bits == 5:
            e("    s_mov_b32 s59, 0x80008000")
            # s01 = su | (su << 12) -> v150; s23 = (su >> 8) | (su << 4) -> v151
            e(f"    v_lshl_or_b32 v150, v{hi_v}, 12, v{hi_v}")
            e(f"    v_lshrrev_b32 v151, 8, v{hi_v}")
            e(f"    v_lshl_or_b32 v151, v{hi_v}, 4, v151")
        else:
            e("    s_mov_b32 s59, 0x00010001")
            e("    s_mov_b32 s55, 0x00020002")

        for half_idx, wv in enumerate([wlo_v, whi_v]):
            for k in range(4):
                if k == 0:
                    e(f"    v_and_b32 v136, s58, v{wv}")
                else:
                    e(f"    v_lshrrev_b32 v138, {k*4}, v{wv}")
                    e("    v_and_b32 v136, s58, v138")
                if bits == 5:
                    sv_reg = 150 if half_idx == 0 else 151
                    e(f"    v_mul_lo_u32 v136, v136, {P['step']}")
                    e("    v_add_nc_u32 v136, s57, v136")
                    e(f"    v_lshlrev_b32 v137, {15 - k}, v{sv_reg}")
                    e("    v_and_b32 v137, s59, v137")
                    e(f"    v_or_b32 v{132+k}, v136, v137")
                else:
                    hsh = half_idx * 8 + k * 2
                    if hsh == 0:
                        hv_s = f"v{hi_v}"
                    else:
                        e(f"    v_lshrrev_b32 v139, {hsh}, v{hi_v}")
                        hv_s = "v139"
                    e(f"    v_and_b32 v137, s59, {hv_s}")
                    e("    v_lshl_or_b32 v136, v137, 4, v136")
                    e(f"    v_mul_lo_u32 v136, v136, {P['step']}")
                    e("    v_add_nc_u32 v136, s57, v136")
                    e(f"    v_and_b32 v137, s55, {hv_s}")
                    e(f"    v_lshl_or_b32 v{132+k}, v137, 14, v136")

            for k in range(4):
                e(f"    v_lshrrev_b32 v{136+k}, 16, v{132+k}")
            for k in range(4):
                e(f"    v_cvt_f32_f16_e64 v{140+k}, v{132+k}")
                e(f"    v_cvt_f32_f16_e64 v{144+k}, v{136+k}")
            for r in range(140, 148):
                e(f"    v_fma_f32 v{r}, v{r}, v128, v129")
            for r in range(140, 148):
                e(f"    v_rndne_f32 v{r}, v{r}")
            for r in range(140, 148):
                e(f"    v_cvt_i32_f32 v{r}, v{r}")
            o0 = out_base + half_idx * 2
            o1 = o0 + 1
            e("    v_perm_b32 v136, v141, v140, 0x00000400")
            e("    v_perm_b32 v137, v143, v142, 0x04000000")
            e(f"    v_perm_b32 v{o0}, v137, v136, 0x07060100")
            e("    v_perm_b32 v136, v145, v144, 0x00000400")
            e("    v_perm_b32 v137, v147, v146, 0x04000000")
            e(f"    v_perm_b32 v{o1}, v137, v136, 0x07060100")

    def emit_unpack_and_ds_store(stage, part, lbl_sfx):
        a0 = 0 if stage == 0 else 8192
        a1 = 4096 if stage == 0 else 12288
        b0 = 16384 if stage == 0 else 24576
        b1 = 20480 if stage == 0 else 28672
        if bits == 8:
            e(f"    s_cmp_eq_u32 s{interior_s}, 1")
            e(f"    s_cbranch_scc1 .L_{name}_int_{lbl_sfx}")
            for mask_s, base_v in [(mask_m0_s, 160), (mask_m1_s, 164), (mask_n0_s, 168), (mask_n1_s, 172)]:
                e(f"    s_mov_b32 vcc_lo, s{mask_s}")
                for k in range(4):
                    e(f"    v_cndmask_b32 v{base_v+k}, 0, v{base_v+k}, vcc_lo")
            e(f".L_{name}_int_{lbl_sfx}:")
            e(f"    ds_store_b128 v184, v[160:163] offset:{a0}")
            e(f"    ds_store_b128 v184, v[164:167] offset:{a1}")
            e(f"    ds_store_b128 v184, v[168:171] offset:{b0}")
            e(f"    ds_store_b128 v184, v[172:175] offset:{b1}")
        else:
            e(f"    s_cmp_eq_u32 s{interior_s}, 1")
            e(f"    s_cbranch_scc1 .L_{name}_inta_{lbl_sfx}")
            for mask_s, base_v in [(mask_m0_s, 160), (mask_m1_s, 164)]:
                e(f"    s_mov_b32 vcc_lo, s{mask_s}")
                for k in range(4):
                    e(f"    v_cndmask_b32 v{base_v+k}, 0, v{base_v+k}, vcc_lo")
            e(f".L_{name}_inta_{lbl_sfx}:")
            e(f"    ds_store_b128 v184, v[160:163] offset:{a0}")
            e(f"    ds_store_b128 v184, v[164:167] offset:{a1}")
            if bits == 4:
                emit_unpack_b4_pair()
            elif bits == 3:
                emit_unpack_b3_pair()
            elif bits == 2:
                emit_unpack_b2_pair(part)
            elif bits in (5, 6):
                emit_unpack_b56_one(168, 169, 170, 171, 200)
                emit_unpack_b56_one(172, 173, 174, 175, 204)
            e(f"    s_cmp_eq_u32 s{interior_s}, 1")
            e(f"    s_cbranch_scc1 .L_{name}_intb_{lbl_sfx}")
            for mask_s, base_v in [(mask_n0_s, 200), (mask_n1_s, 204)]:
                e(f"    s_mov_b32 vcc_lo, s{mask_s}")
                for k in range(4):
                    e(f"    v_cndmask_b32 v{base_v+k}, 0, v{base_v+k}, vcc_lo")
            e(f".L_{name}_intb_{lbl_sfx}:")
            e(f"    ds_store_b128 v184, v[200:203] offset:{b0}")
            e(f"    ds_store_b128 v184, v[204:207] offset:{b1}")

    return emit_gload, emit_unpack_and_ds_store, rodata_lines


def gen_dense_w256(bits):
    name = f"qs_rdna_hint_gemm_wmma_b{bits}_i8_w256"
    P = PARAMS[bits]
    L = []
    def e(s=""): L.append(s)
    def acc(im, j): return (im * 4 + j) * 8
    def ci(im, j): return 64 + (im * 4 + j) * 8
    def vr(base, n): return f"v[{base}:{base+n-1}]"

    emit_gload, emit_unpack_and_ds_store, rodata_lines = emit_common_unpack_and_gload(
        e, bits, name, interior_s=32, mask_m0_s=36, mask_m1_s=37, mask_n0_s=38, mask_n1_s=39
    )

    e("// SPDX-License-Identifier: Apache-2.0")
    e(f"// {name} - generated by scripts/gen-rdna-hint-gfx1151-asm.py; do not edit.")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"')
    e(".text")
    e(f".globl {name}")
    e(".p2align 8")
    e(f".type {name},@function")
    e(f"{name}:")

    e("    v_mov_b32 v185, v0")
    e("    s_load_b256 s[4:11], s[0:1], 0x0")
    e("    s_load_b128 s[12:15], s[0:1], 0x20")
    e("    s_load_b128 s[16:19], s[0:1], 0x30")
    e("    s_load_b32 s20, s[0:1], 0x40")
    e("    s_waitcnt lgkmcnt(0)")

    e("    s_cmp_eq_u32 s16, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")
    e("    s_cmp_eq_u32 s17, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")
    e("    s_cmp_eq_u32 s18, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    s_add_u32 s21, s16, 127")
    e("    s_lshr_b32 s21, s21, 7")
    e("    s_add_u32 s22, s17, 127")
    e("    s_lshr_b32 s22, s22, 7")

    # M2N tile swizzle (2 M-tiles x all N-tiles -> L2/MALL reuse of A & contiguous y_out bands)
    e("    s_lshl_b32 s23, s22, 1")
    e("    s_mov_b32 s24, 0")
    e("    s_mov_b32 s25, s2")
    e(f".L_{name}_div_grp:")
    e("    s_cmp_lt_u32 s25, s23")
    e(f"    s_cbranch_scc1 .L_{name}_div_grp_done")
    e("    s_sub_u32 s25, s25, s23")
    e("    s_add_u32 s24, s24, 1")
    e(f"    s_branch .L_{name}_div_grp")
    e(f".L_{name}_div_grp_done:")
    e("    s_lshl_b32 s24, s24, 1")
    e("    s_sub_u32 s26, s21, s24")
    e("    s_min_u32 s26, s26, 2")
    e("    s_cmp_eq_u32 s26, 2")
    e(f"    s_cbranch_scc0 .L_{name}_m1")
    e("    s_lshr_b32 s28, s25, 1")
    e("    s_and_b32 s27, s25, 1")
    e("    s_add_u32 s27, s24, s27")
    e(f"    s_branch .L_{name}_rem_done")
    e(f".L_{name}_m1:")
    e("    s_mov_b32 s28, s25")
    e("    s_mov_b32 s27, s24")
    e(f".L_{name}_rem_done:")

    e("    s_lshl_b32 s27, s27, 7")
    e("    s_lshl_b32 s28, s28, 7")
    e("    s_cmp_ge_u32 s27, s16")
    e(f"    s_cbranch_scc1 .L_{name}_exit")
    e("    s_cmp_ge_u32 s28, s17")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    v_lshrrev_b32 v198, 5, v185")
    e("    v_readfirstlane_b32 s29, v198")
    e("    s_lshr_b32 s30, s29, 1")
    e("    s_lshl_b32 s30, s30, 5")
    e("    s_and_b32 s31, s29, 1")
    e("    s_lshl_b32 s31, s31, 6")

    # LDS read offsets (XOR-swizzled 64B rows -> 0 padding, 0 bank conflicts)
    e("    v_and_b32 v128, 15, v185")
    e("    v_add_nc_u32 v129, s30, v128")
    e("    v_bfe_u32 v130, v129, 1, 2")
    e("    v_lshlrev_b32 v131, 6, v129")
    for ks in range(4):
        e(f"    v_xor_b32 v132, {ks}, v130")
        e(f"    v_lshl_or_b32 v{186+ks}, v132, 4, v131")
    e("    v_add_nc_u32 v129, s31, v128")
    e("    v_bfe_u32 v130, v129, 1, 2")
    e("    v_lshlrev_b32 v131, 6, v129")
    for ks in range(4):
        e(f"    v_xor_b32 v132, {ks}, v130")
        e(f"    v_lshl_or_b32 v{190+ks}, v132, 4, v131")

    e("    v_lshrrev_b32 v129, 2, v185")
    e("    v_and_b32 v130, 3, v185")
    e("    v_bfe_u32 v131, v129, 1, 2")
    e("    v_xor_b32 v131, v130, v131")
    e("    v_lshlrev_b32 v132, 6, v129")
    e("    v_lshl_or_b32 v184, v131, 4, v132")

    # Interior check -> s32
    e("    s_add_u32 s32, s27, 128")
    e("    s_add_u32 s33, s28, 128")
    e("    s_cmp_le_u32 s32, s16")
    e("    s_cselect_b32 s32, 1, 0")
    e("    s_cmp_le_u32 s33, s17")
    e("    s_cselect_b32 s33, 1, 0")
    e("    s_and_b32 s32, s32, s33")

    e("    s_sub_u32 s34, s16, 1")
    e("    s_sub_u32 s35, s17, 1")
    e("    s_lshr_b32 s40, s18, 8")

    # xa0, xa1
    e("    v_lshlrev_b32 v133, 4, v130")
    for add64, dst_v, mask_s in [(False, 176, 36), (True, 178, 37)]:
        e("    v_add_nc_u32 v131, s27, v129")
        if add64:
            e("    v_add_nc_u32 v131, 64, v131")
        e(f"    v_cmp_lt_u32 s{mask_s}, v131, s16")
        e("    v_min_u32 v131, v131, s34")
        e(f"    v_mul_lo_u32 v{dst_v}, v131, s18")
        e(f"    v_mul_hi_u32 v{dst_v+1}, v131, s18")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, v{dst_v}, v133")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, 0, v{dst_v+1}, vcc_lo")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, s4, v{dst_v}")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, s5, v{dst_v+1}, vcc_lo")

    # wb0, wb1 (and wm0, wm1 for B<8)
    e(f"    s_mul_i32 s42, s40, {P['blk']}")
    if bits < 8:
        e(f"    s_mul_i32 s43, s40, {P['ms']}")
    if bits == 8:
        e("    v_lshlrev_b32 v133, 4, v130")
    elif bits == 4:
        e("    v_lshlrev_b32 v133, 3, v130")
    elif bits == 2:
        e("    v_lshlrev_b32 v133, 2, v130")

    for add64, dst_v, wm_v, mask_s in [(False, 180, 194, 38), (True, 182, 196, 39)]:
        e("    v_add_nc_u32 v131, s28, v129")
        if add64:
            e("    v_add_nc_u32 v131, 64, v131")
        e(f"    v_cmp_lt_u32 s{mask_s}, v131, s17")
        e("    v_min_u32 v131, v131, s35")
        e(f"    v_mul_lo_u32 v{dst_v}, v131, s42")
        e(f"    v_mul_hi_u32 v{dst_v+1}, v131, s42")
        if bits in (2, 4, 8):
            e(f"    v_add_co_u32 v{dst_v}, vcc_lo, v{dst_v}, v133")
            e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, 0, v{dst_v+1}, vcc_lo")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, s8, v{dst_v}")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, s9, v{dst_v+1}, vcc_lo")
        if bits < 8:
            e(f"    v_mul_lo_u32 v{wm_v}, v131, s43")
            e(f"    v_mul_hi_u32 v{wm_v+1}, v131, s43")
            if bits != 2:
                e(f"    v_add_co_u32 v{wm_v}, vcc_lo, v{wm_v}, v130")
                e(f"    v_add_co_ci_u32 v{wm_v+1}, vcc_lo, 0, v{wm_v+1}, vcc_lo")
            e(f"    v_add_co_u32 v{wm_v}, vcc_lo, s10, v{wm_v}")
            e(f"    v_add_co_ci_u32 v{wm_v+1}, vcc_lo, s11, v{wm_v+1}, vcc_lo")

    for r in range(0, 64, 2):
        e(f"    v_dual_mov_b32 v{r}, 0 :: v_dual_mov_b32 v{r+1}, 0")

    e("    s_mov_b32 s41, 0")

    def emit_wmma_stage(stage):
        ao0 = 0 if stage == 0 else 8192
        ao1 = 1024 if stage == 0 else 9216
        bo0 = 16384 if stage == 0 else 24576
        bo1 = 17408 if stage == 0 else 25600
        bo2 = 18432 if stage == 0 else 26624
        bo3 = 19456 if stage == 0 else 27648

        e(f"    ds_load_b128 v[128:131], v186 offset:{ao0}")
        e(f"    ds_load_b128 v[132:135], v186 offset:{ao1}")
        e(f"    ds_load_b128 v[144:147], v190 offset:{bo0}")
        e(f"    ds_load_b128 v[148:151], v190 offset:{bo1}")
        e(f"    ds_load_b128 v[152:155], v190 offset:{bo2}")
        e(f"    ds_load_b128 v[156:159], v190 offset:{bo3}")

        for ks in range(4):
            abuf = 128 if (ks % 2 == 0) else 136
            anxt = 136 if (ks % 2 == 0) else 128
            bbuf = 144 if (ks % 2 == 0) else 200
            bnxt = 200 if (ks % 2 == 0) else 144
            if ks < 3:
                e(f"    ds_load_b128 {vr(anxt, 4)}, v{186+ks+1} offset:{ao0}")
                e(f"    ds_load_b128 {vr(anxt+4, 4)}, v{186+ks+1} offset:{ao1}")
                e(f"    ds_load_b128 {vr(bnxt, 4)}, v{190+ks+1} offset:{bo0}")
                e(f"    ds_load_b128 {vr(bnxt+4, 4)}, v{190+ks+1} offset:{bo1}")
                e(f"    ds_load_b128 {vr(bnxt+8, 4)}, v{190+ks+1} offset:{bo2}")
                e(f"    ds_load_b128 {vr(bnxt+12, 4)}, v{190+ks+1} offset:{bo3}")
                e("    s_waitcnt lgkmcnt(6)")
            else:
                e("    s_waitcnt lgkmcnt(0)")
            a0r = vr(abuf, 4)
            a1r = vr(abuf + 4, 4)
            for im, ar in [(0, a0r), (1, a1r)]:
                for j in range(4):
                    br = vr(bbuf + j * 4, 4)
                    cr = vr(ci(im, j), 8)
                    e(f"    v_wmma_i32_16x16x16_iu8 {cr}, {ar}, {br}, {cr} neg_lo:[1,1,0]")

    # Prologue
    emit_gload(0)
    e("    s_waitcnt vmcnt(0)")
    emit_unpack_and_ds_store(0, 0, "pro")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")

    e(f".L_{name}_gloop:")
    for r in range(64, 128, 2):
        e(f"    v_dual_mov_b32 v{r}, 0 :: v_dual_mov_b32 v{r+1}, 0")

    for part in range(4):
        stage = part & 1
        nxt_stage = stage ^ 1
        if part < 3:
            emit_gload(part + 1)
            emit_wmma_stage(stage)
            e("    s_waitcnt vmcnt(0)")
            emit_unpack_and_ds_store(nxt_stage, part + 1, f"p{part}")
            e("    s_waitcnt lgkmcnt(0)")
            e("    s_barrier")
        else:
            e("    s_add_u32 s44, s41, 1")
            e("    s_cmp_lt_u32 s44, s40")
            e(f"    s_cbranch_scc0 .L_{name}_nopf3")
            for pv in [176, 178]:
                e(f"    v_add_co_u32 v{pv}, vcc_lo, 256, v{pv}")
                e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            for pv in [180, 182]:
                e(f"    v_add_co_u32 v{pv}, vcc_lo, {P['blk']}, v{pv}")
                e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            if bits < 8:
                for pv in [194, 196]:
                    e(f"    v_add_co_u32 v{pv}, vcc_lo, {P['ms']}, v{pv}")
                    e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            emit_gload(0)
            e(f".L_{name}_nopf3:")
            emit_wmma_stage(stage)

    # Fold B256F
    e("    s_mul_i32 s44, s41, s17")
    e("    s_mul_hi_u32 s45, s41, s17")
    e("    s_lshl_b64 s[44:45], s[44:45], 2")
    e("    s_add_u32 s44, s12, s44")
    e("    s_addc_u32 s45, s13, s45")
    e("    v_and_b32 v198, 15, v185")
    e("    v_add_nc_u32 v198, s31, v198")
    e("    v_add_nc_u32 v198, s28, v198")
    for j in range(4):
        e(f"    v_add_nc_u32 v199, {j*16}, v198")
        e("    v_cmp_lt_u32 vcc_lo, v199, s17")
        e(f"    s_mov_b32 s{46+j}, vcc_lo")
        e("    v_min_u32 v200, v199, s35")
        e("    v_lshlrev_b32 v200, 2, v200")
        e(f"    global_load_b32 v{128+j}, v200, s[44:45]")

    e("    v_lshrrev_b32 v198, 4, v185")
    e("    v_and_b32 v198, 1, v198")
    e("    v_add_nc_u32 v198, s30, v198")
    e("    v_add_nc_u32 v198, s27, v198")
    e("    s_lshl_b32 s50, s41, 2")
    e("    s_add_u32 s50, s6, s50")
    e("    s_addc_u32 s51, s7, 0")
    e("    s_lshl_b32 s52, s40, 2")
    for im in range(2):
        for r in range(8):
            off_r = im * 16 + r * 2
            dst_v = 132 + im * 8 + r
            e(f"    v_add_nc_u32 v199, {off_r}, v198")
            e("    v_min_u32 v200, v199, s34")
            e("    v_mul_lo_u32 v201, v200, s52")
            e("    v_mul_hi_u32 v202, v200, s52")
            e("    v_add_co_u32 v201, vcc_lo, s50, v201")
            e("    v_add_co_ci_u32 v202, vcc_lo, s51, v202, vcc_lo")
            e(f"    global_load_b32 v{dst_v}, v[201:202], off")

    e("    s_waitcnt vmcnt(0)")

    for j in range(4):
        e(f"    s_mov_b32 vcc_lo, s{46+j}")
        e(f"    v_cndmask_b32 v{128+j}, 0, v{128+j}, vcc_lo")

    for im in range(2):
        for r in range(8):
            xs_v = 132 + im * 8 + r
            for j in range(4):
                e(f"    v_mul_f32 v{148+j}, v{xs_v}, v{128+j}")
            for j in range(4):
                cv = ci(im, j) + r
                e(f"    v_cvt_f32_i32 v{152+j}, v{cv}")
            for j in range(4):
                av = acc(im, j) + r
                e(f"    v_fma_f32 v{av}, v{152+j}, v{148+j}, v{av}")

    e("    s_add_u32 s41, s41, 1")
    e("    s_cmp_lt_u32 s41, s40")
    e(f"    s_cbranch_scc0 .L_{name}_gdone")
    emit_unpack_and_ds_store(0, 0, "p3")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e(f"    s_branch .L_{name}_gloop")
    e(f".L_{name}_gdone:")

    # Epilogue
    e("    v_and_b32 v199, 15, v185")
    e("    v_add_nc_u32 v199, s31, v199")
    e("    v_add_nc_u32 v199, s28, v199")
    for j in range(4):
        e(f"    v_add_nc_u32 v200, {j*16}, v199")
        e("    v_cmp_lt_u32 vcc_lo, v200, s17")
        e(f"    s_mov_b32 s{46+j}, vcc_lo")
    e("    v_add_nc_u32 v199, s20, v199")
    e("    v_lshlrev_b32 v199, 2, v199")
    e("    s_lshl_b32 s52, s19, 2")
    e("    v_lshrrev_b32 v198, 4, v185")
    e("    v_and_b32 v198, 1, v198")
    e("    v_add_nc_u32 v198, s30, v198")
    e("    v_add_nc_u32 v198, s27, v198")

    for im in range(2):
        for r in range(8):
            off_r = im * 16 + r * 2
            e(f"    v_add_nc_u32 v200, {off_r}, v198")
            e("    v_cmp_lt_u32 s53, v200, s16")
            e("    v_mul_lo_u32 v201, v200, s52")
            e("    v_mul_hi_u32 v202, v200, s52")
            e("    v_add_co_u32 v201, vcc_lo, v201, v199")
            e("    v_add_co_ci_u32 v202, vcc_lo, 0, v202, vcc_lo")
            e("    v_add_co_u32 v201, vcc_lo, s14, v201")
            e("    v_add_co_ci_u32 v202, vcc_lo, s15, v202, vcc_lo")
            for j in range(4):
                e(f"    s_and_b32 s54, s53, s{46+j}")
                e("    s_and_saveexec_b32 s55, s54")
                e(f"    global_store_b32 v[201:202], v{acc(im,j)+r}, off offset:{j*64}")
                e("    s_mov_b32 exec_lo, s55")

    e(f".L_{name}_exit:")
    e("    s_endpgm")
    if rodata_lines:
        L.extend(rodata_lines)
    e(f".L_{name}_end:")
    e(f".size {name}, .L_{name}_end-{name}")
    e("")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {name}")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_kernarg_size 72")
    e("    .amdhsa_group_segment_fixed_size 32768")
    e("    .amdhsa_wavefront_size32 1")
    e("    .amdhsa_next_free_vgpr 216")
    e("    .amdhsa_next_free_sgpr 64")
    e("    .amdhsa_ieee_mode 0")
    e("    .amdhsa_dx10_clamp 0")
    e("    .amdhsa_float_denorm_mode_32 3")
    e("    .amdhsa_float_denorm_mode_16_64 3")
    e(".end_amdhsa_kernel")
    return name, "\n".join(L) + "\n"


def gen_moe_w256(bits, kind):
    if kind == "gu":
        name = f"qs_rdna_hint_moe_gu_wmma_b{bits}_i8_w256"
        gather_by_slot_tok, out_f16 = True, False
    elif kind == "dn":
        name = f"qs_rdna_hint_moe_dn_wmma_b{bits}_i8_w256"
        gather_by_slot_tok, out_f16 = False, False
    else:
        name = f"qs_rdna_hint_moe_dn_wmma_b{bits}_y16_w256"
        gather_by_slot_tok, out_f16 = False, True

    P = PARAMS[bits]
    L = []
    def e(s=""): L.append(s)
    def acc(im, j): return (im * 4 + j) * 8
    def ci(im, j): return 64 + (im * 4 + j) * 8
    def vr(base, n): return f"v[{base}:{base+n-1}]"

    emit_gload, emit_unpack_and_ds_store, rodata_lines = emit_common_unpack_and_gload(
        e, bits, name, interior_s=34, mask_m0_s=36, mask_m1_s=37, mask_n0_s=38, mask_n1_s=39
    )

    e("// SPDX-License-Identifier: Apache-2.0")
    e(f"// {name} - generated by scripts/gen-rdna-hint-gfx1151-asm.py; do not edit.")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"')
    e(".text")
    e(f".globl {name}")
    e(".p2align 8")
    e(f".type {name},@function")
    e(f"{name}:")

    e("    v_mov_b32 v185, v0")
    e("    s_load_b256 s[4:11], s[0:1], 0x0")
    e("    s_load_b256 s[12:19], s[0:1], 0x20")
    e("    s_load_b128 s[20:23], s[0:1], 0x40")
    e("    s_load_b32 s24, s[0:1], 0x50")
    e("    s_waitcnt lgkmcnt(0)")

    e("    s_add_u32 s25, s22, 127")
    e("    s_lshr_b32 s25, s25, 7")
    e("    s_cmp_eq_u32 s25, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")
    e("    s_cmp_eq_u32 s23, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    s_cmp_eq_u32 s25, 8")
    e(f"    s_cbranch_scc0 .L_{name}_chk16")
    e("    s_lshr_b32 s26, s2, 3")
    e("    s_and_b32 s27, s2, 7")
    e(f"    s_branch .L_{name}_div_done")
    e(f".L_{name}_chk16:")
    e("    s_cmp_eq_u32 s25, 16")
    e(f"    s_cbranch_scc0 .L_{name}_div_slow")
    e("    s_lshr_b32 s26, s2, 4")
    e("    s_and_b32 s27, s2, 15")
    e(f"    s_branch .L_{name}_div_done")
    e(f".L_{name}_div_slow:")
    e("    s_mov_b32 s26, 0")
    e("    s_mov_b32 s27, s2")
    e(f".L_{name}_div_lp:")
    e("    s_cmp_lt_u32 s27, s25")
    e(f"    s_cbranch_scc1 .L_{name}_div_done")
    e("    s_sub_u32 s27, s27, s25")
    e("    s_add_u32 s26, s26, 1")
    e(f"    s_branch .L_{name}_div_lp")
    e(f".L_{name}_div_done:")

    e("    s_load_b32 s28, s[14:15], 0x0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_cmp_ge_u32 s26, s28")
    e(f"    s_cbranch_scc1 .L_{name}_exit")
    e("    s_cmp_ge_u32 s26, s24")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    s_lshl_b32 s31, s26, 4")
    e("    s_load_b128 s[28:31], s[16:17], s31")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_cmp_eq_u32 s30, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    s_lshl_b32 s27, s27, 7")

    e("    s_lshr_b32 s40, s23, 8")
    e(f"    s_mul_i32 s42, s40, {P['blk']}")
    e("    s_mul_i32 s31, s28, s22")
    e("    s_mul_i32 s14, s31, s42")
    e("    s_mul_hi_u32 s15, s31, s42")
    e("    s_add_u32 s8, s8, s14")
    e("    s_addc_u32 s9, s9, s15")
    if bits < 8:
        e(f"    s_mul_i32 s43, s40, {P['ms']}")
        e("    s_mul_i32 s14, s31, s43")
        e("    s_mul_hi_u32 s15, s31, s43")
        e("    s_add_u32 s10, s10, s14")
        e("    s_addc_u32 s11, s11, s15")
    e("    s_mul_i32 s14, s31, s40")
    e("    s_mul_hi_u32 s15, s31, s40")
    e("    s_lshl_b64 s[14:15], s[14:15], 2")
    e("    s_add_u32 s12, s12, s14")
    e("    s_addc_u32 s13, s13, s15")

    e("    v_lshrrev_b32 v198, 5, v185")
    e("    v_readfirstlane_b32 s31, v198")
    e("    s_lshr_b32 s32, s31, 1")
    e("    s_lshl_b32 s32, s32, 5")
    e("    s_and_b32 s33, s31, 1")
    e("    s_lshl_b32 s33, s33, 6")

    e("    s_cmp_lt_u32 s32, s30")
    e("    s_cselect_b32 s60, 1, 0")
    e("    s_add_u32 s14, s27, s33")
    e("    s_cmp_lt_u32 s14, s22")
    e("    s_cselect_b32 s14, 1, 0")
    e("    s_and_b32 s60, s60, s14")

    e("    v_and_b32 v128, 15, v185")
    e("    v_add_nc_u32 v129, s32, v128")
    e("    v_bfe_u32 v130, v129, 1, 2")
    e("    v_lshlrev_b32 v131, 6, v129")
    for ks in range(4):
        e(f"    v_xor_b32 v132, {ks}, v130")
        e(f"    v_lshl_or_b32 v{186+ks}, v132, 4, v131")
    e("    v_add_nc_u32 v129, s33, v128")
    e("    v_bfe_u32 v130, v129, 1, 2")
    e("    v_lshlrev_b32 v131, 6, v129")
    for ks in range(4):
        e(f"    v_xor_b32 v132, {ks}, v130")
        e(f"    v_lshl_or_b32 v{190+ks}, v132, 4, v131")

    e("    v_lshrrev_b32 v129, 2, v185")
    e("    v_and_b32 v130, 3, v185")
    e("    v_bfe_u32 v131, v129, 1, 2")
    e("    v_xor_b32 v131, v130, v131")
    e("    v_lshlrev_b32 v132, 6, v129")
    e("    v_lshl_or_b32 v184, v131, 4, v132")

    e("    s_cmp_ge_u32 s30, 128")
    e("    s_cselect_b32 s34, 1, 0")
    e("    s_add_u32 s14, s27, 128")
    e("    s_cmp_le_u32 s14, s22")
    e("    s_cselect_b32 s14, 1, 0")
    e("    s_and_b32 s34, s34, s14")
    e("    s_sub_u32 s35, s22, 1")

    e("    v_lshlrev_b32 v133, 4, v130")
    for add64, dst_v, mask_s in [(False, 176, 36), (True, 178, 37)]:
        if add64:
            e("    v_add_nc_u32 v131, 64, v129")
        else:
            e("    v_mov_b32 v131, v129")
        e(f"    v_cmp_lt_u32 s{mask_s}, v131, s30")
        if gather_by_slot_tok:
            e("    v_add_nc_u32 v132, s29, v131")
            e("    v_lshlrev_b32 v132, 2, v132")
            e("    v_mov_b32 v134, 0")
            e(f"    s_and_saveexec_b32 s14, s{mask_s}")
            e("    global_load_b32 v134, v132, s[18:19]")
            e("    s_mov_b32 exec_lo, s14")
            e("    s_waitcnt vmcnt(0)")
        else:
            e("    v_add_nc_u32 v134, s29, v131")
            e(f"    s_mov_b32 vcc_lo, s{mask_s}")
            e("    v_cndmask_b32 v134, 0, v134, vcc_lo")
        e(f"    v_mul_lo_u32 v{dst_v}, v134, s23")
        e(f"    v_mul_hi_u32 v{dst_v+1}, v134, s23")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, v{dst_v}, v133")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, 0, v{dst_v+1}, vcc_lo")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, s4, v{dst_v}")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, s5, v{dst_v+1}, vcc_lo")

    if bits == 8:
        e("    v_lshlrev_b32 v133, 4, v130")
    elif bits == 4:
        e("    v_lshlrev_b32 v133, 3, v130")
    elif bits == 2:
        e("    v_lshlrev_b32 v133, 2, v130")

    for add64, dst_v, wm_v, mask_s in [(False, 180, 194, 38), (True, 182, 196, 39)]:
        e("    v_add_nc_u32 v131, s27, v129")
        if add64:
            e("    v_add_nc_u32 v131, 64, v131")
        e(f"    v_cmp_lt_u32 s{mask_s}, v131, s22")
        e("    v_min_u32 v131, v131, s35")
        e(f"    v_mul_lo_u32 v{dst_v}, v131, s42")
        e(f"    v_mul_hi_u32 v{dst_v+1}, v131, s42")
        if bits in (2, 4, 8):
            e(f"    v_add_co_u32 v{dst_v}, vcc_lo, v{dst_v}, v133")
            e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, 0, v{dst_v+1}, vcc_lo")
        e(f"    v_add_co_u32 v{dst_v}, vcc_lo, s8, v{dst_v}")
        e(f"    v_add_co_ci_u32 v{dst_v+1}, vcc_lo, s9, v{dst_v+1}, vcc_lo")
        if bits < 8:
            e(f"    v_mul_lo_u32 v{wm_v}, v131, s43")
            e(f"    v_mul_hi_u32 v{wm_v+1}, v131, s43")
            if bits != 2:
                e(f"    v_add_co_u32 v{wm_v}, vcc_lo, v{wm_v}, v130")
                e(f"    v_add_co_ci_u32 v{wm_v+1}, vcc_lo, 0, v{wm_v+1}, vcc_lo")
            e(f"    v_add_co_u32 v{wm_v}, vcc_lo, s10, v{wm_v}")
            e(f"    v_add_co_ci_u32 v{wm_v+1}, vcc_lo, s11, v{wm_v+1}, vcc_lo")

    for r in range(0, 64, 2):
        e(f"    v_dual_mov_b32 v{r}, 0 :: v_dual_mov_b32 v{r+1}, 0")

    e("    s_mov_b32 s41, 0")

    def emit_wmma_stage(stage, lbl_sfx):
        e("    s_cmp_eq_u32 s60, 0")
        e(f"    s_cbranch_scc1 .L_{name}_skipw_{lbl_sfx}")
        ao0 = 0 if stage == 0 else 8192
        ao1 = 1024 if stage == 0 else 9216
        bo0 = 16384 if stage == 0 else 24576
        bo1 = 17408 if stage == 0 else 25600
        bo2 = 18432 if stage == 0 else 26624
        bo3 = 19456 if stage == 0 else 27648

        e(f"    ds_load_b128 v[128:131], v186 offset:{ao0}")
        e(f"    ds_load_b128 v[132:135], v186 offset:{ao1}")
        e(f"    ds_load_b128 v[144:147], v190 offset:{bo0}")
        e(f"    ds_load_b128 v[148:151], v190 offset:{bo1}")
        e(f"    ds_load_b128 v[152:155], v190 offset:{bo2}")
        e(f"    ds_load_b128 v[156:159], v190 offset:{bo3}")

        for ks in range(4):
            abuf = 128 if (ks % 2 == 0) else 136
            anxt = 136 if (ks % 2 == 0) else 128
            bbuf = 144 if (ks % 2 == 0) else 200
            bnxt = 200 if (ks % 2 == 0) else 144
            if ks < 3:
                e(f"    ds_load_b128 {vr(anxt, 4)}, v{186+ks+1} offset:{ao0}")
                e(f"    ds_load_b128 {vr(anxt+4, 4)}, v{186+ks+1} offset:{ao1}")
                e(f"    ds_load_b128 {vr(bnxt, 4)}, v{190+ks+1} offset:{bo0}")
                e(f"    ds_load_b128 {vr(bnxt+4, 4)}, v{190+ks+1} offset:{bo1}")
                e(f"    ds_load_b128 {vr(bnxt+8, 4)}, v{190+ks+1} offset:{bo2}")
                e(f"    ds_load_b128 {vr(bnxt+12, 4)}, v{190+ks+1} offset:{bo3}")
                e("    s_waitcnt lgkmcnt(6)")
            else:
                e("    s_waitcnt lgkmcnt(0)")
            a0r = vr(abuf, 4)
            a1r = vr(abuf + 4, 4)
            for im, ar in [(0, a0r), (1, a1r)]:
                for j in range(4):
                    br = vr(bbuf + j * 4, 4)
                    cr = vr(ci(im, j), 8)
                    e(f"    v_wmma_i32_16x16x16_iu8 {cr}, {ar}, {br}, {cr} neg_lo:[1,1,0]")
        e(f".L_{name}_skipw_{lbl_sfx}:")

    emit_gload(0)
    e("    s_waitcnt vmcnt(0)")
    emit_unpack_and_ds_store(0, 0, "pro")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")

    e(f".L_{name}_gloop:")
    for r in range(64, 128, 2):
        e(f"    v_dual_mov_b32 v{r}, 0 :: v_dual_mov_b32 v{r+1}, 0")

    for part in range(4):
        stage = part & 1
        nxt_stage = stage ^ 1
        if part < 3:
            emit_gload(part + 1)
            emit_wmma_stage(stage, f"p{part}")
            e("    s_waitcnt vmcnt(0)")
            emit_unpack_and_ds_store(nxt_stage, part + 1, f"p{part}")
            e("    s_waitcnt lgkmcnt(0)")
            e("    s_barrier")
        else:
            e("    s_add_u32 s44, s41, 1")
            e("    s_cmp_lt_u32 s44, s40")
            e(f"    s_cbranch_scc0 .L_{name}_nopf3")
            for pv in [176, 178]:
                e(f"    v_add_co_u32 v{pv}, vcc_lo, 256, v{pv}")
                e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            for pv in [180, 182]:
                e(f"    v_add_co_u32 v{pv}, vcc_lo, {P['blk']}, v{pv}")
                e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            if bits < 8:
                for pv in [194, 196]:
                    e(f"    v_add_co_u32 v{pv}, vcc_lo, {P['ms']}, v{pv}")
                    e(f"    v_add_co_ci_u32 v{pv+1}, vcc_lo, 0, v{pv+1}, vcc_lo")
            emit_gload(0)
            e(f".L_{name}_nopf3:")
            emit_wmma_stage(stage, "p3")

    # Fold B256F
    e("    s_cmp_eq_u32 s60, 0")
    e(f"    s_cbranch_scc1 .L_{name}_skipf")

    e("    s_lshl_b32 s44, s41, 2")
    e("    s_add_u32 s44, s12, s44")
    e("    s_addc_u32 s45, s13, 0")
    e("    s_lshl_b32 s52, s40, 2")
    e("    v_and_b32 v198, 15, v185")
    e("    v_add_nc_u32 v198, s33, v198")
    e("    v_add_nc_u32 v198, s27, v198")
    for j in range(4):
        e(f"    v_add_nc_u32 v199, {j*16}, v198")
        e("    v_cmp_lt_u32 vcc_lo, v199, s22")
        e(f"    s_mov_b32 s{46+j}, vcc_lo")
        e("    v_min_u32 v200, v199, s35")
        e("    v_mul_lo_u32 v201, v200, s52")
        e("    v_mul_hi_u32 v202, v200, s52")
        e("    v_add_co_u32 v201, vcc_lo, s44, v201")
        e("    v_add_co_ci_u32 v202, vcc_lo, s45, v202, vcc_lo")
        e(f"    global_load_b32 v{128+j}, v[201:202], off")

    e("    v_lshrrev_b32 v198, 4, v185")
    e("    v_and_b32 v198, 1, v198")
    e("    v_add_nc_u32 v198, s32, v198")
    e("    s_lshl_b32 s50, s41, 2")
    e("    s_add_u32 s50, s6, s50")
    e("    s_addc_u32 s51, s7, 0")

    if gather_by_slot_tok:
        for im in range(2):
            for r in range(8):
                idx_r = im * 8 + r
                off_r = im * 16 + r * 2
                e(f"    v_add_nc_u32 v199, {off_r}, v198")
                e("    v_cmp_lt_u32 vcc_lo, v199, s30")
                e("    v_add_nc_u32 v148, s29, v199")
                e("    v_lshlrev_b32 v148, 2, v148")
                e(f"    v_mov_b32 v{200+idx_r}, 0")
                e("    s_and_saveexec_b32 s14, vcc_lo")
                e(f"    global_load_b32 v{200+idx_r}, v148, s[18:19]")
                e("    s_mov_b32 exec_lo, s14")
        e("    s_waitcnt vmcnt(0)")
        for im in range(2):
            for r in range(8):
                idx_r = im * 8 + r
                off_r = im * 16 + r * 2
                e(f"    v_add_nc_u32 v199, {off_r}, v198")
                e(f"    v_mul_lo_u32 v148, v{200+idx_r}, s52")
                e(f"    v_mul_hi_u32 v149, v{200+idx_r}, s52")
                e("    v_add_co_u32 v148, vcc_lo, s50, v148")
                e("    v_add_co_ci_u32 v149, vcc_lo, s51, v149, vcc_lo")
                e("    v_cmp_lt_u32 s15, v199, s30")
                e(f"    v_mov_b32 v{132+idx_r}, 0")
                e("    s_and_saveexec_b32 s14, s15")
                e(f"    global_load_b32 v{132+idx_r}, v[148:149], off")
                e("    s_mov_b32 exec_lo, s14")
    else:
        for im in range(2):
            for r in range(8):
                idx_r = im * 8 + r
                off_r = im * 16 + r * 2
                e(f"    v_add_nc_u32 v199, {off_r}, v198")
                e("    v_add_nc_u32 v148, s29, v199")
                e("    v_mul_lo_u32 v150, v148, s52")
                e("    v_mul_hi_u32 v151, v148, s52")
                e("    v_add_co_u32 v150, vcc_lo, s50, v150")
                e("    v_add_co_ci_u32 v151, vcc_lo, s51, v151, vcc_lo")
                e("    v_cmp_lt_u32 s15, v199, s30")
                e(f"    v_mov_b32 v{132+idx_r}, 0")
                e("    s_and_saveexec_b32 s14, s15")
                e(f"    global_load_b32 v{132+idx_r}, v[150:151], off")
                e("    s_mov_b32 exec_lo, s14")

    e("    s_waitcnt vmcnt(0)")
    for j in range(4):
        e(f"    s_mov_b32 vcc_lo, s{46+j}")
        e(f"    v_cndmask_b32 v{128+j}, 0, v{128+j}, vcc_lo")

    for im in range(2):
        for r in range(8):
            xs_v = 132 + im * 8 + r
            for j in range(4):
                e(f"    v_mul_f32 v{148+j}, v{xs_v}, v{128+j}")
            for j in range(4):
                cv = ci(im, j) + r
                e(f"    v_cvt_f32_i32 v{152+j}, v{cv}")
            for j in range(4):
                av = acc(im, j) + r
                e(f"    v_fma_f32 v{av}, v{152+j}, v{148+j}, v{av}")

    e(f"    s_branch .L_{name}_fold_done")
    e(f".L_{name}_skipf:")
    e("    s_waitcnt vmcnt(0)")
    e(f".L_{name}_fold_done:")

    e("    s_add_u32 s41, s41, 1")
    e("    s_cmp_lt_u32 s41, s40")
    e(f"    s_cbranch_scc0 .L_{name}_gdone")
    emit_unpack_and_ds_store(0, 0, "p3")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e(f"    s_branch .L_{name}_gloop")
    e(f".L_{name}_gdone:")

    # Epilogue
    e("    s_cmp_eq_u32 s60, 0")
    e(f"    s_cbranch_scc1 .L_{name}_exit")

    e("    v_and_b32 v199, 15, v185")
    e("    v_add_nc_u32 v199, s33, v199")
    e("    v_add_nc_u32 v199, s27, v199")
    for j in range(4):
        e(f"    v_add_nc_u32 v200, {j*16}, v199")
        e("    v_cmp_lt_u32 vcc_lo, v200, s22")
        e(f"    s_mov_b32 s{46+j}, vcc_lo")
    elem_shift = 1 if out_f16 else 2
    col_step_b = 32 if out_f16 else 64
    e(f"    v_lshlrev_b32 v199, {elem_shift}, v199")
    e(f"    s_lshl_b32 s52, s22, {elem_shift}")

    e("    v_lshrrev_b32 v198, 4, v185")
    e("    v_and_b32 v198, 1, v198")
    e("    v_add_nc_u32 v198, s32, v198")

    if not gather_by_slot_tok:
        for im in range(2):
            for r in range(8):
                idx_r = im * 8 + r
                off_r = im * 16 + r * 2
                e(f"    v_add_nc_u32 v200, {off_r}, v198")
                e("    v_cmp_lt_u32 s53, v200, s30")
                e("    v_add_nc_u32 v201, s29, v200")
                e("    v_lshlrev_b32 v201, 2, v201")
                e(f"    v_mov_b32 v{128+idx_r}, 0")
                e("    s_and_saveexec_b32 s55, s53")
                e(f"    global_load_b32 v{128+idx_r}, v201, s[18:19]")
                e("    s_mov_b32 exec_lo, s55")
        e("    s_waitcnt vmcnt(0)")

    for im in range(2):
        for r in range(8):
            idx_r = im * 8 + r
            off_r = im * 16 + r * 2
            e(f"    v_add_nc_u32 v200, {off_r}, v198")
            e("    v_cmp_lt_u32 s53, v200, s30")
            e("    v_add_nc_u32 v200, s29, v200")
            e("    v_mul_lo_u32 v201, v200, s52")
            e("    v_mul_hi_u32 v202, v200, s52")
            e("    v_add_co_u32 v201, vcc_lo, v201, v199")
            e("    v_add_co_ci_u32 v202, vcc_lo, 0, v202, vcc_lo")
            e("    v_add_co_u32 v201, vcc_lo, s20, v201")
            e("    v_add_co_ci_u32 v202, vcc_lo, s21, v202, vcc_lo")
            for j in range(4):
                av = acc(im, j) + r
                if out_f16 and not gather_by_slot_tok:
                    e(f"    v_fma_mixlo_f16 v203, v{av}, v{128+idx_r}, 0")
                    src_st, st_op = "v203", "global_store_b16"
                elif not gather_by_slot_tok:
                    e(f"    v_mul_f32 v{av}, v{av}, v{128+idx_r}")
                    src_st, st_op = f"v{av}", "global_store_b32"
                else:
                    src_st, st_op = f"v{av}", "global_store_b32"
                e(f"    s_and_b32 s54, s53, s{46+j}")
                e("    s_and_saveexec_b32 s55, s54")
                e(f"    {st_op} v[201:202], {src_st}, off offset:{j*col_step_b}")
                e("    s_mov_b32 exec_lo, s55")

    e(f".L_{name}_exit:")
    e("    s_endpgm")
    if rodata_lines:
        L.extend(rodata_lines)
    e(f".L_{name}_end:")
    e(f".size {name}, .L_{name}_end-{name}")
    e("")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {name}")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_kernarg_size 88")
    e("    .amdhsa_group_segment_fixed_size 32768")
    e("    .amdhsa_wavefront_size32 1")
    e("    .amdhsa_next_free_vgpr 216")
    e("    .amdhsa_next_free_sgpr 64")
    e("    .amdhsa_ieee_mode 0")
    e("    .amdhsa_dx10_clamp 0")
    e("    .amdhsa_float_denorm_mode_32 3")
    e("    .amdhsa_float_denorm_mode_16_64 3")
    e(".end_amdhsa_kernel")
    return name, "\n".join(L) + "\n"


def gen_pf_gdn_scan_h_hf_f32(root_dir):
    src_path = os.path.join(root_dir, "packages/groups/rdna_recurrent/kernels/gfx1151/pf_gdn_scan_h.s")
    lines = open(src_path, "r").read().splitlines()
    out = []
    i = 0
    n = len(lines)
    while i < n:
        l = lines[i].replace("pf_gdn_scan_h", "pf_gdn_scan_h_hf_f32")
        if l.strip() == "s_and_b32 s21, s2, 15":
            out.append("    s_lshr_b32 s21, s2, 1")
            i += 1
            continue
        l = l.replace("0x6000", "0xc000")
        if l.strip() == "s_lshr_b32 s31, s51, 1":
            out.append("    s_mov_b32 s31, s51")
            i += 1
            continue
        if l.strip() == "s_lshr_b32 s31, s22, 1":
            out.append("    s_mov_b32 s31, s22")
            i += 1
            continue
        m = re.match(r"^(\s*)global_load_b64 v\[(\d+):(\d+)\], v13, s\[32:33\]$", l)
        if m:
            ind, r2, r3 = m.group(1), int(m.group(2)), int(m.group(3))
            out.append(f"{ind}global_load_b128 v[{r2-2}:{r3}], v4, s[32:33]")
            i += 1
            continue
        m = re.match(r"^(\s*)global_load_u16 (v\d+), v14, s\[32:33\]$", l)
        if m:
            out.append(f"{m.group(1)}global_load_b32 {m.group(2)}, v2, s[32:33]")
            i += 1
            continue
        if "v_cvt_f32_f16_e64" in l:
            i += 1
            continue
        if re.match(r"^\s*v_lshrrev_b32_e32 v(65|67|69|71|73|75|77|79|81|83|85|87|89|91), 16, v(66|67|70|71|74|75|78|79|82|83|86|87|90|91)$", l):
            i += 1
            continue
        if l.strip() == "s_lshl_b32 s31, s2, 2":
            assert lines[i + 1].strip() == "s_add_u32 s31, s31, s29"
            while i < n and not lines[i].strip().startswith(".Lpf_gdn_scan_h_q8s158:"):
                i += 1
            assert i < n
            for k, vreg in enumerate([16, 17, 18, 19]):
                out.append(f"    s_add_u32 s51, s28, {k}")
                out.append("    s_cmp_lt_u32 s51, s27")
                out.append(f"    s_cbranch_scc0 .Lpf_gdn_scan_h_hf_f32_st{k}")
                out.append("    s_add_u32 s50, s26, s51")
                out.append("    s_lshl_b32 s30, s50, 14")
                out.append("    s_add_u32 s30, s30, s22")
                out.append("    s_add_u32 s52, s4, s30")
                out.append("    s_addc_u32 s53, s5, 0")
                out.append(f"    global_store_b32 v2, v{vreg}, s[52:53]")
                out.append(f".Lpf_gdn_scan_h_hf_f32_st{k}:")
            i += 1
            continue
        out.append(l)
        i += 1
    return "pf_gdn_scan_h_hf_f32", "\n".join(out) + "\n"


def write_or_check(path, content, check):
    data = content.encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    if check:
        if not os.path.exists(path) or open(path, "rb").read() != data:
            print(f"MISMATCH: {path}", file=sys.stderr)
            return False, sha
        return True, sha
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return True, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    ok = True
    shas = {}

    for bits in (2, 3, 4, 5, 6, 8):
        name, asm = gen_dense_w256(bits)
        rel = f"kernels/gfx1151/{name}.s"
        p = os.path.join(args.root, "packages/groups/rdna_matmul", rel)
        r1, sha = write_or_check(p, asm, args.check)
        r2, _ = write_or_check(p + ".unit", UNIT_CONTENT, args.check)
        ok = ok and r1 and r2
        shas[("rdna_matmul", rel)] = (name, sha)

    for bits in (2, 3, 4, 5, 6, 8):
        for kind in ("gu", "dn", "dn_y16"):
            name, asm = gen_moe_w256(bits, kind)
            rel = f"kernels/gfx1151/{name}.s"
            p = os.path.join(args.root, "packages/groups/rdna_moe", rel)
            r1, sha = write_or_check(p, asm, args.check)
            r2, _ = write_or_check(p + ".unit", UNIT_CONTENT, args.check)
            ok = ok and r1 and r2
            shas[("rdna_moe", rel)] = (name, sha)

    name, asm = gen_pf_gdn_scan_h_hf_f32(args.root)
    rel = f"kernels/gfx1151/{name}.s"
    p = os.path.join(args.root, "packages/groups/rdna_recurrent", rel)
    r1, sha = write_or_check(p, asm, args.check)
    r2, _ = write_or_check(p + ".unit", UNIT_CONTENT, args.check)
    ok = ok and r1 and r2
    shas[("rdna_recurrent", rel)] = (name, sha)

    if not ok:
        sys.exit(1)
    for (grp, rel), (name, sha) in sorted(shas.items()):
        print(f"{grp}\t{rel}\t{name}\t{sha}")


if __name__ == "__main__":
    main()
