#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Contains code adapted from ROCm/plasm (`arch/gfx1151/engines/qwen4ctx/pf_gemm/gen/pfgen.py`,
# `build_dense16`), Copyright (C) 2026 Advanced Micro Devices, Inc. (MIT License).
"""Reproducibly generate or verify all 28 Wave 1A ROCm/plasm 63fd4bb prefill GEMM & MoE `.s` files.

Covers:
  - 14 upstream `gfx1151` `c2048` / unchunked kernels from `ROCm/plasm` `63fd4bb` `pfgen.py`
    (with the 4 documented `GFX1151_SPEC` precise-FP `.amdhsa_*` lines inserted before `.end_amdhsa_kernel`).
  - 5 native `Q8_0` FP16 WMMA `gfx1151` `c2048` kernels (`pf_gemm_h16o_gdn_in_q8_c2048`,
    `pf_gemm_h16_qsa_in_q8_c2048`, `pf_gemm_h16_out_q8_c2048`, `pf_gemm_h16_shexp_gu_q8_c2048`,
    `pf_gemm_h16a_shexp_dn_q8_c2048`), generated from `build_dense16` with `d16_q8_0_decode`.
  - 3 upstream `gfx1201` `c512` INT8 WMMA kernels (`pf_gemm_i8_{router,ple,indexer}_c512`).
  - 6 upstream `gfx1151` `c2048` / unchunked MoE kernels (`pf_gemm_moe_hgu_{iq4xs,q4k,q5k}_c2048`,
    `pf_gemm_moe_hdn_{q5k,q6k}_y16_c2048`, `pf_gemm_moe_combine_h`).

Usage:
  python3 scripts/gen-rdna-plasm63-pf-wmma.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-pf-wmma.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"

PRECISE_FP_LINES = (
    "    .amdhsa_ieee_mode 0\n"
    "    .amdhsa_dx10_clamp 0\n"
    "    .amdhsa_float_denorm_mode_32 3\n"
    "    .amdhsa_float_denorm_mode_16_64 3\n"
)

UP_GFX1151_MATMUL = [
    "pf_gemm_h16o_gdn_in_c2048",
    "pf_gemm_h16_qsa_in_c2048",
    "pf_gemm_h16_out_c2048",
    "pf_gemm_h16_shexp_gu_c2048",
    "pf_gemm_h16a_shexp_dn_c2048",
    "pf_gemm_ba_c2048",
    "pf_gemm_hc_dn_c2048",
    "pf_gemm_hc_upmix_c2048",
    "pf_gemm_bf16_router_c2048",
    "pf_gemm_bf16_ple_c2048",
    "pf_gemm_bf16_indexer_c2048",
    "pf_gemm_i8_router_c2048",
    "pf_gemm_i8_ple_c2048",
    "pf_gemm_i8_indexer_c2048",
]

UP_GFX1201_MATMUL = [
    "pf_gemm_i8_router_c512",
    "pf_gemm_i8_ple_c512",
    "pf_gemm_i8_indexer_c512",
]

UP_GFX1151_MOE = [
    "pf_gemm_moe_hgu_iq4xs_c2048",
    "pf_gemm_moe_hgu_q4k_c2048",
    "pf_gemm_moe_hgu_q5k_c2048",
    "pf_gemm_moe_hdn_q5k_y16_c2048",
    "pf_gemm_moe_hdn_q6k_y16_c2048",
    "pf_gemm_moe_combine_h",
]

Q8_H16_CFGS = [
    {"name": "pf_gemm_h16o_gdn_in_q8_c2048",   "K": 2048, "TM": 8, "CMAX": 2048, "segs": [("Q8_0", 12288)], "out16": True},
    {"name": "pf_gemm_h16_qsa_in_q8_c2048",    "K": 2048, "TM": 8, "CMAX": 2048, "segs": [("Q8_0", 8192), ("Q8_0", 512), ("Q8_0", 512)]},
    {"name": "pf_gemm_h16_out_q8_c2048",       "K": 4096, "TM": 8, "CMAX": 2048, "segs": [("Q8_0", 2048)]},
    {"name": "pf_gemm_h16_shexp_gu_q8_c2048",  "K": 2048, "TM": 8, "CMAX": 2048, "segs": [("Q8_0", 512), ("Q8_0", 512)], "epi": "swiglu"},
    {"name": "pf_gemm_h16a_shexp_dn_q8_c2048", "K": 512,  "TM": 8, "CMAX": 2048, "segs": [("Q8_0", 2048)], "a16": True},
]


def add_precise_fp_gfx1151(asm_text: str) -> str:
    if ".amdhsa_ieee_mode" in asm_text:
        return asm_text
    if ".end_amdhsa_kernel" not in asm_text:
        raise ValueError("missing .end_amdhsa_kernel directive")
    return asm_text.replace(".end_amdhsa_kernel", PRECISE_FP_LINES + ".end_amdhsa_kernel", 1)


def d16_q8_0_decode(k, c, raw, T, store):
    """Q8_0 64-K chunk (two 34-B blocks = 68 B = 17 dwords, 4-byte aligned) -> 32 dwords of f16 pairs
    in sigma column order (`c0 c2 c1 c3`): exact signed i8 -> f16 via `(1024 + (q ^ 0x80)) - 1152`,
    then multiplied once in f16 by the block's f16 scale `d`."""
    DP, D, Dx, Ds, O = T, T + 1, T + 2, T + 3, T + 4
    for b in range(2):
        if b == 0:
            k("v_pack_b32_f16 v%d, v%d, v%d" % (DP, raw, raw))
        else:
            k("v_lshrrev_b32 v%d, 16, v%d" % (D, raw + 8))
            k("v_pack_b32_f16 v%d, v%d, v%d" % (DP, D, D))
        for m in range(8):
            if b == 0:
                k("v_alignbyte_b32 v%d, v%d, v%d, 2" % (D, raw + m + 1, raw + m))
                Dm = D
            else:
                Dm = raw + 9 + m
            k("v_xor_b32 v%d, s%d, v%d" % (Dx, c.m80, Dm))
            k("v_lshrrev_b32 v%d, 8, v%d" % (Ds, Dx))
            o0, o1 = O + 2 * m, O + 2 * m + 1
            k("v_and_or_b32 v%d, v%d, s%d, s%d" % (o0, Dx, c.m00FF, c.mag))
            k("v_and_or_b32 v%d, v%d, s%d, s%d" % (o1, Ds, c.m00FF, c.mag))
            k("v_pk_add_f16 v%d, v%d, s%d" % (o0, o0, c.m1152))
            k("v_pk_add_f16 v%d, v%d, s%d" % (o1, o1, c.m1152))
            k("v_pk_mul_f16 v%d, v%d, v%d" % (o0, o0, DP))
            k("v_pk_mul_f16 v%d, v%d, v%d" % (o1, o1, DP))
        for q in range(4):
            store(4 * b + q, O + 4 * q)


def build_dense16_q8(pfgen, cfg):
    """Exact copy of `pfgen.build_dense16` reading native `Q8_0` weights (68 B / 64-K chunk)."""
    name, K, segs, TM, CMAX = cfg["name"], cfg["K"], cfg["segs"], cfg["TM"], cfg["CMAX"]
    a16, swiglu = cfg.get("a16", False), cfg.get("epi") == "swiglu"
    assert all(f == "Q8_0" and n % 128 == 0 for f, n in segs) and K % 64 == 0
    assert not swiglu or (len(segs) == 2 and segs[0][1] == segs[1][1] == 512)
    BK, BN, BM = pfgen.M16_BK, 128, 16 * TM
    nK = K // BK
    nMG = (CMAX + BM - 1) // BM
    assert nMG & (nMG - 1) == 0
    tiles = [segs[0][1] // 64] if swiglu else [n // BN for _, n in segs]
    NT = sum(tiles)
    PB = 2 * BK + 16
    LB, LA = 0, 128 * PB
    LDS = (LA + BM * PB + 511) // 512 * 512
    assert LDS <= 65536 and BM <= pfgen.WG
    RB = pfgen.rowbytes("Q8_0", K)
    XROW = 2 * K if a16 else K // 32 * pfgen.Q8B
    XCH = 2 * BK if a16 else BK // 32 * pfgen.Q8B
    k = pfgen.Kern(name)
    k.lds = LDS
    o_X = k.karg("X", 8)
    o_C = k.karg("C", 4)
    k.karg("pad", 4)
    o_W, o_Y = [], []
    for i in range(len(segs)):
        o_W.append(k.karg("W%d" % i, 8))
        o_Y.append(k.karg("Y%d" % i, 8))
    sX = k.load_karg64(o_X)
    sC = k.load_karg32(o_C)
    sWk = [k.load_karg64(o) for o in o_W]
    sYk = [k.load_karg64(o) for o in o_Y]
    k("s_waitcnt lgkmcnt(0)")
    vl, v16, vh, sw, vt = pfgen.lane_setup(k)
    c = pfgen.m16_consts(k, "Q4_K")
    lend = k.new("end")
    sMg, sTile = k.sa(1, "mg"), k.sa(1, "tile")
    GM = min(cfg.get("gm") or pfgen.H16_GM, nMG)
    pfgen.wg_banded(k, sMg, sTile, nMG, NT, GM)
    k("s_mul_i32 s%d, s%d, %d" % (sMg, sMg, BM))
    k("s_cmp_ge_u32 s%d, s%d" % (sMg, sC))
    k("s_cbranch_scc1 %s" % lend)
    sR, sNT = k.sa(1, "R"), k.sa(1, "nT")
    k("s_sub_u32 s%d, s%d, s%d" % (sR, sC, sMg))
    k("s_min_u32 s%d, s%d, %d" % (sR, sR, BM))
    k("s_add_u32 s%d, s%d, 15" % (sNT, sR))
    k("s_lshr_b32 s%d, s%d, 4" % (sNT, sNT))
    sW, sY = k.sa(2, "W", align=2), k.sa(2, "Y", align=2)
    sN, sN0, sT = k.sa(1, "N"), k.sa(1, "n0"), k.sa(4, align=2)
    lseg = k.new("seg")
    t0 = 0
    if swiglu:
        sWu = k.sa(2, "Wu", align=2)
        k("s_lshl_b32 s%d, s%d, 6" % (sN0, sTile))
        k("s_mul_i32 s%d, s%d, %d" % (sT, sN0, RB))
        pfgen.s_add64(k, sW, sWk[0], "s%d" % sT)
        pfgen.s_add64(k, sWu, sWk[1], "s%d" % sT)
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sY, sY + 1, sYk[0], sYk[0] + 1))
        segs_sel = []
    else:
        segs_sel = list(enumerate(zip(segs, tiles)))
    for i, ((f, n), nt_) in segs_sel:
        lnext = k.new("segn")
        if i < len(segs) - 1:
            k("s_cmp_ge_u32 s%d, %d" % (sTile, t0 + nt_))
            k("s_cbranch_scc1 %s" % lnext)
        k("s_sub_u32 s%d, s%d, %d" % (sN0, sTile, t0))
        k("s_lshl_b32 s%d, s%d, 7" % (sN0, sN0))
        k("s_mul_i32 s%d, s%d, %d" % (sT, sN0, RB))
        pfgen.s_add64(k, sW, sWk[i], "s%d" % sT)
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sY, sY + 1, sYk[i], sYk[i] + 1))
        k("s_mov_b32 s%d, %d" % (sN, n))
        k("s_branch %s" % lseg)
        k.lab(lnext)
        t0 += nt_
    k.lab(lseg)

    vacc = k.va(TM * 2 * 8, "acc")
    vF = k.va(56, "frag")
    vBf, vAf = vF, vF + 32
    vWr = k.va(17, "wraw")
    vXr = k.va(XCH // 4, "xraw")
    vWo = k.va(1, "wo")
    vWa = k.va(2, "wa", align=2)
    vXo = k.va(1, "xo")
    vAst, vBst = k.va(1, "ast"), k.va(1, "bst")
    vBa = k.va(2)
    vAa = k.va(1)
    vtmp = k.va(2)
    sAm = k.sa(1, "amask")
    sXc = k.sa(2, align=2)

    if swiglu:
        k("v_and_b32 v%d, 63, v0" % vtmp)
        k("v_mul_u32_u24 v%d, %d, v%d" % (vWo, RB, vtmp))
    else:
        k("v_mul_u32_u24 v%d, %d, v0" % (vWo, RB))
    k("v_mul_u32_u24 v%d, %d, v0" % (vBst, PB))
    k("v_mul_u32_u24 v%d, %d, v0" % (vAst, PB))
    k("v_add_nc_u32 v%d, %d, v%d" % (vAst, LA, vAst))
    if swiglu:
        k("s_lshl_b32 s%d, s%d, 4" % (sT, sw))
        k("v_add_nc_u32 v%d, s%d, v%d" % (vtmp, sT, v16))
        k("v_mul_u32_u24 v%d, %d, v%d" % (vBa, PB, vtmp))
        k("v_add_nc_u32 v%d, %d, v%d" % (vBa + 1, 64 * PB, vBa))
    else:
        k("s_lshl_b32 s%d, s%d, 5" % (sT, sw))
        k("v_add_nc_u32 v%d, s%d, v%d" % (vtmp, sT, v16))
        k("v_mul_u32_u24 v%d, %d, v%d" % (vBa, PB, vtmp))
        k("v_add_nc_u32 v%d, %d, v%d" % (vBa + 1, 16 * PB, vBa))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vAa, PB, v16))
    k("v_add_nc_u32 v%d, %d, v%d" % (vAa, LA, vAa))
    k("s_lshl_b32 s%d, s%d, 4" % (sT, sNT))
    k("v_cmp_gt_u32_e64 s%d, s%d, v0" % (sAm, sT))
    k("s_sub_u32 s%d, s%d, 1" % (sT, sR))
    k("v_min_u32 v%d, s%d, v0" % (vtmp, sT))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vtmp, sMg, vtmp))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vXo, XROW, vtmp))

    def w_loads():
        A = "v[%d:%d], off" % (vWa, vWa + 1)
        for q in range(4):
            k("global_load_b128 v[%d:%d], %s offset:%d" % (vWr + 4 * q, vWr + 4 * q + 3, A, 16 * q))
        k("global_load_b32 v%d, %s offset:64" % (vWr + 16, A))

    def x_loads():
        k("s_and_saveexec_b32 s%d, s%d" % (sT + 1, sAm))
        for q in range(XCH // 16):
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:%d" % (vXr + 4 * q, vXr + 4 * q + 3, vXo, sXc, sXc + 1, 16 * q))
        k("s_mov_b32 exec_lo, -1")

    def a_fill():
        T = vF
        k("s_and_saveexec_b32 s%d, s%d" % (sT + 1, sAm))
        if a16:
            for q in range(8):
                k("ds_store_b128 v%d, v[%d:%d] offset:%d" % (vAst, vXr + 4 * q, vXr + 4 * q + 3, 16 * q))
            k("s_mov_b32 exec_lo, -1")
            return
        O = T + 4
        for blk in range(2):
            base = vXr + 10 * blk
            dp = T + blk
            k("v_cvt_f16_f32_e64 v%d, v%d" % (T + 2, base))
            k("v_pack_b32_f16 v%d, v%d, v%d" % (dp, T + 2, T + 2))
            for q in range(8):
                Q = base + 2 + q
                Dx, Ds = T + 36, T + 37
                k("v_xor_b32 v%d, s%d, v%d" % (Dx, c.m80, Q))
                k("v_lshrrev_b32 v%d, 8, v%d" % (Ds, Dx))
                o0, o1 = O + 16 * blk + 2 * q, O + 16 * blk + 2 * q + 1
                k("v_and_or_b32 v%d, v%d, s%d, s%d" % (o0, Dx, c.m00FF, c.mag))
                k("v_and_or_b32 v%d, v%d, s%d, s%d" % (o1, Ds, c.m00FF, c.mag))
                for o_ in (o0, o1):
                    k("v_pk_add_f16 v%d, v%d, s%d" % (o_, o_, c.m1152))
                    k("v_pk_mul_f16 v%d, v%d, v%d" % (o_, o_, dp))
        for q in range(8):
            k("ds_store_b128 v%d, v[%d:%d] offset:%d" % (vAst, O + 4 * q, O + 4 * q + 3, 16 * q))
        k("s_mov_b32 exec_lo, -1")

    def w_store(j, reg):
        k("ds_store_b128 v%d, v[%d:%d] offset:%d" % (vBst, reg, reg + 3, LB + 16 * j))

    if swiglu:
        k("v_mov_b32 v%d, s%d" % (vWa, sWu))
        k("v_mov_b32 v%d, s%d" % (vWa + 1, sWu + 1))
        k("v_cmp_gt_u32_e32 vcc_lo, 64, v0")
        k("v_cndmask_b32_e64 v%d, v%d, s%d, vcc_lo" % (vWa, vWa, sW))
        k("v_cndmask_b32_e64 v%d, v%d, s%d, vcc_lo" % (vWa + 1, vWa + 1, sW + 1))
        k("v_add_co_u32 v%d, vcc_lo, v%d, v%d" % (vWa, vWa, vWo))
        k("v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo" % (vWa + 1, vWa + 1))
    else:
        k("v_add_co_u32 v%d, vcc_lo, s%d, v%d" % (vWa, sW, vWo))
        k("v_add_co_ci_u32_e64 v%d, null, s%d, 0, vcc_lo" % (vWa + 1, sW + 1))
    k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sXc, sXc + 1, sX, sX + 1))
    w_loads()
    x_loads()
    for i in range(TM * 2 * 8):
        k("v_mov_b32 v%d, 0" % (vacc + i))
    sKc = k.sa(1, "kc")
    k("s_mov_b32 s%d, 0" % sKc)
    lk = k.new("kloop")
    lcomp_done = k.new("computed")
    k.lab(lk)
    k("s_waitcnt vmcnt(0)")
    d16_q8_0_decode(k, c, vWr, vF, w_store)
    a_fill()
    lnol = k.new("nol")
    k("s_add_u32 s%d, s%d, 1" % (sT + 2, sKc))
    k("s_cmp_ge_u32 s%d, %d" % (sT + 2, nK))
    k("s_cbranch_scc1 %s" % lnol)
    k("v_add_co_u32 v%d, vcc_lo, 68, v%d" % (vWa, vWa))
    k("v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo" % (vWa + 1, vWa + 1))
    pfgen.s_add64(k, sXc, sXc, XCH)
    w_loads()
    x_loads()
    k.lab(lnol)
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    vers = [k.new("nt%d_" % n) for n in range(1, TM + 1)]
    for n in range(1, TM):
        k("s_cmp_eq_u32 s%d, %d" % (sNT, n))
        k("s_cbranch_scc1 %s" % vers[n - 1])
    k("s_branch %s" % vers[TM - 1])
    for nt in range(1, TM + 1):
        k.lab(vers[nt - 1])
        pfgen.m16_compute(k, nt, vacc, vBf, vAf, vBa, vAa, PB)
        k("s_branch %s" % lcomp_done)
    k.lab(lcomp_done)
    k("s_barrier")
    k("s_add_u32 s%d, s%d, 1" % (sKc, sKc))
    k("s_cmp_lt_u32 s%d, %d" % (sKc, nK))
    k("s_cbranch_scc1 %s" % lk)

    if swiglu:
        sZ = k.sa(1, "zero")
        k("s_mov_b32 s%d, 0" % sZ)
        pfgen.m16_epi_gu(k, TM, vacc, v16, vh, sw, sR, sZ, sMg, sTile, sY, sT, vF, vtmp, LA, PB)
        k.lab(lend)
        k("s_endpgm")
        return k
    o16 = cfg.get("out16", False)
    eb = 2 if o16 else 4
    vo, vh16 = vF, vF + 1
    sYr = k.sa(2, align=2)
    sLd = k.sa(1, "ld")
    k("s_lshl_b32 s%d, s%d, %d" % (sLd, sN, eb.bit_length() - 1))
    k("s_mul_i32 s%d, s%d, s%d" % (sT, sMg, sLd))
    pfgen.s_add64(k, sYr, sY, "s%d" % sT)
    k("s_lshl_b32 s%d, s%d, 5" % (sT, sw))
    k("s_add_u32 s%d, s%d, s%d" % (sT, sT, sN0))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vo, sT, v16))
    k("v_lshlrev_b32 v%d, %d, v%d" % (vo, eb.bit_length() - 1, vo))
    k("v_mad_u32_u24 v%d, s%d, v%d, v%d" % (vo, sLd, vh, vo))
    for tm in range(TM):
        ltm = k.new("st_tm")
        k("s_cmp_le_u32 s%d, %d" % (sR, 16 * tm))
        k("s_cbranch_scc1 %s" % ltm)
        for v in range(8):
            r0 = 16 * tm + 2 * v
            lskip = k.new("st_v")
            k("s_sub_i32 s%d, s%d, %d" % (sT, sR, r0))
            k("s_cmp_lt_i32 s%d, 1" % sT)
            k("s_cbranch_scc1 %s" % lskip)
            k("s_cmp_eq_u32 s%d, 1" % sT)
            k("s_cselect_b32 exec_lo, 0xffff, -1")
            k("s_mul_i32 s%d, s%d, %d" % (sT + 1, sLd, r0))
            k("s_add_u32 s%d, s%d, s%d" % (sT + 2, sYr, sT + 1))
            k("s_addc_u32 s%d, s%d, 0" % (sT + 3, sYr + 1))
            for cc in range(2):
                acc = vacc + (tm * 2 + cc) * 8
                if o16:
                    pfgen.f16_sat(k, vh16, acc + v)
                    k("v_cvt_f16_f32_e64 v%d, v%d" % (vh16, vh16))
                    k("global_store_b16 v%d, v%d, s[%d:%d] offset:%d" % (vo, vh16, sT + 2, sT + 3, 32 * cc))
                else:
                    k("global_store_b32 v%d, v%d, s[%d:%d] offset:%d" % (vo, acc + v, sT + 2, sT + 3, 64 * cc))
            k("s_mov_b32 exec_lo, -1")
            k.lab(lskip)
        k.lab(ltm)
    k.lab(lend)
    k("s_endpgm")
    return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plasm-dir", type=Path, required=True, help="Path to ROCm/plasm checkout at " + PIN_SHA)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify byte-for-byte identity against committed .s files")
    mode.add_argument("--write", action="store_true", help="Write generated .s files into packages/groups/rdna_{matmul,moe}")
    args = ap.parse_args()

    head = subprocess.check_output(["git", "-C", str(args.plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        print(f"ERROR: plasm-dir HEAD is {head}, expected pinned {PIN_SHA}", file=sys.stderr)
        return 1

    q4ctx = args.plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    sys.path.insert(0, str(q4ctx / "pf_gemm/gen"))
    sys.path.insert(0, str(q4ctx))
    import pfgen  # noqa: E402

    outputs: dict[Path, bytes] = {}
    mm_dir = args.repo / "packages/groups/rdna_matmul"
    moe_dir = args.repo / "packages/groups/rdna_moe"

    with tempfile.TemporaryDirectory() as td11, tempfile.TemporaryDirectory() as td12:
        pfgen.generate(td11, (2048,), arch="gfx1151")
        for name in UP_GFX1151_MATMUL:
            txt = add_precise_fp_gfx1151((Path(td11) / f"{name}.s").read_text())
            outputs[mm_dir / f"kernels/gfx1151/{name}.s"] = txt.encode("utf-8")
        for name in UP_GFX1151_MOE:
            txt = add_precise_fp_gfx1151((Path(td11) / f"{name}.s").read_text())
            outputs[moe_dir / f"kernels/gfx1151/{name}.s"] = txt.encode("utf-8")

        pfgen.TARGET_ARCH = "gfx1151"
        for cfg in Q8_H16_CFGS:
            kern = build_dense16_q8(pfgen, cfg)
            txt = add_precise_fp_gfx1151(kern.text(lds_static=kern.lds))
            outputs[mm_dir / f"kernels/gfx1151/{cfg['name']}.s"] = txt.encode("utf-8")

        pfgen.generate(td12, (512,), arch="gfx1201")
        for name in UP_GFX1201_MATMUL:
            txt = (Path(td12) / f"{name}.s").read_text()
            outputs[mm_dir / f"kernels/gfx1201/{name}.s"] = txt.encode("utf-8")

    mismatches = 0
    for path, expected in sorted(outputs.items()):
        rel = path.relative_to(args.repo)
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
            print(f"WROTE {rel} ({hashlib.sha256(expected).hexdigest()[:16]})")
        else:
            if not path.exists():
                print(f"MISSING: {rel}", file=sys.stderr)
                mismatches += 1
                continue
            actual = path.read_bytes()
            if actual != expected:
                print(
                    f"DIFF: {rel} actual={hashlib.sha256(actual).hexdigest()[:16]} "
                    f"expected={hashlib.sha256(expected).hexdigest()[:16]}",
                    file=sys.stderr,
                )
                mismatches += 1
            else:
                print(f"OK    {rel} ({hashlib.sha256(actual).hexdigest()[:16]})")

    if args.check:
        if mismatches:
            print(f"FAIL: {mismatches}/{len(outputs)} files differed", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 1A .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
