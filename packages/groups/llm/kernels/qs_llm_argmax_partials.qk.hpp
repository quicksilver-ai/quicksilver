// SPDX-License-Identifier: Apache-2.0
// Portable C++14 `qs.llm` partial-argmax reduction kernel (`qs_llm_argmax_partials_f32`, #207).
// Compiles cleanly on Metal 3.2+, CUDA (NVRTC / Clang PTX), and AMDGPU COv6
// (gfx1151, gfx1201 Wave32/Wave64, gfx942 Wave64) via `qs_kernel.h` with zero backend-specific
// namespaces, zero external libcalls, and zero unused Metal attributes.
//
// Reduces `N` `(f32 val, u32 id)` partials per row `b = 0..B-1` into `(out_id[b], out_val[b])`.
// 1 threadgroup (256 threads) per row; wave-size-independent 8-step halving reduction in shared
// memory (3072 bytes). Zero sentinel IDs: `pid == 0xffffffffu` is fully valid.
//
// Total, associative, commutative order on `(f32 bits, u32 id)`
// (matches `qs.llm_ref.greedyArgmaxPartials`):
//   1. Non-NaN beats every NaN (NaN maps to ord = 0; -inf maps to 0x007fffff).
//   2. Higher IEEE-754 value wins (`-inf < negative < -0.0 == +0.0 < positive < +inf`),
//      with subnormals preserved bit-for-bit via integer ordering on `qs_f32_to_bits(x)`.
//   3. Value ties (including `-0.0` vs `+0.0`, and all-NaN rows) break to lowest `id`.
//   4. Same-`id` ties (`+0.0` vs `-0.0` or distinct NaN payloads with duplicate `id`) break to
//      lowest raw `u32` bit pattern (`+0.0` = `0x00000000` beats `-0.0` = `0x80000000`).
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Struct (mirrored by `packages/groups/llm/root.zig` with zero defaults)
// ---------------------------------------------------------------------------

struct QsArgmaxPartialsParams {
    qs_u32 B;
    qs_u32 N;
};
QS_STATIC_ASSERT(sizeof(QsArgmaxPartialsParams) == 8, "QsArgmaxPartialsParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsArgmaxPartialsParams, B) == 0, "QsArgmaxPartialsParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsArgmaxPartialsParams, N) == 4, "QsArgmaxPartialsParams.N offset");

QS_FUNC QS_FORCEINLINE qs_u32 qs_argmax_partials_ord(qs_u32 bits) {
    const qs_u32 mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
}

QS_FUNC QS_FORCEINLINE bool qs_argmax_partials_beats(
    qs_u32 ord_a,
    qs_u32 id_a,
    qs_u32 bits_a,
    qs_u32 ord_b,
    qs_u32 id_b,
    qs_u32 bits_b
) {
    if (ord_a != ord_b) return ord_a > ord_b;
    if (id_a != id_b) return id_a < id_b;
    return bits_a < bits_b;
}

// Launch contract: `tg_x = 256`, `grid_x = B` (threadgroups), `N >= 1`.
QS_KERNEL qs_llm_argmax_partials_f32(
    QS_BUF_IN(float, pval, 0),
    QS_BUF_IN(qs_u32, pid, 1),
    QS_BUF_OUT(qs_u32, out_id, 2),
    QS_BUF_OUT(float, out_val, 3),
    QS_PARAM(QsArgmaxPartialsParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.N == 0u) return;

    const qs_u64 row_off = (qs_u64)tgid * (qs_u64)p.N;
    QS_GLOBAL_CONST_PTR(float) row_val = pval + row_off;
    QS_GLOBAL_CONST_PTR(qs_u32) row_id = pid + row_off;

    QS_SHARED(qs_u32, tg_ord, 256);
    QS_SHARED(qs_u32, tg_id, 256);
    QS_SHARED(qs_u32, tg_bits, 256);

    const qs_u64 n64 = (qs_u64)p.N;
    if ((qs_u64)tid < n64) {
        qs_u32 best_bits = qs_f32_to_bits(row_val[tid]);
        qs_u32 best_ord = qs_argmax_partials_ord(best_bits);
        qs_u32 best_id = row_id[tid];
        for (qs_u64 i = (qs_u64)tid + 256u; i < n64; i += 256u) {
            const qs_u32 bits = qs_f32_to_bits(row_val[i]);
            const qs_u32 ord = qs_argmax_partials_ord(bits);
            const qs_u32 id = row_id[i];
            if (qs_argmax_partials_beats(ord, id, bits, best_ord, best_id, best_bits)) {
                best_ord = ord;
                best_id = id;
                best_bits = bits;
            }
        }
        tg_ord[tid] = best_ord;
        tg_id[tid] = best_id;
        tg_bits[tid] = best_bits;
    }
    QS_BARRIER_TG();

    for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && ((qs_u64)tid + (qs_u64)stride) < n64) {
            const qs_u32 o_ord = tg_ord[tid + stride];
            const qs_u32 o_id = tg_id[tid + stride];
            const qs_u32 o_bits = tg_bits[tid + stride];
            if (qs_argmax_partials_beats(o_ord, o_id, o_bits, tg_ord[tid], tg_id[tid], tg_bits[tid])) {
                tg_ord[tid] = o_ord;
                tg_id[tid] = o_id;
                tg_bits[tid] = o_bits;
            }
        }
        QS_BARRIER_TG();
    }

    if (tid == 0u) {
        out_id[tgid] = tg_id[0];
        out_val[tgid] = qs_bits_to_f32(tg_bits[0]);
    }
}
