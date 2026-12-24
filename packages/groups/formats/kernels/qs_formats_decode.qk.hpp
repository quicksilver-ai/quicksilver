// SPDX-License-Identifier: Apache-2.0
// Portable C++14 quickformats BF16 decode kernels for formats with no prior GPU kernel.
// Compiles from one source to Metal MSL, CUDA PTX (sm_86/sm_121), NVRTC, and AMDGPU COv6 (gfx1151/gfx1201)
// with zero external libcalls, zero unused Metal system-value attributes, and zero register spills.
//
// Formats covered (all NEW, bit-exact with packages/quickformats CPU reference codecs):
//   - OCP FP8 E5M2 -> BF16 (vec4 elements/thread + scalar tail, plus prologue loader hook)
//   - GGUF Q4_0    -> BF16 (16 threads/32-weight block, 2 nibbles/thread, single read per byte)
//   - GGUF Q8_0    -> BF16 (8 threads/32-weight block, 4 weights/thread, packed BF16 stores)
//   - GGUF Q4_K    -> BF16 (1 warp/256-weight super-block, 8 weights/thread, aligned 32-bit header loads)
#include "qs_kernel.h"

#if defined(__METAL_VERSION__)
#define QS_FMT_GRID1_ATTRS , uint qs_fmt_gid1 [[thread_position_in_grid]]
#define QS_FMT_GRID1_IDX() (qs_fmt_gid1)
#define QS_FMT_TG1_LANE_ATTRS \
    , uint qs_fmt_tgid1 [[threadgroup_position_in_grid]] \
    , uint qs_fmt_lane1 [[thread_index_in_simdgroup]]
#define QS_FMT_TG1_IDX()   (qs_fmt_tgid1)
#define QS_FMT_LANE1_IDX() (qs_fmt_lane1)
#else
#define QS_FMT_GRID1_ATTRS
#define QS_FMT_GRID1_IDX() (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_FMT_TG1_LANE_ATTRS
#define QS_FMT_TG1_IDX()   (QS_BLOCK_IDX_X())
#define QS_FMT_LANE1_IDX() (QS_LANE_ID())
#endif

// Minimal ABI parameter blocks (zero dead fields).
struct QsFp8E5M2DecodeParams {
    qs_u32 num_elems;
    qs_u32 group_size;
};
QS_STATIC_ASSERT(sizeof(QsFp8E5M2DecodeParams) == 8, "QsFp8E5M2DecodeParams size");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFp8E5M2DecodeParams, num_elems) == 0, "QsFp8E5M2DecodeParams.num_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFp8E5M2DecodeParams, group_size) == 4, "QsFp8E5M2DecodeParams.group_size offset");

struct QsGgufDecodeParams {
    qs_u32 num_elems;
};
QS_STATIC_ASSERT(sizeof(QsGgufDecodeParams) == 4, "QsGgufDecodeParams size");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGgufDecodeParams, num_elems) == 0, "QsGgufDecodeParams.num_elems offset");

QS_FUNC QS_FORCEINLINE qs_u32 qs_fmt_pack_bf16x2(qs_bf16 lo, qs_bf16 hi) {
    return ((qs_u32)lo.bits) | (((qs_u32)hi.bits) << 16u);
}

// ── Prologue Loader Hook for fusion composition (single-owner E5M2 decoder lives in qs_kernel.h) ──

struct QsFmtFp8E5M2Loader {
    struct Params {
        QS_GLOBAL_CONST_PTR(qs_u8) raw;
        QS_GLOBAL_CONST_PTR(float) scales;
        qs_u32 group_size;
    };
    static QS_DEVICE QS_FORCEINLINE float load(qs_u32 idx, QS_CONST_REF(Params) p) {
        const float v = qs_fmt_fp8_e5m2_to_f32(p.raw[idx]);
        return v * p.scales[idx / p.group_size];
    }
};

// ── 1. OCP FP8 E5M2 -> BF16 (4 elements per thread, 32-bit packed load + 2x 32-bit packed stores) ──
// Preconditions: group_size > 0; raw and out buffer bindings are 4-byte aligned on the vec4 path.
QS_KERNEL qs_fmt_decode_fp8_e5m2_bf16(
    QS_BUF_IN(qs_u8, raw, 0),
    QS_BUF_IN(float, scales, 1),
    QS_BUF_OUT(qs_bf16, out, 2),
    QS_PARAM(QsFp8E5M2DecodeParams, p, 3)
    QS_FMT_GRID1_ATTRS
) {
    if (p.group_size == 0u) return;
    const qs_u32 tid = QS_FMT_GRID1_IDX();
    const qs_u32 base = tid << 2u;
    if (base >= p.num_elems) return;

    const qs_u32 gs = p.group_size;
    const qs_u32 in_grp = base % gs;
    if (base + 4u <= p.num_elems && in_grp + 4u <= gs) {
        const qs_u32 raw4 = ((QS_GLOBAL_CONST_PTR(qs_u32))raw)[tid];
        const float sc = scales[base / gs];
        const qs_bf16 b0 = qs_f32_to_bf16_rne(qs_fmt_fp8_e5m2_to_f32((qs_u8)(raw4 & 0xFFu)) * sc);
        const qs_bf16 b1 = qs_f32_to_bf16_rne(qs_fmt_fp8_e5m2_to_f32((qs_u8)((raw4 >> 8u) & 0xFFu)) * sc);
        const qs_bf16 b2 = qs_f32_to_bf16_rne(qs_fmt_fp8_e5m2_to_f32((qs_u8)((raw4 >> 16u) & 0xFFu)) * sc);
        const qs_bf16 b3 = qs_f32_to_bf16_rne(qs_fmt_fp8_e5m2_to_f32((qs_u8)((raw4 >> 24u) & 0xFFu)) * sc);
        QS_GLOBAL_PTR(qs_u32) out2 = (QS_GLOBAL_PTR(qs_u32))out;
        out2[tid * 2u + 0u] = qs_fmt_pack_bf16x2(b0, b1);
        out2[tid * 2u + 1u] = qs_fmt_pack_bf16x2(b2, b3);
        return;
    }

    QsFmtFp8E5M2Loader::Params lp;
    lp.raw = raw;
    lp.scales = scales;
    lp.group_size = gs;
    const qs_u32 limit = (base + 4u <= p.num_elems) ? (base + 4u) : p.num_elems;
    for (qs_u32 idx = base; idx < limit; ++idx) {
        out[idx] = qs_f32_to_bf16_rne(QsFmtFp8E5M2Loader::load(idx, lp));
    }
}

// ── 2. GGUF Q4_0 (18-byte blocks: f16 d + 16B split-half nibbles) -> BF16 ──
// 16 threads per 32-weight block (2 nibbles/thread): reads d once and each nibble byte once.
// Preconditions: num_elems % 32 == 0.
QS_KERNEL qs_fmt_decode_gguf_q4_0_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsGgufDecodeParams, p, 2)
    QS_FMT_GRID1_ATTRS
) {
    const qs_u32 tid = QS_FMT_GRID1_IDX();
    const qs_u32 blk = tid >> 4u;
    const qs_u32 t = tid & 15u;
    const qs_u32 base = blk << 5u;
    if (base >= p.num_elems) return;

    const qs_u64 boff = (qs_u64)blk * (qs_u64)QS_BLOCK_BYTES_GGUF_Q4_0;
    const float d = qs_gguf_q4_0_read_scale(&blocks[boff]);
    const QsGgufQ40Pair pair = qs_gguf_q4_0_decode_pair(blocks[boff + 2u + t], d);
    out[base + t] = qs_f32_to_bf16_rne(pair.lo);
    out[base + t + 16u] = qs_f32_to_bf16_rne(pair.hi);
}

// ── 3. GGUF Q8_0 (34-byte blocks: f16 d + 32B i8) -> BF16 ──
// 8 threads per 32-weight block (4 weights/thread): reads d once, 2x 16-bit aligned loads, 2x 32-bit packed stores.
// Preconditions: num_elems % 32 == 0; out buffer binding is 4-byte aligned.
QS_KERNEL qs_fmt_decode_gguf_q8_0_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsGgufDecodeParams, p, 2)
    QS_FMT_GRID1_ATTRS
) {
    const qs_u32 tid = QS_FMT_GRID1_IDX();
    const qs_u32 blk = tid >> 3u;
    const qs_u32 t = tid & 7u;
    const qs_u32 base = blk << 5u;
    if (base >= p.num_elems) return;

    const qs_u64 boff = (qs_u64)blk * (qs_u64)QS_BLOCK_BYTES_GGUF_Q8_0;
    const float d = qs_gguf_q8_0_read_scale(&blocks[boff]);

    const qs_u64 qoff = boff + 2u + (qs_u64)(t << 2u);
    const qs_u16 p01 = qs_fmt_read_u16_le(&blocks[qoff]);
    const qs_u16 p23 = qs_fmt_read_u16_le(&blocks[qoff + 2u]);
    const qs_i8 q0 = (qs_i8)(p01 & 0xFFu);
    const qs_i8 q1 = (qs_i8)(p01 >> 8u);
    const qs_i8 q2 = (qs_i8)(p23 & 0xFFu);
    const qs_i8 q3 = (qs_i8)(p23 >> 8u);

    const qs_bf16 b0 = qs_f32_to_bf16_rne(qs_gguf_q8_0_decode_val(q0, d));
    const qs_bf16 b1 = qs_f32_to_bf16_rne(qs_gguf_q8_0_decode_val(q1, d));
    const qs_bf16 b2 = qs_f32_to_bf16_rne(qs_gguf_q8_0_decode_val(q2, d));
    const qs_bf16 b3 = qs_f32_to_bf16_rne(qs_gguf_q8_0_decode_val(q3, d));

    QS_GLOBAL_PTR(qs_u32) out2 = (QS_GLOBAL_PTR(qs_u32))out;
    const qs_u32 out_pair = (base + (t << 2u)) >> 1u;
    out2[out_pair + 0u] = qs_fmt_pack_bf16x2(b0, b1);
    out2[out_pair + 1u] = qs_fmt_pack_bf16x2(b2, b3);
}

// ── 4. GGUF Q4_K (144-byte super-blocks: 256 weights = 8 sub-blocks of 32) -> BF16 ──
// 1 warp (32 lanes) per 256-weight super-block (8 weights/lane across 4 chunks of 64):
// 16-byte aligned super-block reads d/dmin + 12B scales via 4 aligned 32-bit loads once,
// reads each nibble byte once for both low & high sub-blocks with zero warp divergence.
// Preconditions: num_elems % 256 == 0; blocks buffer binding is 4-byte aligned.
QS_KERNEL qs_fmt_decode_gguf_q4_k_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsGgufDecodeParams, p, 2)
    QS_FMT_TG1_LANE_ATTRS
) {
    const qs_u32 sb = QS_FMT_TG1_IDX();
    const qs_u32 lane = QS_FMT_LANE1_IDX();
    const qs_u32 base = sb << 8u;
    if (base >= p.num_elems) return;

    const qs_u64 boff = (qs_u64)sb * (qs_u64)QS_BLOCK_BYTES_GGUF_Q4_K;
    const QsGgufQ4KHeader h = qs_gguf_q4_k_read_header(&blocks[boff]);

    QS_GLOBAL_CONST_PTR(qs_u8) qs_ptr = &blocks[boff + 16u];

    // Chunk 0 (sub-blocks 0, 1) and Chunk 1 (sub-blocks 2, 3)
    for (qs_u32 c = 0u; c < 2u; ++c) {
        const QsGgufQ4KChunkScales sm = qs_gguf_q4_k_chunk_scales_lo(h, c);
        const QsGgufQ4KPair pair = qs_gguf_q4_k_decode_pair(qs_ptr[c * 32u + lane], sm);
        out[base + c * 64u + lane] = qs_f32_to_bf16_rne(pair.lo);
        out[base + c * 64u + 32u + lane] = qs_f32_to_bf16_rne(pair.hi);
    }

    // Chunk 2 (sub-blocks 4, 5) and Chunk 3 (sub-blocks 6, 7)
    for (qs_u32 c = 0u; c < 2u; ++c) {
        const QsGgufQ4KChunkScales sm = qs_gguf_q4_k_chunk_scales_hi(h, c);
        const qs_u32 chunk = c + 2u;
        const QsGgufQ4KPair pair = qs_gguf_q4_k_decode_pair(qs_ptr[chunk * 32u + lane], sm);
        out[base + chunk * 64u + lane] = qs_f32_to_bf16_rne(pair.lo);
        out[base + chunk * 64u + 32u + lane] = qs_f32_to_bf16_rne(pair.hi);
    }
}
