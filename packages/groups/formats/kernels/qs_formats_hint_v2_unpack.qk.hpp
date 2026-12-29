// SPDX-License-Identifier: Apache-2.0
// Portable C++14 HINT2–HINT6 v2 (`b256-plane`) -> signed INT8 (`I8-H256-B256F`) unpack kernels.
//
// Compiles freestanding on AMDGPU COv6 (`gfx1151`, `gfx1201`), Metal 3.2+, and CUDA/NVPTX with
// zero external libcalls and zero stack spills.
//
// Launch geometry:
//   - `tg_x = 128` (8 blocks of 256 weights per threadgroup: 16 threads/block, 16 weights/thread)
//   - `grid_x = ceil(num_blocks / 8)`
//
// AMDGPU compile requirement (enforced by descriptor validator):
//   - Must compile with `-fdenormal-fp-math=ieee` so every kernel descriptor carries
//     `.amdhsa_float_denorm_mode_16_64 3` (subnormal IEEE f16 preservation for HINT3–HINT6).

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

namespace {

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void hint_v2_unpack_body(
    QS_GLOBAL_CONST_PTR(qs_u8) packed_codes,
    QS_GLOBAL_CONST_PTR(qs_u8) packed_mscales,
    QS_GLOBAL_PTR(qs_u32) out_i8_u32,
    qs_u32 num_blocks,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 blk = tgid * 8u + (tid >> 4u);
    if (blk >= num_blocks) return;
    const qs_u32 sub = tid & 15u;

    const qs_u64 code_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kBlockBytes;
    const qs_u64 ms_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kMscalesBytes;

    qs_u32 packed4[4];
    qs_hint_v2::unpack16_i8<Bits>(packed_codes + code_off, packed_mscales + ms_off, sub, packed4);

    // 256 int8s = 64 u32s per block; each sub-group of 16 weights = 4 u32s.
    const qs_u64 dst_base = (qs_u64)blk * 64ull + (qs_u64)sub * 4ull;
    out_i8_u32[dst_base + 0u] = packed4[0];
    out_i8_u32[dst_base + 1u] = packed4[1];
    out_i8_u32[dst_base + 2u] = packed4[2];
    out_i8_u32[dst_base + 3u] = packed4[3];
}

} // namespace

QS_KERNEL qs_fmt_hint_v2_unpack_b2_i8(
    QS_BUF_IN(qs_u8, packed_codes, 0),
    QS_BUF_IN(qs_u8, packed_mscales, 1),
    QS_BUF_OUT(qs_u32, out_i8_u32, 2),
    QS_PARAM(QsHintV2UnpackParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    hint_v2_unpack_body<2u>(packed_codes, packed_mscales, out_i8_u32, p.num_blocks, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_fmt_hint_v2_unpack_b3_i8(
    QS_BUF_IN(qs_u8, packed_codes, 0),
    QS_BUF_IN(qs_u8, packed_mscales, 1),
    QS_BUF_OUT(qs_u32, out_i8_u32, 2),
    QS_PARAM(QsHintV2UnpackParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    hint_v2_unpack_body<3u>(packed_codes, packed_mscales, out_i8_u32, p.num_blocks, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_fmt_hint_v2_unpack_b4_i8(
    QS_BUF_IN(qs_u8, packed_codes, 0),
    QS_BUF_IN(qs_u8, packed_mscales, 1),
    QS_BUF_OUT(qs_u32, out_i8_u32, 2),
    QS_PARAM(QsHintV2UnpackParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    hint_v2_unpack_body<4u>(packed_codes, packed_mscales, out_i8_u32, p.num_blocks, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_fmt_hint_v2_unpack_b5_i8(
    QS_BUF_IN(qs_u8, packed_codes, 0),
    QS_BUF_IN(qs_u8, packed_mscales, 1),
    QS_BUF_OUT(qs_u32, out_i8_u32, 2),
    QS_PARAM(QsHintV2UnpackParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    hint_v2_unpack_body<5u>(packed_codes, packed_mscales, out_i8_u32, p.num_blocks, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_fmt_hint_v2_unpack_b6_i8(
    QS_BUF_IN(qs_u8, packed_codes, 0),
    QS_BUF_IN(qs_u8, packed_mscales, 1),
    QS_BUF_OUT(qs_u32, out_i8_u32, 2),
    QS_PARAM(QsHintV2UnpackParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    hint_v2_unpack_body<6u>(packed_codes, packed_mscales, out_i8_u32, p.num_blocks, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}
