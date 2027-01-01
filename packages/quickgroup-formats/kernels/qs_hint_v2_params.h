// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-formats/hint_v2.zig (turbonax#301/#311 66db5817). Do not edit by hand.
#ifndef QS_HINT_V2_PARAMS_H
#define QS_HINT_V2_PARAMS_H

#define QS_HINT_V2_B2_GROUP_SIZE      8u
#define QS_HINT_V2_B2_BLOCK_BYTES     64u
#define QS_HINT_V2_B2_MSCALES_BYTES   20u
#define QS_HINT_V2_B2_HI_PLANE_OFF    64u
#define QS_HINT_V2_B2_STEP            1792u
#define QS_HINT_V2_B2_OFF             1536u
#define QS_HINT_V2_B2_OFF_PAIR        0x06000600u
#define QS_HINT_V2_B2_N_SCALE         4u
#define QS_HINT_V2_B2_N_SHIFT         8u
#define QS_HINT_V2_B2_B_OFF           3u
#define QS_HINT_V2_B2_K_SCALE_BITS    0x473bda13u
#define QS_HINT_V2_B2_K_SHIFT_BITS    0x40b11e12u

#define QS_HINT_V2_B3_GROUP_SIZE      16u
#define QS_HINT_V2_B3_BLOCK_BYTES     96u
#define QS_HINT_V2_B3_MSCALES_BYTES   16u
#define QS_HINT_V2_B3_HI_PLANE_OFF    64u
#define QS_HINT_V2_B3_STEP            672u
#define QS_HINT_V2_B3_OFF             320u
#define QS_HINT_V2_B3_OFF_PAIR        0x01400140u
#define QS_HINT_V2_B3_N_SCALE         16u
#define QS_HINT_V2_B3_N_SHIFT         16u
#define QS_HINT_V2_B3_B_OFF           10u
#define QS_HINT_V2_B3_K_SCALE_BITS    0x46c912d0u
#define QS_HINT_V2_B3_K_SHIFT_BITS    0x3fdf467du

#define QS_HINT_V2_B4_GROUP_SIZE      16u
#define QS_HINT_V2_B4_BLOCK_BYTES     128u
#define QS_HINT_V2_B4_MSCALES_BYTES   16u
#define QS_HINT_V2_B4_HI_PLANE_OFF    128u
#define QS_HINT_V2_B4_STEP            384u
#define QS_HINT_V2_B4_OFF             192u
#define QS_HINT_V2_B4_OFF_PAIR        0x00c000c0u
#define QS_HINT_V2_B4_N_SCALE         16u
#define QS_HINT_V2_B4_N_SHIFT         16u
#define QS_HINT_V2_B4_B_OFF           13u
#define QS_HINT_V2_B4_K_SCALE_BITS    0x46878358u
#define QS_HINT_V2_B4_K_SHIFT_BITS    0x3fa50e0fu

#define QS_HINT_V2_B5_GROUP_SIZE      16u
#define QS_HINT_V2_B5_BLOCK_BYTES     160u
#define QS_HINT_V2_B5_MSCALES_BYTES   16u
#define QS_HINT_V2_B5_HI_PLANE_OFF    128u
#define QS_HINT_V2_B5_STEP            212u
#define QS_HINT_V2_B5_OFF             80u
#define QS_HINT_V2_B5_OFF_PAIR        0x00500050u
#define QS_HINT_V2_B5_N_SCALE         16u
#define QS_HINT_V2_B5_N_SHIFT         16u
#define QS_HINT_V2_B5_B_OFF           17u
#define QS_HINT_V2_B5_K_SCALE_BITS    0x463f4e55u
#define QS_HINT_V2_B5_K_SHIFT_BITS    0x3f67dce4u

#define QS_HINT_V2_B6_GROUP_SIZE      16u
#define QS_HINT_V2_B6_BLOCK_BYTES     192u
#define QS_HINT_V2_B6_MSCALES_BYTES   16u
#define QS_HINT_V2_B6_HI_PLANE_OFF    128u
#define QS_HINT_V2_B6_STEP            104u
#define QS_HINT_V2_B6_OFF             40u
#define QS_HINT_V2_B6_OFF_PAIR        0x00280028u
#define QS_HINT_V2_B6_N_SCALE         16u
#define QS_HINT_V2_B6_N_SHIFT         16u
#define QS_HINT_V2_B6_B_OFF           18u
#define QS_HINT_V2_B6_K_SCALE_BITS    0x463fbf28u
#define QS_HINT_V2_B6_K_SHIFT_BITS    0x3f204cddu

struct QsHintV2UnpackParams {
    qs_u32 num_blocks;
};
QS_STATIC_ASSERT(sizeof(QsHintV2UnpackParams) == 4, "");

#endif
