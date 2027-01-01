// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-llm/qs_llm_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_LLM_ABI_H
#define QS_LLM_ABI_H

QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_LLM_TG_WIDTH = 256u;

struct QsArgmaxParams {
    qs_u32 B;
    qs_u32 V;
};
QS_STATIC_ASSERT(sizeof(QsArgmaxParams) == 8, "");

struct QsArgmaxPartialsParams {
    qs_u32 B;
    qs_u32 N;
};
QS_STATIC_ASSERT(sizeof(QsArgmaxPartialsParams) == 8, "");

struct QsGdnStepParams {
    qs_u32 B;
    qs_u32 H;
    qs_u32 DK;
    qs_u32 DV;
};
QS_STATIC_ASSERT(sizeof(QsGdnStepParams) == 16, "");

struct QsPagedAppendParams {
    qs_u32 M;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 total_slots;
};
QS_STATIC_ASSERT(sizeof(QsPagedAppendParams) == 16, "");

struct QsKvCowCopyParams {
    qs_u32 src_page;
    qs_u32 dst_page;
    qs_u32 copy_tokens;
    qs_u32 page_size;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 num_pages;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsKvCowCopyParams) == 32, "");

struct QsRmsResParams {
    qs_u32 M;
    qs_u32 H;
    float eps;
    qs_u32 has_weight;
};
QS_STATIC_ASSERT(sizeof(QsRmsResParams) == 16, "");

struct QsGateUpParams {
    qs_u32 M;
    qs_u32 I;
    qs_u32 mode;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsGateUpParams) == 16, "");

struct QsMoeRouteParams {
    qs_u32 M;
    qs_u32 E;
    qs_u32 K;
    qs_u32 use_sigmoid;
    qs_u32 has_bias;
    qs_u32 renorm;
    float route_scale;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeRouteParams) == 32, "");

struct QsRopeKvParams {
    qs_u32 M;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 rope_dims;
    qs_u32 traditional;
    qs_u32 has_qk_norm;
    qs_u32 total_slots;
    float eps;
    float inv_freq_scale;
    float pos_scale;
    float inv_freq_scale_lo;
};
QS_STATIC_ASSERT(sizeof(QsRopeKvParams) == 48, "");

struct QsRopePositionsParams {
    qs_u32 B;
    qs_u32 H;
    qs_u32 S;
    qs_u32 D;
    qs_u32 dims;
    qs_u32 traditional;
    float scale;
    float inv_freq_scale;
    qs_u64 x_sb;
    qs_u64 x_sh;
    qs_u64 x_ss;
    qs_u64 o_sb;
    qs_u64 o_sh;
    qs_u64 o_ss;
    qs_u64 pos_sb;
    float inv_freq_scale_lo;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRopePositionsParams) == 96, "");

struct QsPagedAttnParams {
    qs_u32 B;
    qs_u32 SQ;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 page_size;
    qs_u32 max_pages;
    qs_u32 is_causal;
    qs_u32 window_size;
    float scale;
    float softcap;
    qs_u32 num_pages;
};
QS_STATIC_ASSERT(sizeof(QsPagedAttnParams) == 48, "");

struct QsDenseAttnParams {
    qs_u32 B;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 SQ;
    qs_u32 SK;
    qs_u32 D;
    qs_u32 causal_offset;
    qs_u32 is_causal;
    qs_u32 window_size;
    float scale;
    float softcap;
    qs_u32 _pad;
    qs_u64 k_sb;
    qs_u64 k_sh;
    qs_u64 k_ss;
    qs_u64 v_sb;
    qs_u64 v_sh;
    qs_u64 v_ss;
};
QS_STATIC_ASSERT(sizeof(QsDenseAttnParams) == 96, "");

#endif
