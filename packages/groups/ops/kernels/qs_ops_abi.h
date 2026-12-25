// SPDX-License-Identifier: Apache-2.0
// Generated from packages/groups/ops/qs_ops_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_OPS_ABI_H
#define QS_OPS_ABI_H

QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_OPS_TG_WIDTH = 256u;

QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_SUM = 0u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_MEAN = 1u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_MAX = 2u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_MIN = 3u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_LOGSUMEXP = 4u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_ALL = 5u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_REDUCE_OP_ANY = 6u;

QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_ELEM_OP_ADD = 0u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_ELEM_OP_MUL = 1u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_ELEM_OP_SILU_MUL = 2u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_ELEM_OP_SUB = 3u;
QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_ELEM_OP_DIV = 4u;

struct QsGemmParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 swizzle_log;
};
QS_STATIC_ASSERT(sizeof(QsGemmParams) == 16, "");

struct QsEmbedParams {
    qs_u32 M;
    qs_u32 H;
    qs_u32 V;
    qs_u32 tile_copies;
};
QS_STATIC_ASSERT(sizeof(QsEmbedParams) == 16, "");

struct QsTakeAxisVec16Params {
    qs_u32 M;
    qs_u32 inner_v16;
    qs_u32 V;
    qs_u32 idx_is_u32;
};
QS_STATIC_ASSERT(sizeof(QsTakeAxisVec16Params) == 16, "");

struct QsRmsNormParams {
    qs_u32 M;
    qs_u32 H;
    float eps;
    qs_u32 has_weight;
};
QS_STATIC_ASSERT(sizeof(QsRmsNormParams) == 16, "");

struct QsMlxDotParams {
    qs_i32 K;
    qs_i32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMlxDotParams) == 8, "");

struct QsMlxGemvWideParams {
    qs_i32 M;
    qs_i32 N;
    qs_i32 K;
    qs_i32 mat_ld;
    qs_i32 vec_ld;
    qs_i32 _pad;
    qs_i64 vec_batch_stride;
    qs_i64 mat_batch_stride;
    qs_i64 out_batch_stride;
};
QS_STATIC_ASSERT(sizeof(QsMlxGemvWideParams) == 48, "");

struct QsMlxGemvParams {
    qs_i32 in_vec_size;
    qs_i32 out_vec_size;
    qs_i32 mat_ld;
    qs_i32 _pad;
    qs_i64 vec_batch_stride;
    qs_i64 mat_batch_stride;
    qs_i64 out_batch_stride;
};
QS_STATIC_ASSERT(sizeof(QsMlxGemvParams) == 40, "");

struct QsSliceCopyParams {
    qs_u32 B;
    qs_u32 Q;
    qs_u32 q_start;
    qs_u32 E_d;
    qs_u32 H;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsSliceCopyParams) == 24, "");

struct QsConcatParams {
    qs_u32 outer;
    qs_u32 a_dim;
    qs_u32 b_dim;
    qs_u32 inner;
};
QS_STATIC_ASSERT(sizeof(QsConcatParams) == 16, "");

struct QsElemParams {
    qs_u32 count;
    qs_u32 op;
    float val_f;
    qs_u32 val_u;
};
QS_STATIC_ASSERT(sizeof(QsElemParams) == 16, "");

struct QsTileParams {
    qs_u32 outer;
    qs_u32 inner;
    qs_u32 reps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsTileParams) == 16, "");

struct QsStridedCopyParams {
    qs_u32 total;
    qs_u32 ndim;
    qs_i32 shape[8];
    qs_i64 strides[8];
};
QS_STATIC_ASSERT(sizeof(QsStridedCopyParams) == 104, "");

struct QsSdpaParams {
    qs_u32 B;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 SQ;
    qs_u32 SK;
    qs_u32 D;
    qs_u32 causal_offset;
    qs_u32 is_causal;
    float scale;
    qs_u32 n_splits;
    qs_u64 k_sb;
    qs_u64 k_sh;
    qs_u64 k_ss;
    qs_u64 v_sb;
    qs_u64 v_sh;
    qs_u64 v_ss;
};
QS_STATIC_ASSERT(sizeof(QsSdpaParams) == 88, "");

struct QsRopeParams {
    qs_u32 B;
    qs_u32 H;
    qs_u32 S;
    qs_u32 D;
    qs_u32 dims;
    qs_u32 traditional;
    qs_i32 static_offset;
    qs_u32 offset_stride_b;
    float scale;
    float inv_freq_scale;
    float log2_base;
    float inv_freq_scale_lo;
    qs_u64 x_sb;
    qs_u64 x_sh;
    qs_u64 x_ss;
};
QS_STATIC_ASSERT(sizeof(QsRopeParams) == 72, "");

struct QsReduceParams {
    qs_u32 outer;
    qs_u32 reduce_len;
    qs_u32 inner;
    qs_u32 op;
};
QS_STATIC_ASSERT(sizeof(QsReduceParams) == 16, "");

struct QsSliceUpdateParams {
    qs_u32 total;
    qs_u32 ndim;
    qs_u32 inner_len;
    qs_u32 outer_rows;
    qs_i32 upd_shape[8];
    qs_i32 starts[8];
    qs_i64 upd_strides[8];
    qs_i64 dst_strides[8];
};
QS_STATIC_ASSERT(sizeof(QsSliceUpdateParams) == 208, "");

struct QsKvAppendParams {
    qs_u32 B;
    qs_u32 HKV;
    qs_u32 S_new;
    qs_u32 D;
    qs_u32 step;
    qs_u32 _pad;
    qs_u64 src_sb;
    qs_u64 src_sh;
    qs_u64 src_ss;
    qs_u64 dst_sb;
    qs_u64 dst_sh;
    qs_u64 dst_ss;
};
QS_STATIC_ASSERT(sizeof(QsKvAppendParams) == 72, "");

struct QsConcatPlaceParams {
    qs_u32 outer;
    qs_u32 src_dim;
    qs_u32 dst_dim;
    qs_u32 dst_off;
    qs_u32 inner;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsConcatPlaceParams) == 24, "");

struct QsCopyStrided2dParams {
    qs_u32 rows;
    qs_u32 cols_v4;
    qs_u32 _pad0;
    qs_u32 _pad1;
    qs_i64 src_row_stride;
};
QS_STATIC_ASSERT(sizeof(QsCopyStrided2dParams) == 24, "");

struct QsTransposeTiledU16Params {
    qs_u32 B;
    qs_u32 R;
    qs_u32 C;
    qs_u32 _pad0;
    qs_i64 stride_b;
    qs_i64 stride_c;
};
QS_STATIC_ASSERT(sizeof(QsTransposeTiledU16Params) == 32, "");

struct QsCopyStrided2dGenParams {
    qs_u32 rows;
    qs_u32 cols;
    qs_i64 stride0;
    qs_i64 stride1;
};
QS_STATIC_ASSERT(sizeof(QsCopyStrided2dGenParams) == 24, "");

struct QsCopyStrided3dGenParams {
    qs_u32 d0;
    qs_u32 d1;
    qs_u32 d2;
    qs_u32 _pad0;
    qs_i64 stride0;
    qs_i64 stride1;
    qs_i64 stride2;
};
QS_STATIC_ASSERT(sizeof(QsCopyStrided3dGenParams) == 40, "");

struct QsBcastElemParams {
    qs_u32 total;
    qs_u32 ndim;
    qs_u32 op;
    qs_u32 _pad;
    qs_i32 shape[8];
    qs_i64 a_strides[8];
    qs_i64 b_strides[8];
};
QS_STATIC_ASSERT(sizeof(QsBcastElemParams) == 176, "");

#endif
