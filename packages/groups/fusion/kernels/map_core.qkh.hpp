// SPDX-License-Identifier: Apache-2.0
// Portable C++14 MapCore template for quickgroup-fusion (Metal MSL, CUDA/NVPTX, AMD HIP).
// Strictly C++14: zero runtime branches, zero function pointers, zero-overhead empty hooks.
#pragma once
#include "qs_kernel.h"

namespace qs_cores {

struct MapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (idx >= p.qs__op_total_elems) return;
        typename Binding::Coord coord = {
            0u,
            idx,
            0u,
            0u,
            0u,
            QS_LANE_ID(),
            QS_WARP_ID(),
            p.qs__op_total_elems,
            0u
        };
        const float v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

} // namespace qs_cores
