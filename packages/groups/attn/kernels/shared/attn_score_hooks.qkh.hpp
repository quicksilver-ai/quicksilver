// SPDX-License-Identifier: Apache-2.0
// Composable score-masking and verify-tree physical-slot resolution KGDAG hooks for `packages/groups/attn/`.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

#ifndef QS_ATTN_SCORE_HOOKS_QKH_HPP
#define QS_ATTN_SCORE_HOOKS_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

/// Standard causal + optional sliding-window mask (keeps `k_pos <= q_pos` and, when `window > 0`, `k_pos > q_pos - window`).
struct CausalWindowScoreHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float mask_score(float score, int q_pos, int k_pos, int window) {
        const float neg_inf = metal::numeric_limits<float>::lowest();
        if (q_pos < k_pos) return neg_inf;
        if (window > 0 && k_pos <= q_pos - window) return neg_inf;
        return score;
    }
#endif
};

/// INT8-typed causal + optional sliding-window score hook for INT8 Q/K attention cores.
struct CausalWindowScoreI8Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float mask_score(float score, int q_pos, int k_pos, int window) {
        const float neg_inf = metal::numeric_limits<float>::lowest();
        if (q_pos < k_pos) return neg_inf;
        if (window > 0 && k_pos <= q_pos - window) return neg_inf;
        return score;
    }
#endif
};

/// Physical key-slot resolver for committed prefix + speculative verify-tree paths.
struct TreePathResolverHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE int resolve(
        int logical_k,
        int committed_prefix,
        int nmax,
        uint node,
        int max_depth,
        const device int* paths
    ) {
        if (logical_k < committed_prefix) return logical_k;
        if (logical_k < nmax) {
            const int rel = logical_k - committed_prefix;
            if (rel < max_depth) return committed_prefix + paths[int(node) * max_depth + rel];
        }
        return -1;
    }
#endif
};

} // namespace qs_hooks

#endif // QS_ATTN_SCORE_HOOKS_QKH_HPP
