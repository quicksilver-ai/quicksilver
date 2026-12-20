// SPDX-License-Identifier: Apache-2.0
// Score-masking and verify-tree physical-slot resolution policies for `packages/groups/attn/`.

#ifndef QS_ATTN_SCORE_HOOKS_H
#define QS_ATTN_SCORE_HOOKS_H

#include <metal_stdlib>

namespace qs_attn {

using namespace metal;

/// Standard causal + optional sliding-window mask (keeps `k_pos <= q_pos` and, when `window > 0`, `k_pos > q_pos - window`).
struct CausalWindowScoreHook {
  METAL_FUNC static inline float apply(float score, int q_pos, int k_pos, int window) {
    const float neg_inf = metal::numeric_limits<float>::lowest();
    if (q_pos < k_pos) return neg_inf;
    if (window > 0 && k_pos <= q_pos - window) return neg_inf;
    return score;
  }
};

/// Physical key-slot resolver for committed prefix + speculative verify-tree paths.
struct TreePathResolver {
  METAL_FUNC static inline int resolve(
      int logical_k,
      int committed_prefix,
      int nmax,
      uint node,
      int max_depth,
      const device int* paths) {
    if (logical_k < committed_prefix) return logical_k;
    if (logical_k < nmax) {
      const int rel = logical_k - committed_prefix;
      if (rel < max_depth) return committed_prefix + paths[int(node) * max_depth + rel];
    }
    return -1;
  }
};

} // namespace qs_attn

#endif // QS_ATTN_SCORE_HOOKS_H
