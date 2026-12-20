// The part of MLX 0.33.0's compile_impl.h that python/src uses (hand-written for the binding:
// the rest of MLX's header is the compiler's graph internals, which live in the ABI library).
#pragma once

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "mlx/api.h"
#include "mlx/array.h"

namespace mlx::core::detail {

using ArraysAndExtra = std::pair<std::vector<array>, std::shared_ptr<void>>;
using ArrayFnWithExtra =
    std::function<ArraysAndExtra(const std::vector<array>&)>;

MLX_API std::function<std::vector<array>(const std::vector<array>&)> compile(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    std::uintptr_t fun_id,
    bool shapeless = false,
    std::vector<uint64_t> constants = {});

MLX_API ArrayFnWithExtra compile(
    ArrayFnWithExtra fun,
    std::uintptr_t fun_id,
    bool shapeless,
    std::vector<uint64_t> constants);

class CompileCache;
using CompileCacheWeakPtr = std::weak_ptr<CompileCache>;
MLX_API CompileCacheWeakPtr compile_cache();

MLX_API void compile_erase(
    const CompileCacheWeakPtr& cache,
    std::uintptr_t fun_id);

MLX_API void compile_clear_cache(const CompileCacheWeakPtr& cache);

} // namespace mlx::core::detail
