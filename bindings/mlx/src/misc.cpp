// Small parts of MLX's C++ API that need more than a one-to-one mlx-c call.
#include "bridge.h"

#include <atomic>
#include <chrono>

#include "mlx/backend/cuda/cuda.h"
#include "mlx/random.h"
#include "mlx/transforms.h"
#include "mlx/version.h"

#include "binding_version.h"

namespace mlx::core {

// mx.__version__. Over libquicksilver it is the package version build.sh writes into the mlx
// dist-info (MLX's version with the +quicksilver label, binding_version.h); over stock libmlxc
// it is that library's own MLX version.
const char* version() {
  static std::string v = [] {
    if (bridge::library_name() == "libquicksilver") {
      return std::string(MLX_BINDING_VERSION_QUICKSILVER);
    }
    mlx_string s = MLXC_FN(mlx_string_new)();
    int rc = MLXC_FN(mlx_version)(&s);
    std::string out = rc == 0 ? MLXC_FN(mlx_string_data)(s) : "";
    MLXC_FN(mlx_string_free)(s);
    bridge::check(rc, "mlx_version");
    return out;
  }();
  return v.c_str();
}

namespace random {
// MLX seeds each thread's default key from the clock plus a counter (mlx/random.cpp); the
// Python layer keeps the key state, so only the seed is needed here.
uint64_t KeySequence::default_seed() {
  static const uint64_t time_seed =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();
  static std::atomic<uint64_t> count{0};
  return time_seed + count++;
}
} // namespace random

namespace cu {
std::vector<std::string> get_arch_list() {
  mlx_vector_string v = MLXC_FN(mlx_vector_string_new)();
  struct Free {
    mlx_vector_string v;
    ~Free() {
      MLXC_FN(mlx_vector_string_free)(v);
    }
  } guard{v};
  MLXC_CALL(mlx_cuda_get_arch_list, &guard.v);
  std::vector<std::string> out;
  size_t n = MLXC_FN(mlx_vector_string_size)(guard.v);
  for (size_t i = 0; i < n; ++i) {
    char* s = nullptr;
    MLXC_CALL(mlx_vector_string_get, &s, guard.v, i);
    out.emplace_back(s);
  }
  return out;
}
} // namespace cu

// The custom vjp, jvp and vmap only take effect under function transformations, which the
// binding refuses (src/refused.cpp). The forward computation is `fun` itself.
std::function<std::vector<array>(const std::vector<array>&)> custom_function(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    std::optional<std::function<std::vector<array>(
        const std::vector<array>&,
        const std::vector<array>&,
        const std::vector<array>&)>>,
    std::optional<std::function<std::vector<array>(
        const std::vector<array>&,
        const std::vector<array>&,
        const std::vector<int>&)>>,
    std::optional<std::function<std::pair<std::vector<array>, std::vector<int>>(
        const std::vector<array>&,
        const std::vector<int>&)>>) {
  return fun;
}

} // namespace mlx::core
