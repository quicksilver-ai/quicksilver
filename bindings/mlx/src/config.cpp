// mx.config over the mlx-c ABI. MLX keeps its runtime configuration inside the library, and
// stock mlx-c has no function to change it. On Quicksilver, `MLX_ENABLE_TF32` (0 or 1) routes
// directly to `qs_mlx_set_enable_tf32` / `qs_mlx_get_enable_tf32`; on stock libmlxc those
// symbols are absent and changing `MLX_ENABLE_TF32` is refused as before. The remaining
// accepted (key, value) pairs in kAccepted below are documented no-ops; any other key or value
// is refused.
#include "bridge.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#include "mlx/config.h"

namespace mlx::core::config {

namespace {

using SetTf32Fn = int (*)(int);
using GetTf32Fn = int (*)();

struct Accepted {
  const char* key;
  int value;
  const char* who;
  const char* reason;
};

// The one table of accepted no-op keys. Source: every mx.config.update call in oMLX v0.8.5
// (318f6c65), mlx-lm 0d4d3d04 and mlx-vlm 36494b42 (grep, 2026-12-20).
constexpr Accepted kAccepted[] = {
    {"MLX_SDPA_PAD_HEAD_DIM",
     1,
     "oMLX v0.8.5 omlx/engine_core.py:64 sets 1",
     "Quicksilver's SDPA has no padding switch. Evidence that its output equals stock MLX's "
     "with the value set: tests/smoke_test.py case sdpa_pad_head_dim (oMLX's SDPA shapes); "
     "the parity case itself comes from the parity owners. On stock libmlxc mlx-c has no "
     "route either."},
    {"MLX_ENABLE_INT8_QMM",
     0,
     "MLX's python/tests/conftest.py sets 0",
     "Quicksilver has no int8-activation quantized_matmul route, so it is always off."},
    {"MLX_ENABLE_CACHE_THRASHING_CHECK",
     0,
     "MLX's python/tests/conftest.py sets 0",
     "Quicksilver has no such check, so it never aborts."},
};

bool has_qs_tf32() {
  static const bool has =
      bridge::exported("qs_mlx_set_enable_tf32") && bridge::exported("qs_mlx_get_enable_tf32");
  return has;
}

SetTf32Fn set_tf32_fn() {
  static SetTf32Fn fn =
      reinterpret_cast<SetTf32Fn>(bridge::require("qs_mlx_set_enable_tf32"));
  return fn;
}

GetTf32Fn get_tf32_fn() {
  static GetTf32Fn fn =
      reinterpret_cast<GetTf32Fn>(bridge::require("qs_mlx_get_enable_tf32"));
  return fn;
}

std::mutex& tf32_mutex() {
  static std::mutex m;
  return m;
}

// Baseline global TF32 setting (`-1` = library env default, `0` = off, `1` = on).
std::optional<int>& global_tf32() {
  static std::optional<int> g;
  return g;
}

std::list<ConfigDict>& scoped_stack() {
  thread_local std::list<ConfigDict> s;
  return s;
}

void sync_tf32_locked() {
  if (!has_qs_tf32()) {
    return;
  }
  for (const auto& dict : scoped_stack()) {
    for (auto it = dict.rbegin(); it != dict.rend(); ++it) {
      if (it->first == "MLX_ENABLE_TF32") {
        if (set_tf32_fn()(it->second ? 1 : 0) != 0) {
          throw std::runtime_error("[config] qs_mlx_set_enable_tf32 failed");
        }
        return;
      }
    }
  }
  if (global_tf32().has_value()) {
    if (set_tf32_fn()(*global_tf32()) != 0) {
      throw std::runtime_error("[config] qs_mlx_set_enable_tf32 failed");
    }
  }
}

bool accepted_noop(const std::string& key, int value) {
  for (auto& a : kAccepted) {
    if (key == a.key && value == a.value) {
      return true;
    }
  }
  return false;
}

bool is_tf32_key(const std::string& key) {
  return key == "MLX_ENABLE_TF32";
}

void validate_pair(const std::string& key, int value, const char* fn) {
  if (is_tf32_key(key)) {
    if (!has_qs_tf32()) {
      bridge::refuse(
          std::string("[") + fn + "] Changing MLX's runtime configuration ('" + key +
          "' = " + std::to_string(value) + ")");
    }
    if (value != 0 && value != 1) {
      bridge::refuse(
          std::string("[") + fn + "] Invalid MLX_ENABLE_TF32 value (" + std::to_string(value) +
          ", expected 0 or 1)");
    }
    return;
  }
  if (!accepted_noop(key, value)) {
    bridge::refuse(
        std::string("[") + fn + "] Changing MLX's runtime configuration ('" + key +
        "' = " + std::to_string(value) + ")");
  }
}

} // namespace

void update(const char* name, int val) {
  std::string key(name);
  validate_pair(key, val, "config.update");
  if (is_tf32_key(key)) {
    std::lock_guard<std::mutex> lock(tf32_mutex());
    global_tf32() = (val != 0) ? 1 : 0;
    sync_tf32_locked();
  }
}

int get(const char* name, int default_val) {
  if (std::strcmp(name, "MLX_ENABLE_TF32") == 0 && has_qs_tf32()) {
    const int cur = get_tf32_fn()();
    if (cur == 0 || cur == 1) {
      return cur;
    }
  }
  const char* str = std::getenv(name);
  return str ? std::atoi(str) : default_val;
}

ScopedUpdate::ScopedUpdate(ConfigDict configs) {
  bool touches_tf32 = false;
  for (const auto& [key, value] : configs) {
    validate_pair(key, value, "config.scoped");
    if (is_tf32_key(key)) {
      touches_tf32 = true;
    }
  }
  auto& stack = scoped_stack();
  stack.push_front(std::move(configs));
  it_ = stack.begin();
  if (touches_tf32) {
    std::lock_guard<std::mutex> lock(tf32_mutex());
    if (!global_tf32().has_value()) {
      const int cur = get_tf32_fn()();
      global_tf32() = (cur == 0 || cur == 1) ? cur : -1;
    }
    sync_tf32_locked();
  }
}

ScopedUpdate::ScopedUpdate(const ScopedUpdate& other) {
  auto& stack = scoped_stack();
  stack.push_front(*other.it_);
  it_ = stack.begin();
  bool touches_tf32 = false;
  for (const auto& [key, _] : *it_) {
    if (is_tf32_key(key)) {
      touches_tf32 = true;
      break;
    }
  }
  if (touches_tf32) {
    std::lock_guard<std::mutex> lock(tf32_mutex());
    sync_tf32_locked();
  }
}

ScopedUpdate::~ScopedUpdate() {
  bool touches_tf32 = false;
  for (const auto& [key, _] : *it_) {
    if (is_tf32_key(key)) {
      touches_tf32 = true;
      break;
    }
  }
  scoped_stack().erase(it_);
  if (touches_tf32) {
    std::lock_guard<std::mutex> lock(tf32_mutex());
    sync_tf32_locked();
  }
}

} // namespace mlx::core::config
