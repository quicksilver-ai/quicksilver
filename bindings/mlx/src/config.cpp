// mx.config over the mlx-c ABI. MLX keeps its runtime configuration inside the library, and
// stock mlx-c has no function to change it. On Quicksilver, `MLX_ENABLE_TF32` and
// `MLX_ENABLE_INT8_QMM` (0 or 1) route directly to `qs_mlx_{set,get}_enable_tf32` and
// `qs_mlx_{set,get}_enable_int8_qmm`; on stock libmlxc those symbols are absent and changing
// either key is refused as before. The remaining accepted (key, value) pairs in kAccepted below
// are documented no-ops; any other key or value is refused.
#include "bridge.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#include "mlx/config.h"

namespace mlx::core::config {

namespace {

using SetBoolFn = int (*)(int);
using GetBoolFn = int (*)();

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
    {"MLX_ENABLE_CACHE_THRASHING_CHECK",
     0,
     "MLX's python/tests/conftest.py sets 0",
     "Quicksilver has no such check, so it never aborts."},
};

struct RuntimeBoolToggle {
  const char* key;
  const char* set_sym;
  const char* get_sym;
  std::mutex mu;
  // Baseline global setting (`-1` = library env default, `0` = off, `1` = on).
  std::optional<int> global_val;
  mutable std::once_flag resolve_once;
  mutable SetBoolFn cached_set = nullptr;
  mutable GetBoolFn cached_get = nullptr;

  RuntimeBoolToggle(const char* k, const char* s, const char* g)
      : key(k), set_sym(s), get_sym(g) {}

  void resolve() const {
    std::call_once(resolve_once, [this]() {
      if (bridge::exported(set_sym) && bridge::exported(get_sym)) {
        cached_set = reinterpret_cast<SetBoolFn>(bridge::require(set_sym));
        cached_get = reinterpret_cast<GetBoolFn>(bridge::require(get_sym));
      }
    });
  }

  bool available() const {
    resolve();
    return cached_set != nullptr && cached_get != nullptr;
  }
  SetBoolFn set_fn() const {
    resolve();
    return cached_set;
  }
  GetBoolFn get_fn() const {
    resolve();
    return cached_get;
  }
};

RuntimeBoolToggle& tf32_toggle() {
  static RuntimeBoolToggle t("MLX_ENABLE_TF32", "qs_mlx_set_enable_tf32", "qs_mlx_get_enable_tf32");
  return t;
}

RuntimeBoolToggle& int8_qmm_toggle() {
  static RuntimeBoolToggle t(
      "MLX_ENABLE_INT8_QMM", "qs_mlx_set_enable_int8_qmm", "qs_mlx_get_enable_int8_qmm");
  return t;
}

RuntimeBoolToggle* find_toggle(const char* key) {
  if (std::strcmp(key, "MLX_ENABLE_TF32") == 0) {
    return &tf32_toggle();
  }
  if (std::strcmp(key, "MLX_ENABLE_INT8_QMM") == 0) {
    return &int8_qmm_toggle();
  }
  return nullptr;
}

std::list<ConfigDict>& scoped_stack() {
  thread_local std::list<ConfigDict> s;
  return s;
}

void sync_toggle_locked(RuntimeBoolToggle& t) {
  if (!t.available()) {
    return;
  }
  for (const auto& dict : scoped_stack()) {
    for (auto it = dict.rbegin(); it != dict.rend(); ++it) {
      if (it->first == t.key) {
        if (t.set_fn()(it->second ? 1 : 0) != 0) {
          throw std::runtime_error(std::string("[config] ") + t.set_sym + " failed");
        }
        return;
      }
    }
  }
  if (t.global_val.has_value()) {
    if (t.set_fn()(*t.global_val) != 0) {
      throw std::runtime_error(std::string("[config] ") + t.set_sym + " failed");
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

void validate_pair(const std::string& key, int value, const char* fn) {
  if (RuntimeBoolToggle* t = find_toggle(key.c_str())) {
    if (!t->available()) {
      bridge::refuse(
          std::string("[") + fn + "] Changing MLX's runtime configuration ('" + key +
          "' = " + std::to_string(value) + ")");
    }
    if (value != 0 && value != 1) {
      bridge::refuse(
          std::string("[") + fn + "] Invalid " + key + " value (" + std::to_string(value) +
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

void sync_toggles_for_dict(const ConfigDict& dict, bool capture_baseline) {
  RuntimeBoolToggle* toggles[] = {&tf32_toggle(), &int8_qmm_toggle()};
  for (RuntimeBoolToggle* t : toggles) {
    bool touched = false;
    for (const auto& [key, _] : dict) {
      if (key == t->key) {
        touched = true;
        break;
      }
    }
    if (!touched) {
      continue;
    }
    std::lock_guard<std::mutex> lock(t->mu);
    if (capture_baseline && !t->global_val.has_value()) {
      const int cur = t->get_fn()();
      t->global_val = (cur == 0 || cur == 1) ? cur : -1;
    }
    sync_toggle_locked(*t);
  }
}

} // namespace

void update(const char* name, int val) {
  std::string key(name);
  validate_pair(key, val, "config.update");
  if (RuntimeBoolToggle* t = find_toggle(key.c_str())) {
    std::lock_guard<std::mutex> lock(t->mu);
    t->global_val = (val != 0) ? 1 : 0;
    sync_toggle_locked(*t);
  }
}

int get(const char* name, int default_val) {
  if (RuntimeBoolToggle* t = find_toggle(name); t != nullptr && t->available()) {
    const int cur = t->get_fn()();
    if (cur == 0 || cur == 1) {
      return cur;
    }
  }
  const char* str = std::getenv(name);
  return str ? std::atoi(str) : default_val;
}

ScopedUpdate::ScopedUpdate(ConfigDict configs) {
  for (const auto& [key, value] : configs) {
    validate_pair(key, value, "config.scoped");
  }
  auto& stack = scoped_stack();
  stack.push_front(std::move(configs));
  it_ = stack.begin();
  sync_toggles_for_dict(*it_, /*capture_baseline=*/true);
}

ScopedUpdate::ScopedUpdate(const ScopedUpdate& other) {
  auto& stack = scoped_stack();
  stack.push_front(*other.it_);
  it_ = stack.begin();
  sync_toggles_for_dict(*it_, /*capture_baseline=*/false);
}

ScopedUpdate::~ScopedUpdate() {
  ConfigDict removed = std::move(*it_);
  scoped_stack().erase(it_);
  sync_toggles_for_dict(removed, /*capture_baseline=*/false);
}

} // namespace mlx::core::config
