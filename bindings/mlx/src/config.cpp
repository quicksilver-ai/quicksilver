// mx.config over the mlx-c ABI. MLX keeps its runtime configuration inside the library, and
// mlx-c has no function to change it, on Quicksilver or on stock libmlxc. The binding accepts
// only the keys in kAccepted below: each is a documented no-op, with the reason it is safe.
// Any other key is refused. Reads see the environment, as the library's first read does.
#include "bridge.h"

#include <cstring>

#include "mlx/config.h"

namespace mlx::core::config {

namespace {

struct Accepted {
  const char* key;
  const char* who;
  const char* reason;
};

// The one table of accepted keys. Source: every mx.config.update call in oMLX v0.8.5
// (318f6c65), mlx-lm 0d4d3d04 and mlx-vlm 36494b42 (grep, 2026-12-20).
constexpr Accepted kAccepted[] = {
    {"MLX_SDPA_PAD_HEAD_DIM",
     "oMLX v0.8.5 omlx/engine_core.py:64 sets 1",
     "Quicksilver's SDPA has no padding switch; the parity case checks that its output "
     "equals stock MLX's with padding on. On stock libmlxc mlx-c has no route either."},
};

const Accepted* accepted(const std::string& key) {
  for (auto& a : kAccepted) {
    if (key == a.key) {
      return &a;
    }
  }
  return nullptr;
}

void require_accepted(const std::string& key, const char* fn) {
  if (accepted(key) == nullptr) {
    bridge::refuse(
        std::string("[") + fn + "] Changing MLX's runtime configuration ('" + key +
        "')");
  }
}

} // namespace

void update(const char* name, int) {
  require_accepted(name, "config.update"); // accepted: a no-op (see kAccepted)
}

int get(const char* name, int default_val) {
  const char* str = std::getenv(name);
  return str ? std::atoi(str) : default_val;
}

ScopedUpdate::ScopedUpdate(ConfigDict configs) {
  for (auto& [key, value] : configs) {
    require_accepted(key, "config.scoped");
  }
}

ScopedUpdate::ScopedUpdate(const ScopedUpdate&) {}

ScopedUpdate::~ScopedUpdate() = default;

} // namespace mlx::core::config
