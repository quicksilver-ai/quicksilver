// mx.config over the mlx-c ABI. MLX keeps its runtime configuration inside the library, and
// mlx-c has no function to change it, on Quicksilver or on stock libmlxc. The binding accepts
// only the (key, value) pairs in kAccepted below: each is a documented no-op, with the reason
// it is safe. Any other key or value is refused. Reads see the environment, as the library's
// first read does.
#include "bridge.h"

#include <cstring>

#include "mlx/config.h"

namespace mlx::core::config {

namespace {

struct Accepted {
  const char* key;
  int value;
  const char* who;
  const char* reason;
};

// The one table of accepted keys. Source: every mx.config.update call in oMLX v0.8.5
// (318f6c65), mlx-lm 0d4d3d04 and mlx-vlm 36494b42 (grep, 2026-12-20).
constexpr Accepted kAccepted[] = {
    {"MLX_SDPA_PAD_HEAD_DIM",
     1,
     "oMLX v0.8.5 omlx/engine_core.py:64 sets 1",
     "Quicksilver's SDPA has no padding switch. Evidence that its output equals stock MLX's "
     "with the value set: tests/smoke_test.py case sdpa_pad_head_dim (oMLX's SDPA shapes); "
     "the parity case itself comes from the parity owners. On stock libmlxc mlx-c has no "
     "route either."},
};

bool accepted(const std::string& key, int value) {
  for (auto& a : kAccepted) {
    if (key == a.key && value == a.value) {
      return true;
    }
  }
  return false;
}

void require_accepted(const std::string& key, int value, const char* fn) {
  if (!accepted(key, value)) {
    bridge::refuse(
        std::string("[") + fn + "] Changing MLX's runtime configuration ('" + key +
        "' = " + std::to_string(value) + ")");
  }
}

} // namespace

void update(const char* name, int val) {
  require_accepted(name, val, "config.update"); // accepted: a no-op (see kAccepted)
}

int get(const char* name, int default_val) {
  const char* str = std::getenv(name);
  return str ? std::atoi(str) : default_val;
}

ScopedUpdate::ScopedUpdate(ConfigDict configs) {
  for (auto& [key, value] : configs) {
    require_accepted(key, value, "config.scoped");
  }
}

ScopedUpdate::ScopedUpdate(const ScopedUpdate&) {}

ScopedUpdate::~ScopedUpdate() = default;

} // namespace mlx::core::config
