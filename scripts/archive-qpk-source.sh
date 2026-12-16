#!/usr/bin/env bash
# Rehearse and publish the same inputs, including the CLI's embedded adapter.
set -euo pipefail
cd "$(dirname "$0")/.."
git archive --format=tar.gz HEAD build.zig build.zig.zon \
  packages/quickpack packages/quickdevice scripts/install-qpk.sh \
  packages/backends/quickrdna/{bundle.zig,quickpack.yaml,plugin.c,build.sh,exports.map,quicksilver_backend.h}
