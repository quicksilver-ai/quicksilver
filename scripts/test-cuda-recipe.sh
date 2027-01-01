#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

recipe="$root/packages/quickserve/recipes/cuda/sm86-rtx-3090.yaml"
test -f "$recipe" || { echo "missing schema-2 CUDA recipe: $recipe" >&2; exit 1; }
grep -Fq 'schema: 2' "$recipe" || { echo "expected schema: 2 in $recipe" >&2; exit 1; }
if grep -Fq 'cuda_rms_threads' "$recipe"; then
  echo "unexpected unsupported cuda_rms_threads option in $recipe" >&2
  exit 1
fi
if grep -Eq '^(settings|env|overrides):' "$recipe"; then
  echo "unexpected legacy top-level block in $recipe" >&2
  exit 1
fi
if grep -Eq '^[[:space:]]*name:' "$recipe"; then
  echo "unexpected recipe.name in schema-2 recipe $recipe" >&2
  exit 1
fi

# Verify schema-2 qsrv resolution (RTX 3090 match + 3090 Ti / 3080 / sm89 negative controls)
# and fail-closed refusal of cuda_rms_threads in quickserve and quickengine.
(cd "$root" && zig build quickserve-test quickengine-test)
