#!/usr/bin/env bash
# The repository carries the Apache-2.0 license text and every package manifest declares it.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
fail=0
if [[ ! -f LICENSE ]] || ! grep -Fq 'Apache License' LICENSE || ! grep -Fq 'Version 2.0' LICENSE; then
  echo "Missing Apache-2.0 LICENSE at repository root" >&2
  fail=1
fi
# Only the manifests that git knows: a test or a build can leave others below a package.
manifests="$(git ls-files -- ':(glob)**/quickpack.yaml' | LC_ALL=C sort)"
if [[ -z "$manifests" ]]; then
  echo "git knows no quickpack.yaml" >&2
  exit 1
fi
while IFS= read -r manifest; do
  if awk '
    /^[^ #]/ { in_package = ($0 == "package:") }
    in_package && /^  license:[[:space:]]*Apache-2\.0[[:space:]]*$/ { found = 1 }
    END { exit found ? 0 : 1 }
  ' "$manifest"; then
    continue
  elif awk '
    /^[^ #]/ { in_package = ($0 == "package:") }
    in_package && /^  license:[[:space:]]*Apache-2\.0 AND MIT[[:space:]]*$/ { found = 1 }
    END { exit found ? 0 : 1 }
  ' "$manifest" && [[ -f "$(dirname "$manifest")/NOTICE" ]]; then
    continue
  else
    echo "Missing 'license: Apache-2.0' (or 'Apache-2.0 AND MIT' with NOTICE) in the package block of $manifest" >&2
    fail=1
  fi
done <<< "$manifests"
[ "$fail" -eq 0 ]
