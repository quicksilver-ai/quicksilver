#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Run the whole oMLX compatibility pytest suite against an exact built
# `mlx-0.33.0+quicksilver.<N>` cp312 wheel and emit a signed-ready
# `omlx-suite-receipt.json` required by `scripts/prepare-mlx-wheel-release.sh`.
#
# Reuses `scripts/ci/compat-suites.sh prepare` (exact pinned Python 3.12 + oMLX
# checkout + deps) and `scripts/ci/check-compat-suites.py --suite omlx` so the
# wheel release gate uses the single compat-suite owner.
#
# Usage:
#   scripts/verify-mlx-wheel-omlx-suite.sh \
#     --wheel <path/to/mlx-...-cp312-cp312-macosx_27_0_arm64.whl> \
#     --commit <40-hex> \
#     --out-receipt <path/to/omlx-suite-receipt.json> \
#     [--work-dir <dir>]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
wheel=""
commit_sha=""
out_receipt=""
work_dir=""

usage() {
  cat >&2 <<'EOF'
usage: scripts/verify-mlx-wheel-omlx-suite.sh \
  --wheel <path/to/cp312.whl> \
  --commit <40-hex> \
  --out-receipt <path/to/omlx-suite-receipt.json> \
  [--work-dir <dir>]
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) wheel="${2:-}"; shift 2 ;;
    --commit) commit_sha="${2:-}"; shift 2 ;;
    --out-receipt) out_receipt="${2:-}"; shift 2 ;;
    --work-dir) work_dir="${2:-}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "verify-mlx-wheel-omlx-suite: unknown argument: $1" >&2; usage ;;
  esac
done

[[ -f "$wheel" ]] || { echo "verify-mlx-wheel-omlx-suite: missing --wheel: $wheel" >&2; exit 1; }
[[ "$commit_sha" =~ ^[0-9a-f]{40}$ ]] || { echo "verify-mlx-wheel-omlx-suite: invalid --commit: '$commit_sha'" >&2; exit 1; }
[[ -n "$out_receipt" ]] || { echo "verify-mlx-wheel-omlx-suite: missing --out-receipt" >&2; usage; }

wheel="$(cd "$(dirname "$wheel")" && pwd -P)/$(basename "$wheel")"
whl_name="$(basename "$wheel")"
whl_sha="$(shasum -a 256 "$wheel" | awk '{print $1}')"

unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1

inputs="$(bash "$repo_root/scripts/ci/compat-suites.sh" prepare)"
[[ -d "$inputs/python" && -d "$inputs/omlx" ]] || {
  echo "verify-mlx-wheel-omlx-suite: incomplete compat-suites inputs at $inputs" >&2
  exit 1
}

cleanup_work=0
if [[ -z "$work_dir" ]]; then
  work_dir="$(mktemp -d "${TMPDIR:-/tmp}/verify-mlx-wheel-omlx.XXXXXX")"
  cleanup_work=1
else
  mkdir -p "$work_dir"
fi
trap 'if [[ "$cleanup_work" -eq 1 ]]; then rm -rf "$work_dir"; fi' EXIT

cp -Rpc "$inputs/python" "$work_dir/python"
cp -Rpc "$inputs/omlx" "$work_dir/omlx-src"
py="$work_dir/python/bin/python3.12"
site="$work_dir/python/lib/python3.12/site-packages"

"$py" -I -m pip install -q --no-deps --no-index "$wheel"
"$py" -I -m pip install -q --no-deps --no-build-isolation --no-index -e "$work_dir/omlx-src"

mkdir -p "$work_dir/home"
ver_out="$(cd / && env -i PATH=/usr/bin:/bin HOME="$work_dir/home" "$py" -I -c 'import importlib.metadata as im, mlx.core as mx; assert mx.__version__ == im.version("mlx"); print(mx.__version__, mx.__file__)')"
mlx_ver="${ver_out%% *}"
case "$ver_out" in
  *+quicksilver*" $site/mlx/"*) echo "verify-mlx-wheel-omlx-suite: installed $ver_out" >&2 ;;
  *) echo "verify-mlx-wheel-omlx-suite: unexpected mlx runtime: $ver_out" >&2; exit 1 ;;
esac

export TIKTOKEN_ENCODINGS_BASE="$inputs/vocab"
"$py" "$repo_root/scripts/ci/check-compat-suites.py" \
  --suite omlx \
  --python "$py" \
  --omlx-dir "$work_dir/omlx-src" \
  --out-dir "$work_dir/omlx-out"

mkdir -p "$(dirname "$out_receipt")"
"$py" -I - "$out_receipt" "$commit_sha" "$whl_name" "$whl_sha" "$mlx_ver" <<'PY'
import json, pathlib, sys
out_path, commit_sha, whl_name, whl_sha, mlx_ver = sys.argv[1:6]
receipt = {
    "suite": "omlx",
    "result": "PASS",
    "quicksilver_commit": commit_sha,
    "python": "cp312",
    "mlx_version": mlx_ver,
    "wheel_name": whl_name,
    "wheel_sha256": whl_sha,
}
pathlib.Path(out_path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
PY
echo "verify-mlx-wheel-omlx-suite: PASS receipt written to $out_receipt" >&2
