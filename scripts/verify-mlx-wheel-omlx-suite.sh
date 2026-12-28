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
#     [--out-log <path/to/omlx-main.log>] \
#     [--work-dir <dir>]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
wheel=""
commit_sha=""
out_receipt=""
out_log=""
work_dir=""

usage() {
  cat >&2 <<'EOF'
usage: scripts/verify-mlx-wheel-omlx-suite.sh \
  --wheel <path/to/cp312.whl> \
  --commit <40-hex> \
  --out-receipt <path/to/omlx-suite-receipt.json> \
  [--out-log <path/to/omlx-main.log>] \
  [--work-dir <dir>]
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) wheel="${2:-}"; shift 2 ;;
    --commit) commit_sha="${2:-}"; shift 2 ;;
    --out-receipt) out_receipt="${2:-}"; shift 2 ;;
    --out-log) out_log="${2:-}"; shift 2 ;;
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
work_dir="$(cd "$work_dir" && pwd -P)"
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

main_log="$work_dir/omlx-out/omlx-main.log"
[[ -f "$main_log" ]] || { echo "verify-mlx-wheel-omlx-suite: missing $main_log" >&2; exit 1; }
if [[ -n "$out_log" ]]; then
  mkdir -p "$(dirname "$out_log")"
  cp "$main_log" "$out_log"
fi

omlx_commit="$(git -C "$work_dir/omlx-src" rev-parse HEAD)"
skip_tsv="$repo_root/scripts/abi/compat-suites/omlx-skip.tsv"
exp_tsv="$repo_root/scripts/abi/compat-suites/omlx-expected-failures.tsv"

mkdir -p "$(dirname "$out_receipt")"
"$py" -I - "$out_receipt" "$commit_sha" "$whl_name" "$whl_sha" "$mlx_ver" "$omlx_commit" "$skip_tsv" "$exp_tsv" "$main_log" <<'PY'
import hashlib, json, pathlib, re, sys

(
    out_path, commit_sha, whl_name, whl_sha, mlx_ver,
    omlx_commit, skip_tsv_s, exp_tsv_s, main_log_s,
) = sys.argv[1:10]

def tsv_stats(p: pathlib.Path) -> tuple[str, int]:
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln and not ln.startswith("#")]
    return sha, max(0, len(lines) - 1)

skip_sha, skip_count = tsv_stats(pathlib.Path(skip_tsv_s))
exp_sha, exp_count = tsv_stats(pathlib.Path(exp_tsv_s))

summary_re = re.compile(r"\b\d+\s+(?:passed|failed|error|errors|skipped|xfailed)\b.*\bin\s+\d+(?:\.\d+)?s\b")
log_lines = pathlib.Path(main_log_s).read_text(encoding="utf-8", errors="replace").splitlines()
summary_line = ""
for ln in reversed(log_lines):
    if summary_re.search(ln):
        summary_line = ln.strip().strip("=").strip()
        break
if not summary_line:
    sys.exit("verify-mlx-wheel-omlx-suite: could not extract pytest summary from omlx-main.log")

receipt = {
    "suite": "omlx",
    "result": "PASS",
    "quicksilver_commit": commit_sha,
    "omlx_commit": omlx_commit,
    "python": "cp312",
    "mlx_version": mlx_ver,
    "wheel_name": whl_name,
    "wheel_sha256": whl_sha,
    "skip_tsv_sha256": skip_sha,
    "skip_count": skip_count,
    "expected_failures_tsv_sha256": exp_sha,
    "expected_failure_count": exp_count,
    "pytest_summary": summary_line,
}
pathlib.Path(out_path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
PY
echo "verify-mlx-wheel-omlx-suite: PASS receipt written to $out_receipt" >&2
