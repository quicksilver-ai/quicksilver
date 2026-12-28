#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Verify built `mlx-0.33.0+quicksilver.<N>` macOS arm64 wheels and emit the
# `omlx-suite-receipt.json` required by `scripts/prepare-mlx-wheel-release.sh`:
#   - `--wheel <cp312.whl>`: runs the whole oMLX compatibility pytest suite via
#     `scripts/ci/check-compat-suites.py --suite omlx`.
#   - `--extra-wheel <cp311.whl|cp313.whl>` (repeatable): for each additional
#     Python ABI, runs the full MLX Python parity suite (`--suite mlx`) plus
#     oMLX's model-loading tests (`tests/test_model_loading.py`,
#     `tests/test_mlx_lm_sharded_load.py`).
#
# Reuses `scripts/ci/compat-suites.sh prepare [--python 3.11|3.12|3.13]` and
# `scripts/ci/check-compat-suites.py` so every ABI uses the single pinned
# compat-suite owner.
#
# Usage:
#   scripts/verify-mlx-wheel-omlx-suite.sh \
#     --wheel <path/to/mlx-...-cp312-cp312-macosx_27_0_arm64.whl> \
#     --commit <40-hex> \
#     --out-receipt <path/to/omlx-suite-receipt.json> \
#     [--extra-wheel <path/to/cp311.whl>]... \
#     [--out-log <path/to/omlx-main.log>] \
#     [--out-log-dir <dir>] \
#     [--work-dir <dir>]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
wheel=""
commit_sha=""
out_receipt=""
out_log=""
out_log_dir=""
work_dir=""
extra_wheels=()

usage() {
  cat >&2 <<'EOF'
usage: scripts/verify-mlx-wheel-omlx-suite.sh \
  --wheel <path/to/cp312.whl> \
  --commit <40-hex> \
  --out-receipt <path/to/omlx-suite-receipt.json> \
  [--extra-wheel <path/to/cp311.whl>]... \
  [--out-log <path/to/omlx-main.log>] \
  [--out-log-dir <dir>] \
  [--work-dir <dir>]
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel) wheel="${2:-}"; shift 2 ;;
    --extra-wheel) extra_wheels+=("${2:-}"); shift 2 ;;
    --commit) commit_sha="${2:-}"; shift 2 ;;
    --out-receipt) out_receipt="${2:-}"; shift 2 ;;
    --out-log) out_log="${2:-}"; shift 2 ;;
    --out-log-dir) out_log_dir="${2:-}"; shift 2 ;;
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

inputs="$(bash "$repo_root/scripts/ci/compat-suites.sh" prepare --python 3.12)"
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
if [[ -n "$out_log_dir" ]]; then
  mkdir -p "$out_log_dir"
  cp "$main_log" "$out_log_dir/cp312-omlx-main.log"
fi

extra_records_dir="$work_dir/extra-records"
mkdir -p "$extra_records_dir"
mlx_skip_tsv="$repo_root/scripts/abi/compat-suites/mlx-skip.tsv"
mlx_exp_tsv="$repo_root/scripts/abi/compat-suites/mlx-expected-failures.tsv"

for extra_whl in "${extra_wheels[@]+"${extra_wheels[@]}"}"; do
  [[ -f "$extra_whl" ]] || { echo "verify-mlx-wheel-omlx-suite: missing --extra-wheel: $extra_whl" >&2; exit 1; }
  extra_whl="$(cd "$(dirname "$extra_whl")" && pwd -P)/$(basename "$extra_whl")"
  extra_name="$(basename "$extra_whl")"
  extra_sha="$(shasum -a 256 "$extra_whl" | awk '{print $1}')"

  case "$extra_name" in
    *-cp311-cp311-*) extra_py_ver="3.11"; extra_cp="cp311" ;;
    *-cp313-cp313-*) extra_py_ver="3.13"; extra_cp="cp313" ;;
    *)
      echo "verify-mlx-wheel-omlx-suite: unsupported --extra-wheel ABI in '$extra_name' (expected cp311 or cp313)" >&2
      exit 1
      ;;
  esac

  extra_inputs="$(bash "$repo_root/scripts/ci/compat-suites.sh" prepare --python "$extra_py_ver")"
  [[ -d "$extra_inputs/python" && -d "$extra_inputs/mlx/python/tests" && -d "$extra_inputs/omlx" ]] || {
    echo "verify-mlx-wheel-omlx-suite: incomplete compat-suites inputs for Python $extra_py_ver at $extra_inputs" >&2
    exit 1
  }

  ework="$work_dir/extra-$extra_cp"
  mkdir -p "$ework/home"
  cp -Rpc "$extra_inputs/python" "$ework/python"
  cp -Rpc "$extra_inputs/mlx/python/tests" "$ework/mlx-tests"
  cp -Rpc "$extra_inputs/omlx" "$ework/omlx-src"

  epy="$ework/python/bin/python${extra_py_ver}"
  esite="$ework/python/lib/python${extra_py_ver}/site-packages"

  "$epy" -I -m pip install -q --no-deps --no-index "$extra_whl"
  "$epy" -I -m pip install -q --no-deps --no-build-isolation --no-index -e "$ework/omlx-src"

  ever_out="$(cd / && env -i PATH=/usr/bin:/bin HOME="$ework/home" "$epy" -I -c 'import importlib.metadata as im, mlx.core as mx; assert mx.__version__ == im.version("mlx"); print(mx.__version__, mx.__file__)')"
  emlx_ver="${ever_out%% *}"
  [[ "$emlx_ver" == "$mlx_ver" ]] || {
    echo "verify-mlx-wheel-omlx-suite: $extra_cp version '$emlx_ver' != cp312 '$mlx_ver'" >&2
    exit 1
  }
  case "$ever_out" in
    *+quicksilver*" $esite/mlx/"*) echo "verify-mlx-wheel-omlx-suite: installed ($extra_cp) $ever_out" >&2 ;;
    *) echo "verify-mlx-wheel-omlx-suite: unexpected $extra_cp mlx runtime: $ever_out" >&2; exit 1 ;;
  esac

  # 1. Full MLX Python parity suite on this exact wheel.
  TIKTOKEN_ENCODINGS_BASE="$extra_inputs/vocab" \
    "$epy" "$repo_root/scripts/ci/check-compat-suites.py" \
      --suite mlx \
      --python "$epy" \
      --tests-dir "$ework/mlx-tests" \
      --out-dir "$ework/mlx-out"

  # 2. oMLX model-loading tests on this exact wheel (0 expected failures / skips).
  ml_log="$ework/omlx-model-loading.log"
  (
    cd "$ework/omlx-src"
    HOME="$ework/home" \
    PYTHONPATH="$ework/omlx-src" \
    TIKTOKEN_ENCODINGS_BASE="$extra_inputs/vocab" \
      "$epy" -m pytest -q -p no:cacheprovider \
        tests/test_model_loading.py tests/test_mlx_lm_sharded_load.py \
        -m "not slow and not integration"
  ) > "$ml_log" 2>&1 || {
    tail -40 "$ml_log" >&2
    echo "verify-mlx-wheel-omlx-suite: $extra_cp oMLX model-loading tests failed" >&2
    exit 1
  }

  if [[ -n "$out_log_dir" ]]; then
    cp "$ml_log" "$out_log_dir/${extra_cp}-omlx-model-loading.log"
    if [[ -f "$ework/mlx-out/failures.txt" ]]; then
      cp "$ework/mlx-out/failures.txt" "$out_log_dir/${extra_cp}-mlx-failures.txt"
    fi
  fi

  "$epy" -I - \
    "$extra_records_dir/${extra_cp}.json" \
    "$extra_cp" \
    "$extra_name" \
    "$extra_sha" \
    "$emlx_ver" \
    "$mlx_skip_tsv" \
    "$mlx_exp_tsv" \
    "$ml_log" <<'PY'
import hashlib, json, pathlib, re, sys

out_path, py_tag, whl_name, whl_sha, mlx_ver, skip_tsv_s, exp_tsv_s, ml_log_s = sys.argv[1:9]

def tsv_stats(p: pathlib.Path) -> tuple[str, int]:
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln and not ln.startswith("#")]
    return sha, max(0, len(lines) - 1)

skip_sha, skip_cnt = tsv_stats(pathlib.Path(skip_tsv_s))
exp_sha, exp_cnt = tsv_stats(pathlib.Path(exp_tsv_s))
summary_re = re.compile(r"\b\d+\s+passed\b.*\bin\s+\d+(?:\.\d+)?s\b")
ml_summary = ""
for ln in reversed(pathlib.Path(ml_log_s).read_text(encoding="utf-8", errors="replace").splitlines()):
    if summary_re.search(ln):
        ml_summary = ln.strip().strip("=").strip()
        break
if not ml_summary:
    sys.exit(f"verify-mlx-wheel-omlx-suite: missing pytest summary in {ml_log_s}")

rec = {
    "python": py_tag,
    "mlx_version": mlx_ver,
    "wheel_name": whl_name,
    "wheel_sha256": whl_sha,
    "mlx_suite": {
        "result": "PASS",
        "skip_tsv_sha256": skip_sha,
        "skip_count": skip_cnt,
        "expected_failures_tsv_sha256": exp_sha,
        "expected_failure_count": exp_cnt,
    },
    "omlx_model_loading": {
        "result": "PASS",
        "tests": ["tests/test_model_loading.py", "tests/test_mlx_lm_sharded_load.py"],
        "pytest_summary": ml_summary,
    },
}
pathlib.Path(out_path).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
PY
  echo "verify-mlx-wheel-omlx-suite: $extra_cp MLX parity + oMLX model-loading PASS" >&2
done

omlx_commit="$(git -C "$work_dir/omlx-src" rev-parse HEAD)"
skip_tsv="$repo_root/scripts/abi/compat-suites/omlx-skip.tsv"
exp_tsv="$repo_root/scripts/abi/compat-suites/omlx-expected-failures.tsv"

mkdir -p "$(dirname "$out_receipt")"
"$py" -I - \
  "$out_receipt" \
  "$commit_sha" \
  "$whl_name" \
  "$whl_sha" \
  "$mlx_ver" \
  "$omlx_commit" \
  "$skip_tsv" \
  "$exp_tsv" \
  "$main_log" \
  "$extra_records_dir" <<'PY'
import hashlib, json, pathlib, re, sys

(
    out_path, commit_sha, whl_name, whl_sha, mlx_ver,
    omlx_commit, skip_tsv_s, exp_tsv_s, main_log_s, extra_dir_s,
) = sys.argv[1:11]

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

extra_records = [
    json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(pathlib.Path(extra_dir_s).glob("*.json"))
]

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
if extra_records:
    receipt["extra_wheels"] = extra_records

pathlib.Path(out_path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
PY
echo "verify-mlx-wheel-omlx-suite: PASS receipt written to $out_receipt" >&2
