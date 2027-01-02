#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single GPU verification owner for built `mlx-0.33.0+quicksilver.<N>` macOS
# arm64 wheels (runs on bare-metal Apple Silicon hardware, macOS `MIN_MACOS` or newer, against the
# exact wheel files produced by `scripts/package-mlx-wheel.sh`):
#   - For EVERY wheel (`cp312` plus each `--extra-wheel` `cp311`/`cp313`):
#     1. Clean empty-HOME, zero-Zig, zero-Xcode `pip install --no-deps --no-index`,
#        zero-dependency `import mlx` + `METADATA` commit check + live GPU Metal op +
#        oldest macOS of the wheel (`scripts/mlx-wheel-min-macos.py`).
#     2. Hash-pinned `numpy==2.3.5` install (from `scripts/ci/compat-suites.requirements.txt`)
#        followed by `bindings/mlx/tests/smoke_test.py selfcheck` in the same empty HOME.
#   - `--wheel <cp312.whl>`: runs the whole oMLX compatibility pytest suite via
#     `scripts/ci/check-compat-suites.py --suite omlx`.
#   - `--extra-wheel <cp311.whl|cp313.whl>` (repeatable): for each additional
#     Python ABI, runs the full MLX Python parity suite (`--suite mlx`) plus
#     oMLX's model-loading tests (`tests/test_model_loading.py`,
#     `tests/test_mlx_lm_sharded_load.py`).
#
# Emits `omlx-suite-receipt.json` (and optionally an annotated tag message via
# `--out-tag-message`) naming the Quicksilver commit, optional `--build-run-id`,
# and the exact SHA-256 of every verified wheel. `scripts/prepare-mlx-wheel-release.sh`
# refuses to publish without a matching receipt covering all three ABIs.
#
# Usage:
#   scripts/verify-mlx-wheel-omlx-suite.sh \
#     --wheel <path/to/mlx-...-cp312-cp312-macosx_27_0_arm64.whl> \
#     --commit <40-hex> \
#     --out-receipt <path/to/omlx-suite-receipt.json> \
#     [--extra-wheel <path/to/cp311.whl>]... \
#     [--build-run-id <github-actions-run-id>] \
#     [--out-tag-message <path/to/tag-msg.txt>] \
#     [--out-log <path/to/omlx-main.log>] \
#     [--out-log-dir <dir>] \
#     [--work-dir <dir>]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/package-lib.sh
source "$repo_root/scripts/package-lib.sh"
macos_min="$(qs_pkg_min_macos verify-mlx-wheel-omlx-suite "$repo_root")"
wheel=""
commit_sha=""
out_receipt=""
out_tag_message=""
build_run_id=""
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
  [--build-run-id <github-actions-run-id>] \
  [--out-tag-message <path/to/tag-msg.txt>] \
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
    --build-run-id) build_run_id="${2:-}"; shift 2 ;;
    --out-receipt) out_receipt="${2:-}"; shift 2 ;;
    --out-tag-message) out_tag_message="${2:-}"; shift 2 ;;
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
if [[ -n "$build_run_id" && ! "$build_run_id" =~ ^[1-9][0-9]*$ ]]; then
  echo "verify-mlx-wheel-omlx-suite: invalid --build-run-id: '$build_run_id' (expected positive integer)" >&2
  exit 2
fi

wheel="$(cd "$(dirname "$wheel")" && pwd -P)/$(basename "$wheel")"
whl_name="$(basename "$wheel")"
whl_sha="$(shasum -a 256 "$wheel" | awk '{print $1}')"

unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1

# Run clean empty-HOME, zero-Zig, zero-Xcode pip install, zero-dep wheel smoke + check of the
# oldest macOS + hash-pinned numpy install + smoke_test.py selfcheck on one exact wheel file.
verify_empty_home_and_selfcheck() {
  local cp_tag="$1" base_py="$2" whl_path="$3" want_ver="$4" want_commit="$5" stage_dir="$6"
  local install_venv="$stage_dir/install-venv"
  local empty_home="$stage_dir/empty-home"
  local numpy_req="$stage_dir/numpy.req"
  local site_dir=""

  mkdir -p "$empty_home"
  "$base_py" -I -m venv "$install_venv"
  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I -m pip install -q --no-deps --no-index "$whl_path"

  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I - "$want_ver" "$want_commit" <<'PY'
import importlib.metadata as im
import sys
import mlx.core as mx

want_ver, want_commit = sys.argv[1:3]
assert mx.__version__ == want_ver, f"mx.__version__={mx.__version__!r} != {want_ver!r}"
assert im.version("mlx") == want_ver, f"dist version={im.version('mlx')!r} != {want_ver!r}"
meta_text = str(im.metadata("mlx"))
assert want_commit in meta_text, f"quicksilver commit {want_commit} missing from METADATA"

a = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
b = mx.array([4.0, 5.0, 6.0], dtype=mx.float32)
c = a + b
mx.eval(c)
assert c.tolist() == [5.0, 7.0, 9.0], c.tolist()
print(f"empty-HOME zero-dep smoke PASS: {mx.__version__} ({mx.__file__})")
PY

  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I "$repo_root/scripts/mlx-wheel-min-macos.py" "$macos_min"

  # Install hash-pinned numpy==2.3.5 from compat-suites.requirements.txt AFTER zero-dep smoke passes.
  "$base_py" -I - "$repo_root/scripts/ci/compat-suites.requirements.txt" "$numpy_req" <<'PY'
import pathlib, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
lines = src.read_text(encoding="utf-8").splitlines()
out = []
capture = False
for line in lines:
    stripped = line.strip()
    if not capture:
        if stripped.startswith("numpy=="):
            capture = True
            out.append(line)
            if not stripped.endswith("\\"):
                break
    else:
        out.append(line)
        if not stripped.endswith("\\"):
            break
if not out or not any("--hash=sha256:" in ln for ln in out):
    sys.exit(f"verify-mlx-wheel-omlx-suite: could not find hash-pinned numpy entry in {src}")
dst.write_text("\n".join(out) + "\n", encoding="utf-8")
PY

  "$install_venv/bin/python" -I -m pip install -q --no-deps --only-binary=:all: --require-hashes -r "$numpy_req"
  site_dir="$("$install_venv/bin/python" -I -c 'import site; print(site.getsitepackages()[0])')"
  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I "$repo_root/bindings/mlx/tests/smoke_test.py" selfcheck "$site_dir"
  echo "verify-mlx-wheel-omlx-suite: empty-HOME install + selfcheck PASS ($cp_tag)" >&2
}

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

# Clean empty-HOME install + zero-dep smoke + selfcheck on the exact cp312 wheel.
verify_empty_home_and_selfcheck "cp312" "$inputs/python/bin/python3.12" "$wheel" "$mlx_ver" "$commit_sha" "$work_dir/empty-home-cp312"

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

  # 1. Clean empty-HOME install + zero-dep smoke + selfcheck on this exact wheel.
  verify_empty_home_and_selfcheck "$extra_cp" "$extra_inputs/python/bin/python${extra_py_ver}" "$extra_whl" "$emlx_ver" "$commit_sha" "$ework/empty-home"

  # 2. Full MLX Python parity suite on this exact wheel.
  TIKTOKEN_ENCODINGS_BASE="$extra_inputs/vocab" \
    "$epy" "$repo_root/scripts/ci/check-compat-suites.py" \
      --suite mlx \
      --python "$epy" \
      --tests-dir "$ework/mlx-tests" \
      --out-dir "$ework/mlx-out"

  # 3. oMLX model-loading tests on this exact wheel (0 expected failures / skips).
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
    "$ml_log" \
    "$ework/mlx-out/skip-failures.json" <<'PY'
import collections, hashlib, json, pathlib, re, sys

out_path, py_tag, whl_name, whl_sha, mlx_ver, skip_tsv_s, exp_tsv_s, ml_log_s, skip_failures_s = sys.argv[1:10]
skip_failures = json.loads(pathlib.Path(skip_failures_s).read_text(encoding="utf-8"))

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
    "empty_home_install": "PASS",
    "selfcheck": "PASS",
    "mlx_suite": {
        "result": "PASS",
        "skip_tsv_sha256": skip_sha,
        "skip_count": skip_cnt,
        # {error of a skipped test: number of tests with it}
        "skip_failures": dict(sorted(collections.Counter(e for errors in skip_failures.values() for e in errors).items())),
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
  echo "verify-mlx-wheel-omlx-suite: $extra_cp empty-HOME + selfcheck + MLX parity + oMLX model-loading PASS" >&2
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
  "$extra_records_dir" \
  "$build_run_id" \
  "$out_tag_message" \
  "$work_dir/omlx-out/skip-failures.json" <<'PY'
import collections, hashlib, json, pathlib, re, sys

(
    out_path, commit_sha, whl_name, whl_sha, mlx_ver,
    omlx_commit, skip_tsv_s, exp_tsv_s, main_log_s, extra_dir_s,
    build_run_id_s, out_tag_msg_s, skip_failures_s,
) = sys.argv[1:14]
skip_failures = json.loads(pathlib.Path(skip_failures_s).read_text(encoding="utf-8"))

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
    "verified": True,
    "quicksilver_commit": commit_sha,
    "omlx_commit": omlx_commit,
    "python": "cp312",
    "mlx_version": mlx_ver,
    "wheel_name": whl_name,
    "wheel_sha256": whl_sha,
    "empty_home_install": "PASS",
    "selfcheck": "PASS",
    "skip_tsv_sha256": skip_sha,
    "skip_count": skip_count,
    # {error of a skipped test: number of tests with it}
    "skip_failures": dict(sorted(collections.Counter(e for errors in skip_failures.values() for e in errors).items())),
    "expected_failures_tsv_sha256": exp_sha,
    "expected_failure_count": exp_count,
    "pytest_summary": summary_line,
}
if build_run_id_s:
    receipt["build_run_id"] = int(build_run_id_s)
if extra_records:
    receipt["extra_wheels"] = extra_records

receipt_text = json.dumps(receipt, indent=2) + "\n"
pathlib.Path(out_path).write_text(receipt_text, encoding="utf-8")

if out_tag_msg_s:
    tag_msg_path = pathlib.Path(out_tag_msg_s)
    tag_msg_path.parent.mkdir(parents=True, exist_ok=True)
    tag_msg = (
        f"Release mlx {mlx_ver} (quicksilver {commit_sha[:12]})\n\n"
        "---BEGIN OMLX-SUITE-RECEIPT---\n"
        f"{receipt_text}"
        "---END OMLX-SUITE-RECEIPT---\n"
    )
    tag_msg_path.write_text(tag_msg, encoding="utf-8")
PY
echo "verify-mlx-wheel-omlx-suite: PASS verified receipt written to $out_receipt" >&2
