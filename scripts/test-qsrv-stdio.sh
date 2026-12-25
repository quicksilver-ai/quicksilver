#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regression test for #1075: qsrv stdout/stderr must use streaming writers
# (`writerStreaming`) so redirected files keep the startup line ahead of later
# output and `>>` appends preserve existing file contents.

set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

qsrv_bin="${1:?usage: test-qsrv-stdio.sh <path-to-qsrv>}"
if [ ! -x "$qsrv_bin" ]; then
  echo "test-qsrv-stdio.sh: qsrv binary not executable: $qsrv_bin" >&2
  exit 1
fi

case "$qsrv_bin" in
  /*) ;;
  *) qsrv_bin="$(cd -- "$(dirname -- "$qsrv_bin")" && pwd)/$(basename -- "$qsrv_bin")" ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# Deterministic declared device profile so the test works on both macOS and
# CPU-only Linux without depending on host GPU hardware.
cat > "$tmp/device.yaml" <<'EOF'
device_id: apple-m4
name: Apple M4
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
endpoints: [metal, cpu]
EOF

mkdir -p "$tmp/empty"

# Test 1: stderr redirected to a regular file must preserve the startup line
# (naming device, backend, and recipe) followed by the later error output.
err_file="$tmp/stderr.log"
set +e
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --engine builtin --model "$tmp/nonexistent-model" \
    >"$tmp/stdout.log" 2>"$err_file"
)
rc=$?
set -e

if [ "$rc" -eq 0 ]; then
  echo "FAIL test 1: expected non-zero exit for nonexistent model" >&2
  exit 1
fi

if ! grep -Fq "qsrv: device " "$err_file"; then
  echo "FAIL test 1: startup line missing from redirected stderr file:" >&2
  cat "$err_file" >&2
  exit 1
fi

if ! grep -Fq "backend metal" "$err_file"; then
  echo "FAIL test 1: backend missing from startup line in redirected stderr file:" >&2
  cat "$err_file" >&2
  exit 1
fi

if ! grep -Fq "metal/default" "$err_file"; then
  echo "FAIL test 1: recipe name missing from startup line in redirected stderr file:" >&2
  cat "$err_file" >&2
  exit 1
fi

# Verify startup line appears BEFORE the later error line (not overwritten).
start_line="$(grep -n -m1 "qsrv: device " "$err_file" | cut -d: -f1)"
later_line="$(grep -n "qsrv: " "$err_file" | tail -n 1 | cut -d: -f1)"
if [ -z "$start_line" ] || [ -z "$later_line" ] || [ "$later_line" -le "$start_line" ]; then
  echo "FAIL test 1: expected startup line (line $start_line) followed by later output (line $later_line):" >&2
  cat "$err_file" >&2
  exit 1
fi
echo "PASS test 1: redirected stderr keeps startup line (line $start_line) followed by later output (line $later_line)"

# Test 2: `qsrv recipe show` with `>>` onto an existing file must preserve
# the pre-existing file content and append the recipe show output after it.
out_file="$tmp/recipe-show.log"
sentinel="SENTINEL_EXISTING_CONTENT_LINE_1075"
printf '%s\n' "$sentinel" > "$out_file"

(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" recipe show --engine builtin \
    >>"$out_file" 2>"$tmp/recipe-show.err"
)

first_line="$(head -n 1 "$out_file")"
if [ "$first_line" != "$sentinel" ]; then
  echo "FAIL test 2: pre-existing content was overwritten (line 1='$first_line', expected '$sentinel'):" >&2
  head -n 10 "$out_file" >&2
  exit 1
fi

if ! grep -Fq "metal/default" "$out_file"; then
  echo "FAIL test 2: appended recipe show output missing from $out_file:" >&2
  cat "$out_file" >&2
  exit 1
fi
echo "PASS test 2: qsrv recipe show >> existing file preserved pre-existing content and appended output"

# Test 3: shared redirected stdout (`(printf ...; qsrv recipe show) > file`)
# must keep the earlier command's output followed by recipe show output in order.
shared_file="$tmp/shared-stdout.log"
shared_first="SHARED_FD_FIRST_LINE_1075"
(
  cd "$tmp/empty"
  printf '%s\n' "$shared_first"
  env -u QPK_DEVICE -u QSRV_RECIPE \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" recipe show --engine builtin
) >"$shared_file" 2>"$tmp/shared-stdout.err"

shared_line1="$(head -n 1 "$shared_file")"
if [ "$shared_line1" != "$shared_first" ]; then
  echo "FAIL test 3: shared-fd output was overwritten (line 1='$shared_line1', expected '$shared_first'):" >&2
  head -n 10 "$shared_file" >&2
  exit 1
fi

shared_recipe_line="$(grep -n -m1 "metal/default" "$shared_file" | cut -d: -f1)"
if [ -z "$shared_recipe_line" ] || [ "$shared_recipe_line" -le 1 ]; then
  echo "FAIL test 3: recipe show output missing or not after line 1 (line=$shared_recipe_line):" >&2
  cat "$shared_file" >&2
  exit 1
fi
echo "PASS test 3: shared redirected stdout kept first command (line 1) followed by recipe show (line $shared_recipe_line)"

# Test 4 (#1656): an engine that declares its options. `recipe help` lists them,
# and a wrong option stops qsrv before it opens the tokenizer.
cat > "$tmp/engine.c" <<'EOF'
#include <stddef.h>
#include <stdint.h>
#include <string.h>
size_t qs_engine_options_schema_v1(uint8_t *out, size_t cap) {
  static const char list[] =
      "{\"schema\":1,\"options\":[{\"name\":\"prefill_chunk\",\"type\":\"integer\","
      "\"default\":512,\"min\":1,\"help\":\"Prompt tokens per chunk.\"}]}";
  if (out && cap >= sizeof(list) - 1) memcpy(out, list, sizeof(list) - 1);
  return sizeof(list) - 1;
}
EOF
cc -shared -fPIC "$tmp/engine.c" -o "$tmp/libengine.so"

run_with_engine() {
  (
    cd "$tmp/empty"
    env -u QPK_DEVICE -u QSRV_RECIPE \
      QUICKDEVICE_FILE="$tmp/device.yaml" \
      QUICKSILVER_ENDPOINT=metal \
      "$qsrv_bin" "$@"
  ) >"$tmp/engine.log" 2>&1
}

expect_line() {
  if ! grep -Fq -- "$1" "$tmp/engine.log"; then
    echo "FAIL test 4: expected '$1' in:" >&2
    cat "$tmp/engine.log" >&2
    exit 1
  fi
}

run_with_engine recipe help --engine "$tmp/libengine.so"
expect_line "Prompt tokens per chunk."
expect_line "Default: 512 (min: 1)"

run_with_engine recipe help --engine "$tmp/missing.so"
expect_line "missing or cannot be loaded"

if run_with_engine --engine "$tmp/libengine.so" --model "$tmp/empty" --engine-options '{"prefil_chunk":1}'; then
  echo "FAIL test 4: qsrv accepted an unknown engine option" >&2
  exit 1
fi
expect_line 'unknown engine option "prefil_chunk"; the engine accepts: prefill_chunk (set in --engine-options)'
if grep -Fq "tokenizer" "$tmp/engine.log"; then
  echo "FAIL test 4: qsrv opened the tokenizer before it refused the option:" >&2
  cat "$tmp/engine.log" >&2
  exit 1
fi

if run_with_engine --engine "$tmp/libengine.so" --model "$tmp/empty" --engine-options '{"prefill_chunk":1}'; then
  echo "FAIL test 4: qsrv started without a tokenizer" >&2
  exit 1
fi
expect_line "tokenizer"
echo "PASS test 4: recipe help lists the engine's options and a wrong option is refused before the tokenizer"
