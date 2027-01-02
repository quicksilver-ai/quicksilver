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
export QUICKPACK_HOME="$tmp/qpk-home"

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

# Test 4 (#1618): a qsrv process holding an in-flight request receives SIGINT twice;
# the first SIGINT starts graceful drain (process stays alive while the held request
# has not finished) and the second SIGINT forces immediate exit with code 130.
sig_cc="${CC:-cc}"
if command -v "$sig_cc" >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  sig_dir="$tmp/sig1618"
  mkdir -p "$sig_dir/model"
  cat > "$sig_dir/model/tokenizer.json" <<'EOF'
{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
  "post_processor": null,
  "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "c": 2},
    "merges": []
  }
}
EOF
  cat > "$sig_dir/hold_engine.c" <<EOF
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "quickengine.h"

static uint8_t g_dummy = 1;
static bool hold_probe(QsStr md, QsStr cfg, QsVerdict* out) {
  (void)md; (void)cfg;
  memset(out, 0, sizeof(*out));
  return true;
}
static QsVerdict hold_load_bytes(const QsOpen* o, uint64_t* bytes) {
  (void)o;
  *bytes = 64;
  QsVerdict v; memset(&v, 0, sizeof(v)); return v;
}
static void* hold_open(const QsOpen* o, QsInfo* info, QsVerdict* out) {
  (void)o;
  memset(info, 0, sizeof(*info));
  info->size = sizeof(QsInfo);
  info->vocab_size = 16;
  info->threading = QS_THREADING_OWN_THREAD;
  info->context_window = 64;
  info->max_concurrent = 4;
  memcpy(info->name, "hold-sig", 9);
  memcpy(info->version, "0.1", 4);
  memset(out, 0, sizeof(*out));
  return &g_dummy;
}
static void hold_close(void* e) { (void)e; }
static QsVerdict hold_submit(void* e, uint64_t id, const QsRequest* r, QsSink sink) {
  (void)e; (void)id; (void)r; (void)sink;
  /* Intentionally never deliver .finished so graceful drain stays blocked until 2nd SIGINT. */
  FILE* f = fopen("$sig_dir/submitted", "wb");
  if (f) { fputc('1', f); fclose(f); }
  QsVerdict v; memset(&v, 0, sizeof(v)); return v;
}
static void hold_cancel(void* e, uint64_t id) { (void)e; (void)id; }
static void hold_status(void* e, QsStatus* out) { (void)e; memset(out, 0, sizeof(*out)); out->size = sizeof(*out); }
static void hold_memory(void* e, QsMemory* out) { (void)e; memset(out, 0, sizeof(*out)); out->size = sizeof(*out); }

int qs_engine_plugin_init_v2(QsEngine* out, uint32_t cap, uint32_t* written) {
  if (!out || !written || cap < sizeof(QsEngine)) return -1;
  memset(out, 0, sizeof(*out));
  out->size = sizeof(QsEngine);
  out->version = QS_ENGINE_ABI_VERSION;
  out->probe = hold_probe;
  out->load_bytes = hold_load_bytes;
  out->open = hold_open;
  out->close = hold_close;
  out->submit = hold_submit;
  out->cancel = hold_cancel;
  out->status = hold_status;
  out->memory = hold_memory;
  *written = sizeof(QsEngine);
  return 0;
}
EOF
  if [ "$(uname -s)" = "Darwin" ]; then
    sig_lib="$sig_dir/libhold_engine.dylib"
    "$sig_cc" -shared -fPIC -I "$root/packages/quickengine/include" -o "$sig_lib" "$sig_dir/hold_engine.c"
  else
    sig_lib="$sig_dir/libhold_engine.so"
    "$sig_cc" -shared -fPIC -I "$root/packages/quickengine/include" -o "$sig_lib" "$sig_dir/hold_engine.c"
  fi

  sig_err="$sig_dir/qsrv.err"
  (
    cd "$tmp/empty"
    exec env -u QPK_DEVICE -u QSRV_RECIPE \
      QUICKDEVICE_FILE="$tmp/device.yaml" \
      QUICKSILVER_ENDPOINT=metal \
      "$qsrv_bin" --engine "$sig_lib" --model "$sig_dir/model" --host 127.0.0.1 --port 0
  ) >"$sig_dir/qsrv.out" 2>"$sig_err" &
  qsrv_pid=$!

  sig_port=""
  for _ in $(seq 1 100); do
    if ! kill -0 "$qsrv_pid" 2>/dev/null; then
      echo "FAIL test 4: qsrv exited before listening:" >&2
      cat "$sig_err" >&2
      exit 1
    fi
    sig_port="$(sed -n 's/.*listening=127\.0\.0\.1:\([0-9][0-9]*\).*/\1/p' "$sig_err" | head -n 1)"
    if [ -n "$sig_port" ]; then break; fi
    sleep 0.05
  done
  if [ -z "$sig_port" ]; then
    kill -KILL "$qsrv_pid" 2>/dev/null || true
    echo "FAIL test 4: qsrv did not print listening port:" >&2
    cat "$sig_err" >&2
    exit 1
  fi

  # The model directory of this test has no chat template, and qsrv says so at the start (#2079).
  if ! grep -Fq "qsrv: the model has no chat template" "$sig_err" || ! grep -Fq -- "--chat-template <file>" "$sig_err"; then
    kill -KILL "$qsrv_pid" 2>/dev/null || true
    echo "FAIL test 4: the start does not name the missing chat template and the option for one:" >&2
    cat "$sig_err" >&2
    exit 1
  fi

  python3 - "$sig_port" <<'PY' &
import socket, sys, time
port = int(sys.argv[1])
s = socket.create_connection(("127.0.0.1", port), timeout=5)
body = b'{"model":"hold-sig","prompt":"a","max_tokens":4}'
req = (
    b"POST /v1/completions HTTP/1.1\r\n"
    + f"Host: 127.0.0.1:{port}\r\n".encode()
    + b"Content-Type: application/json\r\n"
    + f"Content-Length: {len(body)}\r\n\r\n".encode()
    + body
)
s.sendall(req)
try:
    s.recv(4096)
except Exception:
    pass
time.sleep(10)
PY
  client_pid=$!

  for _ in $(seq 1 100); do
    if [ -f "$sig_dir/submitted" ]; then break; fi
    sleep 0.05
  done
  if [ ! -f "$sig_dir/submitted" ]; then
    kill -KILL "$qsrv_pid" "$client_pid" 2>/dev/null || true
    echo "FAIL test 4: held request was never submitted to fake engine:" >&2
    cat "$sig_err" >&2
    exit 1
  fi

  # 1st SIGINT: triggers graceful drain; process must remain alive waiting on the held request.
  kill -INT "$qsrv_pid"
  sleep 0.25
  if ! kill -0 "$qsrv_pid" 2>/dev/null; then
    kill -KILL "$client_pid" 2>/dev/null || true
    echo "FAIL test 4: first SIGINT terminated qsrv instead of entering graceful drain" >&2
    exit 1
  fi

  # 2nd SIGINT: must force immediate termination with POSIX exit status 130 (128 + SIGINT).
  kill -INT "$qsrv_pid"
  sig_rc=0
  exited=0
  for _ in $(seq 1 60); do
    if ! kill -0 "$qsrv_pid" 2>/dev/null; then
      exited=1
      break
    fi
    sleep 0.05
  done
  kill -KILL "$client_pid" 2>/dev/null || true
  wait "$client_pid" 2>/dev/null || true
  if [ "$exited" -ne 1 ]; then
    kill -KILL "$qsrv_pid" 2>/dev/null || true
    wait "$qsrv_pid" 2>/dev/null || true
    echo "FAIL test 4: second SIGINT did not terminate qsrv promptly" >&2
    exit 1
  fi
  set +e
  wait "$qsrv_pid"
  sig_rc=$?
  set -e
  if [ "$sig_rc" -ne 130 ]; then
    echo "FAIL test 4: expected exit status 130 on second SIGINT, got $sig_rc" >&2
    exit 1
  fi
  echo "PASS test 4: first SIGINT enters drain and second SIGINT exits promptly with status 130"
else
  echo "FAIL test 4: cc and python3 are required for second-SIGINT test" >&2
  exit 1
fi

# Test 5 (#1656): an engine that declares its options. `recipe help` lists them,
# and a wrong option stops qsrv before it opens the tokenizer.
cat > "$tmp/engine.c" <<'EOF'
#include <stddef.h>
#include <stdint.h>
#include <string.h>
size_t qs_engine_options_schema_v1(uint8_t *out, size_t cap) {
  static const char list[] =
      "{\"schema\":1,\"options\":[{\"name\":\"prefill_chunk\",\"type\":\"integer\","
      "\"default\":512,\"min\":1,\"help\":\"Prompt tokens per chunk.\"},"
      "{\"name\":\"cache\",\"type\":\"size\",\"default\":\"1K\",\"help\":\"Newer type.\"}]}";
  if (out && cap >= sizeof(list) - 1) memcpy(out, list, sizeof(list) - 1);
  return sizeof(list) - 1;
}
EOF
"$sig_cc" -shared -fPIC "$tmp/engine.c" -o "$tmp/libengine.so"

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
    echo "FAIL test 5: expected '$1' in:" >&2
    cat "$tmp/engine.log" >&2
    exit 1
  fi
}

run_with_engine recipe help --engine "$tmp/libengine.so"
expect_line "Prompt tokens per chunk."
expect_line "Default: 512 (min: 1)"

run_with_engine recipe help --engine "$tmp/missing.so"
expect_line "missing or cannot be loaded"

if run_with_engine --engine "$tmp/libengine.so" --model "$tmp/empty" --engine-options '{"cache":"2K","prefil_chunk":1}'; then
  echo "FAIL test 5: qsrv accepted an unknown engine option" >&2
  exit 1
fi
expect_line 'unknown engine option "prefil_chunk"; the engine accepts: prefill_chunk, cache (set in --engine-options)'
expect_line "does not know how to check engine option 'cache'"
if grep -Fq "tokenizer" "$tmp/engine.log"; then
  echo "FAIL test 5: qsrv opened the tokenizer before it refused the option:" >&2
  cat "$tmp/engine.log" >&2
  exit 1
fi

if run_with_engine --engine "$tmp/libengine.so" --model "$tmp/empty" --engine-options '{"prefill_chunk":1}'; then
  echo "FAIL test 5: qsrv started without a tokenizer" >&2
  exit 1
fi
expect_line "tokenizer"
echo "PASS test 5: recipe help lists the engine's options and a wrong option is refused before the tokenizer"

# Test 6 (#1641): `qsrv --version`, `-V`, and `version` print `qsrv <ver> (<commit>)` to stdout.
ver_out="$("$qsrv_bin" --version)"
ver_v="$("$qsrv_bin" -V)"
ver_sub="$("$qsrv_bin" version)"
if ! grep -Eq '^qsrv [0-9]+\.[0-9]+\.[0-9]+ \(([0-9a-fA-F]{7,}|unknown)\)$' <<< "$ver_out"; then
  echo "FAIL test 6: unexpected qsrv --version output: '$ver_out'" >&2
  exit 1
fi
if [ "$ver_out" != "$ver_v" ] || [ "$ver_out" != "$ver_sub" ]; then
  echo "FAIL test 6: --version / -V / version disagree: '$ver_out' vs '$ver_v' vs '$ver_sub'" >&2
  exit 1
fi
echo "PASS test 6: qsrv --version / -V / version prints '$ver_out'"

# Test 7: an engine package without recipes/ emits one clear startup line on stderr,
# keeps `recipe show --json` stdout valid JSON, and falls silent once recipes/ is present.
pkg_proj="$tmp/pkg_no_recipes_proj"
pkg_eng="$pkg_proj/.quickpack/models/demo"
mkdir -p "$pkg_eng/lib"
cp "$tmp/libengine.so" "$pkg_eng/lib/libengine.so"
cat > "$pkg_eng/quickpack.yaml" <<'YAML'
package:
  name: demo
  version: 0.1.0
  kind: model
entrypoints:
  metal:
    library: lib/libengine.so
    symbol: qs_engine_plugin_init_v2
YAML

t7_err="$tmp/t7-serve.err"
(
  cd "$pkg_proj"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --engine demo --model "$tmp/nonexistent-model" \
    --host 127.0.0.1 --port 0 \
    >"$tmp/t7-serve.out" 2>"$t7_err"
) || true
if ! grep -Fq "contains no recipes; using engine defaults" "$t7_err"; then
  echo "FAIL test 7: missing no-recipes startup note on stderr:" >&2
  cat "$t7_err" >&2
  exit 1
fi
if [ "$(grep -Fc "contains no recipes" "$t7_err")" -ne 1 ]; then
  echo "FAIL test 7: expected exactly 1 no-recipes line on stderr:" >&2
  cat "$t7_err" >&2
  exit 1
fi

t7_json="$tmp/t7-show.json"
t7_json_err="$tmp/t7-show.err"
(
  cd "$pkg_proj"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" recipe show --json --engine demo \
    >"$t7_json" 2>"$t7_json_err"
)
python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["chain"] == [], d' "$t7_json"
if ! grep -Fq "contains no recipes; using engine defaults" "$t7_json_err"; then
  echo "FAIL test 7: recipe show --json missing no-recipes note on stderr:" >&2
  cat "$t7_json_err" >&2
  exit 1
fi

mkdir -p "$pkg_eng/recipes/metal"
cat > "$pkg_eng/recipes/metal/default.yaml" <<'YAML'
recipe:
  schema: 2
  description: "Demo default"
target:
  vendor: apple
serve:
  context: 4096
YAML

t7_with_err="$tmp/t7-with-recipes.err"
(
  cd "$pkg_proj"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --engine demo --model "$tmp/nonexistent-model" \
    --host 127.0.0.1 --port 0 \
    >"$tmp/t7-with-recipes.out" 2>"$t7_with_err"
) || true
if grep -Fq "contains no recipes" "$t7_with_err"; then
  echo "FAIL test 7: unexpected no-recipes note when engine package has recipes:" >&2
  cat "$t7_with_err" >&2
  exit 1
fi
echo "PASS test 7: qsrv emits one startup line when an engine package has no recipes and stays silent when it does"

# Test 8 (#1817): bad QUICKSILVER_ENDPOINT / QUICKDEVICE_FILE name the env var and its value
# (and list valid backends for QUICKSILVER_ENDPOINT) instead of blaming project files.
t8_ep_err="$tmp/t8-endpoint.err"
t8_ep_rc=0
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QUICKDEVICE_FILE \
    HOME="$tmp/empty" \
    QUICKSILVER_ENDPOINT=bogus \
    "$qsrv_bin" recipe show \
    >"$tmp/t8-endpoint.out" 2>"$t8_ep_err"
) || t8_ep_rc=$?
if [ "$t8_ep_rc" -ne 1 ]; then
  echo "FAIL test 8: expected rc=1 for QUICKSILVER_ENDPOINT=bogus, got $t8_ep_rc" >&2
  exit 1
fi
if ! grep -Fq "QUICKSILVER_ENDPOINT" "$t8_ep_err" || ! grep -Fq "bogus" "$t8_ep_err" || ! grep -Fq "metal" "$t8_ep_err" || ! grep -Fq "cpu" "$t8_ep_err"; then
  echo "FAIL test 8: QUICKSILVER_ENDPOINT=bogus error missing variable/value/valid backends:" >&2
  cat "$t8_ep_err" >&2
  exit 1
fi
if grep -Fq "check project manifest" "$t8_ep_err"; then
  echo "FAIL test 8: QUICKSILVER_ENDPOINT=bogus blamed project manifest:" >&2
  cat "$t8_ep_err" >&2
  exit 1
fi

t8_qd_err="$tmp/t8-quickdevice-file.err"
t8_qd_rc=0
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QUICKSILVER_ENDPOINT \
    HOME="$tmp/empty" \
    QUICKDEVICE_FILE=/nope.yaml \
    "$qsrv_bin" recipe show \
    >"$tmp/t8-quickdevice-file.out" 2>"$t8_qd_err"
) || t8_qd_rc=$?
if [ "$t8_qd_rc" -ne 1 ]; then
  echo "FAIL test 8: expected rc=1 for QUICKDEVICE_FILE=/nope.yaml, got $t8_qd_rc" >&2
  exit 1
fi
if ! grep -Fq "QUICKDEVICE_FILE" "$t8_qd_err" || ! grep -Fq "/nope.yaml" "$t8_qd_err"; then
  echo "FAIL test 8: QUICKDEVICE_FILE=/nope.yaml error missing variable/value:" >&2
  cat "$t8_qd_err" >&2
  exit 1
fi
if grep -Fq "check project manifest" "$t8_qd_err"; then
  echo "FAIL test 8: QUICKDEVICE_FILE=/nope.yaml blamed project manifest:" >&2
  cat "$t8_qd_err" >&2
  exit 1
fi
echo "PASS test 8: bad QUICKSILVER_ENDPOINT and QUICKDEVICE_FILE name variable, value, and valid backends"

# Test 9 (#2168): outside a project, qsrv uses the user's own packages and names their folder on
# stderr. The home folder, whose .quickpack is the one of qpk, and a folder with only a lock are no
# projects. In a project, the user's packages do not count.
t9_home="$tmp/t9-home"
t9_user="$t9_home/.quickpack/global"
mkdir -p "$t9_user/.quickpack/models" "$tmp/t9-lock" "$tmp/t9-project"
cp -R "$pkg_eng" "$t9_user/.quickpack/models/demo"
printf 'package:\n  name: global\n  version: 0.0.0\n' > "$t9_user/quickpack.yaml"
printf 'version: 4\nsections: {}\n' > "$tmp/t9-lock/quickpack.lock"
printf 'package:\n  name: app\n  version: 0.1.0\n' > "$tmp/t9-project/quickpack.yaml"

t9_run() {
  local dir="$1"
  shift
  (
    cd "$dir"
    env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB -u QUICKPACK_HOME \
      HOME="$t9_home" \
      QUICKDEVICE_FILE="$tmp/device.yaml" \
      QUICKSILVER_ENDPOINT=metal \
      "$qsrv_bin" "$@"
  ) >"$tmp/t9.out" 2>"$tmp/t9.err"
}

t9_fail() {
  echo "FAIL test 9: $1:" >&2
  cat "$tmp/t9.out" "$tmp/t9.err" >&2
  exit 1
}

t9_line="using your packages in $t9_user"
for dir in "$t9_home" "$tmp/t9-lock" "$tmp/empty"; do
  t9_run "$dir" recipe show --json || t9_fail "recipe show fails in $dir"
  grep -Fq "$t9_line" "$tmp/t9.err" || t9_fail "recipe show in $dir does not name the folder"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert {v["key"]: v["value"] for v in d["values"]}["context"] == "4096", d' "$tmp/t9.out" ||
    t9_fail "recipe show in $dir does not use the recipe of the user's engine"
  if t9_run "$dir" --model "$tmp/nonexistent-model" --host 127.0.0.1 --port 0; then
    t9_fail "qsrv started in $dir without a model"
  fi
  grep -Fq "$t9_line" "$tmp/t9.err" || t9_fail "the start in $dir does not name the folder"
done
t9_run "$tmp/t9-project" recipe show --json || t9_fail "recipe show fails in a project"
if grep -Fq "using your packages" "$tmp/t9.err"; then
  t9_fail "the user's packages are used in a project"
fi
t9_rc=0
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE HOME="$t9_home" QUICKPACK_HOME=relative/home \
    QUICKDEVICE_FILE="$tmp/device.yaml" QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" recipe show
) >"$tmp/t9.out" 2>"$tmp/t9.err" || t9_rc=$?
[ "$t9_rc" -eq 1 ] || t9_fail "a relative QUICKPACK_HOME gives rc=$t9_rc, not 1"
grep -Fq "cannot find your own packages" "$tmp/t9.err" || t9_fail "a relative QUICKPACK_HOME has no message"
echo "PASS test 9: outside a project, qsrv uses the user's packages and names their folder"

# Test 10: --api-key-file served end-to-end (0600 enforced as 401/200, 0644 refused without leaking key, conflict with --api-key).
t10_secret="qsrv-stdio-file-key-7a6b5c"
t10_key="$tmp/api.key"
t10_err="$tmp/t10.err"
t10_out="$tmp/t10.out"
printf '%s\nignored-second-line\n' "$t10_secret" > "$t10_key"
chmod 600 "$t10_key"

(
  cd "$tmp/empty"
  exec env -u QPK_DEVICE -u QSRV_RECIPE \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --engine "$sig_lib" --model "$sig_dir/model" --host 127.0.0.1 --port 0 --api-key-file "$t10_key"
) >"$t10_out" 2>"$t10_err" &
t10_pid=$!

t10_port=""
for _ in $(seq 1 100); do
  if ! kill -0 "$t10_pid" 2>/dev/null; then
    echo "FAIL test 10a: qsrv exited before listening:" >&2
    cat "$t10_err" >&2
    exit 1
  fi
  t10_port="$(sed -n 's/.*listening=127\.0\.0\.1:\([0-9][0-9]*\).*/\1/p' "$t10_err" | head -n 1)"
  if [ -n "$t10_port" ]; then break; fi
  sleep 0.05
done
if [ -z "$t10_port" ]; then
  kill -KILL "$t10_pid" 2>/dev/null || true
  echo "FAIL test 10a: qsrv did not print listening port:" >&2
  cat "$t10_err" >&2
  exit 1
fi

t10_http_rc=0
qs_run_python_block python3 - "$t10_port" "$t10_secret" <<'PY' || t10_http_rc=$?
import http.client, sys
port = int(sys.argv[1])
secret = sys.argv[2]

c1 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
c1.request("GET", "/v1/models")
r1 = c1.getresponse()
b1 = r1.read().decode("utf-8", "replace")
c1.close()
assert r1.status == 401, f"expected 401 without Authorization, got {r1.status}: {b1}"
assert secret not in b1, "key leaked in 401 body"

c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
c2.request("GET", "/v1/models", headers={"Authorization": f"Bearer {secret}"})
r2 = c2.getresponse()
b2 = r2.read().decode("utf-8", "replace")
c2.close()
assert r2.status == 200, f"expected 200 with valid Bearer, got {r2.status}: {b2}"

# Key from --api-key-file counts as a key for the Origin/Host guard:
# foreign Origin/Host without key -> 401 (not 403); with right key -> 200.
c3 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
c3.request("GET", "/v1/models", headers={"Host": "other.test:8080", "Origin": "https://other.test"})
r3 = c3.getresponse()
b3 = r3.read().decode("utf-8", "replace")
c3.close()
assert r3.status == 401, f"expected 401 (not 403) with foreign Origin/Host and no key, got {r3.status}: {b3}"
assert secret not in b3, "key leaked in 401 body"

c4 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
c4.request(
    "GET",
    "/v1/models",
    headers={
        "Host": "other.test:8080",
        "Origin": "https://other.test",
        "Authorization": f"Bearer {secret}",
    },
)
r4 = c4.getresponse()
b4 = r4.read().decode("utf-8", "replace")
c4.close()
assert r4.status == 200, f"expected 200 with foreign Origin/Host and valid Bearer, got {r4.status}: {b4}"
PY
kill -TERM "$t10_pid" 2>/dev/null || true
wait "$t10_pid" 2>/dev/null || true
if [ "$t10_http_rc" -ne 0 ]; then
  echo "FAIL test 10a: --api-key-file HTTP check failed:" >&2
  cat "$t10_err" >&2
  exit 1
fi
if grep -Fq "$t10_secret" "$t10_err"; then
  echo "FAIL test 10a: key leaked into stderr log" >&2
  exit 1
fi

chmod 644 "$t10_key"
t10_rc=0
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --engine "$sig_lib" --model "$sig_dir/model" --host 127.0.0.1 --port 0 --api-key-file "$t10_key"
) >"$t10_out" 2>"$t10_err" || t10_rc=$?
if [ "$t10_rc" -ne 1 ]; then
  echo "FAIL test 10b: expected exit 1 for 0644 key file, got $t10_rc" >&2
  cat "$t10_err" >&2
  exit 1
fi
if ! grep -Fq "$t10_key" "$t10_err"; then
  echo "FAIL test 10b: stderr does not name key file '$t10_key':" >&2
  cat "$t10_err" >&2
  exit 1
fi
if grep -Fq "$t10_secret" "$t10_err"; then
  echo "FAIL test 10b: key leaked into stderr on 0644 refusal" >&2
  exit 1
fi

t10_rc=0
(
  cd "$tmp/empty"
  "$qsrv_bin" --api-key x --api-key-file "$t10_key"
) >"$t10_out" 2>"$t10_err" || t10_rc=$?
if [ "$t10_rc" -ne 2 ]; then
  echo "FAIL test 10c: expected exit 2 when combining --api-key and --api-key-file, got $t10_rc" >&2
  cat "$t10_err" >&2
  exit 1
fi
if ! grep -Fq -- "--api-key and --api-key-file cannot be used together" "$t10_err"; then
  echo "FAIL test 10c: stderr does not print the exact conflict sentence:" >&2
  cat "$t10_err" >&2
  exit 1
fi
echo "PASS test 10: --api-key-file enforces 401/200 when served, refuses 0644 without leaking key, and refuses --api-key conflict"

# Test 11 (#2090): --variant in a folder without an engine package names the missing package, not the device.
t11_rc=0
(
  cd "$tmp/empty"
  env -u QPK_DEVICE -u QSRV_RECIPE -u QSRV_MEMORY_BUDGET_MB \
    HOME="$tmp/empty" \
    QUICKDEVICE_FILE="$tmp/device.yaml" \
    QUICKSILVER_ENDPOINT=metal \
    "$qsrv_bin" --variant hint8 --model "$tmp/nonexistent-model"
) >"$tmp/t11.out" 2>"$tmp/t11.err" || t11_rc=$?
if [ "$t11_rc" -ne 1 ] || ! grep -Fq "variant 'hint8' not found: no engine package was found" "$tmp/t11.err" ||
  ! grep -Fq -- "or pass --engine" "$tmp/t11.err" || grep -Fq "for this device" "$tmp/t11.err"; then
  echo "FAIL test 11: expected rc=1 and a message that names the missing engine package, got rc=$t11_rc:" >&2
  cat "$tmp/t11.err" >&2
  exit 1
fi
echo "PASS test 11: --variant without an engine package names the missing package and --engine"
