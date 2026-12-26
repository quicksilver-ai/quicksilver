#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end CLI tests for `qpk inspect`: direct binary, installed dependency by name,
# project root (header-only before build and built binary after build), unknown target
# refusal, and Markdown (`--format md`) output.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk="${1:-$repo_root/zig-out/bin/qpk}"
case "$qpk" in
  /*) ;;
  *) qpk="$PWD/$qpk" ;;
esac
test -x "$qpk"

CC="${CC:-cc}"
if [ "$(uname -s)" = "Darwin" ]; then
  dylib_ext=".dylib"
else
  dylib_ext=".so"
fi

work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
export QUICKPACK_HOME="$work/qpk-home"

# Build a fixture library package with a C header + local #include.
pkg_src="$work/mylib-src"
mkdir -p "$pkg_src/include" "$pkg_src/src" "$pkg_src/zig-out/lib"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$pkg_src/LICENSE"
cat > "$pkg_src/include/mylib_types.h" <<'EOF'
#ifndef MYLIB_TYPES_H
#define MYLIB_TYPES_H
typedef int mylib_status_t;
#endif
EOF
cat > "$pkg_src/include/mylib.h" <<'EOF'
#ifndef MYLIB_H
#define MYLIB_H
#include "mylib_types.h"

// Initializes the fixture library.
mylib_status_t mylib_init(int flags);

// Computes sum of two integers.
int mylib_add(int a, int b);

// Declared only in header (not exported by binary).
int mylib_header_only_fn(void);
#endif
EOF
cat > "$pkg_src/src/mylib.c" <<'EOF'
#include "mylib.h"
mylib_status_t mylib_init(int flags) { return flags; }
int mylib_add(int a, int b) { return a + b; }
EOF
cat > "$pkg_src/quickpack.yaml" <<YAML
package:
  name: mylib
  version: 0.2.0
  kind: lib
  license: MIT
  header: include/mylib.h
entrypoints:
  default:
    library: zig-out/lib/libmylib{ext}
    symbol: mylib_init
    build: mkdir -p zig-out/lib && $CC -shared -fPIC -Iinclude src/mylib.c -o zig-out/lib/libmylib$dylib_ext
YAML

# 1. Project root mode BEFORE build (header-only: binary.present == false).
(cd "$pkg_src" && "$qpk" inspect --endpoint cpu > "$work/root_pre.json" 2> "$work/root_pre.err")
qs_run_python_block python3 - "$work/root_pre.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "quickpack.inspect.v1", d["schema"]
assert d["binary"]["present"] is False, d["binary"]
assert d["package"]["name"] == "mylib", d["package"]
names = {s["name"] for s in d["symbols"]}
assert {"mylib_init", "mylib_add", "mylib_header_only_fn"}.issubset(names), names
assert all(s["in_binary"] is False for s in d["symbols"]), d["symbols"]
PY

# Compile the shared library now.
"$CC" -shared -fPIC -I"$pkg_src/include" "$pkg_src/src/mylib.c" -o "$pkg_src/zig-out/lib/libmylib$dylib_ext"

# 2. Project root mode AFTER build (binary.present == true, documented symbols).
(cd "$pkg_src" && "$qpk" inspect --endpoint cpu > "$work/root_post.json" 2> "$work/root_post.err")
qs_run_python_block python3 - "$work/root_post.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "quickpack.inspect.v1", d["schema"]
assert d["binary"]["present"] is True, d["binary"]
syms = {s["name"]: s for s in d["symbols"]}
assert "mylib_init" in syms and syms["mylib_init"]["role"] == "entrypoint" and syms["mylib_init"]["documented"], syms
assert "mylib_add" in syms and syms["mylib_add"]["documented"], syms
assert d["entrypoint"]["options_schema_symbol"] is None, d["entrypoint"]
ho = {s["name"] for s in d["header_only"]}
assert "mylib_header_only_fn" in ho, ho
PY

# 3. Direct binary mode outside any quickpack project + --header (and --format md).
standalone="$work/standalone"
mkdir -p "$standalone"
(cd "$standalone" && "$qpk" inspect "$pkg_src/zig-out/lib/libmylib$dylib_ext" --header "$pkg_src/include/mylib.h" > "$work/direct.json" 2> "$work/direct.err")
qs_run_python_block python3 - "$work/direct.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "quickpack.inspect.v1", d["schema"]
assert d["binary"]["present"] is True, d["binary"]
syms = {s["name"]: s for s in d["symbols"]}
assert "mylib_init" in syms and syms["mylib_init"]["documented"], syms
assert "mylib_add" in syms and syms["mylib_add"]["documented"], syms
PY

(cd "$standalone" && "$qpk" inspect "$pkg_src/zig-out/lib/libmylib$dylib_ext" --header "$pkg_src/include/mylib.h" --format md > "$work/direct.md" 2> "$work/direct_md.err")
grep -Fq "| Symbol | Role | Kind | Source | Signature |" "$work/direct.md"
grep -Fq "\`mylib_init\`" "$work/direct.md"
grep -Fq "\`mylib_add\`" "$work/direct.md"

# 4. Installed dependency by name + unknown dependency refusal (InspectTargetMissing).
consumer="$work/consumer"
mkdir -p "$consumer/vendor"
cp -R "$pkg_src" "$consumer/vendor/mylib"
rm -rf "$consumer/vendor/mylib/zig-out"
cat > "$consumer/quickpack.yaml" <<'YAML'
package:
  name: app
  version: 0.1.0
  license: MIT
libs:
  mylib:
    source: path
    path: vendor/mylib
YAML
(cd "$consumer" && "$qpk" approve mylib --endpoint cpu >/dev/null 2>&1)
(cd "$consumer" && "$qpk" install --allow-builds --endpoint cpu >/dev/null 2>&1)
(cd "$consumer" && "$qpk" inspect mylib --endpoint cpu > "$work/dep.json" 2> "$work/dep.err")
qs_run_python_block python3 - "$work/dep.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "quickpack.inspect.v1", d["schema"]
assert d["target"] == "mylib", d["target"]
assert d["binary"]["present"] is True, d["binary"]
syms = {s["name"]: s for s in d["symbols"]}
assert "mylib_init" in syms and syms["mylib_init"]["role"] == "entrypoint" and syms["mylib_init"]["documented"], syms
assert "mylib_add" in syms and syms["mylib_add"]["documented"], syms
PY

set +e
(cd "$consumer" && "$qpk" inspect nonexistent_dep --endpoint cpu > "$work/miss.out" 2> "$work/miss.err")
miss_rc=$?
set -e
if [ "$miss_rc" -eq 0 ]; then
  echo "FAIL: expected non-zero exit for unknown dependency" >&2
  exit 1
fi
if [ -s "$work/miss.out" ]; then
  echo "FAIL: expected empty stdout on error, got:" >&2
  cat "$work/miss.out" >&2
  exit 1
fi
grep -Fq "InspectTargetMissing" "$work/miss.err"

# 5. Builtin engine contract inspection (#1656): qs_engine_plugin_init_v2 + qs_engine_options_schema_v1
#    without any custom C header surfaces both via builtin_contract and entrypoint.options_schema_symbol.
eng_dir="$work/engine-schema"
mkdir -p "$eng_dir"
cat > "$eng_dir/engine.c" <<'EOF'
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char SCHEMA[] = "{\"schema\":1,\"options\":[]}";

int qs_engine_plugin_init_v2(void* out_table, uint32_t cap, uint32_t* out_written) {
    (void)out_table; (void)cap;
    if (out_written) *out_written = 0;
    return 0;
}

size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap) {
    size_t n = sizeof(SCHEMA) - 1;
    if (out_buf && cap >= n) memcpy(out_buf, SCHEMA, n);
    return n;
}
EOF
"$CC" -shared -fPIC "$eng_dir/engine.c" -o "$eng_dir/libschema_engine$dylib_ext"
(cd "$standalone" && "$qpk" inspect "$eng_dir/libschema_engine$dylib_ext" > "$work/eng_schema.json" 2> "$work/eng_schema.err")
qs_run_python_block python3 - "$work/eng_schema.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "quickpack.inspect.v1", d["schema"]
assert d["binary"]["present"] is True, d["binary"]
assert d["entrypoint"]["options_schema_symbol"] == "qs_engine_options_schema_v1", d["entrypoint"]
syms = {s["name"]: s for s in d["symbols"]}
assert "qs_engine_plugin_init_v2" in syms, syms
assert syms["qs_engine_plugin_init_v2"]["doc_source"] == "builtin_contract", syms["qs_engine_plugin_init_v2"]
assert "qs_engine_options_schema_v1" in syms, syms
s = syms["qs_engine_options_schema_v1"]
assert s["documented"] is True, s
assert s["doc_source"] == "builtin_contract", s
assert s["kind"] == "function", s
assert s["signature"] == "size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap)", s
PY

(cd "$standalone" && "$qpk" inspect "$eng_dir/libschema_engine$dylib_ext" --format md > "$work/eng_schema.md" 2> "$work/eng_schema_md.err")
grep -Fq -- "- **Options Schema Symbol**: \`qs_engine_options_schema_v1\`" "$work/eng_schema.md"
grep -Fq "size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap)" "$work/eng_schema.md"

echo "PASS test-qpk-inspect (direct, dep, root header-only/built, md, unknown refusal, options schema contract)"
