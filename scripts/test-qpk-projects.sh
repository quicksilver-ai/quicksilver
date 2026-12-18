#!/usr/bin/env bash
# Use only fixture sources and the CLI in zig-out/bin.
set -euo pipefail
cd "$(dirname "$0")/.."
qpk=$PWD/zig-out/bin/qpk
"$qpk" --version
bash packages/quickpack/src/resolution_test.sh "$qpk"
bash packages/quickpack/src/transaction_test.sh "$qpk"
bash scripts/test-qpk-migration.sh "$qpk"
bash scripts/test-qpk-patches.sh
bash scripts/test-qpk-graph.sh
bash scripts/test-adapters.sh
bash scripts/test-qpk-selection.sh
bash scripts/test-qpk-kernel-recipes.sh
bash scripts/test-qpk-device-profile.sh
bash scripts/test-tag-qpk-packages.sh
bash scripts/test-qpk-metal.sh --headless
python3 scripts/test-qpk-sources.py
python3 packages/quickpack/src/gc_test.py "$qpk"

# Runtime startup and script setup must never fetch or build: trap the
# bare-name tools qpk can spawn (git, curl, wget, zig, tar, unzip, cmake,
# make) first on PATH, run the runtime and resolve paths, and require an
# empty call log. A spawn through an absolute path or /bin/sh -c is outside
# a PATH trap's reach.
runtime_trap=$(mktemp -d)
(
  cd "$runtime_trap"
  mkdir -p bin home/toolchains/quicksilver/main/bin home/toolchains/quicksilver/main/lib project
  for tool in git curl wget zig tar unzip cmake make; do
    cat > "bin/$tool" <<EOF
#!/bin/sh
printf '%s %s\n' "$tool" "\$*" >> "$runtime_trap/calls.log"
exit 97
EOF
    chmod 755 "bin/$tool"
  done
  cd project
  PATH="$runtime_trap/bin:$PATH" QUICKPACK_HOME="$runtime_trap/home" "$qpk" init startup >/dev/null
  cat > quickpack.yaml <<'YAML'
package:
  name: startup
  version: 0.1.0
entrypoints:
  default:
    library: zig-out/lib/libstartup.dylib
    symbol: qs_plugin_init
scripts:
  info: 'echo "QPK_ENDPOINT=$QPK_ENDPOINT QUICKSILVER_HOME=$QUICKSILVER_HOME QUICKPACK_ROOT=$QUICKPACK_ROOT"'
YAML
  trapped() {
    PATH="$runtime_trap/bin:$PATH" QUICKPACK_HOME="$runtime_trap/home" "$qpk" "$@"
  }
  trapped runtime which >which.log 2>&1
  grep -Fq "$runtime_trap/home/current" which.log
  trapped runtime list >list.log 2>&1
  grep -Fq main list.log
  trapped runtime use main >use.log 2>&1
  trapped run --endpoint metal info >info.log
  grep -Fq "QPK_ENDPOINT=metal" info.log
  grep -Fq "QUICKSILVER_HOME=$runtime_trap/home/current" info.log
  trapped resolve --endpoint metal >resolve.log 2>&1
  grep -Fq "zig-out/lib/libstartup.dylib" resolve.log
  grep -Fq "qs_plugin_init" resolve.log
  test ! -e "$runtime_trap/calls.log"
)
rm -rf "$runtime_trap"
