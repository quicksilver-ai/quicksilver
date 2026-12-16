#!/usr/bin/env bash
# Run both backend selections in a disposable project. Optional bare upstream
# object store as first argument. Otherwise fetch the exact GitHub commit.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
qpk=${QPK:-$root/zig-out/bin/qpk}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export QUICKPACK_HOME="$work/home" GIT_TERMINAL_PROMPT=0
if [[ $# -gt 0 ]]; then
  export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_KEY_0="url.file://$(cd "$1" && pwd).insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/ROCm/plasm.git
fi
cp -R "$root/packages/backends/quickrdna" "$work/project"
cd "$work/project"
cmp "$root/include/quicksilver_backend.h" quicksilver_backend.h
for ep in ${RDNA_TARGETS:-rdna4 rdna35}; do
  name=quick$ep
  # Confirm the standalone directory still installs without generated files.
  cd "$work/project"
  "$qpk" install --endpoint "$ep"
  "$qpk" verify
  # Start with only the CLI. No Quicksilver checkout in the consumer.
  mkdir "$work/$ep"
  cd "$work/$ep"
  "$qpk" init consumer
  cp quickpack.yaml initial
  if "$qpk" add "backend:$ep" --endpoint cpu; then exit 1; fi
  if GIT_ALLOW_PROTOCOL=none "$qpk" add "backend:$ep"; then exit 1; fi
  cmp initial quickpack.yaml
  test ! -e quickrdna-adapter
  mkdir outside
  ln -s outside quickrdna-adapter
  if "$qpk" add "backend:$ep" --no-install; then exit 1; fi
  test -z "$(ls -A outside)"
  rm quickrdna-adapter
  "$qpk" add "backend:$ep" --no-install
  grep -Fq ROCm/plasm quickpack.yaml
  for file in plugin.c build.sh exports.map quicksilver_backend.h; do
    cmp "quickrdna-adapter/$file" "$work/project/$file"
  done
  cp quickpack.yaml before
  echo edited >>quickrdna-adapter/plugin.c
  if "$qpk" add "backend:$ep" --no-install; then exit 1; fi
  cmp before quickpack.yaml
  grep -qx edited quickrdna-adapter/plugin.c
  cp "$work/project/plugin.c" quickrdna-adapter/
  if [[ $ep == rdna4 ]]; then
    "$qpk" add "backend:$ep"
  else
    "$qpk" install "backend:$ep"
  fi
  pkg=$("$qpk" path "$name")
  grep -Fq 0a5e0404a11459947e997007fc6a9b57749ad80d quickpack.lock
  test -f "$pkg/LICENSE"
  test -f "$pkg/toolchain/isa/rdna4_gfx12.inc"
  test -f "$pkg/arch/gfx1201/engines/qwen4/kernels/k_copy_f32.asm"
  test ! -d "$pkg/arch/gfx1250"
  test ! -d "$pkg/arch/gfx950"
  arch=gfx1201
  if [[ $ep == rdna35 ]]; then
    arch=gfx1151
    QPK_DEVICE_FILE="$root/packages/quickdevice/src/fixtures/gfx1151.yaml" \
      "$qpk" resolve "$name" --recipe "$root/recipes/rdna35-gfx1151.yaml" >profile-plan 2>&1 || { cat profile-plan; exit 1; }
    grep -Fxq "endpoint: rdna35" profile-plan
    grep -Fq "libquickrdna35.so" profile-plan
    test -f "$pkg/arch/gfx1151/translate/build_kernels.sh"
    test -f "$pkg/arch/gfx1151/engines/qwen4ctx/build_prefill.sh"
  fi
  for fn in init alloc enqueue kick sync dispatch fini; do
    grep -qx "global kfd_$fn" "$pkg/arch/$arch/runtime/kfd.asm"
  done
  "$qpk" verify
  "$qpk" install --offline --endpoint "$ep"
  "$qpk" resolve "$name" --endpoint "$ep" >plan 2>&1
  cat plan
  grep -Fq "lib$name.so" plan
  grep -Fq qs_backend_plugin_init plan
  if [[ ${BUILD_RDNA:-0} == 1 ]]; then
    "$qpk" approve "$name" --endpoint "$ep"
    "$qpk" install --allow-builds --endpoint "$ep"
    "$qpk" install --offline --allow-builds --endpoint "$ep"
    "$qpk" verify
    cmp "$pkg/lib$name.so" ".quickpack/backends/lib$name.so"
    (cd "$pkg/kernels" && sha256sum --quiet -c SHA256SUMS)
    cc -std=c11 -Wall -Werror -Iquickrdna-adapter "$work/project/probe.c" -ldl -lm -o probe
    blobs=("$pkg/kernels/k_copy_f32.bin" "$pkg/kernels/k_add_shexp.bin")
    cc -std=c11 -Wall -Werror -shared -fPIC -pthread -DGFX="${arch#gfx}" -DQS_KFD_TEST \
      quickrdna-adapter/plugin.c "$work/project/probe_mock.c" -lm -o mock.so
    echo "CPU dispatch fixture using installed descriptors ($arch)"
    ./probe ./mock.so "$name" "${blobs[@]}"
    for failure in nan stride overrun; do
      if QS_PROBE_FAULT=$failure ./probe ./mock.so "$name" "${blobs[@]}" >fault.log 2>&1; then
        echo "Missed $failure" >&2
        exit 1
      fi
      grep -E '^batch [14] index [0-9]+ expected ' fault.log
    done
    if [[ ${RUN_RDNA_GPU:-0} == 1 ]]; then
      echo "KFD hardware execution ($arch)"
      ./probe ".quickpack/backends/lib$name.so" "$name" "${blobs[@]}"
    else
      ./probe ".quickpack/backends/lib$name.so" "$name"
    fi
    QS_TEST_RDNA_PLUGIN="$PWD/.quickpack/backends/lib$name.so" QS_TEST_RDNA_ENDPOINT="$ep" \
      zig test "$root/src/quickrdna_test.zig" -lc
  fi
done
