#!/usr/bin/env bash
# Fixed selection of scripts/abi/sweep.py (#1369), run in standalone C against
# stock MLX 0.33.0 (libmlxc.dylib) and libquicksilver.dylib with Metal kernel
# tracing (scripts/abi/kernel-trace.m). Zero pip, numpy, or nanobind.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

headers=${1:?MLX-C checkout}
stock=${2:?directory containing libmlxc.dylib}
ours=${3:-"$PWD/zig-out/lib"}
selection=${4:-"$PWD/scripts/abi/sweep-selection.tsv"}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

sdpa_flag=()
if ! grep -q window_size "$headers/mlx/c/fast.h"; then
    sdpa_flag=(-DOLD_SDPA)
fi

clang -fobjc-arc -O1 -c scripts/abi/kernel-trace.m -o "$tmp/kernel-trace.o"

run_arm() {
    local libdir=$1 libname=$2 out=$3
    clang -std=c11 -Wall -Wextra -Werror -O2 "${sdpa_flag[@]+"${sdpa_flag[@]}"}" \
        -I"$headers" scripts/abi/sweep-selection.c "$tmp/kernel-trace.o" \
        -L"$libdir" -l"$libname" -Wl,-rpath,"$libdir" \
        -framework Metal -framework Foundation -lm \
        -o "$tmp/sweep-$libname"
    "$tmp/sweep-$libname" "$selection" > "$out"
}

run_arm "$stock" mlxc "$tmp/stock.tsv"
run_arm "$ours" quicksilver "$tmp/ours.tsv"

python3 -I scripts/abi/sweep.py cmp "$tmp/stock.tsv" "$tmp/ours.tsv"
