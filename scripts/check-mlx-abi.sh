#!/usr/bin/env bash
# macOS smoke test and inventory. Counts alone cannot certify compatibility.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

print_abi_status() {
  if [[ ${QS_METAL_TESTS:-0} == 1 ]]; then
    echo 'check-mlx-abi: export inventory, static test map, Metal inference, stock-MLX device parity, and math-order checked'
  else
    echo 'check-mlx-abi: export inventory and static test map ONLY (QS_METAL_TESTS=0; Metal inference, stock-MLX device parity, and math-order NOT run)'
  fi
}

if [[ ${1:-} == "--print-status" ]]; then
  print_abi_status
else
headers=${1:?provide a clean mlx-c checkout}
pin=3a6834635226a4c3d72135ade8a5cbc8fd2cfd76
actual_pin=$(git -C "$headers" rev-parse HEAD)
[[ "$actual_pin" == "$pin" ]] || {
  echo "check-mlx-abi: mlx-c HEAD '$actual_pin' does not match pin '$pin'" >&2
  exit 1
}
dirty_headers=$(git -C "$headers" status --porcelain -- mlx/c)
[[ -z "$dirty_headers" ]] || {
  echo "check-mlx-abi: mlx-c checkout has dirty mlx/c tree" >&2
  exit 1
}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Werror -I"$headers" scripts/mlx-abi-smoke.c \
  -Lzig-out/lib -lquicksilver -Wl,-rpath,"$PWD/zig-out/lib" -o "$tmp/smoke"
"$tmp/smoke"
echo 'C consumer passed'
clang -std=c11 -Wall -Werror -I"$headers" scripts/abi/mlx-c-layout.c -o "$tmp/mlx-c-layout"
"$tmp/mlx-c-layout" > "$tmp/c_layout"
zig run --dep abi_types -Mroot=scripts/abi/mlx_layout_probe.zig -Mabi_types=packages/quickmlx/src/abi_types.zig > "$tmp/zig_layout"
clang -std=c11 -I"$headers" -Xclang -ast-dump=json -fsyntax-only scripts/mlx-abi-smoke.c > "$tmp/ast"
python3 scripts/abi/check-model.py --print-exports --exports-lib zig-out/lib/libquicksilver.dylib > "$tmp/exports"
python3 -I bindings/mlx/tools/unexported.py --print-imports > "$tmp/binding_imports"
qs_run_python_block python3 - "$tmp" <<'PY'
import difflib, json, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
api = {node['name'] for node in json.loads((root/'ast').read_text())['inner']
       if node['kind'] == 'FunctionDecl' and node.get('name','').startswith('mlx_')}
exports = {line.strip() for line in (root/'exports').read_text().splitlines() if line.strip()}
print('Headers', len(api), 'exports', len(exports), 'shared', len(api & exports),
      'missing', len(api - exports), 'extensions', sorted(exports - api))
expected = set(re.findall(r'"(mlx_\w+)"',pathlib.Path('packages/quickmlx/src/exports.zig').read_text()))
manifest = {row.split('\t')[0] for row in pathlib.Path('scripts/abi/mlx-c.tsv').read_text().splitlines()}
if api != manifest or not expected <= api or len(expected) < 256:
    sys.exit('Unexpected MLX manifest or coverage regression')
expected.add('mlx_slice_update_inplace')
expected.add('mlx_empty')
if exports != expected:
    sys.exit(f'ABI drift: missing {expected-exports}, unexpected {exports-expected}')
cov_rows = [row.split('\t') for row in pathlib.Path('docs/MLX-COVERAGE.tsv').read_text().splitlines()[1:]]
cov_native = {cols[0] for cols in cov_rows if cols[3] == 'native'}
if exports != cov_native:
    sys.exit(f'MLX-COVERAGE.tsv export drift: missing {exports-cov_native}, unexpected {cov_native-exports}')
qwen_imports = {cols[0] for cols in cov_rows if cols[5] != '-'}
if not qwen_imports or not qwen_imports <= exports:
    sys.exit(f'qwen4_hint8 import drift: missing {sorted(qwen_imports - exports)}')
binding_imports = {line.strip() for line in (root/'binding_imports').read_text().splitlines() if line.strip()}
if not binding_imports or not binding_imports <= exports:
    sys.exit(f'bindings/mlx import drift: missing {sorted(binding_imports - exports)}')
print(f'Client imports exported: bindings/mlx={len(binding_imports)}/{len(binding_imports)}, '
      f'qwen4_hint8={len(qwen_imports)}/{len(qwen_imports)}')
c_layout = (root/'c_layout').read_text().splitlines()
zig_layout = (root/'zig_layout').read_text().splitlines()
if c_layout != zig_layout:
    diff = '\n'.join(difflib.unified_diff(c_layout, zig_layout, fromfile='mlx-c headers', tofile='abi_types.zig', lineterm=''))
    sys.exit(f'MLX-C public struct/enum layout drift:\n{diff}')
rogue = re.findall(r'^\s*pub\s+const\s+(mlx_\w+)\s*=\s*(?:extern\s+struct|enum\s*\()', pathlib.Path('packages/quickmlx/src/mlx.zig').read_text(), re.M)
if rogue:
    sys.exit(f'Public mlx_* ABI types must live in packages/quickmlx/src/abi_types.zig, found in mlx.zig: {rogue}')
print(f'Public ABI layouts matched: {len(zig_layout)} types')
PY
python3 scripts/abi/generate.py
scripts/ci/run-test scripts/abi/check-coverage-tsv.py
python3 scripts/abi/parity.py --check
python3 scripts/abi/parity.py --selftest
scripts/ci/run-test scripts/abi/test-mlx-abi-gates.py -v
if [[ ${QS_METAL_TESTS:-0} == 1 ]]; then
  clang -std=c11 -Wall -Werror -I"$headers" scripts/metal-inference.c \
    -Lzig-out/lib -lquicksilver -Wl,-rpath,"$PWD/zig-out/lib" -o "$tmp/inference"
  "$tmp/inference"
  # Stock MLX 0.33.0 from the pinned mlx-metal wheel plus the pinned mlx-c (scripts/abi/oracle.sh);
  # no MLX source build.
  bash scripts/abi/oracle.sh "$headers" "$tmp/oracle"
  # The AOT-off arms of parity.py run against a build that compiles every kernel from source.
  zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true -Dprecompile-metal=false --prefix "$tmp/qs-jit"
  python3 scripts/abi/parity.py "$headers" "$tmp/oracle" "$tmp/qs-jit/lib"
  scripts/ci/run-test scripts/check-math-order.sh "$headers" "$tmp/oracle/lib"
fi
print_abi_status
fi
