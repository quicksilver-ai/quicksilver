#!/usr/bin/env bash
# Run against an already built qpk. No compiler, remote, or hardware required.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
qpk=$repo/zig-out/bin/qpk
if [[ $# -gt 0 ]]; then
  qpk=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
fi
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
qd=$repo/packages/quickdevice
fixtures=$qd/src/fixtures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir home
run_qpk() {
  env -i HOME="$work/home" PATH="$PATH" "$qpk" "$@"
}
inspect() {
  local expected=$1
  shift
  run_qpk recipe inspect "$@" >inspect.log 2>&1 || { cat inspect.log >&2; exit 1; }
  grep -Fq "Matches current host: $expected" inspect.log || { cat inspect.log >&2; exit 1; }
}
reject() {
  if run_qpk "$@" >reject.log 2>&1; then
    echo "Unexpected success for $*" >&2
    exit 1
  fi
}
inspect YES "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml"
inspect NO "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple9.yaml"
inspect YES "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple9.yaml"
inspect NO "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple10.yaml" --endpoint cpu
inspect YES "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint rdna4
inspect NO "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint hip
inspect YES "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple-m5-ultra-512.yaml"
inspect NO "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple10.yaml"
reject recipe inspect "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml" --endpoint cuda

cat > target.yaml <<'YAML'
recipe:
  name: rocm
target:
  runtime_abi: qs-1
  driver_version: "ROCm 6.10"
  unified_memory: false
YAML
inspect YES target.yaml --device "$fixtures/gfx1201.yaml"
sed 's/qs-1/qs-2/' target.yaml > abi.yaml
sed 's/6.10/6.11/' target.yaml > driver.yaml
inspect NO abi.yaml --device "$fixtures/gfx1201.yaml"
inspect NO driver.yaml --device "$fixtures/gfx1201.yaml"
# Values that do not match the unknown fixture still report NO.
for predicate in 'unified_memory: false' 'endpoint: cpu' 'vendor: apple' 'arch: arm64'; do
  printf 'target:\n  %s\n' "$predicate" > unknown.yaml
  inspect NO unknown.yaml --device "$fixtures/unknown.yaml"
done
# Globs and range keys are refused by the rev 3 exact-match parser.
for predicate in 'arch: "*"' 'os: "*"' 'vendor: "*"' 'device_id: "*"' 'gpu_family: "apple10*"' 'chip: "Apple M5?"' 'max_vram_gb: 16' 'min_gpu_cores: 64' 'min_driver_version: "ROCm 6.9"' 'devices_any: [m5]'; do
  printf 'target:\n  %s\n' "$predicate" > glob.yaml
  reject recipe inspect glob.yaml --device "$fixtures/gfx1201.yaml"
done
printf 'schema_version: 2\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'schema_version: 1\nvram_gb: 8\nmemory_gib: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'overrides:\n  TILE: 8\n  TILE: 16\n' > bad.yaml
reject recipe inspect target.yaml --device bad.yaml
printf 'target:\n  runtime_abii: qs-1\n' > typo.yaml
reject recipe inspect typo.yaml --device "$fixtures/gfx1201.yaml"

cat > quickpack.yaml <<'YAML'
package:
  name: profile-consumer
  version: 1.0.0
scripts:
  report: 'echo "$QPK_ENDPOINT/$TILE/$BASE" > result'
YAML
cat > profile.yaml <<'YAML'
device:
  schema_version: 1
  endpoints: [cpu, metal]
  features: [tuned]
  overrides:
    QUICKSILVER_ENDPOINT: metal
    TILE: 8
    BASE: stable
YAML
for n in 16 32; do
  echo "$n" > "$n.txt"
done
cat > 16.yaml <<'YAML'
recipe:
  name: tune-16
target:
  endpoint: metal
env:
  TILE: "16"
YAML
cat > 32.yaml <<'YAML'
recipe:
  name: tune-32
  fallback: tune-16
target:
  endpoint: metal
  required_features: [tuned]
env:
  TILE: "32"
YAML
cat > patch-16.yaml <<'YAML'
recipe:
  name: patch-16
target:
  endpoint: metal
overrides:
  libs:
    example:
      patches:
        - path: 16.txt
          replace: src/value.txt
YAML
cat > patch-32.yaml <<'YAML'
recipe:
  name: patch-32
  fallback: patch-16
target:
  endpoint: metal
overrides:
  libs:
    example:
      patches:
        - path: 32.txt
          replace: src/value.txt
YAML
report() {
  local expected=$1
  shift
  rm -f result
  run_qpk run --device profile.yaml "$@" report
  grep -Fxq "$expected" result
}
# On the profile with feature `tuned`, the chain is tune-16 -> tune-32 regardless of CLI order.
report metal/32/stable --recipe 16.yaml --recipe 32.yaml
report metal/32/stable --recipe 32.yaml --recipe 16.yaml
# Endpoint cpu misses endpoint: metal recipes (rev 3: exact endpoint).
report cpu/8/stable --endpoint cpu --recipe 16.yaml --recipe 32.yaml
report metal/8/stable
# Two recipes on one chain apply root to winner; patch replacement conflict is rejected.
rm -f result
reject run --device profile.yaml --recipe patch-16.yaml --recipe patch-32.yaml report
grep -Fq ConflictingPatchReplacement reject.log
test ! -e result
# Two off-chain recipes that can accept the same device are refused at seal.
cat > offchain.yaml <<'YAML'
recipe:
  name: offchain
target:
  endpoint: metal
env:
  TILE: "99"
YAML
reject run --device profile.yaml --recipe offchain.yaml --recipe 16.yaml report
grep -Fq AmbiguousOffChain reject.log
# M20: QPK_RECIPES order is ignored; the sealed chain applies apple-metal then apple-nax, so nax=1.
mkdir -p nax
cat > nax/quickpack.yaml <<'YAML'
package:
  name: nax-consumer
  version: 1.0.0
scripts:
  show: 'echo "$QPK_SETTING_NAX" > nax.out'
YAML
for order in "$qd/recipes/apple-nax.yaml,$qd/recipes/apple-metal.yaml" "$qd/recipes/apple-metal.yaml,$qd/recipes/apple-nax.yaml"; do
  rm -f nax/nax.out
  (cd nax && env -i HOME="$work/home" PATH="$PATH" QPK_RECIPES="$order" "$qpk" run --device "$fixtures/apple10.yaml" show)
  test "$(cat nax/nax.out)" = "1"
done
echo 'qpk device profile checks passed'
