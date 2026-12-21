#!/usr/bin/env bash
# Run against an already built qpk. Builds quickdevice on demand when neither the packaged
# binary nor a local build is present.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo/scripts/ci/test-lib.sh"
qpk=$repo/zig-out/bin/qpk
if [[ $# -gt 0 ]]; then
  qpk=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
fi
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }
qd=$repo/packages/quickdevice
fixtures=$qd/src/fixtures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [[ -n ${QUICKDEVICE:-} ]]; then
  quickdevice_bin=$QUICKDEVICE
elif [[ -x $repo/zig-out/bin/quickdevice ]]; then
  quickdevice_bin=$repo/zig-out/bin/quickdevice
elif [[ -x $qd/zig-out/bin/quickdevice ]]; then
  quickdevice_bin=$qd/zig-out/bin/quickdevice
else
  (cd "$repo" && zig build quickdevice --prefix "$work/qd-out")
  quickdevice_bin=$work/qd-out/bin/quickdevice
fi
[[ -x $quickdevice_bin ]] || { echo "Missing executable $quickdevice_bin" >&2; exit 1; }
if [[ -n ${QPK_FAULT_CLI:-} ]]; then
  fault_cli_bin=$QPK_FAULT_CLI
elif [[ -x $repo/zig-out/bin/qpk-fault-cli ]]; then
  fault_cli_bin=$repo/zig-out/bin/qpk-fault-cli
elif [[ -x $repo/packages/quickpack/zig-out/bin/qpk-fault-cli ]]; then
  fault_cli_bin=$repo/packages/quickpack/zig-out/bin/qpk-fault-cli
else
  (cd "$repo/packages/quickpack" && zig build fault-cli --prefix "$work/fault-out")
  fault_cli_bin=$work/fault-out/bin/qpk-fault-cli
fi
[[ -x $fault_cli_bin ]] || { echo "Missing executable $fault_cli_bin" >&2; exit 1; }
cd "$work"
mkdir home shipped-bin fault-bin
ln -sf "$qpk" "$work/shipped-bin/qpk"
ln -sf "$fault_cli_bin" "$work/fault-bin/qpk"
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
# Probe live host facts via quickdevice once so attested-feature assertions match
# both NAX Apple Silicon hosts (live_has_nax=1) and non-NAX hosts (live_has_nax=0).
probe_facts=$(env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" probe --no-overlay --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
vendor = str(d.get("vendor", "unknown")).lower()
prov = d.get("provenance", {})
feats = d.get("features", [])
fprov = prov.get("features", [])
def has_obs(name):
    for idx, feat in enumerate(feats):
        if feat.lower() == name.lower():
            return idx < len(fprov) and fprov[idx] in ("metal", "host", "derived")
    return False
has_nax = (
    prov.get("gpu_family") == "metal"
    and str(d.get("gpu_family", "")).lower() == "apple10"
    and has_obs("metal4")
    and has_obs("nax_int8")
    and has_obs("nax_bf16")
)
print(f"{vendor} {1 if has_nax else 0}")
')
read -r live_vendor live_has_nax <<< "$probe_facts"

# `qpk recipe inspect` evaluates a single file's target predicates without sealing a set;
# when the recipe declares a fallback, inspect notes that `--recipe` sets require the full chain.
# Under #826 S1, attested features (`metal4`, `nax_int8`, `nax_bf16`) match only when live
# hardware attested them (`live_has_nax=1`); declared files never add attested features.
if [[ "$live_has_nax" = "1" ]]; then
  inspect YES "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml"
else
  inspect NO "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml"
fi
grep -Fq "Fallback: apple-metal (pass every fallback in the chain to --recipe / QPK_RECIPES" inspect.log || { cat inspect.log >&2; exit 1; }
if [[ "$live_has_nax" = "1" ]]; then
  inspect YES "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple-m5-ultra-512.yaml"
else
  inspect NO "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple-m5-ultra-512.yaml"
fi
inspect NO "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple9.yaml"
inspect YES "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple9.yaml"
inspect NO "$qd/recipes/apple-metal.yaml" --device "$fixtures/apple10.yaml" --endpoint cpu
inspect YES "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint rdna4
inspect NO "$repo/recipes/rdna4-gfx1201.yaml" --device "$fixtures/gfx1201.yaml" --endpoint hip
inspect NO "$repo/recipes/m5-ultra-512.yaml" --device "$fixtures/apple10.yaml"
reject recipe inspect "$qd/recipes/apple-nax.yaml" --device "$fixtures/apple10.yaml" --endpoint cuda

# #442: Passing a lone inheriting recipe to `quickdevice check` or `qpk` refuses with a clear
# missing-fallback diagnostic (not "conflicts with"), and passing the full chain succeeds.
if env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --file "$fixtures/apple10.yaml" --recipe "$qd/recipes/apple-nax.yaml" >qd-mf.log 2>&1; then
  echo "Unexpected success for quickdevice check with missing fallback" >&2
  exit 1
fi
grep -Fq "MissingFallback: 'apple-nax' requires fallback 'apple-metal', which is missing from the recipe set" qd-mf.log || { cat qd-mf.log >&2; exit 1; }
if grep -Fq "conflicts with" qd-mf.log; then
  echo "quickdevice MissingFallback still says 'conflicts with'" >&2
  cat qd-mf.log >&2
  exit 1
fi
env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --file "$fixtures/apple10.yaml" --recipe "$qd/recipes/apple-metal.yaml" --recipe "$qd/recipes/apple-nax.yaml" >qd-chain.log 2>&1 || { cat qd-chain.log >&2; exit 1; }
grep -Fq "SELECTED MATCH" qd-chain.log || { cat qd-chain.log >&2; exit 1; }
if [[ "$live_has_nax" = "1" ]]; then
  grep -Fq "name=apple-nax" qd-chain.log || { cat qd-chain.log >&2; exit 1; }
  # #826 Acceptance: on a NAX Mac with NO flags, a NAX recipe chain matches.
  env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --recipe "$qd/recipes/apple-metal.yaml" --recipe "$qd/recipes/apple-nax.yaml" >qd-live-nax.log 2>&1 || { cat qd-live-nax.log >&2; exit 1; }
  grep -Fq "SELECTED MATCH" qd-live-nax.log || { cat qd-live-nax.log >&2; exit 1; }
  grep -Fq "name=apple-nax" qd-live-nax.log || { cat qd-live-nax.log >&2; exit 1; }
else
  if ! grep -Fq "SELECTED MATCH" qd-chain.log || ! grep -Fq "name=apple-metal" qd-chain.log; then
    cat qd-chain.log >&2
    exit 1
  fi
  if grep -Eq "SELECTED MATCH.*name=apple-nax" qd-chain.log; then
    echo "apple10.yaml unexpectedly selected apple-nax on non-NAX hardware" >&2
    exit 1
  fi
fi
# #826 Acceptance: with --no-metal (no live NAX attestation), declared apple10.yaml NEVER selects apple-nax.
env -i HOME="$work/home" PATH="$PATH" "$quickdevice_bin" check --no-metal --file "$fixtures/apple10.yaml" --recipe "$qd/recipes/apple-metal.yaml" --recipe "$qd/recipes/apple-nax.yaml" >qd-nomtl.log 2>&1 || { cat qd-nomtl.log >&2; exit 1; }
grep -Fq "SELECTED MATCH device=apple-m5 recipe=$qd/recipes/apple-metal.yaml name=apple-metal" qd-nomtl.log || { cat qd-nomtl.log >&2; exit 1; }
grep -Fq "MISMATCH device=apple-m5 recipe=$qd/recipes/apple-nax.yaml" qd-nomtl.log || { cat qd-nomtl.log >&2; exit 1; }

mkdir -p "$work/mf-proj"
cat > "$work/mf-proj/quickpack.yaml" <<'YAML'
package:
  name: mf-proj
  version: 0.1.0
YAML
if (cd "$work/mf-proj" && run_qpk list --device "$fixtures/apple10.yaml" --recipe "$qd/recipes/apple-nax.yaml") >qpk-mf.log 2>&1; then
  echo "Unexpected success for qpk list with missing fallback" >&2
  exit 1
fi
grep -Fq "qpk: recipe set refused (MissingFallback): 'apple-nax' requires fallback 'apple-metal', which is missing from the recipe set" qpk-mf.log || { cat qpk-mf.log >&2; exit 1; }
if grep -Fq "conflicts with" qpk-mf.log; then
  echo "qpk MissingFallback still says 'conflicts with'" >&2
  cat qpk-mf.log >&2
  exit 1
fi
(cd "$work/mf-proj" && run_qpk list --device "$fixtures/apple10.yaml" --recipe "$qd/recipes/apple-metal.yaml" --recipe "$qd/recipes/apple-nax.yaml") >qpk-chain.log 2>&1 || { cat qpk-chain.log >&2; exit 1; }
if [[ "$live_has_nax" = "1" ]]; then
  grep -Fq "applied recipe 'apple-nax'" qpk-chain.log || { cat qpk-chain.log >&2; exit 1; }
else
  grep -Fq "applied recipe 'apple-metal'" qpk-chain.log || { cat qpk-chain.log >&2; exit 1; }
  if grep -Fq "applied recipe 'apple-nax'" qpk-chain.log; then
    echo "qpk list unexpectedly applied apple-nax on non-NAX hardware" >&2
    exit 1
  fi
fi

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
for predicate in 'unified_memory: false' 'endpoint: cpu' 'vendor: apple' 'arch: arm64'; do
  printf 'target:\n  %s\n' "$predicate" > unknown.yaml
  inspect NO unknown.yaml --device "$fixtures/unknown.yaml"
done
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
report metal/32/stable --recipe 16.yaml --recipe 32.yaml
report metal/32/stable --recipe 32.yaml --recipe 16.yaml
report cpu/8/stable --endpoint cpu --recipe 16.yaml --recipe 32.yaml
report metal/8/stable
rm -f result
reject run --device profile.yaml --recipe patch-16.yaml --recipe patch-32.yaml report
grep -Fq ConflictingPatchReplacement reject.log
test ! -e result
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
mkdir -p nax
cat > nax/quickpack.yaml <<'YAML'
package:
  name: nax-consumer
  version: 1.0.0
scripts:
  show: 'echo "${QPK_SETTING_NAX-unset}" > nax.out'
  serve: 'qpk run engine'
  engine: 'echo "${QPK_SETTING_NAX-unset}" > nax.out'
YAML

case "$(uname -s)" in
  Darwin) default_ep=metal ;;
  *) default_ep=cpu ;;
esac

# Proof Test 1 (#826 R9): quickdevice owns host probing; qpk resolves live host facts through
# quickdevice.resolveDevice so matching recipes apply with no --device flag, and saved choices
# under $HOME/.quickdevice/choices/ survive `qpk install` and `qpk clean`.
if [[ "$live_vendor" != "apple" ]]; then
  echo "skipped: live probe vendor is not apple"
else
  mkdir -p obs-t1/dep-orig obs-t1/dep-override "$work/home/.quickdevice/choices"
  echo "orig" > obs-t1/dep-orig/file.txt
  echo "override" > obs-t1/dep-override/file.txt
  printf 'schema_version: 1\ndevice_id: sentinel\nbackend: metal\n' > "$work/home/.quickdevice/choices/sentinel.yaml"
  cat > obs-t1/quickpack.yaml <<'YAML'
package:
  name: obs-t1-app
  version: 0.1.0
licenses:
  check: false
libs:
  demo:
    source: path
    path: dep-orig
YAML
  cat > obs-t1/apple-override.yaml <<'YAML'
recipe:
  name: apple-override
target:
  vendor: apple
overrides:
  libs:
    demo:
      path: dep-override
YAML
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" \
    QPK_RECIPES="$work/obs-t1/apple-override.yaml" \
    "$qpk" lock >t1-lock.log 2>&1) || { cat obs-t1/t1-lock.log >&2; exit 1; }
  test -f obs-t1/quickpack.lock
  grep -Fq "recipe: apple-override" obs-t1/quickpack.lock || { cat obs-t1/quickpack.lock >&2; exit 1; }
  grep -Fq "resolved: path:dep-override" obs-t1/quickpack.lock || { cat obs-t1/quickpack.lock >&2; exit 1; }
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" \
    QPK_RECIPES="$work/obs-t1/apple-override.yaml" \
    "$qpk" install --no-build >t1-inst.log 2>&1) || { cat obs-t1/t1-inst.log >&2; exit 1; }
  test -f "$work/home/.quickdevice/choices/sentinel.yaml"
  (cd obs-t1 && env -i HOME="$work/home" PATH="$PATH" "$qpk" clean >t1-clean.log 2>&1) || { cat obs-t1/t1-clean.log >&2; exit 1; }
  test -f "$work/home/.quickdevice/choices/sentinel.yaml"
fi

# Proof Test 2 (#826 R9): qpk run exports QPK_ENDPOINT from quickdevice.resolveDevice and
# QPK_DEVICE from the resolved device profile.
mkdir -p obs-t2
cat > obs-t2/quickpack.yaml <<'YAML'
package:
  name: obs-t2-app
  version: 0.1.0
scripts:
  envcheck: 'printf "%s %s\n" "${QPK_DEVICE-unset}" "$QPK_ENDPOINT" > out.txt'
YAML
(cd obs-t2 && env -i HOME="$work/home" PATH="$PATH" "$qpk" run envcheck >t2.log 2>&1) || { cat obs-t2/t2.log >&2; exit 1; }
read -r t2_dev t2_ep < obs-t2/out.txt
test "$t2_ep" = "$default_ep" || {
  echo "Test 2 failed: expected endpoint '$default_ep', got '$t2_ep'" >&2
  exit 1
}
test -n "$t2_dev" || { echo "Test 2 failed: empty QPK_DEVICE" >&2; exit 1; }

# Proof Test 3 (R09/R11/R13): top-level `qpk lock`, then `qpk run ci` running nested `qpk install --frozen` passes.
mkdir -p obs-t3/dep
echo "payload" > obs-t3/dep/data.txt
cat > obs-t3/quickpack.yaml <<'YAML'
package:
  name: obs-t3-app
  version: 0.1.0
licenses:
  check: false
libs:
  demo:
    source: path
    path: dep
scripts:
  ci: 'qpk install --frozen'
YAML
(cd obs-t3 && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" "$qpk" lock >t3-lock.log 2>&1) || { cat obs-t3/t3-lock.log >&2; exit 1; }
(cd obs-t3 && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" "$qpk" run ci >t3-ci.log 2>&1) || { cat obs-t3/t3-ci.log >&2; exit 1; }

# Proof Test 4 (#340 gate + Invariant 3 + D2(a) + #826 attested features):
for order in "$qd/recipes/apple-nax.yaml,$qd/recipes/apple-metal.yaml" "$qd/recipes/apple-metal.yaml,$qd/recipes/apple-nax.yaml"; do
  rm -f nax/nax.out
  (cd nax && env -i HOME="$work/home" PATH="$PATH" QPK_RECIPES="$order" "$qpk" list --device "$fixtures/apple10.yaml" >nax-list.log 2>&1)
  grep -Fq "applied recipe 'apple-metal'" nax/nax-list.log
  if [[ "$live_has_nax" = "1" ]]; then
    grep -Fq "applied recipe 'apple-nax'" nax/nax-list.log
    # Runtime export (`qpk run`) refuses QPK_SETTING_NAX=1 when live NAX observer returns false.
    if (cd nax && env -i HOME="$work/home" PATH="$work/fault-bin:$PATH" \
        QPK_TEST_OBSERVE_NAX=0 QPK_RECIPES="$order" \
        "$fault_cli_bin" run --device "$fixtures/apple10.yaml" show >nax-run-false.log 2>&1); then
      echo "expected qpk run to refuse NAX export when observer returns false" >&2
      cat nax/nax-run-false.log >&2
      exit 1
    fi
    grep -Fq "UnobservedHardwareFeature" nax/nax-run-false.log
    grep -Fq "QPK_SETTING_NAX" nax/nax-run-false.log
    test ! -e nax/nax.out
    # D2(a): when declared file selects apple-nax AND observer returns true, QPK_SETTING_NAX=1 is exported.
    (cd nax && env -i HOME="$work/home" PATH="$work/fault-bin:$PATH" \
      QPK_TEST_OBSERVE_NAX=1 QPK_RECIPES="$order" \
      "$fault_cli_bin" run --device "$fixtures/apple10.yaml" show >nax-run-true.log 2>&1) || { cat nax/nax-run-true.log >&2; exit 1; }
    test "$(cat nax/nax.out)" = "1"
  else
    # Non-NAX hardware: declared apple10.yaml never matches apple-nax (#826).
    if grep -Fq "applied recipe 'apple-nax'" nax/nax-list.log; then
      echo "non-NAX host unexpectedly selected apple-nax from declared apple10.yaml" >&2
      exit 1
    fi
  fi
done
# #340 negative control: spoofing env vars (QPK_FEATURES, QPK_GPU_FAMILY, QPK_VENDOR, QPK_SETTING_NAX)
# on a non-Apple10 / non-Metal-4 profile must never select apple-nax or export QPK_SETTING_NAX=1.
rm -f nax/nax.out
(cd nax && env -i HOME="$work/home" PATH="$PATH" \
  QPK_VENDOR=apple QPK_GPU_FAMILY=apple10 QPK_ENDPOINT=metal \
  QPK_FEATURES="metal4,nax_int8,nax_bf16,simdgroup_matrix" \
  QPK_SETTING_NAX=1 \
  QPK_RECIPES="$qd/recipes/apple-metal.yaml,$qd/recipes/apple-nax.yaml" \
  "$qpk" run --device "$fixtures/apple9.yaml" show >nax-spoof.log 2>&1)
if grep -Fq "applied recipe 'apple-nax'" nax/nax-spoof.log; then
  echo "env spoof unexpectedly selected apple-nax" >&2
  cat nax/nax-spoof.log >&2
  exit 1
fi
test "$(cat nax/nax.out)" = "0"
# Invariant 3: inherited QPK_SETTING_NAX=1 with no NAX recipe is unconditionally stripped from child env
# (both with a declared device and without one, and even when the NAX observer returns true).
rm -f nax/nax.out
(cd nax && env -i HOME="$work/home" PATH="$PATH" \
  QPK_SETTING_NAX=1 \
  "$qpk" run --device "$fixtures/apple9.yaml" show >nax-strip-dev.log 2>&1)
test "$(cat nax/nax.out)" = "unset"
rm -f nax/nax.out
(cd nax && env -i HOME="$work/home" PATH="$work/fault-bin:$PATH" \
  QPK_TEST_OBSERVE_NAX=1 QPK_SETTING_NAX=1 \
  "$fault_cli_bin" run show >nax-strip-nodev.log 2>&1)
test "$(cat nax/nax.out)" = "unset"

# Proof Test 5 (nested NAX with QPK_DEVICE_FILE + shipped qpk ignores stub env var):
rm -f nax/nax.out
if [[ "$live_has_nax" = "1" ]]; then
  (cd nax && env -i HOME="$work/home" PATH="$work/fault-bin:$PATH" \
    QPK_DEVICE_FILE="$fixtures/apple10.yaml" \
    QPK_RECIPES="$qd/recipes/apple-metal.yaml:$qd/recipes/apple-nax.yaml" \
    QPK_TEST_OBSERVE_NAX=1 \
    "$work/fault-bin/qpk" run serve >nax-nested-true.log 2>&1) || { cat nax/nax-nested-true.log >&2; exit 1; }
  test "$(cat nax/nax.out)" = "1"

  rm -f nax/nax.out
  if (cd nax && env -i HOME="$work/home" PATH="$work/fault-bin:$PATH" \
      QPK_DEVICE_FILE="$fixtures/apple10.yaml" \
      QPK_RECIPES="$qd/recipes/apple-metal.yaml:$qd/recipes/apple-nax.yaml" \
      QPK_TEST_OBSERVE_NAX=0 \
      "$work/fault-bin/qpk" run serve >nax-nested-false.log 2>&1); then
    echo "Test 5 failed: nested NAX run should be refused when observer is false" >&2
    cat nax/nax-nested-false.log >&2
    exit 1
  fi
  grep -Fq "UnobservedHardwareFeature" nax/nax-nested-false.log
  test ! -e nax/nax.out

  # Shipped `qpk` binary must completely ignore `QPK_TEST_OBSERVE_NAX` (no env-var stub compiled in).
  rm -f nax/nax.out
  (cd nax && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" \
    QPK_DEVICE_FILE="$fixtures/apple10.yaml" \
    QPK_RECIPES="$qd/recipes/apple-metal.yaml:$qd/recipes/apple-nax.yaml" \
    QPK_TEST_OBSERVE_NAX=0 \
    "$work/shipped-bin/qpk" run serve >nax-shipped-ignore.log 2>&1) || { cat nax/nax-shipped-ignore.log >&2; exit 1; }
  test "$(cat nax/nax.out)" = "1"
  rm -f nax/nax.out
  (cd nax && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" \
    QPK_DEVICE_FILE="$fixtures/apple10.yaml" \
    QPK_RECIPES="$qd/recipes/apple-metal.yaml:$qd/recipes/apple-nax.yaml" \
    QPK_TEST_OBSERVE_NAX=invalid \
    "$work/shipped-bin/qpk" run serve >nax-shipped-invalid.log 2>&1) || { cat nax/nax-shipped-invalid.log >&2; exit 1; }
  test "$(cat nax/nax.out)" = "1"
else
  # Non-NAX hardware: attested NAX never selects apple-nax, so QPK_SETTING_NAX=0 from apple-metal.
  (cd nax && env -i HOME="$work/home" PATH="$work/shipped-bin:$PATH" \
    QPK_DEVICE_FILE="$fixtures/apple10.yaml" \
    QPK_RECIPES="$qd/recipes/apple-metal.yaml:$qd/recipes/apple-nax.yaml" \
    QPK_TEST_OBSERVE_NAX=1 \
    "$work/shipped-bin/qpk" run serve >nax-shipped-ignore.log 2>&1) || { cat nax/nax-shipped-ignore.log >&2; exit 1; }
  test "$(cat nax/nax.out)" = "0"
fi
# Parity: qpk and quickdevice check must agree on the same profile + recipe set.
python3 - "$qpk" "$quickdevice_bin" "$work" "$qd" "$repo" "$live_has_nax" <<'PY'
import json, os, subprocess, sys

qpk, qd_bin, work, qd, repo, live_has_nax = sys.argv[1:7]
fixtures = os.path.join(qd, 'src', 'fixtures')
env = {'HOME': os.path.join(work, 'home'), 'PATH': os.environ['PATH']}


def write(name, text):
    path = os.path.join(work, name)
    with open(path, 'w') as f:
        f.write(text)
    return path


def run_quickdevice(profile, endpoint, recipes):
    args = [qd_bin, 'check', '--file', profile, '--json']
    if endpoint:
        args += ['--endpoint', endpoint]
    for r in recipes:
        args += ['--recipe', r]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    decisions = None
    if p.stdout.strip():
        try:
            decisions = json.loads(p.stdout)
        except Exception:
            decisions = None
    if isinstance(decisions, dict):
        decisions = [decisions]
    return p.returncode, decisions, p.stderr.decode()


def run_qpk(profile, endpoint, recipes):
    args = [qpk, 'list', '--device', profile]
    if endpoint:
        args += ['--endpoint', endpoint]
    for r in recipes:
        args += ['--recipe', r]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work, env=env)
    err = p.stderr.decode()
    applied = []
    skipped = []
    for line in err.splitlines():
        if line.startswith("qpk: applied recipe '"):
            rest = line[len("qpk: applied recipe '"):]
            name, _, tail = rest.partition("' (")
            path = tail.split(') for endpoint=', 1)[0]
            applied.append((name, path))
        elif line.startswith('qpk: skipping recipe '):
            skipped.append(line)
    return p.returncode, applied, skipped, err


def assert_parity(label, profile, endpoint, recipes, expect_rc, expect_refused=False):
    q_rc, decisions, q_err = run_quickdevice(profile, endpoint, recipes)
    k_rc, applied, skipped, k_err = run_qpk(profile, endpoint, recipes)
    assert q_rc == expect_rc, (label, 'quickdevice rc', q_rc, q_err)
    if expect_refused:
        assert k_rc != 0, (label, 'qpk accepted; quickdevice refused', k_err)
        assert q_rc != 0, (label, q_rc, q_err)
        return q_err, k_err
    assert k_rc == 0, (label, 'qpk rc', k_rc, k_err)
    assert decisions is not None, (label, 'no quickdevice decisions', q_err)
    qd_chain = [(d['name'], d['recipe']) for d in decisions if d['matched']]
    assert qd_chain == applied, (label, 'chain mismatch', qd_chain, applied)
    qd_selected = [(d['name'], d['recipe']) for d in decisions if d['selected']]
    k_selected = applied[-1:]
    assert qd_selected == k_selected, (label, 'selected mismatch', qd_selected, k_selected)
    return qd_chain, skipped


profile_m5u = os.path.join(fixtures, 'apple-m5-ultra-512.yaml')
apple_chain = [os.path.join(qd, 'recipes', 'apple-metal.yaml'),
               os.path.join(qd, 'recipes', 'apple-nax.yaml'),
               os.path.join(repo, 'recipes', 'm5-ultra-512.yaml')]
import itertools
for order in itertools.permutations(apple_chain):
    chain, _ = assert_parity('chain_order', profile_m5u, None, list(order), 0)
    if live_has_nax == '1':
        assert chain == [('apple-metal', apple_chain[0]),
                         ('apple-nax', apple_chain[1]),
                         ('m5-ultra-512', apple_chain[2])], chain
    else:
        assert chain == [('apple-metal', apple_chain[0])], chain

profile_apple10 = os.path.join(fixtures, 'apple10.yaml')
root = write('parity-nroot.yaml', 'name: nroot\ntarget:\n  vendor: apple\n  endpoint: metal\n')
child = write('parity-nchild.yaml',
              'recipe:\n  name: nchild\n  fallback: nroot\ntarget:\n'
              '  vendor: apple\n  endpoint: metal\n  gpu_family: apple10\n')
chain, _ = assert_parity('top_level_name', profile_apple10, None, [child, root], 0)
assert chain == [('nroot', root), ('nchild', child)], chain

unnamed_apple = write('parity-unnamed-apple.yaml', 'target:\n  vendor: apple\n  endpoint: metal\n')
unnamed_amd = write('parity-unnamed-amd.yaml', 'target:\n  vendor: amd\n  endpoint: rdna4\n')
chain, _ = assert_parity('unnamed_recipes', profile_apple10, None, [unnamed_amd, unnamed_apple], 0)
assert [(n, p) for n, p in chain] == [(chain[0][0], unnamed_apple)], chain
assert chain[0][0].startswith('unnamed-') and len(chain[0][0]) == len('unnamed-') + 8, chain

targetless = write('parity-targetless.yaml', 'recipe:\n  name: targetless\nenv:\n  TILE: "16"\n')
assert_parity('targetless_refusal', profile_apple10, None, [targetless], 1, expect_refused=True)

# YAML-class R03/R04/R08: inline `recipe:` flow map or scalar refused, `recipe: # comment`
# accepted, inline `target: {...}` refused with the inline-target message, in both tools.
flow_recipe = write('parity-recipe-flow.yaml',
                    'recipe: {name: kid, fallback: apple-metal}\ntarget:\n  vendor: apple\n  endpoint: metal\n')
assert_parity('recipe_flow_refusal', profile_apple10, None, [flow_recipe], 1, expect_refused=True)
scalar_recipe = write('parity-recipe-scalar.yaml',
                      'recipe: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
assert_parity('recipe_scalar_refusal', profile_apple10, None, [scalar_recipe], 1, expect_refused=True)
comment_recipe = write('parity-recipe-comment.yaml',
                       'recipe: # comment\n  name: kid\ntarget:\n  vendor: apple\n  endpoint: metal\n')
chain, _ = assert_parity('recipe_comment_accept', profile_apple10, None, [comment_recipe], 0)
assert chain == [('kid', comment_recipe)], chain
flow_target = write('parity-target-flow.yaml',
                    'recipe:\n  name: kid\ntarget: {vendor: apple, gpu_family: apple10}\n')
q_err, k_err = assert_parity('target_flow_refusal', profile_apple10, None, [flow_target], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'MissingTarget' in text and 'inline target maps are not supported' in text, text

for idx, cap in enumerate(('capabilities: [nax_int8]\n',
                           'capabilities: {nax_int8: true}\n',
                           'capabilities:\n  nax_int8: true\n')):
    cap_profile = write(f'parity-capabilities-{idx}.yaml',
                        'schema_version: 1\nvendor: apple\nendpoints: [metal]\nfeatures: [nax_int8]\n' + cap)
    assert_parity(f'capabilities_refusal_{idx}', cap_profile, None, [apple_chain[0]], 1, expect_refused=True)

agree_a = write('parity-agree-a.yaml', 'recipe:\n  name: agree-a\ntarget:\n  vendor: apple\n  os: macos\n')
agree_b = write('parity-agree-b.yaml', 'recipe:\n  name: agree-b\ntarget:\n  vendor: apple\n  arch: arm64\n')
q_err, k_err = assert_parity('agreeing_offchain_refusal', profile_apple10, None, [agree_a, agree_b], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'AmbiguousOffChain' in text and 'agree-a' in text and 'agree-b' in text, text

dup_a = write('parity-dup-a.yaml', 'recipe:\n  name: dup\ntarget:\n  vendor: apple\n')
dup_b = write('parity-dup-b.yaml', 'recipe:\n  name: dup\ntarget:\n  vendor: amd\n')
q_err, k_err = assert_parity('duplicate_name_refusal', profile_apple10, None, [dup_a, dup_b], 1, expect_refused=True)
for text in (q_err, k_err):
    assert 'DuplicateEntry' in text and 'dup' in text, text

metal_only = write('parity-metal-only.yaml', 'recipe:\n  name: metal-only\ntarget:\n  endpoint: metal\n')
chain, _ = assert_parity('endpoint_miss', profile_apple10, 'cpu', [metal_only], 0)
assert chain == [], chain

# fsopen (#368, #425, D03-D06): quickdevice CLI refuses FIFOs without hanging,
# refuses symlinked ./quickdevice.yaml, and declare never overwrites an oversize file.
fs_dir = os.path.join(work, 'qd-fsopen')
os.makedirs(fs_dir, exist_ok=True)
fifo_file = os.path.join(fs_dir, 'trap.yaml')
os.mkfifo(fifo_file)
clean_env = {k: v for k, v in os.environ.items() if k not in ('QUICKDEVICE_FILE', 'QPK_DEVICE', 'QPK_DEVICE_FILE')}
clean_env['HOME'] = fs_dir

# D04: show --file <fifo>
p = subprocess.run([qd_bin, 'show', '--file', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D05: check --recipe <fifo>
p = subprocess.run([qd_bin, 'check', '--file', profile_apple10, '--recipe', fifo_file, '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)

# D03: implicit ./quickdevice.yaml FIFO and symlink refused by probe
proj_fifo = os.path.join(fs_dir, 'quickdevice.yaml')
os.mkfifo(proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'NotRegular' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

outside_ov = os.path.join(work, 'outside-ov.yaml')
with open(outside_ov, 'w') as fh:
    fh.write('name: outside-ov\n')
os.symlink(outside_ov, proj_fifo)
p = subprocess.run([qd_bin, 'probe', '--no-metal'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'IsSymlink' in p.stderr, (p.returncode, p.stderr)
os.unlink(proj_fifo)

# D06: declare on >2 MiB file fails closed with TooLarge and does NOT overwrite the user's file
big_decl = os.path.join(fs_dir, 'big-declare.yaml')
big_len = 2 * 1024 * 1024 + 64
with open(big_decl, 'wb') as fh:
    fh.write(b'# ' + b'x' * (big_len - 2))
p = subprocess.run([qd_bin, 'declare', '--file', big_decl, '--no-metal', '--tag', 'x'],
                   cwd=fs_dir, env=clean_env, capture_output=True, text=True, timeout=5)
assert p.returncode != 0 and 'TooLarge' in p.stderr, (p.returncode, p.stderr)
assert os.path.getsize(big_decl) == big_len, os.path.getsize(big_decl)

# #503: quickdevice emits scalars through qsyaml's writer so number-like strings ("26.2",
# "1e3", "0x10"), indicator starts ("-x"), and control bytes round-trip into qpk's loader.
rt_dir = os.path.join(work, 'qd-yaml-503')
os.makedirs(rt_dir, exist_ok=True)
seed_profile = os.path.join(rt_dir, 'seed.yaml')
with open(seed_profile, 'w') as fh:
    fh.write(
        'schema_version: 1\n'
        'name: "seed"\n'
        'device_id: "?q"\n'
        'chip: "- x"\n'
        'vendor: apple\n'
        'arch: arm64\n'
        'os: macos\n'
        'gpu_family: "-x"\n'
        'endpoints:\n'
        '  - metal\n'
        'runtime_abi: "0x10"\n'
        'driver_version: "1e3"\n'
        'os_version: "26.2"\n'
        'features: []\n'
        'tags: []\n'
        'overrides:\n'
        '  NUM_VER: "26.2"\n'
    )
# Use `quickdevice declare` on seed.yaml to also inject control bytes (\x08/\x0c) into `name`
# and emit the profile through quickdevice's YAML writer.
p = subprocess.run(
    [qd_bin, 'declare', '--file', seed_profile, '--no-metal', '--name', 'ctrl\x08\x0cname'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

with open(seed_profile, 'rb') as fh:
    emitted_bytes = fh.read()
assert b'os_version: "26.2"\n' in emitted_bytes, emitted_bytes
assert b'driver_version: "1e3"\n' in emitted_bytes, emitted_bytes
assert b'runtime_abi: "0x10"\n' in emitted_bytes, emitted_bytes
assert b'device_id: "?q"\n' in emitted_bytes, emitted_bytes
assert b'chip: "- x"\n' in emitted_bytes, emitted_bytes
assert b'\x08' not in emitted_bytes and b'\x0c' not in emitted_bytes, emitted_bytes
assert b'name: "ctrl\\b\\fname"\n' in emitted_bytes, emitted_bytes

match_recipe = os.path.join(rt_dir, 'match-503.yaml')
with open(match_recipe, 'w') as fh:
    fh.write(
        'recipe:\n'
        '  name: match-503\n'
        'target:\n'
        '  endpoint: metal\n'
        '  chip: "- x"\n'
        '  gpu_family: "-x"\n'
        '  driver_version: "1e3"\n'
        '  runtime_abi: "0x10"\n'
    )
p = subprocess.run(
    [qpk, 'recipe', 'inspect', match_recipe, '--device', seed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
combined = p.stdout + p.stderr
assert p.returncode == 0 and 'Matches current host: YES' in combined, (p.returncode, p.stdout, p.stderr)
assert 'device=?q, chip=- x, vendor=apple, gpu_family=-x' in combined, combined

# Also check live `quickdevice probe --yaml --no-overlay --no-metal` is accepted by qpk.
probed_profile = os.path.join(rt_dir, 'probed.yaml')
p = subprocess.run(
    [qd_bin, 'probe', '--yaml', '--no-overlay', '--no-metal'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stderr)
with open(probed_profile, 'w') as fh:
    fh.write(p.stdout)
any_recipe = os.path.join(rt_dir, 'any-503.yaml')
with open(any_recipe, 'w') as fh:
    fh.write('recipe:\n  name: any-503\ntarget:\n  endpoint: cpu\n')
p = subprocess.run(
    [qpk, 'recipe', 'inspect', any_recipe, '--device', probed_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #561: QPK_ENDPOINT and QPK_DEVICE are reserved qpk run outputs; refused in both
# device profile `overrides:` and recipe `env:` naming both key and file.
for rkey in ('QPK_ENDPOINT', 'QPK_DEVICE'):
    bad_prof = os.path.join(rt_dir, f'reserved-profile-{rkey}.yaml')
    with open(bad_prof, 'w') as fh:
        fh.write(f'schema_version: 1\nendpoints: [metal, cuda]\noverrides:\n  {rkey}: cuda\n')
    p = subprocess.run(
        [qpk, 'recipe', 'inspect', any_recipe, '--device', bad_prof],
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    out = p.stdout + p.stderr
    assert p.returncode != 0 and 'ReservedOutputKey' in out and rkey in out and bad_prof in out, (rkey, p.returncode, out)

    bad_rec = os.path.join(rt_dir, f'reserved-recipe-{rkey}.yaml')
    with open(bad_rec, 'w') as fh:
        fh.write(f'recipe:\n  name: bad-{rkey.lower()}\ntarget:\n  endpoint: metal\nenv:\n  {rkey}: cuda\n')
    p = subprocess.run(
        [qpk, 'recipe', 'inspect', bad_rec, '--device', probed_profile],
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    out = p.stdout + p.stderr
    assert p.returncode != 0 and 'ReservedOutputKey' in out and rkey in out and bad_rec in out, (rkey, p.returncode, out)

# #532: second `quickdevice declare` on a profile with \b/\f stays byte-stable (no \\b drift),
# and `quickdevice` + `qpk` decode \b, \f, and \uXXXX identically.
esc_profile = os.path.join(rt_dir, 'esc-532.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--name', 'a\x08b\x0cc'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    first_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in first_bytes, first_bytes

p = subprocess.run(
    [qd_bin, 'declare', '--file', esc_profile, '--no-metal', '--tag', 't9'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(esc_profile, 'rb') as fh:
    second_bytes = fh.read()
assert b'name: "a\\bb\\fc"\n' in second_bytes, second_bytes
assert b'\\\\b' not in second_bytes and b'\\\\f' not in second_bytes, second_bytes

p = subprocess.run(
    [qpk, 'recipe', 'inspect', any_recipe, '--device', esc_profile],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)

# #530: `quickdevice declare` refuses unrepresentable control bytes (0x01) with
# UnrepresentableScalar and writes no file.
unrep_profile = os.path.join(rt_dir, 'unrep-530.yaml')
p = subprocess.run(
    [qd_bin, 'declare', '--file', unrep_profile, '--no-metal', '--name', 'a\x01b'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode != 0 and 'UnrepresentableScalar' in (p.stdout + p.stderr), (p.returncode, p.stdout, p.stderr)
assert not os.path.exists(unrep_profile), 'unrepresentable declare must not create output file'

# ── #620: Single complete-profile reader parity (`quickdevice` vs `qpk`) ──────
import re
p620_dir = os.path.join(rt_dir, 'p620')
os.makedirs(p620_dir, exist_ok=True)
key_re = re.compile(r"\(key '([^']+)'\):\s*([^\n]+)")

# Cross-tool refusal cases: (slug, yaml_text, expected_diag_key, required_msg_tokens)
# Files are named neutrally (r00.yaml, ...) so paths can never match key or message tokens.
refusal_cases = [
    # Group 1 aliases (must name both alias key and canonical key in message)
    ('alias_id', 'id: apple-m5\nendpoints: [metal]\n', 'id', ['device_id']),
    ('alias_model', 'model: "Apple M5"\nendpoints: [metal]\n', 'model', ['chip']),
    ('alias_family', 'family: apple10\nendpoints: [metal]\n', 'family', ['gpu_family']),
    ('alias_cores', 'cores: 40\nendpoints: [metal]\n', 'cores', ['gpu_cores']),
    ('alias_memory_gb', 'memory_gb: 64\nendpoints: [metal]\n', 'memory_gb', ['vram_gb']),
    ('alias_vram_gib', 'vram_gib: 64\nendpoints: [metal]\n', 'vram_gib', ['vram_gb']),
    ('alias_memory_gib', 'memory_gib: 64\nendpoints: [metal]\n', 'memory_gib', ['vram_gb']),
    ('alias_total_gb', 'total_gb: 64\nendpoints: [metal]\n', 'total_gb', ['vram_gb']),
    ('alias_supported_endpoints', 'supported_endpoints: [metal]\n', 'supported_endpoints', ['endpoints']),
    ('alias_endpoint', 'endpoint: metal\nendpoints: [metal]\n', 'endpoint', ['endpoints']),
    ('alias_default_endpoint', 'default_endpoint: metal\nendpoints: [metal]\n', 'default_endpoint', ['endpoints']),
    # Group 2 map forms
    ('map_endpoints', 'endpoints:\n  metal: true\n', 'endpoints', ['list']),
    ('map_features', 'endpoints: [metal]\nfeatures:\n  nax: true\n', 'features', ['list']),
    ('map_tags', 'endpoints: [metal]\ntags:\n  fast: true\n', 'tags', ['list']),
    # Group 3 nested sections & bad device wrapper
    ('sec_host', 'host:\n  os: macos\n', 'host', ['flat']),
    ('sec_hardware', 'hardware:\n  vram_gb: 64\n', 'hardware', ['flat']),
    ('sec_gpu', 'gpu:\n  gpu_cores: 40\n', 'gpu', ['flat']),
    ('sec_memory', 'memory:\n  vram_gb: 64\n', 'memory', ['flat']),
    ('device_siblings', 'device:\n  vendor: apple\nvendor: apple\n', 'device', ['sibling']),
    ('device_scalar', 'device: apple-m5\n', 'device', ['device_id']),
    # Group 4 validation
    ('bad_vendor', 'vendor: bogus\nendpoints: [metal]\n', 'vendor', ['vendor']),
    ('bad_arch', 'arch: riscv64\nendpoints: [metal]\n', 'arch', ['arch']),
    ('bad_os', 'os: plan9\nendpoints: [metal]\n', 'os', ['os']),
    ('bad_ep_dash', 'endpoints: ["-metal"]\n', 'endpoints', ['endpoint']),
    ('bad_ep_default', 'endpoints: [default]\n', 'endpoints', ['default']),
    ('bad_ep_unknown', 'endpoints: [unknown]\n', 'endpoints', ['unknown']),
    ('bad_ov_key', 'endpoints: [metal]\noverrides:\n  BAD-KEY: "1"\n', 'BAD-KEY', ['C identifier']),
    ('bad_ov_val_nl', 'endpoints: [metal]\noverrides:\n  GOOD_KEY: "a\\nb"\n', 'GOOD_KEY', ['override']),
    # Group 5 complete-mode rules
    ('ov_add_ep', 'add_endpoints: [metal]\n', 'add_endpoints', ['overlay']),
    ('ov_rem_ep', 'remove_endpoints: [metal]\n', 'remove_endpoints', ['overlay']),
    ('ov_add_feat', 'add_features: [metal4]\n', 'add_features', ['overlay']),
    ('ov_rem_feat', 'remove_features: [metal4]\n', 'remove_features', ['overlay']),
    ('ov_add_tags', 'add_tags: [t1]\n', 'add_tags', ['overlay']),
    ('ov_rem_tags', 'remove_tags: [t1]\n', 'remove_tags', ['overlay']),
    ('empty_doc', '# only a comment\n', '<document>', ['empty']),
    ('quoted_int', 'vram_gb: "64"\nendpoints: [metal]\n', 'vram_gb', ['integer']),
    ('bad_schema', 'schema_version: 2\nendpoints: [metal]\n', 'schema_version', ['schema_version']),
    ('capabilities', 'capabilities: [metal4]\nendpoints: [metal]\n', 'capabilities', ['features']),
]

for idx, (slug, text, want_key, want_msg_tokens) in enumerate(refusal_cases):
    fpath = os.path.join(p620_dir, f'r{idx:02d}.yaml')
    with open(fpath, 'w') as fh:
        fh.write(text)
    p_qd = subprocess.run([qd_bin, 'show', '--file', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5)
    p_qpk = subprocess.run([qpk, 'recipe', 'inspect', any_recipe, '--device', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5)
    out_qd = p_qd.stdout + p_qd.stderr
    out_qpk = p_qpk.stdout + p_qpk.stderr
    assert p_qd.returncode != 0, (slug, 'quickdevice accepted', out_qd)
    assert p_qpk.returncode != 0, (slug, 'qpk accepted', out_qpk)
    m_qd = key_re.search(out_qd)
    m_qpk = key_re.search(out_qpk)
    assert m_qd is not None, (slug, 'quickdevice missing (key ...)', out_qd)
    assert m_qpk is not None, (slug, 'qpk missing (key ...)', out_qpk)
    assert m_qd.group(1) == m_qpk.group(1) == want_key, (slug, m_qd.group(1), m_qpk.group(1), want_key)
    for tok in want_msg_tokens:
        assert tok in m_qd.group(2), (slug, 'quickdevice msg missing token', tok, m_qd.group(2))
        assert tok in m_qpk.group(2), (slug, 'qpk msg missing token', tok, m_qpk.group(2))

# Cross-tool acceptance parity: overrides: null, unknown scalar key, sole device: wrapper.
# Verify both exit 0 and parsed fields match between `quickdevice show --file --json` and `qpk recipe inspect`.
match_apple_recipe = os.path.join(p620_dir, 'match-apple.yaml')
with open(match_apple_recipe, 'w') as fh:
    fh.write(
        'schema: 1\n'
        'recipe:\n'
        '  name: match-apple\n'
        '  version: 1\n'
        'target:\n'
        '  vendor: apple\n'
        '  endpoint: metal\n'
        '  device_id: parity-dev\n'
        'env:\n'
        '  PARITY_HIT: "1"\n'
    )
for idx, (slug, text) in enumerate([
    ('overrides_null', 'schema_version: 1\ndevice_id: parity-dev\nvendor: apple\nendpoints: [metal]\noverrides: null\n'),
    ('unknown_scalar', 'schema_version: 1\ndevice_id: parity-dev\nvendor: apple\nendpoints: [metal]\nslc_exclusive_bytes: 67108864\n'),
    ('device_wrapper', 'device:\n  schema_version: 1\n  device_id: parity-dev\n  vendor: apple\n  endpoints: [metal]\n'),
]):
    fpath = os.path.join(p620_dir, f'a{idx:02d}.yaml')
    with open(fpath, 'w') as fh:
        fh.write(text)
    p_qd = subprocess.run([qd_bin, 'show', '--file', fpath, '--json'], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5)
    p_qpk = subprocess.run([qpk, 'recipe', 'inspect', match_apple_recipe, '--device', fpath], cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5)
    assert p_qd.returncode == 0, (slug, 'quickdevice failed', p_qd.stdout, p_qd.stderr)
    assert p_qpk.returncode == 0, (slug, 'qpk failed', p_qpk.stdout, p_qpk.stderr)
    qd_obj = json.loads(p_qd.stdout)
    assert qd_obj['device_id'] == 'parity-dev' and qd_obj['vendor'] == 'apple' and qd_obj['endpoints'] == ['metal'], (slug, qd_obj)
    qpk_out = p_qpk.stdout + p_qpk.stderr
    assert all(tok in qpk_out for tok in ('endpoint=metal', 'device=parity-dev', 'vendor=apple', 'Matches current host: YES')), (slug, p_qpk.stdout, p_qpk.stderr)

# #620 Test 5: `quickdevice declare` refuses invalid endpoints/override keys before writing.
for slug, extra_args in [
    ('decl_bad_ep_slash', ['--endpoint', 'bad/ep']),
    ('decl_bad_ep_default', ['--endpoint', 'default']),
    ('decl_bad_ep_unknown', ['--endpoint', 'unknown']),
    ('decl_bad_ov_key', ['--override', '123BAD=1']),
]:
    out_p = os.path.join(p620_dir, f'{slug}.yaml')
    p = subprocess.run(
        [qd_bin, 'declare', '--file', out_p, '--no-metal'] + extra_args,
        cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    assert p.returncode != 0, (slug, p.stdout, p.stderr)
    assert not os.path.exists(out_p), (slug, 'declare wrote invalid profile')

# Pre-existing file with invalid endpoint must also be refused before writing.
existing_bad = os.path.join(p620_dir, 'existing-bad.yaml')
orig_bad_bytes = 'schema_version: 1\nvendor: apple\nendpoints: ["-bad"]\n'
with open(existing_bad, 'w') as fh:
    fh.write(orig_bad_bytes)
p = subprocess.run(
    [qd_bin, 'declare', '--file', existing_bad, '--no-metal', '--tag', 't1'],
    cwd=p620_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode != 0, ('existing_bad declare succeeded', p.stdout, p.stderr)
with open(existing_bad) as fh:
    assert fh.read() == orig_bad_bytes, 'existing_bad was modified'

# #415 (Guard Test 8): `quickdevice declare --file <existing>` must never flip any missing
# field from missing to declared or fabricate unset keys (`""`, `0`, `unknown`, `[]`, `{}`).
prov_profile = os.path.join(rt_dir, 'prov-415.yaml')
with open(prov_profile, 'w') as fh:
    fh.write(
        'schema_version: 1\n'
        'name: Prov Test\n'
        'device_id: prov-test\n'
        'chip: Test Chip\n'
        'vendor: apple\n'
        'arch: arm64\n'
        'os: macos\n'
        'gpu_family: apple10\n'
        'endpoints: [metal]\n'
    )
p = subprocess.run(
    [qd_bin, 'show', '--file', prov_profile, '--json'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stderr)
before = json.loads(p.stdout)
missing_before = {k for k, v in before['provenance'].items() if v == 'missing'}
assert {'os_version', 'driver_version', 'runtime_abi', 'gpu_cores', 'vram_gb', 'unified_memory'}.issubset(missing_before), before['provenance']

p = subprocess.run(
    [qd_bin, 'declare', '--file', prov_profile, '--no-metal'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
with open(prov_profile, 'r') as fh:
    prov_yaml = fh.read()
for absent_key in ('os_version:', 'driver_version:', 'runtime_abi:', 'gpu_cores:', 'vram_gb:', 'unified_memory:', 'features:', 'tags:', 'overrides:'):
    assert absent_key not in prov_yaml, (absent_key, prov_yaml)

p = subprocess.run(
    [qd_bin, 'show', '--file', prov_profile, '--json'],
    cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
)
assert p.returncode == 0, (p.returncode, p.stderr)
after = json.loads(p.stdout)
for k in missing_before:
    assert after['provenance'][k] == 'missing', (k, after['provenance'])

# #415 (D5): `quickdevice declare` refuses unset flag values naming the flag.
for flag_args, flag_name in [
    (['--gpu-cores', '0'], '--gpu-cores'),
    (['--vram-gb', '0'], '--vram-gb'),
    (['--chip', ''], '--chip'),
    (['--chip', 'unknown'], '--chip'),
]:
    p = subprocess.run(
        [qd_bin, 'declare', '--file', prov_profile, '--no-metal'] + flag_args,
        cwd=rt_dir, env=clean_env, capture_output=True, text=True, timeout=5,
    )
    assert p.returncode != 0 and flag_name in (p.stdout + p.stderr), (flag_args, p.returncode, p.stdout, p.stderr)

# #826 S1: `qpk resolve --endpoint <foreign>` without --device fails closed and names --device <profile.yaml>.
foreign_ep = 'rdna4' if os.uname().sysname == 'Darwin' else 'metal'
p = subprocess.run(
    [qpk, 'resolve', '--endpoint', foreign_ep],
    cwd=repo, env=clean_env, capture_output=True, text=True, timeout=10,
)
err_text = p.stdout + p.stderr
assert p.returncode != 0, (p.returncode, err_text)
assert f"endpoint '{foreign_ep}' is not supported by this host's devices" in err_text, err_text
assert '--device <profile.yaml>' in err_text, err_text

# #826 S1: packages/backends/quickcuda (`default:` + `cuda:`) provides ONLY `cuda`.
# Without `--device` on a host without CUDA (macOS or GPU-less Linux), refused with hint;
# with a CUDA fixture `--device`, resolves `endpoint: cuda`.
quickcuda_dir = os.path.join(repo, 'packages', 'backends', 'quickcuda')
cuda_fixture = write('cuda_rtx3090.yaml', 'schema_version: 1\ndevice_id: nvidia-rtx-3090\nvendor: nvidia\nendpoints: [cuda]\n')
p_cuda_ok = subprocess.run(
    [qpk, 'resolve', '--device', cuda_fixture],
    cwd=quickcuda_dir, env=clean_env, capture_output=True, text=True, timeout=10,
)
assert p_cuda_ok.returncode == 0, (p_cuda_ok.returncode, p_cuda_ok.stdout, p_cuda_ok.stderr)
assert 'endpoint: cuda' in p_cuda_ok.stdout, p_cuda_ok.stdout

if os.uname().sysname == 'Darwin':
    p_cuda_refuse = subprocess.run(
        [qpk, 'resolve'],
        cwd=quickcuda_dir, env=clean_env, capture_output=True, text=True, timeout=10,
    )
    refuse_out = p_cuda_refuse.stdout + p_cuda_refuse.stderr
    assert p_cuda_refuse.returncode != 0, (p_cuda_refuse.returncode, refuse_out)
    assert '--device <profile.yaml>' in refuse_out, refuse_out

# #826 S1: CPU fallback prints "no usable GPU backend; using cpu" in both qpk and quickdevice check.
cpu_app = os.path.join(work, 'cpu-fallback-app')
os.makedirs(cpu_app, exist_ok=True)
with open(os.path.join(cpu_app, 'quickpack.yaml'), 'w') as fh:
    fh.write(
        'package:\n  name: cpu-only\n  version: 0.1.0\n'
        'entrypoints:\n  cpu:\n    library: libcpu.so\n    symbol: cpu_init\n'
    )
p_cpu_qpk = subprocess.run(
    [qpk, 'resolve'],
    cwd=cpu_app, env=clean_env, capture_output=True, text=True, timeout=10,
)
assert p_cpu_qpk.returncode == 0, (p_cpu_qpk.returncode, p_cpu_qpk.stdout, p_cpu_qpk.stderr)
assert 'endpoint: cpu' in p_cpu_qpk.stdout, p_cpu_qpk.stdout
assert 'no usable GPU backend; using cpu' in p_cpu_qpk.stderr, p_cpu_qpk.stderr

cpu_rec = write('cpu_fallback_recipe.yaml', 'schema: 2\nname: cpu-only\ntarget:\n  endpoint: cpu\n')
p_cpu_qd = subprocess.run(
    [qd_bin, 'check', '--recipe', cpu_rec],
    cwd=cpu_app, env=clean_env, capture_output=True, text=True, timeout=10,
)
assert p_cpu_qd.returncode == 0, (p_cpu_qd.returncode, p_cpu_qd.stdout, p_cpu_qd.stderr)
assert 'no usable GPU backend; using cpu' in p_cpu_qd.stderr, p_cpu_qd.stderr

print('qpk/quickdevice parity checks passed')
PY
echo 'qpk device profile checks passed'
