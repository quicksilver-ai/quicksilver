#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Acceptance tests for Recipes S2a (#822 items 1-4):
# - Dependency target: filter (direct & transitive, attested feature origin check)
# - Refusal of endpoint: inside dependency target: (EndpointInDepTarget)
# - Lock v4 multi-section YAML with provided_backends and R8 section preservation
# - Editing target: predicate triggers ResolutionDrift
# - Legacy v1/v2/v3 lockfiles fail closed with LegacyLockfile
# - Build permit qpk-build-v3 binds section_key + identity
# - Concise one-line device/backend/targets summary on stderr
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-"$repo_root/zig-out/bin/qpk"}
if [ ! -x "$qpk" ]; then
  echo "qpk binary not found or not executable: $qpk" >&2
  exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export QUICKPACK_HOME="$work/qpk-home"
export HOME="$work/home"
mkdir -p "$QUICKPACK_HOME" "$HOME"
unset QPK_DEVICE QUICKSILVER_ENDPOINT

expect_fail() {
  if "$@" >"$work/cmd.log" 2>&1; then
    echo "FAIL: expected failure for: $*" >&2
    cat "$work/cmd.log" >&2
    exit 1
  fi
}

# Build local fixture packages with MIT licenses.
make_pkg() {
  local dir="$1"
  local name="$2"
  local extra_yaml="${3:-}"
  mkdir -p "$dir"
  printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/LICENSE"
  printf 'package:\n  name: %s\n  version: 1.0.0\n  license: MIT\n%s' "$name" "$extra_yaml" > "$dir/quickpack.yaml"
  printf '%s-payload\n' "$name" > "$dir/data.txt"
}

make_pkg "$work/pkgs/common_lib" "common_lib" ""
make_pkg "$work/pkgs/nax_kernel" "nax_kernel" ""
make_pkg "$work/pkgs/apple8_kernel" "apple8_kernel" ""
make_pkg "$work/pkgs/cuda_kernel" "cuda_kernel" ""
make_pkg "$work/pkgs/trans_apple8" "trans_apple8" ""
make_pkg "$work/pkgs/trans_cuda" "trans_cuda" ""

# Parent dep with transitive target:-filtered dependencies.
make_pkg "$work/pkgs/parent_lib" "parent_lib" "$(cat <<YAML
kernels:
  trans_apple8:
    source: path
    path: $work/pkgs/trans_apple8
    endpoints: [metal]
    target:
      vendor: apple
      gpu_family: apple8
  trans_cuda:
    source: path
    path: $work/pkgs/trans_cuda
    endpoints: [cuda]
    target:
      vendor: nvidia
      gpu_family: sm_86
YAML
)"

# Declared device profiles for deterministic cross-device testing.
mkdir -p "$work/profiles"
cat > "$work/profiles/apple8.yaml" <<'YAML'
schema_version: 1
device_id: apple-m2-fixture
chip: Apple M2 Max
vendor: apple
os: macos
arch: arm64
gpu_family: apple8
vram_gb: 64
endpoints: [metal]
features: [simdgroup_matrix]
YAML

cat > "$work/profiles/cuda-sm86.yaml" <<'YAML'
schema_version: 1
device_id: nvidia-rtx3090-fixture
chip: NVIDIA GeForce RTX 3090
vendor: nvidia
os: linux
arch: x86_64
gpu_family: sm_86
vram_gb: 24
endpoints: [cuda]
features: [tensor_cores]
YAML

# Spoofed declared profile claiming nax_int8 without host/metal attestation.
cat > "$work/profiles/spoof-nax.yaml" <<'YAML'
schema_version: 1
device_id: spoof-nax-fixture
chip: Apple M5 Spoof
vendor: apple
os: macos
arch: arm64
gpu_family: apple10
vram_gb: 128
endpoints: [metal]
features: [metal4, nax_int8, simdgroup_matrix]
YAML

# ── Test 1: endpoint: inside dependency target: is refused fail-closed ───────
mkdir -p "$work/t1-endpoint-in-target"
cat > "$work/t1-endpoint-in-target/quickpack.yaml" <<YAML
package:
  name: bad-target-endpoint
  version: 0.1.0
kernels:
  bad_dep:
    source: path
    path: $work/pkgs/nax_kernel
    target:
      vendor: apple
      endpoint: metal
YAML
(
  cd "$work/t1-endpoint-in-target"
  expect_fail "$qpk" lock --device "$work/profiles/apple8.yaml"
  grep -Fq "EndpointInDepTarget" "$work/cmd.log"
  grep -Fq "must not contain 'endpoint:'" "$work/cmd.log"
)
echo "PASS T1: endpoint: inside dependency target: refused with EndpointInDepTarget"

# ── Test 2: Declared-only profile claiming nax_int8 cannot match attested dep ──
mkdir -p "$work/t2-attested"
cat > "$work/t2-attested/quickpack.yaml" <<YAML
package:
  name: nax-gate-app
  version: 0.1.0
entrypoints:
  metal:
    library: lib/app.dylib
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
kernels:
  nax_kernel:
    source: path
    path: $work/pkgs/nax_kernel
    endpoints: [metal]
    target: { required_features: [nax_int8] }
YAML
(
  cd "$work/t2-attested"
  # 2a. Non-NAX Apple M2 declared profile removes NAX -> MUST skip nax_kernel on EVERY host (even a NAX Mac).
  "$qpk" lock --device "$work/profiles/apple8.yaml" >"$work/t2-m2.log" 2>&1
  if [ -d ".quickpack/kernels/nax_kernel" ]; then
    echo "FAIL T2a: non-NAX M2 declared profile installed nax_kernel" >&2
    exit 1
  fi
  grep -Fq "skipped=[nax_kernel]" "$work/t2-m2.log"

  # 2b. Foreign declared profile claiming nax_int8 without matching live host attestation -> MUST skip on EVERY host.
  cat > "$work/profiles/spoof-linux-nax.yaml" <<'YAML2'
schema_version: 1
device_id: spoof-linux-nax
chip: Fake Linux NAX
vendor: nvidia
os: linux
arch: x86_64
gpu_family: sm_86
vram_gb: 24
endpoints: [metal]
features: [nax_int8]
YAML2
  rm -f quickpack.lock
  rm -rf .quickpack .qpk-history
  "$qpk" lock --device "$work/profiles/spoof-linux-nax.yaml" >"$work/t2-spoof-foreign.log" 2>&1
  if [ -d ".quickpack/kernels/nax_kernel" ]; then
    echo "FAIL T2b: foreign declared profile spoofed attested nax_int8" >&2
    exit 1
  fi
  grep -Fq "skipped=[nax_kernel]" "$work/t2-spoof-foreign.log"

  # 2c. Live host probe (no --device): on a NAX Mac, nax_kernel installs & records attested_features;
  #     on a non-NAX host, both live probe AND same-OS spoof-nax.yaml skip nax_kernel.
  rm -f quickpack.lock
  rm -rf .quickpack .qpk-history
  "$qpk" lock >"$work/t2-live.log" 2>&1
  if [ -d ".quickpack/kernels/nax_kernel" ]; then
    grep -Fq "matched=[nax_kernel]" "$work/t2-live.log"
    grep -Fq "attested_features:" quickpack.lock
    grep -Fq "      - nax_int8" quickpack.lock
  else
    grep -Fq "skipped=[nax_kernel]" "$work/t2-live.log"
    rm -f quickpack.lock
    rm -rf .quickpack .qpk-history
    "$qpk" lock --device "$work/profiles/spoof-nax.yaml" >"$work/t2-spoof-same.log" 2>&1
    if [ -d ".quickpack/kernels/nax_kernel" ]; then
      echo "FAIL T2c: declared-only spoof profile installed attested nax_kernel on non-NAX host" >&2
      exit 1
    fi
    grep -Fq "skipped=[nax_kernel]" "$work/t2-spoof-same.log"
  fi
)
echo "PASS T2: attested feature origin enforced for dependency target:"

# ── Test 3: Multi-section Lock v4 (direct + transitive target:), R8 preservation,
#            provided_backends, one-line output, verify & run on both devices ──
mkdir -p "$work/t3-multi"
cat > "$work/t3-multi/quickpack.yaml" <<YAML
package:
  name: multi-device-app
  version: 0.1.0
entrypoints:
  metal:
    library: lib/app_metal.dylib
  cuda:
    library: lib/app_cuda.so
scripts:
  check_env: 'a8_k="QPK_""KERNEL_APPLE8_KERNEL"; cu_k="QPK_""KERNEL_CUDA_KERNEL"; printf "EP=%s A8=%s CU=%s TA8=%s\n" "\${QPK_ENDPOINT:-}" "\$(printenv "\$a8_k" || true)" "\$(printenv "\$cu_k" || true)" "\${QPK_LIB_PARENT_LIB:-}"'
libs:
  parent_lib:
    source: path
    path: $work/pkgs/parent_lib
kernels:
  apple8_kernel:
    source: path
    path: $work/pkgs/apple8_kernel
    endpoints: [metal]
    target:
      vendor: apple
      gpu_family: apple8
  cuda_kernel:
    source: path
    path: $work/pkgs/cuda_kernel
    endpoints: [cuda]
    target:
      vendor: nvidia
      gpu_family: sm_86
YAML
(
  cd "$work/t3-multi"
  # Step 3a: Lock on Device A (Apple M2 / metal / apple8).
  "$qpk" lock --device "$work/profiles/apple8.yaml" >"$work/t3a.log" 2>&1
  grep -Eq '^version: 4$' quickpack.lock
  grep -Fq "metal/macos/arm64+" quickpack.lock
  grep -Fq "apple8_kernel" quickpack.lock
  grep -Fq "trans_apple8" quickpack.lock
  grep -Fq "provided_backends:" quickpack.lock
  grep -Fq "      - cuda" quickpack.lock
  grep -Fq "      - metal" quickpack.lock
  # Ensure per-machine device_id and device_origin are NOT stored in Lock v4!
  if grep -Eq '^\s*(device_id|device_origin):' quickpack.lock; then
    echo "FAIL T3: Lock v4 must not store device_id or device_origin" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  test -d ".quickpack/kernels/apple8_kernel"
  test -d ".quickpack/kernels/trans_apple8"
  if [ -d ".quickpack/kernels/cuda_kernel" ] || [ -d ".quickpack/kernels/trans_cuda" ]; then
    echo "FAIL T3a: cuda deps installed on apple8 device" >&2
    exit 1
  fi
  grep -Fq 'qpk: device apple8 "Apple M2 Max" (declared), backend metal; targets matched=[apple8_kernel] skipped=[cuda_kernel]' "$work/t3a.log"

  # Step 3b: Refresh lock on Device B (NVIDIA sm_86 / cuda / linux / x86_64).
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >"$work/t3b.log" 2>&1
  grep -Eq '^version: 4$' quickpack.lock
  # BOTH sections must exist in quickpack.lock!
  grep -Fq "metal/macos/arm64+" quickpack.lock
  grep -Fq "cuda/linux/x86_64+" quickpack.lock
  grep -Fq "trans_apple8" quickpack.lock
  grep -Fq "trans_cuda" quickpack.lock
  test -d ".quickpack/kernels/cuda_kernel"
  test -d ".quickpack/kernels/trans_cuda"
  if [ -d ".quickpack/kernels/apple8_kernel" ] || [ -d ".quickpack/kernels/trans_apple8" ]; then
    echo "FAIL T3b: apple8 deps installed on cuda device" >&2
    exit 1
  fi
  grep -Fq 'qpk: device sm_86 "NVIDIA GeForce RTX 3090" (declared), backend cuda; targets matched=[cuda_kernel] skipped=[apple8_kernel]' "$work/t3b.log"

  # Step 3c: Verify & run on Device B (warm store) -> 0 ResolutionDrift, cuda env exported, apple8 NOT exported.
  "$qpk" verify --device "$work/profiles/cuda-sm86.yaml" >"$work/t3c-verify.log" 2>&1
  grep -Fq 'qpk: device sm_86' "$work/t3c-verify.log"
  run_b=$("$qpk" run --device "$work/profiles/cuda-sm86.yaml" check_env 2>"$work/t3c-run.err")
  grep -Fq 'qpk: device sm_86' "$work/t3c-run.err"
  grep -Fq "EP=cuda" <<<"$run_b"
  grep -Fq "A8= " <<<"$run_b"
  real_pwd=$(pwd -P)
  grep -Fq "CU=$real_pwd/.quickpack/kernels/cuda_kernel" <<<"$run_b"

  # Step 3d: Install --frozen + verify + run on Device A from the SAME dual-section quickpack.lock!
  cp quickpack.lock dual.lock
  "$qpk" install --frozen --device "$work/profiles/apple8.yaml" >"$work/t3d-inst.log" 2>&1
  cmp dual.lock quickpack.lock
  "$qpk" verify --device "$work/profiles/apple8.yaml" >"$work/t3d-verify.log" 2>&1
  run_a=$("$qpk" run --device "$work/profiles/apple8.yaml" check_env 2>"$work/t3d-run.err")
  grep -Fq "EP=metal" <<<"$run_a"
  grep -Fq "A8=$real_pwd/.quickpack/kernels/apple8_kernel" <<<"$run_a"
  grep -Fq "CU= " <<<"$run_a"

  # Step 3e: qpk resolve emits one-line summary to stderr and YAML to stdout.
  res_out=$("$qpk" resolve --device "$work/profiles/apple8.yaml" 2>"$work/t3e-res.err")
  grep -Fq "library: lib/app_metal.dylib" <<<"$res_out"
  grep -Fq 'qpk: device apple8' "$work/t3e-res.err"
)
echo "PASS T3: multi-section Lock v4 preserves both sections, transitive target: in section key, verify/run succeed without drift"

# ── Test 4: Editing a target: predicate triggers ResolutionDrift ─────────────
(
  cd "$work/t3-multi"
  cp quickpack.yaml quickpack.yaml.bak
  # Edit apple8_kernel's target: predicate (add memory_gb: 64, which STILL matches apple8.yaml!)
  # Even though the same dep matches, editing target: MUST trigger ResolutionDrift!
  python3 - <<'PY'
import pathlib
p = pathlib.Path("quickpack.yaml")
txt = p.read_text()
txt = txt.replace("      gpu_family: apple8\n", "      gpu_family: apple8\n      memory_gb: 64\n", 1)
p.write_text(txt)
PY
  expect_fail "$qpk" verify --device "$work/profiles/apple8.yaml"
  grep -Fq "ResolutionDrift" "$work/cmd.log"
  expect_fail "$qpk" install --frozen --device "$work/profiles/apple8.yaml"
  grep -Fq "ResolutionDrift" "$work/cmd.log"
  expect_fail "$qpk" run --device "$work/profiles/apple8.yaml" check_env
  grep -Fq "ResolutionDrift" "$work/cmd.log"
  mv quickpack.yaml.bak quickpack.yaml
)
echo "PASS T4: editing target: predicate triggers ResolutionDrift"

# ── Test 5: Legacy v1, v2, and v3 lockfiles fail closed with LegacyLockfile ──
mkdir -p "$work/t5-legacy"
cat > "$work/t5-legacy/quickpack.yaml" <<YAML
package:
  name: legacy-check
  version: 0.1.0
scripts:
  noop: "true"
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t5-legacy"
  for ver in 1 2 3; do
    if [ "$ver" -eq 1 ]; then
      printf 'version: 1\npackages: {}\n' > quickpack.lock
    else
      printf 'version: %d\nresolution: null\npackages: {}\n' "$ver" > quickpack.lock
    fi
    expect_fail "$qpk" install --device "$work/profiles/apple8.yaml"
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
    expect_fail "$qpk" verify --device "$work/profiles/apple8.yaml"
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
    expect_fail "$qpk" run --device "$work/profiles/apple8.yaml" noop
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
  done
  # Migrating v3 -> v4 via qpk lock succeeds cleanly!
  "$qpk" lock --device "$work/profiles/apple8.yaml" >"$work/t5-mig.log" 2>&1
  grep -Eq '^version: 4$' quickpack.lock
  "$qpk" verify --device "$work/profiles/apple8.yaml" >"$work/t5-ver.log" 2>&1
)
echo "PASS T5: legacy v1/v2/v3 locks fail closed with LegacyLockfile and qpk lock migrates to v4"

# ── Test 6: Build permit qpk-build-v3 binds section_key + identity ───────────
mkdir -p "$work/t6-permit"
make_pkg "$work/pkgs/buildable" "buildable" ""
cat > "$work/t6-permit/quickpack.yaml" <<YAML
package:
  name: permit-app
  version: 0.1.0
libs:
  buildable:
    source: path
    path: $work/pkgs/buildable
    build: "echo built > built.txt"
kernels:
  apple8_kernel:
    source: path
    path: $work/pkgs/apple8_kernel
    endpoints: [metal]
    target:
      vendor: apple
      gpu_family: apple8
YAML
(
  cd "$work/t6-permit"
  # Lock on Device A (section_key includes +kernels:apple8_kernel@...) and Device B (plain cuda/linux/x86_64).
  "$qpk" lock --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >/dev/null 2>&1
  # Unapproved build fails on Device A.
  expect_fail "$qpk" install --allow-builds --device "$work/profiles/apple8.yaml"
  grep -Fq "BuildApprovalRequired" "$work/cmd.log"
  # Approve on Device A -> build succeeds on Device A!
  "$qpk" approve buildable --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
  "$qpk" install --allow-builds --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
  test -f ".quickpack/libs/buildable/built.txt"
  # Same permit MUST NOT authorize Device B (different section_key)!
  expect_fail "$qpk" install --allow-builds --device "$work/profiles/cuda-sm86.yaml"
  grep -Fq "BuildApprovalRequired" "$work/cmd.log"
)
echo "PASS T6: build permit qpk-build-v3 binds section_key"

# ── Test 7 (F4): Changing device_id/hostname does NOT alter section fingerprint ──
cat > "$work/profiles/apple8-host-b.yaml" <<'YAML'
schema_version: 1
device_id: workstation-beta-99
vendor: apple
os: macos
arch: arm64
chip: Apple M2 Max
gpu_family: apple8
vram_gb: 64
endpoints: [metal]
features: [simdgroup_matrix]
YAML
(
  cd "$work/t3-multi"
  "$qpk" install --frozen --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
  cp quickpack.lock host_a.lock
  # Different device_id/hostname on same hardware class MUST verify and run cleanly with zero drift
  # and produce the exact same resolution fingerprint when re-locked!
  "$qpk" verify --device "$work/profiles/apple8-host-b.yaml" >/dev/null 2>&1
  "$qpk" run --device "$work/profiles/apple8-host-b.yaml" check_env >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/apple8-host-b.yaml" >/dev/null 2>&1
  cmp host_a.lock quickpack.lock
)
echo "PASS T7: changing device_id/hostname does not alter Lock v4 section fingerprint"

# ── Test 8 (F4): Fresh checkout in qpk run fails closed with `run \`qpk install --frozen\`` ──
(
  cd "$work/t3-multi"
  # 8a: Complete fresh checkout (.quickpack/ absent) with matching lock section.
  rm -rf .quickpack .qpk-history
  expect_fail "$qpk" run --device "$work/profiles/apple8.yaml" check_env
  grep -Fq "qpk install --frozen" "$work/cmd.log"
  grep -Fq "NotInstalled" "$work/cmd.log"
  if grep -Fq "ResolutionDrift" "$work/cmd.log"; then
    echo "FAIL T8a: fresh checkout reported ResolutionDrift instead of NotInstalled" >&2
    cat "$work/cmd.log" >&2
    exit 1
  fi
  # Restore via qpk install --frozen -> qpk run succeeds!
  "$qpk" install --frozen --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
  "$qpk" run --device "$work/profiles/apple8.yaml" check_env >/dev/null 2>&1

  # 8b: Partial store (.quickpack/ exists, one locked package missing).
  rm -rf .quickpack/kernels/apple8_kernel
  expect_fail "$qpk" run --device "$work/profiles/apple8.yaml" check_env
  grep -Fq "qpk install --frozen" "$work/cmd.log"
  grep -Fq "NotInstalled" "$work/cmd.log"
  if grep -Fq "ResolutionDrift" "$work/cmd.log"; then
    echo "FAIL T8b: missing locked package reported ResolutionDrift instead of NotInstalled" >&2
    cat "$work/cmd.log" >&2
    exit 1
  fi
  # Restore again so directory is clean.
  "$qpk" install --frozen --device "$work/profiles/apple8.yaml" >/dev/null 2>&1
)
echo "PASS T8: fresh checkout in qpk run fails closed directing to qpk install --frozen"

# ── Test 9 (#822): Plain `qpk verify` (zero flags/env) catches edited target: predicate ──
mkdir -p "$work/t9-plain-verify"
cat > "$work/t9-plain-verify/quickpack.yaml" <<YAML
package:
  name: plain-verify-app
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
kernels:
  apple8_kernel:
    source: path
    path: $work/pkgs/apple8_kernel
    target:
      gpu_family: sm86
YAML
(
  cd "$work/t9-plain-verify"
  # Install on the live host with ZERO --device/--endpoint flags and ZERO target env vars.
  env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" install >/dev/null 2>&1
  env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" verify >/dev/null 2>&1
  # Edit the target: predicate in quickpack.yaml (even one that still does not match the host).
  python3 - <<'PY'
import pathlib
p = pathlib.Path("quickpack.yaml")
txt = p.read_text()
assert "gpu_family: sm86" in txt
p.write_text(txt.replace("gpu_family: sm86", "gpu_family: sm90", 1))
PY
  expect_fail env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" verify
  grep -Fq "ResolutionDrift" "$work/cmd.log"
)
echo "PASS T9: plain qpk verify (zero flags/env) catches edited target: predicate with ResolutionDrift"

# ── Test 10 (D2(a)): Lock v4 omits `license:` and refuses `license:` in v4 ──
(
  cd "$work/t9-plain-verify"
  if grep -Fq "license:" quickpack.lock; then
    echo "FAIL T10: Lock v4 unexpectedly emitted license:" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  cp quickpack.lock bad_lic.lock
  python3 - <<'PY'
import pathlib
p = pathlib.Path("bad_lic.lock")
txt = p.read_text()
assert "        kind: libs\n" in txt, txt
p.write_text(txt.replace("        kind: libs\n", "        kind: libs\n        license: MIT\n", 1))
PY
  mv bad_lic.lock quickpack.lock
  expect_fail env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" verify
  grep -Fq "LockfileMalformed" "$work/cmd.log"
)
echo "PASS T10: Lock v4 omits license: and refuses license: in v4"

# ── Test 11 (#822): Single decider for transitive target: deps in qpk verify / run / install ──
make_pkg "$work/pkgs/leaf_apple10" "leaf_apple10" ""
make_pkg "$work/pkgs/parent_t11" "parent_t11" "$(cat <<YAML
kernels:
  leaf_apple10:
    source: path
    path: $work/pkgs/leaf_apple10
    endpoints: [metal]
    target:
      vendor: apple
      gpu_family: apple10
YAML
)"

cat > "$work/profiles/apple9.yaml" <<'YAML'
schema_version: 1
device_id: apple-m4-fixture
chip: Apple M4 Max
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
vram_gb: 64
endpoints: [metal]
features: [simdgroup_matrix]
YAML

cat > "$work/profiles/apple10.yaml" <<'YAML'
schema_version: 1
device_id: apple-m5-fixture
chip: Apple M5 Max
vendor: apple
os: macos
arch: arm64
gpu_family: apple10
vram_gb: 64
endpoints: [metal]
features: [simdgroup_matrix]
YAML

mkdir -p "$work/t11-trans-parity"
cat > "$work/t11-trans-parity/quickpack.yaml" <<YAML
package:
  name: trans-parity-app
  version: 0.1.0
libs:
  parent_t11:
    source: path
    path: $work/pkgs/parent_t11
scripts:
  ok: "echo ok"
YAML
(
  cd "$work/t11-trans-parity"
  # 11a. Lock + install on apple10 (single section containing transitive leaf_apple10).
  "$qpk" lock --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  test -d .quickpack/libs/parent_t11
  test -d .quickpack/kernels/leaf_apple10
  "$qpk" verify --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  # On apple9, the apple10 section MUST be refused by both verify and run (not selected!).
  expect_fail "$qpk" verify --device "$work/profiles/apple9.yaml"
  grep -Fq "ResolutionDrift" "$work/cmd.log"
  expect_fail "$qpk" run --device "$work/profiles/apple9.yaml" ok
  grep -Fq "ResolutionDrift" "$work/cmd.log"

  # 11b. Lock apple9 alongside apple10 (R8 preserves both sections).
  "$qpk" lock --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  grep -Eq '^[[:space:]]+"?metal/macos/arm64"?:' quickpack.lock
  grep -Fq 'metal/macos/arm64+kernels:leaf_apple10@' quickpack.lock
  # Frozen install + verify + run on apple9 selects ONLY the apple9 section (no leaf_apple10).
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  test -d .quickpack/libs/parent_t11
  test ! -d .quickpack/kernels/leaf_apple10
  "$qpk" verify --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" run --device "$work/profiles/apple9.yaml" ok >/dev/null 2>&1
  # On apple10 with only apple9 installed, verify selects apple10's section and reports NotInstalled
  # for leaf_apple10 (never silently falls back to apple9's section!).
  expect_fail "$qpk" verify --device "$work/profiles/apple10.yaml"
  grep -Fq "NotInstalled" "$work/cmd.log"
)
echo "PASS T11: qpk verify/run/install enforce transitive target: deps through single resolveActiveSection owner"

# ── Test 12 (#822): Declared profile without endpoints: settles to cpu (or refuses up front before staging) ──
cat > "$work/profiles/no-endpoints.yaml" <<'YAML'
schema_version: 1
YAML

mkdir -p "$work/t12-no-endpoints"
cat > "$work/t12-no-endpoints/quickpack.yaml" <<YAML
package:
  name: no-ep-app
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t12-no-endpoints"
  "$qpk" lock --device "$work/profiles/no-endpoints.yaml" >"$work/t12a.log" 2>&1
  grep -Eq '^    backend: cpu$' quickpack.lock
  "$qpk" verify --device "$work/profiles/no-endpoints.yaml" >/dev/null 2>&1
  rm -rf .quickpack .qpk-history quickpack.lock
  "$qpk" install --device "$work/profiles/no-endpoints.yaml" >"$work/t12b.log" 2>&1
  grep -Eq '^    backend: cpu$' quickpack.lock
  test -d .quickpack/libs/common_lib
)

mkdir -p "$work/t12-metal-only"
cat > "$work/t12-metal-only/quickpack.yaml" <<YAML
package:
  name: metal-only-app
  version: 0.1.0
endpoints: [metal]
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t12-metal-only"
  expect_fail "$qpk" lock --device "$work/profiles/no-endpoints.yaml"
  grep -Fq "endpoints:" "$work/cmd.log"
  test ! -d .quickpack
  test ! -e quickpack.lock
)
echo "PASS T12: declared profile without endpoints: falls back to cpu when provided and refuses before staging otherwise"

echo "ALL S2a TARGET + LOCK V4 ACCEPTANCE TESTS PASSED"
