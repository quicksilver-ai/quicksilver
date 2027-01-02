#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Acceptance tests for Lock v4 triple sections (#953 / #822):
# - Dependency target: filter is refused with DependencyTargetUnsupported + §1 message
# - One Lock v4 section per (backend, os, arch) triple (no gpu_family/chip/matched_targets/attested_features/+)
# - Multi-section Lock v4 YAML with provided_backends and R8 section preservation
# - Earlier-v4 per-device locks refused by readers / --frozen and rewritten by writers with R1 notice
# - Selection without .quickpack/ and fail-closed NoSectionForBackend on missing triple
# - Legacy v1/v2/v3 lockfiles fail closed with LegacyLockfile
# - Build permit qpk-build-v5 binds (backend, os, arch) section_key + identity
# - Concise one-line device/backend/target summary on stderr
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-"$repo_root/zig-out/bin/qpk"}
if [ ! -x "$qpk" ]; then
  echo "qpk binary not found or not executable: $qpk" >&2
  exit 1
fi
qpk=$(cd "$(dirname "$qpk")" && pwd)/$(basename "$qpk")

work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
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

run_qpk_quiet() {
  if ! "$@" >"$work/cmd.log" 2>&1; then
    echo "FAIL: unexpected failure for: $*" >&2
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
make_pkg "$work/pkgs/metal_kernel" "metal_kernel" ""
make_pkg "$work/pkgs/cuda_kernel" "cuda_kernel" ""
make_pkg "$work/pkgs/trans_metal" "trans_metal" ""
make_pkg "$work/pkgs/trans_cuda" "trans_cuda" ""

# Parent dep with endpoint-filtered transitive dependencies (no target:).
make_pkg "$work/pkgs/parent_lib" "parent_lib" "$(cat <<YAML
kernels:
  trans_metal:
    source: path
    path: $work/pkgs/trans_metal
    endpoints: [metal]
  trans_cuda:
    source: path
    path: $work/pkgs/trans_cuda
    endpoints: [cuda]
YAML
)"

# Declared device profiles for deterministic cross-device testing.
mkdir -p "$work/profiles"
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
vram_gb: 128
endpoints: [metal]
features: [metal4, nax_int8, simdgroup_matrix]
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

# ── Test 1 (#953 §1): dependency target: is refused with DependencyTargetUnsupported ──
mkdir -p "$work/t1-dep-target"
cat > "$work/t1-dep-target/quickpack.yaml" <<YAML
package:
  name: bad-dep-target
  version: 0.1.0
kernels:
  bad_dep:
    source: path
    path: $work/pkgs/metal_kernel
    target:
      vendor: apple
      gpu_family: apple10
YAML
(
  cd "$work/t1-dep-target"
  expect_fail "$qpk" lock --device "$work/profiles/apple10.yaml"
  grep -Fq 'DependencyTargetUnsupported' "$work/cmd.log"
  # shellcheck disable=SC2016
  grep -Fq '`target:` on a dependency is not supported' "$work/cmd.log"
  grep -Fq 'recipes/<backend>/<device>.yaml' "$work/cmd.log"
)

# Also verify transitive dependency target: surfaces the §1 message through InvalidTransitiveManifest (R7).
make_pkg "$work/pkgs/bad_trans_parent" "bad_trans_parent" "$(cat <<YAML
kernels:
  bad_child:
    source: path
    path: $work/pkgs/metal_kernel
    target:
      gpu_family: apple10
YAML
)"
mkdir -p "$work/t1-trans-target"
cat > "$work/t1-trans-target/quickpack.yaml" <<YAML
package:
  name: bad-trans-app
  version: 0.1.0
libs:
  bad_trans_parent:
    source: path
    path: $work/pkgs/bad_trans_parent
YAML
(
  cd "$work/t1-trans-target"
  expect_fail "$qpk" lock --device "$work/profiles/apple10.yaml"
  grep -Fq 'InvalidTransitiveManifest' "$work/cmd.log"
  # shellcheck disable=SC2016
  grep -Fq '`target:` on a dependency is not supported' "$work/cmd.log"
)
echo "PASS T1: direct and transitive dependency target: refused with §1 message"

# ── Test 2 (#953 §7.2): apple9 and apple10 share ONE metal/macos/arm64 section ──
mkdir -p "$work/t2-one-section"
cat > "$work/t2-one-section/quickpack.yaml" <<YAML
package:
  name: one-section-app
  version: 0.1.0
entrypoints:
  metal:
    library: lib/app_metal.dylib
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
kernels:
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
YAML
(
  cd "$work/t2-one-section"
  "$qpk" lock --device "$work/profiles/apple9.yaml" >"$work/t2-a9.log" 2>&1
  cp quickpack.lock a9.lock
  grep -Eq '^version: 5$' quickpack.lock
  grep -Eq '^[[:space:]]+"?metal/macos/arm64"?:' quickpack.lock
  if grep -Eq '^\s*(gpu_family|chip|matched_targets|attested_features|device_id|device_origin):' quickpack.lock; then
    echo "FAIL T2: Lock v4 emitted forbidden per-device fields" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  if grep -Fq '+' quickpack.lock; then
    echo "FAIL T2: Lock v4 emitted '+' in section key" >&2
    cat quickpack.lock >&2
    exit 1
  fi

  # Locking again with apple10 produces byte-identical lockfile with the same single section!
  "$qpk" lock --device "$work/profiles/apple10.yaml" >"$work/t2-a10.log" 2>&1
  cmp a9.lock quickpack.lock

  # Fresh clone install --frozen succeeds on BOTH apple9 and apple10 without changing lock bytes!
  rm -rf .quickpack .qpk-history
  "$qpk" install --frozen --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  cmp a9.lock quickpack.lock
  rm -rf .quickpack .qpk-history
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  cmp a9.lock quickpack.lock
)
echo "PASS T2: apple9 and apple10 share one metal/macos/arm64 section with byte-identical frozen install"

# ── Test 3: Multi-section Lock v4 (metal/macos/arm64 + cuda/linux/x86_64),
#            R8 preservation, provided_backends, one-line summary, verify/run/list/tree ──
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
  check_env: 'm_k="QPK_""KERNEL_METAL_KERNEL"; cu_k="QPK_""KERNEL_CUDA_KERNEL"; printf "EP=%s M=%s CU=%s DEV=%s\n" "\${QPK_ENDPOINT:-}" "\$(printenv "\$m_k" || true)" "\$(printenv "\$cu_k" || true)" "\${QPK_DEVICE_ID:-}"'
libs:
  parent_lib:
    source: path
    path: $work/pkgs/parent_lib
kernels:
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
  cuda_kernel:
    source: path
    path: $work/pkgs/cuda_kernel
    endpoints: [cuda]
YAML
(
  cd "$work/t3-multi"
  # Step 3a: Lock on Device A (Apple M4 / metal/macos/arm64) and materialize frozen store.
  "$qpk" lock --device "$work/profiles/apple9.yaml" >"$work/t3a.log" 2>&1
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >>"$work/t3a.log" 2>&1
  grep -Eq '^version: 5$' quickpack.lock
  grep -Eq '^[[:space:]]+"?metal/macos/arm64"?:' quickpack.lock
  grep -Fq "metal_kernel" quickpack.lock
  grep -Fq "trans_metal" quickpack.lock
  grep -Fq "provided_backends:" quickpack.lock
  grep -Fq "      - cuda" quickpack.lock
  grep -Fq "      - metal" quickpack.lock
  test -d ".quickpack/kernels/metal_kernel"
  test -d ".quickpack/kernels/trans_metal"
  if [ -d ".quickpack/kernels/cuda_kernel" ] || [ -d ".quickpack/kernels/trans_cuda" ]; then
    echo "FAIL T3a: cuda deps installed on metal target" >&2
    exit 1
  fi
  grep -Fq 'qpk: device apple9 "Apple M4 Max" (declared), backend metal; target metal/macos/arm64' "$work/t3a.log"

  # Step 3b: Refresh lock on Device B (NVIDIA sm_86 / cuda/linux/x86_64) and install store.
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >"$work/t3b.log" 2>&1
  "$qpk" install --device "$work/profiles/cuda-sm86.yaml" >>"$work/t3b.log" 2>&1
  grep -Eq '^[[:space:]]+"?metal/macos/arm64"?:' quickpack.lock
  grep -Eq '^[[:space:]]+"?cuda/linux/x86_64"?:' quickpack.lock
  grep -Fq "trans_metal" quickpack.lock
  grep -Fq "trans_cuda" quickpack.lock
  test -d ".quickpack/kernels/cuda_kernel"
  test -d ".quickpack/kernels/trans_cuda"
  if [ -d ".quickpack/kernels/metal_kernel" ] || [ -d ".quickpack/kernels/trans_metal" ]; then
    echo "FAIL T3b: metal deps installed on cuda target" >&2
    exit 1
  fi
  grep -Fq 'qpk: device sm_86 "NVIDIA GeForce RTX 3090" (declared), backend cuda; target cuda/linux/x86_64' "$work/t3b.log"

  # Step 3c: Verify & run on Device B (warm store) -> 0 drift, cuda env + QPK_DEVICE_ID exported, metal NOT exported.
  "$qpk" verify --device "$work/profiles/cuda-sm86.yaml" >"$work/t3c-verify.log" 2>&1
  grep -Fq 'qpk: device sm_86' "$work/t3c-verify.log"
  run_b=$("$qpk" run --device "$work/profiles/cuda-sm86.yaml" check_env 2>"$work/t3c-run.err")
  grep -Fq 'qpk: device sm_86' "$work/t3c-run.err"
  grep -Fq "EP=cuda" <<<"$run_b"
  grep -Fq "M= " <<<"$run_b"
  grep -Fq "DEV=nvidia-rtx3090-fixture" <<<"$run_b"
  real_pwd=$(pwd -P)
  grep -Fq "CU=$real_pwd/.quickpack/kernels/cuda_kernel" <<<"$run_b"

  # Step 3d: Install --frozen + verify + run on Device A from the SAME dual-section quickpack.lock!
  cp quickpack.lock dual.lock
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >"$work/t3d-inst.log" 2>&1
  cmp dual.lock quickpack.lock
  "$qpk" verify --device "$work/profiles/apple9.yaml" >"$work/t3d-verify.log" 2>&1
  run_a=$("$qpk" run --device "$work/profiles/apple9.yaml" check_env 2>"$work/t3d-run.err")
  grep -Fq "EP=metal" <<<"$run_a"
  grep -Fq "M=$real_pwd/.quickpack/kernels/metal_kernel" <<<"$run_a"
  grep -Fq "CU= " <<<"$run_a"
  grep -Fq "DEV=apple-m4-fixture" <<<"$run_a"

  # Step 3e: qpk resolve emits one-line summary to stderr and YAML to stdout.
  res_out=$("$qpk" resolve --device "$work/profiles/apple9.yaml" 2>"$work/t3e-res.err")
  grep -Fq "library: lib/app_metal.dylib" <<<"$res_out"
  grep -Fq 'qpk: device apple9 "Apple M4 Max" (declared), backend metal; target metal/macos/arm64' "$work/t3e-res.err"

  # Step 3f (#953 §7.4): list & tree work WITHOUT .quickpack/, and missing triple fails with NoSectionForBackend!
  cat > "$work/profiles/cuda-arm64.yaml" <<'YAML2'
schema_version: 1
device_id: nvidia-gb10-fixture
chip: NVIDIA GB10
vendor: nvidia
os: linux
arch: arm64
gpu_family: sm_121
vram_gb: 128
endpoints: [cuda]
features: [tensor_cores]
YAML2
  rm -rf .quickpack .qpk-history
  "$qpk" list --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  QPK_DEVICE="$work/profiles/apple9.yaml" "$qpk" tree >/dev/null 2>&1
  expect_fail "$qpk" verify --device "$work/profiles/cuda-arm64.yaml"
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  grep -Fq "no lock section for cuda/linux/arm64" "$work/cmd.log"
  expect_fail "$qpk" list --device "$work/profiles/cuda-arm64.yaml"
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  grep -Fq "no lock section for cuda/linux/arm64" "$work/cmd.log"
  expect_fail env QPK_DEVICE="$work/profiles/cuda-arm64.yaml" "$qpk" tree
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  grep -Fq "no lock section for cuda/linux/arm64" "$work/cmd.log"
  # Restore store for later tests.
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
)
echo "PASS T3: multi-section Lock v4 preserves both triples, summary line, QPK_DEVICE_ID, and store-free selection"

# ── Test 4 (#953 §7.3 & R1): Earlier-v4 lock refused by readers/--frozen, rewritten by writers ──
mkdir -p "$work/t4-earlier-v4"
cat > "$work/t4-earlier-v4/quickpack.yaml" <<YAML
package:
  name: earlier-v4-app
  version: 0.1.0
scripts:
  noop: "true"
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t4-earlier-v4"
  cat > quickpack.lock <<'YAML'
version: 4
sections:
  metal/macos/arm64+kernels:old@111111111111:
    backend: metal
    os: macos
    arch: arm64
    gpu_family: apple10
    packages: {}
  cuda/linux/x86_64:
    backend: cuda
    os: linux
    arch: x86_64
    gpu_family: sm_86
    packages: {}
YAML
  for cmd in "verify --device $work/profiles/apple9.yaml" "install --frozen --device $work/profiles/apple9.yaml" "list --device $work/profiles/apple9.yaml" "run --device $work/profiles/apple9.yaml noop"; do
    # shellcheck disable=SC2086
    expect_fail "$qpk" $cmd
    grep -Fq "LockFromEarlierQpk" "$work/cmd.log"
    grep -Fq "written by an earlier qpk" "$work/cmd.log"
  done
  expect_fail env QPK_DEVICE="$work/profiles/apple9.yaml" "$qpk" tree
  grep -Fq "LockFromEarlierQpk" "$work/cmd.log"

  # Writer (`qpk lock`) rewrites the whole lock, prints the R1 notice mentioning dropped sections + other triple.
  "$qpk" lock --device "$work/profiles/apple9.yaml" >"$work/t4-rewrite.log" 2>&1
  grep -Fq "rewrote quickpack.lock: dropped 2 sections written by an earlier qpk" "$work/t4-rewrite.log"
  grep -Fq "cuda/linux/x86_64" "$work/t4-rewrite.log"
  # Subsequent frozen install and verify succeed!
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" verify --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
)
# T4b (#953 R1 lane B1): filtered writer (`qpk add`) on an earlier-v4 lock MUST perform a full
# walk from scratch (including pre-existing roots) and write a complete section with resolution.
make_pkg "$work/pkgs/extra_lib" "extra_lib" ""
mkdir -p "$work/t4b-add-earlier-v4"
cat > "$work/t4b-add-earlier-v4/quickpack.yaml" <<YAML
package:
  name: earlier-v4-add-app
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t4b-add-earlier-v4"
  cat > quickpack.lock <<'YAML'
version: 4
sections:
  metal/macos/arm64+kernels:old@111111111111:
    backend: metal
    os: macos
    arch: arm64
    gpu_family: apple10
    packages: {}
YAML
  env QPK_DEVICE="$work/profiles/apple9.yaml" "$qpk" add "$work/pkgs/extra_lib" --kind lib --name extra_lib >"$work/t4b-add.log" 2>&1 || { cat "$work/t4b-add.log" >&2; exit 1; }
  grep -Fq "rewrote quickpack.lock: dropped 1 sections written by an earlier qpk" "$work/t4b-add.log"
  grep -Fq "common_lib:" quickpack.lock
  grep -Fq "extra_lib:" quickpack.lock
  if grep -Eq 'resolution:[[:space:]]*null' quickpack.lock; then
    echo "FAIL T4b: qpk add on earlier-v4 lock wrote incomplete section (resolution: null)" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" verify --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
)
echo "PASS T4: earlier-v4 lock refused by readers/--frozen and rewritten cleanly by qpk lock and qpk add"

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
    expect_fail "$qpk" install --device "$work/profiles/apple9.yaml"
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
    expect_fail "$qpk" verify --device "$work/profiles/apple9.yaml"
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
    expect_fail "$qpk" run --device "$work/profiles/apple9.yaml" noop
    grep -Fq "LegacyLockfile" "$work/cmd.log"
    grep -Fq "qpk lock" "$work/cmd.log"
  done
  # Migrating v3 -> v5 via qpk lock succeeds cleanly!
  "$qpk" lock --device "$work/profiles/apple9.yaml" >"$work/t5-mig.log" 2>&1
  grep -Eq '^version: 5$' quickpack.lock
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >"$work/t5-inst.log" 2>&1
  "$qpk" verify --device "$work/profiles/apple9.yaml" >"$work/t5-ver.log" 2>&1
)
echo "PASS T5: legacy v1/v2/v3 locks fail closed with LegacyLockfile and qpk lock migrates to v4"

# ── Test 6 (#953 §7.9): Build permit qpk-build-v5 survives same-triple write, revokes across triple/cmd ──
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
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
YAML
(
  cd "$work/t6-permit"
  "$qpk" lock --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >/dev/null 2>&1
  # Unapproved build fails on metal/macos/arm64.
  expect_fail "$qpk" install --allow-builds --device "$work/profiles/apple9.yaml"
  grep -Fq "BuildApprovalRequired" "$work/cmd.log"
  # Approve on apple9 -> build succeeds on apple9 AND survives lock write from apple10 (same triple)!
  "$qpk" approve buildable --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  "$qpk" install --allow-builds --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  test -f ".quickpack/libs/buildable/built.txt"
  # Same permit MUST NOT authorize cuda/linux/x86_64 (different triple)!
  expect_fail "$qpk" install --allow-builds --device "$work/profiles/cuda-sm86.yaml"
  grep -Fq "BuildApprovalRequired" "$work/cmd.log"
  # Changing the build command revokes the permit!
  qs_run_python_block python3 - <<'PY'
import pathlib
p = pathlib.Path("quickpack.yaml")
p.write_text(p.read_text().replace("echo built > built.txt", "echo built2 > built.txt", 1))
PY
  "$qpk" lock --device "$work/profiles/apple10.yaml" >/dev/null 2>&1
  expect_fail "$qpk" install --allow-builds --device "$work/profiles/apple10.yaml"
  grep -Fq "BuildApprovalRequired" "$work/cmd.log"
)
echo "PASS T6: build permit qpk-build-v5 survives same-triple lock write and revokes across triple or build-cmd change"

# ── Test 7 (F4): Changing device_id/hostname does NOT alter section fingerprint ──
cat > "$work/profiles/apple9-host-b.yaml" <<'YAML'
schema_version: 1
device_id: workstation-beta-99
vendor: apple
os: macos
arch: arm64
chip: Apple M4 Max
gpu_family: apple9
vram_gb: 64
endpoints: [metal]
features: [simdgroup_matrix]
YAML
(
  cd "$work/t3-multi"
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  cp quickpack.lock host_a.lock
  "$qpk" verify --device "$work/profiles/apple9-host-b.yaml" >/dev/null 2>&1
  "$qpk" run --device "$work/profiles/apple9-host-b.yaml" check_env >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/apple9-host-b.yaml" >/dev/null 2>&1
  cmp host_a.lock quickpack.lock
)
echo "PASS T7: changing device_id/hostname does not alter Lock v4 section fingerprint"

# ── Test 8 (F4): Fresh checkout in qpk run fails closed with `run \`qpk install --frozen\`` ──
(
  cd "$work/t3-multi"
  rm -rf .quickpack .qpk-history
  expect_fail "$qpk" run --device "$work/profiles/apple9.yaml" check_env
  grep -Fq "qpk install --device $work/profiles/apple9.yaml --frozen" "$work/cmd.log"
  grep -Fq "NotInstalled" "$work/cmd.log"
  if grep -Fq "ResolutionDrift" "$work/cmd.log"; then
    echo "FAIL T8a: fresh checkout reported ResolutionDrift instead of NotInstalled" >&2
    cat "$work/cmd.log" >&2
    exit 1
  fi
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" run --device "$work/profiles/apple9.yaml" check_env >/dev/null 2>&1

  rm -rf .quickpack/kernels/metal_kernel
  expect_fail "$qpk" run --device "$work/profiles/apple9.yaml" check_env
  grep -Fq "qpk install --device $work/profiles/apple9.yaml --frozen" "$work/cmd.log"
  grep -Fq "NotInstalled" "$work/cmd.log"
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
)
echo "PASS T8: fresh checkout in qpk run fails closed directing to qpk install --frozen"

# ── Test 9: Plain `qpk verify` (zero flags/env) catches edited manifest with ResolutionDrift ──
mkdir -p "$work/t9-plain-verify"
cat > "$work/t9-plain-verify/quickpack.yaml" <<YAML
package:
  name: plain-verify-app
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t9-plain-verify"
  env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" install >/dev/null 2>&1
  env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" verify >/dev/null 2>&1
  qs_run_python_block python3 - <<'PY'
import pathlib
p = pathlib.Path("quickpack.yaml")
p.write_text(p.read_text().replace("version: 0.1.0", "version: 0.1.1", 1))
PY
  expect_fail env -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$qpk" verify
  grep -Fq "ResolutionDrift" "$work/cmd.log"
)
echo "PASS T9: plain qpk verify (zero flags/env) catches edited manifest with ResolutionDrift"

# ── Test 10 (D2(a)): Lock v4 omits `license:` and refuses `license:` in v4 ──
(
  cd "$work/t9-plain-verify"
  if grep -Fq "license:" quickpack.lock; then
    echo "FAIL T10: Lock v4 unexpectedly emitted license:" >&2
    cat quickpack.lock >&2
    exit 1
  fi
  cp quickpack.lock bad_lic.lock
  qs_run_python_block python3 - <<'PY'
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

# ── Test 11 (#822): Declared profile without endpoints: settles to cpu when provided and refuses otherwise ──
cat > "$work/profiles/no-endpoints.yaml" <<'YAML'
schema_version: 1
os: macos
arch: arm64
YAML

mkdir -p "$work/t11-no-endpoints"
cat > "$work/t11-no-endpoints/quickpack.yaml" <<YAML
package:
  name: no-ep-app
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t11-no-endpoints"
  "$qpk" lock --device "$work/profiles/no-endpoints.yaml" >"$work/t11a.log" 2>&1
  grep -Eq '^    backend: cpu$' quickpack.lock
  "$qpk" install --frozen --device "$work/profiles/no-endpoints.yaml" >/dev/null 2>&1
  "$qpk" verify --device "$work/profiles/no-endpoints.yaml" >/dev/null 2>&1
  rm -rf .quickpack .qpk-history quickpack.lock
  "$qpk" install --device "$work/profiles/no-endpoints.yaml" >"$work/t11b.log" 2>&1
  grep -Eq '^    backend: cpu$' quickpack.lock
  test -d .quickpack/libs/common_lib
)

mkdir -p "$work/t11-metal-only"
cat > "$work/t11-metal-only/quickpack.yaml" <<YAML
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
  cd "$work/t11-metal-only"
  expect_fail "$qpk" lock --device "$work/profiles/no-endpoints.yaml"
  grep -Fq "endpoints:" "$work/cmd.log"
  test ! -d .quickpack
  test ! -e quickpack.lock
)
echo "PASS T11: declared profile without endpoints: falls back to cpu when provided and refuses before staging otherwise"

# ── Test 12 (#953 liaison item 2): qpk remove of another backend's dep refreshes current triple's fingerprint ──
mkdir -p "$work/t12-remove-other-backend"
cat > "$work/t12-remove-other-backend/quickpack.yaml" <<YAML
package:
  name: remove-other-backend
  version: 0.1.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
kernels:
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
  cuda_kernel:
    source: path
    path: $work/pkgs/cuda_kernel
    endpoints: [cuda]
YAML
(
  cd "$work/t12-remove-other-backend"
  "$qpk" lock --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >/dev/null 2>&1
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  # Remove cuda-only dep while on metal triple: manifest changes, so metal section fingerprint must refresh.
  "$qpk" remove cuda_kernel --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" verify --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
)
echo "PASS T12: qpk remove of other-backend dep updates current triple's resolution fingerprint"

# ── Test 13 (#953 R3 target-section-only): licenses, notices, scan, and publish check target section only ──
# Helper: compute canonical `sha256-tree-v2:<hex>` for a directory matching `fetcher.hashTreeFd`.
tree_sha256() {
  qs_run_python_block python3 - "$1" <<'PY'
import hashlib, os, sys
root = sys.argv[1]
entries = []
for dp, dns, fns in os.walk(root):
    dns.sort(); fns.sort()
    for d in dns:
        p = os.path.join(dp, d)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "D", os.lstat(p).st_mode & 0o7757, p))
    for f in fns:
        p = os.path.join(dp, f)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "F", os.lstat(p).st_mode & 0o7757, p))
entries.sort(key=lambda e: e[0])
h = hashlib.sha256()
for rel, kind, mode, p in entries:
    if kind == "F":
        fh = hashlib.sha256(open(p, "rb").read()).hexdigest()
        h.update(f"F\0{rel}\0{mode:o}\0{fh}\n".encode())
    else:
        h.update(f"D\0{rel}\0{mode:o}\n".encode())
print("sha256-tree-v2:" + h.hexdigest())
PY
}

cat > "$work/profiles/cpu-macos.yaml" <<'YAML'
schema_version: 1
device_id: cpu-macos-arm64
vendor: apple
os: macos
arch: arm64
endpoints: [cpu]
YAML

# T13a: metal+cuda lock with metal installed passes licenses, notices, scan (., .quickpack),
# and publish --check for metal, and names cuda/linux/x86_64 as not covered; missing cpu
# section is refused with NoSectionForBackend across all four commands.
mkdir -p "$work/t13-r3-target-only"
cat > "$work/t13-r3-target-only/quickpack.yaml" <<YAML
package:
  name: r3-multi-section
  version: 0.1.0
  license: Apache-2.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
kernels:
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
  cuda_kernel:
    source: path
    path: $work/pkgs/cuda_kernel
    endpoints: [cuda]
YAML
(
  cd "$work/t13-r3-target-only"
  printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
  "$qpk" lock --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >/dev/null 2>&1
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1

  # Target metal section passes all commands and prints cuda/linux/x86_64 as uncovered.
  "$qpk" licenses --device "$work/profiles/apple9.yaml" >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  "$qpk" notices --device "$work/profiles/apple9.yaml" >"$work/notices.md" 2>"$work/cmd.log"
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  grep -Fq "metal_kernel" "$work/notices.md"
  if grep -Fq "cuda_kernel" "$work/notices.md"; then
    echo "FAIL T13a: metal notices unexpectedly included cuda_kernel" >&2; exit 1
  fi
  "$qpk" scan --device "$work/profiles/apple9.yaml" . >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  "$qpk" scan --device "$work/profiles/apple9.yaml" .quickpack >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"

  # Missing target section (cpu/macos/arm64) is refused with NoSectionForBackend.
  expect_fail "$qpk" licenses --device "$work/profiles/cpu-macos.yaml"
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  expect_fail "$qpk" notices --device "$work/profiles/cpu-macos.yaml"
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  expect_fail "$qpk" scan --device "$work/profiles/cpu-macos.yaml" .
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
  expect_fail "$qpk" scan --device "$work/profiles/cpu-macos.yaml" .quickpack
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
)

# T13b: package with DIFFERENT digests per section is checked against the target's digest:
# metal passes (matching installed digest & naming cuda uncovered), cuda fails with HashMismatch,
# and notices refuses the edited cuda section with UnconfirmedLockEntries.
mkdir -p "$work/t13b-digest-per-section"
cat > "$work/t13b-digest-per-section/quickpack.yaml" <<YAML
package:
  name: r3-digest-per-section
  version: 0.1.0
  license: Apache-2.0
libs:
  common_lib:
    source: path
    path: $work/pkgs/common_lib
YAML
(
  cd "$work/t13b-digest-per-section"
  printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
  "$qpk" lock --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  "$qpk" lock --device "$work/profiles/cuda-sm86.yaml" >/dev/null 2>&1
  "$qpk" install --frozen --device "$work/profiles/apple9.yaml" >/dev/null 2>&1
  # Mutate ONLY the cuda/linux/x86_64 section's sha256 for common_lib so both sections list
  # libs/common_lib with different digests while metal's tree is installed on disk.
  qs_run_python_block python3 - <<'PY'
import pathlib, re
p = pathlib.Path("quickpack.lock")
txt = p.read_text()
idx = txt.index("cuda/linux/x86_64:")
head, tail = txt[:idx], txt[idx:]
tail2, n = re.subn(
    r"prepared_sha256: sha256-tree-v2:[0-9a-f]{64}",
    "prepared_sha256: sha256-tree-v2:" + "9" * 64,
    tail,
    count=1,
)
assert n == 1, tail
p.write_text(head + tail2)
PY

  # Target metal matches installed digest -> passes and names cuda uncovered.
  "$qpk" licenses --device "$work/profiles/apple9.yaml" >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  "$qpk" notices --device "$work/profiles/apple9.yaml" >/dev/null 2>"$work/cmd.log"
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  "$qpk" scan --device "$work/profiles/apple9.yaml" . >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  "$qpk" scan --device "$work/profiles/apple9.yaml" .quickpack >"$work/cmd.log" 2>&1
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"

  # Target cuda has a different digest -> licenses and scan refuse against the target's digest.
  # The edit leaves the cuda section unconfirmed, and notices refuses that before it reads a digest.
  expect_fail "$qpk" licenses --device "$work/profiles/cuda-sm86.yaml"
  grep -Fq "HashMismatch" "$work/cmd.log"
  grep -Fq "cuda/linux/x86_64" "$work/cmd.log"
  expect_fail "$qpk" notices --device "$work/profiles/cuda-sm86.yaml"
  grep -Fq "checked section cuda/linux/x86_64" "$work/cmd.log"
  grep -Fq "qpk notices: qpk cannot confirm the entries of quickpack.lock" "$work/cmd.log"
  test "$(tail -n 1 "$work/cmd.log")" = "error: UnconfirmedLockEntries"
  expect_fail "$qpk" scan --device "$work/profiles/cuda-sm86.yaml" .
  grep -Fq "HashMismatch" "$work/cmd.log"
  grep -Fq "cuda/linux/x86_64" "$work/cmd.log"
  expect_fail "$qpk" scan --device "$work/profiles/cuda-sm86.yaml" .quickpack
  grep -Fq "HashMismatch" "$work/cmd.log"
  grep -Fq "cuda/linux/x86_64" "$work/cmd.log"
)

# T13c: `qpk publish --check` on a pinned multi-section git fixture:
# - passes for metal when metal is installed and names cuda/linux/x86_64 as uncovered;
# - fails with HashMismatch when cuda pins a different digest for shared common_lib;
# - fails with NoSectionForBackend when targeting a missing cpu section.
mkdir -p "$work/t13-r3-publish/.quickpack/libs/common_lib" "$work/t13-r3-publish/.quickpack/kernels/metal_kernel"
(
  cd "$work/t13-r3-publish"
  printf 'Apache License\nVersion 2.0, January 2004\n' > LICENSE
  printf 'Apache License\nVersion 2.0, January 2004\n' > .quickpack/libs/common_lib/LICENSE
  printf 'Apache License\nVersion 2.0, January 2004\n' > .quickpack/kernels/metal_kernel/LICENSE
  PIN_SHA="5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
  RES_SHA="0000000000000000000000000000000000000000000000000000000000000000"
  COMMON_TREE_SHA=$(tree_sha256 .quickpack/libs/common_lib)
  METAL_TREE_SHA=$(tree_sha256 .quickpack/kernels/metal_kernel)
  OTHER_TREE_SHA="sha256-tree-v2:9999999999999999999999999999999999999999999999999999999999999999"
  base_id_for() {
    qs_run_python_block python3 - "$1" "$2" <<'PY'
import hashlib, struct, sys
name, kind = sys.argv[1:3]
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", name, "kind", kind, "source", "github", "repo", "quicksilver-ai/quicksilver"):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
print("qpk-base-inputs-v1:" + h.hexdigest())
PY
  }
  COMMON_BASE_ID=$(base_id_for common_lib libs)
  METAL_BASE_ID=$(base_id_for metal_kernel kernels)
  CUDA_BASE_ID=$(base_id_for cuda_kernel kernels)
  cat > quickpack.yaml <<YAML
package:
  name: r3-publish-multi
  version: 1.0.0
  license: Apache-2.0
kernels:
  cuda_kernel:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
    endpoints: [cuda]
  metal_kernel:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
    endpoints: [metal]
libs:
  common_lib:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
YAML
  cat > quickpack.lock <<YAML
version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "${RES_SHA}"
    packages:
      common_lib:
        kind: libs
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "${COMMON_BASE_ID}"
        commit: ${PIN_SHA}
        install_path: .quickpack/libs/common_lib
        prepared_sha256: ${COMMON_TREE_SHA}
        edges:
          - from: "root:r3-publish-multi"
            want: "rev:${PIN_SHA}"
      metal_kernel:
        kind: kernels
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "${METAL_BASE_ID}"
        commit: ${PIN_SHA}
        install_path: .quickpack/kernels/metal_kernel
        prepared_sha256: ${METAL_TREE_SHA}
        edges:
          - from: "root:r3-publish-multi"
            want: "rev:${PIN_SHA}"
  cuda/linux/x86_64:
    backend: cuda
    os: linux
    arch: x86_64
    build_mode: no-build
    resolution: "${RES_SHA}"
    packages:
      common_lib:
        kind: libs
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "${COMMON_BASE_ID}"
        commit: ${PIN_SHA}
        install_path: .quickpack/libs/common_lib
        prepared_sha256: ${OTHER_TREE_SHA}
        edges:
          - from: "root:r3-publish-multi"
            want: "rev:${PIN_SHA}"
      cuda_kernel:
        kind: kernels
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "${CUDA_BASE_ID}"
        commit: ${PIN_SHA}
        install_path: .quickpack/kernels/cuda_kernel
        prepared_sha256: ${OTHER_TREE_SHA}
        edges:
          - from: "root:r3-publish-multi"
            want: "rev:${PIN_SHA}"
YAML
  python3 "$repo_root/scripts/ci/seal-fixture-lock.py" .
  # Mirror installed store digest in `.quickpack/.qpk-lock` (both sections match on-disk
  # `common_lib` while `quickpack.lock` pins `OTHER_TREE_SHA` under cuda) and commit
  # generated `THIRD_PARTY_NOTICES.md` and `CITATIONS.md` for metal so publish's parity check passes.
  sed "s|${OTHER_TREE_SHA}|${COMMON_TREE_SHA}|g" quickpack.lock > .quickpack/.qpk-lock
  "$qpk" notices --device "$work/profiles/apple9.yaml" --write=THIRD_PARTY_NOTICES.md >/dev/null 2>&1
  "$qpk" citations --device "$work/profiles/apple9.yaml" --write=CITATIONS.md >/dev/null 2>&1
  git init -q .
  git -c user.name=fixture -c user.email=fixture@example.invalid add quickpack.yaml quickpack.lock LICENSE THIRD_PARTY_NOTICES.md CITATIONS.md .quickpack/.qpk-lock .quickpack/libs/common_lib/LICENSE .quickpack/kernels/metal_kernel/LICENSE
  git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm init

  run_qpk_quiet "$qpk" publish --check --device "$work/profiles/apple9.yaml"
  grep -Fq "sections not covered: cuda/linux/x86_64" "$work/cmd.log"
  grep -Fq "ok v1.0.0 (.)" "$work/cmd.log"

  expect_fail "$qpk" publish --check --device "$work/profiles/cuda-sm86.yaml"
  grep -Fq "HashMismatch" "$work/cmd.log"
  grep -Fq "cuda/linux/x86_64" "$work/cmd.log"

  expect_fail "$qpk" publish --check --device "$work/profiles/cpu-macos.yaml"
  grep -Fq "NoSectionForBackend" "$work/cmd.log"
)
echo "PASS T13: R3 target-section-only licenses/notices/scan/publish pass metal + name cuda uncovered, check target digests, and refuse missing sections"

# ── Test 14 (#953 R3 cross-endpoint add/update clean stage keeping target pins) ──
mkdir -p "$work/t14-git/pinned_dep" "$work/t14-git/extra_dep" "$work/t14-cross-stage"
(
  cd "$work/t14-git/pinned_dep"
  git init -q .
  printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > LICENSE
  printf 'pub const ver = 100;\n' > lib.zig
  git -c user.name=fixture -c user.email=fixture@example.invalid add LICENSE lib.zig
  git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture@example.invalid commit -qm v1.0.0
  git tag v1.0.0
)
PINNED_V100=$(git -C "$work/t14-git/pinned_dep" rev-parse HEAD)
(
  cd "$work/t14-git/extra_dep"
  git init -q .
  printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > LICENSE
  printf 'pub const extra = 100;\n' > lib.zig
  git -c user.name=fixture -c user.email=fixture@example.invalid add LICENSE lib.zig
  git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture@example.invalid commit -qm v1.0.0
  git tag v1.0.0
)
EXTRA_V100=$(git -C "$work/t14-git/extra_dep" rev-parse HEAD)

cat > "$work/t14-cross-stage/quickpack.yaml" <<YAML
package:
  name: r3-cross-stage
  version: 0.1.0
  license: MIT
libs:
  pinned_dep:
    source: github
    repo: fixture/pinned_dep
    version: "^1.0.0"
kernels:
  metal_kernel:
    source: path
    path: $work/pkgs/metal_kernel
    endpoints: [metal]
  cpu_kernel:
    source: path
    path: $work/pkgs/common_lib
    endpoints: [cpu]
YAML
(
  cd "$work/t14-cross-stage"
  export GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_COUNT=2
  export GIT_CONFIG_KEY_0="url.file://$work/t14-git/pinned_dep.insteadOf"
  export GIT_CONFIG_VALUE_0="https://github.com/fixture/pinned_dep.git"
  export GIT_CONFIG_KEY_1="url.file://$work/t14-git/extra_dep.insteadOf"
  export GIT_CONFIG_VALUE_1="https://github.com/fixture/extra_dep.git"
  run_qpk_quiet "$qpk" lock --endpoint metal --device apple-m4
  run_qpk_quiet "$qpk" lock --endpoint cpu --device apple-m4

  # Publish v1.1.0 of pinned_dep AFTER both sections locked v1.0.0.
  (
    cd "$work/t14-git/pinned_dep"
    printf 'pub const ver = 110;\n' > lib.zig
    git -c user.name=fixture -c user.email=fixture@example.invalid add lib.zig
    git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture@example.invalid commit -qm v1.1.0
    git tag v1.1.0
  )

  # Live store currently holds metal (contains kernels/metal_kernel, NOT kernels/cpu_kernel).
  run_qpk_quiet "$qpk" install --frozen --endpoint metal --device apple-m4
  test -d .quickpack/kernels/metal_kernel

  # T14a: `qpk add extra_dep --endpoint cpu` with metal installed MUST start from a clean
  # stage, succeed without HashMismatch, replace metal_kernel with cpu_kernel, and KEEP
  # cpu/macos/arm64's existing pin on pinned_dep at v1.0.0 (NOT v1.1.0).
  QPK_DEVICE="apple-m4" \
    run_qpk_quiet "$qpk" add "github:fixture/extra_dep@^1.0.0" --name extra_dep --kind lib --endpoint cpu
  test ! -e .quickpack/kernels/metal_kernel
  test -d .quickpack/kernels/cpu_kernel
  test -d .quickpack/libs/extra_dep
  run_qpk_quiet "$qpk" verify --endpoint cpu --device apple-m4
  qs_run_python_block python3 - "$PINNED_V100" "$EXTRA_V100" <<'PY'
import pathlib, sys
pinned_v100, extra_v100 = sys.argv[1:3]
txt = pathlib.Path("quickpack.lock").read_text()
cpu_start = txt.index("cpu/macos/arm64:")
metal_idx = txt.find("metal/macos/arm64:")
cpu_sec = txt[cpu_start:metal_idx] if metal_idx > cpu_start else txt[cpu_start:]
assert f"commit: {pinned_v100}" in cpu_sec, f"cpu section drifted pinned_dep off v1.0.0:\n{cpu_sec}"
assert f"commit: {extra_v100}" in cpu_sec, f"cpu section missing extra_dep v1.0.0:\n{cpu_sec}"
PY

  # T14b: `qpk update extra_dep --endpoint cpu` while metal is installed MUST start from a
  # clean stage, update ONLY extra_dep to v1.2.0, and KEEP pinned_dep pinned at v1.0.0.
  (
    cd "$work/t14-git/extra_dep"
    printf 'pub const extra = 120;\n' > lib.zig
    git -c user.name=fixture -c user.email=fixture@example.invalid add lib.zig
    git -c commit.gpgsign=false -c user.name=fixture -c user.email=fixture@example.invalid commit -qm v1.2.0
    git tag v1.2.0
  )
  EXTRA_V120=$(git -C "$work/t14-git/extra_dep" rev-parse HEAD)
  # Put metal back in the live store first.
  run_qpk_quiet "$qpk" lock --endpoint metal --device apple-m4
  run_qpk_quiet "$qpk" install --endpoint metal --device apple-m4
  test -d .quickpack/kernels/metal_kernel

  run_qpk_quiet "$qpk" update extra_dep --endpoint cpu --device apple-m4
  test ! -e .quickpack/kernels/metal_kernel
  test -d .quickpack/kernels/cpu_kernel
  run_qpk_quiet "$qpk" verify --endpoint cpu --device apple-m4
  qs_run_python_block python3 - "$PINNED_V100" "$EXTRA_V120" <<'PY'
import pathlib, sys
pinned_v100, extra_v120 = sys.argv[1:3]
txt = pathlib.Path("quickpack.lock").read_text()
cpu_start = txt.index("cpu/macos/arm64:")
metal_idx = txt.find("metal/macos/arm64:")
cpu_sec = txt[cpu_start:metal_idx] if metal_idx > cpu_start else txt[cpu_start:]
assert f"commit: {pinned_v100}" in cpu_sec, f"update drifted pinned_dep off v1.0.0:\n{cpu_sec}"
assert f"commit: {extra_v120}" in cpu_sec, f"update did not advance extra_dep to v1.2.0:\n{cpu_sec}"
PY

  # T14c: `qpk remove cpu_kernel --endpoint cpu` while metal is installed MUST take the
  # clean-stage remove path (`use_clean_remove`), drop cpu_kernel from the cpu section,
  # keep existing pins (pinned_dep @ v1.0.0, extra_dep @ v1.2.0), and pass `qpk verify`.
  run_qpk_quiet "$qpk" install --frozen --endpoint metal --device apple-m4
  test -d .quickpack/kernels/metal_kernel

  run_qpk_quiet "$qpk" remove cpu_kernel --endpoint cpu --device apple-m4
  test ! -e .quickpack/kernels/metal_kernel
  test ! -e .quickpack/kernels/cpu_kernel
  test -d .quickpack/libs/pinned_dep
  test -d .quickpack/libs/extra_dep
  run_qpk_quiet "$qpk" verify --endpoint cpu --device apple-m4
  qs_run_python_block python3 - "$PINNED_V100" "$EXTRA_V120" <<'PY'
import pathlib, sys
pinned_v100, extra_v120 = sys.argv[1:3]
txt = pathlib.Path("quickpack.lock").read_text()
cpu_start = txt.index("cpu/macos/arm64:")
metal_idx = txt.find("metal/macos/arm64:")
cpu_sec = txt[cpu_start:metal_idx] if metal_idx > cpu_start else txt[cpu_start:]
assert "cpu_kernel:" not in cpu_sec, f"remove left cpu_kernel in cpu section:\n{cpu_sec}"
assert f"commit: {pinned_v100}" in cpu_sec, f"remove drifted pinned_dep off v1.0.0:\n{cpu_sec}"
assert f"commit: {extra_v120}" in cpu_sec, f"remove drifted extra_dep off v1.2.0:\n{cpu_sec}"
PY
)
echo "PASS T14: cross-endpoint qpk add, update, and remove start from clean stage and keep target section pins"

echo "ALL LOCK V4 TRIPLE-SECTION ACCEPTANCE TESTS PASSED"
