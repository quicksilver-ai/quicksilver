#!/usr/bin/env bash
# DRAFT PR 1 CLI tests for declarative capability overrides (override design rev 2.1).
# Written against docs/plans/overrides-pr1/plan.md while PR 1 waits on packages/qsyaml
# and #321. NOT wired into CI yet: when PR 1 lands this becomes the CLI half of
# `packages/quickdevice/test-selection.py` plus a `scripts/test-overrides-cli.sh`.
#
# Rows covered: F-D5 declare --file NEW never probes host; declare missing required field
# named; declare without --file refused; --file refused naming --profile; --no-overlay
# refused naming --no-narrow; ./quickdevice.yaml and ~/.quickdevice/device.yaml warn on
# stderr for CLIs; --narrow flag; check --profile; #415 declare existing profile keeps
# os_version provenance .missing.
set -euo pipefail

QD="${QD:-./zig-out/bin/quickdevice}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
expect_fail_with() { # expect_fail_with <needle> <cmd...>
  local needle="$1"; shift
  local out rc=0
  out="$("$@" 2>&1)" || rc=$?
  [[ $rc -ne 0 ]] || fail "expected failure ($needle) from: $*"
  [[ "$out" == *"$needle"* ]] || fail "expected '$needle' in output, got: $out"
}

# 1. --file refused naming --profile on show and check.
expect_fail_with "--profile" "$QD" show --file packages/quickdevice/src/fixtures/apple10.yaml --json
expect_fail_with "--profile" "$QD" check --file packages/quickdevice/src/fixtures/apple10.yaml --recipe packages/quickdevice/recipes/apple-metal.yaml

# 2. --no-overlay refused naming --no-narrow.
expect_fail_with "--no-narrow" "$QD" probe --no-metal --no-overlay --json

# 3. declare without --file refused naming --file.
expect_fail_with "--file" "$QD" declare --no-metal --name foo

# 4. declare --file <NEW> never probes the host and fills only declared fields (F-D5).
cd "$work"
"$QD" declare --file m1.yaml --no-metal \
  --name apple-m1-declared --chip "Apple M1" --vendor apple --os macos --arch arm64 \
  --gpu-family apple7 --unified-memory --vram-gb 16 --cpu-cores 8 --gpu-cores 8 \
  --feature fp16 --feature int8 --feature simdgroup_matrix --feature flash_attn \
  --endpoint metal --endpoint cpu
# The declared profile must NOT carry host-only fields (F-D5).
decl_json="$("$QD" show --profile m1.yaml --json)"
python3 - "$decl_json" <<'PY'
import json, sys
p = json.loads(sys.argv[1])
assert p["vendor"] == "apple", p
assert p["gpu_family"] == "apple7", p
# Host facts must stay unknown/empty, not leaked from the probing host.
assert p["memory_bandwidth_gbs"] == 0, p
assert p["os_version"] == "", p
assert "bf16" not in p["features"], p
assert p["provenance"]["vendor"] == "declared", p
PY
grep -q 'vendor: apple' m1.yaml || fail "declare lost vendor"
grep -q 'gpu_family: apple7' m1.yaml || fail "declare lost gpu_family"

# 4b. #415: re-running declare on the existing profile must not flip os_version provenance
# from missing to declared (or synthesize os_version "").
python3 - "$("$QD" show --profile m1.yaml --json)" <<'PY'
import json, sys
p = json.loads(sys.argv[1])
assert p["provenance"]["os_version"] == "missing", p
PY
"$QD" declare --file m1.yaml --no-metal --feature bf16 >/dev/null
python3 - "$("$QD" show --profile m1.yaml --json)" <<'PY'
import json, sys
p = json.loads(sys.argv[1])
assert p["provenance"]["os_version"] == "missing", p
PY

# 5. declare --file <NEW> missing a required field is refused naming the field.
expect_fail_with "vendor" "$QD" declare --file incomplete.yaml --no-metal --name incomplete --chip "Apple M1" --os macos --arch arm64

# 6. CLI warns on stderr when ./quickdevice.yaml exists; probe ignores it.
printf 'features: [teleport]\n' > quickdevice.yaml
warn_out="$("$QD" probe --no-metal --no-cuda --json 2>&1 >/dev/null || true)"
[[ "$warn_out" == *"QUICKDEVICE_NARROW"* ]] || fail "probe did not warn about ./quickdevice.yaml: $warn_out"
probe_json="$("$QD" probe --no-metal --no-cuda --json 2>/dev/null)"
[[ "$probe_json" != *teleport* ]] || fail "probe auto-read ./quickdevice.yaml"
rm -f quickdevice.yaml

# 7. --profile and --narrow on show/check.
cat > narrow.yaml <<'YAML'
schema: 1
remove_features: [metal4]
YAML
"$QD" check --profile m5-ultra-512.yaml --narrow narrow.yaml --recipe packages/quickdevice/recipes/apple-metal.yaml --json >/dev/null
