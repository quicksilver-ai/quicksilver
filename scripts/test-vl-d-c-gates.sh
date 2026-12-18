#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PRECOMPILE="$ROOT/scripts/precompile_metallibs.sh"
RTX="$ROOT/scripts/test-rtx-3090.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c-gates.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

mock_tools="$TMP/mock-tools"
mkdir -p "$mock_tools"

cat > "$mock_tools/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && [ "$3" = "--find" ]; then
  case "$4" in
    metal) printf '%s\n' "$MOCK_TOOLS/metal" ;;
    metallib) printf '%s\n' "$MOCK_TOOLS/metallib" ;;
    *) exit 1 ;;
  esac
  exit 0
fi
exit 1
EOF

cat > "$mock_tools/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Apple metal version 32023.1 (mock${MOCK_METAL_VERSION:-})"
  exit 0
fi
out=""; src=""; std=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I) shift 2 ;;
    -std=metal4*) std="$1"; shift ;;
    *) shift ;;
  esac
done
case "$src" in
  *broken*) echo "error: mock metal compile failed for $src" >&2; exit 1 ;;
esac
if grep -q 'this does not compile' "$src" 2>/dev/null; then
  echo "error: mock metal compile failed for $src" >&2
  exit 1
fi
if [ -z "${MOCK_METAL4:-}" ]; then
  case "$src" in
    *probe40*) exit 1 ;;
  esac
  if [ -n "$std" ]; then
    echo "error: mock metal has no Metal 4 SDK" >&2
    exit 1
  fi
fi
[ -n "$out" ] || exit 1
printf 'air\n' > "$out"
exit 0
EOF

cat > "$mock_tools/metallib" <<'EOF'
#!/bin/sh
out=""; in=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -*) shift ;;
    *) in="$1"; shift ;;
  esac
done
if [ -z "$in" ] || [ ! -s "$in" ]; then
  echo "metallib: missing or empty input" >&2
  exit 1
fi
/bin/cp "$in" "$out"
exit 0
EOF
chmod 755 "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib"

mkdir -p "$TMP/src"
printf 'kernel void good() {}\n' > "$TMP/src/good.metal"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/src/broken.metal"

min_bin="$TMP/min-bin"
mkdir -p "$min_bin"
for cmd in mkdir rm cat mv mktemp head sed awk basename dirname touch shasum cp grep; do
  p="$(command -v "$cmd" || true)"
  if [ -n "$p" ]; then
    ln -s "$p" "$min_bin/$cmd"
  fi
done

out_dir="$TMP/c06a/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" "$TMP/src/broken.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'broken.metal' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06a broken shader fails precompile"
else
  fail "C06a broken shader fails precompile" "exit=$code stderr/stdout=$out"
fi

out_dir="$TMP/c06b-ci/out"
if out=$(env -u QS_REQUIRE_METAL_AOT CI=true PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified'; then
  pass "C06b missing toolchain fails closed under CI=true"
else
  fail "C06b missing toolchain fails closed under CI=true" "exit=$code out=$out"
fi

out_dir="$TMP/c06c-require/out"
if out=$(env -u CI QS_REQUIRE_METAL_AOT=1 PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified'; then
  pass "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1"
else
  fail "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1" "exit=$code out=$out"
fi

out_dir="$TMP/c06d-local/out"
stdout_f="$TMP/c06d-local/stdout"
stderr_f="$TMP/c06d-local/stderr"
mkdir -p "$TMP/c06d-local"
if env -u CI -u QS_REQUIRE_METAL_AOT PATH="$min_bin" \
   /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" >"$stdout_f" 2>"$stderr_f"; then
  code=0
else
  code=$?
fi
if [ "$code" -eq 0 ] && grep -q 'INCOMPLETE' "$stderr_f" && grep -q 'unverified' "$stderr_f" \
   && grep -q 'entries: \[\]const Entry = &.{}' "$out_dir/precompiled_metallibs.zig" \
   && ! grep -qE '"verdict"|"proved"|"passed"' "$out_dir/precompiled_metallibs.receipt.json"; then
  pass "C06d local missing toolchain writes stub with INCOMPLETE on stderr"
else
  fail "C06d local missing toolchain writes stub with INCOMPLETE on stderr" \
       "exit=$code stderr=$(cat "$stderr_f" 2>/dev/null || true)"
fi

out_dir="$TMP/c06e/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" "$TMP/src/missing.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'missing.metal' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06e missing shader input fails precompile"
else
  fail "C06e missing shader input fails precompile" "exit=$code out=$out"
fi

mkdir -p "$TMP/src4"
printf '#include <metal_tensor>\nkernel void nax() {}\n' > "$TMP/src4/qs_nax_ops.metal"
printf 'kernel void good() {}\n' > "$TMP/src4/good.metal"
out_dir="$TMP/c06f/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4/good.metal" "$TMP/src4/qs_nax_ops.metal" \
  >"$TMP/c06f.out" 2>"$TMP/c06f.err" || rc=$?
if [ "$rc" -eq 0 ] \
   && grep -q "unverified: .*qs_nax_ops.metal (Metal 4 SDK" "$TMP/c06f.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$out_dir/precompiled_metallibs.zig" "$TMP/src4/qs_nax_ops.metal" "$TMP/src4/good.metal" <<'PY'
import hashlib, json, sys
r = json.load(open(sys.argv[1]))
raw = open(sys.argv[1]).read()
for bad in ('"verdict"', '"proved"', '"passed"'):
    assert bad not in raw, (bad, raw)
by = {e["source_path"].rsplit("/", 1)[-1]: e for e in r["evidence"]}
nax = by["qs_nax_ops.metal"]
assert nax["status"] == "unverified", nax
assert "Metal 4" in nax["reason"], nax
assert len(nax["content_sha256"]) == 64 and nax["key"] == nax["content_sha256"] + "_" + nax["mode"], nax
assert nax["source_sha256"] == hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
good = [e for e in r["evidence"] if e["source_path"].endswith("good.metal")]
assert len(good) == 1 and good[0]["status"] == "compiled", good
assert good[0]["source_sha256"] == hashlib.sha256(open(sys.argv[4], "rb").read()).hexdigest(), good[0]
assert len(good[0]["content_sha256"]) == 64 and good[0]["key"] == good[0]["content_sha256"] + "_" + good[0]["mode"], good[0]
assert good[0]["content_sha256"] != good[0]["source_sha256"], good[0]
assert good[0]["flags"] == "-std=metal3.2 -O2 -fmetal-math-mode=safe", good[0]
assert "artifact_sha256" in good[0], good[0]
zig = open(sys.argv[2]).read()
assert '"good.metal"' in zig and "qs_nax_ops.metal" not in zig, zig
PY
then
  pass "C06f absent Metal 4 SDK reports shaders unverified in stderr and receipt"
else
  fail "C06f absent Metal 4 SDK reports shaders unverified in stderr and receipt" \
       "exit=$rc err=$(cat "$TMP/c06f.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4b/broken" "$TMP/src4b/good"
printf '#include <metal_tensor>\nkernel void broken() {}\n' > "$TMP/src4b/broken/qs_nax_ops.metal"
printf '#include <metal_tensor>\nkernel void good4() {}\n' > "$TMP/src4b/good/qs_mlx_nax_qmm.metal"
out_dir="$TMP/c06g/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT MOCK_METAL4=1 PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4b/broken/qs_nax_ops.metal" "$TMP/src4b/good/qs_mlx_nax_qmm.metal" \
  >"$TMP/c06g.out" 2>"$TMP/c06g.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'qs_nax_ops.metal' "$TMP/c06g.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06g broken Metal 4 shader fails precompile when SDK present"
else
  fail "C06g broken Metal 4 shader fails precompile when SDK present" \
       "exit=$rc err=$(cat "$TMP/c06g.err" 2>/dev/null || true)"
fi

out_dir="$TMP/c06h/out"
if out=$(env -u QS_REQUIRE_METAL_AOT CI=1 PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE'; then
  pass "C06h CI=1 fails closed without Metal toolchain"
else
  fail "C06h CI=1 fails closed without Metal toolchain" "exit=$code out=$out"
fi

out_dir="$TMP/c06i/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" >"$TMP/c06i.out" 2>"$TMP/c06i.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$out_dir/precompiled_metallibs.zig" "$TMP/src/good.metal" <<'PY'
import hashlib, json, sys
r = json.load(open(sys.argv[1]))
raw = open(sys.argv[1]).read()
for bad in ('"verdict"', '"proved"', '"passed"'):
    assert bad not in raw, (bad, raw)
sha = hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
assert len(r["evidence"]) == 1, r["evidence"]
e = r["evidence"][0]
assert len(e["content_sha256"]) == 64 and e["key"] == e["content_sha256"] + "_precise", e
assert e["source_path"].endswith("good.metal") and e["source_sha256"] == sha, e
assert e["mode"] == "precise" and e["status"] == "compiled", e
assert e["flags"] == "-std=metal3.2 -O2 -fmetal-math-mode=safe", e
assert e["includes"] == [], e
assert r["toolchain"]["metal_version"] == "Apple metal version 32023.1 (mock)", r["toolchain"]
material = e["flags"].encode() + b"\0" + r["toolchain"]["metal_version"].encode() + b"\0" + e["source_path"].encode() + b"\0" + open(sys.argv[3], "rb").read() + b"\0"
assert e["content_sha256"] == hashlib.sha256(material).hexdigest(), (e, material)
assert len(e["artifact_sha256"]) == 64, e
assert r["summary"] == {"compiled": 1, "unverified": 0, "failed": 0}, r
assert '"good.metal"' in open(sys.argv[2]).read()
PY
then
  pass "C06i all expected shaders compiled yields evidence receipt with no verdict fields"
else
  fail "C06i all expected shaders compiled yields evidence receipt with no verdict fields" \
       "exit=$rc err=$(cat "$TMP/c06i.err" 2>/dev/null || true)"
fi

# #343 REPEAT repro: two inputs with the same basename from different directories.
mkdir -p "$TMP/dup-a" "$TMP/dup-b"
printf 'kernel void good() {}\n' > "$TMP/dup-a/qs_ops.metal"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/dup-b/qs_ops.metal"
for order in ab ba; do
  if [ "$order" = "ab" ]; then
    first="$TMP/dup-a/qs_ops.metal"; second="$TMP/dup-b/qs_ops.metal"
  else
    first="$TMP/dup-b/qs_ops.metal"; second="$TMP/dup-a/qs_ops.metal"
  fi
  out_dir="$TMP/c06j-$order/out"
  if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
        /bin/bash "$PRECOMPILE" "$out_dir" "$first" "$second" 2>&1); then
    code=0
  else
    code=$?
  fi
  if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'duplicate precompile inputs refused' \
     && printf '%s' "$out" | grep -q 'basename' \
     && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
    pass "C06j-$order #343 duplicate basename refused before compile (order $order)"
  else
    fail "C06j-$order #343 duplicate basename refused before compile (order $order)" "exit=$code out=$out"
  fi
done

mkdir -p "$TMP/dup-same"
printf 'kernel void same() {}\n' > "$TMP/dup-same/one.metal"
printf 'kernel void same() {}\n' > "$TMP/dup-same/two.metal"
out_dir="$TMP/c06k/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/dup-same/one.metal" "$TMP/dup-same/two.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'duplicate precompile inputs refused' \
   && printf '%s' "$out" | grep -q 'source sha256' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06k duplicate content hash refused before compile"
else
  fail "C06k duplicate content hash refused before compile" "exit=$code out=$out"
fi

out_dir="$TMP/c06l/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/dup-a/qs_ops.metal" "$TMP/dup-a/./qs_ops.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'duplicate precompile inputs refused' \
   && printf '%s' "$out" | grep -q 'canonical path' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06l duplicate canonical path refused before compile"
else
  fail "C06l duplicate canonical path refused before compile" "exit=$code out=$out"
fi

# C06m: #include <metal_tensor> inside a comment must NOT mark a shader Metal-4-only.
mkdir -p "$TMP/src4c"
cat > "$TMP/src4c/comment_only.metal" <<'EOF'
// #include <metal_tensor>
/* #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
   still a comment */
kernel void good() {}
EOF
out_dir="$TMP/c06m/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4c/comment_only.metal" \
  >"$TMP/c06m.out" 2>"$TMP/c06m.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
e = r["evidence"][0]
assert e["status"] == "compiled", e
assert "-std=metal3.2" in e["flags"] and "-std=metal4" not in e["flags"], e
PY
then
  pass "C06m commented Metal 4 include does not mark shader Metal-4-only"
else
  fail "C06m commented Metal 4 include does not mark shader Metal-4-only" \
       "exit=$rc err=$(cat "$TMP/c06m.err" 2>/dev/null || true)"
fi

# C06n: changing an included local header changes the evidence content key,
# and nested includes are recorded.
mkdir -p "$TMP/src4d/sub"
printf '#include "h.h"\nkernel void k() {}\n' > "$TMP/src4d/a.metal"
printf '#include "sub/n.h"\n' > "$TMP/src4d/h.h"
printf '// nested v1\n' > "$TMP/src4d/sub/n.h"
out1="$TMP/c06n/out1"
out2="$TMP/c06n/out2"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out1" "$TMP/src4d/a.metal" >"$TMP/c06n1.out" 2>"$TMP/c06n1.err" || rc=$?
rc2=0
printf '// nested v2\n' > "$TMP/src4d/sub/n.h"
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out2" "$TMP/src4d/a.metal" >"$TMP/c06n2.out" 2>"$TMP/c06n2.err" || rc2=$?
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && python3 - "$out1/precompiled_metallibs.receipt.json" "$out2/precompiled_metallibs.receipt.json" \
        "$TMP/src4d/h.h" "$TMP/src4d/sub/n.h" <<'PY'
import hashlib, json, os, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
e1 = r1["evidence"][0]
e2 = r2["evidence"][0]
assert e1["status"] == "compiled" and e2["status"] == "compiled", (e1, e2)
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
assert e1["source_sha256"] == e2["source_sha256"], (e1, e2)
paths = [i["path"] for i in e1["includes"]]
assert paths == [os.path.realpath(sys.argv[3]), os.path.realpath(sys.argv[4])], paths
assert e1["includes"][0]["sha256"] == hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
assert e2["includes"][1]["sha256"] == hashlib.sha256(open(sys.argv[4], "rb").read()).hexdigest()
ver = r1["toolchain"]["metal_version"].encode()
for e, nested in ((e1, b"// nested v1\n"), (e2, b"// nested v2\n")):
    m = e["flags"].encode() + b"\0" + ver + b"\0" + e["source_path"].encode() + b"\0" + open(e["source_path"], "rb").read() + b"\0"
    for inc in e["includes"]:
        content = nested if inc["path"].endswith("/n.h") else open(inc["path"], "rb").read()
        m += inc["path"].encode() + b"\0" + content + b"\0"
    assert e["content_sha256"] == hashlib.sha256(m).hexdigest(), e
PY
then
  pass "C06n included header content change alters content key and nested includes recorded"
else
  fail "C06n included header content change alters content key and nested includes recorded" \
       "exit=$rc/$rc2 err=$(cat "$TMP/c06n1.err" "$TMP/c06n2.err" 2>/dev/null || true)"
fi

# C06o: missing local include fails closed; local header that includes
# metal_tensor marks the shader Metal-4-only.
mkdir -p "$TMP/src4e"
printf '#include "absent.h"\nkernel void k() {}\n' > "$TMP/src4e/missing_hdr.metal"
out_dir="$TMP/c06o1/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4e/missing_hdr.metal" 2>"$TMP/c06o1.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'local include not found' "$TMP/c06o1.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06o missing local include fails closed"
else
  fail "C06o missing local include fails closed" "exit=$rc err=$(cat "$TMP/c06o1.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4f"
printf '#include "h4.h"\nkernel void k() {}\n' > "$TMP/src4f/uses4.metal"
printf '#include <metal_tensor>\n' > "$TMP/src4f/h4.h"
out_dir="$TMP/c06p/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4f/uses4.metal" 2>"$TMP/c06p.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q "unverified: .*uses4.metal (Metal 4 SDK" "$TMP/c06p.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
e = r["evidence"][0]
assert e["status"] == "unverified", e
assert "Metal 4" in e["reason"], e
PY
then
  pass "C06p Metal 4 include in a local header marks shader Metal-4-only"
else
  fail "C06p Metal 4 include in a local header marks shader Metal-4-only" \
       "exit=$rc err=$(cat "$TMP/c06p.err" 2>/dev/null || true)"
fi

# C06q: explicit --shader path:modes list from the build record. Modes are
# taken from the argument, not from a shader-name table in the script.
mkdir -p "$TMP/src4g"
printf 'kernel void k() {}\n' > "$TMP/src4g/any_name.metal"
printf 'kernel void k2() {}\n' > "$TMP/src4g/qs_ops.metal"
out_dir="$TMP/c06q/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4g/any_name.metal:fast,precise" --shader "$TMP/src4g/qs_ops.metal:precise" \
  >"$TMP/c06q.out" 2>"$TMP/c06q.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
by = {}
for e in r["evidence"]:
    by.setdefault(e["source_path"].rsplit("/", 1)[-1], []).append(e["mode"])
assert sorted(by["any_name.metal"]) == ["fast", "precise"], by
assert by["qs_ops.metal"] == ["precise"], by
assert r["summary"] == {"compiled": 3, "unverified": 0, "failed": 0}, r
PY
then
  pass "C06q explicit --shader modes from build record are respected"
else
  fail "C06q explicit --shader modes from build record are respected" \
       "exit=$rc err=$(cat "$TMP/c06q.err" 2>/dev/null || true)"
fi

out_dir="$TMP/c06r/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4g/any_name.metal:bogus" 2>"$TMP/c06r.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'unknown shader mode' "$TMP/c06r.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06r unknown shader mode refused"
else
  fail "C06r unknown shader mode refused" "exit=$rc err=$(cat "$TMP/c06r.err" 2>/dev/null || true)"
fi

# C06s: generated Zig and JSON escape quotes and backslashes in names/paths.
mkdir -p "$TMP/src4h"
printf 'kernel void k() {}\n' > "$TMP/src4h/q\"x\\y.metal"
out_dir="$TMP/c06s/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4h/q\"x\\y.metal" >"$TMP/c06s.out" 2>"$TMP/c06s.err" || rc=$?
if [ "$rc" -eq 0 ] \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$out_dir/precompiled_metallibs.zig" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
e = r["evidence"][0]
assert e["source_path"].endswith('q"x\\y.metal'), e["source_path"]
zig = open(sys.argv[2]).read()
assert '.name = "q\\"x\\\\y.metal"' in zig, zig
PY
then
  pass "C06s generated Zig and JSON escape quotes and backslashes"
else
  fail "C06s generated Zig and JSON escape quotes and backslashes" \
       "exit=$rc err=$(cat "$TMP/c06s.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4t"
printf '#include <local_hdr.h>\nkernel void k() {}\n' > "$TMP/src4t/angle.metal"
printf '#include <metal_tensor>\n' > "$TMP/src4t/local_hdr.h"
out_dir="$TMP/c06t/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4t/angle.metal" 2>"$TMP/c06t.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q "unverified: .*angle.metal (Metal 4 SDK" "$TMP/c06t.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$TMP/src4t/local_hdr.h" <<'PY'
import hashlib, json, os, sys
r = json.load(open(sys.argv[1]))
e = r["evidence"][0]
assert e["status"] == "unverified" and "Metal 4" in e["reason"], e
paths = [i["path"] for i in e["includes"]]
assert paths == [os.path.realpath(sys.argv[2])], paths
hdr = open(sys.argv[2], "rb").read()
m = e["flags"].encode() + b"\0" + r["toolchain"]["metal_version"].encode() + b"\0" + e["source_path"].encode() + b"\0" + open(e["source_path"], "rb").read() + b"\0"
m += paths[0].encode() + b"\0" + hdr + b"\0"
assert e["content_sha256"] == hashlib.sha256(m).hexdigest(), e
PY
then
  pass "C06t angle include resolved via -I dir marks Metal-4 and enters the key"
else
  fail "C06t angle include resolved via -I dir marks Metal-4 and enters the key" \
       "exit=$rc err=$(cat "$TMP/c06t.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4u/sub"
printf '#include "sub/h.h"\nkernel void k() {}\n' > "$TMP/src4u/top.metal"
printf '#include "common.h"\n' > "$TMP/src4u/sub/h.h"
printf '// common v1\n' > "$TMP/src4u/common.h"
out1="$TMP/c06u/out1"
out2="$TMP/c06u/out2"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out1" "$TMP/src4u/top.metal" 2>"$TMP/c06u1.err" || rc=$?
rc2=0
printf '// common v2\n' > "$TMP/src4u/common.h"
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out2" "$TMP/src4u/top.metal" 2>"$TMP/c06u2.err" || rc2=$?
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && python3 - "$out1/precompiled_metallibs.receipt.json" "$out2/precompiled_metallibs.receipt.json" \
        "$TMP/src4u/sub/h.h" "$TMP/src4u/common.h" <<'PY'
import hashlib, json, os, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
e1 = r1["evidence"][0]
e2 = r2["evidence"][0]
paths = [i["path"] for i in e1["includes"]]
assert paths == [os.path.realpath(sys.argv[3]), os.path.realpath(sys.argv[4])], paths
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["content_sha256"] == hashlib.sha256(
    e1["flags"].encode() + b"\0" + r1["toolchain"]["metal_version"].encode() + b"\0" + e1["source_path"].encode() + b"\0" + open(e1["source_path"], "rb").read() + b"\0"
    + paths[0].encode() + b"\0" + open(paths[0], "rb").read() + b"\0"
    + paths[1].encode() + b"\0" + b"// common v1\n" + b"\0").hexdigest(), e1
PY
then
  pass "C06u nested quoted include resolved in root include dir and keyed"
else
  fail "C06u nested quoted include resolved in root include dir and keyed" \
       "exit=$rc/$rc2 err=$(cat "$TMP/c06u1.err" "$TMP/c06u2.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4v"
cat > "$TMP/src4v/literals.metal" <<'EOF'
constant char s[] = "/*";
constant char q = '/';
#include <metal_tensor>
// "*/" is a comment, not a literal end
kernel void k() {}
EOF
out_dir="$TMP/c06v/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4v/literals.metal" 2>"$TMP/c06v.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q "unverified: .*literals.metal (Metal 4 SDK" "$TMP/c06v.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))["evidence"][0]
assert e["status"] == "unverified" and "Metal 4" in e["reason"], e
PY
then
  pass "C06v string/char literals do not swallow a following Metal 4 include"
else
  fail "C06v string/char literals do not swallow a following Metal 4 include" \
       "exit=$rc err=$(cat "$TMP/c06v.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4w/sub"
printf '#include "sub//h.h"\nkernel void k() {}\n' > "$TMP/src4w/weird.metal"
printf '// header\n' > "$TMP/src4w/sub/h.h"
out_dir="$TMP/c06w/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4w/weird.metal" 2>"$TMP/c06w.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$TMP/src4w/sub/h.h" <<'PY'
import json, os, sys
e = json.load(open(sys.argv[1]))["evidence"][0]
assert e["status"] == "compiled", e
assert [i["path"] for i in e["includes"]] == [os.path.realpath(sys.argv[2])], e["includes"]
PY
then
  pass "C06w // inside quoted include path not treated as a comment"
else
  fail "C06w // inside quoted include path not treated as a comment" \
       "exit=$rc err=$(cat "$TMP/c06w.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4x"
printf 'kernel void k() {}\n' > "$TMP/src4x/fast"
printf 'kernel void k() {}\n' > "$TMP/src4x/fast.metal"
out_dir="$TMP/c06x/out"
rc=0
(cd "$TMP/src4x" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader fast 2>"$TMP/c06x.err") || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'missing :<modes>' "$TMP/c06x.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06x --shader spec missing colon refused"
else
  fail "C06x --shader spec missing colon refused" "exit=$rc err=$(cat "$TMP/c06x.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/c06y-cwd/fast" "$TMP/c06y-cwd/precise"
for bad in "fast," ",fast" "fast,,precise" "*" "fast,precise,"; do
  out_dir="$TMP/c06y-$bad/out"
  rc=0
  (cd "$TMP/c06y-cwd" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4x/fast.metal:$bad" 2>"$TMP/c06y.err") || rc=$?
  if [ "$rc" -ne 0 ] && grep -qE 'empty mode token|unknown shader mode' "$TMP/c06y.err" \
     && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
    pass "C06y mode list '$bad' refused"
  else
    fail "C06y mode list '$bad' refused" "exit=$rc err=$(cat "$TMP/c06y.err" 2>/dev/null || true)"
  fi
done

mkdir -p "$TMP/src4z/sub"
printf '#include "sub/top.h"\n#include <angle_h.h>\nkernel void k() {}\n' > "$TMP/src4z/z.metal"
printf '#include "nested.h"\n' > "$TMP/src4z/sub/top.h"
printf '// nested\n' > "$TMP/src4z/sub/nested.h"
printf '// angle\n' > "$TMP/src4z/angle_h.h"
out_dir="$TMP/c06z/out"
dep="$TMP/c06z/deps.d"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --depfile "$dep" --shader "$TMP/src4z/z.metal:precise" \
  >"$TMP/c06z.out" 2>"$TMP/c06z.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$dep" "$out_dir/precompiled_metallibs.zig" "$TMP/src4z/z.metal" \
      "$TMP/src4z/sub/top.h" "$TMP/src4z/sub/nested.h" "$TMP/src4z/angle_h.h" <<'PY'
import os, sys
text = open(sys.argv[1]).read().strip()
assert "\n" not in text, text
target, _, deps = text.partition(": ")
assert target == sys.argv[2], (target, sys.argv[2])
tokens = [t.replace("\\ ", " ").replace("\\#", "#").replace("\\\\", "\\") for t in deps.split(" ")]
assert tokens == [sys.argv[3]] + [os.path.realpath(p) for p in sys.argv[4:7]], tokens
PY
then
  pass "C06z depfile lists sources and nested/angle headers"
else
  fail "C06z depfile lists sources and nested/angle headers" "exit=$rc err=$(cat "$TMP/c06z.err" 2>/dev/null || true)"
fi

out_dir="$TMP/c06z0/out"
dep="$TMP/c06z0/deps.d"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --depfile "$dep" >"$TMP/c06z0.out" 2>"$TMP/c06z0.err" || rc=$?
rc_nod=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06z0-nod/out" >"$TMP/c06z0-nod.out" 2>"$TMP/c06z0-nod.err" || rc_nod=$?
if [ "$rc" -ne 0 ] && [ "$rc_nod" -ne 0 ] && [ ! -f "$dep" ] && [ ! -f "$out_dir/precompiled_metallibs.zig" ] \
   && grep -q 'requires at least one shader input' "$TMP/c06z0.err" \
   && grep -q 'requires at least one shader input' "$TMP/c06z0-nod.err"; then
  pass "C06z0 zero-shader invocation fails closed (with and without --depfile)"
else
  fail "C06z0 zero-shader invocation fails closed (with and without --depfile)" "exit=$rc/$rc_nod err=$(cat "$TMP/c06z0.err" "$TMP/c06z0-nod.err" 2>/dev/null || true)"
fi

absent_tools="$TMP/absent-tools"
mkdir -p "$absent_tools"
cat > "$absent_tools/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && [ "$3" = "--find" ]; then
  case "$4" in
    metal) printf '%s\n' "$MOCK_TOOLS/metal" ;;
    metallib) printf '%s\n' "$MOCK_TOOLS/metallib" ;;
    *) exit 1 ;;
  esac
  exit 0
fi
exit 1
EOF
cat > "$absent_tools/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "error: MetalToolchain not installed" >&2
  exit 1
fi
echo "error: MetalToolchain not installed" >&2
exit 1
EOF
cp "$mock_tools/metallib" "$absent_tools/metallib"
chmod 755 "$absent_tools/xcrun" "$absent_tools/metal" "$absent_tools/metallib"
out_dir="$TMP/c06z1/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$absent_tools:/usr/bin:/bin" MOCK_TOOLS="$absent_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" >"$TMP/c06z1.out" 2>"$TMP/c06z1.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q 'INCOMPLETE' "$TMP/c06z1.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["toolchain"]["metal_version"] == "absent", r["toolchain"]
assert r["toolchain"]["metal_toolchain"] == "absent", r["toolchain"]
e = r["evidence"][0]
assert e["status"] == "unverified", e
PY
then
  pass "C06z1 failed probe with empty --version goes through absent path"
else
  fail "C06z1 failed probe with empty --version goes through absent path" \
       "exit=$rc err=$(cat "$TMP/c06z1.err" 2>/dev/null || true)"
fi

out1="$TMP/c06aa/out1"
out2="$TMP/c06aa/out2"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out1" "$TMP/src/good.metal" >"$TMP/c06aa1.out" 2>"$TMP/c06aa1.err" || rc=$?
rc2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VERSION=" v2" \
  /bin/bash "$PRECOMPILE" "$out2" "$TMP/src/good.metal" >"$TMP/c06aa2.out" 2>"$TMP/c06aa2.err" || rc2=$?
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && python3 - "$out1/precompiled_metallibs.receipt.json" "$out2/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
e1 = r1["evidence"][0]
e2 = r2["evidence"][0]
assert r1["toolchain"]["metal_version"] == "Apple metal version 32023.1 (mock)"
assert r2["toolchain"]["metal_version"] == "Apple metal version 32023.1 (mock v2)"
assert e1["source_sha256"] == e2["source_sha256"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
PY
then
  pass "C06aa compiler version change alters content key"
else
  fail "C06aa compiler version change alters content key" "exit=$rc/$rc2 err=$(cat "$TMP/c06aa1.err" "$TMP/c06aa2.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4ab"
printf '#define HDR "x.h"\n#include HDR\nkernel void k() {}\n' > "$TMP/src4ab/macro.metal"
out_dir="$TMP/c06ab/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4ab/macro.metal" 2>"$TMP/c06ab.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'unparsable #include' "$TMP/c06ab.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06ab macro #include fails closed"
else
  fail "C06ab macro #include fails closed" "exit=$rc err=$(cat "$TMP/c06ab.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4ac"
cat > "$TMP/src4ac/digit.metal" <<'EOF'
constant int n = 1'000;
#include <metal_tensor>
kernel void k() {}
EOF
out_dir="$TMP/c06ac/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4ac/digit.metal" 2>"$TMP/c06ac.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q "unverified: .*digit.metal (Metal 4 SDK" "$TMP/c06ac.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))["evidence"][0]
assert e["status"] == "unverified" and "Metal 4" in e["reason"], e
PY
then
  pass "C06ac digit separator before Metal 4 include"
else
  fail "C06ac digit separator before Metal 4 include" "exit=$rc err=$(cat "$TMP/c06ac.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4ad"
cat > "$TMP/src4ad/prefix_char.metal" <<'EOF'
constant int a = u8'/*';
constant int b = L'/*';
#include <metal_tensor>
kernel void k() {}
EOF
out_dir="$TMP/c06ad/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4ad/prefix_char.metal" 2>"$TMP/c06ad.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -q "unverified: .*prefix_char.metal (Metal 4 SDK" "$TMP/c06ad.err"; then
  pass "C06ad u8'/*' char literal does not hide following #include"
else
  fail "C06ad u8'/*' char literal does not hide following #include" "exit=$rc err=$(cat "$TMP/c06ad.err" 2>/dev/null || true)"
fi

# Real zig build DepTokenizer round-trip tests on paths with #, $, and spaces.
dep_mock="$TMP/dep-mock"
mkdir -p "$dep_mock"
cp "$mock_tools/xcrun" "$mock_tools/metallib" "$dep_mock/"
cat > "$dep_mock/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Apple metal version 32023.1 (mock)"
  exit 0
fi
out=""; src=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I|-MF) shift 2 ;;
    -std=metal4*) shift ;;
    *) shift ;;
  esac
done
case "$src" in
  *probe*) ;;
  *) [ -n "${MOCK_LOG:-}" ] && printf 'metal %s\n' "$src" >> "$MOCK_LOG" ;;
esac
[ -n "$out" ] || exit 1
printf 'air\n' > "$out"
exit 0
EOF
chmod 755 "$dep_mock/xcrun" "$dep_mock/metal" "$dep_mock/metallib"

run_zig_dep_case() {
  local label="$1" shader_rel="$2" hdr_rel="$3" cache_dir="$4"
  local proj="$TMP/zdep-$label"
  local log="$TMP/zdep-$label.log"
  mkdir -p "$proj/scripts" "$proj/$(dirname "$shader_rel")" "$proj/$(dirname "$hdr_rel")"
  cp "$PRECOMPILE" "$proj/scripts/precompile_metallibs.sh"
  chmod 755 "$proj/scripts/precompile_metallibs.sh"
  local inc_rel="${hdr_rel#src/}"
  printf '#include "%s"\nkernel void k() {}\n' "$inc_rel" > "$proj/$shader_rel"
  printf '// v1\n' > "$proj/$hdr_rel"
  cat > "$proj/build.zig" <<ZIG
const std = @import("std");
pub fn build(b: *std.Build) void {
    const cmd = b.addSystemCommand(&.{"bash"});
    cmd.setName("precompile-metallibs");
    cmd.addFileArg(b.path("scripts/precompile_metallibs.sh"));
    _ = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
    cmd.addArg("--depfile");
    _ = cmd.addDepFileOutputArg("precompiled_metallibs.d");
    cmd.addArg("--shader");
    cmd.addFileArg2(b.path("${shader_rel}"), .{ .suffix = ":precise" });
    const step = b.step("precompile-only", "depfile roundtrip");
    step.dependOn(&cmd.step);
}
ZIG
  local rc1=0 rc2=0 rc3=0 n1=0 n2=0 n3=0
  (cd "$proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" MOCK_LOG="$log" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-1.out" 2>&1) || rc1=$?
  [ -f "$log" ] && n1="$(wc -l < "$log" | tr -d ' ')"
  printf '// v2\n' > "$proj/$hdr_rel"
  (cd "$proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" MOCK_LOG="$log" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-2.out" 2>&1) || rc2=$?
  [ -f "$log" ] && n2="$(wc -l < "$log" | tr -d ' ')"
  (cd "$proj" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" MOCK_LOG="$log" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-3.out" 2>&1) || rc3=$?
  [ -f "$log" ] && n3="$(wc -l < "$log" | tr -d ' ')"
  if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ] && [ "$n1" -eq 1 ] && [ "$n2" -eq 2 ] && [ "$n3" -eq 2 ]; then
    pass "C06ae-$label real zig build depfile round-trips and invalidates on header edit"
  else
    fail "C06ae-$label real zig build depfile round-trips and invalidates on header edit" \
      "rc=$rc1/$rc2/$rc3 runs=$n1/$n2/$n3 out1=$(cat "$TMP/zdep-$label-1.out" 2>/dev/null) out2=$(cat "$TMP/zdep-$label-2.out" 2>/dev/null)"
  fi
}

run_zig_dep_case "hash" "src/s#1.metal" "src/h#d/hdr#1.h" "$TMP/cache#dir"
run_zig_dep_case "dollar" "src/s\$1.metal" "src/d\$sub/h\$1.h" "$TMP/cache\$dir2"
run_zig_dep_case "space" "src/my shader.metal" "src/my dir/my hdr.h" "$TMP/cache space"

# Unrepresentable depfile paths fail closed with a clear error naming the path.
mkdir -p "$TMP/bad-bs"
printf 'kernel void k() {}\n' > "$TMP/bad-bs/bad\\shader.metal"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06af-bs/out" --depfile "$TMP/c06af-bs/deps.d" --shader "$TMP/bad-bs/bad\\shader.metal:precise" \
  2>"$TMP/c06af-bs.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$TMP/c06af-bs.err" \
   && grep -Fq 'bad\shader.metal' "$TMP/c06af-bs.err" && [ ! -f "$TMP/c06af-bs/deps.d" ]; then
  pass "C06af1 backslash prerequisite path fails closed naming path"
else
  fail "C06af1 backslash prerequisite path fails closed naming path" "exit=$rc err=$(cat "$TMP/c06af-bs.err" 2>/dev/null || true)"
fi

rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06af:colon/out" --depfile "$TMP/c06af-colon.d" --shader "$TMP/src/good.metal:precise" \
  2>"$TMP/c06af-colon.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$TMP/c06af-colon.err" \
   && grep -Fq 'c06af:colon' "$TMP/c06af-colon.err" && [ ! -f "$TMP/c06af-colon.d" ]; then
  pass "C06af2 colon target path fails closed naming path"
else
  fail "C06af2 colon target path fails closed naming path" "exit=$rc err=$(cat "$TMP/c06af-colon.err" 2>/dev/null || true)"
fi

# Compiler -MMD -MF header discovery merges into both depfile and receipt.
md_mock="$TMP/md-mock"
mkdir -p "$md_mock" "$TMP/src4ag"
cp "$mock_tools/xcrun" "$mock_tools/metallib" "$md_mock/"
printf '// discovered via -MMD\n' > "$TMP/src4ag/md_extra.h"
printf 'kernel void k() {}\n' > "$TMP/src4ag/md_shader.metal"
cat > "$md_mock/metal" <<EOF
#!/bin/sh
if [ "\$1" = "--version" ]; then
  echo "Apple metal version 32023.1 (mock-md)"
  exit 0
fi
out=""; src=""; mf=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    -c) src="\$2"; shift 2 ;;
    -MF) mf="\$2"; shift 2 ;;
    -I) shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] || exit 1
printf 'air\n' > "\$out"
if [ -n "\$mf" ]; then
  case "\$src" in
    *probe*) printf '%s: %s\n' "\$out" "\$src" > "\$mf" ;;
    *) printf '%s: %s %s\n' "\$out" "\$src" "$TMP/src4ag/md_extra.h" > "\$mf" ;;
  esac
fi
exit 0
EOF
chmod 755 "$md_mock/xcrun" "$md_mock/metal" "$md_mock/metallib"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$md_mock:/usr/bin:/bin" MOCK_TOOLS="$md_mock" \
  /bin/bash "$PRECOMPILE" "$TMP/c06ag/out" --depfile "$TMP/c06ag/deps.d" --shader "$TMP/src4ag/md_shader.metal:precise" \
  2>"$TMP/c06ag.err" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq 'md_extra.h' "$TMP/c06ag/deps.d" \
   && python3 - "$TMP/c06ag/out/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
incs = [i["path"] for i in doc["evidence"][0]["includes"]]
assert any(p.endswith("md_extra.h") for p in incs), incs
PY
then
  pass "C06ag metal -MMD -MF headers merge into depfile and receipt"
else
  fail "C06ag metal -MMD -MF headers merge into depfile and receipt" "exit=$rc err=$(cat "$TMP/c06ag.err" 2>/dev/null || true)"
fi

c18_tools="$TMP/c18-tools"
mkdir -p "$c18_tools"

cat > "$c18_tools/nvidia-smi" <<'EOF'
#!/bin/sh
echo 'NVIDIA GeForce RTX 3090, 8.6'
EOF

cat > "$c18_tools/qpk" <<'EOF'
#!/bin/sh
echo 'threads=32'
for entry in qs_rms_norm_f32 qs_rms_norm_bf16; do
  echo "$entry width=31 threads=32"
  echo "$entry width=129 threads=64"
  echo "$entry width=513 threads=128"
  echo "$entry width=2049 threads=256"
done
EOF

cat > "$c18_tools/zig" <<'EOF'
#!/bin/sh
[ -n "${MOCK_LOG:-}" ] && echo "zig $*" >> "$MOCK_LOG"
emit=""
for arg in "$@"; do
  case "$arg" in
    -femit-bin=*) emit="${arg#-femit-bin=}" ;;
  esac
done
if [ -n "$emit" ]; then
  cat > "$emit" <<'SCRIPT'
#!/bin/sh
echo 'threads=256'
echo 'qs_rms_norm_f32 width=129 threads=256'
echo 'qs_rms_norm_bf16 width=129 threads=256'
SCRIPT
  chmod +x "$emit"
fi
exit 0
EOF
chmod 755 "$c18_tools/nvidia-smi" "$c18_tools/qpk" "$c18_tools/zig"

log_a="$TMP/c18a.log"
if out=$(env -u MLX_C_HEADERS -u CI -u QS_REQUIRE_METAL_AOT PATH="$c18_tools:/usr/bin:/bin" \
      NVIDIA_SMI="$c18_tools/nvidia-smi" QPK="$c18_tools/qpk" MOCK_LOG="$log_a" \
      /bin/bash "$RTX" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified' && [ ! -f "$log_a" ]; then
  pass "C18a unset MLX_C_HEADERS fails closed with INCOMPLETE"
else
  fail "C18a unset MLX_C_HEADERS fails closed with INCOMPLETE" "exit=$code out=$out"
fi

log_b="$TMP/c18b.log"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT MLX_C_HEADERS="$TMP/no-such-mlx-c" PATH="$c18_tools:/usr/bin:/bin" \
      NVIDIA_SMI="$c18_tools/nvidia-smi" QPK="$c18_tools/qpk" MOCK_LOG="$log_b" \
      /bin/bash "$RTX" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified' && [ ! -f "$log_b" ]; then
  pass "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE"
else
  fail "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE" "exit=$code out=$out"
fi

echo "VL-D C gates: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
