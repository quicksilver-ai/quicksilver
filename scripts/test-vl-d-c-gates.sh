#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"
PRECOMPILE="$ROOT/scripts/precompile_metallibs.sh"
READ_DEPFILE="$ROOT/scripts/read_depfile.zig"
RTX="$ROOT/scripts/test-rtx-3090.sh"
export ZIG="${ZIG:-$(command -v zig)}"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c-gates.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

mock_tools="$TMP/mock-tools"
mkdir -p "$mock_tools"

cat > "$mock_tools/esc_clang.sh" <<'EOF'
#!/bin/sh
printf '%s' "$1" | sed -e 's/ /\\ /g' -e 's/#/\\#/g' -e 's/\$/\$\$/g'
EOF
chmod 755 "$mock_tools/esc_clang.sh"
export ESC_HELPER="$mock_tools/esc_clang.sh"

cat > "$mock_tools/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && { [ "$3" = "--find" ] || [ "$3" = "-f" ]; }; then
  case "$4" in
    metal) printf '%s\n' "$MOCK_TOOLS/metal" ;;
    metallib) printf '%s\n' "$MOCK_TOOLS/metallib" ;;
    *) exit 1 ;;
  esac
  exit 0
fi
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && [ "$3" = "--show-sdk-path" ] && [ -n "${MOCK_SDK_PATH:-}" ]; then
  printf '%s\n' "$MOCK_SDK_PATH"
  exit 0
fi
exit 1
EOF

cat > "$mock_tools/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  v="${MOCK_METAL_VER:-32023.921}"
  p="${MOCK_METAL_PATCH:-6}"
  echo "Apple metal version ${v} (metalfe-${v}.${p})"
  exit 0
fi
out=""; src=""; std=""; mf=""; mmd=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I) shift 2 ;;
    -MF) mf="$2"; shift 2 ;;
    -MMD) mmd=1; shift ;;
    -std=metal4*) std="$1"; shift ;;
    *) shift ;;
  esac
done
if [ -n "${MOCK_NO_MMD:-}" ] && [ "$mmd" -eq 1 ]; then
  echo "error: unsupported option '-MMD'" >&2
  exit 1
fi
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
if [ -n "$mf" ]; then
  case "$src" in
    *probe*) printf '%s: %s\n' "$out" "$src" > "$mf" ;;
    *)
      if [ -n "${MOCK_RAW_DEPFILE:-}" ]; then
        printf '%b' "$MOCK_RAW_DEPFILE" > "$mf"
      else
        line="$("$MOCK_TOOLS/esc_clang.sh" "$out"): $("$MOCK_TOOLS/esc_clang.sh" "$src")"
        if [ -n "${MOCK_EXTRA_DEP:-}" ]; then
          line="$line $("$MOCK_TOOLS/esc_clang.sh" "$MOCK_EXTRA_DEP")"
        fi
        if [ -n "${MOCK_EXTRA_DEP2:-}" ]; then
          line="$line $("$MOCK_TOOLS/esc_clang.sh" "$MOCK_EXTRA_DEP2")"
        fi
        printf '%s\n' "$line" > "$mf"
      fi
      ;;
  esac
fi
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
for sib in metal-readobj metal-nm metal-objcopy; do
  cat > "$mock_tools/$sib" <<EOF
#!/bin/sh
if [ "\$1" = "--version" ]; then
  override=""
  case "$sib" in
    metal-readobj) override="\${MOCK_READOBJ_VER:-}" ;;
    metal-nm) override="\${MOCK_NM_VER:-}" ;;
    metal-objcopy) override="\${MOCK_OBJCOPY_VER:-}" ;;
  esac
  if [ -n "\$override" ]; then
    echo "Apple LLVM version \$override"
  else
    echo "Apple LLVM version \${MOCK_METAL_VER:-32023.921}.\${MOCK_METAL_PATCH:-6}"
  fi
  exit 0
fi
exit 0
EOF
  chmod 755 "$mock_tools/$sib"
done
chmod 755 "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib"

mkdir -p "$TMP/src"
printf 'kernel void good() {}\n' > "$TMP/src/good.metal"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/src/broken.metal"

min_bin="$TMP/min-bin"
mkdir -p "$min_bin"
for cmd in bash uname mkdir rm cat mv mktemp head sed awk basename dirname touch shasum cp grep; do
  p="$(command -v "$cmd" || true)"
  if [ -n "$p" ]; then
    ln -s "$p" "$min_bin/$cmd"
  fi
done

out_dir="$TMP/c06a/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" --shader "$TMP/src/broken.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'broken.metal' <<< "$out" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06a broken shader fails precompile"
else
  fail "C06a broken shader fails precompile" "exit=$code stderr/stdout=$out"
fi

out_dir="$TMP/c06b-ci/out"
if out=$(env -u QS_REQUIRE_METAL_AOT CI=true PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'INCOMPLETE' <<< "$out" \
   && grep -q 'unverified' <<< "$out"; then
  pass "C06b missing toolchain fails closed under CI=true"
else
  fail "C06b missing toolchain fails closed under CI=true" "exit=$code out=$out"
fi

out_dir="$TMP/c06c-require/out"
if out=$(env -u CI QS_REQUIRE_METAL_AOT=1 PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'INCOMPLETE' <<< "$out" \
   && grep -q 'unverified' <<< "$out"; then
  pass "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1"
else
  fail "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1" "exit=$code out=$out"
fi

out_dir="$TMP/c06d-local/out"
stdout_f="$TMP/c06d-local/stdout"
stderr_f="$TMP/c06d-local/stderr"
mkdir -p "$TMP/c06d-local"
if env -u CI -u QS_REQUIRE_METAL_AOT PATH="$min_bin" \
   /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" >"$stdout_f" 2>"$stderr_f"; then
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
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" --shader "$TMP/src/missing.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'missing.metal' <<< "$out" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06e missing shader input fails precompile"
else
  fail "C06e missing shader input fails precompile" "exit=$code out=$out"
fi

mkdir -p "$TMP/src4"
printf 'kernel void nax() {}\n' > "$TMP/src4/qs_nax_ops.metal"
printf 'kernel void good() {}\n' > "$TMP/src4/good.metal"
out_dir="$TMP/c06f/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" \
    --shader "$TMP/src4/good.metal:precise:metal3.2" \
    --shader "$TMP/src4/qs_nax_ops.metal:precise:metal4" \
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
  pass "C06f declared metal4 shader without Metal 4 SDK is unverified (no fallback)"
else
  fail "C06f declared metal4 shader without Metal 4 SDK is unverified (no fallback)" \
       "exit=$rc err=$(cat "$TMP/c06f.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4-noheur"
printf '#include <metal_tensor>\nkernel void declared_32() {}\n' > "$TMP/src4-noheur/declared_32.metal"
out_dir="$TMP/c06f2/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4-noheur/declared_32.metal:precise:metal3.2" \
  >"$TMP/c06f2.out" 2>"$TMP/c06f2.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))["evidence"][0]
assert e["status"] == "compiled", e
assert "-std=metal3.2" in e["flags"] and "-std=metal4" not in e["flags"], e
PY
then
  pass "C06f2 declared metal3.2 is not reclassified by source text (no heuristic)"
else
  fail "C06f2 declared metal3.2 is not reclassified by source text (no heuristic)" \
       "exit=$rc err=$(cat "$TMP/c06f2.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4b/broken" "$TMP/src4b/good"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/src4b/broken/qs_nax_ops.metal"
printf 'kernel void good4() {}\n' > "$TMP/src4b/good/qs_mlx_nax_qmm.metal"
out_dir="$TMP/c06g/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT MOCK_METAL4=1 PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" \
    --shader "$TMP/src4b/broken/qs_nax_ops.metal:precise:metal4" \
    --shader "$TMP/src4b/good/qs_mlx_nax_qmm.metal:precise:metal4" \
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
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'INCOMPLETE' <<< "$out"; then
  pass "C06h CI=1 fails closed without Metal toolchain"
else
  fail "C06h CI=1 fails closed without Metal toolchain" "exit=$code out=$out"
fi

out_dir="$TMP/c06i/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06i.out" 2>"$TMP/c06i.err" || rc=$?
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
assert r["toolchain"]["metal_version"] == "32023.921.6", r["toolchain"]
material = e["flags"].encode() + b"\0" + r["toolchain"]["metal_version"].encode() + b"\0" + e["source_path"].encode() + b"\0" + open(sys.argv[3], "rb").read() + b"\0"
assert e["content_sha256"] == hashlib.sha256(material).hexdigest(), (e, material)
assert len(e["artifact_sha256"]) == 64, e
assert r["summary"] == {"compiled": 1, "unverified": 0}, r
assert '"good.metal"' in open(sys.argv[2]).read()
PY
then
  pass "C06i all expected shaders compiled yields evidence receipt with no verdict fields"
else
  fail "C06i all expected shaders compiled yields evidence receipt with no verdict fields" \
       "exit=$rc err=$(cat "$TMP/c06i.err" 2>/dev/null || true)"
fi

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
        /bin/bash "$PRECOMPILE" "$out_dir" --shader "$first:precise:metal3.2" --shader "$second:precise:metal3.2" 2>&1); then
    code=0
  else
    code=$?
  fi
  if [ "$code" -ne 0 ] && grep -q 'duplicate precompile inputs refused' <<< "$out" \
     && grep -q 'basename' <<< "$out" \
     && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
    pass "C06j-$order duplicate basename refused before compile (order $order)"
  else
    fail "C06j-$order duplicate basename refused before compile (order $order)" "exit=$code out=$out"
  fi
done

mkdir -p "$TMP/dup-same"
printf 'kernel void same() {}\n' > "$TMP/dup-same/one.metal"
printf 'kernel void same() {}\n' > "$TMP/dup-same/two.metal"
out_dir="$TMP/c06k/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/dup-same/one.metal:precise:metal3.2" --shader "$TMP/dup-same/two.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'duplicate precompile inputs refused' <<< "$out" \
   && grep -q 'source sha256' <<< "$out" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06k duplicate content hash refused before compile"
else
  fail "C06k duplicate content hash refused before compile" "exit=$code out=$out"
fi

out_dir="$TMP/c06l/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/dup-a/qs_ops.metal:precise:metal3.2" --shader "$TMP/dup-a/./qs_ops.metal:precise:metal3.2" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && grep -q 'duplicate precompile inputs refused' <<< "$out" \
   && grep -q 'canonical path' <<< "$out" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06l duplicate canonical path refused before compile"
else
  fail "C06l duplicate canonical path refused before compile" "exit=$code out=$out"
fi

out_dir="$TMP/c06mmd/out"
dep="$TMP/c06mmd/deps.d"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT MOCK_NO_MMD=1 PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --depfile "$dep" --shader "$TMP/src/good.metal:precise:metal3.2" \
  2>"$TMP/c06mmd.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'does not support -MMD -MF' "$TMP/c06mmd.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ] && [ ! -f "$dep" ]; then
  pass "C06mmd metal without -MMD -MF fails closed"
else
  fail "C06mmd metal without -MMD -MF fails closed" "exit=$rc err=$(cat "$TMP/c06mmd.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4g"
printf 'kernel void k() {}\n' > "$TMP/src4g/any_name.metal"
printf 'kernel void k2() {}\n' > "$TMP/src4g/qs_ops.metal"
out_dir="$TMP/c06q/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4g/any_name.metal:fast,precise:metal3.2" --shader "$TMP/src4g/qs_ops.metal:precise:metal3.2" \
  >"$TMP/c06q.out" 2>"$TMP/c06q.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
by = {}
for e in r["evidence"]:
    by.setdefault(e["source_path"].rsplit("/", 1)[-1], []).append(e["mode"])
assert sorted(by["any_name.metal"]) == ["fast", "precise"], by
assert by["qs_ops.metal"] == ["precise"], by
assert r["summary"] == {"compiled": 3, "unverified": 0}, r
PY
then
  pass "C06q explicit --shader path:modes:std from build record respected"
else
  fail "C06q explicit --shader path:modes:std from build record respected" \
       "exit=$rc err=$(cat "$TMP/c06q.err" 2>/dev/null || true)"
fi

out_dir="$TMP/c06r/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4g/any_name.metal:bogus:metal3.2" 2>"$TMP/c06r.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'unknown shader mode' "$TMP/c06r.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06r unknown shader mode refused"
else
  fail "C06r unknown shader mode refused" "exit=$rc err=$(cat "$TMP/c06r.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4h"
printf 'kernel void k() {}\n' > "$TMP/src4h/q\"x\\y.metal"
out_dir="$TMP/c06s/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4h/q\"x\\y.metal:precise:metal3.2" >"$TMP/c06s.out" 2>"$TMP/c06s.err" || rc=$?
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

mkdir -p "$TMP/src4x"
printf 'kernel void k() {}\n' > "$TMP/src4x/fast"
printf 'kernel void k() {}\n' > "$TMP/src4x/fast.metal"

rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06x0/out" "$TMP/src4x/fast.metal" 2>"$TMP/c06x0.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'must be --shader <path>:<modes>:<std>' "$TMP/c06x0.err"; then
  pass "C06x0 bare shader path refused"
else
  fail "C06x0 bare shader path refused" "exit=$rc err=$(cat "$TMP/c06x0.err" 2>/dev/null || true)"
fi

rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06x1/out" --shader "$TMP/src4x/fast.metal:precise" 2>"$TMP/c06x1.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'missing :<modes>:<std>' "$TMP/c06x1.err"; then
  pass "C06x1 --shader missing :std refused"
else
  fail "C06x1 --shader missing :std refused" "exit=$rc err=$(cat "$TMP/c06x1.err" 2>/dev/null || true)"
fi

rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06x2/out" --shader "$TMP/src4x/fast.metal:precise:metal2.0" 2>"$TMP/c06x2.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'unknown shader standard' "$TMP/c06x2.err"; then
  pass "C06x2 --shader unknown :std refused"
else
  fail "C06x2 --shader unknown :std refused" "exit=$rc err=$(cat "$TMP/c06x2.err" 2>/dev/null || true)"
fi

rc=0
(cd "$TMP/src4x" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06x3/out" --shader fast 2>"$TMP/c06x3.err") || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'missing :<modes>:<std>' "$TMP/c06x3.err"; then
  pass "C06x3 --shader spec missing colons refused"
else
  fail "C06x3 --shader spec missing colons refused" "exit=$rc err=$(cat "$TMP/c06x3.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/c06y-cwd/fast" "$TMP/c06y-cwd/precise"
for bad in "fast," ",fast" "fast,,precise" "*" "fast,precise,"; do
  out_dir="$TMP/c06y-$bad/out"
  rc=0
  (cd "$TMP/c06y-cwd" && env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src4x/fast.metal:$bad:metal3.2" 2>"$TMP/c06y.err") || rc=$?
  if [ "$rc" -ne 0 ] && grep -qE 'empty mode token|unknown shader mode' "$TMP/c06y.err" \
     && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
    pass "C06y mode list '$bad' refused"
  else
    fail "C06y mode list '$bad' refused" "exit=$rc err=$(cat "$TMP/c06y.err" 2>/dev/null || true)"
  fi
done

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
cp "$mock_tools/xcrun" "$mock_tools/metallib" "$absent_tools/"
cat > "$absent_tools/metal" <<'EOF'
#!/bin/sh
echo "error: MetalToolchain not installed" >&2
exit 1
EOF
chmod 755 "$absent_tools/xcrun" "$absent_tools/metal" "$absent_tools/metallib"
out_dir="$TMP/c06z1/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$absent_tools:/usr/bin:/bin" MOCK_TOOLS="$absent_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06z1.out" 2>"$TMP/c06z1.err" || rc=$?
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
  /bin/bash "$PRECOMPILE" "$out1" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06aa1.out" 2>"$TMP/c06aa1.err" || rc=$?
rc2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.922" \
  /bin/bash "$PRECOMPILE" "$out2" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06aa2.out" 2>"$TMP/c06aa2.err" || rc2=$?
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] \
   && python3 - "$out1/precompiled_metallibs.receipt.json" "$out2/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
e1 = r1["evidence"][0]
e2 = r2["evidence"][0]
assert r1["toolchain"]["metal_version"] == "32023.921.6", r1["toolchain"]
assert r2["toolchain"]["metal_version"] == "32023.922.6", r2["toolchain"]
assert e1["source_sha256"] == e2["source_sha256"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
PY
then
  pass "C06aa compiler version change alters content key"
else
  fail "C06aa compiler version change alters content key" "exit=$rc/$rc2 err=$(cat "$TMP/c06aa1.err" "$TMP/c06aa2.err" 2>/dev/null || true)"
fi

out_p1="$TMP/c06aa2/out1"
out_p2="$TMP/c06aa2/out2"
rc_p1=0; rc_p2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="6" \
  /bin/bash "$PRECOMPILE" "$out_p1" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06aa2-1.out" 2>"$TMP/c06aa2-1.err" || rc_p1=$?
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="7" \
  /bin/bash "$PRECOMPILE" "$out_p2" --shader "$TMP/src/good.metal:precise:metal3.2" >"$TMP/c06aa2-2.out" 2>"$TMP/c06aa2-2.err" || rc_p2=$?
if [ "$rc_p1" -eq 0 ] && [ "$rc_p2" -eq 0 ] \
   && python3 - "$out_p1/precompiled_metallibs.receipt.json" "$out_p2/precompiled_metallibs.receipt.json" <<'PY'
import json, sys
r1 = json.load(open(sys.argv[1]))
r2 = json.load(open(sys.argv[2]))
e1 = r1["evidence"][0]
e2 = r2["evidence"][0]
assert r1["toolchain"]["metal_version"] == "32023.921.6", r1["toolchain"]
assert r2["toolchain"]["metal_version"] == "32023.921.7", r2["toolchain"]
assert e1["source_sha256"] == e2["source_sha256"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
PY
then
  pass "C06aa2 patch-level compiler version change (32023.921.6 vs 32023.921.7) alters receipt and content key"
else
  fail "C06aa2 patch-level compiler version change" "exit=$rc_p1/$rc_p2 err=$(cat "$TMP/c06aa2-1.err" "$TMP/c06aa2-2.err" 2>/dev/null || true)"
fi

dep_mock="$TMP/dep-mock"
mkdir -p "$dep_mock"
cp "$mock_tools/xcrun" "$mock_tools/metallib" "$mock_tools/metal-readobj" "$mock_tools/metal-nm" "$mock_tools/metal-objcopy" "$dep_mock/"
cat > "$dep_mock/metal" <<'EOF'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Apple metal version 32023.921 (metalfe-32023.921.6)"
  exit 0
fi
out=""; src=""; mf=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -MF) mf="$2"; shift 2 ;;
    -I) shift 2 ;;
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
if [ -n "$mf" ]; then
  case "$src" in
    *probe*) printf '%s: %s\n' "$("$ESC_HELPER" "$out")" "$("$ESC_HELPER" "$src")" > "$mf" ;;
    *)
      [ -n "${MOCK_SLEEP:-}" ] && sleep "$MOCK_SLEEP"
      if [ -n "${MOCK_HDR:-}" ]; then
        printf '%s: %s %s\n' "$("$ESC_HELPER" "$out")" "$("$ESC_HELPER" "$src")" "$("$ESC_HELPER" "$MOCK_HDR")" > "$mf"
      else
        printf '%s: %s\n' "$("$ESC_HELPER" "$out")" "$("$ESC_HELPER" "$src")" > "$mf"
      fi
      ;;
  esac
fi
exit 0
EOF
chmod 755 "$dep_mock/xcrun" "$dep_mock/metal" "$dep_mock/metallib"

run_zig_dep_case() {
  local label="$1" shader_rel="$2" hdr_rel="$3" cache_dir="$4" expect_refusal="${5:-0}"
  local proj="$TMP/zdep-$label"
  local log="$TMP/zdep-$label.log"
  mkdir -p "$proj/scripts/ci" "$proj/$(dirname "$shader_rel")" "$proj/$(dirname "$hdr_rel")"
  cp "$PRECOMPILE" "$proj/scripts/precompile_metallibs.sh"
  cp "$READ_DEPFILE" "$proj/scripts/read_depfile.zig"
  cp "$ROOT/scripts/ci/fetch-pinned.sh" "$ROOT/scripts/ci/pins.tsv" "$proj/scripts/ci/"
  chmod 755 "$proj/scripts/precompile_metallibs.sh" "$proj/scripts/ci/fetch-pinned.sh"
  printf 'kernel void k() {}\n' > "$proj/$shader_rel"
  printf '// v1\n' > "$proj/$hdr_rel"
  cat > "$proj/build.zig" <<ZIG
const std = @import("std");
pub fn build(b: *std.Build) void {
    const cmd = b.addSystemCommand(&.{"bash"});
    cmd.setName("precompile-metallibs");
    cmd.setEnvironmentVariable("ZIG", b.graph.zig_exe);
    cmd.addFileArg(b.path("scripts/precompile_metallibs.sh"));
    _ = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
    cmd.addArg("--depfile");
    _ = cmd.addDepFileOutputArg("precompiled_metallibs.d");
    cmd.addArg("--shader");
    cmd.addFileArg2(b.path("${shader_rel}"), .{ .suffix = ":precise:metal3.2" });
    const step = b.step("precompile-only", "depfile roundtrip");
    step.dependOn(&cmd.step);
}
ZIG
  local rc1=0 rc2=0 rc3=0 n1=0 n2=0 n3=0
  (cd "$proj" && env -u ZIG -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" ESC_HELPER="$mock_tools/esc_clang.sh" MOCK_LOG="$log" MOCK_HDR="$proj/$hdr_rel" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-1.out" 2>&1) || rc1=$?
  if [ "$expect_refusal" -eq 1 ]; then
    if [ "$rc1" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$TMP/zdep-$label-1.out"; then
      pass "C06ae-$label real zig build refuses unrepresentable DepTokenizer path"
    else
      fail "C06ae-$label real zig build refuses unrepresentable DepTokenizer path" \
        "rc=$rc1 out=$(cat "$TMP/zdep-$label-1.out" 2>/dev/null)"
    fi
    return
  fi
  [ -f "$log" ] && n1="$(wc -l < "$log" | tr -d ' ')"
  printf '// v2\n' > "$proj/$hdr_rel"
  (cd "$proj" && env -u ZIG -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" ESC_HELPER="$mock_tools/esc_clang.sh" MOCK_LOG="$log" MOCK_HDR="$proj/$hdr_rel" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-2.out" 2>&1) || rc2=$?
  [ -f "$log" ] && n2="$(wc -l < "$log" | tr -d ' ')"
  (cd "$proj" && env -u ZIG -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:$PATH" MOCK_TOOLS="$dep_mock" ESC_HELPER="$mock_tools/esc_clang.sh" MOCK_LOG="$log" MOCK_HDR="$proj/$hdr_rel" \
    zig build precompile-only --cache-dir "$cache_dir" >"$TMP/zdep-$label-3.out" 2>&1) || rc3=$?
  [ -f "$log" ] && n3="$(wc -l < "$log" | tr -d ' ')"
  if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ] && [ "$n1" -eq 1 ] && [ "$n2" -eq 2 ] && [ "$n3" -eq 2 ]; then
    pass "C06ae-$label real zig build depfile round-trips and invalidates on header edit"
  else
    fail "C06ae-$label real zig build depfile round-trips and invalidates on header edit" \
      "rc=$rc1/$rc2/$rc3 runs=$n1/$n2/$n3 out1=$(cat "$TMP/zdep-$label-1.out" 2>/dev/null) out2=$(cat "$TMP/zdep-$label-2.out" 2>/dev/null)"
  fi
}

run_zig_dep_case "hash" "src/s#1.metal" "src/h#d/hdr#1.h" "$TMP/cache#dir" 1
run_zig_dep_case "dollar" "src/s\$1.metal" "src/d\$sub/h\$1.h" "$TMP/cache\$dir2" 1
run_zig_dep_case "space" "src/my shader.metal" "src/my dir/my hdr.h" "$TMP/cache space" 0

mkdir -p "$TMP/bad-bs"
printf 'kernel void k() {}\n' > "$TMP/bad-bs/bad\\shader.metal"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06af-bs/out" --depfile "$TMP/c06af-bs/deps.d" --shader "$TMP/bad-bs/bad\\shader.metal:precise:metal3.2" \
  2>"$TMP/c06af-bs.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$TMP/c06af-bs.err" \
   && grep -Fq 'bad\shader.metal' "$TMP/c06af-bs.err" && [ ! -f "$TMP/c06af-bs/deps.d" ]; then
  pass "C06af1 backslash prerequisite path fails closed naming path"
else
  fail "C06af1 backslash prerequisite path fails closed naming path" "exit=$rc err=$(cat "$TMP/c06af-bs.err" 2>/dev/null || true)"
fi

rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06af:colon/out" --depfile "$TMP/c06af-colon.d" --shader "$TMP/src/good.metal:precise:metal3.2" \
  2>"$TMP/c06af-colon.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$TMP/c06af-colon.err" \
   && grep -Fq 'c06af:colon' "$TMP/c06af-colon.err" && [ ! -f "$TMP/c06af-colon.d" ]; then
  pass "C06af2 colon target path fails closed naming path"
else
  fail "C06af2 colon target path fails closed naming path" "exit=$rc err=$(cat "$TMP/c06af-colon.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4ag"
printf '// extra v1\n' > "$TMP/src4ag/md_extra.h"
printf 'kernel void k() {}\n' > "$TMP/src4ag/md_shader.metal"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_EXTRA_DEP="$TMP/src4ag/md_extra.h" \
  /bin/bash "$PRECOMPILE" "$TMP/c06ag/out1" --depfile "$TMP/c06ag/deps1.d" --shader "$TMP/src4ag/md_shader.metal:precise:metal3.2" \
  2>"$TMP/c06ag1.err" || rc=$?
printf '// extra v2\n' > "$TMP/src4ag/md_extra.h"
rc2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_EXTRA_DEP="$TMP/src4ag/md_extra.h" \
  /bin/bash "$PRECOMPILE" "$TMP/c06ag/out2" --depfile "$TMP/c06ag/deps2.d" --shader "$TMP/src4ag/md_shader.metal:precise:metal3.2" \
  2>"$TMP/c06ag2.err" || rc2=$?
if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ] && grep -Fq 'md_extra.h' "$TMP/c06ag/deps1.d" \
   && python3 - "$TMP/c06ag/out1" "$TMP/c06ag/out2" "$TMP/src4ag/md_extra.h" <<'PY'
import json, os, sys
r1 = json.load(open(os.path.join(sys.argv[1], "precompiled_metallibs.receipt.json")))
r2 = json.load(open(os.path.join(sys.argv[2], "precompiled_metallibs.receipt.json")))
e1, e2 = r1["evidence"][0], r2["evidence"][0]
assert any(p["path"] == os.path.realpath(sys.argv[3]) for p in e1["includes"]), e1["includes"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
assert os.path.isfile(os.path.join(sys.argv[1], e1["key"] + ".metallib"))
assert os.path.isfile(os.path.join(sys.argv[2], e2["key"] + ".metallib"))
PY
then
  pass "C06ag compiler -MMD -MF header enters depfile, receipt, content_sha256, and metallib key"
else
  fail "C06ag compiler -MMD -MF header enters depfile, receipt, content_sha256, and metallib key" \
       "exit=$rc/$rc2 err=$(cat "$TMP/c06ag1.err" "$TMP/c06ag2.err" 2>/dev/null || true)"
fi

if ! command -v xcrun >/dev/null 2>&1 || [ -z "$(xcrun -sdk macosx --find metal 2>/dev/null || true)" ]; then
  fail "C06ah real Metal compiler acceptance tests" "xcrun -sdk macosx --find metal unavailable"
else
  run_real_repro() {
    local slug="$1" label="$2" shader_name="$3" shader_body="$4"
    local dir="$TMP/real-$slug"
    mkdir -p "$dir/src"
    printf '#define HIDDEN_MARKER 1\n' > "$dir/src/hidden.h"
    printf '%s\n' "$shader_body" > "$dir/src/$shader_name"
    local rc1=0 rc2=0
    env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$dir/out1" --depfile "$dir/d1.d" \
      --shader "$dir/src/$shader_name:precise:metal3.2" >"$dir/r1.out" 2>"$dir/r1.err" || rc1=$?
    printf '#define HIDDEN_MARKER 2\n' > "$dir/src/hidden.h"
    env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$dir/out2" --depfile "$dir/d2.d" \
      --shader "$dir/src/$shader_name:precise:metal3.2" >"$dir/r2.out" 2>"$dir/r2.err" || rc2=$?
    if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] \
       && grep -Fq 'hidden.h' "$dir/d1.d" && grep -Fq 'hidden.h' "$dir/d2.d" \
       && python3 - "$dir/out1" "$dir/out2" "$dir/src/hidden.h" <<'PY'
import json, os, sys
r1 = json.load(open(os.path.join(sys.argv[1], "precompiled_metallibs.receipt.json")))
r2 = json.load(open(os.path.join(sys.argv[2], "precompiled_metallibs.receipt.json")))
e1, e2 = r1["evidence"][0], r2["evidence"][0]
hdr = os.path.realpath(sys.argv[3])
assert e1["status"] == "compiled" and e2["status"] == "compiled", (e1, e2)
assert [i["path"] for i in e1["includes"]] == [hdr], e1["includes"]
assert [i["path"] for i in e2["includes"]] == [hdr], e2["includes"]
assert e1["source_sha256"] == e2["source_sha256"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
assert e1["artifact_sha256"] != e2["artifact_sha256"], (e1, e2)
assert os.path.isfile(os.path.join(sys.argv[1], e1["key"] + ".metallib"))
assert os.path.isfile(os.path.join(sys.argv[2], e2["key"] + ".metallib"))
PY
    then
      pass "$label"
    else
      fail "$label" "exit=$rc1/$rc2 err1=$(cat "$dir/r1.err" 2>/dev/null) err2=$(cat "$dir/r2.err" 2>/dev/null)"
    fi
  }

  run_real_repro "ah1" "C06ah1 real metal #import header enters receipt, depfile, and changes key" "import_probe.metal" \
'#include <metal_stdlib>
using namespace metal;
#import "hidden.h"
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER; }'

  run_real_repro "ah2" "C06ah2 real metal raw string R\"(/*)\" before #include enters receipt, depfile, and changes key" "raw_string.metal" \
'#include <metal_stdlib>
using namespace metal;
constant auto s = R"(
this raw string has a block comment opener /* and no closer
)";
#include "hidden.h"
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER + int(s[0]); }'

  run_real_repro "ah3" "C06ah3 real metal backslash-continued string before #include enters receipt, depfile, and changes key" "cont_string.metal" \
'#include <metal_stdlib>
using namespace metal;
constant auto s = "line one \
/* opener in continued string";
#include "hidden.h"
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER + int(s[0]); }'

  run_real_repro "ah4" "C06ah4 real metal macro #include HDR enters receipt, depfile, and changes key" "macro_inc.metal" \
'#include <metal_stdlib>
using namespace metal;
#define HDR "hidden.h"
#include HDR
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER; }'

  mkdir -p "$TMP/real-missing"
  cat > "$TMP/real-missing/missing_hdr.metal" <<'EOF'
#include <metal_stdlib>
#include "absent.h"
using namespace metal;
kernel void k() {}
EOF
  rc=0
  env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$TMP/real-missing/out" --depfile "$TMP/real-missing/deps.d" \
    --shader "$TMP/real-missing/missing_hdr.metal:precise:metal3.2" 2>"$TMP/real-missing.err" || rc=$?
  if [ "$rc" -ne 0 ] && [ ! -f "$TMP/real-missing/out/precompiled_metallibs.zig" ] && [ ! -f "$TMP/real-missing/deps.d" ]; then
    pass "C06ah5 real metal missing local include fails closed with no zig or depfile"
  else
    fail "C06ah5 real metal missing local include fails closed with no zig or depfile" \
         "exit=$rc err=$(cat "$TMP/real-missing.err" 2>/dev/null || true)"
  fi

  for sub_dir in "x.sdk" "y.xctoolchain"; do
    sdir="$TMP/real-sub-$sub_dir"
    mkdir -p "$sdir/src/$sub_dir"
    printf '#define HIDDEN_MARKER 1\n' > "$sdir/src/$sub_dir/hidden.h"
    cat > "$sdir/src/sub_hdr.metal" <<EOF
#include <metal_stdlib>
using namespace metal;
#include "${sub_dir}/hidden.h"
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER; }
EOF
    rc1=0; rc2=0
    env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$sdir/out1" --depfile "$sdir/d1.d" \
      --shader "$sdir/src/sub_hdr.metal:precise:metal3.2" >"$sdir/r1.out" 2>"$sdir/r1.err" || rc1=$?
    printf '#define HIDDEN_MARKER 2\n' > "$sdir/src/$sub_dir/hidden.h"
    env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$sdir/out2" --depfile "$sdir/d2.d" \
      --shader "$sdir/src/sub_hdr.metal:precise:metal3.2" >"$sdir/r2.out" 2>"$sdir/r2.err" || rc2=$?
    if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] \
       && grep -Fq "${sub_dir}/hidden.h" "$sdir/d1.d" \
       && python3 - "$sdir/out1" "$sdir/out2" "$sdir/src/$sub_dir/hidden.h" <<'PY'
import json, os, sys
r1 = json.load(open(os.path.join(sys.argv[1], "precompiled_metallibs.receipt.json")))
r2 = json.load(open(os.path.join(sys.argv[2], "precompiled_metallibs.receipt.json")))
e1, e2 = r1["evidence"][0], r2["evidence"][0]
hdr = os.path.realpath(sys.argv[3])
assert [i["path"] for i in e1["includes"]] == [hdr], e1["includes"]
assert e1["content_sha256"] != e2["content_sha256"], (e1, e2)
assert e1["key"] != e2["key"], (e1, e2)
assert e1["artifact_sha256"] != e2["artifact_sha256"], (e1, e2)
PY
    then
      pass "C06ah6-${sub_dir} real metal repo header under ${sub_dir}/ is not dropped"
    else
      fail "C06ah6-${sub_dir} real metal repo header under ${sub_dir}/ is not dropped" \
           "exit=$rc1/$rc2 err1=$(cat "$sdir/r1.err" 2>/dev/null) err2=$(cat "$sdir/r2.err" 2>/dev/null)"
    fi
  done

  bad_idx=0
  for bad_sub in "h#dir" "h\$dir"; do
    bad_idx=$((bad_idx + 1))
    bdir="$TMP/real-bad-case-$bad_idx"
    mkdir -p "$bdir/src/$bad_sub"
    printf '#define HIDDEN_MARKER 1\n' > "$bdir/src/$bad_sub/hidden.h"
    cat > "$bdir/src/plain.metal" <<EOF
#include <metal_stdlib>
using namespace metal;
#include "${bad_sub}/hidden.h"
kernel void uses_hidden(device int* o [[buffer(0)]]) { o[0] = HIDDEN_MARKER; }
EOF
    rc=0
    env -u CI -u QS_REQUIRE_METAL_AOT /bin/bash "$PRECOMPILE" "$bdir/out" --depfile "$bdir/deps.d" \
      --shader "$bdir/src/plain.metal:precise:metal3.2" 2>"$bdir/r.err" || rc=$?
    if [ "$rc" -ne 0 ] && grep -Fq 'cannot round-trip through Zig DepTokenizer' "$bdir/r.err" \
       && grep -Fq 'hidden.h' "$bdir/r.err" && [ ! -f "$bdir/out/precompiled_metallibs.zig" ] && [ ! -f "$bdir/deps.d" ]; then
      pass "C06ah7-${bad_sub} real metal header under ${bad_sub}/ fails closed naming path"
    else
      fail "C06ah7-${bad_sub} real metal header under ${bad_sub}/ fails closed naming path" \
           "exit=$rc err=$(cat "$bdir/r.err" 2>/dev/null || true)"
    fi
  done
fi

par_out="$TMP/c06ai/out"
mkdir -p "$TMP/c06ai/src" "$par_out"
printf 'kernel void ka() {}\n' > "$TMP/c06ai/src/a.metal"
printf 'kernel void kb() {}\n' > "$TMP/c06ai/src/b.metal"
printf '// shared\n' > "$TMP/c06ai/src/shared.h"
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:/usr/bin:/bin" MOCK_TOOLS="$dep_mock" MOCK_SLEEP="0.25" MOCK_HDR="$TMP/c06ai/src/shared.h" \
  /bin/bash "$PRECOMPILE" "$par_out" --depfile "$par_out/deps.d" --shader "$TMP/c06ai/src/a.metal:precise:metal3.2" \
  >"$TMP/c06ai-a.out" 2>"$TMP/c06ai-a.err" &
pid_a=$!
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$dep_mock:/usr/bin:/bin" MOCK_TOOLS="$dep_mock" MOCK_SLEEP="0.25" MOCK_HDR="$TMP/c06ai/src/shared.h" \
  /bin/bash "$PRECOMPILE" "$par_out" --depfile "$par_out/deps.d" --shader "$TMP/c06ai/src/b.metal:precise:metal3.2" \
  >"$TMP/c06ai-b.out" 2>"$TMP/c06ai-b.err" &
pid_b=$!
rc_a=0; wait "$pid_a" || rc_a=$?
rc_b=0; wait "$pid_b" || rc_b=$?
leftover_tmps="$(find "$par_out" -maxdepth 1 -name '.*' | wc -l | tr -d ' ')"
if [ "$rc_a" -eq 0 ] && [ "$rc_b" -eq 0 ] && [ "$leftover_tmps" = "0" ] \
   && [ -s "$par_out/precompiled_metallibs.zig" ] && [ -s "$par_out/deps.d" ] \
   && python3 -c "import json; d=json.load(open('$par_out/precompiled_metallibs.receipt.json')); assert len(d['evidence']) == 1, d"; then
  pass "C06ai concurrent runs into shared OUT_DIR use per-run atomic temps with no collision"
else
  fail "C06ai concurrent runs into shared OUT_DIR use per-run atomic temps with no collision" \
       "rc=$rc_a/$rc_b tmps=$leftover_tmps errA=$(cat "$TMP/c06ai-a.err" 2>/dev/null) errB=$(cat "$TMP/c06ai-b.err" 2>/dev/null)"
fi

mkdir -p "$TMP/sdk" "$TMP/sdk2"
printf '// sdk v1\n' > "$TMP/sdk/sys.h"
printf '// sdk2 v1\n' > "$TMP/sdk2/local.h"
out_bnd1="$TMP/c06aj1-a/out"
out_bnd2="$TMP/c06aj1-b/out"
out_bnd3="$TMP/c06aj1-c/out"
rc_b1=0; rc_b2=0; rc_b3=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  MOCK_SDK_PATH="$TMP/sdk" MOCK_EXTRA_DEP="$TMP/sdk/sys.h" MOCK_EXTRA_DEP2="$TMP/sdk2/local.h" \
  /bin/bash "$PRECOMPILE" "$out_bnd1" --depfile "$out_bnd1/deps.d" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj1-1.out" 2>"$TMP/c06aj1-1.err" || rc_b1=$?
printf '// sdk v2\n' > "$TMP/sdk/sys.h"
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  MOCK_SDK_PATH="$TMP/sdk" MOCK_EXTRA_DEP="$TMP/sdk/sys.h" MOCK_EXTRA_DEP2="$TMP/sdk2/local.h" \
  /bin/bash "$PRECOMPILE" "$out_bnd2" --depfile "$out_bnd2/deps.d" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj1-2.out" 2>"$TMP/c06aj1-2.err" || rc_b2=$?
printf '// sdk2 v2\n' > "$TMP/sdk2/local.h"
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  MOCK_SDK_PATH="$TMP/sdk" MOCK_EXTRA_DEP="$TMP/sdk/sys.h" MOCK_EXTRA_DEP2="$TMP/sdk2/local.h" \
  /bin/bash "$PRECOMPILE" "$out_bnd3" --depfile "$out_bnd3/deps.d" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj1-3.out" 2>"$TMP/c06aj1-3.err" || rc_b3=$?
if [ "$rc_b1" -eq 0 ] && [ "$rc_b2" -eq 0 ] && [ "$rc_b3" -eq 0 ] \
   && python3 - "$out_bnd1" "$out_bnd2" "$out_bnd3" <<'PY'
import json, pathlib, sys
d1, d2, d3 = [json.loads((pathlib.Path(p) / "precompiled_metallibs.receipt.json").read_text()) for p in sys.argv[1:4]]
e1, e2, e3 = d1["evidence"][0], d2["evidence"][0], d3["evidence"][0]
inc = [entry["path"] for entry in e1["includes"]]
assert any(p.endswith("/sdk2/local.h") for p in inc), inc
assert not any(p.endswith("/sdk/sys.h") for p in inc), inc
dep_text = (pathlib.Path(sys.argv[1]) / "deps.d").read_text()
assert "/sdk2/local.h" in dep_text and "/sdk/sys.h" not in dep_text, dep_text
assert e1["content_sha256"] == e2["content_sha256"] and e1["key"] == e2["key"], (e1, e2)
assert e1["content_sha256"] != e3["content_sha256"] and e1["key"] != e3["key"], (e1, e3)
PY
then
  pass "C06aj1 exclude-root enforces / boundary (excludes sdk/, includes sdk2/ in includes, depfile, key)"
else
  fail "C06aj1 exclude-root enforces / boundary (excludes sdk/, includes sdk2/ in includes, depfile, key)" \
       "rc=$rc_b1/$rc_b2/$rc_b3 err=$(cat "$TMP/c06aj1-1.err" 2>/dev/null)"
fi

check_malformed_depfile() {
  local label="$1" raw="$2" needle="$3"
  local m_out="$TMP/c06aj2-$label/out"
  local m_dep="$TMP/c06aj2-$label/deps.d"
  local rc_m=0
  env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    MOCK_RAW_DEPFILE="$raw" \
    /bin/bash "$PRECOMPILE" "$m_out" --depfile "$m_dep" --shader "$TMP/src/good.metal:precise:metal3.2" \
    >"$TMP/c06aj2-$label.out" 2>"$TMP/c06aj2-$label.err" || rc_m=$?
  if [ "$rc_m" -ne 0 ] && grep -Fq "$needle" "$TMP/c06aj2-$label.err" \
     && [ ! -e "$m_out/precompiled_metallibs.zig" ] && [ ! -e "$m_dep" ]; then
    pass "C06aj2-$label malformed compiler depfile fails closed"
  else
    fail "C06aj2-$label malformed compiler depfile fails closed" \
         "rc=$rc_m err=$(cat "$TMP/c06aj2-$label.err" 2>/dev/null)"
  fi
}
check_malformed_depfile "no-colon" "out.air $TMP/src/good.metal\n" "malformed compiler depfile"
check_malformed_depfile "multi-rule" "a.air: $TMP/src/good.metal\nb.air: $TMP/src/good.metal\n" "compiler depfile contains multiple rules"
check_malformed_depfile "empty-target" ": $TMP/src/good.metal\n" "malformed compiler depfile"
check_malformed_depfile "missing-prereq" "out.air: $TMP/src/good.metal $TMP/no-such-hdr.h\n" "missing or unrepresentable prerequisite"

out_nozig="$TMP/c06aj3/out"
rc_nz=0
env -u ZIG -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:$(dirname "$ZIG"):/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_nozig" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj3.out" 2>"$TMP/c06aj3.err" || rc_nz=$?
if [ "$rc_nz" -ne 0 ] && grep -Fq 'ZIG' "$TMP/c06aj3.err" \
   && [ ! -e "$out_nozig/precompiled_metallibs.zig" ]; then
  pass "C06aj3 unset ZIG fails closed even when zig is on PATH"
else
  fail "C06aj3 unset ZIG fails closed even when zig is on PATH" \
       "rc=$rc_nz err=$(cat "$TMP/c06aj3.err" 2>/dev/null)"
fi

check_stale_outputs_removed() {
  local label="$1"
  shift
  local s_out="$TMP/c06aj4-${label}/out"
  local s_dep="$TMP/c06aj4-${label}/deps.d"
  local rc1=0 rc2=0
  env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$s_out" --depfile "$s_dep" --shader "$TMP/src/good.metal:precise:metal3.2" \
    >"$TMP/c06aj4-${label}-1.out" 2>"$TMP/c06aj4-${label}-1.err" || rc1=$?
  local had_all=0
  if [ "$rc1" -eq 0 ] && [ -f "$s_out/precompiled_metallibs.zig" ] \
     && [ -f "$s_out/precompiled_metallibs.receipt.json" ] && [ -f "$s_dep" ]; then
    had_all=1
  fi
  "$@" "$s_out" "$s_dep" >"$TMP/c06aj4-${label}-2.out" 2>"$TMP/c06aj4-${label}-2.err" || rc2=$?
  if [ "$had_all" -eq 1 ] && [ "$rc2" -ne 0 ] \
     && [ ! -e "$s_out/precompiled_metallibs.receipt.json" ] \
     && [ ! -e "$s_out/precompiled_metallibs.zig" ] \
     && [ ! -e "$s_dep" ]; then
    pass "C06aj4-${label} failed run after good run leaves no receipt, zig table, or depfile"
  else
    fail "C06aj4-${label} failed run after good run leaves no receipt, zig table, or depfile" \
         "had_all=$had_all rc=$rc1/$rc2 receipt=$(test -e "$s_out/precompiled_metallibs.receipt.json" && echo exists || echo gone) zig=$(test -e "$s_out/precompiled_metallibs.zig" && echo exists || echo gone) dep=$(test -e "$s_dep" && echo exists || echo gone)"
  fi
}
run_fail_compile() {
  env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$1" --depfile "$2" --shader "$TMP/src/broken.metal:precise:metal3.2"
}
run_fail_no_zig() {
  env -u ZIG -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$1" --depfile "$2" --shader "$TMP/src/good.metal:precise:metal3.2"
}
run_fail_bad_shader() {
  env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
    /bin/bash "$PRECOMPILE" "$1" --depfile "$2" --shader "not-a-valid-spec"
}
run_fail_ci_absent() {
  env -u CI QS_REQUIRE_METAL_AOT=1 PATH="$min_bin" \
    /bin/bash "$PRECOMPILE" "$1" --depfile "$2" --shader "$TMP/src/good.metal:precise:metal3.2"
}
check_stale_outputs_removed "compile" run_fail_compile
check_stale_outputs_removed "pre-compile-unset-zig" run_fail_no_zig
check_stale_outputs_removed "pre-compile-bad-shader" run_fail_bad_shader
check_stale_outputs_removed "ci-missing-toolchain" run_fail_ci_absent

s_md_out="$TMP/c06aj4-missing-depfile/out"
rc_md1=0; rc_md2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$s_md_out" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj4-md-1.out" 2>"$TMP/c06aj4-md-1.err" || rc_md1=$?
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$s_md_out" --depfile \
  >"$TMP/c06aj4-md-2.out" 2>"$TMP/c06aj4-md-2.err" || rc_md2=$?
if [ "$rc_md1" -eq 0 ] && [ "$rc_md2" -ne 0 ] \
   && [ ! -e "$s_md_out/precompiled_metallibs.receipt.json" ] \
   && [ ! -e "$s_md_out/precompiled_metallibs.zig" ]; then
  pass "C06aj4-missing-depfile-path after good run leaves no receipt or zig table"
else
  fail "C06aj4-missing-depfile-path after good run leaves no receipt or zig table" \
       "rc=$rc_md1/$rc_md2 receipt=$(test -e "$s_md_out/precompiled_metallibs.receipt.json" && echo exists || echo gone) zig=$(test -e "$s_md_out/precompiled_metallibs.zig" && echo exists || echo gone)"
fi

term_mv_bin="$TMP/c06aj4-term-mv-bin"
t_out="$TMP/c06aj4-term/out"
t_dep="$TMP/c06aj4-term/deps.d"
mkdir -p "$term_mv_bin"
cat > "$term_mv_bin/mv" <<'SH'
#!/bin/sh
/bin/mv "$@"
rc=$?
for arg in "$@"; do
  case "$arg" in
    */precompiled_metallibs.zig)
      kill -TERM "$PPID"
      sleep 1
      ;;
  esac
done
exit "$rc"
SH
chmod 755 "$term_mv_bin/mv"
rc_tm=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$term_mv_bin:$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$t_out" --depfile "$t_dep" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06aj4-term.out" 2>"$TMP/c06aj4-term.err" || rc_tm=$?
leftover_tm="$(find "$t_out" -maxdepth 1 -name '.*' 2>/dev/null | wc -l | tr -d ' ')"
if [ "$rc_tm" -eq 143 ] && [ "$leftover_tm" = "0" ] \
   && [ ! -e "$t_out/precompiled_metallibs.receipt.json" ] \
   && [ ! -e "$t_out/precompiled_metallibs.zig" ] \
   && [ ! -e "$t_dep" ]; then
  pass "C06aj4-term-between-renames removes depfile, zig table, receipt, and temps on SIGTERM"
else
  fail "C06aj4-term-between-renames removes depfile, zig table, receipt, and temps on SIGTERM" \
       "rc=$rc_tm leftover=$leftover_tm receipt=$(test -e "$t_out/precompiled_metallibs.receipt.json" && echo exists || echo gone) zig=$(test -e "$t_out/precompiled_metallibs.zig" && echo exists || echo gone) dep=$(test -e "$t_dep" && echo exists || echo gone)"
fi

unadm_out="$TMP/c06ak1/out"
rc_ak1=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.1" \
  /bin/bash "$PRECOMPILE" "$unadm_out" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06ak1.out" 2>"$TMP/c06ak1.err" || rc_ak1=$?
if [ "$rc_ak1" -ne 0 ] && grep -Fq "not in admitted pins.tsv list" "$TMP/c06ak1.err" \
   && [ ! -e "$unadm_out/precompiled_metallibs.zig" ] && [ ! -e "$unadm_out/precompiled_metallibs.receipt.json" ]; then
  pass "C06ak1 unadmitted Metal compiler version (32023.1) fails closed everywhere"
else
  fail "C06ak1 unadmitted Metal compiler version (32023.1) fails closed everywhere" \
       "rc=$rc_ak1 err=$(cat "$TMP/c06ak1.err" 2>/dev/null)"
fi

mixed_out="$TMP/c06ak2/out"
rc_ak2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_NM_VER="32023.922.4" \
  /bin/bash "$PRECOMPILE" "$mixed_out" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06ak2.out" 2>"$TMP/c06ak2.err" || rc_ak2=$?
if [ "$rc_ak2" -ne 0 ] && grep -Fq "does not match metal version" "$TMP/c06ak2.err" \
   && [ ! -e "$mixed_out/precompiled_metallibs.zig" ] && [ ! -e "$mixed_out/precompiled_metallibs.receipt.json" ]; then
  pass "C06ak2 mixed Metal sibling version (metal-nm 32023.922.4 vs metal 32023.921) fails closed"
else
  fail "C06ak2 mixed Metal sibling version fails closed" \
       "rc=$rc_ak2 err=$(cat "$TMP/c06ak2.err" 2>/dev/null)"
fi

miss_sib_tools="$TMP/miss-sib-tools"
mkdir -p "$miss_sib_tools"
cp "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib" "$mock_tools/metal-nm" "$mock_tools/metal-objcopy" "$miss_sib_tools/"
miss_out="$TMP/c06ak3/out"
rc_ak3=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$miss_sib_tools:/usr/bin:/bin" MOCK_TOOLS="$miss_sib_tools" \
  /bin/bash "$PRECOMPILE" "$miss_out" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06ak3.out" 2>"$TMP/c06ak3.err" || rc_ak3=$?
if [ "$rc_ak3" -ne 0 ] && grep -Fq "missing required sibling metal-readobj" "$TMP/c06ak3.err" \
   && [ ! -e "$miss_out/precompiled_metallibs.zig" ] && [ ! -e "$miss_out/precompiled_metallibs.receipt.json" ]; then
  pass "C06ak3 missing required Metal sibling (metal-readobj) fails closed everywhere"
else
  fail "C06ak3 missing required Metal sibling fails closed everywhere" \
       "rc=$rc_ak3 err=$(cat "$TMP/c06ak3.err" 2>/dev/null)"
fi

patch_out="$TMP/c06ak4/out"
rc_ak4=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="6" \
  MOCK_READOBJ_VER="32023.921.7" MOCK_NM_VER="32023.921.7" MOCK_OBJCOPY_VER="32023.921.7" \
  /bin/bash "$PRECOMPILE" "$patch_out" --shader "$TMP/src/good.metal:precise:metal3.2" \
  >"$TMP/c06ak4.out" 2>"$TMP/c06ak4.err" || rc_ak4=$?
if [ "$rc_ak4" -ne 0 ] && grep -Fq "metalfe version '32023.921.6' differs from sibling LLVM version '32023.921.7'" "$TMP/c06ak4.err" \
   && [ ! -e "$patch_out/precompiled_metallibs.zig" ] && [ ! -e "$patch_out/precompiled_metallibs.receipt.json" ]; then
  pass "C06ak4 metalfe vs sibling patch version mismatch (32023.921.6 vs 32023.921.7) fails closed"
else
  fail "C06ak4 metalfe vs sibling patch mismatch" "rc=$rc_ak4 err=$(cat "$TMP/c06ak4.err" 2>/dev/null)"
fi

# C06al: --groups-dir kernel-group precompile (portable inlined qs_kernel.h, mlx_safe, verbatim Metal elem, undeclared fail-closed, non-Metal skip, fail-closed malformed backends.tsv)
kg_root="$TMP/c06al-groups"
mkdir -p "$kg_root/common/include" "$kg_root/llm/kernels" "$kg_root/elem/kernels" "$kg_root/cuda_only/kernels" "$kg_root/undecl/kernels"
printf '// qs_kernel.h v1\n' > "$kg_root/common/include/qs_kernel.h"
printf '// core\n#include "qs_kernel.h"\nkernel void k_core() {}\n' > "$kg_root/llm/kernels/k_core.qk.hpp"
printf '// trans\n#include "qs_kernel.h"\nkernel void k_trans() {}\n' > "$kg_root/llm/kernels/k_trans.qk.hpp"
printf 'kernels/k_core.qk.hpp\tmetal,cuda\tprecise\nkernels/k_trans.qk.hpp\tmetal\tmlx_safe\n' > "$kg_root/llm/backends.tsv"
printf '#include <metal_stdlib>\nkernel void k_elem() {}\n' > "$kg_root/elem/kernels/k_elem_verbatim.qk.hpp"
printf 'kernels/k_elem_verbatim.qk.hpp\tmetal\tprecise\n' > "$kg_root/elem/backends.tsv"
printf 'kernel void k_cuda_only() {}\n' > "$kg_root/cuda_only/kernels/k_cuda_only.qk.hpp"
printf 'kernels/k_cuda_only.qk.hpp\tcuda\tprecise\n' > "$kg_root/cuda_only/backends.tsv"
printf '#include <metal_stdlib>\nkernel void k_undecl() {}\n' > "$kg_root/undecl/kernels/k_undecl.qk.hpp"

rc_al1=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06al1/out" --depfile "$TMP/c06al1/deps.d" --groups-dir "$kg_root" \
  >"$TMP/c06al1.out" 2>"$TMP/c06al1.err" || rc_al1=$?
if [ "$rc_al1" -eq 0 ] && python3 - "$TMP/c06al1/out" "$TMP/c06al1/deps.d" "$kg_root" <<'PY'
import hashlib, json, os, re, sys
out_dir, dep_path, gdir = sys.argv[1:4]
zig_txt = open(os.path.join(out_dir, "precompiled_metallibs.zig")).read()
dep_txt = open(dep_path).read()
rcpt = json.load(open(os.path.join(out_dir, "precompiled_metallibs.receipt.json")))

hdr = open(os.path.join(gdir, "common/include/qs_kernel.h"), "rb").read()
def assemble(p):
    s = open(p, "rb").read()
    m = b'#include "qs_kernel.h"'
    i = s.find(m)
    assert i >= 0
    return s[:i] + hdr + b"\n" + s[i+len(m):]

by_name = {os.path.basename(e["source_path"]): e for e in rcpt["evidence"]}
assert set(by_name.keys()) == {"k_core.qk.hpp", "k_trans.qk.hpp", "k_elem_verbatim.qk.hpp", "k_undecl.qk.hpp"}, by_name.keys()
assert "k_cuda_only.qk.hpp" not in zig_txt

assert by_name["k_core.qk.hpp"]["source_sha256"] == hashlib.sha256(assemble(os.path.join(gdir, "llm/kernels/k_core.qk.hpp"))).hexdigest()
assert by_name["k_core.qk.hpp"]["mode"] == "precise"
assert "-DQS_REQUIRE_PRECISE=1" in by_name["k_core.qk.hpp"]["flags"]
assert "-DQS_FP_CONTRACT_ON=1" not in by_name["k_core.qk.hpp"]["flags"]

assert by_name["k_trans.qk.hpp"]["source_sha256"] == hashlib.sha256(assemble(os.path.join(gdir, "llm/kernels/k_trans.qk.hpp"))).hexdigest()
assert by_name["k_trans.qk.hpp"]["mode"] == "mlx_safe"
assert "-DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1" in by_name["k_trans.qk.hpp"]["flags"]

raw_elem = open(os.path.join(gdir, "elem/kernels/k_elem_verbatim.qk.hpp"), "rb").read()
assert by_name["k_elem_verbatim.qk.hpp"]["source_sha256"] == hashlib.sha256(raw_elem).hexdigest()
assert "-x metal " in by_name["k_elem_verbatim.qk.hpp"]["flags"]
assert "-DQS_REQUIRE_PRECISE=1" in by_name["k_elem_verbatim.qk.hpp"]["flags"]

assert by_name["k_undecl.qk.hpp"]["mode"] == "precise"

# Verify math_mode integers in generated Zig (precise=1, mlx_safe=3)
assert re.search(r'\.name = "k_core\.qk\.hpp",.*?\.math_mode = 1,', zig_txt, re.S)
assert re.search(r'\.name = "k_trans\.qk\.hpp",.*?\.math_mode = 3,', zig_txt, re.S)
assert re.search(r'\.name = "k_elem_verbatim\.qk\.hpp",.*?\.math_mode = 1,', zig_txt, re.S)

# Depfile contains backends.tsv + qs_kernel.h + .qk.hpp, and zero temp staged paths
assert "qs_precompile." not in dep_txt, dep_txt
assert "qs_kernel.h" in dep_txt and "backends.tsv" in dep_txt and "k_elem_verbatim.qk.hpp" in dep_txt
PY
then
  pass "C06al1 --groups-dir precompiles portable inlined (precise + mlx_safe), verbatim Metal, and undeclared units; skips non-Metal"
else
  fail "C06al1 --groups-dir precompiles portable inlined (precise + mlx_safe), verbatim Metal, and undeclared units; skips non-Metal" \
       "rc=$rc_al1 err=$(cat "$TMP/c06al1.err" 2>/dev/null)"
fi

printf '// qs_kernel.h v2\n' > "$kg_root/common/include/qs_kernel.h"
rc_al2=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06al2/out" --depfile "$TMP/c06al2/deps.d" --groups-dir "$kg_root" \
  >"$TMP/c06al2.out" 2>"$TMP/c06al2.err" || rc_al2=$?
if [ "$rc_al2" -eq 0 ] && python3 - "$TMP/c06al1/out" "$TMP/c06al2/out" <<'PY'
import json, os, sys
r1 = {os.path.basename(e["source_path"]): e for e in json.load(open(os.path.join(sys.argv[1], "precompiled_metallibs.receipt.json")))["evidence"]}
r2 = {os.path.basename(e["source_path"]): e for e in json.load(open(os.path.join(sys.argv[2], "precompiled_metallibs.receipt.json")))["evidence"]}
assert r1["k_core.qk.hpp"]["source_sha256"] != r2["k_core.qk.hpp"]["source_sha256"]
assert r1["k_core.qk.hpp"]["content_sha256"] != r2["k_core.qk.hpp"]["content_sha256"]
assert r1["k_elem_verbatim.qk.hpp"]["source_sha256"] == r2["k_elem_verbatim.qk.hpp"]["source_sha256"]
PY
then
  pass "C06al2 editing qs_kernel.h updates inlined unit source_sha256/content_sha256 without perturbing verbatim Metal unit"
else
  fail "C06al2 editing qs_kernel.h updates inlined unit source_sha256/content_sha256 without perturbing verbatim Metal unit" \
       "rc=$rc_al2 err=$(cat "$TMP/c06al2.err" 2>/dev/null)"
fi

kg_bad="$TMP/c06al3-bad"
mkdir -p "$kg_bad/bad/kernels"
printf 'kernel void k() {}\n' > "$kg_bad/bad/kernels/k.qk.hpp"
printf 'kernels/k.qk.hpp\tmetal,cuda\tmlx_safe\n' > "$kg_bad/bad/backends.tsv"
rc_al3=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$TMP/c06al3/out" --groups-dir "$kg_bad" \
  >"$TMP/c06al3.out" 2>"$TMP/c06al3.err" || rc_al3=$?
if [ "$rc_al3" -ne 0 ] && grep -Fq 'Metal-only' "$TMP/c06al3.err" && [ ! -f "$TMP/c06al3/out/precompiled_metallibs.zig" ]; then
  pass "C06al3 non-Metal mlx_safe backends.tsv fails closed with no partial output"
else
  fail "C06al3 non-Metal mlx_safe backends.tsv fails closed with no partial output" "rc=$rc_al3 err=$(cat "$TMP/c06al3.err" 2>/dev/null)"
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
if [ "$code" -ne 0 ] && grep -q 'INCOMPLETE' <<< "$out" \
   && grep -q 'unverified' <<< "$out" && [ ! -f "$log_a" ]; then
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
if [ "$code" -ne 0 ] && grep -q 'INCOMPLETE' <<< "$out" \
   && grep -q 'unverified' <<< "$out" && [ ! -f "$log_b" ]; then
  pass "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE"
else
  fail "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE" "exit=$code out=$out"
fi

echo "VL-D C gates: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
