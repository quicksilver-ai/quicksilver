#!/usr/bin/env bash
# Fixture tests of the proof gate (README.md). Needs Lean 4.32.2 on PATH and python3.
# Builds a copy of fixtures/ in a scratch folder, runs ProofGate.lean on one module at a time,
# and checks every verdict, plus check-generated.sh on an edited copy.
set -euo pipefail
gate=$(cd -P "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$gate/fixtures" "$work/fixtures"
(cd "$work/fixtures" && lake build 2>&1 | tail -3)

RUN=(test-commit test-run test-workflow)
failures=0
fail() {
    echo "FAIL: $*" >&2
    failures=$((failures + 1))
}

# manifest NAME [THEOREM MODULE]...: writes $work/NAME.json listing those theorems. Each one's
# op_family and proved_shape are the labels its statement carries (LABELS), or "x" for theorems
# refused before the label check. THEOREM|FAM|SHAPE gives other labels.
manifest() {
    local name=$1
    shift
    python3 -I - "$work/$name.json" "$@" <<'PY'
import json, sys
path, args = sys.argv[1], sys.argv[2:]
LABELS = {
    "Fixtures.Plain.plain": ("rms_norm", "H=4,M=1"),
    "Fixtures.Plain.em": ("gemv", "H=4,M=2"),
    "Fixtures.DecideKernel.dk1": ("rms_norm", "H=50,M=1"),
    "Fixtures.DecideKernel.dk2": ("gemv", "H=20,M=1"),
    "Fixtures.MaxRec.big": ("rms_norm", "H=100,M=1"),
    "Fixtures.Importer.uses": ("gemv", "H=20,M=1"),
    "Fixtures.NativeOk.nd": ("rms_norm", "H=256,M=1"),
    "Fixtures.NativeOk.borrow": ("rms_norm", "H=256,M=1"),
    "Fixtures.AxHonest.honest": ("rms_norm", "H=4,M=1"),
}
thms = []
for i in range(0, len(args), 2):
    name, *labels = args[i].split("|")
    fam, shape = labels if labels else LABELS.get(name, ("rms_norm", "H=3,M=1"))
    thms.append({"name": name, "op_family": fam, "proved_shape": shape, "module": args[i + 1]})
json.dump({"schema": "quickproof/proof-gate-manifest/v1", "theorems": thms}, open(path, "w"))
PY
}

CLAIM=Fixtures.Claim.PairClaim

# gate NAME: runs ProofGate.lean on $work/NAME.json, writes $work/NAME.out.json, sets rc.
gate() {
    rm -f "$work/$1.out.json"
    rc=0
    (cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" "$work/$1.json" "$work/$1.out.json" \
        "$CLAIM" "${RUN[@]}" llvmlean-commit llvm-sha air-sha) >"$work/$1.log" 2>&1 || rc=$?
}

# expect NAME RC [THEOREM VERDICT REASON-PART]...: checks the exit code, that the output is a
# valid document, and each theorem's verdict and a part of its reason ("-" for an empty reason).
expect() {
    local name=$1 want=$2
    shift 2
    gate "$name"
    if [[ $rc -ne $want ]]; then
        fail "$name: exit $rc, expected $want"
        cat "$work/$name.log" >&2
        return
    fi
    python3 -I "$gate/validate.py" "$work/$name.out.json" "${RUN[@]}" >/dev/null || { fail "$name: invalid output"; return; }
    if python3 -I - "$work/$name.out.json" "$@" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
want = sys.argv[2:]
got = {r["name"]: r for r in doc["records"]}
bad = len(got) != len(want) // 3
for i in range(0, len(want), 3):
    name, verdict, part = want[i:i + 3]
    r = got.get(name)
    if r is None or r["verdict"] != verdict or (r["reason"] != "" if part == "-" else part not in r["reason"]):
        print(f"  {name}: got {r and (r['verdict'], r['reason'])}, expected ({verdict!r}, {part!r})", file=sys.stderr)
        bad = True
for r in doc["records"]:
    print(f"    {r['name']}: {r['verdict']} {r['reason'] or ''} axioms={r['axioms']}")
sys.exit(1 if bad else 0)
PY
    then echo "ok: $name"; else fail "$name: verdicts"; fi
}

# run_fails NAME THEOREM MODULE PART...: the package check fails the whole run (exit 1, THEOREM
# refused for it) with every PART among the problems in the log.
run_fails() {
    local name=$1 thm=$2 mod=$3
    shift 3
    manifest "$name" "$thm" "$mod"
    expect "$name" 1 "$thm" refused "the generator package fails the gate's check"
    for part in "$@"; do
        grep -qF "proof gate: package: $part" "$work/$name.log" ||
            { fail "$name: no problem '$part'"; cat "$work/$name.log" >&2; }
    done
}

F=Fixtures
# The package check covers every module the import loads outside the toolchain (Lean's own header):
# the theorem modules and everything they import.
run_fails sorry $F.Sorry.leak $F.Sorry "$F.Sorry.leak depends on sorryAx"
run_fails sorryax $F.SorryAx.leak $F.SorryAx "$F.SorryAx.leak depends on sorryAx"
run_fails added-axiom $F.AddedAxiom.leak $F.AddedAxiom "$F.AddedAxiom.leak depends on $F.AddedAxiom.myAx"
run_fails by-as-sorry $F.ByAsSorry.leak $F.ByAsSorry "$F.ByAsSorry.leak depends on sorryAx"
# An axiom or sorry reached only through a lemma of an imported module, one or two steps away.
run_fails via-import $F.AxiomUser.viaImport $F.AxiomUser "$F.AxiomUser.viaImport depends on $F.AxiomBase.baseAx" \
    "$F.AxiomUser.viaImportSorry depends on sorryAx" "$F.AxiomUser.deep depends on $F.AxiomBase.baseAx"
# Native.leak uses implemented_by to make native_decide prove fls = true.
run_fails native $F.Native.leak $F.Native "$F.Native.fls has @[implemented_by]"
run_fails csimp $F.CSimpSorry.t $F.CSimpSorry "$F.CSimpSorry.check_eq has @[csimp]"
# A module named lakefile, imported by the theorem's module.
run_fails lakefile-module $F.LakefileUser.t $F.LakefileUser "$F.lakefile.check_eq has @[csimp]"
run_fails scoped-csimp $F.ScopedCSimp.none $F.ScopedCSimp "$F.ScopedCSimp.check_eq has a scoped @[csimp]"
run_fails local-csimp $F.LocalCSimp.none $F.LocalCSimp "$F.LocalCSimp.check_eq depends on $F.LocalCSimp.hidden"
# A package `initialize` is refused before the import that would run it: in a theorem module, and
# in a module it imports whose .olean is a symlink. (Building InitUser ran it: drop that marker.)
rm -f "$work/fixtures/init-ran.txt"
run_fails init $F.InitRuns.none $F.InitRuns "$F.InitRuns has an \`initialize\`"
olean=$work/fixtures/.lake/build/lib/lean/Fixtures/InitRuns.olean
mkdir -p "$work/olean-outside"
mv "$olean" "$work/olean-outside/"
ln -s "$work/olean-outside/InitRuns.olean" "$olean"
run_fails init-symlinked $F.InitUser.t $F.InitUser "$F.InitRuns has an \`initialize\`"
[[ -e $work/fixtures/init-ran.txt ]] && fail "the package initializer ran inside the gate" ||
    echo "ok: the package initializer did not run"
# Hand axioms: a bv_decide name or the right name with another type has no native_decide form.
run_fails forge $F.Forge.wrongName $F.Forge "$F.Forge.wrongName depends on $F.Forge.wrongName._native.bv_decide.ax_1" \
    "$F.Forge.wrongType depends on $F.Forge.wrongType._native.native_decide.ax_1"
# The gate evaluates every native_decide axiom the package reaches: the right name and type for a
# false claim, with the axiom keyword or from meta code, fails the run; from meta code for a true
# claim, it is ok. The evaluation decides, not the spelling.
evalfalse="a native_decide axiom's statement evaluates to false"
run_fails forged $F.Forged.forged $F.Forged "$F.Forged.forged._native.native_decide.ax_1: $evalfalse"
run_fails ax-sneak $F.AxSneak.sneak $F.AxSneak "$F.AxSneak.sneak._native.native_decide.ax_1: $evalfalse"
manifest ax-honest $F.AxHonest.honest $F.AxHonest
expect ax-honest 0 $F.AxHonest.honest ok -
# native_decide: a theorem's own axiom is allowed; another theorem's is not, nor one of another
# theorem's statement (true, so the package check passes it).
manifest native-ok $F.NativeOk.nd $F.NativeOk $F.NativeOk.borrow $F.NativeOk
expect native-ok 1 $F.NativeOk.nd ok - $F.NativeOk.borrow refused "$F.NativeOk.nd._native.native_decide"
manifest other-stmt "$F.OtherStmt.otherStmt|rms_norm|H=4,M=1" $F.OtherStmt
expect other-stmt 1 $F.OtherStmt.otherStmt refused "outside the allowed set"
# The exact axioms Lean 4.32.2 reports for a native_decide proof: its own axiom only (no
# Lean.trustCompiler or other axiom that would refuse the first real theorem).
python3 -I - "$work/native-ok.out.json" <<'PY' && echo "ok: nd lists exactly its own native_decide axiom" || fail "nd axioms"
import json, sys
got = {r["name"]: r["axioms"] for r in json.load(open(sys.argv[1]))["records"]}
want = ["Fixtures.NativeOk.nd._native.native_decide.ax_1_1"]
if got["Fixtures.NativeOk.nd"] != want:
    print(f"  nd axioms {got['Fixtures.NativeOk.nd']}, expected {want}", file=sys.stderr)
    sys.exit(1)
PY
# The label check: the labels come from the statement, never from the manifest.
manifest labels "$F.NativeOk.nd|rms_norm|H=8192,M=1" $F.NativeOk "$F.Plain.plain|gemv|H=4,M=1" $F.Plain \
    $F.Plain.notClaim $F.Plain
expect labels 1 $F.NativeOk.nd refused "the statement says rms_norm H=256,M=1" \
    $F.Plain.plain refused "the statement says rms_norm H=4,M=1" $F.Plain.notClaim refused "not in $CLAIM form"
# The claim must come from the library, not from a theorem module.
manifest claim-in-module $F.Claim.none $F.Claim $F.NativeOk.nd $F.NativeOk
expect claim-in-module 1 $F.Claim.none refused missing $F.NativeOk.nd refused "declared in a theorem module"
# native_decide on a false claim does not build.
printf 'import Fixtures.Claim\nopen Fixtures.Claim\ntheorem bad : PairClaim .rms_norm ⟨3, 1⟩ := by native_decide\n' >"$work/bad.lean"
(cd "$work/fixtures" && lake env lean "$work/bad.lean") >/dev/null 2>&1 &&
    fail "native_decide proves a false claim" || echo "ok: native_decide on a false claim fails to build"
# The documented limit: skipKernelTC passes the axiom check (the text guard refuses it, below).
manifest skip-kernel $F.SkipKernel.leak $F.SkipKernel
expect skip-kernel 0 $F.SkipKernel.leak ok -
manifest decide-kernel $F.DecideKernel.dk1 $F.DecideKernel $F.DecideKernel.dk2 $F.DecideKernel
expect decide-kernel 0 $F.DecideKernel.dk1 ok - $F.DecideKernel.dk2 ok -
manifest maxrec $F.MaxRec.big $F.MaxRec
expect maxrec 0 $F.MaxRec.big ok -
manifest plain $F.Plain.plain $F.Plain $F.Plain.em $F.Plain
expect plain 0 $F.Plain.plain ok - $F.Plain.em ok -
# The axiom walk is transitive: an ok record lists the axioms its lemmas use (Classical.em is
# proved from propext, Classical.choice and Quot.sound).
python3 -I - "$work/plain.out.json" <<'PY' && echo "ok: em lists the axioms of its lemmas" || fail "em axioms"
import json, sys
got = {r["name"]: r["axioms"] for r in json.load(open(sys.argv[1]))["records"]}
want = ["Classical.choice", "Quot.sound", "propext"]
if sorted(got["Fixtures.Plain.em"]) != want or got["Fixtures.Plain.plain"] != []:
    print(f"  axioms {got}, expected em {want} and plain []", file=sys.stderr)
    sys.exit(1)
PY
manifest not-theorem $F.Plain.plain $F.Plain $F.Plain.notThm $F.Plain $F.Plain.nope $F.Plain
expect not-theorem 1 $F.Plain.plain ok - $F.Plain.notThm refused "not a theorem" \
    $F.Plain.nope refused "missing from the environment"
manifest other-module $F.DecideKernel.dk1 $F.Importer $F.Importer.uses $F.Importer
expect other-module 1 $F.DecideKernel.dk1 refused "declared in module $F.DecideKernel" $F.Importer.uses ok -
manifest no-module $F.Plain.plain $F.Nope
expect no-module 1 $F.Plain.plain refused "module import failed"
manifest empty
expect empty 0

# The state of the gate until the first ir_equiv theorem: an empty manifest gives a valid file.
echo "--- the empty-but-valid proof-gate.json:"
cat "$work/empty.out.json"
echo "---"

# A manifest the gate cannot read writes nothing.
manifest twice $F.Plain.plain $F.Plain $F.Plain.plain $F.Plain
gate twice
[[ $rc -ne 0 && ! -e $work/twice.out.json ]] && echo "ok: twice" || fail "twice: exit $rc"
printf '{"schema": "quickproof/proof-gate-manifest/v1", "theorems": [{"name": "x"}]}' >"$work/short.json"
gate short
[[ $rc -ne 0 && ! -e $work/short.out.json ]] && echo "ok: short" || fail "short: exit $rc"
# An empty run field is refused before anything is read.
rc=0
(cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" "$work/plain.json" "$work/norun.json" \
    "$CLAIM" test-commit "" test-workflow a b c) >/dev/null 2>&1 || rc=$?
[[ $rc -eq 2 && ! -e $work/norun.json ]] && echo "ok: empty run_id" || fail "empty run_id: exit $rc"

# validate.py rejects a record whose run fields are not the top-level ones, and an ok record with
# a disallowed axiom.
python3 -I - "$work/plain.out.json" "$work/other-run.json" "$work/ok-sorry.json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["records"][0]["run_id"] = "another-run"
json.dump(doc, open(sys.argv[2], "w"))
doc = json.load(open(sys.argv[1]))
doc["records"][0]["axioms"].append("sorryAx")
json.dump(doc, open(sys.argv[3], "w"))
PY
for f in other-run ok-sorry; do
    python3 -I "$gate/validate.py" "$work/$f.json" "${RUN[@]}" 2>/dev/null && fail "validate.py accepts $f" || echo "ok: validate.py refuses $f"
done
python3 -I "$gate/validate.py" "$work/plain.out.json" test-commit other-run test-workflow 2>/dev/null &&
    fail "validate.py accepts another run" || echo "ok: validate.py refuses another run"

# text-guard.py on a copy of the fixture sources (no build output). The clean tree holds only the
# modules with no escape; each case adds one file or one manifest module.
guard() {
    python3 -I "$gate/text-guard.py" "$1" "$work/$2.json" >"$work/guard.log" 2>&1
}
clean=$work/guard-clean
mkdir -p "$clean/Fixtures"
cp "$gate/fixtures/lakefile.toml" "$clean/"
cp "$gate/fixtures/Fixtures/"{Claim,Plain,DecideKernel,Importer,Sorry,MaxRec}.lean "$clean/Fixtures/"
manifest guard-plain $F.Plain.plain $F.Plain $F.Importer.uses $F.Importer $F.MaxRec.big $F.MaxRec
manifest guard-native $F.Plain.plain $F.Plain $F.Importer.uses $F.Importer $F.MaxRec.big $F.MaxRec \
    $F.NativeOk.nd $F.NativeOk
manifest guard-native-ib $F.Plain.plain $F.Plain $F.Native.leak $F.Native
manifest guard-nosrc $F.Nope.x $F.Nope
guard "$clean" guard-plain && echo "ok: text guard passes a clean tree (maxRecDepth and maxHeartbeats allowed)" ||
    { fail "text guard on a clean tree"; cat "$work/guard.log" >&2; }
# refused FILE TEXT: the clean tree plus Fixtures/FILE holding TEXT (or a fixture's text) must fail.
refused() {
    local t=$work/guard-$1
    rm -rf "$t"
    cp -R "$clean" "$t"
    if [[ -f $gate/fixtures/Fixtures/$1.lean ]]; then cp "$gate/fixtures/Fixtures/$1.lean" "$t/Fixtures/"
    else printf '%s\n' "$2" >"$t/Fixtures/$1.lean"; fi
    guard "$t" guard-plain && fail "text guard passes $1" || echo "ok: text guard refuses $1 (${2:-fixture})"
}
refused SkipKernel ""
refused ByAsSorry ""
refused Native ""
refused Forge ""
refused AxiomWord "axiom a : True"
# native_decide passes in a theorem module only; implemented_by stays refused there.
t=$work/guard-nd
rm -rf "$t"
cp -R "$clean" "$t"
cp "$gate/fixtures/Fixtures/NativeOk.lean" "$t/Fixtures/"
guard "$t" guard-native && echo "ok: text guard allows native_decide in a theorem module" ||
    { fail "native_decide in a theorem module"; cat "$work/guard.log" >&2; }
guard "$t" guard-plain && fail "text guard passes native_decide outside theorem modules" ||
    echo "ok: text guard refuses native_decide outside theorem modules"
cp "$gate/fixtures/Fixtures/Native.lean" "$t/Fixtures/"
rm "$t/Fixtures/NativeOk.lean"
guard "$t" guard-native-ib && fail "text guard passes implemented_by next to native_decide" ||
    echo "ok: text guard refuses implemented_by next to native_decide in a theorem module"
refused PpAll "set_option pp.all true in theorem t : True := trivial"
refused Unsafe "unsafe def u : Nat := 1"
refused Extern "@[extern \"c_fn\"] opaque e : Nat → Nat"
refused Comment "-- skipKernelTC in a comment still fails"
# Symlinks: a symlinked directory inside the tree (it could hide a theorem module from the guard)
# and a theorem module reached through one are refused; so is a symlink to a file outside the tree.
t=$work/guard-symdir
rm -rf "$t" "$work/outside"
cp -R "$clean" "$t"
mkdir -p "$work/outside/Fixtures"
cp "$gate/fixtures/Fixtures/NativeOk.lean" "$work/outside/Fixtures/"
ln -s "$work/outside/Fixtures" "$t/Hidden"
guard "$t" guard-plain && fail "text guard passes a symlinked directory" ||
    { grep -q "Hidden: is a symlink" "$work/guard.log" && echo "ok: text guard refuses a symlinked directory" ||
      { fail "symlinked directory: wrong reason"; cat "$work/guard.log" >&2; }; }
manifest guard-hidden $F.Plain.plain $F.Plain Hidden.NativeOk.nd Hidden.NativeOk
guard "$t" guard-hidden && fail "text guard passes a theorem module behind a symlink" ||
    { grep -q "theorem module Hidden.NativeOk has no source file inside" "$work/guard.log" &&
      echo "ok: text guard refuses a theorem module behind a symlink" ||
      { fail "module behind a symlink: wrong reason"; cat "$work/guard.log" >&2; }; }
t=$work/guard-symfile
rm -rf "$t"
cp -R "$clean" "$t"
ln -s "$work/outside/Fixtures/NativeOk.lean" "$t/Fixtures/Linked.lean"
guard "$t" guard-plain && fail "text guard passes a symlinked file" || echo "ok: text guard refuses a symlinked file"
t=$work/guard-lakefile
cp -R "$clean" "$t"
printf '\n[leanOptions]\ndebug.byAsSorry = true\n' >>"$t/lakefile.toml"
guard "$t" guard-plain && fail "text guard passes a lakefile debug option" || echo "ok: text guard refuses a lakefile debug option"
guard "$clean" guard-nosrc && fail "text guard passes a theorem module with no source" || echo "ok: text guard refuses a theorem module with no source"
# A theorem module path with a symlink component is refused even when it resolves inside the tree.
t=$work/guard-alias
cp -R "$clean" "$t"
ln -s Fixtures "$t/Alias"
manifest guard-alias $F.Plain.plain Alias.Plain
guard "$t" guard-alias && fail "text guard passes a theorem module path with a symlink component" ||
    { grep -q "theorem module Alias.Plain has no source file inside" "$work/guard.log" &&
      echo "ok: text guard refuses a theorem module path with a symlink component" ||
      { fail "symlink component: wrong reason"; cat "$work/guard.log" >&2; }; }
# .lake/build itself is checked before the walk skips its contents.
t=$work/guard-buildlink
cp -R "$clean" "$t"
mkdir -p "$t/.lake"
ln -s "$work/outside" "$t/.lake/build"
guard "$t" guard-plain && fail "text guard passes a symlinked .lake/build" ||
    { grep -q ".lake/build: is a symlink" "$work/guard.log" && echo "ok: text guard refuses a symlinked .lake/build" ||
      { fail "symlinked .lake/build: wrong reason"; cat "$work/guard.log" >&2; }; }
mkdir -p "$clean/.lake/build"
printf 'skipKernelTC\n' >"$clean/.lake/build/x.trace"
guard "$clean" guard-plain && echo "ok: text guard skips build output" || fail "text guard reads build output"

# check-generated.sh: equal copies pass; an edit, a stale file or a link fails; no folder passes.
regen=$work/regen
checked=$work/checked
mkdir -p "$regen/Gen" "$checked/Gen"
printf 'def a := 1\n' >"$regen/Gen/A.lean"
printf 'def b := 2\n' >"$regen/Gen/B.lean"
cp "$regen/Gen/A.lean" "$checked/Gen/A.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" >/dev/null && echo "ok: generated copy equal" || fail "equal copy"
printf 'def a := 2\n' >"$checked/Gen/A.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "edited copy passes" || echo "ok: edited copy fails"
cp "$regen/Gen/A.lean" "$checked/Gen/A.lean"
printf 'def c := 3\n' >"$checked/Gen/C.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "stale copy passes" || echo "ok: stale copy fails"
rm "$checked/Gen/C.lean"
ln -s "$regen/Gen/B.lean" "$checked/Gen/B.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "linked copy passes" || echo "ok: linked copy fails"
bash "$gate/check-generated.sh" "$work/none" "$regen" >/dev/null && echo "ok: no copies" || fail "no copies"

if [[ $failures -ne 0 ]]; then
    echo "test-proofgate: $failures failures" >&2
    exit 1
fi
echo "test-proofgate: all cases passed"
