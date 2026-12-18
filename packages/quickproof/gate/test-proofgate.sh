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
# refused before the label check. THEOREM|FAM|SHAPE gives other labels. It also writes
# $work/NAME.pkg, the package module list the gate checks: the listed modules plus Fixtures.Claim
# (a test may overwrite it).
manifest() {
    local name=$1
    shift
    python3 -I - "$work/$name.json" "$@" <<'PY'
import json, sys
path, args = sys.argv[1], sys.argv[2:]
mods = sorted({args[i + 1] for i in range(0, len(args), 2)} | {"Fixtures.Claim"})
open(path[:-len(".json")] + ".pkg", "w").write("\n".join(mods) + "\n")
LABELS = {
    "Fixtures.Plain.plain": ("rms_norm", "H=4,M=1"),
    "Fixtures.Plain.em": ("gemv", "H=4,M=2"),
    "Fixtures.DecideKernel.dk1": ("rms_norm", "H=50,M=1"),
    "Fixtures.DecideKernel.dk2": ("gemv", "H=20,M=1"),
    "Fixtures.MaxRec.big": ("rms_norm", "H=100,M=1"),
    "Fixtures.Importer.uses": ("gemv", "H=20,M=1"),
    "Fixtures.NativeOk.nd": ("rms_norm", "H=256,M=1"),
    "Fixtures.NativeOk.borrow": ("rms_norm", "H=256,M=1"),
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
        "$CLAIM" "$work/$1.pkg" "${RUN[@]}" llvmlean-commit llvm-sha air-sha) >"$work/$1.log" 2>&1 || rc=$?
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

F=Fixtures
manifest sorry $F.Sorry.leak $F.Sorry
expect sorry 1 $F.Sorry.leak refused sorryAx
manifest sorryax $F.SorryAx.leak $F.SorryAx
expect sorryax 1 $F.SorryAx.leak refused sorryAx
manifest added-axiom $F.AddedAxiom.leak $F.AddedAxiom
expect added-axiom 1 $F.AddedAxiom.leak refused $F.AddedAxiom.myAx
# Native.leak uses implemented_by to make native_decide prove fls = true. The package check
# refuses the whole run: a package declaration has @[implemented_by].
manifest native $F.Native.leak $F.Native
expect native 1 $F.Native.leak refused "@[implemented_by]"
# The package check covers every package module: a sorry-proved @[csimp] lemma fails the run even
# though the listed theorem t is true, and a package with sorry fails it with no theorem listed.
manifest csimp $F.CSimpSorry.t $F.CSimpSorry
expect csimp 1 $F.CSimpSorry.t refused "@[csimp]"
manifest package-sorry
printf '%s\n' $F.Claim $F.Sorry >"$work/package-sorry.pkg"
gate package-sorry
[[ $rc -eq 1 ]] && grep -q "depends on sorryAx" "$work/package-sorry.log" &&
    echo "ok: a package declaration with sorry fails the run with no theorem listed" ||
    { fail "package-sorry: exit $rc"; cat "$work/package-sorry.log" >&2; }
# Lake's list holds every module, Fixtures.lakefile included (without InitRuns, the run reaches
# the attribute check).
bash "$gate/package-modules.sh" "$work/fixtures" >"$work/all.pkg"
(cd "$gate/fixtures" && find Fixtures -name '*.lean') | sed -e 's|\.lean$||' -e 's|/|.|g' | sort >"$work/sources.txt"
diff -u "$work/sources.txt" "$work/all.pkg" >&2 && echo "ok: package-modules.sh lists every built module" ||
    fail "package-modules.sh: the list is not every fixture module"
manifest lakefile-module
grep -vx $F.InitRuns "$work/all.pkg" >"$work/lakefile-module.pkg"
gate lakefile-module
[[ $rc -eq 1 ]] && grep -qF "$F.lakefile.check_eq has @[csimp]" "$work/lakefile-module.log" &&
    echo "ok: a module named lakefile is in the package and its @[csimp] fails the run" ||
    { fail "lakefile-module: exit $rc"; cat "$work/lakefile-module.log" >&2; }
# package_check NAME MODULE PART: the package {Claim, MODULE} fails the run with PART in the log.
package_check() {
    manifest "$1"
    printf '%s\n' $F.Claim "$2" >"$work/$1.pkg"
    gate "$1"
    [[ $rc -eq 1 ]] && grep -qF "$3" "$work/$1.log" && echo "ok: $1 fails the run ($3)" ||
        { fail "$1: exit $rc"; cat "$work/$1.log" >&2; }
}
package_check scoped-csimp $F.ScopedCSimp "$F.ScopedCSimp.check_eq has a scoped @[csimp]"
package_check local-csimp $F.LocalCSimp "$F.LocalCSimp.check_eq depends on $F.LocalCSimp.hidden"
package_check init $F.InitRuns "$F.InitRuns has an \`initialize\`"
[[ -e $work/fixtures/init-ran.txt ]] && fail "the package initializer ran inside the gate" ||
    echo "ok: the package initializer did not run"
# The gate evaluates every native_decide result it accepts: one declared from meta code with the
# right name and type is refused when its statement is false and ok when it is true (per theorem).
manifest ax-sneak $F.AxSneak.sneak $F.AxSneak "$F.AxSneak.honest|rms_norm|H=4,M=1" $F.AxSneak
printf '%s\n' $F.Claim >"$work/ax-sneak.pkg"
expect ax-sneak 1 $F.AxSneak.sneak refused "evaluates to false" $F.AxSneak.honest ok -
# In the package, the false one fails the run, so the true theorem is refused too.
manifest package-native "$F.AxSneak.honest|rms_norm|H=4,M=1" $F.AxSneak
expect package-native 1 $F.AxSneak.honest refused \
    "$F.AxSneak.sneak._native.native_decide.ax_1: a native_decide axiom's statement evaluates to false"
# native_decide: a theorem's own axiom is allowed; another theorem's is not.
manifest native-ok $F.NativeOk.nd $F.NativeOk $F.NativeOk.borrow $F.NativeOk
expect native-ok 1 $F.NativeOk.nd ok - $F.NativeOk.borrow refused "$F.NativeOk.nd._native.native_decide"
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
# Hand axioms, per theorem (Forge outside the package list): a bv_decide name, another type, or
# another theorem's statement is refused; the right name and type for a false claim is refused by
# the gate's own evaluation.
manifest forge $F.Forge.wrongName $F.Forge $F.Forge.wrongType $F.Forge $F.Forge.forged $F.Forge \
    "$F.Forge.otherStmt|rms_norm|H=4,M=1" $F.Forge
printf '%s\n' $F.Claim >"$work/forge.pkg"
expect forge 1 $F.Forge.wrongName refused bv_decide $F.Forge.wrongType refused "outside the allowed set" \
    $F.Forge.forged refused "evaluates to false" $F.Forge.otherStmt refused "outside the allowed set"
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
manifest by-as-sorry $F.ByAsSorry.leak $F.ByAsSorry
expect by-as-sorry 1 $F.ByAsSorry.leak refused sorryAx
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
# proved from propext, Classical.choice and Quot.sound), and an axiom or sorry reached only through
# a lemma of an imported module is refused.
python3 -I - "$work/plain.out.json" <<'PY' && echo "ok: em lists the axioms of its lemmas" || fail "em axioms"
import json, sys
got = {r["name"]: r["axioms"] for r in json.load(open(sys.argv[1]))["records"]}
want = ["Classical.choice", "Quot.sound", "propext"]
if sorted(got["Fixtures.Plain.em"]) != want or got["Fixtures.Plain.plain"] != []:
    print(f"  axioms {got}, expected em {want} and plain []", file=sys.stderr)
    sys.exit(1)
PY
manifest via-import $F.AxiomUser.viaImport $F.AxiomUser $F.AxiomUser.viaImportSorry $F.AxiomUser \
    $F.AxiomUser.deep $F.AxiomUser
# The per-theorem walk, not the package check: AxiomUser stays out of the package list here.
printf '%s\n' $F.Claim >"$work/via-import.pkg"
expect via-import 1 $F.AxiomUser.viaImport refused $F.AxiomBase.baseAx \
    $F.AxiomUser.viaImportSorry refused sorryAx $F.AxiomUser.deep refused $F.AxiomBase.baseAx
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
    "$CLAIM" "$work/plain.pkg" test-commit "" test-workflow a b c) >/dev/null 2>&1 || rc=$?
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
