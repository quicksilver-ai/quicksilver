#!/usr/bin/env bash
# Soundness tests for @[obligation], @[model], generateClaimProp, and auditLedger (VL-B #241).
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

LAKE_BIN="${LAKE_BIN:-$(command -v lake 2>/dev/null || echo "$HOME/.elan/bin/lake")}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

expect_pass() {
  local name=$1
  local file="$work/$name.lean"
  cat > "$file"
  if ! "$LAKE_BIN" env lean "$file" > "$work/$name.log" 2>&1; then
    echo "FAIL (expected pass): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "PASS: $name"
}

expect_fail() {
  local name=$1
  local pattern=$2
  local file="$work/$name.lean"
  cat > "$file"
  local rc=0
  "$LAKE_BIN" env lean "$file" > "$work/$name.log" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "FAIL (expected rejection, but succeeded): $name" >&2
    exit 1
  fi
  if ! grep -q "$pattern" "$work/$name.log"; then
    echo "FAIL (rejected with wrong error; expected '$pattern'): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "REJECTED AS EXPECTED: $name"
}

# 1. Safe references to private extensions fail to compile, AND an entry forged via
#    unsafe evalConst + addEntry is still re-checked and refuted by auditLedger unless
#    it genuinely proves its claim without forbidden assumptions.
expect_pass forge_probe_control <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_true : True := trivial

open Lean in
run_cmd modifyEnv fun env => env
EOF

expect_fail forge_probe_safe_obligationExt 'Unknown identifier `QuicksilverProofs.Obligation.obligationExt.addEntry`' <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_true : True := trivial

open Lean in
run_cmd do
  let entry : QuicksilverProofs.Obligation.ObligationEntry := { id := "forged.id", thmName := ``forged_true }
  modifyEnv fun env => QuicksilverProofs.Obligation.obligationExt.addEntry env entry
EOF

expect_fail forge_probe_safe_modelExt 'Unknown identifier `QuicksilverProofs.Obligation.modelExt.addEntry`' <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_model : True := trivial

open Lean in
run_cmd do
  let entry : QuicksilverProofs.Obligation.ModelEntry := { id := "forged.model", thmName := ``forged_model }
  modifyEnv fun env => QuicksilverProofs.Obligation.modelExt.addEntry env entry
EOF

expect_pass forge_probe_evalConst_refuted <<'EOF'
import Lean
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedMathOrder

open Lean
open QuicksilverProofs.Obligation
open QuicksilverProofs.MathOrder

def forgeRefThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 1024

theorem forged_true : True := trivial

unsafe def injectForgedEntryImpl (entry : ObligationEntry) : CoreM Unit := do
  let env ← getEnv
  let privName := (((Name.mkStr3 "_private" "QuicksilverProofs" "Obligation").num 0).str "QuicksilverProofs").str "Obligation" |>.str "obligationExt"
  let ext ← ofExcept <| env.evalConst
    (SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry)) (← getOptions) privName
  modifyEnv fun e => ext.addEntry e entry

@[implemented_by injectForgedEntryImpl]
opaque injectForgedEntry (entry : ObligationEntry) : CoreM Unit

run_cmd do
  Elab.Command.liftCoreM <| injectForgedEntry { id := "forged.eval_const", thmName := ``forged_true }
  let env ← getEnv
  unless (getObligations env).any (fun e => e.id == "forged.eval_const") do
    throwError "expected forged entry to be present before audit"
  let hOf (n : Name) : UInt64 := (computeDefHash env n).getD 0
  let sha := "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
  let generated : Array GeneratedUnit := #[
    { unit := "dispatchInference", unitHash := sha, wholeUnit := true,
      termHashes := #[(``threads, hOf ``threads), (``forgeRefThreads, hOf ``forgeRefThreads)] }
  ]
  let ledger : Array LedgerObligation := #[
    { id := "forged.eval_const", unit := "dispatchInference", unitHash := sha,
      claim := .equiv ``threads ``forgeRefThreads, wholeUnit := true }
  ]
  let report ← Elab.Command.liftTermElabM (auditLedger ledger generated)
  match report.obligations.find? (fun r => r.id == "forged.eval_const") with
  | some { status := .refuted _, .. } => pure ()
  | other => throwError "forged evalConst entry must be refuted by auditLedger, got {repr other}"
EOF

expect_fail forge_probe_evalConst_non_theorem "is not a theorem" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

open Lean
open QuicksilverProofs.Obligation

def forgedNotATheorem : Nat := 42

unsafe def injectForgedDefImpl (entry : ObligationEntry) : CoreM Unit := do
  let env ← getEnv
  let privName := (((Name.mkStr3 "_private" "QuicksilverProofs" "Obligation").num 0).str "QuicksilverProofs").str "Obligation" |>.str "obligationExt"
  let ext ← ofExcept <| env.evalConst
    (SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry)) (← getOptions) privName
  modifyEnv fun e => ext.addEntry e entry

@[implemented_by injectForgedDefImpl]
opaque injectForgedDef (entry : ObligationEntry) : CoreM Unit

run_cmd do
  Elab.Command.liftCoreM <| injectForgedDef { id := "forged.non_thm", thmName := ``forgedNotATheorem }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[])
EOF

# 2. Exact claim defeq, tautology refutation, unitHash/termHash verification, and wholeUnit gate.
expect_pass claim_defeq_and_hash_semantics <<'EOF'
import Lean
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias
import QuicksilverProofs.GeneratedMathOrder
import QuicksilverProofs.HomologyLib

open QuicksilverProofs.Obligation
open QuicksilverProofs.MathOrder

def refThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 1024

def wrongThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 512

def specPairProp : Prop :=
  ∀ a b c d : Bool, QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c)

@[obligation "taut.le"]
theorem taut_le : threads 1 ≤ threads 1 := Nat.le_refl _

@[obligation "taut.or_false"]
theorem taut_or_false : threads 1 = threads 1 ∨ False := Or.inl rfl

@[obligation "taut.imp_true"]
theorem taut_imp_true : threads 1 = 0 → True := fun _ => trivial

@[obligation "taut.self_eq"]
theorem taut_self_eq (w : Nat) : threads w = threads w := rfl

@[obligation "taut.same_def_claim"]
theorem taut_same_def_claim (w : Nat) : threads w = threads w := rfl

@[obligation "taut.l04_trivial"]
theorem taut_l04 : QuicksilverProofs.HomologyLib.HomologyProved
    QuicksilverProofs.Mlx_v0_33_0_266a9bd01 "qs_rms_norm_mlx_bf16" "rms_norm" True :=
  trivial

def PhantomDef (_unused : Prop) (P : Prop) : Prop := P

@[obligation "taut.phantom_def"]
theorem taut_phantom : PhantomDef (threads 1 = refThreads 1) True := trivial

@[obligation "threads.equiv_whole"]
theorem threads_equiv_whole (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_legacy"]
theorem threads_equiv_legacy (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_bad_hash"]
theorem threads_equiv_bad_hash (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_invalid_hash"]
theorem threads_equiv_invalid_hash (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_tampered_term"]
theorem threads_equiv_tampered_term (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_missing_gen"]
theorem threads_equiv_missing_gen (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.diverges_whole"]
theorem threads_diverges_whole : ∃ w : Nat, threads w ≠ wrongThreads w :=
  ⟨7000, by decide⟩

@[obligation "guards.pair_spec"]
theorem guards_pair_spec : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[model "threads.model_only"]
theorem threads_model_only (w : Nat) : threads w = refThreads w := rfl

open Lean in
run_cmd do
  let env ← getEnv
  let hOf (n : Name) : UInt64 := (computeDefHash env n).getD 0
  let shaA := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let shaB := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  let shaC := "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
  let shaD := "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
  let generated : Array GeneratedUnit := #[
    { unit := "dispatchInference", unitHash := shaA, wholeUnit := true,
      termHashes := #[
        (``threads, hOf ``threads),
        (``refThreads, hOf ``refThreads),
        (``wrongThreads, hOf ``wrongThreads)
      ] },
    { unit := "dispatchInference_legacy", unitHash := shaB, wholeUnit := false,
      termHashes := #[(``threads, hOf ``threads), (``refThreads, hOf ``refThreads)] },
    { unit := "dispatchInference_tampered", unitHash := shaC, wholeUnit := true,
      termHashes := #[(``threads, hOf ``threads + 1), (``refThreads, hOf ``refThreads)] },
    { unit := "hasUnmodeledReplayAlias", unitHash := shaD, wholeUnit := true,
      termHashes := #[
        (``specPairProp, hOf ``specPairProp),
        (``QuicksilverProofs.Guards.pair, hOf ``QuicksilverProofs.Guards.pair)
      ] }
  ]
  let equivClaim := ObligationClaim.equiv ``threads ``refThreads
  let ledger : Array LedgerObligation := #[
    { id := "taut.le", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.or_false", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.imp_true", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.self_eq", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.same_def_claim", unit := "dispatchInference", unitHash := shaA,
      claim := .equiv ``threads ``threads, wholeUnit := true },
    { id := "taut.l04_trivial", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.phantom_def", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_whole", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_legacy", unit := "dispatchInference_legacy", unitHash := shaB, claim := equivClaim, wholeUnit := false },
    { id := "threads.equiv_bad_hash", unit := "dispatchInference", unitHash := shaB, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_invalid_hash", unit := "dispatchInference", unitHash := "not-a-sha256", claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_tampered_term", unit := "dispatchInference_tampered", unitHash := shaC, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_missing_gen", unit := "missingUnit", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.diverges_whole", unit := "dispatchInference", unitHash := shaA,
      claim := .diverges ``threads ``wrongThreads, wholeUnit := true },
    { id := "guards.pair_spec", unit := "hasUnmodeledReplayAlias", unitHash := shaD,
      claim := .spec ``specPairProp #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "threads.model_only", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true }
  ]
  let report ← Elab.Command.liftTermElabM (auditLedger ledger generated)
  let statusOf (id : String) : ObligationStatus :=
    match report.obligations.find? (fun r => r.id == id) with
    | some r => r.status
    | none => .refuted "missing"

  for id in #["taut.le", "taut.or_false", "taut.imp_true", "taut.self_eq", "taut.same_def_claim",
              "taut.l04_trivial", "taut.phantom_def", "threads.equiv_bad_hash",
              "threads.equiv_invalid_hash", "threads.equiv_tampered_term"] do
    match statusOf id with
    | .refuted _ => pure ()
    | other => throwError "expected {id} to be refuted, got {repr other}"

  for id in #["threads.equiv_legacy", "threads.equiv_missing_gen", "threads.model_only"] do
    match statusOf id with
    | .unverified _ => pure ()
    | other => throwError "expected {id} to be unverified, got {repr other}"

  for id in #["threads.equiv_whole", "threads.diverges_whole", "guards.pair_spec"] do
    match statusOf id with
    | .proved => pure ()
    | other => throwError "expected {id} to be proved, got {repr other}"

  unless report.models.any (fun m => m.id == "threads.model_only") do
    throwError "threads.model_only missing from report.models"
EOF

# 3. Mutual exclusion, same-module duplicate ID, and non-theorem rejection.
expect_fail reject_model_as_obligation "is tagged @\[model\] and cannot discharge" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[model "model.pair_copy"]
theorem model_pair_copy : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

attribute [obligation "fake.model_discharge"] model_pair_copy
EOF

expect_fail reject_same_module_dup_id "duplicate obligation id" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.same"]
theorem pair_a : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "dup.same"]
theorem pair_b : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

expect_fail reject_non_theorem "may only be applied to a theorem" <<'EOF'
import QuicksilverProofs.Obligation

@[obligation "bad.def"]
def notATheorem : Nat := 42
EOF

# 4. Cross-module duplicate @[obligation] and @[model] IDs across independent .oleans.
cat > "$work/DupObA.lean" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.cross_obligation"]
theorem cross_a : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

cat > "$work/DupObB.lean" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.cross_obligation"]
theorem cross_b : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/DupObA.olean" "$work/DupObA.lean"
"$LAKE_BIN" env lean -R "$work" -o "$work/DupObB.olean" "$work/DupObB.lean"

cat > "$work/CheckCrossDupOb.lean" <<'EOF'
import Lean
import DupObA
import DupObB

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupOb.lean" > "$work/CheckCrossDupOb.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate obligation id "dup.cross_obligation" across modules' "$work/CheckCrossDupOb.log"; then
  echo "FAIL: cross-module duplicate obligation id was not rejected!" >&2
  cat "$work/CheckCrossDupOb.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_obligation_id"

cat > "$work/DupModA.lean" <<'EOF'
import QuicksilverProofs.Obligation

@[model "dup.cross_model"]
theorem cross_m_a (x : Nat) : x + 0 = x := Nat.add_zero x
EOF

cat > "$work/DupModB.lean" <<'EOF'
import QuicksilverProofs.Obligation

@[model "dup.cross_model"]
theorem cross_m_b (x : Nat) : 0 + x = x := Nat.zero_add x
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/DupModA.olean" "$work/DupModA.lean"
"$LAKE_BIN" env lean -R "$work" -o "$work/DupModB.olean" "$work/DupModB.lean"

cat > "$work/CheckCrossDupMod.lean" <<'EOF'
import Lean
import DupModA
import DupModB

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupMod.lean" > "$work/CheckCrossDupMod.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate model id "dup.cross_model" across modules' "$work/CheckCrossDupMod.log"; then
  echo "FAIL: cross-module duplicate model id was not rejected!" >&2
  cat "$work/CheckCrossDupMod.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_model_id"

# 5. Verify PinnedTo is deleted and all inline @[model] theorems in QuicksilverProofs audit cleanly.
expect_fail reject_deleted_pinnedTo 'Unknown identifier `QuicksilverProofs.PinnedTo`' <<'EOF'
import QuicksilverProofs

theorem uses_deleted_pinnedTo : QuicksilverProofs.PinnedTo QuicksilverProofs.Mlx_v0_33_0_266a9bd01 True :=
  trivial
EOF

expect_pass quicksilver_models_audit <<'EOF'
import Lean
import QuicksilverProofs

open Lean in
run_cmd do
  let report ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
  if report.models.size < 57 then
    throwError "expected >= 57 inline @[model] theorems in QuicksilverProofs, got {report.models.size}"
EOF

# 6. Dual-IR-hash ir_equiv claims, reference-model refutations, hard integrity errors, and native_decide rejection.
cat > "$work/IrEquivFixture.lean" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

namespace Llvmlean.Equiv

structure IrFunc where
  id : Nat
  val : Nat
  deriving DecidableEq

structure LaunchRel where
  tag : Nat
  deriving DecidableEq

structure Case where
  h : Nat
  deriving DecidableEq

structure RefModel where
  rhoTag : Nat
  deriving DecidableEq

structure ConcreteInputs where
  x : Nat
  deriving DecidableEq

def PairEquivClaim (f g : IrFunc) (L : LaunchRel) (s : Case) : Prop :=
  f.val + L.tag + s.h = g.val + L.tag + s.h

def PairRefuteClaim (ρ : RefModel) (f g : IrFunc) (L : LaunchRel) (s : Case) (w : ConcreteInputs) : Prop :=
  f.val + ρ.rhoTag + L.tag + s.h + w.x ≠ g.val + ρ.rhoTag + L.tag + s.h + w.x

end Llvmlean.Equiv

namespace IrEquivTest

open Llvmlean.Equiv
open QuicksilverProofs.Obligation

def qsLoop : IrFunc := { id := 1, val := 42 }
def mlxLoop : IrFunc := { id := 2, val := 42 }
def mlxDiff : IrFunc := { id := 3, val := 99 }
def relRms : LaunchRel := { tag := 7 }
def caseLoop : Case := { h := 8192 }
def rhoRef : RefModel := { rhoTag := 1 }
def witness0 : ConcreteInputs := { x := 5 }

@[obligation "rms_norm_bf16/looped/H8192_ls1024_w1_res0"]
theorem equiv_rms_looped : PairEquivClaim qsLoop mlxLoop relRms caseLoop := by
  unfold PairEquivClaim; decide +kernel

@[obligation "rms_norm_bf16/single/H256_diff"]
theorem refute_rms_diff : PairRefuteClaim rhoRef qsLoop mlxDiff relRms caseLoop witness0 := by
  unfold PairRefuteClaim; decide +kernel

@[obligation "rms_norm_bf16/forged_refute"]
theorem forged_refute_taut : True := trivial

@[obligation "rms_norm_bf16/forged_equiv"]
theorem forged_equiv_taut : True := trivial

@[obligation "rms_norm_bf16/bad_rho_refute"]
theorem bad_rho_refute : PairRefuteClaim rhoRef qsLoop mlxDiff relRms caseLoop witness0 := by
  unfold PairRefuteClaim; decide +kernel

@[obligation "rms_norm_bf16/degenerate"]
theorem deg_equiv : PairEquivClaim qsLoop qsLoop relRms caseLoop := by
  unfold PairEquivClaim; decide +kernel

def rmsCaveats : Array String :=
  #[nanPropagationCaveat, gpuLoweringPrecisionCaveat]

def testUnitHash : String := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
def testQsHash : String := "1111111111111111111111111111111111111111111111111111111111111111"
def testMlxHash : String := "2222222222222222222222222222222222222222222222222222222222222222"
def testCommitSha : String := "0123456789abcdef0123456789abcdef01234567"
def otherCommitSha : String := "fedcba9876543210fedcba9876543210fedcba98"
def testWorkflowId : String := "quicksilver-ai/quicksilver/.github/workflows/verdict.yml@refs/heads/main"
def testBinSha : String := "9999999999999999999999999999999999999999999999999999999999999999"

def testEmptyFd : FirstDiff := {
  cell := { buf := "out", idx := 0 }, path := #[]
  qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }
  mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" }
}

def testCaveatCtx : CaveatAuditContext := {
  commitSha := testCommitSha
  expectedWorkflowIdentity := testWorkflowId
  currentRunId := some "run-1001"
}

def rmsCaveatRegistry : Array CaveatRegistryEntry := #[
  { id := nanPropagationCaveat, irDialect := "air", requiresOpFamily := true, requiresShape := false
    familyTests := #[
      { opFamily := "rms_norm", tests := #["caveat:nan_rmsnorm"] },
      { opFamily := "softmax", tests := #["caveat:nan_softmax"] }
    ] },
  { id := gpuLoweringPrecisionCaveat, irDialect := "air", requiresOpFamily := true, requiresShape := true
    globalTests := #["caveat:air_fmuladd_fusion", "caveat:air_subnormal_flush"]
    familyTests := #[
      { opFamily := "rms_norm", shape := some "H8192_ls1024_w1_res0", tests := #["caveat:precision_rmsnorm_H8192"] },
      { opFamily := "softmax", shape := some "S1", tests := #["caveat:precision_softmax_S1"] }
    ] }
]

def deviceProv : CaveatTestProvenance :=
  .attestedDeviceFragment "dev-run-42" testCommitSha testBinSha testWorkflowId true

def ciProv : CaveatTestProvenance :=
  .sameCiRun "run-1001" testCommitSha testWorkflowId

def rmsCaveatTestsPassed : Array CaveatTestResult := #[
  { testId := "caveat:nan_rmsnorm", status := .passed, provenance := some deviceProv },
  { testId := "caveat:precision_rmsnorm_H8192", status := .passed, provenance := some deviceProv },
  { testId := "caveat:air_fmuladd_fusion", status := .passed, provenance := some deviceProv },
  { testId := "caveat:air_subnormal_flush", status := .passed, provenance := some ciProv }
]

def rmsProofGateOk : Array ProofGateRecord := #[
  { name := `IrEquivTest.equiv_rms_looped
    pairId := "qs_rms__rms_looped"
    opFamily := "rms_norm"
    provedShape := "H8192_ls1024_w1_res0"
    claimKind := allFloatModels
    axioms := #[`propext, `Quot.sound]
    verdict := .ok
    commitSha := testCommitSha
    runId := "run-1001"
    workflowIdentity := testWorkflowId }
]

def mkRmsOb : LedgerObligation := {
  id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
  unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
  unitHash := testUnitHash, wholeUnit := true
  qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
  opFamily := some "rms_norm", provedShape := some "H8192_ls1024_w1_res0"
  pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
  caveats := rmsCaveats
  claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
}

/-- A lawful_float_models row: the same pair, with the float-laws caveat. The test registry gives
    that caveat one covering probe; the real registry gives none until the probe PR. -/
def lawRegistry : Array CaveatRegistryEntry := rmsCaveatRegistry.push
  { id := floatLawsCaveat, irDialect := "air", requiresOpFamily := false, globalTests := #["caveat:float_laws_probe"] }
def lawCaveats : Array String := rmsCaveats.push floatLawsCaveat
def lawfulOb : LedgerObligation := { mkRmsOb with claimKind := some lawfulFloatModels, caveats := lawCaveats }
def lawProofGateOk : Array ProofGateRecord := rmsProofGateOk.map fun r => { r with claimKind := lawfulFloatModels }

def mkBaseGen (env : Lean.Environment) (unitHash qsHash mlxHash fileHash outHash : String)
    (fd : FirstDiff) : Lean.Elab.Command.CommandElabM (Array GeneratedUnit) := do
  let hashOf (n : Lean.Name) : Lean.Elab.Command.CommandElabM UInt64 := do
    match computeDefHash env n with
    | some h => pure h
    | none => throwError "missing def hash for {n}"
  let ths : Array (Lean.Name × UInt64) := #[
    (`IrEquivTest.qsLoop, ← hashOf `IrEquivTest.qsLoop),
    (`IrEquivTest.mlxLoop, ← hashOf `IrEquivTest.mlxLoop),
    (`IrEquivTest.mlxDiff, ← hashOf `IrEquivTest.mlxDiff),
    (`IrEquivTest.relRms, ← hashOf `IrEquivTest.relRms),
    (`IrEquivTest.caseLoop, ← hashOf `IrEquivTest.caseLoop),
    (`IrEquivTest.rhoRef, ← hashOf `IrEquivTest.rhoRef),
    (`IrEquivTest.witness0, ← hashOf `IrEquivTest.witness0)
  ]
  return #[
    { unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      leanFileSha256 := some fileHash, outTermHashes := some (outHash, outHash)
      opFamily := some "rms_norm", provedShape := some "H8192_ls1024_w1_res0"
      caveats := some rmsCaveats },
    { unit := "rms_norm_bf16/single/H256_diff", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      leanFileSha256 := some fileHash
      opFamily := some "rms_norm", provedShape := some "H256_diff"
      caveats := some rmsCaveats },
    { unit := "rms_norm_bf16/unverified_pair", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      firstDiffReason := some "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)"
      firstDiff := some fd, searchSummaryFile := some "search/rms_unverified.json"
      opFamily := some "rms_norm", provedShape := some "H256_diff"
      caveats := some rmsCaveats }
  ]

def mkDefaultGen (env : Lean.Environment) : Lean.Elab.Command.CommandElabM (Array GeneratedUnit) :=
  mkBaseGen env testUnitHash testQsHash testMlxHash testQsHash testQsHash testEmptyFd

/-- The default generator output with the lawful row's caveats on its unit. -/
def mkLawfulGen (env : Lean.Environment) : Lean.Elab.Command.CommandElabM (Array GeneratedUnit) := do
  return (← mkDefaultGen env).map fun g =>
    if g.unit == lawfulOb.unit then { g with caveats := some lawCaveats } else g

end IrEquivTest
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/IrEquivFixture.olean" "$work/IrEquivFixture.lean"
IR_LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)"

run_ir_pass() {
  local name="$1"
  cat > "$work/$name.lean"
  if ! LEAN_PATH="$IR_LEAN_PATH" "$LAKE_BIN" env lean "$work/$name.lean" > "$work/$name.log" 2>&1; then
    echo "FAIL (expected pass): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "PASS: $name"
}

run_ir_fail() {
  local name="$1"
  local pat="$2"
  cat > "$work/$name.lean"
  local rc=0
  LEAN_PATH="$IR_LEAN_PATH" "$LAKE_BIN" env lean "$work/$name.lean" > "$work/$name.log" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]] || ! grep -qF "$pat" "$work/$name.log"; then
    echo "FAIL (expected hard error '$pat'): $name (rc=$rc)" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "REJECTED AS EXPECTED: $name"
}

run_ir_pass ir_equiv_dual_hash_and_refutation <<'EOF'
import Lean
import IrEquivFixture

open Lean QuicksilverProofs.Obligation IrEquivTest

run_cmd do
  let env ← getEnv
  let fileHash := "4444444444444444444444444444444444444444444444444444444444444444"
  let outHash  := "5555555555555555555555555555555555555555555555555555555555555555"

  let fd : FirstDiff := {
    cell := { buf := "out", idx := 0 }
    path := #[1, 0, 0]
    qs := { head := "call air.rsqrt.f32", fn := "qs_rms_norm_mlx_bf16", block := "bb4", inst := 12, ssa := "%153", dbg := some "qs_ops.metal:100:5" }
    mlx := { head := "fpext bfloat", fn := "rms_single_row", block := "bb2", inst := 9, ssa := "%86", dbg := some "rms_norm.metal:80:7" }
  }
  let gen ← mkBaseGen env testUnitHash testQsHash testMlxHash fileHash outHash fd
  let refOk : IrRefutation := { rhoId := "ref:rho_v1_l2r_cr", rhoDef := `IrEquivTest.rhoRef, witnessDef := `IrEquivTest.witness0 }
  let refBadRho : IrRefutation := { rhoId := "custom_rho", rhoDef := `IrEquivTest.rhoRef, witnessDef := `IrEquivTest.witness0 }

  let ledger : Array LedgerObligation := #[
    mkRmsOb,
    { id := "rms_norm_bf16/single/H256_diff", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
      opFamily := some "rms_norm", provedShape := some "H256_diff", caveats := rmsCaveats
      pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/missing_witness", unit := "rms_norm_bf16/unverified_pair"
      unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
      opFamily := some "rms_norm", provedShape := some "H256_diff", caveats := rmsCaveats
      pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/forged_refute", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
      opFamily := some "rms_norm", provedShape := some "H256_diff", caveats := rmsCaveats
      pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/bad_rho_refute", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
      opFamily := some "rms_norm", provedShape := some "H256_diff", caveats := rmsCaveats
      pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refBadRho) },
    { id := "rms_norm_bf16/absent_unit", unit := "rms_norm_bf16/not_generated"
      unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
      opFamily := some "gemv", provedShape := some "H4096", caveats := rmsCaveats
      pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none }
  ]

  let report ← Elab.Command.liftTermElabM
    (auditLedger ledger gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) rmsProofGateOk)
  let findRes (id : String) : Elab.Command.CommandElabM ObligationAuditResult := do
    match report.obligations.find? (fun r => r.id == id) with
    | some r => pure r
    | none => throwError "missing audit result for {id}"

  -- Invariant: for irEquiv, every `.refuted` result MUST be a reference_model counterexample.
  for r in report.obligations do
    if let .refuted _ := r.status then
      unless r.refutationScope == some "reference_model" do
        throwError "non-counterexample reached status refuted: {repr r}"
    unless r.caveats == rmsCaveats && r.irDialect == some "air" && r.opFamily.isSome do
      throwError "missing caveat metadata on ir_equiv result: {repr r}"

  let r1 ← findRes "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
  unless r1.status == .proved && r1.qsIrHash == some testQsHash && r1.mlxIrHash == some testMlxHash
      && r1.leanFileSha256 == some fileHash && r1.outTermHashes == some (outHash, outHash)
      && r1.refutationScope == none && r1.caveatTestsPassed.size == 4 do
    throwError "expected proved with dual hashes and 4 covering tests for r1, got {repr r1}"

  let r2 ← findRes "rms_norm_bf16/single/H256_diff"
  unless r2.status == .refuted "ref:rho_v1_l2r_cr"
      && r2.refutationScope == some "reference_model"
      && r2.witnessDef == some `IrEquivTest.witness0
      && r2.thmName == some `IrEquivTest.refute_rms_diff do
    throwError "expected reference_model refutation for r2, got {repr r2}"

  let r3 ← findRes "rms_norm_bf16/missing_witness"
  match r3.status with
  | .unverified reason =>
    unless reason == "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)"
        && r3.firstDiff == some fd
        && r3.searchSummaryFile == some "search/rms_unverified.json"
        && r3.refutationScope == none do
      throwError "unexpected unverified metadata for r3: {repr r3}"
  | other => throwError "expected unverified for r3, got {repr other}"

  for id in ["rms_norm_bf16/forged_refute", "rms_norm_bf16/bad_rho_refute", "rms_norm_bf16/absent_unit"] do
    let r ← findRes id
    match r.status with
    | .unverified _ =>
      unless r.refutationScope == none do
        throwError "expected refutationScope=none for {id}"
    | other => throwError "expected unverified for {id}, got {repr other}"
EOF

run_ir_fail reject_ir_stale_unit_hash "STALE HASH / RE-CHECK REQUIRED" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let staleHash := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with unitHash := staleHash }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_stale_qs_ir_hash "qs_ir_hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let badHash := "3333333333333333333333333333333333333333333333333333333333333333"
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with qsIrHash := some badHash }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_stale_mlx_ir_hash "mlx_ir_hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let badHash := "3333333333333333333333333333333333333333333333333333333333333333"
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with mlxIrHash := some badHash }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_ir_hashes "AUDIT INTEGRITY ERROR" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with qsIrHash := none, mlxIrHash := none }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_term_hash_mismatch "term hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen : Array GeneratedUnit := #[{
    unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unitHash := testUnitHash, wholeUnit := true
    qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
    opFamily := some "rms_norm", provedShape := some "H8192_ls1024_w1_res0", caveats := some rmsCaveats
    termHashes := #[(`IrEquivTest.qsLoop, 0), (`IrEquivTest.mlxLoop, 0), (`IrEquivTest.relRms, 0), (`IrEquivTest.caseLoop, 0)]
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger #[mkRmsOb] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_forged_equiv "not definitionally equal to PairEquivClaim" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with id := "rms_norm_bf16/forged_equiv" }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_degenerate_same_def "degenerate ir_equiv claim" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let degOb := { mkRmsOb with
    id := "rms_norm_bf16/degenerate"
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.qsLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[degOb] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

# 7. Caveat requirements, generator binding, caveat registry integrity, provenance checks, and NaN-only notes.
run_ir_pass caveat_test_outcomes_and_nan_note <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest

run_cmd do
  let env ← getEnv
  let gen ← mkDefaultGen env
  let obProved := mkRmsOb

  let hasSubstr (haystack needle : String) : Bool :=
    (haystack.splitOn needle).length > 1

  let expectUnverified (label : String) (substr : String) (rep : AuditReport) :
      Elab.Command.CommandElabM Unit := do
    match rep.obligations[0]? with
    | some r =>
      match r.status with
      | .unverified reason =>
        unless hasSubstr reason substr && r.caveats == rmsCaveats && r.refutationScope == none do
          throwError "{label}: expected unverified containing '{substr}', got {repr r}"
      | other => throwError "{label}: expected unverified, got {repr other}"
    | none => throwError "{label}: missing result"

  let withProv (targetId : String) (prov : Option CaveatTestProvenance) : Array CaveatTestResult :=
    rmsCaveatTestsPassed.map fun t => if t.testId == targetId then { t with provenance := prov } else t

  -- 7a. Missing caveat test results (e.g. headless CI) MUST block `.proved` -> `.unverified`.
  expectUnverified "7a_empty_tests" "missing from test results"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry #[] (some testCaveatCtx) rmsProofGateOk))

  -- 7b. Missing provenance context MUST block `.proved` -> `.unverified`.
  expectUnverified "7b_missing_ctx" "audit context"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed none rmsProofGateOk))

  -- 7c. An `unverified` covering test MUST block `.proved` -> `.unverified`.
  let testsUnv := rmsCaveatTestsPassed.map fun t =>
    if t.testId == "caveat:precision_rmsnorm_H8192" then { t with status := .unverified "no GPU runner" } else t
  expectUnverified "7c_unverified_test" "caveat:precision_rmsnorm_H8192"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry testsUnv (some testCaveatCtx) rmsProofGateOk))

  -- 7d. A `failed` covering test MUST block `.proved` -> `.unverified` (never `.refuted`).
  let testsFail := rmsCaveatTestsPassed.map fun t =>
    if t.testId == "caveat:nan_rmsnorm" then { t with status := .failed "bit mismatch on quiet NaN" } else t
  expectUnverified "7d_failed_test" "failed in this run"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry testsFail (some testCaveatCtx) rmsProofGateOk))

  -- 7e. Passing test WITHOUT provenance MUST block `.proved` -> `.unverified`.
  let testsNoProv := rmsCaveatTestsPassed.map fun t => { t with provenance := none }
  expectUnverified "7e_no_provenance" "missing accepted provenance"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry testsNoProv (some testCaveatCtx) rmsProofGateOk))

  -- 7f. Device fragment for a DIFFERENT commit MUST NOT count -> `.unverified`.
  expectUnverified "7f_device_wrong_commit" "!= audit commit"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:nan_rmsnorm" (some (.attestedDeviceFragment "dev-run-42" otherCommitSha testBinSha testWorkflowId true)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7g. Unverified device fragment attestation MUST NOT count -> `.unverified`.
  expectUnverified "7g_unverified_attestation" "attestation is not verified"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:nan_rmsnorm" (some (.attestedDeviceFragment "dev-run-42" testCommitSha testBinSha testWorkflowId false)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7h. Wrong workflow identity on `same_ci_run` MUST NOT count -> `.unverified`.
  expectUnverified "7h_ci_wrong_workflow" "same_ci_run workflow"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:air_subnormal_flush" (some (.sameCiRun "run-1001" testCommitSha "fork/evil/.github/workflows/verdict.yml@refs/heads/evil")))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7i. Wrong workflow identity on `attested_device_fragment` (kills M2).
  expectUnverified "7i_device_wrong_workflow" "device fragment workflow"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:nan_rmsnorm" (some (.attestedDeviceFragment "dev-run-42" testCommitSha testBinSha "fork/evil/.github/workflows/verdict.yml@refs/heads/evil" true)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7j. Invalid `test_binary_sha256` on `attested_device_fragment` (kills M3).
  expectUnverified "7j_device_bad_bin_sha" "invalid test_binary_sha256"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:nan_rmsnorm" (some (.attestedDeviceFragment "dev-run-42" testCommitSha "not-a-sha256" testWorkflowId true)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7k. `same_ci_run` with missing `ctx.currentRunId` MUST NOT count (Blocking #2).
  let ctxNoRunId : CaveatAuditContext := { testCaveatCtx with currentRunId := none }
  let allCiOldRun := rmsCaveatTestsPassed.map fun t =>
    { t with provenance := some (.sameCiRun "old-run-7" testCommitSha testWorkflowId) }
  expectUnverified "7k_ci_no_ctx_run_id" "requires current_run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry allCiOldRun (some ctxNoRunId) rmsProofGateOk))

  -- 7l. `same_ci_run` with mismatched `run_id` MUST NOT count (Blocking #2 / kills M1).
  expectUnverified "7l_ci_wrong_run_id" "!= current run"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:air_subnormal_flush" (some (.sameCiRun "old-run-7" testCommitSha testWorkflowId)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7m. `same_ci_run` with wrong `commit_sha` MUST NOT count (kills M13).
  expectUnverified "7m_ci_wrong_commit" "same_ci_run commit"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:air_subnormal_flush" (some (.sameCiRun "run-1001" otherCommitSha testWorkflowId)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7n. Empty `run_id` on `same_ci_run` (kills M4) and `attested_device_fragment` (kills M5).
  expectUnverified "7n_ci_empty_run_id" "same_ci_run has empty run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:air_subnormal_flush" (some (.sameCiRun "" testCommitSha testWorkflowId)))
      (some testCaveatCtx) rmsProofGateOk))

  expectUnverified "7n_device_empty_run_id" "device fragment has empty run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry
      (withProv "caveat:nan_rmsnorm" (some (.attestedDeviceFragment "" testCommitSha testBinSha testWorkflowId true)))
      (some testCaveatCtx) rmsProofGateOk))

  -- 7o. Proved candidate with generator-bound unmapped op_family (`gemv`) or unmapped proved_shape (`H4096`)
  --     MUST NOT count as `.proved` (even when `globalTests` are present).
  let genGemv := gen.map fun g =>
    if g.unit == obProved.unit then { g with opFamily := some "gemv", provedShape := some "H4096" } else g
  let obGemv := { obProved with opFamily := some "gemv", provedShape := some "H4096" }
  let pgGemv := rmsProofGateOk.map fun r => { r with opFamily := "gemv", provedShape := "H4096" }
  expectUnverified "7o_unmapped_family" "has no covering unit tests registered for op_family 'gemv'"
    (← Elab.Command.liftTermElabM (auditLedger #[obGemv] genGemv rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgGemv))

  let genOtherShape := gen.map fun g =>
    if g.unit == obProved.unit then { g with provedShape := some "H4096_ls1024_w1_res0" } else g
  let obOtherShape := { obProved with provedShape := some "H4096_ls1024_w1_res0" }
  let pgOtherShape := rmsProofGateOk.map fun r => { r with provedShape := "H4096_ls1024_w1_res0" }
  expectUnverified "7o_unmapped_shape" "shape 'H4096_ls1024_w1_res0'"
    (← Elab.Command.liftTermElabM (auditLedger #[obOtherShape] genOtherShape rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgOtherShape))

  -- 7p. Generator `caveat_notes` merge (kills M10) and NaN-only note on term diff stays `.unverified`
  --     (never turns into `.proved` and never becomes `.refuted`).
  let ledgerNote := "nan_only_difference: ledger note"
  let genNote := "nan_only_difference: generator payload differs under ref:rho_v1_l2r_cr"
  let genWithNote := gen.map fun g =>
    if g.unit == "rms_norm_bf16/unverified_pair" then { g with caveatNotes := #[genNote] } else g
  let obNanNote : LedgerObligation := {
    id := "rms_norm_bf16/nan_note_diff", unit := "rms_norm_bf16/unverified_pair"
    unitHash := testUnitHash, wholeUnit := true, qsIrHash := some testQsHash, mlxIrHash := some testMlxHash
    opFamily := some "rms_norm", provedShape := some "H256_diff", caveats := rmsCaveats, caveatNotes := #[ledgerNote]
    pairId := some "qs_rms__rms_looped", claimKind := some allFloatModels
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }
  let repNan ← Elab.Command.liftTermElabM
    (auditLedger #[obNanNote] genWithNote rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) rmsProofGateOk)
  match repNan.obligations[0]? with
  | some r =>
    match r.status with
    | .unverified _ =>
      unless r.caveatNotes == #[ledgerNote, genNote] && r.refutationScope == none && r.caveats == rmsCaveats do
        throwError "unexpected merged caveat_notes on NaN-note row: {repr r}"
    | other => throwError "NaN-only note must never turn term diff into proved/refuted, got {repr other}"
  | none => throwError "missing result for repNan"

  -- 8. Proof-gate sole-source checks: ir_equiv MUST stay `.unverified` without a matching `ok`
  --    record in `proof-gate.json` (direct Lean-env -> `.proved` path deleted).
  expectUnverified "8a_no_proof_gate_records" "no matching record in proof-gate.json"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx)))

  let pgWrongName := rmsProofGateOk.map fun r => { r with name := `IrEquivTest.other_thm }
  expectUnverified "8b_pg_wrong_name" "no matching record in proof-gate.json"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongName))

  let pgRefused := rmsProofGateOk.map fun r => { r with verdict := .refused "forbidden axiom sorryAx" }
  expectUnverified "8c_pg_refused" "proof-gate refused"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgRefused))

  let pgWrongFam := rmsProofGateOk.map fun r => { r with opFamily := "softmax" }
  expectUnverified "8d_pg_wrong_op_family" "proof-gate op_family"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongFam))

  let pgWrongShape := rmsProofGateOk.map fun r => { r with provedShape := "H256" }
  expectUnverified "8e_pg_wrong_shape" "proof-gate proved_shape"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongShape))

  let pgWrongCommit := rmsProofGateOk.map fun r => { r with commitSha := otherCommitSha }
  expectUnverified "8f_pg_wrong_commit" "proof-gate commit_sha"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongCommit))

  let pgWrongRun := rmsProofGateOk.map fun r => { r with runId := "old-run-9" }
  expectUnverified "8g_pg_wrong_run_id" "proof-gate run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongRun))

  let allDeviceTests := rmsCaveatTestsPassed.map fun t => { t with provenance := some deviceProv }
  expectUnverified "8h_pg_missing_ctx_run_id" "proof-gate check requires current_run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry allDeviceTests (some ctxNoRunId) rmsProofGateOk))

  let pgWrongWf := rmsProofGateOk.map fun r => { r with workflowIdentity := "fork/evil/.github/workflows/ci.yml@refs/heads/evil" }
  expectUnverified "8i_pg_wrong_workflow" "proof-gate workflow_identity"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgWrongWf))

  -- 8j. The ledger does not judge axioms: the proof gate is the only judge of a generated theorem
  --     (which lives only in the gate's build), and `verdict == ok` decides. An ok record of this
  --     run listing Lean.ofReduceBool and the theorem's own native_decide axiom gives `.proved`,
  --     and the row's `axioms` are the record's list (trusted by same-run provenance). The same
  --     record from another run stays unverified (8g).
  let nativeAxioms := #[`Lean.ofReduceBool, `IrEquivTest.equiv_rms_looped._native.native_decide.ax_1_1]
  let pgNative := rmsProofGateOk.map fun r => { r with axioms := nativeAxioms }
  let repNative ← Elab.Command.liftTermElabM
    (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) pgNative)
  match repNative.obligations[0]? with
  | some r =>
    unless r.status == .proved && r.axioms == nativeAxioms do
      throwError "8j_pg_ok_decides: expected proved with the record's axioms {nativeAxioms}, got {repr r}"
  | none => throwError "8j_pg_ok_decides: missing result"
  expectUnverified "8j_pg_ok_other_run" "proof-gate run_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed
      (some testCaveatCtx) (pgNative.map fun r => { r with runId := "old-run-9" })))

  -- 9. Proof-gate v2 labels: the record's pair_id and claim_kind must equal the row's. A refused
  --    record carries no labels and is still valid. A lawful row is proved only when the
  --    float-laws caveat's covering probe passed in this run.
  expectUnverified "9a_pg_wrong_pair_id" "proof-gate pair_id"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed
      (some testCaveatCtx) (rmsProofGateOk.map fun r => { r with pairId := "qs_other__rms_looped" })))
  expectUnverified "9b_pg_lawful_for_all_row" "proof-gate claim_kind"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed
      (some testCaveatCtx) lawProofGateOk))
  let pgRefusedBare := rmsProofGateOk.map fun r =>
    { r with verdict := .refused "statement is not in claim form", pairId := "", opFamily := "", provedShape := "", claimKind := "" }
  expectUnverified "9c_pg_refused_without_labels" "proof-gate refused"
    (← Elab.Command.liftTermElabM (auditLedger #[obProved] gen rmsCaveatRegistry rmsCaveatTestsPassed
      (some testCaveatCtx) pgRefusedBare))
  let genLaw ← mkLawfulGen (← getEnv)
  let probe (status : CaveatTestStatus) : CaveatTestResult :=
    { testId := "caveat:float_laws_probe", status, provenance := some ciProv }
  let expectLawUnverified (label substr : String) (rep : AuditReport) : Elab.Command.CommandElabM Unit := do
    let some r := rep.obligations[0]? | throwError "{label}: missing result"
    let .unverified reason := r.status | throwError "{label}: expected unverified, got {repr r.status}"
    unless hasSubstr reason substr && r.caveats == lawCaveats && r.claimKind == some lawfulFloatModels do
      throwError "{label}: expected unverified lawful row containing '{substr}', got {reason}"
  expectLawUnverified "9d_lawful_probe_missing" "covering test 'caveat:float_laws_probe' missing"
    (← Elab.Command.liftTermElabM (auditLedger #[lawfulOb] genLaw lawRegistry rmsCaveatTestsPassed
      (some testCaveatCtx) lawProofGateOk))
  expectLawUnverified "9e_lawful_probe_failed" "covering test 'caveat:float_laws_probe' failed"
    (← Elab.Command.liftTermElabM (auditLedger #[lawfulOb] genLaw lawRegistry
      (rmsCaveatTestsPassed.push (probe (.failed "L2 at -0"))) (some testCaveatCtx) lawProofGateOk))
  expectLawUnverified "9f_all_record_for_lawful_row" "proof-gate claim_kind"
    (← Elab.Command.liftTermElabM (auditLedger #[lawfulOb] genLaw lawRegistry
      (rmsCaveatTestsPassed.push (probe .passed)) (some testCaveatCtx) rmsProofGateOk))
  let repLaw ← Elab.Command.liftTermElabM (auditLedger #[lawfulOb] genLaw lawRegistry
    (rmsCaveatTestsPassed.push (probe .passed)) (some testCaveatCtx) lawProofGateOk)
  match repLaw.obligations[0]? with
  | some r =>
    unless r.status == .proved && r.claimKind == some lawfulFloatModels && r.pairId == some "qs_rms__rms_looped" &&
        r.caveatTestsPassed.contains "caveat:float_laws_probe" do
      throwError "9g_lawful_proved: expected proved, lawful, with the probe passed, got {repr r}"
  | none => throwError "9g_lawful_proved: missing result"
  IO.println "PASS: 9g_lawful_proved"
EOF

run_ir_fail reject_ir_spoofed_op_family "op_family mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  -- Blocking #1 probe: RMSNorm unit claiming op_family="softmax" with only softmax + global tests passed.
  let spoofTests : Array CaveatTestResult := #[
    { testId := "caveat:nan_softmax", status := .passed, provenance := some deviceProv },
    { testId := "caveat:precision_softmax_S1", status := .passed, provenance := some deviceProv },
    { testId := "caveat:air_fmuladd_fusion", status := .passed, provenance := some deviceProv },
    { testId := "caveat:air_subnormal_flush", status := .passed, provenance := some ciProv }
  ]
  let ob := { mkRmsOb with opFamily := some "softmax", provedShape := some "S1" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[ob] gen rmsCaveatRegistry spoofTests (some testCaveatCtx))
EOF

run_ir_fail reject_ir_spoofed_proved_shape "proved_shape mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let ob := { mkRmsOb with provedShape := some "S1" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[ob] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx))
EOF

run_ir_fail reject_ir_gen_missing_op_family "generator entry requires op_family" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen := (← mkDefaultGen (← getEnv)).map fun g => { g with opFamily := none }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[mkRmsOb] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx))
EOF

run_ir_fail reject_ir_gen_missing_proved_shape "generator entry requires proved_shape" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen := (← mkDefaultGen (← getEnv)).map fun g => { g with provedShape := none }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[mkRmsOb] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx))
EOF

run_ir_fail reject_ir_gen_missing_caveats "generator entry requires caveats" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen := (← mkDefaultGen (← getEnv)).map fun g => { g with caveats := none }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[mkRmsOb] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx))
EOF

run_ir_fail reject_ir_missing_nan_caveat "missing required caveat 'nan_propagation_not_covered'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with caveats := #[gpuLoweringPrecisionCaveat] }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_precision_caveat "missing required caveat 'gpu_lowering_precision_not_covered'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with caveats := #[nanPropagationCaveat] }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_unsupported_dialect "unsupported ir_dialect 'ptx'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with irDialect := "ptx" }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_op_family "requires non-empty op_family" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with opFamily := none }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_proved_shape "requires non-empty proved_shape" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with provedShape := none }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_unregistered_caveat "is not registered in caveat registry" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with caveats := rmsCaveats.push "mystery_caveat" }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

# The float-laws caveat is not in the real registry until its probes land: a lawful row then names
# an unregistered caveat and the audit fails, so nothing is proved.
run_ir_fail reject_ir_lawful_unregistered_caveat "caveat 'float_laws_assumed' is not registered" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkLawfulGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[lawfulOb] gen rmsCaveatRegistry rmsCaveatTestsPassed (some testCaveatCtx) lawProofGateOk)
EOF

run_ir_fail reject_ir_lawful_without_caveat "is required exactly when claim_kind is 'lawful_float_models'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with claimKind := some lawfulFloatModels }] gen lawRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_all_models_with_float_laws "is required exactly when claim_kind is 'lawful_float_models'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkLawfulGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with caveats := lawCaveats }] gen lawRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_pair_id "requires non-empty pair_id" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with pairId := none }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_missing_claim_kind "requires claim_kind" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with claimKind := none }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_unknown_claim_kind "unknown claim_kind 'some_float_models'" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with claimKind := some "some_float_models" }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_invalid_caveat_context "invalid caveat audit context commit_sha" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badCtx : CaveatAuditContext := { commitSha := "not-a-git-sha", expectedWorkflowIdentity := testWorkflowId }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] (some badCtx))
EOF

run_ir_fail reject_empty_context_workflow "expected_workflow_identity must be non-empty" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badCtx : CaveatAuditContext := { commitSha := testCommitSha, expectedWorkflowIdentity := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] (some badCtx))
EOF

run_ir_fail reject_empty_context_run_id "current_run_id must be non-empty" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badCtx : CaveatAuditContext := { commitSha := testCommitSha, expectedWorkflowIdentity := testWorkflowId, currentRunId := some "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] (some badCtx))
EOF

run_ir_fail reject_ir_duplicate_caveat "duplicate caveat id" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen ← mkDefaultGen (← getEnv)
  let _ ← Elab.Command.liftTermElabM (auditLedger #[{ mkRmsOb with caveats := #[nanPropagationCaveat, nanPropagationCaveat, gpuLoweringPrecisionCaveat] }] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_ir_gen_caveats_mismatch "caveats mismatch between ledger and generator" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let gen := (← mkDefaultGen (← getEnv)).map fun g => { g with caveats := some #[nanPropagationCaveat] }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[mkRmsOb] gen rmsCaveatRegistry rmsCaveatTestsPassed)
EOF

run_ir_fail reject_duplicate_registry_entry "duplicate caveat registry entry" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let dupReg := rmsCaveatRegistry.push rmsCaveatRegistry[0]!
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] dupReg #[])
EOF

run_ir_fail reject_duplicate_caveat_test_result "duplicate caveat test result" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let dupTests := rmsCaveatTestsPassed.push rmsCaveatTestsPassed[0]!
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry dupTests)
EOF

run_ir_fail reject_pg_duplicate_name "duplicate proof-gate record" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let dupPg := rmsProofGateOk.push rmsProofGateOk[0]!
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none dupPg)
EOF

run_ir_fail reject_pg_bad_commit_sha "has invalid commit_sha" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with commitSha := "not-a-sha" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_empty_run_id "has empty run_id" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with runId := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_anonymous_name "has anonymous theorem name" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with name := Name.anonymous }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_empty_op_family "has empty op_family" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with opFamily := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_empty_pair_id "has empty pair_id" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with pairId := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_unknown_claim_kind "has unknown claim_kind ''" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with claimKind := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_empty_proved_shape "has empty proved_shape" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with provedShape := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

run_ir_fail reject_pg_empty_workflow_identity "has empty workflow_identity" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let badPg := rmsProofGateOk.map fun r => { r with workflowIdentity := "" }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[] rmsCaveatRegistry #[] none badPg)
EOF

expect_fail reject_native_decide_obligation "forbidden assumption" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

@[obligation "bad.native_decide"]
theorem uses_native_decide : (1 + 1 == 2) = true := by native_decide

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

echo "ALL OBLIGATION ATTRIBUTE & CLAIM-DEFEQ AUDIT TESTS PASSED"
