/-
  Obligation.lean — Private persistent Lean 4 attributes `@[obligation "id"]` and
  `@[model "id"]` plus claim-defeq, hash-verified audit checking (Epic #238, VL-B #241, #298).

  Root-cause invariants:
  1. Both `obligationExt` and `modelExt` are `private` (blocking normal safe references),
     and `auditLedger` is the actual trust boundary: even if an entry is forged via
     `unsafe evalConst` + `addEntry`, `auditLedger` re-checks EVERY entry from scratch
     against its claim-generated proposition, hashes, mutual exclusion, and core
     assumptions, rejecting any forged entry unless it genuinely proves its claim.
  2. No syntax vacuity denylist, no `"Generated*"` module-name heuristic, and no hand list:
     - Every obligation's exact proposition is GENERATED from its `ObligationClaim`
       (`equiv`, `diverges`, generator-emitted `spec`, or `#298` `irEquiv` using
       `Llvmlean.Equiv.PairEquivClaim` / `Llvmlean.Equiv.PairRefuteClaim`) over the unit
       definitions (refusing degenerate same-definition claims).
     - The discharging theorem's type must be definitionally equal (`Meta.isDefEq` at
       `.reducible` transparency so unit `def`s stay opaque) to that generated proposition.
       Any tautology (`threads 1 ≤ threads 1`, `threads 1 = threads 1 ∨ False`,
       `threads 1 = 0 → True`, `lhs = lhs`, `True`) is automatically rejected.
  3. Provenance, hash binding, and outcome separation:
     - `auditLedger` compares each ledger obligation's `unitHash` (strict 64-hex SHA-256)
       against the same-run generator record (`GeneratedUnit`) for `req.unit`, verifies
       every unit definition in `claim` appears in `gen.termHashes` matching `computeDefHash`,
       and requires `wholeUnit = true` on both ledger and generator (partial/legacy terms
       MUST record `unverified`, never `proved`).
     - For `irEquiv` (`#298` step 4), `auditLedger` enforces strict separation between:
       (a) **Hard audit errors (`throwError`):** stale or mismatched `unitHash`/`qsIrHash`/`mlxIrHash`,
           missing or malformed hashes, `termHashes` mismatch, degenerate `qs == mlx`, or a
           mistyped/forged equivalence theorem. These NEVER produce `status = refuted` (so a
           routine IR edit requiring re-check can never be mistaken for "kernels differ").
       (b) **Kernel-checked counterexample refutation (`status = refuted`, `refutationScope = some "reference_model"`):**
           produced ONLY when a real `@[obligation]` witness theorem compiles in `env`, matches
           `Llvmlean.Equiv.PairRefuteClaim` up to reducible defeq, passes core-assumption checks
           (zero `native_decide`), matches same-run hashes, has `ref:`-prefixed `rhoId`, and has
           `wholeUnit = true`. A missing, uncompiled, wrong-type, or bad-`rhoId` witness stays
           `unverified` (`refutationScope = none`).
     - Trust boundary (explicit): `termHashes` is a 64-bit structural Lean `Expr` fingerprint
       (`mixHash`) that detects `.olean`/Lean-term drift relative to the same-run audit input;
       it is NOT cryptographically tied to the extractor's SHA-256 `unitHash`. Likewise,
       `qsIrHash`, `mlxIrHash`, `leanFileSha256`, and `outTermHashes` are generator claims
       compared only between ledger and generator — nothing inside Lean binds `qsDef`/`mlxDef`
       to the `.ll` IR bytes whose SHA-256 is `qsIrHash`/`mlxIrHash` (source/IR-to-Lean binding
       is enforced by same-run regeneration, `lean4checker` replay, and `#298` step 5 audit checks).
  4. Audit-time re-check:
     - Re-verifies every registered `@[obligation]` and `@[model]` entry across all
       imported modules (theorem-only, core assumptions only, mutual exclusion, and
       global duplicate-ID rejection across non-importing modules).
  5. Caveats, single caveat registry, and accepted test provenance (`#241`, `#298`):
     - Every `irEquiv` obligation carries `irDialect` (`"air"` today; dialect-keyed so other
       IR dialects can plug in later without changing the core check), `opFamily`, optional
       `provedShape`, and the dialect's required caveats (`"nan_propagation_not_covered"` and
       `"gpu_lowering_precision_not_covered"` for AIR).
     - Missing required caveats, unsupported dialects, missing `opFamily`, or unregistered
       caveat IDs throw `AUDIT INTEGRITY ERROR`.
     - A candidate `.proved` obligation reaches `.proved` ONLY if every caveat on it has at
       least one covering unit test registered for its op family (and proved shape when
       required) AND every covering test passed with accepted provenance for the SAME commit:
       (a) `sameCiRun` (matching `commitSha`, `expectedWorkflowIdentity`, and `currentRunId`), or
       (b) `attestedDeviceFragment` (verified artifact attestation binding `runId`,
           `commitSha`, `testBinarySha256`, and `expectedWorkflowIdentity`).
       Missing registry coverage, missing/unverified/failed tests, wrong commit/workflow, or
       unattested device results keep the row `.unverified` (fail closed; never `.proved` and
       never `.refuted`).
     - `caveatNotes` (e.g. NaN-only payload differences under a reference model) are
       preserved on the audit result and never turn a term difference into `.proved` or
       into `.refuted`.
-/

import Lean

namespace QuicksilverProofs.Obligation

open Lean

/-- Fixed Lean name of the `#298` step 4 equivalence proposition (`Llvmlean/Equiv.lean`). -/
def pairEquivClaimName : Name := `Llvmlean.Equiv.PairEquivClaim

/-- Fixed Lean name of the `#298` step 4 reference-model refutation proposition. -/
def pairRefuteClaimName : Name := `Llvmlean.Equiv.PairRefuteClaim

/-- Required AIR caveat: NaN payload/propagation is outside the theorem's scope. -/
def nanPropagationCaveat : String := "nan_propagation_not_covered"

/-- Required AIR caveat: GPU lowering/precision below AIR is outside the theorem's scope. -/
def gpuLoweringPrecisionCaveat : String := "gpu_lowering_precision_not_covered"

/-- Required caveats for an `ir_equiv` obligation keyed by IR dialect.
    AIR-only today; other dialects (`"ptx"`, `"amdgcn"`, ...) plug in here later. -/
def requiredCaveatsForDialect : String → Except String (Array String)
  | "air" => .ok #[nanPropagationCaveat, gpuLoweringPrecisionCaveat]
  | other => .error s!"unsupported ir_dialect '{other}' (only 'air' is implemented)"

/-- The claim kinds the proof gate reads from a theorem's statement (gate/ProofGate.lean,
    `kindNames`): equal in every float model, or in every lawful float model. -/
def allFloatModels : String := "all_float_models"
def lawfulFloatModels : String := "lawful_float_models"

/-- Required caveat of a `lawful_float_models` row, and only of one: the float laws the lawful
    models assume hold on the GPU. -/
def floatLawsCaveat : String := "float_laws_assumed"

/-- Per-op-family (and optional proved-shape) covering unit test IDs in the caveat registry. -/
structure CaveatFamilyTests where
  opFamily : String
  shape : Option String := none
  tests : Array String
  deriving Inhabited, Repr, BEq

/-- Single entry in the caveat registry (`targets/caveats.json`). -/
structure CaveatRegistryEntry where
  id : String
  irDialect : String := "air"
  requiresOpFamily : Bool := true
  requiresShape : Bool := false
  globalTests : Array String := #[]
  familyTests : Array CaveatFamilyTests := #[]
  deriving Inhabited, Repr, BEq

/-- Accepted provenance forms for a covering unit test's pass (same commit only). -/
inductive CaveatTestProvenance where
  | sameCiRun (runId : String) (commitSha : String) (workflowIdentity : String)
  | attestedDeviceFragment
      (runId : String)
      (commitSha : String)
      (testBinarySha256 : String)
      (workflowIdentity : String)
      (attestationVerified : Bool)
  deriving Inhabited, Repr, BEq

/-- Same-commit and base-workflow anchor for verifying caveat test provenance. -/
structure CaveatAuditContext where
  commitSha : String
  expectedWorkflowIdentity : String
  currentRunId : Option String := none
  deriving Inhabited, Repr, BEq

/-- Execution status of one caveat-covering unit test. -/
inductive CaveatTestStatus where
  | passed
  | failed (reason : String := "")
  | unverified (reason : String := "")
  deriving Inhabited, Repr, BEq

/-- Execution result + provenance for one caveat-covering unit test. -/
structure CaveatTestResult where
  testId : String
  status : CaveatTestStatus
  provenance : Option CaveatTestProvenance := none
  deriving Inhabited, Repr, BEq

/-- Verdict emitted by the proof-gate job (`proof-gate.json`, `quickproof/proof-gate/v2`). -/
inductive ProofGateVerdict where
  | ok
  | refused (reason : String := "")
  deriving Inhabited, Repr, BEq

/-- One per-theorem record from `proof-gate.json` (`quickproof/proof-gate/v2`).
    `proof-gate.json` is the sole source of `proved` for `ir_equiv` obligations. The gate reads
    the labels from the theorem's statement; a refused record has none (empty strings). -/
structure ProofGateRecord where
  name : Name
  pairId : String
  opFamily : String
  provedShape : String
  claimKind : String
  axioms : Array Name := #[]
  verdict : ProofGateVerdict
  commitSha : String
  runId : String
  workflowIdentity : String
  deriving Inhabited, Repr, BEq

/-- Structured output-cell coordinates for an `unverified` first-difference diagnostic. -/
structure FirstDiffCell where
  buf : String
  idx : Nat
  deriving Inhabited, Repr, BEq

/-- Structured per-side IR location for an `unverified` first-difference diagnostic. -/
structure FirstDiffSide where
  head : String
  fn : String
  block : String
  inst : Nat
  ssa : String
  dbg : Option String := none
  deriving Inhabited, Repr, BEq

/-- Structured first-difference diagnostic attached to an `unverified` `ir_equiv` record. -/
structure FirstDiff where
  cell : FirstDiffCell
  path : Array Nat
  qs : FirstDiffSide
  mlx : FirstDiffSide
  deriving Inhabited, Repr, BEq

/-- Reference-model refutation metadata for an `ir_equiv` counterexample witness (`#298`). -/
structure IrRefutation where
  rhoId : String
  rhoDef : Name
  witnessDef : Name
  deriving Inhabited, Repr, BEq

/-- Metadata recorded by `@[obligation "id"]` on a theorem. -/
structure ObligationEntry where
  id : String
  thmName : Name
  deriving Inhabited, Repr, BEq

/-- Metadata recorded by `@[model "id"]` on a specification/model theorem (never code). -/
structure ModelEntry where
  id : String
  thmName : Name
  deriving Inhabited, Repr, BEq

/-- Formal claim kind from which `auditLedger` generates the exact required Lean `Prop`. -/
inductive ObligationClaim where
  /-- Pointwise equivalence over two unit definitions of identical type:
      `∀ x₁ ... xₙ, lhsDef x₁ ... xₙ = rhsDef x₁ ... xₙ`. -/
  | equiv (lhsDef rhsDef : Name)
  /-- Pointwise divergence witness between two unit definitions of identical type:
      `∃ x₁ ... xₙ, lhsDef x₁ ... xₙ ≠ rhsDef x₁ ... xₙ` (or `lhsDef ≠ rhsDef` if 0-ary). -/
  | diverges (lhsDef rhsDef : Name)
  /-- Exact specification proposition definition emitted by the trusted claim generator
      for the listed `unitDefs`. -/
  | spec (specPropDef : Name) (unitDefs : Array Name)
  /-- Automated LLVM IR equivalence claim (`#298` step 4):
      `Llvmlean.Equiv.PairEquivClaim qsDef mlxDef launchRelDef caseDef`, or when
      `refutation? = some ref`, `Llvmlean.Equiv.PairRefuteClaim ref.rhoDef qsDef mlxDef launchRelDef caseDef ref.witnessDef`. -/
  | irEquiv (qsDef mlxDef launchRelDef caseDef : Name) (refutation? : Option IrRefutation := none)
  deriving Inhabited, Repr, BEq

/-- True iff `claim` is an `irEquiv` claim. -/
def ObligationClaim.isIrEquiv : ObligationClaim → Bool
  | .irEquiv _ _ _ _ _ => true
  | _ => false

/-- Return the base unit definition names referenced by `claim` (checked before witness lookup). -/
def ObligationClaim.referencedDefs : ObligationClaim → Array Name
  | .equiv lhs rhs => #[lhs, rhs]
  | .diverges lhs rhs => #[lhs, rhs]
  | .spec propDef unitDefs => #[propDef] ++ unitDefs
  | .irEquiv qsDef mlxDef launchRelDef caseDef _ => #[qsDef, mlxDef, launchRelDef, caseDef]

/-- Same-run generator output record for one extracted unit (from extractor / receipt v2 fold). -/
structure GeneratedUnit where
  unit : String
  unitHash : String
  wholeUnit : Bool
  termHashes : Array (Name × UInt64)
  qsIrHash : Option String := none
  mlxIrHash : Option String := none
  leanFileSha256 : Option String := none
  outTermHashes : Option (String × String) := none
  firstDiffReason : Option String := none
  firstDiff : Option FirstDiff := none
  searchSummaryFile : Option String := none
  opFamily : Option String := none
  provedShape : Option String := none
  caveats : Option (Array String) := none
  caveatNotes : Array String := #[]
  deriving Inhabited, Repr, BEq

/-- External code obligation supplied by the verdict ledger (never hand-listed in Lean). -/
structure LedgerObligation where
  id : String
  unit : String
  unitHash : String
  claim : ObligationClaim
  wholeUnit : Bool
  qsIrHash : Option String := none
  mlxIrHash : Option String := none
  irDialect : String := "air"
  opFamily : Option String := none
  provedShape : Option String := none
  pairId : Option String := none
  claimKind : Option String := none
  caveats : Array String := #[]
  caveatNotes : Array String := #[]
  deriving Inhabited, Repr, BEq

/-- Audit verdict for one ledger obligation. -/
inductive ObligationStatus where
  | proved
  | unverified (reason : String)
  | refuted (reason : String)
  deriving Inhabited, Repr, BEq

/-- Per-obligation result emitted by `auditLedger`. -/
structure ObligationAuditResult where
  id : String
  unit : String
  unitHash : String
  thmName : Option Name
  status : ObligationStatus
  qsIrHash : Option String := none
  mlxIrHash : Option String := none
  refutationScope : Option String := none
  witnessDef : Option Name := none
  axioms : Array Name := #[]
  leanFileSha256 : Option String := none
  outTermHashes : Option (String × String) := none
  firstDiff : Option FirstDiff := none
  searchSummaryFile : Option String := none
  irDialect : Option String := none
  opFamily : Option String := none
  provedShape : Option String := none
  pairId : Option String := none
  claimKind : Option String := none
  caveats : Array String := #[]
  caveatNotes : Array String := #[]
  caveatTestsPassed : Array String := #[]
  deriving Inhabited, Repr, BEq

/-- Full environment-derived audit report over a ledger obligation list. -/
structure AuditReport where
  obligations : Array ObligationAuditResult
  models : Array ModelEntry
  deriving Inhabited, Repr

/-- Strictly private persistent extension storing `@[obligation]` entries. -/
private initialize obligationExt : SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry) ←
  registerSimplePersistentEnvExtension {
    addImportedFn := fun as => as.foldl (init := #[]) (fun acc arr => acc ++ arr)
    addEntryFn := fun s e => s.push e
  }

/-- Strictly private persistent extension storing `@[model]` entries. -/
private initialize modelExt : SimplePersistentEnvExtension ModelEntry (Array ModelEntry) ←
  registerSimplePersistentEnvExtension {
    addImportedFn := fun as => as.foldl (init := #[]) (fun acc arr => acc ++ arr)
    addEntryFn := fun s e => s.push e
  }

/-- Read-only view of all `@[obligation]` entries in `env`. -/
def getObligations (env : Environment) : Array ObligationEntry :=
  obligationExt.getState env

/-- Read-only view of all `@[model]` entries in `env`. -/
def getModels (env : Environment) : Array ModelEntry :=
  modelExt.getState env

/-- Check whether `declName` is registered as a `@[model]` theorem. -/
def isModelTheorem (env : Environment) (declName : Name) : Bool :=
  (getModels env).any (fun e => e.thmName == declName)

/-- Check whether `declName` is registered as an `@[obligation]` theorem. -/
def isObligationTheorem (env : Environment) (declName : Name) : Bool :=
  (getObligations env).any (fun e => e.thmName == declName)

/-- True iff `s` is a valid 64-character lowercase hexadecimal SHA-256 digest. -/
def isValidSha256 (s : String) : Bool :=
  s.length == 64 && s.toList.all fun c =>
    ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f')

/-- True iff `s` is a valid 40-character lowercase hexadecimal Git commit SHA-1. -/
def isValidGitSha (s : String) : Bool :=
  s.length == 40 && s.toList.all fun c =>
    ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f')

/-- Deterministic 64-bit structural Lean `Expr` fingerprint of a `.defnInfo`'s level params,
    type, and value (`mixHash`). Detects `.olean`/Lean-term drift relative to the same-run
    audit input; NOT cryptographically tied to the extractor's SHA-256 `unitHash`. -/
def computeDefHash (env : Environment) (defName : Name) : Option UInt64 :=
  match env.find? defName with
  | some (.defnInfo d) =>
    some (mixHash (hash d.levelParams) (mixHash (hash d.type) (hash d.value)))
  | _ => none

private def allowedCoreAssumptions : List Name :=
  [`propext, `Classical.choice, `Quot.sound]

private def checkTheoremAssumptions (thmName : Name) : MetaM Unit := do
  let env ← getEnv
  let some info := env.find? thmName
    | throwError "registered declaration '{thmName}' not found in environment"
  unless info.isTheorem do
    throwError "registered declaration '{thmName}' is not a theorem"
  for ax in ← collectAxioms thmName do
    unless allowedCoreAssumptions.contains ax do
      throwError "theorem '{thmName}' depends on forbidden assumption '{ax}'"

private def requireMonoDef (env : Environment) (role : String) (n : Name) : Except String Unit := do
  match env.find? n with
  | some (.defnInfo d) =>
    if !d.levelParams.isEmpty then
      .error s!"{role} definition '{n}' must not be universe-polymorphic"
    else
      .ok ()
  | _ => .error s!"{role} definition '{n}' missing from environment"

private def checkPropWellTyped (label : String) (prop : Expr) : MetaM (Except String Unit) := do
  try
    let ty ← Meta.inferType prop
    if ← Meta.withTransparency .reducible (Meta.isDefEq ty (mkSort Level.zero)) then
      return .ok ()
    else
      return .error s!"{label} application does not have type Prop"
  catch e =>
    let msg ← e.toMessageData.toString
    return .error s!"{label} application is ill-typed: {msg}"

/-- Generate the exact Lean `Prop` required by `claim` from the definitions in `env`.
    Returns `(levelParams, expectedProp)`. -/
def generateClaimProp (claim : ObligationClaim) : MetaM (Except String (List Name × Expr)) := do
  let env ← getEnv
  match claim with
  | .equiv lhsDef rhsDef =>
    if lhsDef == rhsDef then
      return .error s!"degenerate equiv claim: lhs and rhs are the same definition '{lhsDef}'"
    let some (.defnInfo lhsInfo) := env.find? lhsDef
      | return .error s!"lhs unit definition '{lhsDef}' missing from environment"
    let some (.defnInfo rhsInfo) := env.find? rhsDef
      | return .error s!"rhs unit definition '{rhsDef}' missing from environment"
    if lhsInfo.levelParams != rhsInfo.levelParams then
      return .error s!"universe parameter mismatch between '{lhsDef}' and '{rhsDef}'"
    unless ← Meta.withTransparency .reducible (Meta.isDefEq lhsInfo.type rhsInfo.type) do
      return .error s!"type mismatch between '{lhsDef}' and '{rhsDef}'"
    let lvls := lhsInfo.levelParams.map Level.param
    let lhsConst := mkConst lhsDef lvls
    let rhsConst := mkConst rhsDef lvls
    let prop ← Meta.forallTelescope lhsInfo.type fun xs _ => do
      let eqExpr ← Meta.mkEq (mkAppN lhsConst xs) (mkAppN rhsConst xs)
      Meta.mkForallFVars xs eqExpr
    return .ok (lhsInfo.levelParams, prop)
  | .diverges lhsDef rhsDef =>
    if lhsDef == rhsDef then
      return .error s!"degenerate diverges claim: lhs and rhs are the same definition '{lhsDef}'"
    let some (.defnInfo lhsInfo) := env.find? lhsDef
      | return .error s!"lhs unit definition '{lhsDef}' missing from environment"
    let some (.defnInfo rhsInfo) := env.find? rhsDef
      | return .error s!"rhs unit definition '{rhsDef}' missing from environment"
    if lhsInfo.levelParams != rhsInfo.levelParams then
      return .error s!"universe parameter mismatch between '{lhsDef}' and '{rhsDef}'"
    unless ← Meta.withTransparency .reducible (Meta.isDefEq lhsInfo.type rhsInfo.type) do
      return .error s!"type mismatch between '{lhsDef}' and '{rhsDef}'"
    let lvls := lhsInfo.levelParams.map Level.param
    let lhsConst := mkConst lhsDef lvls
    let rhsConst := mkConst rhsDef lvls
    let prop ← Meta.forallTelescope lhsInfo.type fun xs _ => do
      let eqExpr ← Meta.mkEq (mkAppN lhsConst xs) (mkAppN rhsConst xs)
      let neExpr := mkApp (mkConst ``Not) eqExpr
      xs.foldrM (init := neExpr) fun x body => do
        let fn ← Meta.mkLambdaFVars #[x] body
        Meta.mkAppM ``Exists #[fn]
    return .ok (lhsInfo.levelParams, prop)
  | .spec propDef _ =>
    let some (.defnInfo propInfo) := env.find? propDef
      | return .error s!"claim specification definition '{propDef}' missing from environment"
    unless ← Meta.withTransparency .reducible (Meta.isDefEq propInfo.type (mkSort Level.zero)) do
      return .error s!"claim specification '{propDef}' does not have type Prop"
    return .ok (propInfo.levelParams, propInfo.value)
  | .irEquiv qsDef mlxDef launchRelDef caseDef none =>
    if qsDef == mlxDef then
      return .error s!"degenerate ir_equiv claim: qs and mlx are the same definition '{qsDef}'"
    if let .error msg := requireMonoDef env "PairEquivClaim" pairEquivClaimName then
      return .error msg
    if let .error msg := requireMonoDef env "qs" qsDef then return .error msg
    if let .error msg := requireMonoDef env "mlx" mlxDef then return .error msg
    if let .error msg := requireMonoDef env "launch_rel" launchRelDef then return .error msg
    if let .error msg := requireMonoDef env "case" caseDef then return .error msg
    let prop := mkApp4 (mkConst pairEquivClaimName)
      (mkConst qsDef) (mkConst mlxDef) (mkConst launchRelDef) (mkConst caseDef)
    match ← checkPropWellTyped "PairEquivClaim" prop with
    | .error msg => return .error msg
    | .ok () => return .ok ([], prop)
  | .irEquiv qsDef mlxDef launchRelDef caseDef (some ref) =>
    if qsDef == mlxDef then
      return .error s!"degenerate ir_equiv refutation claim: qs and mlx are the same definition '{qsDef}'"
    if ref.rhoId.isEmpty || !ref.rhoId.startsWith "ref:" then
      return .error s!"invalid reference-model rho_id '{ref.rhoId}' (expected prefix 'ref:')"
    if let .error msg := requireMonoDef env "PairRefuteClaim" pairRefuteClaimName then
      return .error msg
    if let .error msg := requireMonoDef env "rho" ref.rhoDef then return .error msg
    if let .error msg := requireMonoDef env "qs" qsDef then return .error msg
    if let .error msg := requireMonoDef env "mlx" mlxDef then return .error msg
    if let .error msg := requireMonoDef env "launch_rel" launchRelDef then return .error msg
    if let .error msg := requireMonoDef env "case" caseDef then return .error msg
    if let .error msg := requireMonoDef env "witness" ref.witnessDef then return .error msg
    let prop := mkAppN (mkConst pairRefuteClaimName)
      #[mkConst ref.rhoDef, mkConst qsDef, mkConst mlxDef,
        mkConst launchRelDef, mkConst caseDef, mkConst ref.witnessDef]
    match ← checkPropWellTyped "PairRefuteClaim" prop with
    | .error msg => return .error msg
    | .ok () => return .ok ([], prop)

private def pushUnique (arr : Array String) (s : String) : Array String :=
  if arr.contains s then arr else arr.push s

private def mergeCaveatNotes (a b : Array String) : Except String (Array String) := do
  let mut out : Array String := #[]
  for s in a do
    if s.isEmpty then throw "empty caveat_notes entry"
    out := pushUnique out s
  for s in b do
    if s.isEmpty then throw "empty caveat_notes entry"
    out := pushUnique out s
  return out

private def validateCaveatRegistry (registry : Array CaveatRegistryEntry) : Except String Unit := do
  let mut seen : Array (String × String) := #[]
  for entry in registry do
    if entry.id.isEmpty then
      throw "caveat registry contains an entry with empty id"
    if entry.irDialect.isEmpty then
      throw s!"caveat registry entry '{entry.id}' has empty ir_dialect"
    if seen.contains (entry.id, entry.irDialect) then
      throw s!"duplicate caveat registry entry '{entry.id}' for ir_dialect '{entry.irDialect}'"
    seen := seen.push (entry.id, entry.irDialect)
    for tid in entry.globalTests do
      if tid.isEmpty then
        throw s!"caveat registry entry '{entry.id}' has empty global test id"
    let mut seenKeys : Array (String × Option String) := #[]
    for ft in entry.familyTests do
      if ft.opFamily.isEmpty then
        throw s!"caveat registry entry '{entry.id}' has empty op_family"
      if ft.shape == some "" then
        throw s!"caveat registry entry '{entry.id}' op_family '{ft.opFamily}' has empty shape"
      if seenKeys.contains (ft.opFamily, ft.shape) then
        throw s!"caveat registry entry '{entry.id}' has duplicate (op_family, shape) entry for '{ft.opFamily}'"
      seenKeys := seenKeys.push (ft.opFamily, ft.shape)
      for tid in ft.tests do
        if tid.isEmpty then
          throw s!"caveat registry entry '{entry.id}' op_family '{ft.opFamily}' has empty test id"

private def validateCaveatTestResults (results : Array CaveatTestResult) : Except String Unit := do
  let mut seen : Array String := #[]
  for r in results do
    if r.testId.isEmpty then
      throw "caveat test results contain an entry with empty test_id"
    if seen.contains r.testId then
      throw s!"duplicate caveat test result for '{r.testId}'"
    seen := seen.push r.testId

private def validateCaveatContext (ctx? : Option CaveatAuditContext) : Except String Unit := do
  if let some ctx := ctx? then
    unless isValidGitSha ctx.commitSha do
      throw s!"invalid caveat audit context commit_sha '{ctx.commitSha}' (expected 40-hex Git SHA)"
    if ctx.expectedWorkflowIdentity.isEmpty then
      throw "caveat audit context expected_workflow_identity must be non-empty"
    if ctx.currentRunId == some "" then
      throw "caveat audit context current_run_id must be non-empty when set"

/-- Structural caveat check run on EVERY obligation (including `unverified` and `refuted`):
    verifies dialect support, required caveats, `op_family`, no duplicates, and registry membership. -/
private def validateObligationCaveatStructure
    (req : LedgerObligation)
    (registry : Array CaveatRegistryEntry) :
    Except String Unit := do
  let isIr := req.claim.isIrEquiv
  let mut seenCavs : Array String := #[]
  for c in req.caveats do
    if c.isEmpty then
      throw "empty caveat id on obligation"
    if seenCavs.contains c then
      throw s!"duplicate caveat id '{c}' on obligation"
    seenCavs := seenCavs.push c
  if req.provedShape == some "" then
    throw "proved_shape must be non-empty when set"
  if isIr then
    let reqCavs ← requiredCaveatsForDialect req.irDialect
    match req.opFamily with
    | some fam =>
      if fam.isEmpty then
        throw "ir_equiv obligation requires non-empty op_family"
    | none =>
      throw "ir_equiv obligation requires non-empty op_family"
    match req.provedShape with
    | some sh =>
      if sh.isEmpty then
        throw "ir_equiv obligation requires non-empty proved_shape"
    | none =>
      throw "ir_equiv obligation requires non-empty proved_shape"
    for rc in reqCavs do
      unless req.caveats.contains rc do
        throw s!"missing required caveat '{rc}' for ir_dialect '{req.irDialect}'"
    unless req.pairId.any (!·.isEmpty) do
      throw "ir_equiv obligation requires non-empty pair_id"
    let some kind := req.claimKind
      | throw "ir_equiv obligation requires claim_kind"
    unless kind == allFloatModels || kind == lawfulFloatModels do
      throw s!"unknown claim_kind '{kind}' (expected '{allFloatModels}' or '{lawfulFloatModels}')"
    if (kind == lawfulFloatModels) != req.caveats.contains floatLawsCaveat then
      throw s!"caveat '{floatLawsCaveat}' is required exactly when claim_kind is '{lawfulFloatModels}' (claim_kind '{kind}')"
  for cavId in req.caveats do
    unless registry.any (fun e => e.id == cavId && e.irDialect == req.irDialect) do
      throw s!"caveat '{cavId}' is not registered in caveat registry for ir_dialect '{req.irDialect}'"

/-- Resolve covering unit tests required before a candidate `.proved` obligation may count as `.proved`.
    Missing family/shape coverage returns `.error reason`, keeping the row `.unverified`. -/
private def resolveCoveringTestsForProved
    (req : LedgerObligation)
    (registry : Array CaveatRegistryEntry) :
    Except String (Array (String × Array String)) := do
  let mut out : Array (String × Array String) := #[]
  for cavId in req.caveats do
    let some entry := registry.find? (fun e => e.id == cavId && e.irDialect == req.irDialect)
      | throw s!"caveat '{cavId}' missing from caveat registry"
    let mut tests : Array String := #[]
    for tid in entry.globalTests do
      tests := pushUnique tests tid
    if entry.requiresOpFamily then
      let some fam := req.opFamily
        | throw s!"caveat '{cavId}' requires op_family"
      if fam.isEmpty then
        throw s!"caveat '{cavId}' requires non-empty op_family"
      let mut famMatched := false
      for ft in entry.familyTests do
        if ft.opFamily == fam && ft.shape == none then
          for tid in ft.tests do
            tests := pushUnique tests tid
          if !ft.tests.isEmpty then
            famMatched := true
      if entry.requiresShape then
        let some sh := req.provedShape
          | throw s!"caveat '{cavId}' requires proved_shape for op_family '{fam}'"
        let mut shapeMatched := false
        for ft in entry.familyTests do
          if ft.opFamily == fam && ft.shape == some sh then
            for tid in ft.tests do
              tests := pushUnique tests tid
            if !ft.tests.isEmpty then
              shapeMatched := true
        unless shapeMatched do
          throw s!"caveat '{cavId}' has no covering unit tests registered for op_family '{fam}' shape '{sh}'"
      else
        if let some sh := req.provedShape then
          for ft in entry.familyTests do
            if ft.opFamily == fam && ft.shape == some sh then
              for tid in ft.tests do
                tests := pushUnique tests tid
              if !ft.tests.isEmpty then
                famMatched := true
        unless famMatched do
          throw s!"caveat '{cavId}' has no covering unit tests registered for op_family '{fam}'"
    else if let some fam := req.opFamily then
      for ft in entry.familyTests do
        if ft.opFamily == fam && (ft.shape == none || ft.shape == req.provedShape) then
          for tid in ft.tests do
            tests := pushUnique tests tid
    if tests.isEmpty then
      throw s!"caveat '{cavId}' has zero covering unit tests registered"
    out := out.push (cavId, tests)
  return out

private def checkTestProvenance
    (cavId tid : String)
    (ctx : CaveatAuditContext)
    (prov? : Option CaveatTestProvenance) :
    Except String Unit := do
  match prov? with
  | none =>
    throw s!"caveat '{cavId}' covering test '{tid}' missing accepted provenance (same_ci_run or attested_device_fragment required)"
  | some (.sameCiRun runId commitSha wfId) =>
    if runId.isEmpty then
      throw s!"caveat '{cavId}' covering test '{tid}' same_ci_run has empty run_id"
    let some curRun := ctx.currentRunId
      | throw s!"caveat '{cavId}' covering test '{tid}' same_ci_run requires current_run_id in audit context"
    unless runId == curRun do
      throw s!"caveat '{cavId}' covering test '{tid}' same_ci_run run_id '{runId}' != current run '{curRun}'"
    unless isValidGitSha commitSha && commitSha == ctx.commitSha do
      throw s!"caveat '{cavId}' covering test '{tid}' same_ci_run commit '{commitSha}' != audit commit '{ctx.commitSha}'"
    unless wfId == ctx.expectedWorkflowIdentity do
      throw s!"caveat '{cavId}' covering test '{tid}' same_ci_run workflow '{wfId}' != expected '{ctx.expectedWorkflowIdentity}'"
  | some (.attestedDeviceFragment runId commitSha binSha wfId verified) =>
    unless verified do
      throw s!"caveat '{cavId}' covering test '{tid}' device fragment attestation is not verified"
    if runId.isEmpty then
      throw s!"caveat '{cavId}' covering test '{tid}' device fragment has empty run_id"
    unless isValidGitSha commitSha && commitSha == ctx.commitSha do
      throw s!"caveat '{cavId}' covering test '{tid}' device fragment commit '{commitSha}' != audit commit '{ctx.commitSha}'"
    unless isValidSha256 binSha do
      throw s!"caveat '{cavId}' covering test '{tid}' device fragment has invalid test_binary_sha256 '{binSha}'"
    unless wfId == ctx.expectedWorkflowIdentity do
      throw s!"caveat '{cavId}' covering test '{tid}' device fragment workflow '{wfId}' != expected '{ctx.expectedWorkflowIdentity}'"

private def checkCaveatCoverageForProved
    (req : LedgerObligation)
    (registry : Array CaveatRegistryEntry)
    (results : Array CaveatTestResult)
    (ctx? : Option CaveatAuditContext) :
    Except String (Array String) := do
  if req.caveats.isEmpty then
    return #[]
  let required ← resolveCoveringTestsForProved req registry
  let some ctx := ctx?
    | throw "caveat provenance context missing (commit_sha and expected_workflow_identity required)"
  let mut passed : Array String := #[]
  for (cavId, tests) in required do
    for tid in tests do
      match results.find? (fun r => r.testId == tid) with
      | none =>
        throw s!"caveat '{cavId}' covering test '{tid}' missing from test results"
      | some { status := .passed, provenance := prov?, .. } =>
        checkTestProvenance cavId tid ctx prov?
        passed := pushUnique passed tid
      | some { status := .unverified reason, .. } =>
        let suffix := if reason.isEmpty then "" else s!": {reason}"
        throw s!"caveat '{cavId}' covering test '{tid}' unverified in this run{suffix}"
      | some { status := .failed reason, .. } =>
        let suffix := if reason.isEmpty then "" else s!": {reason}"
        throw s!"caveat '{cavId}' covering test '{tid}' failed in this run{suffix}"
  return passed

private def validateProofGateRecords (records : Array ProofGateRecord) : Except String Unit := do
  let mut seen : Array Name := #[]
  for r in records do
    if r.name == Name.anonymous then
      throw "proof-gate record has anonymous theorem name"
    if seen.contains r.name then
      throw s!"duplicate proof-gate record for theorem '{r.name}'"
    seen := seen.push r.name
    if r.verdict == .ok then
      for (label, v) in [("pair_id", r.pairId), ("op_family", r.opFamily), ("proved_shape", r.provedShape)] do
        if v.isEmpty then
          throw s!"proof-gate record for '{r.name}' has empty {label}"
      unless r.claimKind == allFloatModels || r.claimKind == lawfulFloatModels do
        throw s!"proof-gate record for '{r.name}' has unknown claim_kind '{r.claimKind}'"
    unless isValidGitSha r.commitSha do
      throw s!"proof-gate record for '{r.name}' has invalid commit_sha '{r.commitSha}'"
    if r.runId.isEmpty then
      throw s!"proof-gate record for '{r.name}' has empty run_id"
    if r.workflowIdentity.isEmpty then
      throw s!"proof-gate record for '{r.name}' has empty workflow_identity"
    -- No axiom judgment here: the proof gate (packages/quickproof/gate/ProofGate.lean) is its only
    -- owner, and its `verdict` decides. The record's `axioms` are the gate's evidence only.

/-- Require a matching `verdict == .ok` record in `proof-gate.json` for `ir_equiv` obligations.
    Deletes the direct Lean-env -> `.proved` path for `ir_equiv`: any missing, refused, or
    mismatched record keeps the obligation `.unverified`. -/
private def checkProofGateForIrEquiv
    (thmName : Name)
    (req : LedgerObligation)
    (records : Array ProofGateRecord)
    (ctx? : Option CaveatAuditContext) :
    Except String ProofGateRecord := do
  let some ctx := ctx?
    | throw "proof-gate check requires audit context (commit_sha, workflow_identity, current_run_id)"
  let some curRun := ctx.currentRunId
    | throw "proof-gate check requires current_run_id in audit context"
  let some rec := records.find? (fun r => r.name == thmName)
    | throw s!"ir_equiv theorem '{thmName}' has no matching record in proof-gate.json"
  match rec.verdict with
  | .refused reason =>
    let suffix := if reason.isEmpty then "" else s!": {reason}"
    throw s!"proof-gate refused theorem '{thmName}'{suffix}"
  | .ok =>
    let some reqFam := req.opFamily
      | throw s!"ir_equiv obligation '{req.id}' missing op_family for proof-gate match"
    let some reqShape := req.provedShape
      | throw s!"ir_equiv obligation '{req.id}' missing proved_shape for proof-gate match"
    unless rec.opFamily == reqFam do
      throw s!"proof-gate op_family '{rec.opFamily}' != '{reqFam}' for '{thmName}'"
    unless rec.provedShape == reqShape do
      throw s!"proof-gate proved_shape '{rec.provedShape}' != '{reqShape}' for '{thmName}'"
    unless some rec.pairId == req.pairId do
      throw s!"proof-gate pair_id '{rec.pairId}' != '{req.pairId.getD ""}' for '{thmName}'"
    unless some rec.claimKind == req.claimKind do
      throw s!"proof-gate claim_kind '{rec.claimKind}' != '{req.claimKind.getD ""}' for '{thmName}'"
    unless rec.commitSha == ctx.commitSha do
      throw s!"proof-gate commit_sha '{rec.commitSha}' != audit commit '{ctx.commitSha}' for '{thmName}'"
    unless rec.runId == curRun do
      throw s!"proof-gate run_id '{rec.runId}' != current run '{curRun}' for '{thmName}'"
    unless rec.workflowIdentity == ctx.expectedWorkflowIdentity do
      throw s!"proof-gate workflow_identity '{rec.workflowIdentity}' != expected '{ctx.expectedWorkflowIdentity}' for '{thmName}'"
    return rec

private def checkDefsTermHashes (env : Environment) (gen : GeneratedUnit) (defs : Array Name) :
    Option String := Id.run do
  for dep in defs do
    match gen.termHashes.find? (fun p => p.1 == dep) with
    | none =>
      return some s!"definition '{dep}' not emitted by same-run generator for unit '{gen.unit}'"
    | some (_, expectedTermHash) =>
      match computeDefHash env dep with
      | none =>
        return some s!"definition '{dep}' missing from Lean environment"
      | some actualTermHash =>
        if actualTermHash != expectedTermHash then
          return some s!"term hash mismatch for '{dep}': compiled env differs from same-run generator"
  return none

/-- Audit-time re-verification of EVERY `@[obligation]` and `@[model]` entry in the
    merged environment against:
    - `ledger`: the external verdict-ledger obligations (including exact `claim`, hashes, and caveats);
    - `generated`: the same-run generator outputs (`unit`, `unitHash`, `wholeUnit`, `termHashes`);
    - `caveatRegistry`: the single caveat registry mapping caveats to covering unit tests;
    - `caveatTests`: same-run unit test results required before any caveated obligation counts as `.proved`.

    Throws a hard audit error on any global environment integrity violation (duplicate IDs,
    model/obligation collision, non-theorem entry, forbidden assumption, duplicate ledger/generator
    records, invalid caveat registry/test results) AND on any `irEquiv` integrity or stale-hash
    error (so `irEquiv` `status = refuted` exclusively denotes a kernel-checked reference-model
    counterexample witness). -/
def auditLedger
    (ledger : Array LedgerObligation)
    (generated : Array GeneratedUnit)
    (caveatRegistry : Array CaveatRegistryEntry := #[])
    (caveatTests : Array CaveatTestResult := #[])
    (caveatContext? : Option CaveatAuditContext := none)
    (proofGateRecords : Array ProofGateRecord := #[]) :
    MetaM AuditReport := do
  let env ← getEnv
  let obs := obligationExt.getState env
  let mods := modelExt.getState env

  if let .error msg := validateCaveatRegistry caveatRegistry then
    throwError "AUDIT INTEGRITY ERROR: {msg}"
  if let .error msg := validateCaveatTestResults caveatTests then
    throwError "AUDIT INTEGRITY ERROR: {msg}"
  if let .error msg := validateCaveatContext caveatContext? then
    throwError "AUDIT INTEGRITY ERROR: {msg}"
  if let .error msg := validateProofGateRecords proofGateRecords then
    throwError "AUDIT INTEGRITY ERROR: {msg}"

  -- 1. Global duplicate-ID and integrity checks on all @[obligation] entries.
  let mut seenObIds : Array (String × Name) := #[]
  for e in obs do
    if e.id.isEmpty then
      throwError "empty @[obligation] id on '{e.thmName}'"
    if let some (_, prev) := seenObIds.find? (fun p => p.1 == e.id) then
      throwError "duplicate obligation id \"{e.id}\" across modules: '{prev}' and '{e.thmName}'"
    seenObIds := seenObIds.push (e.id, e.thmName)
    if mods.any (fun m => m.thmName == e.thmName) then
      throwError "theorem '{e.thmName}' is registered as both @[obligation] and @[model]"
    checkTheoremAssumptions e.thmName

  -- 2. Global duplicate-ID and integrity checks on all @[model] entries.
  let mut seenModIds : Array (String × Name) := #[]
  for m in mods do
    if m.id.isEmpty then
      throwError "empty @[model] id on '{m.thmName}'"
    if let some (_, prev) := seenModIds.find? (fun p => p.1 == m.id) then
      throwError "duplicate model id \"{m.id}\" across modules: '{prev}' and '{m.thmName}'"
    seenModIds := seenModIds.push (m.id, m.thmName)
    if obs.any (fun e => e.thmName == m.thmName) then
      throwError "theorem '{m.thmName}' is registered as both @[model] and @[obligation]"
    checkTheoremAssumptions m.thmName

  -- 3. Check for duplicate IDs in ledger and duplicate units in same-run generator output.
  let mut seenLedgerIds : Array String := #[]
  for req in ledger do
    if req.id.isEmpty then
      throwError "ledger contains an obligation with empty id"
    if seenLedgerIds.contains req.id then
      throwError "duplicate ledger obligation id \"{req.id}\""
    seenLedgerIds := seenLedgerIds.push req.id

  let mut seenGenUnits : Array String := #[]
  for g in generated do
    if g.unit.isEmpty then
      throwError "generator output contains an entry with empty unit"
    if seenGenUnits.contains g.unit then
      throwError "duplicate same-run generator unit \"{g.unit}\""
    seenGenUnits := seenGenUnits.push g.unit

  -- 4. Evaluate each ledger obligation via caveat/registry checks, hash verification, and exact claim defeq.
  let mut results : Array ObligationAuditResult := #[]
  for req in ledger do
    let isIr := req.claim.isIrEquiv
    let irDialect? : Option String := if isIr then some req.irDialect else none

    if let .error msg := validateObligationCaveatStructure req caveatRegistry then
      throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"

    let reqNotes ← match mergeCaveatNotes req.caveatNotes #[] with
      | .ok v => pure v
      | .error msg => throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"

    -- 4a. Verify unitHash against same-run generator output.
    unless isValidSha256 req.unitHash do
      let msg := s!"invalid unit_hash format '{req.unitHash}' (expected 64-hex SHA-256)"
      if isIr then
        throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
        irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
        pairId := req.pairId, claimKind := req.claimKind
        caveats := req.caveats, caveatNotes := reqNotes
        status := .refuted msg
      }
      continue
    let some gen := generated.find? (fun g => g.unit == req.unit)
      | do
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
          qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
          irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
          pairId := req.pairId, claimKind := req.claimKind
          caveats := req.caveats, caveatNotes := reqNotes
          status := .unverified s!"unit '{req.unit}' absent from same-run generator output"
        }
        continue
    let mergedNotes ← match mergeCaveatNotes reqNotes gen.caveatNotes with
      | .ok v => pure v
      | .error msg => throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"
    if isIr then
      match gen.opFamily with
      | some gFam =>
        if gFam.isEmpty then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): generator op_family is empty for '{req.unit}'"
        unless req.opFamily == some gFam do
          throwError "AUDIT INTEGRITY ERROR ({req.id}): op_family mismatch for '{req.unit}': ledger '{req.opFamily.getD ""}' != generator '{gFam}'"
      | none =>
        throwError "AUDIT INTEGRITY ERROR ({req.id}): ir_equiv generator entry requires op_family for '{req.unit}'"
      match gen.provedShape with
      | some gShape =>
        if gShape.isEmpty then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): generator proved_shape is empty for '{req.unit}'"
        unless req.provedShape == some gShape do
          throwError "AUDIT INTEGRITY ERROR ({req.id}): proved_shape mismatch for '{req.unit}': ledger '{req.provedShape.getD ""}' != generator '{gShape}'"
      | none =>
        throwError "AUDIT INTEGRITY ERROR ({req.id}): ir_equiv generator entry requires proved_shape for '{req.unit}'"
      match gen.caveats with
      | some gc =>
        unless gc.size == req.caveats.size && req.caveats.all (gc.contains ·) do
          throwError "AUDIT INTEGRITY ERROR ({req.id}): caveats mismatch between ledger and generator"
      | none =>
        throwError "AUDIT INTEGRITY ERROR ({req.id}): ir_equiv generator entry requires caveats for '{req.unit}'"
    else if let some gc := gen.caveats then
      unless gc.size == req.caveats.size && req.caveats.all (gc.contains ·) do
        throwError "AUDIT INTEGRITY ERROR ({req.id}): caveats mismatch between ledger and generator"
    unless isValidSha256 gen.unitHash && req.unitHash == gen.unitHash do
      let msg := s!"unit_hash mismatch for '{req.unit}': ledger '{req.unitHash}' != generator '{gen.unitHash}'"
      if isIr then
        throwError "STALE HASH / RE-CHECK REQUIRED ({req.id}): {msg}"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
        irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
        pairId := req.pairId, claimKind := req.claimKind
        caveats := req.caveats, caveatNotes := mergedNotes
        status := .refuted msg
      }
      continue

    -- 4a'. For `irEquiv` claims, require matching 64-hex qs_ir_hash and mlx_ir_hash on both sides
    --      and valid optional artifact SHA-256 digests. Failures throw hard audit errors (never `refuted`).
    if isIr then
      match req.qsIrHash, req.mlxIrHash, gen.qsIrHash, gen.mlxIrHash with
      | some rq, some rm, some gq, some gm =>
        if !isValidSha256 rq || !isValidSha256 gq then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): invalid qs_ir_hash format for '{req.unit}' (expected 64-hex SHA-256)"
        if !isValidSha256 rm || !isValidSha256 gm then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): invalid mlx_ir_hash format for '{req.unit}' (expected 64-hex SHA-256)"
        if rq != gq then
          throwError "STALE HASH / RE-CHECK REQUIRED ({req.id}): qs_ir_hash mismatch for '{req.unit}': ledger '{rq}' != generator '{gq}'"
        if rm != gm then
          throwError "STALE HASH / RE-CHECK REQUIRED ({req.id}): mlx_ir_hash mismatch for '{req.unit}': ledger '{rm}' != generator '{gm}'"
        if gen.leanFileSha256.any (!isValidSha256 ·) then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): invalid lean_file_sha256 format for '{req.unit}'"
        if gen.outTermHashes.any (fun (qoh, moh) => !isValidSha256 qoh || !isValidSha256 moh) then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): invalid out_term_hashes format for '{req.unit}'"
      | _, _, _, _ =>
        throwError "AUDIT INTEGRITY ERROR ({req.id}): ir_equiv obligation requires qs_ir_hash and mlx_ir_hash on both ledger and generator"

    -- 4b. Verify every base unit definition referenced by the claim is in the same-run generator
    --     output and matches its recomputed Lean-environment term hash.
    if let some msg := checkDefsTermHashes env gen req.claim.referencedDefs then
      if isIr then
        throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
        leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
        irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
        pairId := req.pairId, claimKind := req.claimKind
        caveats := req.caveats, caveatNotes := mergedNotes
        status := .refuted msg
      }
      continue

    -- 4c. Look up discharging @[obligation] theorem (models never discharge code).
    let irRef? : Option IrRefutation :=
      match req.claim with
      | .irEquiv _ _ _ _ ref? => ref?
      | _ => none

    match obs.find? (fun e => e.id == req.id) with
    | none =>
      let defaultReason :=
        match irRef? with
        | some _ =>
          gen.firstDiffReason.getD "no compiled @[obligation] refutation witness theorem for id"
        | none =>
          gen.firstDiffReason.getD "no @[obligation] theorem for id (models never discharge code)"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
        leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
        firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
        irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
        pairId := req.pairId, claimKind := req.claimKind
        caveats := req.caveats, caveatNotes := mergedNotes
        status := .unverified defaultReason
      }
    | some e =>
      let some info := env.find? e.thmName
        | throwError "obligation '{e.id}' theorem '{e.thmName}' vanished from environment"

      -- For kernel-checked counterexample witnesses, verify rhoDef & witnessDef term hashes too;
      -- any failure keeps the row `unverified` (a false/broken witness never becomes `refuted`).
      if let some ref := irRef? then
        if let some msg := checkDefsTermHashes env gen #[ref.rhoDef, ref.witnessDef] then
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .unverified s!"refutation witness hash check failed: {msg}"
          }
          continue

      -- 4d. Generate exact required proposition from the claim and check definitional equality
      --     at `.reducible` transparency (unit `def`s remain opaque; zero syntax denylists).
      match ← generateClaimProp req.claim with
      | .error msg =>
        if let some _ := irRef? then
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .unverified s!"invalid refutation claim: {msg}"
          }
        else if isIr then
          throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"
        else
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .refuted msg
          }
      | .ok (expectedLvls, expectedProp) =>
        let lvlsOk := info.levelParams == expectedLvls
        let typeOk ←
          if lvlsOk then
            Meta.withTransparency .reducible (Meta.isDefEq info.type expectedProp)
          else
            pure false
        unless typeOk do
          if let some _ := irRef? then
            results := results.push {
              id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
              qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
              leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
              firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
              irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
              pairId := req.pairId, claimKind := req.claimKind
              caveats := req.caveats, caveatNotes := mergedNotes
              status := .unverified s!"refutation theorem '{e.thmName}' type is not definitionally equal to PairRefuteClaim for '{req.id}'"
            }
            continue
          if isIr then
            throwError "AUDIT INTEGRITY ERROR ({req.id}): theorem '{e.thmName}' type is not definitionally equal to PairEquivClaim for '{req.id}'"
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .refuted s!"theorem '{e.thmName}' type is not definitionally equal to generated claim for '{req.id}'"
          }
          continue

        -- 4e. Whole-unit provenance gate: partial/legacy extracted terms MUST record unverified.
        if !req.wholeUnit || !gen.wholeUnit then
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            firstDiff := gen.firstDiff, searchSummaryFile := gen.searchSummaryFile
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .unverified "partial/legacy extraction (whole-unit node accounting required)"
          }
          continue

        let usedAssumptions ← collectAxioms e.thmName
        match irRef? with
        | some ref =>
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            refutationScope := some "reference_model"
            witnessDef := some ref.witnessDef
            axioms := usedAssumptions
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
            irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
            pairId := req.pairId, claimKind := req.claimKind
            caveats := req.caveats, caveatNotes := mergedNotes
            status := .refuted ref.rhoId
          }
        | none =>
          -- 4f. For `irEquiv`, `proof-gate.json` is the SOLE source of `.proved`: require a
          --     matching `verdict == .ok` ProofGateRecord for this commit, run, and workflow.
          --     The generated theorem lives only in the gate's scratch build, so the gate is its only
          --     judge. An `irEquiv` row's `axioms` are the matching record's list: the gate's own walk,
          --     trusted because the record is from this commit, this run and this workflow.
          let rowAxioms ←
            if isIr then
              match checkProofGateForIrEquiv e.thmName req proofGateRecords caveatContext? with
              | .error reason =>
                results := results.push {
                  id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
                  qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
                  axioms := usedAssumptions
                  leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
                  irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
                  pairId := req.pairId, claimKind := req.claimKind
                  caveats := req.caveats, caveatNotes := mergedNotes
                  status := .unverified reason
                }
                continue
              | .ok pgRec => pure pgRec.axioms
            else
              pure usedAssumptions

          -- 4g. Caveat test coverage & provenance gate: every covering test for every caveat MUST
          --     pass in the same CI run OR via a verified same-commit device fragment attestation.
          match checkCaveatCoverageForProved req caveatRegistry caveatTests caveatContext? with
          | .error reason =>
            results := results.push {
              id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
              qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
              axioms := rowAxioms
              leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
              irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
              pairId := req.pairId, claimKind := req.claimKind
              caveats := req.caveats, caveatNotes := mergedNotes
              status := .unverified reason
            }
          | .ok passedTests =>
            results := results.push {
              id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
              qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
              axioms := rowAxioms
              leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
              irDialect := irDialect?, opFamily := req.opFamily, provedShape := req.provedShape
              pairId := req.pairId, claimKind := req.claimKind
              caveats := req.caveats, caveatNotes := mergedNotes
              caveatTestsPassed := passedTests
              status := .proved
            }

  return { obligations := results, models := mods }

syntax (name := obligationAttr) "obligation" str : attr
syntax (name := modelAttr) "model" str : attr

initialize registerBuiltinAttribute {
  name := `obligationAttr
  descr := "Register a theorem as a candidate discharging proof for a verdict-ledger code obligation."
  add := fun declName stx _kind => do
    match stx with
    | `(attr| obligation $idLit:str) =>
      let id := idLit.getString
      if id.isEmpty then
        throwError "obligation id must be non-empty"
      let env ← getEnv
      let some info := env.find? declName
        | throwError "declaration '{declName}' not found"
      unless info.isTheorem do
        throwError "@[obligation \"{id}\"] may only be applied to a theorem, not '{declName}'"
      if isModelTheorem env declName then
        throwError "'{declName}' is tagged @[model] and cannot discharge @[obligation \"{id}\"]"
      if let some existing := (obligationExt.getState env).find? (fun e => e.id == id) then
        throwError "duplicate obligation id \"{id}\" (already registered on '{existing.thmName}')"
      modifyEnv fun env => obligationExt.addEntry env { id := id, thmName := declName }
    | _ => throwError "invalid @[obligation] syntax; expected @[obligation \"id\"]"
}

initialize registerBuiltinAttribute {
  name := `modelAttr
  descr := "Register a theorem as a specification/model proof (never discharges a code obligation)."
  add := fun declName stx _kind => do
    match stx with
    | `(attr| model $idLit:str) =>
      let id := idLit.getString
      if id.isEmpty then
        throwError "model id must be non-empty"
      let env ← getEnv
      let some info := env.find? declName
        | throwError "declaration '{declName}' not found"
      unless info.isTheorem do
        throwError "@[model \"{id}\"] may only be applied to a theorem, not '{declName}'"
      if isObligationTheorem env declName then
        throwError "'{declName}' is tagged @[obligation] and cannot also be tagged @[model \"{id}\"]"
      if let some existing := (modelExt.getState env).find? (fun e => e.id == id) then
        throwError "duplicate model id \"{id}\" (already registered on '{existing.thmName}')"
      modifyEnv fun env => modelExt.addEntry env { id := id, thmName := declName }
    | _ => throwError "invalid @[model] syntax; expected @[model \"id\"]"
}

end QuicksilverProofs.Obligation
