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
-/

import Lean

namespace QuicksilverProofs.Obligation

open Lean

/-- Fixed Lean name of the `#298` step 4 equivalence proposition (`Llvmlean/Equiv.lean`). -/
def pairEquivClaimName : Name := `Llvmlean.Equiv.PairEquivClaim

/-- Fixed Lean name of the `#298` step 4 reference-model refutation proposition. -/
def pairRefuteClaimName : Name := `Llvmlean.Equiv.PairRefuteClaim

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
    - `ledger`: the external verdict-ledger obligations (including exact `claim` and hashes);
    - `generated`: the same-run generator outputs (`unit`, `unitHash`, `wholeUnit`, `termHashes`).

    Throws a hard audit error on any global environment integrity violation (duplicate IDs,
    model/obligation collision, non-theorem entry, forbidden assumption, duplicate ledger/generator
    records) AND on any `irEquiv` integrity or stale-hash error (so `irEquiv` `status = refuted`
    exclusively denotes a kernel-checked reference-model counterexample witness). -/
def auditLedger (ledger : Array LedgerObligation) (generated : Array GeneratedUnit) :
    MetaM AuditReport := do
  let env ← getEnv
  let obs := obligationExt.getState env
  let mods := modelExt.getState env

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

  -- 4. Evaluate each ledger obligation via hash verification + exact claim defeq.
  let mut results : Array ObligationAuditResult := #[]
  for req in ledger do
    let isIr := req.claim.isIrEquiv

    -- 4a. Verify unitHash against same-run generator output.
    unless isValidSha256 req.unitHash do
      let msg := s!"invalid unit_hash format '{req.unitHash}' (expected 64-hex SHA-256)"
      if isIr then
        throwError "AUDIT INTEGRITY ERROR ({req.id}): {msg}"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
        status := .refuted msg
      }
      continue
    let some gen := generated.find? (fun g => g.unit == req.unit)
      | do
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
          qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
          status := .unverified s!"unit '{req.unit}' absent from same-run generator output"
        }
        continue
    unless isValidSha256 gen.unitHash && req.unitHash == gen.unitHash do
      let msg := s!"unit_hash mismatch for '{req.unit}': ledger '{req.unitHash}' != generator '{gen.unitHash}'"
      if isIr then
        throwError "STALE HASH / RE-CHECK REQUIRED ({req.id}): {msg}"
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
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
            status := .refuted ref.rhoId
          }
        | none =>
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            qsIrHash := req.qsIrHash, mlxIrHash := req.mlxIrHash
            axioms := usedAssumptions
            leanFileSha256 := gen.leanFileSha256, outTermHashes := gen.outTermHashes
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
