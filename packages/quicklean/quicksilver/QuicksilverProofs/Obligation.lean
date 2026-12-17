/-
  Obligation.lean — Private persistent Lean 4 attributes `@[obligation "id"]` and
  `@[model "id"]` plus claim-defeq, hash-verified audit checking (Epic #238, VL-B #241).

  Root-cause invariants:
  1. Both `obligationExt` and `modelExt` are `private` (blocking normal safe references),
     and `auditLedger` is the actual trust boundary: even if an entry is forged via
     `unsafe evalConst` + `addEntry`, `auditLedger` re-checks EVERY entry from scratch
     against its claim-generated proposition, hashes, mutual exclusion, and core
     assumptions, refuting any forged entry unless it genuinely proves its claim.
  2. No syntax vacuity denylist, no `"Generated*"` module-name heuristic, and no hand list:
     - Every obligation's exact proposition is GENERATED from its `ObligationClaim`
       (`equiv`, `diverges`, or generator-emitted `spec`) over the unit definitions
       (refusing degenerate same-definition claims `equiv d d` / `diverges d d`).
     - The discharging theorem's type must be definitionally equal (`Meta.isDefEq` at
       `.reducible` transparency so unit `def`s stay opaque) to that generated proposition.
       Any tautology (`threads 1 ≤ threads 1`, `threads 1 = threads 1 ∨ False`,
       `threads 1 = 0 → True`, `lhs = lhs`, `True`) is automatically refuted.
  3. Provenance & hash binding:
     - `auditLedger` compares each ledger obligation's `unitHash` (strict 64-hex SHA-256)
       against the same-run generator record (`GeneratedUnit`) for `req.unit`, verifies
       every unit definition in `claim` appears in `gen.termHashes` matching `computeDefHash`,
       and requires `wholeUnit = true` on both ledger and generator (partial/legacy terms
       MUST record `unverified`, never `proved`).
     - Note: `termHashes` is a 64-bit structural Lean `Expr` fingerprint (`mixHash`) that
       detects `.olean`/Lean-term drift relative to the same-run Lean audit input; it is
       NOT cryptographically tied to the extractor's AST/IR SHA-256 `unitHash` (source-to-Lean
       binding comes from regenerating terms in the same CI run and replaying via `lean4checker`).
  4. Audit-time re-check:
     - Re-verifies every registered `@[obligation]` and `@[model]` entry across all
       imported modules (theorem-only, core assumptions only, mutual exclusion, and
       global duplicate-ID rejection across non-importing modules).
-/

import Lean

namespace QuicksilverProofs.Obligation

open Lean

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
  deriving Inhabited, Repr, BEq

/-- Return all unit definition names referenced by `claim`. -/
def ObligationClaim.referencedDefs : ObligationClaim → Array Name
  | .equiv lhs rhs => #[lhs, rhs]
  | .diverges lhs rhs => #[lhs, rhs]
  | .spec propDef unitDefs => #[propDef] ++ unitDefs

/-- Same-run generator output record for one extracted unit (from extractor / receipt v2 fold). -/
structure GeneratedUnit where
  unit : String
  unitHash : String
  wholeUnit : Bool
  termHashes : Array (Name × UInt64)
  deriving Inhabited, Repr, BEq

/-- External code obligation supplied by the verdict ledger (never hand-listed in Lean). -/
structure LedgerObligation where
  id : String
  unit : String
  unitHash : String
  claim : ObligationClaim
  wholeUnit : Bool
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

/-- Audit-time re-verification of EVERY `@[obligation]` and `@[model]` entry in the
    merged environment against:
    - `ledger`: the external verdict-ledger obligations (including exact `claim` and `unitHash`);
    - `generated`: the same-run generator outputs (`unit`, `unitHash`, `wholeUnit`, `termHashes`).

    Throws an error on any global environment integrity violation (duplicate IDs across
    non-importing modules, model/obligation collision, non-theorem entry, forbidden assumption,
    or duplicate ledger/generator records). -/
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
    -- 4a. Verify unitHash against same-run generator output.
    unless isValidSha256 req.unitHash do
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .refuted s!"invalid unit_hash format '{req.unitHash}' (expected 64-hex SHA-256)"
      }
      continue
    let some gen := generated.find? (fun g => g.unit == req.unit)
      | do
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
          status := .unverified s!"unit '{req.unit}' absent from same-run generator output"
        }
        continue
    unless isValidSha256 gen.unitHash && req.unitHash == gen.unitHash do
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .refuted s!"unit_hash mismatch for '{req.unit}': ledger '{req.unitHash}' != generator '{gen.unitHash}'"
      }
      continue

    -- 4b. Verify every definition referenced by the claim is in the same-run generator output
    --     and matches its recomputed Lean-environment term hash.
    let mut hashErr : Option String := none
    for dep in req.claim.referencedDefs do
      match gen.termHashes.find? (fun p => p.1 == dep) with
      | none =>
        hashErr := some s!"definition '{dep}' not emitted by same-run generator for unit '{req.unit}'"
        break
      | some (_, expectedTermHash) =>
        match computeDefHash env dep with
        | none =>
          hashErr := some s!"definition '{dep}' missing from Lean environment"
          break
        | some actualTermHash =>
          if actualTermHash != expectedTermHash then
            hashErr := some s!"term hash mismatch for '{dep}': compiled env differs from same-run generator"
            break
    if let some msg := hashErr then
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .refuted msg
      }
      continue

    -- 4c. Look up discharging @[obligation] theorem (models never discharge code).
    match obs.find? (fun e => e.id == req.id) with
    | none =>
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .unverified "no @[obligation] theorem for id (models never discharge code)"
      }
    | some e =>
      let some info := env.find? e.thmName
        | throwError "obligation '{e.id}' theorem '{e.thmName}' vanished from environment"

      -- 4d. Generate exact required proposition from the claim and check definitional equality
      --     at `.reducible` transparency (unit `def`s remain opaque; zero syntax denylists).
      match ← generateClaimProp req.claim with
      | .error msg =>
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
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
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            status := .refuted s!"theorem '{e.thmName}' type is not definitionally equal to generated claim for '{req.id}'"
          }
          continue

        -- 4e. Whole-unit provenance gate: partial/legacy extracted terms MUST record unverified.
        if !req.wholeUnit || !gen.wholeUnit then
          results := results.push {
            id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
            status := .unverified "partial/legacy extraction (whole-unit node accounting required)"
          }
          continue

        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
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
