/-
  Obligation.lean — Private persistent Lean 4 attributes `@[obligation "id"]` and
  `@[model "id"]` plus ledger-driven audit verification (Epic #238, VL-B #241).

  Root-cause invariants:
  1. Both `obligationExt` and `modelExt` are strictly `private` so downstream modules
     cannot forge entries via `modifyEnv (obligationExt.addEntry ...)`.
  2. No module-name prefix heuristic ("Generated*") and no hand-maintained theorem list
     inside Lean: the required obligation set, unit hashes, expected unit terms, and
     whole-unit provenance come exclusively from the external verdict ledger.
  3. At audit time (`auditLedger`), EVERY registered entry is re-checked from scratch
     against the Lean environment:
     - theorem-only (`.thmInfo`), zero forbidden assumptions (`propext`/`Classical.choice`/`Quot.sound` only);
     - mutual exclusion between `@[obligation]` and `@[model]` (a model never discharges code);
     - global duplicate-ID rejection across all imported modules (including modules that
       do not import each other);
     - every expected unit term bound to `id` in the ledger must be a `.defnInfo` and must
       appear in the theorem's normalized statement type (after unfolding reducible/local
       wrappers while keeping the ledger's expected unit terms opaque);
     - until whole-unit extraction with node accounting produces the unit term
       (`wholeUnit = true`, non-empty `unitHash`), any obligation over partial/legacy
       terms MUST record `unverified`, never `proved`.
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

/-- External code obligation supplied by the verdict ledger (never hand-listed in Lean). -/
structure LedgerObligation where
  id : String
  unit : String
  unitHash : String
  expectedDefs : Array Name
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

/-- True iff `c` is a non-recursive definition in the current module or under
    `QuicksilverProofs.*` that is NOT one of the target unit terms `opaqueTargets`.
    Unfolding these wrappers prevents phantom-argument wrappers from smuggling
    unused target constants into `Expr.getUsedConstants`. -/
private def isUnfoldableWrapper (env : Environment) (opaqueTargets : Array Name) (c : Name) : Bool :=
  if opaqueTargets.contains c then
    false
  else
    match env.find? c with
    | some (.defnInfo d) =>
      if d.value.getUsedConstants.contains c then
        false
      else
        match env.getModuleIdxFor? c with
        | none => true
        | some idx =>
          if h : idx.toNat < env.header.moduleNames.size then
            (`QuicksilverProofs).isPrefixOf env.header.moduleNames[idx.toNat]
          else
            false
    | _ => false

/-- Unfold reducible `abbrev`s and non-recursive local/project wrappers while keeping
    every target unit definition in `opaqueTargets` opaque. -/
private partial def normalizeForTargets (opaqueTargets : Array Name) (e : Expr) : MetaM Expr := do
  let env ← getEnv
  let step (x : Expr) : MetaM Expr := do
    let mut cur ← Meta.withTransparency .reducible (Meta.whnf x)
    let mut fuel := 16
    while fuel > 0 do
      fuel := fuel - 1
      match cur.getAppFn with
      | .const fn _ =>
        if isUnfoldableWrapper env opaqueTargets fn then
          match ← Meta.unfoldDefinition? cur with
          | some unfolded => cur ← Meta.withTransparency .reducible (Meta.whnf unfolded)
          | none => break
        else
          break
      | _ => break
    return cur
  Meta.transform e (pre := fun x => do
    let x' ← step x
    if x' != x then return .visit x' else return .continue)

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

/-- Audit-time re-verification of EVERY `@[obligation]` and `@[model]` entry in the
    merged environment against the external ledger's required obligation specifications.

    Throws an error on any global integrity violation:
    - duplicate obligation IDs across any modules (including non-importing modules);
    - duplicate model IDs across any modules;
    - any theorem tagged both `@[obligation]` and `@[model]`;
    - any non-theorem entry or forbidden core assumption;
    - duplicate obligation IDs in the supplied `ledger`. -/
def auditLedger (ledger : Array LedgerObligation) : MetaM AuditReport := do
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

  -- 3. Check for duplicate IDs in the ledger itself.
  let mut seenLedgerIds : Array String := #[]
  for req in ledger do
    if req.id.isEmpty then
      throwError "ledger contains an obligation with empty id"
    if seenLedgerIds.contains req.id then
      throwError "duplicate ledger obligation id \"{req.id}\""
    seenLedgerIds := seenLedgerIds.push req.id

  -- 4. Evaluate each ledger obligation against the re-verified environment.
  let mut results : Array ObligationAuditResult := #[]
  for req in ledger do
    if req.expectedDefs.isEmpty then
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .unverified "ledger specifies no expected unit definitions"
      }
      continue
    if req.unitHash.isEmpty then
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .unverified "missing unit_hash in ledger"
      }
      continue
    match obs.find? (fun e => e.id == req.id) with
    | none =>
      results := results.push {
        id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := none
        status := .unverified "no @[obligation] theorem for id (models never discharge code)"
      }
    | some e =>
      let some info := env.find? e.thmName
        | throwError "obligation '{e.id}' theorem '{e.thmName}' vanished from environment"
      -- Verify every expected unit term exists as a `.defnInfo`.
      let mut missingDef : Option Name := none
      for dep in req.expectedDefs do
        match env.find? dep with
        | some (.defnInfo _) => pure ()
        | _ =>
          missingDef := some dep
          break
      if let some dep := missingDef then
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
          status := .unverified s!"expected unit definition '{dep}' not found in environment"
        }
        continue
      -- Unfold reducible & local wrappers while keeping expectedDefs opaque, then require
      -- every expected unit term for this obligation's unit to appear in the statement type.
      let reducedTy ← normalizeForTargets req.expectedDefs info.type
      let used := reducedTy.getUsedConstants
      let mut unmentioned : Option Name := none
      for dep in req.expectedDefs do
        unless used.contains dep do
          unmentioned := some dep
          break
      if let some dep := unmentioned then
        results := results.push {
          id := req.id, unit := req.unit, unitHash := req.unitHash, thmName := some e.thmName
          status := .refuted s!"theorem '{e.thmName}' does not mention unit term '{dep}' for obligation '{req.id}'"
        }
        continue
      -- Whole-unit provenance gate: partial/legacy extracted terms MUST record unverified.
      if !req.wholeUnit then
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
