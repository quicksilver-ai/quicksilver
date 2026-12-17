/-
  Obligation.lean — Persistent Lean 4 attributes `@[obligation "id" dep1 ...]` and
  `@[model "id"]` for the verdict ledger (Epic #238, VL-B #241).

  Design invariants enforced at attribute registration time (and re-checked by `Audit.lean`):
  1. Only theorems (`.thmInfo`) may be tagged `@[obligation]` or `@[model]`.
  2. `@[obligation]` and `@[model]` are mutually exclusive: a model never discharges code.
  3. Obligation IDs are unique across the environment (no shadowing or spoof theorems).
  4. Every `@[obligation]` theorem's type must:
     - not be a vacuous proposition (`True`, `∀ ..., True`, or syntactic `x = x` reflexivity);
     - reference at least one definition from a generated module (`QuicksilverProofs.Generated*`);
     - reference every explicitly listed generated dependency in its statement type, and each
       such dependency must be a `.defnInfo` living in a `QuicksilverProofs.Generated*` module.
-/

import Lean

namespace QuicksilverProofs.Obligation

open Lean

/-- Metadata stored in the Lean environment for a theorem discharging a code obligation. -/
structure ObligationEntry where
  id : String
  thmName : Name
  generatedDeps : Array Name
  deriving Inhabited, Repr, BEq

/-- Metadata stored in the Lean environment for a specification/model theorem (never code). -/
structure ModelEntry where
  id : String
  thmName : Name
  deriving Inhabited, Repr, BEq

/-- Persistent environment extension storing all `@[obligation ...]` entries. -/
initialize obligationExt : SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry) ←
  registerSimplePersistentEnvExtension {
    addImportedFn := fun as => as.foldl (init := #[]) (fun acc arr => acc ++ arr)
    addEntryFn := fun s e => s.push e
  }

/-- Persistent environment extension storing all `@[model ...]` entries. -/
initialize modelExt : SimplePersistentEnvExtension ModelEntry (Array ModelEntry) ←
  registerSimplePersistentEnvExtension {
    addImportedFn := fun as => as.foldl (init := #[]) (fun acc arr => acc ++ arr)
    addEntryFn := fun s e => s.push e
  }

/-- Query all registered `@[obligation]` entries in `env`. -/
def getObligations (env : Environment) : Array ObligationEntry :=
  obligationExt.getState env

/-- Query all registered `@[model]` entries in `env`. -/
def getModels (env : Environment) : Array ModelEntry :=
  modelExt.getState env

/-- Look up the obligation entry for `id`, if any. -/
def findObligation? (env : Environment) (id : String) : Option ObligationEntry :=
  (getObligations env).find? (fun e => e.id == id)

/-- Check whether `declName` is registered as a `@[model]` theorem. -/
def isModelTheorem (env : Environment) (declName : Name) : Bool :=
  (getModels env).any (fun e => e.thmName == declName)

/-- Check whether `declName` is registered as an `@[obligation]` theorem. -/
def isObligationTheorem (env : Environment) (declName : Name) : Bool :=
  (getObligations env).any (fun e => e.thmName == declName)

/-- True iff `modName` is a generated extraction module (`QuicksilverProofs.Generated*`). -/
def isGeneratedModuleName (modName : Name) : Bool :=
  match modName.components with
  | [`QuicksilverProofs, sub] => sub.toString.startsWith "Generated"
  | `QuicksilverProofs :: sub :: _ => sub.toString.startsWith "Generated"
  | _ => false

/-- True iff `c` is a `.defnInfo` defined in a `QuicksilverProofs.Generated*` module. -/
def isGeneratedDef (env : Environment) (c : Name) : Bool :=
  match env.find? c with
  | some (.defnInfo _) =>
    match env.getModuleIdxFor? c with
    | some idx =>
      if h : idx.toNat < env.header.moduleNames.size then
        isGeneratedModuleName env.header.moduleNames[idx.toNat]
      else
        false
    | none =>
      -- Definition in the current module being compiled: allow only if the current module
      -- itself is under `QuicksilverProofs.Generated*`.
      isGeneratedModuleName env.header.mainModule
  | _ => false

/-- Collect all distinct `QuicksilverProofs.Generated*` definitions referenced in `ty`. -/
def usedGeneratedDefs (env : Environment) (ty : Expr) : Array Name :=
  let used := ty.getUsedConstants
  used.foldl (init := #[]) fun acc c =>
    if isGeneratedDef env c && !acc.contains c then acc.push c else acc

/-- True iff `c` is a non-recursive wrapper definition in the current module or under
    `QuicksilverProofs.*` (excluding `QuicksilverProofs.Generated*`) that should be unfolded
    before vacuity and generated-dependency checks. -/
def isLocalNonGeneratedWrapper (env : Environment) (c : Name) : Bool :=
  if isGeneratedDef env c then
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

/-- Unfold reducible `abbrev`s and non-recursive local/project wrappers (`SneakyWrap`,
    `HomologyProved`, `PinnedTo`, etc.) while keeping `QuicksilverProofs.Generated*`
    definitions opaque. -/
partial def normalizeObligationExpr (e : Expr) : MetaM Expr := do
  let env ← getEnv
  let step (x : Expr) : MetaM Expr := do
    let mut cur ← Meta.withTransparency .reducible (Meta.whnf x)
    let mut fuel := 16
    while fuel > 0 do
      fuel := fuel - 1
      match cur.getAppFn with
      | .const fn _ =>
        if isLocalNonGeneratedWrapper env fn then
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

/-- Check for vacuous propositions after unfolding reducible and local wrappers
    (without unfolding `QuicksilverProofs.Generated*` definitions):
    - `True` (possibly under `∀` binders or `And` of trivialities)
    - `False → _` (ex falso vacuity)
    - `P → P` (`forallE _ _ (.bvar 0)`)
    - syntactic reflexivity `lhs = lhs` or `lhs ↔ lhs`. -/
partial def isVacuousPropM (e : Expr) : MetaM Bool := do
  let e ← normalizeObligationExpr e
  match e with
  | .forallE n dom body bi =>
    let domW ← normalizeObligationExpr dom
    if domW == .const ``False [] then return true
    if body == .bvar 0 then return true
    Meta.withLocalDecl n bi domW fun fvar =>
      isVacuousPropM (body.instantiate1 fvar)
  | _ =>
    if e == .const ``True [] then
      return true
    else if e.isAppOfArity ``And 2 then
      return (← isVacuousPropM e.appFn!.appArg!) && (← isVacuousPropM e.appArg!)
    else if e.isAppOfArity ``Eq 3 then
      let lhs ← normalizeObligationExpr e.appFn!.appArg!
      let rhs ← normalizeObligationExpr e.appArg!
      return lhs == rhs
    else if e.isAppOfArity ``Iff 2 then
      let lhs ← normalizeObligationExpr e.appFn!.appArg!
      let rhs ← normalizeObligationExpr e.appArg!
      return lhs == rhs
    else
      return false

/-- Validate that `thmName` is a valid theorem discharging obligation `id` over `explicitDeps`.
    Returns the validated array of generated dependencies referenced in the theorem's type. -/
def validateObligationM (id : String) (thmName : Name)
    (explicitDeps : Array Name) : MetaM (Array Name) := do
  if id.isEmpty then
    throwError "obligation id must be non-empty"
  let env ← getEnv
  let some info := env.find? thmName
    | throwError "declaration '{thmName}' not found"
  unless info.isTheorem do
    throwError "@[obligation \"{id}\"] may only be applied to a theorem, not '{thmName}'"
  if isModelTheorem env thmName then
    throwError "'{thmName}' is tagged @[model] and cannot discharge @[obligation \"{id}\"]"
  if let some existing := findObligation? env id then
    if existing.thmName != thmName then
      throwError "duplicate obligation id \"{id}\" (already discharged by '{existing.thmName}')"
  for dep in explicitDeps do
    unless isGeneratedDef env dep do
      throwError "@[obligation \"{id}\"] dependency '{dep}' is not a definition from QuicksilverProofs.Generated*"
  if (← isVacuousPropM info.type) then
    throwError "@[obligation \"{id}\"] theorem '{thmName}' has a vacuous statement (True or syntactic x = x)"
  let reducedTy ← normalizeObligationExpr info.type
  let usedAll := reducedTy.getUsedConstants
  for dep in explicitDeps do
    unless usedAll.contains dep do
      throwError "@[obligation \"{id}\"] theorem '{thmName}' does not reference required generated term '{dep}' in its statement"
  let genDeps := usedGeneratedDefs env reducedTy
  if genDeps.isEmpty then
    throwError "@[obligation \"{id}\"] theorem '{thmName}' does not reference any definition from QuicksilverProofs.Generated* (use @[model] for hand models)"
  return genDeps

/-- Validate that `thmName` is a valid `@[model]` theorem (and not an `@[obligation]`). -/
def validateModel (env : Environment) (id : String) (thmName : Name) : Except String Unit := do
  if id.isEmpty then
    throw "model id must be non-empty"
  let some info := env.find? thmName
    | throw s!"declaration '{thmName}' not found"
  unless info.isTheorem do
    throw s!"@[model \"{id}\"] may only be applied to a theorem, not '{thmName}'"
  if isObligationTheorem env thmName then
    throw s!"'{thmName}' is tagged @[obligation] and cannot also be tagged @[model \"{id}\"]"
  if let some existing := (getModels env).find? (fun e => e.id == id) then
    if existing.thmName != thmName then
      throw s!"duplicate model id \"{id}\" (already tagged on '{existing.thmName}')"
  return ()

syntax (name := obligationAttr) "obligation" str (ident)* : attr
syntax (name := modelAttr) "model" str : attr

initialize registerBuiltinAttribute {
  name := `obligationAttr
  descr := "Register a theorem as discharging a verdict-ledger code obligation over generated terms."
  add := fun declName stx _kind => do
    match stx with
    | `(attr| obligation $idLit:str $deps:ident*) =>
      let id := idLit.getString
      let mut resolvedDeps : Array Name := #[]
      for depIdent in deps do
        let depName ← resolveGlobalConstNoOverload depIdent
        resolvedDeps := resolvedDeps.push depName
      let (genDeps, _) ← (validateObligationM id declName resolvedDeps).run {} {}
      let finalDeps := if resolvedDeps.isEmpty then genDeps else resolvedDeps
      modifyEnv fun env => obligationExt.addEntry env {
        id := id
        thmName := declName
        generatedDeps := finalDeps
      }
    | _ => throwError "invalid @[obligation] syntax; expected @[obligation \"id\" dep1 ...]"
}

initialize registerBuiltinAttribute {
  name := `modelAttr
  descr := "Register a theorem as a specification/model proof (never discharges a code obligation)."
  add := fun declName stx _kind => do
    match stx with
    | `(attr| model $idLit:str) =>
      let id := idLit.getString
      let env ← getEnv
      match validateModel env id declName with
      | .error msg => throwError "{msg}"
      | .ok () =>
        modifyEnv fun env => modelExt.addEntry env {
          id := id
          thmName := declName
        }
    | _ => throwError "invalid @[model] syntax; expected @[model \"id\"]"
}

end QuicksilverProofs.Obligation
