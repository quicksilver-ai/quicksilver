import Lean
import QuicksilverProofs

open Lean
open QuicksilverProofs.Obligation

private def parseDottedName (s : String) : Except String Name := do
  if s.isEmpty then throw "empty Lean name"
  let parts := s.splitOn "."
  if parts.any String.isEmpty then throw s!"invalid Lean name '{s}'"
  return parts.foldl Name.str Name.anonymous

private def getStrField (j : Json) (k : String) : Except String String := do
  let v ← j.getObjVal? k
  v.getStr?

private def getBoolField (j : Json) (k : String) : Except String Bool := do
  let v ← j.getObjVal? k
  v.getBool?

private def parseClaimJson (j : Json) : Except String ObligationClaim := do
  let kind ← getStrField j "kind"
  match kind with
  | "equiv" =>
    let lhs ← parseDottedName (← getStrField j "lhs")
    let rhs ← parseDottedName (← getStrField j "rhs")
    return .equiv lhs rhs
  | "diverges" =>
    let lhs ← parseDottedName (← getStrField j "lhs")
    let rhs ← parseDottedName (← getStrField j "rhs")
    return .diverges lhs rhs
  | "spec" =>
    let prop ← parseDottedName (← getStrField j "prop")
    let defsJson ← j.getObjVal? "unit_defs"
    let defsArr ← defsJson.getArr?
    let mut unitDefs : Array Name := #[]
    for d in defsArr do
      unitDefs := unitDefs.push (← parseDottedName (← d.getStr?))
    return .spec prop unitDefs
  | other => throw s!"unsupported claim kind '{other}'"

private def parseLedgerJson (raw : String) : Except String (Array LedgerObligation) := do
  let json ← Json.parse raw
  let arr ← json.getArr?
  if arr.isEmpty then throw "INCOMPLETE: QP_LEDGER obligation list is empty"
  let mut out : Array LedgerObligation := #[]
  for item in arr do
    let id ← getStrField item "id"
    let unit ← getStrField item "unit"
    let unitHash ← getStrField item "unit_hash"
    let wholeUnit ← getBoolField item "whole_unit"
    let claimJson ← item.getObjVal? "claim"
    let claim ← parseClaimJson claimJson
    out := out.push { id, unit, unitHash, claim, wholeUnit }
  return out

private def parseGeneratedJson (raw : String) : Except String (Array GeneratedUnit) := do
  let json ← Json.parse raw
  let arr ← json.getArr?
  if arr.isEmpty then throw "INCOMPLETE: QP_GENERATED unit list is empty"
  let mut out : Array GeneratedUnit := #[]
  for item in arr do
    let unit ← getStrField item "unit"
    let unitHash ← getStrField item "unit_hash"
    let wholeUnit ← getBoolField item "whole_unit"
    let thObj ← (← item.getObjVal? "term_hashes").getObj?
    let mut termHashes : Array (Name × UInt64) := #[]
    for (k, v) in thObj.toArray do
      let defName ← parseDottedName k
      let s ← v.getStr?
      let some n := s.toNat?
        | throw s!"invalid uint64 term hash '{s}' for '{k}'"
      termHashes := termHashes.push (defName, UInt64.ofNat n)
    if termHashes.isEmpty then
      throw s!"INCOMPLETE: QP_GENERATED unit '{unit}' has empty term_hashes"
    out := out.push { unit, unitHash, wholeUnit, termHashes }
  return out

private def emitMutationTarget (thmName : Name) : CoreM Unit := do
  match ← Lean.findDeclarationRanges? thmName with
  | some ranges =>
    let s := ranges.range.pos.line
    let e := ranges.range.endPos.line
    if s == 0 || e < s then
      throwError "invalid declaration range ({s}, {e}) for theorem '{thmName}'"
    IO.println s!"QUICKPROOF_MUTATION_TARGET {thmName} {s} {e}"
  | none =>
    throwError "missing declaration range for theorem '{thmName}'"

run_cmd do
  let env ← getEnv
  let allowed := [`propext, `Classical.choice, `Quot.sound]

  -- Preserve L03: require QP_INPUT and freshly extracted stock_rms_order.
  if (← IO.getEnv "QP_INPUT").isSome then
    let stockName := `QuicksilverProofs.MathOrder.stock_rms_order
    unless (env.find? stockName).any (fun c => c.isTheorem) do
      throwError "missing theorem {stockName}"
  else
    throwError "INCOMPLETE: QP_INPUT unset — stock_rms_order (upstream MLX comparison) unverified"

  -- Environment-wide soundness audit & QUICKPROOF_LINK derivation (no hand list, no string markers).
  let mut thmCount : Nat := 0
  for (name, info) in env.constants do
    if !(`QuicksilverProofs).isPrefixOf name then continue
    if let .axiomInfo _ := info then throwError "custom axiom {name}"
    if let .thmInfo _ := info then
      thmCount := thmCount + 1
      for ax in ← collectAxioms name do
        unless allowed.contains ax do throwError "{name} depends on forbidden axiom {ax}"
      if !name.isInternal then
        for ref in info.type.getUsedConstants do
          if ref.getPrefix == name.getPrefix then
            IO.println s!"QUICKPROOF_LINK {ref} {name}"
  if thmCount == 0 then
    throwError "INCOMPLETE: zero QuicksilverProofs theorems found in environment"

  -- Strict ledger-driven obligation & model audit (no bypass flags; fails closed on unset/empty/unverified/refuted).
  let ledgerPath? := (← IO.getEnv "QP_LEDGER").filter (!·.isEmpty)
  let genPath? := (← IO.getEnv "QP_GENERATED").filter (!·.isEmpty)
  let (ledgerPath, genPath) ← match ledgerPath?, genPath? with
    | some lp, some gp => pure (lp, gp)
    | _, _ =>
      throwError "INCOMPLETE: QP_LEDGER and QP_GENERATED must both be set (code obligations unverified)"

  let ledgerRaw ← IO.FS.readFile ledgerPath
  let genRaw ← IO.FS.readFile genPath
  let ledger ← match parseLedgerJson ledgerRaw with
    | .ok v => pure v
    | .error e => throwError "QP_LEDGER parse error: {e}"
  let generated ← match parseGeneratedJson genRaw with
    | .ok v => pure v
    | .error e => throwError "QP_GENERATED parse error: {e}"
  let report ← Elab.Command.liftTermElabM (auditLedger ledger generated)
  if report.obligations.isEmpty then
    throwError "INCOMPLETE: obligation set is empty (0 of 0)"

  let mut provedCount : Nat := 0
  let mut unverifiedCount : Nat := 0
  let mut refutedCount : Nat := 0
  for r in report.obligations do
    let thmStr := match r.thmName with | some n => n.toString | none => "-"
    match r.status with
    | .proved =>
      let some n := r.thmName
        | throwError "internal error: obligation '{r.id}' marked proved without theorem name"
      provedCount := provedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} proved {thmStr}"
      Elab.Command.liftCoreM (emitMutationTarget n)
    | .unverified reason =>
      unverifiedCount := unverifiedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} unverified {thmStr} {reason}"
    | .refuted reason =>
      refutedCount := refutedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} refuted {thmStr} {reason}"
  for m in report.models do
    IO.println s!"QUICKPROOF_MODEL {m.id} {m.thmName}"
    Elab.Command.liftCoreM (emitMutationTarget m.thmName)
  IO.println s!"code obligations proved: {provedCount} of {report.obligations.size}"
  IO.println s!"model theorems: {report.models.size} (not code)"
  if refutedCount > 0 then
    throwError "REFUTED: {refutedCount} obligation(s) failed claim or hash check ({provedCount} of {report.obligations.size} proved, {unverifiedCount} unverified)"
  if unverifiedCount > 0 || provedCount != report.obligations.size then
    throwError "INCOMPLETE: {unverifiedCount} obligation(s) unverified ({provedCount} of {report.obligations.size} proved)"
