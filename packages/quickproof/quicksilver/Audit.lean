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

private def getNatField (j : Json) (k : String) : Except String Nat := do
  let v ← j.getObjVal? k
  v.getNat?

private def getBoolField (j : Json) (k : String) : Except String Bool := do
  let v ← j.getObjVal? k
  v.getBool?

private def getOptField (j : Json) (k : String) : Option Json :=
  match j.getObjVal? k with
  | .ok Json.null => none
  | .ok v => some v
  | .error _ => none

private def hasField (j : Json) (k : String) : Bool :=
  match j.getObjVal? k with
  | .ok _ => true
  | .error _ => false

private def getOptStrField (j : Json) (k : String) : Except String (Option String) := do
  match getOptField j k with
  | none => return none
  | some v => return some (← v.getStr?)

private def parseStrArray (j : Json) : Except String (Array String) := do
  let arr ← j.getArr?
  let mut out : Array String := #[]
  for v in arr do
    out := out.push (← v.getStr?)
  return out

private def getStrArrayField (j : Json) (k : String) : Except String (Array String) := do
  parseStrArray (← j.getObjVal? k)

private def getOptStrArrayField (j : Json) (k : String) : Except String (Option (Array String)) := do
  match getOptField j k with
  | none => return none
  | some v => return some (← parseStrArray v)

private def parseFirstDiffSide (j : Json) : Except String FirstDiffSide := do
  let head ← getStrField j "head"
  let fn ← getStrField j "fn"
  let block ← getStrField j "block"
  let inst ← getNatField j "inst"
  let ssa ← getStrField j "ssa"
  let dbg ← getOptStrField j "dbg"
  return { head, fn, block, inst, ssa, dbg }

private def parseFirstDiff (j : Json) : Except String FirstDiff := do
  let cellJson ← j.getObjVal? "cell"
  let buf ← getStrField cellJson "buf"
  let idx ← getNatField cellJson "idx"
  let pathArr ← (← j.getObjVal? "path").getArr?
  let mut path : Array Nat := #[]
  for p in pathArr do
    path := path.push (← p.getNat?)
  let qs ← parseFirstDiffSide (← j.getObjVal? "qs")
  let mlx ← parseFirstDiffSide (← j.getObjVal? "mlx")
  return { cell := { buf, idx }, path, qs, mlx }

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
  | "ir_equiv" =>
    let qsDef ← parseDottedName (← getStrField j "qs_def")
    let mlxDef ← parseDottedName (← getStrField j "mlx_def")
    let launchRelDef ← parseDottedName (← getStrField j "launch_rel_def")
    let caseDef ← parseDottedName (← getStrField j "case_def")
    let refutation? ← match getOptField j "refutation" with
      | none => pure none
      | some rj =>
        let rhoId ← getStrField rj "rho_id"
        let rhoDef ← parseDottedName (← getStrField rj "rho_def")
        let witnessDef ← parseDottedName (← getStrField rj "witness_def")
        pure (some { rhoId, rhoDef, witnessDef : IrRefutation })
    return .irEquiv qsDef mlxDef launchRelDef caseDef refutation?
  | other => throw s!"unsupported claim kind '{other}'"

private def parseLedgerJson (raw : String) :
    Except String (Array (LedgerObligation × Option Json)) := do
  let json ← Json.parse raw
  let arr ← json.getArr?
  if arr.isEmpty then throw "INCOMPLETE: QP_LEDGER obligation list is empty"
  let mut out : Array (LedgerObligation × Option Json) := #[]
  for item in arr do
    let id ← getStrField item "id"
    let unit ← getStrField item "unit"
    let unitHash ← getStrField item "unit_hash"
    let wholeUnit ← getBoolField item "whole_unit"
    let claimJson ← item.getObjVal? "claim"
    let claim ← parseClaimJson claimJson
    let qsIrHash ← getOptStrField item "qs_ir_hash"
    let mlxIrHash ← getOptStrField item "mlx_ir_hash"
    let (irDialect, opFamily, provedShape, pairId, claimKind, caveats) ←
      if claim.isIrEquiv then
        let d ← getStrField item "ir_dialect"
        let fam ← getStrField item "op_family"
        let sh ← getStrField item "proved_shape"
        let pair ← getStrField item "pair_id"
        let kind ← getStrField item "claim_kind"
        let cavs ← getStrArrayField item "caveats"
        pure (d, some fam, some sh, some pair, some kind, cavs)
      else
        -- Only ir_equiv rows have a dialect, a pair and a claim kind.
        let fam ← getOptStrField item "op_family"
        let sh ← getOptStrField item "proved_shape"
        let cavs := (← getOptStrArrayField item "caveats").getD #[]
        pure ("", fam, sh, none, none, cavs)
    let caveatNotes := (← getOptStrArrayField item "caveat_notes").getD #[]
    let keyJson := getOptField item "key"
    out := out.push (
      { id, unit, unitHash, claim, wholeUnit, qsIrHash, mlxIrHash,
        irDialect, opFamily, provedShape, pairId, claimKind, caveats, caveatNotes },
      keyJson)
  return out

private def parseGeneratedJson (raw : String) :
    Except String (Array (GeneratedUnit × Option Json)) := do
  let json ← Json.parse raw
  let arr ← json.getArr?
  if arr.isEmpty then throw "INCOMPLETE: QP_GENERATED unit list is empty"
  let mut out : Array (GeneratedUnit × Option Json) := #[]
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
    let qsIrHash ← getOptStrField item "qs_ir_hash"
    let mlxIrHash ← getOptStrField item "mlx_ir_hash"
    let leanFileSha256 ← getOptStrField item "lean_file_sha256"
    let outTermHashes ← match getOptField item "out_term_hashes" with
      | none => pure none
      | some oj =>
        let qh ← getStrField oj "qs"
        let mh ← getStrField oj "mlx"
        pure (some (qh, mh))
    let firstDiffReason ← getOptStrField item "first_diff_reason"
    let firstDiff ← match getOptField item "first_diff" with
      | none => pure none
      | some fj => pure (some (← parseFirstDiff fj))
    let searchSummaryFile ← getOptStrField item "search_summary_file"
    let opFamily ← getOptStrField item "op_family"
    let provedShape ← getOptStrField item "proved_shape"
    let caveats ← getOptStrArrayField item "caveats"
    let caveatNotes := (← getOptStrArrayField item "caveat_notes").getD #[]
    let keyJson := getOptField item "key"
    out := out.push (
      { unit, unitHash, wholeUnit, termHashes, qsIrHash, mlxIrHash,
        leanFileSha256, outTermHashes, firstDiffReason, firstDiff, searchSummaryFile,
        opFamily, provedShape, caveats, caveatNotes },
      keyJson)
  return out

private def parseCaveatRegistryJson (raw : String) : Except String (Array CaveatRegistryEntry) := do
  let json ← Json.parse raw
  let schema ← getStrField json "schema"
  unless schema == "quickproof/caveats/v1" do
    throw s!"unsupported caveat registry schema '{schema}' (expected 'quickproof/caveats/v1')"
  let arr ← (← json.getObjVal? "caveats").getArr?
  let mut out : Array CaveatRegistryEntry := #[]
  for item in arr do
    let id ← getStrField item "id"
    let irDialect ← getStrField item "ir_dialect"
    let requiresOpFamily ← getBoolField item "requires_op_family"
    let requiresShape ← getBoolField item "requires_shape"
    let globalTests ← getStrArrayField item "global_tests"
    let famArr ← (← item.getObjVal? "family_tests").getArr?
    let mut familyTests : Array CaveatFamilyTests := #[]
    for ft in famArr do
      let opFamily ← getStrField ft "op_family"
      let shape ← getOptStrField ft "shape"
      let tests ← getStrArrayField ft "tests"
      familyTests := familyTests.push { opFamily, shape, tests }
    out := out.push { id, irDialect, requiresOpFamily, requiresShape, globalTests, familyTests }
  return out

private def parseTestStatus (item : Json) : Except String CaveatTestStatus := do
  let st ← getStrField item "status"
  let reason := (← getOptStrField item "reason").getD ""
  match st with
  | "passed" => return .passed
  | "failed" => return .failed reason
  | "unverified" => return .unverified reason
  | other => throw s!"unsupported caveat test status '{other}'"

/-- Parse same-CI-run caveat test results (`QP_CAVEAT_TESTS`, written by src/caveat_test_runner.zig),
    and the `device` object the probes ran on, when the file has one (recorded, never gated on).
    Rejects any `attested_device_fragment` entry or caller-supplied `attestation_verified` flag;
    device fragments are accepted ONLY from `QP_VERIFIED_DEVICE_FRAGMENTS`. -/
private def parseSameCiCaveatTestsJson (raw : String) :
    Except String (Array CaveatTestResult × Option Json) := do
  let json ← Json.parse raw
  let schema ← getStrField json "schema"
  unless schema == "quickproof/caveat-tests/v1" do
    throw s!"unsupported QP_CAVEAT_TESTS schema '{schema}' (expected 'quickproof/caveat-tests/v1')"
  let device ← match getOptField json "device" with
    | none => pure none
    | some d => do let _ ← d.getObj?; pure (some d)
  let arr ← (← json.getObjVal? "tests").getArr?
  let mut out : Array CaveatTestResult := #[]
  for item in arr do
    if hasField item "attestation_verified" then
      throw "caller-supplied 'attestation_verified' field is forbidden on a QP_CAVEAT_TESTS test"
    let testId ← getStrField item "test_id"
    let status ← parseTestStatus item
    let provenance ← match getOptField item "provenance" with
      | none => pure none
      | some pj =>
        if hasField pj "attestation_verified" then
          throw "caller-supplied 'attestation_verified' field is forbidden in a QP_CAVEAT_TESTS provenance"
        let kind ← getStrField pj "kind"
        match kind with
        | "same_ci_run" =>
          let runId ← getStrField pj "run_id"
          let commitSha ← getStrField pj "commit_sha"
          let workflowId ← getStrField pj "workflow_identity"
          pure (some (.sameCiRun runId commitSha workflowId))
        | "attested_device_fragment" =>
          throw "attested_device_fragment is forbidden in QP_CAVEAT_TESTS; use QP_VERIFIED_DEVICE_FRAGMENTS produced by the trusted attestation verification step"
        | other => throw s!"unsupported provenance kind '{other}' in QP_CAVEAT_TESTS"
    out := out.push { testId, status, provenance }
  return (out, device)

/-- Parse verified device fragment test results (`QP_VERIFIED_DEVICE_FRAGMENTS`). The audit trusts
    this whole file: only the workflow step that verifies the attestations (`gh attestation verify`
    against the base workflow identity) may ever write it. Never accepts a caller-supplied
    `attestation_verified` boolean. -/
private def parseVerifiedDeviceFragmentsJson (raw : String) :
    Except String (Array CaveatTestResult) := do
  let json ← Json.parse raw
  let schema ← getStrField json "schema"
  unless schema == "quickproof/verified-device-fragments/v1" do
    throw s!"unsupported QP_VERIFIED_DEVICE_FRAGMENTS schema '{schema}' (expected 'quickproof/verified-device-fragments/v1')"
  let arr ← (← json.getObjVal? "fragments").getArr?
  let mut out : Array CaveatTestResult := #[]
  for item in arr do
    if hasField item "attestation_verified" then
      throw "caller-supplied 'attestation_verified' field is forbidden in QP_VERIFIED_DEVICE_FRAGMENTS"
    let testId ← getStrField item "test_id"
    let status ← parseTestStatus item
    let provenance ← match status with
      | .passed =>
        let runId ← getStrField item "run_id"
        let commitSha ← getStrField item "commit_sha"
        let binSha ← getStrField item "test_binary_sha256"
        let workflowId ← getStrField item "workflow_identity"
        let bundleSha ← getStrField item "attestation_bundle_sha256"
        unless isValidSha256 bundleSha do
          throw s!"invalid attestation_bundle_sha256 '{bundleSha}' for '{testId}' (expected 64-hex SHA-256)"
        pure (some (.attestedDeviceFragment runId commitSha binSha workflowId true))
      | _ => pure none
    out := out.push { testId, status, provenance }
  return out

/-- Parse `proof-gate.json` (`QP_PROOF_GATE`, schema `quickproof/proof-gate/v2`; v1 is refused).
    Verifies top-level run fields match every record; empty `records: []` is valid and leaves
    every `ir_equiv` obligation `unverified`. -/
private def parseProofGateJson (raw : String) : Except String (Array ProofGateRecord) := do
  let json ← Json.parse raw
  let schema ← getStrField json "schema"
  unless schema == "quickproof/proof-gate/v2" do
    throw s!"unsupported QP_PROOF_GATE schema '{schema}' (expected 'quickproof/proof-gate/v2')"
  let topCommit ← getStrField json "commit_sha"
  let topRun ← getStrField json "run_id"
  let topWf ← getStrField json "workflow_identity"
  unless isValidGitSha topCommit do
    throw s!"invalid top-level commit_sha '{topCommit}' in QP_PROOF_GATE"
  if topRun.isEmpty then
    throw "empty top-level run_id in QP_PROOF_GATE"
  if topWf.isEmpty then
    throw "empty top-level workflow_identity in QP_PROOF_GATE"
  let arr ← (← json.getObjVal? "records").getArr?
  let mut out : Array ProofGateRecord := #[]
  for item in arr do
    let name ← parseDottedName (← getStrField item "name")
    let pairId ← getStrField item "pair_id"
    let opFamily ← getStrField item "op_family"
    let provedShape ← getStrField item "proved_shape"
    let claimKind ← getStrField item "claim_kind"
    let axStrs ← getStrArrayField item "axioms"
    let mut axioms : Array Name := #[]
    for a in axStrs do
      axioms := axioms.push (← parseDottedName a)
    let verdictStr ← getStrField item "verdict"
    let reason := (← getOptStrField item "reason").getD ""
    let verdict ← match verdictStr with
      | "ok" => pure ProofGateVerdict.ok
      | "refused" => pure (ProofGateVerdict.refused reason)
      | other => throw s!"unsupported proof-gate verdict '{other}' for '{name}'"
    let commitSha ← getStrField item "commit_sha"
    let runId ← getStrField item "run_id"
    let workflowIdentity ← getStrField item "workflow_identity"
    unless commitSha == topCommit do
      throw s!"proof-gate record '{name}' commit_sha '{commitSha}' != top-level '{topCommit}'"
    unless runId == topRun do
      throw s!"proof-gate record '{name}' run_id '{runId}' != top-level '{topRun}'"
    unless workflowIdentity == topWf do
      throw s!"proof-gate record '{name}' workflow_identity '{workflowIdentity}' != top-level '{topWf}'"
    out := out.push { name, pairId, opFamily, provedShape, claimKind, axioms, verdict, commitSha, runId, workflowIdentity }
  return out

private def optStrJson : Option String → Json
  | some s => Json.str s
  | none => Json.null

private def firstDiffSideToJson (s : FirstDiffSide) : Json :=
  Json.mkObj [
    ("head", Json.str s.head),
    ("fn", Json.str s.fn),
    ("block", Json.str s.block),
    ("inst", toJson s.inst),
    ("ssa", Json.str s.ssa),
    ("dbg", optStrJson s.dbg)
  ]

private def firstDiffToJson (fd : FirstDiff) : Json :=
  Json.mkObj [
    ("cell", Json.mkObj [("buf", Json.str fd.cell.buf), ("idx", toJson fd.cell.idx)]),
    ("path", Json.arr (fd.path.map toJson)),
    ("qs", firstDiffSideToJson fd.qs),
    ("mlx", firstDiffSideToJson fd.mlx)
  ]

/-- One audit output row. `caveatDevice` is the device of QP_CAVEAT_TESTS, given for a proved row
    that counted a test from that file: the evidence names the device its coverage came from. -/
private def auditResultToJson (r : ObligationAuditResult) (keyJson : Option Json)
    (caveatDevice : Option Json) : Json :=
  let (statusStr, reasonOpt) := match r.status with
    | .proved => ("proved", none)
    | .unverified reason => ("unverified", some reason)
    | .refuted reason => ("refuted", some reason)
  let outTermJson := match r.outTermHashes with
    | some (qh, mh) => Json.mkObj [("qs", Json.str qh), ("mlx", Json.str mh)]
    | none => Json.null
  let firstDiffJson := match r.firstDiff with
    | some fd => firstDiffToJson fd
    | none => Json.null
  Json.mkObj [
    ("id", Json.str r.id),
    ("unit", Json.str r.unit),
    ("unit_hash", Json.str r.unitHash),
    ("qs_ir_hash", optStrJson r.qsIrHash),
    ("mlx_ir_hash", optStrJson r.mlxIrHash),
    ("ir_dialect", optStrJson r.irDialect),
    ("op_family", optStrJson r.opFamily),
    ("proved_shape", optStrJson r.provedShape),
    ("pair_id", optStrJson r.pairId),
    ("claim_kind", optStrJson r.claimKind),
    ("caveats", Json.arr (r.caveats.map Json.str)),
    ("caveat_notes", Json.arr (r.caveatNotes.map Json.str)),
    ("caveat_tests_passed", Json.arr (r.caveatTestsPassed.map Json.str)),
    ("caveat_device", caveatDevice.getD Json.null),
    ("status", Json.str statusStr),
    ("refutation_scope", optStrJson r.refutationScope),
    ("reason", optStrJson reasonOpt),
    ("thm", optStrJson (r.thmName.map Name.toString)),
    ("witness_def", optStrJson (r.witnessDef.map Name.toString)),
    ("lean_file_sha256", optStrJson r.leanFileSha256),
    ("axioms", Json.arr (r.axioms.map fun a => Json.str a.toString)),
    ("out_term_hashes", outTermJson),
    ("first_diff", firstDiffJson),
    ("search_summary_file", optStrJson r.searchSummaryFile),
    ("key", keyJson.getD Json.null)
  ]

private def formatCaveatsSuffix (r : ObligationAuditResult) : String :=
  let cavPart :=
    if r.caveats.isEmpty then ""
    else s!" caveats=[{String.intercalate "," r.caveats.toList}]"
  let notePart :=
    if r.caveatNotes.isEmpty then ""
    else s!" caveat_notes=[{String.intercalate "; " r.caveatNotes.toList}]"
  cavPart ++ notePart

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
  let auditOutPath? := (← IO.getEnv "QP_AUDIT_OUT").filter (!·.isEmpty)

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
  let ledgerWithKeys ← match parseLedgerJson ledgerRaw with
    | .ok v => pure v
    | .error e => throwError "QP_LEDGER parse error: {e}"
  let genWithKeys ← match parseGeneratedJson genRaw with
    | .ok v => pure v
    | .error e => throwError "QP_GENERATED parse error: {e}"
  let ledger := ledgerWithKeys.map Prod.fst
  let generated := genWithKeys.map Prod.fst

  let registryPath := ((← IO.getEnv "QP_CAVEATS_REGISTRY").filter (!·.isEmpty)).getD "targets/caveats.json"
  let registryRaw ← IO.FS.readFile registryPath
  let caveatRegistry ← match parseCaveatRegistryJson registryRaw with
    | .ok v => pure v
    | .error e => throwError "QP_CAVEATS_REGISTRY parse error ({registryPath}): {e}"

  let mut caveatTests : Array CaveatTestResult := #[]
  let mut ciDevice : Option Json := none
  if let some ctPath := (← IO.getEnv "QP_CAVEAT_TESTS").filter (!·.isEmpty) then
    let ctRaw ← IO.FS.readFile ctPath
    match parseSameCiCaveatTestsJson ctRaw with
    | .ok (v, d) =>
      caveatTests := caveatTests ++ v
      ciDevice := d
    | .error e => throwError "QP_CAVEAT_TESTS parse error: {e}"
  let ciTestIds := caveatTests.map (·.testId)
  if let some dfPath := (← IO.getEnv "QP_VERIFIED_DEVICE_FRAGMENTS").filter (!·.isEmpty) then
    let dfRaw ← IO.FS.readFile dfPath
    match parseVerifiedDeviceFragmentsJson dfRaw with
    | .ok v => caveatTests := caveatTests ++ v
    | .error e => throwError "QP_VERIFIED_DEVICE_FRAGMENTS parse error: {e}"

  let commitSha? := (← IO.getEnv "QP_AUDIT_COMMIT_SHA").filter (!·.isEmpty)
  let workflowId? := (← IO.getEnv "QP_AUDIT_WORKFLOW_IDENTITY").filter (!·.isEmpty)
  let runId? := (← IO.getEnv "QP_AUDIT_RUN_ID").filter (!·.isEmpty)
  let caveatContext? : Option CaveatAuditContext ←
    match commitSha?, workflowId?, runId? with
    | none, none, none => pure none
    | some c, some w, r? =>
      pure (some { commitSha := c, expectedWorkflowIdentity := w, currentRunId := r? })
    | _, _, _ =>
      throwError "AUDIT INTEGRITY ERROR: QP_AUDIT_COMMIT_SHA and QP_AUDIT_WORKFLOW_IDENTITY must both be set when audit provenance context is supplied"

  let mut proofGateRecords : Array ProofGateRecord := #[]
  if let some pgPath := (← IO.getEnv "QP_PROOF_GATE").filter (!·.isEmpty) then
    let pgRaw ← IO.FS.readFile pgPath
    match parseProofGateJson pgRaw with
    | .ok v => proofGateRecords := v
    | .error e => throwError "QP_PROOF_GATE parse error: {e}"

  let report ← Elab.Command.liftTermElabM
    (auditLedger ledger generated caveatRegistry caveatTests caveatContext? proofGateRecords)
  if report.obligations.isEmpty then
    throwError "INCOMPLETE: obligation set is empty (0 of 0)"

  let mut provedCount : Nat := 0
  let mut unverifiedCount : Nat := 0
  let mut refutedCount : Nat := 0
  let mut jsonRows : Array Json := #[]
  for r in report.obligations do
    let thmStr := match r.thmName with | some n => n.toString | none => "-"
    let keyJson :=
      match ledgerWithKeys.find? (fun p => p.1.id == r.id) with
      | some (_, some k) => some k
      | _ =>
        match genWithKeys.find? (fun p => p.1.unit == r.unit) with
        | some (_, some k) => some k
        | _ => none
    if let some kj := keyJson then
      if let some kqs := getOptField kj "qs_ir_sha256" then
        let kqsStr ← match kqs.getStr? with
          | .ok s => pure s
          | .error e => throwError "AUDIT INTEGRITY ERROR ({r.id}): invalid key.qs_ir_sha256: {e}"
        if r.qsIrHash != some kqsStr then
          throwError "AUDIT INTEGRITY ERROR ({r.id}): key.qs_ir_sha256 '{kqsStr}' disagrees with qs_ir_hash"
      if let some kmlx := getOptField kj "mlx_ir_sha256" then
        let kmlxStr ← match kmlx.getStr? with
          | .ok s => pure s
          | .error e => throwError "AUDIT INTEGRITY ERROR ({r.id}): invalid key.mlx_ir_sha256: {e}"
        if r.mlxIrHash != some kmlxStr then
          throwError "AUDIT INTEGRITY ERROR ({r.id}): key.mlx_ir_sha256 '{kmlxStr}' disagrees with mlx_ir_hash"
    let rowDevice := if r.status == .proved && r.caveatTestsPassed.any ciTestIds.contains then ciDevice else none
    jsonRows := jsonRows.push (auditResultToJson r keyJson rowDevice)
    let cavSuffix := formatCaveatsSuffix r
    match r.status with
    | .proved =>
      let some n := r.thmName
        | throwError "internal error: obligation '{r.id}' marked proved without theorem name"
      provedCount := provedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} proved {thmStr}{cavSuffix}"
      Elab.Command.liftCoreM (emitMutationTarget n)
    | .unverified reason =>
      unverifiedCount := unverifiedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} unverified {thmStr}{cavSuffix} {reason}"
    | .refuted reason =>
      refutedCount := refutedCount + 1
      IO.println s!"QUICKPROOF_OBLIGATION {r.id} {r.unit} {r.unitHash} refuted {thmStr}{cavSuffix} {reason}"
      if r.refutationScope == some "reference_model" then
        if let some n := r.thmName then
          Elab.Command.liftCoreM (emitMutationTarget n)
  for m in report.models do
    IO.println s!"QUICKPROOF_MODEL {m.id} {m.thmName}"
    Elab.Command.liftCoreM (emitMutationTarget m.thmName)
  IO.println s!"code obligations proved: {provedCount} of {report.obligations.size}"
  IO.println s!"model theorems: {report.models.size} (not code)"

  -- Write structured JSON audit output only after all integrity checks pass, before exiting
  -- non-zero on unverified/refuted rows so receipt_v2.rb gets full structured metadata.
  if let some outPath := auditOutPath? then
    -- The audit only ever creates a new file (O_CREAT | O_EXCL). Anything already at the path (a
    -- stale output, an input, a hardlink or symlink to one, a directory) fails the run and is never
    -- opened, deleted or truncated.
    try
      IO.FS.withFile outPath .writeNew (·.putStr ((Json.arr jsonRows).pretty ++ "\n"))
    catch e =>
      throwError "AUDIT INTEGRITY ERROR: QP_AUDIT_OUT '{outPath}' must be a new path: {e.toMessageData}"

  if refutedCount > 0 then
    throwError "REFUTED: {refutedCount} obligation(s) failed claim or hash check ({provedCount} of {report.obligations.size} proved, {unverifiedCount} unverified)"
  if unverifiedCount > 0 || provedCount != report.obligations.size then
    throwError "INCOMPLETE: {unverifiedCount} obligation(s) unverified ({provedCount} of {report.obligations.size} proved)"
