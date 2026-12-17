import QuicksilverProofs.GeneratedAbi

namespace QuicksilverProofs.AbiContract

mutual
  def AbiType.cCompat : AbiType → AbiType → Bool
    | .void, .void => true
    | .bool, .bool => true
    | .int b1 s1, .int b2 s2 => b1 == b2 && s1 == s2
    | .float b1, .float b2 => b1 == b2
    | .named n1, .named n2 => n1 == n2
    | .ptr c1 n1 _ p1, .ptr c2 n2 _ p2 =>
        c1 == c2 && n1 == n2 && p1.cCompat p2
    | .fnPtr n1 cc1 r1 ps1, .fnPtr n2 cc2 r2 ps2 =>
        n1 == n2 && cc1 == cc2 && r1.cCompat r2 && AbiType.cCompatList ps1 ps2
    | _, _ => false

  def AbiType.cCompatList : List AbiType → List AbiType → Bool
    | [], [] => true
    | a :: as, b :: bs => a.cCompat b && AbiType.cCompatList as bs
    | _, _ => false
end

def AbiSig.compatible (cSig zigSig : AbiSig) : Bool :=
  cSig.name == zigSig.name &&
  cSig.cc == .c &&
  zigSig.cc == .c &&
  cSig.ret.cCompat zigSig.ret &&
  AbiType.cCompatList cSig.params zigSig.params

-- Independent reference contract for mlx_array_new_data_managed_payload.
def expected_mlx_array_new_data_managed_payload : AbiSig where
  name := "mlx_array_new_data_managed_payload"
  cc := .c
  ret := .named "mlx_array"
  params := [
    .ptr false true false .void,
    .ptr true true false (.int 32 true),
    .int 32 true,
    .named "mlx_dtype",
    .ptr false true false .void,
    .fnPtr true .c .void [.ptr false true false .void]
  ]

theorem abi_managed_payload_equiv :
    AbiSig.compatible c_mlx_array_new_data_managed_payload zig_mlx_array_new_data_managed_payload = true ∧
    AbiSig.compatible c_mlx_array_new_data_managed_payload expected_mlx_array_new_data_managed_payload = true := by
  decide

-- Managed-array ownership lifecycle model and trace checker.
inductive ManagedEvent where
  | create (h : Nat)
  | retain (dst src : Nat)
  | read (h : Nat)
  | release (h : Nat)
  deriving Repr, DecidableEq

structure ManagedState where
  created : Bool
  handles : List Nat
  dtorCalls : Nat
  freed : Bool
  deriving Repr, DecidableEq

def ManagedState.init : ManagedState where
  created := false
  handles := []
  dtorCalls := 0
  freed := false

def ManagedState.inv (s : ManagedState) : Prop :=
  (s.created = false → s.handles = [] ∧ s.freed = false ∧ s.dtorCalls = 0) ∧
  (s.freed = true → s.handles = [] ∧ s.dtorCalls = 1) ∧
  (s.freed = false → s.dtorCalls = 0) ∧
  (s.created = true ∧ s.freed = false → s.handles ≠ [])

def stepManaged (s : ManagedState) : ManagedEvent → Option ManagedState
  | .create h =>
      if !s.created && !s.freed && s.handles.isEmpty && s.dtorCalls == 0 then
        some { created := true, handles := [h], dtorCalls := 0, freed := false }
      else
        none
  | .retain dst src =>
      if s.created && !s.freed && s.handles.contains src && !s.handles.contains dst then
        some { s with handles := dst :: s.handles }
      else
        none
  | .read h =>
      if s.created && !s.freed && s.dtorCalls == 0 && s.handles.contains h then
        some s
      else
        none
  | .release h =>
      if s.created && !s.freed && s.handles.contains h then
        let rest := s.handles.erase h
        if rest.isEmpty then
          some { s with handles := [], dtorCalls := s.dtorCalls + 1, freed := true }
        else
          some { s with handles := rest }
      else
        none

def replayManaged (s : ManagedState) : List ManagedEvent → Option ManagedState
  | [] => some s
  | e :: es =>
      match stepManaged s e with
      | some s' => replayManaged s' es
      | none => none

def traceDtorCounts (s : ManagedState) : List ManagedEvent → Option (List Nat)
  | [] => some []
  | e :: es =>
      match stepManaged s e with
      | some s' =>
          match traceDtorCounts s' es with
          | some rest => some (s'.dtorCalls :: rest)
          | none => none
      | none => none

def validTerminal (s : ManagedState) : Bool :=
  s.created && s.freed && s.handles.isEmpty && s.dtorCalls == 1

theorem managed_init_inv : ManagedState.init.inv := by
  simp [ManagedState.inv, ManagedState.init]

theorem managed_step_preserves_inv (s : ManagedState) (e : ManagedEvent) (s' : ManagedState)
    (hinv : s.inv) (hstep : stepManaged s e = some s') : s'.inv := by
  rcases hinv with ⟨hUninit, hFreed, hLive, hNonEmpty⟩
  cases e with
  | create h =>
      simp only [stepManaged] at hstep
      split at hstep
      · cases hstep
        simp [ManagedState.inv]
      · cases hstep
  | retain dst src =>
      simp only [stepManaged] at hstep
      split at hstep
      · next hcond =>
          cases hstep
          have hcr : s.created = true := by
            cases hc : s.created <;> simp [hc] at hcond ⊢
          have hnf : s.freed = false := by
            cases hf : s.freed <;> simp [hf] at hcond ⊢
          have hd0 : s.dtorCalls = 0 := hLive hnf
          simp [ManagedState.inv, hcr, hnf, hd0]
      · cases hstep
  | read h =>
      simp only [stepManaged] at hstep
      split at hstep
      · cases hstep
        exact ⟨hUninit, hFreed, hLive, hNonEmpty⟩
      · cases hstep
  | release h =>
      simp only [stepManaged] at hstep
      split at hstep
      · next hcond =>
          have hcr : s.created = true := by
            cases hc : s.created <;> simp [hc] at hcond ⊢
          have hnf : s.freed = false := by
            cases hf : s.freed <;> simp [hf] at hcond ⊢
          have hd0 : s.dtorCalls = 0 := hLive hnf
          split at hstep
          · cases hstep
            simp [ManagedState.inv, hcr, hd0]
          · next hne =>
              cases hstep
              have hrest : s.handles.erase h ≠ [] := by
                intro hemp
                simp [hemp] at hne
              simp [ManagedState.inv, hcr, hnf, hd0, hrest]
      · cases hstep

theorem managed_replay_preserves_inv (trace : List ManagedEvent) (s s' : ManagedState)
    (hinv : s.inv) (hrep : replayManaged s trace = some s') : s'.inv := by
  induction trace generalizing s with
  | nil =>
      simp [replayManaged] at hrep
      cases hrep
      exact hinv
  | cons e es ih =>
      simp only [replayManaged] at hrep
      cases hs : stepManaged s e with
      | none => simp [hs] at hrep
      | some s1 =>
          simp [hs] at hrep
          exact ih s1 (managed_step_preserves_inv s e s1 hinv hs) hrep

theorem managed_no_double_free (s : ManagedState) (h : Nat) (hf : s.freed = true) :
    stepManaged s (.release h) = none := by
  simp [stepManaged, hf]

theorem managed_no_use_after_free (s : ManagedState) (h : Nat) (hf : s.freed = true) :
    stepManaged s (.read h) = none := by
  simp [stepManaged, hf]

theorem managed_dtor_once_at_zero (trace : List ManagedEvent) (s' : ManagedState)
    (hrep : replayManaged ManagedState.init trace = some s') :
    s'.dtorCalls ≤ 1 ∧ (s'.dtorCalls = 1 ↔ s'.freed = true ∧ s'.handles = []) := by
  have hinv := managed_replay_preserves_inv trace ManagedState.init s' managed_init_inv hrep
  rcases hinv with ⟨_, hFreed, hLive, _⟩
  cases hf : s'.freed with
  | false =>
      have hd0 : s'.dtorCalls = 0 := hLive hf
      simp [hd0]
  | true =>
      have ⟨hh, hd1⟩ := hFreed hf
      simp [hh, hd1]

-- Exact lifecycle trace exercised by scripts/mlx-abi-smoke.c (scripts/abi/values.h).
def smokeManagedTrace : List ManagedEvent :=
  [.create 1, .retain 2 1, .release 1, .read 2, .release 2]

theorem managed_smoke_trace_accepted :
    (replayManaged ManagedState.init smokeManagedTrace).any validTerminal = true ∧
    traceDtorCounts ManagedState.init smokeManagedTrace = some [0, 0, 0, 0, 1] := by
  decide

theorem managed_double_release_rejected :
    replayManaged ManagedState.init (smokeManagedTrace ++ [.release 2]) = none := by
  decide

theorem managed_read_after_free_rejected :
    replayManaged ManagedState.init (smokeManagedTrace ++ [.read 2]) = none := by
  decide

theorem managed_leaked_trace_not_terminal :
    (replayManaged ManagedState.init [.create 1, .retain 2 1, .release 1]).any validTerminal = false := by
  decide

end QuicksilverProofs.AbiContract
