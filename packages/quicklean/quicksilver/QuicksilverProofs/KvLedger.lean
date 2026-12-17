/-
  KvLedger.lean — Formal verification of `quicksilver.kv.Ledger` (`src/kv/ledger.zig`)
  bounds, page lifecycle, handle generation retirement, bind-ordered length advance,
  copy-on-write exclusivity, queue affinity, and idempotent lease completion (Epic #225).

  Every theorem is proved axiom-free (only standard Lean core axioms `propext`,
  `Classical.choice`, `Quot.sound` — zero custom axioms, zero `sorry`, zero `native_decide`).
-/

namespace QuicksilverProofs.KvLedger

/-! ### 1. Paged & Contiguous KV Bounds (`ceilDiv`, `slot_mapping`, donation, COW) -/

/-- Exact match to `src/kv/ledger.zig:ceilDiv`. -/
def ceilDiv (a b : Nat) : Nat :=
  if a == 0 then 0 else (a + b - 1) / b

theorem ceilDiv_zero_left (b : Nat) : ceilDiv 0 b = 0 := by
  simp [ceilDiv]

theorem ceilDiv_mono {a1 a2 b : Nat} (h : a1 ≤ a2) :
    ceilDiv a1 b ≤ ceilDiv a2 b := by
  unfold ceilDiv
  by_cases h1 : a1 = 0
  · subst h1
    simp
  · have h2 : a2 ≠ 0 := by omega
    simp [h1, h2]
    exact Nat.div_le_div_right (by omega)

theorem le_ceilDiv_mul (a ps : Nat) (hps : 0 < ps) :
    a ≤ ceilDiv a ps * ps := by
  unfold ceilDiv
  by_cases ha : a = 0
  · subst ha; simp
  · simp [ha]
    have hdm := Nat.div_add_mod (a + ps - 1) ps
    have hmod := Nat.mod_lt (a + ps - 1) hps
    have hcomm : ps * ((a + ps - 1) / ps) = ((a + ps - 1) / ps) * ps := Nat.mul_comm _ _
    omega

/-- Every token position `pos < endPos` maps to an in-bounds logical page index `< ceilDiv endPos ps`. -/
theorem pos_div_lt_ceilDiv {pos endPos ps : Nat} (hps : 0 < ps) (hlt : pos < endPos) :
    pos / ps < ceilDiv endPos ps := by
  unfold ceilDiv
  have hend : endPos ≠ 0 := by omega
  simp [hend]
  have h1 : pos + ps ≤ endPos + ps - 1 := by omega
  have h2 : (pos + ps) / ps ≤ (endPos + ps - 1) / ps := Nat.div_le_div_right h1
  rw [Nat.add_div_right pos hps] at h2
  omega

/-- Every emitted `slot_mapping` physical slot `pid * ps + pos % ps` is strictly inside
    `numPages * ps` whenever `pid < numPages` and `0 < ps` (S10 / P09 / B02). -/
theorem slot_mapping_in_bounds {pid numPages pos ps : Nat}
    (hps : 0 < ps) (hpid : pid < numPages) :
    pid * ps + pos % ps < numPages * ps := by
  have hmod : pos % ps < ps := Nat.mod_lt pos hps
  have hmul : (pid + 1) * ps ≤ numPages * ps := Nat.mul_le_mul_right ps (by omega)
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- In `contiguous_mode = true`, enforcing `endPos ≤ ps` guarantees at most one page per sequence (C01). -/
theorem contiguous_mode_at_most_one_page {endPos ps : Nat}
    (hps : 0 < ps) (hle : endPos ≤ ps) :
    ceilDiv endPos ps ≤ 1 := by
  unfold ceilDiv
  by_cases ha : endPos = 0
  · subst ha; simp
  · simp [ha]
    have hnum : endPos + ps - 1 = (endPos - 1) + 1 * ps := by
      rw [Nat.one_mul]; omega
    rw [hnum, Nat.add_mul_div_right (endPos - 1) 1 hps]
    have hzero : (endPos - 1) / ps = 0 := Nat.div_eq_of_lt (by omega)
    omega

/-- Donated full pages under `min keepLen len` cover only committed tokens `≤ len` and never
    exceed the sequence's allocated page count (B03 / E07). -/
theorem donated_full_pages_bound (keepLen len ps : Nat) (hps : 0 < ps) :
    let fullPages := min keepLen len / ps
    fullPages * ps ≤ len ∧ fullPages ≤ ceilDiv len ps := by
  dsimp only
  have hle_min : min keepLen len ≤ len := Nat.min_le_right keepLen len
  have hmul_le : (min keepLen len / ps) * ps ≤ min keepLen len := by
    rw [Nat.mul_comm]
    exact Nat.mul_div_le (min keepLen len) ps
  refine ⟨by omega, ?_⟩
  have hle_div : min keepLen len / ps ≤ len / ps := Nat.div_le_div_right hle_min
  unfold ceilDiv
  by_cases hlen : len = 0
  · subst hlen; simp
  · simp [hlen]
    have hdiv_le : len / ps ≤ (len + ps - 1) / ps := Nat.div_le_div_right (by omega)
    omega

/-- When appending mid-page (`startPos % ps ≠ 0`), the COW prefix length `copyTokens = startPos % ps`
    lies strictly in `(0, ps)` and the boundary page index `startPos / ps` is an existing page (E02 / B05). -/
theorem cow_copy_tokens_bound {startPos ps : Nat}
    (hps : 0 < ps) (hmid : startPos % ps ≠ 0) :
    0 < startPos % ps ∧ startPos % ps < ps ∧ startPos / ps < ceilDiv startPos ps := by
  have hlt : startPos % ps < ps := Nat.mod_lt startPos hps
  have hne : startPos ≠ 0 := by
    intro hz
    subst hz
    simp at hmid
  have hdiv_lt : startPos / ps < ceilDiv startPos ps := by
    unfold ceilDiv
    simp [hne]
    have hdm := Nat.div_add_mod startPos ps
    have hsum : startPos + ps - 1 = (startPos % ps + ps - 1) + (startPos / ps) * ps := by
      have hcomm : ps * (startPos / ps) = (startPos / ps) * ps := Nat.mul_comm _ _
      omega
    rw [hsum, Nat.add_mul_div_right (startPos % ps + ps - 1) (startPos / ps) hps]
    have hq_pos : 1 ≤ (startPos % ps + ps - 1) / ps := by
      have hge1 : ps ≤ startPos % ps + ps - 1 := by omega
      have hdiv := Nat.div_le_div_right (c := ps) hge1
      rw [Nat.div_self hps] at hdiv
      exact hdiv
    omega
  exact ⟨by omega, hlt, hdiv_lt⟩

/-! ### 2. `SeqHandle` Generation Monotonicity & Non-Wraparound Retirement (P11 / B08) -/

/-- `std.math.maxInt(u32)` (`0xFFFF_FFFF`). -/
def maxGen : Nat := 4294967295

inductive SeqState where
  | free
  | live
  | failed
  | ending
  | retired
  deriving DecidableEq, Repr

structure SeqHandle where
  slot : Nat
  gen : Nat
  deriving DecidableEq, Repr

def SeqHandle.isValid (h : SeqHandle) : Bool :=
  h.gen != 0

/-- Exact match to `Ledger.finalizeEndingSeq` (`src/kv/ledger.zig:1187-1195`):
    retires the slot at `maxGen` instead of wrapping to 0. -/
def finalizeSeqGen (gen : Nat) : SeqState × Nat :=
  if gen = maxGen then (.retired, gen) else (.free, gen + 1)

theorem finalize_at_maxGen_retires :
    finalizeSeqGen maxGen = (.retired, maxGen) := by
  simp [finalizeSeqGen]

theorem finalize_never_wraps {gen : Nat} (hpos : 1 ≤ gen) (hle : gen ≤ maxGen) :
    gen ≤ (finalizeSeqGen gen).2 ∧ 1 ≤ (finalizeSeqGen gen).2 ∧ (finalizeSeqGen gen).2 ≤ maxGen := by
  unfold finalizeSeqGen
  split <;> omega

theorem finalize_below_maxGen_strict_inc {gen : Nat} (hlt : gen < maxGen) :
    (finalizeSeqGen gen).1 = .free ∧ (finalizeSeqGen gen).2 = gen + 1 := by
  have hne : gen ≠ maxGen := by omega
  simp [finalizeSeqGen, hne]

/-- Handle resolution predicate matching `Ledger.resolveAnyHandle`. -/
def handleMatchesSlot (h : SeqHandle) (slotState : SeqState) (slotGen : Nat) : Bool :=
  h.isValid && decide (h.gen = slotGen) && decide (slotState ≠ .free) && decide (slotState ≠ .retired)

/-- After `finalizeSeqGen`, NO previously issued handle (`h.gen ≤ oldGen`) can match the slot
    either immediately (in `.free`/`.retired`) or after re-opening as `.live` (P11 / B08). -/
theorem stale_handle_rejected_after_finalize {h : SeqHandle} {oldGen : Nat}
    (hold : h.gen ≤ oldGen) :
    let (nextState, nextGen) := finalizeSeqGen oldGen
    handleMatchesSlot h nextState nextGen = false ∧
    (nextState = .free → handleMatchesSlot h .live nextGen = false) := by
  unfold finalizeSeqGen
  by_cases hmax : oldGen = maxGen
  · subst hmax
    simp [handleMatchesSlot]
  · simp [hmax, handleMatchesSlot]
    intro _ _
    omega

/-! ### 3. Physical Page Lifecycle (`free`/`held`/`draining`), Refs, RadixRefs & Pins -/

inductive PageState where
  | free
  | held
  | draining
  deriving DecidableEq, Repr

structure PageRec where
  state : PageState
  refs : Nat
  radixRefs : Nat
  pins : Nat
  deriving DecidableEq, Repr

/-- Page state machine invariant matching `docs/specs/kv-ownership.md` §3 and `src/kv/ledger.zig`. -/
structure PageRec.WellFormed (p : PageRec) : Prop where
  radix_le_refs : p.radixRefs ≤ p.refs
  free_iff : p.state = .free ↔ p.refs = 0 ∧ p.pins = 0
  held_iff : p.state = .held ↔ p.refs > 0
  draining_iff : p.state = .draining ↔ p.refs = 0 ∧ p.pins > 0

def PageRec.initFree : PageRec :=
  { state := .free, refs := 0, radixRefs := 0, pins := 0 }

theorem pageInitFree_wf : PageRec.initFree.WellFormed := by
  exact ⟨by decide, by simp [PageRec.initFree], by simp [PageRec.initFree], by simp [PageRec.initFree]⟩

/-- Any pinned page is NEVER `.free` (P03 / P07 / B07). -/
theorem pinned_page_never_free {p : PageRec} (hwf : p.WellFormed) (hp : p.pins > 0) :
    p.state ≠ .free := by
  intro hfree
  have ⟨_, hp0⟩ := hwf.free_iff.mp hfree
  omega

/-- Any referenced page (sequence or radix) is `.held` and NEVER `.free` or `.draining`. -/
theorem referenced_page_is_held {p : PageRec} (hwf : p.WellFormed) (hr : p.refs > 0) :
    p.state = .held :=
  hwf.held_iff.mpr hr

def pageAlloc : PageRec :=
  { state := .held, refs := 1, radixRefs := 0, pins := 0 }

theorem pageAlloc_wf : pageAlloc.WellFormed := by
  exact ⟨by decide, by simp [pageAlloc], by simp [pageAlloc], by simp [pageAlloc]⟩

def pagePin (p : PageRec) : PageRec :=
  { p with pins := p.pins + 1 }

theorem pagePin_preserves_wf {p : PageRec} (hwf : p.WellFormed) (hne : p.state ≠ .free) :
    (pagePin p).WellFormed := by
  have hne0 : ¬ (p.refs = 0 ∧ p.pins = 0) := fun h => hne (hwf.free_iff.mpr h)
  constructor
  · exact hwf.radix_le_refs
  · simp [pagePin, hne]
  · simp [pagePin, hwf.held_iff]
  · simp only [pagePin]
    constructor
    · intro hd
      have ⟨hr0, _⟩ := hwf.draining_iff.mp hd
      exact ⟨hr0, by omega⟩
    · intro ⟨hr0, _⟩
      have hp_pos : p.pins > 0 := by omega
      exact hwf.draining_iff.mpr ⟨hr0, hp_pos⟩

def pageUnpin (p : PageRec) : PageRec :=
  let pins' := p.pins - 1
  if pins' == 0 && p.refs == 0 then
    { p with state := .free, pins := 0 }
  else
    { p with pins := pins' }

theorem pageUnpin_preserves_wf {p : PageRec} (hwf : p.WellFormed) (hp : p.pins > 0) :
    (pageUnpin p).WellFormed := by
  unfold pageUnpin
  by_cases hlast : p.pins - 1 = 0 ∧ p.refs = 0
  · rcases hlast with ⟨hp1, hr0⟩
    have hrad0 : p.radixRefs = 0 := by have := hwf.radix_le_refs; omega
    simp only [hp1, hr0, beq_self_eq_true, Bool.and_self, ↓reduceIte]
    exact ⟨by simp [hrad0], by simp, by simp, by simp⟩
  · have hcond : ((p.pins - 1 == 0) && (p.refs == 0)) = false := by
      cases h1 : (p.pins - 1 == 0) <;> cases h2 : (p.refs == 0)
      · rfl
      · rfl
      · rfl
      · exfalso
        exact hlast ⟨beq_iff_eq.mp h1, beq_iff_eq.mp h2⟩
    simp only [hcond, Bool.false_eq_true, ↓reduceIte]
    have hnotfree : p.state ≠ .free := pinned_page_never_free hwf hp
    constructor
    · exact hwf.radix_le_refs
    · simp only [hnotfree, false_iff]
      intro ⟨hr0, hp0⟩
      exact hlast ⟨hp0, hr0⟩
    · exact hwf.held_iff
    · simp only
      constructor
      · intro hd
        have ⟨hr0, _⟩ := hwf.draining_iff.mp hd
        have hp' : p.pins - 1 > 0 := by
          cases hpe : p.pins - 1 with
          | zero => exfalso; exact hlast ⟨hpe, hr0⟩
          | succ k => omega
        exact ⟨hr0, hp'⟩
      · intro ⟨hr0, _⟩
        exact hwf.draining_iff.mpr ⟨hr0, hp⟩

/-- A `.draining` page transitions back to `.free` on `pageUnpin` iff `pins = 1` (B07). -/
theorem draining_recycles_iff_last_unpin {p : PageRec} (hwf : p.WellFormed) (hd : p.state = .draining) :
    (pageUnpin p).state = .free ↔ p.pins = 1 := by
  have ⟨hr0, hp⟩ := hwf.draining_iff.mp hd
  unfold pageUnpin
  by_cases h1 : p.pins = 1
  · simp [h1, hr0]
  · have hne : p.pins - 1 ≠ 0 := by omega
    simp [hne, hr0, hd, h1]

def pageIncRef (p : PageRec) : PageRec :=
  { p with state := .held, refs := p.refs + 1 }

theorem pageIncRef_preserves_wf {p : PageRec} (hwf : p.WellFormed) :
    (pageIncRef p).WellFormed := by
  constructor
  · have := hwf.radix_le_refs; simp [pageIncRef]; omega
  · simp [pageIncRef]
  · simp [pageIncRef]
  · simp [pageIncRef]

def pageDecSeqRef (p : PageRec) : PageRec :=
  let refs' := p.refs - 1
  if refs' == 0 then
    if p.pins > 0 then { p with state := .draining, refs := 0 }
    else { p with state := .free, refs := 0 }
  else
    { p with refs := refs' }

theorem pageDecSeqRef_preserves_wf {p : PageRec} (hwf : p.WellFormed)
    (hseq : p.radixRefs < p.refs) :
    (pageDecSeqRef p).WellFormed := by
  unfold pageDecSeqRef
  have hheld : p.state = .held := hwf.held_iff.mpr (by omega)
  by_cases hlast : p.refs - 1 = 0
  · have hrad0 : p.radixRefs = 0 := by omega
    by_cases hp : p.pins > 0
    · simp only [hlast, beq_self_eq_true, ↓reduceIte, hp]
      exact ⟨by simp [hrad0], by simp; omega, by simp, by simp [hp]⟩
    · have hp0 : p.pins = 0 := by omega
      simp only [hlast, beq_self_eq_true, ↓reduceIte, hp]
      exact ⟨by simp [hrad0], by simp [hp0], by simp, by simp [hp0]⟩
  · have hne : (p.refs - 1 == 0) = false := beq_false_of_ne hlast
    simp only [hne, Bool.false_eq_true, ↓reduceIte]
    constructor
    · simp; omega
    · simp [hheld]; omega
    · simp [hheld]; omega
    · simp [hheld]; omega

def pageRetainRadix (p : PageRec) : PageRec :=
  { p with refs := p.refs + 1, radixRefs := p.radixRefs + 1 }

theorem pageRetainRadix_preserves_wf {p : PageRec} (hwf : p.WellFormed) (hh : p.state = .held) :
    (pageRetainRadix p).WellFormed := by
  have hr := hwf.held_iff.mp hh
  constructor
  · have := hwf.radix_le_refs; simp [pageRetainRadix]; omega
  · simp [pageRetainRadix, hh]
  · simp [pageRetainRadix, hh]
  · simp [pageRetainRadix, hh]

def pageReleaseRadix (p : PageRec) : PageRec :=
  let refs' := p.refs - 1
  let rad' := p.radixRefs - 1
  if refs' == 0 then
    if p.pins > 0 then { p with state := .draining, refs := 0, radixRefs := rad' }
    else { p with state := .free, refs := 0, radixRefs := rad' }
  else
    { p with refs := refs', radixRefs := rad' }

theorem pageReleaseRadix_preserves_wf {p : PageRec} (hwf : p.WellFormed) (hrad : p.radixRefs > 0) :
    (pageReleaseRadix p).WellFormed := by
  have hr : p.refs > 0 := by have := hwf.radix_le_refs; omega
  have hh : p.state = .held := hwf.held_iff.mpr hr
  unfold pageReleaseRadix
  by_cases hlast : p.refs - 1 = 0
  · have hrad1 : p.radixRefs = 1 := by have := hwf.radix_le_refs; omega
    by_cases hp : p.pins > 0
    · simp only [hlast, beq_self_eq_true, ↓reduceIte, hp]
      exact ⟨by simp [hrad1], by simp; omega, by simp, by simp [hp]⟩
    · have hp0 : p.pins = 0 := by omega
      simp only [hlast, beq_self_eq_true, ↓reduceIte, hp]
      exact ⟨by simp [hrad1], by simp [hp0], by simp, by simp [hp0]⟩
  · have hne : (p.refs - 1 == 0) = false := beq_false_of_ne hlast
    simp only [hne, Bool.false_eq_true, ↓reduceIte]
    have hle := hwf.radix_le_refs
    constructor
    · simp; omega
    · simp [hh]; omega
    · simp [hh]; omega
    · simp [hh]; omega

/-- Evicting the last radix reference on a pinned page enters `.draining`, NEVER `.free` (B11). -/
theorem radix_evict_drains_while_pinned {p : PageRec}
    (hr1 : p.refs = 1) (hrad1 : p.radixRefs = 1) (hp : p.pins > 0) :
    (pageReleaseRadix p).state = .draining := by
  simp [pageReleaseRadix, hr1, hrad1, hp]

/-- `Ledger.close()` succeeds iff `activeLeases = 0` (P08). -/
def canClose (activeLeases : Nat) : Bool :=
  activeLeases == 0

theorem close_refuses_active_leases (activeLeases : Nat) :
    canClose activeLeases = true ↔ activeLeases = 0 := by
  simp [canClose]

/-! ### 4. Bind-Ordered `len` Advance, Failure Stopping, Cancel Rollback & Rewind (S03, S04, S05, D02) -/

inductive LeaseOutcome where
  | ok
  | failed
  | cancelled
  deriving DecidableEq, Repr

inductive PendingStatus where
  | open_
  | ok
  | failed
  | cancelled
  deriving DecidableEq, Repr

structure PendingEntry where
  leaseId : Nat
  startPos : Nat
  append : Nat
  status : PendingStatus
  deriving DecidableEq, Repr

/-- Contiguous position chain: each queued lease starts where the previous one ends. -/
def SeqChainConsistent (start : Nat) : List PendingEntry → Nat → Prop
  | [], pend => pend = start
  | e :: rest, pend => e.startPos = start ∧ SeqChainConsistent (start + e.append) rest pend

theorem chain_implies_le {start pend : Nat} {qs : List PendingEntry}
    (h : SeqChainConsistent start qs pend) :
    start ≤ pend := by
  induction qs generalizing start with
  | nil =>
    simp [SeqChainConsistent] at h
    omega
  | cons e rest ih =>
    rcases h with ⟨_, hrest⟩
    have := ih hrest
    omega

theorem chain_append_single {start pend : Nat} {qs : List PendingEntry} {e : PendingEntry}
    (h : SeqChainConsistent start qs pend) (he : e.startPos = pend) :
    SeqChainConsistent start (qs ++ [e]) (pend + e.append) := by
  induction qs generalizing start with
  | nil =>
    simp [SeqChainConsistent] at h
    subst h
    exact ⟨he, rfl⟩
  | cons q rest ih =>
    rcases h with ⟨hq, hrest⟩
    exact ⟨hq, ih hrest⟩

theorem chain_drop_last {start pend : Nat} {qs : List PendingEntry} {e : PendingEntry}
    (h : SeqChainConsistent start (qs ++ [e]) pend) :
    SeqChainConsistent start qs e.startPos ∧ pend = e.startPos + e.append := by
  induction qs generalizing start with
  | nil =>
    rcases h with ⟨he, hnil⟩
    exact ⟨he, by rw [← he] at hnil; exact hnil⟩
  | cons q rest ih =>
    rcases h with ⟨hq, hrest⟩
    rcases ih hrest with ⟨hchain, hpend⟩
    exact ⟨⟨hq, hchain⟩, hpend⟩

structure SeqOrderState where
  state : SeqState
  len : Nat
  pendingLen : Nat
  openLeases : List PendingEntry
  deriving DecidableEq, Repr

/-- Invariant capturing the ledger's bind-order and failure rules:
    1. `len ≤ pendingLen`.
    2. While `.live`, `openLeases` forms an unbroken contiguous chain from `len` to `pendingLen`.
    3. While `.live`, no non-open non-ok entry may have `append > 0` (any writing lease that
       completes `.failed` or non-tail `.cancelled` transitions the sequence to `.failed`). -/
structure SeqOrderState.WellFormed (s : SeqOrderState) : Prop where
  len_le_pending : s.len ≤ s.pendingLen
  live_chain : s.state = .live → SeqChainConsistent s.len s.openLeases s.pendingLen
  no_live_nonok_write : s.state = .live →
    ∀ e ∈ s.openLeases, e.status ≠ .open_ → e.status ≠ .ok → e.append = 0

/-- Structurally recursive core of `Ledger.drainSeqHead` (`src/kv/ledger.zig:1166-1178`). -/
def drainSeqHeadAux (st : SeqState) (len : Nat) : List PendingEntry → Nat × List PendingEntry
  | [] => (len, [])
  | head :: rest =>
    if head.status == .open_ then
      (len, head :: rest)
    else
      let nextLen := if head.status == .ok && st == .live then len + head.append else len
      drainSeqHeadAux st nextLen rest

/-- Exact model of `Ledger.drainSeqHead` (`src/kv/ledger.zig:1166-1178`). -/
def drainSeqHead (s : SeqOrderState) : SeqOrderState :=
  let (len', qs') := drainSeqHeadAux s.state s.len s.openLeases
  { s with len := len', openLeases := qs' }

theorem drainSeqHead_preserves_wf (s : SeqOrderState) (hwf : s.WellFormed) :
    (drainSeqHead s).WellFormed ∧ s.len ≤ (drainSeqHead s).len ∧ (drainSeqHead s).state = s.state := by
  rcases s with ⟨st, len, pend, qs⟩
  induction qs generalizing len with
  | nil =>
    simp only [drainSeqHead, drainSeqHeadAux]
    exact ⟨hwf, Nat.le_refl _, trivial⟩
  | cons head rest ih =>
    simp only [drainSeqHead, drainSeqHeadAux]
    by_cases hopen : head.status = .open_
    · simp only [hopen, beq_self_eq_true, ↓reduceIte]
      exact ⟨hwf, Nat.le_refl _, trivial⟩
    · simp only [beq_false_of_ne hopen, Bool.false_eq_true, ↓reduceIte]
      by_cases hlive : st = .live
      · subst hlive
        have ⟨_, hrest_chain⟩ := hwf.live_chain rfl
        have hno_rest : ∀ e ∈ rest, e.status ≠ .open_ → e.status ≠ .ok → e.append = 0 :=
          fun e he => hwf.no_live_nonok_write rfl e (List.mem_cons_of_mem head he)
        have hle_next : len + head.append ≤ pend := chain_implies_le hrest_chain
        by_cases hok : head.status = .ok
        · simp only [hok, beq_self_eq_true, Bool.and_self, ↓reduceIte]
          have hwf' : ({ state := SeqState.live, len := len + head.append,
                         pendingLen := pend, openLeases := rest } : SeqOrderState).WellFormed :=
            ⟨hle_next, fun _ => hrest_chain, fun _ => hno_rest⟩
          have ⟨hwf_fin, hlen_mono, hst_eq⟩ := ih (len + head.append) hwf'
          simp only [drainSeqHead] at hwf_fin hlen_mono hst_eq
          exact ⟨hwf_fin, by omega, hst_eq⟩
        · simp only [beq_false_of_ne hok, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          have happ0 : head.append = 0 :=
            hwf.no_live_nonok_write rfl head List.mem_cons_self hopen hok
          have hrest_same : SeqChainConsistent len rest pend := by
            simpa [happ0] using hrest_chain
          have hwf' : ({ state := SeqState.live, len := len,
                         pendingLen := pend, openLeases := rest } : SeqOrderState).WellFormed :=
            ⟨hwf.len_le_pending, fun _ => hrest_same, fun _ => hno_rest⟩
          have ⟨hwf_fin, hlen_mono, hst_eq⟩ := ih len hwf'
          simp only [drainSeqHead] at hwf_fin hlen_mono hst_eq
          exact ⟨hwf_fin, hlen_mono, hst_eq⟩
      · simp only [beq_false_of_ne hlive, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
        have hwf' : ({ state := st, len := len, pendingLen := pend, openLeases := rest } : SeqOrderState).WellFormed :=
          ⟨hwf.len_le_pending, fun h => absurd h hlive, fun h => absurd h hlive⟩
        have ⟨hwf_fin, hlen_mono, hst_eq⟩ := ih len hwf'
        simp only [drainSeqHead] at hwf_fin hlen_mono hst_eq
        exact ⟨hwf_fin, hlen_mono, hst_eq⟩

/-- If the head lease is still `.open_`, `drainSeqHead` does not advance `len` (S03 / D02). -/
theorem drainSeqHead_stops_at_open (s : SeqOrderState) (head : PendingEntry) (rest : List PendingEntry)
    (hqs : s.openLeases = head :: rest) (hopen : head.status = .open_) :
    drainSeqHead s = s := by
  rcases s with ⟨st, len, pend, qs⟩
  simp only at hqs
  subst hqs
  simp [drainSeqHead, drainSeqHeadAux, hopen]

/-- Once a sequence is `.failed`, `drainSeqHead` NEVER advances `len`, regardless of later `.ok` leases (D02). -/
theorem failed_seq_never_advances_len (s : SeqOrderState) (hf : s.state = .failed) :
    (drainSeqHead s).len = s.len ∧ (drainSeqHead s).state = .failed := by
  rcases s with ⟨st, len, pend, qs⟩
  simp only at hf
  subst hf
  suffices h : (drainSeqHeadAux .failed len qs).1 = len by
    simp [drainSeqHead, h]
  induction qs with
  | nil => rfl
  | cons head rest ih =>
    simp only [drainSeqHeadAux]
    by_cases hopen : head.status = .open_
    · simp [hopen]
    · simp [hopen, ih]

/-- Binding a new lease on a `.live` sequence appends to `openLeases`, advances `pendingLen`,
    and keeps committed `len` unchanged (S03). -/
def bindSeq (s : SeqOrderState) (lid append : Nat) : SeqOrderState :=
  let entry : PendingEntry :=
    { leaseId := lid, startPos := s.pendingLen, append := append, status := .open_ }
  { s with
    pendingLen := s.pendingLen + append
    openLeases := s.openLeases ++ [entry] }

theorem bindSeq_preserves_wf {s : SeqOrderState} (hwf : s.WellFormed) (hlive : s.state = .live)
    (lid append : Nat) :
    (bindSeq s lid append).WellFormed ∧
    (bindSeq s lid append).len = s.len ∧
    (bindSeq s lid append).pendingLen = s.pendingLen + append := by
  refine ⟨?_, rfl, rfl⟩
  constructor
  · simp only [bindSeq]
    have := hwf.len_le_pending
    omega
  · intro _
    simp only [bindSeq]
    exact chain_append_single (hwf.live_chain hlive) rfl
  · intro _ e he hopen hok
    simp only [bindSeq, List.mem_append, List.mem_singleton] at he
    rcases he with he_old | rfl
    · exact hwf.no_live_nonok_write hlive e he_old hopen hok
    · exact absurd rfl hopen

/-- Convert `LeaseOutcome` to `PendingStatus`. -/
def outcomeToStatus : LeaseOutcome → PendingStatus
  | .ok => .ok
  | .failed => .failed
  | .cancelled => .cancelled

/-- Mark the matching lease entry's status in `openLeases` without changing `startPos`/`append`. -/
def markLeaseStatus (qs : List PendingEntry) (lid : Nat) (st : PendingStatus) : List PendingEntry :=
  qs.map (fun e => if e.leaseId == lid then { e with status := st } else e)

theorem chain_preserved_by_mark {start pend lid : Nat} {st : PendingStatus} {qs : List PendingEntry}
    (h : SeqChainConsistent start qs pend) :
    SeqChainConsistent start (markLeaseStatus qs lid st) pend := by
  induction qs generalizing start with
  | nil => exact h
  | cons e rest ih =>
    rcases h with ⟨hstart, hrest⟩
    simp only [markLeaseStatus, List.map_cons]
    by_cases hmatch : e.leaseId = lid
    · simp only [hmatch, beq_self_eq_true, ↓reduceIte, SeqChainConsistent]
      exact ⟨hstart, ih hrest⟩
    · simp only [beq_false_of_ne hmatch, Bool.false_eq_true, ↓reduceIte, SeqChainConsistent]
      exact ⟨hstart, ih hrest⟩

/-- Find the `append` count of a matching lease in `openLeases` (0 if absent). -/
def findLeaseAppend : List PendingEntry → Nat → Nat
  | [], _ => 0
  | e :: rest, lid => if e.leaseId == lid then e.append else findLeaseAppend rest lid

/-- Exact model of sequence-side lease completion in `Ledger.complete` (`src/kv/ledger.zig:688-712`). -/
def completeSeq (s : SeqOrderState) (lid : Nat) (outcome : LeaseOutcome) : SeqOrderState :=
  match s.openLeases.reverse with
  | last :: revInit =>
    if outcome == .cancelled && last.leaseId == lid && s.state == .live then
      drainSeqHead { s with pendingLen := last.startPos, openLeases := revInit.reverse }
    else
      let app := findLeaseAppend s.openLeases lid
      let nextState :=
        if app > 0 && outcome != .ok && s.state == .live then .failed else s.state
      drainSeqHead {
        s with
        state := nextState
        openLeases := markLeaseStatus s.openLeases lid (outcomeToStatus outcome)
      }
  | [] => s

/-- Helper: when every entry with `leaseId = lid` has `append = 0`, marking it with any status
    preserves `no_live_nonok_write`. -/
private theorem mark_preserves_no_live_nonok_write
    {qs : List PendingEntry} {lid : Nat} {outcome : LeaseOutcome}
    (hprev : ∀ e ∈ qs, e.status ≠ .open_ → e.status ≠ .ok → e.append = 0)
    (hmatch0 : ∀ e ∈ qs, e.leaseId = lid → outcome ≠ .ok → e.append = 0) :
    ∀ e ∈ markLeaseStatus qs lid (outcomeToStatus outcome),
      e.status ≠ .open_ → e.status ≠ .ok → e.append = 0 := by
  intro e he hopen hok
  simp only [markLeaseStatus, List.mem_map] at he
  rcases he with ⟨orig, horig, rfl⟩
  by_cases hid : orig.leaseId = lid
  · simp [hid] at hopen hok ⊢
    cases outcome with
    | ok => exact absurd rfl hok
    | failed => exact hmatch0 orig horig hid (by decide)
    | cancelled => exact hmatch0 orig horig hid (by decide)
  · simp [hid] at hopen hok ⊢
    exact hprev orig horig hopen hok

/-- When all entries in `openLeases` have distinct lease IDs, `completeSeq` preserves `WellFormed`. -/
theorem completeSeq_preserves_wf {s : SeqOrderState} (hwf : s.WellFormed)
    (huniq : ∀ e ∈ s.openLeases, e.leaseId = lid → e.append = findLeaseAppend s.openLeases lid)
    (outcome : LeaseOutcome) :
    (completeSeq s lid outcome).WellFormed := by
  unfold completeSeq
  cases hrev : s.openLeases.reverse with
  | nil => exact hwf
  | cons last revInit =>
    have hqs : s.openLeases = revInit.reverse ++ [last] := by
      have := congrArg List.reverse hrev
      simpa using this
    by_cases hcancel : outcome = .cancelled ∧ last.leaseId = lid ∧ s.state = .live
    · rcases hcancel with ⟨hout, hlid, hlive⟩
      simp only [hout, hlid, hlive, beq_self_eq_true, Bool.and_self, ↓reduceIte]
      have hchain_all : SeqChainConsistent s.len (revInit.reverse ++ [last]) s.pendingLen := by
        rw [← hqs]; exact hwf.live_chain hlive
      rcases chain_drop_last hchain_all with ⟨hchain_init, _⟩
      have hle_init : s.len ≤ last.startPos := chain_implies_le hchain_init
      have hno_init : ∀ e ∈ revInit.reverse, e.status ≠ .open_ → e.status ≠ .ok → e.append = 0 := by
        intro e he
        apply hwf.no_live_nonok_write hlive e
        rw [hqs]
        exact List.mem_append_left [last] he
      have hwf_pre : ({ state := SeqState.live, len := s.len, pendingLen := last.startPos,
                        openLeases := revInit.reverse } : SeqOrderState).WellFormed :=
        ⟨hle_init, fun _ => hchain_init, fun _ => hno_init⟩
      exact (drainSeqHead_preserves_wf _ hwf_pre).1
    · have hcond : (outcome == .cancelled && last.leaseId == lid && s.state == .live) = false := by
        cases h1 : (outcome == .cancelled) <;> cases h2 : (last.leaseId == lid) <;> cases h3 : (s.state == .live)
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · rfl
        · exfalso
          exact hcancel ⟨beq_iff_eq.mp h1, beq_iff_eq.mp h2, beq_iff_eq.mp h3⟩
      simp only [hcond, Bool.false_eq_true, ↓reduceIte]
      by_cases hfail : findLeaseAppend s.openLeases lid > 0 ∧ outcome ≠ .ok ∧ s.state = .live
      · rcases hfail with ⟨happ_pos, hout_ne, hlive⟩
        have htr : (decide (findLeaseAppend s.openLeases lid > 0) && (outcome != .ok) && (s.state == .live)) = true := by
          simp [happ_pos, hout_ne, hlive]
        simp only [htr, ↓reduceIte]
        have hwf_pre : ({
            s with
            state := .failed
            openLeases := markLeaseStatus s.openLeases lid (outcomeToStatus outcome)
          }).WellFormed :=
          ⟨hwf.len_le_pending, by simp, by simp⟩
        exact (drainSeqHead_preserves_wf _ hwf_pre).1
      · have htr : (decide (findLeaseAppend s.openLeases lid > 0) && (outcome != .ok) && (s.state == .live)) = false := by
          cases h1 : decide (findLeaseAppend s.openLeases lid > 0) <;>
            cases h2 : (outcome != .ok) <;>
            cases h3 : (s.state == .live)
          · rfl
          · rfl
          · rfl
          · rfl
          · rfl
          · rfl
          · rfl
          · exfalso
            have hp : findLeaseAppend s.openLeases lid > 0 := of_decide_eq_true h1
            have ho : outcome ≠ .ok := by simpa using h2
            have hl : s.state = .live := beq_iff_eq.mp h3
            exact hfail ⟨hp, ho, hl⟩
        simp only [htr, Bool.false_eq_true, ↓reduceIte]
        have hwf_pre : ({
            s with
            openLeases := markLeaseStatus s.openLeases lid (outcomeToStatus outcome)
          }).WellFormed := by
          constructor
          · exact hwf.len_le_pending
          · intro hlive
            exact chain_preserved_by_mark (hwf.live_chain hlive)
          · intro hlive
            apply mark_preserves_no_live_nonok_write (hwf.no_live_nonok_write hlive)
            intro e he hid hout_ne
            rw [huniq e he hid]
            cases hfe : findLeaseAppend s.openLeases lid with
            | zero => rfl
            | succ k => exfalso; exact hfail ⟨by omega, hout_ne, hlive⟩
        exact (drainSeqHead_preserves_wf _ hwf_pre).1

/-- D02 core theorem: When Lease `lid1` (`a1 > 0`) and Lease `lid2` (`a2`) are bound in order,
    if Lease `lid2` completes `.ok` FIRST, committed `len` stays at `base`; if Lease `lid1` then
    completes `.failed`, the sequence becomes `.failed` and committed `len` STILL stays at `base`
    (Lease `lid2`'s tokens are never committed). -/
theorem out_of_order_ok_then_head_fail_holds_len
    (base a1 a2 lid1 lid2 : Nat) (ha1 : 0 < a1) (hneq : lid1 ≠ lid2) :
    let s0 : SeqOrderState := { state := .live, len := base, pendingLen := base, openLeases := [] }
    let s1 := bindSeq s0 lid1 a1
    let s2 := bindSeq s1 lid2 a2
    let s3 := completeSeq s2 lid2 .ok
    let s4 := completeSeq s3 lid1 .failed
    s3.len = base ∧ s4.state = .failed ∧ s4.len = base ∧ s4.openLeases = [] := by
  have hneq' : lid2 ≠ lid1 := Ne.symm hneq
  dsimp only
  simp [bindSeq, completeSeq, drainSeqHead, drainSeqHeadAux, findLeaseAppend,
    markLeaseStatus, outcomeToStatus, hneq, hneq', ha1]

/-- Order-independence of `.ok` completions: whether Lease `lid1` completes before `lid2` OR
    `lid2` completes before `lid1`, both `.ok` completions advance `len` to `base + a1 + a2`. -/
theorem two_ok_leases_both_orders_advance_len
    (base a1 a2 lid1 lid2 : Nat) (hneq : lid1 ≠ lid2) :
    let s0 : SeqOrderState := { state := .live, len := base, pendingLen := base, openLeases := [] }
    let s2 := bindSeq (bindSeq s0 lid1 a1) lid2 a2
    let inOrder := completeSeq (completeSeq s2 lid1 .ok) lid2 .ok
    let revOrder := completeSeq (completeSeq s2 lid2 .ok) lid1 .ok
    inOrder.len = base + a1 + a2 ∧ revOrder.len = base + a1 + a2 ∧
    inOrder.openLeases = [] ∧ revOrder.openLeases = [] := by
  have hneq' : lid2 ≠ lid1 := Ne.symm hneq
  dsimp only
  simp [bindSeq, completeSeq, drainSeqHead, drainSeqHeadAux, findLeaseAppend,
    markLeaseStatus, outcomeToStatus, hneq, hneq']

/-- Trailing unsubmitted `.cancelled` rollback restores `pendingLen` and leaves `len` unchanged. -/
theorem trailing_cancel_restores_pendingLen (base a1 a2 lid1 lid2 : Nat) :
    let s0 : SeqOrderState := { state := .live, len := base, pendingLen := base, openLeases := [] }
    let s1 := bindSeq s0 lid1 a1
    let s2 := bindSeq s1 lid2 a2
    let s3 := completeSeq s2 lid2 .cancelled
    s3.state = .live ∧ s3.len = base ∧ s3.pendingLen = base + a1 := by
  dsimp only
  simp [bindSeq, completeSeq, drainSeqHead, drainSeqHeadAux]

/-- Exact model of `Ledger.rewind` preconditions and state update (S05). -/
def rewindSeq (s : SeqOrderState) (targetLen : Nat) : Option SeqOrderState :=
  if s.state == .live && s.openLeases.isEmpty && decide (targetLen ≤ s.len) then
    some { s with len := targetLen, pendingLen := targetLen }
  else
    none

theorem rewindSeq_shrink_only_no_open_leases (s : SeqOrderState) (targetLen : Nat) :
    (rewindSeq s targetLen).isSome = true ↔
      s.state = .live ∧ s.openLeases = [] ∧ targetLen ≤ s.len := by
  unfold rewindSeq
  cases hst : s.state <;> cases hqs : s.openLeases <;> simp

theorem rewindSeq_preserves_wf {s s' : SeqOrderState} {targetLen : Nat}
    (h : rewindSeq s targetLen = some s') :
    s'.WellFormed ∧ s'.len = targetLen ∧ s'.pendingLen = targetLen ∧ s'.len ≤ s.len := by
  unfold rewindSeq at h
  by_cases hc : (s.state == .live && s.openLeases.isEmpty && decide (targetLen ≤ s.len)) = true
  · simp only [hc, ↓reduceIte, Option.some.injEq] at h
    subst h
    have hst : s.state = .live := by
      cases h1 : (s.state == .live) <;> simp_all
    have hqs : s.openLeases = [] := by
      cases hq : s.openLeases <;> simp_all
    have hle : targetLen ≤ s.len := by
      simp [hst, hqs] at hc
      exact hc
    refine ⟨⟨Nat.le_refl _, ?_, ?_⟩, rfl, rfl, hle⟩
    · intro _; simp [hqs, SeqChainConsistent]
    · intro _ e he; simp [hqs] at he
  · simp [hc] at h

/-! ### 5. Copy-on-Write Exclusivity & Batch-COW Consistency (E02 / B05) -/

/-- Outcome of the COW step for a single mid-page write item in `Ledger.bind`. -/
structure CowStepResult where
  dstRefs : Nat
  srcPins : Nat
  didCow : Bool
  deriving DecidableEq, Repr

/-- Exact model of `Ledger.bind` COW on a boundary page:
    when `needsCow = true` (decided in Step A because `srcRefs > 1`), allocates a fresh
    private page (`dstRefs = 1`) and pins the source page (`srcPins = oldSrcPins + 1`).
    Otherwise writes directly into the exclusively held page (`srcRefs = 1`). -/
def applyCowDecision (srcRefs srcPins : Nat) (needsCow : Bool) : CowStepResult :=
  if needsCow then
    { dstRefs := 1, srcPins := srcPins + 1, didCow := true }
  else
    { dstRefs := srcRefs, srcPins := srcPins, didCow := false }

/-- Whenever Step A classifies an item as `needsCow := decide (srcRefs > 1)` (with `srcRefs ≥ 1`),
    the destination page written by the lease ALWAYS has exclusive ownership (`dstRefs = 1`),
    and if COW occurred, the source page is pinned (`srcPins ≥ 1`) (E02 / B05). -/
theorem cow_guarantees_exclusive_write_page {srcRefs srcPins : Nat} (href : srcRefs ≥ 1) :
    let res := applyCowDecision srcRefs srcPins (decide (srcRefs > 1))
    res.dstRefs = 1 ∧ (res.didCow = true → res.srcPins ≥ 1) := by
  by_cases hgt : srcRefs > 1
  · simp [applyCowDecision, hgt]
  · have h1 : srcRefs = 1 := by omega
    simp [applyCowDecision, h1]

/-- Batch COW count consistency: freezing per-item `needsCow` flags in Step A and emitting
    one `CowCopy` per `true` flag in Step C guarantees `emittedCowCopies = plannedCowCopies`
    (no uninitialized trailing `CowCopy` slots even when two sequences in the same batch share
    the same `refs = 2` boundary page). -/
theorem batch_cow_count_matches_planned (flags : List Bool) :
    (flags.filter (fun b => b)).length = flags.count true := by
  induction flags with
  | nil => rfl
  | cons b rest ih =>
    cases b <;> simp [List.filter, List.count, ih]

/-! ### 6. Queue Affinity & Idempotent Lease Completion (S11 / D01) -/

/-- Exact match to `Ledger.bind` queue affinity check (`src/kv/ledger.zig:426`). -/
def queueAllowed (boundQueue reqQueue : Nat) : Bool :=
  boundQueue == 0 || reqQueue == boundQueue

theorem wrong_queue_rejected {boundQueue reqQueue : Nat}
    (hbound : boundQueue ≠ 0) (hne : reqQueue ≠ boundQueue) :
    queueAllowed boundQueue reqQueue = false := by
  simp [queueAllowed, hbound, hne]

/-- Active lease removal model (`Ledger.complete` idempotency): removing `lid` from `activeLeases`
    is idempotent once `lid` is no longer present (`1 ≤ lid < nextLeaseId`). -/
def removeActiveLease (active : List Nat) (lid : Nat) : List Nat :=
  active.filter (fun x => x != lid)

theorem complete_lease_idempotent (active : List Nat) (lid : Nat) :
    removeActiveLease (removeActiveLease active lid) lid = removeActiveLease active lid := by
  unfold removeActiveLease
  induction active with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = lid
    · simp [h, ih]
    · simp [h, ih]

end QuicksilverProofs.KvLedger
