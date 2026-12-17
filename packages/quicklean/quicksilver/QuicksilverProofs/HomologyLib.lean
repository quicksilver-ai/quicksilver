/-
  HomologyLib.lean — Reusable Lean 4 pairing library for generated MLX <-> Quicksilver
  kernel homology proofs (Track HK / COV.2).

  Provides:
  - Standard generated theorem wrappers (`HomologyProved`, `HomologyCounterexample`)
    carrying explicit `(qsKernel, mlxKernel)` metadata for `Audit.lean` / `docs/METAL-HOMOLOGY.tsv`.
  - Pure index, stride, chunking, and fold equivalence lemmas lifted from `HomologousKernels.lean`
    (zero floating-point algebraic axioms).
  - Axiom-free proof tactics (`hk_equiv`, `hk_counterexample_size`) for generated pairs.
-/

import QuicksilverProofs.MlxVersion
import QuicksilverProofs.HwPrimitives

namespace QuicksilverProofs.HomologyLib

open QuicksilverProofs
open QuicksilverProofs.Hw

/-! ### Standard Generated Theorem Shapes -/

/-- Canonical status for a homologous Quicksilver <-> MLX Metal kernel pair. -/
inductive HomologyStatus where
  | proved
  | differsByDesign
  deriving DecidableEq, Repr

/-- Standard theorem wrapper for a proved homologous kernel pair pinned to Stock MLX.
    Reduces definitionally to `PinnedTo pin P` while retaining `qsKernel`/`mlxKernel`
    literals in the theorem type for `Audit.lean` (`QUICKLEAN_HOMOLOGY`) extraction. -/
abbrev HomologyProved (pin : MlxSourcePin) (_qsKernel _mlxKernel : String) (P : Prop) : Prop :=
  PinnedTo pin P

/-- Standard theorem wrapper for an intentional kernel divergence backed by an explicit
    counterexample witness (`qs ≠ mlx`). -/
abbrev HomologyCounterexample (pin : MlxSourcePin) (_qsKernel _mlxKernel : String) (P : Prop) : Prop :=
  PinnedTo pin P

/-! ### Reusable List / Fold Induction Lemmas (Pure Arithmetic, ZERO FP Axioms) -/

theorem foldl_append {α β : Type} (f : α → β → α) (init : α) (xs ys : List β) :
    (xs ++ ys).foldl f init = ys.foldl f (xs.foldl f init) := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih => simp [List.foldl, ih]

theorem foldl_congr_step {α β : Type} (f g : α → β → α) (xs : List β) (init : α)
    (hstep : ∀ a x, x ∈ xs → f a x = g a x) :
    xs.foldl f init = xs.foldl g init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [hstep init x List.mem_cons_self]
    exact ih (g init x) (fun a y hy => hstep a y (List.mem_cons_of_mem x hy))

theorem foldl_congr {α β : Type} (f g : α → β → α) (xs ys : List β) (init1 init2 : α)
    (hlist : xs = ys) (hinit : init1 = init2)
    (hstep : ∀ a x, x ∈ xs → f a x = g a x) :
    xs.foldl f init1 = ys.foldl g init2 := by
  subst hlist
  subst hinit
  exact foldl_congr_step f g xs init1 hstep

theorem foldl_map_eq {α β γ : Type} (f : α → γ → α) (h : β → γ) (xs : List β) (init : α) :
    (xs.map h).foldl f init = xs.foldl (fun a x => f a (h x)) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih (f init (h x))

theorem map_foldl_range_congr {α β : Type} (n : Nat) (r1 r2 : Nat → List β)
    (f : α → β → α) (init : α)
    (h : ∀ lane, lane < n → r1 lane = r2 lane) :
    (List.range n).map (fun lane => (r1 lane).foldl f init) =
      (List.range n).map (fun lane => (r2 lane).foldl f init) := by
  apply List.map_congr_left
  intro lane hmem
  rw [h lane (List.mem_range.mp hmem)]

theorem simdSumF32_range_congr (n : Nat) (f g : Nat → ExprTree)
    (h : ∀ lane, lane < n → f lane = g lane) :
    ExprTree.simdSumF32 ((List.range n).map f) =
      ExprTree.simdSumF32 ((List.range n).map g) := by
  congr 1
  apply List.map_congr_left
  intro lane hmem
  exact h lane (List.mem_range.mp hmem)

theorem simdMaxF32_range_congr (n : Nat) (f g : Nat → ExprTree)
    (h : ∀ lane, lane < n → f lane = g lane) :
    ExprTree.simdMaxF32 ((List.range n).map f) =
      ExprTree.simdMaxF32 ((List.range n).map g) := by
  congr 1
  apply List.map_congr_left
  intro lane hmem
  exact h lane (List.mem_range.mp hmem)

/-! ### Strided & Chunked Index Ranges -/

/-- Build the strided index list `[start, start + step, ...]` strictly below `limit`
    (structurally defined via `List.range` so kernel reduction / `decide` evaluates it cleanly). -/
def stridedRange (start step limit : Nat) : List Nat :=
  if step == 0 || start ≥ limit then
    []
  else
    let count := (limit - start + step - 1) / step
    (List.range count).map (fun i => start + i * step)

/-- Build the `tk`-chunked index list used by prefetched MLX kernels
    (`i = start; i + (tk-1)*step < limit; i += tk*step`, inner `t = 0..tk-1`, then tail). -/
def chunkedStridedRange (start step tk limit : Nat) : List Nat :=
  if step == 0 || tk == 0 || start ≥ limit then
    stridedRange start step limit
  else
    let total := (limit - start + step - 1) / step
    let nChunks := total / tk
    let mainIdxs :=
      (List.range nChunks).flatMap (fun c =>
        (List.range tk).map (fun t => start + (c * tk + t) * step))
    let tailStart := start + (nChunks * tk) * step
    mainIdxs ++ stridedRange tailStart step limit

theorem flatMap_range_mul (nChunks tk : Nat) (f : Nat → Nat) :
    (List.range nChunks).flatMap (fun c => (List.range tk).map (fun t => f (c * tk + t))) =
      (List.range (nChunks * tk)).map f := by
  induction nChunks with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
        List.append_nil, ih]
    have hmul : (m + 1) * tk = m * tk + tk := by rw [Nat.add_mul, Nat.one_mul]
    rw [hmul, List.range_add, List.map_append, List.map_map]
    congr 1

/-- Exact index-sequence equivalence between a `tk`-prefetched loop + tail and
    a flat strided loop. -/
theorem chunkedStridedRange_eq_stridedRange (start step tk limit : Nat) :
    chunkedStridedRange start step tk limit = stridedRange start step limit := by
  unfold chunkedStridedRange
  by_cases hguard : (step == 0 || tk == 0 || start ≥ limit) = true
  · simp [hguard]
  · simp only [hguard, Bool.false_eq_true, ↓reduceIte]
    have hstep : step > 0 := Nat.pos_of_ne_zero fun h0 => by
      simp [h0] at hguard
    have htk : tk > 0 := Nat.pos_of_ne_zero fun h0 => by
      simp [h0] at hguard
    have hlt : start < limit := Nat.lt_of_not_ge fun hge => by
      have : decide (start ≥ limit) = true := decide_eq_true hge
      simp [this] at hguard
    let total := (limit - start + step - 1) / step
    let nChunks := total / tk
    change (List.range nChunks).flatMap (fun c =>
      (List.range tk).map (fun t => start + (c * tk + t) * step)) ++
      stridedRange (start + nChunks * tk * step) step limit =
      stridedRange start step limit
    rw [flatMap_range_mul nChunks tk (fun i => start + i * step)]
    unfold stridedRange
    have hstep0 : (step == 0) = false := beq_false_of_ne (by omega)
    have hge0 : decide (start ≥ limit) = false := decide_eq_false (by omega)
    simp only [hstep0, hge0, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have hdiv : nChunks * tk + total % tk = total := by
      rw [Nat.mul_comm]
      exact Nat.div_add_mod total tk
    by_cases hrem : total % tk = 0
    · have heq : nChunks * tk = total := by omega
      have htailGe : start + nChunks * tk * step ≥ limit := by
        have hmul_ge : total * step ≥ limit - start := by
          have hdm := Nat.div_add_mod (limit - start + step - 1) step
          have hmod_lt := Nat.mod_lt (limit - start + step - 1) hstep
          have hcomm : step * ((limit - start + step - 1) / step) = total * step := Nat.mul_comm _ _
          omega
        rw [heq]
        omega
      have hge1 : decide (start + total * step ≥ limit) = true := by
        rw [← heq]
        exact decide_eq_true htailGe
      simp only [heq, hge1, ↓reduceIte, List.append_nil]
      rfl
    · have hremPos : total % tk > 0 := by omega
      have htailLt : start + nChunks * tk * step < limit := by
        have hle_strict : nChunks * tk + 1 ≤ total := by omega
        have hmul_lt : (total - 1) * step < limit - start := by
          have hsub : (total - 1) * step + step = total * step := by
            have : total ≥ 1 := by omega
            have h1 : total - 1 + 1 = total := by omega
            calc (total - 1) * step + step
                = (total - 1) * step + 1 * step := by rw [Nat.one_mul]
              _ = (total - 1 + 1) * step := by rw [← Nat.add_mul]
              _ = total * step := by rw [h1]
          have h2 : step * total ≤ limit - start + step - 1 :=
            Nat.mul_div_le (limit - start + step - 1) step
          have hcomm : step * total = total * step := Nat.mul_comm _ _
          omega
        have hmono : nChunks * tk * step ≤ (total - 1) * step :=
          Nat.mul_le_mul_right step (by omega)
        omega
      have hge1 : decide (start + nChunks * tk * step ≥ limit) = false := decide_eq_false (by omega)
      simp only [hge1, Bool.false_eq_true, ↓reduceIte]
      have htailCount :
          (limit - (start + nChunks * tk * step) + step - 1) / step = total % tk := by
        have hsub : limit - (start + nChunks * tk * step) + step - 1 =
                    (limit - start + step - 1) - nChunks * tk * step := by omega
        rw [hsub]
        have hmul_le : nChunks * tk * step ≤ limit - start + step - 1 := by omega
        have hdiv_sub :
            ((limit - start + step - 1) - nChunks * tk * step) / step =
              (limit - start + step - 1) / step - nChunks * tk := by
          have := Nat.add_mul_div_right ((limit - start + step - 1) - nChunks * tk * step) (nChunks * tk) hstep
          rw [Nat.sub_add_cancel hmul_le] at this
          omega
        rw [hdiv_sub]
        omega
      rw [htailCount]
      change List.map (fun i => start + i * step) (List.range (nChunks * tk)) ++
        List.map (fun i => start + nChunks * tk * step + i * step) (List.range (total % tk)) =
        List.map (fun i => start + i * step) (List.range total)
      conv => rhs; rw [← hdiv]
      rw [List.range_add, List.map_append, List.map_map]
      congr 1
      apply List.map_congr_left
      intro x _
      simp only [Function.comp]
      rw [Nat.add_mul]
      omega

theorem stridedRange_foldl_eq_chunked {α : Type} (f : α → Nat → α) (init : α)
    (start step tk limit : Nat) :
    (chunkedStridedRange start step tk limit).foldl f init =
      (stridedRange start step limit).foldl f init := by
  rw [chunkedStridedRange_eq_stridedRange]

/-- Exact index-sequence equivalence between `for (b = 0; b < q; b++)` (`bi = lane + step * b`)
    and `for (bi = lane; bi < step * q; bi += step)` for any positive stride `step` and `lane < step`. -/
theorem range_map_stride_eq_stridedRange (q step lane : Nat)
    (hstep : 0 < step) (hlane : lane < step) :
    (List.range q).map (fun b => lane + step * b) = stridedRange lane step (step * q) := by
  unfold stridedRange
  cases q with
  | zero =>
    have hge : decide (lane ≥ step * 0) = true := decide_eq_true (by omega)
    simp [hge]
  | succ m =>
    have hstep0 : (step == 0) = false := beq_false_of_ne (by omega)
    have hlt : lane < step * (m + 1) := by
      have hm : step * 1 ≤ step * (m + 1) := Nat.mul_le_mul_left step (by omega)
      omega
    have hge : decide (lane ≥ step * (m + 1)) = false := decide_eq_false (by omega)
    simp only [hstep0, hge, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have hcnt : (step * (m + 1) - lane + step - 1) / step = m + 1 := by
      have hcomm : step * (m + 1) = (m + 1) * step := Nat.mul_comm _ _
      have hnum : step * (m + 1) - lane + step - 1 = (step - 1 - lane) + (m + 1) * step := by omega
      rw [hnum, Nat.add_mul_div_right (step - 1 - lane) (m + 1) hstep]
      have hzero : (step - 1 - lane) / step = 0 := by
        have hdm := Nat.div_add_mod (step - 1 - lane) step
        by_cases h0 : (step - 1 - lane) / step = 0
        · exact h0
        · have h1 : 1 ≤ (step - 1 - lane) / step := by omega
          have hmul := Nat.mul_le_mul_left step h1
          omega
      rw [hzero]
      omega
    rw [hcnt]
    apply List.map_congr_left
    intro x _
    rw [Nat.mul_comm]

/-- Specialization of `range_map_stride_eq_stridedRange` to Apple Silicon SIMD width 32. -/
theorem range_map_stride32_eq_stridedRange (q lane : Nat) (hlane : lane < 32) :
    (List.range q).map (fun b => lane + 32 * b) = stridedRange lane 32 (32 * q) :=
  range_map_stride_eq_stridedRange q 32 lane (by omega) hlane

/-- A single-pass strided loop where `start < limit ≤ start + step` visits `[start]` once. -/
theorem stridedRange_singleton (start step limit : Nat)
    (hstep : 0 < step) (hlt : start < limit) (hsingle : limit ≤ start + step) :
    stridedRange start step limit = [start] := by
  unfold stridedRange
  have hstep0 : (step == 0) = false := beq_false_of_ne (by omega)
  have hge : decide (start ≥ limit) = false := decide_eq_false (by omega)
  simp only [hstep0, hge, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
  have hcnt : (limit - start + step - 1) / step = 1 := by
    have hdm := Nat.div_add_mod (limit - start + step - 1) step
    have hmod := Nat.mod_lt (limit - start + step - 1) hstep
    by_cases h0 : (limit - start + step - 1) / step = 0
    · rw [h0] at hdm
      simp at hdm
      omega
    · by_cases h2 : 2 ≤ (limit - start + step - 1) / step
      · have hmul := Nat.mul_le_mul_left step h2
        omega
      · omega
  rw [hcnt]
  simp

/-! ### Counterexample Helpers & Reusable Tactics -/

theorem expr_ne_of_size_ne {a b : ExprTree} (h : exprSize a ≠ exprSize b) : a ≠ b :=
  fun heq => h (congrArg exprSize heq)

/-- Close a generated homologous-kernel equivalence proof when both sides match
    syntactically or after normalizing `chunkedStridedRange` to `stridedRange`. -/
macro "hk_equiv" : tactic =>
  `(tactic| (intros; first | rfl | (simp only [chunkedStridedRange_eq_stridedRange]; rfl)))

/-- Close a concrete `ExprTree` divergence proof by comparing `exprSize`. -/
macro "hk_counterexample_size" : tactic =>
  `(tactic| (apply expr_ne_of_size_ne; decide))

/-! ### Self-Tests for Generated Theorem Shapes & Tactics -/

theorem hk_equiv_shape_self_test :
    HomologyProved Mlx_v0_33_0_266a9bd01 "qs_self_test" "mlx_self_test" (
      ∀ (x : ExprTree),
        ExprTree.f32Add .constF32One x = ExprTree.f32Add .constF32One x) := by
  hk_equiv

theorem hk_equiv_chunked_self_test :
    HomologyProved Mlx_v0_33_0_266a9bd01 "qs_chunked_self_test" "mlx_chunked_self_test" (
      ∀ (start step tk limit : Nat),
        (chunkedStridedRange start step tk limit).foldl (fun a k => ExprTree.f32Add a (.loadF32 ⟨0, k⟩)) .constF32Zero =
          (stridedRange start step limit).foldl (fun a k => ExprTree.f32Add a (.loadF32 ⟨0, k⟩)) .constF32Zero) := by
  hk_equiv

theorem hk_counterexample_shape_self_test :
    HomologyCounterexample Mlx_v0_33_0_266a9bd01 "qs_diff_self_test" "mlx_diff_self_test" (
      ExprTree.f32Add .constF32One .constF32Zero ≠ ExprTree.constF32One) := by
  hk_counterexample_size

end QuicksilverProofs.HomologyLib
