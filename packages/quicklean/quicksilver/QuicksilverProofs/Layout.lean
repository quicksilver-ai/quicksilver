/-
  Layout.lean — Unconditional formal equivalence of `isRowContiguous`,
  `isColContiguous`, and `mlx_contiguous(allow_col_major)` between Quicksilver Wave 11
  (`types.zig:210-220`, `mlx.zig:4427-4461`) and Stock MLX pinned to
  `Mlx_v0_33_0_266a9bd01` (`utils.h:197-216`, `array.cpp:174-176`,
  `backend/gpu/primitives.cpp:60-72`).
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.Layout

/-- Product of all dimensions (0D scalar has `elemCount [] = 1`). -/
def elemCount (shape : List Nat) : Nat :=
  shape.foldl (· * ·) 1

/-- Maximum dimension (0 for empty shape). -/
def maxDim (shape : List Nat) : Nat :=
  shape.foldl max 0

/-- Canonical row-contiguous strides (`types.zig:163-173`, `make_contiguous_strides`). -/
def makeRowContiguousStridesAux : List Nat → Int × List Int
  | [] => (1, [])
  | d :: ds =>
    let (nextStride, rest) := makeRowContiguousStridesAux ds
    (nextStride * Int.ofNat d, nextStride :: rest)

def makeRowContiguousStrides (shape : List Nat) : List Int :=
  (makeRowContiguousStridesAux shape).2

/-! ### Stock MLX `Mlx_v0_33_0_266a9bd01` faithful models -/

/-- Stock MLX `check_contiguity` row-contiguous pass (`mlx/backend/common/utils.h:201-208`).
    Walks `ri = ndim-1` down to `0`, requiring `strides[ri] == b_stride || shape[ri] == 1`. -/
def mlxRowContigLoop (pairsRev : List (Nat × Int)) (bStride : Int) (acc : Bool) : Bool :=
  match pairsRev with
  | [] => acc
  | (d, s) :: rest =>
    let ok := acc && (decide (s = bStride) || decide (d = 1))
    mlxRowContigLoop rest (bStride * Int.ofNat d) ok

def mlxIsRowContiguous (shape : List Nat) (strides : List Int) : Bool :=
  mlxRowContigLoop (shape.zip strides).reverse 1 true

/-- Stock MLX `check_contiguity` col-contiguous pass (`mlx/backend/common/utils.h:202-207`).
    Walks `i = 0` up to `ndim-1`, requiring `strides[i] == f_stride || shape[i] == 1`. -/
def mlxColContigLoop (pairs : List (Nat × Int)) (fStride : Int) (acc : Bool) : Bool :=
  match pairs with
  | [] => acc
  | (d, s) :: rest =>
    let ok := acc && (decide (s = fStride) || decide (d = 1))
    mlxColContigLoop rest (fStride * Int.ofNat d) ok

def mlxIsColContiguous (shape : List Nat) (strides : List Int) : Bool :=
  mlxColContigLoop (shape.zip strides) 1 true

/-- Stock MLX `array::set_data` col-contiguous formula (`mlx/array.cpp:175-176`). -/
def mlxSetDataColContiguous (shape : List Nat) : Bool :=
  let sz := elemCount shape
  decide (sz ≤ 1) || decide (sz = maxDim shape)

/-- Stock MLX `Contiguous::eval_gpu` aliasing decision (`mlx/backend/gpu/primitives.cpp:64-71`).
    Aliases (zero-copy `copy_shared_buffer`) iff `in.buffer_size() <= out.nbytes() + 16384`
    and `(row_contiguous || (allow_col_major && col_contiguous))`. -/
def mlxContiguousAliases
    (shape : List Nat) (strides : List Int)
    (inBufSize outNbytes : Nat) (allowColMajor : Bool) : Bool :=
  decide (inBufSize ≤ outNbytes + 16384) &&
    (mlxIsRowContiguous shape strides || (allowColMajor && mlxIsColContiguous shape strides))

/-! ### Quicksilver Wave 11 faithful models -/

/-- Quicksilver `Tensor.isRowContiguous` (`quicksilver/src/types.zig:210-220`):
    Walks `i = ndim-1` down to `0`: `if (shape[i] != 1 and strides[i] != expected) return false; expected *= shape[i];`. -/
def qsRowContigLoop (pairsRev : List (Nat × Int)) (expected : Int) : Bool :=
  match pairsRev with
  | [] => true
  | (d, s) :: rest =>
    if d != 1 && s != expected then false
    else qsRowContigLoop rest (expected * Int.ofNat d)

def qsIsRowContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsRowContigLoop (shape.zip strides).reverse 1

/-- Quicksilver `isColContiguous` (`quicksilver/src/mlx_compat/mlx.zig:4427-4436`):
    Walks `d = 0..ndim-1`: `if (dim != 1 and strides[d] != expected) return false; expected *= dim;`. -/
def qsColContigLoop (pairs : List (Nat × Int)) (expected : Int) : Bool :=
  match pairs with
  | [] => true
  | (d, s) :: rest =>
    if d != 1 && s != expected then false
    else qsColContigLoop rest (expected * Int.ofNat d)

def qsIsColContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsColContigLoop (shape.zip strides) 1

/-- Quicksilver `mlx_contiguous` aliasing decision (`quicksilver/src/mlx_compat/mlx.zig:4447-4461`):
    Checks `in_buf_len <= out_nbytes + 16384` and `(row_contiguous || (allow_col_major && col_contiguous))`. -/
def qsContiguousAliases
    (shape : List Nat) (strides : List Int)
    (inBufSize outNbytes : Nat) (allowColMajor : Bool) : Bool :=
  decide (inBufSize ≤ outNbytes + 16384) &&
    (qsIsRowContiguous shape strides || (allowColMajor && qsIsColContiguous shape strides))

/-! ### Helper lemmas for UNCONDITIONAL loop equivalence (ALL shapes, including 0-dim!) -/

private theorem mlxRowContigLoop_false (ps : List (Nat × Int)) (b : Int) :
    mlxRowContigLoop ps b false = false := by
  induction ps generalizing b with
  | nil => rfl
  | cons p rest ih =>
    simp [mlxRowContigLoop, ih]

private theorem mlxColContigLoop_false (ps : List (Nat × Int)) (f : Int) :
    mlxColContigLoop ps f false = false := by
  induction ps generalizing f with
  | nil => rfl
  | cons p rest ih =>
    simp [mlxColContigLoop, ih]

private theorem qsRowContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int) :
    qsRowContigLoop ps e = mlxRowContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    by_cases h1 : d = 1
    · subst h1
      simp [qsRowContigLoop, mlxRowContigLoop, ih]
    · by_cases hs : s = e
      · subst hs
        simp [qsRowContigLoop, mlxRowContigLoop, h1, ih]
      · simp [qsRowContigLoop, mlxRowContigLoop, h1, hs, mlxRowContigLoop_false]

private theorem qsColContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int) :
    qsColContigLoop ps e = mlxColContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    by_cases h1 : d = 1
    · subst h1
      simp [qsColContigLoop, mlxColContigLoop, ih]
    · by_cases hs : s = e
      · subst hs
        simp [qsColContigLoop, mlxColContigLoop, h1, ih]
      · simp [qsColContigLoop, mlxColContigLoop, h1, hs, mlxColContigLoop_false]

/-! ### Top-level Pinned Unconditional Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes including 0D, 1D, zero-sized `[2, 0]`, singleton-dim,
    and arbitrary N-D): Quicksilver Wave 11 `Tensor.isRowContiguous` (`types.zig:210-220`)
    equals Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity` on every input! -/
theorem isRowContiguous_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        qsIsRowContiguous shape strides = mlxIsRowContiguous shape strides) := by
  intro shape strides
  unfold qsIsRowContiguous mlxIsRowContiguous
  exact qsRowContigLoop_eq_mlx (shape.zip strides).reverse 1

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes including 0D, 1D, zero-sized `[0, 2]`, singleton-dim,
    and arbitrary N-D): Quicksilver Wave 11 `isColContiguous` (`mlx.zig:4427-4436`)
    equals Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity` on every input! -/
theorem isColContiguous_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        qsIsColContiguous shape strides = mlxIsColContiguous shape strides) := by
  intro shape strides
  unfold qsIsColContiguous mlxIsColContiguous
  exact qsColContigLoop_eq_mlx (shape.zip strides) 1

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes, strides, and backing buffer sizes):
    Quicksilver Wave 11 `mlx_contiguous(allow_col_major)` (`mlx.zig:4447-4461`) makes the
    exact same alias-vs-copy decision as Stock MLX `Mlx_v0_33_0_266a9bd01` `Contiguous::eval_gpu`! -/
theorem contiguous_alias_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int) (inBufSize outNbytes : Nat) (allowColMajor : Bool),
        qsContiguousAliases shape strides inBufSize outNbytes allowColMajor =
        mlxContiguousAliases shape strides inBufSize outNbytes allowColMajor) := by
  intro shape strides inBufSize outNbytes allowColMajor
  unfold qsContiguousAliases mlxContiguousAliases
  rw [isRowContiguous_equiv_all shape strides, isColContiguous_equiv_all shape strides]

/-- Concrete 0D, 1D, zero-dim (`[2, 0]`, `[0, 2]`), singleton-dim, 2D transposed, 4D, and
    `16384`-byte buffer-slack regression checks — all 3 pre-Wave-11 counterexamples now agree! -/
theorem layout_edge_cases_agree :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsIsRowContiguous [] [] = mlxIsRowContiguous [] [] ∧
      qsIsColContiguous [] [] = mlxIsColContiguous [] [] ∧
      qsIsRowContiguous [16] [2] = mlxIsRowContiguous [16] [2] ∧
      qsIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] =
        mlxIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] ∧
      qsIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] =
        mlxIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] ∧
      qsIsColContiguous [2048, 256] [1, 2048] = true ∧
      mlxIsColContiguous [2048, 256] [1, 2048] = true ∧
      qsIsColContiguous [1, 16, 1, 256] (makeRowContiguousStrides [1, 16, 1, 256]) =
        mlxSetDataColContiguous [1, 16, 1, 256] ∧
      qsIsColContiguous [1, 1, 1, 256] (makeRowContiguousStrides [1, 1, 1, 256]) =
        mlxSetDataColContiguous [1, 1, 1, 256] ∧
      -- Former counterexamples 1, 2, 3 all now agree bit-for-bit:
      qsIsRowContiguous [2, 0] [0, 5] = mlxIsRowContiguous [2, 0] [0, 5] ∧
      qsIsColContiguous [0, 2] [1, 99] = mlxIsColContiguous [0, 2] [1, 99] ∧
      qsContiguousAliases [16, 32] [32, 1] 65536 1024 false =
        mlxContiguousAliases [16, 32] [32, 1] 65536 1024 false) := by
  decide

-- Token-major expert dispatch. The host checks that tokens * routes fits u32.
-- A shared input row is selected without materializing a tiled activation.
theorem expertRowBound (tokens routes row : Nat) (ht : 0 < tokens)
    (hr : 0 < routes) (h : row < tokens * routes) :
    row / (tokens * routes / tokens) < tokens := by
  rw [Nat.mul_div_cancel_left _ ht]
  exact (Nat.div_lt_iff_lt_mul hr).mpr h

-- A successful prefix append stays within the allocated sequence dimension.
theorem kvAppendBound (capacity used count : Nat) (hu : used ≤ capacity)
    (hc : count ≤ capacity - used) : used + count ≤ capacity := by
  omega

-- Paged KV physical slot arithmetic (`src/llm.zig` `PagedKVCache.validate` / `populatePagedSlots`,
-- `src/metal/qs_llm.metal` `qs_llm_paged_kv_append_bf16`):
-- Under the host check `num_pages * page_size <= maxInt(i32)`, UInt32 slot arithmetic does not wrap,
-- stays strictly below `total_slots`, and casts losslessly to a non-negative `i32`.
def maxI32 : Nat := 2147483647

theorem pagedSlotI32Bound (num_pages page_size phys_page page_off : UInt32)
    (htotal : num_pages.toNat * page_size.toNat ≤ maxI32)
    (hp : phys_page < num_pages) (ho : page_off < page_size) :
    (phys_page * page_size + page_off).toNat = phys_page.toNat * page_size.toNat + page_off.toNat ∧
    (phys_page * page_size + page_off).toNat < num_pages.toNat * page_size.toNat ∧
    (phys_page * page_size + page_off).toNat ≤ maxI32 := by
  have hp' : phys_page.toNat < num_pages.toNat := hp
  have ho' : page_off.toNat < page_size.toNat := ho
  have h1 : (phys_page.toNat + 1) * page_size.toNat ≤ num_pages.toNat * page_size.toNat :=
    Nat.mul_le_mul_right page_size.toNat hp'
  have h2 : phys_page.toNat * page_size.toNat + page_off.toNat < (phys_page.toNat + 1) * page_size.toNat := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have hlt : phys_page.toNat * page_size.toNat + page_off.toNat < num_pages.toNat * page_size.toNat := by
    omega
  have hle : phys_page.toNat * page_size.toNat + page_off.toNat ≤ maxI32 := by
    omega
  have hprod_lt : phys_page.toNat * page_size.toNat < UInt32.size := by
    have : maxI32 < UInt32.size := by decide
    omega
  have hsum_lt : phys_page.toNat * page_size.toNat + page_off.toNat < UInt32.size := by
    have : maxI32 < UInt32.size := by decide
    omega
  have hmul : (phys_page * page_size).toNat = phys_page.toNat * page_size.toNat := by
    rw [UInt32.toNat_mul, Nat.mod_eq_of_lt hprod_lt]
  have hadd : (phys_page * page_size + page_off).toNat = phys_page.toNat * page_size.toNat + page_off.toNat := by
    rw [UInt32.toNat_add, hmul, Nat.mod_eq_of_lt hsum_lt]
  exact ⟨hadd, by omega, by omega⟩

-- Causal sliding-window kernel range (`src/metal/qs_llm.metal` `qs_llm_paged_gqa_attn_bf16` and
-- `qs_llm_dense_gqa_attn_bf16`, guarded by `validatePagedAttention` / `Step.attention`).
def kernelCausalRange (seq_len sq_total sq window : UInt32) : UInt32 × UInt32 :=
  let q_pos : UInt32 := (seq_len - sq_total) + sq
  let max_k : UInt32 := if seq_len < q_pos + 1 then seq_len else q_pos + 1
  let min_k : UInt32 := if window > 0 && max_k > window then max_k - window else 0
  (min_k, max_k)

theorem causalWindowKernelBound (seq_len sq_total sq window : UInt32)
    (hmax_seq : seq_len.toNat ≤ maxI32)
    (hsq_le : sq_total ≤ seq_len) (hsq_lt : sq < sq_total) :
    let (min_k, max_k) := kernelCausalRange seq_len sq_total sq window
    max_k.toNat = (seq_len.toNat - sq_total.toNat) + sq.toNat + 1 ∧
    min_k.toNat < max_k.toNat ∧
    max_k.toNat ≤ seq_len.toNat ∧
    (window.toNat > 0 → max_k.toNat - min_k.toNat ≤ window.toNat) := by
  have hsq_le' : sq_total.toNat ≤ seq_len.toNat := hsq_le
  have hsq_lt' : sq.toNat < sq_total.toNat := hsq_lt
  have hmax_val : seq_len.toNat ≤ 2147483647 := hmax_seq
  have hsub : (seq_len - sq_total).toNat = seq_len.toNat - sq_total.toNat :=
    UInt32.toNat_sub_of_le seq_len sq_total hsq_le
  have hq_nat_lt : (seq_len.toNat - sq_total.toNat) + sq.toNat < seq_len.toNat := by omega
  have hq_pos : ((seq_len - sq_total) + sq).toNat = (seq_len.toNat - sq_total.toNat) + sq.toNat := by
    rw [UInt32.toNat_add, hsub, Nat.mod_eq_of_lt (by omega)]
  have hq1 : ((seq_len - sq_total) + sq + 1).toNat = (seq_len.toNat - sq_total.toNat) + sq.toNat + 1 := by
    rw [UInt32.toNat_add, hq_pos]
    have h1 : (1 : UInt32).toNat = 1 := rfl
    rw [h1, Nat.mod_eq_of_lt (by omega)]
  have hnot_lt : ¬ (seq_len < (seq_len - sq_total) + sq + 1) := by
    intro hlt
    have hlt' : seq_len.toNat < ((seq_len - sq_total) + sq + 1).toNat := hlt
    omega
  dsimp only [kernelCausalRange]
  rw [if_neg hnot_lt]
  split
  · rename_i hwin
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hwin
    have hw_pos : 0 < window.toNat := hwin.1
    have hw_lt : window.toNat < ((seq_len - sq_total) + sq + 1).toNat := hwin.2
    have hw_le : window ≤ (seq_len - sq_total) + sq + 1 := Nat.le_of_lt hw_lt
    have hmin : (((seq_len - sq_total) + sq + 1) - window).toNat =
        ((seq_len - sq_total) + sq + 1).toNat - window.toNat :=
      UInt32.toNat_sub_of_le _ _ hw_le
    refine ⟨hq1, ?_, ?_, ?_⟩ <;> omega
  · rename_i hwin
    have h0 : (0 : UInt32).toNat = 0 := rfl
    refine ⟨hq1, ?_, ?_, ?_⟩
    · omega
    · omega
    · intro hw_pos
      have hnot_gt : ¬ (((seq_len - sq_total) + sq + 1).toNat > window.toNat) := by
        intro hgt
        apply hwin
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨hw_pos, hgt⟩
      omega

-- Single-owner PageTable lease, pin, and generation protocol (`src/ext/kv_pool.zig`).
def unownedPage : UInt32 := UInt32.ofNat 4294967295
def anonymousSlot : UInt32 := UInt32.ofNat 4294967294

def isValidSlotId (slot_id : UInt32) : Bool :=
  slot_id != unownedPage && slot_id != anonymousSlot

structure PageEntry where
  in_use : Bool
  owner : UInt32
  gen : Nat
  pins : Nat

structure PageLeaseModel where
  gen : Nat

def leaseValid (e : PageEntry) (lease : PageLeaseModel) (slot_id : UInt32) : Bool :=
  isValidSlotId slot_id && e.in_use && (e.owner == slot_id) && (e.gen == lease.gen)

def freePageModel (e : PageEntry) (lease : PageLeaseModel) (slot_id : UInt32) : Option PageEntry :=
  if leaseValid e lease slot_id && (e.pins == 0) then
    some { in_use := false, owner := unownedPage, gen := e.gen + 1, pins := 0 }
  else
    none

def allocPageModel (e : PageEntry) (slot_id : UInt32) : Option (PageEntry × PageLeaseModel) :=
  if isValidSlotId slot_id && !e.in_use && (e.pins == 0) then
    some ({ in_use := true, owner := slot_id, gen := e.gen, pins := 0 }, { gen := e.gen })
  else
    none

theorem pageTableFreePinnedRejected (e : PageEntry) (lease : PageLeaseModel) (slot_id : UInt32)
    (hp : e.pins > 0) :
    freePageModel e lease slot_id = none := by
  unfold freePageModel
  have hnz : (e.pins == 0) = false := by
    simp only [beq_eq_false_iff_ne]
    omega
  simp [hnz]

theorem pageTableStaleLeaseRejected (e e_freed e_reused : PageEntry)
    (lease new_lease : PageLeaseModel) (slot_id new_slot any_slot : UInt32)
    (hfree : freePageModel e lease slot_id = some e_freed)
    (halloc : allocPageModel e_freed new_slot = some (e_reused, new_lease)) :
    leaseValid e_freed lease any_slot = false ∧
    leaseValid e_reused lease any_slot = false := by
  unfold freePageModel at hfree
  split at hfree
  · rename_i hcond
    injection hfree with hfeq
    subst hfeq
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    have hlv := hcond.1
    unfold leaseValid at hlv
    simp only [Bool.and_eq_true, beq_iff_eq] at hlv
    have hgen : e.gen = lease.gen := hlv.2
    unfold allocPageModel at halloc
    split at halloc
    · injection halloc with haeq
      have he_eq : e_reused = { in_use := true, owner := new_slot, gen := e.gen + 1, pins := 0 } :=
        congrArg Prod.fst haeq.symm
      subst he_eq
      constructor
      · unfold leaseValid
        simp
      · unfold leaseValid
        have hne : (e.gen + 1 == lease.gen) = false := by
          simp only [beq_eq_false_iff_ne]
          omega
        simp [hne]
    · cases halloc
  · cases hfree

theorem pageTableAnonymousRejected (e : PageEntry) (lease : PageLeaseModel) (slot_id : UInt32)
    (hanon : e.owner = anonymousSlot) :
    leaseValid e lease slot_id = false := by
  unfold leaseValid isValidSlotId
  rw [hanon]
  cases h : (anonymousSlot == slot_id)
  · simp
  · have heq : anonymousSlot = slot_id := beq_iff_eq.mp h
    subst heq
    simp

end QuicksilverProofs.Layout
