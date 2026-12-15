/-
  Layout.lean — Formal equivalence (and exact edge-case counterexamples) of
  `isRowContiguous`, `isColContiguous`, and `mlx_contiguous(allow_col_major)`
  between Quicksilver (`types.zig:210-220`, `mlx.zig:4281-4304`) and Stock MLX
  pinned to `Mlx_v0_33_0_266a9bd01` (`utils.h:197-216`, `array.cpp:174-176`,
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

/-! ### Quicksilver faithful models -/

/-- Quicksilver `Tensor.isRowContiguous` (`quicksilver/src/types.zig:210-220`).
    Walks `i = ndim-1` down to `0`: `if (shape[i] > 1 and strides[i] != expected) return false; expected *= shape[i];`. -/
def qsRowContigLoop (pairsRev : List (Nat × Int)) (expected : Int) : Bool :=
  match pairsRev with
  | [] => true
  | (d, s) :: rest =>
    if d > 1 && s != expected then false
    else qsRowContigLoop rest (expected * Int.ofNat d)

def qsIsRowContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsRowContigLoop (shape.zip strides).reverse 1

/-- Quicksilver `isColContiguous` (`quicksilver/src/mlx_compat/mlx.zig:4281-4293`).
    Walks `d = 0..ndim-1`: `if (dim == 0) return true; if (dim > 1) { if (strides[d] != expected) return false; expected *= dim; }`. -/
def qsColContigLoop (pairs : List (Nat × Int)) (expected : Int) : Bool :=
  match pairs with
  | [] => true
  | (d, s) :: rest =>
    if d == 0 then true
    else if d > 1 then
      if s != expected then false
      else qsColContigLoop rest (expected * Int.ofNat d)
    else qsColContigLoop rest expected

def qsIsColContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsColContigLoop (shape.zip strides) 1

/-- Quicksilver `mlx_contiguous` aliasing decision (`quicksilver/src/mlx_compat/mlx.zig:4295-4304`). -/
def qsContiguousAliases
    (shape : List Nat) (strides : List Int)
    (_inBufSize _outNbytes : Nat) (allowColMajor : Bool) : Bool :=
  qsIsRowContiguous shape strides || (allowColMajor && qsIsColContiguous shape strides)

/-! ### Helper lemmas for strict loop equivalence on positive shapes (`∀ d ∈ shape, d ≥ 1`) -/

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

private theorem qsRowContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int)
    (hpos : ∀ p ∈ ps, p.1 ≥ 1) :
    qsRowContigLoop ps e = mlxRowContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    have hd : d ≥ 1 := hpos (d, s) (by simp)
    have hrest : ∀ q ∈ rest, q.1 ≥ 1 := fun q hq => hpos q (by simp [hq])
    by_cases h1 : d = 1
    · subst h1
      simp [qsRowContigLoop, mlxRowContigLoop, ih _ hrest]
    · have hgt : d > 1 := by omega
      by_cases hs : s = e
      · subst hs
        simp [qsRowContigLoop, mlxRowContigLoop, hgt, h1, ih _ hrest]
      · simp [qsRowContigLoop, mlxRowContigLoop, hgt, h1, hs, mlxRowContigLoop_false]

private theorem qsColContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int)
    (hpos : ∀ p ∈ ps, p.1 ≥ 1) :
    qsColContigLoop ps e = mlxColContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    have hd : d ≥ 1 := hpos (d, s) (by simp)
    have hrest : ∀ q ∈ rest, q.1 ≥ 1 := fun q hq => hpos q (by simp [hq])
    have hne0 : d ≠ 0 := by omega
    by_cases h1 : d = 1
    · subst h1
      simp [qsColContigLoop, mlxColContigLoop, ih _ hrest]
    · have hgt : d > 1 := by omega
      by_cases hs : s = e
      · subst hs
        simp [qsColContigLoop, mlxColContigLoop, hne0, hgt, h1, ih _ hrest]
      · simp [qsColContigLoop, mlxColContigLoop, hne0, hgt, h1, hs, mlxColContigLoop_false]

private theorem mem_zip_fst {α β : Type} {xs : List α} {ys : List β} {p : α × β}
    (h : p ∈ xs.zip ys) : p.1 ∈ xs := by
  induction xs generalizing ys with
  | nil => simp at h
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp at h
      rcases h with rfl | h'
      · simp
      · exact List.mem_cons_of_mem x (ih h')

/-! ### Top-level Pinned Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- For ALL non-empty tensors (`∀ d ∈ shape, d ≥ 1`), including 0D, 1D, singleton-dim
    (`shape[d] = 1`), and arbitrary N-D (2D/3D/4D+), Quicksilver `Tensor.isRowContiguous`
    is bit-for-bit equivalent to Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity`. -/
theorem isRowContiguous_equiv_positive :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        (∀ d ∈ shape, d ≥ 1) →
        qsIsRowContiguous shape strides = mlxIsRowContiguous shape strides) := by
  intro shape strides hpos
  unfold qsIsRowContiguous mlxIsRowContiguous
  apply qsRowContigLoop_eq_mlx
  intro p hp
  have hp' : p ∈ shape.zip strides := List.mem_reverse.mp hp
  exact hpos p.1 (mem_zip_fst hp')

/-- For ALL non-empty tensors (`∀ d ∈ shape, d ≥ 1`), Quicksilver `isColContiguous`
    is bit-for-bit equivalent to Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity`. -/
theorem isColContiguous_equiv_positive :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        (∀ d ∈ shape, d ≥ 1) →
        qsIsColContiguous shape strides = mlxIsColContiguous shape strides) := by
  intro shape strides hpos
  unfold qsIsColContiguous mlxIsColContiguous
  apply qsColContigLoop_eq_mlx
  intro p hp
  exact hpos p.1 (mem_zip_fst hp)

/-- For ALL non-empty tensors whose backing buffer does not exceed `out.nbytes() + 16384`,
    Quicksilver `mlx_contiguous(allow_col_major)` makes the exact same alias-vs-copy
    decision as Stock MLX `Mlx_v0_33_0_266a9bd01` `Contiguous::eval_gpu`. -/
theorem contiguous_alias_equiv_within_slack :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int) (inBufSize outNbytes : Nat) (allowColMajor : Bool),
        (∀ d ∈ shape, d ≥ 1) →
        inBufSize ≤ outNbytes + 16384 →
        qsContiguousAliases shape strides inBufSize outNbytes allowColMajor =
        mlxContiguousAliases shape strides inBufSize outNbytes allowColMajor) := by
  intro shape strides inBufSize outNbytes allowColMajor hpos hslack
  unfold qsContiguousAliases mlxContiguousAliases
  have hr := isRowContiguous_equiv_positive shape strides hpos
  have hc := isColContiguous_equiv_positive shape strides hpos
  simp [hr, hc, hslack]

/-- Concrete 0D, 1D, singleton-dim, 2D transposed, 3D, and 4D spot-check equivalence. -/
theorem layout_edge_cases_agree :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      -- 0D scalar
      qsIsRowContiguous [] [] = mlxIsRowContiguous [] [] ∧
      qsIsColContiguous [] [] = mlxIsColContiguous [] [] ∧
      -- 1D vector with non-unit stride
      qsIsRowContiguous [16] [2] = mlxIsRowContiguous [16] [2] ∧
      -- Singleton-dim arbitrary stride (broadcast stride=0 on dim=1)
      qsIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] =
        mlxIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] ∧
      qsIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] =
        mlxIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] ∧
      -- 2D transposed col-major weight [K=2048, N=256] with strides [1, 2048]
      qsIsColContiguous [2048, 256] [1, 2048] = true ∧
      mlxIsColContiguous [2048, 256] [1, 2048] = true ∧
      -- 4D canonical row-contiguous [1, 16, 1, 256] is also col-contiguous (only 2 dims > 1? No, 16 and 256 -> false!)
      qsIsColContiguous [1, 16, 1, 256] (makeRowContiguousStrides [1, 16, 1, 256]) =
        mlxSetDataColContiguous [1, 16, 1, 256] ∧
      -- 4D single non-trivial dim [1, 1, 1, 256] is BOTH row- and col-contiguous
      qsIsColContiguous [1, 1, 1, 256] (makeRowContiguousStrides [1, 1, 1, 256]) =
        mlxSetDataColContiguous [1, 1, 1, 256]) := by
  decide

/-! ### Genuine Discrepancies / Counterexamples (`Mlx_v0_33_0_266a9bd01`) -/

/-- COUNTEREXAMPLE 1 (`types.zig:216` vs `mlx/backend/common/utils.h:206`):
    On zero-sized shape `[2, 0]` with strides `[0, 5]`, Quicksilver checks `shape[i] > 1`
    and skips checking `strides[1] = 5 != 1`, returning `true`; Stock MLX checks
    `strides[ri] == b_stride || shape[ri] == 1`, which is `false` for `shape[1] = 0`. -/
theorem counterexample_rowContiguous_zeroDim :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsIsRowContiguous [2, 0] [0, 5] = true ∧
      mlxIsRowContiguous [2, 0] [0, 5] = false ∧
      qsIsRowContiguous [2, 0] [0, 5] ≠ mlxIsRowContiguous [2, 0] [0, 5]) := by
  decide

/-- COUNTEREXAMPLE 2 (`mlx.zig:4286` vs `mlx/backend/common/utils.h:205`):
    On zero-sized shape `[0, 2]` with strides `[1, 99]`, Quicksilver early-returns `true`
    at `dim == 0`; Stock MLX sets `f_stride = 0` and then fails `strides[1] (99) == 0`. -/
theorem counterexample_colContiguous_zeroDim :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsIsColContiguous [0, 2] [1, 99] = true ∧
      mlxIsColContiguous [0, 2] [1, 99] = false ∧
      qsIsColContiguous [0, 2] [1, 99] ≠ mlxIsColContiguous [0, 2] [1, 99]) := by
  decide

/-- COUNTEREXAMPLE 3 (`mlx.zig:4298` vs `mlx/backend/gpu/primitives.cpp:65`):
    When a contiguous slice of `1024` bytes lives inside a `65536`-byte parent buffer
    (`inBufSize > outNbytes + 16384`), Stock MLX copies to avoid pinning the large buffer,
    whereas Quicksilver aliases without copying. (Numerically identical, different memory plan.) -/
theorem counterexample_contiguous_bufferSlack :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsContiguousAliases [16, 32] [32, 1] 65536 1024 false = true ∧
      mlxContiguousAliases [16, 32] [32, 1] 65536 1024 false = false ∧
      qsContiguousAliases [16, 32] [32, 1] 65536 1024 false ≠
        mlxContiguousAliases [16, 32] [32, 1] 65536 1024 false) := by
  decide

end QuicksilverProofs.Layout
