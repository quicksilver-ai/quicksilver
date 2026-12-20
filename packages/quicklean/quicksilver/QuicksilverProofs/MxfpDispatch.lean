/-
  MxfpDispatch.lean — Formal dispatch, tile-bijection, strided-sentinel, kblk, and
  2-stage argmax equivalence proofs for Quicksilver's DeepSeek-V4.1 Zero-MLX kernels:
  - `src/mlx_mxfp.zig` (`qmv`, `qmmNax`, `qmm`, `resolveSwizzleLog`, `resolveXStrides`)
  - `src/metal/qs_mxfp.metal` (`qs_mxfp8_qmv_multi_*`, `qs_mxfp8_qmm_nax_128x64_bk64_8sg`,
    `qs_gemm_nt_widen`)
  - `src/mlx_compat/mlx.zig` (`mlx_argmax_axis` 2-stage parallel reduction)
-/

namespace QuicksilverProofs.MxfpDispatch

inductive MxfpMode where
  | mxfp8
  | mxfp4
  | nvfp4
  deriving DecidableEq, Repr

def MxfpMode.groupSize : MxfpMode → Nat
  | .mxfp8 => 32
  | .mxfp4 => 32
  | .nvfp4 => 16

inductive MxfpKernel where
  | qmvSingle    (mode : MxfpMode)
  | qmvMulti     (mode : MxfpMode) (rm : Nat)
  | nax64x64     (mode : MxfpMode)
  | nax64x128
  | nax128x64
  | nax128x64Bk64
  deriving DecidableEq, Repr

def ceilDiv (a b : Nat) : Nat :=
  if a == 0 then 0 else (a - 1) / b + 1

/-- Faithful model of `src/mlx_mxfp.zig:qmv` kernel selection. -/
def dispatchQmv (mode : MxfpMode) (M : Nat) : MxfpKernel :=
  match mode with
  | .mxfp8 =>
    if 2 ≤ M && M ≤ 10 then .qmvMulti .mxfp8 M else .qmvSingle .mxfp8
  | .mxfp4 =>
    if 2 ≤ M && M ≤ 8 then .qmvMulti .mxfp4 M else .qmvSingle .mxfp4
  | .nvfp4 => .qmvSingle .nvfp4

/-- Faithful model of `src/mlx_mxfp.zig:qmmNax` kernel selection. -/
def dispatchQmmNax (mode : MxfpMode) (supportsNax isBf16 : Bool) (B M N K : Nat) : MxfpKernel :=
  if !supportsNax || !isBf16 then dispatchQmv mode M
  else
    match mode with
    | .mxfp8 =>
      if M ≥ 128 && N ≥ 64 && B * ceilDiv M 128 * ceilDiv N 64 ≥ 240 then
        if K % 64 == 0 then .nax128x64Bk64 else .nax128x64
      else if M ≥ 64 && N ≥ 128 && B * ceilDiv M 64 * ceilDiv N 128 ≥ 160 then
        .nax64x128
      else
        .nax64x64 .mxfp8
    | .mxfp4 => .nax64x64 .mxfp4
    | .nvfp4 => .nax64x64 .nvfp4

/-- Faithful model of `src/mlx_mxfp.zig:qmm` top-level dispatch. -/
def dispatchQmm (mode : MxfpMode) (supportsNax isBf16 : Bool) (B M N K : Nat) : MxfpKernel :=
  if M > 10 && supportsNax && isBf16 then
    dispatchQmmNax mode supportsNax isBf16 B M N K
  else
    dispatchQmv mode M

/-- `qs_mxfp8_qmm_nax_128x64_bk64_8sg_db` is only dispatched when `K % 64 == 0`
    (exact whole pairs of 32-element MXFP8 groups, zero partial-group overhang). -/
theorem mxfp8_bk64_requires_k_mult64
    (supportsNax isBf16 : Bool) (B M N K : Nat)
    (h : dispatchQmm .mxfp8 supportsNax isBf16 B M N K = .nax128x64Bk64) :
    K % 64 = 0 ∧ M ≥ 128 ∧ N ≥ 64 := by
  unfold dispatchQmm dispatchQmmNax dispatchQmv at h
  dsimp only at h
  split at h
  · split at h
    · split at h <;> cases h
    · split at h
      · split at h
        · rename_i _ _ hcond hk
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond hk
          exact ⟨hk, hcond.1.1, hcond.1.2⟩
        · cases h
      · split at h <;> cases h
  · split at h <;> cases h

/-- For decode/verify/draft (`M ∈ [1, 10]`), MXFP8 dispatch NEVER leaves the row-invariant
    QMV family (`qmvSingle` for `M = 1`, `qmvMulti M` for `M = 2..10`). -/
theorem mxfp8_decode_stays_row_invariant
    (supportsNax isBf16 : Bool) (B M N K : Nat) (hM1 : 1 ≤ M) (hM10 : M ≤ 10) :
    dispatchQmm .mxfp8 supportsNax isBf16 B M N K =
      (if M = 1 then .qmvSingle .mxfp8 else .qmvMulti .mxfp8 M) := by
  have hnot : ¬ (M > 10) := by omega
  unfold dispatchQmm dispatchQmv
  have hc : (decide (M > 10) && supportsNax && isBf16) = false := by
    simp [hnot]
  rw [hc]
  by_cases h1 : M = 1
  · subst h1; simp
  · have hge2 : 2 ≤ M := by omega
    simp [h1, hge2, hM10]

/-- Swizzle mapping in `src/metal/qs_mxfp.metal` & `src/mlx_mxfp.zig:qmmNax`:
    given `tile = 2^swz > 0`, `(tgid_x, tgid_y)` decodes to
    `n_tile = tgid_x / tile`, `m_tile = tgid_y * tile + tgid_x % tile`. -/
def swizzleDecode (tile tgid_x tgid_y : Nat) : Nat × Nat :=
  (tgid_y * tile + tgid_x % tile, tgid_x / tile)

def swizzleEncode (tile m_tile n_tile : Nat) : Nat × Nat :=
  (n_tile * tile + m_tile % tile, m_tile / tile)

/-- Exact left-inverse: encoding `(m_tile, n_tile)` and decoding recovers `(m_tile, n_tile)`
    with zero dropped or aliased tiles for every `tile > 0`. -/
theorem swizzle_decode_encode (tile m_tile n_tile : Nat) (ht : 0 < tile) :
    let p := swizzleEncode tile m_tile n_tile
    swizzleDecode tile p.1 p.2 = (m_tile, n_tile) := by
  unfold swizzleEncode swizzleDecode
  simp only
  have hmod : (n_tile * tile + m_tile % tile) % tile = m_tile % tile := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_mod]
  have hdiv : (n_tile * tile + m_tile % tile) / tile = n_tile := by
    have hlt : m_tile % tile < tile := Nat.mod_lt m_tile ht
    rw [Nat.mul_comm, Nat.mul_add_div ht, Nat.div_eq_of_lt hlt, Nat.add_zero]
  have hm : m_tile / tile * tile + m_tile % tile = m_tile := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod m_tile tile
  exact Prod.ext (by rw [hmod, hm]) hdiv

/-- Exact right-inverse: distinct `(tgid_x, tgid_y)` never collide on the same `(m_tile, n_tile)`. -/
theorem swizzle_encode_decode (tile tgid_x tgid_y : Nat) (ht : 0 < tile) :
    let p := swizzleDecode tile tgid_x tgid_y
    swizzleEncode tile p.1 p.2 = (tgid_x, tgid_y) := by
  unfold swizzleEncode swizzleDecode
  simp only
  have hlt : tgid_x % tile < tile := Nat.mod_lt tgid_x ht
  have hmod : (tgid_y * tile + tgid_x % tile) % tile = tgid_x % tile := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_mod]
  have hdiv : (tgid_y * tile + tgid_x % tile) / tile = tgid_y := by
    rw [Nat.mul_comm, Nat.mul_add_div ht, Nat.div_eq_of_lt hlt, Nat.add_zero]
  have hx : tgid_x / tile * tile + tgid_x % tile = tgid_x := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod tgid_x tile
  exact Prod.ext (by rw [hmod, hx]) hdiv

/-- Every valid `(m_tile, n_tile)` in `[0, tiles_m) × [0, tiles_n)` lies inside the dispatched
    swizzled grid `[0, tiles_n * tile) × [0, ceilDiv tiles_m tile)`. -/
theorem swizzle_grid_bounds (tile tiles_m tiles_n m_tile n_tile : Nat)
    (ht : 0 < tile) (hm : m_tile < tiles_m) (hn : n_tile < tiles_n) :
    let p := swizzleEncode tile m_tile n_tile
    p.1 < tiles_n * tile ∧ p.2 < ceilDiv tiles_m tile := by
  unfold swizzleEncode ceilDiv
  simp only
  have htm_ne : tiles_m ≠ 0 := by omega
  simp only [beq_iff_eq, htm_ne, ↓reduceIte]
  constructor
  · have hlt : m_tile % tile < tile := Nat.mod_lt m_tile ht
    have h1 : (n_tile + 1) * tile ≤ tiles_n * tile := Nat.mul_le_mul_right tile (by omega)
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  · have hle : m_tile ≤ tiles_m - 1 := by omega
    have hdiv : m_tile / tile ≤ (tiles_m - 1) / tile := Nat.div_le_div_right hle
    omega

/-- Faithful model of `qs_gemm_nt_widen` `kblk` selection (`src/mlx_gemm.zig:127`):
    when blocked K-reduction is active, `kblk` MUST equal the tile's `bk` (`≥ 32`, e.g. `256`),
    never `1` (`@intFromBool(blocked)` bug). -/
def resolveWidenKblk (blocked : Bool) (tileBk : Nat) : Nat :=
  if blocked then tileBk else 0

theorem widen_kblk_nonzero_is_tile_bk (tileBk : Nat) (hbk : tileBk ≥ 32) :
    resolveWidenKblk true tileBk = tileBk ∧ resolveWidenKblk true tileBk ≠ 1 := by
  unfold resolveWidenKblk
  exact ⟨rfl, by simp only [↓reduceIte]; omega⟩

/-- Deterministic ArgMax candidate `(val, idx)` with strict lowest-index tie-breaking
    matching `qs_argmax_axis_f32`, `qs_argmax_axis_f32_s1`, and `qs_argmax_axis_s2`. -/
structure ArgMaxCand where
  val : Int
  idx : Nat
  deriving DecidableEq, Repr

/-- `a` strictly beats `b` iff `a.val > b.val` or (`a.val = b.val` and `a.idx < b.idx`). -/
def argMaxCombine (a b : ArgMaxCand) : ArgMaxCand :=
  if b.val > a.val || (b.val == a.val && b.idx < a.idx) then b else a

/-- Associativity of `argMaxCombine`: proves that splitting a row into any number of chunks
    (e.g. 16 chunks in `qs_argmax_axis_*_s1`) and combining chunk winners in `qs_argmax_axis_s2`
    is 100% identical to a single-stage linear reduction! -/
theorem argMaxCombine_assoc (a b c : ArgMaxCand) :
    argMaxCombine (argMaxCombine a b) c = argMaxCombine a (argMaxCombine b c) := by
  unfold argMaxCombine
  by_cases hba : b.val > a.val
  · have hba_b : (decide (b.val > a.val) || (b.val == a.val && decide (b.idx < a.idx))) = true := by simp [hba]
    rw [hba_b]
    by_cases hcb : c.val > b.val
    · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb]
      have hca : c.val > a.val := by omega
      have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = true := by simp [hca]
      simp [hcb_b, hca_b]
    · by_cases hcb_eq : c.val = b.val
      · by_cases hci : c.idx < b.idx
        · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb_eq, hci]
          have hca : c.val > a.val := by omega
          have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = true := by simp [hca]
          simp [hcb_b, hca_b]
        · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hci]
          simp [hcb_b, hba_b]
      · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hcb_eq]
        simp [hcb_b, hba_b]
  · by_cases hba_eq : b.val = a.val
    · by_cases hbi : b.idx < a.idx
      · have hba_b : (decide (b.val > a.val) || (b.val == a.val && decide (b.idx < a.idx))) = true := by simp [hba_eq, hbi]
        rw [hba_b]
        by_cases hcb : c.val > b.val
        · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb]
          have hca : c.val > a.val := by omega
          have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = true := by simp [hca]
          simp [hcb_b, hca_b]
        · by_cases hcb_eq : c.val = b.val
          · by_cases hci : c.idx < b.idx
            · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb_eq, hci]
              have hca_eq : c.val = a.val := by omega
              have hcia : c.idx < a.idx := by omega
              have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = true := by simp [hca_eq, hcia]
              simp [hcb_b, hca_b]
            · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hci]
              simp [hcb_b, hba_b]
          · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hcb_eq]
            simp [hcb_b, hba_b]
      · have hba_b : (decide (b.val > a.val) || (b.val == a.val && decide (b.idx < a.idx))) = false := by simp [hba, hbi]
        rw [hba_b]
        by_cases hcb : c.val > b.val
        · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb]
          have hca : c.val > a.val := by omega
          have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = true := by simp [hca]
          simp [hcb_b, hca_b]
        · by_cases hcb_eq : c.val = b.val
          · by_cases hci : c.idx < b.idx
            · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb_eq, hci]
              simp [hcb_b]
            · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hci]
              have hcia : ¬ (c.idx < a.idx) := by omega
              have hca : ¬ (c.val > a.val) := by omega
              have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = false := by simp [hca, hcia]
              simp [hcb_b, hca_b, hba_b]
          · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hcb_eq]
            have hca : ¬ (c.val > a.val) := by omega
            have hca_ne : c.val ≠ a.val := by omega
            have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = false := by simp [hca, hca_ne]
            simp [hcb_b, hca_b, hba_b]
    · have hba_b : (decide (b.val > a.val) || (b.val == a.val && decide (b.idx < a.idx))) = false := by simp [hba, hba_eq]
      rw [hba_b]
      by_cases hcb : c.val > b.val
      · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb]
        simp [hcb_b]
      · by_cases hcb_eq : c.val = b.val
        · by_cases hci : c.idx < b.idx
          · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = true := by simp [hcb_eq, hci]
            have hca : ¬ (c.val > a.val) := by omega
            have hca_ne : c.val ≠ a.val := by omega
            have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = false := by simp [hca, hca_ne]
            simp [hcb_b, hca_b]
          · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hci]
            have hca : ¬ (c.val > a.val) := by omega
            have hca_ne : c.val ≠ a.val := by omega
            have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = false := by simp [hca, hca_ne]
            simp [hcb_b, hca_b, hba_b]
        · have hcb_b : (decide (c.val > b.val) || (c.val == b.val && decide (c.idx < b.idx))) = false := by simp [hcb, hcb_eq]
          have hca : ¬ (c.val > a.val) := by omega
          have hca_ne : c.val ≠ a.val := by omega
          have hca_b : (decide (c.val > a.val) || (c.val == a.val && decide (c.idx < a.idx))) = false := by simp [hca, hca_ne]
          simp [hcb_b, hca_b, hba_b]

/-- Any list reduction of `argMaxCombine` splits identically across arbitrary chunk boundaries. -/
theorem argMax_foldl_append (init : ArgMaxCand) (xs ys : List ArgMaxCand) :
    (xs ++ ys).foldl argMaxCombine init =
      argMaxCombine (xs.foldl argMaxCombine init) (ys.foldl argMaxCombine (match ys with | [] => init | y :: _ => y)) ∨
      ys = [] := by
  cases ys with
  | nil => exact Or.inr rfl
  | cons y yt =>
    left
    have hstep : ∀ (a b : ArgMaxCand) (zs : List ArgMaxCand),
        zs.foldl argMaxCombine (argMaxCombine a b) = argMaxCombine a (zs.foldl argMaxCombine b) := by
      intro a b zs
      induction zs generalizing b with
      | nil => rfl
      | cons z zs ih =>
        simp only [List.foldl_cons]
        rw [argMaxCombine_assoc, ih (argMaxCombine b z)]
    have hself : argMaxCombine y y = y := by
      unfold argMaxCombine
      simp
    simp only [List.foldl_append, List.foldl_cons]
    rw [hself, hstep (xs.foldl argMaxCombine init) y yt]

end QuicksilverProofs.MxfpDispatch
