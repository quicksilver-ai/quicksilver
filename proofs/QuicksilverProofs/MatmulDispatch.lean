/-
  MatmulDispatch.lean — Formal equivalence (and exact counterexamples) of BF16
  `matmul` dispatch between Quicksilver (`mlx.zig:7301-7561`, `mlx_nax_gemm.zig:235-583`,
  `ops.zig:399-424, 495-504`) and Stock MLX pinned to `Mlx_v0_33_0_266a9bd01`
  (`mlx/backend/metal/matmul.cpp:206-302, 697-739, 955-1115, 1413-1678`).
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.MatmulDispatch

inductive DeviceClass where
  | ultra    -- devc == 'd'
  | maxOrPro -- devc == 's' || devc == 'c'
  | base     -- devc == 'g'
  deriving DecidableEq, Repr

structure TileCfg where
  bm : Nat
  bn : Nat
  bk : Nat
  wm : Nat
  wn : Nat
  deriving DecidableEq, Repr

inductive MatmulRoute where
  | dotProduct
  | gemvWide (kLanes : Nat)
  | gemv     (transposeMat : Bool)
  | thinNax  (sn : Nat) (ks : Nat)
  | splitkNax (tile : TileCfg) (partSize : Nat)
  | fusedNax  (tile : TileCfg)
  | generalFallback
  deriving DecidableEq, Repr

structure Bf16MatmulInput where
  dev         : DeviceClass
  archGen     : Nat     -- >= 15 for M3+, >= 17 for M5 NAX
  supportsNax : Bool
  bNdim       : Nat     -- 2 for 2D weights, >= 3 for batched weights
  batchOut    : Nat     -- collapsed batch size (>= 1)
  M           : Nat     -- effective M (after B-collapse when b_nd == 2)
  N           : Nat
  K           : Nat
  transposeB  : Bool
  aOffsetMod8 : Nat
  bOffsetMod8 : Nat
  deriving DecidableEq, Repr

/-! ### Stock MLX `Mlx_v0_33_0_266a9bd01` BF16 matmul dispatch (`matmul.cpp`) -/

/-- `matmul.cpp:207-231` (`steel_matmul_regular_axpby_nax`). -/
def mlxFusedNaxTile (dev : DeviceClass) (M N K : Nat) : TileCfg :=
  match dev with
  | .maxOrPro =>
    let bk := if K ≥ 8192 && K > M + N then 64 else 256
    { bm := 64, bn := 128, bk := bk, wm := 2, wn := 4 }
  | .ultra =>
    if N > M then { bm := 128, bn := 64, bk := 512, wm := 4, wn := 2 }
    else          { bm := 64, bn := 128, bk := 512, wm := 2, wn := 4 }
  | .base =>
    { bm := 128, bn := 128, bk := 512, wm := 4, wn := 4 }

/-- `matmul.cpp:697-739` (`steel_gemm_splitk_axpby_nax`). -/
def mlxSplitKNaxConfig (dev : DeviceClass) (M N K : Nat) : TileCfg × Nat :=
  let (t0, p0) : TileCfg × Nat :=
    match dev with
    | .ultra =>
      if M ≤ 2048 && N ≤ 2048 then
        ({ bm := 64, bn := 64, bk := 256, wm := 2, wn := 2 }, 2048)
      else if N > M then
        ({ bm := 128, bn := 64, bk := 512, wm := 4, wn := 2 }, 4096)
      else
        ({ bm := 64, bn := 128, bk := 512, wm := 2, wn := 4 }, 4096)
    | _ =>
      ({ bm := 128, bn := 128, bk := 512, wm := 4, wn := 4 }, 4096)
  let t1 : TileCfg :=
    if (M + N) / 2 < 512 || K ≤ 4096 then
      { bm := 64, bn := 64, bk := 256, wm := 2, wn := 2 }
    else t0
  let p1 : Nat :=
    if K ≤ 1024 then K / 2
    else if K ≤ 2048 then 1024
    else if K ≤ 4096 then 2048
    else p0
  (t1, p1)

/-- `matmul.cpp:1413-1468` (`gemv_wide_config`) for contiguous/NT BF16 inputs. -/
def mlxGemvWideKLanes (inp : Bf16MatmulInput) : Option Nat :=
  if inp.archGen < 15 then none
  else if !inp.transposeB then none
  else if inp.M ≤ 1 || inp.N ≤ 1 || inp.K % 4 != 0 then none
  else if inp.aOffsetMod8 != 0 || inp.bOffsetMod8 != 0 then none
  else
    let passes := (inp.M + 4) / 5
    if passes > 3 then none
    else
      let fullSimd := passes == 1 || inp.N ≤ 64
      some (if fullSimd then 32 else 16)

/-- `matmul.cpp:955-1115, 1621-1678` top-level BF16 `Matmul::eval_gpu` route
    (contiguous `a`, `!transpose_a`, contiguous or NT `b`). -/
def mlxMatmulRoute (inp : Bf16MatmulInput) : MatmulRoute :=
  if inp.M == 1 && inp.N == 1 && inp.batchOut == 1 then
    .dotProduct
  else
    match mlxGemvWideKLanes inp with
    | some kl => .gemvWide kl
    | none =>
      if min inp.M inp.N == 1 then
        let isBMatrix := inp.N != 1
        let transposeMat := if isBMatrix then !inp.transposeB else false
        .gemv transposeMat
      else if inp.supportsNax then
        let ldbOk := inp.transposeB || (inp.K * inp.N ≤ 2147483647)
        if inp.batchOut == 1 && (inp.N ≤ 64 || (inp.M ≤ 64 && inp.transposeB)) && ldbOk then
          let sn := if inp.M < 2048 then 1 else 2
          .thinNax sn (4 / sn)
        else
          let maxMN := max inp.M inp.N
          if inp.batchOut == 1 && (inp.K ≥ 3 * maxMN || (maxMN ≤ 1024 && inp.K > 2 * maxMN)) then
            let (t, p) := mlxSplitKNaxConfig inp.dev inp.M inp.N inp.K
            .splitkNax t p
          else
            .fusedNax (mlxFusedNaxTile inp.dev inp.M inp.N inp.K)
      else
        .generalFallback

/-! ### Quicksilver BF16 matmul dispatch (`mlx.zig:7322-7561` + `mlx_nax_gemm.zig` + `ops.zig`) -/

/-- `mlx_nax_gemm.zig:254-267` (`splitKPartitionSize`). -/
def qsSplitKPartitionSize (dev : DeviceClass) (M N K : Nat) : Nat :=
  let p0 := if dev == .ultra && M ≤ 2048 && N ≤ 2048 then 2048 else 4096
  if K ≤ 1024 then max 1 (K / 2)
  else if K ≤ 2048 then 1024
  else if K ≤ 4096 then 2048
  else p0

/-- `mlx_nax_gemm.zig:405-409` (hardcoded `64x64x256_2x2` split-K tile!). -/
def qsSplitKNaxTile : TileCfg :=
  { bm := 64, bn := 64, bk := 256, wm := 2, wn := 2 }

/-- `mlx_nax_gemm.zig:516-544` (`dispatchFusedCore`). -/
def qsFusedNaxTile (dev : DeviceClass) (M N : Nat) : TileCfg :=
  if dev == .maxOrPro then
    { bm := 64, bn := 128, bk := 256, wm := 2, wn := 4 }
  else if N > M then
    { bm := 128, bn := 64, bk := 512, wm := 4, wn := 2 }
  else
    { bm := 64, bn := 128, bk := 512, wm := 2, wn := 4 }

/-- `mlx_nax_gemm.zig:235-251` (`selectKind`). -/
inductive QsNaxKind where | thin | splitk | fused
  deriving DecidableEq, Repr

def qsSelectKind (M N K : Nat) (transposeB : Bool) : QsNaxKind :=
  let ldbOk := transposeB || (K * N ≤ 2147483647)
  if (N ≤ 64 || (M ≤ 64 && transposeB)) && ldbOk then .thin
  else
    let maxMN := max M N
    if K ≥ 3 * maxMN || (maxMN ≤ 1024 && K > 2 * maxMN) then .splitk
    else .fused

/-- Full Quicksilver `MathOrder.mlx` BF16 `runMatmulImpl` (`mlx.zig:7322-7561` + `ops.zig:399-424, 495-504`). -/
def qsMatmulRoute (inp : Bf16MatmulInput) : MatmulRoute :=
  if inp.bNdim == 2 then
    -- Fast path (`mlx.zig:7322-7409`, `batchOut` collapsed into `total_m = M`)
    let useMlxNax :=
      inp.supportsNax && inp.M > 1 && inp.N > 1 &&
      !(inp.transposeB && inp.M ≤ 15 && inp.K % 4 == 0 &&
        inp.aOffsetMod8 == 0 && inp.bOffsetMod8 == 0)
    if useMlxNax then
      match qsSelectKind inp.M inp.N inp.K inp.transposeB with
      | .thin =>
        let sn := if inp.M < 2048 then 1 else 2
        .thinNax sn (4 / sn)
      | .splitk =>
        .splitkNax qsSplitKNaxTile (qsSplitKPartitionSize inp.dev inp.M inp.N inp.K)
      | .fused =>
        .fusedNax (qsFusedNaxTile inp.dev inp.M inp.N)
    else if inp.transposeB then
      -- `ops.zig:399-424` (`bf16GemmNt` under `MathOrder.mlx`)
      if inp.M ≥ 2 && inp.K % 4 == 0 then
        let kl := if inp.M ≤ 5 || inp.N ≤ 64 then 32 else 16
        .gemvWide kl
      else
        .gemv false -- `qs_bf16_mlx_gemv_nt_m1_bf16` (matches `gemv` non-transposed mat)
    else
      -- `ops.zig:495-504` (`bf16GemmNn` under `MathOrder.mlx`: `qs_bf16_mlx_gemv_nn_bf16`)
      .gemv true
  else
    -- General batched path (`mlx.zig:7496-7561`)
    if inp.M > 1 && inp.N > 1 && inp.supportsNax then
      .fusedNax (qsFusedNaxTile inp.dev inp.M inp.N)
    else
      .generalFallback

/-! ### Top-level Pinned Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- `gemv_wide` `k_lanes` equivalence: for `2 ≤ M ≤ 15`, `(M + 4) / 5 = 1 ↔ M ≤ 5`,
    so Quicksilver's `use_kl32` (`ops.zig:401`) matches Stock MLX `full_simd` (`matmul.cpp:1465`). -/
theorem gemv_wide_klanes_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (M N : Nat), 2 ≤ M → M ≤ 15 →
        (if (M ≤ 5 || N ≤ 64) then 32 else 16) =
        (if (((M + 4) / 5 == 1) || N ≤ 64) then 32 else 16)) := by
  intro M N hM2 hM15
  have hiff : ((M + 4) / 5 == 1) = (M ≤ 5) := by
    by_cases h : M ≤ 5
    · have : (M + 4) / 5 = 1 := by omega
      simp [this, h]
    · have : (M + 4) / 5 ≠ 1 := by omega
      simp [this, h]
  simp [hiff]

/-- Every split-K NAX input with `M ≥ 2, N ≥ 2` has `K ≥ 5`, ensuring `K / 2 ≥ 2 > 0`. -/
theorem splitK_implies_K_ge_5 :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (M N K : Nat) (tb : Bool),
        M ≥ 2 → N ≥ 2 → qsSelectKind M N K tb = .splitk → K ≥ 5) := by
  intro M N K tb hM hN hsk
  unfold qsSelectKind at hsk
  dsimp only at hsk
  split at hsk
  · contradiction
  · split at hsk
    · rename_i hcond
      have hmn : max M N ≥ 2 := by omega
      simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hcond
      rcases hcond with h1 | ⟨_, h2⟩ <;> omega
    · contradiction

/-- Exact `splitKPartitionSize` equivalence for all `K ≥ 2` across all device classes. -/
theorem splitKPartitionSize_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (dev : DeviceClass) (M N K : Nat), K ≥ 2 →
        qsSplitKPartitionSize dev M N K = (mlxSplitKNaxConfig dev M N K).2) := by
  intro dev M N K hK
  unfold qsSplitKPartitionSize mlxSplitKNaxConfig
  have hmax : max 1 (K / 2) = K / 2 := by omega
  by_cases hK1 : K ≤ 1024
  · simp [hK1, hmax]
  · by_cases hK2 : K ≤ 2048
    · simp [hK1, hK2]
    · by_cases hK4 : K ≤ 4096
      · simp [hK1, hK2, hK4]
      · cases dev
        · by_cases hMN : M ≤ 2048 ∧ N ≤ 2048
          · simp [hK1, hK2, hK4, hMN.1, hMN.2]
          · have hMNb : (decide (M ≤ 2048) && decide (N ≤ 2048)) = false := by
              simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
              by_cases hm : M ≤ 2048
              · exact Or.inr (fun hn => hMN ⟨hm, hn⟩)
              · exact Or.inl hm
            by_cases hNM : N > M <;> simp [hK1, hK2, hK4, hMNb, hNM]
        · simp [hK1, hK2, hK4]
        · simp [hK1, hK2, hK4]

/-- Exact `fused_nax` tile equivalence on M5 Ultra (`dev = .ultra`). -/
theorem fused_nax_tile_ultra_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (M N K : Nat),
        qsFusedNaxTile .ultra M N = mlxFusedNaxTile .ultra M N K) := by
  intro M N K
  unfold qsFusedNaxTile mlxFusedNaxTile
  by_cases h : N > M <;> simp [h]

/-- Exact full-route equivalence on 80-core M5 Ultra (`dev = .ultra, archGen ≥ 17, supportsNax = true`)
    for 2D weights (`bNdim = 2, batchOut = 1`), `M > 1, N > 1`, aligned offsets, and
    `(M ≤ 2048 ∧ N ≤ 2048) ∨ K ≤ 4096` (covers ALL Qwen4 linear layers & router shapes!). -/
theorem matmul_2d_ultra_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (inp : Bf16MatmulInput),
        inp.dev = .ultra →
        inp.archGen ≥ 17 →
        inp.supportsNax = true →
        inp.bNdim = 2 →
        inp.batchOut = 1 →
        inp.M > 1 →
        inp.N > 1 →
        inp.aOffsetMod8 = 0 →
        inp.bOffsetMod8 = 0 →
        ((inp.M ≤ 2048 ∧ inp.N ≤ 2048) ∨ inp.K ≤ 4096) →
        qsMatmulRoute inp = mlxMatmulRoute inp) := by
  intro inp hdev hgen hnax hb2 hbo hM hN ha hb hsplitBound
  rcases inp with ⟨dev, archGen, supportsNax, bNdim, batchOut, M, N, K, transposeB, aOff, bOff⟩
  simp only at hdev hgen hnax hb2 hbo hM hN ha hb hsplitBound
  subst hdev hnax hb2 hbo ha hb
  unfold qsMatmulRoute mlxMatmulRoute mlxGemvWideKLanes
  dsimp only
  have hgen15 : ¬(archGen < 15) := by omega
  have hMle1 : ¬(M ≤ 1) := by omega
  have hNle1 : ¬(N ≤ 1) := by omega
  have hM1 : M ≠ 1 := by omega
  have hM2 : M ≥ 2 := by omega
  have hmin1 : min M N ≠ 1 := by omega
  by_cases hwide : transposeB = true ∧ M ≤ 15 ∧ K % 4 = 0
  · rcases hwide with ⟨htb, hM15, hK4⟩
    subst htb
    have hp : ¬((M + 4) / 5 > 3) := by omega
    have hkl : ((M + 4) / 5 == 1) = decide (M ≤ 5) := by
      by_cases h5 : M ≤ 5
      · have : (M + 4) / 5 = 1 := by omega
        simp [this, h5]
      · have : (M + 4) / 5 ≠ 1 := by omega
        simp [this, h5]
    simp [hgen15, hMle1, hNle1, hM1, hM2, hM15, hK4, hp, hkl]
  · have hwide_opt :
        (if archGen < 15 then none
         else if (!transposeB) = true then none
         else if (decide (M ≤ 1) || decide (N ≤ 1) || (K % 4 != 0)) = true then none
         else if (0 != 0 || 0 != 0) = true then none
         else if (M + 4) / 5 > 3 then none
         else some (if ((M + 4) / 5 == 1 || decide (N ≤ 64)) = true then 32 else 16)) = none := by
      simp only [hgen15, ↓reduceIte, hMle1, hNle1, decide_false, Bool.false_or, bne_self_eq_false,
        Bool.or_self]
      cases transposeB with
      | false => simp
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        by_cases hK4 : K % 4 = 0
        · have hMgt : M > 15 := by
            by_cases hle : M ≤ 15
            · exfalso; exact hwide ⟨rfl, hle, hK4⟩
            · omega
          have hp : (M + 4) / 5 > 3 := by omega
          simp [hK4, hp]
        · simp [hK4]
    have huse :
        (decide (M > 1) && decide (N > 1) &&
          !(transposeB && decide (M ≤ 15) && (K % 4 == 0) && (0 == 0) && (0 == 0))) = true := by
      simp only [hM, hN, decide_true, Bool.true_and, beq_self_eq_true, Bool.and_true,
        Bool.not_eq_true']
      cases transposeB with
      | false => simp
      | true =>
        by_cases hM15 : M ≤ 15
        · have hK4 : K % 4 ≠ 0 := fun h => hwide ⟨rfl, hM15, h⟩
          simp [hM15, hK4]
        · simp [hM15]
    have hdot : (M == 1 && N == 1 && 1 == 1) = false := by simp [hM1]
    have hgemv : (min M N == 1) = false := by simp [hmin1]
    have h2eq : (2 == 2) = true := rfl
    simp only [hwide_opt, h2eq, Bool.true_and, huse, hdot, hgemv, Bool.false_eq_true, ↓reduceIte]
    simp only [beq_self_eq_true, Bool.true_and]
    unfold qsSelectKind
    dsimp only
    by_cases hthin : ((decide (N ≤ 64) || (decide (M ≤ 64) && transposeB)) &&
        (transposeB || decide (K * N ≤ 2147483647))) = true
    · simp only [hthin, ↓reduceIte]
    · simp only [hthin, Bool.false_eq_true, ↓reduceIte]
      by_cases hsk : (decide (K ≥ 3 * max M N) || (decide (max M N ≤ 1024) && decide (K > 2 * max M N))) = true
      · have hKge5 : K ≥ 5 := by
          have : max M N ≥ 2 := by omega
          simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hsk
          rcases hsk with h1 | ⟨_, h2⟩ <;> omega
        have hpart := splitKPartitionSize_equiv .ultra M N K (by omega)
        have htile : qsSplitKNaxTile = (mlxSplitKNaxConfig .ultra M N K).1 := by
          unfold qsSplitKNaxTile mlxSplitKNaxConfig
          rcases hsplitBound with ⟨hM2, hN2⟩ | hK4
          · by_cases hcond : (M + N) / 2 < 512 ∨ K ≤ 4096
            · rcases hcond with hc | hc <;> simp [hc]
            · simp [hM2, hN2, hcond]
          · simp [hK4]
        simp only [hsk, ↓reduceIte]
        rw [htile, hpart]
      · simp only [hsk, Bool.false_eq_true, ↓reduceIte, fused_nax_tile_ultra_equiv M N K]

/-! ### Genuine Discrepancies / Counterexamples (`Mlx_v0_33_0_266a9bd01`) -/

/-- COUNTEREXAMPLE 1 (`mlx_nax_gemm.zig:405-409` vs `matmul.cpp:703-732`):
    On Ultra when `K > 4096` and `M > 2048 ∨ N > 2048` (e.g. `M = 2049, N = 2049, K = 8192`),
    Stock MLX selects `splitk_nax` with `bm=64, bn=128, bk=512, wm=2, wn=4`, whereas Quicksilver
    hardcodes `bm=64, bn=64, bk=256, wm=2, wn=2` (different `bk` = different K-loop accumulation!). -/
theorem counterexample_splitk_tile_ultra_largeK :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .ultra, archGen := 17, supportsNax := true, bNdim := 2, batchOut := 1,
          M := 2049, N := 2049, K := 8192, transposeB := true, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

/-- COUNTEREXAMPLE 2 (`mlx_nax_gemm.zig:523-529` vs `matmul.cpp:212-216`):
    On Max/Pro (`devc == 's' || devc == 'c'`), when `K >= 8192 && K > M + N`
    (e.g. `M = 3000, N = 3000, K = 8192`), Stock MLX sets `bk = 64` for `fused_nax`,
    whereas Quicksilver hardcodes `bk = 256`. -/
theorem counterexample_fused_bk_maxPro :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .maxOrPro, archGen := 17, supportsNax := true, bNdim := 2, batchOut := 1,
          M := 3000, N := 3000, K := 8192, transposeB := false, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

/-- COUNTEREXAMPLE 3 (`mlx_nax_gemm.zig:530-544` vs `matmul.cpp:207-208`):
    On Base Apple Silicon (`devc == 'g'`), Stock MLX uses `128x128x512` (`wm=4, wn=4`)
    for `fused_nax`, whereas Quicksilver falls into the Ultra branch (`128x64x512` or `64x128x512`). -/
theorem counterexample_fused_tile_base :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .base, archGen := 17, supportsNax := true, bNdim := 2, batchOut := 1,
          M := 512, N := 1024, K := 1024, transposeB := false, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

/-- COUNTEREXAMPLE 4 (`mlx.zig:7496` vs `matmul.cpp:1634-1656`):
    For batched NT BF16 matmul with `2 ≤ M ≤ 15` (e.g. unfused SDPA `Q @ K^T` with
    `batch = 16, M = 4, N = 256, K = 256, transposeB = true`), Stock MLX dispatches
    `gemv_wide` (with `grid.z = batch`), whereas Quicksilver routes `bNdim > 2` directly
    to `matmulFusedBatched` (`fused_nax`), causing different FP accumulation order! -/
theorem counterexample_batched_gemv_wide :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .ultra, archGen := 17, supportsNax := true, bNdim := 3, batchOut := 16,
          M := 4, N := 256, K := 256, transposeB := true, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      mlxMatmulRoute inp = .gemvWide 32 ∧
      qsMatmulRoute inp = .fusedNax { bm := 128, bn := 64, bk := 512, wm := 4, wn := 2 } ∧
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

/-- COUNTEREXAMPLE 5 (`mlx.zig:7322, 7496` vs `matmul.cpp:995`):
    For 3D weight tensor with `batchOut = 1` (`[1, 16, 2048] @ [1, 2048, 32]`), Stock MLX
    dispatches `thin_nax`, whereas Quicksilver's fast path requires `b_nd == 2` and falls
    through to `matmulFusedBatched` (`fused_nax`). -/
theorem counterexample_3d_batch1_thin_nax :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .ultra, archGen := 17, supportsNax := true, bNdim := 3, batchOut := 1,
          M := 16, N := 32, K := 2048, transposeB := false, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      mlxMatmulRoute inp = .thinNax 1 4 ∧
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

/-- COUNTEREXAMPLE 6 (`mlx.zig:7332` & `ops.zig:416` vs `matmul.cpp:1621`):
    For `M = 1, N = 1, batchOut = 1`, Stock MLX dispatches `dot_product`, whereas Quicksilver
    dispatches `qs_bf16_mlx_gemv_nt_m1_bf16` / `qs_bf16_mlx_gemv_nn_bf16`. -/
theorem counterexample_m1_n1_dot_product :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      let inp : Bf16MatmulInput :=
        { dev := .ultra, archGen := 17, supportsNax := true, bNdim := 2, batchOut := 1,
          M := 1, N := 1, K := 2048, transposeB := true, aOffsetMod8 := 0, bOffsetMod8 := 0 }
      mlxMatmulRoute inp = .dotProduct ∧
      qsMatmulRoute inp ≠ mlxMatmulRoute inp) := by
  decide

end QuicksilverProofs.MatmulDispatch
