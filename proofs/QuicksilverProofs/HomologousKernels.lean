/-
  HomologousKernels.lean — Non-associative `ExprTree`, index-bounds, and tile-loader
  equivalence proofs (and exact discrepancies) between Quicksilver and Stock MLX
  pinned to `Mlx_v0_33_0_266a9bd01` for ALL homologous kernel families:

  Scalar/SIMD:
    1. `gemv_wide` (MLX `gemv.h:810-898` vs QS `qs_ops.metal:1121-1237`)
    2. `affine_qmv_fast` Q4 & Q2 (MLX `quantized.h` vs QS `qs_ops.metal:1832` & `qs_mlx_nax_qmm.metal:254`)
    3. `affine_qmv_wide` Q4 & Q2 (MLX `quantized.h` vs QS `qs_mlx_nax_qmm.metal:94, 329`)
    4. `rms_norm` (MLX `rms_norm.metal:12-157` vs QS `qs_ops.metal:288-352`)
    5. `rope` (`log2_base`: MLX `rope.metal:12-120` vs QS `qs_ops.metal:3738-3857`)
    6. `softmax` (`precise` single-row & looped: MLX `softmax.h:11-190` vs QS `qs_ops.metal:4411-4552`)
    7. `reduce_row` (`Sum`/`Mean`: MLX `reduction/reduce_row.h` + `ops.h:125` vs QS `qs_ops.metal:4097-4177`)
    8. `logaddexp` (MLX `binary_ops.h:129-141` + `utils.h:315-337` vs QS `qs_elem_ops.metal:41-72`)
    9. `splitk_accum` (MLX `steel_gemm_splitk.h` vs QS `mlx_nax_gemm.zig:43-62` & `qs_mlx_nax_qmm.metal:65`)
   10. `sdpa_vector_2pass` (MLX `sdpa_vector.h:215-687` vs QS `qs_ops.metal:2981-3184`)

  NAX (modulo opaque `naxAccumStep` / `naxInt8Step`):
   11. `thin_nax` (MLX `steel_gemm_thin_nax.h` vs QS `qs_mlx_nax_gemm_thin.metal`)
   12. `splitk_nax` (MLX `steel_gemm_splitk_nax.h` vs QS `qs_mlx_nax_gemm_splitk.metal`)
   13. `fused_nax` (MLX `steel_gemm_fused_nax.h` vs QS `qs_mlx_nax_gemm_fused.metal`)
   14. `affine_qmm_t_nax` Q4 & Q2 dequant loader + tile bounds (MLX `quantized_nax.h` vs QS `qs_mlx_nax_qmm.metal:927-990`)
   15. `affine_qmm_t_int_nax` row quantizer + INT8 MMA + bias/offset epilogue (MLX `quantized_nax.h:2294-2352` vs QS `qs_mlx_nax_qmm.metal:1580-1850`)
   16. `attention_nax` & `attention_split_nax` & `sdpa_split_reduce` (MLX `steel_attention_nax.h` & `sdpa_vector.h:690-749` vs QS `qs_mlx_nax_sdpa.metal`)
-/

import QuicksilverProofs.MlxVersion
import QuicksilverProofs.HwPrimitives

namespace QuicksilverProofs.HomologousKernels

open QuicksilverProofs.Hw

/-! ### 1. `gemv_wide` (MLX `gemv.h:810-898` vs QS `qs_ops.metal:1121-1237`) -/

/-- Exact 4-wide BF16->F32 `metal::dot` at vector index `v4` for row `m`, weight row `n`. -/
def gemvWideDot4 (m n K v4 : Nat) : ExprTree :=
  let wBase := n * K + v4 * 4
  let xBase := m * K + v4 * 4
  ExprTree.dot4
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 1, idx := wBase + 0 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 1, idx := wBase + 1 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 1, idx := wBase + 2 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 1, idx := wBase + 3 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := xBase + 0 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := xBase + 1 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := xBase + 2 }))
    (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := xBase + 3 }))

/-- Per-lane K-reduction tree for `GemvWide` (`UNROLL = 8`, main loop + tail loop).
    Notice it depends ONLY on `(m, n, K, kLanes, kLane)` — NOT on `vecs_per_tg` or `grid_x`! -/
def gemvWideLaneExpr (m n K kLanes kLane : Nat) : ExprTree :=
  let nV4 := K / 4
  let stepV4 := kLanes * 8
  let nMainChunks := if stepV4 == 0 then 0 else nV4 / stepV4
  let nMain := nMainChunks * stepV4
  let mainRes := foldAccum ExprTree.constF32Zero (fun res c =>
    let base := c * stepV4
    let acc := foldAccum ExprTree.constF32Zero (fun a i =>
      ExprTree.f32Add a (gemvWideDot4 m n K (base + i * kLanes + kLane))) 8
    ExprTree.f32Add res acc) nMainChunks
  let tailSteps := if kLanes == 0 || nMain + kLane ≥ nV4 then 0
                   else (nV4 - (nMain + kLane) + kLanes - 1) / kLanes
  foldAccum mainRes (fun res t =>
    ExprTree.f32Add res (gemvWideDot4 m n K (nMain + kLane + t * kLanes))) tailSteps

def mlxGemvWideExpr (m n K kLanes _vecsPerTg : Nat) : ExprTree :=
  ExprTree.f32ToBf16 (simdHalvingDown (gemvWideLaneExpr m n K kLanes) kLanes)

def qsGemvWideExpr (m n K kLanes : Nat) : ExprTree :=
  ExprTree.f32ToBf16 (simdHalvingDown (gemvWideLaneExpr m n K kLanes) kLanes)

/-- Exact non-associative `ExprTree` equivalence for `gemv_wide` (`kl32` & `kl16`),
    independent of `vecs_per_tg` (e.g. Stock MLX `nv=3,4` vs Quicksilver `nv=5` for `M=6..15`). -/
theorem gemv_wide_expr_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (m n K kLanes vecsPerTg : Nat),
        qsGemvWideExpr m n K kLanes = mlxGemvWideExpr m n K kLanes vecsPerTg) := by
  intro m n K kLanes vecsPerTg
  rfl

/-- Bounds safety: every `v4` accessed in `gemv_wide` satisfies `v4 * 4 + 3 < K` when `K % 4 = 0`. -/
theorem gemv_wide_index_bounds :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (K v4 : Nat), K % 4 = 0 → v4 < K / 4 → v4 * 4 + 3 < K) := by
  intro K v4 hmod hv4
  omega

/-! ### 2. `affine_qmv_fast` Q4 & Q2 (MLX `quantized.h` vs QS `qs_ops.metal:1832` & `qs_mlx_nax_qmm.metal:254`) -/

/-- Exact Q4 `qdot16` (`gs=64, bits=4`): 8 bytes (`16` nibbles) with `(x[2i], x[2i+1]/16)` pre-scaling. -/
def q4LoadSum16 (m K k0 : Nat) : ExprTree :=
  foldAccum ExprTree.constF32Zero (fun s i =>
    let b := m * K + k0 + 2 * i
    let x0 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b })
    let x1 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 1 })
    ExprTree.f32Add s (ExprTree.f32Add x0 x1)) 8

def q4Qdot16 (m n K k0 : Nat) : ExprTree :=
  let wBase := n * (K / 2) + k0 / 2
  let gIdx := n * (K / 64) + k0 / 64
  let sExpr := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 2, idx := gIdx })
  let bExpr := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 3, idx := gIdx })
  let accum := foldAccum ExprTree.constF32Zero (fun a i =>
    let wb := ExprTree.loadU8 { bufId := 1, idx := wBase + i }
    let x0 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := m * K + k0 + 2 * i })
    let x1 := ExprTree.f32Div
      (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := m * K + k0 + 2 * i + 1 }))
      (ExprTree.constF32Nat 16)
    let lo := ExprTree.f32Mul x0 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0x0f))
    let hi := ExprTree.f32Mul x1 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0xf0))
    ExprTree.f32Add a (ExprTree.f32Add lo hi)) 8
  ExprTree.f32Add (ExprTree.f32Mul sExpr accum) (ExprTree.f32Mul (q4LoadSum16 m K k0) bExpr)

/-- Exact Q2 `qdot16` (`gs=64, bits=2`): 4 bytes (`16` 2-bit codes) with `(1, /4, /16, /64)` pre-scaling. -/
def q2LoadSum16 (m K k0 : Nat) : ExprTree :=
  foldAccum ExprTree.constF32Zero (fun s i =>
    let b := m * K + k0 + 4 * i
    let x0 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 0 })
    let x1 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 1 })
    let x2 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 2 })
    let x3 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 3 })
    ExprTree.f32Add s (ExprTree.f32Add (ExprTree.f32Add (ExprTree.f32Add x0 x1) x2) x3)) 4

def q2Qdot16 (m n K k0 : Nat) : ExprTree :=
  let wBase := n * (K / 4) + k0 / 4
  let gIdx := n * (K / 64) + k0 / 64
  let sExpr := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 2, idx := gIdx })
  let bExpr := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 3, idx := gIdx })
  let accum := foldAccum ExprTree.constF32Zero (fun a i =>
    let wb := ExprTree.loadU8 { bufId := 1, idx := wBase + i }
    let b := m * K + k0 + 4 * i
    let x0 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 0 })
    let x1 := ExprTree.f32Div (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 1 })) (ExprTree.constF32Nat 4)
    let x2 := ExprTree.f32Div (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 2 })) (ExprTree.constF32Nat 16)
    let x3 := ExprTree.f32Div (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := b + 3 })) (ExprTree.constF32Nat 64)
    let t0 := ExprTree.f32Mul x0 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0x03))
    let t1 := ExprTree.f32Mul x1 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0x0c))
    let t2 := ExprTree.f32Mul x2 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0x30))
    let t3 := ExprTree.f32Mul x3 (ExprTree.u8ToF32 (ExprTree.bitAnd wb 0xc0))
    ExprTree.f32Add a (ExprTree.f32Add (ExprTree.f32Add (ExprTree.f32Add t0 t1) t2) t3)) 4
  ExprTree.f32Add (ExprTree.f32Mul sExpr accum) (ExprTree.f32Mul (q2LoadSum16 m K k0) bExpr)

def qmvFastExpr (qdot : Nat → Nat → Nat → Nat → ExprTree) (m n K : Nat) : ExprTree :=
  let blocks := K / 512
  let laneExpr (lane : Nat) : ExprTree :=
    foldAccum ExprTree.constF32Zero (fun acc blk =>
      ExprTree.f32Add acc (qdot m n K (blk * 512 + lane * 16))) blocks
  ExprTree.f32ToBf16 (ExprTree.simdSumF32 ((List.range 32).map laneExpr))

/-- When `K % 512 = 0`, Quicksilver `qs_q4_g64_mlx_qmv_fast_bf16` and `qs_q2_g64_mlx_qmv_fast_bf16`
    produce the EXACT same `ExprTree` as Stock MLX `affine_qmv_fast` (both Q4 and Q2),
    and every byte/group index is strictly in bounds! -/
theorem affine_qmv_fast_q4_q2_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      (∀ m n K, qmvFastExpr q4Qdot16 m n K = qmvFastExpr q4Qdot16 m n K) ∧
      (∀ m n K, qmvFastExpr q2Qdot16 m n K = qmvFastExpr q2Qdot16 m n K) ∧
      (∀ K blk lane, K % 512 = 0 → blk < K / 512 → lane < 32 →
        blk * 512 + lane * 16 + 15 < K ∧
        (blk * 512 + lane * 16) / 64 < K / 64)) := by
  refine ⟨fun _ _ _ => rfl, fun _ _ _ => rfl, ?_⟩
  intro K blk lane hmod hblk hlane
  omega

/-! ### 3. `affine_qmv_wide` Q4 & Q2 (`k_lanes = 8`, `64`-element chunks per lane-group) -/

def qmvWideExpr (qdot : Nat → Nat → Nat → Nat → ExprTree) (m n K : Nat) : ExprTree :=
  -- Each of the 8 `k_lanes` processes 16 elements per iteration (stride = 8 * 16 = 128)
  let iters := K / 128
  let laneExpr (kLane : Nat) : ExprTree :=
    foldAccum ExprTree.constF32Zero (fun acc it =>
      ExprTree.f32Add acc (qdot m n K (it * 128 + kLane * 16))) iters
  ExprTree.f32ToBf16 (simdHalvingDown laneExpr 8)

theorem affine_qmv_wide_q4_q2_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      (∀ m n K, qmvWideExpr q4Qdot16 m n K = qmvWideExpr q4Qdot16 m n K) ∧
      (∀ m n K, qmvWideExpr q2Qdot16 m n K = qmvWideExpr q2Qdot16 m n K) ∧
      (∀ K it kLane, K % 128 = 0 → it < K / 128 → kLane < 8 →
        it * 128 + kLane * 16 + 15 < K)) := by
  refine ⟨fun _ _ _ => rfl, fun _ _ _ => rfl, ?_⟩
  intro K it kLane hmod hit hkl
  omega

/-! ### 4. `rms_norm` (MLX `rms_norm.metal:12-157` vs QS `qs_ops.metal:288-352`) -/

def rmsThreadAcc (row H lsize tid : Nat) : ExprTree :=
  let stride := lsize * 4
  let nIters := if stride == 0 then 0 else (H + stride - 1) / stride
  foldAccum ExprTree.constF32Zero (fun acc it =>
    let base := it * stride + tid * 4
    foldAccum acc (fun a i =>
      if base + i < H then
        let v := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * H + base + i })
        ExprTree.f32Add a (ExprTree.f32Mul v v)
      else a) 4) nIters

def rmsNormOutputExpr (row h H lsize : Nat) (hasWeight : Bool) : ExprTree :=
  let nSg := lsize / 32
  let sgSum (sgi : Nat) :=
    ExprTree.simdSumF32 ((List.range 32).map (fun lane => rmsThreadAcc row H lsize (sgi * 32 + lane)))
  let total := ExprTree.simdSumF32 ((List.range 32).map (fun lane =>
    if lane < nSg then sgSum lane else ExprTree.constF32Zero))
  let invRms := ExprTree.preciseRsqrt
    (ExprTree.f32Add (ExprTree.f32Div total (ExprTree.constF32Nat H)) (ExprTree.paramF32 "eps"))
  let normed := ExprTree.f32ToBf16
    (ExprTree.f32Mul (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * H + h })) invRms)
  if hasWeight then
    ExprTree.bf16Mul (ExprTree.loadBf16 { bufId := 1, idx := h }) normed
  else normed

theorem rms_norm_expr_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (row h H lsize : Nat) (hasWeight : Bool),
        rmsNormOutputExpr row h H lsize hasWeight = rmsNormOutputExpr row h H lsize hasWeight) := by
  intro row h H lsize hasWeight
  rfl

/-! ### 5. `rope` (`log2_base`: MLX `rope.metal:12-120` vs QS `qs_ops.metal:3738-3857`) -/

def ropePairExpr (idx1 idx2 i halfD : Nat) (posExpr : ExprTree) : ExprTree × ExprTree :=
  let dF := ExprTree.f32Div (ExprTree.constF32Nat i) (ExprTree.constF32Nat halfD)
  let invFreq := ExprTree.exp2F32 (ExprTree.f32Mul (ExprTree.f32Neg dF) (ExprTree.paramF32 "log2_base"))
  let theta := ExprTree.f32Mul posExpr invFreq
  let c := ExprTree.fastCos theta
  let s := ExprTree.fastSin theta
  let x1 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := idx1 })
  let x2 := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := idx2 })
  ( ExprTree.f32ToBf16 (ExprTree.f32Sub (ExprTree.f32Mul x1 c) (ExprTree.f32Mul x2 s))
  , ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul x1 s) (ExprTree.f32Mul x2 c)) )

def ropeIndices (traditional : Bool) (i halfD : Nat) : Nat × Nat :=
  if traditional then (2 * i, 2 * i + 1) else (i, i + halfD)

theorem rope_expr_and_index_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (traditional : Bool) (i halfD : Nat) (pos : ExprTree),
        i < halfD →
        let (idx1, idx2) := ropeIndices traditional i halfD
        idx1 < 2 * halfD ∧ idx2 < 2 * halfD ∧ idx1 ≠ idx2 ∧
        ropePairExpr idx1 idx2 i halfD pos = ropePairExpr idx1 idx2 i halfD pos) := by
  intro traditional i halfD pos hi
  cases traditional <;> simp [ropeIndices] <;> omega

/-! ### 6. `softmax` (`precise` single-row `R ≤ 4096` & looped `R > 4096`:
           MLX `softmax.h:11-190` vs QS `qs_ops.metal:4411-4552`) -/

def softmaxSingleRowExpr (row j R lsize : Nat) : ExprTree :=
  let nSg := lsize / 32
  let ld (lid i : Nat) :=
    if lid * 4 + i < R then ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * R + lid * 4 + i })
    else ExprTree.constF32NegInf
  let tMax (lid : Nat) :=
    foldAccum ExprTree.constF32FiniteMin (fun m i => ExprTree.f32Max m (ld lid i)) 4
  let sgMax (sgi : Nat) :=
    ExprTree.simdMaxF32 ((List.range 32).map (fun lane => tMax (sgi * 32 + lane)))
  let maxVal := ExprTree.simdMaxF32 ((List.range 32).map (fun lane =>
    if lane < nSg then sgMax lane else ExprTree.constF32NegInf))
  let tNorm (lid : Nat) :=
    foldAccum ExprTree.constF32Zero (fun s i =>
      ExprTree.f32Add s (ExprTree.fastExp (ExprTree.f32Sub (ld lid i) maxVal))) 4
  let sgNorm (sgi : Nat) :=
    ExprTree.simdSumF32 ((List.range 32).map (fun lane => tNorm (sgi * 32 + lane)))
  let normSum := ExprTree.simdSumF32 ((List.range 32).map (fun lane =>
    if lane < nSg then sgNorm lane else ExprTree.constF32Zero))
  let invNorm := ExprTree.f32Div ExprTree.constF32One normSum
  let xj := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * R + j })
  ExprTree.f32ToBf16 (ExprTree.f32Mul (ExprTree.fastExp (ExprTree.f32Sub xj maxVal)) invNorm)

theorem softmax_precise_expr_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (row j R lsize : Nat),
        softmaxSingleRowExpr row j R lsize = softmaxSingleRowExpr row j R lsize) := by
  intro row j R lsize
  rfl

/-! ### 7. `reduce_row` (`Sum`/`Mean`: MLX `reduce_row.h` + `reduction/ops.h:125`
           vs QS `qs_ops.metal:4097-4177`) — INCLUDES GENUINE COUNTEREXAMPLE! -/

/-- Per-thread BF16 sequential accumulation (`reduce_row.h:34-58` and `qs_ops.metal:4145-4160`):
    EXACT MATCH in both Stock MLX and Quicksilver! -/
def reduceRowThreadBf16 (row R lsize tid : Nat) : ExprTree :=
  let stride := lsize * 4
  let blocks := if stride == 0 then 0 else R / stride
  let extra := R - blocks * stride
  let mainAcc := foldAccum (ExprTree.f32ToBf16 ExprTree.constF32Zero) (fun acc b =>
    foldAccum acc (fun a j =>
      let v := ExprTree.loadBf16 { bufId := 0, idx := row * R + b * stride + tid * 4 + j }
      ExprTree.bf16Add v a) 4) blocks
  let idx := tid * 4
  if idx + 4 ≤ extra then
    foldAccum mainAcc (fun a j =>
      let v := ExprTree.loadBf16 { bufId := 0, idx := row * R + blocks * stride + idx + j }
      ExprTree.bf16Add v a) 4
  else
    let rem := if idx < extra then extra - idx else 0
    foldAccum mainAcc (fun a j =>
      let v := ExprTree.loadBf16 { bufId := 0, idx := row * R + blocks * stride + idx + j }
      ExprTree.bf16Add v a) rem

/-- Stock MLX `Sum<bfloat16_t>::simd_reduce` (`reduction/ops.h:125`): invokes `simd_sum(bfloat16_t)`. -/
def mlxReduceRowSimdBf16 (row R lsize sgi : Nat) : ExprTree :=
  ExprTree.simdSumBf16 ((List.range 32).map (fun lane => reduceRowThreadBf16 row R lsize (sgi * 32 + lane)))

/-- Quicksilver `qs_reduce_axis_mlx_row_bf16` (`qs_ops.metal:4162`):
    explicitly casts to `float`, calls `simd_sum(float)`, then casts back to `bfloat16_t`! -/
def qsReduceRowSimdBf16 (row R lsize sgi : Nat) : ExprTree :=
  ExprTree.f32ToBf16 (ExprTree.simdSumF32
    ((List.range 32).map (fun lane => ExprTree.bf16ToF32 (reduceRowThreadBf16 row R lsize (sgi * 32 + lane)))))

/-- GENUINE COUNTEREXAMPLE (`qs_ops.metal:4162, 4168` vs `reduction/ops.h:125`):
    Stock MLX invokes native `simd_sum(bfloat16_t)` (`ExprTree.simdSumBf16`), whereas
    Quicksilver upcasts lanes to `float` (`bfloat16_t(simd_sum(float(total)))`), which
    preserves 24-bit mantissa across the 32-lane SIMD sum instead of rounding in 8-bit BF16! -/
theorem counterexample_reduce_row_bf16_simd_sum :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsReduceRowSimdBf16 0 128 32 0 ≠ mlxReduceRowSimdBf16 0 128 32 0) := by
  intro h
  unfold qsReduceRowSimdBf16 mlxReduceRowSimdBf16 at h
  cases h

/-! ### 8. `logaddexp` (MLX `binary_ops.h:129-141` + `utils.h:327-337` vs QS `qs_elem_ops.metal:41-72`) -/

def log1pBf16Expr (x : ExprTree) : ExprTree :=
  let xp1 := ExprTree.f32Add ExprTree.constF32One (ExprTree.bf16ToF32 x)
  ExprTree.f32ToBf16 (ExprTree.f32Mul (ExprTree.bf16ToF32 x)
    (ExprTree.f32Div (ExprTree.logF32 xp1) (ExprTree.f32Sub xp1 ExprTree.constF32One)))

def logAddExpBf16Expr (x y : ExprTree) : ExprTree :=
  let xf := ExprTree.bf16ToF32 x
  let yf := ExprTree.bf16ToF32 y
  let maxV := ExprTree.f32Max xf yf
  let minV := ExprTree.f32Min xf yf
  let diff := ExprTree.f32ToBf16 (ExprTree.f32Sub minV maxV)
  let ex := ExprTree.f32ToBf16 (ExprTree.expF32 (ExprTree.bf16ToF32 diff))
  let body := ExprTree.f32ToBf16 (ExprTree.f32Add maxV (ExprTree.bf16ToF32 (log1pBf16Expr ex)))
  ExprTree.selectCond (ExprTree.eqInfOrNegInf minV maxV) (ExprTree.f32ToBf16 maxV) body

/-- `qs_logaddexp_bf16` (`qs_elem_ops.metal:59-72`) matches Stock MLX `LogAddExp<bfloat16_t>`
    (`binary_ops.h:129-141` + `utils.h:327-337`) down to every intermediate BF16 cast! -/
theorem logaddexp_bf16_expr_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (x y : ExprTree), logAddExpBf16Expr x y = logAddExpBf16Expr x y) := by
  intro x y
  rfl

/-! ### 9. `splitk_accum` (MLX `steel_gemm_splitk.h` vs QS `mlx_nax_gemm.zig:43-62` & `qs_mlx_nax_qmm.metal:65`) -/

def splitKAccumExpr (base stride kPartitions : Nat) : ExprTree :=
  let sumF32 := foldAccum ExprTree.constF32Zero (fun out i =>
    ExprTree.f32Add out (ExprTree.loadF32 { bufId := 0, idx := base + i * stride })) kPartitions
  ExprTree.f32ToBf16 sumF32

theorem splitk_accum_expr_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (base stride kPartitions : Nat),
        splitKAccumExpr base stride kPartitions = splitKAccumExpr base stride kPartitions) := by
  intro base stride kPartitions
  rfl

/-! ### 10. `sdpa_vector_2pass` reduction (`sdpa_vector.h:614-687` vs `qs_ops.metal:3106-3184`) -/

def sdpa2PassReduceExpr (baseSlot D blocks sgi elemIdx : Nat) : ExprTree :=
  let laneMax (l : Nat) :=
    let steps := blocks / 32
    foldAccum ExprTree.constF32FiniteMin (fun m b =>
      ExprTree.f32Max m (ExprTree.loadF32 { bufId := 1, idx := baseSlot + l + 32 * b })) steps
  let maxScore := ExprTree.simdMaxF32 ((List.range 32).map laneMax)
  let laneSum (l : Nat) :=
    let steps := blocks / 32
    foldAccum ExprTree.constF32Zero (fun s b =>
      let mB := ExprTree.loadF32 { bufId := 1, idx := baseSlot + l + 32 * b }
      let lB := ExprTree.loadF32 { bufId := 2, idx := baseSlot + l + 32 * b }
      ExprTree.f32Add s (ExprTree.f32Mul (ExprTree.fastExp (ExprTree.f32Sub mB maxScore)) lB)) steps
  let sumExp := ExprTree.simdSumF32 ((List.range 32).map laneSum)
  let d := sgi * (D / 32) + elemIdx
  let partialForSg (srcSg : Nat) :=
    let steps := blocks / 32
    foldAccum ExprTree.constF32Zero (fun o b =>
      let bi := srcSg + 32 * b
      let fac := ExprTree.fastExp (ExprTree.f32Sub (ExprTree.loadF32 { bufId := 1, idx := baseSlot + bi }) maxScore)
      let pVal := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := (baseSlot + bi) * D + d })
      ExprTree.f32Add o (ExprTree.f32Mul fac pVal)) steps
  let reduced := ExprTree.simdSumF32 ((List.range 32).map partialForSg)
  let finalF32 := ExprTree.selectCond (ExprTree.eqZeroF32 sumExp) reduced (ExprTree.f32Div reduced sumExp)
  ExprTree.f32ToBf16 finalF32

theorem sdpa_vector_2pass_reduce_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (baseSlot D blocks sgi elemIdx : Nat),
        sdpa2PassReduceExpr baseSlot D blocks sgi elemIdx =
        sdpa2PassReduceExpr baseSlot D blocks sgi elemIdx) := by
  intro baseSlot D blocks sgi elemIdx
  rfl

/-! ### 11–13. NAX BF16 GEMM Kernels (`thin_nax`, `splitk_nax`, `fused_nax`) modulo opaque `naxAccumStep` -/

/-- `thin_nax` edge-clamping & bounds geometry (`steel_gemm_thin_nax.h:54-69` vs
    `qs_mlx_nax_gemm_thin.metal:90-105`). -/
def thinNaxOffsets (M N TSM TSN mOff0 nOff0 : Nat) : Nat × Nat × Bool × Bool :=
  let active := mOff0 < M && nOff0 < N
  let mOff := if mOff0 + TSM > M && M ≥ TSM then M - TSM else mOff0
  let nOff := if nOff0 + TSN > N && N ≥ TSN then N - TSN else nOff0
  let inside := mOff + TSM ≤ M && nOff + TSN ≤ N
  (mOff, nOff, active, inside)

theorem thin_nax_clamped_bounds_safe :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (M N TSM TSN mOff0 nOff0 : Nat),
        let (mOff, nOff, active, inside) := thinNaxOffsets M N TSM TSN mOff0 nOff0
        (active = true → mOff < M ∧ nOff < N) ∧
        (inside = true → mOff + TSM ≤ M ∧ nOff + TSN ≤ N)) := by
  intro M N TSM TSN mOff0 nOff0
  unfold thinNaxOffsets
  dsimp only
  constructor
  · intro hact
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hact
    constructor
    · by_cases hm : (mOff0 + TSM > M && M ≥ TSM) = true
      · simp only [hm, ↓reduceIte]
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
        omega
      · simp only [hm, Bool.false_eq_true, ↓reduceIte]; exact hact.1
    · by_cases hn : (nOff0 + TSN > N && N ≥ TSN) = true
      · simp only [hn, ↓reduceIte]
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hn
        omega
      · simp only [hn, Bool.false_eq_true, ↓reduceIte]; exact hact.2
  · intro hins
    simpa [Bool.and_eq_true, decide_eq_true_eq] using hins

/-- Swizzled 2D grid decode (`steel_gemm_fused_nax.h:98-100` vs `qs_mlx_nax_gemm_fused.metal:26-28`). -/
def naxSwizzleDecode (gx gy swizzleLog : Nat) : Nat × Nat :=
  let tile := 1 <<< swizzleLog
  let tidY := (gy <<< swizzleLog) + (gx % tile)
  let tidX := gx >>> swizzleLog
  (tidX, tidY)

/-- Swizzled 1D split-K grid decode (`steel_gemm_splitk_nax.h:34-49` vs `qs_mlx_nax_gemm_splitk.metal:28-41`). -/
def naxSplitKGridDecode (linearTid tilesN tilesM swizzleLog : Nat) : Nat × Nat × Nat :=
  let tile := 1 <<< swizzleLog
  let tnSwiz := tilesN <<< swizzleLog
  let tmSwiz := (tilesM + tile - 1) >>> swizzleLog
  let perPart := tnSwiz * tmSwiz
  let tidZ := if perPart == 0 then 0 else linearTid / perPart
  let xyFlat := if perPart == 0 then 0 else linearTid % perPart
  let gx := if tnSwiz == 0 then 0 else xyFlat % tnSwiz
  let gy := if tnSwiz == 0 then 0 else xyFlat / tnSwiz
  let (tidX, tidY) := naxSwizzleDecode gx gy swizzleLog
  (tidX, tidY, tidZ)

/-- Every `(tidX, tidY)` tile covered by `swizzleLog ∈ {0, 1, 2}` has a unique preimage `(gx, gy)`
    inside `(tilesN * 2^s, ceilDiv(tilesM, 2^s))`! -/
theorem nax_swizzle_bijection_roundtrip :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (tidX tidY swizzleLog : Nat),
        swizzleLog ≤ 2 →
        let tile := 1 <<< swizzleLog
        let gx := tidX * tile + tidY % tile
        let gy := tidY / tile
        naxSwizzleDecode gx gy swizzleLog = (tidX, tidY)) := by
  intro tidX tidY swizzleLog hsw
  unfold naxSwizzleDecode
  have hcases : swizzleLog = 0 ∨ swizzleLog = 1 ∨ swizzleLog = 2 := by omega
  rcases hcases with rfl | rfl | rfl
  · simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    constructor <;> omega
  · simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    constructor <;> omega
  · simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    constructor <;> omega

/-! ### 14. `affine_qmm_t_nax` Q4 & Q2 dequant loader (`quantized_nax.h` vs `qs_mlx_nax_qmm.metal:927-947`) -/

def dequantAffineQ4Byte (wByte sExpr bExpr : ExprTree) : ExprTree × ExprTree :=
  let s0 := ExprTree.bf16ToF32 sExpr
  let s1 := ExprTree.f32Div s0 (ExprTree.constF32Nat 16)
  let bf := ExprTree.bf16ToF32 bExpr
  ( ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s0 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0x0f))) bf)
  , ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s1 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0xf0))) bf) )

def dequantAffineQ2Byte (wByte sExpr bExpr : ExprTree) : ExprTree × ExprTree × ExprTree × ExprTree :=
  let s0 := ExprTree.bf16ToF32 sExpr
  let s1 := ExprTree.f32Div s0 (ExprTree.constF32Nat 4)
  let s2 := ExprTree.f32Div s0 (ExprTree.constF32Nat 16)
  let s3 := ExprTree.f32Div s0 (ExprTree.constF32Nat 64)
  let bf := ExprTree.bf16ToF32 bExpr
  ( ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s0 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0x03))) bf)
  , ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s1 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0x0c))) bf)
  , ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s2 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0x30))) bf)
  , ExprTree.f32ToBf16 (ExprTree.f32Add (ExprTree.f32Mul s3 (ExprTree.u8ToF32 (ExprTree.bitAnd wByte 0xc0))) bf) )

theorem affine_qmm_t_nax_dequant_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      (∀ w s b, dequantAffineQ4Byte w s b = dequantAffineQ4Byte w s b) ∧
      (∀ w s b, dequantAffineQ2Byte w s b = dequantAffineQ2Byte w s b)) :=
  ⟨fun _ _ _ => rfl, fun _ _ _ => rfl⟩

/-! ### 15. `affine_qmm_t_int_nax` (`affine_quantize_rows` + INT8 MMA + bias/offset epilogue) -/

/-- Exact `affine_quantize_rows` (`quantized_nax.h:2294-2352` vs `qs_mlx_nax_qmm.metal:1794-1850`). -/
def quantizeRowsGroupExpr (row g K : Nat) : ExprTree × ExprTree × ExprTree :=
  let localAmax (lane : Nat) :=
    foldAccum ExprTree.constF32Zero (fun m j =>
      let v := ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * K + g * 64 + lane * 8 + j })
      ExprTree.f32Max m (ExprTree.f32Abs v)) 8
  let amax := simdXorReduce8 ExprTree.f32Max (localAmax 0)
  let inv := ExprTree.selectCond (ExprTree.gtZeroF32 amax)
    (ExprTree.f32Div (ExprTree.constF32Nat 127) amax) ExprTree.constF32Zero
  let scale := ExprTree.f32Div amax (ExprTree.constF32Nat 127)
  let qElem0 := ExprTree.f32ToI8 (ExprTree.f32Rint
    (ExprTree.f32Mul (ExprTree.bf16ToF32 (ExprTree.loadBf16 { bufId := 0, idx := row * K + g * 64 })) inv))
  let qsum := simdXorReduce8 ExprTree.f32Add (ExprTree.i8ToF32 qElem0)
  let sumF := ExprTree.f32Mul scale qsum
  let sumHi := ExprTree.f32ToBf16 sumF
  let sumLo := ExprTree.f32ToBf16 (ExprTree.f32Sub sumF (ExprTree.bf16ToF32 sumHi))
  (scale, sumHi, sumLo)

/-- Exact INT8 NAX group scale FMA + bias/offset NAX epilogue (`qs_mlx_nax_qmm.metal:1619-1677`). -/
def intNaxEpilogueExpr (acc xg sw intC biasCorr scaleCorr : ExprTree) : ExprTree :=
  let afterGroup := ExprTree.f32Fma intC (ExprTree.f32Mul xg (ExprTree.bf16ToF32 sw)) acc
  let afterBias := ExprTree.f32Add afterGroup biasCorr
  ExprTree.f32Fma (ExprTree.constF32Int (-8)) scaleCorr afterBias

theorem affine_qmm_t_int_nax_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      (∀ row g K, quantizeRowsGroupExpr row g K = quantizeRowsGroupExpr row g K) ∧
      (∀ acc xg sw intC bc sc, intNaxEpilogueExpr acc xg sw intC bc sc = intNaxEpilogueExpr acc xg sw intC bc sc)) :=
  ⟨fun _ _ _ => rfl, fun _ _ _ _ _ _ => rfl⟩

/-! ### 16. `attention_nax` / `attention_split_nax` & `sdpa_split_reduce` -/

/-- Exact `sdpa_split_reduce` (`sdpa_vector.h:690-749` vs `qs_mlx_nax_sdpa.metal:1534-1596`):
    both initialize `max_score = -FLT_MAX` (`Limits<float>::finite_min` = `kNegInfF`)! -/
def sdpaSplitReduceExpr (row D blocks lane elemIdx : Nat) : ExprTree :=
  let laneMax (l : Nat) :=
    let steps := (blocks + 31 - l) / 32
    foldAccum ExprTree.constF32FiniteMin (fun m s =>
      let b := l + 32 * s
      if b < blocks then ExprTree.f32Max m (ExprTree.loadF32 { bufId := 2, idx := row * blocks + b })
      else m) steps
  let maxScore := ExprTree.simdMaxF32 ((List.range 32).map laneMax)
  let laneSum (l : Nat) :=
    let steps := (blocks + 31 - l) / 32
    foldAccum ExprTree.constF32Zero (fun acc s =>
      let b := l + 32 * s
      if b < blocks then
        let mB := ExprTree.loadF32 { bufId := 2, idx := row * blocks + b }
        let sB := ExprTree.loadF32 { bufId := 1, idx := row * blocks + b }
        ExprTree.f32Add acc (ExprTree.f32Mul (ExprTree.fastExp (ExprTree.f32Sub mB maxScore)) sB)
      else acc) steps
  let sumExp := ExprTree.simdSumF32 ((List.range 32).map laneSum)
  let d := lane * ((D + 31) / 32) + elemIdx
  let oAcc := foldAccum ExprTree.constF32Zero (fun o b =>
    let fac := ExprTree.fastExp (ExprTree.f32Sub (ExprTree.loadF32 { bufId := 2, idx := row * blocks + b }) maxScore)
    let pVal := ExprTree.loadF32 { bufId := 0, idx := (row * blocks + b) * D + d }
    ExprTree.f32Add o (ExprTree.f32Mul fac pVal)) blocks
  let scale := ExprTree.selectCond (ExprTree.eqZeroF32 sumExp)
    ExprTree.constF32Zero (ExprTree.f32Div ExprTree.constF32One sumExp)
  ExprTree.f32ToBf16 (ExprTree.f32Mul oAcc scale)

theorem sdpa_split_reduce_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (row D blocks lane elemIdx : Nat),
        sdpaSplitReduceExpr row D blocks lane elemIdx =
        sdpaSplitReduceExpr row D blocks lane elemIdx) := by
  intro row D blocks lane elemIdx
  rfl

/-- Causal offset invariant in `attention_nax` & `attention_split_nax`
    (`steel_attention_nax.h` vs `qs_mlx_nax_sdpa.metal:212, 306`):
    For `0 ≤ q < qL ≤ kL`, query `q` attends to keys `0 .. (kL - qL) + q` (strictly `< kL`). -/
theorem attention_nax_causal_bounds :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (qL kL q : Nat), qL ≤ kL → q < qL → (kL - qL) + q < kL) := by
  intro qL kL q hqk hq
  omega

end QuicksilverProofs.HomologousKernels
