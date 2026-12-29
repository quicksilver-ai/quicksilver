---
name: kgdag-hook-design
description: >-
  Writing zero-overhead C++14/Metal/CUDA `.qkh.hpp` hooks, weight tiles,
  inline dequant loaders, and epilogues for Quicksilver KGDAGs. Load when
  implementing or modifying any `.qkh.hpp` core, `WeightHook`, `Loader`,
  `KFold`, or `Store` struct.
---

# KGDAG Hook Design: `.qkh.hpp` Cores, Weight Tiles & Epilogues

Use this skill when writing or modifying C++14/Metal/CUDA `.qkh.hpp` units so hooks compile away to **zero runtime abstraction overhead** while remaining clean, composable, and safe under `-Werror` / Metal 4.0 AIR checks.

## 1. Zero-Size Tag Structs, Quant Family Hooks & `if constexpr` Specialization

Every hook (`WeightDecoder`, `WeightHook`, `ActPrepHook`, `OutEpilogueHook`, `GateHook`, `Loader`, `KFold`, `Store`) MUST be a **stateless, zero-size tag struct** exposing only `QS_STATIC_CONSTEXPR` traits and `static QS_DEVICE QS_FORCEINLINE` methods.

### Canonical Quant-Family Hook Surface
Keep quant decoding and activation transforms strictly inside per-quant hook structs so every model block core (`HC`, `GDN`, `QSA`, `MoE`, `LM-Head`) stays quant-agnostic:
- **`WeightRowDecoder` / `WeightTileLoader`** (one per quant family):
  - `Hint8RowDecoder` (int8 + per-group F32 scale)
  - `Hint4lRowDecoder` (4-bit packed + LUT/scale)
  - `AffineRowDecoder<kBits, kGroupSize>` (MLX affine `Q2/Q4/Q6/Q8` `w_q u32` + `scales bf16` + `biases bf16`, vectorized `uint2`/`uint4` loads)
- **`ActPrepHook` / `OutEpilogueHook`** (swapped at block boundaries so `rot` / `quant` / `cast` are never standalone DRAM passes):
  - `Bf16IdentityEpilogue` (direct `bfloat` store — Affine/oQ4e)
  - `Fwht256RotEpilogue` (SplitMix64 sign-flip + 256-pt FWHT -> `bfloat` — HINT8/HINT4L decode & verify)
  - `Fwht256QuantI8Epilogue` (SplitMix64 + 256-pt FWHT + symmetric B256F INT8 quant — HINT8/HINT4L prefill)
  - `Bf16RoundedF32Epilogue` (`float(bfloat(acc))` direct F32 store — eliminates `f32 -> bf16 -> f32` full-vocab casts)
- **`GateHook`** (e.g., `F32MlxServe` vs `Bf16Hint` in GDN recurrence when quant families have distinct reference gate precision).

```cpp
namespace qs_hooks {

struct Stage1Hint4lWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Keep helper functions INSIDE the struct so unused sibling hooks never trigger
    // `-Wunneeded-internal-declaration` when compiled into other graphs!
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint m4) { ... }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        ...
    ) { ... }
#endif
};

} // namespace qs_hooks
```

### Critical Rules for Sibling-Hook AIR Preservation

When adding a new hook to an existing core (e.g., `Stage1Hint4lWeightHook` alongside `Stage1SingleWeightHook` and `Stage1SplitWeightHook`):

1. **Gate all new behavior behind `if constexpr (WeightHook::uses_tgp_b)`** (or similar static trait), keeping the existing `if constexpr (!WeightHook::uses_tgp_b)` branch **structurally identical** (same variable declaration order, same types, same barriers).
2. **Never put file-scope `static` helper functions outside hook structs** if only one hook calls them — Clang/Metal will emit `-Wunneeded-internal-declaration` when compiling sibling graphs, failing `turbonax-air-check`.
3. **Verify byte-for-byte identical LLVM AIR** on untouched sibling graphs before and after your edit (see `kgdag-air-zero-overhead`).

## 2. Weight Tile & Inline-Dequant Hook Rules

A `WeightHook`'s tile dimensions (`BN`, `BK`) and SRAM footprint are **compile-time constants** derived from the enclosing core's tile config (`Loader::kBN`, `Loader::kBK`), while matrix dimensions (`E`, runtime row count `M`) stay runtime parameters:

1. **Compute exact SRAM at compile time (`smem_bytes()`)** and enforce hard `static_assert` bounds:
   - Keep `BASE_SMEM <= 16,384 B` whenever possible (allows `>= 2` concurrent threadgroups/core on Apple Silicon).
   - Hard ceiling: `TOTAL_SMEM <= 32,768 B` (`MAX_SMEM_BYTES`), 16-byte aligned between typed sub-regions.
   - Mirror the exact byte count in `graphs.zig` (`MapCore.smem_bytes` or `smem_decls`).
2. **Cooperative tile unpack into `threadgroup` memory**:
   - Have all `NT = 32 * NSG` threads cooperatively load packed bytes (128-bit `uint4` or 64-bit `uint2` coalesced loads), decode via `constant` LUT / bit-unpack in registers, and write 128-bit `threadgroup uint4` stores with zero bank conflicts.
   - Wrap the `threadgroup int8_t*` tile directly in `metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>` and pass it straight into `mpp::tensor_ops::matmul2d` (`op_m.run(sXa, sWb, c0)`).
3. **Check tile-reuse amortization (Row-Folding) for large `M`!**
   - **Real hardware lesson:** Unpacking a `64x128` 4-bit tile per threadgroup beat standalone unpack + GEMM by **1.93× at `M=1024`** (`0.810 ms` vs `1.566 ms`), **but lost at `M=17724`** (`6.400 ms` vs `4.799 ms`) because each expert had ~8.7 `BM=64` row blocks that each re-unpacked the same weight tile!
   - **Fix (Row Fold):** When `M_per_expert / BM > 1`, have one threadgroup unpack the `BN x BK` weight tile **ONCE** into threadgroup SRAM and loop over `F` (`2, 4, 8`) row blocks of the same expert before advancing `k`, keeping the same `8 KiB` weight tile live while cutting unpack work by `F×`.
   - Always check whether the register/accumulator budget (`F` accumulators vs re-accumulating per `k` vs spilling) preserves occupancy (`max_tg_threads == 1024`).
4. **Never interleave heavy LUT unpacks between dependent `matmul2d` calls without checking registers.**
   Keeping LUT intermediates live across `cooperative_tensor` accumulators can trigger Apple9/10 Dynamic Caching register cliffs (`perf-lens-stalls`).

## 3. Portable `qs_kernel.h` & Identifier Hygiene

1. **Always use `qs_kernel.h` portability macros:**
   - Pointers: `QS_GLOBAL_CONST_PTR(T)`, `QS_GLOBAL_PTR(T)`, `QS_CONST_PTR(T)`, `QS_SHARED_PTR(T)`.
   - Attributes: `QS_DEVICE`, `QS_FORCEINLINE`, `QS_STATIC_CONSTEXPR`, `QS_CONST_REF(T)`, `QS_PARAM_REF(T)`.
   - System attributes: match `MetalAttrProfile` (`QS_METAL_ATTRS` full, `QS_METAL_MIN_ATTRS` minimal, `QS_METAL_MIN_TIDX_ATTRS` minimal + flat tidx). Using `.minimal` avoids burning registers on unused thread-ID attributes.
2. **User identifier rules (enforced fail-closed by `contract.isValidCppIdent`):**
   - Never start operand/array names with `qs_`, `Qs`, or `QS_`.
   - Never include double underscores (`__`) in user names (reserved for generated `<Node>__Ctx` / `qs__op_<name>`).
   - Never use C++14 or Metal/CUDA/HIP keywords (`device`, `constant`, `threadgroup`, `kernel`, `half`, `bfloat`, `uint`).
3. **No local `#include "..."` dependencies that break standalone emission.**
   `turbonax-fusion-gen` strips `#include "..."` lines and concatenates `qs_kernel.h` + `mpp.metal` + generated ABI header + unique `.qkh.hpp` units in topological walk order. Guard every unit with `#ifndef QS_<UNIT>_QKH_HPP` / `#define ...`.
4. **Compile-time dimension macros & store-path template sizes:**
   Accept compile-time shape constants (`TNX_*`) injected by the generator from `graphs.zig` and assert every divisibility/alignment invariant with `static_assert(...)` at the top of the `.qkh.hpp` file. Any row/column size needed by an MPP/tensor store path MUST be a compile-time template constant, never a `[[function_constant]]`. Inside hot loops, use `metal::min`/`metal::max` on integers (never hand-written ternary `a < b ? a : b`, which can defeat Metal's hardware integer min/max selection; only floating-point min/max uses `qs_nonfinite.h`).

## 4. Narrowed `Node__Ctx` vs `QsChain` Unwrapping

- **Preferred (for elementwise, loader, k_fold, epilogue, store hooks):** Implement `static QS_DEVICE QS_FORCEINLINE OutType apply(InType x, const <Node>__Ctx& ctx)` (or `load`/`store`) so the hook only touches its narrowed `Node__Ctx`.
- **When writing a multi-operand `MapCore` with `QsChain<Pro, Mid, Epi>`:** Explicitly unwrap `loader_t` and `weight_t` via a small trait struct (`qs_<core>_unwrap_in`), keep every operand declared in `graphs.zig`, and never read any buffer not listed in the graph's node contracts.

## 5. Exactness & Math-Mode Discipline Inside Hooks

- **Never use floating-point atomics.** Use deterministic integer accumulators (`DET_I32`), fixed-order tiled writes, or split-K + deterministic merge.
- **Avoid `-fmetal-math-mode=fast` traps on NaN/Inf/clamp/exp:**
  - Use `.mlx_safe` or `.precise` whenever `exp`/`rsqrt`/`tanh`/`silu` or `max`/`min` clamping must match reference bits cleanly.
  - Inside `if (b_i == 0 && hk == 0)` vs `else`, prefer explicit `metal::fma(float(c0[i]), scale, acc[i])` to keep exact FMA rounding identical to the reference.
  - When splitting an `FG=256` group into two `BK=128` halves (`hk = 0, 1`) on `int8 x int8 -> int32` MMA, `mode::multiply` + `mode::multiply_accumulate` across the two halves is **integer-exact (0-ULP)** because `int32` addition is associative and cannot overflow `256 * 127 * 127 = 4.13M << 2^31`.
