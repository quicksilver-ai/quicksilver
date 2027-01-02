---
name: kgdag-hook-design
description: >-
  Writing zero-overhead C++14/Metal/CUDA `.qkh.hpp` hooks, weight tiles,
  inline dequant loaders, and epilogues for Quicksilver KGDAGs. Load when
  implementing or modifying any `.qkh.hpp` core, weight loader, `Loader`,
  `KFold`, or `Store` struct.
---

# KGDAG Hook Design: `.qkh.hpp` Cores, Weight Tiles and Epilogues

Use this skill when you write or change `.qkh.hpp` units, so that hooks compile away to no run-time abstraction cost and stay composable.

## 1. Stateless Tag Structs and `if constexpr` Specialization

Every hook (weight loader, activation loader, `KFold`, epilogue, `Store`) is a **stateless tag struct**. It exposes only `QS_STATIC_CONSTEXPR` traits and `static QS_DEVICE QS_FORCEINLINE` methods.

Keep quant decoding and activation transforms inside per-format hook structs, so the shared core stays format-agnostic. An in-tree example is `Hint4lG16TgpWeightLoader` in `packages/quickgroup-nax-int8/kernels/nax_int8_hint_loaders.qkh.hpp`. It declares traits that the core branches on:

```cpp
namespace qs_hooks {

struct Hint4lG16TgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BN, qs_u32 BK, qs_u32 BK_PAD, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void stage_tgp(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p,
        threadgroup int8_t* w_tg, int tid, int n0, size_t k_offset, int N, int K) { ... }
#endif
};

} // namespace qs_hooks
```

The core selects the path at compile time, for example `if constexpr (WeightLoader::uses_tgp_staging)` in `packages/quickgroup-nax-int8/kernels/nax_int8_matmul_core.qkh.hpp`.

### Rules That Keep Sibling Hooks Unchanged

When you add a hook to an existing core:

1. **Put new behavior behind a static trait** (`if constexpr (Hook::trait)`). Keep the existing branch structurally identical: the same declaration order, types and barriers.
2. **Keep helper functions inside the hook struct.** A file-scope `static` helper that only one hook calls can raise `-Wunneeded-internal-declaration` in graphs that do not call it. Some rows of the zero-overhead check compile with `-Werror` (`tools/fusion_zero_overhead_check.zig`, around 1198-1206).
3. **Check that the AIR of untouched sibling graphs did not change** (see `kgdag-air-zero-overhead`).

## 2. Weight Tile and Inline-Dequant Hook Rules

A weight hook's tile sizes (`BN`, `BK`) and threadgroup memory are compile-time constants from the core's tile config. Matrix sizes and the row count `M` stay run-time parameters.

1. **Compute threadgroup memory at compile time and bound it with `static_assert`.**
   - The generator caps typed `smem_decls` at `MAX_SMEM_BYTES = 32768` with 16-byte alignment between arrays (`packages/quickgroup-fusion/src/contract.zig:120-122`, `validateSmemDecls` at `:206`).
   - Declare the same byte count in `graphs.zig` (`MapCore.smem_bytes` or `smem_decls`).
   - Do not assume a size below which more threadgroups fit per core. Read the pipeline's threadgroup memory and measure occupancy on the box.
2. **Unpack tiles cooperatively into threadgroup memory.**
   - Let all `NT = 32 * NSG` threads load packed bytes with wide coalesced loads (`uint4` or `uint2`), decode in registers, and write wide `threadgroup` stores.
   - On Metal 4, wrap the `threadgroup int8_t*` tile as `metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>` and pass it to `mpp::tensor_ops::matmul2d` (`op.run(sA, sB, c0)`), as `nax_int8_matmul_core.qkh.hpp` does.
3. **Check tile reuse at large `M`.** When several `BM`-row blocks of the same expert each unpack the same weight tile, inline unpack can lose to a separate unpack pass. Fold row blocks so that one threadgroup unpacks a tile once and reuses it. See `kgdag-row-fold-and-tile-reuse`.
4. **Check registers before you keep LUT intermediates live across `matmul2d` calls.** Live LUT values beside cooperative-tensor accumulators raise register pressure. Check the AIR for allocas and time it (see `perf-lens-occupancy`).

## 3. Portable `qs_kernel.h` and Identifier Hygiene

1. **Use the `qs_kernel.h` macros** (`packages/quickgroup-common/include/qs_kernel.h`):
   - Pointers: `QS_GLOBAL_CONST_PTR(T)`, `QS_GLOBAL_PTR(T)`, `QS_CONST_PTR(T)`, `QS_SHARED_PTR(T)`.
   - Attributes: `QS_DEVICE`, `QS_FORCEINLINE`, `QS_STATIC_CONSTEXPR`, `QS_CONST_REF(T)`, `QS_PARAM_REF(T)`.
   - System attributes: match the node's `MetalAttrProfile` (`contract.zig:125`), for example `QS_METAL_ATTRS` (full), `QS_METAL_MIN_ATTRS` (minimal) or `QS_METAL_MIN_TIDX_ATTRS` (minimal plus flat thread index). A minimal profile does not pass thread-ID attributes that the kernel does not use.
2. **User identifiers** (refused fail-closed by `contract.isValidCppIdent`, `contract.zig:94-118`):
   - Do not start operand or array names with `qs_`, `Qs` or `QS_`.
   - Do not use a double underscore (`__`). It is reserved for generated names such as `<Node>__Ctx` and `qs__op_<name>`.
   - Do not use C++14 keywords or the Metal/CUDA/HIP words `device`, `constant`, `threadgroup`, `kernel`, `half`, `bfloat` or `uint`.
3. **No `#include "..."` and no `#pragma once` in a unit.** `qs-fusion-gen` concatenates `qs_kernel.h`, the generated ABI header and each required unit through `assemblePortableUnits`, which refuses both (`packages/quickgroup-common/header.zig:239-273`). An `#ifndef` include guard is allowed.
4. **Compile-time sizes.** Assert every divisibility and alignment invariant with `static_assert` (or `QS_STATIC_ASSERT`) at the top of the unit. A size that a template needs, such as the extents of a `metal::tensor` on a store path, must be a compile-time constant (for example `MatmulTileConfig.comptime_n` / `comptime_k`, emitted into `Binding::Tile`), never a `[[function_constant]]`. For floating-point min and max, use the helpers from `packages/qs_nonfinite/qs_nonfinite.h` (for example `qs_fmax_mlx_gt`), which the build splices into `qs_kernel.h` (`packages/quickgroup-common/nonfinite_splice.zig`).

## 4. Narrowed `<Node>__Ctx` and `QsChain` Unwrapping

- **Elementwise, loader, `k_fold`, epilogue and store hooks:** implement `static QS_DEVICE QS_FORCEINLINE OutType apply(InType x, const <Node>__Ctx& ctx)` (or `load` / `store`), so the hook touches only its narrowed context.
- **A core whose slot holds a `QsChain<Pro, Mid, Epi>`:** unwrap the slot type (`Binding::<slot>_t`, for example `weight_t` or `store_t`) with a small trait struct, as `qs_i8_gemv_unwrap_store` does in `packages/quickgroup-nax-int8/kernels/nax_int8_gemv_core.qkh.hpp`. Declare every operand in `graphs.zig`. Never read a buffer that the graph's node contracts do not list.

## 5. Exactness and Math-Mode Discipline in Hooks

- **Never use floating-point atomics.** Use integer or fixed-point accumulators, fixed-order tiled writes, or split-K with a deterministic merge.
- **Compile with the reference's math mode.** The four modes and their flags are in `packages/quicksilver-core/backend/math_mode.zig` (modes at lines 24-33, Metal flags at 159-173):
  - `.fast`: `-fmetal-math-mode=fast` with fast fp32 functions. NaN, Inf and clamp behavior can differ from the reference.
  - `.precise`: `-fmetal-math-mode=safe` with precise fp32 functions.
  - `.mlx_safe`: `-fmetal-math-mode=safe` with fast fp32 functions and FP contraction on.
  - `.mlx_stock`: `-fmetal-math-mode=safe` with precise fp32 functions and FP contraction on.
- **Write an FMA that the reference has as an explicit `metal::fma`**, so the rounding does not depend on contraction. See `kernel-port-numerics`.
- **Integer MMA split across K is exact.** `int8 x int8 -> int32` sums are exact in any order while no partial sum overflows. For one 256-wide group split into two halves (`mode::multiply` then `mode::multiply_accumulate`), the bound is `256 * 128 * 128 = 4,194,304`, far below `2^31`.
