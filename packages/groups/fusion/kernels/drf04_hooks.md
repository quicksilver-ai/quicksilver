# drf04_hooks

This file holds three hook structs used with `MapCore` in the fusion group. `SplitGateUpSwigluLoader` computes SiLU(gate) * up from a split BF16 gate/up tensor. `StoreBf16HwElem` converts an FP32 value to BF16 and writes it to `act`. `TransposedAttnGateLoader` reads attention output and a gate projection slice and returns `attn_out * sigmoid(q_proj)`.

## Graph

One real graph, `graph_drf04_swiglu` (`packages/groups/fusion/src/graphs.zig`): `MapCore` with `.in = SplitGateUpSwigluLoader` and `.store = StoreBf16HwElem`.

```mermaid
flowchart LR
  gu["gu buffer<br/>bf16, 2 * inter<br/>per token"] --> in["in slot<br/>SplitGateUpSwigluLoader"]
  inter["inter<br/>u32 (6144)"] --> in
  in --> core["MapCore<br/>run"]
  total["total_elems<br/>u32"] --> core
  core --> store["store slot<br/>StoreBf16HwElem"]
  store --> act["act buffer<br/>bf16"]
```

`TransposedAttnGateLoader` is the first node of the `in` slot of `graph_epi01_attn_gate_mul_rot`, followed by `SplitmixSignHook` (in `fwht256_core.qkh.hpp`), on the `Fwht256Core` core. That graph uses `StoreBf16RowElem`, not `StoreBf16HwElem`.

```mermaid
flowchart LR
  a["attn_out buffer<br/>bf16"] --> tr["TransposedAttnGateLoader<br/>(EPI-01 in slot)"]
  q["q_proj buffer<br/>bf16"] --> tr
  qs["q_stride<br/>u32"] --> tr
  tr --> core["Fwht256Core"]
  core --> st["StoreBf16RowElem"]
  st --> xr["x_rot buffer<br/>bf16"]
```

## Inputs and outputs

| Graph | Buffer / scalar | Type | Shape | Layout |
|---|---|---|---|---|
| DRF-04 | `gu` | bf16 | `total_elems * 2`, with `inter = 6144` per token | token `t`: gate at `t * 2 * inter + c`, up at `t * 2 * inter + inter + c` |
| DRF-04 | `act` | bf16 | `total_elems` = tokens * `inter` | `act[col_idx]` |
| DRF-04 | `total_elems`, `inter` | u32 scalar | | `total_elems = tokens * inter` |
| EPI-01 | `attn_out` | bf16 | `h * m_rows * 256` | `[h][m][k]` |
| EPI-01 | `q_proj` | bf16 | `m_rows * q_stride` | gate slice at `m * q_stride + h * 512 + 256 + k` |
| EPI-01 | `x_rot` | bf16 | `m_rows * h_count * 256` | written by `StoreBf16RowElem` |
| EPI-01 | `q_stride` | u32 scalar | | |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` (DRF-04) | a `source_loader` bf16 -> f32 returning one FP32 value per element; reads `col_idx` and the `inter` scalar | `packages/groups/fusion/src/graphs.zig`: `node_split_gate_up_swiglu`, `PR1B_IN_SLOT_BF16` |
| `store` (DRF-04) | a `hook_epilogue` f32 -> bf16 writing `act[col_idx]` | `packages/groups/fusion/src/graphs.zig`: `node_store_bf16_hw_elem`, `PR1B_STORE_SLOT_BF16` |
| `in` (EPI-01) | a chain starting with a bf16 -> f32 loader that needs `row_idx`, `col_idx`, `k_idx`, `head_idx`, `q_stride`, then prologue hooks | `packages/groups/fusion/src/graphs.zig`: `node_transposed_attn_gate_loader`, `node_splitmix_sign_hook`, `graph_epi01_attn_gate_mul_rot` |

## Dispatch

- DRF-04 (`graph_drf04_swiglu`): grid `((total + 255) / 256, 1, 1)`, threadgroup `(256, 1, 1)`, attributes `QS_METAL_ATTRS`, no threadgroup memory. One thread computes one output element. Dispatched by `launchDrf04` in `packages/groups/qwen4/src/candidates_pr1b.zig`. Before the launch, the runtime check `validateDrf04Shape` returns `error.InvalidShape` if `b_len <= 0 or inter != 6144`, or if `b_len * inter` overflows u32 (`@mulWithOverflow`).
- EPI-01 (`graph_epi01_attn_gate_mul_rot`): grid `(h_count, m_rows, 1)`, threadgroup `(32, 1, 1)`, no threadgroup memory. Dispatched by `launchEpi01` in the same file. The runtime check `validateEpi01Shape` returns `error.InvalidShape` if `h_count <= 0 or m_rows <= 0 or q_stride <= 0`.
- Both graphs are `METAL_ONLY_BACKEND` and tagged `qwen4` in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL` (`packages/groups/fusion/src/graphs.zig`).

## Exactness

- Compile mode: `qwen4` tag, so `mlx_safe` (`MTLMathModeSafe` with fast FP32 functions and contraction on). A `comptime` block in `candidates_pr1b.zig` raises `@compileError` if the generated `drf04_swiglu_metal_math_mode` or `epi01_attn_gate_mul_rot_metal_math_mode` is not `.mlx_safe`.
- DRF-04 uses `qs_swiglu_turbonax(g, u) = (g / (1 + exp(-g))) * u`; inputs are converted BF16 -> FP32 exactly, the result is rounded to BF16 with round-to-nearest-even (`qs_bf16_from_f32_hw`). The GPU test checks within 1 BF16 ULP of the FP32 formula.
- EPI-01 returns `a * qs_sigmoid_turbonax(g)` with `qs_sigmoid_turbonax(x) = 1 / (1 + exp(-x))`, before the FWHT stage in `Fwht256Core`.

## Tests

- `src/gpu_tests/fusion.zig`: `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)`.
- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: DRF-04 q4dflash2Swiglu`, `qwen4_fus: EPI-01 attnGateMulRot` (bit-exact against the bespoke controls).

## Limits

- `SplitGateUpSwigluLoader` hard-codes `kStaticInter = 6144u` (`inter` is read from the parameter only when `kStaticInter == 0u`). `validateDrf04Shape` refuses any other `inter` at runtime. The loader divides `col_idx` by 6144 to find the token `t`, so callers with another interleave width cannot use this loader.
- `TransposedAttnGateLoader` uses constant offsets: `(h * m_rows + m) * 256ull + col_idx` for `attn_out` and `m * q_stride + h * 512ull + 256ull + col_idx` for `q_proj`. No check refuses other head widths; the hook simply reads the wrong elements.
- `StoreBf16HwElem` writes `act[col_idx]` only. The only tail guard is the runtime check in `MapCore::run`: `if (idx >= p.qs__op_total_elems) return;` before the store.
