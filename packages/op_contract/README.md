# op_contract

op_contract checks the tensors of a GPU operation before the operation runs. You declare once which types, shapes and memory layouts an operation accepts. A call that does not fit returns an error and never reaches the GPU.

## When to use it

Use it when you write the host code that starts a kernel. The kernel groups, quickllm, quickmlx and the Quicksilver runtime use it.

It does not know the `Tensor` type of the runtime. It works on plain facts about a tensor: type, shape, strides, buffer and offset.

## Install with qpk

op_contract has no release yet. Use a copy of this repository. The [package overview](../README.md#use-a-package-from-your-project) shows both build files in full.

## Example

```zig
// build.zig.zon, in .dependencies
.op_contract = .{ .path = "../quicksilver/packages/op_contract" },

// build.zig
const op_contract = b.dependency("op_contract", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("op_contract", op_contract.module("op_contract"));
```

For a complete contract, read `packages/quickgroup-ops-host/src/ops.zig`. The tests in `packages/quicksilver-core/op_contract_tests.zig` show what a contract refuses.

## Main types

All of them are in [root.zig](root.zig).

| Name | What it does |
| --- | --- |
| `OpContract` | The declaration of one operation: its arguments, and the kernels that each route may start. |
| `ArgContract` | The rules for one argument: role, rank, types, layout and alignment. |
| `ArgFacts` | The facts about one tensor that are checked. |
| `validate` | Checks the facts against the contract. The result carries the ticket that the encoder of the runtime asks for. |
| `DType` | The number types of tensor elements. |

## Two modules

Import `op_contract` ([public.zig](public.zig)). The module `op_contract_internal` also has functions that make a ticket without a check. Only the runtime and quickmlx may use it, and `zigcheck` enforces that in this repository.

## Test and dependents

Run `zig build test` in this folder.

op_contract needs no other package.
