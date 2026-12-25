# qwen4

This folder holds tests, not a package. They compare the kernels that [fusion](../fusion/README.md) builds with the kernels that the Qwen4 model uses today. A new kernel must give exactly the same bits. Two sampling cases are an exception: their results may differ by 0.0001, or by 0.01 percent for values above 1.

## When to use it

Run these tests when you change a kernel in [fusion](../fusion/README.md) or [nax_int8](../nax_int8/README.md) that is meant to replace a Qwen4 kernel. For all other changes, the normal GPU tests are enough.

## Commands

Run them in the repository root, on a Mac whose GPU has [NAX](../README.md#the-groups). On other Macs, the tests fail with `UnsupportedOperation`.

| Command | What it does |
| --- | --- |
| `zig build qwen4-fus-parity -Dprecompile-metal=false` | Runs both kernels on the same input and compares every bit. Some rows have no new kernel yet. They run the old kernel twice, so a pass says nothing about a new kernel. |
| `zig build qwen4-fus-bench -Dprecompile-metal=false -Dmicrobench=<path>` | Measures the time of both kernels. `<path>` is a copy of the repository `llm-test-infra`. `qwen4_microbench_pin` in `build.zig` names the commit and the files. |

`zig build test` runs only the parts that need no GPU.

## Files

| Path | What it holds |
| --- | --- |
| [src/rows.zig](src/rows.zig) | The list of comparisons. |
| [src/controls.zig](src/controls.zig) | Runs the kernels of the model. |
| `src/candidates_*.zig` | Run the new kernels. |
| [reference/](reference/) | Unchanged copies of the kernels of the model. `PROVENANCE.tsv` names the source and the hash of each file. |

## Errors and limits

- A failed comparison names the row and the first byte that differs.
- The test does not run some rows, mostly because they need a result from MLX. It lists them as `QWEN4_FUS_MISSING`.
- Do not edit the files in `reference/`. The test compares their hashes and fails.

It needs [fusion](../fusion/README.md), [nax_int8](../nax_int8/README.md) and the Quicksilver runtime. Nothing depends on it. [NOTICE](NOTICE) has the licenses of the copied files.
