# opdiff: which operation makes the text differ?

Use this when a model gives another text on Quicksilver than on stock MLX. `parity.py` checks the cases in its table.
`opdiff.py` finds the case that the table does not have yet.

You need two Python environments with the same `mlx-lm` and with numpy: one with stock MLX, one with the Quicksilver binding
(`bindings/mlx/build.sh`). The prompt is a text file.

```
<stock python> scripts/abi/opdiff.py run <model dir> prompt.txt stock.tsv
<ours python>  scripts/abi/opdiff.py run <model dir> prompt.txt ours.tsv
python3        scripts/abi/opdiff.py cmp stock.tsv ours.tsv
```

`cmp` lists each operation whose inputs have equal bits on both libraries and whose output has not. It exits with 0 only if
the two runs are equal in every recorded call. If the inputs differ and no recorded operation explains it, `cmp` says so:
the cause is then a function that the script does not record yet. Add it to the lists at the top.

Before you fix the operation, add a red row for it to `parity-cases.tsv`, and its entry to `parity-known-red.tsv`.

**What it does not show**

- After the first difference, later calls get other inputs and cannot be compared. `cmp` prints how many calls had equal
  inputs. Run it again after each fix.
- Only the mlx functions named at the top of the script are recorded, and calls made inside `mx.compile` functions count
  as one call.
- It runs plain mlx-lm. An application's own kernels and patches are not part of it.
- Every call is evaluated on its own, so it says nothing about speed.

The defaults (4,796 prompt tokens in chunks of 2,048, then 24 steps) reach a full chunk, a chunk with a filled cache and a
short last chunk. The kernel choice depends on these lengths. `--tokens`, `--chunk` and `--steps` change them.
