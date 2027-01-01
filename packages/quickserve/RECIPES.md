# Recipes

A recipe is a YAML file with server settings for one kind of device. When [`qsrv`](README.md) starts, it finds out which GPU the computer has, picks the recipes that fit it, and uses their settings. So one engine package can run with a large context on a big machine and a small context on a small one, without command options.

An *engine* is a library that runs a model. An *engine package* is an engine that you install with `qpk`. A *weight pack* is a folder with the weights of a model.

A recipe holds settings only. It does not install anything, run scripts or change GPU kernels. Packages and builds belong to `quickpack.yaml` and [`qpk`](../quickpack/README.md).

## Write a recipe

You need the commands [`qsrv`](README.md#build-from-source) and [`qpk`](../quickpack/README.md#install). Make a project folder:

```sh
mkdir my-app && cd my-app
qpk init my-app
```

This creates `quickpack.yaml` in the folder. `qsrv` reads your recipes only if this file is there. Then save this as `recipes/metal/default.yaml`:

```yaml
recipe:
  schema: 2
target:
  os: macos
  arch: arm64
serve:
  context: 8192
  max_concurrent: 2
  defaults:
    temperature: 0.7
```

A recipe has these parts and no others:

| Part | What it holds |
| --- | --- |
| `recipe` | `schema: 2`, always. Optional: `extends` and `description`. If a future engine changes the value shape of an existing key (not just adding a new key), bump `recipe.schema` so older `qsrv` binaries recognize it as an unsupported schema and tell the user to upgrade `qsrv`. |
| `target` | The device that the recipe is for. |
| `serve` | The settings. Optional: a recipe without `serve` sets no values. |

Run `qsrv recipe show` in the project folder. It loads no model. It prints the recipes in use and where each value comes from. This is a part of the output:

```text
chain:
  - metal/default [project] (./recipes/metal/default.yaml): matched device
values:
  context: 0 -> 8192 from metal/default
  max_concurrent: 0 -> 2 from metal/default (0 = auto)
```

`chain` lists the recipes that apply, in order. The number before the arrow is the value without recipes.

This folder has no engine yet, so `qsrv` cannot serve a model from it. Until you add one, `chain` can also list recipes that are built into `qsrv`. To add an engine and weights, see [With a real model](README.md#with-a-real-model).

## File names

The path gives the recipe its name. Do not write a `name` in the file.

| File | Name |
| --- | --- |
| `recipes/metal/default.yaml` | `metal/default` |
| `recipes/metal/apple10.yaml` | `metal/apple10` |
| `recipes/metal/apple10@long.yaml` | `metal/apple10@long`, the variant `long` of `apple10` |

The folder is the backend, for example `metal` or `cuda`. Files outside a backend folder are skipped, and `qsrv recipe show` lists them.

## Choose the device: `target`

The recipe fits if every value in `target` is equal to the value of the computer, and every listed feature is present. There are no ranges, lists of alternatives or wildcards.

`gpu_family` is the generation of the GPU. For example, an M5 Max has `apple10`. `qsrv recipe show` prints yours in the line `device:`.

| Field | Example |
| --- | --- |
| `vendor` | `apple` |
| `os`, `arch` | `macos`, `arm64` |
| `gpu_family` | `apple10` |
| `chip` | `"Apple M5 Ultra"` |
| `memory_gb` | `512` |
| `gpu_cores`, `cpu_cores` | `80` |
| `unified_memory` | `true` |
| `required_features` | `[metal4, nax_int8]` |

Rare fields are `device_id`, `shared_mem_kb`, `runtime_abi`, `driver_version` and `required_tags`. A `target` can also have `endpoint`, the name of the backend. The backend folder already sets it, so leave it out.

`required_features` lists what the GPU must support. Leave it out unless a setting needs a feature.

To see all values and features of your computer, [build `quickdevice`](../quickdevice/README.md#commands) and run `quickdevice probe`. It prints the memory as `vram_gb`, which is the same field as `memory_gb`.

## Settings: `serve`

| Setting | What it does |
| --- | --- |
| `context` | The context length, in tokens. An engine with its own context length ignores this value. `qsrv` prints the length in use when it starts. |
| `max_concurrent` | How many requests run at the same time. |
| `memory_budget_mb` | The memory limit, in MiB. If the limit of the device is known, `qsrv` lowers a higher value to it. |
| `weight` | The name of a required weight pack, or an ordered list of candidate weight packs. `qsrv` loads the pack if you do not pass `--model`. With a list and no installed pack, `qsrv` offers the first pack whose declared size fits the memory budget in `quickplan`. |
| `tokenizer` | The name of a companion weight pack that holds the tokenizer and chat template (unset uses the model folder). Resolved with the same weight-pack rules as `weight`, offered to install together with the weight pack, and passed to the engine through `tokenizer_dir` in `options_json`. Set `tokenizer: ""` in a child recipe to clear an inherited value. |
| `engine_options` | Options of the engine itself. `qsrv recipe help` lists them. |
| `defaults` | Sampling values for requests that do not send their own: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty` and `repetition_penalty`. With a `temperature` below 0.01, `qsrv`'s own sampler always takes the most likely token. |

`qsrv` refuses every other key. The host, the port, the API key and the engine are not recipe settings. Pass them as command options.

A value that starts with `./` or `../` in `engine_options` is a path relative to the recipe file. The path must exist.

## Build on another recipe: `extends`

A recipe for one device can extend a more general one. It then contains only the settings that differ. For example, save this as `recipes/metal/apple10.yaml` in your project:

```yaml
recipe:
  schema: 2
  extends: default
target:
  os: macos
  arch: arm64
  gpu_family: apple10
serve:
  context: 32768
```

On a computer with an `apple10` GPU, `context` is now 32768, and `max_concurrent` is still 2, from your `metal/default`.

These rules apply:

- A recipe extends one other recipe. That recipe can extend another one.
- `target` must repeat every value of the recipe that it extends.
- If two recipes can fit the same device, one must extend the other. Variants, in the next section, are the exception.

In `extends`, `default` means the recipe in the same backend folder. The full name `metal/default` also works.

The settings of the general recipe apply first. The more specific recipe then replaces only the settings that it contains. In `engine_options` and `defaults`, it replaces only the names that it contains.

## Offer a choice: variants

`extends` is for different devices. A variant is a second recipe for the same device, for example with a longer context. Put `@` and a name at the end of the file name. For example, save this as `recipes/metal/apple10@long.yaml` in your project:

```yaml
recipe:
  schema: 2
  extends: apple10
target:
  os: macos
  arch: arm64
  gpu_family: apple10
serve:
  context: 131072
  max_concurrent: 1
```

`qsrv --variant long` uses it. `qsrv` never picks a variant by itself.

A variant uses its own settings and those of its `extends` chain: here `metal/apple10@long`, `metal/apple10` and `metal/default`. Suppose that you also have `metal/m5-ultra`, which extends `apple10`. `--variant long` does not use its settings. To use them, add `metal/m5-ultra@long`, which extends `m5-ultra`.

## Which recipe is used

`qsrv` uses the recipes of the engine package and those of your project. If both have a recipe with the same name, yours replaces the other one completely. The settings of the two files are not merged. To change one setting and keep the rest, run `qsrv recipe show`. The last recipe in `chain` is the most specific one, and its path is in parentheses. Copy that file to `recipes/<backend>/` in your project, with the same file name. Then change the copy, but keep its `target`: it must repeat every value of the recipe that it extends.

Then `qsrv` picks the most specific recipe that fits: the one at the end of the longest `extends` chain. It does not matter where the recipe comes from. For example, `metal/apple10` from the engine package wins over `metal/default` from your project.

If a recipe fits this computer, `qsrv` takes it without asking and names it on the start line (along with `--recipe <name>`, `qsrv recipe show`, and any `--variant` options). Only if no recipe fits and there is more than one recipe does `qsrv` show a list on a terminal; pressing Enter then picks none. In a script, `qsrv` never asks.

`qsrv` also has a few recipes built in. It uses them only if there is no engine. They choose the device only and set no `serve` values. Do not extend them: your recipe then fails with `MissingFallback` when you add an engine.

| To do this | Use |
| --- | --- |
| Pick a variant | `--variant long` |
| Pick a recipe by name, even if it is for another device | `--recipe metal/default`, or the environment variable `QSRV_RECIPE` |

`--recipe` also applies the recipes that the named recipe extends. The name can be a variant, for example `--recipe metal/apple10@long`. You cannot use `--variant` and `--recipe` together. `--recipe` still refuses a recipe that needs `metal4`, `nax_int8` or `nax_bf16` if the computer does not report that feature.

## Change one value for one start

A command option replaces the value from a recipe. `--engine-options` and `--defaults` replace only the names that you give:

| Setting | Option |
| --- | --- |
| `context` | `--context 4096` |
| `max_concurrent` | `--max-concurrent 1` |
| `memory_budget_mb` | `--memory-budget-mb 65536`, or the environment variable `QSRV_MEMORY_BUDGET_MB` |
| `engine_options` | `--engine-options '{"name":value}'` |
| `defaults` | `--defaults '{"temperature":0}'` |

To see the result, add the same options to `qsrv recipe show`. For the memory limit, the option wins over the environment variable, and that wins over the recipe. On the command line, `--max-concurrent 0` means auto (as many as memory allows) and replaces the recipe value; `--context 0` and `--memory-budget-mb 0` are refused. In a recipe file, `0` still means "not set" so a child recipe does not clear its parent.

## Put recipes in an engine package

Put them in `recipes/<backend>/` next to the `quickpack.yaml` of the engine. Users then get them with the package. `qsrv` finds them if the engine is installed as a package, or if you start `qsrv` in the engine's own folder. With `--engine <path to a library>`, it does not look next to that library.

To give a variant its own weights, name the weight pack in `serve.weight`. [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md) shows how to declare weight packs and engine options.

## Errors

`qsrv` checks every recipe when it starts, also those for other devices. Most errors name the file or the recipe. An error in `serve` names only the key, so check all your files.

| Error | What to do |
| --- | --- |
| `ignoring ./recipes (no quickpack.yaml in .)` | This is a warning: `qsrv` continues without your recipes. Start `qsrv` in your project folder, or run `qpk init <name>` there. |
| `UnknownRootKey` | Keep only `recipe`, `target` and `serve` at the top level. If the recipe came from an engine package, update `qsrv` (`qpk update -g qsrv`). |
| `UnexpectedRecipeName` | Remove `name`. The file name is the name. |
| `MissingRecipeSchema` | Add `schema: 2` under `recipe`. |
| `MissingTargetSection` | Add `target`. Write one field per line, not `{…}`. |
| `UnknownPredicateKey`, `RangeNotAllowed` | Use only the fields in [Choose the device](#choose-the-device-target), with exact values. |
| `FolderEndpointMismatch` | `endpoint` differs from the backend folder. Remove `endpoint`. |
| `UnknownServeKey` | Remove the key (see [Settings](#settings-serve)), or update `qsrv` (`qpk update -g qsrv`) if the recipe came from a newer engine package. |
| `MissingFallback` | The recipe in `extends` does not exist. Correct the name. |
| `RelativePathMissing` | A file named in `engine_options` does not exist. The path starts at the folder of the recipe. |
| `ChildViolatesParent` | `target` does not repeat a value of the recipe in `extends`. The message names the field. This also happens if you replace a general recipe and add a value to its `target`. |
| `AmbiguousOffChain` | Two recipes fit the same device. Let one extend the other. |
| `VariantNotFound` | The message lists the variants for this device. |
| `RecipeNotFound` | Correct the name. See [File names](#file-names). |

`quickdevice check --recipe recipes` also tells which recipes in your folder fit a computer. The [quickdevice README](../quickdevice/README.md#commands) explains it.
