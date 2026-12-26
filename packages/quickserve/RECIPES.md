# Recipes

A recipe is a YAML file with server settings for one kind of device. When [`qsrv`](README.md) starts, it finds out which GPU the computer has, picks the recipes that fit it, and uses their settings. So one engine package can run with a large context on a big machine and a small context on a small one, without command options.

A recipe holds settings only. It does not install anything, run scripts or change GPU kernels. Packages and builds belong to `quickpack.yaml` and [`qpk`](../quickpack/README.md).

## Write a recipe

Make a folder with a `quickpack.yaml`. `qsrv` reads your recipes only if this file is there. `qpk init my-app` creates it. Then save this as `recipes/metal/default.yaml`:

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

A recipe has these three parts and no others:

| Part | What it holds |
| --- | --- |
| `recipe` | `schema: 2`, always. Optional: `extends` and `description`. |
| `target` | The device that the recipe is for. |
| `serve` | The settings. |

Run `qsrv recipe show` in the project folder. It loads no model. It prints the recipes in use and where each value comes from. This is a part of the output on an Apple M5 Max:

```text
chain:
  - metal/default [project] (./recipes/metal/default.yaml): matched device
  - metal/apple10 [package] (recipes/metal/apple10.yaml): matched device
values:
  context: 0 -> 8192 from metal/default
  max_concurrent: 0 -> 2 from metal/default
```

`chain` lists the recipes that apply, in order. The second one is built into `qsrv` and sets nothing here. The number before the arrow is the value without recipes.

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

Rare fields are `device_id`, `shared_mem_kb`, `runtime_abi`, `driver_version` and `required_tags`. The backend folder already sets `endpoint`, so you can leave it out.

`quickdevice probe` prints the values of your computer. It prints the memory as `vram_gb`, which is the same field as `memory_gb`.

## Settings: `serve`

| Setting | What it does |
| --- | --- |
| `context` | The context length to ask the engine for, in tokens. |
| `max_concurrent` | How many requests run at the same time. |
| `memory_budget_mb` | The memory limit, in MiB. `qsrv` lowers it to the limit of the device. |
| `weight` | The name of the weight pack to load. |
| `engine_options` | Options of the engine itself. `qsrv recipe help` lists them. |
| `defaults` | Sampling values for requests that do not send their own: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty` and `repetition_penalty`. |

`qsrv` refuses every other key. The host, the port, the API key, the model and the engine are not recipe settings. Pass them as command options.

A value that starts with `./` or `../` in `engine_options` is a path relative to the recipe file. The path must exist.

## Build on another recipe: `extends`

A recipe for one device can extend a more general one. It then contains only the settings that differ. This is `recipes/metal/apple10.yaml`:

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

On a computer with an `apple10` GPU, `context` is now 32768, and `max_concurrent` is still 2, from `metal/default`.

Three rules apply:

- A recipe extends one other recipe. That recipe can extend another one.
- `target` must repeat every value of the recipe that it extends.
- If two recipes fit the same device, one must extend the other.

The settings of the general recipe apply first, and the more specific recipe replaces them. In `engine_options`, it replaces only the options that it names.

## Offer a choice: variants

A variant is a second recipe for the same device, for example with a longer context. Put `@` and a name at the end of the file name. This is `recipes/metal/apple10@long.yaml`:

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

`qsrv --variant long` uses it. `qsrv` never picks a variant by itself. On a terminal, it offers the choice.

A variant uses only the recipes in its own `extends` line. Here, it does not use a recipe for one specific `apple10` chip. If that recipe has other settings that you need, add a variant of it too.

## Which recipe is used

`qsrv` collects recipes from three places:

1. The recipes that are built into `qsrv`.
2. The folder `recipes/` of the engine package.
3. The folder `recipes/` of your project.

If your project has a recipe with the same name as one from the first two places, yours replaces it completely. The settings of the two files are not merged.

Then `qsrv` picks the most specific recipe that fits, together with the recipes that it extends. On a terminal, it shows a list if there is more than one choice, with the compatible recipes first. In a script, it does not ask.

| To do this | Use |
| --- | --- |
| Pick a variant | `--variant long` |
| Pick a recipe by name, even if it is for another device | `--recipe metal/default`, or the environment variable `QSRV_RECIPE` |

You cannot use `--variant` and `--recipe` together. `--recipe` still refuses a recipe that needs `metal4`, `nax_int8` or `nax_bf16` if the computer does not report that feature.

## Change one value for one start

A command option replaces the value from a recipe:

| Setting | Option |
| --- | --- |
| `context` | `--context 4096` |
| `max_concurrent` | `--max-concurrent 1` |
| `memory_budget_mb` | `--memory-budget-mb 65536`, or the environment variable `QSRV_MEMORY_BUDGET_MB` |
| `engine_options` | `--engine-options '{"name":value}'` |
| `defaults` | `--defaults '{"temperature":0}'` |

To see the result, add the same options to `qsrv recipe show`. For the memory limit, the option wins over the environment variable, and that wins over the recipe. The value 0 means "not set".

## Put recipes in an engine package

Put them in `recipes/<backend>/` next to the `quickpack.yaml` of the engine. Users then get them with the package. `qsrv` finds them if you start it in the engine's own project, or if the engine is installed as a package. With `--engine <path to a library>`, it does not.

To give a variant its own weights, name the weight pack in `serve.weight`. [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md) shows how to declare weight packs and engine options.

## Errors

`qsrv` checks every recipe when it starts, also those for other devices. An error names the file or the recipe.

| Error | What to do |
| --- | --- |
| `ignoring ./recipes (no quickpack.yaml in .)` | Start `qsrv` in your project folder, or run `qpk init <name>` there. |
| `UnknownRootKey` | Keep only `recipe`, `target` and `serve` at the top level. |
| `UnexpectedRecipeName` | Remove `name`. The file name is the name. |
| `MissingRecipeSchema` | Add `schema: 2` under `recipe`. |
| `MissingTargetSection` | Add `target`. Write one field per line, not `{…}`. |
| `UnknownPredicateKey`, `RangeNotAllowed` | Use only the fields in [Choose the device](#choose-the-device-target), with exact values. |
| `FolderEndpointMismatch` | `endpoint` differs from the backend folder. Remove `endpoint`. |
| `UnknownServeKey` | Remove the key. See [Settings](#settings-serve). |
| `MissingFallback` | The recipe in `extends` does not exist. Correct the name. |
| `ChildViolatesParent` | `target` does not repeat a value of the recipe in `extends`. The message names the field. |
| `AmbiguousOffChain` | Two recipes fit the same device. Let one extend the other. |
| `VariantNotFound` | The message lists the variants for this device. |
| `RecipeNotFound` | `qsrv recipe show` lists the names. |

`quickdevice check --recipe recipes` also tells which recipes fit a computer. The [quickdevice README](../quickdevice/README.md#commands) explains it.
