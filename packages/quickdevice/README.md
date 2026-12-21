# Quickdevice profile selection

Run from `packages/quickdevice` with an installed Quickdevice CLI.

```sh
quickdevice show --file src/fixtures/apple10.yaml --json
quickdevice check --file src/fixtures/apple10.yaml --json \
  --recipe ../../recipes/metal/default.yaml --recipe ../../recipes/metal/apple10.yaml \
  --recipe ../../recipes/metal/apple10-m5-ultra-512.yaml --recipe ../../recipes/rdna4/gfx1201.yaml
quickdevice probe --no-overlay --no-metal --json
```

A file supplied to `show` or `check` is a standalone planning input. It never inherits host capabilities. Before execution, check the chosen recipe again against the intended host. Quickdevice evaluates eligibility and never executes the recipe.

## Profile v1

Unversioned legacy declarations default to v1. Other explicit versions fail. JSON includes a provenance map. Scalar fields identify the winning source, feature, endpoint and tag arrays carry sources by index, and override sources use the same keys as the values. YAML is a portable declaration. Loading it again marks its values as declared.

Host observations can be enriched by Metal, catalog entries and derived values. `quickdevice` owns four byte-exact memory/page facts: `page_size` (from `hostPageSize()`), `total_memory_bytes` (Metal `hw.memsize`, Linux discrete DRM `mem_info_vram_total`, or KFD APU `/proc/meminfo` `MemTotal`), `max_buffer_bytes` (Metal `maxBufferLength`, else `total_memory_bytes`), and `recommended_working_set_bytes` (Metal `recommendedMaxWorkingSetSize`, else `derivedWorkingSet(total_memory_bytes)` = `total - total / 8`). `vram_gb` is derived from `total_memory_bytes` (identity only). User, project, environment and explicit overlays apply in that order. Later values replace earlier scalars and individual override keys, except capacity rules: `page_size` and `total_memory_bytes` are never overridden on a probed profile (differing `page_size` fails with `OverlayPageSizeMismatch`; a differing `total_memory_bytes`, a `vram_gb` disagreeing with `bytesToMemoryGb(total_memory_bytes)`, or any missing-fact fill fails with `OverlayCapacityElevation`); `max_buffer_bytes` and `recommended_working_set_bytes` may only be narrowed (keeping their probe origin, recording the narrowing origin in `narrowed_by`, and never filling a missing fact). Standalone declared profiles are marked `standalone = true`. Duplicate scalar or override keys within one document fail. Lists replace existing lists unless prefixed with `add_`. A project overlay (`./quickdevice.yaml`) may only narrow a probed profile (`remove_features`, `remove_endpoints`, a replacement list containing only already-probed entries, or strictly narrowing `max_buffer_bytes` / `recommended_working_set_bytes`) and set a display `name`; adding unprobed features or endpoints, changing identity or non-narrowing capacity fields (`chip`, `vendor`, `gpu_family`, `vram_gb`, `page_size`, `total_memory_bytes`, and so on), or otherwise elevating hardware claims fails with `UntrustedOverlayElevation`. Missing optional user and project files are skipped. An explicitly requested file must exist.

Unknown memory and core counts use zero. Unknown unified memory is omitted in YAML and null in JSON. Missing observations fail required predicates. Catalog defaults never supply configurable GPU capacities or NAX eligibility. The Apple NAX recipe requires Apple10, Metal 4 and both NAX features. The general Metal recipe remains eligible as a fallback.

## Decisions

Repeated `--recipe` arguments are sealed as one set. Each schema-2 recipe derives its identity from its path (`<backend>/<stem>[@variant]`, with no `recipe.name:` key) and may name its parent with `extends: <stem>` (or `<backend>/<stem>`). Any recipe with `extends:` requires every ancestor in its chain to be included in the same `--recipe` set (passing a lone inheriting recipe is refused with `MissingFallback`). Targets pin exact values of detected fields (`vendor`, `device_id`, `chip`, `gpu_family`, `memory_gb`, `gpu_cores`, `cpu_cores`, `shared_mem_kb`, `os`, `arch`, `endpoint`, `runtime_abi`, `driver_version`, `unified_memory`, plus all-present `required_features` and `required_tags`). There are no globs, ranges, priority numbers or scores. The active endpoint is `--endpoint`, else the profile's first listed endpoint. The matching recipes form one chain from root to winner; output is the chain (least specific first, winner marked selected) followed by deterministically sorted mismatches, byte-identical for every input order. JSON returns one object for a single recipe and an ordered array for several. Exit codes are 0 for a match, 2 for no match and 1 for invalid inputs or a seal conflict (missing fallback, cycle, child not repeating its parent's fields, or two off-chain entries that could accept the same device).

Use `runtime_abi` and `driver_version` for exact string equality. The runtime ABI must be supplied by a declaration. The macOS Metal version string is inferred from OS support. It does not identify a vendor driver build.

The Quickdevice workflow is a manual three-host native probe matrix (`workflow_dispatch`). It pins the same literal Zig 0.17.1 distribution SHA-256 hashes as the qpk release workflow; if the `QPK_ZIG_*_SHA256` repository variables are configured, they must match those hashes. Pull-request CI in `.github/workflows/ci.yml` runs the headless tests: the unit tests, `zig build quickdevice-test` and `test-selection.py`.
