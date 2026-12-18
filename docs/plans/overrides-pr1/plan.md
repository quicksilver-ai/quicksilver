# Declarative Capability Overrides — implementation & test plan

Date: 2026-12-17.
Specs: override design rev 2.1 (D1–D6 approved), yaml-class design rev 2.1 + rev 2.2 note, page-size design rev 4.1 §2 + Appendix E.
Baseline read: `origin/main` `c2eed52`; `origin/feat/q1-quickdevice-capabilities` (#321 head, ABI v2); PR #333.
Status: handover draft. Overrides PR 1–3 are owned by the lane Q implementor after the 2026-12-17 reconfiguration; this file is the plan input.
Sequencing: #321 and YAML PR 1 (`qsyaml`) land first; then Overrides PR 1, then Overrides PR 2 (#333 merged before it), then YAML PR 2, then Overrides PR 3.

## Locked answers (2026-12-17)

- **Q1:** qpk links quickdevice via in-process Zig module import (`qpk_mod.addImport("quickdevice", qdev_mod)`, same as #333); keep Slice A `export_c_abi = false` separation so `qpk` exports no `qs_device_*` symbols.
- **Q2:** PR 2 uses `quickdevice.devmatch` for both `quickdevice check` and `qpk`, deleting the remaining qpk profile reader and `QPK_*` inputs (#296 D62–D65).
- **Q5:** remove `--file` immediately in PR 1 with an error naming `--profile`; move `packages/quickdevice/test-selection.py` migration into PR 1 (not PR 2).
- **Q6:** add `qs_device_probe_ex(uint32_t flags, const char* narrow_path)` and keep `qs_device_probe(uint32_t flags)` delegating with `narrow_path = NULL`; through `cabi_error.Slot`; declare in `include/quickdevice.h`; add its per-export last-error test so `quickdevice-cabi-audit` passes.
- **CI safety check:** grepped `origin/main` scripts, `.github/`, docs on `2026-12-17` (and the #321 tree): **no script exercised by PR 1 CI sets `QUICKDEVICE_FILE`**. Exact hits:
  - `.github/workflows/quickdevice.yml:52` -> `probe --no-metal --no-overlay --json` (migrates to `--no-narrow` in PR 1).
  - `scripts/install-qpk.sh:453`, `scripts/package-qpk.sh:37`, `scripts/test-qpk-acceptance.sh:97` -> `probe ... --no-overlay` (migrate in PR 1).
  - `packages/quickdevice/README.md:10` -> `--no-overlay` (migrate in PR 1).
  - `README.md:48,58`, `docs/ARCHITECTURE.md:174,187`, `packages/quickdevice/include/quickdevice.h:30,93,96,99`, `packages/quickdevice/src/main.zig` usage/comments -> docs/CLI text (`quickdevice.yaml`, `QS_DEVICE_PROBE_NO_OVERLAY`); PR 1 updates the flag/ABI text it touches, PR 2 updates the README/ARCHITECTURE prose.
  - `scripts/test-rtx-3090.sh:22,44` writes `quickdevice.yaml` and passes `--device "$tmp/quickdevice.yaml"` to `qpk run` (qpk path, PR 2 migration; not PR 1 CI).
  - `scripts/test-qpk-device-profile.sh` sets no `QUICKDEVICE_FILE`; it uses `--device` (qpk, PR 2) and `device: ... overrides:` profile shapes.
  - `packages/quickpack/skills/quickpack/SKILL.md:110,118-121,125` mentions `--device`, `QPK_DEVICE`, `quickdevice.yaml` (PR 2 docs).
  - `scripts/test-qpk-acceptance.sh:97` is the only CI-script `--no-overlay` besides workflows; PR 1 migrates it so no PR 1 CI step hits the refused `QUICKDEVICE_FILE` or removed `--no-overlay`.
- **Feature vocabulary note:** #321 `probe.zig` already carries `FEAT_AMD_RDNA35` (`rdna35`, `wmma_bf16`, `bf16`, `fp16`, `int8`, `wave32`, `flash_attn`) and `FEAT_NVIDIA_AMPERE` (`bf16`, `fp16`, `int8`, `tensor_cores`, `flash_attn`); the comptime `FeatureVocabulary` derives from `probe.CATALOG` entries' `.features` (deduped) plus the probe constants, so `rdna35`/`ampere` features are included automatically and cannot drift.

---

## 0. One-paragraph shape

PR 1 makes quickdevice own **two** declarative inputs: a whole planning profile (`--profile P`) and a **narrowing constraint** (`QUICKDEVICE_NARROW` env or `--narrow N`) that can only lower a probed base. One effective-value function (`effective*`) backs every reader (matcher, runtime gates, C ABI, YAML/JSON/CLI). PR 2 deletes qpk's duplicate reader (`ingestDeviceMap`, `parseDeviceProfileYaml`, `detectHostProbe*`, all `QPK_*` device vars) and makes qpk consume quickdevice's profile/narrowing, adds `--profile` to planning commands only, `run --dry-run --json`, endpoint rule, env refusal, and the lock fingerprint fix. PR 3 adds a checked-in profile/narrowing corpus and a CI parity check.

---

## 1. PR 1 — `packages/quickdevice` + `--no-overlay` call sites

### 1.1 `qsyaml` dependency

Needed API surface from `packages/qsyaml/src/qsyaml.zig` (yaml design §1, §2, §4):
- `parse(gpa, bytes, limits) !Node` with `limits = .{ .max_bytes = <cap> }` and depth 32 enforced inside `parse`.
- `Node = union(enum) { map: Map, list: []Node, scalar: Scalar, null }`, `Map` ordered unique keys, `Scalar{ text, style, line, col }`.
- `Map.expectOnly(keys)` (closed set; names the offending key).
- Three-state getters (N1): `getString`/`getOptionalString`/`getNullableString`, integers (`u8/u16/u32/u64`), bool, list-of-string, list-of-map, sub-map; each refuses typed plain scalars in string fields (§4) and names key + line + col.
- `writeScalar(w, s)` for round-trip serialization.
- Building: quickdevice build references `b.path("../qsyaml/src/qsyaml.zig")`; root `build.zig` adds the same path to `qdev_mod` imports (`build.zig:205`) and to `quickdevice-test`/`quickdevice-unit-test`.
- `qsyaml` is not in main yet. PR 1 cannot start until YAML PR 1 merges.

### 1.2 `profile.zig` — one feature vocabulary + dependency closure

- Add `pub const FeatureVocabulary = [_][]const u8{ ... }` covering every name the catalog lists plus what probes add: `metal4`, `nax_int8`, `nax_bf16`, `bf16`, `fp16`, `int8`, `simdgroup_matrix`, `flash_attn`, `rdna4`, `wmma_bf16`, `wmma_fp8`, `fp8`, `wave32`, `wave64`, `mfma`, `fp4`, `tma`, `tensor_cores`. Derive it at comptime from `probe.CATALOG` entries' `.features` + constant names (single source, no copy). `profile.zig` is the owner.
- Add `FeatureDeps`: `metal4` -> removes `nax_bf16`, `nax_int8` and endpoint `metal4`; `nax_*` -> requires `metal4`; `wave64`/`wave32`/`rdna4` etc. no deps for now. Load-time validation: a narrowing `remove_features` name outside `FeatureVocabulary` is refused naming the feature.
- `removeWithDependencies(removed_set) -> effective feature/endpoint predicate`: removing `metal4` removes `nax_bf16`, `nax_int8`, endpoint `metal4`; removing `nax_bf16` only removes `nax_bf16`.
- Move `effectivePageSize` off `std.heap.pageSize()` fallback (page-size design rev 4.1 Appendix E `page-size-query` rule forbids `std.heap.pageSize` outside quickdevice; inside quickdevice it is still allowed, but the fallback should not hide a missing probed page: host probe sets it; declared profile supplies the field; `effectivePageSize` returns `0`/error when unknown, fail-closed per D5). Keep `parseJoinKey` as the single join-key reader; add `formatJoinKey` (if not already added by Slice A) as the single formatter.

### 1.3 Planning-profile decoder (on `qsyaml`)

New file `packages/quickdevice/src/profile_yaml.zig` (owner: quickdevice):
- `pub const PlanningProfile = DeviceProfile;` decoded from YAML with `schema_version: 1`.
- `pub const planning_profile_max_bytes: usize` (e.g. 256 KiB).
- `parsePlanningProfile(allocator, bytes) !DeviceProfile` returns error that carries key name, line, col:
  - Accepted top-level keys **exactly** (rev 2.1 §1): `schema_version`, `name`, `device_id`, `chip`, `vendor`, `arch`, `os`, `os_version`, `gpu_family`, `gpu_arch`, `sku_tier`, `is_virtual`, `endpoints`, `features`, `unified_memory`, `driver_version`, `cpu_cores`, `gpu_cores`, `vram_gb`, `memory_bandwidth_gbs`, `shared_mem_kb`, `shared_mem_per_block_bytes`, `max_threads_per_group`, `max_buffer_bytes`, `recommended_working_set_bytes`, `wave_size`, `page_size`, `api_version`, `compute_capability_major`, `compute_capability_minor`, `compile_target`, `device_join_key`, plus `total_memory_bytes` (Slice A fact).
  - Refused with key name: `tags`, `runtime_abi`, `overrides`, old overlay keys `add_*`/`remove_*`, `capabilities`, any narrowing key (`remove_features`, `schema`), any unknown key. Also refuses typed plain strings per yaml §4 (`chip: 7900` must be quoted).
  - `features` is a list of strings only (refuses list-of-map `- metal4: true`, P16); no `features` map form. `endpoints` list of strings.
  - Every field gets origin `.declared`; `source = .declared`; `standalone_declared_load` semantics from #321 (`beginStandaloneDeclared`/`finishStandaloneDeclared`): `hasObservedFeature` false, `validateDeclaredHardwareFeatures` for `metal4`/`nax_*` consistency. No host probe runs.
  - `schema_version != 1` -> refuse naming version and saying upgrade quickdevice (D3).
  - Round-trip: `quickdevice init` output (and `quickdevice show --yaml`) parses through `parsePlanningProfile` with the same field values (uses `writeScalar` for quoting).
  - Closes YAML FAIL rows P07–P10, P15, P16, P20: `endpoint:` unknown -> refused naming key; `model:`, `memory_gib:`, `gpu:`/`extra:` unknown -> refused naming key; nested `overrides:` -> refused as unknown/forbidden.
- Wire `quickdevice show --profile P` / `check --profile P` to this decoder; PR 1 replaces `--file` with `--profile P` (old `--file` fails naming `--profile`; migrate `test-selection.py:6,24,36`).
- `qs_device_load_yaml`/`qs_device_load_file`: validate through `parsePlanningProfile` (one schema owner). Remove the old scanner in `yaml.zig` (`parseProfileYaml`, `parseOverlayYaml`, `mergeDeclared*`, `mergeFrom`, `ProfileOverlay`) — after the narrow file and `--profile` are in place, so there is one decoder per file type (yaml design §5). Keep `serializeYaml`/`toJson` (output writers).

### 1.4 Narrowing file decoder + storage

New file `packages/quickdevice/src/narrow.zig`:
- `pub const Narrowing = struct { remove_features: []const []const u8 = &.{}, endpoint: ?[]const u8 = null, recommended_working_set_bytes: ?u64 = null, max_buffer_bytes: ?u64 = null }`.
- `parseNarrowing(allocator, bytes) !Narrowing`, `narrow_max_bytes: usize` cap:
  - `qsyaml.parse` then `expectOnly(&.{ "schema", "remove_features", "endpoint", "recommended_working_set_bytes", "max_buffer_bytes" })`.
  - `schema` required integer, only `1` accepted; higher/lower refused ("upgrade quickdevice").
  - `remove_features`: list of strings; each must be in `FeatureVocabulary` (else refuse naming the feature).
  - `endpoint`: string.
  - Limits: non-negative integers (`u64`), no sign/leading zero per yaml §4.
  - Unknown key refused naming the key (e.g. `add_features`, `max_memory_gib`, anything that would widen).
- **Storage as constraint:** add to `DeviceProfile` (or a sidecar `NarrowState` carried on the profile):
  - `base_*` already holds the probed base values in `DeviceProfile` (`max_buffer_bytes`, `recommended_working_set_bytes`) and `features`/`endpoints` lists plus origins; keep the probed base untouched in those fields.
  - Add fields: `narrow_removed_features: []const []const u8`, `narrow_endpoint: ?[]const u8`, `narrow_max_buffer_bytes: ?u64`, `narrow_recommended_working_set_bytes: ?u64`, with `provenance` or a dedicated `narrow_source: Origin` so JSON/YAML output can show it.
  - Validation at apply: `remove_features`, `endpoint`, limits are checked against base at apply time: `endpoint` must be in the **narrowed** endpoint set after removal + dependencies; `recommended_working_set_bytes`/`max_buffer_bytes` must be `<= base` and base must be known (`> 0`); unknown base -> refuse ("narrowing never fills a missing fact"). A limit above base -> refuse naming the key and base value.
- **One effective-value function** (rev 2.1 §2):
  - `fn effectiveFeatures(allocator, p) ![]const []const u8` -> base features minus removed minus dependents of removed.
  - `fn effectiveEndpoints(...)` -> base endpoints minus removed (incl. `metal4` when `metal4` removed) minus dependents.
  - `fn effectiveMaxBufferBytes(p) u64` -> `if (narrow) |n| min(base, n) else base` (0 = unknown stays unknown).
  - `fn effectiveRecommendedWorkingSetBytes(p) u64` -> same.
  - `fn effectiveEndpoint(p) ?[]const u8` -> `narrow_endpoint orelse first(effectiveEndpoints)` (devmatch rev 3 "first in set").
  - Every reader switches to these: `hasFeature`, `hasEndpoint`, `hasObservedFeature`, `supportsNaxObserved`, `matcher` (`matcher.zig` matching reads effective lists/limits), the JSON/YAML writers (`toJson`, `serializeYaml`), `qs_device_has_feature`, `qs_device_has_endpoint`, `qs_device_has_observed_feature`, `qs_device_get_capabilities`, `qs_device_get_summary` (where it reports limits/endpoints), CLI `show`/`check`, and the Slice B registry join (which reads `effective*`).
  - Required test from spec: with `no-nax` narrowing, `qs_device_has_observed_feature("nax_bf16") == 0`; `qs_device_has_feature("metal4") == 0`; `qs_device_has_endpoint("metal4") == 0`; effective WS/max buffer never exceed base.
- **Composition** (`QUICKDEVICE_NARROW` then `--narrow`):
  - `ProbeOptions.narrow_path: ?[]const u8` (CLI `--narrow N`); env `QUICKDEVICE_NARROW` read inside `probeHost` unless `options.no_narrow` (flag / `QS_DEVICE_PROBE_NO_NARROW`).
  - Apply env narrowing to host base, then explicit flag narrowing: removals union; limits `min`; two different `endpoint:` pins -> refuse (`NarrowConflict`); same pin allowed. A pin in env narrowing + different pin in flag -> refuse.
  - Planning profile + `--narrow N`: `--profile P --narrow N` applies narrowing over the declared profile base (its values are the base; narrowing may only lower).
  - `applyProbeReport` (plugin join, #321 `c_abi.zig:277`): conflict checks compare against **base** (`profile.max_buffer_bytes`, `recommended_working_set_bytes` etc.), not effective; a plugin that reports a removed feature is dropped silently (no `PluginFieldConflict`, no re-add).
- **Discovery deletion (D2):** remove auto-read of `~/.quickdevice/device.yaml` and `./quickdevice.yaml` in `probe.zig:probeHost`; `ProbeOptions.load_overlays`/`explicit_overlay_path` deleted, replaced by `narrow_path` + `no_narrow`. Remove env `QUICKDEVICE_FILE` handling in library; `probeHost` **refuses** (returns error `LegacyOverlayEnvRefused`) while `QUICKDEVICE_FILE` is set for one release (R12/D3). CLIs (`show`, `probe`, `check`) warn on stderr when `./quickdevice.yaml` or `~/.quickdevice/device.yaml` exists, naming `QUICKDEVICE_NARROW=<absolute path>`. `quickdevice probe --no-overlay` -> `--no-narrow` (old flag fails naming `--no-narrow`); `declare` requires `--file PATH` (edits a planning profile; never auto-writes `./quickdevice.yaml`).
- **C ABI (ABI 2 -> 3):**
  - `QS_DEVICE_ABI_VERSION` 2 -> 3 (`c_abi.zig:24`, `quickdevice.h`).
  - `PROBE_NO_OVERLAY` renamed `QS_DEVICE_PROBE_NO_NARROW` (bit 1 same position; flag 0 now means "host + `QUICKDEVICE_NARROW`"). Release note states flag 0 changed meaning.
  - Add `qs_device_probe_ex(flags, narrow_path_z)` or a `QsDeviceProbeOptions{ flags, narrow_path }` struct export; `narrow_path` field in options (named in spec: `narrow_path`). Keep `qs_device_probe(flags)` calling with `narrow_path = null` (reads `QUICKDEVICE_NARROW`).
  - Every new/modified export goes through `cabi_error.Slot` (`Err.call*`/`Err.set*`) so `cabi_error.auditExports` passes; update the export list at `c_abi.zig:885-910`.
- **`runtime_abi`/`tags` out of devmatch targets (D6):** remove from `devmatch.Target` (`devmatch.zig:218,222` on #321 line numbers), parser and matcher predicates; no shipped recipe uses them. Keep fields on `DeviceProfile` for output compatibility? The planning-profile decoder refuses them as input (see 1.3), `quickdevice init` output must not emit them, and round-trip is checked.
- **`--no-overlay` call sites (PR 1):** `.github/workflows/quickdevice.yml:52`, `scripts/install-qpk.sh:453`, `scripts/package-qpk.sh:37`, `scripts/test-qpk-acceptance.sh:97`, `packages/quickdevice/README.md:10` -> `--no-narrow` (or drop the flag; CI sets a cleared `QUICKDEVICE_NARROW`). Do all `--no-overlay` literals in PR 1 so the old flag can be removed.

### 1.5 PR 1 tests

DRAFTED (2026-12-17) in `docs/plans/overrides-pr1/pr1_tests_draft.zig` (Zig unit rows: vocab/deps,
planning-profile decoder accepted/forbidden/typed/schema/declared-consistency, narrow
decoder + widening + composition + effective limits/endpoint, spec §2 runtime-gate row,
F-D5 `applyProbeReport`, `QUICKDEVICE_FILE` refusal + no auto-read, ABI 3 / `probe_ex` /
`PROBE_NO_NARROW` / export + header parity + last-error, D6 devmatch refusal) and
`docs/plans/overrides-pr1/pr1_cli_tests_draft.sh` (CLI rows: `--file` -> `--profile`,
`--no-overlay` -> `--no-narrow`, `declare` without `--file`, F-D5 `declare --file NEW`
no host leak + missing required field named, CLI warning on `./quickdevice.yaml`,
`--profile --narrow` on check). Both are drafts: they assume the planned symbol names
(`qd.profile_yaml.parsePlanningProfile`, `qd.narrow.parseNarrowing/applyNarrowing/composeNarrowings`,
`effectiveMaxBufferBytes/effectiveRecommendedWorkingSetBytes/effectiveEndpoint`, `qd.profile.isVocabFeature`,
`qs_device_probe_ex`, `PROBE_NO_NARROW`) and must be renamed to the merged `qsyaml` API and
folded into `packages/quickdevice/src/tests.zig` / `test-selection.py` when PR 1 starts.

Rows:
- `qsyaml` fixtures: every accepted key round-trips; each forbidden key (`tags`, `runtime_abi`, `overrides`, `add_features`, `remove_features`, `schema`, `capabilities`, `extra`) refused naming the key; `schema_version: 2` refused; nested `overrides:` refused; list-of-map `features:` refused (P16); typed string `chip: 7900` refused (P07–P10/P15/P20 rows).
- Narrowing decoder: valid minimal `schema: 1`; unknown `schema: 2` refused; each of the 5 keys accepted; unknown/extra key refused naming it; feature outside vocabulary refused; limit above base refused; limit with unknown base refused; endpoint not in narrowed set refused; pin conflict (env vs flag) refused.
- Effective-value matrix on a fixture profile (Apple M5 Ultra): base vs `remove_features: [metal4]` -> `metal4`, `nax_bf16`, `nax_int8` absent and endpoint `metal4` absent; `remove_features: [nax_bf16]` -> only that feature absent; `max_buffer_bytes` narrowing lowers; `hasObservedFeature("nax_bf16") == 0` under `no-nax`; `qs_device_has_feature`/`has_endpoint`/`get_capabilities`/`toJson`/`serializeYaml`/CLI all agree.
- Plugin `applyProbeReport` under narrowing: reports true capacity -> no conflict; reports removed feature -> dropped silently; reports conflicting base capacity -> `PluginFieldConflict`.
- `probeHost` with `QUICKDEVICE_FILE` set -> error `LegacyOverlayEnvRefused`; with `./quickdevice.yaml` present -> ignored by library, CLI warns.
- `declare` without `--file` -> error naming `--file`; `--no-overlay` -> error naming `--no-narrow`.
- **F-D5 acceptance rows (PR 1):** `quickdevice declare --file <NEW>` builds the profile only from declared flags; no host probe runs (no `vendor`/`arch`/`os`/`os_version`/`features`/`endpoints`/`cpu_cores`/`memory_bandwidth_gbs`/`unified_memory` leak; a declared M1 profile does not match `recipe-bf16.yaml`). A new profile missing a required field is refused naming the field. Declare flags `--vendor`, `--os`, `--arch`, `--unified-memory`, `--driver-version`, `--cpu-cores` map 1:1 to planning-profile schema keys in `profile_yaml.zig` (no second list; one schema owner `qsyaml`).
- **#415 row (fold into PR 1 tests):** `quickdevice declare` on an existing profile must not synthesize `os_version: ""` or flip `provenance.os_version` from `.missing` to `.declared`; an absent field stays `.missing`.
- C ABI: `qs_device_abi_version() == 3`; flag 0 with `QUICKDEVICE_NARROW=no-nax.yaml` gives narrow effective values; `QS_DEVICE_PROBE_NO_NARROW` ignores env; `cabi_error.auditExports` passes; C11/C++17 header compile (`-Werror -pedantic`).
- `zig build quickdevice-test`, `(cd packages/quickdevice && zig build test cli && python3 test-selection.py)` (migrated to `--profile`).
- Mutants: effective-value leak (one reader still reads base) caught by `has_observed_feature` test; narrowing widening rejected by limit-above-base test; dep closure (removing `metal4` leaves `nax_bf16`) caught.

---

## 2. PR 2 — `packages/quickpack` (#296 D62–D65)

### 2.1 Delete qpk's profile reader and `QPK_*` device inputs

- Delete in `recipe.zig`: `ingestDeviceMap` (`:259`), `parseDeviceProfileYaml` (`:349`), `isEndpointOverride` (`:343`), `ProfileOverrides`/`OwnedHostProbe` fields only feeding devices (`profile_path`, `overrides`, `device_id`, `runtime_abi`, `driver_version` from env), `detectHostProbe*` (`:440-520`), `QPK_DEVICE_FILE`/`QUICKDEVICE_FILE`/`quickdevice.yaml` reads (`:474-486`).
- Delete `overrides:` endpoint selection (`recipe.zig:338-344`).
- Removed inputs: env `QPK_DEVICE`, `QUICKSILVER_DEVICE`, `QPK_VENDOR`, `QPK_GPU_FAMILY`, `QPK_GPU_CORES`, `QPK_MEMORY_GIB`, `QPK_VRAM_GB`, `QPK_FEATURES`, `QPK_TAGS`, `QPK_DRIVER_VERSION`, `QPK_RUNTIME_ABI`, `QPK_DEVICE_FILE`, `QUICKDEVICE_FILE`; qpk env inputs `QPK_ENDPOINT`, `QUICKSILVER_ENDPOINT`, `QUICKSILVER_BACKEND`; flag `--device <id|file>`. Removed flags fail naming the replacement (`--device` -> `--profile P`); removed env vars warn in CLI (once, on stderr), no behavior change for `QPK_RECIPES`, `--recipe`, `QUICKDEVICE_NO_METAL`, `QUICKDEVICE_NO_CUDA`.
- qpk links the `quickdevice` module in `build.zig` (`qpk_mod.addImport("quickdevice", qdev_mod)`, `qpk_test_mod` too) — locked as in-process module import (Q1).
- qpk's own recipe matcher: keep qpk's recipe body/overrides application (`recipe.zig` `Recipe`), but target eligibility uses quickdevice's `devmatch`/`match` on the `DeviceProfile` (loaded from `--profile P` or probed via `probeHost`) so `quickdevice check` and `qpk` agree by construction. Delete qpk's `TargetSpec.matches` duplicate (`recipe.zig:600-720`; `#296` D66); locked Q2: `devmatch` for both.

### 2.2 `--profile P` command matrix (D4)

- Allowed ONLY on: `qpk resolve`, `qpk list`/`ls`/`status`, `qpk verify`, `qpk recipe inspect`, `qpk run --dry-run --json`.
- Refused (exit non-zero, error names command and rule) on: `install`, `update`, `lock`, `recipe apply`, `run` (without `--dry-run --json`), `qpk <script>`, `add`, `publish`, `gc`, `manifest`, `scan`, `skill`, `approve`, `init`.
- `--profile P` loads via `quickdevice.parsePlanningProfile`; no host probe runs for planning.
- `--endpoint` rule (D4):
  - `run`, `qpk <script>`, `run --dry-run` accept only an endpoint in the **narrowed** set of the host (or of the `--profile` for dry-run); anything else refused naming the allowed set.
  - `install`, `lock`, `update`, `resolve` accept any known endpoint (packaging input stays).
  - Without `--endpoint`, endpoint = first in narrowed set (devmatch rev 3), replacing `defaultHostEndpoint()` (`manifest.zig:307`) and `QUICKSILVER_ENDPOINT`/`QUICKSILVER_BACKEND` env reads.
- Recipe `env:` refusal: refuse `QUICKDEVICE_*` and `QUICKSILVER_PLUGIN_PATH`, `QUICKSILVER_BACKEND_PATH`, `QUICKSILVER_HOME`, `PATH`, `QPK_ENDPOINT`, `QPK_DEVICE`, `QUICKPACK_ROOT` (`runner.zig:105-148`) at recipe decode/validate and at `apply` (naming key). Add to recipe validation tests.

### 2.3 `qpk run --dry-run --json` output contract

- Runs nothing (no child, no build, no store write, no lock recovery write? spec: `run --dry-run` can still recover an interrupted journal — `runner.zig:93-95` kept).
- JSON object fields: `endpoint`, `chain` (ordered array, root first), `selected_recipe` (path or null), `env` (map of exported env overrides), `settings` (map), `exit_code` (0 if would run, or nonzero reason code when refused e.g. `--profile` refused / lock mismatch / no recipe match). Field names fixed and asserted by corpus `expected.tsv`.
- `--dry-run --json` without `--profile` uses host probe + `QUICKDEVICE_NARROW`.
- `test-cuda-recipe.sh:16` moves to `--dry-run --json` (or `--profile`).

### 2.4 Lock fingerprint D5

- `manifest.zig:1673-1690` `fingerprintOrder`: drop `device` from the callers (hash `""` always, which is what host locks already hash) and sort recipe digests (`[32]u8` list sorted lexicographically) before hashing. Keep accepting the old input order (`main.zig:559-579` pattern: try new, then legacy order) so unchanged host locks pass `install --frozen` without migration.
- `run` and `qpk <script>` verify the lock against the host like `verify`; a project with no lock skips the check. Unknown `--profile` never reaches here. Test: unchanged host lock passes `install --frozen`; changed recipe digest fails `run`; `run --recipe R` against a lock without R refuses (release note).
- **#412 + #413 acceptance rows (PR 2, one owner):** one fingerprint-check function in quickpack (`checkResolutionFingerprint(lock, active host/profile, endpoint, active recipes)`) called by `verify`, `run`, `qpk <script>`, and `install --frozen`; refuses on mismatch. It reads the active recipes the same way lock/install/list/resolve do, including env-only `QPK_RECIPES` with no CLI flags (never gated on CLI flags being non-empty).
  - #412: lock with `--profile P --recipe recipes/inject-dep.yaml`, then `QPK_RECIPES=recipes/inject-dep.yaml qpk verify` with no CLI flags -> nonzero `ResolutionDrift` (today: check skipped, rc=0).
  - #413: lock/install for `--profile apple-m1-16` + recipes, then `qpk run --recipe ...` on the live host (or mismatched `--recipe`) -> nonzero refusal before running (today: rc=0).
- `test-qpk-selection.sh:371-379`, `test-adapters.sh:166,170,515`, `ci.yml:83` must still pass unchanged (regression check).

### 2.5 PR 2 migrations

- Scripts: `scripts/test-adapters.sh:394,402,438` (`442` must fail for intended reason), `scripts/test-cuda-recipe.sh:16`, `scripts/test-rtx-3090.sh:41`, `scripts/test-qpk-device-profile.sh` (`packages/quickdevice/test-selection.py:6,24,36` migrated in PR 1 per Q5).
- Docs: `README.md:48,58`, `docs/ARCHITECTURE.md:174,187`, `packages/quickdevice/README.md:19`, `SKILL.md` (`packages/quickpack/skills/quickpack/SKILL.md`); release notes (§3 of spec: `--device P` lock changes fingerprint; run check includes recipe digest).
- Delete `QPK_*` env docs; add `--profile`, `--narrow`, `QUICKDEVICE_NARROW`.

### 2.6 PR 2 tests

- Unit: `--profile` matrix (allowed/refused commands, each refusal names replacement); removed flag `--device` fails naming `--profile`; removed var warns only in CLI; recipe env refusal list (each key); endpoint rule per command; dry-run JSON schema; fingerprint new vs legacy order; `run` lock check with/without lock.
- CLI shell tests in `scripts/test-*.sh` migrated ones pass; the 5 must-still-pass spots pass.
- Mutants: device included in fingerprint (host lock with `--profile` would differ) caught by legacy-order/host test; `run --profile` accepted caught by matrix test; recipe env `QUICKDEVICE_NARROW` accepted caught by refusal test.

---

## 3. PR 3 — Corpus + CI

- Move fixtures from `packages/quickdevice/src/fixtures/` to `packages/quickdevice/src/profiles/` (`@embedFile`-safe inside module root; update `tests.zig:529-532,546,568,650,662-664,1307`): `apple10.yaml`, `apple9.yaml`, `gfx1201.yaml`, `unknown.yaml`, #321's `gb10.yaml`, `gfx1151.yaml`, #333's `apple-m5-ultra-512.yaml`; each file starts with a `# source:` comment naming origin (catalog entry or `quickdevice init` on a named box class). First set adds a matching profile and a missing profile for each shipped recipe (`recipes/*.yaml`, `packages/quickdevice/recipes/*.yaml`: `apple-metal`, `apple-nax`, `m5-ultra-512`, `rtx-3090`, `rdna4-gfx1201`, `rdna4-gfx1200`).
- Corpus classes from usage testing (Q3 answered 2026-12-17):
  - First set: existing fixtures (`apple10.yaml`, `apple9.yaml`, `gfx1201.yaml`, `unknown.yaml`), #321's `gb10.yaml` & `gfx1151.yaml`, #333's `apple-m5-ultra-512.yaml`, plus matching + negative-control profiles for all 6 shipped recipes.
  - Usage-test host classes (~24 classes covering every selection/boundary/negative-control equivalence class): Apple `apple-m1-16`, `apple-m2-max-96`, `apple-m3-ultra-512`, `apple-m4-max-128`, `apple-m5-24`, `apple-m5-max-128`, `apple-m5-ultra-192`, `apple-m5-ultra-256`, `apple-m5-ultra-512`, `cpu-only-macos-arm64`; NVIDIA `nvidia-dgx-spark-gb10-128`, `nvidia-rtx-3090-24`, `nvidia-rtx-3090-ti-24`, `nvidia-rtx-3080-10`, `nvidia-rtx-4090-24`, `nvidia-rtx-5090-32`, `nvidia-h100-80`, `nvidia-b200-192`; AMD `amd-strix-halo-128` (`gfx1151`), `amd-rx-9070-xt-gfx1201-16`, `amd-rx-9070-xt-gfx1201-8`, `amd-rx-9060-xt-gfx1200-16`, `amd-mi300x-192`; generic `cpu-only-linux-x86_64`, `unknown-minimal`. Remove `tags`/`runtime_abi`/`overrides:` (refused by the PR 1 decoder).
- `profiles/narrow/*.yaml` (valid narrowings: no-nax, lower WS, lower max buffer, remove feature, endpoint pin) and `profiles/narrow/refuse/*.yaml` (widening: higher WS, unknown feature, schema 2, unknown key, endpoint outside set, limit on unknown base).
- `profiles/expected.tsv` (hand-reviewed): 7 core columns `case<TAB>profile<TAB>narrow<TAB>endpoint<TAB>exit_code<TAB>chain<TAB>selected_recipe`; optional `settings_check` column (`k=v,...` or `-`) for shipped-recipe assertions (`QPK_SETTING_NAX`, `ROCM_TARGET_GFX`, `MLX_SERVE_QWEN4_ZERO_MLX`).
- `scripts/test-device-corpus.py`: for every row compare `quickdevice check --profile P [--narrow N] --json` with `qpk run --dry-run --json --profile P [--narrow N]` JSON-to-JSON (endpoint, chain, selected_recipe, exit_code, env, settings) in **two recipe orders** (root/registry order and reversed) against `expected.tsv`; host-path rows (no profile) run with and without `QUICKDEVICE_NARROW` and assert the two tools agree (not a fixed answer).
- CI: one step in the macOS job (`.github/workflows/ci.yml` or `quickdevice.yml`), clearing `QUICKDEVICE_NARROW` for planning rows and setting `QUICKDEVICE_NO_METAL=1`, `QUICKDEVICE_NO_CUDA=1`; no GPU needed.

---

## 4. Test & mutant summary (by PR)

| PR | Unit | Fixtures | CLI/CI | Mutants |
|---|---|---|---|---|
| 1 | vocab/deps, narrow decode, effective fn, plugin report, probeHost refusals, ABI | `profiles/*` fixtures parsed, forbidden keys | `quickdevice-test`, `test-selection.py` | effective leak, widening accepted, dep closure |
| 2 | profile matrix, env refusal, dry-run JSON, fingerprint | recipe env, endpoint rule | `test-*.sh` migrated + 5 must-pass | device in fingerprint, `run --profile`, env key accepted |
| 3 | parity check | `expected.tsv` | macOS CI step | widen file accepted, order dependence |

---

## 5. Impact on parked `#304` guard (`feat/q3-quickdevice-guard-prep` @ `b5c61b93`)

- `device-query-site-map.tsv`: D62–D65 rows are stale once PR 2 deletes qpk's `HostProbe`/`quickdevice.yaml` reader and `defaultHostEndpoint` (`manifest.zig:307` -> removed; `default-host-endpoint` rule no longer needed for qpk). In PR 2, `packages/quickpack/src/recipe.zig` D64 line and `manifest.zig` D65 line disappear -> site-map rows become "removed by Overrides PR 2".
- `device-query-allowlist.tsv`: no D62–D65 entry exists today (they were `forbidden_unlisted`), so nothing to delete there; `TEMP_HOLD_Q2B` D40–D48 remain for Q2b (#303) — not touched by overrides.
- Appendix E rules keep applying: `profiles/narrow/*.yaml` and `profiles/*.yaml` are YAML data, not `.zig`/source; no new hits. If `quickdevice` code adds a host page query it is already excluded (`packages/quickdevice` scan skip). The `default-host-endpoint` rule (`defaultHostEndpoint` / `"metal" else "cpu"`) stays and its remaining hits drop when PR 2 lands.
- PR 1's removal of `std.heap.pageSize` fallback in `effectivePageSize` would be inside quickdevice (excluded from the guard). No guard edit is part of Overrides PR 1–3; any site-map cleanup is a separate small `#304` follow-up after PR 2 merges.

---

## 6. Open questions (status 2026-12-17)

1. **Q1 — LOCKED:** in-process Zig module import; keep `export_c_abi = false` separation.
2. **Q2 — LOCKED:** `quickdevice.devmatch` for both in PR 2.
3. **Q3 — ANSWERED:** corpus classes, 7 core `expected.tsv` columns + optional `settings_check`, usage-test team hand-reviews `expected.tsv` (§3).
4. **Q4 (qsyaml API):** PENDING. Exact `qsyaml` error type and getter names for key/line/col, and the `limits` struct name, once YAML PR 1 is up; confirm quickdevice can reference `b.path("../qsyaml/src/qsyaml.zig")` in its standalone build and root `build.zig`.
5. **Q5 — LOCKED:** remove `--file` immediately in PR 1 naming `--profile`; `test-selection.py` migration in PR 1.
6. **Q6 — LOCKED:** `qs_device_probe_ex(flags, narrow_path_z)` + `qs_device_probe(flags)` delegating; declare in header; per-export last-error test for `quickdevice-cabi-audit`.
