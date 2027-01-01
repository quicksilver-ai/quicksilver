# Quicksilver engineering tracks

**Status:** roadmap page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21. We checked the AMD harness sentence against 740b80d5. "We" is the Quicksilver maintainers. We checked the Shared boundary's first two sentences against c0412d31 on 2026-12-22, and its ABI term against b272be84. We checked the release-criteria sentence, the local-build sentence and the fixture table against a2c35ba3 on 2026-12-22. We checked the NAX sentence and the NAX fixture row against d19347a2 on 2026-12-22. We checked the memory admission sentence against a00864f4 on 2026-12-23.

Each track ships on its own schedule. Each track page describes proposed behavior. The [architecture guide](ARCHITECTURE.md) describes the implementation on main. Quickpack is the package manager, and `qpk` is its command-line tool. It resolves and installs artifacts for a target. Quickdevice probes a host and writes its device profile. mlx-serve is the MLX serving host that loads the Qwen4 plugin ([Qwen4 port](QWEN4-PORT.md)).

| Track | Start here | Release decision |
|---|---|---|
| Quicksilver Metal | [Epic](METAL-EPIC.md) · [Design](METAL-DESIGN.md) · [Design history](DESIGN.md) | Can unpatched (stock) mlx-serve run the workload correctly and safely, with bounded memory and repeatable outputs ([Metal outcome](METAL-EPIC.md#outcome-and-evidence-status))? |
| Quickpack and Quickdevice | [Epic](QUICKPACK-EPIC.md) · [Design](QUICKPACK-DESIGN.md) | Can a clean host reproduce a trusted installation and recover from an interrupted upgrade? |

Both release decisions are open. Each track epic lists the criteria that would answer its question: the [Metal promotion gates](METAL-EPIC.md#promotion-gates) and the Quickpack exit criteria.

The [Qwen4 port page](QWEN4-PORT.md) and its architecture diagram map the Metal port to the serving plugin and its three execution paths.

## Scope

This section owns the project scope. The maintainers set it on 2026-12-21:

- Active: Apple Silicon Metal.
- Deferred: CUDA. The CUDA pages, plans and issues stay open as a record, and no new CUDA work starts.
- Deferred: AMD. Future AMD support will be based on [ROCm/plasm](https://github.com/ROCm/plasm), an external AMD kernel repository. Porting its kernels into the kernel groups (`packages/quickgroup-rdna-*/`) is tracked in [issue #207](https://github.com/quicksilver-ai/quicksilver/issues/207). The ported kernels are in the six `rdna_*` groups ([kernel groups](KERNEL-GROUPS.md#the-groups)). CI assembles and validates them, and no runtime backend runs them. A harness that runs only by hand dispatches ported kernels through ROCr HSA on `gfx1151` ([checks](KERNEL-GROUPS.md#checks)). The direct HSA backend (`packages/quicksilver-core/backend/rdna4_hsa.zig`) opens `gfx1151` and `gfx12*` devices, but no operation selects it ([backend status](ARCHITECTURE.md#backend-status)). The HIP backend (`packages/quicksilver-core/backend/hip.zig`) is still a stub. The AMD pages and issues stay open.
- Closed: the Lean proof work, which was a separate track of formal proofs. Its issues are closed.
- Not in scope: Vulkan. The maintainers decided on 2026-12-21 not to plan Vulkan work, and its epic ([issue #117](https://github.com/quicksilver-ai/quicksilver/issues/117)) is closed as not planned.

The track pages in [engine workflows](ENGINE-WORKFLOWS.md#delivery-tracks) keep their criteria. The status line of each CUDA and AMD track page says that the track is deferred.

## Shared boundary

Every backend implements one table of functions (`VTable`), and a backend plugin is built for one version of the backend ABI (application binary interface). The [architecture guide](ARCHITECTURE.md#layer-1-multi-backend-hardware-abstraction-layer-packagesquicksilver-corebackend) owns the table, and its [backend plugins](ARCHITECTURE.md#backend-plugins) section owns the ABI version. An endpoint is a backend name that a device profile lists, such as `metal`, `cuda`, `hip` or `rdna4`. A recipe tunes the runtime for one device ([engine workflows](ENGINE-WORKFLOWS.md)). The base configuration is a run with no recipe, so the runtime uses its default settings.

Quickdevice reports observed capabilities and unknowns. Quickpack resolves a target and installs immutable artifacts. The runtime checks the actual device and backend ABI before it loads or schedules work, and the runtime owns kernel selection. The runtime selects generated (KGDAG) kernels from static tables: the 13 `quickllm.llm.Step.linear` kernels, the `mlx_*` compiled fusions and the `ops` and `nax` matmul kernels. None of them goes through the registry ([kernel group gaps](KERNEL-GROUPS.md#gaps)). Request admission against the memory budget belongs to the quickbatch scheduler (`packages/quickbatch/src/scheduler.zig`). One `MemoryLedger` per device admits each buffer allocation (`packages/quicksilver-core/device_facts.zig`), and `MemPool` applies memory backpressure (`packages/quicksilver-core/pool.zig`). A recipe cannot grant a missing hardware capability. Running a model must not trigger a package download or build.

A proposed installation record would carry the target OS and architecture, endpoint, artifact digest, backend ABI range, required features, recipe digest and schema version. No code defines this record yet. Quickpack's Q1 epic ([issue #40](https://github.com/quicksilver-ai/quicksilver/issues/40), [QUICKPACK-EPIC.md](QUICKPACK-EPIC.md)) plans to version it. Today the lockfile holds per-package digests (`LockEntry`) and a resolution fingerprint for each section (`LockSection.resolution`, computed by `LockSection.fingerprint`). Both are in `packages/quickpack/src/manifest.zig`. [The lock](QUICKPACK-DESIGN.md#the-lock) lists the fingerprint inputs and says which `adapter:` forms each input covers. Volatile observations, such as free memory, must stay out of package identity. A local source build must also be able to give the same metadata, so that the inference path does not need qpk. No code path does this yet.

The table gives target outcomes for four integration fixtures. No fixture in the repository runs them end to end yet. The closest existing checks are `scripts/test-qpk-device-profile.sh` and the kernel-group device-match tests in `packages/quicksilver-core/tests.zig`. NAX is the Neural Accelerator matrix unit of Apple GPUs. [Engine workflows](ENGINE-WORKFLOWS.md) says which GPUs and macOS versions support it.

| Integration fixture | Target outcome |
|---|---|
| Compatible Metal artifact and matching host | Resolve offline, open the backend, execute a known operation and report the selected artifact and recipe |
| NAX recipe on a host without NAX | Reject that recipe before dispatch. Use its parent recipe only if the recipe names that parent with `extends:` |
| ABI mismatch or unknown required capability | Identify the failed requirement, keep the previous installation active and submit no work |
| Upgrade during in-flight decode | Existing sessions keep the old installed version. New sessions see the complete new version after activation |

Each track owns its half of these fixtures. Use saved device profiles for resolver checks and actual hardware for execution claims. A stub endpoint can pass resolution checks without qualifying for runtime support.

The same evidence rules apply to every engine and backend track. A claim that a criterion passes links the tested commit and the device profile (`DeviceProfile` in `packages/quickdevice/src/profile.zig`). It also links the recipe digest, the input fixtures and the reference output. A claim about hardware behavior needs a test that ran on that hardware. [Issue #11](https://github.com/quicksilver-ai/quicksilver/issues/11) tracks the shared multi-backend architecture.

## Engine and backend roadmap

See [engine workflows and compatibility epics](ENGINE-WORKFLOWS.md).
