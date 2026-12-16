# QuickRDNA

This standalone Quickpack project adapts [Plasm at 0a5e0404](https://github.com/ROCm/plasm/tree/0a5e0404a11459947e997007fc6a9b57749ad80d) to the Quicksilver backend ABI. Copy this directory into an empty workspace. Keep one target per workspace. Use the matching Quicksilver host with the new backend registry. The older quickrdna4 Zig wrapper is a stub and shares the RDNA4 filename.

| Endpoint | GPU | Package | Host selection |
| --- | --- | --- | --- |
| rdna4 | gfx1201 | quickrdna4 | QS_BACKEND_RDNA4_HSA |
| rdna35 | gfx1151 | quickrdna35 | QS_BACKEND_RDNA35 |

## Add to an existing project

With qpk on PATH, run these commands from a project containing quickpack.yaml. Run `qpk init` first in an empty directory. Set ep to rdna4 for gfx1201 or rdna35 for gfx1151.

```sh
ep=rdna4
qpk add "backend:$ep"
qpk resolve "quick$ep" --endpoint "$ep"
```

The CLI writes a pinned Plasm dependency and four editable patch sources in `quickrdna-adapter/`. Commit that directory with quickpack.yaml and quickpack.lock. Review those files before following the approval and build steps below. Use `--no-install` on add to prepare the files offline. After editing them, run `qpk install --endpoint "$ep"` to keep your changes. Repeating add rejects modified adapter files. Explicitly versioned `backend:rdna4@ref` selects the legacy Quicksilver repository target. To change Plasm revisions, edit the generated dependency's rev and review the patches against that revision.

## Install

Use x86-64 Linux with qpk on PATH, Git, Bash, Python 3, NASM, a C compiler, binutils and coreutils. For gfx1151 install LLVM 23 for translation and LLVM 20 for native assembly, both with AMDGPU support and LLD. Choose the endpoint before running these commands.

```sh
ep=rdna35
name=quick$ep
qpk install --endpoint "$ep"
qpk resolve "$name" --endpoint "$ep"
# Review the pinned sources and local build patches before approving.
qpk approve "$name" --endpoint "$ep"
qpk install --allow-builds --endpoint "$ep"
qpk verify
pkg=$(qpk path "$name")
(cd "$pkg/kernels" && sha256sum --quiet -c SHA256SUMS)
export QUICKRDNA_LIBRARY="$PWD/.quickpack/backends/lib$name.so"
```

Pass the absolute library path to qs_backend_load, check its result, then call qs_ext_init_backend with the table value. Load the matching kernel bytes from the installed kernels directory using QS_LANG_PLASM. The files contain a Plasm descriptor and code at offset 256. The host selects plasm_gfx1151 or plasm_gfx1201 in a KernelBundle. Respect each kernel's packed argument order, launch geometry and memory requirements.

## Scope and checks

The build checks the pinned Qwen4 Makefile kernel list and every emitted descriptor. The gfx1151 build translates the Qwen4 list and adds QSA and prefill kernels. Plasm uses one process-global KFD device and queue. Use one device lifetime per process. The adapter supports one-dimensional launches, synchronous submission, and completed event dependencies. Graph callbacks are optional and absent. An inventory check cannot establish model parity.

From the Quicksilver checkout with Zig 0.17.1 and zig-out/bin/qpk built, run the disposable install, offline replay and loader checks with

```sh
BUILD_RDNA=1 bash scripts/test-quickrdna.sh
```

On the matching GPU with access to KFD and the render node, exercise an exact 1,024-word copy, followed by ordered copy and gated expert addition for batches of one and four with

```sh
BUILD_RDNA=1 RDNA_TARGETS=rdna35 RUN_RDNA_GPU=1 bash scripts/test-quickrdna.sh
```

Use rdna4 for gfx1201. The probe checks every output against a double-precision reference with absolute tolerance 0.00001 for gated addition. It checks the unused tail and standalone copy exactly. CPU CI uses the installed descriptors and a simulated dispatcher, including deliberate nonfinite values, incorrect results and tail corruption. Only the explicit hardware run executes GPU instructions. Full Qwen4 numerical validation requires separate model tests on each GPU.

## Plan from a device profile

On x86-64 Linux, Quickdevice advertises rdna35 ahead of hip for KFD target 110501. To replay that selection from this project directory in a Quicksilver checkout, run

```sh
QPK_DEVICE_FILE="$PWD/../../quickdevice/src/fixtures/gfx1151.yaml" \
  qpk resolve quickrdna35 --recipe ../../../recipes/rdna35-gfx1151.yaml
```

A saved profile lets another machine inspect the selection. The native build and execution requirements still apply.
