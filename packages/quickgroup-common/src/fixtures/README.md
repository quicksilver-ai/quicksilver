# Recorded `llvm-readobj` 19.1.1 fixtures (#443, #207)

These JSON files are parser unit-test inputs only for `packages/quickgroup-common/src/hsaco_validator.zig` and `packages/quickgroup-common/src/validate_cli.zig`. They do not substitute for the live CI assembly, linking, and validation run in `.github/workflows/kernel-groups-aot.yml`.

## Provenance & Reproduction

- **Base commit:** `849042c332eeb4677c333450bf9e0320600692a8`. Input headers come from this commit, where the folder of this package was `packages/groups/common/`: `packages/groups/common/include/qs_smoke_kernel.qk.hpp` and `packages/groups/common/include/qs_kernel.h`.
- **Pinned toolchain (Ubuntu 24.04):**
  - `clang-19=1:19.1.1-1ubuntu1~24.04.2` (`Ubuntu clang version 19.1.1 (1ubuntu1~24.04.2)`)
  - `lld-19=1:19.1.1-1ubuntu1~24.04.2`
  - `llvm-19=1:19.1.1-1ubuntu1~24.04.2`
- **All outputs were piped through stdin (`-`)** so `FileSummary.File` is `"<stdin>"` with zero host paths.

### Fixture assembly source (`qs_asm_fixture.s`, self-written minimal gfx1151 kernel)

```asm
.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl qs_asm_fixture_noop
.p2align 8
.type qs_asm_fixture_noop,@function
qs_asm_fixture_noop:
    s_endpgm
.Lqs_asm_fixture_noop_end:
.size qs_asm_fixture_noop, .Lqs_asm_fixture_noop_end-qs_asm_fixture_noop

.rodata
.p2align 6
.amdhsa_kernel qs_asm_fixture_noop
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_kernarg_size 32
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_wavefront_size32 1
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 16
.end_amdhsa_kernel
```

### Exact generation commands

Run these commands from the repository root, with `qs_asm_fixture.s` as shown above in the current directory.

```bash
BIN=/usr/lib/llvm-19/bin
INC=packages/quickgroup-common/include
mapfile -t FLAGS < <(zig-out/bin/qs-kg-validate readobj-flags)

# 1. Standalone fixture HSACO (`asm_fixture_gfx1151.readobj.json`)
"$BIN/clang" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c qs_asm_fixture.s -o fix.o
"$BIN/ld.lld" -shared fix.o -o fix.hsaco
"$BIN/llvm-readobj" "${FLAGS[@]}" - < fix.hsaco > asm_fixture_gfx1151.readobj.json

# 2. Relocatable C++ ET_REL object (`smoke_et_rel_gfx1151.readobj.json`) and combined HSACO (`combined_fixture_smoke_gfx1151.readobj.json`)
"$BIN/clang++" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
  --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
  -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
  -I"$INC" -S "$INC/qs_smoke_kernel.qk.hpp" -o smoke.s
"$BIN/clang" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -mcode-object-version=6 -c smoke.s -o smoke_rel.o
"$BIN/llvm-readobj" "${FLAGS[@]}" - < smoke_rel.o > smoke_et_rel_gfx1151.readobj.json
"$BIN/ld.lld" -shared fix.o smoke_rel.o -o combined.hsaco
"$BIN/llvm-readobj" "${FLAGS[@]}" - < combined.hsaco > combined_fixture_smoke_gfx1151.readobj.json

# 3. Already-linked C++ ET_DYN trap (`smoke_et_dyn_gfx1151.readobj.json`)
"$BIN/clang++" -x hip --offload-arch=gfx1151 -mcode-object-version=6 \
  --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
  -std=c++14 -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee -DQS_REQUIRE_PRECISE=1 \
  -I"$INC" -c "$INC/qs_smoke_kernel.qk.hpp" -o smoke_dyn.o
"$BIN/llvm-readobj" "${FLAGS[@]}" - < smoke_dyn.o > smoke_et_dyn_gfx1151.readobj.json

# 4. RDNA 4 (`gfx1201`) fixtures (`asm_fixture_gfx1201.readobj.json`,
#    `smoke_et_rel_gfx1201.readobj.json`, `combined_fixture_smoke_gfx1201.readobj.json`):
#    Same minimal fixture with `.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"` and without
#    `.amdhsa_ieee_mode`/`.amdhsa_dx10_clamp` (unsupported on gfx12+), assembled with
#    `-mcpu=gfx1201` and C++ compiled with `--offload-arch=gfx1201 -cuid=0000000000000000`.

# 5. CDNA 3 (`gfx942`) fixtures (`asm_fixture_gfx942.readobj.json`,
#    `smoke_et_rel_gfx942.readobj.json`, `combined_fixture_smoke_gfx942.readobj.json`):
#    Same minimal fixture with `.amdgcn_target "amdgcn-amd-amdhsa--gfx942"`, wave64 (no
#    `.amdhsa_wavefront_size32`), `.amdhsa_accum_offset 16`, assembled with `-mcpu=gfx942`
#    and C++ compiled with `--offload-arch=gfx942 -cuid=0000000000000000`.
```
