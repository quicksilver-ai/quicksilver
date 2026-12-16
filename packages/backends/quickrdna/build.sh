#!/usr/bin/env bash
# Compile a single target within Quickpack's private build tree.
set -euo pipefail
[[ $(uname -sm) == "Linux x86_64" ]] || { echo "Plasm KFD requires x86_64 Linux" >&2; exit 1; }
case "$1" in
  gfx1151) name=quickrdna35 ;;
  gfx1201) name=quickrdna4 ;;
  *) exit 2 ;;
esac
runtime=arch/$1/runtime
out=$PWD/kernels
mkdir -p "$out"
# Plasm's standalone engine exits the process on lazy queue failure.
# A library needs an error return. Start the queue explicitly in plugin.c.
python3 - "$runtime/kfd.asm" "$TMPDIR/kfd.asm" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]).read_text()
if "gfx1151" in sys.argv[1]:
    # NASM cannot encode RIP-relative addressing with an index.
    assert src.count("[props_buf+rax]") == 1
    src = src.replace("mov byte [props_buf+rax],0", "lea rcx,[rel props_buf]\n    mov byte [rcx+rax],0")
    start = src.index(".fail:", src.index("\nkfd_queue_start:"))
    end = src.index("\n; ---", start)
    assert "exit_group" in src[start:end]
    src = src[:start]+".fail:\n    mov rax,-1\n    ret\n"+src[end:]
else:
    assert "jne .save_fallback" in src
    src = src.replace("jne .save_fallback", "jne .node_next")
Path(sys.argv[2]).write_text(src)
PY
nasm -I"$runtime/" -f elf64 "$TMPDIR/kfd.asm" -o "$TMPDIR/kfd.o"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -DGFX="${1#gfx}" \
   plugin.c "$TMPDIR/kfd.o" -pthread -Wl,-Bsymbolic,-z,defs,-z,noexecstack \
   -Wl,--version-script=exports.map -o "lib$name.so"
if [[ $1 == gfx1201 ]]; then
  isa=$PWD/toolchain/isa
  (
    cd arch/gfx1201/engines/qwen4
    for file in kernels/k_*.asm; do
      nasm -I"$isa/" -Ikernels/ -f bin "$file" -o "$out/$(basename "$file" .asm).bin"
    done
  )
else
  for dir in /opt/rocm/llvm/bin /usr/lib/llvm-{23,22,21,20}/bin; do
    if [[ -x $dir/llvm-mc ]]; then export LLVM=$dir; break; fi
  done
  : "${LLVM:?Install LLVM 20 or newer with AMDGPU support}"
  tr=arch/gfx1151/translate
  ctx=arch/gfx1151/engines/qwen4ctx
  bash "$tr/build_kernels.sh" -o "$TMPDIR/isa" "$tr/lists/qwen4_mtp3.txt" "$tr/lists/qwen4_other.txt"
  cp "$TMPDIR/isa/bin/"*.bin "$out/"
  # Native sources use the pre-true16 VGPR spelling for half conversions.
  if [[ -x /usr/lib/llvm-20/bin/llvm-mc ]]; then export LLVM=/usr/lib/llvm-20/bin; fi
  OUT="$TMPDIR/qsa" bash "$ctx/build_qsa.sh"
  OUT="$TMPDIR/prefill" bash "$ctx/build_prefill.sh"
  bash "$ctx/pf_gemm/build_pf.sh"
  cp "$TMPDIR/qsa/"*.bin "$TMPDIR/prefill/"*.bin "$ctx/pf_gemm/build/bin/"*.bin "$out/"
  # Temporary AMDGPU ELF objects must never enter the host plugin directory.
  mv "$ctx/pf_gemm/build" "$TMPDIR/pf-build"
fi
python3 - <<'PY'
from pathlib import Path
import struct
root = Path("arch/gfx1201/engines/qwen4")
required = (root/"Makefile").read_text().split("KERNELS :=")[1].split("KERNEL_BINS")[0].replace(chr(92),"").split()
found = {p.stem for p in Path("kernels").glob("*.bin")}
missing = set(required) - found
if missing:
    raise SystemExit(f"missing Qwen4 kernels: {sorted(missing)}")
for name in found:
    data = (Path("kernels")/(name+".bin")).read_bytes()
    if len(data)<260 or struct.unpack_from("<Q",data,16)[0]!=256:
        raise SystemExit(f"invalid Plasm descriptor: {name}")
print(f"{len(required)} required kernels, {len(found)} blobs")
PY
(cd kernels && sha256sum *.bin > SHA256SUMS)
