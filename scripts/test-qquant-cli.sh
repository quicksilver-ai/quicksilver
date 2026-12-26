#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end CLI regression tests for qquant:
#   #1815: `qquant convert` writes atomically via fsopen.replaceFile so a failed
#          write (RLIMIT_FSIZE) leaves the prior output file untouched and leaves
#          no cut output or temp file behind (both .gguf and .safetensors).
#   #1816: `qquant inspect` opens GGUF files via openMetadata and prints the
#          header tensor count even when tensors use unknown GGUF quant types
#          (IQ2_XXS=16, I64=27, F64=28); open errors name the file.

set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

qquant_bin="${1:?usage: test-qquant-cli.sh <path-to-qquant>}"
if [ ! -x "$qquant_bin" ]; then
  echo "test-qquant-cli.sh: qquant binary not executable: $qquant_bin" >&2
  exit 1
fi

case "$qquant_bin" in
  /*) ;;
  *) qquant_bin="$(cd -- "$(dirname -- "$qquant_bin")" && pwd)/$(basename -- "$qquant_bin")" ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

qs_run_python_block python3 - "$qquant_bin" "$tmp" <<'PY'
import json
import os
import pathlib
import resource
import struct
import subprocess
import sys

qquant = sys.argv[1]
tmp = pathlib.Path(sys.argv[2])

# --- #1815: RLIMIT_FSIZE failure must preserve existing output and leave no temp file ---
n_elems = 512 * 512
payload = struct.pack("<f", 0.25) * n_elems
header = json.dumps(
    {"w": {"dtype": "F32", "shape": [512, 512], "data_offsets": [0, len(payload)]}}
).encode()
src = tmp / "src.safetensors"
src.write_bytes(struct.pack("<Q", len(header)) + header + payload)

def set_fsize_limit():
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))

for label, name, extra_args in [
    ("gguf_q4_k", "out.gguf", ["--format", "gguf_q4_k"]),
    ("safetensors", "out.safetensors", []),
]:
    out_dir = tmp / f"conv_{label}"
    out_dir.mkdir()
    dst = out_dir / name

    r1 = subprocess.run(
        [qquant, "convert", str(src), str(dst), *extra_args],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, f"#1815 baseline {label} failed: rc={r1.returncode} {r1.stderr}"
    good = dst.read_bytes()
    assert len(good) > 65536, f"#1815 baseline {label} unexpectedly small: {len(good)}"

    r2 = subprocess.run(
        [qquant, "convert", str(src), str(dst), *extra_args],
        preexec_fn=set_fsize_limit,
        capture_output=True,
        text=True,
    )
    assert r2.returncode != 0, f"#1815 {label} unexpectedly succeeded under RLIMIT_FSIZE"
    assert dst.read_bytes() == good, (
        f"#1815 {label} destroyed prior output: expected {len(good)} bytes, got {len(dst.read_bytes())}"
    )
    leftovers = [p.name for p in out_dir.iterdir() if p.name != name]
    assert not leftovers, f"#1815 {label} left behind temp/cut files: {leftovers}"
    print(f"PASS #1815 ({label}): existing {len(good)}B file intact, 0 temp files left")

# --- #1816: qquant inspect must accept GGUF files with unknown tensor types ---
def make_gguf(tensor_type: int) -> bytes:
    s = lambda t: struct.pack("<Q", len(t)) + t
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    head += s(b"general.name") + struct.pack("<I", 8) + s(b"demo")
    head += s(b"w") + struct.pack("<IQIQ", 1, 1, tensor_type, 0)
    return head + b"\0" * (-len(head) % 32) + b"\0" * 32

for raw_type in (0, 16, 27, 28):
    gpath = tmp / f"model_t{raw_type}.gguf"
    gpath.write_bytes(make_gguf(raw_type))
    r = subprocess.run(
        [qquant, "inspect", str(gpath)],
        capture_output=True,
        text=True,
    )
    combined = r.stdout + r.stderr
    assert r.returncode == 0, f"#1816 type={raw_type} failed: rc={r.returncode}\n{combined}"
    assert "Tensors:         1" in combined, f"#1816 type={raw_type} wrong tensor count:\n{combined}"
    assert "Model Name:      demo" in combined, f"#1816 type={raw_type} missing model name:\n{combined}"
    print(f"PASS #1816 (tensor_type={raw_type}): rc=0, Tensors: 1, Model Name: demo")

# Corrupt GGUF error message must name the file path.
bad_gguf = tmp / "corrupt.gguf"
bad_gguf.write_bytes(b"NOPE" + b"\0" * 32)
r_bad = subprocess.run([qquant, "inspect", str(bad_gguf)], capture_output=True, text=True)
bad_out = r_bad.stdout + r_bad.stderr
assert r_bad.returncode != 0, "#1816 corrupt GGUF unexpectedly succeeded"
assert str(bad_gguf) in bad_out, f"#1816 error did not name file:\n{bad_out}"
print("PASS #1816 (corrupt GGUF): non-zero exit and error names file")
PY
