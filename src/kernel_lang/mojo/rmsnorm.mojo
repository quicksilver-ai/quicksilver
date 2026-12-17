# SPDX-License-Identifier: Apache-2.0
"""Phase A Mojo prototype — Kernel 1: Weighted BF16 & F32 RMSNorm.

Tests Check #1 (standalone AOT export without Modular's runtime) across:
  - NVIDIA CUDA (`sm_86`) -> standalone PTX
  - AMD RDNA 4 (`gfx1201`) -> standalone AMDGCN asm & object -> HSACO ELF
  - Apple Silicon Metal (`apple-m5-metal4` / `apple-m5`) -> standalone AIR `.ll` & `.air` bitcode

Matches Quicksilver's 16-byte `RmsNormParams` ABI (`rows, width, epsilon, weighted`)
and exact BF16 cast ordering (`w[j] * bf16(float(x[row + j]) * inv_rms)`).
"""

from std.compile import compile_info
from std.math import rsqrt
from std.memory import stack_allocation
from std.pathlib import Path
from std.sys import argv
from max.gpu import (
    block_dim,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
    barrier,
)
from max.gpu.host import get_gpu_target
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp


struct RmsNormParams(TrivialRegisterPassable):
    var rows: UInt32
    var width: UInt32
    var epsilon: Float32
    var weighted: UInt32

    def __init__(
        out self,
        rows: UInt32,
        width: UInt32,
        epsilon: Float32,
        weighted: UInt32,
    ):
        self.rows = rows
        self.width = width
        self.epsilon = epsilon
        self.weighted = weighted


def mojo_rms_norm_f32(
    x: Pointer[Float32, MutAnyOrigin],
    w: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    p: RmsNormParams,
):
    var tgid = UInt32(block_idx.x)
    if tgid >= p.rows:
        return

    var tid = UInt32(thread_idx.x)
    var lsize = UInt32(block_dim.x)
    var lane = UInt32(lane_id())
    var sgi = UInt32(warp_id())
    var row_base = Int(tgid) * Int(p.width)

    var shared_sums = stack_allocation[
        32, Float32, address_space = AddressSpace.SHARED
    ]()
    var shared_inv = stack_allocation[
        1, Float32, address_space = AddressSpace.SHARED
    ]()

    var acc = Float32(0.0)
    var i = tid
    while i < p.width:
        var v = x[unsafe_offset = row_base + Int(i)]
        acc = acc + v * v
        i += lsize

    acc = warp.sum(acc)
    var inv_rms: Float32
    if lsize <= 32:
        inv_rms = warp.broadcast(
            rsqrt(acc / Float32(p.width) + p.epsilon)
        )
    else:
        if sgi == 0:
            shared_sums[unsafe_offset = Int(lane)] = Float32(0.0)
        barrier()
        if lane == 0:
            shared_sums[unsafe_offset = Int(sgi)] = acc
        barrier()
        if sgi == 0:
            var total = warp.sum(shared_sums[unsafe_offset = Int(lane)])
            if lane == 0:
                shared_inv[unsafe_offset=0] = rsqrt(
                    total / Float32(p.width) + p.epsilon
                )
        barrier()
        inv_rms = shared_inv[unsafe_offset=0]

    var j = tid
    if p.weighted != 0:
        while j < p.width:
            var idx = row_base + Int(j)
            y[unsafe_offset=idx] = (
                x[unsafe_offset=idx] * inv_rms * w[unsafe_offset = Int(j)]
            )
            j += lsize
    else:
        while j < p.width:
            var idx = row_base + Int(j)
            y[unsafe_offset=idx] = x[unsafe_offset=idx] * inv_rms
            j += lsize


def mojo_rms_norm_bf16(
    x: Pointer[BFloat16, MutAnyOrigin],
    w: Pointer[BFloat16, MutAnyOrigin],
    y: Pointer[BFloat16, MutAnyOrigin],
    p: RmsNormParams,
):
    var tgid = UInt32(block_idx.x)
    if tgid >= p.rows:
        return

    var tid = UInt32(thread_idx.x)
    var lsize = UInt32(block_dim.x)
    var lane = UInt32(lane_id())
    var sgi = UInt32(warp_id())
    var row_base = Int(tgid) * Int(p.width)

    var shared_sums = stack_allocation[
        32, Float32, address_space = AddressSpace.SHARED
    ]()
    var shared_inv = stack_allocation[
        1, Float32, address_space = AddressSpace.SHARED
    ]()

    var acc = Float32(0.0)
    var i = tid
    while i < p.width:
        var v = Float32(x[unsafe_offset = row_base + Int(i)])
        acc = acc + v * v
        i += lsize

    acc = warp.sum(acc)
    var inv_rms: Float32
    if lsize <= 32:
        inv_rms = warp.broadcast(
            rsqrt(acc / Float32(p.width) + p.epsilon)
        )
    else:
        if sgi == 0:
            shared_sums[unsafe_offset = Int(lane)] = Float32(0.0)
        barrier()
        if lane == 0:
            shared_sums[unsafe_offset = Int(sgi)] = acc
        barrier()
        if sgi == 0:
            var total = warp.sum(shared_sums[unsafe_offset = Int(lane)])
            if lane == 0:
                shared_inv[unsafe_offset=0] = rsqrt(
                    total / Float32(p.width) + p.epsilon
                )
        barrier()
        inv_rms = shared_inv[unsafe_offset=0]

    var j = tid
    if p.weighted != 0:
        while j < p.width:
            var idx = row_base + Int(j)
            var scaled = BFloat16(Float32(x[unsafe_offset=idx]) * inv_rms)
            y[unsafe_offset=idx] = w[unsafe_offset = Int(j)] * scaled
            j += lsize
    else:
        while j < p.width:
            var idx = row_base + Int(j)
            y[unsafe_offset=idx] = BFloat16(
                Float32(x[unsafe_offset=idx]) * inv_rms
            )
            j += lsize


def main() raises:
    var out_dir = Path("/tmp/mojo_rmsnorm_export")
    if len(argv()) >= 2:
        out_dir = Path(argv()[1])

    # 1. NVIDIA CUDA sm_86 -> standalone PTX
    var nv_f32 = compile_info[
        mojo_rms_norm_f32, target = get_gpu_target["sm_86"](), emission_kind="asm"
    ]()
    var nv_bf16 = compile_info[
        mojo_rms_norm_bf16, target = get_gpu_target["sm_86"](), emission_kind="asm"
    ]()
    nv_f32.write_text(out_dir / "rmsnorm_f32_sm86.ptx")
    nv_bf16.write_text(out_dir / "rmsnorm_bf16_sm86.ptx")
    print("CUDA sm_86 PTX:", nv_f32.function_name, nv_f32.asm.byte_length(), "B;", nv_bf16.function_name, nv_bf16.asm.byte_length(), "B")

    # 2. AMD RDNA 4 gfx1201 -> standalone AMDGCN asm + object
    var amd_f32_s = compile_info[
        mojo_rms_norm_f32, target = get_gpu_target["gfx1201"](), emission_kind="asm"
    ]()
    var amd_bf16_s = compile_info[
        mojo_rms_norm_bf16, target = get_gpu_target["gfx1201"](), emission_kind="asm"
    ]()
    amd_f32_s.write_text(out_dir / "rmsnorm_f32_gfx1201.amdgcn")
    amd_bf16_s.write_text(out_dir / "rmsnorm_bf16_gfx1201.amdgcn")
    var amd_bf16_hsaco = compile_info[
        mojo_rms_norm_bf16, target = get_gpu_target["gfx1201"](), emission_kind="object"
    ]()
    (out_dir / "rmsnorm_bf16_gfx1201.hsaco").write_bytes(amd_bf16_hsaco.asm.as_bytes())
    print("RDNA 4 gfx1201:", amd_f32_s.function_name, amd_f32_s.asm.byte_length(), "B asm;", amd_bf16_hsaco.asm.byte_length(), "B hsaco")

    # 3. Apple Silicon M5 Metal 4 -> standalone AIR LLVM IR (.ll) + optimized bitcode (.air)
    var air_f32_ll = compile_info[
        mojo_rms_norm_f32, target = get_gpu_target["apple-m5-metal4"](), emission_kind="asm"
    ]()
    var air_bf16_ll = compile_info[
        mojo_rms_norm_bf16, target = get_gpu_target["apple-m5-metal4"](), emission_kind="asm"
    ]()
    air_f32_ll.write_text(out_dir / "rmsnorm_f32_m5.ll")
    air_bf16_ll.write_text(out_dir / "rmsnorm_bf16_m5.ll")
    var air_bf16_bc = compile_info[
        mojo_rms_norm_bf16, target = get_gpu_target["apple-m5-metal4"](), emission_kind="llvm-opt-bitcode"
    ]()
    (out_dir / "rmsnorm_bf16_m5.air").write_bytes(air_bf16_bc.asm.as_bytes())
    print("Apple M5 AIR:", air_f32_ll.function_name, air_f32_ll.asm.byte_length(), "B ll;", air_bf16_bc.asm.byte_length(), "B air")
