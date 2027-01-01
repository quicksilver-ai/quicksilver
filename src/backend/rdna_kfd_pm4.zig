// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 Quicksilver Contributors (Apache-2.0)
// Ported from ROCm/plasm 63fd4bb (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
//! Direct Linux AMDKFD PM4 Compute-Queue Transport for AMD RDNA 3.5 (`gfx1151`, Strix Halo) and
//! RDNA 4 (`gfx1201`, Navi 48 / Radeon AI PRO R9700).
//!
//! Ported from `ROCm/plasm` `63fd4bb` (`arch/gfx1151/runtime/kfd.asm` + `arch/gfx1201/runtime/kfd.asm`,
//! MIT-licensed AMD reference) using ONLY public Linux kernel UAPI (`include/uapi/linux/kfd_ioctl.h`,
//! `include/uapi/drm/amdgpu_drm.h`, `amdgpu/nvd.h`, `gc_11_5_0_offset.h`):
//!   - Direct `KFD_QUEUE_TYPE_COMPUTE` (PM4) ring buffer with SH register caching (`COMPUTE_PGM_LO/HI`,
//!     `COMPUTE_PGM_RSRC1/2`, per-kernel `COMPUTE_PGM_RSRC3` on gfx12, `COMPUTE_NUM_THREAD_X/Y/Z`)
//!     and auto-kick at dispatch #16 & every 64.
//!   - Dependent inter-dispatch barriers emit `CS_PARTIAL_FLUSH + ACQUIRE_MEM(SEQ|GL1_INV|GLV_INV|GLK_INV|GLK_WB)`
//!     (`0x000103C0` on gfx11.5; `0x000101C0` on gfx12) — avoiding ROCr AQL MEC GL2 cache flushes while preserving strict L1/L0/scalar
//!     coherency across dependent shaders and full `GL2_WB|GL2_INV` (`0x0001C3F1`) at batch boundaries.
//!   - Direct ELF64 HSACO loader (`PT_LOAD` segments in executable unified GPUVM + `.kd` symbol table;
//!     relocations and integer overflows refused fail-closed).
//!   - On discrete `gfx1201`, requires Large-BAR (`HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC`) before `ACQUIRE_VM`,
//!     requires HDP flush page (`KFD_MEM_MMIO_REMAP`, cleanly unmapped/freed on teardown), runs DRM syncobj +
//!     `AMDGPU_GEM_VA` timeline fence before `ACQUIRE_VM`, and supports `ROCR_VISIBLE_DEVICES` numeric ordinal selection.
//!   - Pure PM4 ring encoder & ELF64 parser compile and unit-test headlessly on every OS/arch; live
//!     `/dev/kfd` ioctls are gated to 64-bit Linux (`gfx1151` / `gfx1201`). Under `auto`, ROCr HSA AQL
//!     fallback applies only to pre-`AMDKFD_IOC_ACQUIRE_VM` rejection (unsupported chip, missing Large-BAR
//!     on `gfx1201`, CWSR bounds, non-numeric `ROCR_VISIBLE_DEVICES`, or unopenable `/dev/kfd`/`renderD`);
//!     once `ACQUIRE_VM` succeeds, any later PM4 init error fails closed (set `QUICKSILVER_RDNA_BACKEND=aql`).

const std = @import("std");
const builtin = @import("builtin");
const kfd_c = @import("qs_rdna_kfd_c");
const types = @import("../types.zig");
const hal = @import("backend.zig");
const hsa = @import("hsa_api.zig");
const monotonicNs = @import("completer.zig").monotonicNs;

const Error = types.Error;
const alloc = std.heap.c_allocator;

// ============================================================================
// Public Linux AMDKFD Memory Flags & PM4 Encodings (gfx11.5 / gfx12)
// ============================================================================

pub const KFD_MEM_VRAM: u32 = 0x0000_0001;
pub const KFD_MEM_GTT: u32 = 0x0000_0002;
pub const KFD_MEM_UNCACHED: u32 = 0x0200_0000;
pub const KFD_MEM_COHERENT: u32 = 0x0400_0000;
pub const KFD_MEM_NO_SUBSTITUTE: u32 = 0x1000_0000;
pub const KFD_MEM_PUBLIC: u32 = 0x2000_0000;
pub const KFD_MEM_EXECUTABLE: u32 = 0x4000_0000;
pub const KFD_MEM_WRITABLE: u32 = 0x8000_0000;

pub const KFD_ALLOC_GTT_COHERENT: u32 = KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED;
pub const KFD_ALLOC_GTT_EXEC: u32 = KFD_ALLOC_GTT_COHERENT | KFD_MEM_EXECUTABLE;
pub const KFD_ALLOC_VRAM_PUBLIC: u32 = KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE;
pub const KFD_ALLOC_VRAM_EXEC: u32 = KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE;
pub const KFD_ALLOC_CWSR: u32 = KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_COHERENT;

pub const KFD_RING_BYTES: usize = 0x80000; // 512 KiB = 131,072 dwords
pub const KFD_RING_DWORDS: usize = KFD_RING_BYTES / 4;
pub const KFD_RING_MASK_DW: usize = KFD_RING_DWORDS - 1;
pub const KFD_RING_CHUNK_DW: usize = 64;
pub const KFD_RING_DISPATCH_MAX_DW: usize = 35;
pub const KFD_RING_FENCE_DW: usize = 10;
pub const KFD_RING_RESERVE_DW: usize = 192; // covers DISPATCH_MAX_DW (35) + wrap pad (<=63) + FENCE_DW (10)
pub const KFD_DOORBELL_REKNOCK_NS: i128 = 10 * std.time.ns_per_ms;
pub const KFD_CWSR_WINDOW: usize = 0x0200_0000; // 32 MiB
pub const KFD_DOORBELL_SLICE: usize = 0x2000; // 8 KiB
pub const WAVES_PER_CU_GFX11: u64 = 32;
pub const DEBUGGER_BYTES_PER_WAVE: u64 = 32;

// PM4 SH register offsets relative to SET_SH_REG_START (0x2C00) — gc_11_5_0_offset.h
pub const SH_COMPUTE_START_X: u32 = 0x0204;
pub const SH_COMPUTE_NUM_THREAD_X: u32 = 0x0207;
pub const SH_COMPUTE_PGM_LO: u32 = 0x020C;
pub const SH_COMPUTE_PGM_RSRC1: u32 = 0x0212;
pub const SH_COMPUTE_RESOURCE_LIMITS: u32 = 0x0215;
pub const SH_COMPUTE_TMPRING_SIZE: u32 = 0x0218;
pub const SH_COMPUTE_RESTART_X: u32 = 0x021B;
pub const SH_COMPUTE_PGM_RSRC3: u32 = 0x0228;
pub const SH_COMPUTE_USER_DATA_0: u32 = 0x0240;

// PM4 packet headers (nvd.h PACKET3(op, n) = 3<<30 | n<<16 | op<<8; +2 = compute shader type)
pub const PM4_NOP_1DW: u32 = 0xFFFF_1000;
pub const PM4_SET_SH_REG_1: u32 = 0xC001_7602;
pub const PM4_SET_SH_REG_2: u32 = 0xC002_7602;
pub const PM4_SET_SH_REG_3: u32 = 0xC003_7602;
pub const PM4_SET_SH_REG_8: u32 = 0xC008_7602;
pub const PM4_EVENT_WRITE_CS_FLUSH: u32 = 0xC000_4600;
pub const PM4_CS_PARTIAL_FLUSH_DW: u32 = 0x0000_0407; // EVENT_TYPE=CS_PARTIAL_FLUSH(7) | EVENT_INDEX(4)
pub const PM4_CS_PARTIAL_FLUSH_DW_GFX12: u32 = 0x8000_0407;
pub const PM4_GCR_BAR_GFX12: u32 = 0x0001_01C0;
pub const PM4_RELEASE_MEM_DW1_GFX12: u32 = 0x0660_0514;
pub const PM4_ACQUIRE_MEM_HDR: u32 = 0xC006_5800;
/// Inter-dispatch barrier on gfx11.5: SEQ(1) | GL1_INV | GLV_INV | GLK_INV | GLK_WB (no GL2 flush!).
pub const PM4_GCR_BAR_GFX115: u32 = 0x0001_03C0;
/// Batch-boundary / host-visible acquire on gfx11.5: full gfx_v11_0_emit_mem_sync + GLK_WB + SEQ(1).
pub const PM4_GCR_SYS_GFX115: u32 = 0x0001_C3F1;
pub const PM4_RELEASE_MEM_HDR: u32 = 0xC006_4900;
/// RELEASE_MEM dw1: CACHE_FLUSH_AND_INV_TS(0x14) | INDEX(5) | GLM_WB | GLM_INV | GL2_WB | SEQ | CACHE_POLICY(3)<<25.
pub const PM4_RELEASE_MEM_DW1: u32 = 0x0660_3514;
/// RELEASE_MEM dw2: DATA_SEL(2) = 64-bit immediate, INT_SEL(0), DST_SEL(0) memory.
pub const PM4_RELEASE_MEM_DW2: u32 = 0x4000_0000;
pub const PM4_DISPATCH_DIRECT_SC: u32 = 0xC003_1502;
/// COMPUTE_SHADER_EN(b0) | FORCE_START_AT_000(b2) | CS_W32_EN(b15) — gc_11_5_0_sh_mask.h.
pub const PM4_DISPATCH_INIT_WAVE32: u32 = 0x0000_8005;

pub const BarrierKind = enum(u8) {
    none = 0,
    bar = 1,
    sys = 2,
};

// ============================================================================
// Pure PM4 Ring Encoder (OS-independent; headlessly testable on macOS & Linux)
// ============================================================================

pub const KernelDesc = struct {
    desc_va: u64,
    entry_va_shr8: u64,
    rsrc1: u32,
    rsrc2_base: u32,
    rsrc3: u32 = 0x0000_0010,
    static_lds: u32,
    private_seg: u32,
    kernarg_size: u32,
};

inline fn storeFence() void {
    // Full sequentially-consistent atomic RMW on a stack word emits a hardware
    // store/load fence (`xchg` / `dmb ish`) without inline assembly (`FS-N6`).
    var fence_word: u32 = 0;
    _ = @atomicRmw(u32, &fence_word, .Xchg, 1, .seq_cst);
}

pub const Pm4Ring = struct {
    ring: [*]volatile u32,
    ring_dwords: usize,
    ring_mask: usize,
    wptr_ptr: *volatile u64,
    rptr_ptr: *const volatile u64,
    doorbell_ptr: *volatile u64,
    sig_ptr: *volatile u64,
    sig_va: u64,
    is_gfx12: bool = false,
    hdp_ptr: ?*volatile u32 = null,

    wptr: u64 = 0,
    last_published_wptr: u64 = 0,
    last_fence_wptr: u64 = 0,
    queued_disps: u32 = 0,
    last_desc_va: u64 = 0,
    last_lds_bytes: u32 = 0xFFFF_FFFF,
    last_bx: u32 = 0,
    last_by: u32 = 1,
    last_bz: u32 = 1,

    pub fn readSignal(self: *const Pm4Ring) u64 {
        return @atomicLoad(u64, @volatileCast(self.sig_ptr), .acquire);
    }

    pub fn chunkDwords(self: *const Pm4Ring) usize {
        return @min(KFD_RING_CHUNK_DW, self.ring_dwords / 4);
    }

    pub fn reserveDwords(self: *const Pm4Ring) usize {
        return @min(KFD_RING_RESERVE_DW, self.ring_dwords / 2);
    }

    pub fn emitInitPackets(self: *Pm4Ring) void {
        const r = self.ring;
        // Verbatim ROCm/plasm 63fd4bb arch/gfx1151/runtime/kfd.asm:1010-1047 (32 dwords)
        r[0] = PM4_SET_SH_REG_1;
        r[1] = SH_COMPUTE_PGM_RSRC3;
        r[2] = 0x0000_0010;

        r[3] = PM4_SET_SH_REG_1;
        r[4] = SH_COMPUTE_TMPRING_SIZE;
        r[5] = 0;

        r[6] = PM4_SET_SH_REG_3;
        r[7] = SH_COMPUTE_RESTART_X;
        r[8] = 0;
        r[9] = 0;
        r[10] = 0;

        r[11] = PM4_SET_SH_REG_1;
        r[12] = SH_COMPUTE_RESOURCE_LIMITS;
        r[13] = 0;

        r[14] = PM4_SET_SH_REG_8;
        r[15] = SH_COMPUTE_START_X;
        r[16] = 0;
        r[17] = 0;
        r[18] = 0;
        r[19] = 0;
        r[20] = 1;
        r[21] = 1;
        r[22] = 0;
        r[23] = 0;

        r[24] = PM4_ACQUIRE_MEM_HDR;
        r[25] = 0;
        r[26] = 0xFFFF_FFFF;
        r[27] = 0x00FF_FFFF;
        r[28] = 0;
        r[29] = 0;
        r[30] = 10;
        r[31] = PM4_GCR_SYS_GFX115;

        self.wptr = 32;
        self.last_published_wptr = 0;
        self.last_fence_wptr = 0;
        self.queued_disps = 0;
        self.last_desc_va = 0;
        self.last_lds_bytes = 0xFFFF_FFFF;
        self.last_bx = 0;
        self.last_by = 1;
        self.last_bz = 1;
    }

    /// Publishes `self.wptr` to the GPU (caller MUST hold `Context.ring_mu`).
    pub fn kick(self: *Pm4Ring) void {
        self.last_published_wptr = self.wptr;
        self.ringDoorbellPublished();
    }

    /// Flushes HDP (on discrete gfx12: store fence, write 1, full fence) and rings the doorbell
    /// ONLY with `last_published_wptr` so concurrent waiters never publish half-encoded dispatches
    /// early (caller MUST hold `Context.ring_mu`).
    /// The stores are atomic with release order: a reader that sees the doorbell sees the packets
    /// before it. On x86-64 they are plain `mov`s; `storeFence` orders them for the GPU.
    pub fn ringDoorbellPublished(self: *Pm4Ring) void {
        storeFence();
        if (self.hdp_ptr) |hdp| {
            @atomicStore(u32, hdp, 1, .release);
            storeFence();
        }
        @atomicStore(u64, self.wptr_ptr, self.last_published_wptr, .release);
        storeFence();
        @atomicStore(u64, self.doorbell_ptr, self.last_published_wptr, .release);
        storeFence();
    }

    /// Computes the wrap-padded `wptr` when the ring tail has fewer than `contiguous_dw` dwords.
    pub fn paddedWptr(self: *const Pm4Ring, contiguous_dw: usize) u64 {
        const pos: usize = @intCast(self.wptr & self.ring_mask);
        if (pos > self.ring_dwords - contiguous_dw) {
            return self.wptr + (self.ring_dwords - pos);
        }
        return self.wptr;
    }

    /// Minimum GPU signal position (`end_wptr`) required before writing a dispatch plus its
    /// trailing fence headroom (accounting for wrap-boundary NOP padding).
    pub fn appendNeededSig(self: *const Pm4Ring) u64 {
        const pw = self.paddedWptr(self.chunkDwords());
        const limit: u64 = @as(u64, self.ring_dwords) - 1;
        return (pw + @as(u64, self.reserveDwords())) -| limit;
    }

    /// Minimum GPU signal position (`end_wptr`) required before writing a 10-DW fence packet
    /// (accounting for wrap-boundary NOP padding).
    pub fn fenceNeededSig(self: *const Pm4Ring) u64 {
        const pw = self.paddedWptr(KFD_RING_FENCE_DW);
        const limit: u64 = @as(u64, self.ring_dwords) - 1;
        return (pw + @as(u64, KFD_RING_FENCE_DW)) -| limit;
    }

    /// Reserves a contiguous `contiguous_dw`-dword window in the ring (padding the tail with
    /// `PM4_NOP_1DW` on wrap). Returns `null` if the live GPU signal has not yet reached the
    /// required reclaim position.
    pub fn ringTake(self: *Pm4Ring, contiguous_dw: usize, reserve_dw: usize) ?struct { base: [*]volatile u32, start_wptr: u64 } {
        var cur = self.wptr;
        var pos: usize = @intCast(cur & self.ring_mask);
        var pad_dw: usize = 0;
        if (pos > self.ring_dwords - contiguous_dw) {
            pad_dw = self.ring_dwords - pos;
        }
        const pw = cur + pad_dw;
        const limit: u64 = @as(u64, self.ring_dwords) - 1;
        const needed = (pw + @as(u64, reserve_dw)) -| limit;
        if (self.readSignal() < needed) return null;
        if (pad_dw > 0) {
            for (0..pad_dw) |i| {
                self.ring[pos + i] = PM4_NOP_1DW;
            }
            cur = pw;
            pos = 0;
        }
        return .{ .base = self.ring + pos, .start_wptr = cur };
    }

    /// Appends one direct PM4 compute dispatch into the ring. Returns `false` if the ring needs a
    /// reclaim wait first (`ringTake` returned `null`).
    pub fn tryEnqueue(
        self: *Pm4Ring,
        kd: KernelDesc,
        kernarg_va: u64,
        grid_blocks: [3]u32,
        block: [3]u32,
        dynamic_lds: u32,
        barrier: BarrierKind,
        auto_kick: bool,
    ) bool {
        const slot = self.ringTake(self.chunkDwords(), self.reserveDwords()) orelse return false;
        const b = slot.base;
        var n: usize = 0;

        // Barrier / Acquire logic (verbatim kfd.asm:1233-1260)
        if (self.queued_disps == 0) {
            b[n + 0] = PM4_ACQUIRE_MEM_HDR;
            b[n + 1] = 0;
            b[n + 2] = 0xFFFF_FFFF;
            b[n + 3] = 0x00FF_FFFF;
            b[n + 4] = 0;
            b[n + 5] = 0;
            b[n + 6] = 10;
            b[n + 7] = PM4_GCR_SYS_GFX115;
            n += 8;
        } else switch (barrier) {
            .none => {},
            .bar => {
                b[n + 0] = PM4_EVENT_WRITE_CS_FLUSH;
                b[n + 1] = if (self.is_gfx12) PM4_CS_PARTIAL_FLUSH_DW_GFX12 else PM4_CS_PARTIAL_FLUSH_DW;
                b[n + 2] = PM4_ACQUIRE_MEM_HDR;
                b[n + 3] = 0;
                b[n + 4] = 0xFFFF_FFFF;
                b[n + 5] = 0x00FF_FFFF;
                b[n + 6] = 0;
                b[n + 7] = 0;
                b[n + 8] = 10;
                b[n + 9] = if (self.is_gfx12) PM4_GCR_BAR_GFX12 else PM4_GCR_BAR_GFX115;
                n += 10;
            },
            .sys => {
                b[n + 0] = PM4_EVENT_WRITE_CS_FLUSH;
                b[n + 1] = if (self.is_gfx12) PM4_CS_PARTIAL_FLUSH_DW_GFX12 else PM4_CS_PARTIAL_FLUSH_DW;
                b[n + 2] = PM4_ACQUIRE_MEM_HDR;
                b[n + 3] = 0;
                b[n + 4] = 0xFFFF_FFFF;
                b[n + 5] = 0x00FF_FFFF;
                b[n + 6] = 0;
                b[n + 7] = 0;
                b[n + 8] = 10;
                b[n + 9] = PM4_GCR_SYS_GFX115;
                n += 10;
            },
        }

        // SH register cache: COMPUTE_PGM_LO/HI + RSRC1/2 (+ RSRC3 on gfx12)
        const eff_lds: u32 = kd.static_lds + dynamic_lds;
        if (kd.desc_va != self.last_desc_va or eff_lds != self.last_lds_bytes) {
            self.last_desc_va = kd.desc_va;
            self.last_lds_bytes = eff_lds;

            b[n + 0] = PM4_SET_SH_REG_2;
            b[n + 1] = SH_COMPUTE_PGM_LO;
            b[n + 2] = @truncate(kd.entry_va_shr8);
            b[n + 3] = @truncate(kd.entry_va_shr8 >> 32);
            n += 4;

            const lds_blocks: u32 = ((eff_lds + 511) >> 9) & 0x1FF;
            const rsrc2: u32 = (kd.rsrc2_base & ~(@as(u32, 0x1FF) << 15)) | (lds_blocks << 15);
            b[n + 0] = PM4_SET_SH_REG_2;
            b[n + 1] = SH_COMPUTE_PGM_RSRC1;
            b[n + 2] = kd.rsrc1;
            b[n + 3] = rsrc2;
            n += 4;

            if (self.is_gfx12) {
                b[n + 0] = PM4_SET_SH_REG_1;
                b[n + 1] = SH_COMPUTE_PGM_RSRC3;
                b[n + 2] = kd.rsrc3;
                n += 3;
            }
        }

        // COMPUTE_USER_DATA_0/1 = kernarg_va
        b[n + 0] = PM4_SET_SH_REG_2;
        b[n + 1] = SH_COMPUTE_USER_DATA_0;
        b[n + 2] = @truncate(kernarg_va);
        b[n + 3] = @truncate(kernarg_va >> 32);
        n += 4;

        // SH register cache: COMPUTE_NUM_THREAD_X/Y/Z
        if (block[1] != self.last_by or block[2] != self.last_bz) {
            self.last_bx = block[0];
            self.last_by = block[1];
            self.last_bz = block[2];
            b[n + 0] = PM4_SET_SH_REG_3;
            b[n + 1] = SH_COMPUTE_NUM_THREAD_X;
            b[n + 2] = block[0];
            b[n + 3] = block[1];
            b[n + 4] = block[2];
            n += 5;
        } else if (block[0] != self.last_bx) {
            self.last_bx = block[0];
            b[n + 0] = PM4_SET_SH_REG_1;
            b[n + 1] = SH_COMPUTE_NUM_THREAD_X;
            b[n + 2] = block[0];
            n += 3;
        }

        // DISPATCH_DIRECT(num_wg_x, num_wg_y, num_wg_z, Wave32)
        b[n + 0] = PM4_DISPATCH_DIRECT_SC;
        b[n + 1] = grid_blocks[0];
        b[n + 2] = grid_blocks[1];
        b[n + 3] = grid_blocks[2];
        b[n + 4] = PM4_DISPATCH_INIT_WAVE32;
        n += 5;

        self.wptr = slot.start_wptr + n;
        self.queued_disps += 1;
        if (auto_kick and (self.queued_disps == 16 or (self.queued_disps & 63) == 0)) {
            self.kick();
        } else if (self.is_gfx12) {
            // A2: explicit store fence before ring_mu unlock so any subsequent thread ringing
            // the doorbell + flushing HDP observes all CPU writes to the ring buffer first.
            storeFence();
        }
        return true;
    }

    /// Appends `CS_PARTIAL_FLUSH + RELEASE_MEM` writing its own monotonic 64-bit `end_wptr`
    /// directly to `sig_va`, kicks the doorbell, and returns `end_wptr`.
    pub fn emitFenceAndKick(self: *Pm4Ring) ?u64 {
        const slot = self.ringTake(KFD_RING_FENCE_DW, KFD_RING_FENCE_DW) orelse return null;
        const b = slot.base;
        const end_wptr: u64 = slot.start_wptr + KFD_RING_FENCE_DW;

        b[0] = PM4_EVENT_WRITE_CS_FLUSH;
        b[1] = if (self.is_gfx12) PM4_CS_PARTIAL_FLUSH_DW_GFX12 else PM4_CS_PARTIAL_FLUSH_DW;

        b[2] = PM4_RELEASE_MEM_HDR;
        b[3] = if (self.is_gfx12) PM4_RELEASE_MEM_DW1_GFX12 else PM4_RELEASE_MEM_DW1;
        b[4] = PM4_RELEASE_MEM_DW2;
        b[5] = @truncate(self.sig_va);
        b[6] = @truncate(self.sig_va >> 32);
        b[7] = @truncate(end_wptr);
        b[8] = @truncate(end_wptr >> 32);
        b[9] = 0;

        self.wptr = end_wptr;
        self.last_fence_wptr = end_wptr;
        self.queued_disps = 0;
        self.kick();
        return end_wptr;
    }
};

// ============================================================================
// Pure ELF64 HSACO Parser (OS-independent; zero relocations, strict validation)
// ============================================================================

pub const ParsedHsaco = struct {
    pub const Segment = struct {
        file_off: usize,
        file_sz: usize,
        vaddr: u64,
        mem_sz: usize,
    };

    pub const Symbol = struct {
        name: []const u8,
        vaddr: u64,
    };

    image_span: usize,
    segments: std.ArrayList(Segment),
    symbols: std.ArrayList(Symbol),
    strtab_copy: []u8,

    pub fn deinit(self: *ParsedHsaco, a: std.mem.Allocator) void {
        self.segments.deinit(a);
        self.symbols.deinit(a);
        a.free(self.strtab_copy);
    }

    pub fn findKdVaddr(self: *const ParsedHsaco, kernel_name: []const u8) ?u64 {
        for (self.symbols.items) |sym| {
            if (sym.name.len == kernel_name.len + 3 and
                std.mem.startsWith(u8, sym.name, kernel_name) and
                std.mem.endsWith(u8, sym.name, ".kd"))
            {
                return sym.vaddr;
            }
        }
        return null;
    }
};

fn readIntAt(comptime T: type, bytes: []const u8, off: usize) Error!T {
    if (off > bytes.len or bytes.len - off < @sizeOf(T)) return Error.PipelineCompileFailed;
    return std.mem.readInt(T, bytes[off..][0..@sizeOf(T)], .little);
}

pub fn parseHsacoElf(a: std.mem.Allocator, bytes: []const u8) Error!ParsedHsaco {
    if (bytes.len < 64) return Error.PipelineCompileFailed;
    if (bytes[0] != 0x7f or bytes[1] != 'E' or bytes[2] != 'L' or bytes[3] != 'F') return Error.PipelineCompileFailed;
    if (bytes[4] != 2 or bytes[5] != 1) return Error.PipelineCompileFailed; // ELF64, little-endian
    const e_machine = try readIntAt(u16, bytes, 18);
    if (e_machine != 224) return Error.PipelineCompileFailed; // EM_AMDGPU = 224

    const e_phoff = try readIntAt(u64, bytes, 32);
    const e_shoff = try readIntAt(u64, bytes, 40);
    const e_phentsize = try readIntAt(u16, bytes, 54);
    const e_phnum = try readIntAt(u16, bytes, 56);
    const e_shentsize = try readIntAt(u16, bytes, 58);
    const e_shnum = try readIntAt(u16, bytes, 60);
    if (e_phentsize < 56 or e_shentsize < 64 or e_phnum == 0 or e_shnum == 0) return Error.PipelineCompileFailed;

    var segments: std.ArrayList(ParsedHsaco.Segment) = .empty;
    errdefer segments.deinit(a);

    var max_vaddr_end: u64 = 0;
    for (0..e_phnum) |i| {
        const ph_step = std.math.mul(u64, @as(u64, i), e_phentsize) catch return Error.PipelineCompileFailed;
        const ph_off64 = std.math.add(u64, e_phoff, ph_step) catch return Error.PipelineCompileFailed;
        const off: usize = std.math.cast(usize, ph_off64) orelse return Error.PipelineCompileFailed;
        if (off > bytes.len or bytes.len - off < e_phentsize) return Error.PipelineCompileFailed;
        const p_type = try readIntAt(u32, bytes, off + 0);
        if (p_type != 1) continue; // PT_LOAD
        const p_offset = try readIntAt(u64, bytes, off + 8);
        const p_vaddr = try readIntAt(u64, bytes, off + 16);
        const p_filesz = try readIntAt(u64, bytes, off + 32);
        const p_memsz = try readIntAt(u64, bytes, off + 40);
        if (p_filesz > p_memsz) return Error.PipelineCompileFailed;
        const foff = std.math.cast(usize, p_offset) orelse return Error.PipelineCompileFailed;
        const fsz = std.math.cast(usize, p_filesz) orelse return Error.PipelineCompileFailed;
        const msz = std.math.cast(usize, p_memsz) orelse return Error.PipelineCompileFailed;
        if (foff > bytes.len or bytes.len - foff < fsz) return Error.PipelineCompileFailed;
        const vend = std.math.add(u64, p_vaddr, p_memsz) catch return Error.PipelineCompileFailed;
        if (vend > max_vaddr_end) max_vaddr_end = vend;
        segments.append(a, .{ .file_off = foff, .file_sz = fsz, .vaddr = p_vaddr, .mem_sz = msz }) catch return Error.OutOfMemory;
    }
    if (segments.items.len == 0 or max_vaddr_end == 0) return Error.PipelineCompileFailed;
    const span = std.math.cast(usize, max_vaddr_end) orelse return Error.PipelineCompileFailed;

    // Scan section headers: reject any relocation section (SHT_REL=9, SHT_RELA=4), locate SHT_DYNSYM(11) or SHT_SYMTAB(2).
    var sym_sh_off: usize = 0;
    var sym_sh_sz: usize = 0;
    var sym_sh_entsize: usize = 0;
    var sym_sh_link: u32 = 0;
    var sym_is_dynsym = false;

    for (0..e_shnum) |i| {
        const sh_step = std.math.mul(u64, @as(u64, i), e_shentsize) catch return Error.PipelineCompileFailed;
        const sh_off64 = std.math.add(u64, e_shoff, sh_step) catch return Error.PipelineCompileFailed;
        const off: usize = std.math.cast(usize, sh_off64) orelse return Error.PipelineCompileFailed;
        if (off > bytes.len or bytes.len - off < e_shentsize) return Error.PipelineCompileFailed;
        const sh_type = try readIntAt(u32, bytes, off + 4);
        const sh_offset = try readIntAt(u64, bytes, off + 24);
        const sh_size = try readIntAt(u64, bytes, off + 32);
        const sh_link = try readIntAt(u32, bytes, off + 40);
        const sh_entsize = try readIntAt(u64, bytes, off + 56);
        if ((sh_type == 4 or sh_type == 9) and sh_size > 0) {
            return hsa.fail(Error.PipelineCompileFailed, "HSACO contains unsupported relocations (sh_type={d})", .{sh_type});
        }
        if (sh_type == 11 or (sh_type == 2 and !sym_is_dynsym)) {
            sym_sh_off = std.math.cast(usize, sh_offset) orelse return Error.PipelineCompileFailed;
            sym_sh_sz = std.math.cast(usize, sh_size) orelse return Error.PipelineCompileFailed;
            sym_sh_entsize = std.math.cast(usize, sh_entsize) orelse return Error.PipelineCompileFailed;
            sym_sh_link = sh_link;
            if (sh_type == 11) sym_is_dynsym = true;
        }
    }
    if (sym_sh_sz == 0 or sym_sh_entsize < 24 or sym_sh_link >= e_shnum) return Error.PipelineCompileFailed;
    if (sym_sh_off > bytes.len or bytes.len - sym_sh_off < sym_sh_sz) return Error.PipelineCompileFailed;

    const str_step = std.math.mul(u64, @as(u64, sym_sh_link), e_shentsize) catch return Error.PipelineCompileFailed;
    const str_hdr_off64 = std.math.add(u64, e_shoff, str_step) catch return Error.PipelineCompileFailed;
    const str_hdr_off: usize = std.math.cast(usize, str_hdr_off64) orelse return Error.PipelineCompileFailed;
    if (str_hdr_off > bytes.len or bytes.len - str_hdr_off < e_shentsize) return Error.PipelineCompileFailed;
    const str_off = std.math.cast(usize, try readIntAt(u64, bytes, str_hdr_off + 24)) orelse return Error.PipelineCompileFailed;
    const str_sz = std.math.cast(usize, try readIntAt(u64, bytes, str_hdr_off + 32)) orelse return Error.PipelineCompileFailed;
    if (str_off > bytes.len or bytes.len - str_off < str_sz or str_sz == 0) return Error.PipelineCompileFailed;

    const strtab_copy = a.dupe(u8, bytes[str_off .. str_off + str_sz]) catch return Error.OutOfMemory;
    errdefer a.free(strtab_copy);

    var symbols: std.ArrayList(ParsedHsaco.Symbol) = .empty;
    errdefer symbols.deinit(a);

    const n_syms = sym_sh_sz / sym_sh_entsize;
    for (0..n_syms) |si| {
        const entry_step = std.math.mul(usize, si, sym_sh_entsize) catch return Error.PipelineCompileFailed;
        const entry_off = std.math.add(usize, sym_sh_off, entry_step) catch return Error.PipelineCompileFailed;
        if (entry_off > bytes.len or bytes.len - entry_off < sym_sh_entsize) return Error.PipelineCompileFailed;
        const st_name = try readIntAt(u32, bytes, entry_off + 0);
        const st_value = try readIntAt(u64, bytes, entry_off + 8);
        if (st_name == 0 or st_name >= strtab_copy.len) continue;
        const name_slice = std.mem.sliceTo(strtab_copy[st_name..], 0);
        if (!std.mem.endsWith(u8, name_slice, ".kd")) continue;
        const kd_end = std.math.add(u64, st_value, 64) catch return Error.PipelineCompileFailed;
        if (kd_end > max_vaddr_end) return Error.PipelineCompileFailed;
        symbols.append(a, .{ .name = name_slice, .vaddr = st_value }) catch return Error.OutOfMemory;
    }

    return .{
        .image_span = span,
        .segments = segments,
        .symbols = symbols,
        .strtab_copy = strtab_copy,
    };
}

/// Validates and decodes an AMDHSA v3/v5 64-byte `kernel_descriptor_t` located at `desc_va`.
pub fn decodeKernelDescriptor(desc_va: u64, desc_bytes: *const [64]u8) Error!KernelDesc {
    const lds = std.mem.readInt(u32, desc_bytes[0..4], .little);
    const priv = std.mem.readInt(u32, desc_bytes[4..8], .little);
    const ka_sz = std.mem.readInt(u32, desc_bytes[8..12], .little);
    const entry_off = std.mem.readInt(i64, desc_bytes[16..24], .little);
    const rsrc3 = std.mem.readInt(u32, desc_bytes[44..48], .little);
    const rsrc1 = std.mem.readInt(u32, desc_bytes[48..52], .little);
    const rsrc2 = std.mem.readInt(u32, desc_bytes[52..56], .little);
    const kcp = std.mem.readInt(u16, desc_bytes[56..58], .little);

    if (priv != 0) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel descriptor has non-zero private_segment_fixed_size ({d})", .{priv});
    }
    if (lds > 65536) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel descriptor static LDS ({d}) exceeds 64 KiB", .{lds});
    }
    // Require Wave32 (bit 10) + ENABLE_SGPR_KERNARG_SEGMENT_PTR (bit 3) ONLY (`kcp & 0x003F == 0x0008`),
    // paired with `USER_SGPR_COUNT = 2` (`rsrc2 & 0x3F == 0x04`).
    if ((kcp & 0x0400) == 0) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel descriptor is not Wave32 (kcp=0x{x})", .{kcp});
    }
    if ((kcp & 0x003F) != 0x0008) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel descriptor user-SGPR flags unsupported (kcp=0x{x}, expected kernarg-ptr only)", .{kcp});
    }
    if ((rsrc2 & 0x3F) != 0x04) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel descriptor requires unsupported SGPR setup (rsrc2=0x{x})", .{rsrc2});
    }
    const entry_va: u64 = if (entry_off >= 0)
        std.math.add(u64, desc_va, @intCast(entry_off)) catch return Error.PipelineCompileFailed
    else
        std.math.sub(u64, desc_va, @intCast(-entry_off)) catch return Error.PipelineCompileFailed;
    if ((entry_va & 0xFF) != 0) {
        return hsa.fail(Error.PipelineCompileFailed, "PM4 kernel entry VA 0x{x} is not 256-byte aligned", .{entry_va});
    }
    return .{
        .desc_va = desc_va,
        .entry_va_shr8 = entry_va >> 8,
        .rsrc1 = rsrc1,
        .rsrc2_base = rsrc2,
        .rsrc3 = rsrc3,
        .static_lds = lds,
        .private_seg = priv,
        .kernarg_size = ka_sz,
    };
}

// ============================================================================
// Live Linux AMDKFD PM4 Context (64-bit Linux gfx1151 only)
// ============================================================================

pub const GpuAlloc = struct {
    va: u64,
    size: usize,
    handle: u64,
    cpu_mapped: bool,
};

pub const HsacoModule = struct {
    mem: GpuAlloc,
    parsed: ParsedHsaco,

    pub fn lookup(self: *const HsacoModule, fn_name: []const u8) Error!KernelDesc {
        const rel_va = self.parsed.findKdVaddr(fn_name) orelse {
            return hsa.fail(Error.FunctionNotFound, "PM4 HSACO symbol '{s}.kd' not found", .{fn_name});
        };
        const desc_va = self.mem.va + rel_va;
        const ptr: *const [64]u8 = @ptrFromInt(desc_va);
        return decodeKernelDescriptor(desc_va, ptr);
    }
};

const is_linux_x64 = (builtin.os.tag == .linux and builtin.cpu.arch == .x86_64);

pub const Context = struct {
    fd_kfd: i32 = -1,
    fd_drm: i32 = -1,
    gpu_id: u32 = 0,
    queue_id: u32 = 0,
    has_queue: bool = false,
    mem_event_id: u32 = 0,
    mem_event_ok: bool = false,

    doorbell_map: ?[*]align(4096) u8 = null,
    hdp_map: ?*anyopaque = null,
    hdp_handle: u64 = 0,
    ring_mem: GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
    eop_mem: GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
    ptrs_mem: GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
    sig_mem: GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
    cwsr_mem: GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },

    alloc_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Short-lived ring lock owned solely by `Context` (acquired and released inside `append`
    /// and `fence`, NEVER held across caller code and NEVER blocked on by `wait`).
    ring_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    va_cursor: u64 = 0x0000_0010_0240_0000,

    pm4: Pm4Ring = undefined,
    /// Highest ring position (`end_wptr`) whose wait timed out. Queue is stalled while
    /// `pm4.readSignal() < failed_at`. Never cleared by software; recovers only if the GPU
    /// catches up past `failed_at` (while `vm_faulted` and `abandoned_unfenced` stay permanently
    /// fatal until process exit).
    failed_at: std.atomic.Value(u64) = .init(0),
    vm_faulted: std.atomic.Value(bool) = .init(false),
    /// Permanently disables this PM4 queue until process exit when a command buffer with launches
    /// already in the ring ends without a fence that was waited for or reported as status `-2`
    /// (B1: prevents late ring recovery from executing abandoned packets into released holds).
    abandoned_unfenced: std.atomic.Value(bool) = .init(false),
    last_fault_va: std.atomic.Value(u64) = .init(0),
    /// The highest signal that anybody has seen, and when. All contexts share this ring, so a long
    /// job of another one is no hang of this one as long as the signal moves.
    progress_sig: std.atomic.Value(u64) = .init(0),
    progress_ns: std.atomic.Value(u64) = .init(0),

    /// When a wait that began at `start_ns` is over. Every new signal starts the time limit again.
    fn deadlineNs(self: *Context, sig: u64, now_ns: i128, start_ns: i128, timeout_ns: u64) i128 {
        if (sig > self.progress_sig.load(.acquire)) {
            // The time goes first: whoever sees the new signal must also see its time.
            _ = self.progress_ns.fetchMax(@intCast(now_ns), .acq_rel);
            _ = self.progress_sig.fetchMax(sig, .acq_rel);
        }
        return @max(start_ns, @as(i128, self.progress_ns.load(.acquire))) + timeout_ns;
    }

    /// Marks the queue permanently dead until process exit because a command buffer left unfenced
    /// launches in the PM4 ring without a waited/status-`-2` fence. Single owner for B1.
    pub fn markAbandonedUnfenced(self: *Context) void {
        self.abandoned_unfenced.store(true, .release);
    }

    pub fn isStalledOrFaulted(self: *const Context) bool {
        if (self.vm_faulted.load(.acquire) or self.abandoned_unfenced.load(.acquire)) return true;
        const fa = self.failed_at.load(.acquire);
        if (fa == 0) return false;
        return self.pm4.readSignal() < fa;
    }

    pub fn failIfStalledOrFaulted(self: *const Context) Error!void {
        if (self.abandoned_unfenced.load(.acquire)) {
            return hsa.fail(
                Error.CommandBufferExecutionFailed,
                "KFD PM4 queue permanently disabled after unfenced launches were abandoned (restart process or set QUICKSILVER_RDNA_BACKEND=aql)",
                .{},
            );
        }
        if (self.isStalledOrFaulted()) {
            return hsa.fail(
                Error.CommandBufferExecutionFailed,
                "KFD PM4 queue is stalled or faulted (sig={d} failed_at={d} vm_fault={} fault=0x{x})",
                .{
                    self.pm4.readSignal(),
                    self.failed_at.load(.acquire),
                    self.vm_faulted.load(.acquire),
                    self.lastFaultVa(),
                },
            );
        }
    }

    pub fn lastFaultVa(self: *const Context) u64 {
        return self.last_fault_va.load(.acquire);
    }

    fn allocAt(self: *Context, va: u64, size: usize, flags: u32, map_cpu: bool) Error!GpuAlloc {
        if (comptime !is_linux_x64) return Error.BackendUnavailable;
        var handle: u64 = 0;
        const rc = kfd_c.qs_kfd_alloc_at(
            self.fd_kfd,
            self.fd_drm,
            self.gpu_id,
            va,
            size,
            flags,
            @intFromBool(map_cpu),
            &handle,
        );
        if (rc != 0) {
            return hsa.fail(Error.BufferAllocFailed, "qs_kfd_alloc_at failed (rc={d}, va=0x{x}, size={d}, flags=0x{x})", .{ rc, va, size, flags });
        }
        return .{ .va = va, .size = size, .handle = handle, .cpu_mapped = map_cpu };
    }

    pub fn allocGpuMem(self: *Context, len: usize, flags: u32) Error!GpuAlloc {
        const aligned_sz = std.mem.alignForward(usize, @max(len, 4096), 4096);
        const va_step = std.mem.alignForward(u64, aligned_sz, 0x10000);
        _ = std.c.pthread_mutex_lock(&self.alloc_mu);
        const va = self.va_cursor;
        self.va_cursor += va_step;
        _ = std.c.pthread_mutex_unlock(&self.alloc_mu);
        const map_cpu = (flags & KFD_MEM_PUBLIC) != 0;
        return self.allocAt(va, aligned_sz, flags, map_cpu);
    }

    pub fn freeGpuMem(self: *Context, mem: GpuAlloc) void {
        if (comptime !is_linux_x64) return;
        if (mem.handle == 0) return;
        kfd_c.qs_kfd_free_mem(self.fd_kfd, self.gpu_id, mem.va, mem.size, mem.handle, @intFromBool(mem.cpu_mapped));
    }

    pub fn checkVmFault(self: *Context, timeout_ms: u32) u64 {
        if (comptime !is_linux_x64) return 0;
        if (!self.mem_event_ok) return 0;
        const fault_va = kfd_c.qs_kfd_check_vm_fault(self.fd_kfd, self.mem_event_id, timeout_ms);
        if (fault_va != 0) {
            self.last_fault_va.store(fault_va, .release);
            self.vm_faulted.store(true, .release);
        }
        return fault_va;
    }

    /// Waits for GPU signal to reach `target_pos` while the caller ALREADY holds `ring_mu`
    /// (used only inside `append`/`fence` when the ring is full). Re-rings `last_published_wptr`
    /// with `gfx1201` HDP flush every 10 ms by wall clock.
    fn waitRingSpaceLocked(self: *Context, target_pos: u64, timeout_ns: u64) Error!void {
        const start_ns = monotonicNs();
        const spin_until_ns = start_ns + 256 * std.time.ns_per_us;
        var next_rering_ns = start_ns + KFD_DOORBELL_REKNOCK_NS;
        while (true) {
            const sig = self.pm4.readSignal();
            if (sig >= target_pos) return;
            const now_ns = monotonicNs();
            const deadline_ns = self.deadlineNs(sig, now_ns, start_ns, timeout_ns);
            if (now_ns >= next_rering_ns) {
                next_rering_ns = now_ns + KFD_DOORBELL_REKNOCK_NS;
                self.pm4.ringDoorbellPublished();
            }
            if (now_ns >= deadline_ns) {
                _ = self.checkVmFault(0);
                _ = self.failed_at.fetchMax(target_pos, .acq_rel);
                return hsa.fail(Error.CommandBufferExecutionFailed, "KFD PM4 ring space timeout (rptr={d} wptr={d} sig={d} want={d} fault=0x{x})", .{
                    @atomicLoad(u64, self.pm4.rptr_ptr, .monotonic),
                    self.pm4.last_published_wptr,
                    self.pm4.readSignal(),
                    target_pos,
                    self.lastFaultVa(),
                });
            }
            if (now_ns >= spin_until_ns) {
                var req: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = std.c.nanosleep(&req, null);
                continue;
            }
            std.atomic.spinLoopHint();
        }
    }

    /// Waits for completion position `target_pos` up to `timeout_ns` after `start_ns` or after the
    /// last progress of the ring. Reads the signal at least once.
    /// NEVER blocks on `ring_mu`: reads the monotonic 64-bit GPU `RELEASE_MEM` signal atomically,
    /// and attempts a non-blocking `pthread_mutex_trylock(&ring_mu)` every 10 ms by wall clock to
    /// re-ring `last_published_wptr` (with `gfx1201` HDP write-1 flush) if a doorbell was lost.
    /// Never clears `failed_at`; raises `failed_at` via atomic `fetchMax` on timeout.
    pub fn wait(
        self: *Context,
        target_pos: u64,
        start_ns: i128,
        timeout_ns: u64,
        spin_ns: u64,
        check_fault_fast: bool,
    ) bool {
        const entered_ns = monotonicNs();
        const spin_budget_ns: i128 = @max(@as(i128, spin_ns), 256 * std.time.ns_per_us);
        const spin_until_ns = entered_ns + spin_budget_ns;
        var next_rering_ns = entered_ns + KFD_DOORBELL_REKNOCK_NS;
        while (true) {
            const sig = self.pm4.readSignal();
            if (sig >= target_pos) return true;
            const now_ns = monotonicNs();
            const deadline_ns = self.deadlineNs(sig, now_ns, start_ns, timeout_ns);
            if (now_ns >= next_rering_ns) {
                next_rering_ns = now_ns + KFD_DOORBELL_REKNOCK_NS;
                if (std.c.pthread_mutex_trylock(&self.ring_mu) == .SUCCESS) {
                    self.pm4.ringDoorbellPublished();
                    _ = std.c.pthread_mutex_unlock(&self.ring_mu);
                }
            }
            if (check_fault_fast and self.checkVmFault(0) != 0) {
                _ = self.failed_at.fetchMax(target_pos, .acq_rel);
                return false;
            }
            if (now_ns >= deadline_ns) {
                _ = self.checkVmFault(0);
                _ = self.failed_at.fetchMax(target_pos, .acq_rel);
                return false;
            }
            if (now_ns >= spin_until_ns) {
                var req: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = std.c.nanosleep(&req, null);
                continue;
            }
            std.atomic.spinLoopHint();
        }
    }

    /// Appends one dispatch under the short-lived `ring_mu`. If the ring is full, reclaims by
    /// waiting for an existing fence (`last_fence_wptr >= needed_sig`) without emitting a new
    /// fence, or emits one internal fence and waits when all older work belongs to open buffers.
    pub fn append(
        self: *Context,
        kd: KernelDesc,
        kernarg_va: u64,
        grid_blocks: [3]u32,
        block: [3]u32,
        dynamic_lds: u32,
        barrier: BarrierKind,
        auto_kick: bool,
        timeout_ns: u64,
    ) Error!void {
        _ = std.c.pthread_mutex_lock(&self.ring_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.ring_mu);

        try self.failIfStalledOrFaulted();

        const needed_sig = self.pm4.appendNeededSig();
        if (self.pm4.readSignal() < needed_sig) {
            if (self.pm4.last_fence_wptr >= needed_sig) {
                try self.waitRingSpaceLocked(needed_sig, timeout_ns);
            } else {
                const mid_pos = self.pm4.emitFenceAndKick() orelse {
                    return hsa.fail(Error.CommandBufferExecutionFailed, "KFD PM4 ring lacks headroom for reclaim fence", .{});
                };
                try self.waitRingSpaceLocked(mid_pos, timeout_ns);
            }
        }
        if (!self.pm4.tryEnqueue(kd, kernarg_va, grid_blocks, block, dynamic_lds, barrier, auto_kick)) {
            return hsa.fail(Error.CommandBufferExecutionFailed, "KFD PM4 ring full after reclaim", .{});
        }
    }

    /// Emits a completion fence (`RELEASE_MEM` writing its own `end_wptr`) and kicks the doorbell
    /// under the short-lived `ring_mu`. Implements A1: if nothing was appended since the previous
    /// fence (`wptr == last_fence_wptr`), returns `last_fence_wptr` directly; if the ring lacks
    /// room for a fence after wrap padding, waits for an earlier fence first.
    pub fn fence(self: *Context, timeout_ns: u64) Error!u64 {
        _ = std.c.pthread_mutex_lock(&self.ring_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.ring_mu);

        try self.failIfStalledOrFaulted();
        if (self.pm4.last_fence_wptr > 0 and self.pm4.wptr == self.pm4.last_fence_wptr) {
            return self.pm4.last_fence_wptr;
        }
        const needed_sig = self.pm4.fenceNeededSig();
        if (self.pm4.readSignal() < needed_sig) {
            try self.waitRingSpaceLocked(needed_sig, timeout_ns);
        }
        return self.pm4.emitFenceAndKick() orelse {
            return hsa.fail(Error.CommandBufferExecutionFailed, "KFD PM4 ring full emitting fence", .{});
        };
    }

    pub fn loadHsaco(self: *Context, bytes: []const u8) Error!*HsacoModule {
        var parsed = try parseHsacoElf(alloc, bytes);
        errdefer parsed.deinit(alloc);

        const mem = try self.allocGpuMem(parsed.image_span, KFD_ALLOC_VRAM_EXEC);
        errdefer self.freeGpuMem(mem);

        const dst_base: [*]u8 = @ptrFromInt(mem.va);
        @memset(dst_base[0..mem.size], 0);
        for (parsed.segments.items) |seg| {
            const v_off: usize = @intCast(seg.vaddr);
            if (seg.file_sz > 0) {
                @memcpy(dst_base[v_off .. v_off + seg.file_sz], bytes[seg.file_off .. seg.file_off + seg.file_sz]);
            }
        }
        storeFence();

        const mod = alloc.create(HsacoModule) catch return Error.OutOfMemory;
        mod.* = .{ .mem = mem, .parsed = parsed };
        return mod;
    }

    pub fn destroyHsaco(self: *Context, mod: *HsacoModule) void {
        self.freeGpuMem(mod.mem);
        mod.parsed.deinit(alloc);
        alloc.destroy(mod);
    }

    var g_ctx_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var g_ctx: ?*Context = null;
    var g_info: hal.DeviceInfo = undefined;

    /// Probes for Strix Halo (`gfx1151`) or RDNA 4 (`gfx1201`) and initializes (or reuses the
    /// process-scoped) direct `/dev/kfd` PM4 compute queue. All pre-flight checks (topology match,
    /// CWSR bounds, Large-BAR on discrete `gfx1201`, and device openability) run BEFORE
    /// `AMDKFD_IOC_ACQUIRE_VM`. Sets `acquired_vm.* = true` once `ACQUIRE_VM` succeeds in this
    /// process (after which Linux `amdkfd` keeps the VM bound to `mm_struct` until exit, so ROCr
    /// `hsa_init()` cannot succeed and callers MUST fail closed with the direct PM4 error).
    pub fn tryInitOrdinal(device_ordinal: c_int, out_info: *hal.DeviceInfo, acquired_vm: *bool) Error!?*Context {
        acquired_vm.* = false;
        if (comptime !is_linux_x64) return null;
        _ = std.c.pthread_mutex_lock(&g_ctx_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_ctx_mu);

        if (g_ctx) |existing| {
            acquired_vm.* = true;
            try existing.failIfStalledOrFaulted();
            out_info.* = g_info;
            return existing;
        }

        var np: kfd_c.qs_kfd_node_props_t = undefined;
        if (kfd_c.qs_kfd_probe_rdna(device_ordinal, &np) == 0) return null;
        const is_gfx12 = (np.gfx_ver == 120001);
        // Discrete gfx1201 requires Large-BAR (HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC) so all VRAM
        // allocations are CPU-visible; reject BEFORE ACQUIRE_VM so auto can fall back cleanly.
        if (is_gfx12 and np.large_bar == 0) {
            std.log.warn("rdna_kfd_pm4: gfx1201 node gpu_id={d} lacks Large-BAR (non-public VRAM); refusing direct PM4 before ACQUIRE_VM", .{np.gpu_id});
            return null;
        }

        const cu_num: u64 = @as(u64, np.simd_count) / @as(u64, np.simd_per_cu) / @as(u64, np.num_xcc);
        const dbg_size: u64 = std.mem.alignForward(u64, cu_num * WAVES_PER_CU_GFX11 * DEBUGGER_BYTES_PER_WAVE, 64);
        const cwsr_total: usize = @intCast(std.mem.alignForward(u64, (@as(u64, np.cwsr_size) + dbg_size) * @as(u64, np.num_xcc), 4096));
        if (cwsr_total == 0 or cwsr_total > KFD_CWSR_WINDOW) {
            std.log.warn("rdna_kfd_pm4: KFD CWSR size {d} exceeds window {d}; refusing direct PM4 before ACQUIRE_VM", .{ cwsr_total, KFD_CWSR_WINDOW });
            return null;
        }

        var fd_kfd: c_int = -1;
        var fd_drm: c_int = -1;
        var sys_errno: c_int = 0;
        const open_rc = kfd_c.qs_kfd_open_and_acquire_vm_ex(np.drm_render_minor, np.gpu_id, @intFromBool(is_gfx12), &fd_kfd, &fd_drm, &sys_errno);
        if (open_rc == -1 or open_rc == -2) return null;
        if (open_rc != 0) {
            return hsa.fail(Error.BackendUnavailable, "AMDKFD_IOC_ACQUIRE_VM failed (rc={d}, errno={d}, gpu_id={d})", .{ open_rc, sys_errno, np.gpu_id });
        }
        acquired_vm.* = true;

        const ctx = alloc.create(Context) catch {
            kfd_c.qs_kfd_close(fd_drm);
            kfd_c.qs_kfd_close(fd_kfd);
            return Error.OutOfMemory;
        };
        ctx.* = .{ .fd_kfd = fd_kfd, .fd_drm = fd_drm, .gpu_id = np.gpu_id };
        errdefer ctx.destroyInternal();

        var ev_id: u32 = 0;
        if (kfd_c.qs_kfd_create_mem_event(fd_kfd, &ev_id) != 0) {
            ctx.mem_event_id = ev_id;
            ctx.mem_event_ok = true;
        }

        // Fixed GPUVM internal VAs matching kfd.asm:726-739 (before any large allocation!).
        const gpuvm_base: u64 = 0x0000_0010_0000_0000;
        const va_ring = gpuvm_base + 0x0000_0000;
        const va_eop = gpuvm_base + 0x0010_0000;
        const va_ptrs = gpuvm_base + 0x0020_0000;
        const va_sig = gpuvm_base + 0x0030_0000;
        const va_cwsr = gpuvm_base + 0x0040_0000;
        ctx.va_cursor = gpuvm_base + 0x0240_0000;

        // Note 5 workaround: tear down a tiny KFD helper process on gfx1151 APU before queue-memory alloc.
        if (!is_gfx12) kfd_c.qs_kfd_run_mes_helper(np.drm_render_minor, np.gpu_id);

        ctx.ring_mem = try ctx.allocAt(va_ring, KFD_RING_BYTES, KFD_ALLOC_GTT_EXEC, true);
        ctx.eop_mem = try ctx.allocAt(va_eop, 4096, KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE, false);
        ctx.ptrs_mem = try ctx.allocAt(va_ptrs, 4096, KFD_ALLOC_GTT_EXEC, true);
        ctx.sig_mem = try ctx.allocAt(va_sig, 4096, KFD_ALLOC_GTT_EXEC, true);
        ctx.cwsr_mem = try ctx.allocAt(va_cwsr, cwsr_total, KFD_ALLOC_CWSR, true);

        // Zero ring, ptrs, sig, and write HsaUserContextSaveAreaHeader into CWSR page.
        @memset(@as([*]u8, @ptrFromInt(va_ring))[0..KFD_RING_BYTES], 0);
        @memset(@as([*]u8, @ptrFromInt(va_ptrs))[0..4096], 0);
        @memset(@as([*]u8, @ptrFromInt(va_sig))[0..4096], 0);
        const cwsr_hdr: [*]u8 = @ptrFromInt(va_cwsr);
        @memset(cwsr_hdr[0..64], 0);
        std.mem.writeInt(u32, cwsr_hdr[16..20], np.cwsr_size, .little);
        std.mem.writeInt(u32, cwsr_hdr[20..24], @intCast(dbg_size * @as(u64, np.num_xcc)), .little);

        var qid: u32 = 0;
        var db_off: u64 = 0;
        if (kfd_c.qs_kfd_create_queue(
            fd_kfd,
            np.gpu_id,
            va_ring,
            KFD_RING_BYTES,
            va_ptrs,
            va_ptrs + 0x40,
            va_eop,
            va_cwsr,
            np.cwsr_size,
            np.ctl_stack_size,
            &qid,
            &db_off,
        ) != 0) {
            return hsa.fail(Error.QueueCreateFailed, "AMDKFD_IOC_CREATE_QUEUE(PM4) failed", .{});
        }
        ctx.queue_id = qid;
        ctx.has_queue = true;

        const db_page_off = db_off & ~@as(u64, KFD_DOORBELL_SLICE - 1);
        const db_in_slice: usize = @intCast(db_off & (KFD_DOORBELL_SLICE - 1));
        const db_ptr = kfd_c.qs_kfd_mmap_doorbell(fd_kfd, db_page_off, KFD_DOORBELL_SLICE) orelse {
            return hsa.fail(Error.QueueCreateFailed, "KFD doorbell mmap failed", .{});
        };
        const db_base: usize = @intFromPtr(db_ptr);
        ctx.doorbell_map = @ptrCast(@alignCast(db_ptr));

        var hdp_ptr_opt: ?*volatile u32 = null;
        if (is_gfx12) {
            var hdp_h: u64 = 0;
            const hp = kfd_c.qs_kfd_map_hdp(fd_kfd, np.gpu_id, gpuvm_base + 0x0220_0000, &hdp_h) orelse {
                return hsa.fail(Error.QueueCreateFailed, "KFD HDP MMIO remap page unavailable on discrete gfx1201; refusing PM4 without HDP flush", .{});
            };
            ctx.hdp_map = hp;
            ctx.hdp_handle = hdp_h;
            hdp_ptr_opt = @ptrCast(@alignCast(hp));
        }
        ctx.pm4 = .{
            .ring = @ptrFromInt(va_ring),
            .ring_dwords = KFD_RING_DWORDS,
            .ring_mask = KFD_RING_MASK_DW,
            .wptr_ptr = @ptrFromInt(va_ptrs),
            .rptr_ptr = @ptrFromInt(va_ptrs + 0x40),
            .doorbell_ptr = @ptrFromInt(db_base + db_in_slice),
            .sig_ptr = @ptrFromInt(va_sig),
            .sig_va = va_sig,
            .is_gfx12 = is_gfx12,
            .hdp_ptr = hdp_ptr_opt,
        };
        ctx.pm4.emitInitPackets();

        // Check for immediate map-time VM fault + verify startup fence (kfd.asm:780-795).
        if (ctx.checkVmFault(20) != 0) {
            return hsa.fail(Error.QueueCreateFailed, "KFD PM4 map-time GPU VM fault va=0x{x}", .{ctx.lastFaultVa()});
        }
        const start_pos = ctx.fence(5 * std.time.ns_per_s) catch {
            return hsa.fail(Error.QueueCreateFailed, "KFD PM4 startup fence emit failed", .{});
        };
        if (!ctx.wait(start_pos, monotonicNs(), 5 * std.time.ns_per_s, 256 * std.time.ns_per_us, true)) {
            return hsa.fail(Error.QueueCreateFailed, "KFD PM4 startup fence failed (fault=0x{x})", .{ctx.lastFaultVa()});
        }

        // Populate DeviceInfo matching rdna4_hsa.zig AQL conventions identically.
        var info: hal.DeviceInfo = .{
            .backend = .rdna4_hsa,
            .memory_size_bytes = @intCast(np.mem_bytes),
            .shared_mem_per_block_bytes = 64 * 1024,
            .max_threads_per_block = 1024,
            .warp_size = 32,
            .api_version = (1 << 16) | 1,
            .gpu_core_count = @intCast(cu_num * @as(u64, np.num_xcc)),
            .has_unified_memory = !is_gfx12,
            .matrix_accel = if (is_gfx12) .amd_rdna4_wmma else .none,
        };
        const probed_name = std.mem.sliceTo(&np.product_name, 0);
        const pname: []const u8 = if (probed_name.len > 0) probed_name else if (is_gfx12) "AMD gfx1201" else "AMD gfx1151";
        const pname_len = @min(pname.len, info.name_buf.len);
        @memcpy(info.name_buf[0..pname_len], pname[0..pname_len]);
        info.name_len = pname_len;
        const arch: []const u8 = if (is_gfx12) "gfx1201" else "gfx1151";
        @memcpy(info.arch_name_buf[0..arch.len], arch);
        info.arch_name_len = arch.len;
        if (np.location_id != 0) {
            const bus: u32 = (np.location_id >> 8) & 0xff;
            const dev: u32 = (np.location_id >> 3) & 0x1f;
            const func: u32 = np.location_id & 0x7;
            const bdf = std.fmt.bufPrint(&info.pci_bus_id_buf, "{x:0>4}:{x:0>2}:{x:0>2}.{d}", .{ np.domain, bus, dev, func }) catch "";
            info.pci_bus_id_len = bdf.len;
        }
        g_info = info;
        g_ctx = ctx;
        out_info.* = info;
        return ctx;
    }

    pub fn deinit(self: *Context) void {
        // Process-scoped KFD VM + PM4 queue stays live until process exit (matching Linux amdkfd
        // mm_struct lifetime); all per-Device/Stream/Buffer GPU allocations are freed independently.
        _ = std.c.pthread_mutex_lock(&g_ctx_mu);
        const is_singleton = (g_ctx == self);
        _ = std.c.pthread_mutex_unlock(&g_ctx_mu);
        if (is_singleton) return;
        self.destroyInternal();
    }

    fn destroyInternal(self: *Context) void {
        if (comptime is_linux_x64) {
            if (self.has_queue and self.fd_kfd >= 0) {
                kfd_c.qs_kfd_destroy_queue(self.fd_kfd, self.queue_id);
                self.has_queue = false;
                self.queue_id = 0;
            }
            if (self.doorbell_map) |db| {
                kfd_c.qs_kfd_munmap(db, KFD_DOORBELL_SLICE);
                self.doorbell_map = null;
            }
            if (self.hdp_map != null or self.hdp_handle != 0) {
                kfd_c.qs_kfd_unmap_hdp(self.fd_kfd, self.hdp_map, self.hdp_handle);
                self.hdp_map = null;
                self.hdp_handle = 0;
                self.pm4.hdp_ptr = null;
            }
            self.freeGpuMem(self.cwsr_mem);
            self.freeGpuMem(self.sig_mem);
            self.freeGpuMem(self.ptrs_mem);
            self.freeGpuMem(self.eop_mem);
            self.freeGpuMem(self.ring_mem);
            if (self.mem_event_ok and self.fd_kfd >= 0) {
                kfd_c.qs_kfd_destroy_event(self.fd_kfd, self.mem_event_id);
                self.mem_event_ok = false;
            }
            if (self.fd_drm >= 0) {
                kfd_c.qs_kfd_close(self.fd_drm);
                self.fd_drm = -1;
            }
            if (self.fd_kfd >= 0) {
                kfd_c.qs_kfd_close(self.fd_kfd);
                self.fd_kfd = -1;
            }
        }
        alloc.destroy(self);
    }
};

// ============================================================================
// Headless Unit Tests (PM4 Packet Layout, Cache, Wrap, Fence, ELF64 HSACO)
// ============================================================================

test "rdna_kfd_pm4: init packets, BAR vs SYS vs NOBAR GCR masks, SH reg cache, and RELEASE_MEM fence" {
    var ring_buf: [512]u32 = @splat(0);
    var wptr_mem: u64 = 0;
    var rptr_mem: u64 = 0;
    var db_mem: u64 = 0;
    var sig_mem: u64 = 0;
    var ring: Pm4Ring = .{
        .ring = @ptrCast(&ring_buf),
        .ring_dwords = ring_buf.len,
        .ring_mask = ring_buf.len - 1,
        .wptr_ptr = @ptrCast(&wptr_mem),
        .rptr_ptr = @ptrCast(&rptr_mem),
        .doorbell_ptr = @ptrCast(&db_mem),
        .sig_ptr = @ptrCast(&sig_mem),
        .sig_va = 0x10_0030_0000,
    };
    ring.emitInitPackets();
    try std.testing.expectEqual(@as(u64, 32), ring.wptr);
    try std.testing.expectEqual(PM4_GCR_SYS_GFX115, ring_buf[31]);

    const kd: KernelDesc = .{
        .desc_va = 0x10_0400_1000,
        .entry_va_shr8 = 0x10_0400_2000 >> 8,
        .rsrc1 = 0xE00F_001D,
        .rsrc2_base = 0x84,
        .static_lds = 4096,
        .private_seg = 0,
        .kernarg_size = 64,
    };

    // Dispatch 0 (queued_disps == 0): emits SYS acquire (8 dw) + PGM (4) + RSRC (4) + USER_DATA (4) + NUM_THREAD (3) + DISPATCH (5) = 28 dw.
    try std.testing.expect(ring.tryEnqueue(kd, 0x10_0500_0000, .{ 16, 1, 1 }, .{ 128, 1, 1 }, 0, .bar, true));
    try std.testing.expectEqual(@as(u64, 32 + 28), ring.wptr);
    try std.testing.expectEqual(PM4_GCR_SYS_GFX115, ring_buf[32 + 7]);
    try std.testing.expectEqual(PM4_DISPATCH_DIRECT_SC, ring_buf[32 + 23]);
    try std.testing.expectEqual(@as(u32, 16), ring_buf[32 + 24]);
    try std.testing.expectEqual(PM4_DISPATCH_INIT_WAVE32, ring_buf[32 + 27]);

    // Dispatch 1 (same kernel & block, BAR): SH reg cache hits! Only CS_FLUSH(2)+BAR_ACQ(8)+USER_DATA(4)+DISPATCH(5) = 19 dw.
    try std.testing.expect(ring.tryEnqueue(kd, 0x10_0500_0040, .{ 8, 1, 1 }, .{ 128, 1, 1 }, 0, .bar, true));
    try std.testing.expectEqual(@as(u64, 60 + 19), ring.wptr);
    try std.testing.expectEqual(PM4_EVENT_WRITE_CS_FLUSH, ring_buf[60]);
    try std.testing.expectEqual(PM4_GCR_BAR_GFX115, ring_buf[60 + 9]);

    // Dispatch 2 (same kernel & block, NOBAR concurrent): ONLY USER_DATA(4)+DISPATCH(5) = 9 dw!
    try std.testing.expect(ring.tryEnqueue(kd, 0x10_0500_0080, .{ 4, 1, 1 }, .{ 128, 1, 1 }, 0, .none, true));
    try std.testing.expectEqual(@as(u64, 79 + 9), ring.wptr);
    try std.testing.expectEqual(PM4_SET_SH_REG_2, ring_buf[79]);

    // Fence: CS_FLUSH(2) + RELEASE_MEM(8) = 10 dw, writes end_wptr (98) to sig_va, wptr & doorbell!
    const end_pos = ring.emitFenceAndKick().?;
    try std.testing.expectEqual(@as(u64, 98), end_pos);
    try std.testing.expectEqual(@as(u64, 98), ring.last_fence_wptr);
    try std.testing.expectEqual(@as(u64, 98), wptr_mem);
    try std.testing.expectEqual(@as(u64, 98), db_mem);
    try std.testing.expectEqual(PM4_RELEASE_MEM_HDR, ring_buf[88 + 2]);
    try std.testing.expectEqual(PM4_RELEASE_MEM_DW1, ring_buf[88 + 3]);
    try std.testing.expectEqual(PM4_RELEASE_MEM_DW2, ring_buf[88 + 4]);
    try std.testing.expectEqual(@as(u32, 98), ring_buf[88 + 7]);
    try std.testing.expectEqual(@as(u32, 0), ring_buf[88 + 8]);
    try std.testing.expectEqual(@as(u32, 0), ring.queued_disps);
}

test "rdna_kfd_pm4: ring wrap pads tail with PM4_NOP_1DW and respects live GPU signal" {
    var ring_buf: [256]u32 = @splat(0);
    var wptr_mem: u64 = 0;
    var rptr_mem: u64 = 0;
    var db_mem: u64 = 0;
    var sig_mem: u64 = 200;
    var ring: Pm4Ring = .{
        .ring = @ptrCast(&ring_buf),
        .ring_dwords = ring_buf.len,
        .ring_mask = ring_buf.len - 1,
        .wptr_ptr = @ptrCast(&wptr_mem),
        .rptr_ptr = @ptrCast(&rptr_mem),
        .doorbell_ptr = @ptrCast(&db_mem),
        .sig_ptr = @ptrCast(&sig_mem),
        .sig_va = 0x10_0030_0000,
        .wptr = 220,
    };
    const slot = ring.ringTake(ring.chunkDwords(), ring.reserveDwords()).?;
    try std.testing.expectEqual(@as(u64, 256), slot.start_wptr);
    for (220..256) |i| {
        try std.testing.expectEqual(PM4_NOP_1DW, ring_buf[i]);
    }
}

test "rdna_kfd_pm4: decodeKernelDescriptor enforces Wave32, zero scratch, and USER_SGPR=2" {
    var kd_bytes: [64]u8 = @splat(0);
    std.mem.writeInt(u32, kd_bytes[0..4], 16384, .little); // static LDS
    std.mem.writeInt(i64, kd_bytes[16..24], 0x1000, .little); // entry_off
    std.mem.writeInt(u32, kd_bytes[48..52], 0xE00F_001D, .little); // rsrc1
    std.mem.writeInt(u32, kd_bytes[52..56], 0x84, .little); // rsrc2
    std.mem.writeInt(u16, kd_bytes[56..58], 0x0408, .little); // kcp (Wave32 + kernarg)
    const kd = try decodeKernelDescriptor(0x10_0400_1000, &kd_bytes);
    try std.testing.expectEqual(@as(u64, 0x10_0400_2000 >> 8), kd.entry_va_shr8);
    try std.testing.expectEqual(@as(u32, 16384), kd.static_lds);

    // Non-zero private_segment_fixed_size must fail closed.
    std.mem.writeInt(u32, kd_bytes[4..8], 16, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, decodeKernelDescriptor(0x10_0400_1000, &kd_bytes));
    std.mem.writeInt(u32, kd_bytes[4..8], 0, .little);

    // Non-Wave32 must fail closed.
    std.mem.writeInt(u16, kd_bytes[56..58], 0x0008, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, decodeKernelDescriptor(0x10_0400_1000, &kd_bytes));

    // Missing ENABLE_SGPR_KERNARG_SEGMENT_PTR must fail closed (N3).
    std.mem.writeInt(u16, kd_bytes[56..58], 0x0400, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, decodeKernelDescriptor(0x10_0400_1000, &kd_bytes));

    // Unsupported extra user SGPR flag (e.g. DISPATCH_PTR) must fail closed (N3).
    std.mem.writeInt(u16, kd_bytes[56..58], 0x040A, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, decodeKernelDescriptor(0x10_0400_1000, &kd_bytes));

    // RSRC3 is decoded from descriptor offset +44 (N2).
    std.mem.writeInt(u32, kd_bytes[44..48], 0x0000_0030, .little);
    std.mem.writeInt(u16, kd_bytes[56..58], 0x0408, .little);
    const kd2 = try decodeKernelDescriptor(0x10_0400_1000, &kd_bytes);
    try std.testing.expectEqual(@as(u32, 0x0000_0030), kd2.rsrc3);
}

test "rdna_kfd_pm4: gfx1201 PM4 emits GFX12 RSRC3, CS_FLUSH, GCR_BAR, RELEASE_MEM, and HDP flush" {
    var ring_buf: [256]u32 = @splat(0);
    var wptr_mem: u64 = 0;
    var rptr_mem: u64 = 0;
    var db_mem: u64 = 0;
    var sig_mem: u64 = 0;
    var hdp_mem: u32 = 0;

    var ring: Pm4Ring = .{
        .ring = @ptrCast(&ring_buf),
        .ring_dwords = ring_buf.len,
        .ring_mask = ring_buf.len - 1,
        .wptr_ptr = @ptrCast(&wptr_mem),
        .rptr_ptr = @ptrCast(&rptr_mem),
        .doorbell_ptr = @ptrCast(&db_mem),
        .sig_ptr = @ptrCast(&sig_mem),
        .sig_va = 0x10_0030_0000,
        .is_gfx12 = true,
        .hdp_ptr = @ptrCast(&hdp_mem),
    };
    const kd: KernelDesc = .{
        .desc_va = 0x10_0400_0000,
        .entry_va_shr8 = 0x10_0400_1000 >> 8,
        .rsrc1 = 0xE00F_001D,
        .rsrc2_base = 0x84,
        .rsrc3 = 0x0000_0030,
        .static_lds = 0,
        .private_seg = 0,
        .kernarg_size = 48,
    };
    try std.testing.expect(ring.tryEnqueue(kd, 0x10_0500_0000, .{ 4, 1, 1 }, .{ 128, 1, 1 }, 0, .none, true));
    // Verify per-kernel RSRC3 packet emitted on gfx1201 after PGM_LO/HI (4) + RSRC1/2 (4) following initial ACQUIRE(8).
    try std.testing.expectEqual(PM4_SET_SH_REG_1, ring_buf[8 + 4 + 4 + 0]);
    try std.testing.expectEqual(SH_COMPUTE_PGM_RSRC3, ring_buf[8 + 4 + 4 + 1]);
    try std.testing.expectEqual(@as(u32, 0x0000_0030), ring_buf[8 + 4 + 4 + 2]);
    const bar_start: usize = @intCast(ring.wptr);
    try std.testing.expect(ring.tryEnqueue(kd, 0x10_0500_0040, .{ 4, 1, 1 }, .{ 128, 1, 1 }, 0, .bar, true));
    try std.testing.expectEqual(PM4_EVENT_WRITE_CS_FLUSH, ring_buf[bar_start + 0]);
    try std.testing.expectEqual(PM4_CS_PARTIAL_FLUSH_DW_GFX12, ring_buf[bar_start + 1]);
    try std.testing.expectEqual(PM4_GCR_BAR_GFX12, ring_buf[bar_start + 9]);
    const end_pos = ring.emitFenceAndKick().?;
    try std.testing.expectEqual(ring.wptr, end_pos);
    try std.testing.expectEqual(@as(u32, 1), hdp_mem);
    try std.testing.expectEqual(PM4_CS_PARTIAL_FLUSH_DW_GFX12, ring_buf[@intCast(end_pos - 9)]);
    try std.testing.expectEqual(PM4_RELEASE_MEM_DW1_GFX12, ring_buf[@intCast(end_pos - 7)]);
}

fn buildSyntheticHsacoElf(a: std.mem.Allocator, add_rela: bool) ![]u8 {
    // Layout:
    //   0x000..0x040: ELF64 header (64 B)
    //   0x040..0x078: 1 Phdr PT_LOAD (56 B, vaddr=0, file_off=0x200, filesz=0x100, memsz=0x100)
    //   0x080..0x180: 4 Shdrs (64 B each): [0] NULL, [1] SHT_DYNSYM(11), [2] SHT_STRTAB(3), [3] optional SHT_RELA(4)
    //   0x180..0x1B0: symtab (2 * 24 B = 48 B): [0] null, [1] "my_kern.kd" at st_value=0x40
    //   0x1C0..0x1E0: strtab ("\0my_kern.kd\0")
    //   0x200..0x300: PT_LOAD payload (256 B)
    const total: usize = 0x300;
    const buf = try a.alloc(u8, total);
    @memset(buf, 0);
    buf[0] = 0x7f;
    buf[1] = 'E';
    buf[2] = 'L';
    buf[3] = 'F';
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    std.mem.writeInt(u16, buf[18..20], 224, .little); // EM_AMDGPU
    std.mem.writeInt(u64, buf[32..40], 0x40, .little); // e_phoff
    std.mem.writeInt(u64, buf[40..48], 0x80, .little); // e_shoff
    std.mem.writeInt(u16, buf[54..56], 56, .little); // e_phentsize
    std.mem.writeInt(u16, buf[56..58], 1, .little); // e_phnum
    std.mem.writeInt(u16, buf[58..60], 64, .little); // e_shentsize
    std.mem.writeInt(u16, buf[60..62], if (add_rela) 4 else 3, .little); // e_shnum

    // Phdr 0: PT_LOAD
    const ph = buf[0x40..0x78];
    std.mem.writeInt(u32, ph[0..4], 1, .little);
    std.mem.writeInt(u64, ph[8..16], 0x200, .little);
    std.mem.writeInt(u64, ph[16..24], 0x0, .little);
    std.mem.writeInt(u64, ph[32..40], 0x100, .little);
    std.mem.writeInt(u64, ph[40..48], 0x100, .little);

    // Shdr 1: SHT_DYNSYM (off=0x180, sz=48, link=2, entsize=24)
    const sh1 = buf[0x80 + 64 .. 0x80 + 128];
    std.mem.writeInt(u32, sh1[4..8], 11, .little);
    std.mem.writeInt(u64, sh1[24..32], 0x180, .little);
    std.mem.writeInt(u64, sh1[32..40], 48, .little);
    std.mem.writeInt(u32, sh1[40..44], 2, .little);
    std.mem.writeInt(u64, sh1[56..64], 24, .little);

    // Shdr 2: SHT_STRTAB (off=0x1C0, sz=32)
    const sh2 = buf[0x80 + 128 .. 0x80 + 192];
    std.mem.writeInt(u32, sh2[4..8], 3, .little);
    std.mem.writeInt(u64, sh2[24..32], 0x1C0, .little);
    std.mem.writeInt(u64, sh2[32..40], 32, .little);

    if (add_rela) {
        const sh3 = buf[0x80 + 192 .. 0x80 + 256];
        std.mem.writeInt(u32, sh3[4..8], 4, .little); // SHT_RELA
        std.mem.writeInt(u64, sh3[32..40], 24, .little);
    }

    // Sym 1: st_name=1 ("my_kern.kd"), st_value=0x40
    const sym1 = buf[0x180 + 24 .. 0x180 + 48];
    std.mem.writeInt(u32, sym1[0..4], 1, .little);
    std.mem.writeInt(u64, sym1[8..16], 0x40, .little);

    // Strtab: "\0my_kern.kd\0"
    const sname = "my_kern.kd";
    @memcpy(buf[0x1C1 .. 0x1C1 + sname.len], sname);
    return buf;
}

test "rdna_kfd_pm4: parseHsacoElf parses valid ELF64 and rejects truncated, relocated, and overflowing ELFs" {
    const a = std.testing.allocator;
    const good = try buildSyntheticHsacoElf(a, false);
    defer a.free(good);

    var parsed = try parseHsacoElf(a, good);
    defer parsed.deinit(a);
    try std.testing.expectEqual(@as(usize, 0x100), parsed.image_span);
    try std.testing.expectEqual(@as(?u64, 0x40), parsed.findKdVaddr("my_kern"));
    try std.testing.expectEqual(@as(?u64, null), parsed.findKdVaddr("missing"));

    // Truncated ELF fails closed.
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, good[0..32]));
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, good[0..0x240]));

    // Relocations (SHT_RELA) fail closed.
    const rela = try buildSyntheticHsacoElf(a, true);
    defer a.free(rela);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, rela));

    // Overflowing e_phoff + i * e_phentsize fails closed without panic.
    const ovf_ph = try a.dupe(u8, good);
    defer a.free(ovf_ph);
    std.mem.writeInt(u64, ovf_ph[32..40], std.math.maxInt(u64) - 8, .little);
    std.mem.writeInt(u16, ovf_ph[56..58], 2, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, ovf_ph));

    // Overflowing e_shoff + i * e_shentsize AND near-maxInt e_shoff (off + 4) fail closed without panic (F2).
    const ovf_sh = try a.dupe(u8, good);
    defer a.free(ovf_sh);
    std.mem.writeInt(u64, ovf_sh[40..48], std.math.maxInt(u64) - 8, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, ovf_sh));
    std.mem.writeInt(u64, ovf_sh[40..48], std.math.maxInt(u64) - 2, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, ovf_sh));

    // Near-maxInt e_phoff (off + 8) also fails closed without panic.
    std.mem.writeInt(u64, ovf_ph[32..40], std.math.maxInt(u64) - 2, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, ovf_ph));

    // Overflowing st_value + 64 fails closed without panic.
    const ovf_sym = try a.dupe(u8, good);
    defer a.free(ovf_sym);
    std.mem.writeInt(u64, ovf_sym[0x180 + 24 + 8 .. 0x180 + 24 + 16], std.math.maxInt(u64) - 16, .little);
    try std.testing.expectError(Error.PipelineCompileFailed, parseHsacoElf(a, ovf_sym));
}

test "rdna_kfd_pm4: full ring reclaim, failed_at recovery, and lock-free wait published-wptr safety" {
    var ring_buf: [256]u32 = @splat(0);
    var wptr_mem: u64 = 0;
    var rptr_mem: u64 = 0;
    var db_mem: u64 = 0;
    var sig_mem: u64 = 0;
    var hdp_mem: u32 = 0;

    var ctx: Context = .{};
    ctx.pm4 = .{
        .ring = @ptrCast(&ring_buf),
        .ring_dwords = ring_buf.len,
        .ring_mask = ring_buf.len - 1,
        .wptr_ptr = @ptrCast(&wptr_mem),
        .rptr_ptr = @ptrCast(&rptr_mem),
        .doorbell_ptr = @ptrCast(&db_mem),
        .sig_ptr = @ptrCast(&sig_mem),
        .sig_va = 0x10_0030_0000,
        .is_gfx12 = true,
        .hdp_ptr = @ptrCast(&hdp_mem),
    };
    ctx.pm4.emitInitPackets();

    // Full ring returns null from ringTake until GPU signal advances past needed_sig.
    ctx.pm4.wptr = 192;
    sig_mem = 0;
    try std.testing.expect(ctx.pm4.ringTake(ctx.pm4.chunkDwords(), ctx.pm4.reserveDwords()) == null);
    sig_mem = 192;
    try std.testing.expect(ctx.pm4.ringTake(ctx.pm4.chunkDwords(), ctx.pm4.reserveDwords()) != null);

    // Wait publishes ONLY last_published_wptr (with gfx12 HDP write-1 flush) on 10 ms re-ring,
    // raises failed_at on timeout, and recovers automatically once sig >= failed_at.
    ctx.pm4.wptr = 32;
    sig_mem = 0;
    const published = try ctx.fence(5 * std.time.ns_per_ms);
    ctx.pm4.wptr = published + 17; // simulate another submit mid-write
    hdp_mem = 0;
    db_mem = 0;
    try std.testing.expect(!ctx.wait(published, monotonicNs(), 15 * std.time.ns_per_ms, 0, false));
    try std.testing.expect(ctx.isStalledOrFaulted());
    try std.testing.expectEqual(@as(u32, 1), hdp_mem);
    try std.testing.expectEqual(published, db_mem);

    // Completion path: once GPU writes sig == published, wait returns true and queue recovers.
    sig_mem = published;
    try std.testing.expect(ctx.wait(published, monotonicNs(), 5 * std.time.ns_per_ms, 0, false));
    try std.testing.expect(!ctx.isStalledOrFaulted());

    // Every new signal starts the time limit again, also for a waiter that did not see it itself.
    const base = monotonicNs();
    try std.testing.expectEqual(base + 100, ctx.deadlineNs(published, base, 0, 100));
    try std.testing.expectEqual(base + 100, ctx.deadlineNs(published, base + 50, 0, 100));
    try std.testing.expectEqual(base + 150, ctx.deadlineNs(published + 1, base + 50, 0, 100));

    // VM fault stays permanently fatal even after sig advances.
    ctx.vm_faulted.store(true, .release);
    try std.testing.expect(ctx.isStalledOrFaulted());
}
