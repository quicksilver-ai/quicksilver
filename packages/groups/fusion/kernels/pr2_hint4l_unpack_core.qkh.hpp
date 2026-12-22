// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 2 HINT4L MoE -> int8 unpack core and hooks (MOE-19: UNPACK_V4=3).
// Preserves exact TurboNAX HINT4_LUT_G16 table, 8 KiB threadgroup ushort lut_u16[4096] byte-pair
// lookup, CHUNKS16_PER_THREAD=32, 1-ahead prefetch (pw_cur/pw_nxt, mu_cur/mu_nxt), and
// simd_shuffle(mu_cur, lane>>4) broadcast for 0-ULP parity and full memory bandwidth.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct Hint4lMoeG16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return (qs_i8)ctx.qs__op_w_packed[ctx.col_idx];
    }
};

struct StoreHint4lMoeI8 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
static inline uint4 qs_h4_decode_v4_pack16(const threadgroup ushort* lut_u16, uint2 pw, uint m4) {
    const threadgroup ushort* t = lut_u16 + (m4 << 8);
    const uint a = pw.x;
    const uint b = pw.y;
    const uint p0 = uint(t[a & 0xFFu]) | (uint(t[(a >> 8) & 0xFFu]) << 16);
    const uint p1 = uint(t[(a >> 16) & 0xFFu]) | (uint(t[a >> 24]) << 16);
    const uint p2 = uint(t[b & 0xFFu]) | (uint(t[(b >> 8) & 0xFFu]) << 16);
    const uint p3 = uint(t[(b >> 16) & 0xFFu]) | (uint(t[b >> 24]) << 16);
    return uint4(p0, p1, p2, p3);
}
#endif

/// MOE-19 UNPACK_V4=3 core (`smem_bytes = 8192`).
/// Grid: `(ceil(total_chunks16 / (256 * 32)), 1, 1)`, TG: `(256, 1, 1)`.
struct Hint4lUnpackV43Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint tid = QS_THREAD_IDX_X();
        const uint lane = tid & 31u;
        const size_t total_chunks16 = size_t(p.qs__op_total_chunks16);
        const size_t w_off16 = size_t(p.qs__op_chunk16_offset);
        constexpr uint CHUNKS16_PER_THREAD = 32u;

        threadgroup ushort* lut_u16 = reinterpret_cast<threadgroup ushort*>(smem);
        {
            const uint lo_nib = tid & 0xFu;
            const uint hi_nib = tid >> 4;
#pragma clang loop unroll(full)
            for (uint m = 0u; m < 16u; ++m) {
                const uint base_m = m << 4;
                const uchar v0 = uchar(qs_hint4_lut_g16[base_m | lo_nib]);
                const uchar v1 = uchar(qs_hint4_lut_g16[base_m | hi_nib]);
                lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint2* W = reinterpret_cast<const device uint2*>(b.qs__op_w_packed);
        const device ulong* MS = reinterpret_cast<const device ulong*>(b.qs__op_mscales);
        device uint4* Q = reinterpret_cast<device uint4*>(b.qs__op_q_out);

        const size_t base16 = size_t(QS_BLOCK_IDX_X()) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);
        const size_t sg_base16 = base16 - size_t(lane);
        const bool fast_full = ((w_off16 & 15u) == 0u) && ((sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16);

        if (fast_full) {
            const ushort sg_half = ushort(lane >> 4);
            const uint m_sh = (lane & 15u) << 2;
            uint2 pw_cur = W[w_off16 + base16];
            const size_t m_word0 = (w_off16 + sg_base16) >> 4;
            uint2 mu_cur = (lane < 2u) ? as_type<uint2>(MS[m_word0 + lane]) : uint2(0u);
#pragma clang loop unroll_count(4)
            for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                const size_t idx16 = base16 + size_t(u) * 256u;
                uint2 pw_nxt = uint2(0u);
                uint2 mu_nxt = uint2(0u);
                if (u + 1u < CHUNKS16_PER_THREAD) {
                    const size_t nxt16 = idx16 + 256u;
                    pw_nxt = W[w_off16 + nxt16];
                    const size_t m_word_nxt = (w_off16 + sg_base16 + size_t(u + 1u) * 256u) >> 4;
                    mu_nxt = (lane < 2u) ? as_type<uint2>(MS[m_word_nxt + lane]) : uint2(0u);
                }
                const uint2 mu_bcast = simd_shuffle(mu_cur, sg_half);
                const ulong m64 = as_type<ulong>(mu_bcast);
                const uint m4 = uint((m64 >> m_sh) & 0xFul);
                Q[idx16] = qs_h4_decode_v4_pack16(lut_u16, pw_cur, m4);
                pw_cur = pw_nxt;
                mu_cur = mu_nxt;
            }
        } else {
            for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                const size_t idx16 = base16 + size_t(u) * 256u;
                const bool valid = (idx16 < total_chunks16);
                const size_t g_idx16 = w_off16 + idx16;
                const uint2 pw = valid ? W[g_idx16] : uint2(0u);
                const ulong m64 = valid ? MS[g_idx16 >> 4] : 0ul;
                const uint m4 = uint((m64 >> ((g_idx16 & 15u) << 2)) & 0xFul);
                const uint4 wr = qs_h4_decode_v4_pack16(lut_u16, pw, m4);
                if (valid) Q[idx16] = wr;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
