// SPDX-License-Identifier: Apache-2.0
// Shared host-side AMD HIP/AMDGCN Wave32 & Wave64 simulator for `qs_kernel.h` harnesses.
// Include before `qs_kernel.h`; undefine `device`/`global`/`shared` after kernel headers.

#ifndef QS_TEST_WAVE64_SIM_HPP
#define QS_TEST_WAVE64_SIM_HPP

#include <cstring>

static unsigned int g_hw_wave = 64u;
static unsigned int g_tid_x = 0u;
static unsigned int g_bdim_x = 64u;
static unsigned int g_wave_vals[256];

// Optional multi-step lockstep shuffle replay for full kernel-body execution:
// On pass `step`, calls `0..step-1` replay recorded wave values from `g_sim_step_vals`,
// while call `step` records each thread's actual argument `val` into `g_sim_next_vals[g_tid_x]`.
static bool g_sim_replay_enabled = false;
static unsigned int g_sim_step_idx = 0u;
static unsigned int g_sim_call_count = 0u;
static unsigned int g_sim_max_calls = 0u;
static unsigned int g_sim_step_vals[8][256];
static unsigned int g_sim_next_vals[256];

static inline unsigned int qs_sim_wavefrontsize() { return g_hw_wave; }
static inline unsigned int qs_sim_workgroup_id_x() { return 0u; }
static inline unsigned int qs_sim_workgroup_id_y() { return 0u; }
static inline unsigned int qs_sim_workitem_id_x() { return g_tid_x; }
static inline unsigned int qs_sim_workitem_id_y() { return 0u; }
static inline unsigned int qs_sim_workgroup_size_x() { return g_bdim_x; }
static inline unsigned int qs_sim_workgroup_size_y() { return 1u; }

static inline int qs_sim_ds_bpermute(int byte_addr, int val) {
    unsigned int hw_lane = (unsigned int)(byte_addr >> 2);
    unsigned int wave_base = (g_tid_x / g_hw_wave) * g_hw_wave;
    unsigned int src_idx = wave_base + (hw_lane % g_hw_wave);
    if (!g_sim_replay_enabled) {
        return (int)g_wave_vals[src_idx];
    }
    unsigned int call = g_sim_call_count++;
    if (call + 1u > g_sim_max_calls) g_sim_max_calls = call + 1u;
    if (call < g_sim_step_idx && call < 8u) {
        return (int)g_sim_step_vals[call][src_idx];
    }
    if (call == g_sim_step_idx && g_tid_x < 256u) {
        g_sim_next_vals[g_tid_x] = (unsigned int)val;
    }
    return val;
}

static inline void qs_sim_fence(int, const char*) {}
static inline void qs_sim_s_barrier() {}

#define __HIP__ 1
#define __AMDGCN__ 1
#define __builtin_amdgcn_wavefrontsize()        qs_sim_wavefrontsize()
#define __builtin_amdgcn_workgroup_id_x()       qs_sim_workgroup_id_x()
#define __builtin_amdgcn_workgroup_id_y()       qs_sim_workgroup_id_y()
#define __builtin_amdgcn_workgroup_id_z()       0u
#define __builtin_amdgcn_workitem_id_x()        qs_sim_workitem_id_x()
#define __builtin_amdgcn_workitem_id_y()        qs_sim_workitem_id_y()
#define __builtin_amdgcn_workitem_id_z()        0u
#define __builtin_amdgcn_workgroup_size_x()     qs_sim_workgroup_size_x()
#define __builtin_amdgcn_workgroup_size_y()     qs_sim_workgroup_size_y()
#define __builtin_amdgcn_workgroup_size_z()     1u
#define __builtin_amdgcn_ds_bpermute(addr, val) qs_sim_ds_bpermute((addr), (val))
#define __builtin_amdgcn_fence(ord, scope)      qs_sim_fence((ord), (scope))
#define __builtin_amdgcn_s_barrier()            qs_sim_s_barrier()

// Strip GPU-only address-space qualifiers for host execution while keeping `always_inline`.
#define device
#define global
#define shared

#endif // QS_TEST_WAVE64_SIM_HPP
