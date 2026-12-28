// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 Quicksilver Contributors (Apache-2.0)
// Ported from ROCm/plasm 63fd4bb (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
// Linux x86_64 AMDKFD direct PM4 compute-queue syscall shim for RDNA 3.5 (gfx1151) and RDNA 4 (gfx1201).
// Compiled on Linux x86_64 only; header is C11-portable for zig translate-c on all hosts.

#ifndef QS_RDNA_KFD_H
#define QS_RDNA_KFD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qs_kfd_node_props {
    uint32_t gpu_id;
    uint32_t gfx_ver;
    uint32_t cwsr_size;
    uint32_t ctl_stack_size;
    uint32_t num_xcc;
    uint32_t simd_count;
    uint32_t simd_per_cu;
    uint32_t drm_render_minor;
    uint32_t location_id;
    uint32_t domain;
    uint32_t large_bar;
    uint32_t pad0;
    uint64_t mem_bytes;
    char product_name[64];
} qs_kfd_node_props_t;

// Probes /sys/class/kfd topology for a gfx1151 (110501) or gfx1201 (120001) node matching
// device_ordinal (-1 = first matching RDNA node), including Large-BAR check and PCI product name.
// Returns 1 if found, 0 otherwise.
int qs_kfd_probe_rdna(int device_ordinal, qs_kfd_node_props_t *out);

void *qs_kfd_map_hdp(int fd_kfd, uint32_t gpu_id, uint64_t va, uint64_t *out_handle);
void qs_kfd_unmap_hdp(int fd_kfd, void *ptr, uint64_t handle);

// Opens /dev/kfd and /dev/dri/renderD<minor>, runs GFX12 DRM syncobj+GEM_VA fence when is_gfx12 != 0,
// and calls AMDKFD_IOC_ACQUIRE_VM and RUNTIME_ENABLE.
// Returns 0 on success, negative error stage (-1 open kfd, -2 open drm, -3 acquire_vm) on failure.
int qs_kfd_open_and_acquire_vm_ex(
    uint32_t drm_render_minor,
    uint32_t gpu_id,
    int is_gfx12,
    int *out_fd_kfd,
    int *out_fd_drm,
    int *out_errno
);

// Creates a best-effort KFD memory-exception event for VM-fault diagnostics. Returns 1 if created.
int qs_kfd_create_mem_event(int fd_kfd, uint32_t *out_event_id);
void qs_kfd_destroy_event(int fd_kfd, uint32_t event_id);

// Polls the KFD memory-exception event for up to timeout_ms. Returns faulting VA (or 1) if faulted, 0 otherwise.
uint64_t qs_kfd_check_vm_fault(int fd_kfd, uint32_t event_id, uint32_t timeout_ms);

// Runs the short-lived KFD helper process teardown workaround before queue-memory allocation (ROCm/plasm note 5).
void qs_kfd_run_mes_helper(uint32_t drm_render_minor, uint32_t gpu_id);

// Allocates a GPUVM buffer at fixed VA `va` using MAP_FIXED_NOREPLACE when map_cpu != 0, and maps it to gpu_id.
// Returns 0 on success, negative stage (-1 alloc, -2 mmap, -3 map_to_gpu) on failure.
int qs_kfd_alloc_at(
    int fd_kfd,
    int fd_drm,
    uint32_t gpu_id,
    uint64_t va,
    size_t size,
    uint32_t flags,
    int map_cpu,
    uint64_t *out_handle
);

void qs_kfd_free_mem(
    int fd_kfd,
    uint32_t gpu_id,
    uint64_t va,
    size_t size,
    uint64_t handle,
    int cpu_mapped
);

// Creates a direct PM4 compute queue (KFD_QUEUE_TYPE_COMPUTE = 0). Returns 0 on success, -1 on failure.
int qs_kfd_create_queue(
    int fd_kfd,
    uint32_t gpu_id,
    uint64_t va_ring,
    size_t ring_size,
    uint64_t va_wptr,
    uint64_t va_rptr,
    uint64_t va_eop,
    uint64_t va_cwsr,
    uint32_t cwsr_size,
    uint32_t ctl_stack_size,
    uint32_t *out_queue_id,
    uint64_t *out_doorbell_off
);

void qs_kfd_destroy_queue(int fd_kfd, uint32_t queue_id);
void *qs_kfd_mmap_doorbell(int fd_kfd, uint64_t db_page_off, size_t slice_size);
void qs_kfd_munmap(void *ptr, size_t size);
void qs_kfd_close(int fd);

#ifdef __cplusplus
}
#endif

#endif // QS_RDNA_KFD_H
