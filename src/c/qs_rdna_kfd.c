// SPDX-License-Identifier: Apache-2.0
// Direct Linux x86_64 AMDKFD PM4 compute-queue syscall shim for RDNA 3.5 (gfx1151) and RDNA 4 (gfx1201).
// Uses public Linux kernel UAPI (include/uapi/linux/kfd_ioctl.h, include/uapi/drm/amdgpu_drm.h) verbatim from ROCm/plasm 63fd4bb.

#if defined(__linux__) && defined(__x86_64__)

#include "qs_rdna_kfd.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define QS_AMDKFD_IOC_CREATE_QUEUE            0xc0604b02U
#define QS_AMDKFD_IOC_DESTROY_QUEUE           0xc0084b03U
#define QS_AMDKFD_IOC_CREATE_EVENT            0xc0204b08U
#define QS_AMDKFD_IOC_DESTROY_EVENT           0x40084b09U
#define QS_AMDKFD_IOC_RESET_EVENT             0x40084b0bU
#define QS_AMDKFD_IOC_WAIT_EVENTS             0xc0184b0cU
#define QS_AMDKFD_IOC_ACQUIRE_VM              0x40084b15U
#define QS_AMDKFD_IOC_ALLOC_MEMORY_OF_GPU     0xc0284b16U
#define QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU      0x40084b17U
#define QS_AMDKFD_IOC_MAP_MEMORY_TO_GPU       0xc0184b18U
#define QS_AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU   0xc0184b19U
#define QS_AMDKFD_IOC_RUNTIME_ENABLE          0xc0104b25U

#define QS_KFD_IOC_EVENT_MEMORY               8U
#define QS_KFD_IOC_WAIT_RESULT_COMPLETE       0U
#define QS_KFD_QUEUE_TYPE_COMPUTE             0U

#define QS_KFD_MEM_MMIO_REMAP                 0x00000010U
#define QS_KFD_MEM_COHERENT                   0x04000000U
#define QS_KFD_MEM_WRITABLE                   0x80000000U
#define QS_DRM_IOCTL_SYNCOBJ_CREATE           0xc00864bfU
#define QS_DRM_IOCTL_SYNCOBJ_DESTROY          0x400864c0U
#define QS_DRM_IOCTL_SYNCOBJ_WAIT             0xc02864c3U
#define QS_DRM_IOCTL_GEM_CLOSE                0x40086409U
#define QS_DRM_IOCTL_AMDGPU_GEM_CREATE        0xc0206440U
#define QS_DRM_IOCTL_AMDGPU_GEM_VA            0x40406448U
#define QS_AMDGPU_GEM_DOMAIN_GTT              2ULL
#define QS_AMDGPU_VA_OP_MAP                   1U
#define QS_AMDGPU_VA_OP_UNMAP                 2U
#define QS_AMDGPU_VM_PAGE_READABLE            (1U << 1)


typedef struct {
    uint32_t drm_fd;
    uint32_t gpu_id;
} qs_kfd_acquire_vm_args_t;

typedef struct {
    uint64_t r_debug;
    uint32_t mode_mask;
    uint32_t capabilities_mask;
} qs_kfd_runtime_enable_args_t;

typedef struct {
    uint64_t va_addr;
    uint64_t size;
    uint64_t handle;
    uint64_t mmap_offset;
    uint32_t gpu_id;
    uint32_t flags;
} qs_kfd_alloc_mem_args_t;

typedef struct {
    uint64_t handle;
} qs_kfd_free_mem_args_t;

typedef struct {
    uint64_t handle;
    uint64_t device_ids_array_ptr;
    uint32_t n_devices;
    uint32_t n_success;
} qs_kfd_map_mem_args_t;

typedef struct {
    uint64_t ring_base_address;
    uint64_t write_pointer_address;
    uint64_t read_pointer_address;
    uint64_t doorbell_offset;
    uint32_t ring_size;
    uint32_t gpu_id;
    uint32_t queue_type;
    uint32_t queue_percentage;
    uint32_t queue_priority;
    uint32_t queue_id;
    uint64_t eop_buffer_address;
    uint64_t eop_buffer_size;
    uint64_t ctx_save_restore_address;
    uint32_t ctx_save_restore_size;
    uint32_t ctl_stack_size;
    uint32_t sdma_engine_id;
    uint32_t metadata_ring_size;
} qs_kfd_create_queue_args_t;

typedef struct {
    uint32_t queue_id;
    uint32_t pad;
} qs_kfd_destroy_queue_args_t;

typedef struct {
    uint64_t event_page_offset;
    uint32_t event_trigger_data;
    uint32_t event_type;
    uint32_t auto_reset;
    uint32_t node_id;
    uint32_t event_id;
    uint32_t event_slot_index;
} qs_kfd_create_event_args_t;

typedef struct {
    uint32_t event_id;
    uint32_t pad;
} qs_kfd_event_id_args_t;

typedef struct {
    uint64_t events_ptr;
    uint32_t num_events;
    uint32_t wait_for_all;
    uint32_t timeout;
    uint32_t wait_result;
} qs_kfd_wait_events_args_t;

_Static_assert(sizeof(qs_kfd_acquire_vm_args_t) == 8, "acquire_vm_args");
_Static_assert(sizeof(qs_kfd_runtime_enable_args_t) == 16, "runtime_enable_args");
_Static_assert(sizeof(qs_kfd_alloc_mem_args_t) == 40, "alloc_mem_args");
_Static_assert(sizeof(qs_kfd_free_mem_args_t) == 8, "free_mem_args");
_Static_assert(sizeof(qs_kfd_map_mem_args_t) == 24, "map_mem_args");
_Static_assert(sizeof(qs_kfd_create_queue_args_t) == 96, "create_queue_args");
_Static_assert(sizeof(qs_kfd_destroy_queue_args_t) == 8, "destroy_queue_args");
_Static_assert(sizeof(qs_kfd_create_event_args_t) == 32, "create_event_args");
_Static_assert(sizeof(qs_kfd_event_id_args_t) == 8, "event_id_args");
_Static_assert(sizeof(qs_kfd_wait_events_args_t) == 24, "wait_events_args");

static ssize_t read_small_file(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    size_t total = 0;
    while (total + 1 < cap) {
        ssize_t n = read(fd, buf + total, cap - 1 - total);
        if (n <= 0) break;
        total += (size_t)n;
    }
    close(fd);
    buf[total] = '\0';
    return (ssize_t)total;
}

static int find_prop_u64(const char *text, const char *key, uint64_t *out) {
    size_t klen = strlen(key);
    const char *p = text;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        if (llen > klen && memcmp(p, key, klen) == 0 && p[klen] == ' ') {
            char *endp = NULL;
            unsigned long long v = strtoull(p + klen + 1, &endp, 10);
            if (endp != p + klen + 1) {
                *out = (uint64_t)v;
                return 1;
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

int qs_kfd_probe_gfx1151(qs_kfd_node_props_t *out) {
    char path[160];
    char buf[8192];
    if (!out) return 0;
    for (unsigned idx = 0; idx < 64; ++idx) {
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/gpu_id", idx);
        if (read_small_file(path, buf, 64) <= 0) break;
        unsigned long gid = strtoul(buf, NULL, 10);
        if (gid == 0) continue;

        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/properties", idx);
        if (read_small_file(path, buf, sizeof(buf)) <= 0) continue;

        uint64_t gfxv = 0;
        if (!find_prop_u64(buf, "gfx_target_version", &gfxv) || gfxv != 110501ULL) continue;

        uint64_t cwsr_size = 0, ctl_stack = 0, num_xcc = 1, simd_count = 0, simd_per_cu = 2;
        uint64_t render_minor = 0, loc_id = 0, domain = 0;
        if (!find_prop_u64(buf, "cwsr_size", &cwsr_size)) return 0;
        if (!find_prop_u64(buf, "ctl_stack_size", &ctl_stack)) return 0;
        (void)find_prop_u64(buf, "num_xcc", &num_xcc);
        if (num_xcc == 0) num_xcc = 1;
        if (!find_prop_u64(buf, "simd_count", &simd_count)) return 0;
        (void)find_prop_u64(buf, "simd_per_cu", &simd_per_cu);
        if (simd_per_cu == 0) simd_per_cu = 2;
        if (!find_prop_u64(buf, "drm_render_minor", &render_minor)) return 0;
        (void)find_prop_u64(buf, "location_id", &loc_id);
        (void)find_prop_u64(buf, "domain", &domain);

        memset(out, 0, sizeof(*out));
        out->gpu_id = (uint32_t)gid;
        out->gfx_ver = (uint32_t)gfxv;
        out->cwsr_size = (uint32_t)cwsr_size;
        out->ctl_stack_size = (uint32_t)ctl_stack;
        out->num_xcc = (uint32_t)num_xcc;
        out->simd_count = (uint32_t)simd_count;
        out->simd_per_cu = (uint32_t)simd_per_cu;
        out->drm_render_minor = (uint32_t)render_minor;
        out->location_id = (uint32_t)loc_id;
        out->domain = (uint32_t)domain;

        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/mem_banks/0/properties", idx);
        if (read_small_file(path, buf, 1024) > 0) {
            uint64_t sz = 0;
            if (find_prop_u64(buf, "size_in_bytes", &sz)) {
                out->mem_bytes = sz;
            }
        }
        return 1;
    }
    return 0;
}


int qs_kfd_probe_rdna(int device_ordinal, qs_kfd_node_props_t *out) {
    char path[160];
    char buf[8192];
    if (!out) return 0;
    int seen_gpu = 0;
    for (unsigned idx = 0; idx < 64; ++idx) {
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/gpu_id", idx);
        if (read_small_file(path, buf, 64) <= 0) break;
        unsigned long gid = strtoul(buf, NULL, 10);
        if (gid == 0) continue;

        int cur_ord = seen_gpu++;
        if (device_ordinal >= 0 && cur_ord != device_ordinal) continue;

        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/properties", idx);
        if (read_small_file(path, buf, sizeof(buf)) <= 0) continue;

        uint64_t gfxv = 0;
        if (!find_prop_u64(buf, "gfx_target_version", &gfxv)) continue;
        if (gfxv != 110501ULL && gfxv != 120001ULL) {
            if (device_ordinal >= 0) return 0;
            continue;
        }

        uint64_t cwsr_size = 0, ctl_stack = 0, num_xcc = 1, simd_count = 0, simd_per_cu = 2;
        uint64_t render_minor = 0, loc_id = 0, domain = 0;
        if (!find_prop_u64(buf, "cwsr_size", &cwsr_size)) return 0;
        if (!find_prop_u64(buf, "ctl_stack_size", &ctl_stack)) return 0;
        (void)find_prop_u64(buf, "num_xcc", &num_xcc);
        if (num_xcc == 0) num_xcc = 1;
        if (!find_prop_u64(buf, "simd_count", &simd_count)) return 0;
        (void)find_prop_u64(buf, "simd_per_cu", &simd_per_cu);
        if (simd_per_cu == 0) simd_per_cu = 2;
        if (!find_prop_u64(buf, "drm_render_minor", &render_minor)) return 0;
        (void)find_prop_u64(buf, "location_id", &loc_id);
        (void)find_prop_u64(buf, "domain", &domain);

        memset(out, 0, sizeof(*out));
        out->gpu_id = (uint32_t)gid;
        out->gfx_ver = (uint32_t)gfxv;
        out->cwsr_size = (uint32_t)cwsr_size;
        out->ctl_stack_size = (uint32_t)ctl_stack;
        out->num_xcc = (uint32_t)num_xcc;
        out->simd_count = (uint32_t)simd_count;
        out->simd_per_cu = (uint32_t)simd_per_cu;
        out->drm_render_minor = (uint32_t)render_minor;
        out->location_id = (uint32_t)loc_id;
        out->domain = (uint32_t)domain;

        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/mem_banks/0/properties", idx);
        if (read_small_file(path, buf, 1024) > 0) {
            uint64_t sz = 0;
            if (find_prop_u64(buf, "size_in_bytes", &sz)) {
                out->mem_bytes = sz;
            }
        }
        return 1;
    }
    return 0;
}

static void qs_drm_vm_fence_best_effort(int fd_drm) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return;
    uint64_t deadline = (uint64_t)(ts.tv_sec + 5) * 1000000000ULL + (uint64_t)ts.tv_nsec;
    uint64_t sync_create[1] = {0};
    if (ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_SYNCOBJ_CREATE, sync_create) != 0) return;
    uint32_t sync_handle = (uint32_t)sync_create[0];

    uint64_t gem[4] = { 4096, 4096, QS_AMDGPU_GEM_DOMAIN_GTT, 0 };
    if (ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_AMDGPU_GEM_CREATE, gem) == 0) {
        uint32_t bo_handle = (uint32_t)gem[0];
        struct {
            uint32_t handle;
            uint32_t pad;
            uint32_t op;
            uint32_t flags;
            uint64_t va;
            uint64_t offset;
            uint64_t map_size;
            uint64_t vm_timeline_point;
            uint32_t vm_timeline_syncobj_out;
            uint32_t num_syncobj_handles;
            uint64_t input_fence_syncobj_handles;
        } va_req;
        _Static_assert(sizeof(va_req) == 64, "drm_amdgpu_gem_va");
        memset(&va_req, 0, sizeof(va_req));
        va_req.handle = bo_handle;
        va_req.flags = QS_AMDGPU_VM_PAGE_READABLE;
        va_req.va = 0x0000001000000000ULL;
        va_req.map_size = 4096;
        va_req.vm_timeline_syncobj_out = sync_handle;

        struct {
            uint64_t handles;
            uint64_t timeout_nsec;
            uint32_t count_handles;
            uint32_t flags;
            uint32_t first_signaled;
            uint32_t pad;
        } wait_req;
        memset(&wait_req, 0, sizeof(wait_req));
        wait_req.handles = (uint64_t)(uintptr_t)&sync_handle;
        wait_req.timeout_nsec = deadline;
        wait_req.count_handles = 1;

        for (uint32_t op = QS_AMDGPU_VA_OP_MAP; op <= QS_AMDGPU_VA_OP_UNMAP; ++op) {
            va_req.op = op;
            if (ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_AMDGPU_GEM_VA, &va_req) != 0) break;
            (void)ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_SYNCOBJ_WAIT, &wait_req);
        }
        uint64_t close_req[1] = { bo_handle };
        (void)ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_GEM_CLOSE, close_req);
    }
    uint64_t destroy_req[1] = { sync_handle };
    (void)ioctl(fd_drm, (unsigned long)QS_DRM_IOCTL_SYNCOBJ_DESTROY, destroy_req);
}

int qs_kfd_open_and_acquire_vm_ex(
    uint32_t drm_render_minor,
    uint32_t gpu_id,
    int is_gfx12,
    int *out_fd_kfd,
    int *out_fd_drm,
    int *out_errno
) {
    if (out_errno) *out_errno = 0;
    int fd_kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (fd_kfd < 0) {
        if (out_errno) *out_errno = errno;
        return -1;
    }
    char rpath[64];
    snprintf(rpath, sizeof(rpath), "/dev/dri/renderD%u", drm_render_minor);
    int fd_drm = open(rpath, O_RDWR | O_CLOEXEC);
    if (fd_drm < 0) {
        if (out_errno) *out_errno = errno;
        close(fd_kfd);
        return -2;
    }
    if (is_gfx12) {
        qs_drm_vm_fence_best_effort(fd_drm);
    }
    qs_kfd_acquire_vm_args_t acq;
    acq.drm_fd = (uint32_t)fd_drm;
    acq.gpu_id = gpu_id;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_ACQUIRE_VM, &acq) != 0) {
        if (out_errno) *out_errno = errno;
        close(fd_drm);
        close(fd_kfd);
        return -3;
    }
    qs_kfd_runtime_enable_args_t rt;
    rt.r_debug = 0;
    rt.mode_mask = 1;
    rt.capabilities_mask = 0;
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_RUNTIME_ENABLE, &rt);

    *out_fd_kfd = fd_kfd;
    *out_fd_drm = fd_drm;
    return 0;
}

void *qs_kfd_map_hdp(int fd_kfd, uint32_t gpu_id, uint64_t va, uint64_t *out_handle) {
    qs_kfd_alloc_mem_args_t a;
    memset(&a, 0, sizeof(a));
    a.va_addr = va;
    a.size = 4096;
    a.gpu_id = gpu_id;
    a.flags = QS_KFD_MEM_MMIO_REMAP | QS_KFD_MEM_WRITABLE | QS_KFD_MEM_COHERENT;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) return NULL;
    void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd_kfd, (off_t)a.mmap_offset);
    if (p == MAP_FAILED) {
        qs_kfd_free_mem_args_t f = { a.handle };
        (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
        return NULL;
    }
    if (out_handle) *out_handle = a.handle;
    return p;
}

void qs_kfd_unmap_hdp(int fd_kfd, void *ptr, uint64_t handle) {
    if (ptr) (void)munmap(ptr, 4096);
    if (fd_kfd >= 0 && handle != 0) {
        qs_kfd_free_mem_args_t f = { handle };
        (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
    }
}

int qs_kfd_open_and_acquire_vm(
    uint32_t drm_render_minor,
    uint32_t gpu_id,
    int *out_fd_kfd,
    int *out_fd_drm,
    int *out_errno
) {
    return qs_kfd_open_and_acquire_vm_ex(drm_render_minor, gpu_id, 0, out_fd_kfd, out_fd_drm, out_errno);
}

int qs_kfd_create_mem_event(int fd_kfd, uint32_t *out_event_id) {
    qs_kfd_create_event_args_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.event_type = QS_KFD_IOC_EVENT_MEMORY;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_CREATE_EVENT, &ev) != 0) return 0;
    *out_event_id = ev.event_id;
    return 1;
}

void qs_kfd_destroy_event(int fd_kfd, uint32_t event_id) {
    qs_kfd_event_id_args_t de = { event_id, 0 };
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_DESTROY_EVENT, &de);
}

uint64_t qs_kfd_check_vm_fault(int fd_kfd, uint32_t event_id, uint32_t timeout_ms) {
    uint8_t ev_data[48];
    memset(ev_data, 0, sizeof(ev_data));
    memcpy(ev_data + 40, &event_id, sizeof(event_id));
    qs_kfd_wait_events_args_t w;
    w.events_ptr = (uint64_t)(uintptr_t)ev_data;
    w.num_events = 1;
    w.wait_for_all = 1;
    w.timeout = timeout_ms;
    w.wait_result = 0xffffffffU;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_WAIT_EVENTS, &w) != 0) return 0;
    if (w.wait_result != QS_KFD_IOC_WAIT_RESULT_COMPLETE) return 0;
    uint64_t va_raw = 0;
    memcpy(&va_raw, ev_data + 16, sizeof(va_raw));
    qs_kfd_event_id_args_t r = { event_id, 0 };
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_RESET_EVENT, &r);
    return va_raw ? va_raw : 1ULL;
}

void qs_kfd_run_mes_helper(uint32_t drm_render_minor, uint32_t gpu_id) {
    char rpath[64];
    snprintf(rpath, sizeof(rpath), "/dev/dri/renderD%u", drm_render_minor);
    pid_t pid = fork();
    if (pid < 0) return;
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
#ifdef __NR_close_range
        (void)syscall(__NR_close_range, 0U, ~0U, 0U);
#endif
        int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd < 0) _exit(1);
        int drm = open(rpath, O_RDWR | O_CLOEXEC);
        if (drm < 0) _exit(1);
        qs_kfd_acquire_vm_args_t acq = { (uint32_t)drm, gpu_id };
        if (ioctl(kfd, (unsigned long)QS_AMDKFD_IOC_ACQUIRE_VM, &acq) != 0) _exit(1);
        (void)kill(getpid(), SIGSTOP);
        _exit(0);
    }

    char proc_path[96];
    snprintf(proc_path, sizeof(proc_path), "/sys/class/kfd/kfd/proc/%d", (int)pid);
    struct timespec ts_1ms = { 0, 1000000 };
    int status = 0;
    unsigned budget = 2000;
    int stopped = 0;
    while (budget-- > 0) {
        pid_t w = waitpid(pid, &status, WNOHANG | WUNTRACED);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) {
            nanosleep(&ts_1ms, NULL);
            continue;
        }
        if (WIFSTOPPED(status)) stopped = 1;
        break;
    }
    if (!stopped) {
        (void)kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        return;
    }

    int have_sys = (access(proc_path, F_OK) == 0);
    (void)kill(pid, SIGKILL);
    while (budget-- > 0) {
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w != 0) break;
        nanosleep(&ts_1ms, NULL);
    }
    if (have_sys) {
        while (budget-- > 0) {
            if (access(proc_path, F_OK) != 0 && errno == ENOENT) return;
            nanosleep(&ts_1ms, NULL);
        }
    } else {
        struct timespec ts_20ms = { 0, 20000000 };
        nanosleep(&ts_20ms, NULL);
    }
}

int qs_kfd_alloc_at(
    int fd_kfd,
    int fd_drm,
    uint32_t gpu_id,
    uint64_t va,
    size_t size,
    uint32_t flags,
    int map_cpu,
    uint64_t *out_handle
) {
    qs_kfd_alloc_mem_args_t a;
    memset(&a, 0, sizeof(a));
    a.va_addr = va;
    a.size = (uint64_t)size;
    a.gpu_id = gpu_id;
    a.flags = flags;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) return -1;

    if (map_cpu) {
        void *p = mmap((void *)(uintptr_t)va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_drm, (off_t)a.mmap_offset);
        if (p == MAP_FAILED || (uint64_t)(uintptr_t)p != va) {
            qs_kfd_free_mem_args_t f = { a.handle };
            (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
            return -2;
        }
    }

    uint32_t gid = gpu_id;
    qs_kfd_map_mem_args_t m;
    m.handle = a.handle;
    m.device_ids_array_ptr = (uint64_t)(uintptr_t)&gid;
    m.n_devices = 1;
    m.n_success = 0;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) != 0) {
        if (map_cpu) (void)munmap((void *)(uintptr_t)va, size);
        qs_kfd_free_mem_args_t f = { a.handle };
        (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
        return -3;
    }

    *out_handle = a.handle;
    return 0;
}

void qs_kfd_free_mem(
    int fd_kfd,
    uint32_t gpu_id,
    uint64_t va,
    size_t size,
    uint64_t handle,
    int cpu_mapped
) {
    if (handle == 0) return;
    uint32_t gid = gpu_id;
    qs_kfd_map_mem_args_t u;
    u.handle = handle;
    u.device_ids_array_ptr = (uint64_t)(uintptr_t)&gid;
    u.n_devices = 1;
    u.n_success = 0;
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
    if (cpu_mapped && va != 0 && size > 0) {
        (void)munmap((void *)(uintptr_t)va, size);
    }
    qs_kfd_free_mem_args_t f = { handle };
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
}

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
) {
    qs_kfd_create_queue_args_t cq;
    memset(&cq, 0, sizeof(cq));
    cq.ring_base_address = va_ring;
    cq.write_pointer_address = va_wptr;
    cq.read_pointer_address = va_rptr;
    cq.ring_size = (uint32_t)ring_size;
    cq.gpu_id = gpu_id;
    cq.queue_type = QS_KFD_QUEUE_TYPE_COMPUTE;
    cq.queue_percentage = 100;
    cq.queue_priority = 7;
    cq.eop_buffer_address = va_eop;
    cq.eop_buffer_size = 4096;
    cq.ctx_save_restore_address = va_cwsr;
    cq.ctx_save_restore_size = cwsr_size;
    cq.ctl_stack_size = ctl_stack_size;
    if (ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_CREATE_QUEUE, &cq) != 0) return -1;
    *out_queue_id = cq.queue_id;
    *out_doorbell_off = cq.doorbell_offset;
    return 0;
}

void qs_kfd_destroy_queue(int fd_kfd, uint32_t queue_id) {
    qs_kfd_destroy_queue_args_t dq = { queue_id, 0 };
    (void)ioctl(fd_kfd, (unsigned long)QS_AMDKFD_IOC_DESTROY_QUEUE, &dq);
}

void *qs_kfd_mmap_doorbell(int fd_kfd, uint64_t db_page_off, size_t slice_size) {
    void *p = mmap(NULL, slice_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_kfd, (off_t)db_page_off);
    return (p == MAP_FAILED) ? NULL : p;
}

void qs_kfd_munmap(void *ptr, size_t size) {
    if (ptr && size > 0) (void)munmap(ptr, size);
}

void qs_kfd_close(int fd) {
    if (fd >= 0) (void)close(fd);
}

#endif // defined(__linux__) && defined(__x86_64__)
