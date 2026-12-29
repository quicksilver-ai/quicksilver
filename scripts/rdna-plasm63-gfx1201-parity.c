// SPDX-License-Identifier: Apache-2.0
// Live R9700 (gfx1201) direct-/dev/kfd PM4 parity, OOB guard-byte, planted-error, and #204
// 0-ULP row-invariance runner for all 9 new ROCm/plasm 63fd4bb gfx1201 decode/MTP kernels
// plus uniform B=1..8 k_gemv_bf16_b8_fast:
//   rdna_matmul (4 + 4 b8 + bf16):
//     - k_gemv_q4_0_b4_fast vs CPU ref + 0-ULP rows 0..3 == k_gemv_q4_0_b8_fast
//     - k_gemv_q8_b4_fast   vs CPU ref + 0-ULP rows 0..3 == k_gemv_q8_b8_fast
//     - k_gemv_q8_b4_k8192  vs CPU ref + 0-ULP rows 0..3 == k_gemv_q8_b8_k8192
//     - k_lmhead_q4_0_b4_r128 vs CPU ref (incl. exact tie) + 0-ULP rows 0..3 (val+idx) == k_lmhead_q4_0_b8_r128
//     - k_gemv_bf16_b8_fast vs CPU ref + 0-ULP B=1..8 row invariance (Q1)
//   rdna_moe (1):
//     - k_router_dedup_b8 vs CPU ref (incl. ties + repeated experts) + 0-ULP B=1..8 row invariance
//   rdna_recurrent (4 + 1 b8):
//     - k_delta128_b4_fast vs CPU ref + 0-ULP rows 0..3 (out + 4 checkpoint states) == k_delta128_b8_fast
//     - k_hc_comb_norm vs CPU ref (shexp=0 & shexp!=0) + 0-ULP B=1..8 row invariance
//     - k_hc_norm vs CPU ref (q8_out=0 & q8_out!=0) + 0-ULP B=1..8 row invariance
//     - pf_misc_mtp_pack vs CPU byte-exact ref (N=1, 7, 64)
//
// Uses public Linux AMDKFD UAPI (/dev/kfd + /dev/dri/renderD<minor>) directly so it runs cleanly
// on discrete multi-GPU R9700 hosts without depending on ROCr HSA initialization.
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// ── Public Linux AMDKFD UAPI & GFX12 PM4 constants ───────────────────────────
#define IOC_CREATE_QUEUE          0xc0604b02UL
#define IOC_ACQUIRE_VM            0x40084b15UL
#define IOC_ALLOC_MEMORY_OF_GPU   0xc0284b16UL
#define IOC_MAP_MEMORY_TO_GPU     0xc0184b18UL
#define IOC_RUNTIME_ENABLE        0xc0104b25UL

#define KFD_MEM_VRAM          0x00000001U
#define KFD_MEM_GTT           0x00000002U
#define KFD_MEM_MMIO_REMAP    0x00000010U
#define KFD_MEM_UNCACHED      0x02000000U
#define KFD_MEM_COHERENT      0x04000000U
#define KFD_MEM_NO_SUBSTITUTE 0x10000000U
#define KFD_MEM_PUBLIC        0x20000000U
#define KFD_MEM_EXECUTABLE    0x40000000U
#define KFD_MEM_WRITABLE      0x80000000U

#define KFD_ALLOC_GTT_COH  (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
#define KFD_ALLOC_GTT_EXEC (KFD_ALLOC_GTT_COH | KFD_MEM_EXECUTABLE)
#define KFD_ALLOC_CWSR     (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_COHERENT)

#define PM4_SET_SH_REG_1          0xC0017602U
#define PM4_SET_SH_REG_2          0xC0027602U
#define PM4_SET_SH_REG_3          0xC0037602U
#define PM4_EVENT_WRITE_CS_FLUSH  0xC0004600U
#define PM4_CS_PARTIAL_FLUSH_G12  0x80000407U
#define PM4_ACQUIRE_MEM_HDR       0xC0065800U
#define PM4_GCR_SYS_G12           0x0001C3F1U
#define PM4_RELEASE_MEM_HDR       0xC0064900U
#define PM4_RELEASE_MEM_DW1_G12   0x06600514U
#define PM4_RELEASE_MEM_DW2       0x40000000U
#define PM4_DISPATCH_DIRECT_SC    0xC0031502U
#define PM4_DISPATCH_INIT_WAVE32  0x00008005U

#define SH_COMPUTE_START_X        0x0204U
#define SH_COMPUTE_NUM_THREAD_X   0x0207U
#define SH_COMPUTE_PGM_LO         0x020CU
#define SH_COMPUTE_PGM_RSRC1      0x0212U
#define SH_COMPUTE_RESOURCE_LIM   0x0215U
#define SH_COMPUTE_TMPRING_SIZE   0x0218U
#define SH_COMPUTE_RESTART_X      0x021BU
#define SH_COMPUTE_PGM_RSRC3      0x0228U
#define SH_COMPUTE_USER_DATA_0    0x0240U

#define RING_BYTES 0x80000U
#define RING_DW    (RING_BYTES / 4U)
#define RING_MASK  (RING_DW - 1U)

typedef struct { uint32_t drm_fd, gpu_id; } kfd_acq_t;
typedef struct { uint64_t r_debug; uint32_t mode_mask, caps_mask; } kfd_rt_t;
typedef struct { uint64_t va, size, handle, mmap_off; uint32_t gpu_id, flags; } kfd_alloc_t;
typedef struct { uint64_t handle; } kfd_free_t;
typedef struct { uint64_t handle, dev_ptr; uint32_t n_dev, n_ok; } kfd_map_t;
typedef struct {
    uint64_t ring_base, wptr, rptr, db_off;
    uint32_t ring_size, gpu_id, qtype, qpct, qprio, qid;
    uint64_t eop_va, eop_sz, cwsr_va;
    uint32_t cwsr_sz, ctl_sz, sdma_id, meta_sz;
} kfd_cq_t;

typedef struct {
    char name[128];
    uint64_t entry_va_shr8;
    uint32_t rsrc1, rsrc2, static_lds, kernarg_size;
} kd_sym_t;

typedef struct {
    int fd_kfd, fd_drm;
    uint32_t gpu_id, qid;
    uint64_t va_cursor;
    volatile uint32_t *ring;
    volatile uint64_t *wptr_p, *rptr_p, *db_p, *sig_p;
    volatile uint32_t *hdp_p;
    uint64_t sig_va, wptr, seq;
    uint8_t *ka_buf;
    uint64_t ka_va;
    kd_sym_t syms[64];
    int n_syms;
} kfd_ctx_t;

static ssize_t read_file_str(const char *p, char *buf, size_t cap) {
    int fd = open(p, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0) return -1;
    buf[n] = '\0';
    return n;
}

static int prop_u64(const char *txt, const char *key, uint64_t *out) {
    size_t klen = strlen(key);
    for (const char *p = txt; *p; ) {
        const char *nl = strchr(p, '\n');
        size_t l = nl ? (size_t)(nl - p) : strlen(p);
        if (l > klen && memcmp(p, key, klen) == 0 && p[klen] == ' ') {
            *out = strtoull(p + klen + 1, NULL, 10);
            return 1;
        }
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

static void *kfd_alloc_at(kfd_ctx_t *c, uint64_t va, size_t sz, uint32_t flags, int map_cpu, uint64_t *out_h) {
    sz = (sz + 4095ULL) & ~4095ULL;
    kfd_alloc_t a = { .va = va, .size = sz, .gpu_id = c->gpu_id, .flags = flags };
    if (ioctl(c->fd_kfd, IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) {
        fprintf(stderr, "KFD alloc failed va=0x%llx sz=%zu errno=%d\n", (unsigned long long)va, sz, errno);
        exit(1);
    }
    void *p = NULL;
    if (map_cpu) {
        p = mmap((void *)(uintptr_t)va, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, c->fd_drm, (off_t)a.mmap_off);
        if (p == MAP_FAILED || (uint64_t)(uintptr_t)p != va) {
            fprintf(stderr, "KFD mmap failed va=0x%llx errno=%d\n", (unsigned long long)va, errno);
            exit(1);
        }
    }
    uint32_t gid = c->gpu_id;
    kfd_map_t m = { .handle = a.handle, .dev_ptr = (uint64_t)(uintptr_t)&gid, .n_dev = 1 };
    if (ioctl(c->fd_kfd, IOC_MAP_MEMORY_TO_GPU, &m) != 0) {
        fprintf(stderr, "KFD map_to_gpu failed va=0x%llx errno=%d\n", (unsigned long long)va, errno);
        exit(1);
    }
    if (out_h) *out_h = a.handle;
    return p;
}

static void *kfd_alloc_gtt(kfd_ctx_t *c, size_t sz) {
    sz = (sz + 4095ULL) & ~4095ULL;
    uint64_t va = c->va_cursor;
    c->va_cursor += (sz + 0xFFFFULL) & ~0xFFFFULL;
    return kfd_alloc_at(c, va, sz, KFD_ALLOC_GTT_COH, 1, NULL);
}

static void kfd_init_gfx1201(kfd_ctx_t *c) {
    memset(c, 0, sizeof(*c));
    int want_ord = -1;
    const char *env_vis = getenv("ROCR_VISIBLE_DEVICES");
    if (env_vis && env_vis[0]) want_ord = atoi(env_vis);

    uint64_t cwsr_sz = 0, ctl_sz = 0, rminor = 0, simd = 0, simd_per_cu = 2, num_xcc = 1;
    int seen_gpu = 0, found = 0;
    char path[160], buf[8192];
    for (unsigned idx = 0; idx < 64; idx++) {
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/gpu_id", idx);
        if (read_file_str(path, buf, 64) <= 0) break;
        unsigned long gid = strtoul(buf, NULL, 10);
        if (gid == 0) continue;
        int ord = seen_gpu++;
        if (want_ord >= 0 && ord != want_ord) continue;
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%u/properties", idx);
        if (read_file_str(path, buf, sizeof(buf)) <= 0) continue;
        uint64_t gfxv = 0;
        if (!prop_u64(buf, "gfx_target_version", &gfxv) || gfxv != 120001ULL) continue;
        prop_u64(buf, "cwsr_size", &cwsr_sz);
        prop_u64(buf, "ctl_stack_size", &ctl_sz);
        prop_u64(buf, "drm_render_minor", &rminor);
        prop_u64(buf, "simd_count", &simd);
        prop_u64(buf, "simd_per_cu", &simd_per_cu);
        prop_u64(buf, "num_xcc", &num_xcc);
        if (simd_per_cu == 0) simd_per_cu = 2;
        if (num_xcc == 0) num_xcc = 1;
        c->gpu_id = (uint32_t)gid;
        found = 1;
        break;
    }
    if (!found) {
        fprintf(stderr, "No gfx1201 KFD node found (ROCR_VISIBLE_DEVICES=%s)\n", env_vis ? env_vis : "<unset>");
        exit(1);
    }

    c->fd_kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    snprintf(path, sizeof(path), "/dev/dri/renderD%llu", (unsigned long long)rminor);
    c->fd_drm = open(path, O_RDWR | O_CLOEXEC);
    if (c->fd_kfd < 0 || c->fd_drm < 0) {
        fprintf(stderr, "Failed to open /dev/kfd or %s (errno=%d)\n", path, errno);
        exit(1);
    }
    kfd_acq_t acq = { .drm_fd = (uint32_t)c->fd_drm, .gpu_id = c->gpu_id };
    if (ioctl(c->fd_kfd, IOC_ACQUIRE_VM, &acq) != 0) {
        fprintf(stderr, "ACQUIRE_VM failed errno=%d\n", errno);
        exit(1);
    }
    kfd_rt_t rt = { 0, 1, 0 };
    (void)ioctl(c->fd_kfd, IOC_RUNTIME_ENABLE, &rt);

    uint64_t base = 0x0000001000000000ULL;
    uint64_t va_ring = base + 0x00000000ULL;
    uint64_t va_eop  = base + 0x00100000ULL;
    uint64_t va_ptrs = base + 0x00200000ULL;
    uint64_t va_sig  = base + 0x00300000ULL;
    uint64_t va_cwsr = base + 0x00400000ULL;
    c->va_cursor = base + 0x02400000ULL;

    uint64_t cu_num = simd / simd_per_cu;
    uint64_t dbg_sz = ((cu_num * 32ULL * 32ULL) + 4095ULL) & ~4095ULL;
    uint64_t cwsr_tot = ((cwsr_sz + dbg_sz) * num_xcc + 4095ULL) & ~4095ULL;

    c->ring = (volatile uint32_t *)kfd_alloc_at(c, va_ring, RING_BYTES, KFD_ALLOC_GTT_EXEC, 1, NULL);
    (void)kfd_alloc_at(c, va_eop, 4096, KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE, 0, NULL);
    uint8_t *ptrs = (uint8_t *)kfd_alloc_at(c, va_ptrs, 4096, KFD_ALLOC_GTT_EXEC, 1, NULL);
    c->sig_p = (volatile uint64_t *)kfd_alloc_at(c, va_sig, 4096, KFD_ALLOC_GTT_EXEC, 1, NULL);
    uint8_t *cwsr = (uint8_t *)kfd_alloc_at(c, va_cwsr, (size_t)cwsr_tot, KFD_ALLOC_CWSR, 1, NULL);
    memset((void *)c->ring, 0, RING_BYTES);
    memset(ptrs, 0, 4096);
    memset((void *)c->sig_p, 0, 4096);
    memset(cwsr, 0, 64);
    uint32_t cwsr_u32 = (uint32_t)cwsr_sz, dbg_u32 = (uint32_t)(dbg_sz * num_xcc);
    memcpy(cwsr + 16, &cwsr_u32, 4);
    memcpy(cwsr + 20, &dbg_u32, 4);

    c->wptr_p = (volatile uint64_t *)ptrs;
    c->rptr_p = (volatile uint64_t *)(ptrs + 64);
    c->sig_va = va_sig;

    kfd_cq_t cq;
    memset(&cq, 0, sizeof(cq));
    cq.ring_base = va_ring;
    cq.wptr = va_ptrs;
    cq.rptr = va_ptrs + 64;
    cq.ring_size = RING_BYTES;
    cq.gpu_id = c->gpu_id;
    cq.qpct = 100;
    cq.qprio = 7;
    cq.eop_va = va_eop;
    cq.eop_sz = 4096;
    cq.cwsr_va = va_cwsr;
    cq.cwsr_sz = (uint32_t)cwsr_sz;
    cq.ctl_sz = (uint32_t)ctl_sz;
    if (ioctl(c->fd_kfd, IOC_CREATE_QUEUE, &cq) != 0) {
        fprintf(stderr, "CREATE_QUEUE failed errno=%d\n", errno);
        exit(1);
    }
    c->qid = cq.qid;
    uint64_t db_pg = cq.db_off & ~0x1FFFULL;
    size_t db_in = (size_t)(cq.db_off & 0x1FFFULL);
    uint8_t *db_m = (uint8_t *)mmap(NULL, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd_kfd, (off_t)db_pg);
    if (db_m == MAP_FAILED) { fprintf(stderr, "doorbell mmap failed\n"); exit(1); }
    c->db_p = (volatile uint64_t *)(db_m + db_in);

    kfd_alloc_t ha = { .va = base + 0x02200000ULL, .size = 4096, .gpu_id = c->gpu_id,
                       .flags = KFD_MEM_MMIO_REMAP | KFD_MEM_WRITABLE | KFD_MEM_COHERENT };
    if (ioctl(c->fd_kfd, IOC_ALLOC_MEMORY_OF_GPU, &ha) == 0) {
        void *hp = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd_kfd, (off_t)ha.mmap_off);
        if (hp != MAP_FAILED) c->hdp_p = (volatile uint32_t *)hp;
    }

    // Init SH registers once.
    uint32_t init_pkts[] = {
        PM4_SET_SH_REG_3, SH_COMPUTE_START_X, 0, 0, 0,
        PM4_SET_SH_REG_1, SH_COMPUTE_RESOURCE_LIM, 0,
        PM4_SET_SH_REG_1, SH_COMPUTE_TMPRING_SIZE, 0,
        PM4_SET_SH_REG_3, SH_COMPUTE_RESTART_X, 0, 0, 0,
        PM4_SET_SH_REG_1, SH_COMPUTE_PGM_RSRC3, 0,
    };
    for (size_t i = 0; i < sizeof(init_pkts) / 4; i++) c->ring[c->wptr++ & RING_MASK] = init_pkts[i];

    c->ka_buf = (uint8_t *)kfd_alloc_gtt(c, 4096);
    c->ka_va = (uint64_t)(uintptr_t)c->ka_buf;
    printf("R9700 KFD PM4 initialized: gpu_id=%u renderD%llu\n", c->gpu_id, (unsigned long long)rminor);
}

static void kfd_load_hsaco(kfd_ctx_t *c, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "open %s failed\n", path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    uint8_t *raw = (uint8_t *)malloc((size_t)st.st_size);
    if (read(fd, raw, (size_t)st.st_size) != st.st_size) { fprintf(stderr, "short read\n"); exit(1); }
    close(fd);

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)raw;
    const Elf64_Phdr *ph = (const Elf64_Phdr *)(raw + eh->e_phoff);
    uint64_t span = 0;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD && ph[i].p_vaddr + ph[i].p_memsz > span)
            span = ph[i].p_vaddr + ph[i].p_memsz;
    }
    span = (span + 4095ULL) & ~4095ULL;
    uint64_t code_va = c->va_cursor;
    c->va_cursor += (span + 0xFFFFULL) & ~0xFFFFULL;
    uint8_t *code = (uint8_t *)kfd_alloc_at(c, code_va, (size_t)span, KFD_ALLOC_GTT_EXEC, 1, NULL);
    memset(code, 0, (size_t)span);
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD && ph[i].p_filesz > 0)
            memcpy(code + ph[i].p_vaddr, raw + ph[i].p_offset, ph[i].p_filesz);
    }

    const Elf64_Shdr *sh = (const Elf64_Shdr *)(raw + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type != SHT_SYMTAB && sh[i].sh_type != SHT_DYNSYM) continue;
        const Elf64_Sym *sy = (const Elf64_Sym *)(raw + sh[i].sh_offset);
        const char *str = (const char *)(raw + sh[sh[i].sh_link].sh_offset);
        size_t n = sh[i].sh_size / sizeof(Elf64_Sym);
        for (size_t j = 0; j < n; j++) {
            const char *nm = str + sy[j].st_name;
            size_t nl = strlen(nm);
            if (nl > 3 && strcmp(nm + nl - 3, ".kd") == 0 && c->n_syms < 64) {
                kd_sym_t *ks = &c->syms[c->n_syms++];
                size_t cl = nl - 3;
                if (cl >= sizeof(ks->name)) cl = sizeof(ks->name) - 1;
                memcpy(ks->name, nm, cl);
                ks->name[cl] = '\0';
                uint64_t desc_va = code_va + sy[j].st_value;
                const uint8_t *kd = code + sy[j].st_value;
                uint32_t lds, ka; int64_t eoff; uint32_t r1, r2;
                memcpy(&lds, kd + 0, 4);
                memcpy(&ka, kd + 8, 4);
                memcpy(&eoff, kd + 16, 8);
                memcpy(&r1, kd + 48, 4);
                memcpy(&r2, kd + 52, 4);
                ks->entry_va_shr8 = (uint64_t)((int64_t)desc_va + eoff) >> 8;
                ks->rsrc1 = r1;
                ks->rsrc2 = r2;
                ks->static_lds = lds;
                ks->kernarg_size = ka;
            }
        }
    }
    free(raw);
}

static const kd_sym_t *find_sym(const kfd_ctx_t *c, const char *name) {
    for (int i = 0; i < c->n_syms; i++)
        if (strcmp(c->syms[i].name, name) == 0) return &c->syms[i];
    fprintf(stderr, "Missing kernel symbol %s.kd\n", name);
    exit(1);
}

static void kfd_dispatch_sync(kfd_ctx_t *c, const char *kname, const void *ka, size_t ka_sz, uint32_t grid_wg_x, uint32_t wg_x) {
    const kd_sym_t *ks = find_sym(c, kname);
    memset(c->ka_buf, 0, 256);
    memcpy(c->ka_buf, ka, ka_sz);

    uint32_t lds_blks = ((ks->static_lds + 511U) >> 9) & 0x1FFU;
    uint32_t r2 = (ks->rsrc2 & ~(0x1FFU << 15)) | (lds_blks << 15);
    c->seq++;
    uint64_t seq = c->seq;

    uint32_t pkts[] = {
        PM4_ACQUIRE_MEM_HDR, 0, 0xFFFFFFFFU, 0x00FFFFFFU, 0, 0, 10, PM4_GCR_SYS_G12,
        PM4_SET_SH_REG_2, SH_COMPUTE_PGM_LO, (uint32_t)ks->entry_va_shr8, (uint32_t)(ks->entry_va_shr8 >> 32),
        PM4_SET_SH_REG_2, SH_COMPUTE_PGM_RSRC1, ks->rsrc1, r2,
        PM4_SET_SH_REG_2, SH_COMPUTE_USER_DATA_0, (uint32_t)c->ka_va, (uint32_t)(c->ka_va >> 32),
        PM4_SET_SH_REG_3, SH_COMPUTE_NUM_THREAD_X, wg_x, 1, 1,
        PM4_DISPATCH_DIRECT_SC, grid_wg_x, 1, 1, PM4_DISPATCH_INIT_WAVE32,
        PM4_EVENT_WRITE_CS_FLUSH, PM4_CS_PARTIAL_FLUSH_G12,
        PM4_RELEASE_MEM_HDR, PM4_RELEASE_MEM_DW1_G12, PM4_RELEASE_MEM_DW2,
        (uint32_t)c->sig_va, (uint32_t)(c->sig_va >> 32),
        (uint32_t)seq, (uint32_t)(seq >> 32), 0,
    };
    for (size_t i = 0; i < sizeof(pkts) / 4; i++) c->ring[c->wptr++ & RING_MASK] = pkts[i];

    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (c->hdp_p) { *c->hdp_p = 1; __atomic_thread_fence(__ATOMIC_SEQ_CST); }
    *c->wptr_p = c->wptr;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    *c->db_p = c->wptr;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (*c->sig_p < seq) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if ((t1.tv_sec - t0.tv_sec) >= 5) {
            fprintf(stderr, "GPU timeout on kernel %s (sig=%llu want=%llu)\n",
                    kname, (unsigned long long)*c->sig_p, (unsigned long long)seq);
            exit(1);
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

// ── PRNG, numeric codecs, OOB guards, and strict checkers ────────────────────
static uint64_t g_rng = 0x517cc1b727220a95ULL;
static uint32_t rng_u32(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
static float rng_f(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0xFFFFFFU) / 16777216.0f);
}

static uint16_t f32_to_f16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000U;
    int32_t e = (int32_t)((u >> 23) & 0xFFU) - 127 + 15;
    uint32_t m = u & 0x7FFFFFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000U) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000U) << 16;
    uint32_t e = (h >> 10) & 0x1FU;
    uint32_t m = h & 0x3FFU;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = ldexpf((float)m, -24);
            return (s ? -v : v);
        }
    } else if (e == 31) u = s | 0x7F800000U | (m << 13);
    else u = s | ((e + 112U) << 23) | (m << 13);
    float out; memcpy(&out, &u, 4); return out;
}
static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out; memcpy(&out, &u, 4); return out;
}

#define GUARD_BYTES 4096U
#define GUARD_FILL  0xA5U

static void fill_guard(void *buf, size_t payload_bytes) {
    memset((uint8_t *)buf + payload_bytes, GUARD_FILL, GUARD_BYTES);
}
static int eval_guard(const void *buf, size_t payload_bytes, size_t *first_bad) {
    const uint8_t *g = (const uint8_t *)buf + payload_bytes;
    for (size_t i = 0; i < GUARD_BYTES; i++) {
        if (g[i] != GUARD_FILL) { *first_bad = i; return 0; }
    }
    return 1;
}
static void check_guard(const char *tag, const void *buf, size_t payload_bytes) {
    size_t bad = 0;
    if (!eval_guard(buf, payload_bytes, &bad)) {
        fprintf(stderr, "FAIL %-44s OOB guard corrupted at +%zu\n", tag, bad);
        exit(1);
    }
}

static int eval_f32_close(const float *got, const float *ref, size_t n, float abs_tol, float rel_tol, double *out_ma, double *out_rr) {
    double ma = 0.0, e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) { *out_ma = INFINITY; *out_rr = INFINITY; return 0; }
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > ma) ma = fabs(d);
        e2 += d * d;
        r2 += (double)ref[i] * (double)ref[i];
    }
    double rr = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
    *out_ma = ma; *out_rr = rr;
    return !(ma > (double)abs_tol || rr > (double)rel_tol);
}

static void check_f32_close(const char *tag, const float *got, const float *ref, size_t n, float abs_tol, float rel_tol) {
    double ma = 0.0, rr = 0.0;
    if (!eval_f32_close(got, ref, n, abs_tol, rel_tol, &ma, &rr)) {
        fprintf(stderr, "FAIL %-44s max_abs=%.3e rms_rel=%.3e (tol %.2e || %.2e)\n", tag, ma, rr, abs_tol, rel_tol);
        exit(1);
    }
    printf("PASS %-44s max_abs=%.2e rms_rel=%.2e\n", tag, ma, rr);
}

static void check_bit_exact(const char *tag, const void *a, const void *b, size_t nbytes) {
    const uint8_t *pa = (const uint8_t *)a, *pb = (const uint8_t *)b;
    for (size_t i = 0; i < nbytes; i++) {
        if (pa[i] != pb[i]) {
            fprintf(stderr, "FAIL %-44s bit mismatch at byte %zu (0x%02x != 0x%02x)\n", tag, i, pa[i], pb[i]);
            exit(1);
        }
    }
    printf("PASS %-44s 0-ULP bit-exact (%zu B)\n", tag, nbytes);
}

static void check_q8_1_vs_ref(const char *tag, const uint8_t *got, const uint8_t *ref, size_t n_blocks) {
    double max_d_rel = 0.0, max_s_abs = 0.0;
    int max_q_diff = 0;
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *g = got + b * 40U, *r = ref + b * 40U;
        float dg, sg, dr, sr;
        memcpy(&dg, g + 0, 4); memcpy(&sg, g + 4, 4);
        memcpy(&dr, r + 0, 4); memcpy(&sr, r + 4, 4);
        if (!isfinite(dg) || !isfinite(sg)) {
            fprintf(stderr, "FAIL %-44s non-finite Q8_1 block %zu\n", tag, b);
            exit(1);
        }
        double d_rel = (fabs(dr) > 1e-12) ? fabs((double)dg - (double)dr) / fabs((double)dr) : fabs((double)dg - (double)dr);
        double s_abs = fabs((double)sg - (double)sr);
        if (d_rel > max_d_rel) max_d_rel = d_rel;
        if (s_abs > max_s_abs) max_s_abs = s_abs;
        for (int i = 0; i < 32; i++) {
            int dq = abs((int)(int8_t)g[8 + i] - (int)(int8_t)r[8 + i]);
            if (dq > max_q_diff) max_q_diff = dq;
        }
    }
    if (max_d_rel > 1e-5 || max_s_abs > 1e-3 || max_q_diff > 1) {
        fprintf(stderr, "FAIL %-44s d_rel=%.3e s_abs=%.3e q_diff=%d\n", tag, max_d_rel, max_s_abs, max_q_diff);
        exit(1);
    }
    printf("PASS %-44s d_rel=%.2e s_abs=%.2e max_q_diff=%d\n", tag, max_d_rel, max_s_abs, max_q_diff);
}

static void quant_q8_1_f32(const float *x, size_t n, uint8_t *out) {
    for (size_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) if (fabsf(xb[i]) > amax) amax = fabsf(xb[i]);
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int32_t sum_q = 0;
        int8_t qs[32];
        for (int i = 0; i < 32; i++) {
            int q = (int)lrintf(xb[i] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qs[i] = (int8_t)q;
            sum_q += q;
        }
        float s = d * (float)sum_q;
        uint8_t *dst = out + b * 40;
        memcpy(dst + 0, &d, 4);
        memcpy(dst + 4, &s, 4);
        memcpy(dst + 8, qs, 32);
    }
}

static void rand_q4_0(uint8_t *w, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = w + b * 18;
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.04f));
        memcpy(blk, &d, 2);
        for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(rng_u32() & 0xFFU);
    }
}

static void rand_q8_0(uint8_t *w, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = w + b * 34;
        uint16_t d = f32_to_f16(rng_f(0.004f, 0.03f));
        memcpy(blk, &d, 2);
        for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)(int8_t)((int)(rng_u32() % 251U) - 125);
    }
}

static float dot_q4_0_q8_1(const uint8_t *w_row, const uint8_t *x_row, uint32_t K) {
    double acc = 0.0;
    for (uint32_t b = 0; b < K / 32; b++) {
        uint16_t dh; memcpy(&dh, w_row + b * 18, 2);
        float dw = f16_to_f32(dh);
        float dx; memcpy(&dx, x_row + b * 40, 4);
        const uint8_t *qs = w_row + b * 18 + 2;
        const int8_t *qx = (const int8_t *)(x_row + b * 40 + 8);
        int32_t isum = 0;
        for (int i = 0; i < 16; i++) {
            int q0 = (int)(qs[i] & 0x0FU) - 8;
            int q1 = (int)(qs[i] >> 4) - 8;
            isum += q0 * (int)qx[i] + q1 * (int)qx[i + 16];
        }
        acc += (double)dw * (double)dx * (double)isum;
    }
    return (float)acc;
}

static float dot_q8_0_q8_1(const uint8_t *w_row, const uint8_t *x_row, uint32_t K) {
    double acc = 0.0;
    for (uint32_t b = 0; b < K / 32; b++) {
        uint16_t dh; memcpy(&dh, w_row + b * 34, 2);
        float dw = f16_to_f32(dh);
        float dx; memcpy(&dx, x_row + b * 40, 4);
        const int8_t *qw = (const int8_t *)(w_row + b * 34 + 2);
        const int8_t *qx = (const int8_t *)(x_row + b * 40 + 8);
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) isum += (int)qw[i] * (int)qx[i];
        acc += (double)dw * (double)dx * (double)isum;
    }
    return (float)acc;
}

// ── Tests ────────────────────────────────────────────────────────────────────
static void test_planted_negative(void) {
    float a[64], b[64];
    for (int i = 0; i < 64; i++) a[i] = b[i] = 1.0f;
    a[37] = 1.01f;
    double ma = 0, rr = 0;
    if (eval_f32_close(a, b, 64, 1e-4f, 1e-1f, &ma, &rr)) {
        fprintf(stderr, "FAIL planted negative: f32 error not detected\n");
        exit(1);
    }
    uint8_t buf[64 + GUARD_BYTES];
    fill_guard(buf, 64);
    buf[64 + 17] ^= 0xFF;
    size_t bad = 0;
    if (eval_guard(buf, 64, &bad)) {
        fprintf(stderr, "FAIL planted negative: OOB guard corruption not detected\n");
        exit(1);
    }
    printf("PASS %-44s rejected planted value (%.2e) & guard (+%zu)\n", "planted negative self-test", ma, bad);
}

static void test_gemv_pair(
    kfd_ctx_t *c, const char *name_b4, const char *name_b8,
    int is_q8, uint32_t M, uint32_t K, uint32_t wg_x
) {
    size_t w_row_b = is_q8 ? (size_t)(K / 32) * 34U : (size_t)(K / 32) * 18U;
    size_t x_row_b = (size_t)(K / 32) * 40U;
    uint8_t *w = (uint8_t *)kfd_alloc_gtt(c, (size_t)M * w_row_b);
    uint8_t *xq = (uint8_t *)kfd_alloc_gtt(c, 8U * x_row_b);
    float *y4 = (float *)kfd_alloc_gtt(c, 4U * M * 4U + GUARD_BYTES);
    float *y8 = (float *)kfd_alloc_gtt(c, 8U * M * 4U + GUARD_BYTES);

    if (is_q8) rand_q8_0(w, (size_t)M * (K / 32)); else rand_q4_0(w, (size_t)M * (K / 32));
    float *xf = (float *)malloc(8U * K * sizeof(float));
    for (size_t i = 0; i < 8U * K; i++) xf[i] = rng_f(-0.4f, 0.4f);
    for (int t = 0; t < 8; t++) quant_q8_1_f32(xf + (size_t)t * K, K, xq + (size_t)t * x_row_b);
    free(xf);

    fill_guard(y4, 4U * M * 4U);
    fill_guard(y8, 8U * M * 4U);
    struct { uint64_t y, w, x; uint32_t m, k, ys, xs, pad0, pad1; } ka = {
        (uint64_t)(uintptr_t)y4, (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)xq,
        M, K, M * 4U, (uint32_t)x_row_b, 0, 0
    };
    kfd_dispatch_sync(c, name_b4, &ka, 48, M, wg_x);
    check_guard(name_b4, y4, 4U * M * 4U);

    ka.y = (uint64_t)(uintptr_t)y8;
    kfd_dispatch_sync(c, name_b8, &ka, 48, M, wg_x);
    check_guard(name_b8, y8, 8U * M * 4U);

    float *ref = (float *)malloc(4U * M * sizeof(float));
    for (int t = 0; t < 4; t++)
        for (uint32_t r = 0; r < M; r++)
            ref[(size_t)t * M + r] = is_q8 ? dot_q8_0_q8_1(w + (size_t)r * w_row_b, xq + (size_t)t * x_row_b, K)
                                           : dot_q4_0_q8_1(w + (size_t)r * w_row_b, xq + (size_t)t * x_row_b, K);

    char tag[96];
    snprintf(tag, sizeof(tag), "%s(K=%u) vs CPU ref", name_b4, K);
    check_f32_close(tag, y4, ref, 4U * M, 1e-4f, 1e-4f);
    snprintf(tag, sizeof(tag), "#204 %s==%s K=%u [0..3]", name_b4, name_b8, K);
    check_bit_exact(tag, y4, y8, 4U * M * sizeof(float));
    free(ref);
}

static void plant_winning_q4_0_row(uint8_t *dst_row, const uint8_t *x_q8_1_row, uint32_t K) {
    uint16_t d = f32_to_f16(0.5f);
    for (uint32_t b = 0; b < K / 32U; b++) {
        uint8_t *q = dst_row + (size_t)b * 18U;
        memcpy(q, &d, 2);
        const int8_t *xq = (const int8_t *)(x_q8_1_row + (size_t)b * 40U + 8U);
        for (uint32_t j = 0; j < 16U; j++) {
            uint8_t lo = (xq[j] >= 0) ? 15U : 0U;
            uint8_t hi = (xq[j + 16U] >= 0) ? 15U : 0U;
            q[2U + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void test_lmhead_pair(kfd_ctx_t *c) {
    const uint32_t V = 640, K = 2048, n_chunks = V / 128; // 5 chunks (640 rows)
    const size_t w_row_b = (K / 32) * 18U, x_row_b = (K / 32) * 40U;
    uint8_t *w = (uint8_t *)kfd_alloc_gtt(c, (size_t)V * w_row_b);
    uint8_t *xq = (uint8_t *)kfd_alloc_gtt(c, 8U * x_row_b);
    float *pv1 = (float *)kfd_alloc_gtt(c, 1U * n_chunks * 4U + GUARD_BYTES);
    uint32_t *pi1 = (uint32_t *)kfd_alloc_gtt(c, 1U * n_chunks * 4U + GUARD_BYTES);
    float *pv4 = (float *)kfd_alloc_gtt(c, 4U * n_chunks * 4U + GUARD_BYTES);
    uint32_t *pi4 = (uint32_t *)kfd_alloc_gtt(c, 4U * n_chunks * 4U + GUARD_BYTES);
    float *pv8 = (float *)kfd_alloc_gtt(c, 8U * n_chunks * 4U + GUARD_BYTES);
    uint32_t *pi8 = (uint32_t *)kfd_alloc_gtt(c, 8U * n_chunks * 4U + GUARD_BYTES);

    float *xf = (float *)malloc(8U * K * sizeof(float));
    for (size_t i = 0; i < 8U * K; i++) xf[i] = rng_f(-0.35f, 0.35f);
    for (int t = 0; t < 8; t++) quant_q8_1_f32(xf + (size_t)t * K, K, xq + (size_t)t * x_row_b);
    free(xf);

    uint8_t *win_row = (uint8_t *)malloc(w_row_b);
    plant_winning_q4_0_row(win_row, xq, K);

    // 5-case winning tie suite across k_lmhead_q4_0_b1_r128, b4, and b8:
    //   0: random_no_tie
    //   1: intra_chunk_adj_137_138  (chunk 1: rows 137 & 138 tied -> MUST pick 137, fails old halving tree!)
    //   2: intra_chunk_edge_128_255 (chunk 1: rows 128 & 255 tied -> MUST pick 128)
    //   3: intra_chunk_3way_7_42_113 (chunk 0: rows 7, 42, 113 tied -> MUST pick 7)
    //   4: cross_chunk_winner_5_509 (chunk 0 row 5 & chunk 3 row 509 tied -> chunks pick 5 & 509, global picks 5)
    static const char *case_names[5] = {
        "random_no_tie", "intra_chunk_adj_137_138", "intra_chunk_edge_128_255",
        "intra_chunk_3way_7_42_113", "cross_chunk_winner_5_509"
    };
    for (int tc = 0; tc < 5; tc++) {
        rand_q4_0(w, (size_t)V * (K / 32));
        if (tc == 1) {
            memcpy(w + 137U * w_row_b, win_row, w_row_b);
            memcpy(w + 138U * w_row_b, win_row, w_row_b);
        } else if (tc == 2) {
            memcpy(w + 128U * w_row_b, win_row, w_row_b);
            memcpy(w + 255U * w_row_b, win_row, w_row_b);
        } else if (tc == 3) {
            memcpy(w + 7U * w_row_b, win_row, w_row_b);
            memcpy(w + 42U * w_row_b, win_row, w_row_b);
            memcpy(w + 113U * w_row_b, win_row, w_row_b);
        } else if (tc == 4) {
            memcpy(w + 5U * w_row_b, win_row, w_row_b);
            memcpy(w + 509U * w_row_b, win_row, w_row_b);
        }

        fill_guard(pv1, 1U * n_chunks * 4U); fill_guard(pi1, 1U * n_chunks * 4U);
        fill_guard(pv4, 4U * n_chunks * 4U); fill_guard(pi4, 4U * n_chunks * 4U);
        fill_guard(pv8, 8U * n_chunks * 4U); fill_guard(pi8, 8U * n_chunks * 4U);

        struct { uint64_t pval, pidx, w, x; uint32_t m, nc; uint64_t xs; } ka = {
            (uint64_t)(uintptr_t)pv1, (uint64_t)(uintptr_t)pi1,
            (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)xq, V, n_chunks, x_row_b
        };
        kfd_dispatch_sync(c, "k_lmhead_q4_0_b1_r128", &ka, 48, n_chunks, 64);
        check_guard("k_lmhead_q4_0_b1_r128 val", pv1, 1U * n_chunks * 4U);
        check_guard("k_lmhead_q4_0_b1_r128 idx", pi1, 1U * n_chunks * 4U);

        ka.pval = (uint64_t)(uintptr_t)pv4; ka.pidx = (uint64_t)(uintptr_t)pi4;
        kfd_dispatch_sync(c, "k_lmhead_q4_0_b4_r128", &ka, 48, n_chunks, 64);
        check_guard("k_lmhead_q4_0_b4_r128 val", pv4, 4U * n_chunks * 4U);
        check_guard("k_lmhead_q4_0_b4_r128 idx", pi4, 4U * n_chunks * 4U);

        ka.pval = (uint64_t)(uintptr_t)pv8; ka.pidx = (uint64_t)(uintptr_t)pi8;
        kfd_dispatch_sync(c, "k_lmhead_q4_0_b8_r128", &ka, 48, n_chunks, 64);
        check_guard("k_lmhead_q4_0_b8_r128 val", pv8, 8U * n_chunks * 4U);
        check_guard("k_lmhead_q4_0_b8_r128 idx", pi8, 8U * n_chunks * 4U);

        float ref_v[4 * 5];
        uint32_t ref_i[4 * 5];
        for (int t = 0; t < 4; t++) {
            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                float best_v = -INFINITY;
                uint32_t best_i = ch * 128U;
                for (uint32_t l = 0; l < 128; l++) {
                    uint32_t r = ch * 128U + l;
                    float v = dot_q4_0_q8_1(w + (size_t)r * w_row_b, xq + (size_t)t * x_row_b, K);
                    if (v > best_v) { best_v = v; best_i = r; }
                }
                ref_v[t * n_chunks + ch] = best_v;
                ref_i[t * n_chunks + ch] = best_i;
            }
        }
        if (tc == 1 && (pi1[1] != 137U || pi4[1] != 137U || pi8[1] != 137U)) {
            fprintf(stderr, "FAIL %s: expected 137, got b1=%u b4=%u b8=%u\n", case_names[tc], pi1[1], pi4[1], pi8[1]);
            exit(1);
        }
        if (tc == 2 && (pi1[1] != 128U || pi4[1] != 128U || pi8[1] != 128U)) {
            fprintf(stderr, "FAIL %s: expected 128, got b1=%u b4=%u b8=%u\n", case_names[tc], pi1[1], pi4[1], pi8[1]);
            exit(1);
        }
        if (tc == 3 && (pi1[0] != 7U || pi4[0] != 7U || pi8[0] != 7U)) {
            fprintf(stderr, "FAIL %s: expected 7, got b1=%u b4=%u b8=%u\n", case_names[tc], pi1[0], pi4[0], pi8[0]);
            exit(1);
        }
        if (tc == 4 && (pi1[0] != 5U || pi1[3] != 509U || pi4[0] != 5U || pi4[3] != 509U)) {
            fprintf(stderr, "FAIL %s: expected (5,509), got b1=(%u,%u) b4=(%u,%u)\n", case_names[tc], pi1[0], pi1[3], pi4[0], pi4[3]);
            exit(1);
        }
        char tag[96];
        snprintf(tag, sizeof(tag), "lmhead[%s] b4 vs CPU ref val", case_names[tc]);
        check_f32_close(tag, pv4, ref_v, 4U * n_chunks, 1e-4f, 1e-4f);
        snprintf(tag, sizeof(tag), "lmhead[%s] b4 vs CPU ref idx", case_names[tc]);
        check_bit_exact(tag, pi4, ref_i, 4U * n_chunks * 4U);
        snprintf(tag, sizeof(tag), "lmhead[%s] b1==b4 row0 val", case_names[tc]);
        check_bit_exact(tag, pv1, pv4, n_chunks * 4U);
        snprintf(tag, sizeof(tag), "lmhead[%s] b1==b4 row0 idx", case_names[tc]);
        check_bit_exact(tag, pi1, pi4, n_chunks * 4U);
        snprintf(tag, sizeof(tag), "lmhead[%s] b4==b8 [0..3] val", case_names[tc]);
        check_bit_exact(tag, pv4, pv8, 4U * n_chunks * 4U);
        snprintf(tag, sizeof(tag), "lmhead[%s] b4==b8 [0..3] idx", case_names[tc]);
        check_bit_exact(tag, pi4, pi8, 4U * n_chunks * 4U);
    }

    // Drafter tie-break checks: k_df_lmhead_q4_0_b7_topk16_r128 (rows 1,2,65,66 & 129,130) + k_df_topk16_s2_r128
    {
        const uint32_t df_V = 256, df_nc = 2;
        rand_q4_0(w, (size_t)df_V * (K / 32));
        memcpy(w + 1U * w_row_b, win_row, w_row_b);
        memcpy(w + 2U * w_row_b, win_row, w_row_b);
        memcpy(w + 65U * w_row_b, win_row, w_row_b);
        memcpy(w + 66U * w_row_b, win_row, w_row_b);
        memcpy(w + 129U * w_row_b, win_row, w_row_b);
        memcpy(w + 130U * w_row_b, win_row, w_row_b);

        float *df_pv = (float *)kfd_alloc_gtt(c, 7U * df_nc * 16U * 4U + GUARD_BYTES);
        uint32_t *df_pi = (uint32_t *)kfd_alloc_gtt(c, 7U * df_nc * 16U * 4U + GUARD_BYTES);
        fill_guard(df_pv, 7U * df_nc * 16U * 4U); fill_guard(df_pi, 7U * df_nc * 16U * 4U);
        struct { uint64_t pval, pidx, w, x; uint32_t m, nc, xs, pad; } dka = {
            (uint64_t)(uintptr_t)df_pv, (uint64_t)(uintptr_t)df_pi,
            (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)xq, df_V, df_nc, (uint32_t)x_row_b, 0
        };
        kfd_dispatch_sync(c, "k_df_lmhead_q4_0_b7_topk16_r128", &dka, 48, df_nc, 64);
        check_guard("k_df_lmhead_q4_0_b7_topk16_r128 pv", df_pv, 7U * df_nc * 16U * 4U);
        check_guard("k_df_lmhead_q4_0_b7_topk16_r128 pi", df_pi, 7U * df_nc * 16U * 4U);
        if (df_pi[0] != 1U || df_pi[1] != 2U || df_pi[2] != 65U || df_pi[3] != 66U ||
            df_pi[16] != 129U || df_pi[17] != 130U) {
            fprintf(stderr, "FAIL k_df_lmhead_q4_0_b7_topk16_r128 tie order: ch0=[%u,%u,%u,%u] ch1=[%u,%u]\n",
                    df_pi[0], df_pi[1], df_pi[2], df_pi[3], df_pi[16], df_pi[17]);
            exit(1);
        }
        printf("PASS k_df_lmhead_q4_0_b7_topk16_r128 exact tie order [1,2,65,66] & [129,130]\n");

        // Direct cross-wave tie test for k_df_topk16_s2_r128 (N=256, tied positions 1, 2, 33, 34, 65, 129)
        const uint32_t s2_N = 256;
        float *s2_in_v = (float *)kfd_alloc_gtt(c, s2_N * 4U);
        uint32_t *s2_in_i = (uint32_t *)kfd_alloc_gtt(c, s2_N * 4U);
        float *s2_out_v = (float *)kfd_alloc_gtt(c, 16U * 4U + GUARD_BYTES);
        uint32_t *s2_out_i = (uint32_t *)kfd_alloc_gtt(c, 16U * 4U + GUARD_BYTES);
        for (uint32_t j = 0; j < s2_N; j++) { s2_in_v[j] = -10.0f + 0.01f * (float)j; s2_in_i[j] = 1000U + j; }
        const uint32_t tied_pos[6] = { 1U, 2U, 33U, 34U, 65U, 129U };
        for (int k = 0; k < 6; k++) s2_in_v[tied_pos[k]] = 100.0f;
        fill_guard(s2_out_v, 16U * 4U); fill_guard(s2_out_i, 16U * 4U);
        struct { uint64_t ov, oi, iv, ii; uint32_t n, pad0, pad1, pad2; } ska = {
            (uint64_t)(uintptr_t)s2_out_v, (uint64_t)(uintptr_t)s2_out_i,
            (uint64_t)(uintptr_t)s2_in_v, (uint64_t)(uintptr_t)s2_in_i, s2_N, 0, 0, 0
        };
        kfd_dispatch_sync(c, "k_df_topk16_s2_r128", &ska, 48, 1, 256);
        check_guard("k_df_topk16_s2_r128 ov", s2_out_v, 16U * 4U);
        check_guard("k_df_topk16_s2_r128 oi", s2_out_i, 16U * 4U);
        for (int k = 0; k < 6; k++) {
            if (s2_out_i[k] != 1000U + tied_pos[k]) {
                fprintf(stderr, "FAIL k_df_topk16_s2_r128 tie pos %d: got %u want %u\n", k, s2_out_i[k], 1000U + tied_pos[k]);
                exit(1);
            }
        }
        printf("PASS k_df_topk16_s2_r128 exact cross-wave tie order [1001,1002,1033,1034,1065,1129]\n");
    }
    free(win_row);
}

static void test_bf16_b8_fast_q1(kfd_ctx_t *c) {
    const uint32_t M = 256, K = 2048;
    uint16_t *w = (uint16_t *)kfd_alloc_gtt(c, (size_t)M * K * 2U);
    float *x = (float *)kfd_alloc_gtt(c, 8U * K * 4U);
    float *y_all = (float *)kfd_alloc_gtt(c, 8U * M * 4U + GUARD_BYTES);
    float *y_b1 = (float *)kfd_alloc_gtt(c, 8U * M * 4U + GUARD_BYTES);

    for (size_t i = 0; i < (size_t)M * K; i++) w[i] = f32_to_bf16(rng_f(-0.35f, 0.35f));
    for (size_t i = 0; i < 8U * K; i++) x[i] = rng_f(-0.4f, 0.4f);

    fill_guard(y_all, 8U * M * 4U);
    struct { uint64_t y, w, x; uint32_t m, k, ys, xs, p0, p1; } ka = {
        (uint64_t)(uintptr_t)y_all, (uint64_t)(uintptr_t)w, (uint64_t)(uintptr_t)x,
        M, K, M * 4U, K * 4U, 0, 0
    };
    kfd_dispatch_sync(c, "k_gemv_bf16_b8_fast", &ka, 48, M, 128);
    check_guard("k_gemv_bf16_b8_fast", y_all, 8U * M * 4U);

    float *ref = (float *)malloc(8U * M * sizeof(float));
    for (int t = 0; t < 8; t++)
        for (uint32_t r = 0; r < M; r++) {
            double acc = 0.0;
            for (uint32_t j = 0; j < K; j++) acc += (double)bf16_to_f32(w[(size_t)r * K + j]) * (double)x[(size_t)t * K + j];
            ref[(size_t)t * M + r] = (float)acc;
        }
    check_f32_close("k_gemv_bf16_b8_fast vs CPU ref (Q1)", y_all, ref, 8U * M, 1e-4f, 1e-4f);
    free(ref);

    // Verify row t in a single-row launch (shifted x pointer, rows 1..7 zeroed) is 0-ULP identical to B=8 row t.
    float *x_single = (float *)kfd_alloc_gtt(c, 8U * K * 4U);
    for (int t = 0; t < 8; t++) {
        memset(x_single, 0, 8U * K * 4U);
        memcpy(x_single, x + (size_t)t * K, K * 4U);
        fill_guard(y_b1, 8U * M * 4U);
        ka.y = (uint64_t)(uintptr_t)y_b1;
        ka.x = (uint64_t)(uintptr_t)x_single;
        kfd_dispatch_sync(c, "k_gemv_bf16_b8_fast", &ka, 48, M, 128);
        check_guard("k_gemv_bf16_b8_fast single", y_b1, 8U * M * 4U);
        if (memcmp(y_b1, y_all + (size_t)t * M, M * 4U) != 0) {
            fprintf(stderr, "FAIL Q1 k_gemv_bf16_b8_fast B=1 vs B=8 mismatch on row %d\n", t);
            exit(1);
        }
    }
    printf("PASS %-44s 0-ULP uniform across B=1..8 (Q1)\n", "#204 k_gemv_bf16_b8_fast B=1..8");
}

static void test_router_dedup_b8(kfd_ctx_t *c) {
    float *logits = (float *)kfd_alloc_gtt(c, 8U * 256U * 4U);
    uint32_t *tids_b8 = (uint32_t *)kfd_alloc_gtt(c, 8U * 8U * 4U + GUARD_BYTES);
    float *tw_b8 = (float *)kfd_alloc_gtt(c, 8U * 8U * 4U + GUARD_BYTES);
    uint32_t *uids = (uint32_t *)kfd_alloc_gtt(c, 64U * 4U + GUARD_BYTES);
    uint32_t *umask = (uint32_t *)kfd_alloc_gtt(c, 64U * 4U + GUARD_BYTES);
    uint32_t *uslots = (uint32_t *)kfd_alloc_gtt(c, 64U * 4U + GUARD_BYTES);
    uint32_t *tids_b = (uint32_t *)kfd_alloc_gtt(c, 8U * 8U * 4U + GUARD_BYTES);
    float *tw_b = (float *)kfd_alloc_gtt(c, 8U * 8U * 4U + GUARD_BYTES);

    for (int t = 0; t < 8; t++) {
        for (int e = 0; e < 256; e++) logits[t * 256 + e] = rng_f(-2.5f, 2.5f);
        // Share expert 17 & 42 across tokens and plant an exact tie on experts 10 and 20.
        logits[t * 256 + 17] = 4.25f;
        logits[t * 256 + 42] = 3.75f;
        logits[t * 256 + 10] = 3.50f;
        logits[t * 256 + 20] = 3.50f;
    }

    struct { uint64_t tids, tw, logits, uids, umask, uslots; uint32_t n_tok, pad; } ka = {
        (uint64_t)(uintptr_t)tids_b8, (uint64_t)(uintptr_t)tw_b8, (uint64_t)(uintptr_t)logits,
        (uint64_t)(uintptr_t)uids, (uint64_t)(uintptr_t)umask, (uint64_t)(uintptr_t)uslots, 8, 0
    };
    fill_guard(tids_b8, 8U * 8U * 4U); fill_guard(tw_b8, 8U * 8U * 4U);
    fill_guard(uids, 64U * 4U); fill_guard(umask, 64U * 4U); fill_guard(uslots, 64U * 4U);
    kfd_dispatch_sync(c, "k_router_dedup_b8", &ka, 56, 1, 256);
    check_guard("k_router_dedup_b8 tids", tids_b8, 8U * 8U * 4U);
    check_guard("k_router_dedup_b8 tw", tw_b8, 8U * 8U * 4U);
    check_guard("k_router_dedup_b8 uids", uids, 64U * 4U);
    check_guard("k_router_dedup_b8 umask", umask, 64U * 4U);
    check_guard("k_router_dedup_b8 uslots", uslots, 64U * 4U);

    // CPU reference for softmax + top-8 + dedup.
    float ref_w[64]; uint32_t ref_id[64];
    for (int t = 0; t < 8; t++) {
        double mx = -INFINITY;
        for (int e = 0; e < 256; e++) if (logits[t * 256 + e] > mx) mx = logits[t * 256 + e];
        double probs[256], sum = 0.0;
        for (int e = 0; e < 256; e++) { probs[e] = exp((double)logits[t * 256 + e] - mx); sum += probs[e]; }
        for (int e = 0; e < 256; e++) probs[e] /= sum;
        int used[256] = {0};
        double tsum = 0.0;
        for (int k = 0; k < 8; k++) {
            int bi = -1; double bv = -1.0;
            for (int e = 0; e < 256; e++) if (!used[e] && probs[e] >= bv) { bv = probs[e]; bi = e; }
            used[bi] = 1; ref_id[t * 8 + k] = (uint32_t)bi; ref_w[t * 8 + k] = (float)bv; tsum += bv;
        }
        for (int k = 0; k < 8; k++) ref_w[t * 8 + k] = (float)((double)ref_w[t * 8 + k] / tsum);
    }
    check_bit_exact("k_router_dedup_b8 topk_ids vs CPU ref", tids_b8, ref_id, 64U * 4U);
    check_f32_close("k_router_dedup_b8 topk_w vs CPU ref", tw_b8, ref_w, 64U, 1e-5f, 1e-5f);

    // Verify dedup invariant: strictly ascending uniq_ids followed by 0xFFFFFFFF, exact mask/slots.
    int n_u = 0;
    for (int u = 0; u < 64; u++) {
        if (uids[u] == 0xFFFFFFFFU) {
            for (int v = u; v < 64; v++) if (uids[v] != 0xFFFFFFFFU) { fprintf(stderr, "FAIL non-contiguous sentinel\n"); exit(1); }
            break;
        }
        if (u > 0 && uids[u] <= uids[u - 1]) { fprintf(stderr, "FAIL uniq_ids not ascending\n"); exit(1); }
        n_u++;
        uint32_t emask = 0, eslots = 0;
        for (int t = 0; t < 8; t++) {
            for (int s = 0; s < 8; s++) {
                if (tids_b8[t * 8 + s] == uids[u]) {
                    emask |= (1U << t);
                    eslots |= ((uint32_t)s << (4 * t));
                }
            }
        }
        if (umask[u] != emask || uslots[u] != eslots) {
            fprintf(stderr, "FAIL router dedup mismatch at u=%d (e=%u)\n", u, uids[u]);
            exit(1);
        }
    }
    printf("PASS %-44s verified %d unique experts (ascending)\n", "k_router_dedup_b8 dedup invariant", n_u);

    // #204 B=1..8 invariance: guard sits immediately behind row B, rows 0..B-1 identical in bits to B=8.
    for (uint32_t b = 1; b <= 8; b++) {
        size_t row_bytes = (size_t)b * 8U * 4U;
        memset(tids_b, 0, row_bytes); memset(tw_b, 0, row_bytes);
        fill_guard(tids_b, row_bytes); fill_guard(tw_b, row_bytes);
        ka.tids = (uint64_t)(uintptr_t)tids_b; ka.tw = (uint64_t)(uintptr_t)tw_b; ka.n_tok = b;
        kfd_dispatch_sync(c, "k_router_dedup_b8", &ka, 56, 1, 256);
        check_guard("k_router_dedup_b8 tids[B]", tids_b, row_bytes);
        check_guard("k_router_dedup_b8 tw[B]", tw_b, row_bytes);
        if (memcmp(tids_b, tids_b8, row_bytes) != 0 || memcmp(tw_b, tw_b8, row_bytes) != 0) {
            fprintf(stderr, "FAIL #204 k_router_dedup_b8 B=%u differs from B=8\n", b);
            exit(1);
        }
    }
    printf("PASS %-44s 0-ULP bit-exact + tight B guards\n", "#204 k_router_dedup_b8 B=1..8");
}

static void test_hc_comb_norm_and_hc_norm(kfd_ctx_t *c) {
    const uint32_t D = 2048;
    const size_t q8_str = (D / 32) * 40U;
    float *res_init = (float *)malloc(8U * 4U * D * sizeof(float));
    float *res_b8 = (float *)kfd_alloc_gtt(c, 8U * 4U * D * 4U + GUARD_BYTES);
    float *res_b = (float *)kfd_alloc_gtt(c, 8U * 4U * D * 4U + GUARD_BYTES);
    float *bout = (float *)kfd_alloc_gtt(c, 8U * D * 4U);
    float *inj = (float *)kfd_alloc_gtt(c, 8U * 512U * 4U);
    float *sout = (float *)kfd_alloc_gtt(c, 8U * D * 4U);
    float *sgate = (float *)kfd_alloc_gtt(c, 8U * 4U * 4U);
    float *nw = (float *)kfd_alloc_gtt(c, 4U * D * 4U);
    float *xn_b8 = (float *)kfd_alloc_gtt(c, 8U * 4U * D * 4U + GUARD_BYTES);
    float *xn_b = (float *)kfd_alloc_gtt(c, 8U * 4U * D * 4U + GUARD_BYTES);
    uint8_t *q8_b8 = (uint8_t *)kfd_alloc_gtt(c, 8U * 4U * q8_str + GUARD_BYTES);
    uint8_t *q8_b = (uint8_t *)kfd_alloc_gtt(c, 8U * 4U * q8_str + GUARD_BYTES);

    for (size_t i = 0; i < 8U * 4U * D; i++) res_init[i] = rng_f(-0.5f, 0.5f);
    for (size_t i = 0; i < 8U * D; i++) { bout[i] = rng_f(-0.4f, 0.4f); sout[i] = rng_f(-0.4f, 0.4f); }
    for (size_t i = 0; i < 8U * 512U; i++) inj[i] = rng_f(-1.0f, 1.0f);
    for (size_t i = 0; i < 8U * 4U; i++) sgate[i] = rng_f(-1.0f, 1.0f);
    for (size_t i = 0; i < 4U * D; i++) nw[i] = rng_f(0.5f, 1.5f);

    // 1. k_hc_comb_norm with shexp != NULL and shexp == NULL + B=1..8 invariance
    for (int use_sh = 0; use_sh <= 1; use_sh++) {
        memcpy(res_b8, res_init, 8U * 4U * D * 4U);
        fill_guard(res_b8, 8U * 4U * D * 4U);
        fill_guard(xn_b8, 8U * 4U * D * 4U);
        fill_guard(q8_b8, 8U * 4U * q8_str);
        struct { uint64_t res, bout, inj, sout, sgate, nw, xn, q8; } ka = {
            (uint64_t)(uintptr_t)res_b8, (uint64_t)(uintptr_t)bout, (uint64_t)(uintptr_t)inj,
            use_sh ? (uint64_t)(uintptr_t)sout : 0ULL, (uint64_t)(uintptr_t)sgate,
            (uint64_t)(uintptr_t)nw, (uint64_t)(uintptr_t)xn_b8, (uint64_t)(uintptr_t)q8_b8
        };
        kfd_dispatch_sync(c, "k_hc_comb_norm", &ka, 64, 8U * 4U, 256);
        check_guard("k_hc_comb_norm res", res_b8, 8U * 4U * D * 4U);
        check_guard("k_hc_comb_norm xn", xn_b8, 8U * 4U * D * 4U);
        check_guard("k_hc_comb_norm q8", q8_b8, 8U * 4U * q8_str);

        float *ref_res = (float *)malloc(8U * 4U * D * sizeof(float));
        float *ref_xn = (float *)malloc(8U * 4U * D * sizeof(float));
        for (int t = 0; t < 8; t++) {
            double sg = use_sh ? (1.0 / (1.0 + exp(-(double)sgate[t * 4]))) : 0.0;
            for (int s = 0; s < 4; s++) {
                double wi = 2.0 / (1.0 + exp(-(double)inj[t * 512 + s] * 0.25));
                double ss = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    double br = (double)bout[t * D + j] + (use_sh ? sg * (double)sout[t * D + j] : 0.0);
                    double rv = (double)res_init[(t * 4 + s) * D + j] + wi * br;
                    ref_res[(t * 4 + s) * D + j] = (float)rv;
                    ss += rv * rv;
                }
                double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
                for (uint32_t j = 0; j < D; j++)
                    ref_xn[(t * 4 + s) * D + j] = (float)((double)ref_res[(t * 4 + s) * D + j] * inv * (double)nw[s * D + j]);
            }
        }
        char tag[96];
        snprintf(tag, sizeof(tag), "k_hc_comb_norm(sh=%d) res vs CPU ref", use_sh);
        check_f32_close(tag, res_b8, ref_res, 8U * 4U * D, 1e-5f, 1e-5f);
        snprintf(tag, sizeof(tag), "k_hc_comb_norm(sh=%d) xn vs CPU ref", use_sh);
        check_f32_close(tag, xn_b8, ref_xn, 8U * 4U * D, 1e-5f, 1e-5f);
        uint8_t *ref_q8 = (uint8_t *)malloc(8U * 4U * q8_str);
        for (size_t g = 0; g < 8U * 4U; g++) quant_q8_1_f32(xn_b8 + g * D, D, ref_q8 + g * q8_str);
        snprintf(tag, sizeof(tag), "k_hc_comb_norm(sh=%d) q8 vs quant(xn)", use_sh);
        check_q8_1_vs_ref(tag, q8_b8, ref_q8, 8U * 4U * (D / 32U));
        free(ref_q8);
        free(ref_res); free(ref_xn);

        // #204 B=1..8 invariance for BOTH sh=0 and sh=1, with guard bytes placed directly behind row B.
        for (uint32_t b = 1; b <= 8; b++) {
            size_t f32_b = (size_t)b * 4U * D * 4U;
            size_t q8_bb = (size_t)b * 4U * q8_str;
            memcpy(res_b, res_init, f32_b);
            fill_guard(res_b, f32_b); fill_guard(xn_b, f32_b); fill_guard(q8_b, q8_bb);
            ka.res = (uint64_t)(uintptr_t)res_b; ka.xn = (uint64_t)(uintptr_t)xn_b; ka.q8 = (uint64_t)(uintptr_t)q8_b;
            kfd_dispatch_sync(c, "k_hc_comb_norm", &ka, 64, b * 4U, 256);
            check_guard("k_hc_comb_norm res[B]", res_b, f32_b);
            check_guard("k_hc_comb_norm xn[B]", xn_b, f32_b);
            check_guard("k_hc_comb_norm q8[B]", q8_b, q8_bb);
            if (memcmp(res_b, res_b8, f32_b) != 0 ||
                memcmp(xn_b, xn_b8, f32_b) != 0 ||
                memcmp(q8_b, q8_b8, q8_bb) != 0) {
                fprintf(stderr, "FAIL #204 k_hc_comb_norm(sh=%d) B=%u differs from B=8\n", use_sh, b);
                exit(1);
            }
        }
        snprintf(tag, sizeof(tag), "#204 k_hc_comb_norm(sh=%d) B=1..8", use_sh);
        printf("PASS %-44s 0-ULP bit-exact + tight B guards\n", tag);
    }

    // 2. k_hc_norm (with q8_out != 0, q8_out == 0, Q8_1 ref check, and B=1..8 tight guards)
    memcpy(res_b8, res_init, 8U * 4U * D * 4U);
    fill_guard(xn_b8, 8U * 4U * D * 4U); fill_guard(q8_b8, 8U * 4U * q8_str);
    struct { uint64_t out, x, w; uint32_t dim; float eps; uint64_t q8; } nka = {
        (uint64_t)(uintptr_t)xn_b8, (uint64_t)(uintptr_t)res_b8, (uint64_t)(uintptr_t)nw,
        D, 1e-6f, (uint64_t)(uintptr_t)q8_b8
    };
    kfd_dispatch_sync(c, "k_hc_norm", &nka, 40, 8U * 4U, 256);
    check_guard("k_hc_norm xn", xn_b8, 8U * 4U * D * 4U);
    check_guard("k_hc_norm q8", q8_b8, 8U * 4U * q8_str);

    float *ref_n = (float *)malloc(8U * 4U * D * sizeof(float));
    for (int t = 0; t < 8; t++) {
        for (int s = 0; s < 4; s++) {
            double ss = 0.0;
            for (uint32_t j = 0; j < D; j++) { double v = res_init[(t * 4 + s) * D + j]; ss += v * v; }
            double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
            for (uint32_t j = 0; j < D; j++)
                ref_n[(t * 4 + s) * D + j] = (float)((double)res_init[(t * 4 + s) * D + j] * inv * (double)nw[s * D + j]);
        }
    }
    check_f32_close("k_hc_norm xn vs CPU ref", xn_b8, ref_n, 8U * 4U * D, 1e-5f, 1e-5f);
    free(ref_n);
    uint8_t *ref_nq8 = (uint8_t *)malloc(8U * 4U * q8_str);
    for (size_t g = 0; g < 8U * 4U; g++) quant_q8_1_f32(xn_b8 + g * D, D, ref_nq8 + g * q8_str);
    check_q8_1_vs_ref("k_hc_norm q8 vs quant(xn)", q8_b8, ref_nq8, 8U * 4U * (D / 32U));
    free(ref_nq8);

    // q8_out == 0 path: must skip Q8 write and produce 0-ULP identical xn.
    fill_guard(xn_b, 8U * 4U * D * 4U);
    nka.out = (uint64_t)(uintptr_t)xn_b; nka.q8 = 0ULL;
    kfd_dispatch_sync(c, "k_hc_norm", &nka, 40, 8U * 4U, 256);
    check_guard("k_hc_norm(q8=0) xn", xn_b, 8U * 4U * D * 4U);
    check_bit_exact("k_hc_norm(q8=0) xn == (q8!=0)", xn_b, xn_b8, 8U * 4U * D * 4U);

    for (uint32_t b = 1; b <= 8; b++) {
        size_t f32_b = (size_t)b * 4U * D * 4U;
        size_t q8_bb = (size_t)b * 4U * q8_str;
        fill_guard(xn_b, f32_b); fill_guard(q8_b, q8_bb);
        nka.out = (uint64_t)(uintptr_t)xn_b; nka.q8 = (uint64_t)(uintptr_t)q8_b;
        kfd_dispatch_sync(c, "k_hc_norm", &nka, 40, b * 4U, 256);
        check_guard("k_hc_norm xn[B]", xn_b, f32_b);
        check_guard("k_hc_norm q8[B]", q8_b, q8_bb);
        if (memcmp(xn_b, xn_b8, f32_b) != 0 || memcmp(q8_b, q8_b8, q8_bb) != 0) {
            fprintf(stderr, "FAIL #204 k_hc_norm B=%u differs from B=8\n", b);
            exit(1);
        }
    }
    printf("PASS %-44s 0-ULP bit-exact + tight B guards\n", "#204 k_hc_norm B=1..8");
    free(res_init);
}

static void test_delta128_pair(kfd_ctx_t *c) {
    const size_t s_elems = 32U * 128U * 128U;
    const size_t s_bytes = s_elems * 4U;
    const size_t qkv_str = 32768U; // 8192 f32/tok: q(2048), k(2048), v(4096)
    const size_t ba_str  = 256U;   // 64 f32/tok: beta(32), alpha(32)

    uint8_t *qkv_init = (uint8_t *)malloc(8U * qkv_str);
    uint8_t *qkv4 = (uint8_t *)kfd_alloc_gtt(c, 8U * qkv_str + GUARD_BYTES);
    uint8_t *qkv8 = (uint8_t *)kfd_alloc_gtt(c, 8U * qkv_str + GUARD_BYTES);
    float *ba = (float *)kfd_alloc_gtt(c, 8U * ba_str);
    float *s_in = (float *)kfd_alloc_gtt(c, s_bytes);
    float *dt_bias = (float *)kfd_alloc_gtt(c, 32U * 4U);
    float *ssm_a = (float *)kfd_alloc_gtt(c, 32U * 4U);
    float *ssm_norm = (float *)kfd_alloc_gtt(c, 128U * 4U);
    float *z_dummy = (float *)kfd_alloc_gtt(c, 8U * 49152U);
    uint8_t *out_q8 = (uint8_t *)kfd_alloc_gtt(c, 8U * 5120U);

    float *s4[4], *s8[8];
    for (int t = 0; t < 4; t++) { s4[t] = (float *)kfd_alloc_gtt(c, s_bytes + GUARD_BYTES); fill_guard(s4[t], s_bytes); }
    for (int t = 0; t < 8; t++) { s8[t] = (float *)kfd_alloc_gtt(c, s_bytes + GUARD_BYTES); fill_guard(s8[t], s_bytes); }

    float *qf = (float *)qkv_init;
    for (size_t i = 0; i < 8U * 8192U; i++) qf[i] = rng_f(-0.35f, 0.35f);
    for (size_t i = 0; i < 8U * 64U; i++) ba[i] = rng_f(-0.5f, 0.5f);
    for (size_t i = 0; i < s_elems; i++) s_in[i] = rng_f(-0.2f, 0.2f);
    for (int h = 0; h < 32; h++) { dt_bias[h] = rng_f(-0.5f, 0.5f); ssm_a[h] = rng_f(-1.2f, -0.1f); }
    for (int j = 0; j < 128; j++) ssm_norm[j] = 1.0f;

    memcpy(qkv4, qkv_init, 8U * qkv_str); fill_guard(qkv4, 8U * qkv_str);
    memcpy(qkv8, qkv_init, 8U * qkv_str); fill_guard(qkv8, 8U * qkv_str);

    struct {
        uint64_t gdn_q8, qkv, z, ba, sin, dt, sa, sn;
        uint64_t sout[4];
    } ka4 = {
        (uint64_t)(uintptr_t)out_q8, (uint64_t)(uintptr_t)qkv4, (uint64_t)(uintptr_t)z_dummy,
        (uint64_t)(uintptr_t)ba, (uint64_t)(uintptr_t)s_in, (uint64_t)(uintptr_t)dt_bias,
        (uint64_t)(uintptr_t)ssm_a, (uint64_t)(uintptr_t)ssm_norm,
        { (uint64_t)(uintptr_t)s4[0], (uint64_t)(uintptr_t)s4[1], (uint64_t)(uintptr_t)s4[2], (uint64_t)(uintptr_t)s4[3] }
    };
    kfd_dispatch_sync(c, "k_delta128_b4_fast", &ka4, 96, 256, 32);
    check_guard("k_delta128_b4_fast qkv", qkv4, 8U * qkv_str);
    for (int t = 0; t < 4; t++) check_guard("k_delta128_b4_fast state", s4[t], s_bytes);

    struct {
        uint64_t gdn_q8, qkv, z, ba, sin, dt, sa, sn;
        uint64_t sout[8];
    } ka8 = {
        (uint64_t)(uintptr_t)out_q8, (uint64_t)(uintptr_t)qkv8, (uint64_t)(uintptr_t)z_dummy,
        (uint64_t)(uintptr_t)ba, (uint64_t)(uintptr_t)s_in, (uint64_t)(uintptr_t)dt_bias,
        (uint64_t)(uintptr_t)ssm_a, (uint64_t)(uintptr_t)ssm_norm,
        { (uint64_t)(uintptr_t)s8[0], (uint64_t)(uintptr_t)s8[1], (uint64_t)(uintptr_t)s8[2], (uint64_t)(uintptr_t)s8[3],
          (uint64_t)(uintptr_t)s8[4], (uint64_t)(uintptr_t)s8[5], (uint64_t)(uintptr_t)s8[6], (uint64_t)(uintptr_t)s8[7] }
    };
    kfd_dispatch_sync(c, "k_delta128_b8_fast", &ka8, 128, 256, 32);
    check_guard("k_delta128_b8_fast qkv", qkv8, 8U * qkv_str);
    for (int t = 0; t < 8; t++) check_guard("k_delta128_b8_fast state", s8[t], s_bytes);

    // CPU f64 reference for token 0..3 outputs (written over v at +4096 f32) and state checkpoint 3.
    double *S = (double *)malloc(s_elems * sizeof(double));
    for (size_t i = 0; i < s_elems; i++) S[i] = (double)s_in[i];
    float *ref_out = (float *)malloc(4U * 4096U * sizeof(float));
    float *got_out = (float *)malloc(4U * 4096U * sizeof(float));
    const double q_scale = 1.0 / sqrt(128.0);
    for (int t = 0; t < 4; t++) {
        const float *q_tok = (const float *)(qkv_init + (size_t)t * qkv_str);
        const float *k_tok = q_tok + 2048;
        const float *v_tok = q_tok + 4096;
        const float *ba_tok = ba + t * 64;
        memcpy(got_out + (size_t)t * 4096U, (const float *)(qkv4 + (size_t)t * qkv_str) + 4096, 4096U * 4U);
        for (int hv = 0; hv < 32; hv++) {
            int hqk = hv & 15;
            double qn[128], kn[128], q2 = 0.0, k2 = 0.0;
            for (int d = 0; d < 128; d++) {
                double qv = q_tok[hqk * 128 + d], kv = k_tok[hqk * 128 + d];
                q2 += qv * qv; k2 += kv * kv;
            }
            double iq = q_scale / sqrt(q2 + 1e-6), ik = 1.0 / sqrt(k2 + 1e-6);
            for (int d = 0; d < 128; d++) {
                qn[d] = (double)q_tok[hqk * 128 + d] * iq;
                kn[d] = (double)k_tok[hqk * 128 + d] * ik;
            }
            double beta = 1.0 / (1.0 + exp(-(double)ba_tok[hv]));
            double x = (double)ba_tok[32 + hv] + (double)dt_bias[hv];
            double sp = (x > 20.0) ? x : log1p(exp(x));
            double decay = exp((double)ssm_a[hv] * sp);
            double *Sh = S + (size_t)hv * 128U * 128U;
            for (int vi = 0; vi < 128; vi++) {
                double sk = 0.0;
                for (int ki = 0; ki < 128; ki++) {
                    Sh[ki * 128 + vi] *= decay;
                    sk += Sh[ki * 128 + vi] * kn[ki];
                }
                double delta = beta * ((double)v_tok[hv * 128 + vi] - sk);
                double o = 0.0;
                for (int ki = 0; ki < 128; ki++) {
                    Sh[ki * 128 + vi] += delta * kn[ki];
                    o += Sh[ki * 128 + vi] * qn[ki];
                }
                ref_out[(size_t)t * 4096U + (size_t)hv * 128U + vi] = (float)o;
            }
        }
    }
    check_f32_close("k_delta128_b4_fast out vs CPU ref", got_out, ref_out, 4U * 4096U, 1e-4f, 1e-4f);
    float *ref_s3 = (float *)malloc(s_bytes);
    for (size_t i = 0; i < s_elems; i++) ref_s3[i] = (float)S[i];
    check_f32_close("k_delta128_b4_fast state[3] vs CPU ref", s4[3], ref_s3, s_elems, 1e-4f, 1e-4f);

    // #204 0-ULP bit-exact rows 0..3 (both outputs and all 4 checkpoint states) vs k_delta128_b8_fast!
    check_bit_exact("#204 k_delta128 b4==b8 out [0..3]", qkv4, qkv8, 4U * qkv_str);
    for (int t = 0; t < 4; t++) {
        char tag[64];
        snprintf(tag, sizeof(tag), "#204 k_delta128 b4==b8 state[%d]", t);
        check_bit_exact(tag, s4[t], s8[t], s_bytes);
    }
    free(S); free(ref_out); free(got_out); free(ref_s3); free(qkv_init);
}

static void test_pf_misc_mtp_pack(kfd_ctx_t *c) {
    const uint32_t ns[3] = { 1, 7, 64 };
    uint8_t *e_q8 = (uint8_t *)kfd_alloc_gtt(c, 64U * 2560U);
    uint8_t *h_q8 = (uint8_t *)kfd_alloc_gtt(c, 64U * 10240U);
    uint8_t *eh   = (uint8_t *)kfd_alloc_gtt(c, 64U * 4U * 5120U + GUARD_BYTES);
    uint8_t *ref  = (uint8_t *)malloc(64U * 4U * 5120U);

    for (size_t i = 0; i < 64U * 2560U; i++) e_q8[i] = (uint8_t)rng_u32();
    for (size_t i = 0; i < 64U * 10240U; i++) h_q8[i] = (uint8_t)rng_u32();

    for (int ni = 0; ni < 3; ni++) {
        uint32_t n = ns[ni];
        size_t out_b = (size_t)n * 4U * 5120U;
        memset(eh, 0, out_b);
        fill_guard(eh, out_b);
        struct { uint64_t eh, e, h; } ka = { (uint64_t)(uintptr_t)eh, (uint64_t)(uintptr_t)e_q8, (uint64_t)(uintptr_t)h_q8 };
        kfd_dispatch_sync(c, "pf_misc_mtp_pack", &ka, 24, n * 4U, 256);
        check_guard("pf_misc_mtp_pack", eh, out_b);
        for (uint32_t t = 0; t < n; t++) {
            for (uint32_t s = 0; s < 4; s++) {
                uint8_t *dst = ref + ((size_t)t * 4U + s) * 5120U;
                memcpy(dst, e_q8 + (size_t)t * 2560U, 2560U);
                memcpy(dst + 2560U, h_q8 + (size_t)t * 10240U + (size_t)s * 2560U, 2560U);
            }
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "pf_misc_mtp_pack(N=%u) vs CPU ref", n);
        check_bit_exact(tag, eh, ref, out_b);
    }
    free(ref);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <hsaco>\n", argv[0]); return 2; }
    kfd_ctx_t ctx;
    kfd_init_gfx1201(&ctx);
    kfd_load_hsaco(&ctx, argv[1]);

    test_planted_negative();
    test_gemv_pair(&ctx, "k_gemv_q4_0_b4_fast", "k_gemv_q4_0_b8_fast", 0, 256, 2048, 64);
    test_gemv_pair(&ctx, "k_gemv_q4_0_b4_fast", "k_gemv_q4_0_b8_fast", 0, 256, 4096, 64);
    test_gemv_pair(&ctx, "k_gemv_q8_b4_fast",   "k_gemv_q8_b8_fast",   1, 256, 2048, 64);
    test_gemv_pair(&ctx, "k_gemv_q8_b4_fast",   "k_gemv_q8_b8_fast",   1, 256, 4096, 64);
    test_gemv_pair(&ctx, "k_gemv_q8_b4_k8192",  "k_gemv_q8_b8_k8192",  1, 256, 8192, 256);
    test_lmhead_pair(&ctx);
    test_bf16_b8_fast_q1(&ctx);
    test_router_dedup_b8(&ctx);
    test_hc_comb_norm_and_hc_norm(&ctx);
    test_delta128_pair(&ctx);
    test_pf_misc_mtp_pack(&ctx);

    printf("ALL GFX1201 PLASM63 PARITY & #204 CHECKS PASSED\n");
    return 0;
}
