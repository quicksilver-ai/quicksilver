// Quicksilver Objective-C ARC implementation over public Apple <Metal/Metal.h>.
// - Hidden symbol visibility (safe inside plugin dylibs).
// - Every entry point drains its own @autoreleasepool (safe on worker threads).
// - Strictly lazy MTLCreateSystemDefaultDevice() (never runs at load / headless CI).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <unistd.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/sysctl.h>
#include <time.h>

#include "qs_metal.h"

#include <stdio.h>
#include <string.h>

static _Thread_local char g_qs_err[4096];

static void set_err(const char* msg) {
    if (msg == NULL) {
        g_qs_err[0] = '\0';
        return;
    }
    snprintf(g_qs_err, sizeof(g_qs_err), "%s", msg);
}

static void set_err_ns(const char* prefix, NSError* err) {
    @autoreleasepool {
        const char* pfx = (prefix != NULL) ? prefix : "Metal error";
        const char* desc = (err != nil && err.localizedDescription != nil) ? err.localizedDescription.UTF8String : NULL;
        if (desc != NULL) {
            snprintf(g_qs_err, sizeof(g_qs_err), "%s: %s", pfx, desc);
        } else {
            snprintf(g_qs_err, sizeof(g_qs_err), "%s", pfx);
        }
    }
}

static void lib_cache_evict_device(void* dev);

static MTLLanguageVersion detect_metal_version(void) {
    if (@available(macOS 27, *)) {
        return (MTLLanguageVersion)((4u << 16) | 1u);
    }
    if (@available(macOS 26, *)) {
        return (MTLLanguageVersion)(4u << 16);
    }
    if (@available(macOS 15, *)) {
        return MTLLanguageVersion3_2;
    }
    return MTLLanguageVersion3_1;
}

QS_HIDDEN const char* qs_metal_last_error(void) {
    return g_qs_err;
}

QS_HIDDEN void* qs_device_default(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_err("MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(dev);
    }
}

QS_HIDDEN void qs_device_release(void* dev) {
    if (dev == NULL) return;
    lib_cache_evict_device(dev);
    @autoreleasepool {
        id<MTLDevice> d = (id<MTLDevice>)CFBridgingRelease(dev);
        (void)d;
    }
}

QS_HIDDEN uint8_t qs_metal_nax_eligible(uint8_t is_macos_26_2_plus, const char* arch_name) {
    if (!is_macos_26_2_plus || arch_name == NULL) {
        return 0;
    }
    size_t len = strlen(arch_name);
    if (len < 3) {
        return 0;
    }
    unsigned char tens_c = (unsigned char)arch_name[len - 3];
    unsigned char ones_c = (unsigned char)arch_name[len - 2];
    unsigned char suffix = (unsigned char)arch_name[len - 1];
    if (tens_c < '0' || tens_c > '9' || ones_c < '0' || ones_c > '9') {
        return 0;
    }
    if (!((suffix >= 'a' && suffix <= 'z') || (suffix >= 'A' && suffix <= 'Z'))) {
        return 0;
    }
    int gen = (int)(tens_c - '0') * 10 + (int)(ones_c - '0');
    int min_gen = (suffix == 'p') ? 18 : 17;
    return (gen >= min_gen) ? 1u : 0u;
}

QS_HIDDEN int qs_device_info(void* dev, QsDeviceInfo* out_info) {
    if (dev == NULL || out_info == NULL) {
        set_err("qs_device_info: null argument");
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        NSString* dname = d.name;
        const char* nm = (dname != nil && dname.UTF8String != NULL) ? dname.UTF8String : "Apple GPU";
        snprintf(out_info->name, sizeof(out_info->name), "%s", nm);
        out_info->max_buffer_length = (uint64_t)d.maxBufferLength;
        out_info->max_recommended_working_set_size = (uint64_t)d.recommendedMaxWorkingSetSize;
        out_info->max_threadgroup_memory_length = (uint32_t)d.maxThreadgroupMemoryLength;
        out_info->max_threads_per_threadgroup = (uint32_t)d.maxThreadsPerThreadgroup.width;
        out_info->language_version = (uint32_t)detect_metal_version();
        out_info->has_unified_memory = d.hasUnifiedMemory ? 1 : 0;
        // Match MLX is_nax_available() (mlx/backend/metal/device.cpp): macOS 26.2+ and
        // observed MTLDevice.architecture.name generation >= 17 (>= 18 for phone suffix 'p').
        uint8_t is_macos_26_2_plus = 0;
        if (@available(macOS 26.2, *)) {
            is_macos_26_2_plus = 1;
        }
        const char* arch_name = NULL;
        if (@available(macOS 14, *)) {
            if (d.architecture != nil && d.architecture.name != nil) {
                arch_name = d.architecture.name.UTF8String;
            }
        }
        out_info->supports_nax = qs_metal_nax_eligible(is_macos_26_2_plus, arch_name);
        return 0;
    }
}

QS_HIDDEN int qs_device_arch_name(void* dev, char* out_buf, size_t cap) {
    if (dev == NULL || out_buf == NULL || cap == 0) {
        set_err("qs_device_arch_name: invalid argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        const char* nm = (d.name != nil && d.name.UTF8String != NULL) ? d.name.UTF8String : "";
        const char* arch = "applegpu_unknown";
        // Match turbonax.machine() keys:
        // - M5 / M5 Max / M5 Ultra or Apple10 -> "applegpu_g17d"
        // - M4 -> "applegpu_g16g", M3 -> "applegpu_g15g", M2 -> "applegpu_g14g", M1 -> "applegpu_g13g"
        // Note: MTLGPUFamilyApple10 == 1010 (cast avoids compile failures on older macOS SDKs).
        if (strstr(nm, "M5") != NULL || [d supportsFamily:(MTLGPUFamily)1010]) {
            arch = "applegpu_g17d";
        } else if (strstr(nm, "M4") != NULL) {
            arch = "applegpu_g16g";
        } else if (strstr(nm, "M3") != NULL) {
            arch = "applegpu_g15g";
        } else if (strstr(nm, "M2") != NULL) {
            arch = "applegpu_g14g";
        } else if (strstr(nm, "M1") != NULL) {
            arch = "applegpu_g13g";
        } else if ([d supportsFamily:MTLGPUFamilyApple9]) {
            arch = "applegpu_g16g";
        } else if ([d supportsFamily:MTLGPUFamilyApple8]) {
            arch = "applegpu_g14g";
        } else if ([d supportsFamily:MTLGPUFamilyApple7]) {
            arch = "applegpu_g13g";
        }
        int n = snprintf(out_buf, cap, "%s", arch);
        if (n < 0) {
            out_buf[0] = '\0';
            set_err("qs_device_arch_name: snprintf failed");
            return -1;
        }
        size_t written = (size_t)n < cap ? (size_t)n : (cap - 1);
        return (int)written;
    }
}

#define QS_MAX_RESIDENCY_SETS 32u
#define QS_NO_SET UINT32_MAX
#define QS_RES_TOMBSTONE ((void*)(uintptr_t)1)

typedef struct QsResSet {
    void* set;     // retained id<MTLResidencySet>
    uint64_t size; // total allocated bytes currently in this set
    int dirty;     // 1 = pending commit
} QsResSet;

typedef struct QsResEntry {
    void* buf;       // non-owning key: NULL = empty, QS_RES_TOMBSTONE = deleted
    uint64_t len;    // allocatedSize recorded at insert (never re-read at erase so totals never drift)
    uint32_t refs;   // reference count (deduplicates repeated/shared adds)
    uint32_t set_id; // 0..num_sets-1 when wired, QS_NO_SET when tracked but over wired_limit
} QsResEntry;

typedef struct QsQueueState {
    void* dev;                // retained id<MTLDevice> (needed to create additional sets on demand)
    void* queue;              // retained id<MTLCommandQueue>
    void* refresh_queue;      // retained dispatch_queue_t (serial residency refresh queue)
    void* refresh_timer;      // retained dispatch_source_t (periodic requestResidency)
    void* refresh_cancel_sem; // retained dispatch_semaphore_t signaled by timer cancel handler
    pthread_mutex_t mu;
    atomic_uint refcount; // owns_rset primary retained by secondary queues so release order cannot UAF
    int stop_refresh;
    int released;        // 1 = qs_queue_release has torn down queue/sets
    int owns_rset;       // 1 = primary queue (owns multi-set ResidencySets), 0 = secondary sharing primary's sets
    int rset_enabled;    // 1 = macOS 15+ and residency sets enabled
    struct QsQueueState* primary; // retained refcount pointer for secondary queues
    QsResSet sets[QS_MAX_RESIDENCY_SETS];
    uint32_t num_sets;           // guarded by mu (both primary and secondary)
    atomic_uint num_sets_pub;    // published sets count for lock-free secondary-queue attach check
    atomic_int any_dirty;        // 1 = at least one set has uncommitted additions (lock-free fast check)
    QsResEntry* res_entries;
    size_t res_cap;
    size_t res_count;            // live tracked entries (wired + unwired)
    size_t res_used;             // live + tombstones
    uint64_t recommended_ws;     // device.recommendedMaxWorkingSetSize (hard ceiling for wired_limit)
    uint64_t max_bytes_per_set;  // per-set cap (default 5% of recommended_ws, min 64 MiB; 0 = single set)
    uint64_t wired_limit_bytes;  // total wired budget (default 95% of recommended_ws; resizable via mlx_set_wired_limit)
    uint64_t resident_bytes;     // total bytes currently wired across all sets
} QsQueueState;

static inline size_t qs_ptr_hash(void* p) {
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= (uintptr_t)0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)x;
}

static int qs_res_rehash_locked(QsQueueState* st, size_t new_cap) {
    if (new_cap < 64) new_cap = 64;
    QsResEntry* nt = (QsResEntry*)calloc(new_cap, sizeof(QsResEntry));
    if (nt == NULL) return -1;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < st->res_cap; i++) {
        void* b = st->res_entries[i].buf;
        if (b == NULL || b == QS_RES_TOMBSTONE) continue;
        size_t idx = qs_ptr_hash(b) & mask;
        while (nt[idx].buf != NULL) idx = (idx + 1) & mask;
        nt[idx] = st->res_entries[i];
    }
    free(st->res_entries);
    st->res_entries = nt;
    st->res_cap = new_cap;
    st->res_used = st->res_count;
    return 0;
}

static QsResEntry* qs_res_find_locked(QsQueueState* st, void* buf) {
    if (st->res_cap == 0 || st->res_entries == NULL) return NULL;
    size_t mask = st->res_cap - 1;
    size_t idx = qs_ptr_hash(buf) & mask;
    for (;;) {
        void* b = st->res_entries[idx].buf;
        if (b == NULL) return NULL;
        if (b == buf) return &st->res_entries[idx];
        idx = (idx + 1) & mask;
    }
}

static QsResEntry* qs_res_insert_locked(QsQueueState* st, void* buf, uint64_t len, int* out_existed) {
    if (out_existed) *out_existed = 0;
    if (st->res_cap == 0 || (st->res_used + 1) * 10 >= st->res_cap * 7) {
        size_t target = 64;
        while (target < st->res_count * 4) target <<= 1;
        if (qs_res_rehash_locked(st, target) != 0) return NULL;
    }
    size_t mask = st->res_cap - 1;
    size_t idx = qs_ptr_hash(buf) & mask;
    size_t first_tomb = (size_t)-1;
    for (;;) {
        void* b = st->res_entries[idx].buf;
        if (b == NULL) {
            size_t slot = (first_tomb != (size_t)-1) ? first_tomb : idx;
            if (first_tomb == (size_t)-1) st->res_used++;
            st->res_entries[slot].buf = buf;
            st->res_entries[slot].len = len;
            st->res_entries[slot].refs = 1;
            st->res_entries[slot].set_id = QS_NO_SET;
            st->res_count++;
            return &st->res_entries[slot];
        }
        if (b == QS_RES_TOMBSTONE && first_tomb == (size_t)-1) {
            first_tomb = idx;
        } else if (b == buf) {
            if (st->res_entries[idx].refs < UINT32_MAX) st->res_entries[idx].refs++;
            if (out_existed) *out_existed = 1;
            return &st->res_entries[idx];
        }
        idx = (idx + 1) & mask;
    }
}

// Mirrors MLX metal::ResidencySets: per-set cap = max(5% of recommendedMaxWorkingSetSize, 64 MiB).
// Controls only how wired memory is distributed across residency sets, never how much is wired.
// A pct <= 0 or >= 100 puts everything in a single set.
static uint64_t resolve_max_bytes_per_set(uint64_t recommended_ws) {
    const char* env = getenv("QUICKSILVER_RESIDENCY_SET_MAX_PCT");
    if (env == NULL || env[0] == '\0') env = getenv("MLX_RESIDENCY_SET_MAX_PCT");
    long pct = 5;
    if (env != NULL && env[0] != '\0') {
        char* end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env) pct = v;
    }
    if (pct <= 0 || pct >= 100) return 0;
    uint64_t ws = (recommended_ws > 0) ? recommended_ws : (64ULL << 30);
    uint64_t cap = (ws / 100ULL) * (uint64_t)pct;
    const uint64_t kFloor = 64ULL << 20;
    return cap > kFloor ? cap : kFloor;
}

// Mirrors MLX gc_limit_ = 0.95 * recommendedMaxWorkingSetSize by default, and respects
// recommendedMaxWorkingSetSize as the portable hard ceiling (which honors iogpu.wired_limit_mb).
// Returns 0 when recommended_ws == 0 (VM / headless device), never fabricating a 64 GiB budget.
static uint64_t resolve_default_wired_limit(uint64_t recommended_ws) {
    if (recommended_ws == 0) return 0;
    uint64_t def_lim = (recommended_ws / 100ULL) * 95ULL;
    const char* env = getenv("QUICKSILVER_RESIDENCY_MAX_MB");
    if (env == NULL || env[0] == '\0') return def_lim;
    char* end = NULL;
    long long mb = strtoll(env, &end, 10);
    if (end == env) return def_lim;
    if (mb <= 0) return 0;
    // Overflow-safe MiB clamp against recommended_ws.
    if ((uint64_t)mb >= (recommended_ws >> 20)) return recommended_ws;
    uint64_t req = (uint64_t)mb << 20;
    return req > recommended_ws ? recommended_ws : req;
}

static long resolve_residency_refresh_ms(void) {
    const char* s = getenv("QUICKSILVER_RESIDENCY_REFRESH_MS");
    if (s == NULL || s[0] == '\0') {
        s = getenv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS");
    }
    if (s == NULL || s[0] == '\0') return 1000;
    char* end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s) return 1000;
    if (v <= 0) return 0;
    return v > 86400000L ? 86400000L : v;
}

static int qs_add_residency_set_locked(QsQueueState* st) {
    if (st->num_sets >= QS_MAX_RESIDENCY_SETS) return 0;
    if (@available(macOS 15, *)) {
        @autoreleasepool {
            id<MTLDevice> d = (__bridge id<MTLDevice>)st->dev;
            id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 1024;
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs == nil) return 0;
            [rs requestResidency];
            [q addResidencySet:rs];
            uint32_t idx = st->num_sets;
            st->sets[idx].set = (void*)CFBridgingRetain(rs);
            st->sets[idx].size = 0;
            st->sets[idx].dirty = 0;
            st->num_sets = idx + 1;
            atomic_store_explicit(&st->num_sets_pub, st->num_sets, memory_order_release);
            return 1;
        }
    }
    return 0;
}

// Mirrors MLX ResidencySets::choose_set_locked:
// first-fit under max_bytes_per_set, else reuse empty set, else add new set up to 32, else emptiest.
static uint32_t qs_choose_set_locked(QsQueueState* st, uint64_t bytes) {
    if (st->max_bytes_per_set == 0) return 0;
    const uint32_t none = st->num_sets;
    uint32_t empty = none;
    uint32_t emptiest = 0;
    for (uint32_t i = 0; i < st->num_sets; i++) {
        uint64_t sz = st->sets[i].size;
        if (bytes <= st->max_bytes_per_set && sz <= st->max_bytes_per_set - bytes) {
            return i;
        }
        if (i != 0 && sz == 0 && empty == none) {
            empty = i;
        }
        if (sz < st->sets[emptiest].size) {
            emptiest = i;
        }
    }
    if (empty != none) return empty;
    if (st->num_sets < QS_MAX_RESIDENCY_SETS && qs_add_residency_set_locked(st)) {
        return st->num_sets - 1;
    }
    return emptiest;
}

static uint32_t qs_add_to_set_locked(QsQueueState* st, QsResEntry* ent) {
    uint32_t idx = qs_choose_set_locked(st, ent->len);
    if (@available(macOS 15, *)) {
        @autoreleasepool {
            id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->sets[idx].set;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)ent->buf;
            [rs addAllocation:alloc];
        }
    }
    st->sets[idx].size += ent->len;
    st->sets[idx].dirty = 1;
    atomic_store_explicit(&st->any_dirty, 1, memory_order_release);
    st->resident_bytes += ent->len;
    ent->set_id = idx;
    return idx;
}

static void qs_remove_from_set_locked(QsQueueState* st, QsResEntry* ent, int commit_now) {
    uint32_t idx = ent->set_id;
    if (idx >= st->num_sets) {
        ent->set_id = QS_NO_SET;
        return;
    }
    st->sets[idx].size = (st->sets[idx].size >= ent->len) ? (st->sets[idx].size - ent->len) : 0;
    st->resident_bytes = (st->resident_bytes >= ent->len) ? (st->resident_bytes - ent->len) : 0;
    ent->set_id = QS_NO_SET;
    if (@available(macOS 15, *)) {
        @autoreleasepool {
            id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->sets[idx].set;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)ent->buf;
            [rs removeAllocation:alloc];
            if (commit_now) {
                [rs commit];
                st->sets[idx].dirty = 0;
            } else {
                st->sets[idx].dirty = 1;
                atomic_store_explicit(&st->any_dirty, 1, memory_order_release);
            }
        }
    }
}

static void qs_commit_dirty_sets_locked(QsQueueState* st) {
    if (@available(macOS 15, *)) {
        @autoreleasepool {
            for (uint32_t i = 0; i < st->num_sets; i++) {
                if (st->sets[i].dirty) {
                    id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)st->sets[i].set;
                    // Mirrors MLX ResidencySets: requestResidency() is standing from set creation
                    // (and refreshed by the periodic timer), so commit() does not re-request it.
                    [rs commit];
                    st->sets[i].dirty = 0;
                }
            }
        }
    }
    atomic_store_explicit(&st->any_dirty, 0, memory_order_release);
}

static void qs_queue_attach_new_sets(QsQueueState* st) {
    if (st == NULL || st->owns_rset || st->primary == NULL) return;
    QsQueueState* pst = st->primary;
    uint32_t avail = atomic_load_explicit(&pst->num_sets_pub, memory_order_acquire);
    uint32_t have = atomic_load_explicit(&st->num_sets_pub, memory_order_acquire);
    if (avail <= have) return;
    if (@available(macOS 15, *)) {
        // Acyclic lock order: secondary->mu -> primary->mu (primary never locks any secondary).
        pthread_mutex_lock(&st->mu);
        if (!st->released && st->queue != NULL) {
            pthread_mutex_lock(&pst->mu);
            if (!pst->released) {
                @autoreleasepool {
                    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
                    while (st->num_sets < pst->num_sets && st->num_sets < QS_MAX_RESIDENCY_SETS) {
                        uint32_t i = st->num_sets;
                        if (pst->sets[i].set == NULL) break;
                        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)pst->sets[i].set;
                        [q addResidencySet:rs];
                        st->sets[i].set = (void*)CFBridgingRetain(rs);
                        st->sets[i].size = 0;
                        st->sets[i].dirty = 0;
                        st->num_sets++;
                    }
                    atomic_store_explicit(&st->num_sets_pub, st->num_sets, memory_order_release);
                }
            }
            pthread_mutex_unlock(&pst->mu);
        }
        pthread_mutex_unlock(&st->mu);
    }
}

static void qs_queue_unref(QsQueueState* st) {
    if (st == NULL) return;
    if (atomic_fetch_sub_explicit(&st->refcount, 1, memory_order_acq_rel) == 1) {
        free(st->res_entries);
        st->res_entries = NULL;
        pthread_mutex_destroy(&st->mu);
        free(st);
    }
}

QS_HIDDEN void* qs_queue_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_queue_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:2048];
        if (q == nil) q = [d newCommandQueue];
        if (q == nil) {
            set_err("newCommandQueue returned nil");
            return NULL;
        }
        QsQueueState* st = (QsQueueState*)calloc(1, sizeof(QsQueueState));
        if (st == NULL) {
            set_err("qs_queue_create: OOM");
            return NULL;
        }
        pthread_mutex_init(&st->mu, NULL);
        atomic_init(&st->refcount, 1);
        atomic_init(&st->num_sets_pub, 0);
        atomic_init(&st->any_dirty, 0);
        st->dev = (void*)CFBridgingRetain(d);
        st->queue = (void*)CFBridgingRetain(q);
        st->owns_rset = 1;
        st->recommended_ws = (uint64_t)d.recommendedMaxWorkingSetSize;
        st->max_bytes_per_set = resolve_max_bytes_per_set(st->recommended_ws);
        st->wired_limit_bytes = resolve_default_wired_limit(st->recommended_ws);

        const char* rset_env = getenv("QUICKSILVER_RESIDENCY_SET");
        int rset_enabled = (rset_env != NULL && strcmp(rset_env, "0") == 0) ? 0 : 1;
        if (rset_enabled && [d supportsFamily:MTLGPUFamilyMetal3]) {
            if (@available(macOS 15, *)) {
                pthread_mutex_lock(&st->mu);
                int ok = qs_add_residency_set_locked(st);
                pthread_mutex_unlock(&st->mu);
                if (ok) {
                    st->rset_enabled = 1;
                    long refresh_ms = resolve_residency_refresh_ms();
                    if (refresh_ms > 0) {
                        dispatch_queue_t rq = dispatch_queue_create("ai.quicksilver.residency_refresh", DISPATCH_QUEUE_SERIAL);
                        dispatch_semaphore_t cancel_sem = (rq != nil) ? dispatch_semaphore_create(0) : nil;
                        dispatch_source_t timer = (cancel_sem != nil) ? dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, rq) : nil;
                        if (timer != nil) {
                            uint64_t interval_ns = (uint64_t)refresh_ms * NSEC_PER_MSEC;
                            uint64_t leeway_ns = 50ULL * NSEC_PER_MSEC;
                            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)interval_ns), interval_ns, leeway_ns);
                            // Retain st across the timer's lifetime; released in the cancel handler so
                            // st can never be freed while an event or cancel callback is pending.
                            atomic_fetch_add_explicit(&st->refcount, 1, memory_order_relaxed);
                            dispatch_source_set_event_handler(timer, ^{
                                pthread_mutex_lock(&st->mu);
                                if (!st->stop_refresh && !st->released && st->rset_enabled) {
                                    if (@available(macOS 15, *)) {
                                        @autoreleasepool {
                                            for (uint32_t i = 0; i < st->num_sets; i++) {
                                                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)st->sets[i].set;
                                                if (st->sets[i].dirty) {
                                                    [r commit];
                                                    st->sets[i].dirty = 0;
                                                }
                                                if (st->sets[i].size != 0) {
                                                    [r requestResidency];
                                                }
                                            }
                                            atomic_store_explicit(&st->any_dirty, 0, memory_order_release);
                                        }
                                    }
                                }
                                pthread_mutex_unlock(&st->mu);
                            });
                            dispatch_source_set_cancel_handler(timer, ^{
                                qs_queue_unref(st);
                                dispatch_semaphore_signal(cancel_sem);
                            });
                            st->refresh_queue = (void*)CFBridgingRetain(rq);
                            st->refresh_timer = (void*)CFBridgingRetain(timer);
                            st->refresh_cancel_sem = (void*)CFBridgingRetain(cancel_sem);
                            dispatch_resume(timer);
                        }
                    }
                }
            }
        }
        return (void*)st;
    }
}

QS_HIDDEN void* qs_queue_create_sharing_residency(void* dev, void* primary_queue) {
    if (dev == NULL) {
        set_err("qs_queue_create_sharing_residency: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLCommandQueue> q = [d newCommandQueueWithMaxCommandBufferCount:2048];
        if (q == nil) q = [d newCommandQueue];
        if (q == nil) {
            set_err("newCommandQueue returned nil");
            return NULL;
        }
        QsQueueState* st = (QsQueueState*)calloc(1, sizeof(QsQueueState));
        if (st == NULL) {
            set_err("qs_queue_create_sharing_residency: OOM");
            return NULL;
        }
        pthread_mutex_init(&st->mu, NULL);
        atomic_init(&st->refcount, 1);
        atomic_init(&st->num_sets_pub, 0);
        atomic_init(&st->any_dirty, 0);
        st->dev = (void*)CFBridgingRetain(d);
        st->queue = (void*)CFBridgingRetain(q);
        st->owns_rset = 0;
        QsQueueState* root_p = (QsQueueState*)primary_queue;
        while (root_p != NULL && !root_p->owns_rset) {
            root_p = root_p->primary;
        }
        if (root_p != NULL) {
            atomic_fetch_add_explicit(&root_p->refcount, 1, memory_order_relaxed);
            st->primary = root_p;
            qs_queue_attach_new_sets(st);
        }
        return (void*)st;
    }
}

QS_HIDDEN void qs_queue_make_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL || buf == QS_RES_TOMBSTONE) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset || !st->rset_enabled) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        if (!st->released) {
            QsResEntry* existing = qs_res_find_locked(st, buf);
            if (existing != NULL) {
                if (existing->refs < UINT32_MAX) existing->refs++;
            } else {
                uint64_t blen = 0;
                @autoreleasepool {
                    id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
                    blen = (uint64_t)[alloc allocatedSize];
                    if (blen == 0 && [alloc conformsToProtocol:@protocol(MTLBuffer)]) {
                        blen = (uint64_t)[(__bridge id<MTLBuffer>)buf length];
                    }
                }
                if (blen > 0) {
                    int existed = 0;
                    QsResEntry* ent = qs_res_insert_locked(st, buf, blen, &existed);
                    if (ent != NULL && !existed) {
                        // Stay within wired_limit_bytes. Excess allocations stay tracked (set_id = QS_NO_SET)
                        // and are promoted automatically if mlx_set_wired_limit() raises the budget later.
                        if (blen <= st->wired_limit_bytes && st->resident_bytes <= st->wired_limit_bytes - blen) {
                            qs_add_to_set_locked(st, ent);
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&st->mu);
    }
}

// Mirrors MLX ResidencySets::erase(): commits the modified residency set immediately before
// returning so no caller can ever release an MTLBuffer while it is still committed in a set.
QS_HIDDEN void qs_queue_evict_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL || buf == QS_RES_TOMBSTONE) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset || !st->rset_enabled) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        if (!st->released) {
            QsResEntry* existing = qs_res_find_locked(st, buf);
            if (existing != NULL) {
                if (existing->refs > 1) {
                    existing->refs--;
                } else {
                    if (existing->set_id != QS_NO_SET) {
                        qs_remove_from_set_locked(st, existing, 1);
                    }
                    existing->buf = QS_RES_TOMBSTONE;
                    existing->len = 0;
                    existing->refs = 0;
                    existing->set_id = QS_NO_SET;
                    if (st->res_count > 0) st->res_count--;
                }
            }
        }
        pthread_mutex_unlock(&st->mu);
    }
}

QS_HIDDEN void qs_queue_commit_residency(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset || !st->rset_enabled) return;
    if (atomic_load_explicit(&st->any_dirty, memory_order_acquire) == 0) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&st->mu);
        if (!st->released) {
            qs_commit_dirty_sets_locked(st);
        }
        pthread_mutex_unlock(&st->mu);
    }
}

// Called right before [cb commit] on secondary queues (matching MLX CommandEncoder::commit
// `residency_sets_.attach_new_sets(queue_, sets_attached_)`): attaches any residency sets
// created on the primary queue since this secondary queue's last commit, without stalling
// hot prefill/decode CB commits on primary-queue dirty adds (which commit in batches via
// explicit commitResidency(), eviction, or the 1s refresh timer).
QS_HIDDEN void qs_queue_prepare_commit(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset) {
        qs_queue_attach_new_sets(st);
    }
}

// Mirrors MLX set_wired_limit + ResidencySets::resize:
// rejects limit > recommendedMaxWorkingSetSize unconditionally; dynamically promotes/evicts tracked buffers.
QS_HIDDEN int qs_queue_set_wired_limit(void* queue, uint64_t limit_bytes, uint64_t* out_prev_bytes) {
    if (queue == NULL) {
        set_err("qs_queue_set_wired_limit: null queue");
        return -1;
    }
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset) {
        set_err("qs_queue_set_wired_limit: must be called on primary queue");
        return -1;
    }
    pthread_mutex_lock(&st->mu);
    if (st->released) {
        pthread_mutex_unlock(&st->mu);
        set_err("qs_queue_set_wired_limit: queue already released");
        return -1;
    }
    if (limit_bytes > st->recommended_ws) {
        pthread_mutex_unlock(&st->mu);
        set_err("[metal::set_wired_limit] Setting a wired limit larger than recommendedMaxWorkingSetSize is not allowed");
        return -1;
    }
    uint64_t prev = st->wired_limit_bytes;
    if (out_prev_bytes) *out_prev_bytes = prev;
    if (st->rset_enabled && limit_bytes != prev) {
        st->wired_limit_bytes = limit_bytes;
        if (st->resident_bytes < limit_bytes) {
            // Budget grew: wire tracked allocations that now fit.
            for (size_t i = 0; i < st->res_cap; i++) {
                QsResEntry* ent = &st->res_entries[i];
                if (ent->buf == NULL || ent->buf == QS_RES_TOMBSTONE) continue;
                if (ent->set_id != QS_NO_SET) continue;
                if (ent->len > limit_bytes || st->resident_bytes > limit_bytes - ent->len) continue;
                qs_add_to_set_locked(st, ent);
            }
        } else if (st->resident_bytes > limit_bytes) {
            // Budget shrank: evict wired allocations until resident_bytes <= limit_bytes.
            for (size_t i = 0; i < st->res_cap; i++) {
                if (st->resident_bytes <= limit_bytes) break;
                QsResEntry* ent = &st->res_entries[i];
                if (ent->buf == NULL || ent->buf == QS_RES_TOMBSTONE) continue;
                if (ent->set_id == QS_NO_SET) continue;
                qs_remove_from_set_locked(st, ent, 0);
            }
        }
        qs_commit_dirty_sets_locked(st);
    } else {
        st->wired_limit_bytes = limit_bytes;
    }
    pthread_mutex_unlock(&st->mu);
    return 0;
}

QS_HIDDEN uint64_t qs_queue_resident_bytes(void* queue) {
    if (queue == NULL) return 0;
    QsQueueState* st = (QsQueueState*)queue;
    pthread_mutex_lock(&st->mu);
    uint64_t v = st->resident_bytes;
    pthread_mutex_unlock(&st->mu);
    return v;
}

QS_HIDDEN uint64_t qs_queue_wired_limit_bytes(void* queue) {
    if (queue == NULL) return 0;
    QsQueueState* st = (QsQueueState*)queue;
    pthread_mutex_lock(&st->mu);
    uint64_t v = st->wired_limit_bytes;
    pthread_mutex_unlock(&st->mu);
    return v;
}

QS_HIDDEN uint32_t qs_queue_residency_set_count(void* queue) {
    if (queue == NULL) return 0;
    QsQueueState* st = (QsQueueState*)queue;
    pthread_mutex_lock(&st->mu);
    uint32_t v = st->num_sets;
    pthread_mutex_unlock(&st->mu);
    return v;
}

QS_HIDDEN void qs_queue_set_max_bytes_per_set_for_test(void* queue, uint64_t max_bytes_per_set) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    if (!st->owns_rset) return;
    pthread_mutex_lock(&st->mu);
    st->max_bytes_per_set = max_bytes_per_set;
    pthread_mutex_unlock(&st->mu);
}

QS_HIDDEN void qs_queue_release(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    void* timer_raw = NULL;
    void* rq_raw = NULL;
    void* sem_raw = NULL;
    pthread_mutex_lock(&st->mu);
    st->stop_refresh = 1;
    st->released = 1;
    timer_raw = st->refresh_timer;
    st->refresh_timer = NULL;
    rq_raw = st->refresh_queue;
    st->refresh_queue = NULL;
    sem_raw = st->refresh_cancel_sem;
    st->refresh_cancel_sem = NULL;
    pthread_mutex_unlock(&st->mu);

    @autoreleasepool {
        if (timer_raw != NULL) {
            dispatch_source_t timer = (dispatch_source_t)CFBridgingRelease(timer_raw);
            dispatch_source_cancel(timer);
            if (sem_raw != NULL) {
                dispatch_semaphore_t cancel_sem = (dispatch_semaphore_t)CFBridgingRelease(sem_raw);
                // Wait until both any in-flight event handler and the cancel handler have finished.
                dispatch_semaphore_wait(cancel_sem, DISPATCH_TIME_FOREVER);
                (void)cancel_sem;
            }
            if (rq_raw != NULL) {
                dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(rq_raw);
                dispatch_sync(rq, ^{});
                (void)rq;
            }
            (void)timer;
        } else {
            if (sem_raw != NULL) {
                dispatch_semaphore_t cancel_sem = (dispatch_semaphore_t)CFBridgingRelease(sem_raw);
                (void)cancel_sem;
            }
            if (rq_raw != NULL) {
                dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(rq_raw);
                (void)rq;
            }
        }
    }

    // Lock st->mu while tearing down queue & sets so concurrent secondary attach sees released=1.
    void* q_raw = NULL;
    void* dev_raw = NULL;
    void* sets_to_release[QS_MAX_RESIDENCY_SETS];
    uint32_t n_sets = 0;
    QsQueueState* primary_ref = NULL;
    pthread_mutex_lock(&st->mu);
    q_raw = st->queue;
    st->queue = NULL;
    dev_raw = st->dev;
    st->dev = NULL;
    n_sets = st->num_sets;
    for (uint32_t i = 0; i < n_sets; i++) {
        sets_to_release[i] = st->sets[i].set;
        st->sets[i].set = NULL;
        st->sets[i].size = 0;
        st->sets[i].dirty = 0;
    }
    st->num_sets = 0;
    atomic_store_explicit(&st->num_sets_pub, 0, memory_order_release);
    atomic_store_explicit(&st->any_dirty, 0, memory_order_release);
    st->resident_bytes = 0;
    primary_ref = st->primary;
    st->primary = NULL;
    pthread_mutex_unlock(&st->mu);

    @autoreleasepool {
        id<MTLCommandQueue> q = (q_raw != NULL) ? (id<MTLCommandQueue>)CFBridgingRelease(q_raw) : nil;
        if (@available(macOS 15, *)) {
            for (uint32_t i = 0; i < n_sets; i++) {
                if (sets_to_release[i] != NULL) {
                    id<MTLResidencySet> rs = (id<MTLResidencySet>)CFBridgingRelease(sets_to_release[i]);
                    if (q != nil) [q removeResidencySet:rs];
                    if (st->owns_rset) {
                        [rs removeAllAllocations];
                        [rs commit];
                        [rs endResidency];
                    }
                }
            }
        }
        if (dev_raw != NULL) {
            id<MTLDevice> d = (id<MTLDevice>)CFBridgingRelease(dev_raw);
            (void)d;
        }
        (void)q;
    }

    if (primary_ref != NULL) {
        qs_queue_unref(primary_ref);
    }
    qs_queue_unref(st);
}

static MTLResourceOptions resolve_buffer_options(void) {
    static dispatch_once_t once;
    static MTLResourceOptions g_opts = MTLResourceStorageModeShared;
    dispatch_once(&once, ^{
        const char* env = getenv("QUICKSILVER_UNTRACKED");
        if (env != NULL && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0 || strcmp(env, "on") == 0)) {
            g_opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        }
    });
    return g_opts;
}

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length) {
    if (dev == NULL) {
        set_err("qs_buffer_alloc: null device");
        return NULL;
    }
    if (length == 0) length = 16;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithLength:(NSUInteger)length options:resolve_buffer_options()];
        if (b == nil) {
            set_err("newBufferWithLength returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void* qs_buffer_wrap_nocopy(void* dev, void* page_aligned_ptr, size_t page_aligned_len) {
    if (dev == NULL || page_aligned_ptr == NULL || page_aligned_len == 0) {
        set_err("qs_buffer_wrap_nocopy: invalid argument");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithBytesNoCopy:page_aligned_ptr
                                               length:(NSUInteger)page_aligned_len
                                              options:resolve_buffer_options()
                                          deallocator:nil];
        if (b == nil) {
            set_err("newBufferWithBytesNoCopy returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void* qs_buffer_retain(void* buf) {
    if (buf == NULL) return NULL;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void qs_buffer_purge(void* buf) {
    if (buf == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        [b setPurgeableState:MTLPurgeableStateEmpty];
    }
}

QS_HIDDEN void qs_buffer_release(void* buf) {
    if (buf == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf);
        (void)b;
    }
}

QS_HIDDEN void* qs_buffer_contents(void* buf) {
    if (buf == NULL) return NULL;
    // CRITICAL: MTLBuffer.contents is annotated NS_RETURNS_INNER_POINTER, so Clang ARC
    // unconditionally emits `objc_retainAutorelease(b)` even for `__unsafe_unretained`.
    // Draining a local @autoreleasepool guarantees the retain is released immediately on
    // non-Cocoa Zig/C worker threads instead of permanently leaking every MTLBuffer!
    @autoreleasepool {
        __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return [b contents];
    }
}

QS_HIDDEN size_t qs_buffer_length(void* buf) {
    if (buf == NULL) return 0;
    __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (size_t)[b length];
}

static NSString* resolve_pso_cache_dir(void) {
    // Disk MTLBinaryArchive PSO caching is opt-in (QUICKSILVER_PSO_CACHE=1):
    // AOT precompiled .metallib archives are embedded for static shaders, macOS
    // already caches compiled PSOs, and runtime MSL front-end (`newLibraryWithSource`)
    // dominates cold custom-kernel launch (verified neutral on Apple10/M5 Ultra).
    static dispatch_once_t once;
    static NSString* g_cache_dir = nil;
    dispatch_once(&once, ^{
        const char* enable = getenv("QUICKSILVER_PSO_CACHE");
        if (enable == NULL || strcmp(enable, "1") != 0) return;
        const char* custom = getenv("QUICKSILVER_PSO_CACHE_DIR");
        if (custom != NULL && custom[0] != '\0') {
            g_cache_dir = [NSString stringWithUTF8String:custom];
            return;
        }
        const char* home = getenv("HOME");
        if (home == NULL || home[0] == '\0') return;
        g_cache_dir = [NSString stringWithFormat:@"%s/.cache/quicksilver/pso", home];
    });
    return g_cache_dir;
}

static int resolve_precompiled_enabled(void) {
    static dispatch_once_t once;
    static int g_allow_precompiled = 1;
    dispatch_once(&once, ^{
        const char* pre_env = getenv("QUICKSILVER_PRECOMPILED");
        g_allow_precompiled = !(pre_env != NULL && strcmp(pre_env, "0") == 0);
    });
    return g_allow_precompiled;
}

static const char* cached_os_version(void) {
    static dispatch_once_t once;
    static char g_osver[128];
    dispatch_once(&once, ^{
        size_t len = sizeof(g_osver) - 1;
        if (sysctlbyname("kern.osversion", g_osver, &len, NULL, 0) == 0 && len > 0) {
            g_osver[len < sizeof(g_osver) ? len : (sizeof(g_osver) - 1)] = '\0';
        } else {
            snprintf(g_osver, sizeof(g_osver), "unknown");
        }
    });
    return g_osver;
}

static void compute_bytes_sha256(const void* data, size_t len, uint8_t out_digest[CC_SHA256_DIGEST_LENGTH]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* p = (const uint8_t*)data;
    size_t rem = len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
    CC_SHA256_Final(out_digest, &ctx);
}

static void sha256_update_field(CC_SHA256_CTX* ctx, const void* data, size_t len) {
    uint64_t len64 = (uint64_t)len;
    CC_SHA256_Update(ctx, &len64, sizeof(len64));
    const uint8_t* p = (const uint8_t*)data;
    size_t rem = len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
    const uint8_t nul = 0;
    CC_SHA256_Update(ctx, &nul, 1);
}

static NSString* compute_pso_cache_key(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    int math_mode,
    uint8_t is_precompiled,
    uint64_t pre_len,
    const uint8_t pre_sha[CC_SHA256_DIGEST_LENGTH],
    const char* fn_name,
    const char* source,
    size_t source_len) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint32_t schema_ver = 2u;
    CC_SHA256_Update(&ctx, &schema_ver, sizeof(schema_ver));
    const char* osver = cached_os_version();
    sha256_update_field(&ctx, osver, strlen(osver));
    NSString* dname = d.name;
    const char* dev_nm = (dname != nil && dname.UTF8String != NULL) ? dname.UTF8String : "AppleGPU";
    sha256_update_field(&ctx, dev_nm, strlen(dev_nm));
    uint64_t reg_id = (uint64_t)d.registryID;
    CC_SHA256_Update(&ctx, &reg_id, sizeof(reg_id));
    uint32_t lv = (uint32_t)lang_ver;
    int32_t mm = (int32_t)math_mode;
    CC_SHA256_Update(&ctx, &lv, sizeof(lv));
    CC_SHA256_Update(&ctx, &mm, sizeof(mm));
    CC_SHA256_Update(&ctx, &is_precompiled, sizeof(is_precompiled));
    if (is_precompiled != 0u) {
        CC_SHA256_Update(&ctx, &pre_len, sizeof(pre_len));
        if (pre_sha != NULL) {
            CC_SHA256_Update(&ctx, pre_sha, CC_SHA256_DIGEST_LENGTH);
        }
    }
    sha256_update_field(&ctx, fn_name, strlen(fn_name));
    sha256_update_field(&ctx, source, source_len);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2] = kHex[(digest[i] >> 4) & 0xF];
        hex[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return [NSString stringWithUTF8String:hex];
}

typedef struct QsPrecompiledLibEntry {
    uint8_t sha[CC_SHA256_DIGEST_LENGTH];
    uint8_t metallib_sha[CC_SHA256_DIGEST_LENGTH];
    uint32_t lang_ver; // < 0x00040000 (e.g. 0x00030002): min MTLLanguageVersion; >= 0x00040000: exact match required
    int32_t math_mode;
    const void* bytes;
    size_t len;
} QsPrecompiledLibEntry;

#define QS_PRECOMPILED_LIB_CAP 128
static pthread_mutex_t g_precompiled_mu = PTHREAD_MUTEX_INITIALIZER;
static QsPrecompiledLibEntry g_precompiled_libs[QS_PRECOMPILED_LIB_CAP];
static int g_precompiled_lib_count = 0;

QS_HIDDEN int qs_library_register_precompiled(
    const uint8_t source_sha256[32],
    uint32_t lang_ver,
    int math_mode,
    const void* metallib_bytes,
    size_t metallib_len) {
    if (source_sha256 == NULL || metallib_bytes == NULL || metallib_len == 0) {
        set_err("qs_library_register_precompiled: invalid argument");
        return -1;
    }
    uint8_t mlib_sha[CC_SHA256_DIGEST_LENGTH];
    compute_bytes_sha256(metallib_bytes, metallib_len, mlib_sha);
    pthread_mutex_lock(&g_precompiled_mu);
    for (int i = 0; i < g_precompiled_lib_count; ++i) {
        if (g_precompiled_libs[i].lang_ver == lang_ver &&
            g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
            memcmp(g_precompiled_libs[i].sha, source_sha256, CC_SHA256_DIGEST_LENGTH) == 0) {
            memcpy(g_precompiled_libs[i].metallib_sha, mlib_sha, CC_SHA256_DIGEST_LENGTH);
            g_precompiled_libs[i].bytes = metallib_bytes;
            g_precompiled_libs[i].len = metallib_len;
            pthread_mutex_unlock(&g_precompiled_mu);
            return 0;
        }
    }
    if (g_precompiled_lib_count >= QS_PRECOMPILED_LIB_CAP) {
        pthread_mutex_unlock(&g_precompiled_mu);
        set_err("qs_library_register_precompiled: registry full");
        return -1;
    }
    QsPrecompiledLibEntry* e = &g_precompiled_libs[g_precompiled_lib_count++];
    memcpy(e->sha, source_sha256, CC_SHA256_DIGEST_LENGTH);
    memcpy(e->metallib_sha, mlib_sha, CC_SHA256_DIGEST_LENGTH);
    e->lang_ver = lang_ver;
    e->math_mode = (int32_t)math_mode;
    e->bytes = metallib_bytes;
    e->len = metallib_len;
    pthread_mutex_unlock(&g_precompiled_mu);
    return 0;
}

QS_HIDDEN int qs_library_precompiled_count(void) {
    pthread_mutex_lock(&g_precompiled_mu);
    int n = g_precompiled_lib_count;
    pthread_mutex_unlock(&g_precompiled_mu);
    return n;
}

typedef struct QsLibCacheEntry {
    uint8_t sha[CC_SHA256_DIGEST_LENGTH];
    uint8_t pre_sha[CC_SHA256_DIGEST_LENGTH];
    uint64_t pre_len;
    uint64_t last_used;
    uint32_t lang_ver;
    int32_t math_mode;
    uint8_t is_precompiled;
    void* dev;
    void* lib; // retained id<MTLLibrary>
} QsLibCacheEntry;

#define QS_LIB_CACHE_CAP 2048
static pthread_mutex_t g_lib_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static QsLibCacheEntry g_lib_cache[QS_LIB_CACHE_CAP];
static int g_lib_cache_count = 0;
static uint64_t g_lib_cache_clock = 0;
static _Atomic uint64_t g_tmp_seq = 0;

static void lib_cache_evict_device(void* dev) {
    if (dev == NULL) return;
    for (;;) {
        void* to_release[64];
        int n_rel = 0;
        pthread_mutex_lock(&g_lib_cache_mu);
        int i = 0;
        while (i < g_lib_cache_count && n_rel < 64) {
            if (g_lib_cache[i].dev == dev) {
                to_release[n_rel++] = g_lib_cache[i].lib;
                g_lib_cache[i] = g_lib_cache[g_lib_cache_count - 1];
                memset(&g_lib_cache[g_lib_cache_count - 1], 0, sizeof(QsLibCacheEntry));
                g_lib_cache_count--;
            } else {
                i++;
            }
        }
        pthread_mutex_unlock(&g_lib_cache_mu);
        if (n_rel == 0) break;
        @autoreleasepool {
            for (int k = 0; k < n_rel; ++k) {
                if (to_release[k] != NULL) {
                    id<MTLLibrary> dropped = (id<MTLLibrary>)CFBridgingRelease(to_release[k]);
                    (void)dropped;
                }
            }
        }
    }
}

static id<MTLLibrary> compile_library_from_source(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    int math_mode,
    const char* source,
    size_t source_len,
    NSError** out_err) {
    NSString* src = [[NSString alloc] initWithBytes:source length:source_len encoding:NSUTF8StringEncoding];
    if (src == nil) {
        set_err("qs_pipeline_compile: invalid UTF-8 MSL source");
        return nil;
    }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = lang_ver;
    if (@available(macOS 15, *)) {
        if (math_mode == QS_MATH_PRECISE) {
            // Mirrors Apple MLX (`mlx/backend/metal/device.cpp`): `MTLMathModeSafe` with
            // `MTLMathFloatingPointFunctionsFast` (Apple's default) for 0-ULP parity and speed.
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1 };
        } else if (math_mode == QS_MATH_RELAXED) {
            opts.mathMode = MTLMathModeRelaxed;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        } else {
            opts.mathMode = MTLMathModeFast;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            opts.preprocessorMacros = @{ @"QS_FAST_MATH": @1 };
        }
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = (math_mode == QS_MATH_FAST) ? YES : NO;
#pragma clang diagnostic pop
        if (math_mode == QS_MATH_PRECISE) {
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1 };
        } else if (math_mode == QS_MATH_FAST) {
            opts.preprocessorMacros = @{ @"QS_FAST_MATH": @1 };
        }
    }
    return [d newLibraryWithSource:src options:opts error:out_err];
}

static void lib_cache_put(
    void* dev,
    uint32_t lang_ver,
    int32_t math_mode,
    const uint8_t src_sha[CC_SHA256_DIGEST_LENGTH],
    id<MTLLibrary> lib,
    uint8_t is_precompiled,
    uint64_t pre_len,
    const uint8_t pre_sha[CC_SHA256_DIGEST_LENGTH],
    int replace_existing) {
    void* old_lib = NULL;
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].dev == dev &&
            g_lib_cache[i].lang_ver == lang_ver &&
            g_lib_cache[i].math_mode == math_mode &&
            memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
            g_lib_cache[i].last_used = ++g_lib_cache_clock;
            if (replace_existing) {
                old_lib = g_lib_cache[i].lib;
                g_lib_cache[i].lib = (void*)CFBridgingRetain(lib);
                g_lib_cache[i].is_precompiled = is_precompiled;
                g_lib_cache[i].pre_len = pre_len;
                if (is_precompiled && pre_sha != NULL) {
                    memcpy(g_lib_cache[i].pre_sha, pre_sha, CC_SHA256_DIGEST_LENGTH);
                } else {
                    memset(g_lib_cache[i].pre_sha, 0, CC_SHA256_DIGEST_LENGTH);
                }
            }
            pthread_mutex_unlock(&g_lib_cache_mu);
            if (old_lib != NULL) {
                @autoreleasepool {
                    id<MTLLibrary> dropped = (id<MTLLibrary>)CFBridgingRelease(old_lib);
                    (void)dropped;
                }
            }
            return;
        }
    }
    QsLibCacheEntry* e = NULL;
    if (g_lib_cache_count < QS_LIB_CACHE_CAP) {
        e = &g_lib_cache[g_lib_cache_count++];
    } else {
        int victim = 0;
        uint64_t min_used = g_lib_cache[0].last_used;
        for (int i = 1; i < g_lib_cache_count; ++i) {
            if (g_lib_cache[i].last_used < min_used) {
                min_used = g_lib_cache[i].last_used;
                victim = i;
            }
        }
        old_lib = g_lib_cache[victim].lib;
        e = &g_lib_cache[victim];
    }
    memcpy(e->sha, src_sha, CC_SHA256_DIGEST_LENGTH);
    if (is_precompiled && pre_sha != NULL) {
        memcpy(e->pre_sha, pre_sha, CC_SHA256_DIGEST_LENGTH);
    } else {
        memset(e->pre_sha, 0, CC_SHA256_DIGEST_LENGTH);
    }
    e->pre_len = is_precompiled ? pre_len : 0;
    e->last_used = ++g_lib_cache_clock;
    e->lang_ver = lang_ver;
    e->math_mode = math_mode;
    e->is_precompiled = is_precompiled;
    e->dev = dev;
    e->lib = (void*)CFBridgingRetain(lib);
    pthread_mutex_unlock(&g_lib_cache_mu);
    if (old_lib != NULL) {
        @autoreleasepool {
            id<MTLLibrary> dropped = (id<MTLLibrary>)CFBridgingRelease(old_lib);
            (void)dropped;
        }
    }
}

QS_HIDDEN void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    int math_mode,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width) {
    if (dev == NULL || source == NULL || source_len == 0 || fn_name == NULL) {
        set_err("qs_pipeline_compile: invalid argument");
        return NULL;
    }
    static dispatch_once_t compile_log_once;
    static int g_compile_log_on = 0;
    dispatch_once(&compile_log_once, ^{
        const char* cl = getenv("QUICKSILVER_COMPILE_LOG");
        g_compile_log_on = (cl != NULL && cl[0] == '1') ? 1 : 0;
    });
    uint64_t t_compile_ns0 = g_compile_log_on ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        MTLLanguageVersion lang_ver = detect_metal_version();

        uint8_t src_sha[CC_SHA256_DIGEST_LENGTH];
        compute_bytes_sha256(source, source_len, src_sha);

        id<MTLLibrary> lib = nil;
        int loaded_from_precompiled = 0;
        uint64_t loaded_pre_len = 0;
        uint8_t loaded_pre_sha[CC_SHA256_DIGEST_LENGTH];
        memset(loaded_pre_sha, 0, sizeof(loaded_pre_sha));

        pthread_mutex_lock(&g_lib_cache_mu);
        for (int i = 0; i < g_lib_cache_count; ++i) {
            if (g_lib_cache[i].dev == dev &&
                g_lib_cache[i].lang_ver == (uint32_t)lang_ver &&
                g_lib_cache[i].math_mode == (int32_t)math_mode &&
                memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                g_lib_cache[i].last_used = ++g_lib_cache_clock;
                lib = (__bridge id<MTLLibrary>)g_lib_cache[i].lib;
                loaded_from_precompiled = g_lib_cache[i].is_precompiled ? 1 : 0;
                if (loaded_from_precompiled) {
                    loaded_pre_len = g_lib_cache[i].pre_len;
                    memcpy(loaded_pre_sha, g_lib_cache[i].pre_sha, CC_SHA256_DIGEST_LENGTH);
                }
                break;
            }
        }
        pthread_mutex_unlock(&g_lib_cache_mu);

        NSError* err = nil;
        if (lib == nil) {
            // Fast path: load AOT precompiled .metallib registered for (src_sha, lang_ver, math_mode)
            // BEFORE invoking runtime MSL Clang compilation (zero JIT on static shaders).
            if (resolve_precompiled_enabled()) {
                const void* pre_bytes = NULL;
                size_t pre_len = 0;
                uint8_t pre_sha[CC_SHA256_DIGEST_LENGTH];
                memset(pre_sha, 0, sizeof(pre_sha));
                uint32_t best_ver = 0;
                const uint32_t cur_lv = (uint32_t)lang_ver;
                pthread_mutex_lock(&g_precompiled_mu);
                for (int i = 0; i < g_precompiled_lib_count; ++i) {
                    if (g_precompiled_libs[i].math_mode != (int32_t)math_mode ||
                        memcmp(g_precompiled_libs[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) != 0) {
                        continue;
                    }
                    uint32_t elv = g_precompiled_libs[i].lang_ver;
                    if (elv == cur_lv) {
                        pre_bytes = g_precompiled_libs[i].bytes;
                        pre_len = g_precompiled_libs[i].len;
                        memcpy(pre_sha, g_precompiled_libs[i].metallib_sha, CC_SHA256_DIGEST_LENGTH);
                        break;
                    }
                    // Metal 3.x (e.g. 0x00030002) is forward-compatible on newer Metal runtimes
                    // (macOS 15/26/27) but must be rejected on older ones (e.g. macOS 14 / 3.1).
                    // Metal 4.x MPP shaders (>= 0x00040000) require an exact lang_ver match above.
                    if (elv < 0x00040000u && elv <= cur_lv && (pre_bytes == NULL || elv >= best_ver)) {
                        pre_bytes = g_precompiled_libs[i].bytes;
                        pre_len = g_precompiled_libs[i].len;
                        memcpy(pre_sha, g_precompiled_libs[i].metallib_sha, CC_SHA256_DIGEST_LENGTH);
                        best_ver = elv;
                    }
                }
                pthread_mutex_unlock(&g_precompiled_mu);
                if (pre_bytes != NULL && pre_len > 0) {
                    dispatch_data_t ddata = dispatch_data_create(
                        pre_bytes, pre_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                    if (ddata != nil) {
                        NSError* pre_err = nil;
                        lib = [d newLibraryWithData:ddata error:&pre_err];
                        if (lib != nil) {
                            loaded_from_precompiled = 1;
                            loaded_pre_len = (uint64_t)pre_len;
                            memcpy(loaded_pre_sha, pre_sha, CC_SHA256_DIGEST_LENGTH);
                        }
                    }
                }
            }

            if (lib == nil) {
                set_err(NULL);
                lib = compile_library_from_source(d, lang_ver, math_mode, source, source_len, &err);
                if (lib == nil) {
                    if (g_qs_err[0] == '\0' || err != nil) {
                        set_err_ns("MSL compile failed", err);
                    }
                    return NULL;
                }
            }
            lib_cache_put(
                dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib,
                (uint8_t)loaded_from_precompiled, loaded_pre_len, loaded_pre_sha, 0);
        }

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        if (ns_fn == nil) {
            set_err("qs_pipeline_compile: invalid UTF-8 function name");
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
        if (fn == nil && loaded_from_precompiled) {
            // Graceful degradation if a precompiled .metallib lacks a function gated on a newer
            // Metal version: recompile from source and replace the cache entry.
            err = nil;
            set_err(NULL);
            id<MTLLibrary> src_lib = compile_library_from_source(d, lang_ver, math_mode, source, source_len, &err);
            if (src_lib != nil) {
                lib = src_lib;
                loaded_from_precompiled = 0;
                loaded_pre_len = 0;
                memset(loaded_pre_sha, 0, sizeof(loaded_pre_sha));
                lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, 0, 0, NULL, 1);
                fn = [lib newFunctionWithName:ns_fn];
            } else {
                if (g_qs_err[0] == '\0' || err != nil) {
                    set_err_ns("MSL compile failed", err);
                }
                return NULL;
            }
        }
        if (fn == nil) {
            snprintf(g_qs_err, sizeof(g_qs_err), "MSL function '%s' not found in compiled library", fn_name);
            return NULL;
        }

        id<MTLComputePipelineState> pso = nil;
        NSString* cache_dir = resolve_pso_cache_dir();
        NSString* archive_path = nil;
        if (cache_dir != nil) {
            NSString* key = compute_pso_cache_key(
                d, lang_ver, math_mode,
                (uint8_t)(loaded_from_precompiled ? 1 : 0),
                loaded_pre_len, loaded_pre_sha,
                fn_name, source, source_len);
            archive_path = [cache_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.mtlbarchive", key]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:archive_path]) {
                MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                bdesc.url = [NSURL fileURLWithPath:archive_path];
                NSError* berr = nil;
                id<MTLBinaryArchive> bin = [d newBinaryArchiveWithDescriptor:bdesc error:&berr];
                if (bin != nil) {
                    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                    pdesc.label = ns_fn;
                    pdesc.computeFunction = fn;
                    pdesc.binaryArchives = @[bin];
                    NSError* hitErr = nil;
                    pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                           options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                        reflection:nil
                                                             error:&hitErr];
                } else {
                    // Self-heal corrupt or incompatible disk archive.
                    const char* ap = archive_path.UTF8String;
                    if (ap != NULL) {
                        unlink(ap);
                    }
                }
            }
        }

        if (pso == nil) {
            err = nil;
            MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
            pdesc.label = ns_fn;
            pdesc.computeFunction = fn;

            // Populate binary archive BEFORE building the PSO and attach it so Metal compiles once.
            id<MTLBinaryArchive> wbin = nil;
            if (cache_dir != nil && archive_path != nil) {
                NSFileManager* fm = [NSFileManager defaultManager];
                NSError* mkErr = nil;
                if ([fm createDirectoryAtPath:cache_dir withIntermediateDirectories:YES attributes:nil error:&mkErr]) {
                    MTLBinaryArchiveDescriptor* wdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                    NSError* werr = nil;
                    id<MTLBinaryArchive> candidate = [d newBinaryArchiveWithDescriptor:wdesc error:&werr];
                    if (candidate != nil && [candidate addComputePipelineFunctionsWithDescriptor:pdesc error:&werr]) {
                        wbin = candidate;
                        pdesc.binaryArchives = @[wbin];
                    }
                }
            }

            pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
            if (pso == nil && wbin != nil) {
                err = nil;
                wbin = nil;
                pdesc.binaryArchives = nil;
                pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
            }
            if (pso == nil) {
                set_err_ns("newComputePipelineStateWithDescriptor failed", err);
                return NULL;
            }
            // Best-effort atomic disk archive write (never fails pipeline creation in read-only sandboxes).
            if (wbin != nil && archive_path != nil) {
                uint64_t tid = 0;
                pthread_threadid_np(NULL, &tid);
                uint64_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1, memory_order_relaxed);
                NSString* tmp_path = [NSString stringWithFormat:@"%@.tmp.%d.%llu.%llu",
                                      archive_path, (int)getpid(),
                                      (unsigned long long)tid, (unsigned long long)seq];
                NSURL* tmp_url = [NSURL fileURLWithPath:tmp_path];
                NSError* serr = nil;
                const char* tmp_c = tmp_path.UTF8String;
                const char* dst_c = archive_path.UTF8String;
                if (tmp_c != NULL && dst_c != NULL) {
                    if ([wbin serializeToURL:tmp_url error:&serr]) {
                        if (rename(tmp_c, dst_c) != 0) {
                            unlink(tmp_c);
                        }
                    } else {
                        unlink(tmp_c);
                    }
                }
            }
        }
        if (out_max_tg_threads != NULL) {
            *out_max_tg_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        }
        if (out_simd_width != NULL) {
            *out_simd_width = (uint32_t)pso.threadExecutionWidth;
        }
        if (g_compile_log_on) {
            double ms = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_compile_ns0) / 1e6;
            if (ms >= 1.0) {
                fprintf(stderr, "[qs-compile] fn=%s pre=%d len=%zu ms=%.2f\n", fn_name, loaded_from_precompiled, source_len, ms);
            }
        }
        return (void*)CFBridgingRetain(pso);
    }
}

QS_HIDDEN void* qs_pipeline_compile_metallib(
    void* dev,
    const void* metallib_bytes,
    size_t metallib_len,
    const char* fn_name,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width) {
    if (dev == NULL || metallib_bytes == NULL || metallib_len == 0 || fn_name == NULL) {
        set_err("qs_pipeline_compile_metallib: invalid argument");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        dispatch_data_t ddata = dispatch_data_create(
            metallib_bytes, metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (ddata == nil) {
            set_err("qs_pipeline_compile_metallib: dispatch_data_create failed");
            return NULL;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [d newLibraryWithData:ddata error:&err];
        if (lib == nil) {
            set_err_ns("newLibraryWithData failed", err);
            return NULL;
        }
        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        if (ns_fn == nil) {
            set_err("qs_pipeline_compile_metallib: invalid UTF-8 function name");
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
        if (fn == nil) {
            snprintf(g_qs_err, sizeof(g_qs_err), "Metallib function '%s' not found", fn_name);
            return NULL;
        }
        MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
        pdesc.label = ns_fn;
        pdesc.computeFunction = fn;
        err = nil;
        id<MTLComputePipelineState> pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                                           options:MTLPipelineOptionNone
                                                                        reflection:nil
                                                                             error:&err];
        if (pso == nil) {
            set_err_ns("newComputePipelineStateWithDescriptor failed", err);
            return NULL;
        }
        if (out_max_tg_threads != NULL) {
            *out_max_tg_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        }
        if (out_simd_width != NULL) {
            *out_simd_width = (uint32_t)pso.threadExecutionWidth;
        }
        return (void*)CFBridgingRetain(pso);
    }
}

QS_HIDDEN void qs_pipeline_release(void* pso) {
    if (pso == NULL) return;
    @autoreleasepool {
        id<MTLComputePipelineState> p = (id<MTLComputePipelineState>)CFBridgingRelease(pso);
        (void)p;
    }
}

QS_HIDDEN void* qs_shared_event_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_shared_event_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLSharedEvent> ev = [d newSharedEvent];
        if (ev == nil) {
            set_err("newSharedEvent returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(ev);
    }
}

QS_HIDDEN void qs_shared_event_release(void* ev) {
    if (ev == NULL) return;
    @autoreleasepool {
        id<MTLSharedEvent> e = (id<MTLSharedEvent>)CFBridgingRelease(ev);
        (void)e;
    }
}

QS_HIDDEN uint64_t qs_shared_event_value(void* ev) {
    if (ev == NULL) return 0;
    __unsafe_unretained id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
    return e.signaledValue;
}

QS_HIDDEN void qs_shared_event_signal_cpu(void* ev, uint64_t value) {
    if (ev == NULL) return;
    __unsafe_unretained id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
    e.signaledValue = value;
}

static dispatch_queue_t g_event_notify_queue = nil;
static MTLSharedEventListener* g_event_notify_listener = nil;

static MTLSharedEventListener* get_event_notify_listener(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_event_notify_queue = dispatch_queue_create("ai.quicksilver.event_notify", DISPATCH_QUEUE_SERIAL);
        if (g_event_notify_queue != nil) {
            g_event_notify_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:g_event_notify_queue];
        }
    });
    return g_event_notify_listener;
}

QS_HIDDEN int qs_shared_event_notify(void* ev, uint64_t value, QsEventNotifyFn fn, void* ctx) {
    if (ev == NULL || fn == NULL) {
        set_err("qs_shared_event_notify: null argument");
        return -1;
    }
    @autoreleasepool {
        MTLSharedEventListener* listener = get_event_notify_listener();
        if (listener == nil) {
            set_err("qs_shared_event_notify: listener init failed");
            return -1;
        }
        id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
        [e notifyListener:listener
                  atValue:value
                    block:^(id<MTLSharedEvent> _Nonnull sharedEvent, uint64_t signaledValue) {
                        (void)sharedEvent;
                        (void)signaledValue;
                        @autoreleasepool {
                            fn(ctx);
                        }
                    }];
        return 0;
    }
}

QS_HIDDEN void* qs_cmdbuf_begin(void* queue, int unretained) {
    if (queue == NULL) {
        set_err("qs_cmdbuf_begin: null queue");
        return NULL;
    }
    QsQueueState* st = (QsQueueState*)queue;
    // Lock-free fast-path: attach any newly created primary residency sets before command buffer creation.
    if (!st->owns_rset && st->primary != NULL) {
        qs_queue_attach_new_sets(st);
    }
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLCommandBuffer> cb = unretained ? [q commandBufferWithUnretainedReferences] : [q commandBuffer];
        if (cb == nil) {
            set_err("commandBuffer allocation failed");
            return NULL;
        }
        return (void*)CFBridgingRetain(cb);
    }
}

QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_wait_shared_event: null argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeWaitForEvent:ev value:value];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_signal_shared_event: null argument");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeSignalEvent:ev value:value];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_blit_copy(
    void* cb,
    void* src_buf,
    size_t src_off,
    void* dst_buf,
    size_t dst_off,
    size_t len) {
    if (cb == NULL || src_buf == NULL || dst_buf == NULL) {
        set_err("qs_cmdbuf_blit_copy: null argument");
        return -1;
    }
    if (len == 0) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_buf;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_buf;
        size_t src_len = (size_t)[src length];
        size_t dst_len = (size_t)[dst length];
        if (src_off > src_len || len > src_len - src_off ||
            dst_off > dst_len || len > dst_len - dst_off) {
            set_err("qs_cmdbuf_blit_copy: out-of-bounds offset or length");
            return -1;
        }
        id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
        if (blit == nil) {
            set_err("qs_cmdbuf_blit_copy: blitCommandEncoder returned nil");
            return -1;
        }
        [blit copyFromBuffer:src
                sourceOffset:(NSUInteger)src_off
                    toBuffer:dst
           destinationOffset:(NSUInteger)dst_off
                        size:(NSUInteger)len];
        [blit endEncoding];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_blit_fill(
    void* cb,
    void* dst_buf,
    size_t dst_off,
    size_t len,
    uint8_t value) {
    if (cb == NULL || dst_buf == NULL) {
        set_err("qs_cmdbuf_blit_fill: null argument");
        return -1;
    }
    if (len == 0) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_buf;
        size_t dst_len = (size_t)[dst length];
        if (dst_off > dst_len || len > dst_len - dst_off) {
            set_err("qs_cmdbuf_blit_fill: out-of-bounds offset or length");
            return -1;
        }
        id<MTLBlitCommandEncoder> blit = [b blitCommandEncoder];
        if (blit == nil) {
            set_err("qs_cmdbuf_blit_fill: blitCommandEncoder returned nil");
            return -1;
        }
        [blit fillBuffer:dst range:NSMakeRange((NSUInteger)dst_off, (NSUInteger)len) value:value];
        [blit endEncoding];
        return 0;
    }
}

QS_HIDDEN void* qs_cmdbuf_begin_compute(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_begin_compute: null cb");
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [b computeCommandEncoder];
        if (enc == nil) {
            set_err("computeCommandEncoder returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(enc);
    }
}

QS_HIDDEN void* qs_cmdbuf_begin_compute_concurrent(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_begin_compute_concurrent: null cb");
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            set_err("computeCommandEncoderWithDispatchType:Concurrent returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(enc);
    }
}

QS_HIDDEN void qs_encoder_set_pso(void* enc, void* pso) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    [e setComputePipelineState:p];
}

QS_HIDDEN void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    [e setBuffer:b offset:(NSUInteger)offset atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_buffers(void* enc, void* const* bufs, const size_t* offsets, uint32_t start_index, uint32_t count) {
    _Static_assert(sizeof(NSUInteger) == sizeof(size_t), "NSUInteger and size_t must match");
    if (count == 0u || start_index >= 31u || count > 31u - start_index) return;
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLBuffer> __unsafe_unretained tmp[31];
    for (uint32_t i = 0u; i < count; ++i) {
        tmp[i] = (__bridge id<MTLBuffer>)bufs[i];
    }
    [e setBuffers:tmp
          offsets:(const NSUInteger*)offsets
        withRange:NSMakeRange((NSUInteger)start_index, (NSUInteger)count)];
}

QS_HIDDEN int qs_encoder_replay_batch(
    void* enc,
    const QsMetalReplayCmd* cmds,
    uint32_t n_cmds,
    const QsMetalReplayBind* binds,
    uint32_t n_binds,
    const uint8_t* bytes_pool,
    size_t bytes_pool_len,
    const QsMetalPatchTensor* patches,
    uint32_t n_patches,
    uint8_t barrier_mode) {
    _Static_assert(sizeof(NSUInteger) == sizeof(size_t), "NSUInteger and size_t must match");
    _Static_assert(sizeof(QsMetalReplayCmd) == 56, "QsMetalReplayCmd size must match Zig hal.ReplayCmd");
    _Static_assert(offsetof(QsMetalReplayCmd, pso) == 0, "ReplayCmd.pso offset");
    _Static_assert(offsetof(QsMetalReplayCmd, binding_start) == 8, "ReplayCmd.binding_start offset");
    _Static_assert(offsetof(QsMetalReplayCmd, binding_count) == 12, "ReplayCmd.binding_count offset");
    _Static_assert(offsetof(QsMetalReplayCmd, barrier_before) == 13, "ReplayCmd.barrier_before offset");
    _Static_assert(offsetof(QsMetalReplayCmd, use_threadgroups) == 14, "ReplayCmd.use_threadgroups offset");
    _Static_assert(offsetof(QsMetalReplayCmd, grid) == 16, "ReplayCmd.grid offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tg) == 28, "ReplayCmd.tg offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tgmem_len) == 40, "ReplayCmd.tgmem_len offset");
    _Static_assert(offsetof(QsMetalReplayCmd, tgmem_idx) == 48, "ReplayCmd.tgmem_idx offset");
    _Static_assert(sizeof(QsMetalReplayBind) == 24, "QsMetalReplayBind size must match Zig hal.ReplayBind");
    _Static_assert(offsetof(QsMetalReplayBind, mtl_buf) == 0, "ReplayBind.mtl_buf offset");
    _Static_assert(offsetof(QsMetalReplayBind, offset_or_len) == 8, "ReplayBind.offset_or_len offset");
    _Static_assert(offsetof(QsMetalReplayBind, bytes_pool_off) == 16, "ReplayBind.bytes_pool_off offset");
    _Static_assert(offsetof(QsMetalReplayBind, patch_id) == 20, "ReplayBind.patch_id offset");
    _Static_assert(offsetof(QsMetalReplayBind, slot) == 22, "ReplayBind.slot offset");
    _Static_assert(offsetof(QsMetalReplayBind, kind) == 23, "ReplayBind.kind offset");
    _Static_assert(sizeof(QsMetalPatchTensor) == 16, "QsMetalPatchTensor size must match Zig hal.ReplayPatchTensor");
    _Static_assert(offsetof(QsMetalPatchTensor, mtl_buf) == 0, "PatchTensor.mtl_buf offset");
    _Static_assert(offsetof(QsMetalPatchTensor, byte_offset) == 8, "PatchTensor.byte_offset offset");
    if (barrier_mode > 2u) {
        set_err("qs_encoder_replay_batch: invalid barrier_mode");
        return -3;
    }
    if (n_cmds == 0u) return 0;
    if (enc == NULL || cmds == NULL) {
        set_err("qs_encoder_replay_batch: null encoder or cmds");
        return -1;
    }
    if (n_binds > 0u && binds == NULL) {
        set_err("qs_encoder_replay_batch: null binds");
        return -1;
    }
    if (n_patches > 0u && patches == NULL) {
        set_err("qs_encoder_replay_batch: null patches");
        return -1;
    }

    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained Class cls = object_getClass(e);
    if (cls == Nil) {
        set_err("qs_encoder_replay_batch: encoder class lookup failed");
        return -1;
    }
    const void* cls_key = (__bridge const void*)cls;

    typedef void (*QsBarrierImp)(__unsafe_unretained id, SEL, MTLBarrierScope);
    typedef void (*QsSetPsoImp)(__unsafe_unretained id, SEL, __unsafe_unretained id);
    typedef void (*QsSetTgMemImp)(__unsafe_unretained id, SEL, NSUInteger, NSUInteger);
    typedef void (*QsSetBufImp)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, NSUInteger);
    typedef void (*QsSetBufsImp)(__unsafe_unretained id, SEL, const __unsafe_unretained id*, const NSUInteger*, NSRange);
    typedef void (*QsSetBytesImp)(__unsafe_unretained id, SEL, const void*, NSUInteger, NSUInteger);
    typedef void (*QsDispatchImp)(__unsafe_unretained id, SEL, MTLSize, MTLSize);

    const SEL sel_barrier = @selector(memoryBarrierWithScope:);
    const SEL sel_set_pso = @selector(setComputePipelineState:);
    const SEL sel_set_tgmem = @selector(setThreadgroupMemoryLength:atIndex:);
    const SEL sel_set_buf = @selector(setBuffer:offset:atIndex:);
    const SEL sel_set_bufs = @selector(setBuffers:offsets:withRange:);
    const SEL sel_set_bytes = @selector(setBytes:length:atIndex:);
    const SEL sel_disp_tg = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    const SEL sel_disp_th = @selector(dispatchThreads:threadsPerThreadgroup:);

    // Thread-local 1-entry IMP cache keyed on concrete encoder Class pointer (raw void*
    // for strict -fobjc-arc struct compatibility; zero locks/atomics; avoids 16 Obj-C
    // runtime method lookups per NativeGraph replay segment).
    typedef struct {
        const void* cls_key;
        QsBarrierImp fn_barrier;
        QsSetPsoImp fn_set_pso;
        QsSetTgMemImp fn_set_tgmem;
        QsSetBufImp fn_set_buf;
        QsSetBufsImp fn_set_bufs;
        QsSetBytesImp fn_set_bytes;
        QsDispatchImp fn_disp_tg;
        QsDispatchImp fn_disp_th;
    } QsReplayImpCache;
    static _Thread_local QsReplayImpCache tl_imp = {0};

    if (tl_imp.cls_key != cls_key) {
        Method m_barrier = class_getInstanceMethod(cls, sel_barrier);
        Method m_set_pso = class_getInstanceMethod(cls, sel_set_pso);
        Method m_set_tgmem = class_getInstanceMethod(cls, sel_set_tgmem);
        Method m_set_buf = class_getInstanceMethod(cls, sel_set_buf);
        Method m_set_bufs = class_getInstanceMethod(cls, sel_set_bufs);
        Method m_set_bytes = class_getInstanceMethod(cls, sel_set_bytes);
        Method m_disp_tg = class_getInstanceMethod(cls, sel_disp_tg);
        Method m_disp_th = class_getInstanceMethod(cls, sel_disp_th);

        if (m_barrier == NULL || m_set_pso == NULL || m_set_tgmem == NULL ||
            m_set_buf == NULL || m_set_bufs == NULL || m_set_bytes == NULL ||
            m_disp_tg == NULL || m_disp_th == NULL) {
            set_err("qs_encoder_replay_batch: encoder missing required Metal selector");
            return -1;
        }

        const QsBarrierImp lb = (QsBarrierImp)method_getImplementation(m_barrier);
        const QsSetPsoImp lp = (QsSetPsoImp)method_getImplementation(m_set_pso);
        const QsSetTgMemImp lt = (QsSetTgMemImp)method_getImplementation(m_set_tgmem);
        const QsSetBufImp lbuf = (QsSetBufImp)method_getImplementation(m_set_buf);
        const QsSetBufsImp lbufs = (QsSetBufsImp)method_getImplementation(m_set_bufs);
        const QsSetBytesImp lbytes = (QsSetBytesImp)method_getImplementation(m_set_bytes);
        const QsDispatchImp ldtg = (QsDispatchImp)method_getImplementation(m_disp_tg);
        const QsDispatchImp ldth = (QsDispatchImp)method_getImplementation(m_disp_th);

        if (lb == NULL || lp == NULL || lt == NULL || lbuf == NULL ||
            lbufs == NULL || lbytes == NULL || ldtg == NULL || ldth == NULL) {
            set_err("qs_encoder_replay_batch: encoder method IMP lookup failed");
            return -1;
        }

        tl_imp.cls_key = cls_key;
        tl_imp.fn_barrier = lb;
        tl_imp.fn_set_pso = lp;
        tl_imp.fn_set_tgmem = lt;
        tl_imp.fn_set_buf = lbuf;
        tl_imp.fn_set_bufs = lbufs;
        tl_imp.fn_set_bytes = lbytes;
        tl_imp.fn_disp_tg = ldtg;
        tl_imp.fn_disp_th = ldth;
    }

    const QsBarrierImp fn_barrier = tl_imp.fn_barrier;
    const QsSetPsoImp fn_set_pso = tl_imp.fn_set_pso;
    const QsSetTgMemImp fn_set_tgmem = tl_imp.fn_set_tgmem;
    const QsSetBufImp fn_set_buf = tl_imp.fn_set_buf;
    const QsSetBufsImp fn_set_bufs = tl_imp.fn_set_bufs;
    const QsSetBytesImp fn_set_bytes = tl_imp.fn_set_bytes;
    const QsDispatchImp fn_disp_tg = tl_imp.fn_disp_tg;
    const QsDispatchImp fn_disp_th = tl_imp.fn_disp_th;

    void* last_pso = NULL;
    __unsafe_unretained id run_bufs[31];
    NSUInteger run_offs[31];

    for (uint32_t ci = 0u; ci < n_cmds; ++ci) {
        const QsMetalReplayCmd* cmd = &cmds[ci];
        if (cmd->pso == NULL) {
            set_err("qs_encoder_replay_batch: null pso in command");
            return -1;
        }
        if (cmd->grid[0] == 0u || cmd->grid[1] == 0u || cmd->grid[2] == 0u ||
            cmd->tg[0] == 0u || cmd->tg[1] == 0u || cmd->tg[2] == 0u) {
            set_err("qs_encoder_replay_batch: zero grid or threadgroup dimension");
            return -3;
        }

        int do_barrier = 0;
        if (barrier_mode == 0u) {
            do_barrier = (cmd->barrier_before != 0u);
        } else if (barrier_mode == 2u) {
            do_barrier = (ci > 0u);
        }
        if (do_barrier) {
            fn_barrier(e, sel_barrier, MTLBarrierScopeBuffers);
        }

        if (last_pso != cmd->pso) {
            __unsafe_unretained id p = (__bridge id)cmd->pso;
            fn_set_pso(e, sel_set_pso, p);
            last_pso = cmd->pso;
        }

        if (cmd->tgmem_len > 0u) {
            fn_set_tgmem(e, sel_set_tgmem, (NSUInteger)cmd->tgmem_len, (NSUInteger)cmd->tgmem_idx);
        }

        const uint64_t b_start = (uint64_t)cmd->binding_start;
        const uint64_t b_end = b_start + (uint64_t)cmd->binding_count;
        if (b_end > (uint64_t)n_binds) {
            set_err("qs_encoder_replay_batch: binding range out of bounds");
            return -3;
        }

        uint32_t run_start = 0u;
        uint32_t run_len = 0u;

        for (uint64_t bi = b_start; bi < b_end; ++bi) {
            const QsMetalReplayBind* b = &binds[bi];
            if (b->slot >= 31u) {
                set_err("qs_encoder_replay_batch: buffer slot >= 31");
                return -2;
            }

            void* resolved_buf = NULL;
            size_t resolved_off = 0u;

            if (b->kind == 0u) {
                if (b->mtl_buf == NULL) {
                    set_err("qs_encoder_replay_batch: null buffer binding");
                    return -3;
                }
                resolved_buf = b->mtl_buf;
                resolved_off = b->offset_or_len;
            } else if (b->kind == 1u) {
                if (run_len == 1u) {
                    fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
                    run_len = 0u;
                } else if (run_len > 1u) {
                    fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
                    run_len = 0u;
                }
                const size_t len = b->offset_or_len;
                const size_t off = (size_t)b->bytes_pool_off;
                if (bytes_pool == NULL || len == 0u || len > 4096u || off > bytes_pool_len || len > bytes_pool_len - off) {
                    set_err("qs_encoder_replay_batch: invalid inline bytes binding");
                    return -3;
                }
                fn_set_bytes(e, sel_set_bytes, bytes_pool + off, (NSUInteger)len, (NSUInteger)b->slot);
                continue;
            } else if (b->kind == 2u) {
                if ((uint32_t)b->patch_id >= n_patches) {
                    set_err("qs_encoder_replay_batch: patch_id out of range");
                    return -3;
                }
                const QsMetalPatchTensor* pt = &patches[b->patch_id];
                if (pt->mtl_buf == NULL) {
                    set_err("qs_encoder_replay_batch: null patch tensor buffer");
                    return -3;
                }
                if (b->offset_or_len > SIZE_MAX - pt->byte_offset) {
                    set_err("qs_encoder_replay_batch: patch tensor byte offset overflow");
                    return -3;
                }
                resolved_buf = pt->mtl_buf;
                resolved_off = pt->byte_offset + b->offset_or_len;
            } else {
                set_err("qs_encoder_replay_batch: unknown binding kind");
                return -3;
            }

            if (run_len > 0u && (uint32_t)b->slot == run_start + run_len && run_len < 31u) {
                run_bufs[run_len] = (__bridge id)resolved_buf;
                run_offs[run_len] = (NSUInteger)resolved_off;
                run_len += 1u;
            } else {
                if (run_len == 1u) {
                    fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
                } else if (run_len > 1u) {
                    fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
                }
                run_start = (uint32_t)b->slot;
                run_bufs[0] = (__bridge id)resolved_buf;
                run_offs[0] = (NSUInteger)resolved_off;
                run_len = 1u;
            }
        }

        if (run_len == 1u) {
            fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
        } else if (run_len > 1u) {
            fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
        }

        const MTLSize grid_sz = MTLSizeMake((NSUInteger)cmd->grid[0], (NSUInteger)cmd->grid[1], (NSUInteger)cmd->grid[2]);
        const MTLSize tg_sz = MTLSizeMake((NSUInteger)cmd->tg[0], (NSUInteger)cmd->tg[1], (NSUInteger)cmd->tg[2]);
        if (cmd->use_threadgroups != 0u) {
            fn_disp_tg(e, sel_disp_tg, grid_sz, tg_sz);
        } else {
            fn_disp_th(e, sel_disp_th, grid_sz, tg_sz);
        }
    }
    return 0;
}

QS_HIDDEN void qs_encoder_set_bytes(void* enc, const void* bytes, size_t length, uint32_t index) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setBytes:bytes length:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_barrier_buffers(void* enc) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

QS_HIDDEN void* qs_fence_create(void* dev) {
    if (dev == NULL) {
        set_err("qs_fence_create: null device");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLFence> f = [d newFence];
        if (f == nil) {
            set_err("qs_fence_create: newFence returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(f);
    }
}

QS_HIDDEN void qs_fence_release(void* fence) {
    if (fence == NULL) return;
    @autoreleasepool {
        id<MTLFence> f = (id<MTLFence>)CFBridgingRelease(fence);
        (void)f;
    }
}

QS_HIDDEN void qs_encoder_wait_fence(void* enc, void* fence) {
    if (enc == NULL || fence == NULL) return;
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e waitForFence:f];
}

QS_HIDDEN void qs_encoder_update_fence(void* enc, void* fence) {
    if (enc == NULL || fence == NULL) return;
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e updateFence:f];
}

QS_HIDDEN void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

QS_HIDDEN void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    uint32_t cx = tx < gx ? tx : gx;
    uint32_t cy = ty < gy ? ty : gy;
    uint32_t cz = tz < gz ? tz : gz;
    if (cx > 0 && cy > 0 && cz > 0 &&
        (gx % cx) == 0 && (gy % cy) == 0 && (gz % cz) == 0) {
        [e dispatchThreadgroups:MTLSizeMake(gx / cx, gy / cy, gz / cz)
          threadsPerThreadgroup:MTLSizeMake(cx, cy, cz)];
        return;
    }
    [e dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(cx, cy, cz)];
}

QS_HIDDEN void qs_encoder_end(void* enc) {
    if (enc == NULL) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (id<MTLComputeCommandEncoder>)CFBridgingRelease(enc);
        [e endEncoding];
    }
}

QS_HIDDEN int qs_cmdbuf_commit(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_commit: null cb");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cb;
        [b commit];
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (out_gpu_start_s != NULL) *out_gpu_start_s = 0.0;
    if (out_gpu_end_s != NULL) *out_gpu_end_s = 0.0;
    if (cb == NULL) {
        set_err("qs_cmdbuf_wait: null cb");
        return -1;
    }
    static dispatch_once_t spin_once;
    static int g_spin_on = 1;
    dispatch_once(&spin_once, ^{
        const char* sv = getenv("QUICKSILVER_SPIN_WAIT");
        g_spin_on = (sv != NULL && strcmp(sv, "0") == 0) ? 0 : 1;
    });
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(cb);
        if (g_spin_on) {
            // Keep the calling P-core awake during synchronous GPU waits so macOS does not
            // downclock the M5 Ultra memory fabric mid-prefill (~320 ms penalty on 18K prompts)
            // and avoid ~80-150 us kernel thread-wakeup latency per decode round. Capped at 2 s
            // before falling through to blocking waitUntilCompleted.
            uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            MTLCommandBufferStatus st = b.status;
            while (st >= MTLCommandBufferStatusEnqueued && st < MTLCommandBufferStatusCompleted) {
                for (int i = 0; i < 64; ++i) {
#if defined(__aarch64__) || defined(__arm64__)
                    __asm__ __volatile__("yield");
#else
                    __asm__ __volatile__("pause");
#endif
                }
                if ((clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) >= 2000000000ULL) {
                    break;
                }
                st = b.status;
            }
        }
        [b waitUntilCompleted];
        if (out_gpu_start_s != NULL) *out_gpu_start_s = b.GPUStartTime;
        if (out_gpu_end_s != NULL) *out_gpu_end_s = b.GPUEndTime;
        if (b.status != MTLCommandBufferStatusCompleted) {
            set_err_ns("Metal command buffer failed", b.error);
            return -1;
        }
        return 0;
    }
}

QS_HIDDEN int qs_cmdbuf_commit_and_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (qs_cmdbuf_commit(cb) != 0) {
        qs_cmdbuf_release(cb);
        return -1;
    }
    return qs_cmdbuf_wait(cb, out_gpu_start_s, out_gpu_end_s);
}

QS_HIDDEN void qs_cmdbuf_release(void* cb) {
    if (cb == NULL) return;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(cb);
        (void)b;
    }
}
