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
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>

#include "qs_metal.h"

#include <stdio.h>
#include <string.h>

static _Thread_local char g_qs_err[1024];

static void set_err(const char* msg) {
    if (msg == NULL) {
        g_qs_err[0] = '\0';
        return;
    }
    snprintf(g_qs_err, sizeof(g_qs_err), "%s", msg);
}

static void set_err_ns(const char* prefix, NSError* err) {
    if (err != nil && err.localizedDescription != nil) {
        snprintf(g_qs_err, sizeof(g_qs_err), "%s: %s", prefix, err.localizedDescription.UTF8String);
    } else {
        snprintf(g_qs_err, sizeof(g_qs_err), "%s", prefix);
    }
}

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
        const char* nm = d.name ? d.name.UTF8String : "Apple GPU";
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

// Single-owner refcounted residency-set wrapper (#392 R01, #481).
// Primary and secondary queues sharing one MTLResidencySet hold a ref to the exact
// same QsResidencyState (one mutex, one _Atomic dirty flag, one timer).
// Teardown runs only when the final queue and all in-flight CBs release their refs.
typedef struct QsResidencyState {
    void* rset;               // retained id<MTLResidencySet> (macOS 15+)
    void* refresh_queue;      // retained dispatch_queue_t
    void* refresh_timer;      // retained dispatch_source_t
    pthread_mutex_t mu;
    _Atomic int dirty;
    _Atomic int stop_refresh;
    _Atomic uint32_t refs;
#ifdef QS_ENABLE_TEST_PROBES
    _Atomic uint64_t commit_count;
    _Atomic uint64_t timer_fires;
#endif
} QsResidencyState;

// 0 = unset (acts as off), 1 = off, 2 = on. Plain write-once per OS image (single-process rule).
static int g_eager_v2_state = 0;

static inline int qs_eager_v2_enabled(void) {
    return g_eager_v2_state == 2;
}

// Latches g_eager_v2_state once per image. Returns 0 on first latch or matching
// repeat, -1 if already latched to the opposite value (fails closed).
QS_HIDDEN int qs_metal_latch_eager_v2(int enabled) {
    int desired = enabled ? 2 : 1;
    if (g_eager_v2_state == 0) {
        g_eager_v2_state = desired;
        return 0;
    }
    return (g_eager_v2_state == desired) ? 0 : -1;
}

#ifdef QS_ENABLE_TEST_PROBES
static _Atomic long g_residency_refresh_ms_override = -1;
static _Atomic uint64_t g_eager_imp_hits = 0;

QS_HIDDEN void qs_metal_set_residency_refresh_ms_override(long ms) {
    atomic_store_explicit(&g_residency_refresh_ms_override, ms, memory_order_release);
}

QS_HIDDEN void qs_metal_reset_eager_imp_hits(void) {
    atomic_store_explicit(&g_eager_imp_hits, 0ULL, memory_order_release);
}

QS_HIDDEN uint64_t qs_metal_eager_imp_hits(void) {
    return atomic_load_explicit(&g_eager_imp_hits, memory_order_acquire);
}
#endif

typedef struct QsQueueState {
    void* queue;              // retained id<MTLCommandQueue>
    QsResidencyState* rs;     // retained refcounted residency owner (NULL if disabled/pre-macOS 15)
} QsQueueState;

static void qs_residency_release(QsResidencyState* rs) {
    if (rs == NULL) return;
    if (atomic_fetch_sub_explicit(&rs->refs, 1u, memory_order_acq_rel) != 1u) {
        return;
    }
    pthread_mutex_lock(&rs->mu);
    atomic_store_explicit(&rs->stop_refresh, 1, memory_order_release);
    pthread_mutex_unlock(&rs->mu);
    @autoreleasepool {
        if (rs->refresh_timer != NULL) {
            dispatch_source_t timer = (dispatch_source_t)CFBridgingRelease(rs->refresh_timer);
            rs->refresh_timer = NULL;
            dispatch_source_cancel(timer);
            if (rs->refresh_queue != NULL) {
                dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(rs->refresh_queue);
                rs->refresh_queue = NULL;
                dispatch_sync(rq, ^{});
                (void)rq;
            }
            (void)timer;
        } else if (rs->refresh_queue != NULL) {
            dispatch_queue_t rq = (dispatch_queue_t)CFBridgingRelease(rs->refresh_queue);
            rs->refresh_queue = NULL;
            (void)rq;
        }
        if (rs->rset != NULL) {
            if (@available(macOS 15, *)) {
                id<MTLResidencySet> r = (id<MTLResidencySet>)CFBridgingRelease(rs->rset);
                rs->rset = NULL;
                [r endResidency];
            }
        }
    }
    pthread_mutex_destroy(&rs->mu);
    free(rs);
}

static long resolve_residency_refresh_ms(void) {
#ifdef QS_ENABLE_TEST_PROBES
    long ov = atomic_load_explicit(&g_residency_refresh_ms_override, memory_order_acquire);
    if (ov >= 0) {
        return ov > 86400000L ? 86400000L : ov;
    }
#endif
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
        st->queue = (void*)CFBridgingRetain(q);
        st->rs = NULL;
        // Default ON (opt-out via QUICKSILVER_RESIDENCY_SET=0). On macOS 15+/26, IOGPU
        // expires an MTLResidencySet's standing request after ~2 s of GPU idle, causing
        // a 330-650 ms kernel re-wire stall on the next 18K prefill. Mirror MLX's 1000 ms
        // periodic `[rs requestResidency]` renewal so wired weights stay resident across
        // idle gaps (configurable via QUICKSILVER_RESIDENCY_REFRESH_MS; 0 disables).
        const char* rset_env = getenv("QUICKSILVER_RESIDENCY_SET");
        int rset_enabled = (rset_env != NULL && strcmp(rset_env, "0") == 0) ? 0 : 1;
        if (rset_enabled) {
            if (@available(macOS 15, *)) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = 4096;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [d newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset != nil) {
                    QsResidencyState* rs = (QsResidencyState*)calloc(1, sizeof(QsResidencyState));
                    if (rs != NULL) {
                        pthread_mutex_init(&rs->mu, NULL);
                        atomic_init(&rs->dirty, 0);
                        atomic_init(&rs->stop_refresh, 0);
                        atomic_init(&rs->refs, 1u);
#ifdef QS_ENABLE_TEST_PROBES
                        atomic_init(&rs->commit_count, 0ULL);
                        atomic_init(&rs->timer_fires, 0ULL);
#endif
                        [rset requestResidency];
                        [q addResidencySet:rset];
                        rs->rset = (void*)CFBridgingRetain(rset);
                        long refresh_ms = resolve_residency_refresh_ms();
                        if (refresh_ms > 0) {
                            dispatch_queue_t rq = dispatch_queue_create("ai.quicksilver.residency_refresh", DISPATCH_QUEUE_SERIAL);
                            dispatch_source_t timer = (rq != nil) ? dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, rq) : nil;
                            if (timer != nil) {
                                uint64_t interval_ns = (uint64_t)refresh_ms * NSEC_PER_MSEC;
                                uint64_t leeway_ns = interval_ns < (50ULL * NSEC_PER_MSEC) ? (interval_ns / 2ULL) : (50ULL * NSEC_PER_MSEC);
                                dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)interval_ns), interval_ns, leeway_ns);
                                dispatch_source_set_event_handler(timer, ^{
                                    // Non-blocking trylock: periodic renewal is an idle-gap optimization only.
                                    // The timer NEVER commits and NEVER clears `dirty`; `qs_residency_commit_if_dirty`
                                    // is the sole committer of `MTLResidencySet` state.
                                    if (pthread_mutex_trylock(&rs->mu) != 0) return;
                                    if (!atomic_load_explicit(&rs->stop_refresh, memory_order_acquire) && rs->rset != NULL) {
                                        if (@available(macOS 15, *)) {
                                            @autoreleasepool {
                                                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                                                [r requestResidency];
#ifdef QS_ENABLE_TEST_PROBES
                                                atomic_fetch_add_explicit(&rs->timer_fires, 1ULL, memory_order_relaxed);
#endif
                                            }
                                        }
                                    }
                                    pthread_mutex_unlock(&rs->mu);
                                });
                                rs->refresh_queue = (void*)CFBridgingRetain(rq);
                                rs->refresh_timer = (void*)CFBridgingRetain(timer);
                                dispatch_resume(timer);
                            }
                        }
                        st->rs = rs;
                    }
                }
            }
        }
        return (void*)st;
    }
}

// Caller contract: `primary_queue` must remain live (not concurrently released) for the
// duration of this call; after return, either queue may be released in any order.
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
        st->queue = (void*)CFBridgingRetain(q);
        st->rs = NULL;
        if (primary_queue != NULL) {
            if (@available(macOS 15, *)) {
                QsQueueState* pst = (QsQueueState*)primary_queue;
                if (pst->rs != NULL) {
                    QsResidencyState* rs = pst->rs;
                    pthread_mutex_lock(&rs->mu);
                    if (rs->rset != NULL) {
                        id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                        [q addResidencySet:r];
                        atomic_fetch_add_explicit(&rs->refs, 1u, memory_order_acq_rel);
                        st->rs = rs;
                    }
                    pthread_mutex_unlock(&rs->mu);
                }
            }
        }
        return (void*)st;
    }
}

// Stores `dirty = 1` BEFORE `addAllocation:` under `rs->mu` so a concurrent lock-free
// `dirty == 0` check in `qs_residency_commit_if_dirty` cannot miss an in-progress mutation.
// Skips `@autoreleasepool` only when `QS_EAGER_V2=1` (matching `origin/main` when off).
QS_HIDDEN void qs_queue_make_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    if (rs == NULL || rs->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        atomic_store_explicit(&rs->dirty, 1, memory_order_release);
        if (qs_eager_v2_enabled()) {
            id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
            [r addAllocation:alloc];
        } else {
            @autoreleasepool {
                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
                [r addAllocation:alloc];
            }
        }
        pthread_mutex_unlock(&rs->mu);
    }
}

QS_HIDDEN void qs_queue_evict_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    if (rs == NULL || rs->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        atomic_store_explicit(&rs->dirty, 1, memory_order_release);
        if (qs_eager_v2_enabled()) {
            id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
            id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
            [r removeAllocation:alloc];
        } else {
            @autoreleasepool {
                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
                [r removeAllocation:alloc];
            }
        }
        pthread_mutex_unlock(&rs->mu);
    }
}

// Lock-free fast path when clean (`dirty == 0`). When dirty, commits synchronously under
// `rs->mu` so every committed CB sees all resident buffers regardless of timer trylock skips.
static inline void qs_residency_retain(QsResidencyState* rs) {
    if (rs == NULL) return;
    atomic_fetch_add_explicit(&rs->refs, 1u, memory_order_acq_rel);
}

static void qs_residency_commit_if_dirty(QsResidencyState* rs) {
    if (rs == NULL || rs->rset == NULL) return;
    if (atomic_load_explicit(&rs->dirty, memory_order_acquire) == 0) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        if (atomic_load_explicit(&rs->dirty, memory_order_relaxed) && rs->rset != NULL) {
            if (qs_eager_v2_enabled()) {
                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                [r commit];
                [r requestResidency];
            } else {
                @autoreleasepool {
                    id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                    [r commit];
                    [r requestResidency];
                }
            }
#ifdef QS_ENABLE_TEST_PROBES
            atomic_fetch_add_explicit(&rs->commit_count, 1ULL, memory_order_relaxed);
#endif
            atomic_store_explicit(&rs->dirty, 0, memory_order_release);
        }
        pthread_mutex_unlock(&rs->mu);
    }
}

QS_HIDDEN void qs_queue_commit_residency(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    qs_residency_commit_if_dirty(st->rs);
}

#ifdef QS_ENABLE_TEST_PROBES
QS_HIDDEN int qs_queue_residency_stats(
    void* queue,
    uint32_t* out_refs,
    uint64_t* out_commits,
    uint64_t* out_timer_fires,
    int* out_dirty) {
    if (queue == NULL) return -1;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    if (rs == NULL) return -1;
    if (out_refs != NULL) *out_refs = atomic_load_explicit(&rs->refs, memory_order_acquire);
    if (out_commits != NULL) *out_commits = atomic_load_explicit(&rs->commit_count, memory_order_acquire);
    if (out_timer_fires != NULL) *out_timer_fires = atomic_load_explicit(&rs->timer_fires, memory_order_acquire);
    if (out_dirty != NULL) *out_dirty = atomic_load_explicit(&rs->dirty, memory_order_acquire);
    return 0;
}
#endif

typedef struct {
    void* cb;              // CFBridgingRetain(id<MTLCommandBuffer>)
    QsResidencyState* rs;  // retained reference; released only after GPU drain
} QsCmdBufState;

QS_HIDDEN void qs_queue_release(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    st->rs = NULL;
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)CFBridgingRelease(st->queue);
        if (rs != NULL && rs->rset != NULL) {
            if (@available(macOS 15, *)) {
                pthread_mutex_lock(&rs->mu);
                if (rs->rset != NULL) {
                    id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                    [q removeResidencySet:r];
                }
                pthread_mutex_unlock(&rs->mu);
            }
        }
        (void)q;
    }
    qs_residency_release(rs);
    free(st);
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
    if (length == 0) length = QS_METAL_MIN_BUFFER_LEN;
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
    if (qs_eager_v2_enabled()) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return (void*)CFBridgingRetain(b);
    }
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return (void*)CFBridgingRetain(b);
    }
}

QS_HIDDEN void qs_buffer_purge(void* buf) {
    if (buf == NULL) return;
    if (qs_eager_v2_enabled()) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        [b setPurgeableState:MTLPurgeableStateEmpty];
        return;
    }
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        [b setPurgeableState:MTLPurgeableStateEmpty];
    }
}

QS_HIDDEN void qs_buffer_release(void* buf) {
    if (buf == NULL) return;
    if (qs_eager_v2_enabled()) {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf);
        (void)b;
        return;
    }
    @autoreleasepool {
        id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf);
        (void)b;
    }
}

QS_HIDDEN void* qs_buffer_contents(void* buf) {
    if (buf == NULL) return NULL;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return [b contents];
}

QS_HIDDEN size_t qs_buffer_length(void* buf) {
    if (buf == NULL) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (size_t)[b length];
}

static NSString* resolve_pso_cache_dir(void) {
    // Disk MTLBinaryArchive PSO caching is opt-in (QUICKSILVER_PSO_CACHE=1):
    // AOT precompiled .metallib archives are embedded for static shaders, macOS
    // already caches compiled PSOs, and runtime MSL front-end (`newLibraryWithSource`)
    // dominates cold custom-kernel launch (verified neutral on Apple10/M5 Ultra).
    const char* enable = getenv("QUICKSILVER_PSO_CACHE");
    if (enable == NULL || strcmp(enable, "1") != 0) return nil;
    const char* custom = getenv("QUICKSILVER_PSO_CACHE_DIR");
    if (custom != NULL && custom[0] != '\0') {
        return [NSString stringWithUTF8String:custom];
    }
    const char* home = getenv("HOME");
    if (home == NULL || home[0] == '\0') return nil;
    return [NSString stringWithFormat:@"%s/.cache/quicksilver/pso", home];
}

static NSString* compute_pso_cache_key(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    int math_mode,
    uint8_t is_precompiled,
    const char* fn_name,
    const char* source,
    size_t source_len) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const char* dev_nm = d.name ? d.name.UTF8String : "AppleGPU";
    CC_SHA256_Update(&ctx, dev_nm, (CC_LONG)strlen(dev_nm));
    uint32_t lv = (uint32_t)lang_ver;
    int32_t mm = (int32_t)math_mode;
    CC_SHA256_Update(&ctx, &lv, sizeof(lv));
    CC_SHA256_Update(&ctx, &mm, sizeof(mm));
    CC_SHA256_Update(&ctx, &is_precompiled, sizeof(is_precompiled));
    CC_SHA256_Update(&ctx, fn_name, (CC_LONG)strlen(fn_name));
    CC_SHA256_Update(&ctx, "\0", 1);
    const uint8_t* p = (const uint8_t*)source;
    size_t rem = source_len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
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
    uint32_t lang_ver; // 0 = language-version agnostic (Metal 3.2), else exact MTLLanguageVersion required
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
    pthread_mutex_lock(&g_precompiled_mu);
    for (int i = 0; i < g_precompiled_lib_count; ++i) {
        if (g_precompiled_libs[i].lang_ver == lang_ver &&
            g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
            memcmp(g_precompiled_libs[i].sha, source_sha256, CC_SHA256_DIGEST_LENGTH) == 0) {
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
            opts.mathMode = MTLMathModeSafe;
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1 };
        } else if (math_mode == QS_MATH_MLX_SAFE) {
            opts.mathMode = MTLMathModeSafe;
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1, @"QS_FP_CONTRACT_ON": @1 };
        } else if (math_mode == QS_MATH_RELAXED) {
            opts.mathMode = MTLMathModeRelaxed;
        } else {
            opts.mathMode = MTLMathModeFast;
            opts.preprocessorMacros = @{ @"QS_FAST_MATH": @1 };
        }
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = (math_mode == QS_MATH_FAST) ? YES : NO;
#pragma clang diagnostic pop
        if (math_mode == QS_MATH_PRECISE) {
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1 };
        } else if (math_mode == QS_MATH_MLX_SAFE) {
            opts.preprocessorMacros = @{ @"QS_REQUIRE_PRECISE": @1, @"QS_FP_CONTRACT_ON": @1 };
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
    int replace_existing) {
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].dev == dev &&
            g_lib_cache[i].lang_ver == lang_ver &&
            g_lib_cache[i].math_mode == math_mode &&
            memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
            if (replace_existing) {
                id<MTLLibrary> old_lib = (id<MTLLibrary>)CFBridgingRelease(g_lib_cache[i].lib);
                (void)old_lib;
                g_lib_cache[i].lib = (void*)CFBridgingRetain(lib);
                g_lib_cache[i].is_precompiled = is_precompiled;
            }
            pthread_mutex_unlock(&g_lib_cache_mu);
            return;
        }
    }
    if (g_lib_cache_count < QS_LIB_CACHE_CAP) {
        QsLibCacheEntry* e = &g_lib_cache[g_lib_cache_count++];
        memcpy(e->sha, src_sha, CC_SHA256_DIGEST_LENGTH);
        e->lang_ver = lang_ver;
        e->math_mode = math_mode;
        e->is_precompiled = is_precompiled;
        e->dev = dev;
        e->lib = (void*)CFBridgingRetain(lib);
    }
    pthread_mutex_unlock(&g_lib_cache_mu);
}

static void compute_source_sha256(const char* source, size_t source_len, uint8_t out_digest[CC_SHA256_DIGEST_LENGTH]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* p = (const uint8_t*)source;
    size_t rem = source_len;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        rem -= (size_t)chunk;
    }
    CC_SHA256_Final(out_digest, &ctx);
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
        compute_source_sha256(source, source_len, src_sha);

        id<MTLLibrary> lib = nil;
        int loaded_from_precompiled = 0;
        pthread_mutex_lock(&g_lib_cache_mu);
        for (int i = 0; i < g_lib_cache_count; ++i) {
            if (g_lib_cache[i].dev == dev &&
                g_lib_cache[i].lang_ver == (uint32_t)lang_ver &&
                g_lib_cache[i].math_mode == (int32_t)math_mode &&
                memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                lib = (__bridge id<MTLLibrary>)g_lib_cache[i].lib;
                loaded_from_precompiled = g_lib_cache[i].is_precompiled ? 1 : 0;
                break;
            }
        }
        pthread_mutex_unlock(&g_lib_cache_mu);

        NSError* err = nil;
        if (lib == nil) {
            // Fast path: load AOT precompiled .metallib registered for (src_sha, math_mode)
            // BEFORE invoking runtime MSL Clang compilation (zero JIT on static shaders).
            const char* pre_env = getenv("QUICKSILVER_PRECOMPILED");
            int allow_precompiled = !(pre_env != NULL && strcmp(pre_env, "0") == 0);
            if (allow_precompiled) {
                const void* pre_bytes = NULL;
                size_t pre_len = 0;
                pthread_mutex_lock(&g_precompiled_mu);
                for (int i = 0; i < g_precompiled_lib_count; ++i) {
                    if ((g_precompiled_libs[i].lang_ver == 0u ||
                         g_precompiled_libs[i].lang_ver == (uint32_t)lang_ver) &&
                        g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
                        memcmp(g_precompiled_libs[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                        pre_bytes = g_precompiled_libs[i].bytes;
                        pre_len = g_precompiled_libs[i].len;
                        break;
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
            lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, (uint8_t)loaded_from_precompiled, 0);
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
                lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, 0, 1);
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
                d, lang_ver, math_mode, (uint8_t)(loaded_from_precompiled ? 1 : 0), fn_name, source, source_len);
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
                }
            }
        }

        if (pso == nil) {
            err = nil;
            MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
            pdesc.label = ns_fn;
            pdesc.computeFunction = fn;
            pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
            if (pso == nil) {
                set_err_ns("newComputePipelineStateWithDescriptor failed", err);
                return NULL;
            }
            // Best-effort atomic disk archive write (never fails pipeline creation in read-only sandboxes).
            if (cache_dir != nil && archive_path != nil) {
                NSFileManager* fm = [NSFileManager defaultManager];
                NSError* mkErr = nil;
                if ([fm createDirectoryAtPath:cache_dir withIntermediateDirectories:YES attributes:nil error:&mkErr]) {
                    MTLBinaryArchiveDescriptor* wdesc = [[MTLBinaryArchiveDescriptor alloc] init];
                    NSError* werr = nil;
                    id<MTLBinaryArchive> wbin = [d newBinaryArchiveWithDescriptor:wdesc error:&werr];
                    if (wbin != nil && [wbin addComputePipelineFunctionsWithDescriptor:pdesc error:&werr]) {
                        NSString* tmp_path = [NSString stringWithFormat:@"%@.tmp.%d.%p", archive_path, (int)getpid(), (void*)pso];
                        NSURL* tmp_url = [NSURL fileURLWithPath:tmp_path];
                        if ([wbin serializeToURL:tmp_url error:&werr]) {
                            if (rename(tmp_path.UTF8String, archive_path.UTF8String) != 0) {
                                unlink(tmp_path.UTF8String);
                            }
                        } else {
                            unlink(tmp_path.UTF8String);
                        }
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
    id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
    return e.signaledValue;
}

QS_HIDDEN void qs_shared_event_signal_cpu(void* ev, uint64_t value) {
    if (ev == NULL) return;
    id<MTLSharedEvent> e = (__bridge id<MTLSharedEvent>)ev;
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
    QsCmdBufState* cs = (QsCmdBufState*)malloc(sizeof(QsCmdBufState));
    if (cs == NULL) {
        set_err("qs_cmdbuf_begin: OOM");
        return NULL;
    }
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)st->queue;
        id<MTLCommandBuffer> cb = unretained ? [q commandBufferWithUnretainedReferences] : [q commandBuffer];
        if (cb == nil) {
            free(cs);
            set_err("commandBuffer allocation failed");
            return NULL;
        }
        cs->cb = (void*)CFBridgingRetain(cb);
        cs->rs = st->rs;
        qs_residency_retain(cs->rs);
        return (void*)cs;
    }
}

QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_wait_shared_event: null argument");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    if (qs_eager_v2_enabled()) {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeWaitForEvent:ev value:value];
        return 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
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
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    if (qs_eager_v2_enabled()) {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeSignalEvent:ev value:value];
        return 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
        [b encodeSignalEvent:ev value:value];
        return 0;
    }
}

QS_HIDDEN void* qs_cmdbuf_begin_compute(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_begin_compute: null cb");
        return NULL;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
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
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        id<MTLComputeCommandEncoder> enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            set_err("computeCommandEncoderWithDispatchType:Concurrent returned nil");
            return NULL;
        }
        return (void*)CFBridgingRetain(enc);
    }
}

typedef void (*QsBarrierImp)(__unsafe_unretained id, SEL, MTLBarrierScope);
typedef void (*QsSetPsoImp)(__unsafe_unretained id, SEL, __unsafe_unretained id);
typedef void (*QsSetTgMemImp)(__unsafe_unretained id, SEL, NSUInteger, NSUInteger);
typedef void (*QsSetBufImp)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, NSUInteger);
typedef void (*QsSetBufsImp)(__unsafe_unretained id, SEL, const __unsafe_unretained id*, const NSUInteger*, NSRange);
typedef void (*QsSetBytesImp)(__unsafe_unretained id, SEL, const void*, NSUInteger, NSUInteger);
typedef void (*QsDispatchImp)(__unsafe_unretained id, SEL, MTLSize, MTLSize);

// Thread-local 1-entry IMP cache strictly keyed by `object_getClass(e)` so Metal API
// validation (`MTL_DEBUG_LAYER=1`) proxy classes never collide with production encoder classes.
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
} QsEncoderImpCache;

static _Thread_local QsEncoderImpCache g_tl_enc_imp = {0};

static inline const QsEncoderImpCache* qs_resolve_enc_imps(__unsafe_unretained id<MTLComputeCommandEncoder> e) {
    __unsafe_unretained Class cls = object_getClass(e);
    if (cls == Nil) return NULL;
    const void* cls_key = (__bridge const void*)cls;
    if (g_tl_enc_imp.cls_key == cls_key) {
        return &g_tl_enc_imp;
    }
    Method m_barrier = class_getInstanceMethod(cls, @selector(memoryBarrierWithScope:));
    Method m_set_pso = class_getInstanceMethod(cls, @selector(setComputePipelineState:));
    Method m_set_tgmem = class_getInstanceMethod(cls, @selector(setThreadgroupMemoryLength:atIndex:));
    Method m_set_buf = class_getInstanceMethod(cls, @selector(setBuffer:offset:atIndex:));
    Method m_set_bufs = class_getInstanceMethod(cls, @selector(setBuffers:offsets:withRange:));
    Method m_set_bytes = class_getInstanceMethod(cls, @selector(setBytes:length:atIndex:));
    Method m_disp_tg = class_getInstanceMethod(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:));
    Method m_disp_th = class_getInstanceMethod(cls, @selector(dispatchThreads:threadsPerThreadgroup:));
    if (m_barrier == NULL || m_set_pso == NULL || m_set_tgmem == NULL ||
        m_set_buf == NULL || m_set_bufs == NULL || m_set_bytes == NULL ||
        m_disp_tg == NULL || m_disp_th == NULL) {
        return NULL;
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
        return NULL;
    }
    g_tl_enc_imp.cls_key = cls_key;
    g_tl_enc_imp.fn_barrier = lb;
    g_tl_enc_imp.fn_set_pso = lp;
    g_tl_enc_imp.fn_set_tgmem = lt;
    g_tl_enc_imp.fn_set_buf = lbuf;
    g_tl_enc_imp.fn_set_bufs = lbufs;
    g_tl_enc_imp.fn_set_bytes = lbytes;
    g_tl_enc_imp.fn_disp_tg = ldtg;
    g_tl_enc_imp.fn_disp_th = ldth;
    return &g_tl_enc_imp;
}

// Precondition: caller already checked qs_eager_v2_enabled().
static inline const QsEncoderImpCache* qs_resolve_eager_enc_imps(__unsafe_unretained id<MTLComputeCommandEncoder> e) {
    const QsEncoderImpCache* imps = qs_resolve_enc_imps(e);
#ifdef QS_ENABLE_TEST_PROBES
    if (imps != NULL) {
        atomic_fetch_add_explicit(&g_eager_imp_hits, 1ULL, memory_order_relaxed);
    }
#endif
    return imps;
}

QS_HIDDEN void qs_encoder_set_pso(void* enc, void* pso) {
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        __unsafe_unretained id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_set_pso(e, @selector(setComputePipelineState:), p);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    [e setComputePipelineState:p];
}

QS_HIDDEN void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index) {
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_set_buf(e, @selector(setBuffer:offset:atIndex:), b, (NSUInteger)offset, (NSUInteger)index);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    [e setBuffer:b offset:(NSUInteger)offset atIndex:(NSUInteger)index];
}

QS_HIDDEN int qs_encoder_set_buffers(void* enc, void* const* bufs, const size_t* offsets, uint32_t start_index, uint32_t count) {
    _Static_assert(sizeof(NSUInteger) == sizeof(size_t), "NSUInteger and size_t must match");
    _Static_assert(sizeof(__unsafe_unretained id) == sizeof(void*), "id and void* must match");
    if (count == 0u) return QS_METAL_RC_OK;
    if (start_index >= QS_METAL_MAX_BUFFERS || count > QS_METAL_MAX_BUFFERS - start_index) {
        set_err("qs_encoder_set_buffers: buffer slot range exceeds QS_METAL_MAX_BUFFERS");
        return QS_METAL_RC_SLOT_OVERFLOW;
    }
    if (enc == NULL || bufs == NULL || offsets == NULL) {
        set_err("qs_encoder_set_buffers: null argument");
        return QS_METAL_RC_BAD_ARG;
    }
    id<MTLBuffer> __unsafe_unretained tmp[QS_METAL_MAX_BUFFERS];
    for (uint32_t i = 0u; i < count; ++i) {
        tmp[i] = (__bridge id<MTLBuffer>)bufs[i];
    }
    const NSRange range = NSMakeRange((NSUInteger)start_index, (NSUInteger)count);
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_set_bufs(e, @selector(setBuffers:offsets:withRange:), tmp, (const NSUInteger*)offsets, range);
            return QS_METAL_RC_OK;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setBuffers:tmp offsets:(const NSUInteger*)offsets withRange:range];
    return QS_METAL_RC_OK;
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
    if (barrier_mode > (uint8_t)QS_METAL_BARRIER_ALL) return QS_METAL_RC_BAD_SHAPE;
    if (n_cmds == 0u) return QS_METAL_RC_OK;
    if (enc == NULL || cmds == NULL) return QS_METAL_RC_BAD_ARG;
    if (n_binds > 0u && binds == NULL) return QS_METAL_RC_BAD_ARG;
    if (n_patches > 0u && patches == NULL) return QS_METAL_RC_BAD_ARG;

    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_enc_imps(e);
    if (imps == NULL) return QS_METAL_RC_BAD_ARG;

    const SEL sel_barrier = @selector(memoryBarrierWithScope:);
    const SEL sel_set_pso = @selector(setComputePipelineState:);
    const SEL sel_set_tgmem = @selector(setThreadgroupMemoryLength:atIndex:);
    const SEL sel_set_buf = @selector(setBuffer:offset:atIndex:);
    const SEL sel_set_bufs = @selector(setBuffers:offsets:withRange:);
    const SEL sel_set_bytes = @selector(setBytes:length:atIndex:);
    const SEL sel_disp_tg = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    const SEL sel_disp_th = @selector(dispatchThreads:threadsPerThreadgroup:);

    const QsBarrierImp fn_barrier = imps->fn_barrier;
    const QsSetPsoImp fn_set_pso = imps->fn_set_pso;
    const QsSetTgMemImp fn_set_tgmem = imps->fn_set_tgmem;
    const QsSetBufImp fn_set_buf = imps->fn_set_buf;
    const QsSetBufsImp fn_set_bufs = imps->fn_set_bufs;
    const QsSetBytesImp fn_set_bytes = imps->fn_set_bytes;
    const QsDispatchImp fn_disp_tg = imps->fn_disp_tg;
    const QsDispatchImp fn_disp_th = imps->fn_disp_th;

    void* last_pso = NULL;
    uint32_t active_tgmem_mask = 0u;
    int rc = QS_METAL_RC_OK;
    __unsafe_unretained id run_bufs[QS_METAL_MAX_BUFFERS];
    NSUInteger run_offs[QS_METAL_MAX_BUFFERS];

    for (uint32_t ci = 0u; ci < n_cmds; ++ci) {
        const QsMetalReplayCmd* cmd = &cmds[ci];
        if (cmd->pso == NULL) { rc = QS_METAL_RC_BAD_ARG; goto cleanup; }
        if (cmd->grid[0] == 0u || cmd->grid[1] == 0u || cmd->grid[2] == 0u ||
            cmd->tg[0] == 0u || cmd->tg[1] == 0u || cmd->tg[2] == 0u) {
            rc = QS_METAL_RC_BAD_SHAPE;
            goto cleanup;
        }

        int do_barrier = 0;
        if (barrier_mode == (uint8_t)QS_METAL_BARRIER_SCHEDULED) {
            do_barrier = (cmd->barrier_before != 0u);
        } else if (barrier_mode == (uint8_t)QS_METAL_BARRIER_ALL) {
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

        const uint32_t want_tgmem_mask = (cmd->tgmem_len > 0u && cmd->tgmem_idx < QS_METAL_MAX_BUFFERS)
            ? (1u << cmd->tgmem_idx) : 0u;
        uint32_t stale_tgmem = active_tgmem_mask & ~want_tgmem_mask;
        while (stale_tgmem != 0u) {
            uint32_t tidx = (uint32_t)__builtin_ctz(stale_tgmem);
            fn_set_tgmem(e, sel_set_tgmem, 0u, (NSUInteger)tidx);
            stale_tgmem &= ~(1u << tidx);
        }
        if (cmd->tgmem_len > 0u) {
            if (cmd->tgmem_idx >= QS_METAL_MAX_BUFFERS) {
                active_tgmem_mask = 0u;
                rc = QS_METAL_RC_SLOT_OVERFLOW;
                goto cleanup;
            }
            fn_set_tgmem(e, sel_set_tgmem, (NSUInteger)cmd->tgmem_len, (NSUInteger)cmd->tgmem_idx);
        }
        active_tgmem_mask = want_tgmem_mask;

        const uint64_t b_start = (uint64_t)cmd->binding_start;
        const uint64_t b_end = b_start + (uint64_t)cmd->binding_count;
        if (b_end > (uint64_t)n_binds) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }

        uint32_t run_start = 0u;
        uint32_t run_len = 0u;

        for (uint64_t bi = b_start; bi < b_end; ++bi) {
            const QsMetalReplayBind* b = &binds[bi];
            if (b->slot >= QS_METAL_MAX_BUFFERS) { rc = QS_METAL_RC_SLOT_OVERFLOW; goto cleanup; }

            void* resolved_buf = NULL;
            size_t resolved_off = 0u;

            if (b->kind == 0u) {
                if (b->mtl_buf == NULL) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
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
                    rc = QS_METAL_RC_BAD_SHAPE;
                    goto cleanup;
                }
                fn_set_bytes(e, sel_set_bytes, bytes_pool + off, (NSUInteger)len, (NSUInteger)b->slot);
                continue;
            } else if (b->kind == 2u) {
                if ((uint32_t)b->patch_id >= n_patches) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                const QsMetalPatchTensor* pt = &patches[b->patch_id];
                if (pt->mtl_buf == NULL) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                if (b->offset_or_len > SIZE_MAX - pt->byte_offset) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                resolved_buf = pt->mtl_buf;
                resolved_off = pt->byte_offset + b->offset_or_len;
            } else {
                rc = QS_METAL_RC_BAD_SHAPE;
                goto cleanup;
            }

            if (run_len > 0u && (uint32_t)b->slot == run_start + run_len && run_len < QS_METAL_MAX_BUFFERS) {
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
cleanup:
    while (active_tgmem_mask != 0u) {
        uint32_t tidx = (uint32_t)__builtin_ctz(active_tgmem_mask);
        fn_set_tgmem(e, sel_set_tgmem, 0u, (NSUInteger)tidx);
        active_tgmem_mask &= ~(1u << tidx);
    }
    return rc;
}

QS_HIDDEN void qs_encoder_set_bytes(void* enc, const void* bytes, size_t length, uint32_t index) {
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_set_bytes(e, @selector(setBytes:length:atIndex:), bytes, (NSUInteger)length, (NSUInteger)index);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setBytes:bytes length:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index) {
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_set_tgmem(e, @selector(setThreadgroupMemoryLength:atIndex:), (NSUInteger)length, (NSUInteger)index);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_barrier_buffers(void* enc) {
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_barrier(e, @selector(memoryBarrierWithScope:), MTLBarrierScopeBuffers);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

QS_HIDDEN void* qs_fence_create(void* dev) {
    if (dev == NULL) return NULL;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLFence> f = [d newFence];
        if (f == nil) return NULL;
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
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e waitForFence:f];
}

QS_HIDDEN void qs_encoder_update_fence(void* enc, void* fence) {
    if (enc == NULL || fence == NULL) return;
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    id<MTLFence> f = (__bridge id<MTLFence>)fence;
    [e updateFence:f];
}

QS_HIDDEN void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    const MTLSize g = MTLSizeMake(gx, gy, gz);
    const MTLSize t = MTLSizeMake(tx, ty, tz);
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_disp_tg(e, @selector(dispatchThreadgroups:threadsPerThreadgroup:), g, t);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e dispatchThreadgroups:g threadsPerThreadgroup:t];
}

QS_HIDDEN void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    uint32_t cx = tx < gx ? tx : gx;
    uint32_t cy = ty < gy ? ty : gy;
    uint32_t cz = tz < gz ? tz : gz;
    if (cx > 0 && cy > 0 && cz > 0 &&
        (gx % cx) == 0 && (gy % cy) == 0 && (gz % cz) == 0) {
        const MTLSize g = MTLSizeMake(gx / cx, gy / cy, gz / cz);
        const MTLSize t = MTLSizeMake(cx, cy, cz);
        if (qs_eager_v2_enabled()) {
            __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
            const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
            if (imps != NULL) {
                imps->fn_disp_tg(e, @selector(dispatchThreadgroups:threadsPerThreadgroup:), g, t);
                return;
            }
        }
        id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        [e dispatchThreadgroups:g threadsPerThreadgroup:t];
        return;
    }
    const MTLSize g = MTLSizeMake(gx, gy, gz);
    const MTLSize t = MTLSizeMake(cx, cy, cz);
    if (qs_eager_v2_enabled()) {
        __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_disp_th(e, @selector(dispatchThreads:threadsPerThreadgroup:), g, t);
            return;
        }
    }
    id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    [e dispatchThreads:g threadsPerThreadgroup:t];
}

QS_HIDDEN void qs_encoder_end(void* enc) {
    if (enc == NULL) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (id<MTLComputeCommandEncoder>)CFBridgingRelease(enc);
        [e endEncoding];
    }
}

QS_HIDDEN int qs_metal_map_cmdbuf_status(int mtl_status) {
    return (mtl_status == (int)MTLCommandBufferStatusCompleted)
        ? 0
        : (mtl_status == 0 ? -1 : mtl_status);
}

QS_HIDDEN int qs_cmdbuf_add_completed_handler(void* cb, QsCmdBufCompletedFn fn, void* ctx) {
    if (cb == NULL || fn == NULL) {
        set_err("qs_cmdbuf_add_completed_handler: null arg");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    if (cs->cb == NULL) {
        set_err("qs_cmdbuf_add_completed_handler: null inner cb");
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        [b addCompletedHandler:^(id<MTLCommandBuffer> done_cb) {
            @autoreleasepool {
                int status = qs_metal_map_cmdbuf_status((int)done_cb.status);
                if (status != 0) {
                    set_err_ns("Metal command buffer failed", done_cb.error);
                }
                fn(ctx, status);
            }
        }];
        return 0;
    }
}

// Always checks `_Atomic dirty` and commits residency synchronously before `[b commit]`
// so no committed CB can outrun a pending `addAllocation`/`removeAllocation`.
// Skips `@autoreleasepool` only when `QS_EAGER_V2=1` (matching `origin/main` when off).
QS_HIDDEN int qs_cmdbuf_commit(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_commit: null cb");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    qs_residency_commit_if_dirty(cs->rs);
    if (qs_eager_v2_enabled()) {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
        [b commit];
        return 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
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
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    void* raw_cb = cs->cb;
    QsResidencyState* rs = cs->rs;
    free(cs);
    static dispatch_once_t spin_once;
    static int g_spin_on = 1;
    dispatch_once(&spin_once, ^{
        const char* sv = getenv("QUICKSILVER_SPIN_WAIT");
        g_spin_on = (sv != NULL && strcmp(sv, "0") == 0) ? 0 : 1;
    });
    int rc = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(raw_cb);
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
            rc = -1;
        }
    }
    // Drop our residency ref strictly AFTER GPU completion drain.
    qs_residency_release(rs);
    return rc;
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
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    void* raw_cb = cs->cb;
    QsResidencyState* rs = cs->rs;
    free(cs);
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(raw_cb);
        // Any committed, unfinished CB drains before dropping its residency ref so tearing
        // down the queue and another completed CB can never free `rs` while this CB runs.
        if (rs != NULL &&
            b.status >= MTLCommandBufferStatusCommitted &&
            b.status < MTLCommandBufferStatusCompleted) {
            [b waitUntilCompleted];
        }
        (void)b;
    }
    qs_residency_release(rs);
}
