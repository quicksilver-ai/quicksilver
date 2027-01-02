// Quicksilver Objective-C ARC implementation over public Apple <Metal/Metal.h>.
// - Hidden symbol visibility (safe inside plugin dylibs).
// - Zig-to-C entry points are pool-owned by `objc_pool.Caller` (`packages/quickdevice/src/objc_pool.zig`),
//   except the named HOT per-dispatch functions listed in `hot_names` (`packages/quickdevice/src/objc_pool.zig`),
//   checked zero-autorelease by the GPU runtime test.
// - Blocks run on Metal or GCD threads and wrap their own body in @autoreleasepool.
// - Strictly lazy MTLCreateSystemDefaultDevice() (never runs at load / headless CI).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
#include <simd/simd.h>

#include "qs_metal.h"
#include "qd_observe.h"

/* Pin C/Zig raw Apple SDK math-mode values directly against <Metal/Metal.h> (#520 MM-1). */
_Static_assert(QS_MTL_MATH_MODE_SAFE == (uint32_t)MTLMathModeSafe,
               "QS_MTL_MATH_MODE_SAFE must equal MTLMathModeSafe");
_Static_assert(QS_MTL_MATH_MODE_FAST == (uint32_t)MTLMathModeFast,
               "QS_MTL_MATH_MODE_FAST must equal MTLMathModeFast");
_Static_assert(QS_MTL_FP_FUNCTIONS_FAST == (uint32_t)MTLMathFloatingPointFunctionsFast,
               "QS_MTL_FP_FUNCTIONS_FAST must equal MTLMathFloatingPointFunctionsFast");
_Static_assert(QS_MTL_FP_FUNCTIONS_PRECISE == (uint32_t)MTLMathFloatingPointFunctionsPrecise,
               "QS_MTL_FP_FUNCTIONS_PRECISE must equal MTLMathFloatingPointFunctionsPrecise");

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

/* The line of the first compile error in `text`, or `text` itself if it has none. */
static const char* first_error_line(const char* text) {
    const char* a = strstr(text, ": error: ");
    const char* b = strstr(text, ": fatal error: ");
    const char* at = (a == NULL || (b != NULL && b < a)) ? b : a;
    if (at == NULL) return text;
    while (at > text && at[-1] != '\n') at--;
    return at;
}

/* Prints an error text that does not fit in the error buffer. The same text in a row is printed once. */
static void print_full_err(const char* prefix, const char* text) {
    static _Atomic uint64_t last_hash;
    uint64_t hash = 14695981039346656037ull;
    for (const char* p = text; *p != '\0'; p++) hash = (hash ^ (uint8_t)*p) * 1099511628211ull;
    if (atomic_exchange(&last_hash, hash) != hash) fprintf(stderr, "[quicksilver] %s: %s\n", prefix, text);
}

/* The compiler prints warnings before the first error. The buffer, and each smaller buffer after it, keeps only
 * the start of the message, so the message starts at the first error (#1060). */
static void set_err_ns(const char* prefix, NSError* err) {
    const char* text = err.localizedDescription.UTF8String;
    if (text != NULL) {
        const char* from = first_error_line(text);
        int n = snprintf(g_qs_err, sizeof(g_qs_err), "%s: %s", prefix, from);
        if (from != text || n >= (int)sizeof(g_qs_err)) print_full_err(prefix, text);
    } else {
        snprintf(g_qs_err, sizeof(g_qs_err), "%s", prefix);
    }
}

static const char* qs_mtl_cmdbuf_status_name(NSInteger st) {
    switch (st) {
        case MTLCommandBufferStatusNotEnqueued: return "NotEnqueued";
        case MTLCommandBufferStatusEnqueued: return "Enqueued";
        case MTLCommandBufferStatusCommitted: return "Committed";
        case MTLCommandBufferStatusScheduled: return "Scheduled";
        case MTLCommandBufferStatusCompleted: return "Completed";
        case MTLCommandBufferStatusError: return "Error";
        default: return "Unknown";
    }
}

static const char* qs_mtl_cmdbuf_error_name(NSInteger code) {
    switch (code) {
        case MTLCommandBufferErrorNone: return "None";
        case MTLCommandBufferErrorInternal: return "Internal";
        case MTLCommandBufferErrorTimeout: return "Timeout";
        case MTLCommandBufferErrorPageFault: return "PageFault";
        case 4: /* MTLCommandBufferErrorAccessRevoked (deprecated) */ return "AccessRevoked";
        case MTLCommandBufferErrorNotPermitted: return "NotPermitted";
        case MTLCommandBufferErrorOutOfMemory: return "OutOfMemory";
        case MTLCommandBufferErrorInvalidResource: return "InvalidResource";
        case MTLCommandBufferErrorMemoryless: return "Memoryless";
        case MTLCommandBufferErrorDeviceRemoved: return "DeviceRemoved";
        case MTLCommandBufferErrorStackOverflow: return "StackOverflow";
        default: return "Unknown";
    }
}

static const char* qs_mtl_encoder_error_state_name(NSInteger st) {
    switch (st) {
        case 0: return "Unknown";
        case 1: return "Completed";
        case 2: return "Affected";
        case 3: return "Pending";
        case 4: return "Faulted";
        default: return "Unknown";
    }
}

static size_t qs_append_cstr(char* out, size_t cap, size_t pos, const char* s) {
    if (pos >= cap || s == NULL) return pos;
    while (*s != '\0' && pos + 1 < cap) {
        char ch = *s++;
        if (ch == '\n' || ch == '\r') ch = ' ';
        out[pos++] = ch;
    }
    out[pos] = '\0';
    return pos;
}

static void qs_format_cmdbuf_failure(id<MTLCommandBuffer> b, const char* site, char* out, size_t cap) {
    if (cap == 0) return;
    out[0] = '\0';
    if (b == nil) {
        snprintf(out, cap, "%s: status=-1(Nil)", site);
        return;
    }
    const NSInteger st = (NSInteger)b.status;
    int n = snprintf(out, cap, "%s: status=%ld(%s)", site, (long)st, qs_mtl_cmdbuf_status_name(st));
    size_t pos = (n > 0) ? ((size_t)n < cap ? (size_t)n : cap - 1) : 0;

    NSString* cb_label = b.label;
    if (cb_label != nil && cb_label.length > 0 && pos + 1 < cap) {
        pos = qs_append_cstr(out, cap, pos, " cb=\"");
        pos = qs_append_cstr(out, cap, pos, cb_label.UTF8String);
        pos = qs_append_cstr(out, cap, pos, "\"");
    }

    NSError* err = b.error;
    if (err != nil && pos + 1 < cap) {
        const char* dom = (err.domain != nil) ? err.domain.UTF8String : "unknown";
        const NSInteger code = err.code;
        const bool is_mtl = (err.domain != nil && [err.domain isEqualToString:MTLCommandBufferErrorDomain]);
        if (is_mtl) {
            n = snprintf(out + pos, cap - pos, " domain=%s code=%ld(%s)",
                         dom, (long)code, qs_mtl_cmdbuf_error_name(code));
        } else {
            n = snprintf(out + pos, cap - pos, " domain=%s code=%ld", dom, (long)code);
        }
        if (n > 0) pos = (pos + (size_t)n < cap) ? (pos + (size_t)n) : (cap - 1);

        NSString* desc = err.localizedDescription;
        if (desc != nil && desc.length > 0 && pos + 1 < cap) {
            pos = qs_append_cstr(out, cap, pos, " msg=\"");
            pos = qs_append_cstr(out, cap, pos, desc.UTF8String);
            pos = qs_append_cstr(out, cap, pos, "\"");
        }

        if (@available(macOS 11.0, *)) {
            NSDictionary* ui = err.userInfo;
            id enc_info_obj = (ui != nil) ? ui[MTLCommandBufferEncoderInfoErrorKey] : nil;
            if ([enc_info_obj isKindOfClass:[NSArray class]]) {
                NSArray<id<MTLCommandBufferEncoderInfo>>* infos = (NSArray<id<MTLCommandBufferEncoderInfo>>*)enc_info_obj;
                if (infos.count > 0 && pos + 1 < cap) {
                    pos = qs_append_cstr(out, cap, pos, " encoders=[");
                    NSUInteger count = 0;
                    for (id<MTLCommandBufferEncoderInfo> info in infos) {
                        if (count >= 8) {
                            pos = qs_append_cstr(out, cap, pos, ",...");
                            break;
                        }
                        if (count > 0) pos = qs_append_cstr(out, cap, pos, ",");
                        const char* elab = (info.label != nil && info.label.length > 0)
                            ? info.label.UTF8String : "<unlabeled>";
                        pos = qs_append_cstr(out, cap, pos, elab);
                        pos = qs_append_cstr(out, cap, pos, "(");
                        pos = qs_append_cstr(out, cap, pos, qs_mtl_encoder_error_state_name((NSInteger)info.errorState));
                        pos = qs_append_cstr(out, cap, pos, ")");
                        NSArray<NSString*>* signs = info.debugSignposts;
                        if (signs != nil && signs.count > 0) {
                            pos = qs_append_cstr(out, cap, pos, "{");
                            NSUInteger sc = 0;
                            for (NSString* sp in signs) {
                                if (sc >= 4) break;
                                if (sc > 0) pos = qs_append_cstr(out, cap, pos, ";");
                                pos = qs_append_cstr(out, cap, pos, sp.UTF8String);
                                sc++;
                            }
                            pos = qs_append_cstr(out, cap, pos, "}");
                        }
                        count++;
                    }
                    pos = qs_append_cstr(out, cap, pos, "]");
                }
            }
        }
    }

    if (@available(macOS 11.0, *)) {
        id<MTLLogContainer> logs = b.logs;
        if (logs != nil && pos + 1 < cap) {
            NSUInteger count = 0;
            for (id<MTLFunctionLog> log in logs) {
                if (count == 0) {
                    pos = qs_append_cstr(out, cap, pos, " logs=[");
                } else if (count >= 8) {
                    pos = qs_append_cstr(out, cap, pos, ",...");
                    break;
                } else {
                    pos = qs_append_cstr(out, cap, pos, ",");
                }
                const char* elab = (log.encoderLabel != nil && log.encoderLabel.length > 0)
                    ? log.encoderLabel.UTF8String : NULL;
                id<MTLFunctionLogDebugLocation> loc = log.debugLocation;
                NSString* fn_ns = (loc != nil && loc.functionName != nil)
                    ? loc.functionName
                    : (log.function != nil ? log.function.name : nil);
                const char* fn = (fn_ns != nil && fn_ns.length > 0) ? fn_ns.UTF8String : NULL;
                if (elab != NULL) {
                    pos = qs_append_cstr(out, cap, pos, "enc=");
                    pos = qs_append_cstr(out, cap, pos, elab);
                    if (fn != NULL) pos = qs_append_cstr(out, cap, pos, " ");
                }
                if (fn != NULL) {
                    pos = qs_append_cstr(out, cap, pos, "fn=");
                    pos = qs_append_cstr(out, cap, pos, fn);
                    if (loc != nil && loc.line > 0 && pos + 1 < cap) {
                        n = snprintf(out + pos, cap - pos, ":%lu", (unsigned long)loc.line);
                        if (n > 0) pos = (pos + (size_t)n < cap) ? (pos + (size_t)n) : (cap - 1);
                    }
                } else if (elab == NULL) {
                    pos = qs_append_cstr(out, cap, pos, "<log>");
                }
                count++;
            }
            if (count > 0) {
                pos = qs_append_cstr(out, cap, pos, "]");
            }
        }
    }
}

static void qs_record_cmdbuf_failure(id<MTLCommandBuffer> b, const char* site) {
    qs_format_cmdbuf_failure(b, site, g_qs_err, sizeof(g_qs_err));
}

static MTLDataType fn_constant_type(uint8_t kind) {
    switch (kind) {
        case QS_BACKEND_FN_CONSTANT_BOOL: return MTLDataTypeBool;
        case QS_BACKEND_FN_CONSTANT_INT32: return MTLDataTypeInt;
        case QS_BACKEND_FN_CONSTANT_UINT32: return MTLDataTypeUInt;
        default: return MTLDataTypeNone;
    }
}

// Single owner for Metal function lookup and constant specialization (fc-specialize).
// - `*out_missing` is set ONLY when `lib` has no function named `name`.
// - Every supplied constant must have a known kind and an index declared by the function.
// - Every required declared constant must be supplied.
// - Returns the unspecialized base function ONLY when the function declares zero constants.
// - Whenever the function declares any constant (including all-optional with `n_constants == 0`),
//   always calls `newFunctionWithName:constantValues:error:` so optional constants become properly
//   specialized ("not defined") instead of aborting in Metal pipeline creation.
static id<MTLFunction> qs_specialize(
    id<MTLLibrary> lib,
    NSString* name,
    const char* lib_kind,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    int* out_missing,
    NSError** out_err) {
    *out_missing = 0;
    id<MTLFunction> base = [lib newFunctionWithName:name];
    if (base == nil) {
        *out_missing = 1;
        return nil;
    }
    NSDictionary<NSString*, MTLFunctionConstant*>* declared = base.functionConstantsDictionary;
    for (uint32_t i = 0; i < n_constants; ++i) {
        const QsBackendFnConstant* c = &constants[i];
        if (fn_constant_type(c->kind) == MTLDataTypeNone) {
            snprintf(g_qs_err, sizeof(g_qs_err), "function constant %u has unknown kind %u", c->index, c->kind);
            return nil;
        }
        MTLFunctionConstant* decl = nil;
        for (NSString* key in declared) {
            if (declared[key].index == c->index) {
                decl = declared[key];
                break;
            }
        }
        if (decl == nil) {
            snprintf(g_qs_err, sizeof(g_qs_err),
                     "MSL function '%s' (%s library) declares no function constant at index %u",
                     name.UTF8String, lib_kind, c->index);
            return nil;
        }
    }
    for (NSString* key in declared) {
        MTLFunctionConstant* decl = declared[key];
        if (!decl.required) continue;
        bool supplied = false;
        for (uint32_t i = 0; i < n_constants && !supplied; ++i) {
            supplied = constants[i].index == decl.index;
        }
        if (!supplied) {
            snprintf(g_qs_err, sizeof(g_qs_err),
                     "MSL function '%s' (%s library) needs a value for function constant '%s'",
                     name.UTF8String, lib_kind, key.UTF8String);
            return nil;
        }
    }
    if (declared == nil || declared.count == 0) {
        return base;
    }
    MTLFunctionConstantValues* values = [[MTLFunctionConstantValues alloc] init];
    for (uint32_t i = 0; i < n_constants; ++i) {
        const QsBackendFnConstant* c = &constants[i];
        if (c->kind == QS_BACKEND_FN_CONSTANT_BOOL) {
            const bool b = c->value != 0;
            [values setConstantValue:&b type:MTLDataTypeBool atIndex:c->index];
        } else {
            [values setConstantValue:&c->value type:fn_constant_type(c->kind) atIndex:c->index];
        }
    }
    return [lib newFunctionWithName:name constantValues:values error:out_err];
}

// Single owner for Metal compute pipeline creation (fc-specialize).
// Takes only a function returned by `qs_specialize`.
static void* qs_make_pipeline(
    id<MTLDevice> d,
    id<MTLFunction> fn,
    NSString* label,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots) {
    NSError* err = nil;
    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
    pdesc.label = label;
    pdesc.computeFunction = fn;
    MTLAutoreleasedComputePipelineReflection refl = nil;
    id<MTLComputePipelineState> pso = [d newComputePipelineStateWithDescriptor:pdesc
                                                                       options:MTLPipelineOptionBindingInfo
                                                                    reflection:&refl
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
    if (out_written_slots != NULL || out_has_written_slots != NULL) {
        uint32_t written_mask = 0u;
        uint8_t has_refl = 0u;
        if (refl != nil) {
            has_refl = 1u;
            for (id<MTLBinding> b in refl.bindings) {
                if (b.type == MTLBindingTypeBuffer && b.index < 31u) {
                    if (b.access == MTLBindingAccessReadWrite || b.access == MTLBindingAccessWriteOnly) {
                        written_mask |= (1u << (uint32_t)b.index);
                    }
                }
            }
        }
        if (out_written_slots != NULL) *out_written_slots = written_mask;
        if (out_has_written_slots != NULL) *out_has_written_slots = has_refl;
    }
    return (void*)CFBridgingRetain(pso);
}

// Compile-time enforcement (fc-specialize): no code below this line may call Metal function
// lookup or compute-pipeline creation directly; every path goes through `qs_specialize` and
// `qs_make_pipeline`.
#pragma GCC poison newFunctionWithName newFunctionWithDescriptor newComputePipelineStateWithDescriptor newComputePipelineStateWithFunction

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

// Mirrors `mlx::core::metal::start_capture` / `stop_capture` (mlx/backend/metal/metal.cpp:20-53).
QS_HIDDEN int qs_metal_start_capture(void* dev, const char* path) {
    if (dev == NULL) {
        set_err("[metal::start_capture] Failed to start: null device");
        return -1;
    }
    @autoreleasepool {
        MTLCaptureDescriptor* descriptor = [[MTLCaptureDescriptor alloc] init];
        descriptor.captureObject = (__bridge id<MTLDevice>)dev;
        if (path != NULL && path[0] != '\0') {
            NSString* ns_path = [NSString stringWithUTF8String:path];
            if (ns_path == nil) {
                set_err("[metal::start_capture] Failed to start: invalid UTF-8 path");
                return -1;
            }
            descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
            descriptor.outputURL = [NSURL fileURLWithPath:ns_path];
        }
        MTLCaptureManager* manager = [MTLCaptureManager sharedCaptureManager];
        NSError* error = nil;
        BOOL started = [manager startCaptureWithDescriptor:descriptor error:&error];
        if (!started) {
            set_err_ns("[metal::start_capture] Failed to start", error);
            return -1;
        }
        return 0;
    }
}

QS_HIDDEN void qs_metal_stop_capture(void* dev) {
    (void)dev;
    @autoreleasepool {
        MTLCaptureManager* manager = [MTLCaptureManager sharedCaptureManager];
        [manager stopCapture];
    }
}

// Single-owner residency-set wrapper (#392 R01, #481, #575).
// The command queue owns one QsResidencyState (one mutex, one _Atomic dirty flag,
// one timer). Command buffers hold NO `rs` reference: Zig's `CommandBuffer` enforces
// at begin time that every CB on a queue carries that queue's `HoldContext`, and
// teardown closes the owner gate (`closeOwner`) and drains `waitForInflightHandlers()`
// before releasing the queue, so no `qs_cmdbuf_commit` can touch `rs` after teardown.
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

#ifdef QS_ENABLE_TEST_PROBES
static _Atomic long g_residency_refresh_ms_override = -1;
static _Atomic uint64_t g_eager_imp_hits = 0;
static _Atomic uint64_t g_wait_spin_polls = 0;
static _Atomic uint64_t g_wait_spin_bounded_exits = 0;
static _Atomic uint64_t g_wait_blocked = 0;

QS_HIDDEN void qs_metal_set_residency_refresh_ms_override(long ms) {
    atomic_store_explicit(&g_residency_refresh_ms_override, ms, memory_order_release);
}

QS_HIDDEN void qs_metal_reset_eager_imp_hits(void) {
    atomic_store_explicit(&g_eager_imp_hits, 0ULL, memory_order_release);
}

QS_HIDDEN uint64_t qs_metal_eager_imp_hits(void) {
    return atomic_load_explicit(&g_eager_imp_hits, memory_order_acquire);
}

QS_HIDDEN void qs_metal_reset_wait_stats(void) {
    atomic_store_explicit(&g_wait_spin_polls, 0ULL, memory_order_release);
    atomic_store_explicit(&g_wait_spin_bounded_exits, 0ULL, memory_order_release);
    atomic_store_explicit(&g_wait_blocked, 0ULL, memory_order_release);
}

QS_HIDDEN void qs_metal_wait_stats(
    uint64_t* out_spin_polls,
    uint64_t* out_spin_bounded_exits,
    uint64_t* out_blocked) {
    if (out_spin_polls != NULL) {
        *out_spin_polls = atomic_load_explicit(&g_wait_spin_polls, memory_order_acquire);
    }
    if (out_spin_bounded_exits != NULL) {
        *out_spin_bounded_exits = atomic_load_explicit(&g_wait_spin_bounded_exits, memory_order_acquire);
    }
    if (out_blocked != NULL) {
        *out_blocked = atomic_load_explicit(&g_wait_blocked, memory_order_acquire);
    }
}

QS_HIDDEN void qs_metal_test_autorelease_cfdata(uint32_t tag) {
    CFDataRef d = CFDataCreate(kCFAllocatorDefault, (const UInt8*)&tag, sizeof(tag));
    if (d != NULL) {
        CFAutorelease(d);
    }
}

QS_HIDDEN const void* qs_metal_test_unpooled_buffer_contents(void* buf) {
    if (buf == NULL) return NULL;
    return [(__bridge id<MTLBuffer>)buf contents];
}

QS_HIDDEN int qs_metal_test_is_debug_device(void* dev) {
    if (dev == NULL) return 0;
    const char* cls = class_getName(object_getClass((__bridge id)dev));
    return (cls != NULL && strstr(cls, "MTLDebug") != NULL) ? 1 : 0;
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
    return 1000;
}

QS_HIDDEN void* qs_queue_create(void* dev, int enable_residency_sets) {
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
        // On macOS 15+/26, IOGPU expires an MTLResidencySet's standing request after ~2 s
        // of GPU idle, causing a 330-650 ms kernel re-wire stall on the next 18K prefill.
        // Mirror MLX's 1000 ms periodic `[rs requestResidency]` renewal so wired weights
        // stay resident across idle gaps.
        // `enable_residency_sets` comes from single owner `quickdevice` (`qd_observe.m`);
        // calling `newResidencySetWithDescriptor:` on non-Metal3 / paravirtual devices
        // aborts under `MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert`.
        if (enable_residency_sets != 0) {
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

// Stores `dirty = 1` BEFORE `addAllocation:` under `rs->mu` so a concurrent lock-free
// `dirty == 0` check in `qs_residency_commit_if_dirty` cannot miss an in-progress mutation.
// Safe without an inner `@autoreleasepool`: every Zig caller invokes this via `C.call`,
// which pushes and drains a pool (`packages/quickdevice/src/objc_pool.zig`).
QS_HIDDEN void qs_queue_make_resident(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    if (rs == NULL || rs->rset == NULL) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        atomic_store_explicit(&rs->dirty, 1, memory_order_release);
        id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
        id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
        [r addAllocation:alloc];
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
        id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
        id<MTLAllocation> alloc = (__bridge id<MTLAllocation>)buf;
        [r removeAllocation:alloc];
        pthread_mutex_unlock(&rs->mu);
    }
}

// Lock-free fast path when clean (`dirty == 0`). When dirty, commits synchronously under
// `rs->mu` so every committed CB sees all resident buffers regardless of timer trylock skips.
static void qs_residency_commit_if_dirty(QsResidencyState* rs) {
    if (rs == NULL || rs->rset == NULL) return;
    if (atomic_load_explicit(&rs->dirty, memory_order_acquire) == 0) return;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        if (atomic_load_explicit(&rs->dirty, memory_order_relaxed) && rs->rset != NULL) {
            id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
            [r commit];
            [r requestResidency];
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

QS_HIDDEN int qs_queue_residency_contains(void* queue, void* buf) {
    if (queue == NULL || buf == NULL) return -1;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    if (rs == NULL || rs->rset == NULL) return -1;
    int present = -1;
    if (@available(macOS 15, *)) {
        pthread_mutex_lock(&rs->mu);
        if (rs->rset != NULL) {
            @autoreleasepool {
                id<MTLResidencySet> r = (__bridge id<MTLResidencySet>)rs->rset;
                id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
                present = [r containsAllocation:b] ? 1 : 0;
            }
        }
        pthread_mutex_unlock(&rs->mu);
    }
    return present;
}

QS_HIDDEN int qs_buffer_tracking_info(void* buf, int* out_is_untracked, int* out_has_heap) {
    if (buf == NULL) return -1;
    @autoreleasepool {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        if (out_is_untracked != NULL) {
            *out_is_untracked = (b.hazardTrackingMode == MTLHazardTrackingModeUntracked) ? 1 : 0;
        }
        if (out_has_heap != NULL) {
            *out_has_heap = (b.heap != nil) ? 1 : 0;
        }
    }
    return 0;
}

QS_HIDDEN size_t qs_buffer_retain_count(void* buf) {
    if (buf == NULL) return 0;
    return (size_t)CFGetRetainCount((CFTypeRef)buf);
}
#endif

typedef struct {
    void* cb;              // CFBridgingRetain(id<MTLCommandBuffer>)
    QsResidencyState* rs;  // non-owning pointer to the queue's residency set; used only in qs_cmdbuf_commit
} QsCmdBufState;

QS_HIDDEN void qs_queue_release(void* queue) {
    if (queue == NULL) return;
    QsQueueState* st = (QsQueueState*)queue;
    QsResidencyState* rs = st->rs;
    st->rs = NULL;
    // The residency set lives with the Context/queue and is never detached while queues exist;
    // releasing the command queue drops Metal's attachment once all CBs on it have completed.
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)CFBridgingRelease(st->queue);
        (void)q;
    }
    qs_residency_release(rs);
    free(st);
}

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length) {
    if (dev == NULL) {
        set_err("qs_buffer_alloc: null device");
        return NULL;
    }
    if (length == 0) length = QS_METAL_MIN_BUFFER_LEN;
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        id<MTLBuffer> b = [d newBufferWithLength:(NSUInteger)length options:MTLResourceStorageModeShared];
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
                                              options:MTLResourceStorageModeShared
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
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (void*)CFBridgingRetain(b);
}

QS_HIDDEN void qs_buffer_release(void* buf) {
    if (buf == NULL) return;
    id<MTLBuffer> b = (id<MTLBuffer>)CFBridgingRelease(buf);
    (void)b;
}

QS_HIDDEN void* qs_buffer_contents(void* buf) {
    if (buf == NULL) return NULL;
    // CRITICAL: MTLBuffer.contents is annotated NS_RETURNS_INNER_POINTER, so Clang ARC
    // unconditionally emits `objc_retainAutorelease(b)` even for `__unsafe_unretained`.
    // Draining a local @autoreleasepool guarantees the retain is released immediately on
    // non-Cocoa Zig/C worker threads instead of permanently leaking every MTLBuffer until
    // thread exit.
    @autoreleasepool {
        __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        return [b contents];
    }
}

QS_HIDDEN size_t qs_buffer_length(void* buf) {
    if (buf == NULL) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    return (size_t)[b length];
}

QS_HIDDEN int qs_buffer_copy_to_host(void* queue, void* buf, void* dst, size_t len) {
    if (queue == NULL || buf == NULL || (len > 0 && dst == NULL)) return -1;
    if (len == 0) return 0;
    @autoreleasepool {
        (void)queue;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)buf;
        if ((size_t)[src length] < len) return -1;
        void* direct = [src contents];
        if (direct != NULL) {
            memcpy(dst, direct, len);
            return 0;
        }
        // Fail closed rather than allocating an untracked staging MTLBuffer (#1028).
        return -1;
    }
}

typedef struct QsPrecompiledLibEntry {
    uint8_t sha[CC_SHA256_DIGEST_LENGTH];
    uint32_t lang_ver; // exact MTLLanguageVersion (e.g. 0x00030002 or 0x00040000); 0 is invalid
    int32_t math_mode;
    const void* bytes;
    size_t len;
} QsPrecompiledLibEntry;

static pthread_mutex_t g_precompiled_mu = PTHREAD_MUTEX_INITIALIZER;
static QsPrecompiledLibEntry* g_precompiled_libs = NULL;
static int g_precompiled_lib_count = 0;
static int g_precompiled_lib_cap = 0;
static _Atomic uint64_t g_precompiled_miss_count = 0;
static _Atomic uint8_t g_precompiled_miss_logged = 0;

QS_HIDDEN int qs_precompiled_lang_ver_matches(uint32_t entry_lang_ver, uint32_t runtime_lang_ver) {
    return (entry_lang_ver != 0u && entry_lang_ver == runtime_lang_ver) ? 1 : 0;
}

QS_HIDDEN uint64_t qs_library_record_precompiled_miss(void) {
    return atomic_fetch_add_explicit(&g_precompiled_miss_count, 1ULL, memory_order_relaxed) + 1ULL;
}

QS_HIDDEN uint64_t qs_library_precompiled_miss_count(void) {
    return atomic_load_explicit(&g_precompiled_miss_count, memory_order_relaxed);
}

QS_HIDDEN int qs_library_register_precompiled(
    const uint8_t source_sha256[32],
    uint32_t lang_ver,
    int math_mode,
    const void* metallib_bytes,
    size_t metallib_len) {
    if (source_sha256 == NULL || metallib_bytes == NULL || metallib_len == 0 || lang_ver == 0u) {
        set_err("qs_library_register_precompiled: invalid argument");
        return -1;
    }
    pthread_mutex_lock(&g_precompiled_mu);
    for (int i = 0; i < g_precompiled_lib_count; ++i) {
        if (g_precompiled_libs[i].lang_ver == lang_ver &&
            g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
            memcmp(g_precompiled_libs[i].sha, source_sha256, CC_SHA256_DIGEST_LENGTH) == 0) {
            // Identical payload re-registration (e.g. plugin init + host ensureRegistered)
            // is a strict no-op: keep the existing pointer so g_precompiled_data_cache never
            // loads a duplicate MTLLibrary and lookup order never changes.
            if (g_precompiled_libs[i].len == metallib_len &&
                (g_precompiled_libs[i].bytes == metallib_bytes ||
                 memcmp(g_precompiled_libs[i].bytes, metallib_bytes, metallib_len) == 0)) {
                pthread_mutex_unlock(&g_precompiled_mu);
                return 0;
            }
            g_precompiled_libs[i].bytes = metallib_bytes;
            g_precompiled_libs[i].len = metallib_len;
            pthread_mutex_unlock(&g_precompiled_mu);
            return 0;
        }
    }
    if (g_precompiled_lib_count >= g_precompiled_lib_cap) {
        int new_cap = (g_precompiled_lib_cap == 0) ? 64 : (g_precompiled_lib_cap * 2);
        QsPrecompiledLibEntry* grown = (QsPrecompiledLibEntry*)realloc(
            g_precompiled_libs, (size_t)new_cap * sizeof(QsPrecompiledLibEntry));
        if (grown == NULL) {
            pthread_mutex_unlock(&g_precompiled_mu);
            set_err("qs_library_register_precompiled: out of memory");
            return -1;
        }
        g_precompiled_libs = grown;
        g_precompiled_lib_cap = new_cap;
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

typedef struct QsPrecompiledDataEntry {
    void* dev;
    const void* bytes;
    size_t len;
    void* lib; // retained id<MTLLibrary> shared by every manifest entry backed by (bytes, len)
} QsPrecompiledDataEntry;

#define QS_LIB_CACHE_CAP 2048
#define QS_PRECOMPILED_DATA_CAP 1024
static pthread_mutex_t g_lib_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static QsLibCacheEntry g_lib_cache[QS_LIB_CACHE_CAP];
static int g_lib_cache_count = 0;
static QsPrecompiledDataEntry g_precompiled_data_cache[QS_PRECOMPILED_DATA_CAP];
static int g_precompiled_data_count = 0;

#define QS_RUNTIME_COMPILE_LOG_CAP 256
#define QS_RUNTIME_COMPILE_NAME_MAX 256
static pthread_mutex_t g_runtime_compile_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_runtime_compile_count = 0;
static char g_runtime_compile_names[QS_RUNTIME_COMPILE_LOG_CAP][QS_RUNTIME_COMPILE_NAME_MAX];

static void record_runtime_compile(const char* fn_name) {
    pthread_mutex_lock(&g_runtime_compile_mu);
    uint64_t idx = atomic_load_explicit(&g_runtime_compile_count, memory_order_relaxed);
    char* slot = g_runtime_compile_names[idx % (uint64_t)QS_RUNTIME_COMPILE_LOG_CAP];
    if (fn_name != NULL) {
        size_t n = strnlen(fn_name, QS_RUNTIME_COMPILE_NAME_MAX - 1);
        memcpy(slot, fn_name, n);
        slot[n] = '\0';
    } else {
        slot[0] = '\0';
    }
    atomic_store_explicit(&g_runtime_compile_count, idx + 1ULL, memory_order_release);
    pthread_mutex_unlock(&g_runtime_compile_mu);
}

QS_HIDDEN uint64_t qs_library_runtime_compile_count(void) {
    return atomic_load_explicit(&g_runtime_compile_count, memory_order_acquire);
}

QS_HIDDEN size_t qs_library_runtime_compile_name(
    uint64_t index,
    uint64_t* out_total,
    char* out_buf,
    size_t out_cap) {
    pthread_mutex_lock(&g_runtime_compile_mu);
    uint64_t total = atomic_load_explicit(&g_runtime_compile_count, memory_order_acquire);
    if (out_total != NULL) *out_total = total;
    size_t written = 0;
    if (out_buf != NULL && out_cap > 0) {
        if (index < total && (total - index) <= (uint64_t)QS_RUNTIME_COMPILE_LOG_CAP) {
            const char* src = g_runtime_compile_names[index % (uint64_t)QS_RUNTIME_COMPILE_LOG_CAP];
            size_t n = strlen(src);
            if (n > out_cap - 1) n = out_cap - 1;
            memcpy(out_buf, src, n);
            out_buf[n] = '\0';
            written = n;
        } else {
            out_buf[0] = '\0';
        }
    }
    pthread_mutex_unlock(&g_runtime_compile_mu);
    return written;
}

QS_HIDDEN int qs_library_precompiled_loaded_count(void) {
    pthread_mutex_lock(&g_lib_cache_mu);
    int n = g_precompiled_data_count;
    pthread_mutex_unlock(&g_lib_cache_mu);
    return n;
}

static id<MTLLibrary> load_or_reuse_precompiled_library(
    void* dev,
    id<MTLDevice> d,
    const void* pre_bytes,
    size_t pre_len) {
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_precompiled_data_count; ++i) {
        if (g_precompiled_data_cache[i].dev == dev &&
            g_precompiled_data_cache[i].bytes == pre_bytes &&
            g_precompiled_data_cache[i].len == pre_len) {
            id<MTLLibrary> cached = (__bridge id<MTLLibrary>)g_precompiled_data_cache[i].lib;
            pthread_mutex_unlock(&g_lib_cache_mu);
            return cached;
        }
    }
    pthread_mutex_unlock(&g_lib_cache_mu);

    // Registered precompiled .metallib bytes are process-immortal static .rodata; pass a no-op
    // block destructor so libdispatch wraps them zero-copy instead of malloc+memcpy (up to 37 MB/unit).
    dispatch_data_t ddata = dispatch_data_create(
        pre_bytes, pre_len, NULL, ^{});
    if (ddata == nil) return nil;
    NSError* pre_err = nil;
    id<MTLLibrary> loaded = [d newLibraryWithData:ddata error:&pre_err];
    if (loaded == nil) return nil;

    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_precompiled_data_count; ++i) {
        if (g_precompiled_data_cache[i].dev == dev &&
            g_precompiled_data_cache[i].bytes == pre_bytes &&
            g_precompiled_data_cache[i].len == pre_len) {
            id<MTLLibrary> existing = (__bridge id<MTLLibrary>)g_precompiled_data_cache[i].lib;
            pthread_mutex_unlock(&g_lib_cache_mu);
            return existing;
        }
    }
    if (g_precompiled_data_count < QS_PRECOMPILED_DATA_CAP) {
        QsPrecompiledDataEntry* e = &g_precompiled_data_cache[g_precompiled_data_count++];
        e->dev = dev;
        e->bytes = pre_bytes;
        e->len = pre_len;
        e->lib = (void*)CFBridgingRetain(loaded);
    }
    pthread_mutex_unlock(&g_lib_cache_mu);
    return loaded;
}

static id<MTLLibrary> compile_library_from_source(
    id<MTLDevice> d,
    MTLLanguageVersion lang_ver,
    uint32_t mtl_math_mode,
    uint32_t mtl_fp_functions,
    uint32_t macro_mask,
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
        /* Raw Apple SDK values come from single owner `packages/quicksilver-core/backend/math_mode.zig` (pinned by _Static_assert). */
        opts.mathMode = (MTLMathMode)mtl_math_mode;
        opts.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)mtl_fp_functions;
    } else {
        set_err("qs_pipeline_compile: macOS 15+ is required for MTLCompileOptions.mathMode");
        return nil;
    }
    if (macro_mask != 0u) {
        NSMutableDictionary<NSString*, NSObject*>* macros = [NSMutableDictionary dictionaryWithCapacity:3];
        if ((macro_mask & QS_MACRO_REQUIRE_PRECISE) != 0u) macros[@"QS_REQUIRE_PRECISE"] = @1;
        if ((macro_mask & QS_MACRO_FP_CONTRACT_ON) != 0u) macros[@"QS_FP_CONTRACT_ON"] = @1;
        if ((macro_mask & QS_MACRO_FAST_MATH) != 0u) macros[@"QS_FAST_MATH"] = @1;
        opts.preprocessorMacros = macros;
    }
    return [d newLibraryWithSource:src options:opts error:out_err];
}

static void lib_cache_put(
    void* dev,
    uint32_t lang_ver,
    int32_t math_mode,
    const uint8_t src_sha[CC_SHA256_DIGEST_LENGTH],
    id<MTLLibrary> lib,
    uint8_t is_precompiled) {
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].dev == dev &&
            g_lib_cache[i].lang_ver == lang_ver &&
            g_lib_cache[i].math_mode == math_mode &&
            memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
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

QS_HIDDEN int qs_library_is_precompiled(
    void* dev,
    const char* source,
    size_t source_len,
    uint32_t lang_ver,
    int math_mode) {
    if (dev == NULL || source == NULL || source_len == 0 || lang_ver == 0) return -1;
    uint8_t src_sha[CC_SHA256_DIGEST_LENGTH];
    compute_source_sha256(source, source_len, src_sha);
    int res = -1;
    pthread_mutex_lock(&g_lib_cache_mu);
    for (int i = 0; i < g_lib_cache_count; ++i) {
        if (g_lib_cache[i].dev == dev &&
            g_lib_cache[i].lang_ver == lang_ver &&
            g_lib_cache[i].math_mode == (int32_t)math_mode &&
            memcmp(g_lib_cache[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
            res = g_lib_cache[i].is_precompiled ? 1 : 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_lib_cache_mu);
    return res;
}

QS_HIDDEN void* qs_pipeline_compile_with_sha(
    void* dev,
    const char* source,
    size_t source_len,
    const uint8_t* precomputed_sha256,
    const char* fn_name,
    uint32_t lang_ver_u32,
    int math_mode,
    uint32_t mtl_math_mode,
    uint32_t mtl_fp_functions,
    uint32_t macro_mask,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots,
    uint8_t* out_is_precompiled) {
    if (dev == NULL || source == NULL || source_len == 0 || fn_name == NULL || lang_ver_u32 == 0 ||
        (constants == NULL && n_constants != 0)) {
        set_err("qs_pipeline_compile: invalid argument");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        MTLLanguageVersion lang_ver = (MTLLanguageVersion)lang_ver_u32;

        uint8_t src_sha[CC_SHA256_DIGEST_LENGTH];
        if (precomputed_sha256 != NULL) {
            memcpy(src_sha, precomputed_sha256, CC_SHA256_DIGEST_LENGTH);
        } else {
            compute_source_sha256(source, source_len, src_sha);
        }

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
            // Fast path: load AOT precompiled .metallib registered for exact (src_sha, lang_ver, math_mode)
            // BEFORE invoking runtime MSL Clang compilation (zero JIT on static shaders).
            const void* pre_bytes = NULL;
            size_t pre_len = 0;
            int sha_mode_matched_other_lang = 0;
            uint32_t matched_lang_ver = 0;
            pthread_mutex_lock(&g_precompiled_mu);
            for (int i = 0; i < g_precompiled_lib_count; ++i) {
                if (g_precompiled_libs[i].math_mode == (int32_t)math_mode &&
                    memcmp(g_precompiled_libs[i].sha, src_sha, CC_SHA256_DIGEST_LENGTH) == 0) {
                    if (qs_precompiled_lang_ver_matches(g_precompiled_libs[i].lang_ver, (uint32_t)lang_ver)) {
                        pre_bytes = g_precompiled_libs[i].bytes;
                        pre_len = g_precompiled_libs[i].len;
                        break;
                    }
                    if (!sha_mode_matched_other_lang) {
                        sha_mode_matched_other_lang = 1;
                        matched_lang_ver = g_precompiled_libs[i].lang_ver;
                    }
                }
            }
            pthread_mutex_unlock(&g_precompiled_mu);
            if (pre_bytes != NULL && pre_len > 0) {
                lib = load_or_reuse_precompiled_library(dev, d, pre_bytes, pre_len);
                if (lib != nil) {
                    loaded_from_precompiled = 1;
                }
            }

            if (lib == nil) {
                // Catalog-free AOT miss backstop: if a runtime JIT compile matches a registered
                // precompiled entry's (source_sha256, math_mode) under a different lang_ver,
                // count and log it once without flagging intentional undeclared-mode compiles.
                if (sha_mode_matched_other_lang) {
                    uint64_t misses = qs_library_record_precompiled_miss();
                    uint8_t expected = 0;
                    if (atomic_compare_exchange_strong_explicit(
                            &g_precompiled_miss_logged, &expected, 1,
                            memory_order_acq_rel, memory_order_relaxed)) {
                        fprintf(stderr,
                            "[quicksilver] precompiled Metal unit missed AOT registry and fell back to JIT "
                            "(fn=%s, req_lang=0x%x, reg_lang=0x%x, mode=%d, misses=%llu); "
                            "serving continues\n",
                            fn_name, (unsigned)lang_ver, (unsigned)matched_lang_ver,
                            math_mode, (unsigned long long)misses);
                    }
                }
                set_err(NULL);
                record_runtime_compile(fn_name);
                lib = compile_library_from_source(
                    d, lang_ver, mtl_math_mode, mtl_fp_functions, macro_mask, source, source_len, &err);
                if (lib == nil) {
                    if (g_qs_err[0] == '\0' || err != nil) {
                        set_err_ns("MSL compile failed", err);
                    }
                    return NULL;
                }
            }
            lib_cache_put(dev, (uint32_t)lang_ver, (int32_t)math_mode, src_sha, lib, (uint8_t)loaded_from_precompiled);
        }

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        if (ns_fn == nil) {
            set_err("qs_pipeline_compile: invalid UTF-8 function name");
            return NULL;
        }
        set_err(NULL);
        int fn_missing = 0;
        const char* lib_kind = loaded_from_precompiled ? "precompiled" : "runtime-compiled";
        id<MTLFunction> fn = qs_specialize(lib, ns_fn, lib_kind, constants, n_constants, &fn_missing, &err);
        if (fn == nil) {
            if (err != nil) {
                set_err_ns("newFunctionWithName:constantValues: failed", err);
            } else if (g_qs_err[0] == '\0') {
                snprintf(g_qs_err, sizeof(g_qs_err), "MSL function '%s' not found in %s library", fn_name, lib_kind);
            }
            return NULL;
        }

        if (out_is_precompiled != NULL) *out_is_precompiled = (uint8_t)loaded_from_precompiled;
        return qs_make_pipeline(d, fn, ns_fn, out_max_tg_threads, out_simd_width, out_written_slots, out_has_written_slots);
    }
}

QS_HIDDEN void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    uint32_t lang_ver_u32,
    int math_mode,
    uint32_t mtl_math_mode,
    uint32_t mtl_fp_functions,
    uint32_t macro_mask,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots) {
    return qs_pipeline_compile_with_sha(
        dev,
        source,
        source_len,
        NULL,
        fn_name,
        lang_ver_u32,
        math_mode,
        mtl_math_mode,
        mtl_fp_functions,
        macro_mask,
        constants,
        n_constants,
        out_max_tg_threads,
        out_simd_width,
        out_written_slots,
        out_has_written_slots,
        NULL);
}

QS_HIDDEN void* qs_pipeline_compile_metallib(
    void* dev,
    const void* metallib_bytes,
    size_t metallib_len,
    const char* fn_name,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots) {
    if (dev == NULL || metallib_bytes == NULL || metallib_len == 0 || fn_name == NULL ||
        (constants == NULL && n_constants != 0)) {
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
        set_err(NULL);
        err = nil;
        int fn_missing = 0;
        id<MTLFunction> fn = qs_specialize(lib, ns_fn, "metallib", constants, n_constants, &fn_missing, &err);
        if (fn == nil) {
            if (err != nil) {
                set_err_ns("newFunctionWithName:constantValues: failed", err);
            } else if (g_qs_err[0] == '\0') {
                snprintf(g_qs_err, sizeof(g_qs_err), "Metallib function '%s' not found", fn_name);
            }
            return NULL;
        }
        return qs_make_pipeline(d, fn, ns_fn, out_max_tg_threads, out_simd_width, out_written_slots, out_has_written_slots);
    }
}

QS_HIDDEN uint32_t qs_pipeline_static_tg_memory_length(void* pso) {
    if (pso == NULL) return 0u;
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    return (uint32_t)p.staticThreadgroupMemoryLength;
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
        return (void*)cs;
    }
}

QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_wait_shared_event: null argument");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
    [b encodeWaitForEvent:ev value:value];
    return 0;
}

QS_HIDDEN int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value) {
    if (cb == NULL || shared_event == NULL) {
        set_err("qs_cmdbuf_signal_shared_event: null argument");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
    [b encodeSignalEvent:ev value:value];
    return 0;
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
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_set_pso(e, @selector(setComputePipelineState:), p);
        return;
    }
    [e setComputePipelineState:p];
}

QS_HIDDEN void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    __unsafe_unretained id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_set_buf(e, @selector(setBuffer:offset:atIndex:), b, (NSUInteger)offset, (NSUInteger)index);
        return;
    }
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
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_set_bufs(e, @selector(setBuffers:offsets:withRange:), tmp, (const NSUInteger*)offsets, range);
        return QS_METAL_RC_OK;
    }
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
                if (bytes_pool == NULL || len == 0u || len > QS_METAL_MAX_INLINE_BYTES || off > bytes_pool_len || len > bytes_pool_len - off) {
                    rc = QS_METAL_RC_BAD_SHAPE;
                    goto cleanup;
                }
                fn_set_bytes(e, sel_set_bytes, bytes_pool + off, (NSUInteger)len, (NSUInteger)b->slot);
                continue;
            } else if (b->kind == 2u) {
                if ((uint32_t)b->patch_id >= n_patches) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                const QsMetalPatchTensor* pt = &patches[b->patch_id];
                if (pt->mtl_buf != NULL && pt->inline_ptr != NULL) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                if (pt->mtl_buf != NULL) {
                    if (b->offset_or_len > SIZE_MAX - pt->byte_offset) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                    resolved_buf = pt->mtl_buf;
                    resolved_off = pt->byte_offset + b->offset_or_len;
                } else if (pt->inline_ptr != NULL) {
                    if (run_len == 1u) {
                        fn_set_buf(e, sel_set_buf, run_bufs[0], run_offs[0], (NSUInteger)run_start);
                        run_len = 0u;
                    } else if (run_len > 1u) {
                        fn_set_bufs(e, sel_set_bufs, run_bufs, run_offs, NSMakeRange((NSUInteger)run_start, (NSUInteger)run_len));
                        run_len = 0u;
                    }
                    const size_t delta = b->offset_or_len;
                    if (delta > pt->inline_len) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                    size_t rem = pt->inline_len - delta;
                    const size_t span_len = (size_t)b->bytes_pool_off;
                    if (delta > 0u && span_len == 0u) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                    if (span_len > 0u) {
                        if (span_len > rem) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                        rem = span_len;
                    }
                    if (rem == 0u || rem > QS_METAL_MAX_INLINE_BYTES) { rc = QS_METAL_RC_BAD_SHAPE; goto cleanup; }
                    fn_set_bytes(e, sel_set_bytes, pt->inline_ptr + delta, (NSUInteger)rem, (NSUInteger)b->slot);
                    continue;
                } else {
                    rc = QS_METAL_RC_BAD_SHAPE;
                    goto cleanup;
                }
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
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_set_bytes(e, @selector(setBytes:length:atIndex:), bytes, (NSUInteger)length, (NSUInteger)index);
        return;
    }
    [e setBytes:bytes length:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_set_tgmem(e, @selector(setThreadgroupMemoryLength:atIndex:), (NSUInteger)length, (NSUInteger)index);
        return;
    }
    [e setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index];
}

QS_HIDDEN void qs_encoder_barrier_buffers(void* enc) {
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_barrier(e, @selector(memoryBarrierWithScope:), MTLBarrierScopeBuffers);
        return;
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

QS_HIDDEN void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    const MTLSize g = MTLSizeMake(gx, gy, gz);
    const MTLSize t = MTLSizeMake(tx, ty, tz);
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_disp_tg(e, @selector(dispatchThreadgroups:threadsPerThreadgroup:), g, t);
        return;
    }
    [e dispatchThreadgroups:g threadsPerThreadgroup:t];
}

QS_HIDDEN void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    uint32_t cx = tx < gx ? tx : gx;
    uint32_t cy = ty < gy ? ty : gy;
    uint32_t cz = tz < gz ? tz : gz;
    __unsafe_unretained id<MTLComputeCommandEncoder> e = (__bridge id<MTLComputeCommandEncoder>)enc;
    if (cx > 0 && cy > 0 && cz > 0 &&
        (gx % cx) == 0 && (gy % cy) == 0 && (gz % cz) == 0) {
        const MTLSize g = MTLSizeMake(gx / cx, gy / cy, gz / cz);
        const MTLSize t = MTLSizeMake(cx, cy, cz);
        const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
        if (imps != NULL) {
            imps->fn_disp_tg(e, @selector(dispatchThreadgroups:threadsPerThreadgroup:), g, t);
            return;
        }
        [e dispatchThreadgroups:g threadsPerThreadgroup:t];
        return;
    }
    const MTLSize g = MTLSizeMake(gx, gy, gz);
    const MTLSize t = MTLSizeMake(cx, cy, cz);
    const QsEncoderImpCache* imps = qs_resolve_eager_enc_imps(e);
    if (imps != NULL) {
        imps->fn_disp_th(e, @selector(dispatchThreads:threadsPerThreadgroup:), g, t);
        return;
    }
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
                    qs_record_cmdbuf_failure(done_cb, "Metal command buffer failed");
                }
                fn(ctx, status);
            }
        }];
        return 0;
    }
}

// Always checks `_Atomic dirty` and commits residency synchronously before `[b commit]`
// so no committed CB can outrun a pending `addAllocation`/`removeAllocation`.
// Safe without an inner `@autoreleasepool`: every Zig caller invokes this via `C.call`,
// which pushes and drains a pool (`packages/quickdevice/src/objc_pool.zig`).
QS_HIDDEN int qs_cmdbuf_commit(void* cb) {
    if (cb == NULL) {
        set_err("qs_cmdbuf_commit: null cb");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    qs_residency_commit_if_dirty(cs->rs);
    id<MTLCommandBuffer> b = (__bridge id<MTLCommandBuffer>)cs->cb;
    [b commit];
    return 0;
}

QS_HIDDEN int qs_cmdbuf_wait(void* cb, uint64_t spin_ns, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (out_gpu_start_s != NULL) *out_gpu_start_s = 0.0;
    if (out_gpu_end_s != NULL) *out_gpu_end_s = 0.0;
    if (cb == NULL) {
        set_err("qs_cmdbuf_wait: null cb");
        return -1;
    }
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    void* raw_cb = cs->cb;
    free(cs);
    int rc = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(raw_cb);
        // Polling saves the 80-150 us it takes to wake a blocked thread. The caller bounds it: a longer spin
        // burns a core, and under some loads macOS then holds the GPU at its low clock (#1244).
        if (spin_ns > 0) {
            const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            while (b.status < MTLCommandBufferStatusCompleted && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 < spin_ns) {
#ifdef QS_ENABLE_TEST_PROBES
                atomic_fetch_add_explicit(&g_wait_spin_polls, 1ULL, memory_order_release);
#endif
                for (int i = 0; i < 64; ++i) {
#if defined(__aarch64__) || defined(__arm64__)
                    __asm__ __volatile__("yield");
#else
                    __asm__ __volatile__("pause");
#endif
                }
            }
#ifdef QS_ENABLE_TEST_PROBES
            if (b.status < MTLCommandBufferStatusCompleted) {
                atomic_fetch_add_explicit(&g_wait_spin_bounded_exits, 1ULL, memory_order_release);
            }
#endif
        }
#ifdef QS_ENABLE_TEST_PROBES
        if (b.status < MTLCommandBufferStatusCompleted) {
            atomic_fetch_add_explicit(&g_wait_blocked, 1ULL, memory_order_release);
        }
#endif
        [b waitUntilCompleted];
        if (out_gpu_start_s != NULL) *out_gpu_start_s = b.GPUStartTime;
        if (out_gpu_end_s != NULL) *out_gpu_end_s = b.GPUEndTime;
        if (b.status != MTLCommandBufferStatusCompleted) {
            qs_record_cmdbuf_failure(b, "Metal command buffer failed");
            rc = -1;
        }
    }
    return rc;
}

QS_HIDDEN int qs_cmdbuf_commit_and_wait(void* cb, uint64_t spin_ns, double* out_gpu_start_s, double* out_gpu_end_s) {
    if (qs_cmdbuf_commit(cb) != 0) {
        qs_cmdbuf_release(cb);
        return -1;
    }
    return qs_cmdbuf_wait(cb, spin_ns, out_gpu_start_s, out_gpu_end_s);
}

QS_HIDDEN void qs_cmdbuf_release(void* cb) {
    if (cb == NULL) return;
    QsCmdBufState* cs = (QsCmdBufState*)cb;
    void* raw_cb = cs->cb;
    free(cs);
    @autoreleasepool {
        id<MTLCommandBuffer> b = (id<MTLCommandBuffer>)CFBridgingRelease(raw_cb);
        (void)b;
    }
}

/* Stock MLX CPU `simd::rsqrt(Simd<float, 8>)` uses Apple `<simd/simd.h>` `simd_precise_rsqrt`
 * on 4-wide NEON chunks (`accelerate_simd.h:126`, SDK `<simd/common.h>`). */
QS_HIDDEN void qs_simd_precise_rsqrt_f4(const float* in4, float* out4) {
    simd_float4 v = simd_make_float4(in4[0], in4[1], in4[2], in4[3]);
    simd_float4 r = simd_precise_rsqrt(v);
    out4[0] = r[0];
    out4[1] = r[1];
    out4[2] = r[2];
    out4[3] = r[3];
}
