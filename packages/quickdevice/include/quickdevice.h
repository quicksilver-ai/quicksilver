/*
 * quickdevice.h — Pinned C11 ABI for `libquickdevice.{dylib,so,a}`.
 *
 * Binary-compatible C header for consuming `quickdevice` from C, C++, Swift, Rust,
 * Python (ctypes/cffi), Go (cgo), `quickpack`, or Zig hosts.
 *
 * Rules:
 *   - Structs with a leading `uint32_t size` field grow only at the end.
 *   - `QsDeviceHandle*` is owned by the caller and MUST be released via `qs_device_free()`.
 *   - Strings returned by `qs_device_to_yaml()` and `qs_device_to_json()` are NUL-terminated
 *     UTF-8 heap allocations and MUST be released via `qs_device_free_string()`.
 *   - `QsDeviceMatchResult.mismatch_reason` points to static NUL-terminated text (do not free).
 */

#ifndef QUICKSILVER_QUICKDEVICE_H
#define QUICKSILVER_QUICKDEVICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_DEVICE_ABI_VERSION 2u

/* Probe flags for `qs_device_probe(flags)` */
#define QS_DEVICE_PROBE_DEFAULT    0u
#define QS_DEVICE_PROBE_NO_METAL   (1u << 0)
#define QS_DEVICE_PROBE_NO_OVERLAY (1u << 1)
#define QS_DEVICE_PROBE_NO_CUDA    (1u << 2)
#define QS_DEVICE_PROBE_NO_HOOKS   (1u << 3)

typedef struct QsDeviceHandle QsDeviceHandle;

typedef enum QsDeviceStatus {
    QS_DEVICE_OK              =  0,
    QS_DEVICE_ERR_INVALID_ARG = -1,
    QS_DEVICE_ERR_PARSE       = -2,
    QS_DEVICE_ERR_IO          = -3,
    QS_DEVICE_ERR_NOMEM       = -4,
    QS_DEVICE_ERR_PROBE       = -5,
    QS_DEVICE_ERR_NOT_FOUND   = -6,
    QS_DEVICE_ERR_FULL        = -7,
} QsDeviceStatus;

typedef enum QsDeviceVendor {
    QS_VENDOR_UNKNOWN = 0,
    QS_VENDOR_APPLE   = 1,
    QS_VENDOR_AMD     = 2,
    QS_VENDOR_NVIDIA  = 3,
    QS_VENDOR_INTEL   = 4,
} QsDeviceVendor;

typedef enum QsDeviceArch {
    QS_ARCH_UNKNOWN = 0,
    QS_ARCH_ARM64   = 1,
    QS_ARCH_X86_64  = 2,
} QsDeviceArch;

typedef enum QsDeviceOs {
    QS_OS_UNKNOWN = 0,
    QS_OS_MACOS   = 1,
    QS_OS_LINUX   = 2,
    QS_OS_WINDOWS = 3,
} QsDeviceOs;

typedef enum QsDeviceSkuTier {
    QS_SKU_UNKNOWN = 0,
    QS_SKU_BASE    = 1,
    QS_SKU_PRO     = 2,
    QS_SKU_MAX     = 3,
    QS_SKU_ULTRA   = 4,
} QsDeviceSkuTier;

typedef struct QsDeviceSummary {
    uint32_t size;                  /* sizeof(QsDeviceSummary) */
    uint32_t schema_version;
    uint8_t  vendor;                /* QsDeviceVendor */
    uint8_t  arch;                  /* QsDeviceArch */
    uint8_t  os;                    /* QsDeviceOs */
    uint8_t  unified_memory;        /* 0 or 1 */
    uint32_t gpu_cores;
    uint32_t cpu_cores;
    uint32_t vram_gb;
    uint32_t memory_bandwidth_gbs;
    uint32_t shared_mem_kb;
    uint32_t max_threads_per_group;
    uint32_t reserved;
} QsDeviceSummary;

typedef struct QsDeviceMatchResult {
    uint32_t    size;               /* sizeof(QsDeviceMatchResult) */
    uint32_t    specificity_score;
    uint8_t     matched;            /* 1 if matched, 0 otherwise */
    uint8_t     reserved[7];
    const char* mismatch_reason;    /* static NUL-terminated reason or NULL */
    size_t      mismatch_reason_len;
} QsDeviceMatchResult;

typedef struct QsDeviceCapabilities {
    uint32_t size;                          /* sizeof(QsDeviceCapabilities) */
    uint32_t wave_size;                     /* 0 = unknown */
    uint64_t max_buffer_bytes;              /* 0 = unknown */
    uint64_t recommended_working_set_bytes; /* 0 = unknown */
    uint32_t shared_mem_per_block_bytes;    /* 0 = unknown */
    uint32_t page_size;                     /* 0 = unknown */
    uint32_t api_version;                   /* (major << 16) | minor, 0 = unknown */
    uint16_t compute_capability_major;      /* 0 = unknown */
    uint16_t compute_capability_minor;      /* 0 = unknown */
    uint8_t  sku_tier;                      /* QsDeviceSkuTier */
    uint8_t  is_virtual;                    /* 0 or 1 */
    uint8_t  reserved[6];
} QsDeviceCapabilities;

/* Plugin-supplied capability report. Non-zero / non-empty fields populate only `.missing`
 * profile fields; conflicting with a hardware-detected field fails the probe closed and
 * records the field name in `qs_device_last_error()`. `compute_capability_minor` is applied
 * whenever `compute_capability_major != 0` (so 0 is valid minor when major is set).
 */
typedef struct QsDeviceProbeReport {
    uint32_t size;                          /* sizeof(QsDeviceProbeReport) */
    uint8_t  vendor;                        /* QsDeviceVendor (0 = omit) */
    uint8_t  unified_memory_known;          /* 1 to apply unified_memory */
    uint8_t  unified_memory;                /* 0 or 1 */
    uint8_t  is_virtual_known;              /* 1 to apply is_virtual */
    uint8_t  is_virtual;                    /* 0 or 1 */
    uint8_t  sku_tier;                      /* QsDeviceSkuTier (0 = omit) */
    uint16_t compute_capability_major;      /* 0 = omit */
    uint16_t compute_capability_minor;      /* applied whenever compute_capability_major != 0 */
    uint16_t reserved0;
    uint64_t max_buffer_bytes;              /* 0 = omit */
    uint64_t recommended_working_set_bytes; /* 0 = omit */
    uint32_t gpu_cores;                     /* 0 = omit */
    uint32_t vram_gb;                       /* 0 = omit */
    uint32_t shared_mem_kb;                 /* 0 = omit */
    uint32_t shared_mem_per_block_bytes;    /* 0 = omit */
    uint32_t max_threads_per_group;         /* 0 = omit */
    uint32_t wave_size;                     /* 0 = omit */
    uint32_t api_version;                   /* 0 = omit */
    uint32_t reserved1;
    char     chip[128];                     /* NUL-terminated, empty = omit */
    char     gpu_family[64];                /* NUL-terminated, empty = omit */
    char     gpu_arch[64];                  /* NUL-terminated, empty = omit */
    char     compile_target[64];            /* NUL-terminated, empty = omit */
    char     driver_version[64];            /* NUL-terminated, empty = omit */
    char     device_join_key[128];          /* NUL-terminated, empty = omit */
    char     endpoint[32];                  /* NUL-terminated, empty = omit */
    char     features_csv[256];             /* comma-separated feature names */
} QsDeviceProbeReport;

/* Out-of-tree backend probe callback. Return 0 when `out_report` was populated, non-zero to skip. */
typedef int (*QsDeviceProbeHookFn)(QsDeviceProbeReport* out_report, void* user_ctx);

/* ── Exported C11 Functions ────────────────────────────────────────────────── */

/* Return the calling thread's last error message, or "" when the previous
 * `qs_device_*` call on this thread succeeded.
 *
 * Follows the standard errno / GetLastError contract:
 *   - Every other `qs_device_*` call clears the calling thread's error on entry.
 *   - Every failing `qs_device_*` call records a non-empty NUL-terminated diagnostic.
 *   - `qs_device_last_error()` itself never clears the error; the returned pointer
 *     remains valid until the next `qs_device_*` call on the same thread (do not free).
 */
const char* qs_device_last_error(void);

uint32_t qs_device_abi_version(void);

/* Probe the current host hardware (and optionally overlay declared quickdevice.yaml).
 * Fails closed (returns NULL and records the reason in `qs_device_last_error()`) if a
 * registered plugin hook conflicts with a hardware-detected field or claims an unverified
 * hardware feature, or if an overlay violates the hardware-feature policy.
 */
QsDeviceHandle* qs_device_probe(uint32_t flags);

/* Parse a `quickdevice.yaml` document in memory. Returns NULL on parse error or OOM. */
QsDeviceHandle* qs_device_load_yaml(const char* yaml_ptr, size_t yaml_len);

/* Load a `quickdevice.yaml` file from disk. Returns NULL on I/O or parse error. */
QsDeviceHandle* qs_device_load_file(const char* path_z);

/* Free a `QsDeviceHandle` returned by `qs_device_probe` or `qs_device_load_*`. */
void qs_device_free(QsDeviceHandle* handle);

/* Serialize the profile to a heap-allocated NUL-terminated YAML string. Free with `qs_device_free_string`. */
char* qs_device_to_yaml(const QsDeviceHandle* handle, size_t* out_len);

/* Serialize the profile to a heap-allocated NUL-terminated JSON string. Free with `qs_device_free_string`. */
char* qs_device_to_json(const QsDeviceHandle* handle, size_t* out_len);

/* Release a string allocated by `qs_device_to_yaml` or `qs_device_to_json`. */
void qs_device_free_string(char* str);

/* Capability predicates: return 1 if present, 0 if absent, -1 on invalid argument. */
int qs_device_has_feature(const QsDeviceHandle* handle, const char* feature_ptr, size_t feature_len);
/* Like `qs_device_has_feature`, but returns 1 ONLY when backed by a live hardware probe
 * (Metal / CUDA / KFD) — never declared YAML, catalog, plugin hooks, or overlays.
 */
int qs_device_has_observed_feature(const QsDeviceHandle* handle, const char* feature_ptr, size_t feature_len);
int qs_device_has_endpoint(const QsDeviceHandle* handle, const char* endpoint_ptr, size_t endpoint_len);
int qs_device_has_tag(const QsDeviceHandle* handle, const char* tag_ptr, size_t tag_len);

/* Populate a POD summary struct for fast FFI inspection without parsing YAML/JSON. */
int qs_device_get_summary(const QsDeviceHandle* handle, QsDeviceSummary* out_summary);

/* Populate extended hardware capabilities (wave size, buffer limits, page size, API/CC). */
int qs_device_get_capabilities(const QsDeviceHandle* handle, QsDeviceCapabilities* out_caps);

/* Register an out-of-tree backend probe hook invoked during `qs_device_probe` (Origin.plugin).
 * Returns QS_DEVICE_OK (0), QS_DEVICE_ERR_INVALID_ARG (-1), or QS_DEVICE_ERR_FULL (-7).
 * A hook conflict or unverified hardware feature fails `qs_device_probe` closed (NULL) and
 * records the conflicting field/feature name in `qs_device_last_error()`.
 */
int qs_device_register_probe_hook(QsDeviceProbeHookFn hook, void* user_ctx);

/* Unregister a previously registered probe hook and wait until all in-flight probe hook calls
 * finish (safe to call immediately before `dlclose` from outside a hook). When called
 * re-entrantly from inside an active hook on the same thread (e.g. a one-shot hook removing
 * itself), removes the entry immediately without waiting; never `dlclose` from inside a hook.
 * Returns QS_DEVICE_OK (0) if removed, QS_DEVICE_ERR_NOT_FOUND (-6) if not registered, or
 * QS_DEVICE_ERR_INVALID_ARG (-1) on NULL hook.
 */
int qs_device_unregister_probe_hook(QsDeviceProbeHookFn hook, void* user_ctx);

/* Match a profile against a recipe YAML (or target-spec YAML).
 * Returns QS_DEVICE_OK (0) on successful evaluation (check out_result->matched),
 * or a negative QsDeviceStatus code on invalid args / parse error.
 */
int qs_device_match_yaml(
    const QsDeviceHandle* handle,
    const char* recipe_yaml_ptr,
    size_t recipe_yaml_len,
    QsDeviceMatchResult* out_result
);

/* ── Compile-Time 64-Bit ABI Layout Guards ─────────────────────────────────── */

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 201103L)
#if defined(__LP64__) || defined(_WIN64) || (UINTPTR_MAX == UINT64_MAX)
#ifdef __cplusplus
#define QD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QD_STATIC_ASSERT(sizeof(QsDeviceSummary) == 40, "QsDeviceSummary size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, schema_version) == 4, "QsDeviceSummary.schema_version offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, vendor) == 8, "QsDeviceSummary.vendor offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, gpu_cores) == 12, "QsDeviceSummary.gpu_cores offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, vram_gb) == 20, "QsDeviceSummary.vram_gb offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceSummary, max_threads_per_group) == 32, "QsDeviceSummary.max_threads_per_group offset mismatch");

QD_STATIC_ASSERT(sizeof(QsDeviceMatchResult) == 32, "QsDeviceMatchResult size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, specificity_score) == 4, "QsDeviceMatchResult.specificity_score offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, matched) == 8, "QsDeviceMatchResult.matched offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, mismatch_reason) == 16, "QsDeviceMatchResult.mismatch_reason offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceMatchResult, mismatch_reason_len) == 24, "QsDeviceMatchResult.mismatch_reason_len offset mismatch");

QD_STATIC_ASSERT(sizeof(QsDeviceCapabilities) == 48, "QsDeviceCapabilities size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, size) == 0, "QsDeviceCapabilities.size offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, wave_size) == 4, "QsDeviceCapabilities.wave_size offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, max_buffer_bytes) == 8, "QsDeviceCapabilities.max_buffer_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, recommended_working_set_bytes) == 16, "QsDeviceCapabilities.recommended_working_set_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, shared_mem_per_block_bytes) == 24, "QsDeviceCapabilities.shared_mem_per_block_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, page_size) == 28, "QsDeviceCapabilities.page_size offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, api_version) == 32, "QsDeviceCapabilities.api_version offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, compute_capability_major) == 36, "QsDeviceCapabilities.compute_capability_major offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, compute_capability_minor) == 38, "QsDeviceCapabilities.compute_capability_minor offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, sku_tier) == 40, "QsDeviceCapabilities.sku_tier offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, is_virtual) == 41, "QsDeviceCapabilities.is_virtual offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceCapabilities, reserved) == 42, "QsDeviceCapabilities.reserved offset mismatch");

QD_STATIC_ASSERT(sizeof(QsDeviceProbeReport) == 864, "QsDeviceProbeReport size mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, size) == 0, "QsDeviceProbeReport.size offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, vendor) == 4, "QsDeviceProbeReport.vendor offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, unified_memory_known) == 5, "QsDeviceProbeReport.unified_memory_known offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, unified_memory) == 6, "QsDeviceProbeReport.unified_memory offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, is_virtual_known) == 7, "QsDeviceProbeReport.is_virtual_known offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, is_virtual) == 8, "QsDeviceProbeReport.is_virtual offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, sku_tier) == 9, "QsDeviceProbeReport.sku_tier offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, compute_capability_major) == 10, "QsDeviceProbeReport.compute_capability_major offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, compute_capability_minor) == 12, "QsDeviceProbeReport.compute_capability_minor offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, reserved0) == 14, "QsDeviceProbeReport.reserved0 offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, max_buffer_bytes) == 16, "QsDeviceProbeReport.max_buffer_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, recommended_working_set_bytes) == 24, "QsDeviceProbeReport.recommended_working_set_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, gpu_cores) == 32, "QsDeviceProbeReport.gpu_cores offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, vram_gb) == 36, "QsDeviceProbeReport.vram_gb offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, shared_mem_kb) == 40, "QsDeviceProbeReport.shared_mem_kb offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, shared_mem_per_block_bytes) == 44, "QsDeviceProbeReport.shared_mem_per_block_bytes offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, max_threads_per_group) == 48, "QsDeviceProbeReport.max_threads_per_group offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, wave_size) == 52, "QsDeviceProbeReport.wave_size offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, api_version) == 56, "QsDeviceProbeReport.api_version offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, reserved1) == 60, "QsDeviceProbeReport.reserved1 offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, chip) == 64, "QsDeviceProbeReport.chip offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, gpu_family) == 192, "QsDeviceProbeReport.gpu_family offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, gpu_arch) == 256, "QsDeviceProbeReport.gpu_arch offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, compile_target) == 320, "QsDeviceProbeReport.compile_target offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, driver_version) == 384, "QsDeviceProbeReport.driver_version offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, device_join_key) == 448, "QsDeviceProbeReport.device_join_key offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, endpoint) == 576, "QsDeviceProbeReport.endpoint offset mismatch");
QD_STATIC_ASSERT(offsetof(QsDeviceProbeReport, features_csv) == 608, "QsDeviceProbeReport.features_csv offset mismatch");
#undef QD_STATIC_ASSERT
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* QUICKSILVER_QUICKDEVICE_H */
