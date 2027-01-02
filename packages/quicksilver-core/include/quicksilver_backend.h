// Quicksilver Dynamic Backend Extension C ABI (`QS_BACKEND_ABI_VERSION = 8`).
//
// Every GPU engine backend (`quickmetal`, `quickcuda`, `quickrdna4`,
// `quickhip`) compiles as an independent shared library (`.dylib` / `.so`) installed
// by `quickpack` (`qpk`) into `.quickpack/backends/` and discovered via `QUICKSILVER_BACKEND_PATH`.
//
// A backend extension exports a single versioned C symbol:
//   int qs_backend_plugin_init_v3(
//       QsBackendVTable* out_vt,
//       uint32_t out_cap,
//       uint32_t* out_written,
//       uint32_t* out_abi_version);
// Returning 0 copies the backend's VTable into the host-owned buffer and registers it into
// Quicksilver's BackendRegistry. The host never reads a vtable pointer into plugin memory,
// and never calls the legacy unversioned `qs_backend_plugin_init` symbol (refusing ABI-2
// plugins with PluginAbiMismatch by symbol presence alone).
//
// All backend kinds (Metal, CUDA, RDNA4, HIP) load under QS_BACKEND_ABI_VERSION
// when struct_size matches and every mandatory vtable slot for that kind is non-null.
// Plugins built for an older ABI or missing mandatory slots fail closed with
// PluginAbiMismatch and never fall back silently to a built-in backend.

#ifndef QUICKSILVER_BACKEND_H
#define QUICKSILVER_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Bump QS_BACKEND_ABI_VERSION in the same PR for any change to the invocation contract or layout.
#define QS_BACKEND_ABI_VERSION 8u

// Configuration flags passed to `device_init_default`.
// Non-RDNA backends (Metal, CUDA, HIP) currently define no flags and MUST refuse any
// non-zero `flags` bit with `QS_BACKEND_INIT_ERR_CONFIG`.
//
// RDNA4/HSA (`QS_BACKEND_RDNA4_HSA`) flag layout (ABI v8, 8-byte struct unchanged):
// - Bits 0..1: required transport selector (`0` = unspecified/legacy host, refused with
//   `QS_BACKEND_INIT_ERR_CONFIG`; `1` = auto, `2` = pm4, `3` = aql).
// - Bit 2 (`QS_BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET`): numeric `ROCR_VISIBLE_DEVICES`
//   first-token GPU ordinal (`0..65535`) encoded in bits 16..31.
// - Bit 3 (`QS_BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC`): `ROCR_VISIBLE_DEVICES`
//   was set to a non-numeric value (mutually exclusive with bit 2).
// - Bits 4..15: reserved (`0`); bits 16..31 MUST be `0` when bit 2 is clear.
#define QS_BACKEND_CONFIG_RDNA_TRANSPORT_MASK          0x3u
#define QS_BACKEND_CONFIG_RDNA_TRANSPORT_UNSPECIFIED   0u
#define QS_BACKEND_CONFIG_RDNA_TRANSPORT_AUTO          1u
#define QS_BACKEND_CONFIG_RDNA_TRANSPORT_PM4           2u
#define QS_BACKEND_CONFIG_RDNA_TRANSPORT_AQL           3u
#define QS_BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET        (1u << 2)
#define QS_BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC (1u << 3)
#define QS_BACKEND_CONFIG_FLAG_RDNA_AQL_ORDINAL_SET    (1u << 4)
#define QS_BACKEND_CONFIG_RDNA_AQL_ORDINAL_SHIFT       8u
#define QS_BACKEND_CONFIG_RDNA_AQL_ORDINAL_MASK        0x0000FF00u
#define QS_BACKEND_CONFIG_RDNA_ORDINAL_SHIFT           16u
#define QS_BACKEND_CONFIG_RDNA_ORDINAL_MASK            0xFFFF0000u
#define QS_BACKEND_CONFIG_RDNA_RESERVED_MASK           0x000000E0u

typedef struct QsBackendConfig {
    uint32_t flags;
    // Metal language version encoded as `(major << 16) | minor`.
    // For the built-in Metal backend, 0 lets the backend observe/compute its default.
    // For Metal backend plugins, `packages/quicksilver-core/backend/registry.zig` (`callDeviceInitDefault`) derives
    // this field from the host observation via `capability.metalLanguageVersion(host_obs)` when
    // the caller passes 0, and fails device creation with `PluginAbiMismatch` if the plugin's
    // reported raw observation derives a different Metal language version.
    // Non-Metal backends ignore this field (0).
    uint32_t metal_language_version;
} QsBackendConfig;

// Typed return codes for `device_init_default`.
typedef enum QsBackendInitRc {
    QS_BACKEND_INIT_OK = 0,
    QS_BACKEND_INIT_ERR_NO_DEVICE = -1,
    QS_BACKEND_INIT_ERR_DEVICE_INFO = -2,
    QS_BACKEND_INIT_ERR_CONFIG = -3,
    QS_BACKEND_INIT_ERR_UNSUPPORTED = -4,
} QsBackendInitRc;

// Typed return codes for `enc_set_buffers` and `enc_replay_batch`.
typedef enum QsBackendReplayRc {
    QS_BACKEND_RC_OK = 0,
    QS_BACKEND_RC_BAD_ARG = -1,
    QS_BACKEND_RC_SLOT_OVERFLOW = -2,
    QS_BACKEND_RC_BAD_SHAPE = -3,
} QsBackendReplayRc;

// Barrier modes for `enc_replay_batch`.
typedef enum QsBackendBarrierMode {
    QS_BACKEND_BARRIER_SCHEDULED = 0,
    QS_BACKEND_BARRIER_NONE = 1,
    QS_BACKEND_BARRIER_ALL = 2,
} QsBackendBarrierMode;

#ifndef QS_BACKEND_KIND_DEFINED
#define QS_BACKEND_KIND_DEFINED
typedef enum QsBackendKind {
    QS_BACKEND_METAL = 0,
    QS_BACKEND_CUDA = 1,
    QS_BACKEND_HIP = 2,
    QS_BACKEND_RDNA4_HSA = 3,
} QsBackendKind;
#endif

typedef enum QsMatrixAccel {
    QS_ACCEL_NONE = 0,
    QS_ACCEL_APPLE_SIMDGROUP = 1,
    QS_ACCEL_APPLE_NAX = 2,
    QS_ACCEL_NVIDIA_WMMA = 3,
    QS_ACCEL_AMD_RDNA4_WMMA = 4,
    QS_ACCEL_AMD_MFMA = 5,
} QsMatrixAccel;

typedef enum QsMemoryDomain {
    QS_MEM_UNIFIED_SHARED = 0,
    QS_MEM_DEVICE_LOCAL = 1,
    QS_MEM_HOST_PINNED = 2,
} QsMemoryDomain;

typedef enum QsKernelLang {
    QS_LANG_MSL = 0,
    QS_LANG_CUDA_C = 1,
    QS_LANG_PTX = 2,
    QS_LANG_HIP_C = 3,
    QS_LANG_HSACO = 4,
    QS_LANG_METALLIB = 5,
    QS_LANG_CUBIN = 6,
} QsKernelLang;

// Kernel compilation math policy passed to `kernel_compile` / `kernel_compile_fc`.
// Single C owner mirrored by `quicksilver.MathMode` (`packages/quicksilver-core/backend/math_mode.zig`).
// Value 2 (formerly the deleted relaxed mode) is reserved and never reused;
// `QS_MATH_MLX_SAFE` (3) and `QS_MATH_MLX_STOCK` (4) are Metal-only.
typedef enum QsMathMode {
    QS_MATH_FAST = 0,
    QS_MATH_PRECISE = 1,
    /* 2 reserved (deleted relaxed mode; never reused) */
    QS_MATH_MLX_SAFE = 3,
    QS_MATH_MLX_STOCK = 4,
} QsMathMode;

typedef struct QsBackendDeviceInfo {
    uint8_t backend;
    char name[128];
    char arch_name[64];
    uint64_t max_buffer_bytes;
    uint64_t recommended_working_set_bytes;
    uint64_t memory_size_bytes;
    uint32_t shared_mem_per_block_bytes;
    uint32_t max_threads_per_block;
    uint32_t warp_size;
    uint32_t api_version;
    uint32_t iogpu_resource_limit;
    uint32_t gpu_core_count;
    uint32_t os_major;
    uint32_t os_minor;
    uint32_t os_patch;
    uint8_t has_unified_memory;
    uint8_t matrix_accel;
    uint8_t supports_apple7;
    uint8_t supports_apple8;
    uint8_t supports_apple9;
    uint8_t supports_apple10;
    uint8_t supports_metal3;
    uint8_t supports_residency_sets;
    uint8_t os_at_least_macos_15;
    uint8_t os_at_least_macos_26;
    uint8_t os_at_least_macos_26_2;
    uint8_t os_at_least_macos_27;
} QsBackendDeviceInfo;

typedef struct QsBackendRawBuffer {
    void* raw;
    uint8_t* host_ptr;
    size_t len;
    uint8_t domain;
} QsBackendRawBuffer;

typedef struct QsBackendCompiledKernel {
    void* raw;
    uint32_t max_threads_per_block;
    uint32_t warp_size;
    // Bitmask of buffer binding slots (0..30) with write access reported by backend reflection
    // when `has_written_slots == 1`. Must be 0 (unavailable / fail-closed) or 1; any other
    // value is refused with PluginAbiMismatch.
    uint32_t written_slots;
    uint8_t has_written_slots;
    uint8_t _pad[3];
} QsBackendCompiledKernel;

typedef enum QsBackendFnConstantKind {
    QS_BACKEND_FN_CONSTANT_BOOL = 0,
    QS_BACKEND_FN_CONSTANT_INT32 = 1,
    QS_BACKEND_FN_CONSTANT_UINT32 = 2,
} QsBackendFnConstantKind;

// One Metal `[[function_constant(index)]]` value. A bool holds 0 or 1.
typedef struct QsBackendFnConstant {
    uint16_t index;
    uint8_t kind; // QsBackendFnConstantKind
    uint8_t _pad;
    uint32_t value;
} QsBackendFnConstant;

// One entry in a precompiled library manifest mapping `(source_sha256, lang_ver, math_mode)`
// to a shared precompiled library archive (e.g. one `.metallib`).
typedef struct QsBackendPrecompiledEntry {
    uint8_t source_sha256[32];
    uint32_t lang_ver;
    int32_t math_mode; // QsMathMode
} QsBackendPrecompiledEntry;

typedef struct QsBackendTiming {
    double start_s;
    double end_s;
} QsBackendTiming;

typedef struct QsBackendReplayCmd {
    void* pso;
    uint32_t binding_start;
    uint8_t binding_count;
    uint8_t barrier_before;
    uint8_t use_threadgroups;
    uint8_t _pad0;
    uint32_t grid[3];
    uint32_t tg[3];
    size_t tgmem_len;
    uint32_t tgmem_idx;
    uint32_t _pad1;
} QsBackendReplayCmd;

typedef struct QsBackendReplayBind {
    void* mtl_buf;
    size_t offset_or_len;
    // For kind == 1 (inline_bytes): byte offset into `bytes_pool`.
    // For kind == 2 (patch_tensor): recorded inline `span_len` (0 = full `inline_len`).
    uint32_t bytes_pool_off;
    uint16_t patch_id;
    uint8_t slot;
    uint8_t kind; // 0=buffer, 1=inline_bytes, 2=patch_tensor
} QsBackendReplayBind;

typedef struct QsBackendReplayPatchTensor {
    void* mtl_buf;
    size_t byte_offset;
    // Non-NULL when patching inline scalar/parameter bytes (`mtl_buf == NULL`, `<= 4096 B`, #484).
    // Setting both `mtl_buf != NULL` and `inline_ptr != NULL` is invalid (`QS_BACKEND_RC_BAD_SHAPE`).
    const uint8_t* inline_ptr;
    size_t inline_len;
} QsBackendReplayPatchTensor;

// Command-buffer completion status indicating the backend could not prove the GPU stopped
// executing (e.g. a completion-thread or sync failure). Holds remain elevated (safe leak),
// every touched HoldContext becomes permanently lost (reuse waits on holds with gpu_holds > 0
// return CommandBufferExecutionFailed; recreate the Context to recover), and the callback still
// runs with this status so stream epochs never hang.
// Terminal GPU faults (such as Metal MTLCommandBufferStatusError) use other non-zero values
// (e.g. -1) and drop holds normally without marking the context lost.
#define QS_BACKEND_CMD_STATUS_NOT_TERMINAL (-2)

// Command-buffer completion callback installed via `cmd_add_completed_handler`.
// `status == 0` indicates successful GPU completion; `QS_BACKEND_CMD_STATUS_NOT_TERMINAL` (-2)
// indicates unproven completion (context lost); any other non-zero value indicates a terminal GPU fault.
//
// Invocation contract (required for every backend plugin):
// - If `cmd_add_completed_handler` returned 0 AND `cmd_commit_async` returned 0, the backend MUST
//   invoke `fn(ctx, status)` EXACTLY ONCE, on any thread (possibly before `cmd_commit_async` returns).
// - If `cmd_commit_async` returned non-zero (failed commit), nothing of the command buffer can still
//   run on the GPU, and the backend MUST NEVER invoke `fn`. The runtime frees `ctx` immediately on
//   commit failure; invoking a pending handler causes a use-after-free and double-completes the
//   stream epoch. If launches are in the queue and the GPU cannot be proven done with them, the
//   commit MUST return 0, `fn` gets QS_BACKEND_CMD_STATUS_NOT_TERMINAL and `cmd_wait` the error.
// - If a command buffer that was never committed is released via `cmd_release`, the backend invokes
//   `fn` only if its launches are in the queue and the GPU cannot be proven done with them: before
//   `cmd_release` returns, on the calling thread, with QS_BACKEND_CMD_STATUS_NOT_TERMINAL. The
//   runtime frees the memory of the command buffer after `cmd_release` in every other case.
typedef void (*QsBackendCmdCompletedFn)(void* ctx, int status);

typedef struct QsBackendVTable {
    uint32_t struct_size;
    uint8_t kind;          // QsBackendKind
    char name[64];         // NUL-terminated inline name, e.g. "quickmetal", "quickcuda"
    char version[32];      // NUL-terminated inline version, e.g. "0.1.0"

    // Device & Stream lifecycle (returns QsBackendInitRc / 0 on success, non-zero on error).
    // `device_init_default` validates `cfg->flags` (refusing unknown bits with
    // `QS_BACKEND_INIT_ERR_CONFIG`), initializes the device, and only after device creation
    // succeeds latches backend-side config flags (returning `QS_BACKEND_INIT_ERR_CONFIG` on conflict).
    int (*device_init_default)(const QsBackendConfig* cfg, QsBackendDeviceInfo* out_info, void** out_dev);
    void (*device_release)(void* dev);
    // Optional (mandatory for QS_BACKEND_METAL): writes NUL-terminated architecture name, returns length or <0.
    int (*device_arch_name)(void* dev, char* out_buf, size_t cap);
    // Optional (mandatory for QS_BACKEND_METAL): start/stop a GPU capture on `dev`.
    // Empty or NULL `path` captures without an output URL; returns 0 on success, non-zero on error.
    int (*capture_start)(void* dev, const char* path);
    void (*capture_stop)(void* dev);
    int (*stream_create)(void* dev, void** out_stream);
    void (*stream_release)(void* stream);

    // Optional stream residency hooks (mandatory for QS_BACKEND_METAL; all-or-none for every
    // backend kind — providing a partial subset is refused at load with PluginAbiMismatch).
    // Callers invoke `residency_commit` explicitly after removals before purging/freeing buffers,
    // and dirty residency sets are also committed once per command-buffer commit.
    void (*residency_add)(void* stream, void* buf);
    void (*residency_remove)(void* stream, void* buf);
    void (*residency_commit)(void* stream);

    // Buffers & transfers
    int (*buffer_alloc)(void* dev, size_t len, uint8_t domain, QsBackendRawBuffer* out_buf);
    int (*buffer_wrap_host_nocopy)(void* dev, void* aligned_ptr, size_t aligned_len, void** out_buf);
    void* (*buffer_retain)(void* buf);
    void (*buffer_release)(void* buf);
    int (*copy_h2d)(
        void* stream,
        void* dst_buf,
        uint8_t* dst_host_ptr,
        size_t dst_len,
        size_t dst_off,
        const uint8_t* src,
        size_t len);
    int (*copy_d2h)(
        void* stream,
        uint8_t* dst,
        size_t len,
        void* src_buf,
        const uint8_t* src_host_ptr,
        size_t src_len,
        size_t src_off);

    // Kernels
    int (*kernel_compile)(
        void* dev,
        uint8_t lang, // QsKernelLang
        const char* source,
        size_t source_len,
        const char* fn_name_z,
        int32_t math_mode, // QsMathMode
        QsBackendCompiledKernel* out_kernel);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused): `kernel_compile` with
    // function-constant values. `constants` holds `n_constants` >= 1 entries (at most 8),
    // with no index repeated.
    int (*kernel_compile_fc)(
        void* dev,
        uint8_t lang, // QsKernelLang
        const char* source,
        size_t source_len,
        const char* fn_name_z,
        int32_t math_mode, // QsMathMode
        const QsBackendFnConstant* constants,
        uint32_t n_constants,
        QsBackendCompiledKernel* out_kernel);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused): register one precompiled
    // library archive (`bytes`, `len`) with its manifest (`entries`, `n_entries`) into the
    // process-wide precompiled registry. `bytes` MUST remain valid for the lifetime of the
    // process (e.g. static `@embedFile` storage). All manifest entries share a single backend
    // library handle per `(dev, bytes, len)`.
    int (*kernel_register_precompiled)(
        void* dev,
        const uint8_t* bytes,
        size_t len,
        const QsBackendPrecompiledEntry* entries,
        size_t n_entries);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused): inspect runtime-compiled
    // (non-precompiled JIT) kernel count and entry name at `index`. Writes total count to
    // `*out_total` and NUL-terminated function name into `out_buf[0..cap]`, returning name length.
    size_t (*kernel_runtime_compile_entry)(
        void* dev,
        uint64_t index,
        uint64_t* out_total,
        char* out_buf,
        size_t cap);
    void (*kernel_release)(void* kernel);

    // Events
    int (*event_create)(void* dev, void** out_ev);
    void (*event_release)(void* ev);
    uint64_t (*event_value)(void* ev);
    void (*event_signal_cpu)(void* ev, uint64_t value);

    // Command stream & compute encoder.
    // Ownership: `cmd_wait`, `cmd_commit_and_wait`, and `cmd_release` consume `cmd` on every path
    // (success or error); callers must not use or release `cmd` again afterward.
    // `cmd_release` after `cmd_commit_async` drops the handle without waiting and does not
    // guarantee that encoded buffers stay live until GPU completion.
    int (*cmd_begin)(void* stream, int unretained, void** out_cmd);
    int (*cmd_wait_event)(void* cmd, void* ev, uint64_t value);
    int (*cmd_signal_event)(void* cmd, void* ev, uint64_t value);
    int (*cmd_begin_compute)(void* cmd, void** out_enc);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused).
    int (*cmd_begin_compute_concurrent)(void* cmd, void** out_enc);
    void (*enc_set_kernel)(void* enc, void* kernel);
    void (*enc_set_buffer)(void* enc, void* buf, size_t offset, uint32_t slot);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused); returns QsBackendReplayRc.
    int (*enc_set_buffers)(void* enc, void* const* bufs, const size_t* offsets, uint32_t start_slot, uint32_t count);
    // Optional (mandatory for QS_BACKEND_METAL, NULL if unused); returns QsBackendReplayRc.
    // Checked-overflow & inline-patch contract (`#1155`, `#484`): for every `.patch_tensor` bind,
    // implementations MUST reject `mtl_buf != NULL && inline_ptr != NULL` with `QS_BACKEND_RC_BAD_SHAPE`,
    // check `patches[b->patch_id].byte_offset + b->offset_or_len` for `size_t` overflow on buffer
    // patches, and on inline patches (`mtl_buf == NULL && inline_ptr != NULL`) bounds-check
    // `b->offset_or_len` and `span_len = b->bytes_pool_off` against `inline_len` before `setBytes`.
    int (*enc_replay_batch)(
        void* enc,
        const QsBackendReplayCmd* cmds,
        uint32_t n_cmds,
        const QsBackendReplayBind* binds,
        uint32_t n_binds,
        const uint8_t* bytes_pool,
        size_t bytes_pool_len,
        const QsBackendReplayPatchTensor* patches,
        uint32_t n_patches,
        uint8_t barrier_mode);
    void (*enc_set_bytes)(void* enc, const void* ptr, size_t len, uint32_t slot);
    void (*enc_set_shared_mem)(void* enc, size_t len, uint32_t slot);
    void (*enc_barrier)(void* enc);
    void (*enc_launch_blocks)(void* enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz);
    void (*enc_launch_threads)(void* enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz);
    void (*enc_end)(void* enc);
    // Mandatory for all backend kinds (NULL is refused at plugin load with PluginAbiMismatch).
    // Returns 0 on success; see `QsBackendCmdCompletedFn` for the exact-once invocation contract
    // (runs once per CB whose `cmd_commit_async` returned 0, possibly before commit returns, on any
    // thread; never runs on a failed `cmd_commit_async`, and on an uncommitted `cmd_release` only if
    // the GPU cannot be proven done with launches that are already in the queue).
    int (*cmd_add_completed_handler)(void* cmd, QsBackendCmdCompletedFn fn, void* ctx);
    int (*cmd_commit_async)(void* cmd);
    // `cmd_wait` MUST return 0 only when the completion handler's terminal `status` is 0
    // (never 0 on a GPU fault or `QS_BACKEND_CMD_STATUS_NOT_TERMINAL`).
    // Polls for at most `spin_ns` nanoseconds before it blocks; 0 blocks at once. The host sets it per
    // command buffer. It is a hint: a backend that cannot poll ignores it.
    int (*cmd_wait)(void* cmd, uint64_t spin_ns, QsBackendTiming* out_timing);
    int (*cmd_commit_and_wait)(void* cmd, uint64_t spin_ns, QsBackendTiming* out_timing);
    void (*cmd_release)(void* cmd);

    // Copy-out last error string into host-owned `buf` of capacity `cap`.
    // Always NUL-terminates `buf` when `cap > 0` and returns the message length excluding NUL.
    size_t (*last_error)(char* buf, size_t cap);
} QsBackendVTable;

// Exported symbol `"qs_backend_plugin_init_v3"` MUST be a code symbol inside the plugin image
// (verified via `acceptCode` before calling) matching `QsBackendPluginInitFn`.
// Legacy ABI-2 plugins exporting only `"qs_backend_plugin_init"` are refused with
// `PluginAbiMismatch` without ever calling the old symbol.
// The host passes a zeroed host buffer (`out_vt`, `out_cap = sizeof(QsBackendVTable)`).
// On return 0, the plugin writes `*out_written = sizeof(QsBackendVTable)`,
// `*out_abi_version = QS_BACKEND_ABI_VERSION`, and copies its `QsBackendVTable` into `*out_vt`.
typedef int (*QsBackendPluginInitFn)(
    QsBackendVTable* out_vt,
    uint32_t out_cap,
    uint32_t* out_written,
    uint32_t* out_abi_version);

// Core runtime C ABI for loading & querying backend extensions.
// Naming rule: `path_z`'s basename declares the backend kind before the library is opened.
// Recognized names are the catalog stems (`libquick<kind>`, `quick<kind>`, or
// `libquicksilver_backend_<kind>` for kind in {metal, cuda, hip, rdna4}) with suffix
// `.dylib`, `.so`, or `.so.N[.M...]`. Unrecognized names are refused before `dlopen`
// (returning -1 with a caller diagnostic, without recording a discovery failure).
// A library whose `QsBackendVTable.kind` disagrees with its filename's declared kind is
// refused with `PluginAbiMismatch` and recorded as a load failure under the declared kind.
int qs_backend_load(const char* path_z);
int qs_backend_discover(void);
int qs_backend_is_loaded(uint8_t backend_kind);
const char* qs_backend_name(uint8_t backend_kind);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_BACKEND_H
