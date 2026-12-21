// SPDX-License-Identifier: Apache-2.0
/*
 * qd_observe.h — Single-owner hardware observation C ABI for `quickdevice` and Quicksilver runtime.
 *
 * Plain C (no Objective-C / Metal headers) so Zig imports via `b.addTranslateC` on all targets
 * and pins `QdObservation` layout once at comptime.
 *
 * All functions have hidden visibility (`__attribute__((visibility("hidden")))`) and define
 * no Objective-C classes, so multiple shared libraries (e.g. `libquicksilver` and
 * `libquickmetal`) can safely coexist in one process.
 */

#ifndef QUICKDEVICE_OBSERVE_H
#define QUICKDEVICE_OBSERVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define QD_OBSERVE_HIDDEN __attribute__((visibility("hidden")))
#else
#define QD_OBSERVE_HIDDEN
#endif

/*
 * Raw observed hardware facts for one Metal device and host OS.
 * Contains ZERO derived capability decisions; all capability rules live in
 * `packages/quickdevice/src/capability.zig`.
 */
typedef struct QdObservation {
    char name[128];
    char arch_name[64];
    uint64_t registry_id;
    uint64_t max_buffer_length;
    uint64_t recommended_working_set_size;
    uint64_t memory_size_bytes;
    uint32_t max_threadgroup_memory_length;
    uint32_t max_threads_per_threadgroup;
    uint32_t gpu_cores;
    uint32_t iogpu_resource_limit;
    uint32_t os_major;
    uint32_t os_minor;
    uint32_t os_patch;
    uint8_t has_unified_memory;
    uint8_t supports_apple7;
    uint8_t supports_apple8;
    uint8_t supports_apple9;
    uint8_t supports_apple10;
    uint8_t supports_metal3;
    uint8_t supports_residency_sets;
    /* Raw @available(macOS ...) OS capability bands (matches MLX's OS-version mechanism). */
    uint8_t os_at_least_macos_15;
    uint8_t os_at_least_macos_26;
    uint8_t os_at_least_macos_26_2;
    uint8_t os_at_least_macos_27;
    uint8_t _pad0;
    uint32_t _pad1;
} QdObservation;

/* Lazily observes MTLCreateSystemDefaultDevice() and host OS version. Returns 0 on success, -1 if unavailable. */
QD_OBSERVE_HIDDEN int qd_observe(QdObservation* out_obs);

/* Observes an already-retained `id<MTLDevice>` handle and host OS version. Returns 0 on success, -1 on null arg. */
QD_OBSERVE_HIDDEN int qd_observe_device(void* dev, QdObservation* out_obs);

/* Enumerates all Metal GPUs on macOS via MTLCopyAllDevices() into out_obs[0..max_obs].
 * Writes the number of populated entries (<= max_obs) to *out_count and, when non-NULL,
 * the raw MTLCopyAllDevices().count total to *out_total_count. Returns 0 on success, -1 on invalid args. */
QD_OBSERVE_HIDDEN int qd_observe_all(
    QdObservation* out_obs,
    size_t max_obs,
    size_t* out_count,
    size_t* out_total_count);

/* Parses a dotted OS product version string ("26.2.1", "26.2", "15") into (major, minor, patch). */
QD_OBSERVE_HIDDEN void qd_observe_parse_os_version(
    const char* version_str,
    uint32_t* out_major,
    uint32_t* out_minor,
    uint32_t* out_patch);

#ifdef __cplusplus
}
#endif

#endif /* QUICKDEVICE_OBSERVE_H */
