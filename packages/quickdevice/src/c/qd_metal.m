// Objective-C ARC Metal GPU probe helper for `quickdevice`.
// - Hidden symbol visibility (safe inside shared/static libraries).
// - Drains its own @autoreleasepool on every call.
// - Never executes at load time; only called when `qd_metal_probe()` is invoked.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qd_metal.h"

#include <stdio.h>
#include <string.h>

static uint32_t qd_detect_language_version(void) {
    if (@available(macOS 27, *)) {
        return (4u << 16) | 1u;
    }
    if (@available(macOS 26, *)) {
        return (4u << 16);
    }
    if (@available(macOS 15, *)) {
        return (3u << 16) | 2u;
    }
    if (@available(macOS 14, *)) {
        return (3u << 16) | 1u;
    }
    return (3u << 16);
}

static uint32_t qd_detect_apple_family(id<MTLDevice> dev, const char* name) {
    // MTLGPUFamilyApple10 == 1010, Apple9 == 1009, Apple8 == 1008, Apple7 == 1007.
    // Using numeric casts ensures compilation across macOS 14/15/26 SDKs.
    if ([dev supportsFamily:(MTLGPUFamily)1010] || (name != NULL && strstr(name, "M5") != NULL)) {
        return 10u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1009] ||
        (name != NULL && (strstr(name, "M4") != NULL || strstr(name, "M3") != NULL))) {
        return 9u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1008] || (name != NULL && strstr(name, "M2") != NULL)) {
        return 8u;
    }
    if ([dev supportsFamily:(MTLGPUFamily)1007] || (name != NULL && strstr(name, "M1") != NULL)) {
        return 7u;
    }
    return 0u;
}

static void qd_fill_metal_info(id<MTLDevice> dev, QdMetalInfo* out_info) {
    memset(out_info, 0, sizeof(*out_info));
    const char* nm = (dev.name != nil && dev.name.UTF8String != NULL)
                         ? dev.name.UTF8String
                         : "Apple GPU";
    snprintf(out_info->name, sizeof(out_info->name), "%s", nm);
    out_info->registry_id = (uint64_t)dev.registryID;
    out_info->max_buffer_length = (uint64_t)dev.maxBufferLength;
    out_info->recommended_working_set_size = (uint64_t)dev.recommendedMaxWorkingSetSize;
    out_info->max_threadgroup_memory_length = (uint32_t)dev.maxThreadgroupMemoryLength;
    out_info->max_threads_per_threadgroup = (uint32_t)dev.maxThreadsPerThreadgroup.width;
    out_info->language_version = qd_detect_language_version();
    out_info->apple_family = qd_detect_apple_family(dev, nm);
    out_info->has_unified_memory = dev.hasUnifiedMemory ? 1u : 0u;
    out_info->supports_metal4 = (out_info->language_version >= (4u << 16)) ? 1u : 0u;
    out_info->supports_nax = (out_info->supports_metal4 != 0u && [dev supportsFamily:(MTLGPUFamily)1010]) ? 1u : 0u;
    out_info->supports_bfloat = (out_info->apple_family >= 9u) ? 1u : 0u;
}

QD_HIDDEN int qd_metal_probe(QdMetalInfo* out_info) {
    if (out_info == NULL) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return -1;
        }
        qd_fill_metal_info(dev, out_info);
        return 0;
    }
}

QD_HIDDEN int qd_metal_probe_all(QdMetalInfo* out_infos, size_t max_infos, size_t* out_count) {
    if (out_count == NULL || (max_infos > 0 && out_infos == NULL)) {
        return -1;
    }
    *out_count = 0;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (devices == nil || devices.count == 0) {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def != nil && max_infos > 0) {
                qd_fill_metal_info(def, &out_infos[0]);
                *out_count = 1;
            }
            return 0;
        }
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        uint64_t def_id = (def != nil) ? (uint64_t)def.registryID : 0u;

        size_t n = 0;
        for (id<MTLDevice> dev in devices) {
            if (n >= max_infos) break;
            qd_fill_metal_info(dev, &out_infos[n]);
            n += 1;
        }
        /* Deterministic ordering: default device first (if present), then ascending registry_id. */
        for (size_t i = 0; i < n; i++) {
            for (size_t j = i + 1; j < n; j++) {
                int i_is_def = (def_id != 0u && out_infos[i].registry_id == def_id) ? 1 : 0;
                int j_is_def = (def_id != 0u && out_infos[j].registry_id == def_id) ? 1 : 0;
                int swap = 0;
                if (j_is_def && !i_is_def) {
                    swap = 1;
                } else if (i_is_def == j_is_def && out_infos[j].registry_id < out_infos[i].registry_id) {
                    swap = 1;
                }
                if (swap) {
                    QdMetalInfo tmp = out_infos[i];
                    out_infos[i] = out_infos[j];
                    out_infos[j] = tmp;
                }
            }
        }
        *out_count = n;
        return 0;
    }
}
