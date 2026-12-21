// SPDX-License-Identifier: Apache-2.0
// Single-owner Objective-C Metal + host OS observer for `quickdevice` and Quicksilver runtime.
// - Plain C hidden symbols only; no Objective-C classes (safe across multiple loaded dylibs).
// - Drains its own @autoreleasepool on every entry point.
// - Strictly lazy: never runs at library load time.
// - Compiled with `-include qs_no_env.h` (no `NSProcessInfo` / `getenv`), WITHOUT `qs_no_observe.h`.

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include "qd_observe.h"

#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>

static uint32_t read_gpu_core_count_matching(CFMutableDictionaryRef match) {
    if (match == NULL) return 0;
    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) {
        return 0;
    }
    uint32_t cores = 0;
    io_object_t entry = IOIteratorNext(iter);
    while (entry != 0) {
        CFTypeRef prop = IORegistryEntryCreateCFProperty(
            entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (prop != NULL) {
            if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                int64_t v = 0;
                if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt64Type, &v) && v > 0 && v <= 0xFFFFFFFFLL) {
                    cores = (uint32_t)v;
                }
            }
            CFRelease(prop);
        }
        IOObjectRelease(entry);
        if (cores > 0) break;
        entry = IOIteratorNext(iter);
    }
    IOObjectRelease(iter);
    return cores;
}

static uint32_t read_gpu_core_count(uint64_t registry_id) {
    if (registry_id == 0u) return 0u;
    uint32_t cores = read_gpu_core_count_matching(IORegistryEntryIDMatching(registry_id));
    if (cores == 0u) {
        cores = read_gpu_core_count_matching(IOServiceMatching("AGXAccelerator"));
    }
    return cores;
}

static int parse_u32_component(const char** p, uint32_t* out_val) {
    const char* s = *p;
    if (s == NULL || *s < '0' || *s > '9') {
        return 0;
    }
    uint64_t acc = 0;
    while (*s >= '0' && *s <= '9') {
        acc = acc * 10u + (uint64_t)(*s - '0');
        if (acc > 0xFFFFFFFFu) {
            return 0;
        }
        s++;
    }
    *out_val = (uint32_t)acc;
    *p = s;
    return 1;
}

QD_OBSERVE_HIDDEN void qd_observe_parse_os_version(
    const char* version_str,
    uint32_t* out_major,
    uint32_t* out_minor,
    uint32_t* out_patch) {
    if (out_major != NULL) *out_major = 0;
    if (out_minor != NULL) *out_minor = 0;
    if (out_patch != NULL) *out_patch = 0;
    if (version_str == NULL) return;

    const char* p = version_str;
    uint32_t maj = 0;
    uint32_t min = 0;
    uint32_t pat = 0;
    if (!parse_u32_component(&p, &maj)) {
        return;
    }
    if (*p == '.') {
        p++;
        if (parse_u32_component(&p, &min) && *p == '.') {
            p++;
            (void)parse_u32_component(&p, &pat);
        }
    }
    if (out_major != NULL) *out_major = maj;
    if (out_minor != NULL) *out_minor = min;
    if (out_patch != NULL) *out_patch = pat;
}

static void read_os_version_triple(uint32_t* out_major, uint32_t* out_minor, uint32_t* out_patch) {
    char buf[64];
    memset(buf, 0, sizeof(buf));
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("kern.osproductversion", buf, &len, NULL, 0) != 0 || len == 0) {
        if (out_major != NULL) *out_major = 0;
        if (out_minor != NULL) *out_minor = 0;
        if (out_patch != NULL) *out_patch = 0;
        return;
    }
    buf[sizeof(buf) - 1] = '\0';
    qd_observe_parse_os_version(buf, out_major, out_minor, out_patch);
}

static uint64_t read_host_memory_size_bytes(void) {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) != 0 || len != sizeof(memsize)) {
        return 0;
    }
    return memsize;
}

static uint32_t read_iogpu_resource_limit_raw(void) {
    uint64_t rsrc_limit = 0;
    size_t len = sizeof(rsrc_limit);
    if (sysctlbyname("iogpu.rsrc_limit", &rsrc_limit, &len, NULL, 0) != 0) {
        return 0;
    }
    return (rsrc_limit > 0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)rsrc_limit;
}

QD_OBSERVE_HIDDEN int qd_observe_device(void* dev, QdObservation* out_obs) {
    if (dev == NULL || out_obs == NULL) {
        return -1;
    }
    memset(out_obs, 0, sizeof(*out_obs));
    read_os_version_triple(&out_obs->os_major, &out_obs->os_minor, &out_obs->os_patch);
    out_obs->memory_size_bytes = read_host_memory_size_bytes();
    out_obs->iogpu_resource_limit = read_iogpu_resource_limit_raw();
    @autoreleasepool {
        id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
        const char* nm = (d.name != nil && d.name.UTF8String != NULL)
                             ? d.name.UTF8String
                             : "Apple GPU";
        snprintf(out_obs->name, sizeof(out_obs->name), "%s", nm);
        if (@available(macOS 14, *)) {
            if (d.architecture != nil && d.architecture.name != nil && d.architecture.name.UTF8String != NULL) {
                snprintf(out_obs->arch_name, sizeof(out_obs->arch_name), "%s", d.architecture.name.UTF8String);
            }
        }
        out_obs->registry_id = (uint64_t)d.registryID;
        out_obs->gpu_cores = read_gpu_core_count(out_obs->registry_id);
        out_obs->max_buffer_length = (uint64_t)d.maxBufferLength;
        out_obs->recommended_working_set_size = (uint64_t)d.recommendedMaxWorkingSetSize;
        out_obs->max_threadgroup_memory_length = (uint32_t)d.maxThreadgroupMemoryLength;
        out_obs->max_threads_per_threadgroup = (uint32_t)d.maxThreadsPerThreadgroup.width;
        out_obs->has_unified_memory = d.hasUnifiedMemory ? 1u : 0u;

        // MTLGPUFamilyApple7..10 numeric values (1007..1010) keep compilation portable across SDKs.
        out_obs->supports_apple7 = [d supportsFamily:(MTLGPUFamily)1007] ? 1u : 0u;
        out_obs->supports_apple8 = [d supportsFamily:(MTLGPUFamily)1008] ? 1u : 0u;
        out_obs->supports_apple9 = [d supportsFamily:(MTLGPUFamily)1009] ? 1u : 0u;
        out_obs->supports_apple10 = [d supportsFamily:(MTLGPUFamily)1010] ? 1u : 0u;
        out_obs->supports_metal3 = [d supportsFamily:MTLGPUFamilyMetal3] ? 1u : 0u;

        // Raw @available(macOS ...) OS capability flags (matches MLX's OS-version mechanism).
        // `os_major`/`os_minor`/`os_patch` from sysctl remain strictly for profile OS reporting.
        if (@available(macOS 15, *)) {
            out_obs->os_at_least_macos_15 = 1u;
        }
        if (@available(macOS 26, *)) {
            out_obs->os_at_least_macos_26 = 1u;
        }
        if (@available(macOS 26.2, *)) {
            out_obs->os_at_least_macos_26_2 = 1u;
        }
        if (@available(macOS 27, *)) {
            out_obs->os_at_least_macos_27 = 1u;
        }

        // Direct MTLDevice residency-set capability probe (independent of qs_queue_create).
        if (@available(macOS 15, *)) {
            if (out_obs->supports_metal3 != 0u) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = 16;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [d newResidencySetWithDescriptor:rdesc error:&rerr];
                out_obs->supports_residency_sets = (rset != nil) ? 1u : 0u;
            }
        }
        return 0;
    }
}

QD_OBSERVE_HIDDEN int qd_observe(QdObservation* out_obs) {
    if (out_obs == NULL) {
        return -1;
    }
    memset(out_obs, 0, sizeof(*out_obs));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return -1;
        }
        return qd_observe_device((__bridge void*)dev, out_obs);
    }
}

QD_OBSERVE_HIDDEN int qd_observe_all(
    QdObservation* out_obs,
    size_t max_obs,
    size_t* out_count,
    size_t* out_total_count) {
    if (out_count == NULL || (max_obs > 0 && out_obs == NULL)) {
        return -1;
    }
    *out_count = 0;
    if (out_total_count != NULL) *out_total_count = 0;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (devices == nil || devices.count == 0) {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def != nil) {
                if (out_total_count != NULL) *out_total_count = 1;
                if (max_obs > 0 && qd_observe_device((__bridge void*)def, &out_obs[0]) == 0) {
                    *out_count = 1;
                }
            }
            return 0;
        }
        id<MTLDevice> def_dev = MTLCreateSystemDefaultDevice();
        uint64_t def_id = (def_dev != nil) ? (uint64_t)def_dev.registryID : 0u;

        size_t n = 0;
        for (id<MTLDevice> dev in devices) {
            if (n >= max_obs) break;
            if (qd_observe_device((__bridge void*)dev, &out_obs[n]) == 0) {
                n += 1;
            }
        }
        /* Deterministic ordering: default device first (if present), then ascending registry_id. */
        for (size_t i = 0; i < n; i++) {
            for (size_t j = i + 1; j < n; j++) {
                int i_is_def = (def_id != 0u && out_obs[i].registry_id == def_id) ? 1 : 0;
                int j_is_def = (def_id != 0u && out_obs[j].registry_id == def_id) ? 1 : 0;
                int swap = 0;
                if (j_is_def && !i_is_def) {
                    swap = 1;
                } else if (i_is_def == j_is_def && out_obs[j].registry_id < out_obs[i].registry_id) {
                    swap = 1;
                }
                if (swap) {
                    QdObservation tmp = out_obs[i];
                    out_obs[i] = out_obs[j];
                    out_obs[j] = tmp;
                }
            }
        }
        *out_count = n;
        if (out_total_count != NULL) *out_total_count = (size_t)devices.count;
        return 0;
    }
}
