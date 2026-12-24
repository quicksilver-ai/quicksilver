// SPDX-License-Identifier: Apache-2.0
// Forced-include poison header for every Objective-C translation unit outside
// `packages/quickdevice/src/c/qd_observe.m`.
// Prevents direct hardware-capability observation in Objective-C; all observation
// goes through the single `qd_observe` observer.
// Metal is imported before poisoning because Metal headers declare `supportsFamily:`
// and `architecture` on `MTLDevice`.
#ifndef QS_NO_OBSERVE_H
#define QS_NO_OBSERVE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>

#pragma GCC poison supportsFamily architecture maxBufferLength recommendedMaxWorkingSetSize maxThreadgroupMemoryLength maxThreadsPerThreadgroup hasUnifiedMemory sysctlbyname

#endif
