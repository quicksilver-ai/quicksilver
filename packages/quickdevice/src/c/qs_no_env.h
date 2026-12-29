// SPDX-License-Identifier: Apache-2.0
// Forced-include poison header for all Objective-C translation units (`qs_metal.m`, `qd_metal.m`).
// Prevents direct environment reads in Objective-C; any runtime value must be passed from Zig.
// Metal is imported before poisoning `NSProcessInfo` because `MTLDeviceCertification.h` declares
// a category on `NSProcessInfo`.
#ifndef QS_NO_ENV_H
#define QS_NO_ENV_H

#include <stdlib.h>
#ifdef __linux__
#include <unistd.h>
#endif
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#pragma GCC poison getenv secure_getenv environ NSProcessInfo _NSGetEnviron

#endif
