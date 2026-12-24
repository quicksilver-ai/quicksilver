#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Print macOS host hardware (CPU brand, macOS version/build, logical cores) and,
# with --probe-gpu, probe live Metal FP32 subnormal behavior (mul, compare, reciprocal)
# across MTLMathModeSafe and MTLMathModeFast, failing closed on mixed behavior.
set -euo pipefail

probe_gpu=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --probe-gpu)
      probe_gpu=1
      shift
      ;;
    *)
      echo "macos-host-info: unknown argument '$1'" >&2
      exit 2
      ;;
  esac
done

cpu_brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
macos_ver="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
macos_build="$(sw_vers -buildVersion 2>/dev/null || echo unknown)"
cores="$(sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
echo "Host hardware: cpu=${cpu_brand}, macos=${macos_ver} (${macos_build}), cores=${cores}"

if [ "$probe_gpu" -eq 0 ]; then
  exit 0
fi

tmp_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/qs-fp32-probe.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

cat > "$tmp_dir/probe.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>

static int classify(uint32_t mul2, uint32_t eq0, uint32_t gt0, uint32_t rcp) {
    int mul_ftz = (mul2 == 0u);
    int mul_ieee = (mul2 == 2u);
    int cmp_ftz = (eq0 == 1u && gt0 == 0u);
    int cmp_ieee = (eq0 == 0u && gt0 == 1u);
    int rcp_ftz = (rcp == 0u);
    int rcp_ieee = ((rcp & 0x7F800000u) == 0u && (rcp & 0x007FFFFFu) != 0u);
    if (mul_ftz && cmp_ftz && rcp_ftz) return 0;   // ftz
    if (mul_ieee && cmp_ieee && rcp_ieee) return 1; // ieee_subnormals
    return -1;                                      // mixed / unexpected
}

static int run_mode(id<MTLDevice> dev, id<MTLCommandQueue> q, MTLMathMode mode, uint32_t out[4]) {
    NSString *msl =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void probe(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]]) {\n"
         "  float a = as_type<float>(in[0]);\n"
         "  float b = as_type<float>(in[1]);\n"
         "  out[0] = as_type<uint>(a * 2.0f);\n"
         "  out[1] = (a == 0.0f) ? 1u : 0u;\n"
         "  out[2] = (a > 0.0f) ? 1u : 0u;\n"
         "  out[3] = as_type<uint>(1.0f / b);\n"
         "}\n";
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = mode;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "macos-host-info: Metal compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -2;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"probe"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "macos-host-info: Metal PSO failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -2;
    }
    id<MTLBuffer> bi = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    uint32_t *ip = (uint32_t *)bi.contents;
    ip[0] = 0x00000001u; // +min f32 subnormal (2^-149)
    ip[1] = 0x7E967699u; // ~1e38 -> IEEE 1/b is f32 subnormal
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bi offset:0 atIndex:0];
    [enc setBuffer:bo offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "macos-host-info: Metal command buffer failed (status=%ld)\n", (long)cb.status);
        return -2;
    }
    const uint32_t *op = (const uint32_t *)bo.contents;
    for (int i = 0; i < 4; i++) out[i] = op[i];
    return classify(out[0], out[1], out[2], out[3]);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "macos-host-info: no Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        uint32_t s_out[4] = {0}, f_out[4] = {0};
        int s_cls = run_mode(dev, q, MTLMathModeSafe, s_out);
        int f_cls = run_mode(dev, q, MTLMathModeFast, f_out);
        if (s_cls < 0 || f_cls < 0 || s_cls != f_cls) {
            fprintf(stderr,
                    "GPU FP32 subnormal mode: MIXED/ERROR (device=%s, safe=[mul2=0x%08x, eq0=%u, gt0=%u, rcp=0x%08x], fast=[mul2=0x%08x, eq0=%u, gt0=%u, rcp=0x%08x])\n",
                    dev.name.UTF8String,
                    s_out[0], s_out[1], s_out[2], s_out[3],
                    f_out[0], f_out[1], f_out[2], f_out[3]);
            return 1;
        }
        printf("GPU FP32 subnormal mode: %s (device=%s, safe=[mul2=0x%08x, eq0=%u, gt0=%u, rcp=0x%08x], fast=[mul2=0x%08x, eq0=%u, gt0=%u, rcp=0x%08x])\n",
               s_cls == 0 ? "ftz" : "ieee_subnormals",
               dev.name.UTF8String,
               s_out[0], s_out[1], s_out[2], s_out[3],
               f_out[0], f_out[1], f_out[2], f_out[3]);
        return 0;
    }
}
OBJC

clang -fobjc-arc -framework Foundation -framework Metal "$tmp_dir/probe.m" -o "$tmp_dir/probe"
"$tmp_dir/probe"
