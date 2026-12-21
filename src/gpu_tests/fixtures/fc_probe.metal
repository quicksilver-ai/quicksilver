#include <metal_stdlib>
using namespace metal;
constant bool fc_flip [[function_constant(0)]];
constant uint fc_mul [[function_constant(1)]];
constant uint fc_other [[function_constant(2)]];
constant int fc_i [[function_constant(3)]];
constant uint fc_add [[function_constant(5)]];

kernel void fc_shared_a_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    // uses fc_flip (0), fc_mul (1), fc_other (2)
    if (tid == 0u) out[0] = (fc_flip ? fc_mul * 3u : fc_mul + 1u) + fc_other;
}
kernel void fc_shared_b_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    // uses only fc_flip (0)
    if (tid == 0u) out[0] = fc_flip ? 111u : 222u;
}
kernel void fc_opt_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    // fc_add (5) is optional via is_function_constant_defined
    if (tid == 0u) out[0] = 15u + (is_function_constant_defined(fc_add) ? fc_add : 0u);
}
kernel void fc_u_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    // uses only fc_mul (1), declared uint
    if (tid == 0u) out[0] = fc_mul;
}
kernel void fc_signed_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    // uses only fc_i (3), declared int
    if (tid == 0u) out[0] = (uint)fc_i;
}
