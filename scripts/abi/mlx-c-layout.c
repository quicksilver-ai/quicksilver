// SPDX-License-Identifier: Apache-2.0
// Prints the C layout (size, alignment, field offsets/sizes, and enum values) of every public
// mlx-c type implemented in packages/quickmlx/src/abi_types.zig, compiled directly against the pinned
// upstream mlx-c headers. scripts/check-mlx-abi.sh compares this output line-for-line against
// scripts/abi/mlx_layout_probe.zig.
#include <mlx/c/mlx.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>

#define FIELD(T, f) printf(#f "@%zu:%zu", offsetof(T, f), sizeof(((T *)0)->f))
#define STRUCT_1(T, f0) \
    do { \
        printf("S " #T " size=%zu align=%zu ", sizeof(T), alignof(T)); \
        FIELD(T, f0); \
        putchar('\n'); \
    } while (0)
#define STRUCT_2(T, f0, f1) \
    do { \
        printf("S " #T " size=%zu align=%zu ", sizeof(T), alignof(T)); \
        FIELD(T, f0); \
        putchar(','); \
        FIELD(T, f1); \
        putchar('\n'); \
    } while (0)

int main(void) {
    STRUCT_1(mlx_array, ctx);
    STRUCT_1(mlx_closure, ctx);
    STRUCT_1(mlx_compile_cache, ctx);
    STRUCT_1(mlx_device, ctx);
    STRUCT_1(mlx_device_info, ctx);

    printf("E mlx_device_type size=%zu align=%zu cpu=%d,gpu=%d\n",
           sizeof(mlx_device_type), alignof(mlx_device_type),
           (int)MLX_CPU, (int)MLX_GPU);

    printf("E mlx_dtype size=%zu align=%zu "
           "bool=%d,uint8=%d,uint16=%d,uint32=%d,uint64=%d,"
           "int8=%d,int16=%d,int32=%d,int64=%d,"
           "float16=%d,float32=%d,float64=%d,bfloat16=%d,complex64=%d\n",
           sizeof(mlx_dtype), alignof(mlx_dtype),
           (int)MLX_BOOL, (int)MLX_UINT8, (int)MLX_UINT16, (int)MLX_UINT32, (int)MLX_UINT64,
           (int)MLX_INT8, (int)MLX_INT16, (int)MLX_INT32, (int)MLX_INT64,
           (int)MLX_FLOAT16, (int)MLX_FLOAT32, (int)MLX_FLOAT64, (int)MLX_BFLOAT16, (int)MLX_COMPLEX64);

    printf("T mlx_error_handler_func size=%zu align=%zu\n",
           sizeof(mlx_error_handler_func), alignof(mlx_error_handler_func));

    STRUCT_1(mlx_fast_cuda_kernel, ctx);
    STRUCT_1(mlx_fast_cuda_kernel_config, ctx);
    STRUCT_1(mlx_fast_metal_kernel, ctx);
    STRUCT_1(mlx_fast_metal_kernel_config, ctx);

    printf("E mlx_fft_norm size=%zu align=%zu backward=%d,ortho=%d,forward=%d\n",
           sizeof(mlx_fft_norm), alignof(mlx_fft_norm),
           (int)MLX_FFT_NORM_BACKWARD, (int)MLX_FFT_NORM_ORTHO, (int)MLX_FFT_NORM_FORWARD);

    STRUCT_1(mlx_io_gguf, ctx);
    STRUCT_1(mlx_io_reader, ctx);
    printf("S mlx_io_vtable size=%zu align=%zu ", sizeof(mlx_io_vtable), alignof(mlx_io_vtable));
    FIELD(mlx_io_vtable, is_open); putchar(',');
    FIELD(mlx_io_vtable, good); putchar(',');
    FIELD(mlx_io_vtable, tell); putchar(',');
    FIELD(mlx_io_vtable, seek); putchar(',');
    FIELD(mlx_io_vtable, read); putchar(',');
    FIELD(mlx_io_vtable, read_at_offset); putchar(',');
    FIELD(mlx_io_vtable, write); putchar(',');
    FIELD(mlx_io_vtable, label); putchar(',');
    FIELD(mlx_io_vtable, free); putchar('\n');
    STRUCT_1(mlx_io_writer, ctx);

    STRUCT_1(mlx_map_string_to_array, ctx);
    STRUCT_2(mlx_map_string_to_array_iterator, ctx, map_ctx);
    STRUCT_1(mlx_map_string_to_string, ctx);
    STRUCT_2(mlx_map_string_to_string_iterator, ctx, map_ctx);

    STRUCT_2(mlx_optional_dtype, value, has_value);
    STRUCT_2(mlx_optional_float, value, has_value);
    STRUCT_2(mlx_optional_int, value, has_value);

    STRUCT_1(mlx_stream, ctx);
    STRUCT_1(mlx_stream_thread_local, ctx);
    STRUCT_1(mlx_string, ctx);
    STRUCT_1(mlx_vector_array, ctx);
    STRUCT_1(mlx_vector_string, ctx);
    return 0;
}
