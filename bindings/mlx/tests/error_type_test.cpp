// Table test of src/error_type.h:
//   clang++ -std=c++20 -Wall -Werror bindings/mlx/tests/error_type_test.cpp -o t && ./t
#include "../src/error_type.h"

#include <cstdio>

using enum mlx::core::bridge::ErrorType;

int main() {
  struct {
    const char* text;
    mlx::core::bridge::ErrorType want;
  } rows[] = {
      // MLX's own texts.
      {"[reshape] Cannot reshape array of size 6 into shape (5).", invalid_argument},
      {"[scaled_dot_product_attention] Mask type must promote to output type.", invalid_argument},
      {"[linalg::norm] Received too many axes for norm.", invalid_argument},
      {"[load_gguf] Failed to open x.gguf", invalid_argument},
      {"[broadcast_arrays] Received invalid axes to ignore.", invalid_argument},
      {"Invalid axis 5 for array with 2 dimensions.", out_of_range},
      {"[sort] Axis 5 is out of bounds for array with 2 dimensions.", out_of_range},
      {"[load_safetensors] Failed to open x.safetensors", runtime_error},
      {"[metal::malloc] Resource limit (499000) exceeded.", runtime_error},
      {"[Eigh::eval_gpu] Metal Eigh NYI.", runtime_error},
      {"There is no Stream(gpu, 1) in current thread.", runtime_error},
      {"[moveaxis] Invalid axis 5 for array with 2 dimensions.", out_of_range},
      {"[linalg::cross] Axis 5 is out of bounds for array with 1 dimensions.", out_of_range},
      {"[metal::set_wired_limit] Setting a wired limit larger than the maximum working set size is not allowed.", invalid_argument},
      {"[concatenate] Shape dimension 3221225472 is outside the supported range [-2147483648, 2147483647].", overflow_error},
      // Quicksilver's texts for a refused argument.
      {"mlx_where: InvalidShape (bfloat16[2,3], bool[4])", invalid_argument},
      {"mlx_sort_axis: mlx_argsort_axis: axis out of bounds (float32[2,3])", out_of_range},
      {"mlx_slice_update: cannot broadcast update into slice shape", invalid_argument},
      {"mlx_fast_metal_kernel_apply: ThreadgroupSizeExceeded", invalid_argument},
      {"[quantize] Bits: 7 is not supported", invalid_argument},
      // Quicksilver's own faults.
      {"mlx_where: BufferAllocFailed (bfloat16[2,3])", runtime_error},
      {"mlx_gather_qmm: MemoryBudgetExceeded", runtime_error},
      {"mlx_add: runStockBinaryDirect: NoBackingBuffer", runtime_error},
      {"mlx_add: NotAdmitted", runtime_error},
      {"mlx_add: UnvalidatedDispatch", runtime_error},
      {"mlx_add: EncoderBeginFailed", runtime_error},
      {"mlx_add: BackendUnavailable (float32[2])", runtime_error},
      {"mlx_add: ArenaOutOfMemory", runtime_error},
      {"mlx_fast_metal_kernel_apply: PipelineCompileFailed: program_source:3:5: error: use of x", runtime_error},
      {"allocation failed", runtime_error},
  };
  int bad = 0;
  for (auto& r : rows) {
    if (mlx::core::bridge::error_type(r.text) != r.want) {
      std::printf("wrong type: %s\n", r.text);
      bad++;
    }
  }
  std::printf("%zu texts, %d wrong\n", std::size(rows), bad);
  return bad != 0;
}
