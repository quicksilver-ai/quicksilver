// Prints stock MLX's promote_types for every ordered pair of dtypes, as indices in mlx_dtype order:
// one line per first operand, one column per second. scripts/abi/dtype-rules.py builds it against
// an oracle stage (scripts/abi/oracle.sh) and writes or checks src/mlx_compat/dtype_rules.tsv.
#include <iostream>

#include "mlx/dtype.h"

using namespace mlx::core;

int main() {
  const Dtype all[] = {bool_, uint8, uint16, uint32, uint64, int8, int16,
                       int32, int64, float16, float32, float64, bfloat16, complex64};
  for (Dtype a : all) {
    for (Dtype b : all) {
      Dtype out = promote_types(a, b);
      int index = -1;
      for (int k = 0; k < 14; k++) {
        if (all[k] == out) index = k;
      }
      std::cout << (b == bool_ ? "" : " ") << index;
    }
    std::cout << "\n";
  }
}
