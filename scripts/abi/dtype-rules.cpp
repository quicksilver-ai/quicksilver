// Prints stock MLX's dtype facts as the body of packages/quickmlx/src/dtype_rules.tsv, one tab-separated
// section after another, each opened by a header row whose first cell names it. Dtypes are in
// mlx_dtype order. scripts/abi/dtype-rules.py builds this against an oracle stage
// (scripts/abi/oracle.sh) and writes or checks the table.
#include <cstdio>

#include "mlx/dtype.h"
#include "mlx/utils.h"

using namespace mlx::core;

static const Dtype all[] = {bool_, uint8, uint16, uint32, uint64, int8, int16,
                            int32, int64, float16, float32, float64, bfloat16, complex64};
static const char* names[] = {"bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16",
                              "int32", "int64", "float16", "float32", "float64", "bfloat16", "complex64"};
using C = Dtype::Category;
static const C categories[] = {C::complexfloating, C::floating, C::inexact, C::signedinteger,
                               C::unsignedinteger, C::integer, C::number, C::generic};
static const char* category_names[] = {"complexfloating", "floating", "inexact", "signedinteger",
                                       "unsignedinteger", "integer", "number", "generic"};

static const char* name_of(Dtype t) {
  for (int k = 0; k < 14; k++) {
    if (all[k] == t) return names[k];
  }
  return "?";
}

static void header(const char* section, const char* const* cells, int n) {
  std::printf("%s", section);
  for (int k = 0; k < n; k++) std::printf("\t%s", cells[k]);
  std::printf("\n");
}

int main() {
  // promote_types(row, column).
  header("promote", names, 14);
  for (int a = 0; a < 14; a++) {
    std::printf("%s", names[a]);
    for (int b = 0; b < 14; b++) std::printf("\t%s", name_of(promote_types(all[a], all[b])));
    std::printf("\n");
  }
  // issubdtype(row dtype, column category), 1 or 0.
  header("issubdtype", category_names, 8);
  for (int a = 0; a < 14; a++) {
    std::printf("%s", names[a]);
    for (int c = 0; c < 8; c++) std::printf("\t%d", issubdtype(all[a], categories[c]) ? 1 : 0);
    std::printf("\n");
  }
  // issubdtype(row category, column category), 1 or 0.
  header("issubcategory", category_names, 8);
  for (int a = 0; a < 8; a++) {
    std::printf("%s", category_names[a]);
    for (int c = 0; c < 8; c++) std::printf("\t%d", issubdtype(categories[a], categories[c]) ? 1 : 0);
    std::printf("\n");
  }
  // issubdtype(row dtype, column dtype), 1 or 0.
  header("issubdtype_dtype", names, 14);
  for (int a = 0; a < 14; a++) {
    std::printf("%s", names[a]);
    for (int b = 0; b < 14; b++) std::printf("\t%d", issubdtype(all[a], all[b]) ? 1 : 0);
    std::printf("\n");
  }
  // issubdtype(row category, column dtype), 1 or 0.
  header("issubdtype_category_dtype", names, 14);
  for (int a = 0; a < 8; a++) {
    std::printf("%s", category_names[a]);
    for (int b = 0; b < 14; b++) std::printf("\t%d", issubdtype(categories[a], all[b]) ? 1 : 0);
    std::printf("\n");
  }
  // kindof(dtype) as numpy's kind letter, and the size in bytes.
  static const char* kind_cols[] = {"kind", "size"};
  header("kind", kind_cols, 2);
  for (int a = 0; a < 14; a++) {
    const char* kind = "?";
    switch (kindof(all[a])) {
      case Dtype::Kind::b: kind = "b"; break;
      case Dtype::Kind::u: kind = "u"; break;
      case Dtype::Kind::i: kind = "i"; break;
      case Dtype::Kind::f: kind = "f"; break;
      case Dtype::Kind::c: kind = "c"; break;
      case Dtype::Kind::V: kind = "V"; break;
    }
    std::printf("%s\t%s\t%d\n", names[a], kind, (int)all[a].size());
  }
  // finfo for the inexact dtypes and iinfo for the integer ones, the dtypes stock gives them (any
  // other failure throws and fails the run). finfo's dtype column is the dtype finfo reports.
  // %.17g round-trips a double.
  static const char* finfo_cols[] = {"dtype", "bits", "min", "max", "eps", "smallest_normal"};
  header("finfo", finfo_cols, 6);
  for (int a = 0; a < 14; a++) {
    if (!issubdtype(all[a], C::inexact)) continue;
    finfo f(all[a]);
    std::printf("%s\t%s\t%d\t%.17g\t%.17g\t%.17g\t%.17g\n", names[a], name_of(f.dtype), f.bits, f.min, f.max, f.eps,
                f.smallest_normal);
  }
  static const char* iinfo_cols[] = {"bits", "min", "max"};
  header("iinfo", iinfo_cols, 3);
  for (int a = 0; a < 14; a++) {
    if (!issubdtype(all[a], C::integer)) continue;
    iinfo i(all[a]);
    std::printf("%s\t%d\t%lld\t%llu\n", names[a], i.bits, (long long)i.min, (unsigned long long)i.max);
  }
}
