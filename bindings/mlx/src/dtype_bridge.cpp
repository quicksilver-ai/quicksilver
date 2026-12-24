// Dtype, shape and printing helpers that MLX's headers declare and python/src calls, and that
// mlx-c has no function for. The binding compiles no MLX source except python/src and the printing below.
// Where each answer comes from:
//   promote_types, result_type, issubdtype, kindof, finfo, iinfo: Quicksilver's committed
//     dtype facts, turned into dtype_rules.h at build time (tools/gen_dtype_rules.py);
//   broadcast_shapes: mlx_broadcast_arrays over zero-stride mlx_as_strided views;
//   printing arrays and the print options: MLX 0.33.0's code (mlx/utils.cpp), copied below;
//   printing devices and streams: mlx_device_tostring, mlx_stream_tostring;
//   glue written here: to_stream, dtype_to_string, normalize_axis_index (and TypeToDtype in
//     src/type_to_dtype.cpp).
#include "bridge.h"

#include <cmath>
#include <iomanip>

#include "dtype_rules.h"
#include "mlx/dtype_utils.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

constexpr Dtype kDtypes[14] = {
    bool_, uint8, uint16, uint32, uint64, int8, int16, int32,
    int64, float16, float32, float64, bfloat16, complex64};

// The table's kind section also records each dtype's size; it must match MLX's Dtype.
constexpr bool sizes_match() {
  for (int i = 0; i < 14; ++i) {
    if (dtype_rules::kSize[i] != kDtypes[i].size()) {
      return false;
    }
  }
  return true;
}
static_assert(sizes_match(), "dtype_rules kind/size differs from MLX's Dtype sizes");

int index_of(const Dtype& d) {
  return static_cast<int>(d.val());
}
int index_of(const Dtype::Category& c) {
  return 14 + static_cast<int>(c);
}

std::string from_mlx_string(mlx_string s, int rc, const char* fn) {
  std::string out = rc == 0 ? MLXC_FN(mlx_string_data)(s) : "";
  MLXC_FN(mlx_string_free)(s);
  bridge::check(rc, fn);
  return out;
}

} // namespace

// --- glue -----------------------------------------------------------------

Stream to_stream(StreamOrDevice s) {
  return to_stream(s, default_device());
}

Stream to_stream(StreamOrDevice s, Device default_) {
  if (std::holds_alternative<std::monostate>(s)) {
    return default_stream(default_);
  } else if (std::holds_alternative<Device>(s)) {
    return default_stream(std::get<Device>(s));
  } else if (std::holds_alternative<Device::DeviceType>(s)) {
    return default_stream(std::get<Device::DeviceType>(s));
  } else if (std::holds_alternative<ThreadLocalStream>(s)) {
    return stream_from_thread_local_stream(std::get<ThreadLocalStream>(s));
  } else {
    return std::get<Stream>(s);
  }
}

const char* dtype_to_string(Dtype arg) {
  switch (arg) {
    case bool_:
      return "bool";
    case int8:
      return "int8";
    case int16:
      return "int16";
    case int32:
      return "int32";
    case int64:
      return "int64";
    case uint8:
      return "uint8";
    case uint16:
      return "uint16";
    case uint32:
      return "uint32";
    case uint64:
      return "uint64";
    case float16:
      return "float16";
    case bfloat16:
      return "bfloat16";
    case float32:
      return "float32";
    case float64:
      return "float64";
    case complex64:
      return "complex64";
    default:
      return "unknown";
  }
}

int normalize_axis_index(int axis, int ndim, const std::string& msg_prefix) {
  if (axis < -ndim || axis >= ndim) {
    std::ostringstream msg;
    msg << msg_prefix << "Axis " << axis << " is out of bounds for array with "
        << ndim << " dimensions.";
    throw std::out_of_range(msg.str());
  }
  return axis < 0 ? axis + ndim : axis;
}

std::ostream& operator<<(std::ostream& os, const Dtype& dtype) {
  return os << dtype_to_string(dtype);
}

std::ostream& operator<<(std::ostream& os, const Dtype::Kind& k) {
  switch (k) {
    case Dtype::Kind::b:
      return os << "b";
    case Dtype::Kind::i:
      return os << "i";
    case Dtype::Kind::u:
      return os << "u";
    case Dtype::Kind::f:
      return os << "f";
    case Dtype::Kind::c:
      return os << "c";
    case Dtype::Kind::V:
      return os << "V";
  }
  return os;
}

// --- dtype facts (Quicksilver's table) -------------------------------------

Dtype promote_types(const Dtype& t1, const Dtype& t2) {
  return kDtypes[dtype_rules::kPromote[index_of(t1)][index_of(t2)]];
}

Dtype result_type(const std::vector<array>& arrays) {
  Dtype t = bool_;
  for (auto& arr : arrays) {
    t = promote_types(t, arr.dtype());
  }
  return t;
}

Dtype::Kind kindof(const Dtype& t) {
  switch (dtype_rules::kKind[index_of(t)]) {
    case 'b':
      return Dtype::Kind::b;
    case 'u':
      return Dtype::Kind::u;
    case 'i':
      return Dtype::Kind::i;
    case 'f':
      return Dtype::Kind::f;
    case 'c':
      return Dtype::Kind::c;
    case 'V':
      return Dtype::Kind::V;
    default:
      throw std::runtime_error(
          "[kindof] dtype_rules.h holds no kind for this dtype.");
  }
}

bool issubdtype(const Dtype& a, const Dtype& b) {
  return dtype_rules::kSubdtype[index_of(a)][index_of(b)];
}

bool issubdtype(const Dtype::Category& a, const Dtype& b) {
  return dtype_rules::kSubdtype[index_of(a)][index_of(b)];
}

bool issubdtype(const Dtype& a, const Dtype::Category& b) {
  return dtype_rules::kSubdtype[index_of(a)][index_of(b)];
}

bool issubdtype(const Dtype::Category& a, const Dtype::Category& b) {
  return dtype_rules::kSubdtype[index_of(a)][index_of(b)];
}

finfo::finfo(Dtype dtype) : dtype(dtype) {
  const auto& f = dtype_rules::kFinfo[index_of(dtype)];
  if (!f.valid) {
    std::ostringstream msg;
    msg << "[finfo] dtype " << dtype << " is not inexact.";
    throw std::invalid_argument(msg.str());
  }
  this->dtype = kDtypes[f.dtype];
  bits = f.bits;
  min = f.min;
  max = f.max;
  eps = f.eps;
  smallest_normal = f.smallest_normal;
}

iinfo::iinfo(Dtype dtype) : dtype(dtype) {
  const auto& f = dtype_rules::kIinfo[index_of(dtype)];
  if (!f.valid) {
    std::ostringstream msg;
    msg << "[iinfo] Only integer types supported but " << dtype
        << " was provided";
    throw std::invalid_argument(msg.str());
  }
  bits = f.bits;
  min = f.min;
  max = f.max;
}

// --- through mlx-c ----------------------------------------------------------

Shape broadcast_shapes(const Shape& s1, const Shape& s2) {
  // Zero-stride views of one element take any shape without memory; the library's
  // broadcast_arrays then applies its own rules (and error message) to the two shapes.
  array one(0.0f);
  auto view = [&](const Shape& s) {
    return as_strided(one, s, Strides(s.size(), 0), 0);
  };
  return broadcast_arrays({view(s1), view(s2)})[0].shape();
}

// Array printing, MLX 0.33.0's own code (mlx/utils.cpp): mlx-c has no print options.
void PrintFormatter::print(std::ostream& os, bool val) {
  if (capitalize_bool) {
    os << (val ? "True" : "False");
  } else {
    os << val;
  }
}
inline void PrintFormatter::print(std::ostream& os, int16_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, uint16_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, int32_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, uint32_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, int64_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, uint64_t val) {
  os << val;
}
inline void PrintFormatter::print(std::ostream& os, float16_t val) {
  if (format_options.precision == -1) {
    os << val;
  } else {
    os << std::fixed << std::setprecision(format_options.precision) << val;
  }
}
inline void PrintFormatter::print(std::ostream& os, bfloat16_t val) {
  if (format_options.precision == -1) {
    os << val;
  } else {
    os << std::fixed << std::setprecision(format_options.precision) << val;
  }
}
inline void PrintFormatter::print(std::ostream& os, float val) {
  if (format_options.precision == -1) {
    os << val;
  } else {
    os << std::fixed << std::setprecision(format_options.precision) << val;
  }
}
inline void PrintFormatter::print(std::ostream& os, double val) {
  if (format_options.precision == -1) {
    os << val;
  } else {
    os << std::fixed << std::setprecision(format_options.precision) << val;
  }
}
inline void PrintFormatter::print(std::ostream& os, complex64_t val) {
  if (format_options.precision == -1) {
    os << val.real();
    if (val.imag() >= 0 || std::isnan(val.imag())) {
      os << "+" << val.imag() << "j";
    } else {
      os << "-" << -val.imag() << "j";
    }
  } else {
    os << std::fixed << std::setprecision(format_options.precision)
       << val.real();
    if (val.imag() >= 0 || std::isnan(val.imag())) {
      os << "+" << std::fixed << std::setprecision(format_options.precision)
         << val.imag() << "j";
    } else {
      os << "-" << std::fixed << std::setprecision(format_options.precision)
         << -val.imag() << "j";
    }
  }
}

PrintFormatter& get_global_formatter() {
  static PrintFormatter formatter;
  return formatter;
}

void set_printoptions(PrintOptions options) {
  auto& formatter = get_global_formatter();
  formatter.format_options = options;
}

namespace {

template <typename T>
void print_subarray(std::ostream& os, const array& a, size_t index, int dim) {
  int num_print = 3;
  int n = a.shape(dim);
  size_t s = a.strides()[dim];
  bool is_last = dim == a.ndim() - 1;
  auto prefix = is_last ? "" : std::string(7 + dim, ' ');
  auto postfix = is_last ? ", " : ",\n";
  os << "[";
  for (int i = 0; i < n; ++i) {
    os << (i == 0 ? "" : prefix);
    if (i == num_print && n > 2 * num_print) {
      os << "...";
      i = n - num_print - 1;
      index += s * (n - 2 * num_print - 1);
    } else if (is_last) {
      get_global_formatter().print(os, a.data<T>()[index]);
    } else {
      print_subarray<T>(os, a, index, dim + 1);
    }
    os << (i == n - 1 ? "" : postfix);
    index += s;
  }
  os << "]";
}

template <typename T>
void print_array(std::ostream& os, const array& a) {
  os << std::boolalpha;
  os << "array(";
  if (a.ndim() == 0) {
    auto data = a.data<T>();
    get_global_formatter().print(os, data[0]);
  } else {
    print_subarray<T>(os, a, 0, 0);
  }
  os << ", dtype=" << a.dtype() << ")";
  os << std::noboolalpha;
}

} // namespace

std::ostream& operator<<(std::ostream& os, array a) {
  a.eval();
  dispatch_all_types(a.dtype(), [&](auto type_tag) {
    print_array<MLX_GET_TYPE(type_tag)>(os, a);
  });
  return os;
}

std::ostream& operator<<(std::ostream& os, const Device& d) {
  mlx_string s = MLXC_FN(mlx_string_new)();
  int rc = MLXC_FN(mlx_device_tostring)(&s, bridge::DV(d).get());
  return os << from_mlx_string(s, rc, "mlx_device_tostring");
}

std::ostream& operator<<(std::ostream& os, const Stream& st) {
  mlx_string s = MLXC_FN(mlx_string_new)();
  int rc = MLXC_FN(mlx_stream_tostring)(&s, bridge::S(st));
  return os << from_mlx_string(s, rc, "mlx_stream_tostring");
}

} // namespace mlx::core
