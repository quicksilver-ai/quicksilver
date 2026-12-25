// The bridge to the mlx-c ABI: symbol resolution, errors and value conversions (see bridge.h).
#include "bridge.h"
#include "error_type.h"

#include <dlfcn.h>

#include <cstdlib>
#include <mutex>
#include <sstream>

#include "mlx/utils.h"

namespace mlx::core::bridge {

namespace {

thread_local std::string last_error;

void on_error(const char* msg, void*) {
  last_error = msg ? msg : "";
}

struct Library {
  void* handle = nullptr;
  std::string name;
};

const Library& library() {
  static Library lib = [] {
    Library l;
    // The ABI library ships in the package's lib/ directory next to this extension:
    // libquicksilver.dylib, or libmlxc.dylib for the stock self-check build.
    // MLX_C_LIBRARY names another one explicitly.
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("MLX_C_LIBRARY"); env && *env) {
      candidates.emplace_back(env);
    } else {
      Dl_info info{};
      if (dladdr(reinterpret_cast<void*>(&on_error), &info) == 0 ||
          info.dli_fname == nullptr) {
        throw std::runtime_error("mlx binding: cannot locate the extension");
      }
      std::string self = info.dli_fname;
      auto dir = self.substr(0, self.find_last_of('/'));
      candidates = {dir + "/lib/libquicksilver.dylib", dir + "/lib/libmlxc.dylib"};
    }
    std::string tried;
    for (auto& path : candidates) {
      l.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (l.handle) {
        auto base = path.substr(path.find_last_of('/') + 1);
        l.name = base.substr(0, base.find('.'));
        break;
      }
      const char* err = dlerror();
      tried += "\n  " + path + ": " + (err ? err : "not loadable");
    }
    if (l.handle == nullptr) {
      throw std::runtime_error("mlx binding: no mlx-c library could be loaded:" + tried);
    }
    // Route mlx-c errors to the calling thread's message slot.
    auto set_handler = reinterpret_cast<decltype(&::mlx_set_error_handler)>(
        dlsym(l.handle, "mlx_set_error_handler"));
    if (set_handler == nullptr) {
      throw std::runtime_error(
          "mlx binding: " + l.name + " does not export mlx_set_error_handler");
    }
    set_handler(&on_error, nullptr, nullptr);
    return l;
  }();
  return lib;
}

} // namespace

void* require(const char* name) {
  void* p = dlsym(library().handle, name);
  if (p == nullptr) {
    throw std::runtime_error(
        std::string(name) + ": not exported by " + library().name);
  }
  return p;
}

bool exported(const char* name) {
  return dlsym(library().handle, name) != nullptr;
}

const std::string& library_name() {
  return library().name;
}

void raise(const char* fn) {
  std::string msg;
  std::swap(msg, last_error);
  if (msg.empty()) {
    msg = std::string(fn) + " failed";
  }
  switch (error_type(msg)) {
    case ErrorType::out_of_range:
      throw std::out_of_range(msg);
    case ErrorType::runtime_error:
      throw std::runtime_error(msg);
    case ErrorType::overflow_error:
      throw std::overflow_error(msg);
    case ErrorType::invalid_argument:
      break;
  }
  throw std::invalid_argument(msg);
}

void raise_qs_ext(const char* fn) {
  if (exported("qs_ext_last_error")) {
    using LastErrFn = const char* (*)();
    const char* msg = require_fn<LastErrFn>("qs_ext_last_error")();
    if (msg != nullptr && msg[0] != '\0') {
      switch (error_type(msg)) {
        case ErrorType::out_of_range:
          throw std::out_of_range(msg);
        case ErrorType::runtime_error:
          throw std::runtime_error(msg);
        case ErrorType::overflow_error:
          throw std::overflow_error(msg);
        case ErrorType::invalid_argument:
          break;
      }
      throw std::invalid_argument(msg);
    }
  }
  raise(fn);
}

void not_in_abi(const char* fn, const char* param) {
  std::ostringstream msg;
  msg << "[" << fn << "] The argument '" << param
      << "' differs from its default, and the mlx-c ABI has no parameter for it.";
  throw std::invalid_argument(msg.str());
}

void refuse(const std::string& what) {
  throw std::runtime_error(
      what + " is not available: it has no route through the mlx-c ABI.");
}

mlx_array OA(const std::optional<array>& a) {
  return a ? H(*a) : mlx_array{nullptr};
}

mlx_dtype D(Dtype d) {
  return static_cast<mlx_dtype>(static_cast<int>(d.val()));
}

Dtype from_c(mlx_dtype d) {
  switch (d) {
    case MLX_BOOL:
      return bool_;
    case MLX_UINT8:
      return uint8;
    case MLX_UINT16:
      return uint16;
    case MLX_UINT32:
      return uint32;
    case MLX_UINT64:
      return uint64;
    case MLX_INT8:
      return int8;
    case MLX_INT16:
      return int16;
    case MLX_INT32:
      return int32;
    case MLX_INT64:
      return int64;
    case MLX_FLOAT16:
      return float16;
    case MLX_FLOAT32:
      return float32;
    case MLX_FLOAT64:
      return float64;
    case MLX_BFLOAT16:
      return bfloat16;
    case MLX_COMPLEX64:
      return complex64;
  }
  throw std::runtime_error("mlx binding: unknown mlx_dtype");
}

mlx_optional_dtype OD(const std::optional<Dtype>& d) {
  return mlx_optional_dtype{d ? D(*d) : MLX_BOOL, d.has_value()};
}

mlx_fft_norm FN(fft::FFTNorm n) {
  switch (n) {
    case fft::FFTNorm::Backward:
      return MLX_FFT_NORM_BACKWARD;
    case fft::FFTNorm::Ortho:
      return MLX_FFT_NORM_ORTHO;
    case fft::FFTNorm::Forward:
      return MLX_FFT_NORM_FORWARD;
  }
  return MLX_FFT_NORM_BACKWARD;
}

namespace {
const int kNoInts[1] = {0};
}

const int* OVP(const std::optional<std::vector<int>>& v) {
  if (!v) {
    return nullptr;
  }
  // An empty list is still a value: pass a non-null pointer with size 0.
  return v->empty() ? kNoInts : v->data();
}

size_t OVN(const std::optional<std::vector<int>>& v) {
  return v ? v->size() : 0;
}

VA::VA(const std::vector<array>& arrays) {
  std::vector<mlx_array> hs;
  hs.reserve(arrays.size());
  for (auto& a : arrays) {
    hs.push_back(H(a));
  }
  v_ = MLXC_FN(mlx_vector_array_new_data)(hs.data(), hs.size());
}

VA::~VA() {
  MLXC_FN(mlx_vector_array_free)(v_);
}

DV::DV(const Device& d) {
  d_ = MLXC_FN(mlx_device_new_type)(
      d.type == Device::cpu ? MLX_CPU : MLX_GPU, d.index);
}

DV::~DV() {
  MLXC_FN(mlx_device_free)(d_);
}

OutArray::OutArray() : a_(MLXC_FN(mlx_array_new)()) {}

OutArray::~OutArray() {
  if (a_.ctx) {
    MLXC_FN(mlx_array_free)(a_);
  }
}

array OutArray::take() {
  auto ctx = a_.ctx;
  a_.ctx = nullptr;
  return array(array::Adopt{}, ctx);
}

OutVec::OutVec() : v_(MLXC_FN(mlx_vector_array_new)()) {}

OutVec::~OutVec() {
  MLXC_FN(mlx_vector_array_free)(v_);
}

std::vector<array> OutVec::take() {
  return from_vector(v_);
}

std::vector<array> from_vector(mlx_vector_array v) {
  size_t n = MLXC_FN(mlx_vector_array_size)(v);
  std::vector<array> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    mlx_array a = MLXC_FN(mlx_array_new)();
    if (MLXC_FN(mlx_vector_array_get)(&a, v, i) != 0) {
      MLXC_FN(mlx_array_free)(a);
      raise("mlx_vector_array_get");
    }
    out.emplace_back(array::Adopt{}, a.ctx);
  }
  return out;
}

} // namespace mlx::core::bridge
