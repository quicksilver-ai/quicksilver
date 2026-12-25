// The bridge between MLX's C++ API (include/mlx, vendor/mlx) and the mlx-c ABI.
//
// Every mlx_* function is called through MLXC_FN / MLXC_CALL. The first call resolves the symbol
// with dlsym in the library that provides the ABI (libquicksilver or a stock libmlxc), so the
// extension loads even when that library lacks some functions; calling a missing one throws
// std::runtime_error("<fn>: not exported by <library>"). mlx-c reports an error by returning
// non-zero after calling the error handler; the bridge installs a handler that keeps the message
// per thread, and MLXC_CALL throws the exception type MLX uses for it with that exact message.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/c/mlx.h"

#include "mlx/array.h"
#include "mlx/device.h"
#include "mlx/fft.h"
#include "mlx/stream.h"

namespace mlx::core::bridge {

// Resolve an mlx_* or qs_mlx_* symbol in the ABI library; throws
// `<name>: not exported by <library>` if absent (never falls back to a silent empty/default).
void* require(const char* name);
template <typename Fn>
Fn require_fn(const char* name) {
  return reinterpret_cast<Fn>(require(name));
}
// True if the ABI library exports `name` (no throw).
bool exported(const char* name);
// Name of the ABI library, for messages ("libquicksilver", "libmlxc").
const std::string& library_name();

// Throw the error the ABI reported for a failing call of `fn`.
[[noreturn]] void raise(const char* fn);
// Throw the error reported by a failing `qs_*` extension call (`qs_ext_last_error()`, else `raise`).
[[noreturn]] void raise_qs_ext(const char* fn);
inline void check(int rc, const char* fn) {
  if (rc != 0) {
    raise(fn);
  }
}
// A C++ argument that the mlx-c signature cannot carry (a parameter MLX 0.33.0 added).
[[noreturn]] void not_in_abi(const char* fn, const char* param);
// A feature with no route through the mlx-c ABI.
[[noreturn]] void refuse(const std::string& what);

// Conversions from C++ values to mlx-c values. The returned handles are borrowed: they stay
// valid while the C++ value they came from is alive.
inline mlx_array H(const array& a) {
  return mlx_array{a.ctx()};
}
mlx_array OA(const std::optional<array>& a);
mlx_stream S(const StreamOrDevice& s);
mlx_stream S(const Stream& s);
// The stream MLX's loaders resolve a default to: the CPU unless CUDA is available
// (mlx/io/load.cpp, mlx/io/safetensors.cpp).
mlx_stream S_io(const StreamOrDevice& s);
mlx_dtype D(Dtype d);
Dtype from_c(mlx_dtype d);
mlx_optional_dtype OD(const std::optional<Dtype>& d);
mlx_fft_norm FN(fft::FFTNorm n);
const int* OVP(const std::optional<std::vector<int>>& v);
size_t OVN(const std::optional<std::vector<int>>& v);

// An mlx_vector_array built from C++ arrays for one call.
class VA {
 public:
  explicit VA(const std::vector<array>& arrays);
  ~VA();
  VA(const VA&) = delete;
  VA& operator=(const VA&) = delete;
  mlx_vector_array get() const {
    return v_;
  }

 private:
  mlx_vector_array v_;
};

// An mlx_device built from a C++ Device for one call.
class DV {
 public:
  explicit DV(const Device& d);
  ~DV();
  DV(const DV&) = delete;
  DV& operator=(const DV&) = delete;
  mlx_device get() const {
    return d_;
  }

 private:
  mlx_device d_;
};

// Output slots for mlx-c results. take() moves the result into a C++ value. An array slot starts as the null handle, the
// value stock's mlx_array_new returns: Quicksilver's mlx_array_new allocates an array that the result would replace.
class OutArray {
 public:
  OutArray();
  ~OutArray();
  OutArray(const OutArray&) = delete;
  OutArray& operator=(const OutArray&) = delete;
  mlx_array* out() {
    return &a_;
  }
  array take();

 private:
  mlx_array a_;
};

class OutVec {
 public:
  OutVec();
  ~OutVec();
  OutVec(const OutVec&) = delete;
  OutVec& operator=(const OutVec&) = delete;
  mlx_vector_array* out() {
    return &v_;
  }
  std::vector<array> take();

 private:
  mlx_vector_array v_;
};

// C++ arrays from an mlx_vector_array the caller keeps owning.
std::vector<array> from_vector(mlx_vector_array v);

} // namespace mlx::core::bridge

// The function pointer of an mlx_* function, resolved once.
#define MLXC_FN(name)                                                  \
  ([]() -> decltype(&::name) {                                         \
    static decltype(&::name) fn_ =                                     \
        reinterpret_cast<decltype(&::name)>(                           \
            ::mlx::core::bridge::require(#name));                      \
    return fn_;                                                        \
  }())

// True if the ABI library exports the mlx_* function (checked once per call site).
#define MLXC_HAS(name)                                                 \
  ([]() -> bool {                                                      \
    static const bool has_ = ::mlx::core::bridge::exported(#name);     \
    return has_;                                                       \
  }())

// Call an mlx_* function that returns an int status; throw on failure.
#define MLXC_CALL(name, ...) \
  ::mlx::core::bridge::check(MLXC_FN(name)(__VA_ARGS__), #name)
