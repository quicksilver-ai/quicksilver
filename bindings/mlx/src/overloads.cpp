// MLX C++ overloads that have no mlx-c function of their own. MLX defines each of them in terms
// of another overload (the same way, in mlx/ops.cpp, mlx/fft.cpp and mlx/random.cpp); the
// definitions here make the same call, which reaches the ABI through the generated overload.
#include <numeric>

#include "bridge.h"

#include "mlx/fft.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/utils.h"

namespace mlx::core {

// Declared by python/src/convert.cpp (mx.array(x), __dlpack__(copy=True)). MLX makes an AsType
// node, which writes a new buffer. mlx-c has no forced copy: its astype returns a same-dtype
// input unchanged, and mlx_copy shares the input's buffer (Copy::eval), so a "copy" of a view
// kept the whole source buffer alive and aliased it. where(true, a, a) writes a new buffer
// with the same bits, as AsType does.
array astype(array a, Dtype dtype, bool force_copy, StreamOrDevice s = {});
array astype(array a, Dtype dtype, bool force_copy, StreamOrDevice s) {
  if (force_copy && dtype == a.dtype()) {
    return where(array(true), a, a, s);
  }
  return astype(std::move(a), dtype, s);
}

std::vector<array> atleast_1d(
    const std::vector<array>& arrays,
    StreamOrDevice s) {
  std::vector<array> out;
  out.reserve(arrays.size());
  for (const auto& a : arrays) {
    out.push_back(atleast_1d(a, s));
  }
  return out;
}

std::vector<array> atleast_2d(
    const std::vector<array>& arrays,
    StreamOrDevice s) {
  std::vector<array> out;
  out.reserve(arrays.size());
  for (const auto& a : arrays) {
    out.push_back(atleast_2d(a, s));
  }
  return out;
}

std::vector<array> atleast_3d(
    const std::vector<array>& arrays,
    StreamOrDevice s) {
  std::vector<array> out;
  out.reserve(arrays.size());
  for (const auto& a : arrays) {
    out.push_back(atleast_3d(a, s));
  }
  return out;
}

array flatten(const array& a, StreamOrDevice s) {
  return flatten(a, 0, a.ndim() - 1, s);
}

array slice(const array& a, Shape start, Shape stop, StreamOrDevice s) {
  return slice(
      a, std::move(start), std::move(stop), Shape(a.ndim(), 1), to_stream(s));
}

std::vector<array> split(const array& a, int num_splits, StreamOrDevice s) {
  return split(a, num_splits, 0, s);
}

std::vector<array> split(const array& a, const Shape& indices, StreamOrDevice s) {
  return split(a, indices, 0, s);
}

array take(const array& a, int index, int axis, StreamOrDevice s) {
  if (axis + static_cast<int>(a.ndim()) < 0 ||
      axis >= static_cast<int>(a.ndim())) {
    std::ostringstream msg;
    msg << "[take] Received invalid axis " << axis << " for array with "
        << a.ndim() << " dimensions.";
    throw std::out_of_range(msg.str());
  }
  if (a.size() == 0) {
    throw std::invalid_argument(
        "[take] Cannot do a non-empty take from an array with zero elements.");
  }
  axis = axis < 0 ? a.ndim() + axis : axis;
  index = index < 0 ? a.shape(axis) + index : index;
  Shape starts(a.ndim(), 0);
  Shape stops = a.shape();
  starts[axis] = index;
  stops[axis] = index + 1;
  return squeeze(slice(a, std::move(starts), std::move(stops), s), axis, s);
}

array take(const array& a, int index, StreamOrDevice s) {
  return take(flatten(a, s), index, 0, s);
}

array roll(const array& a, int shift, StreamOrDevice s) {
  auto shape = a.shape();
  return reshape(
      roll(flatten(a, s), Shape{shift}, std::vector<int>{0}, s),
      std::move(shape),
      s);
}

array roll(const array& a, int shift, int axis, StreamOrDevice s) {
  return roll(a, Shape{shift}, std::vector<int>{axis}, s);
}

array roll(
    const array& a,
    int shift,
    const std::vector<int>& axes,
    StreamOrDevice s) {
  Shape shifts(axes.size(), shift);
  return roll(a, shifts, axes, s);
}

array trace(const array& a, int offset, int axis1, int axis2, StreamOrDevice s) {
  auto dtype = a.dtype();
  return trace(a, offset, axis1, axis2, dtype, s);
}

array pad(
    const array& a,
    const std::vector<std::pair<int, int>>& pad_width,
    const array& pad_value,
    const std::string& mode,
    StreamOrDevice s) {
  std::vector<int> axes(a.ndim(), 0);
  std::iota(axes.begin(), axes.end(), 0);
  Shape lows;
  Shape highs;
  for (auto& pads : pad_width) {
    lows.push_back(pads.first);
    highs.push_back(pads.second);
  }
  return pad(a, axes, lows, highs, pad_value, mode, s);
}

array pad(
    const array& a,
    const std::pair<int, int>& pad_width,
    const array& pad_value,
    const std::string& mode,
    StreamOrDevice s) {
  return pad(
      a,
      std::vector<std::pair<int, int>>(a.ndim(), pad_width),
      pad_value,
      mode,
      s);
}

array operator+(const array& a, const array& b) {
  return add(a, b);
}

array operator-(const array& a) {
  return negative(a);
}

array operator-(const array& a, const array& b) {
  return subtract(a, b);
}

array operator*(const array& a, const array& b) {
  return multiply(a, b);
}

array operator/(const array& a, const array& b) {
  return divide(a, b);
}

// mlx-c's mlx_quantized_matmul omits MLX 0.33.0's optional NVFP4 `global_scale` parameter.
// When `global_scale` is absent we call `mlx_quantized_matmul` directly; when present we
// dispatch to Quicksilver's `qs_mlx_quantized_matmul_global_scale` if exported, otherwise
// fail closed with `bridge::not_in_abi` (preserving stock libmlxc behaviour).
array quantized_matmul(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    bool transpose,
    std::optional<int> group_size,
    std::optional<int> bits,
    const std::string& mode,
    const std::optional<array>& global_scale,
    StreamOrDevice s) {
  if (!global_scale.has_value()) {
    bridge::OutArray r0;
    MLXC_CALL(
        mlx_quantized_matmul,
        r0.out(),
        bridge::H(x),
        bridge::H(w),
        bridge::H(scales),
        bridge::OA(biases),
        transpose,
        mlx_optional_int{group_size.value_or(0), group_size.has_value()},
        mlx_optional_int{bits.value_or(0), bits.has_value()},
        mode.c_str(),
        bridge::S(s));
    return r0.take();
  }
  if (!bridge::exported("qs_mlx_quantized_matmul_global_scale")) {
    bridge::not_in_abi(__func__, "global_scale");
  }
  using QsQmmGsFn = int (*)(
      void**,
      void*,
      void*,
      void*,
      void*,
      bool,
      bool,
      int,
      bool,
      int,
      const char*,
      void*,
      void*);
  static QsQmmGsFn fn = reinterpret_cast<QsQmmGsFn>(
      bridge::require("qs_mlx_quantized_matmul_global_scale"));
  bridge::OutArray r0;
  int rc = fn(
      &r0.out()->ctx,
      bridge::H(x).ctx,
      bridge::H(w).ctx,
      bridge::H(scales).ctx,
      bridge::OA(biases).ctx,
      transpose,
      group_size.has_value(),
      group_size.value_or(0),
      bits.has_value(),
      bits.value_or(0),
      mode.c_str(),
      bridge::H(*global_scale).ctx,
      bridge::S(s).ctx);
  bridge::check(rc, "qs_mlx_quantized_matmul_global_scale");
  return r0.take();
}

namespace fft {

namespace {
std::vector<int> all_axes(const array& a) {
  std::vector<int> axes(a.ndim());
  std::iota(axes.begin(), axes.end(), 0);
  return axes;
}
// MLX's fft_impl(a, axes, ...): n is the input size along each axis, and for the inverse
// real transform the last one is 2 * (size - 1).
Shape sizes(const array& a, const std::vector<int>& axes, bool real_inverse) {
  Shape n;
  for (auto ax : axes) {
    n.push_back(a.shape(ax));
  }
  if (real_inverse && a.ndim() > 0) {
    n.back() = (n.back() - 1) * 2;
  }
  return n;
}
} // namespace

array fftn(const array& a, const std::vector<int>& axes, FFTNorm norm, StreamOrDevice s) {
  return fftn(a, sizes(a, axes, false), axes, norm, s);
}
array fftn(const array& a, FFTNorm norm, StreamOrDevice s) {
  return fftn(a, all_axes(a), norm, s);
}
array ifftn(const array& a, const std::vector<int>& axes, FFTNorm norm, StreamOrDevice s) {
  return ifftn(a, sizes(a, axes, false), axes, norm, s);
}
array ifftn(const array& a, FFTNorm norm, StreamOrDevice s) {
  return ifftn(a, all_axes(a), norm, s);
}
array rfftn(const array& a, const std::vector<int>& axes, FFTNorm norm, StreamOrDevice s) {
  return rfftn(a, sizes(a, axes, false), axes, norm, s);
}
array rfftn(const array& a, FFTNorm norm, StreamOrDevice s) {
  return rfftn(a, all_axes(a), norm, s);
}
array irfftn(const array& a, const std::vector<int>& axes, FFTNorm norm, StreamOrDevice s) {
  return irfftn(a, sizes(a, axes, true), axes, norm, s);
}
array irfftn(const array& a, FFTNorm norm, StreamOrDevice s) {
  return irfftn(a, all_axes(a), norm, s);
}

array fftshift(const array& a, StreamOrDevice s) {
  if (a.ndim() < 1) {
    return a;
  }
  return fftshift(a, all_axes(a), s);
}
array ifftshift(const array& a, StreamOrDevice s) {
  if (a.ndim() < 1) {
    return a;
  }
  return ifftshift(a, all_axes(a), s);
}

// mlx-c's fftfreq and rfftfreq call the float32 overload; another dtype has no parameter.
array fftfreq(int n, double d, Dtype dtype, StreamOrDevice s) {
  if (dtype != float32) {
    bridge::not_in_abi("fftfreq", "dtype");
  }
  bridge::OutArray r;
  MLXC_CALL(mlx_fft_fftfreq, r.out(), n, d, bridge::S(s));
  return r.take();
}
array rfftfreq(int n, double d, Dtype dtype, StreamOrDevice s) {
  if (dtype != float32) {
    bridge::not_in_abi("rfftfreq", "dtype");
  }
  bridge::OutArray r;
  MLXC_CALL(mlx_fft_rfftfreq, r.out(), n, d, bridge::S(s));
  return r.take();
}

} // namespace fft

namespace random {

array bernoulli(
    const array& p,
    const std::optional<array>& key,
    StreamOrDevice s) {
  return bernoulli(p, p.shape(), key, s);
}

array truncated_normal(
    const array& lower,
    const array& upper,
    Dtype dtype,
    const std::optional<array>& key,
    StreamOrDevice s) {
  auto shape = broadcast_shapes(lower.shape(), upper.shape());
  return truncated_normal(lower, upper, shape, dtype, key, s);
}

} // namespace random

} // namespace mlx::core
