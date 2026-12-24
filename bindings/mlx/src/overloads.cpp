// MLX C++ overloads that have no mlx-c function of their own. MLX defines each of them in terms
// of another overload (the same way, in mlx/ops.cpp, mlx/fft.cpp and mlx/random.cpp); the
// definitions here make the same call, which reaches the ABI through the generated overload.
#include <algorithm>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "bridge.h"

#include "mlx/fast.h"
#include "mlx/fft.h"
#include "mlx/linalg.h"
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

array signbit(const array& a, StreamOrDevice s) {
  if (issubdtype(a.dtype(), complexfloating)) {
    throw std::invalid_argument("[signbit] Not supported for complex types.");
  }
  if (a.size() == 0 || a.dtype() == bool_ ||
      issubdtype(a.dtype(), unsignedinteger)) {
    return zeros(a.shape(), bool_, s);
  }
  if (issubdtype(a.dtype(), signedinteger)) {
    return less(a, array(0, a.dtype()), s);
  }
  // IEEE-754 float16/bfloat16/float32/float64: sign bit is the MSB, which is 1
  // iff the same-width two's-complement signed integer is negative (< 0).
  Dtype int_dt = int32;
  if (a.dtype() == float16 || a.dtype() == bfloat16) {
    int_dt = int16;
  } else if (a.dtype() == float64) {
    int_dt = int64;
  }
  return less(view(a, int_dt, s), array(0, int_dt), s);
}

std::tuple<array, array>
minmax(const array& a, bool keepdims, StreamOrDevice s) {
  std::vector<int> axes(a.ndim());
  std::iota(axes.begin(), axes.end(), 0);
  return {min(a, axes, keepdims, s), max(a, axes, keepdims, s)};
}

std::tuple<array, array> minmax(
    const array& a,
    const std::vector<int>& axes,
    bool keepdims,
    StreamOrDevice s) {
  return {min(a, axes, keepdims, s), max(a, axes, keepdims, s)};
}

std::tuple<array, array>
minmax(const array& a, int axis, bool keepdims, StreamOrDevice s) {
  return {
      min(a, std::vector<int>{axis}, keepdims, s),
      max(a, std::vector<int>{axis}, keepdims, s)};
}

array moveaxis(
    const array& a,
    const std::vector<int>& source,
    const std::vector<int>& destination,
    StreamOrDevice s) {
  if (source.size() != destination.size()) {
    throw std::invalid_argument(
        "[moveaxis] `source` and `destination` arguments must have the same "
        "number of elements.");
  }
  if (source.empty()) {
    return a;
  }
  auto ndim = static_cast<int>(a.ndim());
  auto normalize = [ndim](const std::vector<int>& axes, const char* name) {
    std::vector<int> out;
    out.reserve(axes.size());
    std::vector<bool> seen(ndim, false);
    for (int ax : axes) {
      if (ax < -ndim || ax >= ndim) {
        std::ostringstream msg;
        msg << "[moveaxis] Invalid axis " << ax << " for array with " << ndim
            << " dimensions.";
        throw std::out_of_range(msg.str());
      }
      int norm = ax < 0 ? ax + ndim : ax;
      if (seen[norm]) {
        std::ostringstream msg;
        msg << "[moveaxis] Repeated axis " << ax << " in `" << name
            << "` argument.";
        throw std::invalid_argument(msg.str());
      }
      seen[norm] = true;
      out.push_back(norm);
    }
    return out;
  };
  auto src = normalize(source, "source");
  auto dst = normalize(destination, "destination");

  std::vector<bool> in_source(ndim, false);
  std::vector<int> reorder(ndim, -1);
  for (size_t i = 0; i < src.size(); ++i) {
    in_source[src[i]] = true;
    reorder[dst[i]] = src[i];
  }
  int pos = 0;
  for (int ax = 0; ax < ndim; ++ax) {
    if (!in_source[ax]) {
      while (reorder[pos] != -1) {
        ++pos;
      }
      reorder[pos++] = ax;
    }
  }
  bool is_identity = true;
  for (int i = 0; i < ndim; ++i) {
    if (reorder[i] != i) {
      is_identity = false;
      break;
    }
  }
  if (is_identity) {
    return a;
  }
  return transpose(a, reorder, s);
}

namespace linalg {

namespace {

Dtype at_least_float(const Dtype& d) {
  return issubdtype(d, inexact) ? d : promote_types(d, float32);
}

array l2_norm(
    const array& a,
    const std::vector<int>& axis,
    bool keepdims,
    StreamOrDevice s) {
  if (issubdtype(a.dtype(), complexfloating)) {
    return sqrt(sum(multiply(abs(a, s), abs(a, s), s), axis, keepdims, s), s);
  } else {
    auto x = issubdtype(a.dtype(), inexact)
        ? a
        : astype(a, at_least_float(a.dtype()), s);
    return sqrt(sum(square(x, s), axis, keepdims, s), s);
  }
}

} // namespace

array vector_norm(
    const array& a,
    const double ord,
    const std::optional<std::vector<int>>& axis,
    bool keepdims,
    StreamOrDevice s) {
  std::vector<int> ax;
  if (!axis) {
    ax.resize(a.ndim());
    std::iota(ax.begin(), ax.end(), 0);
  } else {
    ax = axis.value();
  }
  auto dtype = a.dtype() == complex64 ? float32 : at_least_float(a.dtype());
  auto x = issubdtype(a.dtype(), inexact) ? a : astype(a, dtype, s);

  if (ord == 0.0) {
    return astype(
        sum(not_equal(x, array(0, x.dtype()), s), ax, keepdims, s), dtype, s);
  } else if (ord == 1.0) {
    return sum(abs(x, s), ax, keepdims, s);
  } else if (ord == 2.0) {
    return l2_norm(x, ax, keepdims, s);
  } else if (ord == std::numeric_limits<double>::infinity()) {
    if (a.size() == 0) {
      return sum(abs(x, s), ax, keepdims, s);
    }
    return max(abs(x, s), ax, keepdims, s);
  } else if (ord == -std::numeric_limits<double>::infinity()) {
    return min(abs(x, s), ax, keepdims, s);
  } else {
    return power(
        sum(power(abs(x, s), array(ord, dtype), s), ax, keepdims, s),
        array(1.0 / ord, dtype),
        s);
  }
}

} // namespace linalg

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

// mlx-c's fftfreq and rfftfreq call the float32 overload; compose MLX 0.33.0's formula for
// other floating-point dtypes.
array fftfreq(int n, double d, Dtype dtype, StreamOrDevice s) {
  if (n <= 0) {
    throw std::invalid_argument("[fftfreq] `n` must be greater than 0.");
  }
  if (d == 0.0) {
    throw std::invalid_argument("[fftfreq] `d` must be non-zero.");
  }
  if (!issubdtype(dtype, floating)) {
    throw std::invalid_argument(
        "[fftfreq] `dtype` must be a floating-point type.");
  }
  if (dtype == float32) {
    bridge::OutArray r;
    MLXC_CALL(mlx_fft_fftfreq, r.out(), n, d, bridge::S(s));
    return r.take();
  }
  Dtype compute_dtype = dtype == float64 ? float64 : float32;
  auto pos = arange(0.0, static_cast<double>((n + 1) / 2), 1.0, compute_dtype, s);
  auto neg = arange(static_cast<double>(-(n / 2)), 0.0, 1.0, compute_dtype, s);
  auto freqs = concatenate({pos, neg}, s);
  auto scale = array(1.0 / (static_cast<double>(n) * d), compute_dtype);
  return astype(multiply(freqs, scale, s), dtype, s);
}

array rfftfreq(int n, double d, Dtype dtype, StreamOrDevice s) {
  if (n <= 0) {
    throw std::invalid_argument("[rfftfreq] `n` must be greater than 0.");
  }
  if (d == 0.0) {
    throw std::invalid_argument("[rfftfreq] `d` must be non-zero.");
  }
  if (!issubdtype(dtype, floating)) {
    throw std::invalid_argument(
        "[rfftfreq] `dtype` must be a floating-point type.");
  }
  if (dtype == float32) {
    bridge::OutArray r;
    MLXC_CALL(mlx_fft_rfftfreq, r.out(), n, d, bridge::S(s));
    return r.take();
  }
  Dtype compute_dtype = dtype == float64 ? float64 : float32;
  auto freqs = arange(0.0, static_cast<double>(n / 2 + 1), 1.0, compute_dtype, s);
  auto scale = array(1.0 / (static_cast<double>(n) * d), compute_dtype);
  return astype(multiply(freqs, scale, s), dtype, s);
}

namespace {

// Center a window of length <= n_fft inside an n_fft-length frame.
array prepare_window(
    const std::optional<array>& window,
    int win_length,
    int n_fft,
    const std::string& op,
    StreamOrDevice s) {
  array win =
      window.has_value() ? window.value() : ones({win_length}, float32, s);
  if (win.ndim() != 1) {
    throw std::invalid_argument(
        "[" + op + "] window must be a one-dimensional array.");
  }
  int wl = win.shape(0);
  if (wl > n_fft) {
    throw std::invalid_argument(
        "[" + op + "] window length must not exceed n_fft.");
  }
  if (wl < n_fft) {
    int pad_left = (n_fft - wl) / 2;
    int pad_right = n_fft - wl - pad_left;
    win = pad(
        win,
        {0},
        {pad_left},
        {pad_right},
        array(0, win.dtype()),
        "constant",
        s);
  }
  return win;
}

} // namespace

array stft(
    const array& x_in,
    int n_fft,
    const std::optional<int>& hop_length_,
    const std::optional<int>& win_length_,
    const std::optional<array>& window,
    bool center,
    const std::string& pad_mode,
    FFTNorm norm,
    const std::optional<bool>& onesided_,
    StreamOrDevice s) {
  if (n_fft <= 0) {
    throw std::invalid_argument("[stft] n_fft must be positive.");
  }
  if (x_in.ndim() < 1) {
    throw std::invalid_argument(
        "[stft] Input must have at least one dimension.");
  }
  int hop_length = hop_length_.value_or(n_fft / 4);
  int win_length = win_length_.value_or(n_fft);
  if (hop_length <= 0) {
    throw std::invalid_argument("[stft] hop_length must be positive.");
  }
  bool onesided = onesided_.value_or(x_in.dtype() != complex64);

  array win = prepare_window(window, win_length, n_fft, "stft", s);

  Shape lead = x_in.shape();
  lead.pop_back();
  int t = x_in.shape(-1);
  array x = reshape(x_in, {-1, t}, s);

  if (center) {
    int p = n_fft / 2;
    x = pad(x, {1}, {p}, {p}, array(0, x.dtype()), pad_mode, s);
  }
  int tp = x.shape(-1);
  if (tp < n_fft) {
    throw std::invalid_argument(
        "[stft] Input is too short for the given n_fft.");
  }
  int n_frames = 1 + (tp - n_fft) / hop_length;
  int b = x.shape(0);

  array frames = as_strided(
      x,
      {b, n_frames, n_fft},
      Strides{static_cast<int64_t>(tp), static_cast<int64_t>(hop_length), 1},
      0,
      s);
  frames = multiply(frames, win, s);

  array spec = onesided ? rfftn(frames, Shape{n_fft}, {-1}, norm, s)
                        : fftn(frames, Shape{n_fft}, {-1}, norm, s);
  spec = swapaxes(spec, -1, -2, s);

  Shape out_shape = lead;
  out_shape.push_back(spec.shape(-2));
  out_shape.push_back(n_frames);
  return reshape(spec, out_shape, s);
}

array istft(
    const array& stft_matrix,
    const std::optional<int>& n_fft_,
    const std::optional<int>& hop_length_,
    const std::optional<int>& win_length_,
    const std::optional<array>& window,
    bool center,
    FFTNorm norm,
    const std::optional<bool>& onesided_,
    const std::optional<int>& length_,
    StreamOrDevice s) {
  if (stft_matrix.ndim() < 2) {
    throw std::invalid_argument(
        "[istft] Input must have at least two dimensions (freq, frames).");
  }
  bool onesided = onesided_.value_or(true);
  int n_freq = stft_matrix.shape(-2);
  int n_fft = n_fft_.value_or(onesided ? (n_freq - 1) * 2 : n_freq);
  if (n_fft <= 0) {
    throw std::invalid_argument("[istft] n_fft must be positive.");
  }
  int hop_length = hop_length_.value_or(n_fft / 4);
  int win_length = win_length_.value_or(n_fft);
  if (hop_length <= 0) {
    throw std::invalid_argument("[istft] hop_length must be positive.");
  }

  array win = prepare_window(window, win_length, n_fft, "istft", s);

  Shape lead = stft_matrix.shape();
  int n_frames = lead.back();
  lead.pop_back();
  lead.pop_back();
  array z = reshape(stft_matrix, {-1, n_freq, n_frames}, s);
  int b = z.shape(0);
  z = swapaxes(z, -1, -2, s);

  array frames = onesided ? irfftn(z, Shape{n_fft}, {-1}, norm, s)
                          : real(ifftn(z, Shape{n_fft}, {-1}, norm, s), s);
  frames = multiply(frames, win, s);

  int seg = (n_fft + hop_length - 1) / hop_length;
  int wp = seg * hop_length;
  if (wp > n_fft) {
    frames = pad(
        frames,
        {2},
        {0},
        {wp - n_fft},
        array(0, frames.dtype()),
        "constant",
        s);
  }
  array c = reshape(frames, {b, n_frames, seg, hop_length}, s);

  array win_sq = square(win, s);
  if (wp > n_fft) {
    win_sq = pad(
        win_sq,
        {0},
        {0},
        {wp - n_fft},
        array(0, win_sq.dtype()),
        "constant",
        s);
  }
  array cw = broadcast_to(
      reshape(win_sq, {1, 1, seg, hop_length}, s),
      {1, n_frames, seg, hop_length},
      s);

  int out_blocks = n_frames + seg - 1;
  int out_len = out_blocks * hop_length;
  array signal = zeros({b, out_len}, frames.dtype(), s);
  array envelope = zeros({1, out_len}, frames.dtype(), s);
  for (int k = 0; k < seg; ++k) {
    array ck = reshape(
        slice(c, {0, 0, k, 0}, {b, n_frames, k + 1, hop_length}, s),
        {b, n_frames, hop_length},
        s);
    ck = pad(ck, {1}, {k}, {seg - 1 - k}, array(0, ck.dtype()), "constant", s);
    signal = add(signal, reshape(ck, {b, out_len}, s), s);

    array wk = reshape(
        slice(cw, {0, 0, k, 0}, {1, n_frames, k + 1, hop_length}, s),
        {1, n_frames, hop_length},
        s);
    wk = pad(wk, {1}, {k}, {seg - 1 - k}, array(0, wk.dtype()), "constant", s);
    envelope = add(envelope, reshape(wk, {1, out_len}, s), s);
  }
  signal =
      divide(signal, maximum(envelope, array(1e-8f, envelope.dtype()), s), s);

  int sig_len = n_fft + (n_frames - 1) * hop_length;
  int start = center ? n_fft / 2 : 0;
  if (length_.has_value()) {
    int length = length_.value();
    int stop = std::min(sig_len, start + length);
    signal = slice(signal, {0, start}, {b, stop}, s);
    int cur = signal.shape(-1);
    if (cur < length) {
      signal = pad(
          signal,
          {1},
          {0},
          {length - cur},
          array(0, signal.dtype()),
          "constant",
          s);
    }
  } else {
    int stop = center ? sig_len - n_fft / 2 : sig_len;
    signal = slice(signal, {0, start}, {b, stop}, s);
  }

  Shape out_shape = lead;
  out_shape.push_back(signal.shape(-1));
  return reshape(signal, out_shape, s);
}

} // namespace fft

namespace fast {

// mlx-c's mlx_fast_gated_delta_update omits MLX 0.33.0's `state_at` and `intermediate_states`
// parameters. When both are at their defaults we call `mlx_fast_gated_delta_update` directly;
// otherwise we dispatch to Quicksilver's `qs_mlx_fast_gated_delta_update_states` if exported,
// or fail closed with `bridge::not_in_abi` (preserving stock libmlxc behaviour).
std::vector<array> gated_delta_update(
    const array& q,
    const array& k,
    const array& v,
    const array& g,
    const array& beta,
    const std::optional<array>& state,
    const std::optional<array>& mask,
    std::optional<int> state_at,
    bool intermediate_states,
    StreamOrDevice s) {
  if (!state_at.has_value() && !intermediate_states) {
    bridge::OutVec r0;
    MLXC_CALL(
        mlx_fast_gated_delta_update,
        r0.out(),
        bridge::H(q),
        bridge::H(k),
        bridge::H(v),
        bridge::H(g),
        bridge::H(beta),
        bridge::OA(state),
        bridge::OA(mask),
        bridge::S(s));
    return r0.take();
  }
  if (!bridge::exported("qs_mlx_fast_gated_delta_update_states")) {
    if (state_at.has_value()) {
      bridge::not_in_abi(__func__, "state_at");
    }
    bridge::not_in_abi(__func__, "intermediate_states");
  }
  if (state_at.has_value() && intermediate_states) {
    throw std::invalid_argument(
        "[gated_delta_update] Pass at most one of state_at and intermediate_states.");
  }
  if (state_at.has_value() && q.ndim() >= 2) {
    int T = q.shape(1);
    if (*state_at <= 0 || *state_at >= T) {
      std::ostringstream msg;
      msg << "[gated_delta_update] state_at must be in (0, T) but got "
          << *state_at << " with T = " << T << ".";
      throw std::invalid_argument(msg.str());
    }
  }
  using QsGduStatesFn = int (*)(
      void**,
      void*,
      void*,
      void*,
      void*,
      void*,
      void*,
      void*,
      bool,
      int,
      bool,
      void*);
  static QsGduStatesFn fn = reinterpret_cast<QsGduStatesFn>(
      bridge::require("qs_mlx_fast_gated_delta_update_states"));
  bridge::OutVec r0;
  int rc = fn(
      &r0.out()->ctx,
      bridge::H(q).ctx,
      bridge::H(k).ctx,
      bridge::H(v).ctx,
      bridge::H(g).ctx,
      bridge::H(beta).ctx,
      bridge::OA(state).ctx,
      bridge::OA(mask).ctx,
      state_at.has_value(),
      state_at.value_or(0),
      intermediate_states,
      bridge::S(s).ctx);
  bridge::check(rc, "qs_mlx_fast_gated_delta_update_states");
  return r0.take();
}

} // namespace fast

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
