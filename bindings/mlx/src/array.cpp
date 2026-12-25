// `array` over an mlx_array handle (see include/mlx/array.h).
#include "bridge.h"

#include "mlx/ops.h"

namespace mlx::core {

namespace detail {

struct ArrayHandle {
  mlx_array a{nullptr};
  Shape shape;
  Dtype dtype{bool_};
  size_t size{0};

  // Filled by eval().
  bool evaluated{false};
  Strides strides;
  array::Flags flags{true, true, true};
  size_t data_size{0};
  const void* data{nullptr};

  explicit ArrayHandle(void* ctx) : a{ctx} {
    // Quicksilver gives all four facts in one call; stock mlx-c has only the four functions.
    using InfoFn = int (*)(size_t*, const int**, int*, size_t*, void*);
    static const InfoFn info = bridge::exported("qs_mlx_array_info")
        ? bridge::require_fn<InfoFn>("qs_mlx_array_info")
        : nullptr;
    if (info != nullptr) {
      size_t n = 0;
      const int* dims = nullptr;
      int dt = 0;
      if (info(&n, &dims, &dt, &size, ctx) != 0) {
        bridge::raise_qs_ext("qs_mlx_array_info");
      }
      shape = Shape(dims, dims + n);
      dtype = bridge::from_c(static_cast<mlx_dtype>(dt));
      return;
    }
    size_t nd = MLXC_FN(mlx_array_ndim)(a);
    const int* sh = MLXC_FN(mlx_array_shape)(a);
    shape = Shape(sh, sh + nd);
    dtype = bridge::from_c(MLXC_FN(mlx_array_dtype)(a));
    size = MLXC_FN(mlx_array_size)(a);
  }

  ~ArrayHandle() {
    if (a.ctx) {
      MLXC_FN(mlx_array_free)(a);
    }
  }

  ArrayHandle(const ArrayHandle&) = delete;
  ArrayHandle& operator=(const ArrayHandle&) = delete;

  void eval() {
    if (evaluated) {
      return;
    }
    MLXC_CALL(mlx_array_eval, a);
    auto nd = shape.size();
    const size_t* st = nd ? MLXC_FN(mlx_array_strides)(a) : nullptr;
    strides = Strides(nd, 0);
    for (size_t i = 0; i < nd; ++i) {
      strides[i] = static_cast<int64_t>(st[i]);
    }
    // Layout flags and the spanned buffer size, as MLX defines them.
    bool row = true, col = true;
    int64_t expect = 1;
    for (int i = static_cast<int>(nd) - 1; i >= 0; --i) {
      if (shape[i] != 1 && strides[i] != expect) {
        row = false;
      }
      expect *= shape[i];
    }
    expect = 1;
    for (size_t i = 0; i < nd; ++i) {
      if (shape[i] != 1 && strides[i] != expect) {
        col = false;
      }
      expect *= shape[i];
    }
    size_t span = size == 0 ? 0 : 1;
    size_t no_broadcast = 1;
    for (size_t i = 0; i < nd && size; ++i) {
      span += static_cast<size_t>(shape[i] - 1) *
          static_cast<size_t>(std::abs(strides[i]));
      if (strides[i] != 0) {
        no_broadcast *= shape[i];
      }
    }
    data_size = span;
    flags.row_contiguous = row;
    flags.col_contiguous = col;
    flags.contiguous = row || col || (size > 0 && no_broadcast == span);
    data = MLXC_FN(mlx_array_data_uint8)(a);
    if (data == nullptr && size > 0) {
      bridge::raise("mlx_array_data_uint8");
    }
    evaluated = true;
  }
};

} // namespace detail

array::array(Adopt, void* ctx) {
  try {
    h_ = std::make_shared<detail::ArrayHandle>(ctx);
  } catch (...) {
    MLXC_FN(mlx_array_free)(mlx_array{ctx});
    throw;
  }
}

array array::from_host(const void* data, Shape shape, Dtype dtype) {
  mlx_array a = MLXC_FN(mlx_array_new_data)(
      data, shape.data(), static_cast<int>(shape.size()), bridge::D(dtype));
  if (a.ctx == nullptr) {
    bridge::raise("mlx_array_new_data");
  }
  return array(Adopt{}, a.ctx);
}

array array::adopt_host(
    void* data,
    Shape shape,
    Dtype dtype,
    const std::function<void(void*)>& deleter) {
  struct Payload {
    void* data;
    std::function<void(void*)> deleter;
  };
  auto* payload = new Payload{data, deleter};
  mlx_array a = MLXC_FN(mlx_array_new_data_managed_payload)(
      data,
      shape.data(),
      static_cast<int>(shape.size()),
      bridge::D(dtype),
      payload,
      [](void* p) {
        std::unique_ptr<Payload> owned(static_cast<Payload*>(p));
        owned->deleter(owned->data);
      });
  if (a.ctx == nullptr) {
    std::unique_ptr<Payload> owned(payload);
    deleter(data);
    bridge::raise("mlx_array_new_data_managed_payload");
  }
  return array(Adopt{}, a.ctx);
}

array::array(const std::complex<float>& val, Dtype dtype)
    : array(from_iter(
          &static_cast<const complex64_t&>(complex64_t(val)),
          Shape{},
          dtype)) {}

array::array(std::initializer_list<float> data)
    : array(from_iter(
          data.begin(),
          Shape{static_cast<ShapeElem>(data.size())},
          float32)) {}

array::array(std::initializer_list<int> data, Dtype dtype)
    : array(from_iter(
          data.begin(),
          Shape{static_cast<ShapeElem>(data.size())},
          dtype)) {}

array::array(
    void* data,
    Shape shape,
    Dtype dtype,
    const std::function<void(void*)>& deleter)
    : array(
          deleter ? adopt_host(data, std::move(shape), dtype, deleter)
                  : from_host(data, std::move(shape), dtype)) {}

size_t array::size() const {
  return h_->size;
}

const Shape& array::shape() const {
  return h_->shape;
}

Dtype array::dtype() const {
  return h_->dtype;
}

const Strides& array::strides() const {
  h_->eval();
  return h_->strides;
}

const array::Flags& array::flags() const {
  h_->eval();
  return h_->flags;
}

size_t array::data_size() const {
  h_->eval();
  return h_->data_size;
}

void array::eval() {
  h_->eval();
}

const void* array::raw_data() const {
  h_->eval();
  return h_->data;
}

array::Status array::status() const {
  return h_->evaluated ? available : unscheduled;
}

void* array::ctx() const {
  return h_->a.ctx;
}

void* writable_data(const array& a) {
  const void* p = a.data<void>();
  if (a.size() == 0 || !bridge::exported("qs_mlx_array_writable_data")) {
    return const_cast<void*>(p);
  }
  using Fn = int (*)(void**, void*);
  static Fn fn =
      reinterpret_cast<Fn>(bridge::require("qs_mlx_array_writable_data"));
  void* out = nullptr;
  bridge::check(fn(&out, bridge::H(a).ctx), "qs_mlx_array_writable_data");
  return out;
}

void slice_update_into(
    array& src,
    const array& update,
    const Shape& start,
    const Shape& stop,
    const Shape& strides) {
  if (src.h_.use_count() != 1) {
    src = slice_update(src, update, start, stop, strides);
    return;
  }
  // The result has src's shape and dtype; only the cached host view goes stale.
  MLXC_CALL(
      mlx_slice_update,
      &src.h_->a,
      bridge::H(src),
      bridge::H(update),
      start.data(),
      start.size(),
      stop.data(),
      stop.size(),
      strides.data(),
      strides.size(),
      bridge::S(StreamOrDevice{}));
  src.h_->evaluated = false;
}

array::ArrayIterator::ArrayIterator(const array& arr, int idx)
    : arr(arr), idx(idx) {
  if (arr.ndim() == 0) {
    throw std::invalid_argument("Cannot iterate over 0-d array.");
  }
}

array::ArrayIterator::reference array::ArrayIterator::operator*() const {
  auto start = Shape(arr.ndim(), 0);
  auto end = arr.shape();
  auto shape = arr.shape();
  shape.erase(shape.begin());
  start[0] = idx;
  end[0] = idx + 1;
  return reshape(slice(arr, start, end), shape);
}

} // namespace mlx::core
