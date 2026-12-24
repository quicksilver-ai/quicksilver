// MLX 0.33.0's public `array` API over an mlx-c handle (hand-written for the binding).
//
// An array holds a shared reference to one mlx_array handle. Copies share the handle, as MLX's
// arrays share their descriptor. Shape and dtype are read from the handle when it is adopted;
// strides, flags and the data pointer after eval(). The graph internals of MLX's array
// (primitives, inputs, siblings, buffers, events) have no mlx-c route and are not declared.
#pragma once

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mlx/api.h"
#include "mlx/dtype.h"
#include "mlx/small_vector.h"

namespace mlx::core {

using ShapeElem = int32_t;
using Shape = SmallVector<ShapeElem>;
using Strides = SmallVector<int64_t>;

namespace detail {
struct ArrayHandle;
} // namespace detail

class MLX_API array {
 public:
  /** Construct a scalar array with zero dimensions. */
  template <typename T>
  explicit array(T val, Dtype dtype = TypeToDtype<T>());

  explicit array(const std::complex<float>& val, Dtype dtype = complex64);

  template <typename It>
  explicit array(
      It data,
      Shape shape,
      Dtype dtype =
          TypeToDtype<typename std::iterator_traits<It>::value_type>());

  template <typename T>
  explicit array(std::initializer_list<T> data, Dtype dtype = TypeToDtype<T>());

  /* Special case so empty lists default to float32. */
  explicit array(std::initializer_list<float> data);

  /* Special case so array({}, type) is an empty array. */
  explicit array(std::initializer_list<int> data, Dtype dtype);

  template <typename T>
  explicit array(
      std::initializer_list<T> data,
      Shape shape,
      Dtype dtype = TypeToDtype<T>());

  /* Build an array from a raw pointer. The data is copied into the ABI library and the
   * deleter runs after the copy. */
  explicit array(
      void* data,
      Shape shape,
      Dtype dtype,
      const std::function<void(void*)>& deleter);

  /** Adopt an mlx_array handle (its `ctx`); the array frees it. */
  struct Adopt {};
  array(Adopt, void* ctx);

  array& operator=(const array& other) && = delete;
  array& operator=(array&& other) && = delete;
  array(const array& other) = default;
  array(array&& other) = default;
  array& operator=(const array& other) & = default;
  array& operator=(array&& other) & noexcept = default;
  ~array() = default;

  size_t itemsize() const {
    return size_of(dtype());
  }
  size_t size() const;
  size_t nbytes() const {
    return size() * itemsize();
  }
  size_t ndim() const {
    return shape().size();
  }
  const Shape& shape() const;
  auto shape(int dim) const {
    return shape().at(dim < 0 ? dim + static_cast<int>(ndim()) : dim);
  }
  /** Strides in elements. Valid after eval(). */
  const Strides& strides() const;
  auto strides(int dim) const {
    return strides().at(dim < 0 ? dim + static_cast<int>(ndim()) : dim);
  }
  Dtype dtype() const;

  /** Evaluate the array. */
  void eval();

  template <typename T>
  T item();

  template <typename T>
  T item() const;

  struct MLX_API ArrayIterator {
    using iterator_category = std::random_access_iterator_tag;
    using difference_type = size_t;
    using value_type = const array;
    using reference = value_type;

    explicit ArrayIterator(const array& arr, int idx = 0);

    reference operator*() const;

    ArrayIterator& operator+(difference_type diff) {
      idx += diff;
      return *this;
    }

    ArrayIterator& operator++() {
      idx++;
      return *this;
    }

    friend bool operator==(const ArrayIterator& a, const ArrayIterator& b) {
      return a.arr.id() == b.arr.id() && a.idx == b.idx;
    }
    friend bool operator!=(const ArrayIterator& a, const ArrayIterator& b) {
      return !(a == b);
    }

   private:
    const array& arr;
    int idx;
  };

  ArrayIterator begin() const {
    return ArrayIterator(*this);
  }
  ArrayIterator end() const {
    return ArrayIterator(*this, shape(0));
  }

  /** A unique identifier for an array (its shared handle). */
  std::uintptr_t id() const {
    return reinterpret_cast<std::uintptr_t>(h_.get());
  }

  struct Flags {
    bool contiguous : 1;
    bool row_contiguous : 1;
    bool col_contiguous : 1;
  };

  /** Layout flags, from shape and strides. Valid after eval(). */
  const Flags& flags() const;

  /** Elements of the buffer spanned by the array. Valid after eval(). */
  size_t data_size() const;

  /** Host pointer to the first element. Evaluates the array if needed. It is read-only: MLX's
   * array also has a writable overload, but mlx-c hands out const data pointers
   * (mlx_array_data_*) and Quicksilver maps loaded weights read-only. */
  template <typename T>
  const T* data() const {
    return static_cast<const T*>(raw_data());
  }

  enum Status { unscheduled, evaluated, available };

  Status status() const;
  bool is_available() const {
    return status() == available;
  }
  void wait() {
    eval();
  }

  /** mlx-c exposes no tracer flag; arrays seen by the binding are never tracers. */
  bool is_tracer() const {
    return false;
  }

  /** The graph is owned by the ABI library; detaching is a no-op. */
  void detach() {}

  void overwrite_descriptor(const array& other) {
    h_ = other.h_;
  }

  /** The mlx_array handle's ctx (borrowed). */
  void* ctx() const;

 private:
  static array from_host(const void* data, Shape shape, Dtype dtype);
  static array adopt_host(
      void* data,
      Shape shape,
      Dtype dtype,
      const std::function<void(void*)>& deleter);
  const void* raw_data() const;

  template <typename It>
  static array from_iter(It src, Shape shape, Dtype dtype);

  friend MLX_API void slice_update_into(
      array& src,
      const array& update,
      const Shape& start,
      const Shape& stop,
      const Shape& strides);

  std::shared_ptr<detail::ArrayHandle> h_;
};

/** src = slice_update(src, update, start, stop, strides). When no other array shares src's handle,
 * the call names that handle as both source and result, so the ABI library may donate src's
 * buffer. MLX decides this at eval, from the graph. */
// mlx-c binding: the host memory of `a` for a caller that may write to it (numpy, memoryview,
// DLPack). On Quicksilver it waits for GPU work that still reads the array, which `data()` does not.
MLX_API void* writable_data(const array& a);

MLX_API void slice_update_into(
    array& src,
    const array& update,
    const Shape& start,
    const Shape& stop,
    const Shape& strides);

template <typename It>
array array::from_iter(It src, Shape shape, Dtype dtype) {
  size_t n = 1;
  for (auto d : shape) {
    n *= d;
  }
  std::vector<char> buf(n * size_of(dtype) + 1);
  auto copy = [&](auto* dst) { std::copy(src, src + n, dst); };
  switch (dtype) {
    case bool_:
      copy(reinterpret_cast<bool*>(buf.data()));
      break;
    case uint8:
      copy(reinterpret_cast<uint8_t*>(buf.data()));
      break;
    case uint16:
      copy(reinterpret_cast<uint16_t*>(buf.data()));
      break;
    case uint32:
      copy(reinterpret_cast<uint32_t*>(buf.data()));
      break;
    case uint64:
      copy(reinterpret_cast<uint64_t*>(buf.data()));
      break;
    case int8:
      copy(reinterpret_cast<int8_t*>(buf.data()));
      break;
    case int16:
      copy(reinterpret_cast<int16_t*>(buf.data()));
      break;
    case int32:
      copy(reinterpret_cast<int32_t*>(buf.data()));
      break;
    case int64:
      copy(reinterpret_cast<int64_t*>(buf.data()));
      break;
    case float16:
      copy(reinterpret_cast<float16_t*>(buf.data()));
      break;
    case float32:
      copy(reinterpret_cast<float*>(buf.data()));
      break;
    case float64:
      copy(reinterpret_cast<double*>(buf.data()));
      break;
    case bfloat16:
      copy(reinterpret_cast<bfloat16_t*>(buf.data()));
      break;
    case complex64:
      copy(reinterpret_cast<complex64_t*>(buf.data()));
      break;
  }
  return from_host(buf.data(), std::move(shape), dtype);
}

template <typename T>
array::array(T val, Dtype dtype /* = TypeToDtype<T>() */)
    : array(from_iter(&val, Shape{}, dtype)) {}

template <typename It>
array::array(
    It data,
    Shape shape,
    Dtype dtype /* = TypeToDtype<typename std::iterator_traits<It>::value_type>() */)
    : array(from_iter(data, std::move(shape), dtype)) {}

template <typename T>
array::array(
    std::initializer_list<T> data,
    Dtype dtype /* = TypeToDtype<T>() */)
    : array(from_iter(
          data.begin(),
          Shape{static_cast<ShapeElem>(data.size())},
          dtype)) {}

template <typename T>
array::array(
    std::initializer_list<T> data,
    Shape shape,
    Dtype dtype /* = TypeToDtype<T>() */)
    : array(from_iter(data.begin(), [&] {
        size_t n = 1;
        for (auto d : shape) {
          n *= d;
        }
        if (data.size() != n) {
          throw std::invalid_argument(
              "Data size and provided shape mismatch in array construction.");
        }
        return shape;
      }(), dtype)) {}

template <typename T>
T array::item() {
  if (size() != 1) {
    throw std::invalid_argument("item can only be called on arrays of size 1.");
  }
  eval();
  T value;
  std::memcpy(&value, data<void>(), sizeof(T));
  return value;
}

template <typename T>
T array::item() const {
  return const_cast<array*>(this)->item<T>();
}

template <typename T>
inline constexpr bool is_array_v =
    std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>, array>;

template <typename... T>
inline constexpr bool is_arrays_v = (is_array_v<T> && ...);

template <typename... T>
using enable_for_arrays_t = typename std::enable_if_t<is_arrays_v<T...>>;

} // namespace mlx::core
