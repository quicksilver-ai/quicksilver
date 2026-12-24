// SPDX-License-Identifier: Apache-2.0
// The part of MLX's array, primitive and compile interfaces that `mlx/compile/{trace,simplify,fuse}.cpp` use, so that the
// tests can run those unmodified files without MLX. An array has no data except the value of a 0-D constant.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <stack>
#include <stdexcept>
#include <tuple>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mlx::core {

template <typename T>
using SmallUnorderedSet = std::unordered_set<T>;

using Shape = std::vector<int32_t>;

struct Stream {
  int index = 0;
  int device = 0;
  bool operator==(const Stream&) const = default;
};

struct Dtype {
  enum class Val : uint8_t {};
  Val val_;
  uint8_t size_;
  Val val() const { return val_; }
  uint8_t size() const { return size_; }
};

class array;

struct Primitive {
  // The caller's number of the first result.
  int label = -1;
  bool has_params = false;
  uint64_t params = 0;
  Stream stream_;
  virtual ~Primitive() = default;
  Stream stream() const { return stream_; }
  virtual bool is_equivalent(const Primitive& other) const {
    return has_params && other.has_params && params == other.params;
  }
  std::vector<Shape> output_shapes(const std::vector<array>&) { throw std::logic_error("not used"); }
};

class array {
 public:
  // An array that an operation makes has not run; the others have their data.
  enum Status { unscheduled, available };
  struct Desc {
    Shape shape;
    Dtype dtype;
    std::shared_ptr<Primitive> primitive;
    std::vector<array> inputs;
    std::vector<array> siblings;
    int position = 0;
    int label = -1;
    bool has_value = false;
    uint64_t value = 0;
  };

  array(Shape shape, Dtype dtype, std::shared_ptr<Primitive> primitive, std::vector<array> inputs)
      : d_(new Desc{std::move(shape), dtype, std::move(primitive), std::move(inputs)}) {
    all().emplace_back(d_);
  }

  static std::vector<array> make_arrays(std::vector<Shape> shapes, const std::vector<Dtype>& types,
                                        const std::shared_ptr<Primitive>& primitive, const std::vector<array>& inputs) {
    std::vector<array> outputs;
    for (size_t i = 0; i < shapes.size(); ++i) {
      outputs.push_back(array(std::move(shapes[i]), types[i], primitive, inputs));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto siblings = outputs;
      siblings.erase(siblings.begin() + i);
      outputs[i].d_->siblings = std::move(siblings);
      outputs[i].d_->position = static_cast<int>(i);
    }
    return outputs;
  }

  std::uintptr_t id() const { return reinterpret_cast<std::uintptr_t>(d_); }
  const Shape& shape() const { return d_->shape; }
  Dtype dtype() const { return d_->dtype; }
  size_t ndim() const { return d_->shape.size(); }
  size_t size() const {
    size_t n = 1;
    for (auto s : d_->shape) n *= s;
    return n;
  }
  size_t nbytes() const { return size() * d_->dtype.size(); }
  bool has_primitive() const { return d_->primitive != nullptr; }
  Primitive& primitive() const { return *d_->primitive; }
  std::shared_ptr<Primitive>& primitive_ptr() const { return d_->primitive; }
  std::uintptr_t primitive_id() const { return reinterpret_cast<std::uintptr_t>(d_->primitive.get()); }
  std::vector<array>& inputs() const { return d_->inputs; }
  std::vector<array>& siblings() const { return d_->siblings; }
  int sibling_position() const { return d_->position; }
  std::vector<array> outputs() const {
    std::vector<array> r(d_->siblings.begin(), d_->siblings.begin() + d_->position);
    r.push_back(*this);
    r.insert(r.end(), d_->siblings.begin() + d_->position, d_->siblings.end());
    return r;
  }
  bool is_available() const { return d_->has_value; }
  Status status() const { return has_primitive() ? unscheduled : available; }
  bool is_tracer() const { return false; }
  void detach() {}
  template <typename T>
  const T* data() const { return reinterpret_cast<const T*>(&d_->value); }
  void set_tracer(bool) {}
  bool is_backward() const { return false; }
  void set_backward(bool) {}
  Desc& desc() const { return *d_; }

  // Descriptors refer to each other in circles, so the driver frees them all at once.
  static std::vector<std::unique_ptr<Desc>>& all() {
    static thread_local std::vector<std::unique_ptr<Desc>> v;
    return v;
  }

 private:
  Desc* d_;
};

#define ORACLE_PRIMITIVE(name) struct name : Primitive {};
#include "mlx/primitive_names.inc"
#undef ORACLE_PRIMITIVE

struct Synchronizer : Primitive {};

struct Compiled : Primitive {
  std::vector<array> inputs, outputs, tape;
  std::unordered_set<std::uintptr_t> constant_ids;
  Compiled(Stream s, std::vector<array> inputs, std::vector<array> outputs, std::vector<array> tape,
           std::unordered_set<std::uintptr_t> constant_ids)
      : inputs(std::move(inputs)), outputs(std::move(outputs)), tape(std::move(tape)), constant_ids(std::move(constant_ids)) {
    stream_ = s;
  }
};

namespace config {
inline int get(const char*, int default_value) { return default_value; }
} // namespace config

namespace detail {

struct InTracing {
  explicit InTracing(bool) {}
};

using ArraysAndExtra = std::pair<std::vector<array>, std::shared_ptr<void>>;
using ArrayFnWithExtra = std::function<ArraysAndExtra(const std::vector<array>&)>;
using ParentsMap = std::unordered_map<std::uintptr_t, std::vector<std::pair<array, int>>>;

std::pair<std::vector<array>, ParentsMap> compile_dfs(const std::vector<array>& inputs, std::vector<array>& outputs,
                                                      const std::vector<array>& original_inputs);
void compile_simplify(std::vector<array>& tape, ParentsMap& parents_map, std::vector<array>& outputs, int passes);
void compile_fuse(std::vector<array>& tape, ParentsMap& parents_map, const std::vector<array>& inputs,
                  std::vector<array>& outputs);
std::vector<array> compile_replace(const std::vector<array>& tape, const std::vector<array>& trace_inputs,
                                   const std::vector<array>& trace_outputs, const std::vector<array>& inputs, bool shapeless);
bool is_broadcast(const Primitive& p);
bool is_noop(const Primitive& p);
bool is_fusable(const Primitive& p);
void merge_one(array& dst, array& src, ParentsMap& parents_map);
void merge(array& dst, array& src, ParentsMap& parents_map);

} // namespace detail
} // namespace mlx::core
