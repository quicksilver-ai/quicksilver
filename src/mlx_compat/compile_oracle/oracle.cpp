// SPDX-License-Identifier: Apache-2.0
// Runs MLX's own compile passes on a graph of `compile_groups.zig` and writes what they decide as text. Test only.
#include <cstring>
#include <string>

#include "mlx/compile_impl.h"

using namespace mlx::core;

namespace {

struct Entry {
  const char* name;
  std::shared_ptr<Primitive> (*make)();
};

const Entry kPrimitives[] = {
#define ORACLE_PRIMITIVE(name) {#name, []() -> std::shared_ptr<Primitive> { return std::make_shared<name>(); }},
#include "mlx/primitive_names.inc"
#undef ORACLE_PRIMITIVE
};
constexpr int kCount = sizeof(kPrimitives) / sizeof(kPrimitives[0]);

// The caller's number of an array. A result of a kernel is the array that it stands for.
int label(const array& a) {
  if (!a.has_primitive()) return a.desc().label;
  if (auto* c = dynamic_cast<Compiled*>(&a.primitive())) return label(c->outputs[a.sibling_position()]);
  return a.primitive().label + a.sibling_position();
}

void put(std::string& s, const char* what, const std::vector<array>& v) {
  s += what;
  for (auto& a : v) s += " " + std::to_string(label(a));
}

// The arrays of a function in the order in which MLX's `eval_impl` runs them, last one first, after one that needs `outputs`.
std::deque<array> eval_order(const std::vector<array>& outputs) {
  struct FenceInfo {
    int stream_index;
    bool cross_device;
    uint32_t value{0};
  };
  std::unordered_map<uintptr_t, FenceInfo> needs_fence;
  const bool async = false;
  std::deque<array> tape;
  array synchronizer({}, Dtype{}, std::make_shared<Synchronizer>(), outputs);
#include "mlx/compile/eval_order.inc"
  return tape;
}

} // namespace

extern "C" {

int mlx_oracle_primitive(int i, const char** name, int* fusable, int* broadcast, int* noop) {
  if (i >= kCount) return 0;
  auto p = kPrimitives[i].make();
  *name = kPrimitives[i].name;
  *fusable = detail::is_fusable(*p);
  *broadcast = detail::is_broadcast(*p);
  *noop = detail::is_noop(*p);
  return 1;
}

// `g` is a list of numbers: ops {primitive, has params, params, stream}, arrays {op or -1, position, dtype, item size, rank,
// shape, inputs, has value, value}, arguments and results, each list after its length. Returns the length of the text, or -1.
long mlx_oracle_plan(const int64_t* g, char* out, size_t cap) {
  auto next = [&]() { return *g++; };
  std::vector<std::shared_ptr<Primitive>> ops(next());
  for (auto& o : ops) {
    o = kPrimitives[next()].make();
    o->has_params = next();
    o->params = next();
    o->stream_.index = static_cast<int>(next());
  }
  std::vector<array> arrays;
  const int n = next();
  for (int i = 0; i < n; ++i) {
    const int op = next();
    const int position = next();
    Dtype dtype{static_cast<Dtype::Val>(next()), 0};
    dtype.size_ = next();
    Shape shape(next());
    for (auto& s : shape) s = next();
    std::vector<array> inputs;
    for (int k = next(); k > 0; --k) inputs.push_back(arrays[next()]);
    array a(std::move(shape), dtype, op < 0 ? nullptr : ops[op], std::move(inputs));
    a.desc().label = i;
    a.desc().has_value = next();
    a.desc().value = next();
    if (op >= 0 && position == 0) ops[op]->label = i;
    arrays.push_back(a);
    // The last result of an operation: now all of them know each other.
    if (position > 0) {
      std::vector<array> all(arrays.end() - position - 1, arrays.end());
      for (int k = 0; k <= position; ++k) {
        auto siblings = all;
        siblings.erase(siblings.begin() + k);
        all[k].desc().siblings = std::move(siblings);
        all[k].desc().position = k;
      }
    }
  }
  std::vector<array> inputs, originals, outputs;
  for (int k = next(); k > 0; --k) {
    inputs.push_back(arrays[next()]);
    originals.push_back(array(inputs.back().shape(), inputs.back().dtype(), nullptr, {}));
  }
  for (int k = next(); k > 0; --k) outputs.push_back(arrays[next()]);

  std::string s;
  try {
    auto [tape, parents] = detail::compile_dfs(inputs, outputs, originals);
    detail::compile_simplify(tape, parents, outputs, 3);
    detail::compile_fuse(tape, parents, inputs, outputs);
    for (auto& a : tape) {
      auto* c = a.has_primitive() ? dynamic_cast<Compiled*>(&a.primitive()) : nullptr;
      if (c) {
        put(s, "kernel", c->tape);
        put(s, " in", c->inputs);
        s += " const";
        for (size_t i = 0; i < c->inputs.size(); ++i) {
          if (c->constant_ids.count(c->inputs[i].id())) s += " " + std::to_string(i);
        }
        put(s, " out", c->outputs);
      } else {
        s += "array " + std::to_string(label(a));
        put(s, " in", a.inputs());
      }
      s += "\n";
    }
    put(s, "return", outputs);
    s += "\nrun";
    auto order = eval_order(detail::compile_replace(tape, inputs, outputs, inputs, false));
    for (auto a = order.rbegin(); a + 1 != order.rend(); ++a) s += " " + std::to_string(label(a->outputs()[0]));
    s += "\n";
  } catch (const std::exception&) {
    s = "error\n";
  }
  array::all().clear();
  if (s.size() > cap) return -1;
  std::memcpy(out, s.data(), s.size());
  return static_cast<long>(s.size());
}

} // extern "C"
