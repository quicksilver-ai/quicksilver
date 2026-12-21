// mx.compile over mlx-c closures.
//
// detail::compile keeps one compiled mlx_closure per (function id, constants, shapeless): the
// first call wraps the function in an mlx_closure (mlx_closure_new_func_payload) and compiles it
// with mlx_compile; later calls apply the same compiled closure, so the ABI library's own trace
// cache is reused. A Python function also returns "extra" data (its output tree structure),
// which an mlx_closure cannot carry: the bridge records it whenever the library calls the
// function (a trace, or every call when the library does not trace) and otherwise returns the
// extra recorded for the same input dtypes and shapes (or ranks when shapeless).
#include "bridge.h"

#include <exception>
#include <map>
#include <mutex>

#include "mlx/compile.h"
#include "mlx/compile_impl.h"

namespace mlx::core {

namespace detail {

namespace {

bool& compile_disabled() {
  static bool disabled = [] {
    const char* v = std::getenv("MLX_DISABLE_COMPILE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return disabled;
}

using Signature = std::vector<int64_t>;

Signature signature(const std::vector<array>& inputs, bool with_shapes) {
  Signature sig;
  for (auto& a : inputs) {
    sig.push_back(static_cast<int64_t>(a.dtype().val()));
    sig.push_back(static_cast<int64_t>(a.ndim()));
    if (with_shapes) {
      sig.insert(sig.end(), a.shape().begin(), a.shape().end());
    }
  }
  return sig;
}

struct Entry {
  mlx_closure compiled{nullptr};
  // One compiled function can run on several threads at once; mu guards both maps.
  std::mutex mu;
  std::map<Signature, std::shared_ptr<void>> extra_by_shape;
  std::map<Signature, std::shared_ptr<void>> extra_by_rank;

  ~Entry() {
    if (compiled.ctx) {
      MLXC_FN(mlx_closure_free)(compiled);
    }
  }
};

// The function a running apply calls back into, per thread (nested compiles stack).
struct Call {
  const ArrayFnWithExtra* fun;
  bool called{false};
  std::shared_ptr<void> extra;
  std::exception_ptr error;
};
thread_local std::vector<Call*> calls;

int trampoline(mlx_vector_array* res, const mlx_vector_array in, void*) {
  if (calls.empty()) {
    return 1;
  }
  Call& call = *calls.back();
  try {
    auto inputs = bridge::from_vector(in);
    auto [outputs, extra] = (*call.fun)(inputs);
    call.called = true;
    call.extra = std::move(extra);
    // `res` is the callback's output slot. Stock mlx-c hands an empty handle that must be
    // assigned (mlx_vector_array_set); a library without that function hands a live vector.
    if (MLXC_HAS(mlx_vector_array_set)) {
      MLXC_CALL(mlx_vector_array_set, res, bridge::VA(outputs).get());
    } else {
      for (auto& o : outputs) {
        MLXC_CALL(mlx_vector_array_append_value, *res, bridge::H(o));
      }
    }
    return 0;
  } catch (...) {
    call.error = std::current_exception();
    return 1;
  }
}

} // namespace

class CompileCache {
 public:
  using Key = std::tuple<std::uintptr_t, std::vector<uint64_t>, bool>;

  std::shared_ptr<Entry> get(const Key& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      return it->second;
    }
    auto e = std::make_shared<Entry>();
    mlx_closure fn =
        MLXC_FN(mlx_closure_new_func_payload)(&trampoline, nullptr, nullptr);
    int rc = MLXC_FN(mlx_compile)(&e->compiled, fn, std::get<2>(key));
    MLXC_FN(mlx_closure_free)(fn);
    bridge::check(rc, "mlx_compile");
    entries_.emplace(key, e);
    return e;
  }

  void erase(std::uintptr_t fun_id) {
    std::vector<std::shared_ptr<Entry>> dead; // freed outside the lock
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto it = entries_.begin(); it != entries_.end();) {
        if (std::get<0>(it->first) == fun_id) {
          dead.push_back(std::move(it->second));
          it = entries_.erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  void clear() {
    std::map<Key, std::shared_ptr<Entry>> dead;
    {
      std::lock_guard<std::mutex> lock(mu_);
      std::swap(dead, entries_);
    }
  }

 private:
  std::mutex mu_;
  std::map<Key, std::shared_ptr<Entry>> entries_;
};

namespace {
std::shared_ptr<CompileCache>& cache_ptr() {
  static auto* c = new std::shared_ptr<CompileCache>(
      std::make_shared<CompileCache>()); // never destroyed: entries outlive teardown
  return *c;
}
} // namespace

ArrayFnWithExtra compile(
    ArrayFnWithExtra fun,
    std::uintptr_t fun_id,
    bool shapeless,
    std::vector<uint64_t> constants) {
  if (compile_disabled()) {
    return fun;
  }
  if (!fun) {
    throw std::invalid_argument(
        "[compile] Cannot compile a function without a target.");
  }
  auto entry = cache_ptr()->get({fun_id, std::move(constants), shapeless});
  return [fun = std::move(fun), entry, shapeless](
             const std::vector<array>& inputs) -> ArraysAndExtra {
    Call call{&fun};
    calls.push_back(&call);
    bridge::OutVec out;
    int rc;
    {
      bridge::VA in(inputs);
      rc = MLXC_FN(mlx_closure_apply)(out.out(), entry->compiled, in.get());
    }
    calls.pop_back();
    if (call.error) {
      std::rethrow_exception(call.error);
    }
    bridge::check(rc, "mlx_closure_apply");
    auto outputs = out.take();
    auto by_shape = signature(inputs, true);
    auto by_rank = signature(inputs, false);
    std::lock_guard<std::mutex> lock(entry->mu);
    if (call.called) {
      entry->extra_by_shape[by_shape] = call.extra;
      entry->extra_by_rank[by_rank] = call.extra;
      return {std::move(outputs), call.extra};
    }
    auto it = entry->extra_by_shape.find(by_shape);
    if (it != entry->extra_by_shape.end()) {
      return {std::move(outputs), it->second};
    }
    auto jt = entry->extra_by_rank.find(by_rank);
    if (shapeless && jt != entry->extra_by_rank.end()) {
      return {std::move(outputs), jt->second};
    }
    throw std::runtime_error(
        "[compile] The library reused a trace this binding did not see.");
  };
}

std::function<std::vector<array>(const std::vector<array>&)> compile(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    std::uintptr_t fun_id,
    bool shapeless,
    std::vector<uint64_t> constants) {
  ArrayFnWithExtra with_extra =
      [fun = std::move(fun)](const std::vector<array>& inputs) {
        return ArraysAndExtra{fun(inputs), nullptr};
      };
  auto compiled =
      compile(std::move(with_extra), fun_id, shapeless, std::move(constants));
  return [compiled = std::move(compiled)](const std::vector<array>& inputs) {
    return compiled(inputs).first;
  };
}

CompileCacheWeakPtr compile_cache() {
  return cache_ptr();
}

void compile_erase(const CompileCacheWeakPtr& cache, std::uintptr_t fun_id) {
  if (auto p = cache.lock()) {
    p->erase(fun_id);
  }
}

void compile_clear_cache(const CompileCacheWeakPtr& cache) {
  if (auto p = cache.lock()) {
    p->clear();
  }
}

} // namespace detail

std::function<std::vector<array>(const std::vector<array>&)> compile(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    bool shapeless) {
  if (detail::compile_disabled()) {
    return fun;
  }
  auto pfun = std::shared_ptr<std::function<std::vector<array>(
      const std::vector<array>&)>>(
      new std::function<std::vector<array>(const std::vector<array>&)>(fun),
      [cache = detail::compile_cache()](auto* p) {
        detail::compile_erase(cache, reinterpret_cast<std::uintptr_t>(p));
        delete p;
      });
  auto fun_id = reinterpret_cast<std::uintptr_t>(pfun.get());
  return detail::compile(
      [pfun](const std::vector<array>& inputs) { return (*pfun)(inputs); },
      fun_id,
      shapeless);
}

// The binding stops compiling at once (no mlx_compile is called); the library is told too
// when it exports the switch.
void disable_compile() {
  detail::compile_disabled() = true;
  if (bridge::exported("mlx_disable_compile")) {
    MLXC_CALL(mlx_disable_compile);
  }
}

void enable_compile() {
  detail::compile_disabled() = false;
  if (bridge::exported("mlx_enable_compile")) {
    MLXC_CALL(mlx_enable_compile);
  }
}

} // namespace mlx::core
