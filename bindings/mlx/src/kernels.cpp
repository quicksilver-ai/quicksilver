// mx.fast.metal_kernel and mx.fast.cuda_kernel over mlx-c's kernel objects: the kernel is built
// once with mlx_fast_*_kernel_new, and each call fills a config (outputs, grid, threadgroup,
// template arguments) and applies it.
#include "bridge.h"

#include "mlx/fast.h"

namespace mlx::core::fast {

namespace {

struct Strings {
  mlx_vector_string v;
  explicit Strings(const std::vector<std::string>& in) {
    std::vector<const char*> p;
    p.reserve(in.size());
    for (auto& s : in) {
      p.push_back(s.c_str());
    }
    v = MLXC_FN(mlx_vector_string_new_data)(p.data(), p.size());
  }
  ~Strings() {
    MLXC_FN(mlx_vector_string_free)(v);
  }
};

template <typename Config, typename AddOut, typename Grid, typename Group,
          typename Init, typename Verbose, typename TInt, typename TBool,
          typename TDtype>
void fill_config(
    Config cfg,
    const std::vector<Shape>& output_shapes,
    const std::vector<Dtype>& output_dtypes,
    std::tuple<int, int, int> grid,
    std::tuple<int, int, int> threadgroup,
    const std::vector<std::pair<std::string, TemplateArg>>& template_args,
    std::optional<float> init_value,
    bool verbose,
    AddOut add_out, Grid set_grid, Group set_group, Init set_init,
    Verbose set_verbose, TInt t_int, TBool t_bool, TDtype t_dtype) {
  if (output_shapes.size() != output_dtypes.size()) {
    throw std::invalid_argument(
        "[metal_kernel] The number of output shapes and output dtypes differ.");
  }
  for (size_t i = 0; i < output_shapes.size(); ++i) {
    bridge::check(
        add_out(cfg, output_shapes[i].data(), output_shapes[i].size(),
                bridge::D(output_dtypes[i])),
        "kernel_config_add_output_arg");
  }
  bridge::check(
      set_grid(cfg, std::get<0>(grid), std::get<1>(grid), std::get<2>(grid)),
      "kernel_config_set_grid");
  bridge::check(
      set_group(cfg, std::get<0>(threadgroup), std::get<1>(threadgroup),
                std::get<2>(threadgroup)),
      "kernel_config_set_thread_group");
  if (init_value) {
    bridge::check(set_init(cfg, *init_value), "kernel_config_set_init_value");
  }
  bridge::check(set_verbose(cfg, verbose), "kernel_config_set_verbose");
  for (auto& [name, arg] : template_args) {
    if (auto* i = std::get_if<int>(&arg)) {
      bridge::check(t_int(cfg, name.c_str(), *i), "kernel_config_add_template_arg_int");
    } else if (auto* b = std::get_if<bool>(&arg)) {
      bridge::check(t_bool(cfg, name.c_str(), *b), "kernel_config_add_template_arg_bool");
    } else {
      bridge::check(
          t_dtype(cfg, name.c_str(), bridge::D(std::get<Dtype>(arg))),
          "kernel_config_add_template_arg_dtype");
    }
  }
}

} // namespace

CustomKernelFunction metal_kernel(
    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header,
    bool ensure_row_contiguous,
    bool atomic_outputs,
    const CompileOptions& compile_options) {
  const bool non_default_compile_options = !(compile_options == CompileOptions{});
  if (non_default_compile_options &&
      !bridge::exported("qs_mlx_fast_metal_kernel_set_math_mode")) {
    bridge::not_in_abi("metal_kernel", "compile_options");
  }
  Strings in(input_names), out(output_names);
  mlx_fast_metal_kernel k = MLXC_FN(mlx_fast_metal_kernel_new)(
      name.c_str(), in.v, out.v, source.c_str(), header.c_str(),
      ensure_row_contiguous, atomic_outputs);
  if (k.ctx == nullptr) {
    bridge::raise("mlx_fast_metal_kernel_new");
  }
  std::shared_ptr<void> kernel(k.ctx, [](void* p) {
    MLXC_FN(mlx_fast_metal_kernel_free)(mlx_fast_metal_kernel{p});
  });
  if (non_default_compile_options) {
    using SetMathModeFn = int (*)(void*, int);
    static SetMathModeFn set_mm = reinterpret_cast<SetMathModeFn>(
        bridge::require("qs_mlx_fast_metal_kernel_set_math_mode"));
    int rc = set_mm(kernel.get(), static_cast<int>(compile_options.math_mode));
    if (rc != 0) {
      if (bridge::exported("qs_ext_last_error")) {
        using LastErrFn = const char* (*)();
        static LastErrFn last_err = reinterpret_cast<LastErrFn>(
            bridge::require("qs_ext_last_error"));
        const char* msg = last_err();
        if (msg != nullptr && msg[0] != '\0') {
          throw std::invalid_argument(msg);
        }
      }
      bridge::raise("qs_mlx_fast_metal_kernel_set_math_mode");
    }
  }
  return [kernel](
             const std::vector<array>& inputs,
             const std::vector<Shape>& output_shapes,
             const std::vector<Dtype>& output_dtypes,
             std::tuple<int, int, int> grid,
             std::tuple<int, int, int> threadgroup,
             std::vector<std::pair<std::string, TemplateArg>> template_args,
             std::optional<float> init_value,
             bool verbose,
             StreamOrDevice s) {
    mlx_fast_metal_kernel_config cfg = MLXC_FN(mlx_fast_metal_kernel_config_new)();
    struct Free {
      mlx_fast_metal_kernel_config c;
      ~Free() {
        MLXC_FN(mlx_fast_metal_kernel_config_free)(c);
      }
    } guard{cfg};
    fill_config(
        cfg, output_shapes, output_dtypes, grid, threadgroup, template_args,
        init_value, verbose,
        MLXC_FN(mlx_fast_metal_kernel_config_add_output_arg),
        MLXC_FN(mlx_fast_metal_kernel_config_set_grid),
        MLXC_FN(mlx_fast_metal_kernel_config_set_thread_group),
        MLXC_FN(mlx_fast_metal_kernel_config_set_init_value),
        MLXC_FN(mlx_fast_metal_kernel_config_set_verbose),
        MLXC_FN(mlx_fast_metal_kernel_config_add_template_arg_int),
        MLXC_FN(mlx_fast_metal_kernel_config_add_template_arg_bool),
        MLXC_FN(mlx_fast_metal_kernel_config_add_template_arg_dtype));
    // MLX 0.33.0 runs a metal_kernel call without a stream on the GPU's default stream, not
    // on the default device's (mlx/backend/common/custom_kernel.cpp:20-31), so a call inside
    // `with mx.stream(mx.cpu)` still runs. mlx-c takes a concrete stream: resolve it here.
    StreamOrDevice resolved = std::holds_alternative<std::monostate>(s)
        ? StreamOrDevice(default_stream(Device::gpu))
        : s;
    bridge::OutVec res;
    MLXC_CALL(
        mlx_fast_metal_kernel_apply, res.out(),
        mlx_fast_metal_kernel{kernel.get()}, bridge::VA(inputs).get(), cfg,
        bridge::S(resolved));
    return res.take();
  };
}

CustomKernelFunction cuda_kernel(
    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header,
    bool ensure_row_contiguous,
    int shared_memory) {
  Strings in(input_names), out(output_names);
  mlx_fast_cuda_kernel k = MLXC_FN(mlx_fast_cuda_kernel_new)(
      name.c_str(), in.v, out.v, source.c_str(), header.c_str(),
      ensure_row_contiguous, shared_memory);
  if (k.ctx == nullptr) {
    bridge::raise("mlx_fast_cuda_kernel_new");
  }
  std::shared_ptr<void> kernel(k.ctx, [](void* p) {
    MLXC_FN(mlx_fast_cuda_kernel_free)(mlx_fast_cuda_kernel{p});
  });
  return [kernel](
             const std::vector<array>& inputs,
             const std::vector<Shape>& output_shapes,
             const std::vector<Dtype>& output_dtypes,
             std::tuple<int, int, int> grid,
             std::tuple<int, int, int> threadgroup,
             std::vector<std::pair<std::string, TemplateArg>> template_args,
             std::optional<float> init_value,
             bool verbose,
             StreamOrDevice s) {
    mlx_fast_cuda_kernel_config cfg = MLXC_FN(mlx_fast_cuda_kernel_config_new)();
    struct Free {
      mlx_fast_cuda_kernel_config c;
      ~Free() {
        MLXC_FN(mlx_fast_cuda_kernel_config_free)(c);
      }
    } guard{cfg};
    fill_config(
        cfg, output_shapes, output_dtypes, grid, threadgroup, template_args,
        init_value, verbose,
        MLXC_FN(mlx_fast_cuda_kernel_config_add_output_arg),
        MLXC_FN(mlx_fast_cuda_kernel_config_set_grid),
        MLXC_FN(mlx_fast_cuda_kernel_config_set_thread_group),
        MLXC_FN(mlx_fast_cuda_kernel_config_set_init_value),
        MLXC_FN(mlx_fast_cuda_kernel_config_set_verbose),
        MLXC_FN(mlx_fast_cuda_kernel_config_add_template_arg_int),
        MLXC_FN(mlx_fast_cuda_kernel_config_add_template_arg_bool),
        MLXC_FN(mlx_fast_cuda_kernel_config_add_template_arg_dtype));
    bridge::OutVec res;
    MLXC_CALL(
        mlx_fast_cuda_kernel_apply, res.out(),
        mlx_fast_cuda_kernel{kernel.get()}, bridge::VA(inputs).get(), cfg,
        bridge::S(s));
    return res.take();
  };
}

} // namespace mlx::core::fast
