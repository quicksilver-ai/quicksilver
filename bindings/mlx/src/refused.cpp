// MLX C++ API the binding refuses: features with no route through the mlx-c ABI that the
// binding takes (function transformations, export, distributed, graph printing), and MLX 0.33.0
// functions the pinned mlx-c has no function for. Each throws std::runtime_error saying so.
#include "bridge.h"

#include "mlx/distributed/distributed.h"
#include "mlx/distributed/ops.h"
#include "mlx/einsum.h"
#include "mlx/export.h"
#include "mlx/fast.h"
#include "mlx/fft.h"
#include "mlx/graph_utils.h"
#include "mlx/io.h"
#include "mlx/linalg.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"

namespace mlx::core {

namespace {
[[noreturn]] void transform(const char* name) {
  bridge::refuse(
      std::string("[") + name +
      "] Function transformations (grad, vjp, jvp, vmap, checkpoint)");
}
[[noreturn]] void not_in_pin(const char* name) {
  throw std::runtime_error(
      std::string("[") + name +
      "] MLX 0.33.0 added this function after the pinned mlx-c; the mlx-c "
      "ABI has no function for it.");
}
} // namespace

// Function transformations.
std::pair<std::vector<array>, std::vector<array>> vjp(
    const std::function<std::vector<array>(const std::vector<array>&)>&,
    const std::vector<array>&,
    const std::vector<array>&) {
  transform("vjp");
}

std::pair<std::vector<array>, std::vector<array>> jvp(
    const std::function<std::vector<array>(const std::vector<array>&)>&,
    const std::vector<array>&,
    const std::vector<array>&) {
  transform("jvp");
}

ValueAndGradFn value_and_grad(
    const std::function<std::vector<array>(const std::vector<array>&)>&,
    const std::vector<int>&) {
  transform("value_and_grad");
}

std::function<std::vector<array>(const std::vector<array>&)> checkpoint(
    std::function<std::vector<array>(const std::vector<array>&)>) {
  transform("checkpoint");
}

namespace detail {
std::pair<std::vector<array>, std::vector<array>> vmap_trace(
    const std::function<std::vector<array>(const std::vector<array>&)>&,
    const std::vector<array>&,
    const std::vector<int>&) {
  transform("vmap");
}

std::vector<array> vmap_replace(
    const std::vector<array>&,
    const std::vector<array>&,
    const std::vector<array>&,
    const std::vector<int>&,
    const std::vector<int>&) {
  transform("vmap");
}
} // namespace detail

// Export and graph printing.
FunctionExporter exporter(
    const std::string&,
    const std::function<std::vector<array>(const Args&, const Kwargs&)>&,
    bool,
    const std::string&) {
  bridge::refuse("[exporter] Function export");
}

void FunctionExporter::operator()(const Args&, const Kwargs&) {
  bridge::refuse("[exporter] Function export");
}

void FunctionExporter::close() {
  bridge::refuse("[exporter] Function export");
}

void export_function(
    const std::string&,
    const std::function<std::vector<array>(const Args&, const Kwargs&)>&,
    const Args&,
    const Kwargs&,
    bool,
    const std::string&) {
  bridge::refuse("[export_function] Function export");
}

void export_function(
    const ExportCallback&,
    const std::function<std::vector<array>(const Args&, const Kwargs&)>&,
    const Args&,
    const Kwargs&,
    bool) {
  bridge::refuse("[export_function] Function export");
}

ImportedFunction import_function(const std::string&) {
  bridge::refuse("[import_function] Function import");
}

std::vector<array> ImportedFunction::operator()(const Args&, const Kwargs&)
    const {
  bridge::refuse("[import_function] Function import");
}

void NodeNamer::set_name(const array&, std::string) {
  bridge::refuse("[export_to_dot] Graph export");
}

void export_to_dot(std::ostream&, NodeNamer, const std::vector<array>&) {
  bridge::refuse("[export_to_dot] Graph export");
}

// Distributed. No backend is reachable through the binding, so is_available() is false.
namespace distributed {

bool is_available() {
  return false;
}

bool is_available(const std::string&) {
  return false;
}

Group init(bool, const std::string&) {
  bridge::refuse("[distributed] Distributed communication");
}

Group init(bool, const std::string&, AllGatherFactory) {
  bridge::refuse("[distributed] Distributed communication");
}

void clear_backends() {}

int Group::rank() const {
  bridge::refuse("[distributed] Distributed communication");
}

int Group::size() const {
  bridge::refuse("[distributed] Distributed communication");
}

Group Group::split(int, int) const {
  bridge::refuse("[distributed] Distributed communication");
}

array all_sum(const array&, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array all_gather(const array&, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array send(const array&, int, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array recv(Shape, Dtype, int, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array recv_like(const array&, int, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array all_max(const array&, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array all_min(const array&, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}
array sum_scatter(const array&, std::optional<Group>, StreamOrDevice) {
  bridge::refuse("[distributed] Distributed communication");
}

} // namespace distributed

// MLX 0.33.0 functions with no mlx-c function at the pin.
array signbit(const array&, StreamOrDevice) {
  not_in_pin("signbit");
}

std::tuple<array, array>
minmax(const array&, const std::vector<int>&, bool, StreamOrDevice) {
  not_in_pin("minmax");
}

array grouped_mm(array, array, array, StreamOrDevice) {
  not_in_pin("grouped_mm");
}

std::pair<std::vector<std::vector<int>>, std::string> einsum_path(
    const std::string&,
    const std::vector<array>&) {
  not_in_pin("einsum_path");
}

array searchsorted(
    const array&,
    const array&,
    const std::string&,
    const array&,
    StreamOrDevice) {
  not_in_pin("searchsorted with sorter");
}

array moveaxis(
    const array&,
    const std::vector<int>&,
    const std::vector<int>&,
    StreamOrDevice) {
  not_in_pin("moveaxis with several axes");
}

namespace linalg {
array vector_norm(
    const array&,
    double,
    const std::optional<std::vector<int>>&,
    bool,
    StreamOrDevice) {
  not_in_pin("vector_norm");
}
} // namespace linalg

namespace fft {
array stft(
    const array&,
    int,
    const std::optional<int>&,
    const std::optional<int>&,
    const std::optional<array>&,
    bool,
    const std::string&,
    FFTNorm,
    const std::optional<bool>&,
    StreamOrDevice) {
  not_in_pin("stft");
}

array istft(
    const array&,
    const std::optional<int>&,
    const std::optional<int>&,
    const std::optional<int>&,
    const std::optional<array>&,
    bool,
    FFTNorm,
    const std::optional<bool>&,
    const std::optional<int>&,
    StreamOrDevice) {
  not_in_pin("istft");
}
} // namespace fft

namespace fast {
std::vector<array> precompiled_cuda_kernel(
    const std::string&,
    const std::string&,
    const std::vector<array>&,
    const std::vector<Shape>&,
    const std::vector<Dtype>&,
    const std::vector<ScalarArg>&,
    std::tuple<int, int, int>,
    std::tuple<int, int, int>,
    int,
    std::optional<float>,
    bool,
    StreamOrDevice) {
  not_in_pin("precompiled_cuda_kernel");
}
} // namespace fast

} // namespace mlx::core
