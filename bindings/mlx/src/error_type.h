// The C++ exception type of an error the mlx-c ABI reported. The ABI carries only the text, so the
// type MLX 0.33.0 throws is found from it. Python sees out_of_range as IndexError, invalid_argument
// as ValueError, runtime_error as RuntimeError and overflow_error as OverflowError. tests/error_type_test.cpp holds the table.
#pragma once

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <string>

namespace mlx::core::bridge {

enum class ErrorType { invalid_argument, out_of_range, runtime_error, overflow_error };

// The name X of a text "<op>: X" or "<op>: X (<arrays>)", where X is one of Quicksilver's error
// names (packages/quicksilver-core/types.zig Error), written in CamelCase; empty for any other text.
inline std::string error_name(const std::string& msg) {
  auto end = std::min(msg.find(" ("), msg.size());
  auto colon = msg.rfind(": ", end);
  if (colon == std::string::npos || colon + 2 >= end) {
    return "";
  }
  auto name = msg.substr(colon + 2, end - colon - 2);
  bool camel = std::isupper(static_cast<unsigned char>(name[0])) &&
      std::any_of(name.begin(), name.end(), [](unsigned char c) { return std::islower(c); }) &&
      std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isalnum(c); });
  return camel ? name : "";
}

inline ErrorType error_type(const std::string& msg) {
  auto has = [&msg](std::initializer_list<const char*> texts) {
    return std::any_of(texts.begin(), texts.end(), [&msg](const char* t) {
      return msg.find(t) != std::string::npos;
    });
  };
  // Our own faults are not the caller's: out of memory must not look like a refused argument.
  if (auto name = error_name(msg); !name.empty()) {
    bool callers = name == "InvalidShape" || name == "InvalidDType" ||
        name == "UnsupportedDType" || name == "ThreadgroupSizeExceeded";
    return callers ? ErrorType::invalid_argument : ErrorType::runtime_error;
  }
  if (has({"is outside the supported range ["})) {
    return ErrorType::overflow_error;
  }
  if (has({"larger than the maximum working set size", "[load_gguf] Failed to open", "[load_gguf] Only supports", "[save_gguf] array type",
           "[save_gguf] can only serialize", "nvalid axes to ignore"})) {
    return ErrorType::invalid_argument;
  }
  if (has({"nvalid axis", "nvalid axes", "xis is out of bounds", "is out of bounds for array with",
           "axis out of bounds", "axis_a out of bounds", "axis_b out of bounds"})) {
    return ErrorType::out_of_range;
  }
  if (has({"NYI", "ot implemented", "Failed to ", " failed", "only run on GPU", "no Stream(",
           "Compil", "::eval_", "[metal::", "[load] ", "[load_gguf] ", "[load_safetensors] ",
           "[safetensor] ", "[save_gguf] ", "[read] ", "[write] ", "[malloc] ", "[eval] ",
           "[deserialize_variant] ", "No Metal back-end", "received invalid dtype",
           "no data after eval", "Only allowed on integer or boolean", "invalid data size",
           "[uniform] Unsupported type", "[StreamContext] "})) {
    return ErrorType::runtime_error;
  }
  return ErrorType::invalid_argument;
}

} // namespace mlx::core::bridge
