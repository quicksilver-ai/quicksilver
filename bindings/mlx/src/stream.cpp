// Devices and streams over mlx-c handles.
//
// MLX's C++ Stream is a value {index, device}; mlx-c passes streams as handles and cannot make a
// handle from an index. The bridge records every stream handle it receives from mlx-c in a
// registry keyed by (device, index), and S() looks the handle up there. When the library does
// not export mlx_stream_get_index, the bridge numbers streams per device in the order it first
// sees them (handles that mlx_stream_equal says are equal get the same number).
#include "bridge.h"

#include <map>
#include <mutex>

#include "mlx/backend/metal/metal.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

Device device_from_c(mlx_device d) {
  mlx_device_type t;
  int index = 0;
  MLXC_CALL(mlx_device_get_type, &t, d);
  MLXC_CALL(mlx_device_get_index, &index, d);
  return Device(t == MLX_CPU ? Device::cpu : Device::gpu, index);
}

struct Registry {
  std::mutex mu;
  struct Entry {
    Stream stream;
    mlx_stream handle;
  };
  std::vector<Entry> streams;
  struct TlsEntry {
    ThreadLocalStream stream;
    mlx_stream_thread_local handle;
  };
  std::vector<TlsEntry> tls;

  // Take ownership of `h` and return its C++ value.
  Stream add(mlx_stream h) {
    mlx_device dev = MLXC_FN(mlx_device_new)();
    Device device = Device::cpu;
    try {
      MLXC_CALL(mlx_stream_get_device, &dev, h);
      device = device_from_c(dev);
    } catch (...) {
      MLXC_FN(mlx_device_free)(dev);
      MLXC_FN(mlx_stream_free)(h);
      throw;
    }
    MLXC_FN(mlx_device_free)(dev);
    std::lock_guard<std::mutex> lock(mu);
    int index = -1;
    if (bridge::exported("mlx_stream_get_index")) {
      MLXC_CALL(mlx_stream_get_index, &index, h);
      for (auto& e : streams) {
        if (e.stream.index == index && e.stream.device == device) {
          MLXC_FN(mlx_stream_free)(h);
          return e.stream;
        }
      }
    } else {
      int count = 0;
      for (auto& e : streams) {
        if (e.stream.device == device) {
          if (MLXC_FN(mlx_stream_equal)(e.handle, h)) {
            MLXC_FN(mlx_stream_free)(h);
            return e.stream;
          }
          ++count;
        }
      }
      index = count;
    }
    streams.push_back({Stream(index, device), h});
    return streams.back().stream;
  }

  mlx_stream find(const Stream& s) {
    std::lock_guard<std::mutex> lock(mu);
    for (auto& e : streams) {
      if (e.stream == s) {
        return e.handle;
      }
    }
    std::ostringstream msg;
    msg << "[stream] Stream " << s.index << " on "
        << (s.device.type == Device::cpu ? "cpu" : "gpu")
        << " was not created through this binding.";
    throw std::invalid_argument(msg.str());
  }

  ThreadLocalStream add_tls(mlx_stream_thread_local h, Device d) {
    std::lock_guard<std::mutex> lock(mu);
    ThreadLocalStream s(-1 - static_cast<int>(tls.size()), d);
    tls.push_back({s, h});
    return s;
  }

  mlx_stream_thread_local find_tls(const ThreadLocalStream& s) {
    std::lock_guard<std::mutex> lock(mu);
    for (auto& e : tls) {
      if (e.stream.index == s.index && e.stream.device == s.device) {
        return e.handle;
      }
    }
    throw std::invalid_argument("[stream] Unknown thread-local stream.");
  }
};

Registry& registry() {
  static Registry* r = new Registry(); // never destroyed: handles outlive Python teardown
  return *r;
}

// The default stream of each device for this thread, as last read or set through the bridge, with its registry handle.
// The registry never frees or changes a handle, so an operation on a default stream needs no lock.
thread_local std::vector<Registry::Entry> tls_default_streams;

const Registry::Entry& cache_default_stream(const Stream& s) {
  Registry::Entry entry{s, registry().find(s)};
  for (auto& e : tls_default_streams) {
    if (e.stream.device == s.device) {
      e = entry;
      return e;
    }
  }
  return tls_default_streams.emplace_back(entry);
}

const Registry::Entry& default_stream_entry(const Device& d) {
  for (auto& e : tls_default_streams) {
    if (e.stream.device == d) {
      return e;
    }
  }
  mlx_stream h = MLXC_FN(mlx_stream_new)();
  int rc = MLXC_FN(mlx_get_default_stream)(&h, bridge::DV(d).get());
  if (rc != 0) {
    MLXC_FN(mlx_stream_free)(h);
    bridge::raise("mlx_get_default_stream");
  }
  return cache_default_stream(registry().add(h));
}

std::pair<int, int> key(const Device& d) {
  return {static_cast<int>(d.type), d.index};
}

} // namespace

namespace bridge {

mlx_stream S(const Stream& s) {
  return registry().find(s);
}

mlx_stream S(const StreamOrDevice& s) {
  if (std::holds_alternative<std::monostate>(s)) {
    return default_stream_entry(default_device()).handle;
  }
  if (auto* d = std::get_if<Device>(&s)) {
    return default_stream_entry(*d).handle;
  }
  if (auto* t = std::get_if<Device::DeviceType>(&s)) {
    return default_stream_entry(*t).handle;
  }
  return registry().find(to_stream(s));
}

mlx_stream S_io(const StreamOrDevice& s) {
  // Only the default changes, so a library without mlx_cuda_is_available (no CUDA backend)
  // counts as no CUDA.
  bool cuda = false;
  if (MLXC_HAS(mlx_cuda_is_available)) {
    MLXC_CALL(mlx_cuda_is_available, &cuda);
  }
  return !cuda && std::holds_alternative<std::monostate>(s) ? S(StreamOrDevice(Device::cpu)) : S(s);
}

} // namespace bridge

const Device& default_device() {
  static Device d = [] {
    mlx_device dev = MLXC_FN(mlx_device_new)();
    MLXC_CALL(mlx_get_default_device, &dev);
    auto out = device_from_c(dev);
    MLXC_FN(mlx_device_free)(dev);
    return out;
  }();
  return d;
}

void set_default_device(const Device& d) {
  MLXC_CALL(mlx_set_default_device, bridge::DV(d).get());
  const_cast<Device&>(default_device()) = d;
}

bool is_available(const Device& d) {
  bool r = false;
  MLXC_CALL(mlx_device_is_available, &r, bridge::DV(d).get());
  return r;
}

int device_count(Device::DeviceType type) {
  int r = 0;
  MLXC_CALL(
      mlx_device_count, &r, type == Device::cpu ? MLX_CPU : MLX_GPU);
  return r;
}

namespace {

using DeviceInfo =
    std::unordered_map<std::string, std::variant<std::string, size_t>>;

// Keys MLX 0.33.0 reports for Metal and CPU devices. Used only when the library does not
// export mlx_device_info_get_keys: each key is probed with the exported getters.
const char* kKnownInfoKeys[] = {
    "device_name",
    "architecture",
    "max_buffer_length",
    "max_recommended_working_set_size",
    "memory_size",
    "total_memory",
    "free_memory",
    "resource_limit",
};

DeviceInfo read_device_info(const Device& d) {
  DeviceInfo out;
  mlx_device_info info = MLXC_FN(mlx_device_info_new)();
  struct Free {
    mlx_device_info i;
    ~Free() {
      MLXC_FN(mlx_device_info_free)(i);
    }
  } guard{info};
  MLXC_CALL(mlx_device_info_get, &guard.i, bridge::DV(d).get());
  std::vector<std::string> keys;
  if (bridge::exported("mlx_device_info_get_keys")) {
    struct FreeKeys {
      mlx_vector_string v = MLXC_FN(mlx_vector_string_new)();
      ~FreeKeys() {
        MLXC_FN(mlx_vector_string_free)(v);
      }
    } ks;
    MLXC_CALL(mlx_device_info_get_keys, &ks.v, guard.i);
    size_t n = MLXC_FN(mlx_vector_string_size)(ks.v);
    for (size_t i = 0; i < n; ++i) {
      char* s = nullptr;
      MLXC_CALL(mlx_vector_string_get, &s, ks.v, i);
      keys.emplace_back(s);
    }
  } else {
    keys.assign(std::begin(kKnownInfoKeys), std::end(kKnownInfoKeys));
  }
  for (auto& k : keys) {
    const char* s = nullptr;
    if (MLXC_FN(mlx_device_info_get_string)(&s, guard.i, k.c_str()) == 0 && s) {
      out[k] = std::string(s);
      continue;
    }
    size_t v = 0;
    if (MLXC_FN(mlx_device_info_get_size)(&v, guard.i, k.c_str()) == 0) {
      out[k] = v;
    }
  }
  return out;
}

} // namespace

const DeviceInfo& device_info(const Device& d) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, DeviceInfo> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key(d));
  if (it == cache.end()) {
    it = cache.emplace(key(d), read_device_info(d)).first;
  }
  return it->second;
}

namespace metal {
const DeviceInfo& device_info() {
  return mlx::core::device_info(Device(Device::gpu, 0));
}
} // namespace metal

Stream default_stream(Device d) {
  return default_stream_entry(d).stream;
}

std::optional<Stream> peek_default_stream(Device d) {
  return default_stream(d);
}

void set_default_stream(Stream s) {
  MLXC_CALL(mlx_set_default_stream, bridge::S(s));
  cache_default_stream(s);
}

Stream new_stream(Device d) {
  mlx_stream h = MLXC_FN(mlx_stream_new_device)(bridge::DV(d).get());
  return registry().add(h);
}

Stream new_thread_unsafe_stream(Device d) {
  mlx_stream h = MLXC_FN(mlx_stream_new_thread_unsafe)(bridge::DV(d).get());
  return registry().add(h);
}

ThreadLocalStream new_thread_local_stream(Device d) {
  mlx_stream_thread_local h =
      MLXC_FN(mlx_stream_thread_local_new)(bridge::DV(d).get());
  return registry().add_tls(h, d);
}

Stream stream_from_thread_local_stream(ThreadLocalStream tls) {
  mlx_stream_thread_local t = registry().find_tls(tls);
  mlx_stream h = MLXC_FN(mlx_stream_new)();
  int rc = MLXC_FN(mlx_stream_from_thread_local)(&h, t);
  if (rc != 0) {
    MLXC_FN(mlx_stream_free)(h);
    bridge::raise("mlx_stream_from_thread_local");
  }
  return registry().add(h);
}

void synchronize() {
  MLXC_CALL(mlx_synchronize_default);
}

void synchronize(Stream s) {
  MLXC_CALL(mlx_synchronize, bridge::S(s));
}

void synchronize(ThreadLocalStream s) {
  MLXC_CALL(mlx_synchronize_thread_local, registry().find_tls(s));
}

// MLX 0.33.0's clear_streams (scheduler.cpp:37-41) drops the compile cache and the command
// encoders (the calling thread's, and the global ones when called on the main thread). It
// leaves every thread's default stream as it was (stream.cpp default_stream_storage), so the
// per-thread cache of default streams stays valid in every thread and is not cleared.
void clear_streams() {
  MLXC_CALL(mlx_clear_streams);
}

} // namespace mlx::core
