// Loading and saving arrays through mlx-c: safetensors and .npy by path, and through io::Reader /
// io::Writer objects (Python file objects) via mlx-c's custom reader and writer vtables.
#include "bridge.h"

#include <cstdio>
#include <exception>

#include "mlx/io.h"

namespace mlx::core {

namespace {

// --- maps ------------------------------------------------------------------

// mlx_map_*_iterator_next returns 0 for an entry, 2 at the end and 1 on an error (mlx-c map.cpp).
constexpr int kIteratorEnd = 2;

struct ArrayMap {
  mlx_map_string_to_array m = MLXC_FN(mlx_map_string_to_array_new)();
  ArrayMap() = default;
  explicit ArrayMap(const std::unordered_map<std::string, array>& in) {
    for (auto& [k, v] : in) {
      MLXC_CALL(mlx_map_string_to_array_insert, m, k.c_str(), bridge::H(v));
    }
  }
  ~ArrayMap() {
    MLXC_FN(mlx_map_string_to_array_free)(m);
  }
  std::unordered_map<std::string, array> take() const {
    std::unordered_map<std::string, array> out;
    auto it = MLXC_FN(mlx_map_string_to_array_iterator_new)(m);
    struct Free {
      mlx_map_string_to_array_iterator it;
      ~Free() {
        MLXC_FN(mlx_map_string_to_array_iterator_free)(it);
      }
    } guard{it};
    while (true) {
      const char* key = nullptr;
      mlx_array value = MLXC_FN(mlx_array_new)();
      int rc =
          MLXC_FN(mlx_map_string_to_array_iterator_next)(&key, &value, it);
      if (rc != 0) {
        MLXC_FN(mlx_array_free)(value);
        if (rc == kIteratorEnd) {
          break;
        }
        bridge::raise("mlx_map_string_to_array_iterator_next");
      }
      out.insert_or_assign(key, array(array::Adopt{}, value.ctx));
    }
    return out;
  }
};

struct StringMap {
  mlx_map_string_to_string m = MLXC_FN(mlx_map_string_to_string_new)();
  StringMap() = default;
  explicit StringMap(const std::unordered_map<std::string, std::string>& in) {
    for (auto& [k, v] : in) {
      MLXC_CALL(mlx_map_string_to_string_insert, m, k.c_str(), v.c_str());
    }
  }
  ~StringMap() {
    MLXC_FN(mlx_map_string_to_string_free)(m);
  }
  std::unordered_map<std::string, std::string> take() const {
    std::unordered_map<std::string, std::string> out;
    auto it = MLXC_FN(mlx_map_string_to_string_iterator_new)(m);
    struct Free {
      mlx_map_string_to_string_iterator it;
      ~Free() {
        MLXC_FN(mlx_map_string_to_string_iterator_free)(it);
      }
    } guard{it};
    while (true) {
      const char* key = nullptr;
      const char* value = nullptr;
      int rc =
          MLXC_FN(mlx_map_string_to_string_iterator_next)(&key, &value, it);
      if (rc == kIteratorEnd) {
        break;
      }
      bridge::check(rc, "mlx_map_string_to_string_iterator_next");
      out.insert_or_assign(key, value);
    }
    return out;
  }
};

// --- readers and writers ---------------------------------------------------
// The vtable calls run inside the library (possibly on its threads). They must not throw
// through C: the first exception is kept and rethrown after the mlx-c call returns.

struct Stream {
  std::shared_ptr<io::Reader> reader;
  std::shared_ptr<io::Writer> writer;
  std::string label;
  std::mutex mu;
  std::exception_ptr error;

  template <typename F, typename R>
  R guard(F&& f, R on_error) {
    try {
      return f();
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu);
      if (!error) {
        error = std::current_exception();
      }
      return on_error;
    }
  }
};

// The descriptor the library holds: a shared_ptr<Stream>, deleted by vt.free when the
// library frees its reader or writer (which can be after the call that created it, as
// loaded arrays read lazily).
Stream* desc(void* d) {
  return static_cast<std::shared_ptr<Stream>*>(d)->get();
}

std::ios_base::seekdir whence_to_dir(int whence) {
  switch (whence) {
    case SEEK_CUR:
      return std::ios_base::cur;
    case SEEK_END:
      return std::ios_base::end;
    default:
      return std::ios_base::beg;
  }
}

mlx_io_vtable vtable() {
  mlx_io_vtable vt{};
  vt.is_open = [](void* d) -> bool {
    auto* s = desc(d);
    return s->guard(
        [&] { return s->reader ? s->reader->is_open() : s->writer->is_open(); },
        false);
  };
  vt.good = [](void* d) -> bool {
    auto* s = desc(d);
    return s->guard(
        [&] { return s->reader ? s->reader->good() : s->writer->good(); },
        false);
  };
  vt.tell = [](void* d) -> size_t {
    auto* s = desc(d);
    return s->guard(
        [&] { return s->reader ? s->reader->tell() : s->writer->tell(); },
        size_t(0));
  };
  vt.seek = [](void* d, int64_t off, int whence) -> int {
    auto* s = desc(d);
    return s->guard(
        [&] {
          if (s->reader) {
            s->reader->seek(off, whence_to_dir(whence));
          } else {
            s->writer->seek(off, whence_to_dir(whence));
          }
          return 0;
        },
        -1);
  };
  vt.read = [](void* d, char* data, size_t n) -> size_t {
    auto* s = desc(d);
    return s->guard(
        [&] {
          s->reader->read(data, n);
          return n;
        },
        size_t(0));
  };
  vt.read_at_offset = [](void* d, char* data, size_t n, size_t off) -> size_t {
    auto* s = desc(d);
    return s->guard(
        [&] {
          s->reader->read(data, n, off);
          return n;
        },
        size_t(0));
  };
  vt.write = [](void* d, const char* data, size_t n) -> size_t {
    auto* s = desc(d);
    return s->guard(
        [&] {
          s->writer->write(data, n);
          return n;
        },
        size_t(0));
  };
  vt.label = [](void* d) -> const char* {
    return desc(d)->label.c_str();
  };
  vt.free = [](void* d) { delete static_cast<std::shared_ptr<Stream>*>(d); };
  return vt;
}

struct ReaderHandle {
  std::shared_ptr<Stream> s;
  mlx_io_reader r;
  explicit ReaderHandle(std::shared_ptr<io::Reader> in)
      : s(std::make_shared<Stream>()) {
    s->reader = std::move(in);
    s->label = s->reader->label();
    r = MLXC_FN(mlx_io_reader_new)(new std::shared_ptr<Stream>(s), vtable());
  }
  ~ReaderHandle() {
    MLXC_FN(mlx_io_reader_free)(r);
  }
  void rethrow() {
    if (s->error) {
      std::rethrow_exception(s->error);
    }
  }
};

struct WriterHandle {
  std::shared_ptr<Stream> s;
  mlx_io_writer w;
  explicit WriterHandle(std::shared_ptr<io::Writer> out)
      : s(std::make_shared<Stream>()) {
    s->writer = std::move(out);
    s->label = s->writer->label();
    w = MLXC_FN(mlx_io_writer_new)(new std::shared_ptr<Stream>(s), vtable());
  }
  ~WriterHandle() {
    MLXC_FN(mlx_io_writer_free)(w);
  }
  void rethrow() {
    if (s->error) {
      std::rethrow_exception(s->error);
    }
  }
};

} // namespace

SafetensorsLoad load_safetensors(const std::string& file, StreamOrDevice s) {
  ArrayMap arrays;
  StringMap meta;
  MLXC_CALL(mlx_load_safetensors, &arrays.m, &meta.m, file.c_str(), bridge::S_io(s));
  return {arrays.take(), meta.take()};
}

void save_safetensors(
    std::string file,
    std::unordered_map<std::string, array> a,
    std::unordered_map<std::string, std::string> metadata) {
  ArrayMap arrays(a);
  StringMap meta(metadata);
  MLXC_CALL(mlx_save_safetensors, file.c_str(), arrays.m, meta.m);
}

SafetensorsLoad load_safetensors(
    std::shared_ptr<io::Reader> in_stream,
    StreamOrDevice s) {
  ArrayMap arrays;
  StringMap meta;
  ReaderHandle r(std::move(in_stream));
  int rc = MLXC_FN(mlx_load_safetensors_reader)(
      &arrays.m, &meta.m, r.r, bridge::S_io(s));
  r.rethrow();
  bridge::check(rc, "mlx_load_safetensors_reader");
  return {arrays.take(), meta.take()};
}

void save_safetensors(
    std::shared_ptr<io::Writer> out_stream,
    std::unordered_map<std::string, array> a,
    std::unordered_map<std::string, std::string> metadata) {
  ArrayMap arrays(a);
  StringMap meta(metadata);
  WriterHandle w(std::move(out_stream));
  int rc = MLXC_FN(mlx_save_safetensors_writer)(w.w, arrays.m, meta.m);
  w.rethrow();
  bridge::check(rc, "mlx_save_safetensors_writer");
}

array load(std::shared_ptr<io::Reader> in_stream, StreamOrDevice s) {
  ReaderHandle r(std::move(in_stream));
  bridge::OutArray out;
  int rc = MLXC_FN(mlx_load_reader)(out.out(), r.r, bridge::S_io(s));
  r.rethrow();
  bridge::check(rc, "mlx_load_reader");
  return out.take();
}

void save(std::shared_ptr<io::Writer> out_stream, array a) {
  WriterHandle w(std::move(out_stream));
  int rc = MLXC_FN(mlx_save_writer)(w.w, bridge::H(a));
  w.rethrow();
  bridge::check(rc, "mlx_save_writer");
}

GGUFLoad load_gguf(const std::string& file, StreamOrDevice s) {
  using MetaKeysFn = int (*)(void**, void*);
  auto meta_keys_fn =
      bridge::require_fn<MetaKeysFn>("qs_mlx_io_gguf_get_metadata_keys");

  mlx_io_gguf gguf = MLXC_FN(mlx_io_gguf_new)();
  struct FreeGguf {
    mlx_io_gguf& g;
    ~FreeGguf() {
      MLXC_FN(mlx_io_gguf_free)(g);
    }
  } guard{gguf};
  MLXC_CALL(mlx_load_gguf, &gguf, file.c_str(), bridge::S_io(s));

  mlx_vector_string keys = MLXC_FN(mlx_vector_string_new)();
  struct FreeKeys {
    mlx_vector_string& k;
    ~FreeKeys() {
      MLXC_FN(mlx_vector_string_free)(k);
    }
  } keys_guard{keys};
  MLXC_CALL(mlx_io_gguf_get_keys, &keys, gguf);

  std::unordered_map<std::string, array> arrays;
  size_t n = MLXC_FN(mlx_vector_string_size)(keys);
  for (size_t i = 0; i < n; ++i) {
    const char* key = nullptr;
    MLXC_CALL(mlx_vector_string_get, &key, keys, i);
    bridge::OutArray out;
    MLXC_CALL(mlx_io_gguf_get_array, out.out(), gguf, key);
    arrays.insert_or_assign(key, out.take());
  }

  std::unordered_map<std::string, GGUFMetaData> metadata;
  mlx_vector_string meta_keys = MLXC_FN(mlx_vector_string_new)();
  FreeKeys meta_keys_guard{meta_keys};
  if (meta_keys_fn(&meta_keys.ctx, gguf.ctx) != 0) {
    bridge::raise_qs_ext("qs_mlx_io_gguf_get_metadata_keys");
  }
  size_t mn = MLXC_FN(mlx_vector_string_size)(meta_keys);
  for (size_t i = 0; i < mn; ++i) {
    const char* key = nullptr;
    MLXC_CALL(mlx_vector_string_get, &key, meta_keys, i);
    bool has = false;
    int rc = MLXC_FN(mlx_io_gguf_has_metadata_array)(&has, gguf, key);
    if (rc != 0 && rc != kIteratorEnd) {
      bridge::raise("mlx_io_gguf_has_metadata_array");
    }
    if (rc == 0 && has) {
      bridge::OutArray out;
      MLXC_CALL(mlx_io_gguf_get_metadata_array, out.out(), gguf, key);
      metadata.insert_or_assign(key, GGUFMetaData{out.take()});
      continue;
    }

    rc = MLXC_FN(mlx_io_gguf_has_metadata_string)(&has, gguf, key);
    if (rc != 0 && rc != kIteratorEnd) {
      bridge::raise("mlx_io_gguf_has_metadata_string");
    }
    if (rc == 0 && has) {
      mlx_string str = MLXC_FN(mlx_string_new)();
      struct FreeStr {
        mlx_string& s;
        ~FreeStr() {
          MLXC_FN(mlx_string_free)(s);
        }
      } str_guard{str};
      MLXC_CALL(mlx_io_gguf_get_metadata_string, &str, gguf, key);
      const char* data = MLXC_FN(mlx_string_data)(str);
      metadata.insert_or_assign(
          key, GGUFMetaData{std::string(data ? data : "")});
      continue;
    }

    rc = MLXC_FN(mlx_io_gguf_has_metadata_vector_string)(&has, gguf, key);
    if (rc != 0 && rc != kIteratorEnd) {
      bridge::raise("mlx_io_gguf_has_metadata_vector_string");
    }
    if (rc == 0 && has) {
      mlx_vector_string vstr = MLXC_FN(mlx_vector_string_new)();
      FreeKeys vstr_guard{vstr};
      MLXC_CALL(mlx_io_gguf_get_metadata_vector_string, &vstr, gguf, key);
      size_t vn = MLXC_FN(mlx_vector_string_size)(vstr);
      std::vector<std::string> vec;
      vec.reserve(vn);
      for (size_t j = 0; j < vn; ++j) {
        const char* item = nullptr;
        MLXC_CALL(mlx_vector_string_get, &item, vstr, j);
        vec.emplace_back(item ? item : "");
      }
      metadata.insert_or_assign(key, GGUFMetaData{std::move(vec)});
      continue;
    }

    throw std::runtime_error(
        std::string("[load_gguf] Metadata key not found in handle: ") + key);
  }
  return {std::move(arrays), std::move(metadata)};
}

void save_gguf(
    std::string,
    std::unordered_map<std::string, array>,
    std::unordered_map<std::string, GGUFMetaData>) {
  bridge::refuse("[save_gguf] GGUF saving (not routed by this binding)");
}

} // namespace mlx::core
