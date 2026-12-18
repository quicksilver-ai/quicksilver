#!/usr/bin/env bash
# The stock MLX oracle for scripts/abi/parity.py, built without any MLX source build:
#   scripts/abi/oracle.sh <mlx-c checkout> <stage dir>
# 1. The prebuilt MLX 0.33.0 library, its headers and mlx.metallib come from the mlx-metal wheel,
#    pinned (URL + SHA-256) in scripts/ci/pins.tsv and fetched by scripts/ci/fetch-pinned.sh.
# 2. The C API is the pinned mlx-c checkout (the commit scripts/check-mlx-abi.sh pins), compiled
#    against that library into <stage>/lib/libmlxc.dylib. mlx-c 3a68346 targets MLX v0.32.5;
#    MLX 0.33.0 added defaulted C++ parameters at two call sites, which get their 0.33.0 default
#    values explicitly. No C signature changes.
# <stage>/include and <stage>/lib then form the stock provider prefix that parity.py and
# scripts/check-math-order.sh link against, so the same parity.c case program runs on both sides.
set -euo pipefail
cd "$(dirname "$0")/../.."
headers=${1:?provide the pinned mlx-c checkout}
stage=${2:?provide an empty or missing stage directory}
pin=$(sed -n 's/^pin=\([0-9a-f]\{40\}\)$/\1/p' scripts/check-mlx-abi.sh)
[[ -n $pin && $(git -C "$headers" rev-parse HEAD) == "$pin" ]] || { echo "oracle: $headers is not mlx-c $pin" >&2; exit 1; }
[[ -z $(git -C "$headers" status --porcelain -- mlx/c) ]] || { echo "oracle: $headers has local edits" >&2; exit 1; }
[[ ! -e $stage || -z $(ls -A "$stage") ]] || { echo "oracle: $stage is not empty" >&2; exit 1; }
mkdir -p "$stage/lib" "$stage/wheel"
stage=$(cd "$stage" && pwd -P)

wheel="$stage/mlx_metal.whl"
bash scripts/ci/fetch-pinned.sh mlx-metal "$wheel"
python3 -I -m zipfile -e "$wheel" "$stage/wheel"
for f in libmlx.dylib libjaccl.dylib mlx.metallib; do
  cp "$stage/wheel/mlx/lib/$f" "$stage/lib/$f"
done

cp -R "$headers" "$stage/include"
python3 -I - "$stage/include" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
edits = [
    ("mlx/c/fast.cpp",
     "            (mask.ctx ? std::make_optional(mlx_array_get_(mask))\n"
     "                      : std::nullopt),\n"
     "            mlx_stream_get_(s)));",
     "            (mask.ctx ? std::make_optional(mlx_array_get_(mask))\n"
     "                      : std::nullopt),\n"
     "            std::nullopt, /* state_at: MLX 0.33.0 default */\n"
     "            false, /* intermediate_states: MLX 0.33.0 default */\n"
     "            mlx_stream_get_(s)));"),
    ("mlx/c/ops.cpp",
     "            std::string(mode),\n"
     "            mlx_stream_get_(s)));\n"
     "  } catch (std::exception& e) {\n"
     "    mlx_error(e.what());\n"
     "    return 1;\n"
     "  }\n"
     "  return 0;\n"
     "}\n"
     "extern \"C\" int\n"
     "mlx_radians(",
     "            std::string(mode),\n"
     "            std::nullopt, /* global_scale: MLX 0.33.0 default */\n"
     "            mlx_stream_get_(s)));\n"
     "  } catch (std::exception& e) {\n"
     "    mlx_error(e.what());\n"
     "    return 1;\n"
     "  }\n"
     "  return 0;\n"
     "}\n"
     "extern \"C\" int\n"
     "mlx_radians("),
]
for rel, old, new in edits:
    path = root / rel
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"oracle: MLX 0.33.0 call-site edit does not apply to {rel}")
    path.write_text(text.replace(old, new))
PY

objs=()
for src in "$stage"/include/mlx/c/*.cpp; do
  obj="$stage/wheel/$(basename "$src" .cpp).o"
  clang++ -std=c++20 -O2 -fPIC -I"$stage/include" -I"$stage/wheel/mlx/include" -c "$src" -o "$obj"
  objs+=("$obj")
done
clang++ -shared -o "$stage/lib/libmlxc.dylib" "${objs[@]}" -L"$stage/lib" -lmlx \
  -Wl,-rpath,@loader_path -install_name @rpath/libmlxc.dylib
echo "oracle: MLX 0.33.0 (mlx-metal $(bash scripts/ci/fetch-pinned.sh --sha256 mlx-metal)) with mlx-c $pin in $stage"
