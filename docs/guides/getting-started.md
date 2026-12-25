# Getting started

This guide installs `qpk`, the Quicksilver package manager, and `qsrv`, the Quicksilver server, then starts a model. The commands work from release qpk 0.7.0 on.

Serving a model needs a Mac with Apple silicon, because Metal is the only backend that runs today. The CUDA and AMD backends are parked. `qpk` itself also runs on Linux.

## Install

`qpk install qsrv` builds `qsrv` from source, so it needs Zig first. On a Mac, the installer and the build also need the Xcode Command Line Tools. Install them with `xcode-select --install` if `xcode-select -p` prints an error.

### 1. Install Zig 0.17.1

Quicksilver needs exactly the Zig version that `minimum_zig_version` in `build.zig.zon` names. These commands download the official archive to `~/.local/opt`, check its SHA-256 sum, unpack it there and link `zig` into `~/.local/bin`. Use the block for your platform.

Mac with Apple silicon:

<!-- install:zig:start -->
<!-- install:zig:darwin-arm64:start -->
```sh
curl -fsSL --create-dirs -o "$HOME/.local/opt/zig-aarch64-macos-0.17.1.tar.xz" https://ziglang.org/download/0.17.1/zig-aarch64-macos-0.17.1.tar.xz
echo "75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d  $HOME/.local/opt/zig-aarch64-macos-0.17.1.tar.xz" | shasum -a 256 -c -
mkdir -p "$HOME/.local/bin" && tar -xJf "$HOME/.local/opt/zig-aarch64-macos-0.17.1.tar.xz" -C "$HOME/.local/opt" && rm "$HOME/.local/opt/zig-aarch64-macos-0.17.1.tar.xz"
ln -sf "$HOME/.local/opt/zig-aarch64-macos-0.17.1/zig" "$HOME/.local/bin/zig"
"$HOME/.local/bin/zig" version
```
<!-- install:zig:darwin-arm64:end -->

Linux on x86-64:

<!-- install:zig:linux-x86_64:start -->
```sh
curl -fsSL --create-dirs -o "$HOME/.local/opt/zig-x86_64-linux-0.17.1.tar.xz" https://ziglang.org/download/0.17.1/zig-x86_64-linux-0.17.1.tar.xz
echo "3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a  $HOME/.local/opt/zig-x86_64-linux-0.17.1.tar.xz" | sha256sum -c -
mkdir -p "$HOME/.local/bin" && tar -xJf "$HOME/.local/opt/zig-x86_64-linux-0.17.1.tar.xz" -C "$HOME/.local/opt" && rm "$HOME/.local/opt/zig-x86_64-linux-0.17.1.tar.xz"
ln -sf "$HOME/.local/opt/zig-x86_64-linux-0.17.1/zig" "$HOME/.local/bin/zig"
"$HOME/.local/bin/zig" version
```
<!-- install:zig:linux-x86_64:end -->

Linux on Arm64:

<!-- install:zig:linux-arm64:start -->
```sh
curl -fsSL --create-dirs -o "$HOME/.local/opt/zig-aarch64-linux-0.17.1.tar.xz" https://ziglang.org/download/0.17.1/zig-aarch64-linux-0.17.1.tar.xz
echo "a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795  $HOME/.local/opt/zig-aarch64-linux-0.17.1.tar.xz" | sha256sum -c -
mkdir -p "$HOME/.local/bin" && tar -xJf "$HOME/.local/opt/zig-aarch64-linux-0.17.1.tar.xz" -C "$HOME/.local/opt" && rm "$HOME/.local/opt/zig-aarch64-linux-0.17.1.tar.xz"
ln -sf "$HOME/.local/opt/zig-aarch64-linux-0.17.1/zig" "$HOME/.local/bin/zig"
"$HOME/.local/bin/zig" version
```
<!-- install:zig:linux-arm64:end -->
<!-- install:zig:end -->

The last command prints `0.17.1`. The qpk installer in the next step puts `~/.local/bin` on your `PATH`.

### 2. Install qpk and qsrv

Choose one way. The first two install a ready-built `qpk`. Both put `qsrv` in the same place.

A. With the install script:

<!-- install:a:start -->
```sh
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
qpk install qsrv
```
<!-- install:a:end -->

The script prints where it put `qpk` and which shell start file it changed. To use `qpk` in the shell you are in, run the `. "$HOME/.local/bin/env"` line that it prints.

B. With Homebrew:

<!-- install:b:start -->
```sh
brew install quicksilver-ai/tap/qpk
qpk install qsrv
```
<!-- install:b:end -->

C. From source: this section comes with the commands as they ran from an empty clone.

### 3. Start a model

This section comes with the `qsrv` command and one request, as they ran.
