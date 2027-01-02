# Build

Build on Linux or Windows (x64) with an NVIDIA CUDA toolkit supporting SM 8.0+
and `sm_120a` (CUDA 12.8+; Linux development uses CUDA 13.1). `gewell` builds
multi-architecture:

- **SM 12.0 (`sm_120a`)** (RTX PRO 6000 Blackwell, RTX 5090): runs all Gemma 4
  31B formats (BF16, FP8/NVFP4 `g0`, convrot G32), Gemma 4 26B A4B, and
  EmbeddingGemma 2.
- **SM 8.0+ (`sm_80`, `sm_86`, `sm_89`, `sm_90`, plus PTX)** (A100, RTX 3090,
  RTX 4090, H100, etc.): runs Gemma 4 31B convrot G32
  bundles (`gemma4-31b-g32-v1`) with BF16 or W8 vision and BF16 or W8 MTP
  assistants.

## Dependencies

- CMake 3.25+, a C++17 compiler supported by your CUDA toolkit, and Ninja or Make.
- CUDA toolkit (cuBLAS, cuBLASLt) and a compatible NVIDIA driver.
- cuDNN 9 headers and libraries (for the EmbeddingGemma 2 audio tower).
- OpenSSL, libpng, libjpeg, FFmpeg 8 dev packages (`libavformat`, `libavcodec`,
  `libavutil`, `libswscale`, `libswresample`), `pkg-config`, and `patch`.

On Debian/Ubuntu:

```bash
sudo apt-get install build-essential cmake ninja-build patch pkg-config \
  libssl-dev libpng-dev libjpeg-dev libavformat-dev libavcodec-dev \
  libavutil-dev libswscale-dev libswresample-dev
```

Verify FFmpeg 8 pkg-config metadata is visible:

```bash
pkg-config --modversion libavformat libavcodec libavutil libswscale libswresample
```

If FFmpeg or cuDNN live outside system paths, pass
`-DCMAKE_PREFIX_PATH=/path/to/ffmpeg/prefix` and/or `-DCUDNN_ROOT=/path/to/cudnn`
(or `.venv/lib/python3.12/site-packages/nvidia/cudnn` if installed via pip).

CMake fetches XGrammar and CUTLASS during configure. To use local checkouts
instead, pass `-DFETCHCONTENT_SOURCE_DIR_XGRAMMAR=...` (already patched with
`vendor/xgrammar/unicode-escapes.patch`) and `-DFETCHCONTENT_SOURCE_DIR_CUTLASS=...`.

## Build the engine

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DGEWELL_BUILD_DIAGNOSTICS=OFF
cmake --build build --target gewell --parallel 4
build/gewell --help
```

Pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` if `nvcc` isn't on `PATH`. Lower
`--parallel` if compilation runs low on host RAM.

Optional install:

```bash
cmake --install build --prefix "$HOME/.local"
```

Next: [prepare a model bundle](models.md) and [launch the server](launch.md).

## Tests

Host-only C++ libraries and tests (no CUDA required):

```bash
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGEWELL_ENABLE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build/host --parallel 4
ctest --test-dir build/host --output-on-failure
```

Pass `-DGEWELL_TOKENIZER_DIRECTORY=/path/to/bundle` to include the tokenizer,
grammar, and HTTP API tests (otherwise they skip).

For GPU tests, configure with `-DBUILD_TESTING=ON` and run
`ctest --test-dir build --output-on-failure`. `-DGEWELL_BUILD_DIAGNOSTICS=ON`
also builds `gewell_diagnostics`.

Python artifact and quantization tests (Python 3.10+, NumPy, pytest; PyTorch
optional for G32/W8 tests):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy pytest
.venv/bin/python -B -m pytest tests/test_*.py
```

Set `GEWELL_TEST_SERVING_SNAPSHOT` to also run the real-asset copy test.

## Windows (x64, MSVC + CUDA)

Verified on Windows x64 with Visual Studio 2022 (`vcvars64.bat`, MSVC 19.38+),
CUDA Toolkit 12.8, Ninja, `CMAKE_BUILD_TYPE=Release`, `vcpkg`
(`x64-windows-release`), and the NVIDIA cuDNN 9 Windows CUDA 12 archive.

### Prerequisites

Keep external dependency directories (such as `C:\gewell-deps`) outside the
Gewell source tree.

1. **Visual Studio 2022** (or Build Tools for Visual Studio 2022) with the
   *Desktop development with C++* workload (includes MSVC, CMake, and Ninja).
   If Visual Studio 2026 / toolset 18 is also installed, initialize the
   **VS 2022** x64 environment (`vcvars64.bat`) explicitly so `nvcc` uses a
   supported host compiler.
2. **NVIDIA CUDA Toolkit 12.8+** and a matching NVIDIA display driver.
3. **Git for Windows** (provides GNU `patch.exe` at
   `C:\Program Files\Git\usr\bin\patch.exe`, required by CMake to patch
   XGrammar during configure).
4. **cuDNN 9 Windows SDK archive** (matching your CUDA major version, e.g.
   `cudnn-windows-x86_64-9.x_cuda12-archive.zip` from NVIDIA's cuDNN
   downloads). Extract it outside the repo (e.g. `C:\gewell-deps\cudnn`).
   The archive must include `include\cudnn.h`, `lib\x64\cudnn64_9.lib`, and
   `bin\cudnn64_9.dll` — DLL-only packages (such as Python wheels without
   import `.lib` files) cannot link.
5. **vcpkg dependencies** (OpenSSL, libpng, libjpeg-turbo, FFmpeg 8+, pkgconf):

```bat
git clone --depth 1 https://github.com/microsoft/vcpkg.git C:\gewell-deps\vcpkg
C:\gewell-deps\vcpkg\bootstrap-vcpkg.bat -disableMetrics
```

From a **VS 2022 x64 Native Tools Command Prompt** (`vcvars64.bat`), install
the release triplet (using `x64-windows-release` avoids building Debug FFmpeg):

```bat
C:\gewell-deps\vcpkg\vcpkg.exe install ^
  openssl:x64-windows-release ^
  libpng:x64-windows-release ^
  libjpeg-turbo:x64-windows-release ^
  ffmpeg:x64-windows-release ^
  pkgconf:x64-windows-release
```

### Build the engine on Windows

From a **VS 2022 x64 Native Tools Command Prompt** (`vcvars64.bat`):

```bat
set "DEPS=C:\gewell-deps"
set "VCPKG_INSTALLED=%DEPS%\vcpkg\installed\x64-windows-release"
set "CUDNN_DIR=%DEPS%\cudnn"
set "PATH=%VCPKG_INSTALLED%\tools\pkgconf;%VCPKG_INSTALLED%\bin;%CUDNN_DIR%\bin;%PATH%"
set "PKG_CONFIG_PATH=%VCPKG_INSTALLED%\lib\pkgconfig"

cmake -S . -B build/win-cuda -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=%DEPS%/vcpkg/scripts/buildsystems/vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows-release ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe" ^
  -DCUDNN_ROOT=%CUDNN_DIR% ^
  -DPKG_CONFIG_EXECUTABLE=%VCPKG_INSTALLED%/tools/pkgconf/pkgconf.exe ^
  -DGEWELL_PATCH_EXECUTABLE="C:/Program Files/Git/usr/bin/patch.exe" ^
  -DGEWELL_ENABLE_CUDA=ON ^
  -DBUILD_TESTING=OFF ^
  -DGEWELL_BUILD_DIAGNOSTICS=OFF

cmake --build build/win-cuda --target gewell --parallel
build\win-cuda\gewell.exe --version
```

If Ninja or CMake are not already on `PATH`, add VS 2022's bundled copies
under `...\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja` and
`...\CMake\bin`.

### Run on Windows

At runtime, `cudnn64_9.dll` (and the vcpkg runtime DLLs if not copied next to
`gewell.exe`) must be on `PATH`:

```bat
set "PATH=C:\gewell-deps\cudnn\bin;C:\gewell-deps\vcpkg\installed\x64-windows-release\bin;%PATH%"
build\win-cuda\gewell.exe serve-http --model-dir C:\models\gemma4-31b-g32 ^
  --max-batch 1 --kv-cache-gpu-mib 4096 --model gemma-4-31b
```

### Tests on Windows

Host-only C++ libraries and tests (no CUDA required):

```bat
cmake -S . -B build/win-host -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=%DEPS%/vcpkg/scripts/buildsystems/vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows-release ^
  -DPKG_CONFIG_EXECUTABLE=%VCPKG_INSTALLED%/tools/pkgconf/pkgconf.exe ^
  -DGEWELL_PATCH_EXECUTABLE="C:/Program Files/Git/usr/bin/patch.exe" ^
  -DGEWELL_ENABLE_CUDA=OFF ^
  -DBUILD_TESTING=ON

cmake --build build/win-host --parallel
ctest --test-dir build/win-host --output-on-failure
```

Pass `-DGEWELL_TOKENIZER_DIRECTORY=C:/models/gemma4-31b-g32` to include the
tokenizer, grammar, and HTTP API tests. Note that POSIX filesystem FIFOs for
offline logit streaming are Linux-only; regular files and resident JSONL
stdin/stdout pipes work on Windows.
