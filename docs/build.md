# Build

Build on Linux with an NVIDIA CUDA toolkit supporting SM 8.0+ and `sm_120a`
(CUDA 12.8+; development uses CUDA 13.1). `gewell` builds multi-architecture:

- **SM 12.0 (`sm_120a`)** (RTX PRO 6000 Blackwell, RTX 5090): runs all Gemma 4
  31B formats (BF16, FP8/NVFP4 `g0`, convrot G32), Gemma 4 26B A4B, and
  EmbeddingGemma 2.
- **SM 8.0+ (`sm_80`, `sm_86`, `sm_89`, `sm_90`, plus PTX)** (A100, RTX 3090,
  RTX 4090, H100, etc.): runs Gemma 4 31B convrot G32
  bundles (`gemma4-31b-g32-v1`) with BF16 or W8 vision and BF16 or W8 MTP
  assistants.

In theory, nothing prevents building and running on Windows, though it hasn't
been tested yet.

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
