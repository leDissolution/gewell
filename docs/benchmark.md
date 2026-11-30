# HTTP benchmark tool

`tools/http-bench` is a standalone C++ client for benchmarking a running HTTP
server. It requires CMake 3.25+, a C++17 compiler, libcurl 7.85+ dev files, and
OpenSSL dev files (no CUDA or model weights).

```bash
cmake -S tools/http-bench -B build/http-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build/http-bench --parallel 4
build/http-bench/gewell-http-bench \
  --base-url http://127.0.0.1:6311/v1 --model gemma-4-31b \
  --scenarios tools/http-bench/scenarios.json --scenario chat-mixed \
  --output /tmp/gewell-http-measurement
```

- The output directory must not exist.
- `--plan` validates scenarios and prints the matrix without sending requests.
- Omit `--scenario` to run all scenarios.
- Use `--api-key-env VAR` or `--api-key-file PATH` when benchmarking behind an
  authenticated proxy (keys are never written to result files).

Run its local protocol tests:

```bash
cmake -S tools/http-bench -B build/http-bench -DBUILD_TESTING=ON
cmake --build build/http-bench --parallel 4
ctest --test-dir build/http-bench --output-on-failure
```
