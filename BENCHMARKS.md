# BENCHMARKS — Native C++ OpenCV vs Native BloodCV

Status: **methodology and C++ reference baseline established; BloodCV comparative numbers are being
filled in per verified op.** This document reports improvements and regressions honestly and never
compares BloodCV against Python bindings or debug builds.

## Fixed environment and pinned builds

- **Machine / CPU:** Intel(R) Core(TM) Ultra 5 135U, 14 logical CPUs, `x86_64`, L2 cache 10 MiB, L3 12 MiB.
- **OS / kernel:** CachyOS Linux `7.3.7-2-cachyos` (`x86_64`), glibc system toolchain.
- **OpenCV reference:** tag `4.14.0`, commit `0654a42e19215ef25b1d367d822f3c630447e7c7`, built as **native
  C++ shared libraries** (`BUILD_SHARED_LIBS=ON`, `CMAKE_BUILD_TYPE=Release`).
  - Compiler `/usr/bin/c++` (GCC `16.2.1`), flags `-O3 -DNDEBUG -std=c++11 -msse3` baseline with runtime
    CPU dispatch `SSE4_1 SSE4_2 AVX FP16 AVX2 AVX512_SKX` (FMA3 in AVX2/AVX512 kernels).
  - `WITH_IPP=OFF` (no external IPP black box), `WITH_OPENCL=OFF`, `WITH_TBB=OFF` (parallel framework:
    **pthreads** native OpenCV backend), `WITH_GTK=OFF`, `WITH_QT=OFF`, `WITH_FFMPEG=OFF`,
    `WITH_GSTREAMER=OFF`. Full verbatim `cv::getBuildInformation()` in `test_results/opencv_build_information.txt`.
  - Benchmark binaries link `-O3 -DNDEBUG -std=c++17` against those native `libopencv_*.so` libraries.
- **BloodCV:** Blood compiler `0.0.23` (`#304e45c1`), default CPU target `x86-64-v3` (AVX2; benchmark runs
  record exact `BLOOD_CPU` value — `BLOOD_CPU=native` vs default `x86-64-v3` always stated alongside results),
  built with `blood build <entry> --release --opt 3` (and LTO `thin` variants reported separately when used).
  - Blood release builds keep integer overflow checks (`@overflow(wrap)` only where upstream wraps).
  - Parallelism controlled by `BLOOD_THREADS` (for `PoolTasks`) to match `cv::setNumThreads(...)` on the
    OpenCV side (`1` and `14` standard thread settings; both single-thread and multi-thread numbers reported).
- **System packages for C++ oracle link:** zlib 1.3.1, libjpeg 3.2.1-80, libpng 1.6.59, libtiff 4.7.2,
  libwebp 2.1.0, OpenJPEG 2.5.4, OpenEXR 3.5.5 (reference oracle only — BloodCV never links these).

## Measurement rules (enforced by harness)

1. **Same workload & algorithm settings:** same matrix dimensions, `type` (`CV_8UC1`, `CV_8UC3`,
   `CV_32FC1`, `CV_64FC1`...), interpolation/filter kernels, `borderType`, `sigma`, `flags`, precision,
   and initial content (`cv::RNG(12345)` on C++ side mirrored by fixed deterministic input bytes).
2. **C++ functions called directly** in `benchmarks/cpp/cv_bench.cpp` (never Python bindings).
3. **Preallocated inputs/outputs outside timed region** (matching OpenCV's own `perf` test discipline),
   plus separate steady-state and allocation-reset runs when measuring cold allocation behavior.
4. **Warmup + repeated trials:** each workload runs `warmup` iterations before timed trials; per-inner-iteration
   (or fixed-batch) timings with `std::chrono::steady_clock` on C++ and `std.perf.now_ns()` on Blood produce
   `mean`, `median`, `p95`, `p99`, `min` latency in ms, throughput in MPix/s and ops/s. Publication runs use
   **>= 15 trials and >= 30 inner iterations** (smoke runs with smaller trial counts are explicitly labeled
   smoke-only and not used as headline claims).
5. **Correctness guard on benchmarks:** every trial computes a checksum over output pixels and asserts
   checksum stability across trials (`checksum_stable: true`) so dead-code elimination or skipped work
   cannot produce fake speedups. Benchmarks are only published for ops with **passing differential parity**
   (`verified` in `PORTING.md`), never trading correctness for a benchmark number.
6. **Memory & allocations:**
   - Peak RSS via `/proc/self/status` `VmHWM` and `getrusage(RUSAGE_SELF).ru_maxrss` (`KiB`).
   - Allocation counts via our verified `LD_PRELOAD` interposer `benchmarks/cpp/build/libmalloc_count.so`
     (16-byte header allocator wrapper, atomic counters; selftest verified `100 malloc -> alloc_calls=100`,
     `free_calls=100`, `live_bytes=0` at exit; clean under 14-thread OpenCV and `blood` binaries). Reports
     `alloc_calls`, `realloc_calls`, `bytes_allocated_total`, `peak_live_bytes`.
   - Additionally `blood profile ENTRY --alloc` / `--heap-live` used on BloodCV-specific profiling, and
     `blood profile ENTRY --lines` / `--asm` for hotspot and instruction-level optimization analysis.
7. **Cold startup & binary size:** cold startup measured by spawning a fresh process doing one minimal
   1920x1080 `Mat` allocation (`--cold` mode) >= 30 times without `LD_PRELOAD`, reporting median and p95 wall
   ms; binary size measured with `os.path.getsize` (`stat` bytes) plus dynamic library dependency footprint
   (`ldd` size summary for shared libraries linked).
8. **Native and WebAssembly:** native x86-64 benchmarks compare BloodCV vs native OpenCV C++ on the same
   machine. WebAssembly: Blood supports `--target wasm32-wasip1` and `wasm32-unknown-unknown` (with SIMD128
   on by default, `Tasks.width() == 1`); upstream OpenCV Wasm parity build (`emscripten`, OpenCV `wasm` module
   `modules/js`) is not yet built on this machine — Wasm benchmarks are tracked as pending and will never
   claim OpenCV Wasm numbers without an actual Emscripten-built OpenCV baseline. Blood Wasm SIMD smoke
   builds are documented separately once run.
9. **Upstream performance tests:** `opencv_perf_core`, `opencv_perf_imgproc`, ... are built in
   `/home/zy/bloodcv-upstream/opencv-build/bin/` (`BUILD_PERF_TESTS=ON`, 256 `PERF_TEST`/`PERF_TEST_P`
   groups inventoried in `inventory/upstream_perf.json`). Raw upstream perf baseline runs are saved under
   `test_results/upstream_perf/` before comparison runs on quiet machine intervals (no subagent compiles
   running concurrently).
10. **Reporting:** raw JSON for every trial is committed under `benchmarks/results/` (local commits only,
    no GitHub pushes). Geometric-mean speedups are reported alongside worst regressions — never cherry-picked.

## C++ reference baseline smoke measurements (smoke-only, NOT final publication numbers)

Produced by `benchmarks/cpp/bench_runner.py` on the native C++ OpenCV `4.14.0` build (`trials=3, iters=8,
warmup=2` — small smoke trial counts only to validate measurement plumbing; final numbers use larger
trials on quiet machine):

- **67 workloads**, 4 configurations (`--threads 1` and `--threads 14` × 1920x1080 default and 512x512 small)
  = **268 records**, `0` unstable checksums across trials.
- **Allocation interposer (`malloc_count`) attached per process run:** `alloc_calls` ranged from
  ~60k to ~499k per multi-workload process run; `peak_live_bytes` ~6.3 MiB (`small`) and ~49.9 MiB
  (`default` 1080p workloads).
- **Cold start (`--cold`, 30 fresh runs without `LD_PRELOAD`):** median `4.61 ms`, mean `4.71 ms`,
  p95 `5.42 ms`; C++ `cv_bench` binary size `284,032 bytes` (dynamic links to `libopencv_*.so`).
- **Thread scaling on C++ OpenCV (14 threads vs 1 thread, geomean of medians):** `1.68x` on 1920x1080
  workloads, `1.13x` on 512x512 workloads (small workloads dominated by fixed parallel overhead on
  hybrid P/E cores — reported honestly).

Raw smoke files are in `benchmarks/cpp/results_smoke_*.json` and `benchmarks/cpp/smoke_summary.json`.
BloodCV-vs-OpenCV comparative tables will be appended here per verified op once native Blood benchmarks
are built and run under quiet-machine conditions.
