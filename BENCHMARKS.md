# BloodCV performance measurements

The paired suite calls 17 kernels on identical seeded inputs. Results below are from the
local release builds on 2026-12-26. The ratio is OpenCV median time divided by BloodCV
median time. A value above one favors BloodCV. Each summary gives every workload equal
weight using the geometric mean of the ratios. It does not estimate application latency.

| Image | Threads configured | Ratio | Faster Blood medians | Slowest relative workload | Raw samples |
|---|---:|---:|---:|---|---|
| 512×512 | 1 | 0.814× | 4/17 | `convertTo_32f_to_8u` (0.221×) | [native_t1_512.json](benchmarks/results/native_t1_512.json) |
| 512×512 | 14 | 1.069× | 8/17 | `convertTo_32f_to_8u` (0.231×) | [native_t14_512.json](benchmarks/results/native_t14_512.json) |
| 1920×1080 | 1 | 1.062× | 6/17 | `convertTo_32f_to_8u` (0.416×) | [native_t1_1080.json](benchmarks/results/native_t1_1080.json) |
| 1920×1080 | 14 | 0.790× | 4/17 | `equalizeHist_8u` (0.176×) | [native_t14_1080.json](benchmarks/results/native_t14_1080.json) |

Horizontal three-channel flips showed the strongest speedup in each run. The largest
remaining slowdowns were float-to-byte conversion and parallel OpenCV histogram equalization.
The host scheduler could use all 14 logical CPUs. The two executables ran consecutively
without core pinning, frequency control or randomized order. Results varied between builds
even for unchanged kernels. Treat small differences and the two means just above one with
caution. These measurements do not establish a general speed advantage.

## Single-thread 512×512 measurements

Times are median and p95 in milliseconds across 450 individual calls. Rates are MPix/s
computed from median time, counting source pixels once regardless of channel count.
The last column reports Blood under WASI. There is no paired OpenCV WebAssembly measurement.

| Operation | OpenCV ms | Blood ms | OpenCV MPix/s | Blood MPix/s | Ratio | WASI ms |
|---|---:|---:|---:|---:|---:|---:|
| `add_8u` | 0.00585 / 0.00913 | 0.00895 / 0.01564 | 44,830 | 29,282 | 0.653× | 0.00789 / 0.02476 |
| `add_8uc3` | 0.02870 / 0.03317 | 0.03286 / 0.05930 | 9,133 | 7,977 | 0.873× | 0.03043 / 0.04280 |
| `add_32f` | 0.04811 / 0.06539 | 0.04883 / 0.05738 | 5,448 | 5,368 | 0.985× | 0.05099 / 0.06760 |
| `sub_8u` | 0.00583 / 0.00661 | 0.00761 / 0.00920 | 44,984 | 34,450 | 0.766× | 0.00786 / 0.01149 |
| `mul_8u` | 0.01582 / 0.01739 | 0.01017 / 0.01266 | 16,576 | 25,780 | 1.555× | 0.21040 / 0.36605 |
| `mul_32f` | 0.04910 / 0.06908 | 0.04843 / 0.05757 | 5,339 | 5,412 | 1.014× | 0.05039 / 0.09502 |
| `addWeighted_8uc3` | 0.13663 / 0.14119 | 0.22032 / 0.27090 | 1,919 | 1,190 | 0.620× | 4.33465 / 5.61048 |
| `convertTo_8u_to_32f` | 0.01660 / 0.02416 | 0.04251 / 0.05788 | 15,795 | 6,167 | 0.390× | 0.17933 / 0.18687 |
| `convertTo_32f_to_8u` | 0.01593 / 0.01872 | 0.07222 / 0.13667 | 16,458 | 3,630 | 0.221× | 0.65534 / 0.96201 |
| `transpose_8u` | 0.01406 / 0.01543 | 0.03779 / 0.06443 | 18,651 | 6,936 | 0.372× | 0.05614 / 0.09574 |
| `transpose_32f` | 0.06378 / 0.06684 | 0.11741 / 0.16243 | 4,110 | 2,233 | 0.543× | 0.18108 / 0.20088 |
| `flip_h_8uc3` | 0.23992 / 0.29636 | 0.03822 / 0.04848 | 1,093 | 6,859 | 6.278× | 0.05523 / 0.09260 |
| `flip_v_8uc3` | 0.02229 / 0.02529 | 0.01468 / 0.02228 | 11,762 | 17,858 | 1.518× | 0.01823 / 0.02118 |
| `threshold_otsu` | 0.07124 / 0.07585 | 0.07814 / 0.13795 | 3,680 | 3,355 | 0.912× | 0.10947 / 0.11878 |
| `threshold_8u` | 0.00541 / 0.00827 | 0.00584 / 0.01205 | 48,438 | 44,907 | 0.927× | 0.00961 / 0.01438 |
| `equalizeHist_8u` | 0.10828 / 0.12334 | 0.17513 / 0.35547 | 2,421 | 1,497 | 0.618× | 0.22599 / 0.27103 |
| `calcHist_8u` | 0.06080 / 0.06313 | 0.07389 / 0.12476 | 4,312 | 3,548 | 0.823× | 0.09909 / 0.10736 |

## Process measurements

All pairs below list OpenCV first and BloodCV second. Peak RSS covers the entire native
benchmark process. Allocation counts are calls observed by the glibc interposer during a
separate process run with one warmup, one trial and one timed iteration per operation.
They include setup, fixture allocation and reporting, and omit direct mappings and any
allocation paths that bypass the interposer. The raw reports include reallocations, frees,
total requested bytes and peak live bytes. Traced timings are discarded.

| Image | Threads | Peak RSS KiB | Allocation calls | Peak live bytes |
|---|---:|---:|---:|---:|
| 512×512 | 1 | 17,992 / 11,208 | 1,229 / 538 | 9,043,452 / 8,951,744 |
| 512×512 | 14 | 18,248 / 11,212 | 1,347 / 538 | 9,054,966 / 8,951,744 |
| 1920×1080 | 1 | 78,200 / 71,352 | 1,229 / 4,076 | 70,632,952 / 70,541,248 |
| 1920×1080 | 14 | 78,460 / 71,352 | 1,364 / 4,076 | 70,644,828 / 70,541,248 |

Cold process startup uses 30 fresh invocations of each binary with `--cold`. It includes
process creation and teardown. The filesystem cache was left intact. The table uses the
512×512 single-thread report. The shared library column sums file sizes from the loader
dependency list and includes system libraries. It is separate from resident memory.

| Executable | Binary bytes | Shared library bytes | Startup median / p95 ms |
|---|---:|---:|---:|
| opencv_cpp | 313,912 | 23,805,136 | 4.84609 / 6.65732 |
| bloodcv | 273,464 | 2,724,176 | 0.59048 / 0.93341 |

## Optimization history

Earlier raw measurements remain under [benchmarks/results](benchmarks/results).
The examples below use 512×512, one thread, and identical input and output checksums.
The earlier executables predate the corresponding changes. Later builds also include
other changes, so the deltas are observations across builds.

| Workload | Earlier Blood median ms | Current Blood median ms | Earlier samples |
|---|---:|---:|---|
| `add_8u` | 4.00309 | 0.00895 | [before_simd_512.json](benchmarks/results/before_simd_512.json) |
| `addWeighted_8uc3` | 14.90051 | 0.22032 | [before_weighted_conversion_threshold](benchmarks/results/before_weighted_conversion_threshold/native_t1_512.json) |
| `convertTo_32f_to_8u` | 3.02759 | 0.07222 | [before_weighted_conversion_threshold](benchmarks/results/before_weighted_conversion_threshold/native_t1_512.json) |
| `threshold_8u` | 1.13805 | 0.00584 | [before_weighted_conversion_threshold](benchmarks/results/before_weighted_conversion_threshold/native_t1_512.json) |
| `transpose_8u` | 1.08509 | 0.03779 | [before_tiled_transpose](benchmarks/results/before_tiled_transpose/native_t1_512.json) |
| `transpose_32f` | 1.09604 | 0.11741 | [before_tiled_transpose](benchmarks/results/before_tiled_transpose/native_t1_512.json) |
| `calcHist_8u` | 1.06741 | 0.07389 | [before_histogram](benchmarks/results/before_histogram/native_t1_512.json) |
| `equalizeHist_8u` | 0.20075 | 0.17513 | [before_histogram](benchmarks/results/before_histogram/native_t1_512.json) |
| `flip_h_8uc3` | 1.11299 | 0.03822 | [before_flip](benchmarks/results/before_flip/native_t1_512.json) |

The timings led to SIMD arithmetic, tiled transpose, four independent byte histogram
accumulators and bounded shuffles for horizontal flips. Inspection of the AVX2 weighted-sum
loop showed different fused multiply-add order in the vector body and scalar tail. The
correction is tested across vector boundaries, padded rows and continuous spans. The
`before_wasi_clock` directory preserves measurements before splitting the clock by target.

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
- **BloodCV** uses Blood 0.0.23 (#304e45c1) with `--release --opt 3` and the default CPU target.
  Each paired JSON records the exact build flags and SHA-256 of the two executables and interposer.
  The native kernels run serially at both thread settings. The harness sets `BLOOD_THREADS`
  and `cv::setNumThreads` to the same value, so OpenCV can use pthreads where implemented.
- The fixtures are tightly packed random matrices with RNG seeds 11 through 16. Three warmups
  per workload establish reusable outputs. Each of 15 trials measures 30 calls using the C++
  steady clock and Blood `std.perf.now_ns()`. The harness checks six input hashes and every
  trial's output hash outside the timing interval. It rejects missing evidence, different
  binary hashes, unstable results and mismatches. Pixel-by-pixel comparison runs separately
  in the [differential suites](TESTING.md).

The [WASI run](benchmarks/results/wasip1_512.json) used Node v22.23.5 and a
154,584-byte `wasm32-wasip1` module. Blood's WASI target uses fixed
512×512 arguments and `std.sys.Clock.now()`. The linker permits one unresolved clock import.
The Node host supplies it from WASI preview1. All 17 workloads matched the native reference
hashes in every trial. Compilation and host startup are outside these timings. An equivalent
OpenCV WebAssembly build and Emscripten toolchain were unavailable. WASI allocation counts,
startup and peak memory were not measured.

## Reproduction

```sh
python3 benchmarks/build_pair.py
python3 benchmarks/check_pair.py -v
python3 benchmarks/compare.py --threads 1 --size 512x512 --out benchmarks/results/native_t1_512.json
python3 benchmarks/compare.py --threads 14 --size 512x512 --out benchmarks/results/native_t14_512.json
python3 benchmarks/compare.py --threads 1 --size 1920x1080 --out benchmarks/results/native_t1_1080.json
python3 benchmarks/compare.py --threads 14 --size 1920x1080 --out benchmarks/results/native_t14_1080.json
python3 benchmarks/measure_wasi.py
```

The [upstream performance log](test_results/upstream_perf/add_weighted_t1.txt) contains
four successful `opencv_perf_core` cases for `addWeighted`. Their own fixtures and sampling
differ from the paired suite. They serve as an independent C++ baseline. The older
`benchmarks/cpp/results_smoke_*.json` files are smoke runs only.

```sh
export OPENCV_TEST_DATA_PATH=/home/zy/bloodcv-upstream/opencv_extra/testdata
/home/zy/bloodcv-upstream/opencv-build/bin/opencv_perf_core \
  --gtest_filter='Size_MatType_addWeighted.addWeighted/0:Size_MatType_addWeighted.addWeighted/7:Size_MatType_addWeighted.addWeighted/14:Size_MatType_addWeighted.addWeighted/20' \
  --perf_threads=1 --perf_min_samples=15 --perf_force_samples=30
```
