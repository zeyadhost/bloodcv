# BloodCV Native C++ OpenCV Microbenchmark Harness & Allocation Counter

Pure native C++ (`g++ -O3 -DNDEBUG -std=c++17`) linked against pinned OpenCV `4.14.0` shared libraries
(`libopencv_core.so`, `libopencv_imgproc.so` in `/home/zy/bloodcv-upstream/opencv-build/lib`).
Never touches OpenCV's build tree.

## Paths

- `benchmarks/cpp/cv_bench.cpp` — microbenchmark binary source (67 workloads)
- `benchmarks/cpp/malloc_count.c` — `LD_PRELOAD` allocation counter (`.so` built to `build/libmalloc_count.so`)
- `benchmarks/cpp/malloc_count_test.c` — exact 100 malloc/free counter self-test
- `benchmarks/cpp/build_bench.py` — builds all of the above and runs the exact counter self-test
- `benchmarks/cpp/bench_runner.py` — runs `1` & `14` thread matrices (`default` 1920x1080 and `--small` 512x512), cold-start timing, and `LD_PRELOAD` stats collection

Built artifacts:
- `benchmarks/cpp/build/cv_bench`
- `benchmarks/cpp/build/libmalloc_count.so`
- `benchmarks/cpp/build/malloc_count_test`

## Build & run

```bash
cd /home/zy/.t3/projects/bloodcv
python3 benchmarks/cpp/build_bench.py

# Full smoke suite (threads 1 & 14, default & small, 30 cold runs, LD_PRELOAD stats)
python3 benchmarks/cpp/bench_runner.py

# Custom runs
./benchmarks/cpp/build/cv_bench --suite core --threads 14 --trials 5 --iters 20 --warmup 3 \
    --size 1920x1080 --out bench.json
./benchmarks/cpp/build/cv_bench --suite imgproc --small --workload GaussianBlur_3x3_8uc3,Canny_8u
./benchmarks/cpp/build/cv_bench --cold   # minimal init + 1920x1080 CV_8UC3 zeros then exit 0

LD_PRELOAD=$PWD/benchmarks/cpp/build/libmalloc_count.so \
BCV_ALLOC_OUT=/tmp/alloc.json \
./benchmarks/cpp/build/cv_bench --suite core --threads 1 --trials 3 --iters 10
```

## `cv_bench` CLI

- `--suite core|imgproc|all` (default `all`)
- `--threads N` (calls `cv::setNumThreads(N)`, default 1)
- `--trials T` (default 5), `--iters K` (default 20 inner timed iterations per trial), `--warmup W` (default 3)
- `--out FILE.json` (or `-` for stdout; default stdout)
- `--workload name1,name2` (repeatable `--workload` also accepted)
- `--size WxH` or `--size N` (default 1920x1080), `--small` (512x512)
- `--cold`: runs only `cv::Mat::zeros(1920, 1080, CV_8UC3)` and exits immediately (for external cold-start timing).

Timing model: inputs, outputs, kernels, maps and matrices are preallocated before timing; warm-up runs `W` iterations; each inner iteration is timed individually with `std::chrono::steady_clock` (~20ns clock overhead, negligible vs >10µs image ops), accumulating `T*K` samples. Percentiles (`median_ms`, `p95_ms`, `p99_ms`) use linear interpolation on the sorted samples; `mean_ms`, `min_ms`, `stddev_ms` (population stddev) also computed over all `T*K` samples. `throughput_mpix_s` and `throughput_ops_s` are computed from `median_ms` (`mpix` uses input rows*cols, so upscaling `resize` reports input MP/s). Checksum is FNV-1a-64 (masked to positive 63-bit int) over tightly read logical output rows taken after each trial, and `checksum_stable` is `true` iff identical across all trials. `peak_rss_kb` is max of `/proc/self/status` `VmHWM` and `getrusage` `ru_maxrss`.

JSON record fields (67 workloads per full run):
`impl`, `version`, `op`, `rows`, `cols`, `type_name`, `type_code`, `threads`, `warmup`, `iters_per_trial`, `trials`, `mean_ms`, `median_ms`, `p95_ms`, `p99_ms`, `min_ms`, `stddev_ms`, `throughput_mpix_s`, `throughput_ops_s`, `checksum`, `checksum_stable`, `peak_rss_kb`.

67 workloads — 32 core (`add_8u`, `add_8uc3`, `add_32f`, `sub_8u`, `mul_8u`, `mul_32f`, `addWeighted_8uc3`, `convertTo_8u_to_32f`, `convertTo_32f_to_8u`, `gemm_32f_256`, `gemm_32f_512`, `gemm_32f_1024`, `gemm_64f_512` (gemm fixed at named size), `transpose_8u`, `transpose_32f`, `flip_h_8uc3`, `flip_v_8uc3`, `split_8uc3`, `merge_3_8u`, `LUT_8uc3`, `minMaxLoc_8u`, `minMaxLoc_32f`, `mean_8uc3`, `norm_l2_32f`, `norm_l1_8u`, `countNonZero_8u`, `sum_32f`, `sum_8uc3`, `reduce_sum_32f`, `dft_32f_512`, `setTo_mask_8u`, `copyTo_mask_8uc3`) and 35 imgproc (`cvtColor_bgr2gray`, `cvtColor_rgb2gray`, `cvtColor_bgr2hsv`, `cvtColor_gray2bgr`, `GaussianBlur_3x3_8uc3`, `GaussianBlur_5x5_8uc3`, `GaussianBlur_9x9_8uc3`, `GaussianBlur_5x5_32f`, `blur_5x5_8uc3`, `boxFilter_5x5`, `Sobel_3x3_8u_16s`, `Sobel_3x3_32f`, `Scharr_8u_16s`, `Laplacian_3x3_8u`, `filter2D_3x3_32f`, `medianBlur_3_8u`, `medianBlur_5_8u`, `bilateralFilter_8uc3`, `erode_3x3_8uc3`, `dilate_3x3_8uc3`, `morphOpen_5x5`, `threshold_otsu`, `threshold_8u`, `resize_half_linear`, `resize_half_area`, `resize_2x_linear`, `resize_1p7x_cubic`, `resize_lanczos4`, `warpAffine_linear_8uc3`, `remap_linear_8uc3`, `Canny_8u`, `matchTemplate_ccoeff`, `equalizeHist_8u`, `integral_8u`, `calcHist_8u`).

## `malloc_count` (`LD_PRELOAD` interposer)

- Interposes `malloc`, `calloc`, `realloc`, `free`, `posix_memalign`, `aligned_alloc` and delegates storage to glibc internal `__libc_malloc`/`__libc_free` (avoids `dlsym` recursion and does not malloc in the destructor).
- 16-byte header `{uint64_t size; uint64_t base;}` directly before each returned pointer; user pointers are at least 16-byte aligned (for `posix_memalign` alignment >16, `base` stores the raw allocation base and header sits immediately before the aligned pointer).
- Thread-safe C11 `_Atomic` counters (`memory_order_relaxed`, CAS loop for peak): `alloc_calls`, `realloc_calls`, `free_calls`, `bytes_allocated_total`, `live_bytes` (signed internally, clamped >=0 in JSON), `peak_live_bytes`.
  - `alloc_calls` counts only `malloc` calls (not internal realloc backing allocations); `calloc` and `posix_memalign` also increment `alloc_calls` for new blocks; `realloc` increments `realloc_calls` and adjusts `bytes_allocated_total`/`live_bytes` by the delta.
- Exports `bcv_alloc_stats_reset()` and `bcv_alloc_stats_write()`; `__attribute__((destructor))` writes once (skipped if `bcv_alloc_stats_write()` already ran) using `snprintf` into a stack buffer + `open`/`write`/`close` to `BCV_ALLOC_OUT`.
- `cv_bench` weak-links and calls `bcv_alloc_stats_reset()` before measured workloads and `bcv_alloc_stats_write()` right after workloads complete (before static/Mat teardown), so alloc JSON reflects the measured run window. `bench_runner.py` attaches per-process-run `alloc_calls`, `realloc_calls`, `peak_live_bytes` into saved raw records and full alloc stats into `smoke_summary.json` (`alloc_stats_process_run`). Values are process-level across the selected workloads in that run.
- Verified `malloc_count_test`: `alloc_calls=100, free_calls=100, bytes_allocated_total=6400, live_bytes=0, peak_live_bytes=6400`. Also verified under multithreaded OpenCV (`bcv_oracle --selftest` and `cv_bench --threads 14`).

## Smoke run results (`smoke_summary.json` + `results_smoke_*.json`)

Command run: `python3 benchmarks/cpp/bench_runner.py` (defaults: `--threads 1,14`, `--modes default,small`, `--trials 3 --iters 8 --warmup 2`, `--cold-runs 30`).

| tag | records | checksum all stable | median_ms geomean | alloc_calls | peak_live_bytes | wall s |
|---|---:|---|---:|---:|---:|---:|
| `t1_default` (1920x1080, 1 thread) | 67 | true | 1.4519 | 390024 | 49,865,832 | 18.73 |
| `t14_default` (1920x1080, 14 threads) | 67 | true | 0.8664 | 499113 | 49,877,708 | 13.83 |
| `t1_small` (512x512, 1 thread) | 67 | true | 0.1528 | 60344 | 6,343,305 | 7.51 |
| `t14_small` (512x512, 14 threads) | 67 | true | 0.1357 | 89748 | 6,355,224 | 8.01 |

- Thread-14 vs thread-1 median speedup (geomean of per-op `median_1 / median_14`): **1.68x** at 1920x1080 (1.13x at 512x512 — includes non-parallelized ops and tiny gemm overheads).
- Cold start (`./cv_bench --cold`, 30 fresh runs, no LD_PRELOAD): median **4.61 ms**, mean 4.71 ms, min 2.94 ms, p95 5.42 ms; binary size **284,032 bytes** (dynamic OpenCV `.so`s not counted in binary size).
- Raw files: `results_smoke_t1_default.json`, `results_smoke_t14_default.json`, `results_smoke_t1_small.json`, `results_smoke_t14_small.json`. Summary: `smoke_summary.json`.

Notes: pinned OpenCV build has IPP/OpenCL/TBB off (own pthreads parallel framework). Smoke numbers use small `iters/trials` intended for harness verification, not publication-grade benchmarking; for comparisons with Blood pass larger `--trials`/`--iters` and identical `--threads` / size to Blood's benchmark runner.
