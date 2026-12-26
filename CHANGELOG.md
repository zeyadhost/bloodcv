# Changelog

All notable changes to BloodCV are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) for its own package versions (upstream
OpenCV parity is pinned separately in `upstream.lock.json`).

Full 1:1 parity with OpenCV is **not** claimed at any version so far. Feature-level verification status
is tracked live in `PORTING.md` and `inventory/features.json`.

## [Unreleased]

### Added

- Native BloodCV differential wire runner (`cv_runner.main` in `src/runner/`) speaking the BCV1/RCV1
  binary protocol with pure-Blood decoding, preallocated `dst` handling, `cv.Error` code parity, and
  sentinel `-9991` for unimplemented ops.
- Differential test harness `tools/diff_test.py` with automatic crash/trap bisection, byte-exact vs
  tolerance comparisons, strict anti-false-pass guards (`-9991` and oracle `unknown op`), and JSON reports.
- Native C++17 OpenCV reference oracle (`oracle/build/bcv_oracle`) with 188 registered operations (97 `core`,
  91 `imgproc`), self-registration, and `smoke_test.py` (204 frames, 0 failures). Uses native C++ OpenCV
  shared libraries only, never Python bindings.
- Native C++ microbenchmark runner (`benchmarks/cpp/cv_bench`) with 67 workloads, `malloc_count` verified
  `LD_PRELOAD` allocation counter, and `bench_runner.py`.
- Machine-readable upstream inventory (`inventory/features.json` with 15,966 feature entries, 2,674
  upstream test cases, 256 upstream perf cases, module dependency graph) and `PORTING.md` generator
  with per-overload status overrides (`inventory/status_*.json`).

- Core support for parent-aware ROI adjustment, borders, lookup tables, concatenation, sorting,
  range checks, masked NOT, array min/max and channel routing across multiple destinations.
- Dense N-D transpose, axis flip, broadcasting, symmetric matrix completion and first/last index
  reductions. Added upstream permutation, flip and broadcast fixtures.
- Jacobi SVD, back substitution, affine and perspective transform solvers, integral images with
  squared and tilted outputs, and dense uniform histograms over arrays of images.
- Premultiplied RGBA and 51 subsampled YUV conversion codes. Added `cvt_color_two_plane`
  and `cvt_color_two_plane_with` for separate NV12/NV21 planes with independent row strides.
- Paired native measurements for 17 workloads, a WASI benchmark with native checksum checks,
  and results from selected OpenCV performance tests. See [BENCHMARKS.md](BENCHMARKS.md).
- Ordered differential replay with per-operation successful output counts. The 27 suites
  cover 99,774 calls, including 22,061 expected errors. All 269 Blood release tests passed.
  The inventory associates 106 overloads with evidence and records 478 matching constants.

### Changed

- Separated the library, oracle client and benchmark into workspace members sharing the
  Blood 0.0.23 toolchain pin. The benchmark and test client remain independent of OpenCV.
- Vectorized unmasked byte and float arithmetic, weighted sums, conversion, byte thresholding
  and horizontal flips. Tiled transpose and reused four independent counters for 8-bit histograms.
- Status regeneration restores the header metadata before applying the current mappings.
  Evidence now checks the pinned revision and requires successful calls.

### Fixed

- Corrected the public name for -220 to `ERR_OPENCL_API_CALL_ERROR`. The former
  `ERR_OPENCL_NOT_SUPPORTED` name has no corresponding OpenCV error code. Added the
  remaining GPU, OpenGL and OpenCL error constants and all three algorithm hints.
- Restored N-D histogram accumulation with ties-to-even rounding. Backprojection visits
  every selected channel and comparison respects 2D padding and higher-dimensional shapes.
  Replaced the old 240-case report with 3,000 reproducible comparisons.
- Corrected weighted-sum rounding at vector tails, SVD back substitution order, N-D allocation
  reuse and transpose dispatch for unsupported pixel sizes.
- Made header selection deterministic when parallel workers encounter identical declarations
  in different SIMD backends. Added a check for evidence links and repeated regeneration.
- Added `Mat.pack_nd` for non-overlapping byte strides. The runner now reads padded
  histogram inputs correctly and checks nonempty output strides during differential replay.
- Fixed the zero-dimensional noArray smoke fixture and made differential failures,
  unimplemented operations and missing oracle operations fail the test command.

### Documentation

- Added `TESTING.md`, `BENCHMARKS.md`, `THIRD_PARTY_NOTICES.md` (with full verbatim license appendix),
  `docs/TEST_PROTOCOL.md`, `docs/EXISTING_PACKAGES_AUDIT.md`, `docs/UPSTREAM_LICENSE_AUDIT.md` and
  `licenses/` verbatim license texts and index.

### Known Issues / Upstream Findings

- Documented upstream OpenCV `4.14.0` heap buffer overflow / partial uninitialized write in `Mat::setTo`
  when given an empty mask with `channels() != 1 && channels() != dst.channels()`
  (`modules/core/src/copy.cpp:783-815`). Reproduced with pure C++ owning `cv::Mat` and verified by
  AddressSanitizer (`WRITE of size 1023` past a `fastMalloc` region directly in `cv::Mat::setTo`, log in
  `test_results/upstream_setto_asan.txt`, reproducer in `test_results/repro_setto_overflow.cpp`).
  BloodCV stays memory-safe and never reproduces the corruption; undefined domain excluded from parity
  passes and documented in `TESTING.md`.
- System FFmpeg 8 (`libavcodec` 63) incompatibility with OpenCV 4.14.0 FFmpeg capture sources documented
  (`WITH_FFMPEG=OFF`, `WITH_GSTREAMER=OFF` in reference build).

## [0.1.0] - 2026-12-26

### Added

- Initial independent local BloodCV package (`package.blood`, `package.lock` locking first-party Blood
  packages `image` and `blas` to commit `f3fc22cb0beab5bef698feaf274a7d472deb61af` with BLAKE3 hashes),
  `toolchain: "0.0.23"` pin, `upstream.lock.json` pins, Apache-2.0 `LICENSE`, and `.gitignore`.
- Core foundational modules in `namespace cv` (`src/core/`):
  - `consts.blood`: exact `CV_*` type/depth constants, `cv::Error::Code` constants, norm/cmp/decomp/gemm/
    DFT/border/reduce/sort/rotate flags and `make_type`/`type_depth`/`type_channels`/`elem_size` helpers.
  - `error.blood`: `cv.Error` carrying exact `cv::Error::Code` integer and message.
  - `sat.blood`: exact `cvRound` (`round_ties_even` + SSE2 `INT_MIN` overflow/NaN rule), `cvFloor`,
    `cvCeil` and `saturate_cast` equivalents for `u8`, `i8`, `u16`, `i16`, `i32`, `f32`, `f64`, `f16` bits.
  - `types.blood`: `Scalar`, `TermCriteria`, `Point`/`Point2f`/`Point2d`/`Point3` variants, `Size`/`Size2f`/
    `Size2d`, `Rect`/`RotatedRect`, `Range` (`Range.all()` = `(INT_MIN, INT_MAX)`).
  - `mat.blood`: `cv.Mat` (`Vec<u8>` owned zero-RC storage with byte stride and `Mat::create` buffer-reuse
    semantics), `cv.MatView` (`@derive(Copy)` read-only zero-copy ROI/header view with origin tracking),
    `cv.MatMut` (affine writable view), strided constructors, ROI/row/col/range views and views metadata.
  - `setto.blood`: `setTo` (mask + scalar fill) and `setIdentity`.

### Fixed

- `src/core/polar.blood` `phase`: match upstream `fastAtan64f` 128-scalar block chunking and GCC
  `-O3 -ffp-contract=fast` FMA/FNMADD contraction in scalar `atan_f32` so `CV_64F` outputs match the
  float32-computed upstream values (previously 1 ULP of float32 off on some elements).
- `src/core/mat.blood` `Mat.is_empty`: consistent `rows <= 0 || cols <= 0` semantics for 2-D matrices
  (matching `MatView.is_empty` and OpenCV `total() == 0`) while correctly reporting N-D matrices
  (`dims > 2`, where `rows`/`cols` are `-1`) as non-empty when backing storage exists (fixed N-D
  `calcHist` empty-buffer output).
- Updated unit expectation in `src/imgproc/batch1_tests.blood` for `threshold` `type = 5` on `CV_8UC1`
  to match oracle-verified upstream behavior (returns threshold `10.0` and zero-fills `8U` output)
  rather than the previously assumed `-5`.

### Documented upstream defects (never reproduced, excluded from pass domains)

- `cv::Mat::setTo` also corrupts heap or segfaults on **empty `src`** with multi-channel masks even
  when `mcn == cn` (in addition to the previously documented non-empty `mcn` ratio bug).
- `cv::mean` and `cv::minMaxLoc` segfault in SIMD kernels (`sum8u`/`sum16u`, `minMaxIdx_simd_`) on empty
  `src` (`0x5`, `data == NULL`) with a non-empty mismatched `mask` — `mean.dispatch.cpp:21` omits
  `mask.sameSize(src)` (`TESTING.md`, pure C++ reproducers and gdb traces in `test_results/`).
- `CV_32S` signed-overflow UB in `add`/`subtract`/`absdiff` shown to give different results for the
  same input element at different widths (`INT_MIN - 1` -> `-2147483648` vs `2147483647`).
- `cv::pow`/`cv::sqrt` on non-float input with non-integer power and `pow` with `INT_MIN` base/negative
  power UB cases proven with guard-page `SIGSEGV` and `SIGBUS` (`gdb` backtraces in `test_results/`).
