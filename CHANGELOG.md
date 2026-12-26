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
- Native C++17 OpenCV reference oracle (`oracle/build/bcv_oracle`) with 165 registered ops (80 `core`,
  85 `imgproc`), self-registration, and `smoke_test.py` (178 frames, 0 failures). Uses native C++ OpenCV
  shared libraries only, never Python bindings.
- Native C++ microbenchmark runner (`benchmarks/cpp/cv_bench`) with 67 workloads, `malloc_count` verified
  `LD_PRELOAD` allocation counter, and `bench_runner.py`.
- Machine-readable upstream inventory (`inventory/features.json` with 15,966 feature entries, 2,674
  upstream test cases, 256 upstream perf cases, module dependency graph) and `PORTING.md` generator
  with per-overload status overrides (`inventory/status_*.json`).

### Verified (differential parity against native OpenCV C++ `4.14.0`)

- 13 core layout/copy/convert overloads verified at 500 cases each (`6,500/6,500` cases in
  `test_results/diff_core_batch1.json`): `transpose#0`, `flip#0`, `rotate#0`, `repeat#1`, `copyTo#1`
  (`Mat::copyTo` masked overload), `setTo#0` (`Mat::setTo`, non-UB mask domain documented in `TESTING.md`),
  `setIdentity#0`, `convertTo#0` (`Mat::convertTo`), `convertScaleAbs#0`, `split#0`, `merge#0`,
  `extractChannel#0`, `insertChannel#0`. (`mixChannels` remains `implemented_unverified` for the
  `ndsts = 1` slice scope.)
- 384 numeric constants verified byte-exact against pinned OpenCV 4.14.0 header values via
  `tools/verify_constants.py` (`0` mismatches): 114 `core` constants and all 270 `cv::COLOR_*`
  `imgproc` conversion constants from `src/imgproc/color_consts.blood`.
- 35 distinct `core` arithmetic, statistic, norm, min/max, reduce, and DFT C++ overload IDs
  from 44 differential op suites (`22,000/22,000` cases at 500 per op, 0 failures) in
  `test_results/diff_core_arithm_stat_dft.json`: `abs#0`, `absdiff#0`, `add#0`, `addWeighted#0`, `bitwise_and#0`, `bitwise_or#0`, `bitwise_xor#0`, `compare#0`, `countNonZero#0`, `dft#0`, `divide#0`, `exp#4`, `findNonZero#0`, `getOptimalDFTSize#0`, `idft#0`, `inRange#0`, `log#5`, `max#9`, `mean#0`, `meanStdDev#0`, `min#9`, `minMaxIdx#0`, `minMaxLoc#0`, `mulSpectrums#0`, `multiply#0`, `norm#2`, `norm#3`, `normalize#2`, `patchNaNs#0`, `pow#0`, `reduce#0`, `scaleAdd#0`, `sqrt#3`, `subtract#0`, `sum#0` (several overload IDs cover
  both array and `Scalar` forms verified together; exact per-ID mapping and `blood_symbol` in
  `inventory/status_core.json` and `PORTING.md`).
- `core.gemm#0` and `core.mulTransposed#0` in pure safe Blood (`src/core/matmul.blood`) verified
  500/500 cases each (`1,000/1,000`) in `test_results/diff_core_matmul.json`, with 26 unit tests.
- 5 `core` linear algebra overloads verified at 500 cases each (`2,500/2,500` in
  `test_results/diff_core_lapack.json`, 25 unit tests): `trace#0`, `determinant#0`, `invert#0`,
  `solve#0`, `eigen#0` (`src/core/lapack.blood`, `cv.trace`, `cv.determinant`, `cv.invert`, `cv.solve`,
  `cv.eigen` with upstream Jacobi eigenvalue/vector ordering and signs). Upstream OOB UB exclusions for
  wide SVD `invert` and non-square non-normal `solve(DECOMP_EIG)` documented in `TESTING.md`.
- 6 `imgproc` overloads verified at 500 cases each (`3,500/3,500` in `test_results/diff_imgproc_batch1.json`
  plus `240/240` 3D/4D cases in `test_results/diff_imgproc_hist_nd.json`): `threshold#0`,
  `adaptiveThreshold#0`, `equalizeHist#0`, `calcHist#0`, `calcBackProject#0`, `compareHist#0`.
  `imgproc` batch 1 unit tests pass 18/18 in isolation.
- Re-verified all 7 RNG/polar overloads (`3,500/3,500` cases in
  `test_results/diff_core_batch2_rng_polar.json`): `randu#1`, `randn#0`, `randShuffle#0` byte-exact;
  `magnitude#0`, `phase#0`, `cartToPolar#0`, `polarToCart#0` within float tolerances.
- Pinned native C++ OpenCV test baseline with `opencv_extra` test data: `opencv_test_core`
  5,539/5,539 and `opencv_test_imgproc` 1,829/1,829 pass (`TESTING.md`).
- Core native unit tests pass 138/138 in isolation (including 26 `matmul` unit tests).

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
