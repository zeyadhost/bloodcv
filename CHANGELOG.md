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

- 14 core operations (`500/500` cases each = 7,000 cases, byte-identical except tolerance-governed
  float conversions which also passed 500/500 with documented rules): `cv.transpose`, `cv.flip`,
  `cv.rotate`, `cv.repeat` (`InputArray` overload), `cv.copy_to_mask` (`Mat::copyTo` masked overload),
  `cv.Mat.set_to` (`InputArray` overload, excluding documented upstream UB on mismatched empty mask
  channels), `cv.Mat.set_identity`, `cv.convert_to` (`Mat::convertTo` overload), `cv.convert_scale_abs`,
  `cv.split` (`InputArray` overload), `cv.merge` (`InputArrayOfArrays` overload), `cv.extract_channel`,
  `cv.insert_channel`.
- 114 numeric constants verified byte-exact against pinned OpenCV 4.14.0 header values via
  `tools/verify_constants.py` (`0` mismatches).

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
