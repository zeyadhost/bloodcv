# TESTING — Verification Strategy, Reference Oracle, and Evidence

BloodCV targets functional parity with pinned **OpenCV `4.14.0`** (`0654a42e19215ef25b1d367d822f3c630447e7c7`).
Toolchain pinned to **Blood `0.0.23`** (`blood 0.0.23 (#304e45c1, store vintage #ce5d0f30)`, source tag
`v0.0.23` commit `f3fc22cb0beab5bef698feaf274a7d472deb61af`). All revisions and CMake flags are recorded
in [`upstream.lock.json`](upstream.lock.json).

## Ground rule: what `verified` means

`PORTING.md` and `inventory/features.json` use six explicit statuses. **Only `verified` claims parity**,
and only for the specific overload IDs listed in `inventory/status_<module>.json` (or feature IDs), backed
by concrete `verified_evidence`:

- `pending`: not yet implemented in Blood.
- `in_progress`: actively being implemented.
- `implemented_unverified`: native Blood implementation written (may pass unit tests) but **not yet
  proven against the C++ oracle** for that overload. Unit tests or compilation alone never promote an
  overload to `verified`.
- `verified`: passing differential tests against the pinned native C++ OpenCV oracle for that exact
  overload (or, for numeric constants, exact value equality verified programmatically against pinned
  OpenCV headers by `tools/verify_constants.py`), with report path, seed and command recorded.
- `blocked`: prevented by a specific documented Blood compiler or environment limitation, with minimal
  reproducer / diagnostic and explanation in `notes`. Never counted as verified.
- `not_applicable`: non-C++-library items (`ts` GoogleTest/`cvtest` framework wrappers, language bindings,
  umbrella `world` module) or platform-specific backend constructs with explicit justification — never
  silently dropped (`language_binding` modules are inventoried and explained in `PORTING.md`).

## Architecture of differential testing

BloodCV never links OpenCV and never calls C++ OpenCV from library code. Two separate native binaries
communicate over the binary wire protocol in [`docs/TEST_PROTOCOL.md`](docs/TEST_PROTOCOL.md):

1. **Reference oracle (`oracle/build/bcv_oracle`)** — C++17 `-O3 -DNDEBUG` binary linked via `rpath` to
   the pinned native OpenCV `4.14.0` shared libraries (`libopencv_core.so`, `libopencv_imgproc.so`, ...).
   Uses no Python bindings. Self-registration registry (`oracle/ops_*.cpp`), persistent BCV1/RCV1
   stdin/stdout framing (also drivable as batch stdin->stdout streams), catches `cv::Exception` and
   returns its exact numeric `code` as `status` (clearing `outs`/`scalars`/`ints` on error). For unknown
   op names it returns `status = -212` and message `"unknown op: ..."`.
2. **BloodCV runner (`build/bloodcv_runner`, entry `cv_runner.main`)** — compiled from `src/runner/` with
   `blood build cv_runner.main --release --opt 3`. Implements the same BCV1/RCV1 codec in pure Blood,
   converts inputs into native `cv.Mat` / `cv.MatView` / `cv.MatMut`, dispatches to native Blood `cv.*`
   functions, catches `cv.Error` (`e.code` -> `status`), and returns the reserved sentinel `-9991`
   (`STATUS_NOT_IMPLEMENTED_BLOOD`) for ops BloodCV has not implemented.

### Harness guarantees (`tools/diff_test.py`)

- **No false passes from missing implementations:** a response with Blood sentinel `-9991` is counted
  as `unimplemented_blood` (never a pass); an oracle `-212` `"unknown op"` response is counted as
  `unsupported_oracle` (never a pass). Neither ever promotes an inventory feature to `verified`.
- **Crash and trap localization:** `tools/diff_test.py` runs frames in batches via `subprocess.run` and
  **recursively bisects** any batch whose process exits non-zero, times out, or returns malformed/fewer
  response frames, until the exact failing frame is isolated. A native Blood trap (exit `101`), signal,
  or timeout is recorded as a **failure** (`crash: ...`), never skipped or treated as matching an oracle
  exception.
- **Edge-case input matrix:** every op's generator exercises random shapes (`0x0`, `0x5`, `5x0` empty
  mats, `1x1`, `1x7`, `7x1` single row/col, non-square odd sizes, powers of two, non-multiples of SIMD
  widths), depths `CV_8U`/`CV_8S`/`CV_16U`/`CV_16S`/`CV_32S`/`CV_32F`/`CV_64F`/`CV_16F`, channel counts
  `1..5` (and up to `64` for `transpose` stride/element-size limits), non-contiguous custom strides
  (`steps[0] > cols*elem_size` with non-zero sentinel padding bytes to detect row overreads), genuine
  OpenCV `SUBMATRIX_FLAG` ROI submatrices (`roi_parent = 1`), `noArray()` masks (`kind = 1`) vs empty
  `Mat` masks vs `CV_8U` 1-channel and multi-channel masks, preallocated `dst` buffers (both matching
  shape/type to test `Mat::create` buffer reuse and mismatched to test reallocation), boundary values
  (integer min/max, half-integer rounding ties `.5`, ±0.0, overflow magnitudes), and malformed parameters
  asserting exact `cv::Error` status codes (`-215` `StsAssert`, `-209` `StsUnmatchedSizes`, etc.).

## Tolerances policy

- **Byte-identical (`type = "exact"`)** for deterministic integer and bitwise/layout operations
  (including integer fixed-point paths verified in upstream C++ such as `CV_8U` `BGR2GRAY`, `INTER_LINEAR`
  fixed-point resize, `threshold` Otsu pixel outputs, `transpose`/`flip`/`repeat`/`copyTo`/`setTo`/`merge`/
  `split` on all depths, `noScale` `convertTo`). Byte comparison also catches `-0.0` vs `+0.0` and wrong
  channel order.
- **Explicit tolerances** for floating-point operations where upstream itself uses floating-point
  polynomial approximations, SIMD `FMA` vs scalar tails, or eigen/LU iterative algorithms. Values come
  from `docs/tolerances.json` / `docs/TOLERANCES.md` (extracted from upstream `modules/*/test/*.cpp`
  with `path:line` citations) or tight per-op overrides justified from upstream's `wtype` precision table.
  Comparisons handle NaN==NaN and identical `±Inf` (`x == y` identity) properly and record max abs error.
- **Never loosen tolerances to hide a failure.** Any implementation discrepancy is fixed in the Blood
  algorithm or documented as a tracked divergence (`status` stays non-verified until resolved).

## Upstream reference build health & environment blockers

Reference OpenCV was built with the flags in `upstream.lock.json`: `Release` (`-O3 -DNDEBUG`, `-std=c++11`,
GCC `16.2.1`), shared libs, `WITH_IPP=OFF`, `WITH_OPENCL=OFF`, `WITH_TBB=OFF` (parallel framework: pthreads),
`WITH_GTK/Qt/OpenGL=OFF`, `BUILD_TESTS=ON`, `BUILD_PERF_TESTS=ON`, Python/Java bindings OFF. Baseline ISA is
`SSE SSE2 SSE3` with runtime CPU dispatch `SSE4_1 SSE4_2 AVX FP16 AVX2 AVX512_SKX` (`cv::getBuildInformation()`
saved verbatim in `test_results/opencv_build_information.txt`; CPU is Intel Core Ultra 5 135U with AVX2 and
AVX512_SKX dispatch reported as available).

Environment limitations & workarounds (all recorded, none hidden):
1. **FFmpeg / GStreamer capture backends disabled:** system FFmpeg 8 (`libavcodec` `63.24.100`) removed
   `AVCodec.pix_fmts` and `AVCodec.supported_framerates` still referenced by OpenCV 4.14.0's
   `cap_ffmpeg_hw.hpp` / `cap_ffmpeg_impl.hpp`. `WITH_FFMPEG=OFF` and `WITH_GSTREAMER=OFF` were set so all
   algorithmic modules and `videoio` (V4L2, image sequences) build cleanly. `videoio` FFmpeg-capture
   behavior is documented in `PORTING.md` as an environment-specific backend gap.
2. **Initial `opencv_test_core` run without `opencv_extra`:** `5532 / 5539` tests passed. The 7 failures are
   exclusively missing external test data from `opencv_extra` (`Can't open file:
   'io/Core_InputOutput--filestorage_base64_basic_read_XML.xml'`, and `Core_globbing.accuracy` `lenas.png`
   glob `0 vs 0` at `modules/core/test/test_io.cpp:478`), **zero algorithmic failures**. `opencv_extra`
   (tag `4.14.0`) is cloned and `OPENCV_TEST_DATA_PATH` is used for clean baseline re-runs.
3. **`opencv_test_imgproc` initial run without `opencv_extra`:** `1573 / 1829` passed; remaining failures
   reference missing external `opencv_extra` test images/XML ground truth files. Re-run with
   `OPENCV_TEST_DATA_PATH` once `opencv_extra` checkout completes.

## Documented upstream bug (not reproduced; never counted as a pass)

**Upstream OpenCV 4.14.0 heap buffer overflow in `Mat::setTo` with an empty multichannel mask whose
channel count differs from `Mat` channels.**

Source (`modules/core/src/copy.cpp:773-815`):
- Line 784 skips the mask channel assertion when `mask.empty()` is true:
  `CV_Assert( mask.empty() || (mask.depth() == CV_8U && (mcn == 1 || mcn == cn) && size == mask.size) )`.
- Line 783 still computes `mcn = mask.channels()` (e.g. `3` for an empty `0x5 CV_8UC3` mask).
- Line 788 computes `esz = mcn > 1 ? elemSize1() : elemSize()`, line 794 `totalsz = it.size * mcn`, and
  lines 803-815 with `ptrs[1] == 0` call `memcpy(ptrs[0], scbuf, blockSize)` for `totalsz` bytes.

Minimal reproduction against our pinned native oracle (`oracle/build/bcv_oracle`, op `core.setTo`):
`dst = 2x3 CV_16UC2` (preallocated, 24 bytes), `mask = 0x5 CV_8UC3` (empty, `mcn = 3`), value `Scalar(1,2,3,4)`
-> oracle writes 36 bytes into 24 bytes and the process **aborts with `free(): invalid size` / `double free
or corruption` (exit code `-6`, SIGABRT)**. Reproduced standalone twice on 2026-12-26.

BloodCV policy: BloodCV's `cv.set_to_mut` treats an empty mask as an unmasked fill and always writes exact
matrix byte counts (memory-safe — exit 0 on the reproducer). Because OpenCV's behavior here is undefined
heap corruption rather than a deterministic algorithmic result, **this input domain is never fed to the
parity comparator to manufacture a pass**. Non-empty invalid masks (wrong depth, channel count, or size)
are tested normally and verified for exact `-215` `StsAssert` parity.

## Other undefined/uninitialized upstream cases in differential generators

OpenCV sometimes leaves destination pixels unwritten on fresh allocations (e.g. `rotate` with an invalid
`rotateCode` hits `default:` in `rotateImpl` and does not write `dst`; `mixChannels` leaves destination
channels absent from `fromTo` unmodified). Comparing newly allocated uninitialized memory in C++ against
deterministic zero-initialized `Vec<u8>` memory in Blood would compare garbage and cause nondeterministic
false failures. Generators therefore supply **deterministic preallocated `dst`** (or ensure full channel
coverage) for those cases and verify that untouched pixels retain their prior values on both sides, plus
`rotate` code `0/1/2` semantics. BloodCV `cv.Mat.create` zero-initializes fresh pixel storage for memory
safety (a safe superset of C++ indeterminate initial bytes).

## Reproducing verification locally

```sh
# 1. Build the native C++ OpenCV oracle (links pinned opencv-build shared libs; never runs ninja there)
python3 oracle/build.py
python3 oracle/smoke_test.py

# 2. Run native Blood unit tests, full check, and lint
BLOOD_TOOLCHAIN_AUTO=0 blood test src/core --release
BLOOD_TOOLCHAIN_AUTO=0 blood check src/core --all-errors
BLOOD_TOOLCHAIN_AUTO=0 blood lint src/core

# 3. Build the native BloodCV differential runner and run differential tests
BLOOD_TOOLCHAIN_AUTO=0 BLOOD_JOBS=4 blood build cv_runner.main --release --opt 3 -o build/bloodcv_runner
python3 tools/diff_test.py --ops core.transpose,core.flip --cases 500 --out test_results/diff_core_check.json

# 4. Verify constants and regenerate inventory statuses + PORTING.md
python3 tools/verify_constants.py
python3 tools/sync_porting_status.py
```

Raw differential JSON reports live in `test_results/` and are committed locally as evidence (nothing is
pushed to GitHub). Status fragments live in `inventory/status_<module>.json` and merge via
`python3 tools/gen_inventory.py --update-status`.
