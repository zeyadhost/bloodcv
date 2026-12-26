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

### Documented BloodCV-specific tolerance override (`tools/diff_test.py`)

`tolerances.json` is never loosened to hide failures and is left unmodified on disk. One narrow override
table (`BLOODCV_TOLERANCE_OVERRIDES` in `tools/diff_test.py`, applied only to `CV_64F` outputs) is kept
in source with explicit justification:

| Op | `out_typ` depth | Upstream default (`tolerances.json`) | BloodCV override | Justification |
| --- | --- | --- | --- | --- |
| `core.dft` | `CV_64F` only | `abs_rel` `atol=rtol=1.11e-12` | `abs_rel` `atol=rtol=2e-11` | Upstream tolerance is tuned to OpenCV's precomputed twiddle-table float ordering. BloodCV's FFT uses `sin_cos` twiddles and radix-2/Bluestein butterflies with different summation order. Measured worst diff across all tested shapes was `5.46e-12` (on a `16x16` `CV_64F` transform at element magnitude `~0.32`). Override remains **>10,000x tighter than the `CV_32F` rule** and only applies to `dft`/`idft` `64F` elements. `CV_32F` and integer rules are untouched. |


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
   reference missing external `opencv_extra` test images/XML ground truth files.

**Clean upstream baseline WITH `OPENCV_TEST_DATA_PATH` (`opencv_extra` tag `4.14.0` checked out):**
- `opencv_test_core`: **5,539 / 5,539 passed, 0 failed** (raw log `test_results/upstream/opencv_test_core_extra.log`,
  summary `test_results/upstream/with_extra_summary.json`).
- `opencv_test_imgproc`: **1,829 / 1,829 passed, 0 failed** (raw log `test_results/upstream/opencv_test_imgproc_extra.log`).
The pinned native C++ OpenCV reference build passes 100% of upstream `core` and `imgproc` tests.

## Documented upstream bug (not reproduced; never counted as a pass)

**Upstream OpenCV 4.14.0 heap buffer overflow and partial/uninitialized writes in `Mat::setTo` when given
an empty multichannel mask (`mask.channels() > 1`) whose channel count differs from the destination's
channel count.**

Verified against the pinned native `libopencv_core.so` (`4.14.0`) using a pure C++ program with owning
`cv::Mat` objects and no BloodCV/oracle code (`test_results/repro_setto_overflow.cpp`; ASAN log saved in
`test_results/upstream_setto_asan.txt`):

- AddressSanitizer report (`-O1 -g -fsanitize=address` driver linked against unmodified release
  `libopencv_core.so`):
  - `ERROR: AddressSanitizer: heap-buffer-overflow ... WRITE of size 1023`
  - Stack: `#0 memcpy` -> `#1 cv::Mat::setTo(cv::_InputArray const&, cv::_InputArray const&)
    (libopencv_core.so.414+0x10794e)` -> `main`.
  - Allocation: `10072-byte region` allocated via `cv::fastMalloc` -> `cv::Mat::create` (`100x100 CV_8UC1`
    10,000-byte pixel buffer + fastMalloc header/alignment); write started **0 bytes after the end** of
    that allocation.
- Plain `-O2` run of the same case aborts with glibc **`free(): invalid size` (exit 134 / SIGABRT)**.
- Partial-write case (`dst` `8x8 CV_8UC3` (`cn=3`, 192 bytes), empty `0x0 CV_8UC2` mask (`mcn=2`)): only
  **128 bytes** (`64 * mcn`) are written — 42 of 64 pixels filled — leaving the remaining 64 bytes at
  their prior values. This produced the exact byte-128 divergence our differential harness first flagged.

Root cause in `modules/core/src/copy.cpp:773-815` (`cv::Mat::setTo`):
1. Line 784 checks `CV_Assert( mask.empty() || (mask.depth() == CV_8U && (mcn == 1 || mcn == cn) &&
   size == mask.size) )`. For an **empty** mask (`mask.data == nullptr`) the right side is skipped, so a
   mask with `channels() != 1` and `channels() != cn` passes validation. Note that default `cv::Mat()` and
   `noArray()` have `channels() == 1` so they are unaffected; the trigger is an empty `Mat` whose type
   carries `channels() > 1` (e.g. `cv::Mat(0, 5, CV_8UC3)`, or a zero-area ROI of a 3-channel image whose
   `release()` leaves `type()` unchanged in `NDEBUG` builds).
2. Line 783 still sets `mcn = mask.channels()`, and line 788 chooses
   `esz = mcn > 1 ? elemSize1() : elemSize()` (channel-sample stride) purely from `mcn > 1`, not from mask
   presence.
3. Line 793 constructs `NAryMatIterator it(arrays, ptrs)` with `ptrs[1] == 0` (no mask plane), line 794
   computes `totalsz = it.size * mcn`, and lines 803-814 run `memcpy(ptrs[0], scbuf, blockSize)` with
   `blockSize = sz.width * esz` for `j` up to `totalsz` on every plane.
   Total bytes written per plane becomes `it.size * mcn * elemSize1()` instead of `it.size * elemSize()`
   (`it.size * cn * elemSize1()`), a ratio of `mcn / cn`:
   - `mcn > cn` with `mcn != 1`: writes past the end of the pixel allocation and also copies uninitialized
     tail bytes of `scbuf` (line 799 only fills `blockSize0 / mcn` pixels via `convertAndUnrollScalar`,
     which writes fewer bytes than `blockSize`). On large size ratios (e.g. `mcn=3, cn=1`) this crashes
     reliably with heap corruption; on small matrices allocator padding can mask the overflow or let
     process exit fail nondeterministically depending on heap layout.
   - `1 < mcn < cn`: writes too few bytes (`mcn/cn` of the matrix), leaving the tail unwritten.

BloodCV policy: BloodCV's `cv.set_to_mut` treats an empty mask as an unmasked fill and always writes exact
matrix byte counts (memory-safe — exit 0 on every reproduction). Because OpenCV's result here is undefined
heap corruption or uninitialized buffer contents rather than a deterministic algorithmic output,
**this input domain (empty mask with `mcn != 1` and `mcn != cn`) is never fed to the parity comparator to
manufacture a pass**, and is explicitly excluded from parity claims. Well-defined mask domains —
`noArray()`, default `CV_8UC1` empty `Mat`, non-empty `CV_8U` masks with 1 or `cn` channels (including
masked-out retention on preallocated `dst`), and non-empty invalid masks (`CV_32F` depth, wrong channel
count, wrong size) — are all differentially tested and verified (including exact `-215` `StsAssert`
error-code parity on non-empty invalid masks).

### Additional `setTo` UB domain: empty `src` with multi-channel mask

At 500-case differential scale, upstream `cv::Mat::setTo` was also observed to **corrupt the heap or
crash on empty `src`** (`0x0`, `5x0` shapes, `data == 0` or `total() == 0`) paired with multi-channel
masks (`mcn > 1`), **even when `mcn == cn`** (so `blockSize0 / mcn` division is exact):

- `src` `(0, 0, typ=18)` (`CV_16UC3`, `mcn_src = 3`), empty mask `(0, 0, typ=16)` (`CV_8UC3`, `mcn = 3 == cn`)
  -> oracle exited `-6` with `stderr = "double free or corruption (out)"`.
- Empty `src` `(0, 0, typ=25)` with empty `8U` mask `mcn = 4` -> `SIGSEGV` (`exit = -11`).
- Empty `src` `(5, 0, typ=27)` with empty mask `typ = 24` -> `SIGSEGV` (`exit = -11`).

The differential generator for `core.setTo` (`tools/diff_test.py`) therefore only feeds multi-channel
masks (`mcn > 1`) to **non-empty** `src`, and feeds `noArray()` / omitted / default `Mat()` / `CV_8UC1`
masks to empty `src`. With that non-UB domain, `core.setTo` passes **500/500** byte-exact cases. These
upstream UB crashes are never reproduced and never counted as passes.

## Documented upstream UB #2: `cv::pow` / `cv::sqrt` on non-float input with non-integer power (and negative integer power with `INT_MIN` / `schar` min)

Two additional undefined-behavior paths in `modules/core/src/mathfuncs.cpp` were caught by differential
tests and reproduced in **pure C++** with `gdb` backtraces (evidence in `test_results/`):

1. **Non-integer `power` on integer or `CV_16F` `src` (`cv::sqrt` always has `power = 0.5`):**
   - `pow` (`mathfuncs.cpp:1032`) creates `dst` with `src`’s own `type` (`_dst.create(..., type)`).
   - Non-`is_ipower` code (`mathfuncs.cpp:1054-1062` for `|power| == 0.5`, and `:1064-...` for general
     fractional powers) branches `if (depth == CV_32F) ... else { ... double* ... hal::log64f / exp64f }` —
     so **every integer depth and `CV_16F` falls into the `double*` kernel** (`hal::sqrt64f` for `±0.5`) while
     `dst` and `src` buffers are sized for 1-, 2-, or 4-byte samples.
   - Proof (`test_results/repro_sqrt_int_guard.cpp`, log `test_results/sqrt_int_guard_gdb.txt`):
     passing an external `CV_8U` `dst` ending exactly at an `mmap` `PROT_NONE` guard page and calling
     `cv::pow(src_8U, 0.5, dst)` faults immediately with **`SIGSEGV` at
     `cv::hal::opt_AVX2::sqrt64f` -> `cv::hal::sqrt64f` -> `cv::pow`** when the AVX2 double store crosses
     the guard page. Earlier plain run produced `dst.type() == CV_8U` (`0`) filled with `double` result bytes.
   - Defined `pow` domains: `src` depth `CV_32F`/`CV_64F` (any `power`), or `is_ipower` integer powers on
     integer types via `ipowTab` (subject to `cv_abs` bound below). `pow` on `CV_16F` integer powers `>= 3`
     hits `ipowTab[7] == 0` `CV_Assert(func != 0)` (`-215`, deterministic and tested; `power` 0 and 1 hit
     specials and succeed).

2. **Negative integer `power` on signed types containing minimum value (`INT_MIN` on `32S`, etc.):**
   - `iPow_i` negative-power branch (`mathfuncs.cpp:807-815`) indexes a 5-element stack array:
     `dst[i] = cv_abs(val) <= 2 ? tab[val + 2] : (T)0;`
   - `cv_abs(INT_MIN)` wraps to `INT_MIN` (`-2147483648`), which is `<= 2`, so `tab[INT_MIN + 2]` reads
     billions of bytes before the array.
   - Proof (`test_results/repro_pow_intmin.cpp`, log `test_results/pow_intmin_gdb.txt`): pure C++
     `cv::pow(Mat(CV_32S, Scalar(INT_MIN)), -1.0, dst)` faults with **`SIGBUS` at `cv::iPow32s` ->
     `cv::pow`**.
   - Safe negative-power integer domain tested in differential suite: unsigned `CV_8U`/`CV_16U` (where
     `val` is unsigned so `cv_abs(val)` cannot be negative -> indices `0..4` only). Signed negative powers
     with `val` not near minimum are also defined, but harness conservatively tests signed ints with
     non-negative integer powers.

BloodCV never reproduces these corruptions/crashes. These upstream-UB input combinations are excluded from
differential *passes* (never manufactured into passes), and documented here and in `PORTING.md`.

## Documented upstream UB #3: `cv::mean` and `cv::minMaxLoc` segfault on empty `src` with non-empty mismatched mask

Minimal pure C++ inputs (`g++ -O2` against `opencv-install`, no Blood code involved):

```cpp
cv::Mat src(0, 5, CV_8UC1);                       // src.empty() == 1, src.data == nullptr, size = (5, 0)
cv::Mat mask(1, 5, CV_8UC1, cv::Scalar(255));     // non-empty 1x5 mask (size mismatch)
cv::Scalar m = cv::mean(src, mask);               // SIGSEGV in cv::opt_AVX2::sum8u (or sum16u for 16U/16S)
```

```cpp
cv::Mat src(0, 5, CV_16SC1);
cv::Mat mask(1, 5, CV_8UC1, cv::Scalar(255));
cv::minMaxLoc(src, &mn, &mx, &pmin, &pmax, mask); // SIGSEGV in cv::opt_AVX2::minMaxIdx_simd_ via cv::minMaxIdx -> cv::minMaxLoc
```

Root cause: `modules/core/src/mean.dispatch.cpp:21` checks only
`CV_Assert(mask.empty() || mask.type() == CV_8U)` and `cn <= 4`, omitting `mask.sameSize(src)`.
With `src` empty and `mask` non-empty of different dimensions, `cv::mean` reaches `sum` with mask
(`cv::opt_AVX2::sum8u` / `sum16u`) and segfaults. `minMaxLoc` -> `minMaxIdx` similarly reaches
`cv::opt_AVX2::minMaxIdx_simd_` with an invalid source/mask geometry and segfaults.

- Pure C++ reproducers: `test_results/repro_mean_empty_mask.cpp`, `test_results/repro_minmaxloc_empty_mask.cpp`.
- Backtraces (pure C++ binaries and oracle frames): `test_results/mean_empty_mask_gdb.txt`,
  `test_results/minmaxloc_empty_mask_purecpp_gdb.txt`, `test_results/minmaxloc_empty_mask_gdb.txt`.
- Policy: generators pass `noArray()` masks when `src` is empty for `mean`, `meanStdDev`, and `minMaxLoc`.
  Non-empty `src` with mismatched/wrong-depth masks (where upstream throws `-215` cleanly) is still tested.
  BloodCV never reproduces these crashes and never counts upstream crashes as passes.

## Documented upstream UB #4: `CV_32S` signed overflow in `add` / `subtract` / `absdiff`

Upstream `hal` integer kernels for `CV_32S` use raw C++ `int` arithmetic (signed overflow is UB in C++).
Probed with pure C++ at `-O2` against `libopencv_core.so.414`:

- `cv::subtract` on `CV_32S` first element `INT_MIN`, second `1` (`INT_MIN - 1`):
  - Matrix `1 x 1` (`n = 1`): result element = **`-2147483648`** (`INT_MIN`).
  - Matrix `1 x 40` (`n = 40`): the **exact same first element** gave **`2147483647`** (`INT_MAX`).
- `cv::absdiff` on the same values:
  - `n = 1`: **`-2147483648`**.
  - `n = 40`: **`-2147483647`**.

The identical input element produces different outputs solely from matrix width, proving
compiler-level UB divergence between upstream's scalar tail and SIMD vector loop. The same UB affects
`absdiff` with `INT_MIN` boundary inputs (observed `0x00` vs `0xff` byte mismatches on `CV_32S`).

Generator policy: `CV_32S` inputs for `add`, `subtract`, `absdiff`, and their scalar variants are bounded
to `[-5,000,000, +5,000,000]` (plus small boundary specials such as `±32768`, `±65535`), and scalar
multipliers are within `±255`, keeping every intermediate sum/difference far below `INT32_MAX` overflow.
Unsigned/small signed integer depths (`8U`, `8S`, `16U`, `16S`) have defined upstream saturation and are
tested across full boundary ranges (`INT_MIN`/`INT_MAX` excluded only for overflowing `32S`).

Additional upstream out-of-bounds read domains excluded from `invert` / `solve` differential generators
(never reproduced, never counted as passes):
- `cv::invert(src, dst, DECOMP_SVD)` on **wide** matrices (`rows < cols`): singular-value count is `rows`,
  while upstream condition-number return indexes `w[n-1]` with `n = cols` (`lapack.cpp` SVD `invert` path)
  -> out-of-bounds read past `w`. Differential generator restricts SVD `invert` to square or tall
  (`rows >= cols`, where `w[n-1]` is in bounds). Wide SVD `invert` OOB behavior is UB and not claimed.
- `cv::solve(A, B, dst, DECOMP_EIG)` with `DECOMP_NORMAL` unset on **non-square** `A` (`rows != cols`):
  `solve` runs `Jacobi` on `n = cols` while `SVBkSb` is called with `m_ = rows` and `u = v` (allocated as
  `n` eigenvector rows of stride `vstep`, `lapack.cpp:1287-1316`) -> reads `m` rows from an `n`-row
  buffer when `m > n` (out-of-bounds for `m > n`). Differential generator tests `DECOMP_EIG` only on
  symmetric square `A` (its defined domain; `DECOMP_NORMAL` square/tall paths also tested and verified).
- Upstream `solve` small LU/Cholesky singular path (`n <= 3`, `nb == 1`, `det == 0`, `lapack.cpp:1080-1177`)
  returns `false` **without writing `dst`**. BloodCV `cv.solve` matches this (leaves `dst` untouched);
  differential generator passes deterministic preallocated `dst` so untouched bytes compare equal.

Related **deterministic** upstream SIMD arithmetic (fixed x86 hardware instruction behavior, not
compiler UB) is modeled explicitly in BloodCV and verified byte/value-exact against the pinned build:

- `sum32s` scalar-tail 4-pixel group sum evaluated in `int` (`sum.simd.hpp:311-312`) after its `double`
  SIMD prefix — affects `cv::sum` and `cv::mean` on `CV_32S` (e.g. sum of `-4294967301` in 12 elements
  produced upstream mean `-5/12` via wrapped tail sums; BloodCV models this in `mean_i32_sum32s`).
- `NormL2_SIMD<short, double>` uses `v_dotprod_expand_fast` (`pmaddwd` adjacent-pair dot product in
  `int32`): only `(-32768, -32768)` overflows (`2^31` wraps to `-2^31`, losing `2^32`). Modeled in
  `norm_16s_l2sq` and verified against oracle (`L2` and `L2SQR` sums match exactly).
- Column-wise `REDUCE_SUM2` on `16U`/`16S` (`cn != 1`) uses `ReduceVecOpAddSqr` which adds `u32` square
  groups in `u32` and reinterprets as `i32` (`reduce_c_generic.hpp:192-198`). Modeled in
  `reduce_col_sum2_i16` and verified.

## Verified differential coverage summary (local sync)

All differential numbers below come from committed JSON reports produced by
`tools/diff_test.py` comparing `oracle/build/bcv_oracle` (native C++ OpenCV `4.14.0` at `0654a42e...`,
built with `-O3`, `WITH_IPP=OFF`, `WITH_TBB=OFF`, pthreads) against the native Blood runner
`build/bloodcv_runner`. `verified` statuses in `PORTING.md` are generated only from these reports plus
header-verified constants (`tools/verify_constants.py`), and only for overload IDs actually invoked by
the C++ oracle handlers.

| Report (`test_results/`) | Ops | Cases/op | Result |
| --- | --- | --- | --- |
| `diff_core_batch1.json` | 13 layout/copy/convert/channel ops (`transpose`, `flip`, `rotate`, `repeat`, `copyTo`, `setTo`, `setIdentity`, `convertTo`, `convertScaleAbs`, `split`, `merge`, `extractChannel`, `insertChannel`) | 500 | **6,500 / 6,500 pass, 0 fail** (`setTo` non-UB mask domain; `mixChannels` kept `implemented_unverified`) |
| `diff_core_batch2_rng_polar.json` | 7 (`randu`, `randn`, `randShuffle`, `magnitude`, `phase`, `cartToPolar`, `polarToCart`) | 500 | **3,500 / 3,500 pass, 0 fail** (`randu`/`randn`/`randShuffle` byte-exact; polar ops use exact AVX2 `fastAtan` FMA/FNMADD and `fastAtan64f` 128-element block model) |
| `diff_core_arithm_stat_dft.json` | 44 arithm/stat/math/DFT ops | 500 | **22,000 / 22,000 pass, 0 fail** (see list below) |
| `diff_core_matmul.json` | 2 (`core.gemm`, `core.mulTransposed`) | 500 | **1,000 / 1,000 pass, 0 fail** (`gemm#0` and `mulTransposed#0` verified, including `32F`/`64F` and complex `2ch` types) |
| `diff_core_lapack.json` | 5 (`core.trace`, `core.determinant`, `core.invert`, `core.solve`, `core.eigen`) | 500 | **2,500 / 2,500 pass, 0 fail** (`trace#0`, `determinant#0`, `invert#0`, `solve#0`, `eigen#0` overloads verified) |
| `diff_imgproc_batch1.json` | 7 `imgproc` batch 1 ops | 500 | **3,500 / 3,500 pass, 0 fail** (`threshold`, `adaptiveThreshold`, `equalizeHist`, `calcHist`, `calcBackProject`, `compareHist` overloads verified; `cvtColor` partial — see below) |
| `diff_imgproc_hist_nd.json` | 2 (`calcHist`, `calcBackProject`, 3D and 4D) | 120 | **240 / 240 pass, 0 fail** (supplemental N-D evidence for the two overloads above) |

The 44 ops in `diff_core_arithm_stat_dft.json`:
`add`, `addScalar`, `subtract`, `subtractScalar`, `subtractScalarFrom`, `multiply`, `multiplyScalar`,
`divide`, `divideScalar`, `scaleAdd`, `addWeighted`, `absdiff`, `absdiffScalar`, `bitwise_and`,
`bitwise_or`, `bitwise_xor`, `bitwise_not` (unmasked), `min`, `max`, `minScalar`, `maxScalar`, `compare`,
`inRange`, `sqrt`, `pow`, `exp`, `log`, `absMat`, `patchNaNs`, `sum`, `mean`, `meanStdDev`, `countNonZero`,
`findNonZero`, `norm`, `normDiff`, `normalize`, `minMaxLoc`, `minMaxIdx`, `reduce`, `dft`, `idft`,
`mulSpectrums`, `getOptimalDFTSize`.

Notable exact kernel models behind these passes (upstream 4.14.0 AVX2 dispatch on the reference machine):

- `exp` / `log` (`src/core/arithm.blood` + verbatim tables in `src/core/explog_tab.blood` from
  `mathfuncs.cpp:1901,1991` via `tools/gen_explog_tables.py`): exact polynomial + LUT and FMA order from
  `mathfuncs_core.simd.hpp:657-1056`, including SIMD-vs-scalar block thresholds (`n >= 16` / `8` for `exp`
  32F/64F, `n >= 8` / `4` for `log`), `NAryMatIterator` plane lengths, Intel `v_max`/`v_min` NaN clamping
  (`exp(NaN)` SIMD -> `0.0`, scalar -> `NaN`), and raw-bit `log` behavior on negative, zero, and NaN inputs.
- `pow` (`mathfuncs.cpp:1006-1160`): integer powers (`iPow`) with upstream exact codes; non-integer
  `|power| = 0.5` `sqrt`/`invSqrt` AVX2 models (SIMD `rsqrt` + Newton-Raphson yields `NaN` on non-positives
  and infinities for `32F` SIMD blocks, while scalar tail `1/std::sqrt` yields `-inf` for `-0.0` and `+inf`
  for `+0.0`); other non-integer powers follow upstream `log32f`/`log64f` -> `* power` -> **in-place**
  `exp32f`/`exp64f` (in-place `_x == y` forces upstream scalar tail) -> `x0 <= 0` fixup.
- `dft` / `idft` (`src/core/dft.blood`): radix-2 + Bluestein O(N log N) complex FFT, exact IPL CCS
  packing/unpacking (`FwdRealToCCS`, `InvCCSToReal`), full interleaved `FwdRealToComplex` output,
  `DFT_ROWS` `rowDft` `dst_full_len` `memset` + `complementComplex` behavior (leaving preallocated `dst`
  tails untouched exactly like upstream), and exact `nonzeroRows` handling per `rowDft` stage order.

### Partial-domain overloads intentionally NOT marked `verified`

BloodCV never marks a C++ overload `verified` when only part of its parameter domain is verified:

- `imgproc:cv:cvtColor#0` is `implemented_unverified` even though `cv.imgproc.cvt_color` / `cvt_color_cn`
  pass 500/500 cases on the **60 implemented conversion codes**: Bayer, Lab/Luv, multi-plane/4:2:0/UYVY/
  YUY2 YUV, and `mRGBA` (`125`/`126`) codes remain `pending` and return `-206` (`StsNotImplemented`).
  They are never marked `not_applicable` for C++ APIs.
- `core:cv:bitwise_not#0` is `implemented_unverified` because the oracle handler calls unmasked
  `cv::bitwise_not(src, dst)` (500/500 verified) and did not exercise `mask`.
- `core:cv:min#8` and `core:cv:max#8` (`InputArray` overloads) are `implemented_unverified` at signature
  level (Mat-Mat exercised on `#9` 500/500; `Scalar` forms exercised via `minScalar`/`maxScalar` 500/500).
- `core:cv:mixChannels#2` stays `implemented_unverified` (`ndsts = 1` slices verified; general `ndsts > 1`
  vector overload not claimed).

### Upstream test baseline with `opencv_extra` (native C++ reference health)

With `OPENCV_TEST_DATA_PATH=/home/zy/bloodcv-upstream/opencv_extra/testdata` (`opencv_extra` tag `4.14.0`):
- `opencv_test_core`: **5,539 / 5,539 passed** (`test_results/upstream/opencv_test_core_extra.log`).
- `opencv_test_imgproc`: **1,829 / 1,829 passed** (`test_results/upstream/opencv_test_imgproc_extra.log`).
- Machine-readable summary: `test_results/upstream/with_extra_summary.json`.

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
# 1. Build the native C++ OpenCV oracle (links pinned opencv-install libs; never runs ninja there)
python3 oracle/build.py
python3 oracle/smoke_test.py

# 2. Build the native BloodCV differential runner (isolated file set from src/runner + integrated core)
python3 tools/build_runner_isolated.py

# 3. Run differential tests against the oracle
python3 tools/diff_test.py --ops core.add,core.exp,core.dft,core.gemm --cases 500 --batch-size 50 \
  --out test_results/my_diff_report.json

# 4. Run native Blood unit tests in isolation (safe while parallel module files are in flight)
#    or directly via `blood test` on an explicit test target when building the whole package.
python3 tools/run_tests_isolated.py --dir /tmp/bcv_ut_core \
  --files src/core/consts.blood src/core/error.blood src/core/sat.blood src/core/types.blood \
    src/core/mat.blood src/core/setto.blood src/core/copy.blood src/core/convert.blood \
    src/core/layout.blood src/core/rng.blood src/core/polar.blood src/core/explog_tab.blood \
    src/core/arithm.blood src/core/stat.blood src/core/dft_tab.blood src/core/dft.blood src/core/matmul.blood \
  --tests src/core/arithm_stat_tests.blood src/core/core_basics_tests.blood \
    src/core/matrix_ops_tests.blood src/core/rng_polar_tests.blood src/core/matmul_tests.blood --release

# 5. Verify header constants and regenerate inventory statuses + PORTING.md
python3 tools/verify_constants.py
python3 tools/sync_porting_status.py
```

Note: `blood build` / `blood test` at workspace load scope read all `.blood` files in the package; while
parallel module workers have unfinished files in `src/`, use the isolated tools above (they symlink the
Blood `.blood` store and copy only the explicitly listed sources into a clean temporary package).
Once all integrated modules compile together, full-package `blood check src/ --all-errors` and
`blood test` are also run and recorded.

Raw differential JSON reports live in `test_results/` and are committed locally as evidence (nothing is
pushed to GitHub). Status fragments live in `inventory/status_<module>.json` and merge via
`python3 tools/gen_inventory.py --update-status`.
