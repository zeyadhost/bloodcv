# BloodCV Differential Test Wire Protocol (BCV1 / RCV1)

Status: frozen v1 (2026-12-26). Both the C++ OpenCV reference oracle (`oracle/`) and the native
BloodCV runner (`cv_runner.main` in `src/runner/`) implement this exact format. All multi-byte
integers are unsigned/signed little-endian; `f64` is IEEE-754 little-endian raw bits. No padding.

## Transport

Each process reads a stream of frames from **stdin** until EOF and writes one response frame to
**stdout** per request frame (flush stdout after each response). Stderr is free for diagnostics only.
Non-persistent per-op shelling out is forbidden in benchmarks; the differential harness may spawn a
fresh process per test batch so a native trap/segfault is localized to that batch (bisected down to
the failing frame by the harness).

## Request frame

Header:
- `magic: u32` = `0x42435631` (`"BCV1"` little-endian bytes `31 56 43 42`)
- `body_len: u32` = exact byte length of body that follows

Body fields in order:
1. `req_id: u64` (echoed in response)
2. `op_len: u32`, `op_name` bytes (UTF-8 ASCII, convention `"<module>.<OpenCVName>"`, e.g. `"core.add"`, `"imgproc.GaussianBlur"`, `"imgproc.cvtColor"`, `"core.Mat.create"`)
3. `n_params: u32`, followed by `n_params` typed params. Each param:
   - `pkind: u8`:
     - `0` = `f64` (8 bytes float64)
     - `1` = `i64` (8 bytes int64)
     - `2` = `str` (`slen: u32` + `slen` UTF-8 bytes)
     - `3` = `scalar` (`4` consecutive `f64`, `cv::Scalar(v0, v1, v2, v3)`)
     - `4` = `i64` vector (`n: u32` + `n` `i64` values; used for `Size`, `Point`, `Range`, `TermCriteria`, n-D sizes, vector<int>)
     - `5` = `f64` vector (`n: u32` + `n` `f64` values; used for `Point2f`/`Point2d` lists or float arrays)
4. `n_ins: u32`, followed by `n_ins` input matrix encodings (see below)
5. `n_pre: u32`, followed by `n_pre` initial output matrix encodings (same encoding). The oracle
   constructs `std::vector<cv::Mat> outs` of size `n_pre` initialized from these mats (empty `cv::Mat()`
   when `kind`/`ndims` says empty). BloodCV initializes a `Vec<cv.Mat>` from them identically. Ops that
   return `std::vector<cv::Mat>` push/assign all produced mats into `outs`.

### Input matrix encoding
- `kind: u8` — `0` = regular `cv::Mat` (or BloodCV `cv.Mat`), `1` = `cv::noArray()` (`_InputArray`/`_OutputArray` none; on BloodCV side represented as `cv.Mat.empty()` view with `is_noarray` tracked by harness convention: functions with optional `mask` treat an empty `MatView` as `noArray()` unless op explicitly distinguishes, which no core/imgproc algorithm does because OpenCV treats `noArray()` and empty `Mat` masks identically via `mask.empty()`).
- `ndims: u32` — `0` for default empty `Mat()`, `2` for 2D matrices (or `rows, cols`), `1` for 1D `cv::Mat`, `3..32` for n-D.
- `typ: i32` — OpenCV type code `CV_MAKETYPE(depth, cn)` (`0` = `CV_8UC1`, `16` = `CV_8UC3`, `5` = `CV_32FC1`, etc.). Ignored when `kind == 1`.
- `sizes: i32[ndims]` — for `ndims == 2`: `[rows, cols]`; for `ndims == 0`: empty.
- `steps: u64[ndims]` — byte strides per dimension (`steps[ndims-1] == elemSize`, `steps[0]` = row stride). Ignored for `ndims == 0`.
- `data_len: u64`, `data[data_len]` — raw bytes starting at `m.data` (element `(0,...)`) spanning the full strided matrix extent: for `ndims <= 1` or empty `0`, else `sum_{i=0}^{ndims-1} (sizes[i]-1)*steps[i] + elemSize_of_last_dim_row` — for 2D this is `(rows-1)*step[0] + cols*elemSize` when `rows > 0 && cols > 0`, else `0`.
- `roi_parent: u8` selects direct external storage (0) or a 2D parent with a genuine submatrix header (1).
  The oracle keeps the supplied step and places the ROI two rows into a parent filled with 0xCD.
  Its horizontal byte offset is half the spare row capacity rounded down to an element boundary.
- For rank three and above, zero steps derive from the next axis's effective stride and length.
  `Mat.pack_nd` accepts fully supplied padded single-channel histograms for comparison and
  backprojection. Other non-contiguous N-D inputs, non-contiguous N-D destinations and
  higher-dimensional parent ROIs return -9991 in the Blood runner. The harness always
  classifies that status as unsupported, including when an error is expected.

## Response frame

Header:
- `magic: u32` = `0x52435631` (`"RCV1"` bytes `31 56 43 52`)
- `body_len: u32` (length of body after this field)

Body fields:
1. `req_id: u64` (matches request `req_id`)
2. `status: i32` — `0` on success. If a `cv::Exception` was thrown: its `code` (`-215` `StsAssert`, `-209` `StsUnmatchedSizes`, `-210` `StsUnsupportedFormat`, `-201` `StsBadSize`, `-211` `StsOutOfRange`, `-5` `StsBadArg`, `-206` `StsBadFlag`, `-202` `StsDivByZero`, `-213` `StsNotImplemented`, `-212` `StsParseError`, etc.). Other C++ `std::exception`: `-2` (`StsError`). BloodCV runner catches `cv.Error` (`catch { e => ... }`) and writes `e.code` to `status` (never silently swallowing unexpected internal traps: a Blood trap aborts the process with exit code `101`, which the harness reports as a runner crash/failure for that test case — never as matching parity!).
3. `msg_len: u32`, `msg` bytes — empty on success; `e.what()` on exception (diagnostic only; harness compares `status`, not exact `msg` strings because paths/line numbers differ by language).
4. `n_outs: u32`, followed by `n_outs` output matrix encodings:
   - `ndims: u32`, `typ: i32`, `sizes: i32[ndims]`, `steps: u64[ndims]` (actual header `step` values)
   - `data_len: u64` = **tightly packed** logical byte count (`product(sizes) * elemSize` when non-empty and `ndims >= 1`, `0` when any size is 0 or `ndims == 0` or empty mat)
   - `data[data_len]` — **tightly packed** row-major logical pixel bytes extracted row-by-row respecting `steps[0]` (so non-contiguous ROI outputs compare only real pixels byte-for-byte, and callers can also assert `steps[0]` continuity expectations).
5. `n_scalars: u32`, `scalars` (`n_scalars` `f64` values) — for scalar/double returns (`mean` uses 4-elem `out` or scalars per op spec; `norm`, `determinant`, `trace`, etc.)
6. `n_ints: u32`, `ints` (`n_ints` `i64` values) — for integer returns (`countNonZero`, `minMaxLoc` indices via `i64` or `i64` vector).

## Comparison rules (in `tools/diff_test.py` and `docs/tolerances.json`)

- Both `status == 0`: check `n_outs`, `n_scalars`, `n_ints` counts; then per matrix compare `ndims`, `typ` and `sizes` exactly. Compare `steps` for nonempty outputs. Compare pixel bytes with `docs/tolerances.json` mode for that op:
  - `exact`: byte-identical (integer ops, bitwise, thresholds on 8U, masks, `copyTo` with integer types, exact layout ops like transpose/flip/split/merge on integer types).
  - `float`: per-element abs tolerance `atol` and rel tolerance `rtol` (`|a-b| <= atol + rtol*max(|a|,|b|)`), NaN matches NaN, +0/-0 equivalent unless `exact_bits` specified. Tolerances justified per `docs/TOLERANCES.md` and upstream `modules/ts` rules — never loosened to hide failures.
- Both `status != 0`: require **equal non-zero status code** (OpenCV exception code parity). Record mismatched codes as failures.
- One side errors / one side crashes / timeout: **failure** (recorded in `test_results/diff_*.json` with reproducing seed and case index).
- No skipped failures. Cases that hit a documented toolchain blocker are marked `blocked` in the parity matrix with explicit issue/blocker description, never counted as verified.
