# BloodCV Differential Tolerances and Byte-Exact Parity Guide

Audit date: 2026-12-26. Companion machine-readable file: **`docs/tolerances.json`** (`schema_version: 1`).

Path and revision conventions used throughout (all citations are `path:line`):
- `opencv:` -> `/home/zy/bloodcv-upstream/opencv`, tag `4.14.0`, commit `0654a42e19215ef25b1d367d822f3c630447e7c7` (READ ONLY). Paths below starting with `modules/`, `3rdparty/`, or `src/` are relative to this root unless another prefix is given.
- `blood:` -> `/home/zy/bloodcv-upstream/blood`, tag `v0.0.23`, commit `f3fc22cb0beab5bef698feaf274a7d472deb61af`.
- Reference oracle build: `/home/zy/bloodcv-upstream/opencv-build` (Release, shared, IPP/OpenCL/TBB/FFmpeg/GStreamer/GDAL OFF, `CPU_DISPATCH` includes `AVX2` at `opencv-build/CMakeCache.txt:604`; host CPU Intel Core Ultra 5 135U executes AVX2 kernels, not AVX-512).
- Companion audit docs: `docs/EXISTING_PACKAGES_AUDIT.md` (package reuse verdicts) and `docs/UPSTREAM_LICENSE_AUDIT.md` (required notices when porting).

---

## 1. How This File and `docs/tolerances.json` Fit Into the Differential Harness

### 1.1 Relationship to frozen wire protocol and oracle specs

- `docs/TEST_PROTOCOL.md` (§"Comparison rules", frozen v1) currently says pixel bytes are compared with `inventory/tolerances.json` mode `exact` or `float` (`float` = `|a-b| <= atol + rtol*max(|a|,|b|)`), and `oracle/op_specs.json` assigns each registered op a blanket `"tolerance_mode": "exact"` or `"float"`.
- `docs/tolerances.json` is the richer schema requested by the research brief: a Python harness (`tools/diff_test.py`) should **read `docs/tolerances.json` directly** (or the parent can generate `inventory/tolerances.json` from it). The harness must support all seven `type` values (`exact`, `abs`, `abs_rel`, `linf`, `l2_rel`, `psnr_db`, `max_diff`) rather than collapsing every non-`exact` case into a single fixed `atol`/`rtol` — otherwise upstream `max_diff` (integer LSB budget) and `psnr_db` (lossy roundtrip) semantics would be lost.
- Protocol mapping if bridging to the existing two-mode runner:
  - `type == "exact"` -> `exact` (byte/value-exact comparison; see exact semantics in §3.2).
  - all other `type` values -> `float` (value comparison using the exact metric formula in §3.1, NOT a hardcoded `1e-6`).
- **Status rule always runs first** (`docs/TEST_PROTOCOL.md`): if either side threw (`status != 0`), require **both non-zero and equal integer codes** and do not compare matrices/scalars. If one side succeeded and the other threw, or Blood traps (exit 101), segfaults, or times out, it is a **failure** — never parity and never converted into a tolerance.

### 1.2 Where `oracle/op_specs.json` blanket modes need refinement

We recorded each op's current `oracle/op_specs.json` mode as `oracle_tolerance_mode_current` (snapshot read-only at audit time) and attached a `reconciliation_note` on ops where the blanket `exact`/`float` label is over-strict or under-specific compared to the per-dtype/per-param evidence. Summary of those 28 ops:

| Op | Current `oracle/op_specs.json` mode | Why / action for harness |
| --- | --- | --- |
| `core.addWeighted` | `exact` | IMPORTANT: oracle/op_specs.json marks core.addWeighted tolerance_mode='exact'. That requires exact f32 v_fma replication. Harness should use this by_dtype entry (int max_diff 1, float abs_rel 1e-4 / 64F 1e-12) unless BloodCV kernel is verified bit-exact against oracle. |
| `core.convertScaleAbs` | `float` | oracle/op_specs.json marks 'float' — harness comparing integers must apply max_diff=1 (or abs(atol=1)) on uchar outputs. |
| `core.divide` | `float` | Matches oracle/op_specs.json 'float' mode on float outputs; int uses max_diff 1 from upstream (byte-exact possible with exact f32 formula). |
| `core.multiply` | `float` | oracle/op_specs.json marks core.multiply 'float' (toleranced). Integer scale=1 (and exact f32 formula) achieves exact; tightening to int exact is valid. |
| `core.reduce` | `float` | oracle/op_specs.json has 'float' for core.reduce; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `core.scaleAdd` | `float` | oracle/op_specs.json marks core.scaleAdd 'float' — harness must apply int max_diff=1 (or exact if exact FMA ported) on integer outputs. |
| `core.solve` | `exact` | IMPORTANT: oracle/op_specs.json marks core.solve tolerance_mode='exact'. Its matrix output x is float and upstream allows 5e-2 (32F) / 1e-8 (64F). Only retval in n_ints should be exact. Update diff harness to use this entry for matrices and exact for n_ints (or parent flips op_specs core.solve tolerance_mode to 'float'). |
| `imgproc.GaussianBlur` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.GaussianBlur, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.HoughLines` | `float` | oracle/op_specs.json has 'float' for imgproc.HoughLines; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.Laplacian` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.Laplacian, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.Scharr` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.Scharr, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.Sobel` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.Sobel, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.accumulate` | `float` | oracle/op_specs.json has 'float' for imgproc.accumulate; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.adaptiveThreshold` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.adaptiveThreshold, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.blur` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.blur, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.boxFilter` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.boxFilter, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.calcBackProject` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.calcBackProject, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.calcHist` | `float` | oracle/op_specs.json has 'float' for imgproc.calcHist; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.calcOpticalFlowPyrLK` | `float` | oracle/op_specs.json has 'float' for imgproc.calcOpticalFlowPyrLK; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.connectedComponentsWithStats` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.connectedComponentsWithStats, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.cvtColor` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.cvtColor, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.distanceTransform` | `float` | oracle/op_specs.json has 'float' for imgproc.distanceTransform; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.distanceTransformWithLabels` | `float` | oracle/op_specs.json has 'float' for imgproc.distanceTransformWithLabels; by_dtype allows exact on integer outputs (tightening is optional). Harness using by_dtype gets tighter int checks and upstream-backed float tolerances. |
| `imgproc.integralSqSum` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.integralSqSum, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.remap` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.remap, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.resize` | `exact` | oracle/op_specs.json marks imgproc.resize 'exact' globally. Achievable on 8u and all INTER_LINEAR_EXACT/NEAREST modes; for 16U INTER_LINEAR/CUBIC or non-ported float AREA loops apply the per-mode entries above (int max_diff 2). |
| `imgproc.warpAffine` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.warpAffine, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |
| `imgproc.warpPerspective` | `exact` | oracle/op_specs.json currently has tolerance_mode='exact' for imgproc.warpPerspective, which is coarser than this per-dtype guidance (some float/scale-dependent outputs are toleranced here). Harness should consult docs/tolerances.json by_dtype/by_param rather than blanket op_specs tolerance_mode. |

Most important ones for the parent to know immediately:
- **`core.solve`** is marked `"exact"` in `oracle/op_specs.json` today, but its matrix output `x` is floating-point and upstream `Core_SolveTest` allows `5e-2` (32F) / `1e-8` (64F) (`modules/core/test/test_math.cpp:1801-1804`). Only its `retval` in `n_ints` should be exact. Recommend changing `op_specs` `core.solve` to `"float"` AND letting `tolerances.json` `scalars`/`by_dtype` apply.
- **`core.addWeighted`** is marked `"exact"` today, but OpenCV's SIMD `op_add_weighted` uses f32 nested FMAs (`v_fma(a, v_alpha, v_fma(b, v_beta, v_gamma))` at `modules/core/src/arithm.simd.hpp:1728-1745`) while scalar tail uses double `c_add` -> naive scalar double implementation can differ by 1 LSB on integer outputs. Upstream allows `max_diff` 1 on int and `abs_rel` `1e-4` on 32F (`modules/core/test/test_arithm.cpp:188`).
- **`imgproc.cvtColor`, `imgproc.resize`, `imgproc.remap`, `imgproc.warpAffine`, `imgproc.GaussianBlur`** can achieve `exact` on integer inputs/outputs **only by porting OpenCV's exact fixed-point/integer kernels** — never via naive float formulas and never via `pkg/image` resize (see §4.2-4.4). For `cvtColor` CV_32F outputs, `by_dtype` uses `abs_rel` (float paths are floating-point).
- **`core.gemm`** is marked `"float"` (good), and integer `gemm` inputs must throw `-215` (`StsAssert`) — `by_dtype` is never consulted when status parity (`-215`) is checked.

---

## 2. `docs/tolerances.json` Schema Reference

Top-level structure:

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | int | `1` |
| `conventions` | object | Metadata: pinned OpenCV commit/root, `depth_codes`, `depth_classes`, `lookup_order` (ordered lookup steps), `metric_formulas`, `status_codes`, and `cmpEps_equivalence`. |
| `default` | tolerance object | Fallback for **float** outputs when no op/module entry matches: `{"type": "abs_rel", "atol": 1e-6, "rtol": 1e-6, ...}`. |
| `int_default` | tolerance object | Fallback for **integer** matrix outputs: `{"type": "exact"}` (OpenCV integer pixel ops are integer-deterministic). |
| `modules` | map `<module>` -> module object | Module fallbacks: each has `type`/`atol`/`rtol` (or `min_db`/`comparison` for `psnr_db` modules like `photo`) plus `by_dtype` and `justification`. Modules present: `core`, `imgproc`, `imgcodecs`, `calib3d`, `features2d`, `flann`, `ml`, `photo`, `video`, `videoio`, `objdetect`, `stitching`. |
| `ops` | map `<module>.<OpenCVName>` -> op entry | Canonical op entries (216 ops plus aliases covering all 188 operations currently in `oracle/op_specs.json` plus SVD/PCA/kmeans/solvers/codecs/photo/features/objdetect/stitching extras). Key style matches wire `op_name` convention in `docs/TEST_PROTOCOL.md` (`core.add`, `imgproc.GaussianBlur`, `imgproc.cvtColor`, `imgproc.Sobel`). |
| `aliases` | map string -> canonical op key | Lookup aliases: snake_case names (`imgproc.gaussian_blur`, `core.add_weighted`, `core.cvt_color`) and alternate C++ module prefixes (`video.calcOpticalFlowFarneback` -> `imgproc.calcOpticalFlowFarneback`, since Farneback and PyrLK live in OpenCV module `video` but oracle registered them under `imgproc.*`). |

The SVD and back-substitution tests compare every factor, solution and pseudoinverse entry.
Both absolute and relative bounds are `1e-5` for float and `5e-11` for double, based on
`modules/core/test/test_math.cpp:1986-1991`. These limits also keep back-substitution tighter
than the upstream reference test at lines 2202–2205. Layout changes, lookup tables, index
reductions and the SIMD span tests require exact bytes, including floating-point payloads.

### 2.1 Op entry fields

- `by_dtype` (object, always present): maps dtype selector -> tolerance object. Selectors can be:
  - specific lowercase depth code: `"8u"`, `"8s"`, `"16u"`, `"16s"`, `"32s"`, `"32f"`, `"64f"`, `"16f"`;
  - depth class: `"int"` = `{8u, 8s, 16u, 16s, 32s}`, `"float"` = `{32f, 64f, 16f}` (per prompt's convention `int` = 8U,8S,16U,16S,32S and `float` = 32F,64F,16F);
  - `"default"` (optional fallback inside `by_dtype`).
- `justification` (string, always present) and `upstream_ref` (string, always present): evidence-backed explanation and primary upstream test/source `path:line` citation. Many entries also include `upstream_refs` / `color_family_upstream_refs` / `param_caveats` / `notes` with extra citations and parameter conditions.
- `scalars` (optional tolerance object): tolerance for `n_scalars` outputs (all `f64` in wire protocol, e.g. `mean`, `sum`, `meanStdDev`, `norm`, `determinant`, `trace`, `invert` return, `fitEllipse` params). Compare scalar arrays using this object rather than `by_dtype`.
- `by_param` (optional object `{"param": "<param_name>", "values": {"<str value>": <tolerance object or by_dtype dict>}}`): parameter-specific override. Used by `imgproc.resize` (`param: "interpolation"`, keys `"0"`..`"6"`), `imgproc.cvtColor` (`param: "code"`, pure channel-swap codes `4` and `5`), and `core.pow` (`param: "power"`, keys `"0.0"` and `"1.0"`). Values are either a direct tolerance object (has `"type"`) or a `by_dtype` dict (no top-level `"type"`).
- `ints_exact` (optional bool, true on ops with integer `n_ints` returns like indices/counts/flags): `n_ints` are compared exactly (the default for `n_ints` across all ops is exact).
- `upstream_test_tolerance` (optional, **informational** by default): records the looser upstream-test-style tolerance (e.g. when upstream tests compare against a naive float reference) so parent/harness can inspect or optionally offer `--use-upstream-tolerances`. Primary BloodCV-to-OpenCV assertions should use `by_dtype`/`by_param`/`scalars`, which are stricter and justified by OpenCV's own deterministic kernels.
- `oracle_tolerance_mode_current` (optional string) and `reconciliation_note` (optional string): traceability and guidance as described in §1.2.
- `comparison_mode_override` and `roundtrip_psnr_by_ext` (present on `imgcodecs.imencode`): see §4.6 — compressed file bytes must NOT be directly byte-compared against upstream libjpeg/libpng streams; compare round-trip decode instead.

### 2.2 Matrix depth codes and dtype classes

Depth codes from `modules/core/include/opencv2/core/hal/interface.h:73-80` (matrix depth = `typ & 7`):

| Depth code | String key | Class | C++ type constant | Value |
| --- | --- | --- | --- | --- |
| `0` | `8u` | `int` | `CV_8U` | 0 |
| `1` | `8s` | `int` | `CV_8S` | 1 |
| `2` | `16u` | `int` | `CV_16U` | 2 |
| `3` | `16s` | `int` | `CV_16S` | 3 |
| `4` | `32s` | `int` | `CV_32S` | 4 |
| `5` | `32f` | `float` | `CV_32F` | 5 |
| `6` | `64f` | `float` | `CV_64F` | 6 |
| `7` | `16f` | `float` | `CV_16F` | 7 |

(`int` class is strictly `{8u, 8s, 16u, 16s, 32s}`; `float` class is `{32f, 64f, 16f}`.)

**Which depth selects `by_dtype`?**
- For each output matrix in `n_outs`: select by **that output matrix's own depth** (`typ & 7`). This handles ops whose input and output depths differ (`convertTo`, `Sobel`, `filter2D`, `reduce`, `distanceTransformWithLabels`, `connectedComponentsWithStats`) cleanly. For `cvtColor` (where input and output depths are equal — `CvtHelper` always creates `CV_MAKETYPE(depth, dcn)` at `modules/imgproc/src/color.simd_helpers.hpp:112`), input depth == output depth.
- For `n_scalars` (all `f64`): use `entry.scalars` when present; otherwise query `by_dtype` with the input matrix's depth (defaulting to `"float"` if the inputs are integer). For `n_ints`: compare exact integers.

---

## 3. Tolerance Metric Types and Reference Lookup Code

### 3.1 Exact formulas and fields

Let `a` be BloodCV values and `b` oracle OpenCV values (after converting to Python `float` or `int` per element; for `cv.Mat` raw bytes unpack typed values first — never run float comparisons on raw bytes).

| `type` | Formula / rule | Required fields | Optional fields | Upstream/test correspondence |
| --- | --- | --- | --- | --- |
| `exact` | Integers: byte-identical. Floats: element-wise numeric equality with `NaN == NaN` and `+0.0 == -0.0` treated equal, unless `"exact_bits": true` (then raw IEEE bit comparison). | none | `exact_bits` (bool, default `false`) | Upstream `getMaxErr = 0` / `EXPECT_MAT_NEAR(..., 0)` / `NORM_INF == 0` tests. |
| `abs` | For every element: `abs(a - b) <= atol` | `atol` | — | Upstream `EXPECT_NEAR` with absolute tolerance (e.g. ArUco corner `1.f` at `modules/objdetect/test/test_arucodetection.cpp:1154`). NaN==NaN; +/-inf must match sign and value. |
| `abs_rel` | For every element: `abs(a - b) <= atol + rtol * abs(b)` | `atol`, `rtol` | — | Exactly equals upstream `cmpEps(..., element_wise_relative_error=true)` float rule when `atol == rtol == eps`, since `eps*(abs(b)+1) == eps + eps*abs(b)`. NaN==NaN; infinities must match sign and be identical. |
| `linf` | `max_element(abs(a - b)) <= atol` | `atol` | — | Matches upstream `cvtest::norm(a, b, NORM_INF) <= eps` checks (e.g. `solvePnP` R/t `NORM_INF <= 1e-3` at `modules/calib3d/test/test_solvepnp_ransac.cpp:866-867`). |
| `l2_rel` | `sqrt(sum((a-b)^2)) <= atol * max(sqrt(sum(b^2)), floor)` | `atol` | `floor` (default `0.0`) | Upstream `NORM_L2 | NORM_RELATIVE` checks (in `cvtest::norm` relative division is `result / (norm(src2, normType) + DBL_EPSILON)` at `modules/ts/src/ts_func.cpp:1438`, so `floor` ~`DBL_EPSILON` for exact replica). Used for HOG (2e-3, 8e-3 at `modules/objdetect/test/test_cascadeandhog.cpp:1143-1145,1293-1297`) and KAZE (0.03). |
| `psnr_db` | Compute `psnr = cvtest::PSNR(a, b)` and compare with `comparison` (`">="` or `">"`) against `min_db`. | `min_db` | `comparison` (default `">="`) | `cvtest::PSNR` is defined only for `CV_8U` inputs (`CV_Assert(_src1.depth() == CV_8U)` at `modules/ts/src/ts_func.cpp:1443`) and computes `20*log10(255.0 / (sqrt(L2SQR/(total*channels)) + DBL_EPSILON))` at `:1444-1445`. Entries sourced from `EXPECT_GT(psnr, th)` use `comparison: ">"` (strict); `EXPECT_GE` use `">="`. |
| `max_diff` | `max_element(abs(a - b)) <= max_diff` | `max_diff` (int) | — | Integer pixel diff budgets from `cmpEps` on integer mats (`ilevel = cvFloor(eps)` at `modules/ts/src/ts_func.cpp:2023`) and `MatComparator(max_diff, ...)` calls (e.g. `test_png.cpp:289-294`). Also works for integer-valued float pixel outputs. |

Extra optional flag on tolerance objects:
- `ref_linf_scale: true` (used on `core.mulSpectrums` 32F/64F): threshold per element becomes `atol * max(||b||_inf, 1.0) + rtol * |b|` — replicating upstream `cmpEps` when `element_wise_relative_error = false` (`maxval = max(cvtest::norm(refarr, NORM_INF), 1.)` at `modules/ts/src/ts_func.cpp:2035-2038` and `threshold = ... : maxval` at `:2091-2092`).
- `justification` inside a tolerance object is a human string and ignored by comparison logic.

### 3.2 Exact rules for special float values

Across all metrics (except bitwise byte mode with `exact_bits: true`):
- Two NaNs match (`math.isnan(a) and math.isnan(b)`). NaN never matches a non-NaN. Upstream `cmpEps` itself treats NaN/Inf as invalid test/reference data (`CMP_EPS_INVALID_TEST_DATA -2` / `CMP_EPS_INVALID_REF_DATA -3` at `modules/ts/src/ts_func.cpp:1998-1999,2071-2112`) — our harness treats matching finite values strictly and matching non-finite values per above.
- `+inf` matches only `+inf`, `-inf` matches only `-inf`.
- Signed zero (`+0.0` vs `-0.0`) is equal under `abs`, `abs_rel`, `linf`, `l2_rel`, `max_diff` and default `exact`; under `exact_bits: true` raw bytes must match.

### 3.3 Reference lookup implementation (tested against `docs/tolerances.json`)

The snippet below is pure Python stdlib and implements the exact lookup precedence in `conventions.lookup_order` (also mirrored in `conventions`). It returns `(kind, spec)` where `kind` is `"status"`, `"roundtrip"`, or `"metric"` (with `spec` the tolerance object to apply).

```python
import json, math

DATA = json.load(open("docs/tolerances.json"))
DEPTH_TO_KEY = {0: "8u", 1: "8s", 2: "16u", 3: "16s", 4: "32s", 5: "32f", 6: "64f", 7: "16f"}
INT_DEPTHS = {0, 1, 2, 3, 4}  # CV_8U, CV_8S, CV_16U, CV_16S, CV_32S

def is_tol_obj(d):
    return isinstance(d, dict) and "type" in d

def from_by_dtype(bd, depth_code):
    if not bd:
        return None
    dkey = DEPTH_TO_KEY.get(depth_code, "float")
    cls = "int" if depth_code in INT_DEPTHS else "float"
    for k in (dkey, cls, "default"):
        if k in bd and is_tol_obj(bd[k]):
            return bd[k]
    return None

def find_tolerance(op_name, out_typ=None, params=None, param_names=None,
                   for_scalars=False, input_depth_code=None):
    """Return ('metric', tol_obj) for successful outputs, or ('roundtrip', entry).
    Must ONLY be called after status comparison has passed (both sides status == 0).
    For scalar-only checks pass for_scalars=True. For n_ints compare exact separately.
    """
    ops = DATA["ops"]
    entry = ops.get(op_name) or ops.get(DATA["aliases"].get(op_name))

    # 1. Special comparison mode override (imgcodecs.imencode compressed formats)
    if entry and entry.get("comparison_mode_override") == "roundtrip_decode_then_compare":
        return ("roundtrip", entry)

    # 2. Op-level param override -> tolerance object or by_dtype dict
    if entry and params is not None and param_names and "by_param" in entry:
        bp = entry["by_param"]
        if bp["param"] in param_names:
            pv = params[param_names.index(bp["param"])]
            vals = bp["values"]
            cand_keys = [str(pv)]
            if isinstance(pv, (int, float)) and not isinstance(pv, bool) and float(pv).is_integer():
                cand_keys.extend([str(int(pv)), f"{float(pv):.1f}"])
            hit = next((vals[k] for k in cand_keys if k in vals), None)
            if hit is not None:
                if is_tol_obj(hit):
                    return ("metric", hit)
                r = from_by_dtype(hit, out_typ if out_typ is not None else (input_depth_code or 5))
                if r is not None:
                    return ("metric", r)

    # 3. Scalar returns (n_scalars)
    if for_scalars:
        if entry and "scalars" in entry:
            return ("metric", entry["scalars"])
        d = input_depth_code if input_depth_code is not None else 5
        r = entry and from_by_dtype(entry.get("by_dtype"), d)
        if r is not None:
            return ("metric", r)
        return ("metric", DATA["default"])

    # 4. Matrix output: select by OUTPUT matrix depth
    depth_code = (out_typ & 7) if out_typ is not None else (input_depth_code if input_depth_code is not None else 5)
    is_int = depth_code in INT_DEPTHS

    if entry:
        r = from_by_dtype(entry.get("by_dtype"), depth_code)
        if r is not None:
            return ("metric", r)
        if is_tol_obj(entry):
            return ("metric", entry)

    mod_name = op_name.split(".", 1)[0]
    mod = DATA["modules"].get(mod_name)
    if mod:
        r = from_by_dtype(mod.get("by_dtype"), depth_code)
        if r is not None:
            return ("metric", r)
        if is_tol_obj(mod):
            return ("metric", mod)

    return ("metric", DATA["int_default"] if is_int else DATA["default"])
```

How to get `param_names` for positional wire params: `oracle/op_specs.json` `["ops"][op_name]["params"]` is an ordered list of `{"name": ..., "kind": ..., "default": ...}` — `[p["name"] for p in entry["params"]]`. When wire frames omit trailing default params, fill defaults from `op_specs` so `params` and `param_names` stay aligned.

Comparison function behavior for `psnr_db` on identical matrices: when `a == b` elementwise, MSE is `0.0`, `diff = sqrt(0.0 / N) = 0.0`, and `cvtest::PSNR` returns `20*log10(255/(DBL_EPSILON))` ≈ `255.8` dB (`modules/ts/src/ts_func.cpp:1444-1445` — note it adds `DBL_EPSILON` to `diff` before `255/diff`, not `DBL_EPSILON` to MSE — port the exact formula `diff = sqrt(L2SQR / (total*channels))` then `20*math.log10(255.0/(diff + 2.220446049250313e-16))` so finite PSNR value is identical).

---

## 4. Byte-Exact vs Toleranced Operations (Evidence from Code and Upstream Tests)

### 4.1 Crucial distinction: OpenCV-binary parity vs upstream mathematical-reference tests

Many upstream OpenCV tests compare OpenCV's optimized output against an **independent naive mathematical formula reference** written in double precision (e.g. `refop` in `test_arithm.cpp`, `CV_ColorLabTest::convert_row_...`, `CV_ResizeTest::prepare_to_validation`). Those tests therefore allow tolerances like `max_diff` 37 for Lab on 8U or `16` for resize on 8U **even though OpenCV's own 8U path is deterministic integer/fixed-point math**.

BloodCV's differential harness compares BloodCV directly against the **same OpenCV 4.14.0 binary**. Therefore:
- Where OpenCV's own kernel is integer/fixed-point or a pure permutation, BloodCV should target **`exact`** (byte-exact parity is achievable by porting OpenCV's exact tables, shifts, and rounding order). Upstream's looser `get_success_error_level` numbers are recorded as `upstream_test_tolerance` or in tables below for reference, not used to justify sloppy float shortcuts.
- Where OpenCV's own kernel genuinely accumulates in float/double with SIMD blocking/FMA, polynomial approximations, or iterative solvers, byte-exact parity is either impossible across different arithmetic order or requires exact instruction-order port — so we use explicit tolerances justified by upstream tests and OpenCV implementation structure.

### 4.2 Core (`cv`) — exact vs float

#### Integer-exact / permutation-exact operations (target `exact` on integer outputs)

| Operation family | OpenCV implementation evidence (`path:line`) | Upstream test evidence (`path:line` and eps) |
| --- | --- | --- |
| `transpose`, `flip`, `rotate`, `repeat`, `copyTo`, `setTo` (integer scalar), `setIdentity` (integer scalar), `merge`, `split`, `extractChannel`, `insertChannel`, `mixChannels`, `hconcat`, `vconcat`, `LUT`, `copyMakeBorder` | Pure element movement or scalar `saturate_cast` -> byte-identical | `CopyOp`/`SetOp`/`FlipOp`/`RotateOp`/`TransposeOp`/`SetIdentityOp` `getMaxErr = 0` at `modules/core/test/test_arithm.cpp:512,534,952,1008,1030,1051` |
| `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `compare`, `inRange` | Integer bitwise SIMD (`modules/core/src/arithm.cpp:364-390`); on float OpenCV bit-twiddles IEEE bits | `LogicOp`/`LogicSOp`/`CmpOp`/`CmpSOp`/`InRangeOp`/`InRangeSOp` `getMaxErr = 0` at `test_arithm.cpp:331,364,460,489,693,731` |
| `min`, `max`, `minScalar`, `maxScalar` | Element selection `a < b ? a : b` -> exact values (replicate NaN tie direction) | `MinOp`/`MaxOp`/`MinSOp`/`MaxSOp` `getMaxErr = 0` at `test_arithm.cpp:382,399,416,433` |
| `minMaxLoc`, `minMaxIdx`, `countNonZero`, `findNonZero` | Existing element values and first-scan positions | `MinMaxLocOp::getMaxErr = 0` (`test_arithm.cpp:1500`), `CountNonZeroOp::getMaxErr = 0` (`:1362`) |
| `add`, `subtract`, `absdiff`, `addScalar`, `subtractScalar`, `absMat` on **integer** depths | Saturating integer add/sub (`c_add`/`c_sub`/`c_absdiff` in `modules/core/src/arithm.simd.hpp:110-178`, tables `getAddTab`/`getSubTab` at `modules/core/src/arithm.cpp:918,1000`) | `BaseElemWiseOp::getMaxErr` allows int 1 (`test_arithm.cpp:48`) only because `refop` computes in double |
| `multiply` on **integer** depths at `scale == 1` | `mul_loop` branch `\|fscalar - 1.0f\| <= FLT_EPSILON` -> `bin_loop<op_mul>` integer `saturate_cast<T>(a*b)` (`modules/core/src/arithm.simd.hpp:1432-1448,1486-1488`) | `test_arithm.cpp:48,196` upstream int max_diff 1 |
| Integer `multiply` at `scale != 1` and `divide` on integer | OpenCV converts scale to **float** `fscalar = (float)*scalar` (`arithm.simd.hpp:1483,1652`) and computes f32 `saturate_cast<T>((fscalar*a)/b)` (`c_div` at `:205-213`, `op_div_scale` at `:1598-1613`). **Division by zero on integer inputs returns literal `0`** (`denom != (T1)0 ? c_div(...) : (T1)0` at `:1608`), NOT `-202`! Exact achievable by matching exact f32 order; default JSON keeps `max_diff` 1 on `divide` int and exact on `multiply` int | `DivOp`/`MulOp` `getMaxErr` int 1 / 32F 1e-5 / 64F 1e-12 (`test_arithm.cpp:48,240`) |
| `pow` with integer non-negative `power` on integer inputs (incl. `0`->1, `1`->copy, `2`->`multiply`) | Special cases at `modules/core/src/mathfuncs.cpp:1018-1033`, `ipowTab` at `:1042-1046` | `Core_PowTest::get_success_error_level` returns **0** for `power == cvRound(power) && power >= 0` (`modules/core/test/test_math.cpp:131-139`); default JSON uses `exact` via `by_param` for `0.0`/`1.0` and `max_diff` 1 for general int `pow` (conservative with other int powers) |
| `sqrt` on `CV_32F` / `CV_64F` | `cv.sqrt` -> `cv.pow(a, 0.5)` (`mathfuncs.cpp:1158-1162`) -> `|power|-0.5 < DBL_EPSILON` branch (`:1054-1058`) -> `hal::sqrt32f`/`sqrt64f` using hardware `v_sqrt` (`modules/core/src/mathfuncs_core.simd.hpp:538-552`) -> **byte-exact IEEE sqrt** | Oracle marks `core.sqrt` `"float"`; our JSON marks `32f`/`64f` `exact` (tightening — also easily passes any float tolerance) |
| Layout/transpose/flip/rotate/add on float (single ops) | Single IEEE element ops (`a+b`, permutation) -> exact value match (modulo NaN payload / signed zero handled by `exact` rules) | `TransposeOp`/`FlipOp`/`RotateOp` `getMaxErr = 0` (`test_arithm.cpp:952,1008,1030`) |
| `randu`, `randShuffle` (all types) | Multiply-with-carry RNG + exact `fill`/`randShuffle_` loops — full spec in **§7** | Oracle `op_specs` mode `"exact"`; `modules/core/test/test_rand.cpp` statistical tests also cited below |

#### Core float / accumulation / solver operations (toleranced, with upstream citations)

`BaseElemWiseOp::getMaxErr` default is `depth < CV_32F ? 1 : depth == CV_32F ? 1e-5 : 1e-12` (`modules/core/test/test_arithm.cpp:48`), applied via `MatComparator(maxErr, context)` -> `cmpEps(..., element_wise_relative_error=true)` (`modules/ts/src/ts_func.cpp:3031`) which means `max_diff <= 1` on integer arrays and `|a-b| <= eps*(|b|+1)` (`abs_rel(atol=eps, rtol=eps)`) on float arrays.

| Op | BloodCV `tolerances.json` (`by_dtype` / `scalars`) | Upstream test tolerance & citation (`modules/core/test/...` unless noted) | Implementation reason |
| --- | --- | --- | --- |
| `addWeighted` | `int`: `max_diff` 1; `float`/`32f`: `abs_rel` `1e-4`; `64f`: `abs_rel` `1e-12` | `AddWeightedOp` `getMaxErr`: int 1, 32F `1e-4`, 64F `1e-12` (`test_arithm.cpp:188`) | SIMD `v_fma(a, alpha, v_fma(b, beta, gamma))` in f32 (`modules/core/src/arithm.simd.hpp:1732-1735`) vs scalar double `c_add` |
| `scaleAdd` | `int`: `max_diff` 1; `float`: `abs_rel` `3e-5`; `64f`: `abs_rel` `1e-12` | `ScaleAddOp` `getMaxErr`: int 1, 32F `3e-5`, 64F `1e-12` (`test_arithm.cpp:173`) | `op_add_scale` SIMD f32 FMA vs scalar double alpha |
| `multiply` (float) | `float`: `abs_rel` `1e-6`; `64f`: `1e-12` | `MulOp` base `1e-5`/`1e-12` (`test_arithm.cpp:48,196`) | Single float multiply; tighter than upstream |
| `divide` | `int`: `max_diff` 1; `float`: `abs_rel` `1e-5`; `64f`: `1e-12` | `DivOp` base `1`/`1e-5`/`1e-12` (`test_arithm.cpp:48,240`) | f32 working scale on integer paths; `scale=1` float path `op_div_f` (`arithm.simd.hpp:1582-1588`) is plain IEEE `/` |
| `convertTo` (scaled) | by **output** depth: `int` `max_diff` 2, `32f`/`float` `abs_rel` `1e-3`, `64f` `1e-12` | `ConvertScaleOp` `getMaxErr`: `ddepth <= CV_32S ? 2 : ddepth < CV_64F ? 1e-3 : 1e-12` (`test_arithm.cpp:755`) | `noScale` case is exact `copyTo` (`modules/core/src/convert.dispatch.cpp:269-272`); scaled SIMD uses `float va, vb` and `v_fma` (`modules/core/src/convert_scale.simd.hpp:45-48,85-95`) |
| `convertScaleAbs` | `int`: `max_diff` 1; `float`: `abs_rel` `1e-5` | `ConvertScaleAbsOp::getMaxErr = 1` (`test_arithm.cpp:845`) | SIMD f32 `v_fma` + `v_abs` |
| `sum` / `mean` / `meanStdDev` / `norm` (`n_scalars` via `scalars`) | `sum` `scalars`: `abs_rel` `1e-5`; `mean` `scalars`: `1e-5`; `meanStdDev` `scalars`: `abs_rel(1e-6, 1e-5)`; `norm`/`normDiff` `scalars`: `abs_rel(1e-9, 1e-6)` | `MeanOp` `1e-5` (`test_arithm.cpp:1306`), `SumOp` `1e-5` (`:1329`), `MeanStdDevOp` `3e-7 * max(sqmeanRef)` (`:1402-1410`), `NormOp` `1e-6` (`:1452`) | Sum/norm accumulators use double or SIMD-block partial sums -> non-associative float rounding |
| `normalize`, `reduce` (float `rtype`), `mulTransposed` | `normalize` int `max_diff` 1 / `32f` `1e-5` / `64f` `1e-10`; `reduce` int `exact` (default `dtype=2` CV_32S) / `float` `1e-5` / `64f` `1e-12` | `ArrayTest` default `FLT_EPSILON*100` (32F), `DBL_EPSILON*5000` (64F) (`modules/ts/src/ts_arrtest.cpp:268-272`) and `NormOp` `1e-6` (`test_arithm.cpp:1452`) | Reduction order and normalization scaling |
| `gemm` / `mulTransposed` | `32f` (and `CV_32FC2` via depth 5): `abs_rel` `5e-5`; `64f` (`CV_64FC2` depth 6): `abs_rel` `5e-10`; integer `gemm` inputs -> `status == -215` | `Core_GEMMTest` -> `Core_MatrixTest::get_success_error_level`: input 32F `5e-5`, 64F `5e-10` vs base (`modules/core/test/test_math.cpp:429-435,615-630`) | OpenCV supports only `CV_32FC1, CV_64FC1, CV_32FC2, CV_64FC2` (`modules/core/src/matmul.dispatch.cpp:356` — flags `GEMM_1_T=1, GEMM_2_T=2, GEMM_3_T=4` in `base.hpp:220-222`, `GEMM_3_T` transposes C!). 32F `GEMMSingleMul` accumulates in `double` (`matmul.simd.hpp:225,1140-1148`) while blocked SIMD kernels use FMA float blocks |
| `determinant` | matrix entry float `1e-5`; `scalars` `abs_rel(atol=1e-5, rtol=1e-2)` (use `1e-5` rtol on 64F inputs per `by_input_scalars_note`) | `Core_DetTest` `1e-2` (32F) / `1e-5` (64F) (`test_math.cpp:1440-1443`) | LU elimination float/double pivots |
| `trace` | `scalars` `abs_rel(1e-5, 5e-5)` | `Core_MatrixTest` family (`test_math.cpp:429-435`) | Diagonal accumulation |
| `invert` | `32f` `abs_rel` `1e-2`, `64f` `1e-6`; `scalars` (retval 0/1) `abs_rel(atol=1e-6, rtol=0)` | `Core_InvertTest` `1e-2` (32F) / `1e-6` (64F) (`test_math.cpp:1618-1621`) | LU / SVD / Cholesky (`DECOMP_*` values `0,1,2,3,4` verified at `modules/core/include/opencv2/core/base.hpp:135-145`) |
| `solve` | `32f` `abs_rel` `5e-2`, `64f` `1e-8`; `n_ints` exact | `Core_SolveTest` `5e-2` (32F) / `1e-8` (64F) (`test_math.cpp:1801-1804`) | **`oracle/op_specs.json` currently mislabels as `exact` for matrices — see §1.2.** Condition-number sensitive |
| `eigen` | eigenvalues via `float`/`32f`/`64f` `abs_rel` (`1e-5` base, `1e-4` 32f); `n_ints` exact; eigenvectors need residual or sign-aligned comparison (§4.1 note) | `test_eigen.cpp:423-431` checks `NORM_INF < eps` on eigenvalues and `norm(src*v - lambda*v, NORM_INF) < eps` residual on eigenvectors; PCA/eigen test `eigenEps = 1e-4` `NORM_L2|NORM_RELATIVE` (`test_mat.cpp:350-360`) | Jacobi eigen solver in `modules/core/src/lapack.cpp:1331` (`JacobiImpl_` at `:115`); eigenvector sign/degenerate subspace ambiguity |
| `SVD` (`core.SVD`) / SVD back-substitution | `32f` `abs_rel` `1e-3`, `64f` `1e-7` for reconstruction; singular values tighter | `Core_SVDTest` `max(input_precision, base)` with 32F `1e-5` / 64F `5e-11` (`test_math.cpp:1986-1992`); `Core_SVBkSbTest` `1e-3` (32F) / `1e-7` (64F) (`:2202-2205`) | `JacobiSVDImpl_` in `lapack.cpp:363`; U/Vt signs ambiguous |
| `PCACompute` | `abs_rel` `5e-3` (32F) / `5e-5` (64F) with sign alignment | `evalEps = 1e-5`, `evecEps = 5e-3` (`modules/core/test/test_mat.cpp:362-365`) | Eigenvectors up to sign; `modules/core/src/pca.cpp` |
| `dft` / `idft` | `32f` `abs_rel` `1.5e-4`, `64f` `abs_rel` `DBL_EPSILON*5000` (`1.1102230246251565e-12`) | `CxCore_DFTTest` explicit `1.5e-4` on CV_32F (`modules/core/test/test_dxt.cpp:688-699`) and `ArrayTest` base for 64F (`modules/ts/src/ts_arrtest.cpp:268-272`) | Mixed-radix FFT/DFT in `modules/core/src/dxt.cpp` (`dft_depth == CV_32F || CV_64F` assert at `:2082`) — **NOT KissFFT**; SIMD butterfly reassociation |
| `mulSpectrums` | `32f`/`64f` with `ref_linf_scale: true` and `atol=rtol` `8*1000*FLT_EPSILON` (`9.5367431640625e-4`) / `8*1000*DBL_EPSILON` (`1.7763568394002505e-12`) | `CxCore_MulSpectrumsTest` sets `element_wise_relative_error = false` and eps `= (FLT_EPSILON or DBL_EPSILON) * (8*1000)` (`modules/core/test/test_dxt.cpp:824-836`) | Threshold is `eps * max(||ref||_inf, 1.0)` (global L-inf relative, not per-element) |
| `exp` | `32f` `abs_rel` `1e-5`, `64f` `1e-12` | `ExpOp::getMaxErr` `1e-5`/`1e-12` (`test_arithm.cpp:1155`); also `Core_MathTest` `FLT_EPSILON*128`/`DBL_EPSILON*1024` (`test_math.cpp:49-52`) | OpenCV uses custom `exp32f`/`exp64f` table-polynomial kernels (`modules/core/src/mathfuncs.cpp:461,465`; `mathfuncs_core.simd.hpp:599`), not libm |
| `log` | `32f` `abs_rel` `1e-5`, `64f` `1e-12` | `LogOp::getMaxErr` `1e-5`/`1e-12` (`test_arithm.cpp:1186`) | Custom `log32f`/`log64f` kernels (`mathfuncs.cpp:472+`); `cv.log` is natural log |
| `pow` (general float / fractional) | `32f` `abs_rel` `FLT_EPSILON*128` (`1.52587890625e-5`), `64f` `DBL_EPSILON*1024*1.11` (`2.526967466004431e-13`); `int` `max_diff` 1 unless `power` 0/1 (`by_param` `exact`) | `Core_PowTest` at `test_math.cpp:131-140` and `Core_MathTest` at `:49-52` | Non-integer `pow` computes `exp(y*log(x))` (`mathfuncs.cpp:1095-1125`); `±0.5` uses `sqrt`/`invSqrt` (`:1051-1058`) |
| `cartToPolar` / `magnitude` / `phase` / `polarToCart` | `cartToPolar` `1e-3` (32F) / `1e-6` (64F); `magnitude` `1e-6`/`1e-12`; `phase` `1e-5`/`1e-12`; `polarToCart` `1e-5`/`1e-12` | `CartToPolarToCartOp::getMaxErr = 1e-3` (`test_arithm.cpp:1282`), `Core_MathTest` `FLT_EPSILON*128`/`DBL_EPSILON*1024` (`test_math.cpp:49-52`) | `hypot`/sqrt and `atan2`/`sin`/`cos` — Blood `std.f64.*` trig is 1-2 ULP (`blood:std/math.blood:21-24`), easily within these |
| `patchNaNs` | `32f`/`64f` `exact` | `ArrayTest` (`ts_arrtest.cpp:268-272`) | Only touches NaN lanes |

### 4.3 `imgproc.cvtColor` — integer tables vs float paths, exact codes, and upstream eps

Code citations (pinned OpenCV 4.14.0 file layout — note that in 4.14 several color files were renamed to `.dispatch.cpp` / `.simd.hpp`; **`color_hsv.cpp`, `color_rgb.cpp`, `color_yuv.cpp`, and `color.simd.hpp` do not exist under those old names** — actual files are `modules/imgproc/src/color.cpp`, `color.hpp`, `color.simd_helpers.hpp`, `color_rgb.dispatch.cpp`, `color_rgb.simd.hpp`, `color_hsv.dispatch.cpp`, `color_hsv.simd.hpp`, `color_yuv.dispatch.cpp`, `color_yuv.simd.hpp`, `color_lab.cpp`):

- Constants (`modules/imgproc/src/color.simd_helpers.hpp:11-26`):
  - `gray_shift = 15` (`:16`), `yuv_shift = 14` (`:17`), `xyz_shift = 12` (`:18`).
  - `R2Y = 4899, G2Y = 9617, B2Y = 1868` (Q14 values at `:20-22`).
  - `RY15 = 9798, GY15 = 19235, BY15 = 3735` (Q15 values at `:23-25`).
  - `CV_DESCALE(x, n)` macro = `(((x) + (1 << ((n)-1))) >> (n))` (`color.simd_helpers.hpp:5`).
- BGR/RGB <-> GRAY:
  - 8U: `RGB2Gray<uchar>` (`color_rgb.simd.hpp:723-820`) uses Q15 `RY15, GY15, BY15` and scalar tail `(uchar)CV_DESCALE(b*cb + g*cg + r*cr, shift)` (`:811-814`) -> **byte-exact** on 8U when replicating exact coefficients and rounding (upstream test itself expects eps 1 vs float reference: `CV_ColorGrayTest` at `modules/imgproc/test/test_color.cpp:455-458`).
  - 16U: `RGB2Gray<ushort>` (`color_rgb.simd.hpp:824+`) also uses Q15 integer coefficients -> **byte-exact**.
  - 32F: `RGB2Gray<float>` uses float coefficients (`:662-...`, `R2YF=0.299f, G2YF=0.587f, B2YF=0.114f` at `color.simd_helpers.hpp:11-13`) -> float path (`abs_rel` `1e-5` per upstream `test_color.cpp:458`; JSON uses `cvtColor` 32F `abs_rel` `1e-4` general and documents `1e-5` Gray target in notes — both pass).
- BGR/RGB <-> YCrCb and YUV: `RGB2YCrCb_i` uses Q14 coefficients `R2Y=4899, G2Y=9617, B2Y=1868, YCRI=11682, YCBI=9241` (`modules/imgproc/src/color_yuv.simd.hpp:68-69,223-235`, `shift = yuv_shift` at `:226`), with `ushort` specialization `RGB2YCrCb_i<ushort>` at `:264` -> integer fixed-point for 8U and 16U (`exact` target). `YCrCb2RGB_i` integer inverse table/scale path at `color_yuv.simd.hpp:728` (`uchar` specialization at `:775`, `ushort` at `:935`). 32F uses `RGB2YCrCb_f` / `YCrCb2RGB_f` (`:96`, `:600`) -> float tolerances.
- XYZ: `RGB2XYZ_i` Q12 (`color_lab.cpp:251-405`, `shift = xyz_shift` at `:292`, `CV_DESCALE(..., xyz_shift)` scalar at `:394-396`) and `XYZ2RGB_i` (`:653-808`) -> integer for 8U and 16U (`XYZ` CvtHelper supports `CV_8U, CV_16U, CV_32F` at `color_lab.cpp:4600,4609`). Upstream `CV_ColorXYZTest` against math ref allows `8U 2/8, 16U 64/128, 32F 1e-1` (`test_color.cpp:930-933`).
- HSV and HLS: **8U and 32F only** (`CvtHelper<..., Set<CV_8U, CV_32F>>` at `modules/imgproc/src/color_hsv.dispatch.cpp:178,186,195,204` and `color_lab.cpp:4562,4571` for HLS). 8U uses integer fixed-point division tables (`hsv_shift = 12` at `color_hsv.dispatch.cpp:108,122`, `sdiv_table`/`hdiv_table180`/`hdiv_table256` at `color_hsv.simd.hpp:75-77`, `RGB2HSV_b` integer `>> hsv_shift` at `:259-262`) -> `exact` target on 8U; `HSV2RGB_b` also integer table driven. 32F uses `RGB2HSV_f` (`color_hsv.simd.hpp:278`) -> `abs_rel` float tolerance.
- Lab / Luv: **8U and 32F only** (`CvtHelper` sets at `color_lab.cpp:4560-4586` — Lab, Luv `Set<CV_8U, CV_32F>`). 8U Lab uses fixed-point 3D LUTs and trilinear weights (`LAB_LUT_DIM`, `LabCbrtTab_b` ushort, `LABLUVLUTs16` int16 at `color_lab.cpp:961-996,1181-1290` with `TRILINEAR_BASE` weights) -> integer table arithmetic, byte-exact achievable by porting exact LUT construction (note LUT init uses `softfloat`/`softdouble` for reproducible IEEE rounding at `color_lab.cpp:1285-1335` — SoftFloat BSD-3 license applies if ported, see `docs/UPSTREAM_LICENSE_AUDIT.md` §2.2 and Ruzon/Rubner notice at `color_lab.cpp:5-9` in `licenses/LICENSE.color-lab-notice.txt`). 32F Lab uses cubic spline interpolation over gamma/cbrt tables (`splineBuild`/`splineInterpolate` with `softfloat` at `color_lab.cpp:20-66`) -> `abs_rel` `1e-4` default (`by_dtype` 32F) in `tolerances.json` (well within upstream 32F `1e-3` non-sRGB or `0.4/0.0055` sRGB tolerances? Note sRGB 32F forward upstream cap is `0.4` and inverse `0.0055` at `test_color.cpp:1067-1072` — our `1e-4` is tighter than upstream but easily met by porting exact softfloat spline; if porting approximate spline in native Blood f32 instead of SoftFloat bit-identical arithmetic, relax 32F Lab via `color_family_upstream_refs` values).
- Depth/channel error codes (`CvtHelper` in `modules/imgproc/src/color.simd_helpers.hpp:83-133`, **not** the commented-out one in `color.hpp`):
  - `CV_Assert(!_src.empty())` at `color.simd_helpers.hpp:89` -> `-215` (`StsAssert`).
  - `CV_CheckChannels(scn, ...)` and `CV_CheckChannels(dcn, ...)` at `:91-92` -> `BadNumChannels = -15` (2-arg `check_failed_MatChannels` at `modules/core/src/check.cpp:158-166`).
  - `CV_CheckDepth(depth, VDepth::contains(depth), "Unsupported depth of input image")` at `:93` -> **`StsError = -2`** (`check_failed_MatDepth` 2-arg at `check.cpp:138-147` — NOT `-210`!).
  - Odd sizes on subsampled YUV two-plane formats (`TO_YUV`/`FROM_YUV` etc.): `CV_Assert(sz.width % 2 == 0 ...)` at `color.simd_helpers.hpp:99,104,110` -> `-215`.

Upstream color test error levels (all via `ArrayTest` `cmpEps` `element_wise_relative_error=true`, i.e. `max_diff=floor(eps)` on integer and `abs_rel(atol=rtol=eps)` on float — these are looser than our `by_dtype` targets for integer paths):

| Conversion family | 8U upstream | 16U upstream | 32F upstream | Citation (`modules/imgproc/test/test_color.cpp`) |
| --- | --- | --- | --- | --- |
| Gray (`BGR2GRAY=6`, `RGB2GRAY=7` at `imgproc.hpp:561-562`) | `max_diff` 1 | `max_diff` 2 | `abs_rel` `1e-5` | `test_color.cpp:455-458` |
| YCrCb / YUV (`BGR2YCrCb=36` at `imgproc.hpp:599`) | `max_diff` 2 | `max_diff` 32 | `abs_rel` `1e-3` | `test_color.cpp:515-518` |
| HSV (`BGR2HSV=40` at `imgproc.hpp:604`, 8U/32F only) | forward `4`, inverse `16` | (not supported by code) | `abs_rel` `1e-3` | `test_color.cpp:622-625` |
| HLS (8U/32F only) | forward `4`, inverse `16` | (not supported) | `abs_rel` `1e-4` | `test_color.cpp:747-750` |
| XYZ (8U/16U/32F) | forward `2`, inverse `8` | forward `64`, inverse `128` | `abs_rel` `1e-1` (vs float XYZ ref) | `test_color.cpp:930-933` |
| Lab (`BGR2Lab=44` at `imgproc.hpp:607`, 8U/32F only) | non-sRGB `8`, sRGB `37` (upstream tests Lab roundtrip and sRGB variants) | disabled in upstream test | sRGB forward `0.4` / inverse `0.0055`, non-sRGB `1e-3` | `test_color.cpp:1067-1072` |
| Luv (8U/32F only) | non-sRGB `8`, sRGB `37` | disabled in upstream test | `abs_rel` `5e-2` | `test_color.cpp:1246-1251` |
| Channel swap (`BGR2RGB=4` / `RGB2BGR=4` at `imgproc.hpp:555-556`; `BGRA2RGBA=5` / `RGBA2BGRA=5` at `:558-559`) | `0` (exact) | `0` (exact) | `0` (exact) | `test_color.cpp:1479-1482` |
| Bayer demosaic | `max_diff` 1 | — | — | `test_color.cpp:1710-1712` |
| RGB<->YUV 32F specific equality tests / gray roundtrip checks | — | — | `NORM_INF <= 1e-5` / `NORM_INF == 0` exact on specific paths | `test_color.cpp:1835,1877` |

### 4.4 `imgproc.resize` and `remap`/`warp*` — fixed-point surprises and exact formulas

Constants:
- `INTER_RESIZE_COEF_BITS = 11` and `INTER_RESIZE_COEF_SCALE = 1 << 11 = 2048` at `modules/imgproc/src/resize.cpp:961-962`.
- Interpolation enum values: `INTER_NEAREST = 0`, `INTER_LINEAR = 1` (`modules/imgproc/include/opencv2/imgproc.hpp:251-253`), `INTER_CUBIC = 2` (`:255`), `INTER_AREA = 3` (`:259`), `INTER_LANCZOS4 = 4` (`imgproc.hpp:261`), `INTER_LINEAR_EXACT = 5` (`imgproc.hpp:263`), `INTER_NEAREST_EXACT = 6` (`imgproc.hpp:266`). Use header range `imgproc.hpp:251-268` as citation.
- Fixed-point weight quantization (`fixpt` branch in `resizeGeneric_`): `ialpha[...] = saturate_cast<short>(cbuf[k]*INTER_RESIZE_COEF_SCALE)` (`resize.cpp:3950-3953`) and `ibeta` likewise (`:3974-3977`) — **ties-to-even `cvRound`** via `saturate_cast<short>` (not truncation!).
- `FixedPtCast<ST, DT, bits>` definition (`resize.cpp:1013-1018`): `(val + DELTA) >> SHIFT` with `DELTA = 1 << (bits-1)` and `saturate_cast<DT>` -> for 8U V-pass nominal `bits = 22`.

Per-mode exactness and tolerances (`tolerances.json` encodes `by_param` on `interpolation`):

| Mode (`interpolation` value) | 8U BloodCV target | 16U BloodCV target | 32F/64F target | Exact kernel / OpenCV evidence |
| --- | --- | --- | --- | --- |
| `INTER_NEAREST` (`0`) | `exact` | `exact` | `exact` | `resizeNN` computes `int sx = cvFloor(x*ifx)` and clamps to `ssize.width-1` (`resize.cpp:1122-1136`, `x_ofs` byte offsets). Pure index copy -> byte-exact all depths |
| `INTER_LINEAR` (`1`) | **`exact`** (with exact V formula below) | `max_diff` 2 (`MD(2)`) | `abs_rel` `1e-4` (`32f`), `1e-10` (`64f`) | 8U `linear_tab` = `HResizeLinear<uchar, int, short, 2048>` + `VResizeLinear<uchar, int, short, FixedPtCast<...,22>, VResizeLinearVec_32s8u>` (`resize.cpp:3655-3664`). **V-pass specialization overrides FixedPtCast** (`resize.cpp:1964-1992`): `dst[x] = uchar((((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2) >> 2)`. SIMD `VResizeLinearVec_32s8u` (`:1311-1330`) computes identical math via `v_shr<4>` -> pack i16 -> `v_mul_hi` (`>>16`) -> add -> `v_rshr_pack_u<2>`. **Empirical check against reference oracle on this host:** random 64x64 8U -> 43x47 gave **0/2021 mismatches** with this exact formula and **240/2021 mismatches** with naive `FixedPtCast` `(b0*H0+b1*H1+(1<<21))>>22`; constant 255 -> 255. 16U/16S linear uses `HResizeLinear<ushort, float, float, 1>` and `VResizeLinear<..., Cast<float, ushort>>` (`linear_tab` `:3666-3675`) — **16U INTER_LINEAR is float, not integer Q11!** |
| `INTER_CUBIC` (`2`) | `exact` target via `FixedPtCast` V (0 mismatches on empirical 2021-px check; `max_diff` 1 fallback documented in notes) | `max_diff` 2 (`MD(2)`) | `abs_rel` `1e-4` / `1e-10` | `interpolateCubic` `const float A = -0.75f;` (`resize.cpp:965-972`). `cubic_tab[0]` = `HResizeCubic<uchar, int, short>` (`:1992-2040` — 4-tap int H sums with cubic border handling at `:2006-2018`) + `VResizeCubic` with `FixedPtCast<...,22>` and SIMD `VResizeCubicVec_32s8u` (`:3689-3695`, scalar `castOp(S0*b0+...)` at `:2064`, SIMD `v_round` float FMA Horner at `:1410-1432`). 16U uses float weights (`HResizeCubic<ushort, float, float>` at `:3697-3705`) |
| `INTER_AREA` (`3`) | `exact` target on integer-ratio fast path and exact-loop port (fallback `max_diff` 1 documented in `by_param_notes` for fractional float accum) | `max_diff` 2 | `abs_rel` `1e-4` / `1e-10` | Integer-ratio `areafast_tab[0]` = `resizeAreaFast_<uchar, int>` (`resize.cpp:3741-3744`): `float scale = 1.f/area` (`:2993`), exact `int sum` (`:3015-3024`), `D[dx] = saturate_cast<T>(sum * scale)` (`:3026` — float multiply then `cvRound` ties-to-even). Fractional downscale `area_tab[0]` = `resizeArea_<uchar, float>` (`:3754-3759`) uses float accumulators (`DecimateAlpha` weights at `:3808-3820`). Only active for downscale `scale_x >= 1 && scale_y >= 1`; upscale emulated via `area_mode` bilinear weights (`:3896-3903`). Upstream `Imgproc_resize_area` regressions assert `NORM_INF == 0` (`test_imgwarp.cpp:1141`, cases at `:1241,1278,1297`) |
| `INTER_LANCZOS4` (`4`) | `exact` | `max_diff` 2 (`MD(2)`) | `abs_rel` `1e-4` / `1e-10` | 8-tap `interpolateLanczos4` (`resize.cpp:973-1003`, `s45`, 8-entry `cs` table, `fabs(y0_) >= 1e-6f` special else `1e30f`, normalized by `sum`) quantized to Q11 short; `lanczos4_tab[0]` uses `HResizeLanczos4<uchar, int, short>` and **`VResizeNoVec`** scalar V (`resize.cpp:3717-3724`) with `FixedPtCast<...,22>` -> pure integer exact V on 8U |
| `INTER_LINEAR_EXACT` (`5`) | `exact` | `exact` (int depths) | **throws `StsAssert` `-215`** on `32f`/`64f` (`by_param` value `both_ex` is unreachable because status check happens first!) | `linear_exact_tab` entries only for `8U, 8S, 16U, 16S, 32S` and `0` for floats (`resize.cpp:3760-3767`); `CV_Assert(func != 0)` at `resize.cpp:3788-3791` -> `-215`. Uses `softdouble` `interpolationLinear` (`:789-815`) and `ufixedpoint16` (`fixedShift = 8` at `fixedpoint.inl.hpp:333` for uint8, `resize.cpp:72`). 2x integer downscale (`iscale_x == iscale_y == 2` and `cn != 2`) redirects to `INTER_AREA` (`resize.cpp:3780-3787`). Upstream spec `test_resize_bitexact.cpp` uses Q8 weights (`fixedShiftU8 = 8` at `:11`) and `saturate_cast<T>((val + (1<<15)) >> 16)` (`:14-20,137-145`) and asserts **`NORM_L1 == 0`** (`:150`) across 30 test modes |
| `INTER_NEAREST_EXACT` (`6`) | `exact` | `exact` | `exact` | `resizeNN_bitexact` (`resize.cpp:1174-1290`, called at `:3805-3808`); upstream compares against non-exact nearest on integer 2x and expects `NORM_INF == 0` (`test_resize_bitexact.cpp:170-183`) |

Upstream legacy `CV_ResizeTest` tolerances (against its own reference formula, **NOT** to be used as BloodCV-vs-OpenCV parity budgets): `depth == CV_8U ? 16 : depth == CV_16U ? 1024 : 1e-1` (`modules/imgproc/test/test_imgwarp.cpp:267-271`).

`remap`, `warpAffine`, `warpPerspective`:
- Fixed-point remap tables: `BilinearTab_i` (Q15 short) and `BicubicTab_i`/`Lanczos4Tab_i` (`modules/imgproc/src/imgwarp.cpp:75-87`). `INTER_BITS = 5`, `INTER_TAB_SIZE = 32` (`modules/imgproc/include/opencv2/imgproc.hpp:292-294`). `INTER_REMAP_COEF_BITS = 15`, `INTER_REMAP_COEF_SCALE = 32768` (`imgwarp.cpp:70-71`), coefficients `saturate_cast<short>(v * 32768)` with `isum` adjusted to **exactly** `32768` (`imgwarp.cpp:176-211` — residual diff added/subtracted to interior min/max tap). Fixed-point map tables (`NNDeltaTab_i[1024][2]` for nearest and `BilinearTab_i[1024][2][2]` etc. at `modules/imgproc/src/imgwarp.cpp:73-79`, computed from `INTER_TAB_SIZE2` phase bins): constants at `modules/imgproc/include/opencv2/imgproc.hpp:292-295` are `INTER_BITS = 5`, `INTER_BITS2 = INTER_BITS * 2 = 10`, `INTER_TAB_SIZE = 1 << INTER_BITS = 32` (1D phase bins), and `INTER_TAB_SIZE2 = INTER_TAB_SIZE * INTER_TAB_SIZE = 1024` (2D phase-pair bins). For preconverted `CV_16SC2` + `CV_16UC1` maps from `convertMaps` (`modules/imgproc/src/imgwarp.cpp:1861`), nearest lookup masks the interpolation index table entry with `sA[x1] & (INTER_TAB_SIZE2 - 1)` at `imgwarp.cpp:1293` to index `NNDeltaTab_i`. `warpAffine` fixed-point matrix coefficients use `AB_BITS = MAX(10, INTER_BITS)` = 10 (`imgwarp.cpp:2188,2442`).
- Exact `remap`/`warpAffine` flag behaviors (`modules/imgproc/src/imgwarp.cpp`): `remap` converts `INTER_AREA` to `INTER_LINEAR` at `imgwarp.cpp:1801-1802` and strips `WARP_RELATIVE_MAP` (`interpolation &= ~WARP_RELATIVE_MAP` at `:1800`); only `INTER_NEAREST`, `INTER_LINEAR`, `INTER_CUBIC`, `INTER_LANCZOS4` are then accepted — passing `INTER_LINEAR_EXACT` (`5`) or `INTER_NEAREST_EXACT` (`6`) hits `CV_Error(cv::Error::StsBadArg, "Unknown interpolation method")` at `imgwarp.cpp:1833-1834` -> **status `-5` (`StsBadArg`)** (upstream doc also notes these are unsupported for remap at `modules/imgproc/include/opencv2/imgproc.hpp:2549`). `remap` 8U functors use `FixedPtCast<int, uchar, INTER_REMAP_COEF_BITS=15>` (`imgwarp.cpp:1718,1725,1757`) -> exact integer Q15 interpolation. `warpAffine` also converts `INTER_AREA` -> `INTER_LINEAR` (`imgwarp.cpp:2572`) and applies inverse map unless `WARP_INVERSE_MAP` is set (`:2574-2587`); `M0` type assert (`CV_32F` or `CV_64F` 2x3) at `:2569` -> `-215`.
- Upstream strict warp tests: `CV_WarpAffine_Test::get_success_error_level` returns **`0` on `CV_8U`** (`modules/imgproc/test/test_imgwarp_strict.cpp:1089-1091`); base `CV_ImageWarpBaseTest::get_success_error_level` returns `1.0f` for INTER_CUBIC/INTER_LANCZOS4/else (linear), `2.0f` for INTER_AREA, `255.0f` for INTER_NEAREST (`test_imgwarp_strict.cpp:231-242`); `CV_WarpPerspective_Test` uses base (`:1211-1213`).
- `tolerances.json` sets `8u` `exact` on `remap`/`warpAffine` (with exact `BilinearTab_i` port), `max_diff` 2 fallback on `warpPerspective` (float projective denominator), and float `abs_rel` `1e-4` (32F) / `1e-8` (64F).

### 4.5 Filters, thresholds, morphology, warps, drawing in `imgproc`

The runner tightens the general float rules for the uniform histogram suites.
`calcHist` accumulates int32 counts and converts once to float32. `calcBackProject` uses a
single float32 multiplication followed by the destination cast. Both operations and their
`ND` wire variants require identical bytes for the generated inputs, including float outputs.
`compareHist` and `compareHistND` use the scalar absolute and relative tolerances of 1e-5
for reduction order and square-root sensitivity near a zero Bhattacharyya distance.


| Op category | OpenCV integer-exactness | Upstream test tolerance (`path:line`) | `tolerances.json` choice |
| --- | --- | --- | --- |
| `GaussianBlur` | **Fixed-point on 8U and 16U in OpenCV 4.14!** 8U runs `GaussianBlurFixedPoint` with `ufixedpoint16` Q8 kernels (`smooth.dispatch.cpp:659-724`; `fixedShift = 8` in `fixedpoint.inl.hpp:333`), kernel weights error-diffusion quantized (`getGaussianKernelFixedPoint_ED` at `smooth.dispatch.cpp:224-260` from `getGaussianKernelBitExact` `softdouble` at `:205-206`). Guard flag `OPENCV_GAUSSIANBLUR_CHECK_BITEXACT_KERNELS` defaults `false` (`smooth.dispatch.cpp:663`) so fixed-point branch is **unconditional** in default runs. 16U uses `ufixedpoint32` Q16 (`:726+`). `test_smooth_bitexact.cpp` asserts **0 diff** (`NORM_L1` <= 0 at `:141-142`, `NORM_INF == 0` at `:220`) | Legacy `CV_GaussianBlurTest::get_success_error_level` returns `8` for `depth <= CV_8S` else `1e-5` (`modules/imgproc/test/test_filter.cpp:826-829`) — predates/does not reflect current bit-exact fixed-point path | `int` `exact`, `32f` `abs_rel` `1e-5`, `64f` `abs_rel` `1e-10` (`upstream_test_tolerance` keeps `int` `max_diff` 8) |
| `boxFilter` / `blur` | Integer running box sums scaled by `1/(kw*kh)` and `saturate_cast` -> deterministic integer exact achievable | `CV_SmoothBaseTest` `depth < CV_32F ? 1 : 1e-5` (`test_filter.cpp:727-730`) | `int` `exact` (upstream fallback `max_diff` 1 recorded), `32f` `1e-5`, `64f` `1e-10` |
| `sqrBoxFilter` | Squared sums (int or float work depth by `ddepth`) | `CV_SmoothBaseTest` (`test_filter.cpp:727-730`) | `int` `max_diff` 1, `32f` `1e-5` |
| `filter2D` / `sepFilter2D` | Exact integer convolution for integer kernels; float kernels (`FilterFloat32`) use float row sums and `cvRound` -> port exact float order for `exact`, else upstream tolerances | `CV_FilterTest` = `depth <= CV_8S ? 2 : depth <= CV_32S ? 32 : depth == CV_32F ? 1e-4 : 1e-10` (`modules/imgproc/test/test_filter.cpp:420-423`) -> integer max_diff `2`/`32`, float abs_rel `1e-4`/`1e-10` | Values copied verbatim from `CV_FilterTest` |
| `Sobel` / `Laplacian` / `Scharr` | Integer derivative kernels: integer sums exact at `scale == 1` (8U input ddepth=-1 gives CV_16S output -> exact integers) | `CV_DerivBaseTest` = `depth <= CV_8S ? 2 : 5e-4` (`test_filter.cpp:477-481`) | `int` `exact` for scale=1 (with `upstream_test_tolerance` `max_diff` 2 for `scale != 1` noted in `param_caveats`); `32f` `abs_rel` `5e-4`, `64f` `1e-12` |
| `medianBlur` | Median selects an existing window element -> no arithmetic | `CV_MedianBlurTest` returns **0** (`test_filter.cpp:964-966`) | `exact` all dtypes |
| `erode` / `dilate` / `morphologyEx` | Erode/dilate/open/close select min/max -> exact pixel values; gradient/tophat/blackhat subtract min from max (integer exact; float single subtraction) | `CV_MorphologyBaseTest` = 0 if `depth < CV_32F` or op in erode/dilate/open/close else `1e-5` (`test_filter.cpp:218-222`) | `int` `exact`, `float` `exact` (with `1e-5` note for float MOP_GRADIENT/TOPHAT if needed) |
| `threshold` | Comparison with scalar -> exact on 8U/16U/16S/32S; OTSU/TRIANGLE histogram deterministic integer | `CV_ThreshTest` `FLT_EPSILON*10` (`modules/imgproc/test/test_thresh.cpp:129-131`) -> on integer `cmpEps` `floor(1.19e-6) = 0` (`max_diff` 0); explicit tests assert `NORM_INF == 0` (`test_thresh.cpp:622-706`) | `exact` all dtypes |
| `adaptiveThreshold` | Integer box mean or fixed-point Gaussian minus C -> integer output 8U -> exact achievable | Threshold family (`test_thresh.cpp:129-131`) | `int` `exact` |
| `Canny` | Integer Sobel (`CV_16S` dx/dy for default aperture) + integer thresholds (or float hypot for `L2gradient=true`) | `TEST_P(Canny_Modes, accuracy)` asserts **`EXPECT_MAT_NEAR(result, reference, 0)`** and `EXPECT_MAT_NEAR(customResult, reference, 0)` (`modules/imgproc/test/test_canny.cpp:217-218`) — zero tolerance! (Separate `CannyVX` OpenVX comparison test allows neighbor-thresholded diff at `test_canny.cpp:294-298`, not applicable to our CPU oracle) | `exact` all dtypes |
| `integral` / `integralSqSum` | `32S` sum exact; `64F` sum/sqsum of moderate ints exact in f64; `32F` sqsum float accumulation rounds | `CV_IntegralTest` = `depth == CV_32S ? 0 : depth == CV_64F ? FLT_EPSILON : 5e-3` (`test_filter.cpp:1732-1735`) | `integral` exact on int; `integralSqSum` `int`/`64f` `exact` (`32f` `abs_rel` `5e-3`, upstream fallback recorded) |
| Drawing: `line`, `arrowedLine`, `rectangle`, `circle`, `ellipse`, `fillPoly`, `fillConvexPoly`, `polylines`, `putText`, `drawContours` | Integer scanline/fixed-point rasterization (`modules/imgproc/src/drawing.cpp`) and integer `LINE_AA` alpha tables -> byte-exact achievable. **`std.draw` is unrelated** (property-test shrinking generator, `blood:std/draw.blood:1-8`). | `CV_DrawingTest` comment `// image should match exactly` and `NORM_L1` with `Eps = 1` (`modules/imgproc/test/test_drawing.cpp:83-89`); specific drawing checks assert `cvtest::norm(img, res, NORM_INF) < 1` (`test_drawing.cpp:1063-1103`) | `exact` all dtypes |
| `findContours`, `convexHull`, `convexityDefects`, `approxPolyDP`, `boundingRect`, `clipLine` | Integer contour/point coordinate selection -> pure integer index/coordinate values | `approxPolyDP` `bad_epsilon` throws on inf/9e99/negative/NaN (`modules/imgproc/test/test_approxpoly.cpp:367-377`); corner coords `<0.5f` in specific test (`:454`) | `exact` (status-code parity on bad epsilon — use equal non-zero `status` codes via harness, never guessed codes) |
| `connectedComponents` / `WithStats` | Labels canonicalized in scan order (`modules/imgproc/src/connectedcomponents.cpp`) -> int labels/stats exact; centroids float | `test_connectedcomponents.cpp:121,126` foreground `NORM_INF == 0` and label count check | `connectedComponents` `exact`; `WithStats` `int` `exact` and `64f` (centroids) `abs_rel` `1e-5` by output depth |
| `moments` | Returns 10 doubles in `n_scalars` | `CV_MomentsTest` `depth != CV_32F ? FLT_EPSILON*10 : FLT_EPSILON*100` (`modules/imgproc/test/test_moments.cpp:133-137`) | `scalars` `abs_rel(atol=rtol=FLT_EPSILON*100 ≈ 1.1920929e-5)` |
| `HuMoments` / `matchShapes` | Log-moment ratios in double -> `n_scalars` | `CV_HuMomentsTest` `FLT_EPSILON` (`test_moments.cpp:349-351`) | `scalars` `abs_rel` `1e-5` |
| `accumulate*` (`accumulate`, `accumulateSquare`, `accumulateProduct`, `accumulateWeighted`) | Float accumulators `dst` updated in place -> FMA/add order | `CV_AccumBaseTest` = `depth < CV_64F || src==CV_32F ? FLT_EPSILON*100 : DBL_EPSILON*1000` (`modules/video/test/test_accum.cpp:91-94`) | `accumulate` `exact` (single float add of small int); other three `abs_rel` `FLT_EPSILON*100` on 32F and `DBL_EPSILON*1000` on 64F |
| Optical flow (`calcOpticalFlowFarneback`, `calcOpticalFlowPyrLK`) | Float iterative point/flow tracking -> toleranced | Optical flow multithread reproducibility `MAX_DIF = 0.01` (`NORM_INF`) and `MAX_MEAN_DIF = 0.001` (`NORM_L1`) (`modules/video/test/test_OF_reproducibility.cpp:52-53,93-94`) | `by_dtype` `int` exact (status/labeled matrices), `float`/`32f` `abs_rel` `1e-3` (stricter than 0.01 max diff); status Mat 8U hits `int` exact |

### 4.6 `imgcodecs` (lossless exact, JPEG flags, PSNR roundtrip rules)

Reference build codec linkage (`ldd /home/zy/bloodcv-upstream/opencv-build/lib/libopencv_imgcodecs.so`):
- Linked system shared libraries: `libjpeg.so.8` (libjpeg-turbo **3.2.1**, `JPEG_LIB_VERSION 80` — `/usr/include/jconfig.h:4,7`), `libpng16.so.16` (libpng **1.6.59**), `libz.so.1` (`pkg-config` `1.3.1.zlib-ng`), `libwebp.so.7`/`libwebpmux`/`libwebpdemux` (libwebp **1.6.0**), `libtiff.so.6` (libtiff **4.7.2**), `libopenjp2.so.7` (OpenJPEG **2.5**), `libOpenEXR-3_5.so.34` (OpenEXR **3.5**), `libavif.so.16`.
- Bundled codecs compiled in: GIF enabled (`WITH_IMGCODEC_GIF:BOOL=ON`, `-DHAVE_IMGCODEC_GIF` in `build.ninja` from `modules/imgcodecs/CMakeLists.txt:97-98`), HDR/RGBE and SunRaster and PXM/PAM/PFM built-in (no external lib). Quirc **off** (`/* #undef HAVE_QUIRC */` in `opencv-build/cvconfig.h`); Jasper off (`HAVE_JASPER` path `grfmt_jpeg2000.cpp:45` inactive — OpenJPEG JP2 used instead). FFmpeg/GStreamer off (`WITH_FFMPEG=OFF`, `WITH_GSTREAMER=OFF`).

Upstream `imgcodecs` test expectations (`modules/imgcodecs/test/`):
- **File vs buffer encoding consistency**: `imwrite` and `imencode` of the *same* encoder produce byte-identical buffers (`EXPECT_EQ(buf, file_buf)` at `test_read_write.cpp:197`). BloodCV should also make `imwrite` write the exact bytes of `imencode` (same native encoder code path) -> byte-exact self-consistency.
- **File vs buffer decoding consistency**: `imread` and `imdecode` produce bit-identical pixels: `EXPECT_EQ(0, cv::norm(loaded, buf_loaded, NORM_INF))` at `test_read_write.cpp:215` (*"must provide the same result (bit-exact)"*). BloodCV `imread` and `imdecode` must share the exact same decoder implementation and flags -> byte-exact.
- **Round-trip PSNR thresholds (`test_read_write.cpp`)**:
  - `read_write_BGR` (`test_read_write.cpp:236-257`): `psnrThreshold = 100` default (lossless), `"jpg"` -> `32`, `"jxl"` -> `30`, `"jp2"` with OpenJPEG -> `35` (`:241-251`); both `IMREAD_COLOR` and `IMREAD_COLOR_RGB` tested (`:255-256`); assertion is **`EXPECT_GT(psnr, psnrThreshold)`** at `:218` (strict `>`!). Also `test_image_io` checks `imread` vs `imdecode` NORM_INF==0 (`:215`).
  - `read_write_GRAYSCALE` (`:262-288`): skips `"ppm"` (and `"ras"`) with comment `"grayscale is not implemented"` (`:266`), `psnrThreshold = 100` default, `jpg` -> `40`, `jxl` -> `40`, `jp2` OpenJPEG -> `35` (`:273-283`), flag `IMREAD_GRAYSCALE` (`:287`), `EXPECT_GT` at `:218`.
  - Older single-image write/read test uses `thresDbell = 32` PSNR (`:102,118-119`) and BMP `imencode` round-trip PSNR > `32` (`:138-139`).
- **Lossless format specific tests**:
  - PNG: `OPENCV_IMGCODECS_PNG_EPS_DEFAULT = 4` (`test_png.cpp:13`), `OPENCV_IMGCODECS_PNG_EPS_16BIT_GRAY = 4` (`:15`); `MatComparator(1, 0)` on `IMREAD_GRAYSCALE`, `IMREAD_COLOR`, `IMREAD_COLOR_RGB` (`test_png.cpp:289,290,293` -> `max_diff` 1); `MatComparator(0, 0)` on `IMREAD_COLOR|IMREAD_ANYDEPTH` and `IMREAD_COLOR_RGB|IMREAD_ANYDEPTH` (`:292,294` -> exact 0); `MatComparator(epsGrayAnydepth, 0)` on `IMREAD_GRAYSCALE|IMREAD_ANYDEPTH` (`:291` -> `max_diff` 4 when 16U 2+ channels else 4 default).
  - WebP: lossless WebP round-trip asserts `NORM_INF == 0` (`test_webp.cpp:41,51,57,61` — `imwrite(output, img)` noted `// lossless` at `:41`).
  - JPEG: CMYK JPEG vs RGB `NORM_INF <= 3` (`test_jpeg.cpp:125`); RGB JPEG test checks specific conversion `NORM_INF == 0` (`test_jpeg.cpp:247`).
  - Animation (GIF/APNG): frame equality `NORM_INF == 0` (`test_animation.cpp:220-226`).
  - TIFF float/lossless compression checks use `NORM_INF | NORM_RELATIVE` thresholds `1e-3` or `0.01` (`test_tiff.cpp:688,712,736,760,788` — note `cvtest::norm` `NORM_RELATIVE` divides by `norm(src2) + DBL_EPSILON` at `modules/ts/src/ts_func.cpp:1438`, so it is relative L-inf not `abs_rel` per-element; TIFF is not in initial BloodCV codec scope).
  - AVIF norm thresholds `10` and `13` (`test_avif.cpp:66,68` — lossy AVIF, not in initial scope).
- **How BloodCV differential harness should test `imencode` without false failures:**
  1. Do **not** byte-compare compressed `.jpg`, `.png`, `.webp`, `.gif` output bytes of BloodCV's pure-Blood encoder against OpenCV's system libjpeg/libpng/libwebp output (different encoders and default compression/filter settings — e.g. OpenCV PNG default level 1 + RLE + SUB filter at `grfmt_png.cpp:934-936,1091-1094`, OpenCV JPEG default quality 95 at `grfmt_jpeg.cpp:718`, OpenCV 4.14 WebP default lossless at `grfmt_webp.cpp:442-449`).
  2. Instead test **round-trip**: `encoded = BloodCV.imencode(ext, img, params)` -> decode `encoded` with the **oracle's** OpenCV `imdecode` (or compare BloodCV decode of oracle encode + vice versa) and compare pixels:
     - lossless formats (`.png` for 8U/16U with exact channels, `.bmp`, lossless `.webp`): **pixel-exact (`exact`)** against original `img` after OpenCV's roundtrip flag conversion — `psnrThreshold` in upstream is `100` (`psnr_db` with `min_db=100` and `comparison=">"` also recorded in `roundtrip_psnr_by_ext` for harnesses that measure PSNR; note exact pixel match gives finite PSNR ≈ 255.8 dB > 100 under OpenCV's `+DBL_EPSILON` formula so `psnr_db` passes cleanly!).
     - lossy `.jpg`: apply upstream PSNR `> 32` (BGR) / `> 40` (GRAYSCALE) from `roundtrip_psnr_by_ext` (`type: "psnr_db"` with `comparison: ">"`).
  3. Uncompressed formats where header/stride bytes are fully specified by OpenCV source (24-bit `.bmp` via `grfmt_bmp.cpp:622-692`, P6 `maxval=255` `.ppm`) CAN be byte-compared directly against OpenCV's `imencode` -> set `exact` on those specific test cases. `tolerances.json` marks `imgcodecs.imencode` with `comparison_mode_override: "roundtrip_decode_then_compare"` and `roundtrip_psnr_by_ext` to make this explicit and prevent byte-comparing compressed streams by mistake.

### 4.7 Other modules (`photo`, `video`, `videoio`, `calib3d`, `features2d`, `ml`, `objdetect`, `stitching`)

Explicit upstream tolerances extracted from tests (each verified in pinned tree):

**`photo` (`modules/photo/test/`)**
- `decolor`: `PSNR(reference, grayscale) > 60.0` and `PSNR(reference, boost) > 60.0` (`test_decolor.cpp:60-65` — `EXPECT_GT`).
- NPR / `edgePreservingFilter` / `stylization` / `pencilSketch` family: `PSNR(reference, result) > 60.0` (`test_npr.cpp:62-63,80-81,97-98`).
- `inpaint`: masked-region `norm(..., NORM_INF, mask)` values and `jpeg_thres = 3` (`if (n1 > jpeg_thres || n2 > jpeg_thres)` at `test_inpaint.cpp:107-108`; mask norms at `:92-105`). JSON uses `max_diff` 3 on 8U.
- `hdr`: `const float eps = 6.f` at `test_hdr.cpp:208` (HDR calibration HDR-merge tolerance scale — HDR output values large float; BloodCV differential on `HDR` module if ported should check context around `test_hdr.cpp:208`).

**`video` (`modules/video/test/`)**
- Optical flow reproducibility (`test_OF_reproducibility.cpp`): `MAX_DIF = 0.01` (`NORM_INF` <= 0.01 at `:52,93`) and `MAX_MEAN_DIF = 0.001` (`NORM_L1` <= `0.001*total` at `:53,94`, also `:109,148`) comparing single-thread vs multi-thread DIS / Variational refinement flow.
- Accumulation base: `FLT_EPSILON*100` for `< CV_64F` or `32F` input else `DBL_EPSILON*1000` (`test_accum.cpp:91-94`).
- ECC alignment termination epsilon `1e-6` (`test_ecc.cpp:369`); Kalman test `EPSILON = 1.0` (`test_kalman.cpp:68` — wide statistical Kalman consistency bound, not a pixel tolerance); rigid motion estimate uses caller `thres` on `NORM_INF` (`test_estimaterigid.cpp:158`).
- `Farneback`/`PyrLK` wire names: oracle registers them under `imgproc.*` (`oracle/op_specs.json`); `tolerances.json` `aliases` also map `video.calcOpticalFlowFarneback` and `video.calcOpticalFlowPyrLK` to them.

**`videoio` (`modules/videoio/test/`)**
- Video frame lossy decode PSNR `>= 35.0` (`test_ffmpeg.cpp:657` `EXPECT_GE(cvtest::PSNR(actual, reference), 35.0)`); PSNR checks also at `test_video_io.cpp:320,837,1040`, `test_audio.cpp:206`, `test_mfx.cpp:142`. Reference build has FFmpeg/GStreamer OFF -> videoio backends in oracle are V4L2 and image sequences (`upstream.lock.json` `environment_notes`); `tolerances.json` `videoio` module default `psnr_db` `min_db` 35 and specific `videoio.VideoCapture.read` entry use PSNR `>= 35`.

**`calib3d` (`modules/calib3d/test/`)**
- `projectPoints`: `1e-2` via `cmpEps` -> `abs_rel(1e-2, 1e-2)` (`test_cameracalibration.cpp:143-145`); JSON uses `1e-2` on 32F/float and tighter `1e-5` on 64F.
- `Rodrigues`, Fundamental matrix, Essential matrix: `1e-2` via `get_success_error_level` (`test_fundam.cpp:624-626,876-878,1177-1179`); homogeneous conversion and epilines use `1e-5` (`test_fundam.cpp:1480,1596`).
- `solvePnP` / RANSAC: `NORM_INF` <= `1e-6` on repeatability `R`/`t` comparisons (`test_solvepnp_ransac.cpp:833-837`) and <= `1e-3` vs reference matrices (`:866-867`); JSON uses `linf` `atol=1e-3` matching upstream `NORM_INF <= 1e-3`.
- `findHomography`: `norm(h, ref, NORM_INF) <= 1e-8` for exact solver case (`test_homography.cpp:726`), `sqrt(error) <= (method == LMEDS ? 7e-4 : 7e-5)` (`:762`), `h[2,2]` near 1 within `1e-7` (`:752`); model-estimator base `eps = 1e-4f` (`test_modelest.cpp:165,204`). RANSAC methods draw from `cv::theRNG()` -> bit-exact `cv.RNG` needed for identical sample sequence; H up to scale should be normalized (`h / h[2,2]` or Frobenius norm) before comparison if solver scale differs. JSON uses `abs_rel` `1e-4` on H (`int` masks exact).
- `undistortPoints` `5e-2` (`test_undistort.cpp:623-625`); `initUndistortRectifyMap` and `initInverseRectificationMap` `8` (`:815-817,1084-1086`); `undistort` maps `8U -> 16`, `16U -> 1024`, else `5e-2` (`:1444-1447`); `UndistortMap` `1e-3` (`:1600`). JSON `undistort` uses these upstream `max_diff`/`abs_rel` values directly while noting exact map+remap port passes `exact` on int maps.
- Stereo matching: RMS disparity metric `dispRMS = norm(disp, gt, NORM_L2, mask) / sqrt(pointsCount)` (`test_stereomatching.cpp:266-278`), error tolerances `rmsEps` `0.01` default and `0.4` (`:368,743`), fixed-point vs float disparity relative L2 `NORM_L2 | NORM_RELATIVE` `< 0.005 + DBL_EPSILON` (`:797-798`). JSON `StereoBM.compute` / `StereoSGBM.compute` target `exact` on `16S` disparity outputs for OpenCV binary parity.
- Affine/homography matrix helper tests: `affine` L2 `eps = 1e-5` and `1e-9` (`test_affine3.cpp:50-58,105`), decompose projection `NORM_INF < 1e-6` on K*R and `1e-10` orthonormality (`test_decompose_projection.cpp:158,174,180`), affine2d estimator `NORM_INF` `1e-3`/`1e-4` (`test_affine2d_estimator.cpp:72,116`), fisheye stereo calib rms `1e-4` (`test_fisheye.cpp:1150`).

**`features2d` and `flann`**
- FAST keypoints: `norm(..., NORM_L2) == 0` exact positions (`modules/features2d/test/test_fast.cpp:121-122,165`) -> JSON `exact`.
- Descriptor regression (`test_descriptors_regression.cpp` and `test_descriptors_regression.impl.hpp`):
  - SIFT: metric `L1<float>` with max mean descriptor distance threshold `1.0f` (`test_descriptors_regression.cpp:21-24`).
  - BRISK: metric `Hamming` with threshold `2.f` (`:29-32`).
  - ORB: metric `Hamming` with threshold `12.f` on non-NEON (`:38-44`; NEON `25.f`).
  - KAZE: metric `L2<float>` with threshold `0.03f` (`:49-54`) -> JSON `features2d.KAZE` uses `l2_rel` `atol = 0.03`.
  - AKAZE: metric `Hamming` with threshold `486*0.05f` (`:58-63`); AKAZE with KAZE descriptors `L2<float>` `0.03f` (`:70-79`).
  - Check `test_descriptors_regression.impl.hpp:88-120` for how `Distance` metrics are computed (mean per-descriptor distance or max — `curMaxDist` loop at `:112-116` tracks distances against reference rows).
- Nearest neighbor indices: `NORM_L1` <= `0` (`test_nearestneighbors.cpp:201,233`) -> JSON `exact` for `flann.knnMatch`.
- Descriptor matching distance precision CPU vs OCL `1e-3f` (`test_matchers_algorithmic.cpp:671`).

**`ml` (`modules/ml/test/`)**
- ANN_MLP save/load and prediction matrices: `EXPECT_MAT_NEAR(..., FLT_EPSILON)` (`test_ann.cpp:73,184-189`) -> JSON `abs_rel(atol=rtol=FLT_EPSILON)`.
- EM clustering label error `<= 0.008f` (`test_em.cpp:51,65`) and confusion matrix ratios `0.23`/`0.26` (`:182-183`).
- K-means label-matching accuracy `err <= 0.01f` (`test_kmeans.cpp:29,37,49`); also core `Core_KMeans.compactness` checks `EXPECT_GE(compactness, 0.0)` and `EXPECT_NEAR(expected, compactness, expected*1e-8)` (`modules/core/test/test_math.cpp:3227-3245` — compactness relative tolerance `1e-8`!). If `core.kmeans` is added to differential wire later, compare `compactness` with `abs_rel` `1e-8` and `labels` via cluster-label matching (Hungarian matching needed if label permutation differs — note upstream `calcErr` in `modules/ml/test/test_mltests.cpp` handles label permutation). Also `CV_KMeans` input type assert `data0.dims <= 2 && type == CV_32F && K > 0` (`modules/core/src/kmeans.cpp:250`) -> status `-215`.
- KNearest label error `<= 0.01f` (`test_knearest.cpp:37,69`); Logistic Regression `error <= 0.05f` (`test_lr.cpp:36`); SVMSGD classification `err <= precision` and weights L2 `<= 0.001`, relative shift `0.05` (`test_svmsgd.cpp:102,152-153`); SVM train-auto params `0.001` (`test_svmtrainauto.cpp:85-86`); DTrees/ML generic accuracy consistency `test_mltests.cpp:227` (`EXPECT_NEAR(err, param.mean, 4*param.sigma)` — statistical bound, not a matrix tolerance).

**`objdetect` (`modules/objdetect/test/`)**
- HOG: weights L2 relative `FLT_EPSILON*100` (`test_cascadeandhog.cpp:1062-1064`); descriptors L2 relative `2.0e-3` (`:1143-1145`); HOG detection results L2 relative `8.0e-3` (`:1293-1297`). Cascade detection pair/total matching tolerances `eps` with `+1` allowance at `:382,390`.
- ArUco (`objdetect`): corner `EXPECT_NEAR` `1.f` (`test_arucodetection.cpp:1154-1155,1223-1224`; `test_aruco_tutorial.cpp:39-40`), diamond `0.5f` (`test_aruco_tutorial.cpp:243-244`), refined corners `0.1f` (`test_arucodetection.cpp:1525-1526`), marker confidence `0.05`/`0.2f` (`test_arucodetection.cpp:670,807,1118`); Charuco corner L2? `NORM_INF` with `0.1` (`test_charucodetection.cpp:644,969,973`). License note: ArUco files are Apache-2.0 in OpenCV 4.14, but AprilTag helper files under `modules/objdetect/src/aruco/apriltag/` carry University of Michigan BSD-2 copyright headers (see `docs/UPSTREAM_LICENSE_AUDIT.md` §2.11).
- QR: corner positions checked within `max_pixel_error` (`test_qr_utils.hpp:11,31,46-47`), called with `pixels_error = 3` in `test_qrcode.cpp:245,259` (`pixels_error` also `4` at `:344`); `QRCodeEncoder` output bitmap compared by `norm(result - src, NORM_L1)` within `pixels_error = 3` (`test_qrcode_encode.cpp:122,152-153,198`). JSON uses `abs(atol=3)` for QR detector corners and `exact` for QR encoder bitmap target.

**`stitching` (`modules/stitching/test/`)**
- Blenders: `PSNR(expected, result) >= 50` (`test_blenders.cpp:75-76`) -> `psnr_db` `min_db=50`, `comparison=">="`.
- Exposure compensation: PSNR checks `psnr_no_similarity_mask < 45` and `psnr_similarity_mask > 300` (`test_exposure_compensate.cpp:52-53,65-66` — threshold PSNR>300 is near-exact / high bit-match). Module default `stitching` uses blender `>= 50`.

---

## 5. `cv.RNG` Bit-Exact Specification (Multiply-With-Carry + Ziggurat)

OpenCV's default `cv::RNG` is **not** Mersenne Twister and not `std::mt19937`: it is a **64-bit state multiply-with-carry generator** with multiplier `4164903690` (`0xf83f630a`). Implementing it verbatim in pure safe Blood makes `cv.RNG`, `cv.randu` (uniform), and `cv.randShuffle` **byte-exact** against the oracle (and makes seeded `kmeans`/`HoughLinesP`/RANSAC center/sample draws reproducible). Oracle `core.randu` and `core.randShuffle` are already registered with `tolerance_mode: "exact"` in `oracle/op_specs.json` and reset RNG with `reset_rng(seed)` before each call (`oracle/ops_core2.cpp:226-230,242-247`).

### 5.1 Core generator constants and state transitions

| Item | Exact value / formula | Citation (`modules/core/...`) |
| --- | --- | --- |
| Multiplier `CV_RNG_COEFF` | **`4164903690`** (`0xf83f630a`, unsigned 32-bit `4164903690U`) | `core/include/opencv2/core/types_c.h:216` (`#define CV_RNG_COEFF 4164903690U`), `operations.hpp:417` |
| `next()` transition | `state = (uint64)(uint32_t)state * 4164903690ULL + (uint64)(uint32_t)(state >> 32)`; `return (uint32_t)state` (state stays uint64: low 32 bits of product+sum are next output, upper bits hold carry) | `core/include/opencv2/core/operations.hpp:415-419`; identical macro `RNG_NEXT(x)` at `core/src/rand.cpp:63` (`(uint64)(unsigned)(x)*CV_RNG_COEFF + ((x) >> 32)`) and legacy `cvRNG` inline at `types_c.h:242` |
| Default constructor `RNG()` | `state = 0xffffffff` (`4294967295`) | `operations.hpp:394` |
| Seeded constructor `RNG(uint64 _state)` | `state = _state ? _state : 0xffffffff` — **seed `0` is replaced by `0xffffffff`**! Also seed values larger than 32 bits are used whole in initial state (low 32 used on first `next`, high 32 used as initial carry!). | `operations.hpp:395` |
| `cv.theRNG()` initial state | Thread-local `getCoreTlsData().rng` default-constructed `RNG()` -> `0xffffffff` (persists across calls within a thread until reseeded — that's why differential tests must seed explicitly per test!) | `core/src/rand.cpp:654-657` (`getCoreTlsData()` default TLS state; `parallel.cpp:214,238-242` saves/restores thread-local RNG) |
| `cv.setRNGSeed(int seed)` | `theRNG() = RNG(static_cast<uint64>(seed))` — negative `int` seed sign-extends to `uint64` (e.g. `-1` -> `0xffffffffffffffff`, which is non-zero so NOT mapped to `0xffffffff`); `seed = 0` maps to `0xffffffff`. Oracle's `reset_rng` Oracle `reset_rng(int64_t seed)` is exactly `cv::theRNG() = cv::RNG(static_cast<uint64_t>(seed));` at `oracle/ops_core2.cpp:212-214` (so negative `i64` seed casts to two's-complement `uint64`, and `seed == 0` becomes `0xffffffff` inside `RNG(uint64)` constructor — BloodCV runner must cast its signed `i64` seed to `u64` bit-pattern and apply `0xffffffff` when result is `0`) | `core/src/rand.cpp:660-663`; verify `reset_rng` body in `oracle/ops_core2.cpp` to mirror exact cast on negative seeds |

Note on `reset_rng` in oracle: let's make sure we cite exact behavior by checking `oracle/ops_core2.cpp` `reset_rng` right after writing this — if oracle's `reset_rng` uses `RNG(static_cast<uint64>(seed))` and `seed` is `int64_t`, cast matches `uint64(seed)`.

### 5.2 Scalar conversion operators and `uniform` (`modules/core/include/opencv2/core/operations.hpp:397-411`)

- `operator uchar()`: `(uchar)next()` -> low 8 bits of `next()` (`:397`).
- `operator schar()`: `(schar)next()` -> low 8 bits reinterpreted signed (`:398`).
- `operator ushort()`: `(ushort)next()` -> low 16 bits (`:399`).
- `operator short()`: `(short)next()` -> low 16 bits signed (`:400`).
- `operator int()`: `(int)next()` -> 32-bit bit pattern of `next()` interpreted signed int32 (`:401`).
- `operator unsigned()`: `next()` -> full uint32 (`:402`).
- `operator float()`: `next() * 2.3283064365386962890625e-10f` — multiplier is exact IEEE `2^-32` (`f32` multiply of `float(next())`? In C++ `next()` returns `unsigned` and multiplier is `float` (`...e-10f`), so `next()` is converted to `float` first (rounding unsigned 32-bit to nearest-even f32), then multiplied by `2^-32` in f32! Replicate: `float(next_u32) * (2^-32 f32)` — **not** `double(next)*2^-32` cast to float, which can double-round differently on exact ties!). Citation `:403`.
- `operator double()`: `unsigned t = next(); return (((uint64)t << 32) | next()) * 5.4210108624275221700372640043497e-20` — consumes **two** `next()` calls (first becomes upper 32 bits, second lower 32), then converts 64-bit integer to `double` and multiplies by exact `2^-64` (`:404`).
- `uniform(int a, int b)`: `a == b ? a : (int)(next() % (b - a) + a)` (`:409`) — `next()` is unsigned so `%` is **unsigned modulo** of `uint32(b - a)`; addition `+ a` happens in unsigned arithmetic then cast to `int`.
- `uniform(float a, float b)`: `((float)*this)*(b - a) + a` (`:410`) — `((float)*this)` calls `operator float()` (1 draw). Compiler may contract `*` + `+` into FMA in C++ (`-ffp-contract=fast` on GCC AVX2 -> note possible 1-ULP FMA difference vs non-FMA Blood; use `std.f32.fma` if FMA match needed or check against oracle).
- `uniform(double a, double b)`: `((double)*this)*(b - a) + a` (`:411`) — consumes **2** draws via `operator double()`.

Pure Blood core `next` implementation (safe, no overflow traps):

```blood
@overflow(wrap)
pub fn rng_next(mut state: u64) -> (u64, u32) {
    let lo: u64 = state & 0xffffffff
    let carry: u64 = (state >> 32) & 0xffffffff
    let nstate: u64 = lo * 4164903690u64 + carry
    (nstate, nstate.to_u32())
}
```
Store `state` field in `cv.RNG` struct; return updated `state` and `u32` (or make method on `mut r: cv.RNG` updating `r.state`). Using `@overflow(wrap)` on function guarantees `u64` multiply wraps mod 2^64 cleanly per Blood semantics (though `lo` and `carry` are bounded so max `lo*4164903690 + carry` is `< 1.79e19 < u64.MAX`, staying wrap-safe even without it).

### 5.3 `cv.randu` (`RNG::fill` UNIFORM) — exact integer and float generation

Default `saturateRange`: **`false`** — `RNG::fill` signature default `bool saturateRange = false` at `modules/core/include/opencv2/core.hpp:3016`, and `cv.randu` calls `theRNG().fill(dst, RNG::UNIFORM, low, high)` with 4 args (`modules/core/src/rand.cpp:665-670`).

Parameters and loop structure (`rand.cpp:391-505,505-530,555-646`):
- Channel parameters `p1, p2` extracted to `double` arrays of length `cn` (replicated if fewer provided, `rand.cpp:430-451`).
- Integer depths (`depth <= CV_32S`) (`:454-500`):
  - `a = min(p1[j], p2[j])`, `b = max(p1[j], p2[j])` (min and max swapped to canonical order! Note for floats below raw `p1, p2` order is used instead).
  - If `saturateRange == true`, `a`/`b` clamped to depth range (`[0, 256]` for 8U, etc. at `:456-464`) — default `false` so not applied for `cv.randu`.
  - `ip[j][1] = cvCeil(a)`; `idiff = ip[j][0] = cvFloor(b) - ip[j][1] - 1` (`:466-467`); if `idiff < 0`: `idiff = 0, ip[j][0] = 0` (`:468-472`).
  - `diff = b - a`; `fast_int_mode` starts true and becomes `fast_int_mode && diff <= 4294967296. && (idiff & (idiff + 1)) == 0` for all channels (`:474`) — i.e. `d = idiff + 1` is a power of two (including `d == 1` when `idiff == 0`, mask `0`). `smallFlag` starts true and becomes `smallFlag && (idiff <= 255)` (`:476`).
  - If `!fast_int_mode` (general non-power-of-two range): build `DivStruct { d, M, sh1, sh2, delta }` (`:488-495`):
    - `delta = ip[j][1]` (the lower offset `ceil(a)`);
    - `d = (uint32)(ip[j][0] + 1)` (range size `d`);
    - `l = 0; while ((1ULL << l) < d) l++` (`l = ceil(log2(d))`);
    - `M = (uint32)(((1ULL << 32) * ((1ULL << l) - d)) / d) + 1u`;
    - `sh1 = min(l, 1)`; `sh2 = max(l - 1, 0)`.
  - Generator function table `randTab[fast_int_mode ? 1 : 0][depth]` (`:502` — `fast_int_mode` true uses `randBits_` bitmask, false uses `randi_` division-free Lemire-style mapping).
- Block stepping (`rand.cpp:581-646`):
  - `BLOCK_SIZE = 1024` (`modules/core/src/precomp.hpp:292`); `blockSize = min((BLOCK_SIZE + cn - 1)/cn, total)` (`:582`); `total = (int)it.size` from `NAryMatIterator it(arrays, &ptr, 1)` (for continuous 2D `Mat` one plane, `total` = number of pixel positions = `rows*cols`, and sample count per block is `len*cn` channel values!). Outer loop over `it.nplanes` and inner `for (j = 0; j < total; j += blockSize)` with `len = min(total - j, blockSize)` then **`func(ptr, len*cn, &state, param, ...)`** and `ptr += len*esz` (`:633-645`).
  - `param` for integer `fast_int_mode` repeats `ip[k]` pattern `p[j + k] = ip[k]` for `k` cycling `0..cn-1` (`:603-605`).
- `randBits_` (`fast_int_mode`, `rand.cpp:70-122`) — `len` argument is **channel value count** `len*cn`:
  - Local `temp = state` (uint64).
  - **Main 4-wide loop**: `for (i = 0; i <= len - 4; i += 4)` (`:79` when `!small_flag`, `:105` when `small_flag` — note signed `int` comparison: when `len < 4`, `len - 4` negative -> loop skipped):
    - `smallFlag == false` (`:80-100`): draws **one fresh `next` per output element** (4 draws per 4 outputs): `t0 = ((int32)temp & p[i][0]) + p[i][1]`, `arr[i] = saturate_cast<T>(t0)`, etc. for `i+1`, `i+2`, `i+3`.
    - `smallFlag == true` (`:105-118`): draws **ONE `temp = next`** for 4 outputs and packs bytes from it:
      `t = (int32)temp;`
      `out[i]   = (t & p[i][0]) + p[i][1]`,
      `out[i+1] = ((t >> 8) & p[i+1][0]) + p[i+1][1]` (**logical/signed shift of `int` `t`? In C++ `t` is `int` (`int t`) and `>> 8` is arithmetic right shift on negative signed values — BUT `p[i][0]` is positive bitmask `<= 255` so `(t >> 8) & mask` extracts bits 8..15 identically either way!**),
      `out[i+2] = ((t >> 16) & p[i+2][0]) + p[i+2][1]`,
      `out[i+3] = ((t >> 24) & p[i+3][0]) + p[i+3][1]` (for `>>24` sign extension masked by `mask <= 255` — for 8-bit masks only bits 0..7 survive; if `idiff <= 255` masks are `0..255` (`2^k-1` with k<=8 -> `255` all bits set!) then `(t >> 24) & 255` is exact low byte of top byte either way).
  - **Scalar tail**: `for (; i < len; i++)` (`:118-121` or following lines): draws **fresh `next` per remaining element** `t0 = ((int)temp & p[i][0]) + p[i][1]` — even in `smallFlag` mode tail elements do NOT reuse leftover bytes of the last 4-wide `t`!
  - `saturate_cast<T>(t0)` applied per output depth (`randi_` also uses `saturate_cast<T>((int)v)` at `:145`).
- `randi_` (`!fast_int_mode`, `rand.cpp:135-149`) — exact integer formula per sample:
  - `temp = RNG_NEXT(temp)`; `t = (uint32)temp`;
  - `v = (uint32)(((uint64)t * M) >> 32)`;
  - `v = (v + ((t - v) >> sh1)) >> sh2` (all unsigned `uint32` operations and shifts);
  - `v = t - v*d + delta` (**unsigned 32-bit wrap arithmetic** then cast `(int)v` -> `saturate_cast<T>`!). Use `@overflow(wrap)` for the `t - v*d + delta` u32 step.
- Float `CV_32F` uniform (`randf_32f`, `rand.cpp:165-178` + `fp` params at `:505-518` + `addRNGBias32f` at `modules/core/src/convert.simd.hpp:80-86`):
  - Params from raw `p1, p2` (`low`, `high` in given order): `scale = 2.3283064365386962890625e-10` (`2^-32` double), `maxdiff = saturateRange ? (double)FLT_MAX : DBL_MAX` (`rand.cpp:507-510`); `fp[j][0] = (float)(min(maxdiff, p2[j] - p1[j]) * scale)` and `fp[j][1] = (float)((p2[j] + p1[j]) * 0.5)` (`:516-517`); `param` repeats `fp[k]` per channel (`:611-613`).
  - Generation pass (`randf_32f`): for each scalar element index `i` in `0..len-1`: `temp = RNG_NEXT(temp)`; `t = (int32)temp` (**signed** int32!); `arr[i] = (float)(t * p[i][0])` — `t` converted to float? In C++ `t` is `int`, `p[i][0]` is `float` so `t` converted to `float` and multiplied in `f32`, rounded to f32; store in `arr[i]`. **Then separate loop** `addRNGBias32f` adds bias: `arr[i] += p[i][1]` (`convert.simd.hpp:84-85`) — deliberately separated to avoid compiler FMA fusion! Exact Blood loop: `prod = (t.to_f32()) * fp0` (f32), then `val = prod + fp1` (f32 addition, no FMA) -> **matches byte-for-byte**.
  - Mapping intuition: signed `t` in `[-2^31, 2^31)` times `(b-a)*2^-32` plus midpoint `(a+b)/2` maps uniformly onto `[a, b)` (for `a < b`).
- Float `CV_64F` uniform (`randf_64f`, `rand.cpp:182-196` + `dp` params at `:525-530` + `addRNGBias64f` at `convert.simd.hpp:88-94`):
  - `dp[j][0] = min(DBL_MAX, p2[j] - p1[j]) * 5.4210108624275221700372640043497e-20` (`2^-64` double, `:527`), `dp[j][1] = (p2[j] + p1[j]) * 0.5` (`:528`).
  - Generation: `temp = RNG_NEXT(temp)`; `v = (temp >> 32) | (temp << 32)` (**rotate left 32** of the 64-bit state, reinterpreted as signed `int64` `int64 v`); `arr[i] = (double)v * dp0` — `v` converted to `double` (rounds int64 to nearest-even f64) times `dp0` in f64, stored; separate pass `arr[i] += dp1`. Replicate without FMA.
- `16F` inputs use `randf_32f` plus half conversion `tmpbuf` (`rand.cpp:615-618`, `hfloat` conversion in `convert.simd.hpp` nearby).

### 5.4 `cv.randShuffle` — ignores `iterFactor`!

Implementation `randShuffle_` at `modules/core/src/rand.cpp:683-714` (`cv::randShuffle` dispatcher at `:720-750` passes `iterFactor` to `func`, but `randShuffle_` parameter is **unnamed `double` at `:683`** — `iterFactor` is **completely ignored** by OpenCV's CPU implementation!):

- If `_arr.isContinuous()` (`:687`): `sz = (unsigned)_arr.total()` and loop `for (unsigned i = 0; i < sz; i++) { unsigned j = (unsigned)rng % sz; std::swap(arr[j], arr[i]); }` (`:688-692`). `(unsigned)rng` calls `RNG::operator unsigned()` which calls `next()` once (`operations.hpp:402,407`); `% sz` is unsigned modulo by `sz` (if `sz == 0`, function asserts non-empty? Check caller `randShuffle` — empty mats usually no-op or assert; for non-empty `sz >= 1` modulo safe). `arr[j]`/`arr[i]` swaps **whole elements** (multi-channel `T` specialization table at `rand.cpp:726-743` supports types for 1,2,3,4,6,8,12,16,24,32-element records corresponding to `CV_8U` cn 1,2,3,4 etc. — check `randShuffle` `CV_Assert` on supported type: unsupported type table index 0/null or `CV_Assert` — port matching channel element sizes).
- If non-continuous (`!isContinuous`, e.g. ROI `Mat`): loops rows `i0` and columns `j0` (`:700-711`): `k1 = (unsigned)rng % sz`, `i1 = k1 / cols`, `j1 = k1 - i1*cols`, swaps element `(i0, j0)` with element `(i1, j1)` using `step` stride (`:703-709`).
- Byte-exact in Blood with `cv.RNG` `next()` and exact element stride.

### 5.5 `cv.randn` / `RNG::gaussian` — Ziggurat method (not Box-Muller)

Source: `modules/core/src/rand.cpp:230-349` (comment cites *"The Ziggurat Method for Generating Random Variables" by George Marsaglia and Wai Wan Tsang, Journal of Statistical Software, 2007* at `:230-233`).

- Fixed constants:
  - Tail start `r = 3.442620f` (`:240`).
  - `rng_flt = 2.3283064365386962890625e-10f` (`2^-32` as f32, `:241`).
  - Table init (`:248-267`): `m1 = 2147483648.0` (`2^31` double); `dn = 3.442619855899`, `tn = dn`, `vn = 9.91256303526217e-3` (`:249`); `q = vn / std::exp(-0.5*dn*dn)` (`:251`); `kn[0] = (unsigned)((dn/q)*m1)`, `kn[1] = 0` (`:252-253`); `wn[0] = (float)(q/m1)`, `wn[127] = (float)(dn/m1)` (`:255-256`); `fn[0] = 1.0f`, `fn[127] = (float)std::exp(-0.5*dn*dn)` (`:258-259`); loop `i = 126` down to `1` (`:261-267`):
    `dn = std::sqrt(-2.0*std::log(vn/dn + std::exp(-0.5*dn*dn)))`,
    `kn[i+1] = (unsigned)((dn/tn)*m1)`, `tn = dn`,
    `fn[i] = (float)std::exp(-0.5*dn*dn)`, `wn[i] = (float)(dn/m1)`.
  - Tables `kn[128]` (unsigned int), `wn[128]` (float), `fn[128]` (float) are computed once into static tables (`:243-245,248`). For pure Blood bit-exact parity, `kn` integer boundaries and `wn`/`fn` float values must match OpenCV's libm (`std::exp`, `std::log`, `std::sqrt` — Blood `std.f64.sqrt` hardware exact, `std.f64.exp`/`ln` within 1 ULP might differ from glibc by 1 double ULP at a boundary). **Safer approach for bit-exact `randn`:** extract the 128 computed `kn`, `wn`, `fn` values from the reference OpenCV library once and embed them as constant tables in Blood source (pure data constants — OpenCV `rand.cpp` constants are deterministic generated numbers, and note `rand.cpp` is legacy OpenCV BSD-3 header — retaining license notice from `licenses/LICENSE.opencv-intel-bsd.txt` covers it!). Alternatively compute with Blood `std.f64` and compare all 128 entries against C++ dump in a test. Embedding precomputed verified `u32`/`f32` constants guarantees bit-exact tables with zero libm dependence.
- Sampling loop per output `f32` (`rand.cpp:274-306`):
  1. `hz = (int32)temp` (current state low 32 bits!); `temp = RNG_NEXT(temp)` (advance state first after reading `hz`); `iz = hz & 127`; `x = (float)hz * wn[iz]` (f32 multiply: `hz` int32 converted to float, times `wn[iz]` float).
  2. Fast accept: `if ((unsigned)abs(hz) < kn[iz]) break;` (note `abs(INT_MIN)` edge case — `abs(hz)` int abs; standard uniform never hits INT_MIN practically but replicate `(uint32)(hz < 0 ? -hz : hz)` under wrap).
  3. Base strip `iz == 0` (`:291-298`): do-while:
     `x = (unsigned)temp * rng_flt` (float multiply of uint32 -> f32 times f32); `temp = RNG_NEXT(temp)`;
     `y = (unsigned)temp * rng_flt`; `temp = RNG_NEXT(temp)`;
     `x = (float)(-std::log(x + FLT_MIN) * 0.2904764)` — `x + FLT_MIN` computed in double (`FLT_MIN` double `1.1754943508222875e-38`), `std::log` double, times double `0.2904764` (not exact 1/r — literal `0.2904764`), negated and cast to `float`;
     `y = (float)-std::log(y + FLT_MIN)`;
     repeat while `y + y < x*x` (f32 additions/multiply `y + y < x*x` — `x*x` f32).
     Then `x = hz > 0 ? r + x : -r - x` (`r = 3.442620f` f32) and break.
  4. Other wedges `iz > 0` (`:301-304`): `y = (unsigned)temp * rng_flt`; `temp = RNG_NEXT(temp)`; accept if `fn[iz] + y*(fn[iz - 1] - fn[iz]) < std::exp(-0.5*x*x)` — note `fn` and `y` are float so `fn[iz] + y*(fn[iz-1]-fn[iz])` is evaluated in **float** on left of `<`, while right side `std::exp(-0.5*x*x)` promotes `x` to double (`0.5` double literal) and returns `double` -> float LHS promoted to double for comparison. Port with exact double promotion.
- Write back `*state = temp` (`:308`).
- `RNG::gaussian(sigma)`: generates one `float` ziggurat sample and returns `(double)temp * sigma` (`:311-316` — returns double).
- `cv.randn` (`RNG::fill` `NORMAL`, `rand.cpp:505-575,638-645`):
  - Generates batch of `len*cn` ziggurat floats into `nbuf` via `randn_0_1_32f(nbuf, len*cn, &state)` (`:643` — generates a **whole block** of `len*cn` ziggurat samples first and advances `state` through all of them, then scales the whole block!). Block boundaries matter only for `len*cn` chunking vs tail (all samples drawn sequentially from `state` in `randn_0_1_32f` so sequence is continuous across blocks — good, no state reset per block!).
  - `randnScale_` (`:319-349`): for scalar `mean`/`stddev` (`!stdmtx` and `cn == 1`): `dst[i] = saturate_cast<T>(src[i]*a + b)` (`:328`) with `PT = float` for 32F/8U/16U etc. (`ptype = depth == CV_64F ? CV_64F : CV_32F` at `:545` — so for `CV_32F` and integer outputs `mean`/`stddev` params are **floats**, `src[i]*a + b` is **float** multiply-add; for `CV_64F` `PT = double` and `src` float promoted to double in double multiply-add? Template instantiated with `PT` double and `src` `const float*` -> `src[i]*a` promotes `src[i]` float to double, multiply-add in double!). On AVX2 C++ compiler contracts `src[i]*a + b` into `fma` (`vfmadd...ss`) -> BloodCV should use `std.f32.fma(src, a, b)` (for f32) or `std.f64.fma` to match FMA contraction — if any ±1 LSB differences remain, JSON default `abs_rel` `1e-5` (32F) / `1e-12` (64F) on `core.randn` easily covers them and matches oracle `"float"` mode. Multi-channel `!stdmtx` uses per-channel `src[k]*stddev[k] + mean[k]` (`:332`) and `stdmtx` (covariance matrix provided) uses `s = mean[j]; s += src[k]*stddev[j*cn + k]` accumulated in `PT` (`:338-344`).

### 5.6 Summary of RNG differential expectations

| Op | Oracle `op_specs` mode | BloodCV target | Notes |
| --- | --- | --- | --- |
| `core.randu` (8U/8S/16U/16S/32S/32F/64F) | `exact` | **`exact`** | Bit-exact achievable with §5.1-§5.3 MWC + `randBits_`/`randi_`/`randf_` formulas and block size `1024` |
| `core.randShuffle` | `exact` | **`exact`** | Bit-exact trivial once `next()` and `iterFactor`-ignored single-pass swap loop ported |
| `core.randn` | `float` | `abs_rel` `1e-5` (32F) / `1e-12` (64F) | Bit-exact achievable if `kn/wn/fn` constants precomputed identically and FMA used in `src*a+b` — tighten to `exact` after verifying against oracle fixtures; `1e-5`/`1e-12` safely covers FMA vs non-FMA 1-ULP rounding |
| Seeded RANSAC / `kmeans` / `HoughLinesP` internal draws | varies | Use same `cv.RNG` | Oracle uses `cv::theRNG()` or `RNG(seed)` — check how oracle resets global RNG per request (e.g. `randShuffle`/`randu` call `reset_rng(seed)`; functions without a `seed` param that internally use `theRNG()` depend on shared RNG state — set identical initial state in BloodCV runner before each frame to match oracle's state reset per request!). **Important harness rule:** for ops that call `cv::theRNG()` internally (like RANSAC estimators, `HoughCircles`, `kmeans`), ensure oracle resets `theRNG` deterministically per frame (or pass `seed` param if op supports it) and BloodCV resets its corresponding global/thread-local RNG to the same state, otherwise two calls in a batch consume different amounts of `theRNG` state and diverge despite correct implementations. |

---

## 6. Quick Reference: Common Pitfalls for BloodCV Implementers

1. **`cvRound` is ties-to-even, not ties-away and not `.to_i32()` truncation:** OpenCV `cvRound(double)` uses `_mm_cvtsd_si32` and `cvRound(float)` uses `_mm_cvtss_si32` on x86-64 SSE2 (`modules/core/include/opencv2/core/fast_math.hpp:200-210,330-338`) -> round-to-nearest-even. Use BloodCV's existing `cv.round_i32` (`src/core/sat.blood` per `AGENTS.md`) or `std.f32.round_ties_even`/`std.f64.round_ties_even` (`blood:std/math/round.blood:36,110`). Never use `.to_i32()` on floats for rounded outputs (truncates toward zero). Also remember `std.simd.f32x*.to_i32` truncates AND scalarizes via `to_array` (`blood:std/simd.blood:833-838,937-943`).
2. **`saturate_cast` clamps after rounding for floats, and clamps integers directly:** `saturate_cast<uchar>(float)` = clamp to `[0,255]` after `cvRound` ties-to-even; `saturate_cast<uchar>(int)` = integer clamp `[0,255]`. Always use `cv.saturate_*` / `cv.cvt_*` helpers per `AGENTS.md`, not `.to_u8()` (wraps).
3. **Integer overflow traps in Blood:** Write `@overflow(wrap)` on fixed-point functions where C++ signed/unsigned wrapping occurs (RNG `t - v*d + delta`, JPEG IDCT `wrap32`, Scharr/filter accumulators — only where C++ intentionally wraps, NOT where OpenCV uses `int64` or saturating SIMD!). In `cv` core never use `std.Unsafe` or `@intrinsic` (use public `std.simd.*` wrappers — list of available `madd`/`usdot`/`swizzle`/`sat_add`/`load_tail` and missing `packs`/`mul_hi` in `docs/EXISTING_PACKAGES_AUDIT.md` §6).
4. **Intra-op channel order and flags are part of parity:** Blood `image` returns straight RGBA8; OpenCV returns BGR / BGRA / BGRA-from-alpha-only-if-source-has-it. EXIF rotation is applied by default by OpenCV (`loadsave.cpp:629-632`) and never by `image`. `IMREAD_GRAYSCALE` is **codec-internal** (`imgcodecs.hpp:71,360`: libpng `png_set_rgb_to_gray` or libjpeg `JCS_GRAYSCALE`), not `cvtColor(BGR2GRAY)` on a decoded RGB image.
5. **Return `n_ints` and `n_scalars` channels per wire spec:** For scalar-returning ops like `norm`, `determinant`, `mean` (via `scalars`), `minMaxLoc` (values in `scalars` or ints per oracle implementation — check `oracle/ops_core2.cpp:34,38,43` for exact placement and match it!), mismatched placement causes count mismatch before value comparison. Check `oracle/ops_core2.cpp` registration lines for `n_outs`/`n_scalars`/`n_ints` layout (we read `core.sum` uses `scalars`, `core.minMaxLoc` uses both `scalars_out: "[minVal,maxVal]"` and `ints_out: "[min_x,min_y,max_x,max_y]"` in `oracle/op_specs.json` — inspect `ops_core2.cpp` exact code to match).
6. **Status codes come from specific macros, not intuition:** `CV_CheckType`/`CV_CheckDepth`/`CV_CheckNE` throw `-2` (`StsError`), `CV_CheckChannels` throws `-15` (`BadNumChannels`), `CV_Assert` throws `-215` (`StsAssert`), and unreadable `imread` file returns empty `Mat` with `status == 0` (`loadsave.cpp:524-528`). Differential tests check `status` equality — implement with exact `cv.Error` codes from `conventions.status_codes` in `docs/tolerances.json` and verify with differential runs.
