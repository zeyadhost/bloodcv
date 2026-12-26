# BloodCV Native C++ OpenCV Reference Oracle

Pure C++17 binary linked directly against the pinned OpenCV `4.14.0` shared libraries in
`/home/zy/bloodcv-upstream/opencv-build/lib` (`libopencv_core.so`, `libopencv_imgproc.so`,
`libopencv_video.so`). **Never uses Python bindings and never invokes OpenCV's own build system.**

## Paths & build

- Source dir: `/home/zy/.t3/projects/bloodcv/oracle/`
- Binary: `oracle/build/bcv_oracle`
- Build (compiles `main.cpp`, `protocol.cpp`, all `ops_*.cpp` with max 3 concurrent `g++ -O3 -std=c++17 -DNDEBUG` workers, links, regenerates `oracle/op_specs.json` from binary self-registered metadata, runs `--selftest`):

```bash
cd /home/zy/.t3/projects/bloodcv
python3 oracle/build.py
python3 oracle/smoke_test.py
```

Other modes:
- `oracle/build/bcv_oracle --selftest` (exit 0 on sanity pass)
- `oracle/build/bcv_oracle --list-ops` (165 names, one per line)
- `oracle/build/bcv_oracle --dump-specs` (prints exact `op_specs.json` content)
- `oracle/build/bcv_oracle` (default): persistent stdin/stdout BCV1/RCV1 server until EOF, flushes after every response.

`CMakeLists.txt` is also provided for standalone CMake builds into a separate build dir (do not point CMake at `opencv-build`).

## Registered ops: 165 total (`80 core.*`, `85 imgproc.*`)

`core` (`core.` prefix):
`add`, `addScalar`, `subtract`, `subtractScalar`, `subtractScalarFrom`, `multiply`, `multiplyScalar`,
`divide`, `divideScalar`, `scaleAdd`, `addWeighted`, `absdiff`, `absdiffScalar`, `bitwise_and`,
`bitwise_or`, `bitwise_xor`, `bitwise_not`, `min`, `max`, `minScalar`, `maxScalar`, `compare`, `inRange`,
`convertScaleAbs`, `convertTo`, `sqrt`, `pow`, `exp`, `log`, `absMat`, `patchNaNs`, `sum`, `mean`,
`meanStdDev`, `countNonZero`, `norm`, `normDiff`, `normalize`, `minMaxLoc`, `minMaxIdx`, `reduce`,
`transpose`, `flip`, `rotate`, `repeat`, `copyTo`, `setTo`, `setIdentity`, `LUT`, `merge`, `split`,
`mixChannels`, `extractChannel`, `insertChannel`, `gemm`, `mulTransposed`, `determinant`, `trace`,
`invert`, `solve`, `eigen`, `cartToPolar`, `polarToCart`, `magnitude`, `phase`, `dft`, `idft`,
`mulSpectrums`, `getOptimalDFTSize`, `hconcat`, `vconcat`, `sort`, `sortIdx`, `randu`, `randn`,
`randShuffle`, `borderInterpolate`, `copyMakeBorder`, `checkRange`, `findNonZero`.

`imgproc` (`imgproc.` prefix):
`cvtColor`, `cvtColorTwoPlane`, `threshold`, `adaptiveThreshold`, `blur`, `boxFilter`, `sqrBoxFilter`,
`GaussianBlur`, `medianBlur`, `bilateralFilter`, `filter2D`, `sepFilter2D`, `Sobel`, `Scharr`, `Laplacian`,
`erode`, `dilate`, `morphologyEx`, `getStructuringElement`, `resize`, `remap`, `warpAffine`,
`warpPerspective`, `getRotationMatrix2D`, `getAffineTransform`, `getPerspectiveTransform`,
`invertAffineTransform`, `integral`, `integralSqSum`, `calcHist`, `calcBackProject`, `compareHist`,
`equalizeHist`, `matchTemplate`, `Canny`, `cornerHarris`, `cornerMinEigenVal`, `cornerSubPix`,
`goodFeaturesToTrack`, `HoughLines`, `HoughLinesP`, `HoughCircles`, `findContours`, `drawContours`,
`contourArea`, `arcLength`, `boundingRect`, `minEnclosingCircle`, `minAreaRect`, `convexHull`,
`convexityDefects`, `approxPolyDP`, `pointPolygonTest`, `moments`, `matchShapes`, `isContourConvex`,
`fitEllipse`, `fitLine`, `fillPoly`, `fillConvexPoly`, `polylines`, `line`, `arrowedLine`, `rectangle`,
`circle`, `ellipse`, `putText`, `getTextSize`, `clipLine`, `distanceTransform`,
`distanceTransformWithLabels`, `floodFill`, `connectedComponents`, `connectedComponentsWithStats`,
`pyrDown`, `pyrUp`, `buildPyramid`, `accumulate`, `accumulateSquare`, `accumulateProduct`,
`accumulateWeighted`, `createHanningWindow`, `phaseCorrelate`, `calcOpticalFlowPyrLK`,
`calcOpticalFlowFarneback`.

## `op_specs.json` schema & conventions (for Blood runner)

Top-level shape: `{"ops": {"<op_name>": { ... }}}` — keys are exactly the 165 strings in `--list-ops`.
Each entry:
- `params`: ordered list `{"name": str, "kind": "i64"|"f64"|"str"|"scalar"|"i64vec"|"f64vec", "default": <JSON literal or null>}`.
  - Pass params positionally by `pkind` matching `kind`: `i64`→pkind 1, `f64`→pkind 0, `str`→pkind 2, `scalar`→pkind 3, `i64vec`→pkind 4, `f64vec`→pkind 5.
  - **Omit trailing params** (shorten `n_params`) to use OpenCV defaults: C++ getters fall back to the listed `default` when `idx >= params.size()`. Especially omit `borderValue` where default is `null` (`erode`/`dilate`/`morphologyEx`) so OpenCV uses `morphologyDefaultBorderValue()` (+inf for erode/dilate) rather than `0`.
  - `criteria` params accept `i64vec [type,maxCount,eps_i64]` or `f64vec [type,maxCount,eps_double]` (use `f64vec [3,30,0.01]` for sub-1 eps).
- `out_slots`: nominal number of output matrices in `outs` for the default call.
- `vector_outs`: `true` when `outs` has a variable number of matrices (replaces any `n_pre` `outs` entirely).
- `scalars_out`: describes `scalars` (`f64` list) or `""` when empty.
- `ints_out`: describes `ints` (`i64` list) or `""` when empty.
- `tolerance_mode`: `"exact"` (integer/bitwise/byte-exact) or `"float"` (compare with tolerance).

### Multi-output & scalar conventions

- `core.sum`: `scalars = [s0,s1,s2,s3]`, `outs` empty.
- `core.mean`: `scalars = [m0,m1,m2,m3]`, `outs` empty.
- `core.meanStdDev`: `scalars = [mean0..3, std0..3]` (8 values: mean 4 then stddev 4).
- `core.countNonZero`: `ints = [count]`.
- `core.norm`, `core.normDiff`: `scalars = [norm]`; `core.normalize`: `outs = [normalized]`.
- `core.minMaxLoc`: `scalars = [minVal,maxVal]`, `ints = [min_x,min_y,max_x,max_y]`.
- `core.minMaxIdx`: `scalars = [minVal,maxVal]`, `ints = [min_idx..., max_idx...]` (`2*dims` ints).
- `core.trace`: `scalars` = 4 components of `cv::Scalar` returned by `cv::trace` (`[tr0,tr1,tr2,tr3]`).
- `core.determinant`: `scalars = [det]`; `core.invert`: `outs = [inv]`, `scalars = [cv::invert_return]` (default `flags=0` DECOMP_LU; OpenCV returns reciprocal condition / 1.0 on LU success).
- `core.solve`: `outs = [x]`, `ints = [bool_ok ? 1 : 0]`, `ins = [A, rhs]`.
- `core.eigen`: `outs = [eigenvalues, eigenvectors]`, `ints = [retval]`.
- `core.cartToPolar` / `core.polarToCart`: `outs = [magnitude, angle]` / `[x, y]` (2 mats).
- `core.integral` (`imgproc.integral`): `outs = [sum]`; `imgproc.integralSqSum`: `outs = [sum, sqsum]`.
- `imgproc.threshold`: `outs = [thresholded]`, `scalars = [threshold_return]`.
- `core.merge`: `outs = [merged]` from all `ins` (`n` single-channel mats). `core.split`: `outs` = all channels (`vector_outs = true`).
- `core.mixChannels`: `ins` = source mats, param `fromTo` i64vec; `outs[0]` is dst — caller should pass preallocated `n_pre=1` (or it is created as `rows x cols` with `pairs` channels when empty).
- `core.insertChannel`: `ins = [src_channel, dst_template]`; clones `ins[1]` into `outs[0]` when `outs[0]` is empty and runs `cv::insertChannel`.
- `core.copyTo` / `core.setTo` / `core.setIdentity`: pass mask (optional) in `ins[1]` (`kind=1` for `noArray()`). `setTo`/`setIdentity` clone `ins[0]` into `outs[0]` only if `outs[0]` is empty, so **pass `n_pre=1` to test masked write into preallocated/ROI dst**.
- Optional masks passed in `ins` slots (`kind=1` → `cv::noArray()`; `kind=0` empty Mat also treated as empty mask by OpenCV):
  - `core.add`, `core.subtract`, `core.multiply` (no mask for mul — multiply uses scale/dtype): mask for add/subtract is `ins[2]`; `core.addScalar`/`subtractScalar` mask `ins[1]`.
  - Bitwise and/or/xor mask `ins[2]`; `core.mean` mask `ins[1]`; `core.meanStdDev` mask `ins[1]`; `core.norm` mask `ins[1]`; `core.normDiff` mask `ins[2]`; `core.normalize` mask `ins[1]`; `core.minMaxLoc` mask `ins[1]`.
  - `core.gemm`: `ins = [A, B, C_optional]` (`kind=1` or omitted → no C); `core.mulTransposed`: `ins = [src, delta_optional]` (`kind=1` → no delta).
  - `imgproc.remap`: `ins = [src, map1, map2_optional]`; `imgproc.matchTemplate`: `ins = [image, templ, mask_optional]`.
  - `imgproc.goodFeaturesToTrack`: `ins = [image, mask_optional]`, `outs = [Nx1 CV_32FC2 corners]` (empty Mat when 0 corners).
  - `imgproc.accumulate`/`accumulateSquare`/`accumulateWeighted`: `ins = [src, accumulator, mask_optional]` (`accumulateProduct` uses `ins = [src1, src2, accumulator]` and mask slot `ins[3]`). Clones accumulator into `outs[0]` if empty and accumulates into `outs[0]`.

### Param ordering details

- Scalar-taking ops (`addScalar`, `subtractScalar`, `multiplyScalar`, `divideScalar`, `absdiffScalar`, `setTo`) take `scalar` pkind 3 (`4` f64 values). For 1-channel images OpenCV interprets scalar as color — pass `[v,v,v,v]` for uniform channel value (not `[v,0,0,0]`, which OpenCV converts as a BGR color for drawing/setTo in some paths).
- `imgproc.getRotationMatrix2D`: `center` f64vec `[x,y]`, `angle` f64, `scale` f64.
- `imgproc.getAffineTransform` / `getPerspectiveTransform`: `src`, `dst` f64vec of 6 / 8 doubles (x0,y0,x1,y1,...).
- Contours (`contourArea`, `arcLength`, `boundingRect`, `minEnclosingCircle`, `minAreaRect`, `approxPolyDP`, `pointPolygonTest`, `isContourConvex`, `fitEllipse`, `fitLine`, `moments` contour form): pass `Nx1 CV_32SC2` Mat (`typ = 12`, i.e. `CV_32SC2`).
- `imgproc.findContours`: `ins = [binary_image]`; `outs` = one `Nx1 CV_32SC2` Mat per contour; `ints` = flattened hierarchy `[next, prev, first_child, parent]` × `ncontours` (OpenCV `Vec4i` order: next, previous, first_child, parent).
- `imgproc.drawContours` / `fillPoly` / `polylines`: `ins = [image_canvas, contour_mat_1, ...]` (each contour Nx1 CV_32SC2). `fillConvexPoly`: `ins = [image_canvas, single_contour]`. All drawing ops return `outs = [image_canvas.clone() modified]` and do not require `n_pre`.
- `imgproc.rectangle`: param 0 `rec` i64vec `[x,y,w,h]`, then `color` scalar, `thickness` i64, `lineType` i64, `shift` i64.
- `imgproc.circle`: `center` i64vec, `radius` i64, `color`, `thickness`, `lineType`, `shift`.
- `imgproc.ellipse`: `center` i64vec, `axes` i64vec `[w,h]`, `angle` f64, `startAngle`, `endAngle`, `color`, `thickness`, `lineType`.
- `imgproc.line`/`arrowedLine`: `pt1` i64vec, `pt2` i64vec, `color`, `thickness`, `lineType`, `shift` (+`tipLength` f64 for arrowedLine).
- `imgproc.putText`: `text` str, `org` i64vec, `fontFace` i64, `fontScale` f64, `color` scalar, `thickness`, `lineType`, `bottomLeftOrigin` i64. `imgproc.getTextSize`: `text` str, `fontFace`, `fontScale`, `thickness` → `ints = [w,h,baseLine]`.
- `imgproc.moments`: `scalars = [m00,m10,m01,m20,m11,m02,m30,m21,m12,m03]` (exact 10 spatial moments, in that order).
- `imgproc.boundingRect`: `ints = [x,y,w,h]`. `imgproc.minEnclosingCircle`: `scalars = [cx,cy,radius]`. `imgproc.minAreaRect`: `scalars = [cx,cy,w,h,angle]`, `outs = [4x1 CV_32FC2 boxPoints]`. `imgproc.fitEllipse`: `scalars = [cx,cy,w,h,angle]` (needs >=5 contour points). `imgproc.fitLine`: `scalars = [vx,vy,x0,y0]`.
- `imgproc.HoughLines`: `outs = [N x 1 CV_32FC2]` (`rho, theta`), or empty Mat if none. `HoughLinesP`: `N x 1 CV_32SC4`. `HoughCircles`: `N x 1 CV_32FC3`.
- `imgproc.connectedComponents`: `outs = [labels]`, `ints = [count]`; `connectedComponentsWithStats`: `outs = [labels, stats, centroids]`, `ints = [count]` (uses OpenCV `ccltype` overload when 5/6 args given; defaults `connectivity=8, ltype=4 (CV_32S), ccltype=0`).
- `imgproc.distanceTransformWithLabels`: `outs = [dst, labels]`, params `[distanceType=2, maskSize=3, labelType=0]` (`labelType` default 0 = `DIST_LABEL_CCOMP`).
- `imgproc.floodFill`: params `[use_mask i64=0, seedPoint i64vec [x,y], newVal scalar, loDiff scalar, upDiff scalar, flags i64=4]`; `ins = [image, mask_optional]`; clones `ins[0]` to `outs[0]`, returns `outs = [image]` (`[image, mask]` when `use_mask=1`, `out_slots` metadata is 2 max) and `ints = [retval, rect.x, rect.y, rect.w, rect.h]`.
- `imgproc.phaseCorrelate`: `ins = [src1, src2, window_optional]` → `scalars = [dx, dy, response]`.
- `imgproc.calcOpticalFlowPyrLK`: `ins = [prevImg, nextImg, prevPts (Nx1 CV_32FC2)]` → `outs = [nextPts Nx1 CV_32FC2, status Nx1 CV_8U, err Nx1 CV_32F]`, params `[winSize, maxLevel, criteria, flags, minEigThreshold]`.
- `imgproc.calcOpticalFlowFarneback`: `ins = [prev, next, flow_optional]`; params `[pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0]` (full OpenCV order; `flow` initialized from `ins[2]` clone only when `flags & OPTFLOW_USE_INITIAL_FLOW`).

### Random ops (deterministic)

`core.randu` (`[low scalar, high scalar, seed i64, shape i64vec [rows,cols,typ]]`), `core.randn` (`[mean scalar, stddev scalar, seed i64, shape i64vec]`), and `core.randShuffle` (`[iterFactor f64, seed i64]`) reset `cv::theRNG() = cv::RNG(seed)` immediately before the call, so repeated identical requests produce byte-identical outputs. `randShuffle` clones `ins[0]` into `outs[0]`.

## Wire / ROI / error behavior

- Input `kind=1` returns `cv::Mat()` plus `kinds[i]=1`; passing via helper `ia()` yields `cv::noArray()` to `_InputArray` parameters.
- `ndims == 0` or `typ < 0` → `cv::Mat()`. Non-positive `sizes[i]` → `cv::Mat(ndims, sizes, typ)` (OpenCV empty with given sizes). `steps[i]==0` replaced with computed contiguous stride.
- Regular inputs wrap the frame buffer zero-copy via `cv::Mat(ndims, sizes, typ, ptr, eff_steps)`; frame buffers stay alive until response serialization completes.
- `roi_parent == 1`: allocates a parent byte buffer filled with `0xCD` of `(rows+4)*step[0] + 128` bytes, constructs an external-data Mat at `parent + 2*step[0] + xbyte` with `step` equal to input steps, sets `datastart/datalimit/dataend` into the parent span and `flags |= SUBMATRIX_FLAG` (no owning refcount on external pointer, so destructor never frees offset pointer). Result has `roi.step[0] == steps[0]`, `isSubmatrix()` true, `datastart != data`. Rows are copied row-by-row from input payload.
- Outputs serialize `ndims = out.dims` (0 if `dims<=0`), `typ = out.type()`, `sizes` (`out.size[i]`), actual `steps` (`out.step[i]`), and tightly packed logical bytes respecting strides (row-by-row for 2D, index walk for n-D, direct memcpy when continuous).
- Exceptions: `cv::Exception` → `status = e.code`, `msg = e.what()`, `outs/scalars/ints` cleared. Other `std::exception` → `status = -2`. Unknown op name → `status = -212`. Server continues serving subsequent frames after exceptions (verified in smoke).

## Smoke evidence

`python3 oracle/smoke_test.py` runs **178 frames over one persistent subprocess**:
- `strict_verified_passed = 58`, `strict_failures = 0`
- `distinct_ops = 165` (every registered op executed over the wire), all sweep calls returned `status = 0`
- Covers non-contiguous `steps[0]` (`rows=5, cols=7, CV_8UC3` with `step0=32`), `roi_parent=1` input & preallocated ROI output (`n_pre=1`, `step=32`), `kind=1` `noArray()` masks, all 6 param kinds (`f64`, `i64`, `str`, `scalar`, `i64vec`, `f64vec`), and 3 exact exception codes (`-215` on `countNonZero` CV_8UC3, `-215` on non-square `determinant`, `-209` on size-mismatched `add`).
