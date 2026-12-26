# Upstream OpenCV 4.14.0 Third-Party License & Attribution Audit

Audit scope: pinned OpenCV `4.14.0` (`0654a42e19215ef25b1d367d822f3c630447e7c7`) at `/home/zy/bloodcv-upstream/opencv` (READ ONLY) and the native reference build at `/home/zy/bloodcv-upstream/opencv-build`.
Paths beginning `modules/`, `3rdparty/`, or `LICENSE` below are relative to the OpenCV checkout root; `blood:` paths are relative to `/home/zy/bloodcv-upstream/blood` (`v0.0.23`, `f3fc22cb0beab5bef698feaf274a7d472deb61af`).

Companion files:
- `licenses/*.txt` and `licenses/3rdparty/*.txt`: 49 verbatim license/notice blocks and canonical license terms (see `licenses/INDEX.md` for the machine-readable-style table mapping each file to source `path:line` and covered files).
- This document embeds those license texts verbatim inline so `THIRD_PARTY_NOTICES.md` and per-file Blood headers can be assembled without re-reading upstream trees.

---

## 1. Executive Summary & Legal Risk Flags

### GPL / LGPL findings (read first)

- **No GPL-only or LGPL-only source code is present in OpenCV 4.14.0 `modules/*/src` or `modules/*/include`.** A scan of comment headers and full-file `GNU General Public` / `GNU Lesser` / `GPL-2` / `GPL-3` / `LGPL` markers across all 12 candidate port modules (`core`, `imgproc`, `imgcodecs`, `calib3d`, `features2d`, `flann`, `ml`, `objdetect`, `photo`, `video`, `videoio`, `stitching`) found **zero** GPL- or LGPL-licensed algorithm implementations. `cap_dc1394_v2.cpp` itself carries the Intel BSD-3 OpenCV header (`modules/videoio/src/cap_dc1394_v2.cpp:1-39`) and `libdc1394` is **not** linked in the reference `libopencv_videoio.so` (`ldd` verified; no `libdc1394.so`).
- **One dual-licensed dependency: Intel ITT Notify — `GPL-2.0-only OR BSD-3-Clause`.** Verbatim SPDX header at `3rdparty/ittnotify/include/ittnotify.h:1-5`:
```
/*
  Copyright (C) 2005-2019 Intel Corporation

  SPDX-License-Identifier: GPL-2.0-only OR BSD-3-Clause
*/
```
  - License action: **BloodCV elects BSD-3-Clause** (`licenses/LICENSE.bsd-3-clause.txt`), never GPL-2.0-only.
  - Build status: `BUILD_ITT:BOOL=ON` and `WITH_ITT:BOOL=ON` in `opencv-build/CMakeCache.txt`; `build.ninja` passes `-DOPENCV_WITH_ITT=1`, and `nm libopencv_core.so` shows statically linked local `__itt_*` symbols (e.g. `__itt_api_version_init_3_0`). It is used only for OpenCV internal tracing instrumentation (`CV_TRACE`). **BloodCV native code must not port, compile, or link ITT notify.** Only the C++ reference oracle build contains it.
- **Disabled backends that could pull copyleft if a user re-enabled them:** `WITH_FFMPEG=OFF`, `WITH_GSTREAMER=OFF` (per `upstream.lock.json` and `upstream.lock.json` environment notes), `WITH_GDAL=OFF` and `/* #undef HAVE_GDAL */` in `opencv-build/cvconfig.h`. Do not enable these when linking or comparing against BloodCV targets that aim to remain permissively licensed.
- **ArUco license is NOT GPL — verified.** In upstream OpenCV `4.14.0` (main repository, not `opencv_contrib`), ArUco/Charuco lives in `modules/objdetect`: `modules/objdetect/src/aruco/{aruco_board.cpp,aruco_detector.cpp,aruco_dictionary.cpp,aruco_utils.cpp,aruco_utils.hpp,charuco_detector.cpp}` and `modules/objdetect/include/opencv2/objdetect/{aruco_board.hpp,aruco_detector.hpp,aruco_dictionary.hpp,charuco_detector.hpp}` all carry the 3-line OpenCV Apache-2.0 header (`modules/objdetect/src/aruco/aruco_detector.cpp:1-3`, `modules/objdetect/src/aruco/aruco_board.cpp:1-3`, `modules/objdetect/include/opencv2/objdetect/aruco_board.hpp:1-3`), with no separate BSD/GPL ArUco license block (`find modules/objdetect -iname "*licen*"` returns nothing).
  - **Exception inside ArUco:** AprilTag quad-threshold code under `modules/objdetect/src/aruco/apriltag/` (6 files listed below) carries **University of Michigan** copyright notices (upstream AprilTag license is **BSD-2-Clause**, permissive, NOT GPL). It is included via `#include "apriltag/apriltag_quad_thresh.hpp"` at `modules/objdetect/src/aruco/aruco_detector.cpp:9`.

### OpenCV licensing is mixed Apache-2.0 and legacy BSD-3-Clause headers

- Root `LICENSE` (`202` lines) is pure **Apache License 2.0**; BloodCV repo root `LICENSE` is byte-identical (`cmp` verified).
- However, module source files have **two different headers**:
  1. Modern 3-line `// This file is part of OpenCV project` Apache-2.0 header — present in `362` files across the 12 target modules (e.g. `modules/imgproc/src/color_lab.cpp:1-3`, `modules/objdetect/src/aruco/aruco_detector.cpp:1-3`).
  2. Legacy multi-line BSD-3-Clause `License Agreement` or `Intel License Agreement` blocks (`For Open Source Computer Vision Library`) — present in **390** files across the 12 target modules (e.g. `modules/core/src/dxt.cpp:1-40`, `modules/core/src/lapack.cpp:1-41`, `modules/imgcodecs/src/rgbe.cpp:1-41`, `modules/imgproc/src/accum.cpp:1-...`). These are permissive BSD-3-Clause (Intel `2000` / Willow Garage `2009` / OpenCV Foundation / Itseez copyrights), not GPL, and they must be preserved (or their exact copyright + conditions retained) on files ported from them.
  - Examples of legacy-header files relevant to BloodCV modules: `core/src/dxt.cpp:1-40` (`dft`/`idft` — **NOT KissFFT**, no KissFFT anywhere in `modules/core`; verified by repo grep for `kissfft`/`kiss_fft`), `core/src/lapack.cpp:1-41` (`JacobiImpl_` SVD/eigen — native OpenCV code, **not** Netlib LAPACK and **not** Eigen; `HAVE_EIGEN` is `/* #undef */` in `opencv-build/cvconfig.h` and `EIGEN_INCLUDE_PATH` is `EIGEN_INCLUDE_PATH-NOTFOUND` in `CMakeCache.txt`), `core/src/matmul.dispatch.cpp` / `core/src/matmul.simd.hpp` (`gemm` headers: check per-file header when porting), `imgcodecs/src/rgbe.cpp:1-41` & `rgbe.hpp:46-48` & `grfmt_hdr.cpp` (Radiance HDR code originally by **Greg Ward** / posted by **Bruce Walter** `5/26/95` with the comment *"This code is intended as a skeleton so feel free to modify it to suit your needs"* at `rgbe.cpp:50-63` inside the Intel BSD-3 header — permissive, retain Intel/Willow header + Greg Ward/Bruce Walter attribution lines).
- `dxt.cpp` conclusion: OpenCV 4.14.0 `dxt.cpp` uses OpenCV's own DFT/DCT engine (with `opencl_clfft` runtime wrappers for OpenCL only, disabled here). It is **not** KissFFT-based and carries only the Intel BSD-3 OpenCV header (`modules/core/src/dxt.cpp:1-40`).

### What `THIRD_PARTY_NOTICES.md` currently covers vs. what still needs adding (for parent agent to merge)

- Already covered in current `THIRD_PARTY_NOTICES.md`: root OpenCV copyright block (`Copyright (C) 2000-2008 Intel ... OpenCV Foundation 2015-2026`), Blood MIT notice, and a general note about system codecs / `3rdparty/`.
- Needed additions for `THIRD_PARTY_NOTICES.md` (and per-file comments in `src/`):
  1. A note that portions of OpenCV module sources retain legacy Intel/OpenCV BSD-3-Clause headers (full text below in §2.1 / `licenses/LICENSE.opencv-intel-bsd.txt`) alongside Apache-2.0 files, and that ported files retain their respective original header copyright notices.
  2. Specific third-party notices below for every module actually ported (e.g. if porting `dft`/`idft`, `eigen`/`SVD` via `lapack.cpp`, `softfloat`/`Lab`, `stack_blur`, `colormap`/`LDA`, `SIFT`/`ORB`/`BRISK`/`FAST`/`AGAST`/`MSER`/`KAZE`/`AKAZE`, FLANN `cv.flann`, `calib3d` PnP/USAC/RHO solvers, `imgcodecs` HDR/RGBE, or `objdetect` ArUco AprilTag helpers / barcode binarizer, include the matching verbatim license block from `licenses/`).
  3. Optional oracle-build provenance paragraph mentioning statically linked ITT notify used under **BSD-3-Clause** (elected from `GPL-2.0-only OR BSD-3-Clause`) and bundled protobuf under BSD-3-Clause in the C++ reference build only — never in BloodCV binaries.

---

## 2. Distinct License Inventory with Exact File Lists and Verbatim Texts

### 2.1 OpenCV legacy BSD-3-Clause file headers (Intel License Agreement and OpenCV License Agreement)

SPDX: `BSD-3-Clause` (legacy OpenCV license family). Retain the exact header of each ported file (copyright lines vary: Intel 2000, Willow Garage 2009, OpenCV Foundation 2013, Itseez 2015, Huawei 2020, etc.).

- `Intel License Agreement` header verbatim example (`modules/core/src/dxt.cpp:1-40`; also `lapack.cpp`/`rgbe.cpp` use the same structure with `License Agreement` title and updated copyright lines):
```
/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                        Intel License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of Intel Corporation may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/
```
- Other files use `License Agreement / For Open Source Computer Vision Library` (3-clause BSD terms, identical structure). Example copyright lines: `modules/core/src/lapack.cpp:13-15` (Intel `2000-2008`, Willow Garage `2009`), `modules/calib3d/src/upnp.cpp:13-15` (Intel `2000`, OpenCV Foundation `2013`).

- `Intel License Agreement` files across target modules (exact list, excluding files that also carry a separate third-party grant listed in §2.2+ — those keep BOTH headers):
<details><summary>Exact file list — Intel License Agreement BSD-3 headers (69 files)</summary>

| File |
| --- |
| `modules/core/src/array.cpp` |
| `modules/core/src/datastructs.cpp` |
| `modules/core/src/dxt.cpp` |
| `modules/imgproc/include/opencv2/imgproc/detail/gcgraph.hpp` |
| `modules/imgproc/src/_geom.h` |
| `modules/imgproc/src/approx.cpp` |
| `modules/imgproc/src/canny.cpp` |
| `modules/imgproc/src/connectedcomponents.cpp` |
| `modules/imgproc/src/contours.cpp` |
| `modules/imgproc/src/convhull.cpp` |
| `modules/imgproc/src/deriv.cpp` |
| `modules/imgproc/src/drawing.cpp` |
| `modules/imgproc/src/emd.cpp` |
| `modules/imgproc/src/featureselect.cpp` |
| `modules/imgproc/src/generalized_hough.cpp` |
| `modules/imgproc/src/geometry.cpp` |
| `modules/imgproc/src/grabcut.cpp` |
| `modules/imgproc/src/histogram.cpp` |
| `modules/imgproc/src/linefit.cpp` |
| `modules/imgproc/src/matchcontours.cpp` |
| `modules/imgproc/src/moments.cpp` |
| `modules/imgproc/src/shapedescr.cpp` |
| `modules/imgproc/src/subdivision2d.cpp` |
| `modules/imgproc/src/templmatch.cpp` |
| `modules/imgproc/src/utils.cpp` |
| `modules/imgcodecs/src/grfmt_base.cpp` |
| `modules/imgcodecs/src/grfmt_gdal.cpp` |
| `modules/imgcodecs/src/grfmt_gdal.hpp` |
| `modules/imgcodecs/src/grfmt_jpeg.cpp` |
| `modules/imgcodecs/src/grfmts.hpp` |
| `modules/imgcodecs/src/loadsave.cpp` |
| `modules/imgcodecs/src/precomp.hpp` |
| `modules/imgcodecs/src/utils.cpp` |
| `modules/imgcodecs/src/utils.hpp` |
| `modules/calib3d/src/calibinit.cpp` |
| `modules/calib3d/src/checkchessboard.cpp` |
| `modules/calib3d/src/quadsubpix.cpp` |
| `modules/calib3d/src/triangulate.cpp` |
| `modules/features2d/src/bagofwords.cpp` |
| `modules/features2d/src/draw.cpp` |
| `modules/features2d/src/gftt.cpp` |
| `modules/features2d/src/matchers.cpp` |
| `modules/ml/src/ann_mlp.cpp` |
| `modules/ml/src/data.cpp` |
| `modules/ml/src/em.cpp` |
| `modules/ml/src/inner_functions.cpp` |
| `modules/ml/src/nbayes.cpp` |
| `modules/ml/src/precomp.hpp` |
| `modules/ml/src/testset.cpp` |
| `modules/photo/src/arrays.hpp` |
| `modules/photo/src/denoising.cpp` |
| `modules/photo/src/fast_nlmeans_denoising_invoker.hpp` |
| `modules/photo/src/fast_nlmeans_denoising_invoker_commons.hpp` |
| `modules/photo/src/fast_nlmeans_multi_denoising_invoker.hpp` |
| `modules/photo/src/inpaint.cpp` |
| `modules/video/src/ecc.cpp` |
| `modules/video/src/kalman.cpp` |
| `modules/videoio/include/opencv2/videoio/videoio_c.h` |
| `modules/videoio/src/cap.cpp` |
| `modules/videoio/src/cap_aravis.cpp` |
| `modules/videoio/src/cap_dc1394_v2.cpp` |
| `modules/videoio/src/cap_dshow.cpp` |
| `modules/videoio/src/cap_ffmpeg.cpp` |
| `modules/videoio/src/cap_gstreamer.cpp` |
| `modules/videoio/src/cap_images.cpp` |
| `modules/videoio/src/cap_openni2.cpp` |
| `modules/videoio/src/cap_pvapi.cpp` |
| `modules/videoio/src/cap_xine.cpp` |
| `modules/videoio/src/precomp.hpp` |
</details>
- OpenCV `License Agreement / For Open Source Computer Vision Library` BSD-3 files (exact list, `321` files):
<details><summary>Exact file list — OpenCV License Agreement BSD-3 headers (321 files)</summary>

| File |
| --- |
| `modules/core/include/opencv2/core.hpp` |
| `modules/core/include/opencv2/core/affine.hpp` |
| `modules/core/include/opencv2/core/base.hpp` |
| `modules/core/include/opencv2/core/core.hpp` |
| `modules/core/include/opencv2/core/core_c.h` |
| `modules/core/include/opencv2/core/cuda.hpp` |
| `modules/core/include/opencv2/core/cuda.inl.hpp` |
| `modules/core/include/opencv2/core/cuda/block.hpp` |
| `modules/core/include/opencv2/core/cuda/border_interpolate.hpp` |
| `modules/core/include/opencv2/core/cuda/color.hpp` |
| `modules/core/include/opencv2/core/cuda/common.hpp` |
| `modules/core/include/opencv2/core/cuda/datamov_utils.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/color_detail.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/reduce.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/reduce_key_val.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/transform_detail.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/type_traits_detail.hpp` |
| `modules/core/include/opencv2/core/cuda/detail/vec_distance_detail.hpp` |
| `modules/core/include/opencv2/core/cuda/dynamic_smem.hpp` |
| `modules/core/include/opencv2/core/cuda/emulation.hpp` |
| `modules/core/include/opencv2/core/cuda/filters.hpp` |
| `modules/core/include/opencv2/core/cuda/funcattrib.hpp` |
| `modules/core/include/opencv2/core/cuda/functional.hpp` |
| `modules/core/include/opencv2/core/cuda/limits.hpp` |
| `modules/core/include/opencv2/core/cuda/reduce.hpp` |
| `modules/core/include/opencv2/core/cuda/saturate_cast.hpp` |
| `modules/core/include/opencv2/core/cuda/scan.hpp` |
| `modules/core/include/opencv2/core/cuda/simd_functions.hpp` |
| `modules/core/include/opencv2/core/cuda/transform.hpp` |
| `modules/core/include/opencv2/core/cuda/type_traits.hpp` |
| `modules/core/include/opencv2/core/cuda/utility.hpp` |
| `modules/core/include/opencv2/core/cuda/vec_distance.hpp` |
| `modules/core/include/opencv2/core/cuda/vec_math.hpp` |
| `modules/core/include/opencv2/core/cuda/vec_traits.hpp` |
| `modules/core/include/opencv2/core/cuda/warp.hpp` |
| `modules/core/include/opencv2/core/cuda/warp_reduce.hpp` |
| `modules/core/include/opencv2/core/cuda/warp_shuffle.hpp` |
| `modules/core/include/opencv2/core/cuda_stream_accessor.hpp` |
| `modules/core/include/opencv2/core/cuda_types.hpp` |
| `modules/core/include/opencv2/core/cvdef.h` |
| `modules/core/include/opencv2/core/cvstd.hpp` |
| `modules/core/include/opencv2/core/cvstd.inl.hpp` |
| `modules/core/include/opencv2/core/directx.hpp` |
| `modules/core/include/opencv2/core/eigen.hpp` |
| `modules/core/include/opencv2/core/fast_math.hpp` |
| `modules/core/include/opencv2/core/hal/hal.hpp` |
| `modules/core/include/opencv2/core/hal/intrin.hpp` |
| `modules/core/include/opencv2/core/hal/intrin_cpp.hpp` |
| `modules/core/include/opencv2/core/hal/intrin_neon.hpp` |
| `modules/core/include/opencv2/core/hal/intrin_sse.hpp` |
| `modules/core/include/opencv2/core/mat.hpp` |
| `modules/core/include/opencv2/core/mat.inl.hpp` |
| `modules/core/include/opencv2/core/matx.hpp` |
| `modules/core/include/opencv2/core/neon_utils.hpp` |
| `modules/core/include/opencv2/core/ocl.hpp` |
| `modules/core/include/opencv2/core/ocl_genbase.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_clblas.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_clfft.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_core.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_core_wrappers.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_gl.hpp` |
| `modules/core/include/opencv2/core/opencl/runtime/opencl_gl_wrappers.hpp` |
| `modules/core/include/opencv2/core/opengl.hpp` |
| `modules/core/include/opencv2/core/operations.hpp` |
| `modules/core/include/opencv2/core/optim.hpp` |
| `modules/core/include/opencv2/core/persistence.hpp` |
| `modules/core/include/opencv2/core/private.cuda.hpp` |
| `modules/core/include/opencv2/core/private.hpp` |
| `modules/core/include/opencv2/core/saturate.hpp` |
| `modules/core/include/opencv2/core/sse_utils.hpp` |
| `modules/core/include/opencv2/core/traits.hpp` |
| `modules/core/include/opencv2/core/types.hpp` |
| `modules/core/include/opencv2/core/types_c.h` |
| `modules/core/include/opencv2/core/utility.hpp` |
| `modules/core/src/algorithm.cpp` |
| `modules/core/src/alloc.cpp` |
| `modules/core/src/arithm.cpp` |
| `modules/core/src/conjugate_gradient.cpp` |
| `modules/core/src/copy.cpp` |
| `modules/core/src/cuda_gpu_mat.cpp` |
| `modules/core/src/cuda_host_mem.cpp` |
| `modules/core/src/cuda_info.cpp` |
| `modules/core/src/cuda_stream.cpp` |
| `modules/core/src/directx.cpp` |
| `modules/core/src/directx.inc.hpp` |
| `modules/core/src/downhill_simplex.cpp` |
| `modules/core/src/gl_core_3_1.cpp` |
| `modules/core/src/gl_core_3_1.hpp` |
| `modules/core/src/glob.cpp` |
| `modules/core/src/hal_internal.cpp` |
| `modules/core/src/hal_internal.hpp` |
| `modules/core/src/hal_replacement.hpp` |
| `modules/core/src/kmeans.cpp` |
| `modules/core/src/lapack.cpp` |
| `modules/core/src/lpsolver.cpp` |
| `modules/core/src/mathfuncs.cpp` |
| `modules/core/src/matmul.dispatch.cpp` |
| `modules/core/src/matmul.simd.hpp` |
| `modules/core/src/ocl.cpp` |
| `modules/core/src/opencl/runtime/opencl_clblas.cpp` |
| `modules/core/src/opencl/runtime/opencl_clfft.cpp` |
| `modules/core/src/opencl/runtime/opencl_core.cpp` |
| `modules/core/src/opencl/runtime/runtime_common.hpp` |
| `modules/core/src/opengl.cpp` |
| `modules/core/src/out.cpp` |
| `modules/core/src/parallel.cpp` |
| `modules/core/src/pca.cpp` |
| `modules/core/src/precomp.hpp` |
| `modules/core/src/rand.cpp` |
| `modules/core/src/stl.cpp` |
| `modules/core/src/system.cpp` |
| `modules/core/src/tables.cpp` |
| `modules/core/src/types.cpp` |
| `modules/core/src/umatrix.cpp` |
| `modules/imgproc/include/opencv2/imgproc.hpp` |
| `modules/imgproc/include/opencv2/imgproc/imgproc.hpp` |
| `modules/imgproc/include/opencv2/imgproc/imgproc_c.h` |
| `modules/imgproc/include/opencv2/imgproc/types_c.h` |
| `modules/imgproc/src/accum.cpp` |
| `modules/imgproc/src/bilateral_filter.dispatch.cpp` |
| `modules/imgproc/src/bilateral_filter.simd.hpp` |
| `modules/imgproc/src/blend.cpp` |
| `modules/imgproc/src/box_filter.dispatch.cpp` |
| `modules/imgproc/src/box_filter.simd.hpp` |
| `modules/imgproc/src/clahe.cpp` |
| `modules/imgproc/src/corner.avx.cpp` |
| `modules/imgproc/src/corner.cpp` |
| `modules/imgproc/src/corner.hpp` |
| `modules/imgproc/src/cornersubpix.cpp` |
| `modules/imgproc/src/demosaicing.cpp` |
| `modules/imgproc/src/distransform.cpp` |
| `modules/imgproc/src/filter.dispatch.cpp` |
| `modules/imgproc/src/filter.hpp` |
| `modules/imgproc/src/filter.simd.hpp` |
| `modules/imgproc/src/filterengine.hpp` |
| `modules/imgproc/src/floodfill.cpp` |
| `modules/imgproc/src/gabor.cpp` |
| `modules/imgproc/src/hal_replacement.hpp` |
| `modules/imgproc/src/hershey_fonts.cpp` |
| `modules/imgproc/src/hough.cpp` |
| `modules/imgproc/src/imgwarp.avx2.cpp` |
| `modules/imgproc/src/imgwarp.cpp` |
| `modules/imgproc/src/imgwarp.hpp` |
| `modules/imgproc/src/imgwarp.lasx.cpp` |
| `modules/imgproc/src/imgwarp.sse4_1.cpp` |
| `modules/imgproc/src/intersection.cpp` |
| `modules/imgproc/src/lsd.cpp` |
| `modules/imgproc/src/main.cpp` |
| `modules/imgproc/src/median_blur.dispatch.cpp` |
| `modules/imgproc/src/median_blur.simd.hpp` |
| `modules/imgproc/src/min_enclosing_triangle.cpp` |
| `modules/imgproc/src/morph.dispatch.cpp` |
| `modules/imgproc/src/morph.simd.hpp` |
| `modules/imgproc/src/precomp.hpp` |
| `modules/imgproc/src/pyramids.cpp` |
| `modules/imgproc/src/resize.avx2.cpp` |
| `modules/imgproc/src/resize.cpp` |
| `modules/imgproc/src/resize.hpp` |
| `modules/imgproc/src/resize.lasx.cpp` |
| `modules/imgproc/src/resize.sse4_1.cpp` |
| `modules/imgproc/src/rotcalipers.cpp` |
| `modules/imgproc/src/samplers.cpp` |
| `modules/imgproc/src/segmentation.cpp` |
| `modules/imgproc/src/smooth.dispatch.cpp` |
| `modules/imgproc/src/smooth.simd.hpp` |
| `modules/imgproc/src/spatialgradient.cpp` |
| `modules/imgproc/src/sumpixels.dispatch.cpp` |
| `modules/imgproc/src/sumpixels.simd.hpp` |
| `modules/imgproc/src/thresh.cpp` |
| `modules/imgcodecs/include/opencv2/imgcodecs.hpp` |
| `modules/imgcodecs/include/opencv2/imgcodecs/imgcodecs.hpp` |
| `modules/imgcodecs/include/opencv2/imgcodecs/ios.h` |
| `modules/imgcodecs/src/exif.cpp` |
| `modules/imgcodecs/src/exif.hpp` |
| `modules/imgcodecs/src/grfmt_bmp.cpp` |
| `modules/imgcodecs/src/grfmt_bmp.hpp` |
| `modules/imgcodecs/src/grfmt_exr.cpp` |
| `modules/imgcodecs/src/grfmt_exr.hpp` |
| `modules/imgcodecs/src/grfmt_gdcm.cpp` |
| `modules/imgcodecs/src/grfmt_gdcm.hpp` |
| `modules/imgcodecs/src/grfmt_hdr.cpp` |
| `modules/imgcodecs/src/grfmt_hdr.hpp` |
| `modules/imgcodecs/src/grfmt_jpeg.hpp` |
| `modules/imgcodecs/src/grfmt_jpeg2000.cpp` |
| `modules/imgcodecs/src/grfmt_jpeg2000.hpp` |
| `modules/imgcodecs/src/grfmt_pam.cpp` |
| `modules/imgcodecs/src/grfmt_pam.hpp` |
| `modules/imgcodecs/src/grfmt_png.cpp` |
| `modules/imgcodecs/src/grfmt_png.hpp` |
| `modules/imgcodecs/src/grfmt_pxm.cpp` |
| `modules/imgcodecs/src/grfmt_pxm.hpp` |
| `modules/imgcodecs/src/grfmt_sunras.hpp` |
| `modules/imgcodecs/src/grfmt_tiff.cpp` |
| `modules/imgcodecs/src/grfmt_tiff.hpp` |
| `modules/imgcodecs/src/grfmt_webp.cpp` |
| `modules/imgcodecs/src/grfmt_webp.hpp` |
| `modules/imgcodecs/src/rgbe.cpp` |
| `modules/imgcodecs/src/rgbe.hpp` |
| `modules/calib3d/include/opencv2/calib3d.hpp` |
| `modules/calib3d/include/opencv2/calib3d/calib3d.hpp` |
| `modules/calib3d/include/opencv2/calib3d/calib3d_c.h` |
| `modules/calib3d/include/opencv2/calib3d/private.hpp` |
| `modules/calib3d/src/calibration.cpp` |
| `modules/calib3d/src/calibration_base.cpp` |
| `modules/calib3d/src/circlesgrid.cpp` |
| `modules/calib3d/src/circlesgrid.hpp` |
| `modules/calib3d/src/compat_ptsetreg.cpp` |
| `modules/calib3d/src/distortion_model.hpp` |
| `modules/calib3d/src/fisheye.cpp` |
| `modules/calib3d/src/fundam.cpp` |
| `modules/calib3d/src/hal_replacement.hpp` |
| `modules/calib3d/src/homography_decomp.cpp` |
| `modules/calib3d/src/levmarq.cpp` |
| `modules/calib3d/src/main.cpp` |
| `modules/calib3d/src/precomp.hpp` |
| `modules/calib3d/src/ptsetreg.cpp` |
| `modules/calib3d/src/solvepnp.cpp` |
| `modules/calib3d/src/stereobm.cpp` |
| `modules/calib3d/src/stereosgbm.cpp` |
| `modules/calib3d/src/undistort.dispatch.cpp` |
| `modules/calib3d/src/undistort.simd.hpp` |
| `modules/calib3d/src/upnp.cpp` |
| `modules/calib3d/src/upnp.h` |
| `modules/features2d/include/opencv2/features2d.hpp` |
| `modules/features2d/include/opencv2/features2d/features2d.hpp` |
| `modules/features2d/src/akaze.cpp` |
| `modules/features2d/src/blobdetector.cpp` |
| `modules/features2d/src/dynamic.cpp` |
| `modules/features2d/src/evaluation.cpp` |
| `modules/features2d/src/feature2d.cpp` |
| `modules/features2d/src/hal_replacement.hpp` |
| `modules/features2d/src/kaze.cpp` |
| `modules/features2d/src/keypoint.cpp` |
| `modules/features2d/src/main.cpp` |
| `modules/features2d/src/precomp.hpp` |
| `modules/flann/include/opencv2/flann.hpp` |
| `modules/flann/include/opencv2/flann/flann.hpp` |
| `modules/flann/include/opencv2/flann/miniflann.hpp` |
| `modules/ml/include/opencv2/ml.hpp` |
| `modules/ml/include/opencv2/ml/ml.hpp` |
| `modules/ml/src/boost.cpp` |
| `modules/ml/src/kdtree.cpp` |
| `modules/ml/src/knearest.cpp` |
| `modules/ml/src/rtrees.cpp` |
| `modules/ml/src/svm.cpp` |
| `modules/ml/src/svmsgd.cpp` |
| `modules/ml/src/tree.cpp` |
| `modules/objdetect/include/opencv2/objdetect.hpp` |
| `modules/objdetect/include/opencv2/objdetect/detection_based_tracker.hpp` |
| `modules/objdetect/include/opencv2/objdetect/objdetect.hpp` |
| `modules/objdetect/src/cascadedetect.cpp` |
| `modules/objdetect/src/cascadedetect_convert.cpp` |
| `modules/objdetect/src/detection_based_tracker.cpp` |
| `modules/objdetect/src/hog.cpp` |
| `modules/objdetect/src/main.cpp` |
| `modules/objdetect/src/precomp.hpp` |
| `modules/photo/include/opencv2/photo.hpp` |
| `modules/photo/include/opencv2/photo/cuda.hpp` |
| `modules/photo/include/opencv2/photo/photo.hpp` |
| `modules/photo/src/align.cpp` |
| `modules/photo/src/calibrate.cpp` |
| `modules/photo/src/contrast_preserve.cpp` |
| `modules/photo/src/contrast_preserve.hpp` |
| `modules/photo/src/denoise_tvl1.cpp` |
| `modules/photo/src/denoising.cuda.cpp` |
| `modules/photo/src/hdr_common.cpp` |
| `modules/photo/src/hdr_common.hpp` |
| `modules/photo/src/merge.cpp` |
| `modules/photo/src/npr.cpp` |
| `modules/photo/src/npr.hpp` |
| `modules/photo/src/precomp.hpp` |
| `modules/photo/src/seamless_cloning.cpp` |
| `modules/photo/src/seamless_cloning.hpp` |
| `modules/photo/src/seamless_cloning_impl.cpp` |
| `modules/photo/src/tonemap.cpp` |
| `modules/video/include/opencv2/video.hpp` |
| `modules/video/include/opencv2/video/background_segm.hpp` |
| `modules/video/include/opencv2/video/tracking.hpp` |
| `modules/video/include/opencv2/video/video.hpp` |
| `modules/video/src/bgfg_KNN.cpp` |
| `modules/video/src/bgfg_gaussmix2.cpp` |
| `modules/video/src/camshift.cpp` |
| `modules/video/src/dis_flow.cpp` |
| `modules/video/src/lkpyramid.cpp` |
| `modules/video/src/optflowgf.cpp` |
| `modules/video/src/optical_flow_io.cpp` |
| `modules/video/src/precomp.hpp` |
| `modules/video/src/variational_refinement.cpp` |
| `modules/videoio/include/opencv2/videoio.hpp` |
| `modules/videoio/include/opencv2/videoio/videoio.hpp` |
| `modules/videoio/src/cap_ffmpeg_impl.hpp` |
| `modules/videoio/src/cap_mjpeg_decoder.cpp` |
| `modules/videoio/src/cap_mjpeg_encoder.cpp` |
| `modules/videoio/src/ffmpeg_codecs.hpp` |
| `modules/stitching/include/opencv2/stitching.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/autocalib.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/blenders.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/camera.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/exposure_compensate.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/matchers.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/motion_estimators.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/seam_finders.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/timelapsers.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/util.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/util_inl.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/warpers.hpp` |
| `modules/stitching/include/opencv2/stitching/detail/warpers_inl.hpp` |
| `modules/stitching/include/opencv2/stitching/warpers.hpp` |
| `modules/stitching/src/autocalib.cpp` |
| `modules/stitching/src/blenders.cpp` |
| `modules/stitching/src/camera.cpp` |
| `modules/stitching/src/exposure_compensate.cpp` |
| `modules/stitching/src/matchers.cpp` |
| `modules/stitching/src/motion_estimators.cpp` |
| `modules/stitching/src/precomp.hpp` |
| `modules/stitching/src/seam_finders.cpp` |
| `modules/stitching/src/stitcher.cpp` |
| `modules/stitching/src/timelapsers.cpp` |
| `modules/stitching/src/util.cpp` |
| `modules/stitching/src/warpers.cpp` |
| `modules/stitching/src/warpers_cuda.cpp` |
</details>

### 2.2 Berkeley SoftFloat BSD-3-Clause + fdlibm Sun permissive notices

- Files: `modules/core/src/softfloat.cpp` (SoftFloat block at `:8-41`, fdlibm notices at `:43-65`), `modules/core/include/opencv2/core/softfloat.hpp` (SoftFloat block at `:7-40`), and bundled license `modules/core/3rdparty/SoftFloat/COPYING.txt`.
- Used by: `color_lab.cpp` (`#include "opencv2/core/softfloat.hpp"` at `modules/imgproc/src/color_lab.cpp:14`) and `fixedpoint.inl.hpp` (`softdouble` for `INTER_LINEAR_EXACT` resize, `modules/imgproc/src/resize.cpp:60,794-798`). Relevant if BloodCV ports `cv.softfloat` helpers or `INTER_LINEAR_EXACT` softfloat arithmetic verbatim.
- SoftFloat verbatim (`licenses/LICENSE.softfloat-bsd3.txt`, `modules/core/3rdparty/SoftFloat/COPYING.txt`):
```

License for Berkeley SoftFloat Release 3c

John R. Hauser
2017 February 10

The following applies to the whole of SoftFloat Release 3c as well as to
each source file individually.

Copyright 2011, 2012, 2013, 2014, 2015, 2016, 2017 The Regents of the
University of California.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 1. Redistributions of source code must retain the above copyright notice,
    this list of conditions, and the following disclaimer.

 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions, and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

 3. Neither the name of the University nor the names of its contributors
    may be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
- fdlibm verbatim (both 1993 and 2004 Sun Microsystems notices, `modules/core/src/softfloat.cpp:43-65`, `licenses/LICENSE.fdlibm-sun.txt`):
```
// FDLIBM licenses:

/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

/*
 * ====================================================
 * Copyright (C) 2004 by Sun Microsystems, Inc. All rights reserved.
 *
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
```

### 2.3 Philipp Wagner BSD-3-Clause (`LDA`, `colormap` / `applyColorMap`)

- Exact files: `modules/core/src/lda.cpp:1-17` and `modules/imgproc/src/colormap.cpp:1-17`.
- Note: header line 3 says `"Released to public domain under terms of the BSD Simplified license"` followed by three BSD conditions (BSD-3-Clause text with "organization" wording). Preserve verbatim.
```
/*
 * Copyright (c) 2011. Philipp Wagner <bytefish[at]gmx[dot]de>.
 * Released to public domain under terms of the BSD Simplified license.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *   * Neither the name of the organization nor the names of its contributors
 *     may be used to endorse or promote products derived from this software
 *     without specific prior written permission.
 *
 *   See <http://www.opensource.org/licenses/bsd-license>
 */
```

### 2.4 StackBlur MIT (`modules/imgproc/src/stackblur.cpp`) — relevant to `imgproc` blur

- Exact file: `modules/imgproc/src/stackblur.cpp:4-40` (borrowed from `https://github.com/flozz/StackBlur`, adapted for OpenCV by Zihao Mu, original copyright **Mario Klingemann**).
- Applies to `cv::stackBlur` (used by `cv.stackBlur` / `blur` stack blur paths if ported). Standard `GaussianBlur`/`boxFilter` in `smooth.*` do NOT use StackBlur code.
```

/*
StackBlur - a fast almost Gaussian Blur
Theory: http://underdestruction.com/2004/02/25/stackblur-2004
The code has been borrowed from (https://github.com/flozz/StackBlur)
and adapted for OpenCV by Zihao Mu.

Below is the original copyright
*/

/*
Copyright (c) 2010 Mario Klingemann

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
 */
```

### 2.5 SIFT Rob Hess BSD-3 + expired US6711293 patent notice (and ASIFT/affine_feature BSD-3)

- SIFT files with the Rob Hess block: `modules/features2d/src/sift.dispatch.cpp:5-66` (copyright lines also at `:6-8`, patent note *"Patent US6711293 expired in March 2020."* at `:12`) and `modules/features2d/src/sift.simd.hpp:5-70` (also copyright lines at `:5-7` and block in header). Patent expired per upstream comment, **but the license condition explicitly requires retaining "the above copyright and patent notices"** — so keep the entire block verbatim (including the historical patent paragraphs) in ported SIFT files.
```
// Copyright (c) 2006-2010, Rob Hess <hess@eecs.oregonstate.edu>
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2020, Intel Corporation, all rights reserved.

/**********************************************************************************************\
 Implementation of SIFT is based on the code from http://blogs.oregonstate.edu/hess/code/sift/
 Below is the original copyright.
 Patent US6711293 expired in March 2020.

//    Copyright (c) 2006-2010, Rob Hess <hess@eecs.oregonstate.edu>
//    All rights reserved.

//    The following patent has been issued for methods embodied in this
//    software: "Method and apparatus for identifying scale invariant features
//    in an image and use of same for locating an object in an image," David
//    G. Lowe, US Patent 6,711,293 (March 23, 2004). Provisional application
//    filed March 8, 1999. Assignee: The University of British Columbia. For
//    further details, contact David Lowe (lowe@cs.ubc.ca) or the
//    University-Industry Liaison Office of the University of British
//    Columbia.

//    Note that restrictions imposed by this patent (and possibly others)
//    exist independently of and may be in conflict with the freedoms granted
//    in this license, which refers to copyright of the program, not patents
//    for any methods that it implements.  Both copyright and patent law must
//    be obeyed to legally use and redistribute this program and it is not the
//    purpose of this license to induce you to infringe any patents or other
//    property right claims or to contest validity of any such claims.  If you
//    redistribute or use the program, then this license merely protects you
//    from committing copyright infringement.  It does not protect you from
//    committing patent infringement.  So, before you do anything with this
//    program, make sure that you have permission to do so not merely in terms
//    of copyright, but also in terms of patent law.

//    Please note that this license is not to be understood as a guarantee
//    either.  If you use the program according to this license, but in
//    conflict with patent law, it does not mean that the licensor will refund
//    you for any losses that you incur if you are sued for your patent
//    infringement.

//    Redistribution and use in source and binary forms, with or without
//    modification, are permitted provided that the following conditions are
//    met:
//        * Redistributions of source code must retain the above copyright and
//          patent notices, this list of conditions and the following
//          disclaimer.
//        * Redistributions in binary form must reproduce the above copyright
//          notice, this list of conditions and the following disclaimer in
//          the documentation and/or other materials provided with the
//          distribution.
//        * Neither the name of Oregon State University nor the names of its
//          contributors may be used to endorse or promote products derived
//          from this software without specific prior written permission.

//    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
//    IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
//    TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
//    PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
//    HOLDER BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
//    EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
//    PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
//    PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
//    LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
//    NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
//    SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
\**********************************************************************************************/
```
- `modules/features2d/src/affine_feature.cpp:6-40` (`cv::AffineFeature` / ASIFT) carries an Intel / Willow Garage / **Evgeny Toropov** BSD-3 block:
```
/*********************************************************************
* Software License Agreement (BSD License)
*
*  Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
*  Copyright (C) 2008-2013, Willow Garage Inc., all rights reserved.
*  Copyright (C) 2013, Evgeny Toropov, all rights reserved.
*  Third party copyrights are property of their respective owners.
*
*  Redistribution and use in source and binary forms, with or without
*  modification, are permitted provided that the following conditions
*  are met:
*
*   * Redistributions of source code must retain the above copyright
*     notice, this list of conditions and the following disclaimer.
*   * Redistributions in binary form must reproduce the above
*     copyright notice, this list of conditions and the following
*     disclaimer in the documentation and/or other materials provided
*     with the distribution.
*   * The name of the copyright holders may not be used to endorse
*     or promote products derived from this software without specific
*     prior written permission.
*
*  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
*  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
*  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
*  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
*  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
*  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
*  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
*  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
*  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
*  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
*  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
*  POSSIBILITY OF SUCH DAMAGE.
*********************************************************************/
```

### 2.6 KAZE BSD-3 and AKAZE BSD-3 (`features2d`)

- License files in upstream tree: `modules/features2d/src/kaze/LICENSE` (index pointing to the two files), `LICENSE.KAZE`, `LICENSE.AKAZE`.
- KAZE BSD-3 (`LICENSE.KAZE`, `Copyright (c) 2012, Pablo Fernández Alcantarilla`):
```
Copyright (c) 2012, Pablo Fernández Alcantarilla
All Rights Reserved

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

    * Neither the name of the copyright holders nor the names of its contributors
      may be used to endorse or promote products derived from this software without
      specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
- AKAZE BSD-3 (`LICENSE.AKAZE`, `Copyright (c) 2014, Pablo Fernandez Alcantarilla, Jesus Nuevo`):
```
Copyright (c) 2014, Pablo Fernandez Alcantarilla, Jesus Nuevo
All Rights Reserved

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

    * Neither the name of the copyright holders nor the names of its contributors
      may be used to endorse or promote products derived from this software without
      specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
- Exact file mapping in `modules/features2d/src/kaze/` plus top-level wrappers:
  - KAZE license + header copyright `KAZE Features Copyright 2012, Pablo F. Alcantarilla`: `KAZEFeatures.cpp` (`:11-13`), `nldiffusion_functions.cpp` (`:10-12`), plus `KAZEFeatures.h`, `KAZEConfig.h`, `nldiffusion_functions.h`, `utils.h`, `TEvolution.h`, and KAZE-side code in `modules/features2d/src/kaze.cpp`.
  - AKAZE license + header copyright: `fed.cpp` (`:10-12` — note `fed.cpp` copyright year is **2013**, retain that header line verbatim if porting `fed.cpp`; `fed.cpp:21-28` also notes derivation from the *FED/FJ library from Grewenig et al.* — OpenCV distributes this file under `LICENSE.AKAZE`), `fed.h`, `akaze_diffusion.hpp`, `AKAZEFeatures.cpp`, `AKAZEFeatures.h`, `AKAZEConfig.h`, and `modules/features2d/src/akaze.cpp`.

### 2.7 FLANN BSD header text + Boost Software License 1.0 (`any.h`)

- `32` FLANN headers carry the Marius Muja / David Lowe BSD-style 2-clause text (SPDX text body is two conditions, with `THE AUTHOR ``AS IS''` wording — do not silently substitute a different 3-clause template; copy verbatim):
<details><summary>Exact FLANN header files with Muja/Lowe BSD text (32 files)</summary>

| File |
| --- |
| `modules/flann/include/opencv2/flann/all_indices.h` |
| `modules/flann/include/opencv2/flann/allocator.h` |
| `modules/flann/include/opencv2/flann/autotuned_index.h` |
| `modules/flann/include/opencv2/flann/composite_index.h` |
| `modules/flann/include/opencv2/flann/config.h` |
| `modules/flann/include/opencv2/flann/defines.h` |
| `modules/flann/include/opencv2/flann/dist.h` |
| `modules/flann/include/opencv2/flann/dynamic_bitset.h` |
| `modules/flann/include/opencv2/flann/flann_base.hpp` |
| `modules/flann/include/opencv2/flann/general.h` |
| `modules/flann/include/opencv2/flann/ground_truth.h` |
| `modules/flann/include/opencv2/flann/heap.h` |
| `modules/flann/include/opencv2/flann/hierarchical_clustering_index.h` |
| `modules/flann/include/opencv2/flann/index_testing.h` |
| `modules/flann/include/opencv2/flann/kdtree_index.h` |
| `modules/flann/include/opencv2/flann/kdtree_single_index.h` |
| `modules/flann/include/opencv2/flann/kmeans_index.h` |
| `modules/flann/include/opencv2/flann/linear_index.h` |
| `modules/flann/include/opencv2/flann/logger.h` |
| `modules/flann/include/opencv2/flann/lsh_index.h` |
| `modules/flann/include/opencv2/flann/lsh_table.h` |
| `modules/flann/include/opencv2/flann/matrix.h` |
| `modules/flann/include/opencv2/flann/nn_index.h` |
| `modules/flann/include/opencv2/flann/object_factory.h` |
| `modules/flann/include/opencv2/flann/params.h` |
| `modules/flann/include/opencv2/flann/random.h` |
| `modules/flann/include/opencv2/flann/result_set.h` |
| `modules/flann/include/opencv2/flann/sampling.h` |
| `modules/flann/include/opencv2/flann/saving.h` |
| `modules/flann/include/opencv2/flann/simplex_downhill.h` |
| `modules/flann/include/opencv2/flann/timer.h` |
| `modules/flann/src/flann.cpp` |
</details>
- Verbatim (`modules/flann/include/opencv2/flann/all_indices.h:1-27`, `licenses/LICENSE.flann-bsd.txt`):
```
/*M*********************************************************************
 * Software License Agreement (BSD License)
 *
 * Copyright 2008-2009  Marius Muja (mariusm@cs.ubc.ca). All rights reserved.
 * Copyright 2008-2009  David G. Lowe (lowe@cs.ubc.ca). All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *************************************************************************/
```
- FLANN headers with OpenCV legacy/short headers instead (e.g. `modules/flann/include/opencv2/flann/flann.hpp:1-40`, `flann.hpp`/`miniflann.hpp` Intel/OpenCV BSD-3 header — `flann/src/miniflann.cpp` and `src/flann.cpp` similarly OpenCV headers): preserve per-file headers.
- `modules/flann/include/opencv2/flann/any.h:4-10` carries the **Boost Software License, Version 1.0** (`(C) Copyright Christopher Diggins 2005-2011`, `(C) Copyright Pablo Aguilar 2005`, `(C) Copyright Kevlin Henney 2001`, adapted for FLANN by Marius Muja). Verbatim copyright lines:
  - `modules/flann/include/opencv2/flann/any.h:4-6`
  - Boost 1.0 canonical text (`licenses/LICENSE.boost-bsl1.0.txt`, from SPDX canonical `BSL-1.0.txt` referenced by `any.h:8-10`):
```
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization obtaining a copy of the software and accompanying documentation covered by this license (the "Software") to use, reproduce, display, distribute, execute, and transmit the Software, and to prepare derivative works of the Software, and to permit third-parties to whom the Software is furnished to do so, all subject to the following:

The copyright notices in the Software and this entire statement, including the above license grant, this restriction and the following disclaimer, must be included in all copies of the Software, in whole or in part, and all derivative works of the Software, unless such copies or derivative works are solely in the form of machine-executable object code generated by a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### 2.8 FAST / AGAST / BRISK / ORB / MSER + chi_table BSD-3 licenses (`features2d`)

- FAST (Edward Rosten): exact files `modules/features2d/src/fast.cpp:5-34`, `fast.hpp:5-34`, `fast.avx2.cpp` (top block), `fast_score.cpp`, `fast_score.hpp`. Verbatim:
```
Copyright (c) 2006, 2008 Edward Rosten
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

    *Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

    *Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

    *Neither the name of the University of Cambridge nor the names of
     its contributors may be used to endorse or promote products derived
     from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
```
- AGAST / OAST (Elmar Mair): exact files `modules/features2d/src/agast.cpp:6-35`, `agast_score.cpp`, `agast_score.hpp`. Verbatim:
```
Copyright (C) 2010  Elmar Mair
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

    *Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

    *Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

    *Neither the name of the University of Cambridge nor the names of
     its contributors may be used to endorse or promote products derived
     from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
```
- BRISK (ETH Autonomous Systems Lab, Stefan Leutenegger / Simon Lynen / Margarita Chli + Willow Garage): exact file `modules/features2d/src/brisk.cpp:1-35`. Verbatim:
```
/*********************************************************************
 * Software License Agreement (BSD License)
 *
 *  Copyright (C) 2011  The Autonomous Systems Lab (ASL), ETH Zurich,
 *                Stefan Leutenegger, Simon Lynen and Margarita Chli.
 *  Copyright (c) 2009, Willow Garage, Inc.
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Willow Garage nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *********************************************************************/
```
- ORB (Willow Garage): exact file `modules/features2d/src/orb.cpp:1-33`. Verbatim:
```
/*********************************************************************
* Software License Agreement (BSD License)
*
*  Copyright (c) 2009, Willow Garage, Inc.
*  All rights reserved.
*
*  Redistribution and use in source and binary forms, with or without
*  modification, are permitted provided that the following conditions
*  are met:
*
*   * Redistributions of source code must retain the above copyright
*     notice, this list of conditions and the following disclaimer.
*   * Redistributions in binary form must reproduce the above
*     copyright notice, this list of conditions and the following
*     disclaimer in the documentation and/or other materials provided
*     with the distribution.
*   * Neither the name of the Willow Garage nor the names of its
*     contributors may be used to endorse or promote products derived
*     from this software without specific prior written permission.
*
*  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
*  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
*  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
*  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
*  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
*  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
*  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
*  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
*  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
*  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
*  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
*  POSSIBILITY OF SUCH DAMAGE.
*********************************************************************/
```
- MSER (Liu Liu 2009 BSD-3): exact file `modules/features2d/src/mser.cpp:1-28`. Verbatim:
```
/* Redistribution and use in source and binary forms, with or
 * without modification, are permitted provided that the following
 * conditions are met:
 *     Redistributions of source code must retain the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer.
 *     Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials
 *     provided with the distribution.
 *     The name of Contributor may not be used to endorse or
 *     promote products derived from this software without
 *     specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
 * CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
 * INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE CONTRIBUTORS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
 * OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
 * TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
 * OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
 * OF SUCH DAMAGE.
 * Copyright (C) 2009, Liu Liu All rights reserved.
 *
 * OpenCV functions for MSER extraction
 *
 * 1. there are two different implementation of MSER, one for gray image, one for color image
 * 2. the gray image algorithm is taken from:
 *      Linear Time Maximally Stable Extremal Regions;
 *    the paper claims to be faster than union-find method;
 *    it actually get 1.5~2m/s on my centrino L7200 1.2GHz laptop.
 * 3. the color image algorithm is taken from:
 *      Maximally Stable Colour Regions for Recognition and Match;
 *    it should be much slower than gray image method ( 3~4 times );
 *    the chi_table.h file is taken directly from the paper's source code:
 *    http://users.isy.liu.se/cvl/perfo/software/chi_table.h
 *    license (BSD-like) is located in the file: 3rdparty/mscr/chi_table_LICENSE.txt
 * 4. though the name is *contours*, the result actually is a list of point set.
 */
```
- MSER color helper `chi_table.h` (`modules/features2d/3rdparty/mscr/chi_table.h`, included at `modules/features2d/src/mser.cpp:48`; license installed by `modules/features2d/CMakeLists.txt:11`): copyright `Per-Erik Forssen` 2007. Verbatim (`licenses/LICENSE.mscr-chi-table-bsd.txt`):
```
                          License Agreement
                          For chi_table.h

Copyright (C) 2007 Per-Erik Forssen, all rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  * Redistribution's of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

  * Redistribution's in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  * The name of the copyright holders may not be used to endorse or promote products
    derived from this software without specific prior written permission.

This software is provided by the copyright holders and contributors "as is" and
any express or implied warranties, including, but not limited to, the implied
warranties of merchantability and fitness for a particular purpose are disclaimed.
In no event shall the Intel Corporation or contributors be liable for any direct,
indirect, incidental, special, exemplary, or consequential damages
(including, but not limited to, procurement of substitute goods or services;
loss of use, data, or profits; or business interruption) however caused
and on any theory of liability, whether in contract, strict liability,
or tort (including negligence or otherwise) arising in any way out of
the use of this software, even if advised of the possibility of such damage.
```

### 2.9 `calib3d` geometric solver BSD-3 licenses

Note `calib3d/src/dls.cpp`, `dls.h`, `ap3p.cpp`, `ap3p.h`, `p3p.h`, `polynom_solver.cpp`, `polynom_solver.h` have no third-party license header (no copyright/license strings in file — verified by grep); only the files below carry extra permissive blocks:

- Nister 5-point solver — Bo Li 2013, ETH Zurich (`modules/calib3d/src/five-point.cpp:6-30`):
```
/*  Copyright (c) 2013, Bo Li (prclibo@gmail.com), ETH Zurich
    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:
        * Redistributions of source code must retain the above copyright
          notice, this list of conditions and the following disclaimer.
        * Redistributions in binary form must reproduce the above copyright
          notice, this list of conditions and the following disclaimer in the
          documentation and/or other materials provided with the distribution.
        * Neither the name of the copyright holder nor the
          names of its contributors may be used to endorse or promote products
          derived from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
    ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
    WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY
    DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
    (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
    LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
    ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
    SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
```
- P3P solver from PoseLib (copyright Viktor Larsson 2020; author lines Yaqing Ding / Mark Shachkov at `p3p.cpp:38-41`) — exact files `modules/calib3d/src/p3p.cpp:10-36` and `modules/calib3d/src/usac/bundle.cpp:1-27`:
```
// Copyright (c) 2020, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL <COPYRIGHT HOLDER> BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
- IPPE planar pose — Toby Collins 2017 (`modules/calib3d/src/ippe.cpp:7-34` and `modules/calib3d/src/ippe.hpp` header block):
```
/*============================================================================

Copyright 2017 Toby Collins
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this
   list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
```
- SQPnP — George Terzakis 2020 (`modules/calib3d/src/sqpnp.cpp:14-44` and `modules/calib3d/src/sqpnp.hpp` block). Note `#ifdef HAVE_EIGEN` at `sqpnp.cpp:49` — `HAVE_EIGEN` is `#undef` in reference `cvconfig.h`, so port the non-Eigen solver branch if matching the reference build:
```
/*
BSD 3-Clause License

Copyright (c) 2020, George Terzakis
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
```
- USAC DLS P3P — Czech Technical University / Daniel Barath (`modules/calib3d/src/usac/dls_solver.cpp:5-38`):
```
// Copyright (C) 2019 Czech Technical University.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above
//       copyright notice, this list of conditions and the following
//       disclaimer in the documentation and/or other materials provided
//       with the distribution.
//
//     * Neither the name of Czech Technical University nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Please contact the author of this library if you have any questions.
// Author: Daniel Barath (barath.daniel@sztaki.mta.hu)
// Modification: Maksym Ivashechkin (ivashmak@cmp.felk.cvut.cz)
```
- RHO homography — Olexa Bilaniuk, Hamid Bazargani & Robert Laganiere 2014 (`modules/calib3d/src/rho.cpp:1-36`, `modules/calib3d/src/rho.h:1-...`):
```
/*
  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.

  By downloading, copying, installing or using the software you agree to this license.
  If you do not agree to this license, do not download, install,
  copy or use the software.


                          BSD 3-Clause License

 Copyright (C) 2014, Olexa Bilaniuk, Hamid Bazargani & Robert Laganiere, all rights reserved.

 Redistribution and use in source and binary forms, with or without modification,
 are permitted provided that the following conditions are met:

   * Redistribution's of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

   * Redistribution's in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.

   * The name of the copyright holders may not be used to endorse or promote products
     derived from this software without specific prior written permission.

 This software is provided by the copyright holders and contributors "as is" and
 any express or implied warranties, including, but not limited to, the implied
 warranties of merchantability and fitness for a particular purpose are disclaimed.
 In no event shall the Intel Corporation or contributors be liable for any direct,
 indirect, incidental, special, exemplary, or consequential damages
 (including, but not limited to, procurement of substitute goods or services;
 loss of use, data, or profits; or business interruption) however caused
 and on any theory of liability, whether in contract, strict liability,
 or tort (including negligence or otherwise) arising in any way out of
 the use of this software, even if advised of the possibility of such damage.
*/
```

### 2.10 `imgcodecs` HDR / RGBE and `color_lab.cpp` attribution notices

- HDR RGBE reader/writer: `modules/imgcodecs/src/rgbe.cpp:1-41` and `rgbe.hpp:1-41` carry the OpenCV BSD-3 header; `rgbe.cpp:50-68` and `rgbe.hpp:46-48` carry additional attribution comments:
  - `modules/imgcodecs/src/rgbe.cpp:50-62`: *"This file contains code to read and write four byte rgbe file format developed by Greg Ward ... This code is intended as a skeleton so feel free to modify it to suit your needs."* and *"posted to http://www.graphics.cornell.edu/~bjw/ written by Bruce Walter (bjw@graphics.cornell.edu) 5/26/95 based on code written by Greg Ward"*.
  - Verbatim from `modules/imgcodecs/src/rgbe.cpp:50-68`:
    ```text
    // This file contains code to read and write four byte rgbe file format
    // developed by Greg Ward.  It handles the conversions between rgbe and
    // pixels consisting of floats.  The data is assumed to be an array of floats.
    // By default there are three floats per pixel in the order red, green, blue.
    // (RGBE_DATA_??? values control this.)  Only the minimal header reading and
    // writing is implemented.  Each routine does error checking and will return
    // a status value as defined below.  This code is intended as a skeleton so
    // feel free to modify it to suit your needs.
    
    // Some opencv specific changes have been added:
    // inline define specified, error handler uses CV_Error,
    // defines changed to work in bgr color space.
    //
    // posted to http://www.graphics.cornell.edu/~bjw/
    // written by Bruce Walter  (bjw@graphics.cornell.edu)  5/26/95
    // based on code written by Greg Ward
    
    #define INLINE inline
    ```
  - Retain these attribution lines plus the Intel/Willow BSD-3 header (`licenses/LICENSE.opencv-intel-bsd.txt`) if porting `cv.imgcodecs` Radiance `.hdr` support (`grfmt_hdr.cpp`).
- Lab conversion notice (`modules/imgproc/src/color_lab.cpp:5-9`, `licenses/LICENSE.color-lab-notice.txt`, inside an Apache-2.0-headered file):
```
/********************************* COPYRIGHT NOTICE *******************************\
  The function for RGB to Lab conversion is based on the MATLAB script
  RGB2Lab.m translated by Mark Ruzon from C code by Yossi Rubner, 23 September 1997.
  See the page [http://vision.stanford.edu/~ruzon/software/rgblab.html]
\**********************************************************************************/
```

### 2.11 `objdetect` AprilTag BSD-2 and Barcode ZXing/Tencent notices

- AprilTag quad threshold files (exact 6 files, all under `modules/objdetect/src/aruco/apriltag/`):
  - `modules/objdetect/src/aruco/apriltag/apriltag_quad_thresh.cpp:1-12` (also `:18-20` notes fixed-point 16-bit 1-fractional-bit representation and `<32768` size limit — useful for porting!)
  - `modules/objdetect/src/aruco/apriltag/apriltag_quad_thresh.hpp:1-12`
  - `modules/objdetect/src/aruco/apriltag/unionfind.hpp:1-12`
  - `modules/objdetect/src/aruco/apriltag/zarray.hpp:1-12`
  - `modules/objdetect/src/aruco/apriltag/zmaxheap.cpp:1-12`
  - `modules/objdetect/src/aruco/apriltag/zmaxheap.hpp:1-12`
- Upstream AprilTag (`https://github.com/AprilRobotics/apriltag`) is licensed under **BSD-2-Clause** (The Regents of the University of Michigan; developed in the APRIL Robotics Lab under direction of Edwin Olson). These OpenCV files carry the verbatim header below (`licenses/LICENSE.apriltag-header.txt`) and reference licensing terms without reproducing the BSD-2 grant paragraph inline; pair `licenses/LICENSE.apriltag-header.txt` with `licenses/LICENSE.bsd-2-clause.txt` (canonical BSD-2 terms reproduced below) if porting these files:
```
// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2013-2016, The Regents of The University of Michigan.
//
// This software was developed in the APRIL Robotics Lab under the
// direction of Edwin Olson, ebolson@umich.edu. This software may be
// available under alternative licensing terms; contact the address above.
//
// The views and conclusions contained in the software and documentation are those
// of the authors and should not be interpreted as representing official policies,
```
```
BSD 2-Clause License

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
- Barcode ZXing notice: `modules/objdetect/src/barcode_decoder/common/hybrid_binarizer.cpp:1-4` and `hybrid_binarizer.hpp:1-4` — Apache-2.0 (already in root `LICENSE`), keep ZXing attribution lines verbatim (`licenses/LICENSE.zxing-notice.txt`):
```
// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Modified from ZXing. Copyright ZXing authors.
```
- Barcode WeChat / Certseeds copyright headers (files carry the OpenCV 3-line Apache-2.0 header plus these copyright lines; retain copyright lines if ported):
  - `modules/objdetect/src/barcode.cpp:4` — `// Copyright (c) 2020-2021 darkliang wangberlinT Certseeds` (same line 4 in `modules/objdetect/src/barcode_decoder/{abs_decoder.cpp,abs_decoder.hpp,ean13_decoder.cpp,ean13_decoder.hpp,ean8_decoder.cpp,ean8_decoder.hpp,upcean_decoder.cpp,upcean_decoder.hpp,common/utils.cpp,common/utils.hpp}` and `barcode_detector/{bardetect.cpp,bardetect.hpp}`).
  - `super_scale.cpp:4-6` (`modules/objdetect/src/barcode_decoder/common/super_scale.cpp:4-6` and `.hpp`, DNN-dependent WeChat QR super-resolution wrapper):
```
//
// Tencent is pleased to support the open source community by making WeChat QRCode available.
// Copyright (C) 2020 THL A29 Limited, a Tencent company. All rights reserved.
```

### 2.12 Other permissive notices outside the initial 12-module core/imgproc/imgcodecs/calib3d/features2d port scope (documented for completeness)

- `modules/core/src/intel_gpu_gemm.inl.hpp:1-23` — MIT (`Copyright 2015-2017 Philippe Tillet`, `Copyright (c) 2017, Intel Corporation`), OpenCL only (`#ifdef HAVE_OPENCL` at line 25; reference build has `WITH_OPENCL=OFF`). Not used for CPU `cv.gemm`. Verbatim in `licenses/LICENSE.intel-gpu-gemm-mit.txt`.
```
/*
* Copyright 2015-2017 Philippe Tillet
* Copyright (c) 2017, Intel Corporation
*
* Permission is hereby granted, free of charge, to any person obtaining
* a copy of this software and associated documentation files
* (the "Software"), to deal in the Software without restriction,
* including without limitation the rights to use, copy, modify, merge,
* publish, distribute, sublicense, and/or sell copies of the Software,
* and to permit persons to whom the Software is furnished to do so,
* subject to the following conditions:
*
* The above copyright notice and this permission notice shall be
* included in all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
```
- `modules/core/include/opencv2/core/opencl/runtime/opencl_svm_hsa_extension.hpp:14-35` — Khronos MIT-style Materials license (`Copyright (c) 2008-2013 The Khronos Group Inc.`), extract from AMD APP SDK `cl_ext.h`, only under `HAVE_OPENCL_SVM`. Verbatim in `licenses/LICENSE.khronos-opencl-mit.txt`.
```
/*******************************************************************************
 * Copyright (c) 2008-2013 The Khronos Group Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and/or associated documentation files (the
 * "Materials"), to deal in the Materials without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Materials, and to
 * permit persons to whom the Materials are furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Materials.
 *
 * THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * MATERIALS OR THE USE OR OTHER DEALINGS IN THE MATERIALS.
 ******************************************************************************/
```
- `modules/dnn/src/math_utils.hpp:5-25` — Apache-2.0 Kaldi notice (`Copyright 2009-2011 Ondrej Glembek; Microsoft Corporation; Yanmin Qian; Jan Silovsky; Saarland University`, borrowed from `kaldi-asr/kaldi` `src/base/kaldi-math.h`). Full verbatim block in `licenses/`? It is also recorded here verbatim:
  ```text
  // Code is borrowed from https://github.com/kaldi-asr/kaldi/blob/master/src/base/kaldi-math.h
  
  // base/kaldi-math.h
  
  // Copyright 2009-2011  Ondrej Glembek;  Microsoft Corporation;  Yanmin Qian;
  //                      Jan Silovsky;  Saarland University
  //
  // See ../../COPYING for clarification regarding multiple authors
  //
  // Licensed under the Apache License, Version 2.0 (the "License");
  // you may not use this file except in compliance with the License.
  // You may obtain a copy of the License at
  //
  //  http://www.apache.org/licenses/LICENSE-2.0
  //
  // THIS CODE IS PROVIDED *AS IS* BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  // KIND, EITHER EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION ANY IMPLIED
  // WARRANTIES OR CONDITIONS OF TITLE, FITNESS FOR A PARTICULAR PURPOSE,
  // MERCHANTABLITY OR NON-INFRINGEMENT.
  // See the Apache 2 License for the specific language governing permissions and
  // limitations under the License.
  ```
- `modules/dnn/src/darknet/darknet_io.hpp:44-70` and `darknet_io.cpp` — MIT Darknet (`Copyright (c) 2017 Joseph Redmon`). Verbatim:
```text
/*M///////////////////////////////////////////////////////////////////////////////////////
//MIT License
//
//Copyright (c) 2017 Joseph Redmon
//
//Permission is hereby granted, free of charge, to any person obtaining a copy
//of this software and associated documentation files (the "Software"), to deal
//in the Software without restriction, including without limitation the rights
//to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//copies of the Software, and to permit persons to whom the Software is
//furnished to do so, subject to the following conditions:
//
//The above copyright notice and this permission notice shall be included in all
//copies or substantial portions of the Software.
//
//THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//SOFTWARE.
//
//M*/
```
  Also saved verbatim in `licenses/LICENSE.darknet-mit.txt` (indexed in `licenses/INDEX.md`).
- `modules/dnn/src/vkcom/` (e.g. `modules/dnn/src/vkcom/src/context.cpp:5-23`) — BSD-3-Clause Tencent **ncnn** notice (borrowed from `https://github.com/Tencent/ncnn/blob/20230223/src/gpu.cpp`, adapted by Zihao Mu). Only compiled under `#ifdef HAVE_VULKAN` (off in reference build). Verbatim in `licenses/LICENSE.dnn-vkcom-ncnn-bsd3.txt`:
```
/*
The code has been borrowed from ncnn inference engine (https://github.com/Tencent/ncnn/blob/20230223/src/gpu.cpp)
and adapted for OpenCV by Zihao Mu.
Below is the original copyright:
*/

// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2018 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
```
- `modules/gapi/src/3rdparty/vasot/` — MIT Intel 2018-2019 (`licenses/LICENSE.gapi-vasot-mit.txt`); `gapi` is not a BloodCV target module.
- `modules/videoio/src/cap_winrt/*` (6 files: `CaptureFrameGrabber.cpp`, `CaptureFrameGrabber.hpp`, `MFIncludes.hpp`, `MediaSink.hpp`, `MediaStreamSink.cpp`, `MediaStreamSink.hpp`) — MIT Microsoft (`licenses/LICENSE.cap-winrt-mit.txt`); Windows WinRT-only backend, not built on Linux and not ported.
- `modules/videoio/src/cap_v4l.cpp:1-35` — early V4L contributed code header (Magnus Lundin `2003-03-12`, patches by Travis Wood `2004`, OpenCV 0.9.6 origin) followed by OpenCV license terms later in file; `videoio` V4L2 path is C++ backend glue using Linux V4L2 ioctl (`/dev/video*`), not needed for pure-Blood matrix/image ops.
- `ts` test framework (`modules/ts/src/ts_gtest.cpp`, `ts/include/opencv2/ts/ts_gtest.h`) embeds Google **GoogleTest** under BSD-3-Clause (`Copyright 2005, Google Inc.`, `Copyright 2008, Google Inc.`). Only test harness; BloodCV uses `blood test`, never ports gtest.

---

## 3. Bundled `3rdparty/` Licenses and Reference Oracle Build Linkage

Table of bundled upstream licenses (copied verbatim into `licenses/3rdparty/`) and whether they are actually used in the reference build on this machine:

| Bundled library | Upstream license path | License | Reference oracle build status (`ldd` / CMake / `cvconfig.h` evidence) | BloodCV native status |
| --- | --- | --- | --- | --- |
| protobuf | `3rdparty/protobuf/LICENSE` | BSD-3-Clause (`Copyright 2008 Google Inc.`, verbatim file `licenses/3rdparty/LICENSE.protobuf-bsd3.txt`) | Built from bundled source (`BUILD_PROTOBUF:BOOL=ON`, `Protobuf_VERSION:INTERNAL=3.19.1`); statically linked into `libopencv_dnn.so` (no external libprotobuf in `ldd libopencv_dnn.so`) | Not linked or ported (BloodCV native code never links OpenCV or protobuf C++). Only needed if DNN Caffe/protobuf FileStorage parser is ported from protobuf code — BloodCV `FileStorage` is native. |
| ittnotify | `3rdparty/ittnotify/include/ittnotify.h:4` | Dual `GPL-2.0-only OR BSD-3-Clause` (BloodCV elects BSD-3-Clause) | Statically linked into reference `libopencv_core.so` (`OPENCV_WITH_ITT=1`, local `__itt_*` symbols in `nm`) for tracing only | Never compiled, linked, or called by BloodCV. Mention BSD-3-Clause election in oracle build notes only. |
| libjpeg / libjpeg-turbo | `3rdparty/libjpeg-turbo/LICENSE.md`, `3rdparty/libjpeg/LICENSE*` | libjpeg-turbo: IJG + BSD-3-Clause + zlib (`licenses/3rdparty/LICENSE.libjpeg-turbo.txt`); bundled classic `3rdparty/libjpeg` is IJG BSD-like | Reference links **system** `/usr/lib/libjpeg.so` -> `libjpeg.so.8` (libjpeg-turbo **3.2.1**, `JPEG_LIB_VERSION=80`, `LIBJPEG_TURBO_VERSION 3.2.1` in `/usr/include/jconfig.h:4,7`). Bundled `libjpeg` not compiled. | Pure-Blood `image.jpeg` (MIT) or native BloodCV decoder — no C library linked. |
| libpng | `3rdparty/libpng/LICENSE` | libpng-2.0 license (zlib-like) — `licenses/3rdparty/LICENSE.libpng.txt` | Reference links **system** `libpng16.so.16` (`pkg-config libpng` = `1.6.59`); bundled `libpng` not compiled. `SPNG` not enabled (`grfmt_spng.cpp` present but `SPng` codec disabled without libspng target). | Pure-Blood `image.png` / native BloodCV PNG — no C library linked. |
| zlib / zlib-ng | `3rdparty/zlib/LICENSE`, `3rdparty/zlib-ng/LICENSE.md` | zlib license — `licenses/3rdparty/LICENSE.zlib.txt` | Reference links **system** `libz.so.1` (`pkg-config zlib` reports `1.3.1.zlib-ng` on this host) for `core`/`imgcodecs`/`dnn` | Blood `std.compress` / pure-Blood zlib inflate used by `pkg/image`; zlib license notice retained via `licenses/3rdparty/LICENSE.zlib.txt` only if porting zlib C code (we do not). |
| libwebp | `3rdparty/libwebp/COPYING` | BSD-3-Clause (`licenses/3rdparty/LICENSE.libwebp.txt`) | Reference links **system** `libwebp.so.7` + `libwebpmux` + `libwebpdemux` (`libwebp` `1.6.0` via pkg-config). | Pure-Blood `image.webp` / native — no C library linked. |
| libtiff | `3rdparty/libtiff/LICENSE.md` | libtiff MIT-like license (`licenses/3rdparty/LICENSE.libtiff.txt`) | Reference links **system** `libtiff.so.6` (`4.7.2`), which transitively pulls `libdeflate`, `libjbig`, `liblzma`, `libzstd` (system shared libs). | No libtiff linked (BloodCV does not yet target TIFF; if added, implement natively). |
| OpenJPEG | `3rdparty/openjpeg/LICENSE` | BSD-2-Clause (`licenses/3rdparty/LICENSE.openjpeg-bsd2.txt`) | Reference links **system** `libopenjp2.so.7` (`openjpeg-2.5` cmake dir) for JPEG2000 (`HAVE_OPENJPEG` branch at `grfmt_jpeg2000_openjpeg.cpp`); Jasper path (`grfmt_jpeg2000.cpp:45 #ifdef HAVE_JASPER`) is NOT active (no Jasper in `ldd`). | No JPEG2000 in initial scope; no C library linked. |
| OpenEXR | `3rdparty/openexr/LICENSE` | BSD-3-Clause (`licenses/3rdparty/LICENSE.openexr-bsd3.txt`) | Reference links **system** `libOpenEXR-3_5.so.34` (`HAVE_OPENEXR`), with transitive `libIlmThread`, `libIex`, `libOpenEXRCore`, `libopenjph`. | EXR not in initial BloodCV codec scope; no C library linked. |
| libavif | External system `libavif` (`/usr/lib/libavif.so.16`, source not in `3rdparty/`) | BSD-2-Clause (libavif upstream) | Reference links **system** `libavif.so.16` via `grfmt_avif.cpp`; `ldd` shows transitive `libyuv`, `libdav1d` (BSD-2), `librav1e` (BSD-2), `libSvtAv1Enc` (BSD-3), `libaom` (BSD-2). All dynamically linked system libraries, permissive licenses. | No AVIF decoder in BloodCV scope; no C library linked. |
| libspng | `3rdparty/libspng/LICENSE` | BSD-2-Clause (`Copyright (c) 2018-2023, Randy`, `licenses/3rdparty/LICENSE.libspng-bsd2.txt`) | Not used (`WITH_SPNG` off / `libpng` used instead — verified by `ldd` and CMake `PNG_LIBRARY_RELEASE`). | Not used. |
| quirc | `3rdparty/quirc/LICENSE` | ISC (`Copyright (C) 2010-2012 Daniel Beer`, `licenses/LICENSE.quirc-isc.txt`) | **NOT compiled**: `/* #undef HAVE_QUIRC */` in `opencv-build/cvconfig.h`; `ldd libopencv_objdetect.so` has no libquirc and `nm` has no quirc symbols. (`modules/objdetect/CMakeLists.txt:15-18` would link static `quirc` only `if(HAVE_QUIRC)`.) | BloodCV native QR decoder must be original BloodCV code (or port OpenCV `qrcode.cpp` non-quirc paths) — if quirc C code were ever ported, ISC notice must be retained. |
| DLPack / FlatBuffers | `3rdparty/dlpack/LICENSE`, `3rdparty/flatbuffers/LICENSE.txt` | Both Apache-2.0 (`licenses/3rdparty/LICENSE.dlpack-apache2.txt`, `LICENSE.flatbuffers-apache2.txt`) | Bundled headers used in DNN tensor/file format interfaces; headers only / permissive Apache-2.0. | Covered by Apache-2.0 if any DNN interface code is ported. |
| OpenCL headers | `3rdparty/include/opencl/LICENSE.txt` | Apache-2.0 (Khronos OpenCL-Headers — check file header if ever used) | Not compiled in reference build (`WITH_OPENCL=OFF`); BloodCV forbids FFI in `cv` core. | Not used. |

System `libz` note: on this host `/usr/lib/libz.so.1` reports `pkg-config` version `1.3.1.zlib-ng` (zlib-ng built with zlib compatibility ABI, zlib license). BloodCV native code links none of these libraries.

## 4. Attribution Checklist for Ported BloodCV Files

1. **Keep each ported file's exact original header copyright lines.** Do not strip Intel `2000`, Willow Garage `2009`, OpenCV Foundation `2013`, Itseez `2015`, Huawei `2020`, or named contributor copyright lines, and never drop `Third party copyrights are property of their respective owners.` when present in a legacy header.
2. **License header per file:** If source file has the 3-line Apache-2.0 header, retain a Blood comment equivalent (`// Ported from OpenCV ... Licensed under Apache License 2.0 (see LICENSE)` plus original copyright notices). If source file has a legacy BSD-3 header (`Intel License Agreement` or `License Agreement / For Open Source Computer Vision Library`), retain that file's copyright lines and BSD-3 conditions (or point to the retained verbatim BSD-3 text block for the module in `THIRD_PARTY_NOTICES.md` — retaining full BSD-3 text in each ported source file is the safest and matches upstream practice).
3. **Extra embedded blocks always travel with the ported functions** (they are NOT optional even when the file top says OpenCV license):
   - `softfloat` SoftFloat BSD-3 + fdlibm Sun notices; `stackblur.cpp` Mario Klingemann MIT; `colormap.cpp`/`lda.cpp` Philipp Wagner BSD-3;
   - `kaze/*` KAZE/AKAZE BSD-3 blocks + `LICENSE.KAZE`/`LICENSE.AKAZE` texts; `mser.cpp` Liu Liu + `chi_table` Forssen BSD-3;
   - `sift.*` Rob Hess copyright + patent text + BSD-3 block (patent notice retained even though US6711293 expired March 2020);
   - `brisk.cpp`, `orb.cpp`, `fast*.{cpp,hpp}`, `agast*.{cpp,hpp}`, `affine_feature.cpp` BSD-3 blocks;
   - FLANN Muja/Lowe BSD block + `any.h` Boost 1.0 notice + BSL-1.0 text if FLANN `any` logic is ported;
   - `five-point.cpp`, `p3p.cpp`/`bundle.cpp` (keep literal `<COPYRIGHT HOLDER>` text as written), `ippe.*`, `sqpnp.*`, `usac/dls_solver.cpp`, `rho.*` BSD-3 blocks;
   - `color_lab.cpp` Ruzon/Rubner notice (`:5-9`); `rgbe.cpp`/`rgbe.hpp` Greg Ward / Bruce Walter attribution lines;
   - `aruco/apriltag/*` University of Michigan header (`LICENSE.apriltag-header.txt` + BSD-2 terms); `barcode_decoder` ZXing and darkliang Certseeds copyright lines.
4. **Parent `THIRD_PARTY_NOTICES.md` merge action:** keep existing sections intact; add (a) a subsection noting legacy OpenCV BSD-3 headers with verbatim text from `licenses/LICENSE.opencv-intel-bsd.txt`, (b) subsections with the verbatim license texts from this document / `licenses/*.txt` for every module/algorithm BloodCV actually ports, and (c) an oracle-build-only provenance paragraph covering ITT notify under its BSD-3-Clause license option (explicitly elected from `GPL-2.0-only OR BSD-3-Clause`) and protobuf BSD-3-Clause (for bundled DNN build).

