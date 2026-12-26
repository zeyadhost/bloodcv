#!/usr/bin/env python3
"""Sync verified core statuses from passing differential reports into `inventory/status_core.json`
and regenerate `PORTING.md` via `tools/gen_inventory.py --update-status`.

Only overloads that were ACTUALLY invoked by the C++ oracle handlers for an op are marked `verified`.
Partial implementations and untested overloads retain a separate scope note.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Oracle op -> exact overload entries that the C++ oracle handler actually calls.
CORE_OVERLOAD_MAP = {
    "core.transpose": [
        ("core:cv:transpose#0", "cv.transpose"),
    ],
    "core.flip": [
        ("core:cv:flip#0", "cv.flip"),
    ],
    "core.rotate": [
        ("core:cv:rotate#0", "cv.rotate"),
    ],
    "core.repeat": [
        ("core:cv:repeat#1", "cv.repeat"),
    ],
    "core.copyTo": [
        ("core:cv:cv::Mat::copyTo#1", "cv.copy_to_mask"),
    ],
    "core.setTo": [
        ("core:cv:cv::Mat::setTo#0", "cv.Mat.set_to"),
    ],
    "core.setIdentity": [
        ("core:cv:setIdentity#0", "cv.Mat.set_identity"),
    ],
    "core.convertTo": [
        ("core:cv:cv::Mat::convertTo#0", "cv.convert_to"),
    ],
    "core.convertScaleAbs": [
        ("core:cv:convertScaleAbs#0", "cv.convert_scale_abs"),
    ],
    "core.split": [
        ("core:cv:split#0", "cv.split"),
    ],
    "core.merge": [
        ("core:cv:merge#0", "cv.merge"),
    ],
    "core.extractChannel": [
        ("core:cv:extractChannel#0", "cv.extract_channel"),
    ],
    "core.insertChannel": [
        ("core:cv:insertChannel#0", "cv.insert_channel"),
    ],
    "core.randu": [
        ("core:cv:randu#1", "cv.randu"),
    ],
    "core.randn": [
        ("core:cv:randn#0", "cv.randn"),
    ],
    "core.randShuffle": [
        ("core:cv:randShuffle#0", "cv.Rng.rand_shuffle"),
    ],
    "core.magnitude": [
        ("core:cv:magnitude#0", "cv.magnitude"),
    ],
    "core.phase": [
        ("core:cv:phase#0", "cv.phase"),
    ],
    "core.cartToPolar": [
        ("core:cv:cartToPolar#0", "cv.cart_to_polar"),
    ],
    "core.polarToCart": [
        ("core:cv:polarToCart#0", "cv.polar_to_cart"),
    ],
}



CORE_FILES = {
    "cv.transpose": ["src/core/layout.blood"],
    "cv.flip": ["src/core/layout.blood"],
    "cv.rotate": ["src/core/layout.blood"],
    "cv.repeat": ["src/core/layout.blood"],
    "cv.copy_to_mask": ["src/core/copy.blood"],
    "cv.Mat.set_to": ["src/core/setto.blood"],
    "cv.Mat.set_identity": ["src/core/setto.blood"],
    "cv.convert_to": ["src/core/convert.blood"],
    "cv.convert_scale_abs": ["src/core/convert.blood"],
    "cv.split": ["src/core/layout.blood"],
    "cv.merge": ["src/core/layout.blood"],
    "cv.extract_channel": ["src/core/layout.blood"],
    "cv.insert_channel": ["src/core/layout.blood"],
    "cv.randu": ["src/core/rng.blood"],
    "cv.randn": ["src/core/rng.blood"],
    "cv.Rng.rand_shuffle": ["src/core/rng.blood"],
    "cv.magnitude": ["src/core/polar.blood"],
    "cv.phase": ["src/core/polar.blood"],
    "cv.cart_to_polar": ["src/core/polar.blood"],
    "cv.polar_to_cart": ["src/core/polar.blood"],
}


CORE_OVERLOAD_MAP.update({    "core.add": [
        ("core:cv:add#0", "cv.add", "exact", ["core.addScalar"], "Matrix-matrix add and scalar-operand forms both differential-verified (core.add, core.addScalar)."),
    ],
    "core.subtract": [
        ("core:cv:subtract#0", "cv.subtract", "exact", ["core.subtractScalar", "core.subtractScalarFrom"], "Matrix-matrix, subtractScalar, and subtract-from-scalar forms all verified on this overload."),
    ],
    "core.multiply": [
        ("core:cv:multiply#0", "cv.multiply", "float", ["core.multiplyScalar"], "Matrix-matrix and scalar multiply verified (integer outputs exact, float scaling/depth promotion per upstream)."),
    ],
    "core.divide": [
        ("core:cv:divide#0", "cv.divide", "float", ["core.divideScalar"], "Matrix-matrix and scalar divide verified; divide#1 (scale/src2 overload) not claimed."),
    ],
    "core.scaleAdd": [("core:cv:scaleAdd#0", "cv.scale_add", "float", [], "")],
    "core.addWeighted": [("core:cv:addWeighted#0", "cv.add_weighted", "float", [], "")],
    "core.absdiff": [
        ("core:cv:absdiff#0", "cv.absdiff", "exact", ["core.absdiffScalar"], "Array-array and Scalar-operand absdiff both verified (oracle absdiffScalar passes Scalar via InputArray to absdiff#0)."),
    ],
    "core.bitwise_and": [("core:cv:bitwise_and#0", "cv.bitwise_and", "exact", [], "Includes masks (CV_8U/CV_8S), strided ROIs, preallocated dst, and malformed-input error codes.")],
    "core.bitwise_or": [("core:cv:bitwise_or#0", "cv.bitwise_or", "exact", [], "Includes masks, strided ROIs, preallocated dst, and error-code parity.")],
    "core.bitwise_xor": [("core:cv:bitwise_xor#0", "cv.bitwise_xor", "exact", [], "Includes masks, strided ROIs, preallocated dst, and error-code parity.")],
    "core.compare": [("core:cv:compare#0", "cv.compare", "exact", [], "All CMP_* codes and scalar-like checkScalar operand forms verified.")],
    "core.inRange": [("core:cv:inRange#0", "cv.in_range", "exact", [], "")],
    "core.min": [
        ("core:cv:min#9", "cv.min", "exact", [], "const Mat& overload (cv::min resolved to #9 by C++ overload resolution for Mat, Mat, Mat). Scalar forms also tested on #8 via core.minScalar."),
    ],
    "core.max": [
        ("core:cv:max#9", "cv.max", "exact", [], "const Mat& overload (cv::max resolved to #9 for Mat, Mat, Mat)."),
    ],
    "core.sqrt": [
        ("core:cv:sqrt#3", "cv.sqrt", "float", [], "Free function void sqrt(InputArray, OutputArray) (#3, not Quat sqrt). Tested on CV_32F/CV_64F; upstream non-integer sqrt on integer/16F is UB (TESTING.md)."),
    ],
    "core.pow": [
        ("core:cv:pow#0", "cv.pow", "float", [], "Non-integer power on CV_32F/CV_64F (exact upstream AVX2 log/exp/invSqrt SIMD-vs-scalar models), integer powers with non-overflowing defined domain; upstream UB domains (integer non-integer pointer reinterpretation, INT_MIN negative power) excluded and documented in TESTING.md."),
    ],
    "core.exp": [
        ("core:cv:exp#4", "cv.exp", "float", [], "void exp(InputArray, OutputArray) (#4). Exact upstream AVX2 exp32f/exp64f polynomial+table model including SIMD/scalar split and NaN/Inf semantics."),
    ],
    "core.log": [
        ("core:cv:log#5", "cv.log", "float", [], "void log(InputArray, OutputArray) (#5). Exact upstream AVX2 log32f/log64f bit-level table+polynomial model (including negative/zero/subnormal/Inf/NaN bit semantics)."),
    ],
    "core.absMat": [
        ("core:cv:abs#0", "cv.abs_mat", "exact", [], "Oracle executes o[0] = cv::Mat(cv::abs(i.at(0))) (MatExpr abs(const Mat&) #0 evaluated); lazy MatExpr overloads not claimed."),
    ],
    "core.patchNaNs": [
        ("core:cv:patchNaNs#0", "cv.patch_nans", "float", [], "Oracle clones src then calls cv::patchNaNs in place; Blood patch_nans(src, dst, val) mirrors that on non-aliasing inputs/outputs."),
    ],
    "core.sum": [
        ("core:cv:sum#0", "cv.sum", "float", [], "Includes CV_32S sum32s SIMD-prefix + int32 4-group scalar-tail wrapping semantics and cn <= 4 domain."),
    ],
    "core.mean": [("core:cv:mean#0", "cv.mean", "float", [], "Includes CV_32S sum32s accumulation semantics and masks (empty-src+mismatched non-empty mask segfault in upstream excluded per TESTING.md).")],
    "core.meanStdDev": [("core:cv:meanStdDev#0", "cv.mean_std_dev", "float", [], "Mean/stddev scalars and mask/error parity verified; empty-src+mismatched non-empty mask upstream crash domain excluded per TESTING.md.")],
    "core.countNonZero": [("core:cv:countNonZero#0", "cv.count_non_zero", "exact", [], "")],
    "core.findNonZero": [("core:cv:findNonZero#0", "cv.find_non_zero", "exact", [], "")],
    "core.norm": [("core:cv:norm#3", "cv.norm", "float", [], "1-input norm overload norm#3 (INF, L1, L2, L2SQR, HAMMING, HAMMING2; CV_16S pmaddwd pair-wrap model); norm#2 exercised via core.normDiff.")],
    "core.normDiff": [("core:cv:norm#2", "cv.norm_diff", "float", [], "2-input norm overload norm#2 incl. NORM_RELATIVE, Hamming bitwise_and/xor mask semantics, and exact error codes.")],
    "core.normalize": [("core:cv:normalize#2", "cv.normalize", "float", [], "void normalize(InputArray, InputOutputArray, ...) (#2); L1, L2, MINMAX norms and masks verified.")],
    "core.minMaxLoc": [("core:cv:minMaxLoc#0", "cv.min_max_loc", "float", [], "Positions and values verified; empty-src+mismatched non-empty mask upstream minMaxIdx SIMD segfault excluded per TESTING.md.")],
    "core.minMaxIdx": [("core:cv:minMaxIdx#0", "cv.min_max_idx", "float", [], "min/max indices (ints) compared exact; min/max scalars float rule.")],
    "core.reduce": [("core:cv:reduce#0", "cv.reduce", "float", [], "dim 0 and non-zero dim, REDUCE_SUM/AVG/MAX/MIN/SUM2, dtype conversions, REDUCE_SUM2 SIMD int32 lane-wrap semantics modeled.")],
    "core.dft": [
        ("core:cv:dft#0", "cv.dft", "float", [], "flags (DFT_ROWS, SCALE, INVERSE, REAL_OUTPUT, COMPLEX_OUTPUT, COMPLEX_INPUT), nonzeroRows, CCS packing and 1D/2D layouts verified. Inverse-to-real tested with conjugate-symmetric (Hermitian) spectra per upstream precondition. CV_64F tolerance override atol=rtol=2e-11 documented in tools/diff_test.py (butterfly order vs upstream twiddle tables)."),
    ],
    "core.idft": [
        ("core:cv:idft#0", "cv.idft", "float", [], "idft (ORs DFT_INVERSE) verified on conjugate-symmetric spectra for inverse-real; 64F override atol=rtol=2e-11 documented in tools/diff_test.py."),
    ],
    "core.mulSpectrums": [("core:cv:mulSpectrums#0", "cv.mul_spectrums", "float", [], "Both complex 2-channel and packed CCS 1-channel inputs, flags and conjB verified.")],
    "core.getOptimalDFTSize": [("core:cv:getOptimalDFTSize#0", "cv.get_optimal_dft_size", "exact", [], "Exact integer return values (verbatim upstream optimalDFTSizeTab).")],
})

CORE_FILES.update({
    "cv.add": "src/core/arithm.blood",
    "cv.subtract": "src/core/arithm.blood",
    "cv.multiply": "src/core/arithm.blood",
    "cv.divide": "src/core/arithm.blood",
    "cv.scale_add": "src/core/arithm.blood",
    "cv.add_weighted": "src/core/arithm.blood",
    "cv.absdiff": "src/core/arithm.blood",
    "cv.bitwise_and": "src/core/arithm.blood",
    "cv.bitwise_or": "src/core/arithm.blood",
    "cv.bitwise_xor": "src/core/arithm.blood",
    "cv.bitwise_not": "src/core/arithm.blood",
    "cv.compare": "src/core/arithm.blood",
    "cv.in_range": "src/core/arithm.blood",
    "cv.min": "src/core/arithm.blood",
    "cv.max": "src/core/arithm.blood",
    "cv.sqrt": "src/core/arithm.blood",
    "cv.pow": "src/core/arithm.blood",
    "cv.exp": "src/core/arithm.blood",
    "cv.log": "src/core/arithm.blood",
    "cv.abs_mat": "src/core/arithm.blood",
    "cv.patch_nans": "src/core/arithm.blood",
    "cv.sum": "src/core/stat.blood",
    "cv.mean": "src/core/stat.blood",
    "cv.mean_std_dev": "src/core/stat.blood",
    "cv.count_non_zero": "src/core/stat.blood",
    "cv.find_non_zero": "src/core/stat.blood",
    "cv.norm": "src/core/stat.blood",
    "cv.norm_diff": "src/core/stat.blood",
    "cv.normalize": "src/core/stat.blood",
    "cv.min_max_loc": "src/core/stat.blood",
    "cv.min_max_idx": "src/core/stat.blood",
    "cv.reduce": "src/core/stat.blood",
    "cv.dft": "src/core/dft.blood",
    "cv.idft": "src/core/dft.blood",
    "cv.mul_spectrums": "src/core/dft.blood",
    "cv.get_optimal_dft_size": "src/core/dft.blood",
})


CORE_OVERLOAD_MAP.update({
    "core.gemm": [("core:cv:gemm#0", "cv.gemm", "float", [], "CV_32F/64F 1ch and 2ch complex types, GEMM_1_T/2_T/3_T flag combinations, alpha/beta scaling (f32-cast alpha/beta on 32F inputs), src3/noArray and beta==0 ignore semantics, -215 assert parity. Blood file src/core/matmul.blood.")],
    "core.mulTransposed": [("core:cv:mulTransposed#0", "cv.mul_transposed", "float", [], "aTa true/false, scale, delta (noArray and 1ch scalar/row/col/full delta matrices), supported (src_depth, dtype) table and exact -215 codes. Blood file src/core/matmul.blood.")],
})
for _sym, _f in [("cv.gemm", "src/core/matmul.blood"), ("cv.mul_transposed", "src/core/matmul.blood")]:
    CORE_FILES[_sym] = _f

CORE_OVERLOAD_MAP.update({
    "core.trace": [("core:cv:trace#0", "cv.trace", "float", [], "CV_32FC1/64FC1 fast diagonal sum and general per-channel sum(diag) semantics; exact -2 (cn>4) and -215 (CV_16F sumTab NULL) codes verified. Blood file src/core/lapack.blood.")],
    "core.determinant": [("core:cv:determinant#0", "cv.determinant", "float", [], "double determinant(InputArray) (#0; Matx #1 not claimed); CV_32FC1/64FC1 square non-empty domain, singular 0.0 returns, exact -215 codes. Blood file src/core/lapack.blood.")],
    "core.invert": [("core:cv:invert#0", "cv.invert", "float", [], "DECOMP_LU/SVD/EIG/CHOLESKY flags, retval scalars, pinv shapes, singular/preallocated dst semantics, -215 codes. SVD wide (rows<cols) upstream OOB w[n-1] read excluded per TESTING.md. Blood file src/core/lapack.blood.")],
    "core.solve": [("core:cv:solve#0", "cv.solve", "float", [], "dst compared under tolerances.json float rule; retval ints compared exact. LU/SVD/EIG/Cholesky/QR and DECOMP_NORMAL combinations on non-UB shapes (src2 rows matched to avoid upstream OOB; DECOMP_EIG non-NORMAL restricted to symmetric square input because non-square DECOMP_EIG causes upstream OOB in SVBkSb — TESTING.md). Small singular LU/Chol path leaves preallocated dst untouched exactly like upstream (lapack.cpp:1080-1177). Blood file src/core/lapack.blood.")],
    "core.eigen": [("core:cv:eigen#0", "cv.eigen", "float", [], "JacobiImpl_ port: eigenvalues N x 1 descending and eigenvectors N x N rows with upstream signs/order verified elementwise; symmetric distinct-eigenvalue domain plus non-square/integer type -215 codes. Blood file src/core/lapack.blood.")],
})
for _sym in ["cv.trace", "cv.determinant", "cv.invert", "cv.solve", "cv.eigen"]:
    CORE_FILES[_sym] = "src/core/lapack.blood"


PIN = json.loads((ROOT / "upstream.lock.json").read_text())["opencv"]["commit"]


def passing_report(report, op, *, require_outputs=False):
    """Require all requested cases, even when the report covers multiple operations."""
    b = report.get("by_op", {}).get(op, {})
    return (report.get("opencv_commit") == PIN
            and report.get("cases_per_op", 0) >= 500
            and b.get("pass") == report["cases_per_op"]
            and all(b.get(k) == 0 for k in ("fail", "unimplemented_blood", "unsupported_oracle"))
            and (not require_outputs or b.get("successful_outputs", 0) > 0))


def verified_group(status, module, reports, generator, sources, tests, entries):
    """Bind each overload to the precise oracle path, including regression seeds."""
    data = {}
    for name in reports:
        path = f"test_results/diff_{name}.json"
        data[path] = json.loads((ROOT / path).read_text())
    for overload, symbol, ops, tol, note in entries:
        evidence = []
        refs = ["tools/diff_test.py", f"tools/gen_cases_{generator}.py"]
        for name in ops:
            op = f"{module}.{name}"
            if op not in next(iter(data.values()))["by_op"]:
                raise ValueError(f"Missing primary oracle result for {op}")
            for path, report in data.items():
                if op not in report["by_op"]:
                    continue
                if not passing_report(report, op, require_outputs=True):
                    raise ValueError(f"Insufficient differential evidence for {op} in {path}")
                n = report["cases_per_op"]
                outputs = report["by_op"][op]["successful_outputs"]
                evidence.append(f"{op} {n}/{n} passed ({outputs} successes, {n - outputs} matched errors, "
                                f"seed {report['seed']}, {path})")
                if path not in refs:
                    refs.append(path)
        status[f"{module}:cv:{overload}"] = {
            "status": "verified",
            "blood_symbol": ("cv." if module == "core" else f"cv.{module}.") + symbol,
            "blood_files": [f"src/{module}/{s}.blood" for s in sources],
            "tolerance_mode": tol,
            "tests": {"blood": [f"src/{module}/{s}_tests.blood" for s in tests],
                      "differential": refs, "upstream": []},
            "verified_evidence": "Pinned OpenCV 4.14.0 C++ oracle. " + ". ".join(evidence) + ".",
            "notes": note, "notes_mode": "append",
        }


def sync_core_reports(status):
    matrix = [
        ("LUT#0", "lut", ["LUT"], "exact",
         "Raw 8-bit and 16-bit indices, including signed inputs. Single-channel and per-channel tables. "
         "Strided 2-D and contiguous N-D inputs."),
        ("sort#0", "sort", ["sort"], "exact", "Row and column orders on single-channel matrices. CV_16F rejected."),
        ("sortIdx#0", "sort_idx", ["sortIdx"], "exact",
         "CV_32S indices. Tied values follow the pinned libstdc++ sorting order."),
        ("borderInterpolate#0", "border_interpolate", ["borderInterpolate"], "exact",
         "Closed-form replication, reflection, wrapping and constant borders."),
        ("copyMakeBorder#0", "copy_make_border", ["copyMakeBorder"], "exact",
         "Pass value explicitly. Uses parent pixels unless BORDER_ISOLATED is set. "
         "Undefined empty-source extrapolations are excluded as described in TESTING.md."),
        ("checkRange#0", "check_range", ["checkRange"], "exact",
         "Returns (valid, x, y). Use cv.check_range_no_pos for a null position, including contiguous N-D input. "
         "CV_16F returns -210 to avoid an invalid upstream read."),
    ]
    for op in ("hconcat", "vconcat"):
        for i, suffix in enumerate(("Pair", "", "Array")):
            matrix.append((f"{op}#{i}", op, [op + suffix], "exact",
                           "Pass a slice of MatView values. Its length supplies the number of matrices."))
    verified_group(status, "core", ["core_matrix"], "core_linalg",
                   ["matrix_extra", "mat"], ["matrix_extra", "roi"], matrix)
    verified_group(status, "core", ["core_matrix"], "core_linalg", ["mat"], ["roi"], [
        ("cv::Mat::locateROI#0", "MatView.locate_roi", ["adjustROI"], "exact",
         "Returns the parent extent and offset. The same test checks the pixels and flags after adjusting this header."),
        ("cv::Mat::adjustROI#0", "MatView.adjust_roi", ["adjustROI"], "exact",
         "Returns a new borrowed view clipped to the original parent. The input header remains valid."),
    ])
    verified_group(status, "core", ["core_svd"], "core_linalg", ["svd", "lapack"], ["svd"], [
        ("SVDecomp#0", "sv_decomp_with", ["SVDecomp"], "float",
         "cv.sv_decomp defaults to thin factors. Compares all entries of w, u and vt including signs. "
         "FULL_UV with exactly one empty axis returns -215 unless NO_UV takes precedence."),
    ])
    verified_group(status, "core", ["core_svb"], "svb", ["svd", "lapack"], ["svd"], [
        ("SVBackSubst#0", "sv_back_subst", ["SVBackSubst"], "float",
         "Pass an empty matrix view for the pseudoinverse. Tests vector and diagonal weights, thin and full factors."),
    ])
    verified_group(status, "core", ["core_named_inputs"], "core2", ["arithm"], ["arithm_stat"], [
        ("bitwise_not#0", "bitwise_not", ["bitwise_not"], "exact",
         "Bytewise comparison with masks, omitted masks and preallocated destinations."),
        ("min#8", "min", ["minInput", "minScalar"], "exact",
         "Explicit InputArray overload on two matrices. Use cv.min_scalar for a Scalar operand."),
        ("max#8", "max", ["maxInput", "maxScalar"], "exact",
         "Explicit InputArray overload on two matrices. Use cv.max_scalar for a Scalar operand."),
    ])
    verified_group(status, "core", ["core_mix"], "core2", ["layout"], ["matrix_ops"], [
        (f"mixChannels#{i}", "mix_channels_multi", ["mixChannels" + suffix], "exact",
         "Preallocate a Vec<Mat> of destinations. Global channel indices address the concatenated arrays. "
         "Pass channel pairs in a slice. cv.mix_channels accepts one destination.")
        for i, suffix in enumerate(("Array", "Vector", ""))
    ])

    verified_group(status, "core", ["core_layout_nd"], "layout_nd", ["layout_nd", "layout", "mat"], ["layout_nd"], [
        ("transposeND#0", "transpose_nd", ["transposeND"], "exact",
         "Pass a permutation of axes as an integer slice. Input must be continuous and single-channel."),
        ("flipND#0", "flip_nd", ["flipND"], "exact",
         "Negative axes count from the last dimension. Logical pixels are reversed without writing row padding."),
    ])
    verified_group(status, "core", ["core_reduce_arg"], "reduce_arg", ["reduce_arg"], ["reduce_arg"], [
        (f"reduceArg{suffix}#0", f"reduce_arg_{suffix.lower()}_with", ["reduceArg" + suffix], "exact",
         f"cv.reduce_arg_{suffix.lower()} selects the first tied index. The explicit form accepts last_index. "
         "Contiguous N-D and strided 2-D input. Zero-rank arrays return -215.")
        for suffix in ("Min", "Max")
    ])
    verified_group(status, "core", ["core_broadcast"], "broadcast", ["broadcast"], ["broadcast"], [
        ("broadcast#0", "broadcast", ["broadcast"], "exact",
         "Supply the target shape as a CV_32S matrix. Expansion to zero-sized output returns -215."),
        ("completeSymm#0", "complete_symm_with", ["completeSymm"], "exact",
         "Mutates the matrix in place. cv.complete_symm copies the upper triangle to the lower triangle."),
    ])
    for op, suite in (("transposeND", "TransposeND.basic"), ("flipND", "FlipND.basic"),
                      ("broadcast", "BroadcastTo.basic"), ("reduceArgMin", "Core_reduceArgMinMax/ElemWiseTest.accuracy/0"),
                      ("reduceArgMax", "Core_reduceArgMinMax/ElemWiseTest.accuracy/0")):
        status[f"core:cv:{op}#0"]["tests"]["upstream"] = [f"modules/core/test/test_arithm.cpp ({suite})"]


def supplement(entry, name, op, generator, *, spans=False):
    path = f"test_results/diff_{name}.json"
    report = json.loads((ROOT / path).read_text())
    if bool(report.get("arithmetic_spans")) != spans or not passing_report(report, op, require_outputs=True):
        raise ValueError(f"Missing supplemental evidence for {op} in {path}")
    if spans and report["by_op"][op]["successful_outputs"] != report["cases_per_op"]:
        raise ValueError(f"Expected every span case to return a matrix for {op}")
    entry["tests"]["differential"].extend([f"tools/gen_cases_{generator}.py", path])
    entry["verified_evidence"] += (
        f" Additional {op} suite passed {report['cases_per_op']} cases "
        f"(seed {report['seed']}, {path})."
    )


def sync_imgproc_reports(status):
    transforms = [
        ("getRotationMatrix2D#0", "get_rotation_matrix_2d", ["getRotationMatrix2D"], "float",
         "Point2f center, angle in degrees and scale. Returns a 2 by 3 CV_64F matrix."),
        ("invertAffineTransform#0", "invert_affine_transform", ["invertAffineTransform"], "float",
         "2 by 3 CV_32F or CV_64F matrices, including singular inputs."),
    ]
    for name, sym in (("getAffineTransform", "get_affine_transform"),
                      ("getPerspectiveTransform", "get_perspective_transform")):
        perspective = name == "getPerspectiveTransform"
        transforms.append((name + "#1", sym, [name], "float",
                           "Point2f slices." + (" The default method is DECOMP_LU. Pass the method "
                           "explicitly to get_perspective_transform_with." if perspective else "")))
        transforms.append((name + "#0", sym + ("_mat_with" if perspective else "_mat"), [name + "Mat"], "float",
                           "MatView point vectors, including continuous 3-D layouts." +
                           (" get_perspective_transform_mat defaults to DECOMP_LU." if perspective else "")))
    verified_group(status, "imgproc", ["imgproc_transforms", "imgproc_transform_regression", "imgproc_point_methods"],
                   "transforms", ["transforms"], ["transforms"], transforms)
    verified_group(status, "imgproc", ["imgproc_integral"], "integral", ["integral"], ["integral"], [
        ("integral#2", "integral_with", ["integral"], "exact", "cv.imgproc.integral defaults sdepth to -1."),
        ("integral#1", "integral_sq_sum_with", ["integralSqSum"], "float",
         "cv.imgproc.integral_sq_sum defaults both depths to -1. Sum and squared sum compared separately."),
        ("integral#0", "integral_tilted_with", ["integralTilted"], "float",
         "cv.imgproc.integral_tilted defaults both depths to -1. Checks all three outputs. "
         "Empty tilted input returns -215 to avoid unsafe upstream reads."),
    ])


def main():
    # Only ingest named project evidence. Local exploratory runs must not
    # supersede a committed report or become required to regenerate the index.
    report_paths = [ROOT / "test_results" / f"diff_core_{key}.json"
                    for key in ("arithm_stat_dft", "batch1", "batch2_rng_polar", "lapack", "matmul")]
    best = {}
    for rp in report_paths:
        d = json.loads(rp.read_text())
        for op, b in d.get("by_op", {}).items():
            if passing_report(d, op, require_outputs=True):
                cur = best.get(op)
                if cur is None or b["pass"] > cur[0]["pass"]:
                    best[op] = (b, d, rp)

    status_path = ROOT / "inventory" / "status_core.json"
    existing = json.loads(status_path.read_text()) if status_path.exists() else {}

    for op, pairs in CORE_OVERLOAD_MAP.items():
        if op not in best:
            raise ValueError(f"Missing passing primary report for {op}")
        b, d, rp = best[op]
        for entry in pairs:
            fid = entry[0]
            sym = entry[1]
            tol = entry[2] if len(entry) > 2 else ("float" if op in ("core.convertTo", "core.convertScaleAbs", "core.magnitude", "core.phase", "core.cartToPolar", "core.polarToCart") else "exact")
            extra_ops = entry[3] if len(entry) > 3 else []
            extra_note = entry[4] if len(entry) > 4 else ""
            b, d, rp = best[op]
            rel = str(rp.relative_to(ROOT))
            parts = [f"{op}: {b['pass']}/{b['pass']} pass"]
            diff_refs = [rel]
            all_clean = True
            for eo in extra_ops:
                if eo in best and best[eo][0].get("fail", 0) == 0:
                    eb, ed, erp = best[eo]
                    erel = str(erp.relative_to(ROOT))
                    parts.append(f"{eo}: {eb['pass']}/{eb['pass']} pass")
                    if erel not in diff_refs:
                        diff_refs.append(erel)
                else:
                    all_clean = False
            if not all_clean:
                raise ValueError(f"Missing supplemental report for {fid}")
            bf = [CORE_FILES.get(sym, "src/core/arithm.blood")] if isinstance(CORE_FILES.get(sym), str) else CORE_FILES.get(sym, ["src/core/"])
            test_files = {
                "arithm": ["arithm_stat"], "stat": ["arithm_stat"], "dft": ["arithm_stat"],
                "polar": ["rng_polar"], "rng": ["rng_polar"],
                "matmul": ["matmul"], "lapack": ["lapack", "svd"],
            }.get(Path(bf[0]).stem, ["core_basics", "matrix_ops"])
            existing[fid] = {
                "status": "verified",
                "blood_symbol": sym,
                "blood_files": bf,
                "tolerance_mode": tol,
                "tests": {
                    "blood": [f"src/core/{name}_tests.blood" for name in test_files],
                    "differential": ["tools/diff_test.py"] + diff_refs,
                    "upstream": [],
                },
                "verified_evidence": (
                    f"Differential parity against pinned native C++ OpenCV 4.14.0 oracle ({', '.join(parts)}; "
                    f"cases_per_op={d.get('cases_per_op')}, seed={d.get('seed')}); report(s) {', '.join(diff_refs)}."
                ),
                "notes": (
                    (extra_note or "See the linked differential report and TESTING.md for the tested domain.")
                    + (" Note: avoids upstream UB on empty mask with mismatched channels (see TESTING.md)." if op == "core.setTo" else "")
                ),
                "notes_mode": "append",
            }

    sync_core_reports(existing)
    for name in ("add", "subtract", "multiply", "absdiff"):
        supplement(existing[f"core:cv:{name}#0"], "simd_arithmetic", f"core.{name}", "core2", spans=True)
    supplement(existing["core:cv:cv::Mat::convertTo#0"], "simd_conversion", "core.convertTo", "core2", spans=True)
    supplement(existing["core:cv:addWeighted#0"], "simd_conversion", "core.addWeighted", "core2", spans=True)
    existing["core:cv:addWeighted#0"]["blood_files"].append("src/core/convert.blood")
    for op in ("flip", "transpose"):
        entry = existing[f"core:cv:{op}#0"]
        supplement(entry, f"core_{op}", f"core.{op}", "layout_nd")
        entry["tests"]["blood"].append("src/core/layout_nd_tests.blood")
    existing["core:cv:flip#0"]["notes"] = (
        "Horizontal and combined flips reverse whole pixels in 16-byte SIMD windows. "
        "Tests include partial windows, padded outputs and elements wider than 16 bytes."
    )

    # Additional overloads implemented by our Blood functions (unmasked variants tested indirectly via
    # same core kernels) — record as implemented_unverified with unit test evidence, never fake verified.
    extra_impl = {
        "core:cv:cv::Mat::copyTo#0": ("cv.copy_to", ["src/core/copy.blood"]),
        "core:cv:copyTo#1": ("cv.copy_to_mask", ["src/core/copy.blood"]),
        "core:cv:repeat#0": ("cv.repeat", ["src/core/layout.blood"]),
        "core:cv:split#1": ("cv.split", ["src/core/layout.blood"]),
    }
    for fid, (sym, files) in extra_impl.items():
        if fid not in existing:
            existing[fid] = {
                "status": "implemented_unverified",
                "blood_symbol": sym,
                "blood_files": files,
                "tests": {"blood": ["src/core/matrix_ops_tests.blood"], "differential": [], "upstream": []},
                "notes": "Implemented via shared kernel; specific C++ overload signature not yet separately exercised by differential harness.",
                "notes_mode": "append",
            }

    # Core value classes/structs implemented and unit-tested (`implemented_unverified` until a
    # dedicated differential signature test covers them).
    type_specs = {
        "cv.Mat": ("src/core/mat.blood", ["src/core/core_basics_tests.blood"]),
        "cv.Scalar": ("src/core/types.blood", ["src/core/core_basics_tests.blood"]),
        "cv.Point": ("src/core/types.blood", []),
        "cv.Point2f": ("src/core/types.blood", []),
        "cv.Point2d": ("src/core/types.blood", []),
        "cv.Point3": ("src/core/types.blood", []),
        "cv.Point3f": ("src/core/types.blood", []),
        "cv.Point3d": ("src/core/types.blood", []),
        "cv.Size": ("src/core/types.blood", []),
        "cv.Size2f": ("src/core/types.blood", []),
        "cv.Size2d": ("src/core/types.blood", []),
        "cv.Rect": ("src/core/types.blood", ["src/core/core_basics_tests.blood"]),
        "cv.Rect2f": ("src/core/types.blood", []),
        "cv.Range": ("src/core/types.blood", []),
        "cv.TermCriteria": ("src/core/types.blood", []),
        "cv.RotatedRect": ("src/core/types.blood", []),
        "cv.Rng": ("src/core/rng.blood", ["src/core/rng_polar_tests.blood"]),
    }
    feats = json.loads((ROOT / "inventory/features.json").read_text())["features"]
    for f in feats:
        bn = f.get("blood_name")
        if f.get("kind") in ("class", "struct") and (bn in type_specs or (f.get("cpp_name") == "RNG" and f.get("module") == "core")) and f.get("namespace") == "cv" and f.get("module") == "core":
            bf, tb = type_specs[bn] if bn in type_specs else ("src/core/rng.blood", ["src/core/rng_polar_tests.blood"])
            if f.get("cpp_name") == "RNG": bn = "cv.Rng"
            existing[f["id"]] = {
                "status": "implemented_unverified",
                "blood_symbol": bn,
                "blood_files": [bf],
                "tests": {"blood": tb, "differential": [], "upstream": []},
                "notes": "Native Blood struct/type implemented with core semantics; class layout/methods mapped with documented language-level ownership differences.",
                "notes_mode": "append",
            }
    # Specific Mat methods exercised via methods
    mat_method_ids = {
        "create": ("cv.Mat.create", "src/core/mat.blood"),
        "release": ("cv.Mat.release", "src/core/mat.blood"),
        "clone": ("cv.Mat.deep_clone", "src/core/mat.blood"),
        "roi": ("cv.Mat.roi", "src/core/mat.blood"),
        "row": ("cv.Mat.row", "src/core/mat.blood"),
        "col": ("cv.Mat.col", "src/core/mat.blood"),
        "rowRange": ("cv.Mat.row_range", "src/core/mat.blood"),
        "colRange": ("cv.Mat.col_range", "src/core/mat.blood"),
        "total": ("cv.Mat.total", "src/core/mat.blood"),
        "size": ("cv.Mat.size", "src/core/mat.blood"),
        "empty": ("cv.Mat.is_empty", "src/core/mat.blood"),
        "isContinuous": ("cv.Mat.is_continuous", "src/core/mat.blood"),
        "isSubmatrix": ("cv.Mat.is_submatrix", "src/core/mat.blood"),
        "type": ("cv.Mat.type", "src/core/mat.blood"),
        "depth": ("cv.Mat.depth", "src/core/mat.blood"),
        "channels": ("cv.Mat.channels", "src/core/mat.blood"),
        "elemSize": ("cv.Mat.elem_size", "src/core/mat.blood"),
        "elemSize1": ("cv.Mat.elem_size1", "src/core/mat.blood"),
        "dims": ("cv.Mat.dims", "src/core/mat.blood"),
        "flags": ("cv.Mat.flags", "src/core/mat.blood"),
        "convertTo": ("cv.Mat.convert_to", "src/core/convert.blood"),
        "convertScaleAbs": ("cv.Mat.convert_scale_abs", "src/core/convert.blood"),
        "copyTo": ("cv.Mat.copy_to", "src/core/copy.blood"),
        "setTo": ("cv.Mat.set_to", "src/core/setto.blood"),
        "zeros": ("cv.Mat.zeros", "src/core/mat.blood"),
        "ones": ("cv.Mat.ones", "src/core/mat.blood"),
        "eye": ("cv.Mat.eye", "src/core/mat.blood"),
    }
    for f in feats:
        if f.get("class_name") == "cv::Mat" and f.get("kind") == "method":
            cn = f.get("cpp_name")
            if cn in mat_method_ids:
                sym, bf = mat_method_ids[cn]
                prev = existing.get(f["id"])
                if prev and prev.get("status") == "verified":
                    continue
                existing[f["id"]] = {
                    "status": "implemented_unverified",
                    "blood_symbol": sym,
                    "blood_files": [bf],
                    "tests": {"blood": ["src/core/core_basics_tests.blood", "src/core/matrix_ops_tests.blood", "src/core/rng_polar_tests.blood"], "differential": [], "upstream": []},
                    "notes": "Implemented on Blood cv.Mat with corresponding OpenCV semantics; overload not individually verified in differential harness yet.",
                    "notes_mode": "append",
                }


    # Honest partial/untested-scope entries: NEVER marked verified, and never carry verified_evidence.
    def set_unverified(dmap, fid, sym, bf, note, diff_refs):
        entry = {
            "status": "implemented_unverified",
            "blood_symbol": sym,
            "blood_files": bf,
            "tolerance_mode": "exact",
            "tests": {"blood": [], "differential": ["tools/diff_test.py"] + diff_refs, "upstream": []},
            "notes": note,
            "notes_mode": "append",
        }
        entry.pop("verified_evidence", None)
        dmap[fid] = entry

    # Imgproc verified overloads and partial-scope notes.
    img_status_path = ROOT / "inventory" / "status_imgproc.json"
    img_existing = json.loads(img_status_path.read_text()) if img_status_path.exists() else {}

    b1_rel = "test_results/diff_imgproc_batch1.json"
    b1 = json.loads((ROOT / b1_rel).read_text())
    for name in ("threshold", "adaptiveThreshold", "equalizeHist", "calcHist", "calcBackProject", "compareHist", "cvtColor"):
        if not passing_report(b1, "imgproc." + name, require_outputs=True):
            raise ValueError(f"Missing passing primary report for imgproc.{name}")

    def img_verified(fid, sym, tol, files, notes, ev_parts, diff_refs):
        img_existing[fid] = {
            "status": "verified",
            "blood_symbol": sym,
            "blood_files": files,
            "tolerance_mode": tol,
            "tests": {
                "blood": ["src/imgproc/batch1_tests.blood"],
                "differential": ["tools/diff_test.py"] + diff_refs,
                "upstream": [],
            },
            "verified_evidence": (
                f"Differential parity against pinned native C++ OpenCV 4.14.0 oracle ({'; '.join(ev_parts)}; "
                f"seed={b1.get('seed')}); report(s) {', '.join(diff_refs)}."
            ),
            "notes": notes + " Includes strided inputs, ROI submatrices, masks/preallocated dst where applicable, and exact error-code parity.",
            "notes_mode": "append",
        }

    if b1["by_op"]["imgproc.threshold"]["fail"] == 0 and b1["by_op"]["imgproc.threshold"]["pass"] >= 500:
        n = b1["by_op"]["imgproc.threshold"]["pass"]
        img_verified("imgproc:cv:threshold#0", "cv.imgproc.threshold", "float", ["src/imgproc/threshold.blood"],
                     "Returned threshold scalar checked with float tolerance and thresholded dst byte-exact; types THRESH_BINARY..TRUNC, OTSU, TRIANGLE and upstream type&7 {5,6} edge behavior verified.",
                     [f"imgproc.threshold: {n}/{n} pass (cases_per_op={b1.get('cases_per_op')})"], [b1_rel])
    if b1["by_op"]["imgproc.adaptiveThreshold"]["fail"] == 0 and b1["by_op"]["imgproc.adaptiveThreshold"]["pass"] >= 500:
        n = b1["by_op"]["imgproc.adaptiveThreshold"]["pass"]
        img_verified("imgproc:cv:adaptiveThreshold#0", "cv.imgproc.adaptive_threshold", "exact", ["src/imgproc/threshold.blood"],
                     "Byte-exact CV_8UC1 adaptive threshold (MEAN_C/GAUSSIAN_C, BINARY/BINARY_INV, invalid method/type/blockSize and non-8U assert parity).",
                     [f"imgproc.adaptiveThreshold: {n}/{n} byte-exact pass (cases_per_op={b1.get('cases_per_op')})"], [b1_rel])
    if b1["by_op"]["imgproc.equalizeHist"]["fail"] == 0 and b1["by_op"]["imgproc.equalizeHist"]["pass"] >= 500:
        n = b1["by_op"]["imgproc.equalizeHist"]["pass"]
        img_verified("imgproc:cv:equalizeHist#0", "cv.imgproc.equalize_hist", "exact", ["src/imgproc/histograms.blood"],
                     "Byte-exact CV_8UC1 histogram equalization and non-CV_8UC1 assert codes.",
                     [f"imgproc.equalizeHist: {n}/{n} byte-exact pass (cases_per_op={b1.get('cases_per_op')})"], [b1_rel])
    for name, symbol, mode, note in (
        ("calcHist", "calc_hist_images", "exact",
         "Uniform vector overload. Pass accumulate=false for the default. Global channel indices or one plane per image, "
         "masks and cvRound on reused float bins. calc_hist accepts a single image."),
        ("calcBackProject", "calc_back_project_images", "exact",
         "Uniform vector overload with explicit scale. calc_back_project accepts a single image. "
         "8U, 16U and 32F image planes. The vector wrapper validates a reshaped multi-channel header "
         "before indexing the original histogram."),
        ("compareHist", "compare_hist", "float",
         "Dense histogram comparison, all six methods. Logical row traversal for padded 2D matrices."),
    ):
        op = f"imgproc.{name}"
        fid = f"imgproc:cv:{name}#0"
        n = b1["by_op"][op]["pass"]
        img_verified(fid, f"cv.imgproc.{symbol}", mode, ["src/imgproc/histograms.blood"],
                     note + " Histogram storage above two dimensions is contiguous. Tested through rank five.",
                     [f"{op} {n}/{n} pass"], [b1_rel])
        entry = img_existing[fid]
        entry["tests"]["differential"].append("tools/gen_cases_imgproc1.py")
        supplement(entry, "imgproc_hist_nd", op + "ND", "hist_nd")
        if name != "calcHist":
            supplement(entry, "imgproc_hist_strides", op + "ND", "hist_nd")
            entry["tests"]["differential"] = list(dict.fromkeys(entry["tests"]["differential"]))
            entry["blood_files"].append("src/core/mat.blood")
            entry["tests"]["blood"].append("src/core/layout_nd_tests.blood")
            entry["notes"] += " Mat.pack_nd copies non-overlapping strided single-channel input bins into dense storage."
    hist = img_existing["imgproc:cv:calcHist#0"]
    hist["tests"]["upstream"] = ["modules/imgproc/test/test_histograms.cpp (Imgproc_Hist_Calc.calcHist_regression_11544)"]
    for name in ("calcHist", "equalizeHist"):
        img_existing[f"imgproc:cv:{name}#0"]["blood_files"].append("src/imgproc/threshold.blood")

    # The full cvtColor overload includes more conversion families than we ported.
    color_reports = [b1_rel, "test_results/diff_imgproc_alpha.json", "test_results/diff_imgproc_yuv.json"]
    for path in color_reports:
        report = json.loads((ROOT / path).read_text())
        if not passing_report(report, "imgproc.cvtColor", require_outputs=True):
            raise ValueError(f"Missing cvtColor evidence in {path}")
    set_unverified(
        img_existing, "imgproc:cv:cvtColor#0", "cv.imgproc.cvt_color_cn",
        ["src/imgproc/color.blood", "src/imgproc/color_yuv.blood"],
        "Partial coverage of 113 numeric codes. Default AlgorithmHint only. cvt_color defaults dstCn to zero. "
        "Includes straight and premultiplied RGBA, 8U planar I420/YV12, NV12/NV21 and packed UYVY/YUY2/YVYU. "
        "The Bayer and Lab/Luv families remain unsupported and return -206 (StsBadFlag).",
        ["tools/gen_cases_imgproc1.py", "tools/gen_cases_yuv.py", *color_reports],
    )
    color = img_existing["imgproc:cv:cvtColor#0"]
    color["tolerance_mode"] = "float"
    color["tests"]["blood"] = ["src/imgproc/batch1_tests.blood", "src/imgproc/color_yuv_tests.blood"]
    verified_group(img_existing, "imgproc", ["imgproc_yuv"], "yuv", ["color_yuv", "color"], ["color_yuv"], [
        ("cvtColorTwoPlane#0", "cvt_color_two_plane_with", ["cvtColorTwoPlane"], "exact",
         "NV12 and NV21 with independent strides, 8UC1 Y and 8UC2 UV. cvt_color_two_plane uses ALGO_HINT_DEFAULT. "
         "The pinned CPU build uses identical fixed-point arithmetic for all three hints. "
         "Blood rejects undersized chroma rows with -215 to prevent out-of-bounds reads."),
    ])
    sync_imgproc_reports(img_existing)
    for name in ("threshold", "adaptiveThreshold"):
        entry = img_existing[f"imgproc:cv:{name}#0"]
        supplement(entry, "imgproc_threshold_simd", f"imgproc.{name}", "imgproc1")
        if name == "threshold":
            entry["tests"]["blood"].append("src/imgproc/threshold_simd_tests.blood")
    status_path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
    img_status_path.write_text(json.dumps(img_existing, indent=2, sort_keys=True) + "\n")
    res = subprocess.run([sys.executable, str(ROOT / "tools/gen_inventory.py"), "--update-status"], cwd=ROOT, capture_output=True, text=True)
    print(res.stdout[-2000:])
    if res.returncode != 0:
        print(res.stderr[-2000:], file=sys.stderr)
        sys.exit(res.returncode)

    updated = json.loads((ROOT / "inventory/features.json").read_text())["features"]
    counts = {}
    for f in updated:
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    print("Inventory status totals:", counts)


if __name__ == "__main__":
    main()
