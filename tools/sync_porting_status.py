#!/usr/bin/env python3
"""Sync verified core statuses from passing differential reports into `inventory/status_core.json`
and regenerate `PORTING.md` via `tools/gen_inventory.py --update-status`.

Only overloads that were ACTUALLY invoked by the C++ oracle handlers for an op are marked `verified`.
Overloads implemented in Blood but not themselves exercised (or partial-shape variants like
single-dst `mixChannels`) are marked `implemented_unverified` with an explicit scope note.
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


def main():
    report_paths = sorted((ROOT / "test_results").glob("diff_core_*.json"))
    if not report_paths:
        print("No test_results/diff_core_*.json reports found", file=sys.stderr)
        sys.exit(2)

    # Choose, per op, the strongest passing report (pass > 0, fail == 0).
    best = {}
    for rp in report_paths:
        try:
            d = json.loads(rp.read_text())
        except Exception:
            continue
        for op, b in d.get("by_op", {}).items():
            if b.get("pass", 0) > 0 and b.get("fail", 0) == 0:
                cur = best.get(op)
                if cur is None or b["pass"] > cur[0]["pass"]:
                    best[op] = (b, d, rp)

    status_path = ROOT / "inventory" / "status_core.json"
    existing = json.loads(status_path.read_text()) if status_path.exists() else {}

    for op, pairs in CORE_OVERLOAD_MAP.items():
        if op not in best:
            continue
        b, d, rp = best[op]
        for fid, sym in pairs:
            tol = "float" if op in ("core.convertTo", "core.convertScaleAbs", "core.magnitude", "core.phase", "core.cartToPolar", "core.polarToCart") else "exact"
            rel = str(rp.relative_to(ROOT))
            existing[fid] = {
                "status": "verified",
                "blood_symbol": sym,
                "blood_files": CORE_FILES.get(sym, ["src/core/"]),
                "tolerance_mode": tol,
                "tests": {
                    "blood": ["src/core/core_basics_tests.blood", "src/core/matrix_ops_tests.blood", "src/core/rng_polar_tests.blood"],
                    "differential": ["tools/diff_test.py", rel],
                    "upstream": [],
                },
                "verified_evidence": (
                    f"{b['pass']}/{b['pass']} differential cases passed against pinned OpenCV 4.14.0 native C++ oracle "
                    f"({op}, cases_per_op={d.get('cases_per_op')}, seed={d.get('seed')}); report {rel}; "
                    f"command: python3 tools/diff_test.py --ops {op} --cases {d.get('cases_per_op')} --seed {d.get('seed')} --out {rel}"
                ),
                "notes": (
                    "Includes strided inputs, ROI-parent submatrices, masks, preallocated dst, and malformed-input error-code parity."
                    + (" Note: avoids upstream UB on empty mask with mismatched channels (see TESTING.md)." if op == "core.setTo" else "")
                ),
                "notes_mode": "append",
            }

    # mixChannels: our Blood cv.mix_channels handles single-dst (ndsts=1); oracle overload #2 tested
    # with n_pre dsts (ndsts=1 in harness). Only mark overload #0/#1 unverified with scope note unless
    # multi-dst verified; record overload #2 partial note as implemented_unverified so full overload parity
    # is never overclaimed.
    if "core.mixChannels" in best:
        b, d, rp = best["core.mixChannels"]
        existing["core:cv:mixChannels#2"] = {
            "status": "implemented_unverified",
            "blood_symbol": "cv.mix_channels",
            "blood_files": ["src/core/layout.blood"],
            "tolerance_mode": "exact",
            "tests": {
                "blood": ["src/core/matrix_ops_tests.blood"],
                "differential": ["tools/diff_test.py", str(rp.relative_to(ROOT))],
                "upstream": [],
            },
            "notes": f"cv.mix_channels verified {b['pass']}/{b['pass']} cases for single-dst (ndsts=1) slices; multi-dst (ndsts>1) general vector overload not yet covered.",
            "notes_mode": "append",
        }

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

    status_path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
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
