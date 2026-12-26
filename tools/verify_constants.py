#!/usr/bin/env python3
"""Check exported integer literals against the inventory and compiled OpenCV headers."""

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "src/core/consts.blood", "src/core/rng.blood", "src/core/svd.blood",
    "src/imgproc/color_consts.blood", "src/imgproc/histograms.blood", "src/imgproc/threshold.blood",
)
DECL = re.compile(r"^pub const (\w+): (i32|u64|i64|u32) = (.+)$", re.M)
SCOPES = {
    "TERM_CRITERIA_": "cv::TermCriteria::",
    "SVD_": "cv::SVD::",
    "MAT_": "cv::Mat::",
    "RNG_": "cv::RNG::",
}


def cpp_name(name, errors):
    if name.startswith("ERR_"):
        # OpenCV uses spellings like BadCallBack, BadCOI and OpenCLApiCallError.
        return errors.get(name[4:].replace("_", ""))
    if name == "CV_RNG_COEFF_U64":
        return "CV_RNG_COEFF"
    for prefix, scope in SCOPES.items():
        if name.startswith(prefix):
            return scope + name[len(prefix):]
    return name if name.startswith("CV_") else "cv::" + name


def check_headers(pin, pairs):
    checkout = Path(pin["checkout"])
    head = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if head != pin["commit"]:
        raise ValueError(f"Expected OpenCV {pin['commit']}, found {head}")
    source = [
        "#include <opencv2/core.hpp>",
        "#include <opencv2/core/types_c.h>",
        "#include <opencv2/imgproc.hpp>",
        "#include <opencv2/imgproc/types_c.h>",
    ]
    for qualified, value in pairs:
        source.append(f'static_assert(static_cast<long long>({qualified}) == {value}LL, "{qualified}");')
    headers = [checkout / "modules" / mod / "include" for mod in ("core", "imgproc")]
    subprocess.run(
        ["c++", "-std=c++17", "-fsyntax-only", "-x", "c++", *[f"-I{h}" for h in headers],
         "-I" + pin["build_dir"], "-"],
        input="\n".join(source) + "\n", text=True, check=True,
    )


def main():
    pin = json.loads((ROOT / "upstream.lock.json").read_text())["opencv"]
    inventory = json.loads((ROOT / "inventory/features.json").read_text())
    if inventory["opencv_commit"] != pin["commit"]:
        raise ValueError("Inventory and reference revisions differ")
    by_name = {}
    errors = {}
    for f in inventory["features"]:
        if f["kind"] != "constant" or f["module"] not in ("core", "imgproc"):
            continue
        qualified = f["qualified_name"]
        by_name.setdefault(qualified, []).append(f)
        if f["namespace"] == "cv::Error":
            key = f["cpp_name"].upper()
            if key in errors:
                raise ValueError(f"Ambiguous error code {key}")
            errors[key] = qualified

    verified_ids = {}
    pairs = []
    mismatches = []
    missing = []
    for rel in SOURCES:
        for name, typ, expr in DECL.findall((ROOT / rel).read_text()):
            # Accept only the literal forms used in this public constant set.
            value = int(expr.removesuffix(typ).replace("_", ""), 0)
            qualified = cpp_name(name, errors)
            candidates = by_name.get(qualified, [])
            if not candidates:
                missing.append(name)
                continue
            # Never use the value itself to choose between same-named C++ entries.
            if len(candidates) != 1:
                raise ValueError(f"Ambiguous inventory entry for {qualified}")
            c = candidates[0]
            if value != c["enum_value"]:
                mismatches.append((name, value, c["enum_value"]))
                continue
            if c["id"] in verified_ids:
                raise ValueError(f"Duplicate mapping for {qualified}")
            pairs.append((qualified, value))
            verified_ids[c["id"]] = {
                "status": "verified",
                "blood_symbol": f"cv.{name}",
                "blood_files": [rel],
                "tolerance_mode": "exact",
                "tests": {"blood": [], "differential": ["tools/verify_constants.py"], "upstream": []},
                "verified_evidence": f"tools/verify_constants.py compiled a static assertion for {qualified} == {value} against the pinned headers.",
                "notes": "Exact constant value verified against pinned OpenCV 4.14.0 header.",
                "notes_mode": "append",
            }
    if not pairs or mismatches or missing:
        sys.exit(f"Constant check failed. Missing {missing}, mismatches {mismatches}, resolved {len(pairs)}")
    check_headers(pin, pairs)
    out = ROOT / "inventory" / "status_core_constants.json"
    out.write_text(json.dumps(verified_ids, indent=2, sort_keys=True) + "\n")
    summary = {
        "opencv_commit": pin["commit"],
        "blood_consts_parsed": len(pairs),
        "verified_in_inventory": len(verified_ids),
        "compiled_static_assertions": len(pairs),
        "mismatches": mismatches,
        "not_in_features_inventory_count": len(missing),
        "not_in_features_inventory": missing,
    }
    (ROOT / "test_results").mkdir(exist_ok=True)
    (ROOT / "test_results" / "constants_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
