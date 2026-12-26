#!/usr/bin/env python3
"""Verify numeric `pub const` values in BloodCV core against pinned OpenCV header constants.

Reads `src/core/consts.blood` and compares against `inventory/features.json` entries whose exact
`enum_value` was extracted from OpenCV 4.14.0 headers by `tools/gen_inventory.py`. Only constants
whose C++ integer value matches `enum_value` AND appear unambiguously in `namespace cv` of `features.json`
are marked `verified` in `inventory/status_core_constants.json`.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def eval_int_expr(expr: str):
    s = expr.strip()
    # Handle simple `0x...`, decimal with underscores (none expected from consts), hex suffix none.
    try:
        return int(s, 0)
    except ValueError:
        pass
    try:
        return eval(s, {"__builtins__": {}}, {})
    except Exception:
        return None


def main():
    blood_consts = {}
    const_files = {}
    for rel in ("src/core/consts.blood", "src/imgproc/color_consts.blood"):
        fpath = ROOT / rel
        if not fpath.exists():
            continue
        src = fpath.read_text()
        for m in re.finditer(r"^pub const ([A-Za-z0-9_]+): (i32|u64|i64|u32) = ([^\n]+)$", src, flags=re.M):
            name, typ, expr = m.groups()
            val = eval_int_expr(expr)
            if val is not None:
                blood_consts[name] = int(val)
                const_files[name] = rel

    feats = json.loads((ROOT / "inventory/features.json").read_text())["features"]
    by_name = {}
    for f in feats:
        if f.get("kind") not in ("constant", "enum"):
            continue
        if f.get("enum_value") is None:
            continue
        # C++ `cv::` constants live in namespace `cv` (core). Prefer exact namespace == "cv" match.
        by_name.setdefault(f["cpp_name"], []).append(f)

    verified_ids = {}
    mismatches = []
    missing_in_cpp = []
    ambiguous = 0
    for name, bval in sorted(blood_consts.items()):
        candidates = by_name.get(name, [])
        if not candidates:
            missing_in_cpp.append(name)
            continue
        exact_vals = {c["enum_value"] for c in candidates}
        if len(exact_vals) != 1:
            # Multiple overloads/enum entries but check if all numeric values equal bval.
            if any(c["enum_value"] == bval for c in candidates):
                chosen = [c for c in candidates if c["enum_value"] == bval]
            else:
                mismatches.append((name, bval, sorted(str(v) for v in exact_vals)))
                continue
        chosen = [c for c in candidates if c["enum_value"] == bval]
        if not chosen:
            mismatches.append((name, bval, [c["enum_value"] for c in candidates]))
            continue
        # Prefer namespace == "cv" if present among exact matches; otherwise skip non-cv namespaces
        # (e.g. cv::gapi internal macro with same name) to avoid cross-module collisions.
        in_cv = [c for c in chosen if c.get("namespace") in ("cv", "") and c.get("module") in ("core", "imgproc")]
        if not in_cv:
            continue
        for c in in_cv:
            verified_ids[c["id"]] = {
                "status": "verified",
                "blood_symbol": f"cv.{name}",
                "blood_files": [const_files[name]],
                "tolerance_mode": "exact",
                "tests": {"blood": [], "differential": ["tools/verify_constants.py"], "upstream": []},
                "verified_evidence": f"Exact value {bval} equals pinned OpenCV 4.14.0 constant ({c['signature']}) verified by tools/verify_constants.py",
                "notes": "Exact constant value verified against pinned OpenCV 4.14.0 header.",
                "notes_mode": "append",
            }

    out = ROOT / "inventory" / "status_core_constants.json"
    out.write_text(json.dumps(verified_ids, indent=2, sort_keys=True) + "\n")
    summary = {
        "blood_consts_parsed": len(blood_consts),
        "verified_in_inventory": len(verified_ids),
        "mismatches": mismatches,
        "not_in_features_inventory_count": len(missing_in_cpp),
        "not_in_features_inventory": missing_in_cpp,
    }
    (ROOT / "test_results").mkdir(exist_ok=True)
    (ROOT / "test_results" / "constants_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "not_in_features_inventory"}, indent=2))
    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
