#!/usr/bin/env python3
"""Replay the ordered differential suites, including seed-dependent regressions."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    "core_batch1", "core_batch2_rng_polar", "core_arithm_stat_dft", "core_matmul",
    "core_lapack", "imgproc_batch1", "imgproc_hist_nd", "imgproc_hist_strides", "imgproc_alpha", "imgproc_yuv",
    "core_broadcast", "core_flip", "core_layout_nd", "core_matrix", "core_mix", "core_named_inputs",
    "core_reduce_arg", "core_svb", "core_svd", "core_transpose", "imgproc_integral",
    "imgproc_point_methods", "imgproc_threshold_simd", "imgproc_transform_regression", "imgproc_transforms",
    "simd_arithmetic", "simd_conversion",
)


def replay(name, directory):
    filename = f"diff_{name}.json"
    recorded = json.loads((ROOT / "test_results" / filename).read_text())
    output = directory / filename
    command = [
        sys.executable, "tools/diff_test.py",
        "--ops", ",".join(recorded["ops_in_order"]),
        "--seed", str(recorded["seed"]),
        "--cases", str(recorded["cases_per_op"]),
        "--out", str(output),
    ]
    if recorded.get("arithmetic_spans"):
        command.append("--arithmetic-spans")
    subprocess.run(command, cwd=ROOT, check=True)
    result = json.loads(output.read_text())
    # A change from successful execution to matching exceptions is also a regression.
    for key in ("opencv_commit", "ops_in_order", "cases_per_op", "seed", "by_op", "totals"):
        if result[key] != recorded[key]:
            raise ValueError(f"{filename} changed {key}: expected {recorded[key]}, got {result[key]}")
    return result["totals"]["pass"], sum(op["successful_outputs"] for op in result["by_op"].values())


def main():
    passed, successes = 0, 0
    with tempfile.TemporaryDirectory(prefix="bloodcv-replay-") as tmp:
        for suite in SUITES:
            n, ok = replay(suite, Path(tmp))
            passed += n
            successes += ok
    print(f"{len(SUITES)} suites passed, {passed} comparisons "
          f"({successes} successful calls and {passed - successes} matching errors)")


if __name__ == "__main__":
    main()
