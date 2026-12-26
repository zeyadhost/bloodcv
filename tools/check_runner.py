#!/usr/bin/env python3
"""Protocol regressions for strided N-D histograms and output layout checks."""

import struct
import unittest
from pathlib import Path

from diff_test import CV_8U, CV_32F, MatSpec, compare_mats, make_type, no_array_spec, run_binary_batches


ROOT = Path(__file__).resolve().parents[1]


class HistogramWire(unittest.TestCase):
    def test_padded_inputs_and_unsupported_output(self):
        hist = MatSpec(2, 2, CV_32F, struct.pack("<10f", 1, 2, 3, 4, 99, 99, 5, 6, 7, 8),
                       ndims=3, sizes=[2, 2, 2], steps=[24, 8, 4])
        image = MatSpec(1, 2, make_type(CV_8U, 3), bytes([0, 0, 0, 255, 255, 255]))
        channels = ("i64vec", [0, 1, 2])
        ranges = ("f64vec", [0, 256] * 3)
        cases = [
            (0, "imgproc.compareHistND", [("i64", 2)], [hist, hist], []),
            (1, "imgproc.calcBackProjectND", [channels, ranges], [hist, image], []),
            (2, "imgproc.calcHistND", [channels, ("i64vec", [2] * 3), ranges, ("i64", 1)],
             [no_array_spec(), image], [hist]),
        ]
        oracle = run_binary_batches([ROOT / "oracle/build/bcv_oracle"], cases)
        blood = run_binary_batches([ROOT / "build/bloodcv_runner"], cases)
        for result in (oracle, blood):
            self.assertEqual(result[0]["scalars"], [36])
            self.assertEqual(result[1]["mats"][0]["data"], bytes([1, 8]))
        # This is an explicit gap, excluded from the parity pass counts.
        self.assertEqual(oracle[2]["mats"][0]["steps"], [24, 8, 4])
        self.assertEqual(blood[2]["status"], -9991)

    def test_same_bytes_cannot_hide_a_different_step(self):
        ref = dict(ndims=2, typ=CV_8U, sizes=[2, 2], steps=[8, 1], data=b"abcd")
        other = dict(ref, steps=[2, 1])
        ok, detail, _ = compare_mats(ref, other, {"type": "exact"})
        self.assertFalse(ok)
        self.assertIn("steps", detail)


if __name__ == "__main__":
    unittest.main()
