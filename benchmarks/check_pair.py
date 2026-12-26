#!/usr/bin/env python3
"""Exercise the comparison guards against real native output on an odd shape."""

import json
import os
import struct
import subprocess
import unittest

from build_pair import ROOT
from compare import BLOOD, CPP, WORKLOADS, compare_records


class NativePair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = list(WORKLOADS)
        cls.config = {
            "opencv": json.loads((ROOT / "upstream.lock.json").read_text())["opencv"]["tag"],
            "cols": 137,
            "rows": 109,
            "threads": 1,
            "trials": 2,
            "iters_per_trial": 3,
            "warmup": 1,
        }
        env = dict(os.environ, BLOOD_THREADS="1")
        cmd = [CPP, "--paired", "--size", "137x109", "--trials", "2", "--iters", "3", "--warmup", "1"]
        cls.cpp = json.loads(subprocess.check_output(cmd, env=env))
        cls.blood = subprocess.check_output([BLOOD, "137", "109", "2", "3", "1", *cls.names], env=env)

    def test_pair(self):
        results = compare_records(self.cpp, self.blood, self.names, self.config)
        for record in results["records"]:
            for key in ("opencv_cpp", "bloodcv"):
                self.assertEqual(len(record[key]["samples_ns"]), 6)
                self.assertLessEqual(record[key]["median_ms"], record[key]["p95_ms"])

    def test_rejects_corruption(self):
        # Six input hashes, then (three samples + one checksum) per trial.
        for word, error in ((5, "RNG input hashes"), (9, "trial 0"), (13, "trial 1")):
            with self.subTest(word=word):
                corrupt = bytearray(self.blood)
                corrupt[word * 8] ^= 1
                with self.assertRaisesRegex(ValueError, error):
                    compare_records(self.cpp, corrupt, self.names, self.config)
        with self.assertRaises(struct.error):
            compare_records(self.cpp, self.blood[:-1], self.names, self.config)

    def test_rejects_unstable_reference(self):
        unstable = [dict(self.cpp[0], checksum_stable=False), *self.cpp[1:]]
        with self.assertRaisesRegex(ValueError, "unstable"):
            compare_records(unstable, self.blood, self.names, self.config)


if __name__ == "__main__":
    unittest.main()
