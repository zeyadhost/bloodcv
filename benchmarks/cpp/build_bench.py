#!/usr/bin/env python3
"""Build native C++ OpenCV microbenchmark binary and LD_PRELOAD allocation counter."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
OPENCV_SRC = pathlib.Path(os.environ.get("OPENCV_SRC", "/home/zy/bloodcv-upstream/opencv"))
OPENCV_BUILD = pathlib.Path(os.environ.get("OPENCV_BUILD", "/home/zy/bloodcv-upstream/opencv-build"))
BUILD = ROOT / "build"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    run(["gcc", "-O2", "-std=c11", "-shared", "-fPIC", "-Wall", ROOT / "malloc_count.c",
         "-o", BUILD / "libmalloc_count.so"])
    run(["gcc", "-O2", ROOT / "malloc_count_test.c", f"-L{BUILD}", f"-Wl,-rpath,{BUILD}",
         "-lmalloc_count", "-o", BUILD / "malloc_count_test"])

    env = dict(os.environ)
    out_json = BUILD / "alloc_test.json"
    env["BCV_ALLOC_OUT"] = str(out_json)
    env["LD_PRELOAD"] = str(BUILD / "libmalloc_count.so")
    p = subprocess.run([str(BUILD / "malloc_count_test")], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        print("malloc_count_test crashed:", p.stderr, file=sys.stderr)
        return 1
    stats = json.loads(out_json.read_text())
    expected = {"alloc_calls": 100, "free_calls": 100, "bytes_allocated_total": 6400, "live_bytes": 0, "peak_live_bytes": 6400}
    for k, v in expected.items():
        if stats[k] != v:
            print(f"malloc_count_test mismatch {k}: got {stats[k]} expected {v}", file=sys.stderr)
            return 1
    print("malloc_count_test exact counters OK:", stats, flush=True)

    incs = [f"-I{OPENCV_SRC}/modules/core/include", f"-I{OPENCV_SRC}/modules/imgproc/include", f"-I{OPENCV_BUILD}"]
    libdir = OPENCV_BUILD / "lib"
    run(["g++", "-O3", "-DNDEBUG", "-std=c++17", *incs, ROOT / "cv_bench.cpp",
         f"-L{libdir}", f"-Wl,-rpath,{libdir}", "-lopencv_imgproc", "-lopencv_core",
         "-lpthread", "-ldl", "-lz", "-o", BUILD / "cv_bench"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
