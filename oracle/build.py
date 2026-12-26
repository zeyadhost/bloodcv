#!/usr/bin/env python3
"""Build the BloodCV native C++ OpenCV reference oracle without touching OpenCV's own build dir.

Compiles each translation unit separately with up to 3 concurrent g++ workers (to avoid
memory spikes and never exceeding the parent's OpenCV ninja build), then links and
regenerates oracle/op_specs.json from the binary's self-registered metadata.
"""
import concurrent.futures
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
OPENCV_SRC = pathlib.Path(os.environ.get("OPENCV_SRC", "/home/zy/bloodcv-upstream/opencv"))
OPENCV_BUILD = pathlib.Path(os.environ.get("OPENCV_BUILD", "/home/zy/bloodcv-upstream/opencv-build"))
BUILD = ROOT / "build"
BIN = BUILD / "bcv_oracle"


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    includes = [f"-I{p}" for p in sorted((OPENCV_SRC / "modules").glob("*/include"))]
    includes.append(f"-I{OPENCV_BUILD}")
    flags = ["-O3", "-std=c++17", "-DNDEBUG", "-Wall", "-Wno-unused-variable", "-Wno-unused-but-set-variable"]
    srcs = [ROOT / "main.cpp", ROOT / "protocol.cpp"] + sorted(ROOT.glob("ops_*.cpp"))
    objs = [BUILD / (s.stem + ".o") for s in srcs]

    def compile_one(pair):
        src, obj = pair
        cmd = ["g++", *flags, *includes, "-c", str(src), "-o", str(obj)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            return f"FAILED {src.name}:\n{p.stderr}"
        return f"ok {src.name}" + (f"\n{p.stderr}" if p.stderr.strip() else "")

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(compile_one, zip(srcs, objs)):
            print(res, flush=True)
            if res.startswith("FAILED"):
                failed = True
    if failed:
        return 1

    libdir = OPENCV_BUILD / "lib"
    libs = ["-lopencv_imgproc", "-lopencv_core"]
    if (libdir / "libopencv_video.so").exists():
        libs.insert(0, "-lopencv_video")
    cmd = ["g++", "-O3", "-std=c++17", *[str(o) for o in objs], f"-L{libdir}",
           f"-Wl,-rpath,{libdir}", *libs, "-lpthread", "-ldl", "-lz", "-o", str(BIN)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout, p.stderr, file=sys.stderr)
        return 1
    print(f"linked {BIN}", flush=True)

    specs = subprocess.run([str(BIN), "--dump-specs"], capture_output=True, text=True, check=True)
    (ROOT / "op_specs.json").write_text(specs.stdout)
    st = subprocess.run([str(BIN), "--selftest"], capture_output=True, text=True)
    print(st.stdout.strip(), st.stderr.strip())
    return st.returncode


if __name__ == "__main__":
    sys.exit(main())
