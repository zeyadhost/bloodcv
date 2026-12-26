#!/usr/bin/env python3
"""Build both native benchmark programs and check the allocation counter."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_runner_isolated import CORE_FILES, IMGPROC_FILES

CPP = HERE / "cpp/build/cv_bench"
BLOOD = HERE / "build/bloodcv_bench"
ALLOC = HERE / "cpp/build/libmalloc_count.so"
MANIFEST = HERE / "build/pair.json"


def binary_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (CPP, BLOOD, ALLOC)}


def main():
    env = dict(os.environ, BLOOD_TOOLCHAIN_AUTO="0")
    env.setdefault("BLOOD_JOBS", "2")
    BLOOD.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bloodcv-bench-") as temp:
        work = Path(temp)
        for file in ("workspace.blood", "package.blood", "package.lock", "blood-lint.json"):
            shutil.copy2(ROOT / file, work)
        if (ROOT / ".blood").is_dir():
            (work / ".blood").symlink_to(ROOT / ".blood", target_is_directory=True)
        for module, files in (("core", CORE_FILES), ("imgproc", IMGPROC_FILES), ("bench", ["bench.blood", "package.blood"])):
            dst = work / "src" / module
            dst.mkdir(parents=True)
            for name in files:
                shutil.copy2(ROOT / "src" / module / name, dst)
        for args in (
            ["check", "src/bench"],
            ["lint", "src/bench"],
            ["build", "cv_bench.main", "--release", "--opt", "3", "-o", str(BLOOD)],
        ):
            subprocess.run(["blood", *args], cwd=work, env=env, check=True)
    subprocess.run([sys.executable, HERE / "cpp/build_bench.py"], check=True)
    manifest = {
        "blood": subprocess.check_output(["blood", "--version"], env=env, text=True).strip(),
        "blood_flags": "--release --opt 3",
        "BLOOD_CPU": env.get("BLOOD_CPU", "default"),
        "cpp": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "cpp_flags": "-O3 -DNDEBUG -std=c++17",
        "sha256": binary_hashes(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
