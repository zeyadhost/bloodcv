#!/usr/bin/env python3
"""Build `cv_runner.main` in an isolated temporary package tree so concurrent module workers'
unintegrated or transiently non-compiling files elsewhere in `src/` cannot block runner builds.

Includes only core files listed in `CORE_FILES` (files integrated into `cv_runner`) plus `src/runner/`.
Reuses the main repo's `.blood` directory via symlink (Blood store uses file locks).
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMGPROC_FILES = [
    "color_consts.blood",
    "color.blood",
    "color_yuv.blood",
    "threshold.blood",
    "histograms.blood",
    "transforms.blood",
    "integral.blood",
]

CORE_FILES = [
    "consts.blood",
    "error.blood",
    "sat.blood",
    "types.blood",
    "mat.blood",
    "setto.blood",
    "copy.blood",
    "convert.blood",
    "layout.blood",
    "layout_nd.blood",
    "reduce_arg.blood",
    "broadcast.blood",
    "rng.blood",
    "polar.blood",
    "explog_tab.blood",
    "arithm.blood",
    "stat.blood",
    "dft.blood",
    "dft_tab.blood",
    "matmul.blood",
    "lapack.blood",
    "svd.blood",
    "matrix_extra.blood",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/bloodcv_runner_build")
    ap.add_argument("--out", default=str(ROOT / "build" / "bloodcv_runner"))
    ap.add_argument("--extra-core", default="", help="comma-separated additional core .blood filenames")
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()

    bdir = Path(args.dir)
    if bdir.exists():
        # Remove symlink safely without touching target; clear copied files.
        for child in bdir.iterdir():
            if child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    (bdir / "src" / "core").mkdir(parents=True)
    (bdir / "src" / "imgproc").mkdir(parents=True)
    (bdir / "src" / "runner").mkdir(parents=True)

    for filename in ("workspace.blood", "package.blood", "blood-lint.json"):
        shutil.copy2(ROOT / filename, bdir / filename)
    if (ROOT / "package.lock").exists():
        shutil.copy2(ROOT / "package.lock", bdir / "package.lock")
    blood_dir = ROOT / ".blood"
    if blood_dir.exists():
        (bdir / ".blood").symlink_to(blood_dir, target_is_directory=True)

    core_list = list(CORE_FILES) + [x for x in args.extra_core.split(",") if x]
    for name in core_list:
        src = ROOT / "src" / "core" / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, bdir / "src" / "core" / name)

    for name in IMGPROC_FILES:
        src = ROOT / "src" / "imgproc" / name
        if src.exists():
            shutil.copy2(src, bdir / "src" / "imgproc" / name)

    shutil.copy2(ROOT / "src/runner/package.blood", bdir / "src/runner/package.blood")
    for f in (ROOT / "src" / "runner").glob("*.blood"):
        if f.name.endswith("_tests.blood"):
            continue
        shutil.copy2(f, bdir / "src" / "runner" / f.name)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bdir / "bloodcv_runner"

    env = dict(os.environ)
    env["BLOOD_TOOLCHAIN_AUTO"] = "0"
    env.setdefault("BLOOD_JOBS", "3")
    cmd = ["blood", "build", "cv_runner.main", "--release", "--opt", "3", "-o", str(tmp_bin)]
    if args.dev:
        cmd = ["blood", "build", "cv_runner.main", "--dev", "-o", str(tmp_bin)]
    res = subprocess.run(cmd, cwd=bdir, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-4000:])
        print(res.stderr[-4000:])
        raise SystemExit(res.returncode)
    shutil.copy2(tmp_bin, out_path)
    out_path.chmod(0o755)
    print(f"Built isolated runner -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
