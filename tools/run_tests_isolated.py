#!/usr/bin/env python3
"""Run `blood check` and `blood test` on an explicit set of `.blood` files inside an isolated
package directory so unintegrated/concurrently-edited files elsewhere in `src/` cannot break load.

Usage:
  python3 tools/run_tests_isolated.py \
    --files src/core/consts.blood src/core/mat.blood ... \
    --tests src/core/rng_polar_tests.blood
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=[], help="non-test source .blood files to include")
    ap.add_argument("--tests", nargs="+", required=True, help="test files to include and run")
    ap.add_argument("--dir", default="/tmp/bloodcv_isolated_tests")
    ap.add_argument("--release", action="store_true")
    args = ap.parse_args()

    bdir = Path(args.dir)
    if bdir.exists():
        for child in bdir.iterdir():
            if child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    (bdir / "src").mkdir(parents=True)

    for filename in ("workspace.blood", "package.blood", "blood-lint.json"):
        shutil.copy2(ROOT / filename, bdir / filename)
    if (ROOT / "package.lock").exists():
        shutil.copy2(ROOT / "package.lock", bdir / "package.lock")
    if (ROOT / ".blood").exists():
        (bdir / ".blood").symlink_to(ROOT / ".blood", target_is_directory=True)

    all_files = list(dict.fromkeys(list(args.files) + list(args.tests)))
    rel_paths = []
    for rel in all_files:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(src)
        dst = bdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rel_paths.append(str(rel))

    env = dict(os.environ)
    env["BLOOD_TOOLCHAIN_AUTO"] = "0"
    env.setdefault("BLOOD_JOBS", "2")

    chk = subprocess.run(["blood", "check", "--all-errors"] + rel_paths, cwd=bdir, env=env, capture_output=True, text=True)
    print("check rc=", chk.returncode)
    if chk.returncode != 0:
        print(chk.stdout[-4000:])
        print(chk.stderr[-4000:])

    tcmd = ["blood", "test"] + rel_paths + (["--release"] if args.release else [])
    tst = subprocess.run(tcmd, cwd=bdir, env=env, capture_output=True, text=True)
    print("test rc=", tst.returncode)
    print(tst.stdout[-3000:])
    if tst.returncode != 0:
        print(tst.stderr[-3000:])
        raise SystemExit(tst.returncode)


if __name__ == "__main__":
    main()
