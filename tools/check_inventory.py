#!/usr/bin/env python3
"""Check inventory references and optionally repeat clean header extraction."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "inventory"


def check_links():
    features = json.loads((INVENTORY / "features.json").read_text())["features"]
    ids = set()
    sources = set()
    verified = 0
    for feature in features:
        key = feature["id"]
        if key in ids:
            raise ValueError(f"duplicate feature {key}")
        ids.add(key)
        if feature["status"] != "verified":
            if feature.get("verified_evidence"):
                raise ValueError(f"stale verification evidence on {key}")
            continue
        verified += 1
        tests = feature["tests"]
        if not (feature.get("verified_evidence") and feature["blood_symbol"] and feature["blood_files"]
                and (tests["differential"] or tests["upstream"])):
            raise ValueError(f"missing evidence for {key}")
        for path in feature["blood_files"] + tests["blood"] + tests["differential"]:
            if not (ROOT / path).is_file():
                raise FileNotFoundError(f"{key} refers to {path}")
            sources.add(path)
    print(f"{len(ids)} unique features, {verified} verified entries, {len(sources)} evidence files")


def snapshot():
    files = [*sorted(INVENTORY.glob("*.json")), ROOT / "PORTING.md"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_rebuilds():
    expected = snapshot()
    for args, seed in (([], 101), ([], 207), ([], 361), (["--update-status"], 101)):
        subprocess.run([sys.executable, "tools/gen_inventory.py", *args], cwd=ROOT, check=True,
                       env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        current = snapshot()
        changed = [k for k in expected.keys() | current.keys() if expected.get(k) != current.get(k)]
        if changed:
            raise ValueError(f"inventory changed with seed {seed} and flags {args}: {sorted(changed)}")
    print("Full and incremental regeneration matched the original snapshot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="regenerate inventory files three times and check hashes")
    options = parser.parse_args()
    check_links()
    if options.rebuild:
        check_rebuilds()
