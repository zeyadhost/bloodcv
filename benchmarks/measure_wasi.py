#!/usr/bin/env python3
"""Measure the Blood WASI suite and check it against the native oracle's bytes."""

import hashlib
import json
import os
import platform
import struct
import subprocess
from pathlib import Path

from compare import WORKLOADS, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODULE = HERE / "build" / "bloodcv_bench.wasm"
REFERENCE = HERE / "results" / "native_t1_512.json"
OUT = HERE / "results" / "wasip1_512.json"


def verify(raw, reference):
    config = reference["config"]
    if (config["cols"], config["rows"], config["threads"], config["trials"],
            config["iters_per_trial"], config["warmup"]) != (512, 512, 1, 15, 30, 3):
        raise ValueError("Native checksum reference has different settings")
    if [r["op"] for r in reference["records"]] != list(WORKLOADS):
        raise ValueError("Native checksum reference has different workload order")
    trials, iters = config["trials"], config["iters_per_trial"]
    count = 7 + len(WORKLOADS) * trials * (iters + 1)
    words = struct.unpack(f"<{count}Q", raw)
    if list(words[:6]) != reference["input_checksums_seeds_11_to_16"]:
        raise ValueError("WASI input bytes differ from the paired native fixtures")
    records = []
    offset = 6
    for record in reference["records"]:
        samples = []
        for trial in range(trials):
            samples.extend(words[offset:offset + iters])
            offset += iters
            if not record["checksum_stable"] or words[offset] != record["checksum"]:
                raise ValueError(f"{record['op']} trial {trial} differs from native OpenCV")
            offset += 1
        result = stats(samples)
        result["throughput_mpix_s"] = config["rows"] * config["cols"] / (1000 * result["median_ms"])
        records.append({"op": record["op"], "checksum": record["checksum"], **result})
    return records


def main():
    env = dict(os.environ, BLOOD_TOOLCHAIN_AUTO="0", BLOOD_WASM_LD=str(HERE / "wasi/wasm-ld"))
    env.setdefault("BLOOD_JOBS", "3")
    flags = ["--target", "wasm32-wasip1", "--release", "--opt", "3"]
    MODULE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["blood", "build", "cv_bench.main", *flags, "-o", MODULE], env=env, cwd=ROOT, check=True)
    reference = json.loads(REFERENCE.read_text())
    raw = subprocess.check_output(["node", HERE / "wasi/run.mjs", MODULE], env=env, cwd=ROOT)
    records = verify(raw, reference)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    report = {
        "config": {k: reference["config"][k] for k in ("rows", "cols", "trials", "iters_per_trial", "warmup")},
        "build": {"blood": subprocess.check_output(["blood", "--version"], text=True, env=env).strip(),
                  "flags": flags, "module_bytes": MODULE.stat().st_size,
                  "sha256": hashlib.sha256(MODULE.read_bytes()).hexdigest()},
        "host": {"node": subprocess.check_output(["node", "--version"], text=True).strip(),
                 "os": platform.platform(), "cpu": cpu, "cpu_affinity": sorted(os.sched_getaffinity(0))},
        "native_checksum_reference": str(REFERENCE.relative_to(ROOT)),
        "input_checksums_seeds_11_to_16": reference["input_checksums_seeds_11_to_16"],
        "records": records,
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified all {len(records)} WASI workloads against native OpenCV output hashes. Wrote {OUT}")


if __name__ == "__main__":
    main()
