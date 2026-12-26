#!/usr/bin/env python3
"""Compare native kernels. Measurement happens only in the native executables."""

import argparse
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from build_pair import ALLOC, BLOOD, CPP, MANIFEST, ROOT, binary_hashes

# Order matches cv_bench --paired. Every case needs evidence in the inventory.
WORKLOADS = {
    "add_8u": "core:cv:add#0",
    "add_8uc3": "core:cv:add#0",
    "add_32f": "core:cv:add#0",
    "sub_8u": "core:cv:subtract#0",
    "mul_8u": "core:cv:multiply#0",
    "mul_32f": "core:cv:multiply#0",
    "addWeighted_8uc3": "core:cv:addWeighted#0",
    "convertTo_8u_to_32f": "core:cv:cv::Mat::convertTo#0",
    "convertTo_32f_to_8u": "core:cv:cv::Mat::convertTo#0",
    "transpose_8u": "core:cv:transpose#0",
    "transpose_32f": "core:cv:transpose#0",
    "flip_h_8uc3": "core:cv:flip#0",
    "flip_v_8uc3": "core:cv:flip#0",
    "threshold_otsu": "imgproc:cv:threshold#0",
    "threshold_8u": "imgproc:cv:threshold#0",
    "equalizeHist_8u": "imgproc:cv:equalizeHist#0",
    "calcHist_8u": "imgproc:cv:calcHist#0",
}


def stats(ns):
    if not ns or min(ns) <= 0:
        raise ValueError("Missing or nonpositive duration")
    ms = sorted(x / 1e6 for x in ns)

    def percentile(q):
        pos = q * (len(ms) - 1)
        lo = math.floor(pos)
        return ms[lo] + (pos - lo) * (ms[math.ceil(pos)] - ms[lo])

    return {
        "mean_ms": statistics.mean(ms),
        "median_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "min_ms": ms[0],
        "stddev_ms": statistics.pstdev(ms),
        "samples_ns": ns,
    }


def compare_records(cpp, blood, names, config):
    """Validate every fixture and every trial before reporting latency ratios."""
    trials, iters = config["trials"], config["iters_per_trial"]
    nwords = 7 + len(names) * trials * (iters + 1)
    words = struct.unpack(f"<{nwords}Q", blood)
    inputs, peak = list(words[:6]), words[-1]
    if [r["op"] for r in cpp] != names:
        raise ValueError("C++ workload list or order differs from request")
    results = []
    offset = 6
    for record in cpp:
        name = record["op"]
        if record["version"] != config["opencv"] or any(
            record[k] != config[k] for k in ("rows", "cols", "threads", "trials", "iters_per_trial", "warmup")
        ):
            raise ValueError(f"{name}: incorrect reference version or run settings")
        if record["input_checksums"] != inputs:
            raise ValueError(f"{name}: RNG input hashes differ: {record['input_checksums']} vs {inputs}")
        if not record["checksum_stable"] or len(record["samples_ns"]) != trials * iters:
            raise ValueError(f"{name}: unstable C++ output or incomplete samples")
        samples = []
        for trial in range(trials):
            samples.extend(words[offset : offset + iters])
            offset += iters
            if words[offset] != record["checksum"]:
                raise ValueError(
                    f"{name}, trial {trial}: checksum {words[offset]} != OpenCV {record['checksum']}"
                )
            offset += 1
        ref, native = stats(record["samples_ns"]), stats(samples)
        for impl in (ref, native):
            impl["throughput_ops_s"] = 1000 / impl["median_ms"]
            impl["throughput_mpix_s"] = impl["throughput_ops_s"] * record["rows"] * record["cols"] / 1e6
        results.append(
            {
                "op": name,
                "feature_id": WORKLOADS[name],
                "type_name": record["type_name"],
                "type_code": record["type_code"],
                "checksum": record["checksum"],
                "checksum_stable": True,
                "opencv_cpp": ref,
                "bloodcv": native,
                "speedup": ref["median_ms"] / native["median_ms"],
            }
        )
    return {
        "input_checksums_seeds_11_to_16": inputs,
        "peak_rss_kib": {"opencv_cpp": max(x["peak_rss_kb"] for x in cpp), "bloodcv": peak or None},
        "geomean_speedup": statistics.geometric_mean(r["speedup"] for r in results),
        "records": results,
    }


def run_pair(config, names, env, alloc_dir=None):
    width, height = config["cols"], config["rows"]
    counts = [str(config[k]) for k in ("trials", "iters_per_trial", "warmup")]
    cpp = [
        CPP,
        "--paired",
        "--size",
        f"{width}x{height}",
        "--threads",
        str(config["threads"]),
        "--trials",
        counts[0],
        "--iters",
        counts[1],
        "--warmup",
        counts[2],
        "--workload",
        ",".join(names),
    ]
    blood = [BLOOD, str(width), str(height), *counts, *names]

    def run(cmd):
        child_env = env.copy()
        if alloc_dir:
            child_env.update(LD_PRELOAD=str(ALLOC), BCV_ALLOC_OUT=str(alloc_dir / cmd[0].name))
        return subprocess.check_output(cmd, env=child_env)

    return compare_records(json.loads(run(cpp)), run(blood), names, config)


def executable_info(path, cold_runs, env):
    deps = {}
    for line in subprocess.check_output(["ldd", path], text=True, env=env).splitlines():
        for word in line.split():
            if word.startswith("/"):
                lib = Path(word).resolve()
                deps[str(lib)] = lib.stat().st_size
    startup = []
    for _ in range(cold_runs):
        start = time.perf_counter_ns()
        subprocess.run([path, "--cold"], env=env, check=True)
        startup.append(time.perf_counter_ns() - start)
    return {"binary_bytes": path.stat().st_size, "shared_library_bytes": deps, "cold_startup": stats(startup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", default="512x512", help="WIDTHxHEIGHT")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cold-runs", type=int, default=30)
    parser.add_argument("--workload", help="comma-separated subset of paired workloads")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        width, height = map(int, args.size.split("x"))
    except ValueError:
        parser.error("--size requires WIDTHxHEIGHT")
    if min(width, height, args.threads, args.iters, args.trials, args.cold_runs) < 1 or args.warmup < 0:
        parser.error("sizes and counts must be positive (warmup may be zero)")
    if max(width, height, args.threads, args.trials * args.iters, args.warmup) > 2**31 - 1:
        parser.error("dimensions, sample count and thread count must fit C++ int")
    requested = set(args.workload.split(",")) if args.workload is not None else set(WORKLOADS)
    if requested - WORKLOADS.keys():
        parser.error(f"unknown workloads: {sorted(requested - WORKLOADS.keys())}")
    names = [n for n in WORKLOADS if n in requested]
    inventory = {}
    for module in ("core", "imgproc"):
        inventory.update(json.loads((ROOT / f"inventory/status_{module}.json").read_text()))
    for name in names:
        feature = inventory[WORKLOADS[name]]
        if feature["status"] != "verified" or not feature.get("verified_evidence"):
            parser.error(f"{name} has no verified inventory evidence")
    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    if not MANIFEST.exists():
        parser.error("build benchmarks with python3 benchmarks/build_pair.py first")
    build = json.loads(MANIFEST.read_text())
    if build["sha256"] != binary_hashes() or build["blood"] != lock["blood"]["compiler_banner"]:
        parser.error("benchmark binaries changed or toolchain differs from pin, rerun build_pair.py")

    env = dict(os.environ, BLOOD_THREADS=str(args.threads))
    env.pop("LD_PRELOAD", None)
    env.pop("BCV_ALLOC_OUT", None)
    config = {
        "opencv": lock["opencv"]["tag"],
        "cols": width,
        "rows": height,
        "threads": args.threads,
        "trials": args.trials,
        "iters_per_trial": args.iters,
        "warmup": args.warmup,
        "cold_runs": args.cold_runs,
        "smoke_only": args.trials < 15 or args.iters < 30 or args.cold_runs < 30 or args.warmup == 0,
    }
    print(
        f"Measuring {len(names)} paired workloads at {width}x{height}, "
        f"{args.threads} thread(s), {args.trials} x {args.iters} samples",
        flush=True,
    )
    result = run_pair(config, names, env)
    # Count whole-process allocation traffic separately. LD_PRELOAD changes both
    # allocation costs and address alignment, so discard all timings from it.
    profile = dict(config, trials=1, iters_per_trial=1, warmup=1)
    with tempfile.TemporaryDirectory(prefix="bloodcv-alloc-") as temp:
        folder = Path(temp)
        counted = run_pair(profile, names, env, folder)
        if [r["checksum"] for r in counted["records"]] != [r["checksum"] for r in result["records"]]:
            raise ValueError("Allocation tracing changed kernel results")
        allocations = {
            "trials": 1,
            "iters_per_trial": 1,
            "warmup": 1,
            "opencv_cpp": json.loads((folder / CPP.name).read_text()),
            "bloodcv": json.loads((folder / BLOOD.name).read_text()),
        }
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = {
        "config": config,
        "build": build,
        "host": {
            "cpu": cpu,
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
        },
        "executables": {
            "opencv_cpp": executable_info(CPP, args.cold_runs, env),
            "bloodcv": executable_info(BLOOD, args.cold_runs, env),
        },
        "allocation_profile_process": allocations,
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for r in result["records"]:
        print(
            f"{r['op']:22} OpenCV {r['opencv_cpp']['median_ms']:9.5f} ms  "
            f"BloodCV {r['bloodcv']['median_ms']:9.5f} ms  speedup {r['speedup']:.4f}x"
        )
    print(f"{len(names)} matches, geomean speedup {result['geomean_speedup']:.4f}x; wrote {args.out}")


if __name__ == "__main__":
    main()
