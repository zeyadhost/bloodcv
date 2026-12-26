#!/usr/bin/env python3
"""Run native C++ OpenCV microbenchmark smoke suite with LD_PRELOAD alloc stats and cold start timing.

Default runs:
  - threads 1 and threads 14, both default (1920x1080) and --small (512x512)
  - LD_PRELOAD libmalloc_count.so with BCV_ALLOC_OUT per subprocess run
  - >=20 fresh-process --cold runs for wall-clock cold start + binary size
Writes results_smoke_t{T}_{mode}.json and smoke_summary.json in benchmarks/cpp/.
"""
import argparse
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
BIN = BUILD / "cv_bench"
LIB = BUILD / "libmalloc_count.so"


def geomean(vals):
    vals = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,14")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cold-runs", type=int, default=30)
    ap.add_argument("--modes", default="default,small")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--workload", default=None, help="optional comma-separated workload filter")
    args = ap.parse_args()

    thread_list = [int(t) for t in args.threads.split(",") if t.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    binary_bytes = os.path.getsize(BIN)
    summary = {
        "impl": "opencv_cpp",
        "version": "4.14.0",
        "binary": str(BIN),
        "binary_bytes": binary_bytes,
        "trials": args.trials,
        "iters_per_trial": args.iters,
        "warmup": args.warmup,
        "cold_startup_ms": {},
        "runs": [],
        "speedups_vs_t1": {},
        "alloc_counter_selftest": "exact 100 malloc/free verified by build_bench.py (alloc_calls=100, free_calls=100, peak_live_bytes=6400, live_bytes=0)",
    }

    for mode in modes:
        for t in thread_list:
            tag = f"t{t}_{mode}"
            raw_path = ROOT / f"results_smoke_{tag}.json"
            alloc_path = BUILD / f"alloc_{tag}.json"
            cmd = [str(BIN), "--suite", args.suite, "--threads", str(t), "--trials", str(args.trials),
                   "--iters", str(args.iters), "--warmup", str(args.warmup), "--out", str(raw_path)]
            if mode == "small":
                cmd.append("--small")
            if args.workload:
                cmd += ["--workload", args.workload]
            env = dict(os.environ)
            env["LD_PRELOAD"] = str(LIB)
            env["BCV_ALLOC_OUT"] = str(alloc_path)
            t0 = time.perf_counter()
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall_s = time.perf_counter() - t0
            if p.returncode != 0:
                print(p.stdout, p.stderr, file=sys.stderr)
                raise RuntimeError(f"cv_bench failed for {tag} rc={p.returncode}")
            recs = json.loads(raw_path.read_text())
            alloc = json.loads(alloc_path.read_text())
            # Attach per-process-run allocation counters to each raw record (documented process scope).
            for r in recs:
                r["alloc_calls"] = alloc["alloc_calls"]
                r["realloc_calls"] = alloc["realloc_calls"]
                r["peak_live_bytes"] = alloc["peak_live_bytes"]
            raw_path.write_text(json.dumps(recs, indent=2) + "\n")

            unstable = [r["op"] for r in recs if not r.get("checksum_stable")]
            med_geomean = geomean([r["median_ms"] for r in recs])
            run_entry = {
                "tag": tag,
                "mode": mode,
                "threads": t,
                "records": len(recs),
                "raw_file": raw_path.name,
                "wall_s": round(wall_s, 3),
                "median_ms_geomean": med_geomean,
                "checksum_all_stable": len(unstable) == 0,
                "checksum_unstable_ops": unstable,
                "alloc_stats_process_run": alloc,
            }
            summary["runs"].append(run_entry)
            print(f"{tag}: records={len(recs)} unstable={len(unstable)} geomean_med_ms={med_geomean:.4f} "
                  f"alloc_calls={alloc['alloc_calls']} peak_live_bytes={alloc['peak_live_bytes']} wall_s={wall_s:.2f}", flush=True)

    # Cold start timing: >=20 fresh subprocess runs (no LD_PRELOAD to measure pure loader+init path).
    cold_times = []
    for _ in range(max(20, args.cold_runs)):
        t0 = time.perf_counter()
        p = subprocess.run([str(BIN), "--cold"], capture_output=True)
        cold_times.append((time.perf_counter() - t0) * 1000.0)
        if p.returncode != 0:
            raise RuntimeError("cold run failed")
    cold_sorted = sorted(cold_times)
    idx95 = min(len(cold_sorted) - 1, int(0.95 * (len(cold_sorted) - 1)))
    summary["cold_startup_ms"] = {
        "runs": len(cold_times),
        "mean": round(statistics.mean(cold_times), 4),
        "median": round(statistics.median(cold_times), 4),
        "min": round(min(cold_times), 4),
        "p95": round(cold_sorted[idx95], 4),
        "max": round(max(cold_times), 4),
        "note": "wall ms of fresh subprocess `./cv_bench --cold` (1920x1080 CV_8UC3 zeros) without LD_PRELOAD",
    }
    print("cold_startup_ms:", summary["cold_startup_ms"], flush=True)

    # Thread scaling: compare matching mode runs by median_ms ratio.
    by_mode = {}
    for run in summary["runs"]:
        by_mode.setdefault(run["mode"], {})[run["threads"]] = run
    for mode, tmap in by_mode.items():
        if 1 in tmap and len(tmap) > 1:
            t_hi = max(k for k in tmap.keys() if k != 1)
            base_file = ROOT / tmap[1]["raw_file"]
            hi_file = ROOT / tmap[t_hi]["raw_file"]
            b_recs = {r["op"]: r["median_ms"] for r in json.loads(base_file.read_text())}
            h_recs = {r["op"]: r["median_ms"] for r in json.loads(hi_file.read_text())}
            ratios_all = [b_recs[k] / h_recs[k] for k in b_recs if k in h_recs and h_recs[k] > 0]
            summary["speedups_vs_t1"][mode] = {
                f"t{t_hi}_median_speedup_geomean": round(geomean(ratios_all), 4),
                "workloads_compared": len(ratios_all),
            }

    (ROOT / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("wrote", ROOT / "smoke_summary.json")
    for run in summary["runs"]:
        if not run["checksum_all_stable"]:
            print("WARNING unstable checksums in", run["tag"], run["checksum_unstable_ops"], file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
