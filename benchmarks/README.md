# Paired native benchmarks

From the repository root, rebuild after source changes and run the comparison checks.

```sh
python3 benchmarks/build_pair.py
python3 benchmarks/check_pair.py
python3 benchmarks/compare.py --out benchmarks/results/native_t1_512.json
python3 benchmarks/compare.py --threads 14 --size 1920x1080 --out benchmarks/results/native_t14_1080.json
```

The default run uses 512×512 images, one thread, three warmup iterations, 15 trials
of 30 timed operations per workload, and 30 fresh launches per binary. For a quick
smoke run use `--trials 2 --iters 3 --cold-runs 2`. To select a subset, pass
`--workload add_8u,transpose_32f`. The driver marks smaller runs as smoke tests.
Use a quiet machine for reported timings.

## What a report measures

- The two release programs run sequentially. OpenCV runs first. Python launches
  them and computes all summaries from the nanosecond samples. Each native
  program times individual calls after warmup. The thread setting is passed
  to both programs. Individual kernels may use fewer threads.
- The paired suite covers 17 workloads from the [C++ harness](cpp/README.md).
  It checks the inventory entries listed in [compare.py](compare.py) for
  differential evidence. The C++ `--paired` mode and [Blood program](../src/bench/bench.blood)
  allocate the same six input and eight destination matrices, even for a subset.
  Each program generates its inputs separately using seeds 11 through 16.
- The driver compares all six input hashes before accepting any result. It
  checks the destination bytes after each trial against a stable OpenCV hash,
  including during the allocation pass. The paired mode retains all 64 bits
  of the C++ harness's rolling hash. The threshold benchmarks hash the output
  image. The returned threshold is tested separately in the differential suite.
- `samples_ns` contains each iteration in trial order. Quantiles interpolate at
  `q * (N - 1)` in the sorted sample list. Throughput uses the input pixel
  count and median latency. A speedup of 2 means BloodCV took half as long
  as OpenCV. The geometric mean weights each selected workload equally.
- `peak_rss_kib` covers the timed process through its final workload, including
  setup. Both programs prefer Linux `VmHWM` to avoid counting the parent
  process's pre-exec RSS. `allocation_profile_process` counts intercepted
  allocations across an additional whole process with one warmup and one
  measured call per workload, including startup, fixture construction and
  reporting. The driver discards timings from these instrumented runs.
- Cold latency includes process startup, one 1920-row by 1080-column zeroed
  8-bit three-channel image, a read of its first byte, and process exit.
  No interposer runs during cold or timed trials. The file sizes of shared
  objects are listed separately from the size of the executable.

These comparisons require the pinned Linux setup described in
[BENCHMARKS.md](../BENCHMARKS.md). Each report records compiler flags,
executable hashes, the host CPU and its scheduling affinity.
