<img src="assets/icon.svg" width="64" height="64" alt="">

# BloodCV

A native Blood port of OpenCV, targeting full functional parity with pinned upstream OpenCV
`4.14.0` (commit `0654a42e19215ef25b1d367d822f3c630447e7c7`) and Blood toolchain `0.0.23`
(source tag `v0.0.23`, commit `f3fc22cb0beab5bef698feaf274a7d472deb61af`).

BloodCV implements OpenCV algorithms natively in idiomatic Blood (zero-RC buffers, slice-based
views and `simd<T, N>` kernels). The current kernels run serially. BloodCV has no runtime
dependency on OpenCV. The pinned native C++ build supplies the differential test oracle and
performance baseline.

## Current status

The port is incomplete. Of 15,966 inventoried entries, 584 have evidence for the documented
scope, including 478 constants, 90 core overloads and 16 imgproc overloads. Another 40 have
implementations awaiting full verification. The remaining entries include 15,277 pending items
and 65 marked inapplicable. See the per-overload notes for supported formats and exceptions.

- [`PORTING.md`](PORTING.md) — generated parity matrix with status, symbol mappings,
  implementation files and test evidence for the inventoried declarations.
- [`TESTING.md`](TESTING.md) — test strategy, differential wire protocol and reproduction commands.
- [`BENCHMARKS.md`](BENCHMARKS.md) — native C++ vs native Blood methodology and raw measured results.
- [`CHANGELOG.md`](CHANGELOG.md) — release/change history following Keep a Changelog 1.1.0.
- [`inventory/features.json`](inventory/features.json) and [`upstream.lock.json`](upstream.lock.json) —
  machine-readable upstream feature inventory and pinned revisions/build flags.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSE`](LICENSE) — Apache-2.0 license and
  third-party attribution.

## Reproducible setup

1. Clone upstream repos and check out the pinned commits in `upstream.lock.json` (Blood `v0.0.23`
   `f3fc22cb0beab5bef698feaf274a7d472deb61af`, OpenCV `4.14.0` `0654a42e19215ef25b1d367d822f3c630447e7c7`).
2. Use Blood toolchain `0.0.23` (`workspace.blood` pins `toolchain: "0.0.23"` and `package.lock`
   locks first-party packages `image` and `blas` to exact commit and BLAKE3 content hashes).
3. Build reference OpenCV C++ shared libraries, tests and perf tests using the CMake flags recorded
   in `upstream.lock.json`.

## Quick inner loop

```sh
BLOOD_TOOLCHAIN_AUTO=0 blood test src/core
BLOOD_TOOLCHAIN_AUTO=0 blood check src/core
BLOOD_TOOLCHAIN_AUTO=0 blood lint src/core
```

All work stays local until explicitly authorized for publication.
