# BloodCV Contributor / Agent Guide

BloodCV is a native, pure-Blood port of OpenCV `4.14.0` (`0654a42e19215ef25b1d367d822f3c630447e7c7`).
Toolchain is pinned to Blood `0.0.23` (source tag `v0.0.23`, commit `f3fc22cb0beab5bef698feaf274a7d472deb61af`).
**Never link OpenCV or call OpenCV C++ from Blood library code.** The C++ OpenCV build is used ONLY as a
test oracle and native benchmark baseline.

## Pinned locations

- Upstream OpenCV source: `/home/zy/bloodcv-upstream/opencv` (detached at tag `4.14.0`)
- Reference build: `/home/zy/bloodcv-upstream/opencv-build` (Release, shared, tests+perf ON, IPP/OpenCL/TBB/FFmpeg/GStreamer OFF)
- Blood source (pinned tag `v0.0.23`): `/home/zy/bloodcv-upstream/blood`
- `blood` binary: `/home/zy/.local/bin/blood` (`blood 0.0.23`, `toolchain: "0.0.23"` in `package.blood`)
- Keep all work local. **Do not push to GitHub or create remotes.**

## Hard Blood syntax / ownership rules (v0.0.23)

Read `blood guide language`, `blood guide ownership`, `blood guide traps` if unsure. Common traps:
- **No `let mut`**, no `var`: write `let x = ...` (`let` locals are mutable). Never `x: mut T` — write `mut x: T` in params and `f(mut x)` at call sites.
- **No `;`**, no `/* */` comments (only `//` and `///`), no `::` (`std.u64.MAX`, `cv.Mat`), no `as` (`x.to_u64()`, `x.to_i32()`, `x.to_f64()`).
- **No `?` after `.get`** unless `Option` return: `v.get(i)` returns `T fails { NotFound }` (clones!); use `v[i]` (bounds-checked trap, fastest inside proven loops) or `v.get_view(i)`. For `fails` propagation use `foo()?`.
- Numeric literals need a type cue when not inferred: `0u8`, `0u64`, `1.0f32`, `let n: u64 = 0`.
- Closures: `{ x => ... }`, `{ a, b => ... }` (NO parens around params unless `{ (a: T, b: U) -> R => ... }`). Pass closures directly into calls (cannot capture into stored `fn(...)` values).
- Match must be exhaustive; error enum variants `.Some(x)` / `.Ok(x)` / `.Err(e)` use leading dot. Catch errors: `try { f()? } catch { cv.Error { code, msg } => ... }` or `try { ... } catch { e => ... }` (named struct patterns `Error { code }`).
- Visibility: write `pub` on exported items and `pub` struct fields, `priv` on hidden items/fields (bare `fn` defaults public but Blood lint/AGENTS prefers explicit `pub`/`priv`). Note: a `priv` free function is callable by short name from other files in the SAME package and namespace.
- Types `Mat` etc.: methods are `pub fn Mat.foo(m: Mat, ...) -> R { ... }` called as `m.foo()`; `mut m: Mat` param means `m.foo()` auto-mut-borrows when `m` is mutable at call site.
- `@overflow(wrap)` on functions for wrapping integer arithmetic (fixed-point kernels!); otherwise `+ - *` trap on integer overflow. Casting integers wraps (`x.to_u8()` truncates; clamp first or use `cv.saturate_*` helpers!).
- `@intrinsic` and `std.rt.*` are std-only — do NOT use them. `cv` core is 100% safe pure Blood (no `std.Unsafe`, no FFI needed).

## Core matrix representation (`src/core/mat.blood`, namespace `cv`)

- `cv.Mat` owns `buf: Vec<u8>` (tightly allocated logical span `(rows-1)*step + row_bytes`, `row_step` bytes per row, `pub rows: i32`, `pub cols: i32`, `typ()` OpenCV type code `CV_MAKETYPE(depth, cn)`).
- `cv.MatView` (`@derive(Copy)`) is a read-only zero-copy view `{ bytes: [u8], rows, cols, row_step, typ, ... }` with origin `from { m }`.
- `cv.MatMut` is a writable zero-copy view over a strided span; its `row_mut(r)` / slice methods write through to parent `Mat` bytes.
- **`InputArray` convention:** pass `cv.MatView` (`m.view_of()`, `m.roi(rect)`, `m.row_view(r)`); optional masks are `mask: cv.MatView` where `mask.is_empty()` means `noArray()`.
- **`OutputArray` convention:** `mut dst: cv.Mat` with `dst.create(rows, cols, typ)` (reuses buffer iff `dims <= 2 && rows == old_rows && cols == old_cols && typ == old_typ && !is_empty`, matching OpenCV `Mat::create`; otherwise reallocates with tight `step = cols*elem_size`).
- For low-level kernels shared by `Mat` and `MatView`, write slice kernels over `(bytes: [u8], step: u64, ...)` and `(mut out: [u8], ostep: u64, ...)` so zero-copy views and owned matrices share the exact same code path!
- Exact OpenCV `saturate_cast` and `cvRound` (ties-to-even, `INT_MIN` on NaN/out-of-range for `int` cast) live in `src/core/sat.blood` (`cv.round_i32`, `cv.cvt_u8_f64`, `cv.cvt_i16_f64`, etc.) — always use them instead of `.to_u8()` (which truncates!).
- Exact `Scalar` is `cv.Scalar { v0, v1, v2, v3 }` (`f64` fields), helper `cv.scalar(v)` / `cv.scalar4(a,b,c,d)` / `cv.scalar_zero()`; channel `k` via `s.at(k)` and `s.with(k, val)`.

## Namespace & naming mapping

- `core` module -> `namespace cv` (`cv.Mat`, `cv.add`, `cv.gemm`, `cv.dft`, `cv.Pca`, `cv.Svd`).
- Every other module `<m>` -> `namespace cv.<m>` (`cv.imgproc.cvt_color`, `cv.imgproc.gaussian_blur`, `cv.imgcodecs.imread`, `cv.calib3d.solve_pnp`, `cv.ml.Svm`, `cv.features2d.Sift`...).
- Function names: `snake_case` of OpenCV name (`cvtColor` -> `cvt_color`, `imread` -> `imread`, `warpAffine` -> `warp_affine`, `Sobel` -> `sobel`). Type names: `UpperCamel` (`Mat`, `Svm`, `Sift`, `Pca`, `Svd`). Constants: `UPPER_SNAKE` with exact OpenCV value (`CV_8UC3 = 16`, `COLOR_BGR2GRAY = 6`, etc. — NEVER guess numeric values; read the pinned headers).
- Default arguments: Blood has no default function args, so provide `(fn_name)` with OpenCV defaults filled in and `(fn_name_with(...))` or explicit parameter variants for non-default flags (e.g. `cvt_color(src, dst, code)` uses `dst_cn = 0`, `cvt_color_cn(src, dst, code, dst_cn)`). Document every such signature choice in `PORTING.md` notes / symbol mapping.

## Tests, quality gates, commits

- Inner loop: `BLOOD_TOOLCHAIN_AUTO=0 BLOOD_JOBS=4 blood test src/core/<name>_tests.blood` (piped output is compact).
- Finish gate before handing off: `BLOOD_TOOLCHAIN_AUTO=0 blood check src/<your_dir>` and `blood lint src/<your_dir>` (or repo paths you own), plus relevant `blood test --release`.
- Benchmarks of Blood code should be built `--release --opt 3` (or `--lto thin` with `ld.lld`) for comparison against C++ OpenCV `-O3 -DNDEBUG`, same `BLOOD_THREADS` / `cv::setNumThreads`.
- Never mark a feature verified without differential test evidence against the native C++ OpenCV oracle (byte-identical for integer-exact ops, explicit documented tolerances for float ops) or ported upstream tests. No stubs returning zeros/unchanged inputs! If blocked by a Blood compiler limitation, reproduce it minimally, document exact diagnostic and upstream Blood issue/blocker in `PORTING.md`, and keep working on unaffected functions.
