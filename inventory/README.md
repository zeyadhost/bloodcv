# BloodCV Inventory & Status Override System

Machine-readable inventory of pinned **OpenCV 4.14.0** (`0654a42e19215ef25b1d367d822f3c630447e7c7`) used to
generate `PORTING.md` and track BloodCV parity evidence.

## Commands

```bash
# Full deterministic regeneration from upstream headers + CMake + tests + perf,
# then apply overrides.json + status_*.json and render PORTING.md (~10-15s)
python3 tools/gen_inventory.py

# Fast path (<5s): load existing inventory/features.json, re-apply overrides.json
# and all inventory/status_*.json, write features.json, and run gen_porting_md.py
python3 tools/gen_inventory.py --update-status

# Re-render PORTING.md only from existing inventory/*.json
python3 tools/gen_porting_md.py

# Check evidence links, three clean rebuilds and the incremental update
python3 tools/check_inventory.py --rebuild
```

`features.json` is **byte-identical across repeated full runs** when status overrides do not change
(sorted lists, sorted JSON keys, deterministic overload numbering, and no wall-clock timestamps — the
pinned `opencv_commit` is recorded instead). None of the scripts write to upstream OpenCV or to
`src/`, `oracle/`, or `benchmarks/`.

## Files & schemas

### `modules.json`
```json
{
  "schema_version": 1,
  "opencv_version": "4.14.0",
  "opencv_commit": "0654a42e...",
  "topological_order": ["core", "flann", "imgproc", "..."],
  "modules": {
    "core": {
      "name": "core",
      "classification": "cxx_library",
      "cmake_macro": "ocv_add_module",
      "depends": [],
      "optional_deps": [],
      "private_required_deps": [],
      "wrap": ["java", "js", "objc", "python"],
      "sources_count": 92,
      "source_lines": 83107,
      "sources": ["modules/core/src/..."],
      "public_headers_count": 148,
      "public_headers": ["modules/core/include/opencv2/core.hpp", "..."],
      "test_files_count": 31,
      "test_files": ["modules/core/test/...cpp"],
      "test_files_total_cpp": 32,
      "perf_files_count": 26,
      "perf_files": ["modules/core/perf/...cpp"],
      "umbrella_header": "modules/core/include/opencv2/core.hpp",
      "test_binary": "/home/zy/bloodcv-upstream/opencv-build/bin/opencv_test_core",
      "test_binary_exists": false,
      "topo_rank": 0
    }
  }
}
```

- All 21 upstream module directories are present.
- `classification` values:
  - `cxx_library` (15): `core`, `imgproc`, `imgcodecs`, `videoio`, `highgui`, `video`, `photo`, `ml`,
    `features2d`, `flann`, `calib3d`, `objdetect`, `stitching`, `dnn`, `gapi` — all declared via
    `ocv_add_module`/`ocv_define_module` with CMake class `PUBLIC` (no `INTERNAL`/`BINDINGS` category flag).
  - `test_framework` (1): `ts` (`ocv_add_module(ts INTERNAL ...)`).
  - `umbrella` (1): `world` (`ocv_add_module(world opencv_core)`).
  - `language_binding` (4): `java`, `js`, `objc`, `python`.
- `depends` comes from positional `opencv_*` arguments and the `REQUIRED` block of `ocv_add_module` /
  `ocv_define_module` (keyword semantics match `ocv_add_dependencies` in `cmake/OpenCVModule.cmake`).
  `OPTIONAL` / `PRIVATE_OPTIONAL` blocks go to `optional_deps`, `PRIVATE_REQUIRED` to `private_required_deps`,
  and `WRAP` to `wrap`. Top-level `modules/CMakeLists.txt` does not exist in OpenCV 4.14.0 (modules are
  registered via `ocv_register_modules()` from the root `CMakeLists.txt`), so per-module `CMakeLists.txt`
  files are the authoritative source.
- Topological order is deterministic Kahn's algorithm on required `depends` with priority
  `cxx_library` first, then `ts`, `world`, language bindings (alphabetical within the same ready rank).
  `core` is always first.
- `sources` are recursive `src/**/*.cpp`; `source_lines` is the physical line count of those `.cpp` files.
- `test_files` are top-level `test/*.cpp` excluding filenames containing `cuda` or `ocl` (and excluding
  `test/ocl/` subdirectories). `perf_files` are all top-level `perf/*.cpp`.

### `features.json`
Top-level metadata object (`schema_version`, `opencv_version`, `opencv_commit`, `blood_version`,
`blood_commit`, `feature_count`) plus `"features"`: a list of feature objects.

Each feature object has:
| Field | Type / meaning |
|---|---|
| `id` | Unique deterministic ID `<overload_group>#<overload_index>` |
| `module` | Owning module (`core` .. `gapi`, or `"ts"`) |
| `module_classification` | `cxx_library` or `test_framework` |
| `kind` | One of `function`, `method`, `class`, `struct`, `enum`, `constant`, `typedef` |
| `cpp_name` | Unqualified C++ name (e.g. `cvtColor`, `COLOR_BGR2GRAY`, `~Mat`, `operator+`) |
| `namespace` | Enclosing C++ namespace (`cv`, `cv::ml`, `cv::gapi`, ...; `""` for global namespace or non-core `#define` macros — see constant rules below) |
| `qualified_name` | Fully-qualified C++ entity name (`cv::cvtColor`, `cv::Mat::create`, `cv::COLOR_BGR2GRAY`; for `enum class` constants `ns::Enum::VAL`) |
| `class_name` | For `method`: enclosing fully-qualified class (e.g. `cv::Mat`, `cv::ml::SVM`); otherwise `null` |
| `signature` | Normalized single-line declaration with default values (`void cvtColor(InputArray src, OutputArray dst, int code, int dstCn = 0, ...)`); for constants `NAME = value` or `#define NAME value` |
| `header` | Repo-relative path inside OpenCV checkout (`modules/.../include/...`) |
| `line` | Approximate 1-indexed declaration line in that header |
| `defaults` | List of default argument value strings in parameter order (`["0", "cv::AlgorithmHint::ALG_HINT_DEFAULT"]`) |
| `overload_group` | Shared group key for all overloads of one entity: `f"{module}:{namespace}:{cpp_name}"` for non-methods, `f"{module}:{namespace}:{class_name}::{cpp_name}"` for methods. `id` is `overload_group#i` where `i` orders members by `(signature, header, line)`. |
| `enum_name` | Enclosing enum name when constant comes from a named enum; `null` for anonymous enums and `#define` constants |
| `enum_value` | Exact computed integer value for enum constants, numeric value for `#define` constants (`int` or finite `float`, e.g. `CV_PI` = `3.141592653589793`), or `null` when non-constant/template-dependent (35 template-parameter-dependent anonymous enum constants inside templates such as `Matx`/`DataType` keep the exact expression in `signature` and `notes`) |
| `blood_name` | Proposed Blood target symbol (string; `null` only for anonymous enum types) |
| `blood_symbol` | Actual implemented Blood symbol — `null` initially; set via status overrides |
| `blood_files` | List of Blood source paths implementing it (`[]` initially) |
| `status` | `pending` by default; `not_applicable` for `ts` entries (with reason note). Allowed: `pending`, `in_progress`, `implemented_unverified`, `verified`, `blocked`, `not_applicable`. |
| `tests` | `{"blood": [], "differential": [], "upstream": []}` |
| `tolerance_mode` | `exact` or `float` (defaults to `float` when signature mentions `double`/`float`/`CV_32F`/`CV_64F`, else `exact`) |
| `notes` | Default-args summary (`"N default args: arg=val, ..."`), constructor/destructor/backend notes, or override notes |
| `verified_evidence` | `null` initially; populated from overrides (string or object describing proof command / date / evidence) |

#### Sorting order
Features are sorted by `(module topological rank, kind group order, cpp_name, signature, id)` where kind
group order is `class`, `struct`, `method`, `function`, `enum`, `constant`, `typedef`.

#### `blood_name` mapping rules
- Free functions: namespace `cv` in `core` -> `cv.<snake>` (e.g. `cv.dft`, `cv.pca_compute`); namespace `cv`
  in module `<m>` -> `cv.<m>.<snake>` (e.g. `cv.imgproc.cvt_color`); namespace `cv::<sub>` (e.g. `cv::gapi`,
  `cv::ml`) -> `cv.<sub>.<snake>` (e.g. `cv.gapi.sobel`, `cv.ml.<fn>`); other/global namespaces -> `cv.<m>.<snake>`.
- `snake` is acronym-aware: `cvtColor` -> `cvt_color`, `findContours` -> `find_contours`, `Sobel` -> `sobel`,
  `DFT` -> `dft`, `PCACompute` -> `pca_compute`. Operators map to `operator_<word>` (`operator+` -> `operator_plus`).
- Classes/structs/enums: `core` in `cv` -> `cv.<UpperCamel>` (`Mat` -> `cv.Mat`); non-`cv` namespaces -> `cv.<sub_ns>.<UpperCamel>`
  (`cv::ml` `SVM` -> `cv.ml.Svm`); module `<m>` in `cv` -> `cv.<m>.<UpperCamel>` (`SIFT` -> `cv.features2d.Sift`).
  Template class names ending in `_` preserve the trailing underscore (`Point_` -> `cv.Point_`) to avoid colliding
  with `Point` typedefs. Acronym-aware UpperCamel uses the snake decomposition (`SIFT` -> `Sift`, `SVM` -> `Svm`).
- Methods: `<type_blood_ns>.<UpperCamelClass>.<snake_method>` (`cv::Mat::create` -> `cv.Mat.create`,
  `cv::ml::SVM::train` -> `cv.ml.Svm.train`). C++ constructors use `.init` and destructors `.drop` as proposed
  constructor/destructor names (e.g. `cv.Mat.init`).
- Constants: `namespace == "cv"` (and core `#define` macros, whose `namespace` is set to `"cv"`) -> `cv.<UPPER>`,
  so `cv::COLOR_BGR2GRAY` -> `cv.COLOR_BGR2GRAY` exactly matching C++ placement. `namespace` starting with
  `cv::` -> `cv.<sub_ns>.<UPPER>`. Non-core `#define` macros (`namespace == ""`) -> `cv.<m>.<UPPER>`.

#### Extraction & deduplication rules

Header parsing runs concurrently. The generator consumes worker results in sorted header
order before selecting the first occurrence of a declaration. This keeps duplicated
SIMD constants such as `nlanes` tied to the same source and overload index on every run.

- Uses OpenCV's own `modules/python/src2/hdr_parser.py` (`CppHeaderParser.parse(..., wmode=False)`) via a
  subclass that preserves `hdr_parser`'s block stack, public/protected/private section tracking, `#if`
  evaluation (safe fallback evaluator where undefined identifiers evaluate to `0`, plus numeric `#define`
  seeds from public headers and `cvconfig.h`), and `parse_func_decl` / `parse_class_decl` machinery.
  `hdr_parser`'s `sys.exit` failure paths on non-standard constructs (G-API template defaults, ObjC `.h`
  methods, etc.) are caught per statement so the rest of the header is never lost. Templates are unwrapped
  (`template <...> class Point_` -> `class Point_`) so template classes and their methods are captured.
- Supplements `hdr_parser` with: `typedef` and `using` aliases (skipped by `hdr_parser`), enums (with exact
  integer arithmetic evaluation referencing prior enum constants, `#define` macro values, and `<climits>` limits),
  and `#define` numeric constants via `g++ -E -dM` (TU includes `opencv2/<m>.hpp` and top-level public
  `opencv2/<m>/*.h` headers such as `types_c.h` so `CV_TERMCRIT_*` are included) plus exact value expansion via
  preprocessor stringification `BCV_STR(MACRO)` evaluated with a restricted Python AST evaluator
  (numbers, `+ - * / // % << >> & | ^ ~`, parens, already-resolved names; C integer/float suffixes stripped;
  string-valued, guard, `__*`, `*_H`/`*_HPP`, `HAVE_*`, and `GTEST_*` macros excluded). Macro ownership is
  assigned to the earliest module in topological order whose umbrella defines the macro. A bounded parallel
  C++ helper resolves remaining non-template-dependent enum expressions using `g++` itself.
- Constants appearing in both an enum and a `#define` within the same module are deduplicated (enum entry wins,
  keeping `enum_name`). Non-constant declarations are deduplicated by `(kind, namespace, class_name, cpp_name,
  normalized signature)` keeping deterministic earliest `(header, line)`. Overloads are never merged.
- Scope exclusions (documented, never silent):
  - `*.private.hpp` (10 explicitly private internal headers shipped in `include/`):
    `modules/core/include/opencv2/core/utils/buffer_area.private.hpp`,
    `modules/core/include/opencv2/core/utils/configuration.private.hpp`,
    `modules/core/include/opencv2/core/utils/filesystem.private.hpp`,
    `modules/core/include/opencv2/core/utils/fp_control.private.hpp`,
    `modules/core/include/opencv2/core/utils/lock.private.hpp`,
    `modules/core/include/opencv2/core/utils/plugin_loader.private.hpp`,
    `modules/core/include/opencv2/core/utils/trace.private.hpp`,
    `modules/dnn/include/opencv2/dnn/layer_reg.private.hpp`,
    `modules/videoio/include/opencv2/videoio/container_avi.private.hpp`,
    `modules/videoio/include/opencv2/videoio/utils.private.hpp`.
  - `modules/ts/include/opencv2/ts/ts_gtest.h` (vendored GoogleTest, not `cvtest` API); `ts` records are also
    filtered to `namespace == "cvtest"` or `cvtest::*` and given `status: "not_applicable"` with note
    `"test framework module; BloodCV uses native tests + Python differential harness"`.
  - Forward-only class declarations (`class Foo;` with no body) are omitted to avoid duplicate type rows.
  - OpenCL (`cv::ocl`) and CUDA (`cv::cuda`) headers under public `include/` ARE listed (with platform-backend
    notes noting OpenCL/CUDA are disabled in the pinned reference build) so coverage is explicit, never hidden.

### `upstream_tests.json`
```json
{
  "schema_version": 1, "opencv_version": "4.14.0", "opencv_commit": "...",
  "binaries": {"core": "/home/zy/bloodcv-upstream/opencv-build/bin/opencv_test_core", "...": "..."},
  "test_count": 2674,
  "tests": [
    {"module": "core", "file": "modules/core/test/test_allocator.cpp", "line": 110,
     "suite": "AllocatorTest", "name": "DummyAllocator", "kind": "TEST_F",
     "status": "not_ported", "covered_by": [], "binary": "/home/.../opencv_test_core"}
  ]
}
```
- Scanned over non-CUDA/non-OCL top-level `test/*.cpp` of the 15 `cxx_library` modules.
- Comments are replaced by whitespace/newlines (preserving exact line numbers), so `TEST(\n Suite, Name\n)`
  and comment-separated arguments (`TEST_P(CountNonZeroBig, /**/)`) are handled. Macro names matched:
  `TEST`, `TEST_F`, `TEST_P`.
- `status` starts as `"not_ported"`, `covered_by` as `[]`. Full regeneration preserves prior `status` and
  `covered_by` entries keyed by `(module, file, line, suite, name)` if already recorded.

### `upstream_perf.json`
Same envelope with `"perf_tests"` (`perf_count` items) over all `perf/*.cpp` of the 15 `cxx_library` modules.
Each item: `{module, file, line, suite, name, kind, status: "not_run", baseline: null, bloodcv: null, binary}`.
Matches exact `PERF_TEST` and `PERF_TEST_P` macro names (both 2-arg and OpenCV's 3-arg
`PERF_TEST_P(Fixture, Name, params)` form). Wrapper variants `PERF_TEST_P_` and `PERF_TEST_P_ACCUMULATE`
(190 and 19 occurrences respectively) are outside the requested `PERF_TEST`/`PERF_TEST_P` patterns. Full
regeneration preserves prior `status`, `baseline`, `bloodcv` per `(module, file, line, suite, name)`.

## Status fragments (`inventory/status_<module>.json`)

`gen_inventory.py` loads **all** files matching `inventory/status_*.json` in sorted filename order. Each file
is a JSON object mapping **either** an exact `feature_id` **or** `"group:" + overload_group` (a bare
`overload_group` is also accepted) to an object of fields to merge:

```json
{
  "imgproc:cv:cvtColor#0": {
    "status": "implemented_unverified",
    "blood_symbol": "cv.imgproc.cvt_color_cn",
    "blood_files": ["src/imgproc/color.blood"],
    "tests": {
      "blood": ["src/imgproc/batch1_tests.blood"],
      "differential": ["test_results/diff_imgproc_batch1.json"],
      "upstream": []
    },
    "tolerance_mode": "exact",
    "notes": "Partial conversion code coverage. See the per-code tests.",
    "notes_mode": "append"
  },
  "group:core:cv:Mat::create": {
    "blood_symbol": "cv.Mat.create",
    "blood_files": ["src/core/mat.blood"]
  }
}
```

Merge semantics:
- Group entries (from `"group:<overload_group>"` or bare `overload_group` keys) are applied first across all
  overrides; exact `feature_id` entries are applied after group entries so single-overload entries win over
  group defaults.
- Mergeable fields: `status` (validated against the 6 allowed statuses), `blood_symbol`, `blood_files`
  (list), `tests` (per-category list replacement for `blood`/`differential`/`upstream` keys provided),
  `tolerance_mode` (`exact`/`float`), `notes`, `verified_evidence`.
- `notes_mode` defaults to `"append"`. `"replace"` overwrites the upstream note. A feature with a note
  override keeps the header text in `upstream_notes`. Each fast update starts from that text, clears
  previous status, symbols, files, evidence and tests, and reapplies the current overrides. Older
  snapshots without `preserves_upstream_notes` require a full rebuild on the first update.
- Run `python3 tools/sync_porting_status.py` after refreshing differential reports. It checks the
  OpenCV pin, case counts, successful calls, failures and missing implementations before updating
  the core and imgproc status fragments. Use `python3 tools/replay_differentials.py` to rerun the cases.
- Unknown feature IDs/groups raise `ValueError` rather than being silently ignored, catching stale IDs after
  regeneration.

### `inventory/overrides.json`

Created automatically as `{}` if missing. Curated repository-wide overrides that belong to the base
inventory (rather than module status fragments) live under `"feature_overrides"` using the **exact same**
key/value format as `status_<module>.json`:

```json
{
  "feature_overrides": {
    "core:cv:SomeFeature#0": {
      "status": "not_applicable",
      "notes_mode": "append",
      "notes": "language-specific C++ operator / non-portable construct: <specific justification>"
    }
  }
}
```

`feature_overrides` are applied before `status_*.json` fragments. Never silently drop public C++ APIs —
mark them `not_applicable` (or `blocked`) with an explicit justification in `notes`.
