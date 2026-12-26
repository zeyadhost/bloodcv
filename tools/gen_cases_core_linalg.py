"""Differential case generators for core linalg (`trace`, `determinant`, `invert`, `solve`, `eigen`)
and matrix utility (`LUT`, `hconcat`, `vconcat`, `sort`, `sortIdx`, `borderInterpolate`, `copyMakeBorder`,
`checkRange`) oracle ops.

Domain hygiene (never manufacture passes, never feed upstream UB into comparisons):
- `invert` SVD only on square or tall (`rows >= cols`) matrices: upstream reads `w[n-1]` on the condition
  number return, which is out-of-bounds when `rows < cols` (wide matrix, singular values count is `rows`).
- `solve` `src2` always has `src1.rows` rows (upstream does not assert `src2` rows and would OOB-read).
- `eigen` primary cases are symmetric with distinct, well-separated diagonal-dominant eigenvalues so
  eigenvectors are unique up to sign and deterministic signs match upstream Jacobi; non-symmetric near-
  symmetric cases also probed.
- Well-conditioned `A` for `invert`/`solve` so upstream `tolerances.json` rules (`1e-8` solve, `1e-6` invert)
  apply to non-singular numerical parity without loosening tolerances.
"""

import struct
from diff_test import (
    CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F,
    make_type, type_depth, type_channels, elem_size, MatSpec,
    make_mat, empty_mat_spec, no_array_spec,
)
from gen_cases_core2 import safe_32s_mat, _pre_dst_for, _pad_for

DEPTHS_COMMON = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F]
F_DEPTHS = [CV_32F, CV_64F]


def _sym_mat(n: int, depth: int, rng, dist_gap: float = 10.0) -> MatSpec:
    typ = make_type(depth, 1)
    fmt = 'd' if depth == CV_64F else 'f'
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        m[i][i] = (i + 1.0) * dist_gap + rng.uniform(0.0, 0.5)
    for i in range(n):
        for j in range(i + 1, n):
            v = rng.uniform(-1.0, 1.0)
            m[i][j] = v
            m[j][i] = v
    flat = [m[r][c] for r in range(n) for c in range(n)]
    return MatSpec(n, n, typ, struct.pack('<' + fmt * len(flat), *flat))


def _diag_dom_mat(rows: int, cols: int, depth: int, rng, singularity: bool = False) -> MatSpec:
    typ = make_type(depth, 1)
    fmt = 'd' if depth == CV_64F else 'f'
    vals = [[rng.uniform(-2.0, 2.0) for _ in range(cols)] for _ in range(rows)]
    if rows == cols and rows > 0:
        for i in range(rows):
            vals[i][i] += cols * 3.0 + 2.0
    if singularity and rows >= 2:
        vals[-1] = [vals[0][c] for c in range(cols)]
    flat = [vals[r][c] for r in range(rows) for c in range(cols)]
    return MatSpec(rows, cols, typ, struct.pack('<' + fmt * len(flat), *flat))


def _float_special_mat(rows: int, cols: int, depth: int, rng, cn: int = 1) -> MatSpec:
    fmt = 'd' if depth == CV_64F else 'f'
    typ = make_type(depth, cn)
    specials = [0.0, -0.0, 1.0, -1.0, 2.5, -3.5, 100.0, -250.0, 1e4, -1e4]
    if depth in (CV_32F, CV_64F):
        specials += [float('nan'), float('inf'), float('-inf')]
    n = max(0, rows) * max(0, cols) * cn
    vals = [rng.choice(specials) if rng.random() < 0.25 else rng.uniform(-50.0, 50.0) for _ in range(n)]
    return MatSpec(rows, cols, typ, struct.pack('<' + fmt * len(vals), *vals))


def _heavy_tie_mat(rows: int, cols: int, depth: int, rng) -> MatSpec:
    typ = make_type(depth, 1)
    if depth == CV_32F:
        vals = [float(rng.choice([-1, 0, 1, 2])) for _ in range(max(0, rows) * max(0, cols))]
        return MatSpec(rows, cols, typ, struct.pack('<' + 'f' * len(vals), *vals))
    if depth == CV_64F:
        vals = [float(rng.choice([-1, 0, 1, 2])) for _ in range(max(0, rows) * max(0, cols))]
        return MatSpec(rows, cols, typ, struct.pack('<' + 'd' * len(vals), *vals))
    vals = [rng.choice([-2, -1, 0, 0, 1, 2]) for _ in range(max(0, rows) * max(0, cols))]
    return MatSpec(rows, cols, typ, struct.pack('<' + 'i' * len(vals), *[max(-100, v) if depth == CV_32S else v for v in vals]) if depth == CV_32S else _pack_int(vals, depth))


def _pack_int(vals, depth: int) -> bytes:
    code = {CV_8U: 'B', CV_8S: 'b', CV_16U: 'H', CV_16S: 'h', CV_32S: 'i'}.get(depth, 'i')
    clamped = []
    lim = {CV_8U: (0, 255), CV_8S: (-128, 127), CV_16U: (0, 65535), CV_16S: (-32768, 32767), CV_32S: (-100, 100)}[depth]
    for v in vals:
        clamped.append(max(lim[0], min(lim[1], int(v))))
    return struct.pack('<' + code * len(clamped), *clamped)


def gen_case(op: str, spec: dict, rng, idx: int):
    if op == "core.trace":
        cn = rng.choice([1, 1, 1, 2, 3, 4, 5])
        depth = rng.choice(DEPTHS_COMMON) if rng.random() < 0.92 else CV_16F
        typ = make_type(depth, cn)
        r, c = rng.choice([(0, 0), (0, 5), (1, 1), (3, 5), (5, 3), (6, 6), (2, 8), (9, 9)])
        if depth == CV_32S:
            m = safe_32s_mat(r, c, typ, rng, pad=0, roi_parent=rng.choice([0, 1]), mode="auto")
        else:
            m = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode="random")
        return [], [m], []

    if op == "core.determinant":
        good = rng.random() < 0.86
        if good:
            depth = rng.choice(F_DEPTHS)
            n = rng.choice([1, 2, 3, 4, 5, 6, 8, 9])
            m = _diag_dom_mat(n, n, depth, rng, singularity=(rng.random() < 0.15))
        else:
            r, c = rng.choice([(2, 3), (3, 2), (0, 0), (1, 1), (4, 4)])
            cn = rng.choice([1, 2])
            depth = rng.choice([CV_8U, CV_16S, CV_32F, CV_64F])
            typ = make_type(depth, cn)
            m = make_mat(r, c, typ, rng, mode="random")
        return [], [m], []

    if op == "core.invert":
        flags = rng.choice([0, 0, 1, 1, 2, 3, 3, 4, 5, 16]) if rng.random() < 0.92 else 99
        good_typ = rng.random() < 0.9
        depth = rng.choice(F_DEPTHS) if good_typ else rng.choice([CV_8U, CV_32F])
        cn = 1 if good_typ else 2
        typ = make_type(depth, cn)
        is_svd = (flags & 15) == 1 or (flags & 31) == 1
        if (flags & 15) == 1:  # DECOMP_SVD method bits (flag 1)
            pass
        method = flags & 15
        if method == 1:  # SVD: only square/tall (m >= n) to avoid upstream w[n-1] OOB on wide
            n = rng.choice([1, 2, 3, 4, 5])
            m_r = n if rng.random() < 0.7 else n + rng.choice([1, 2, 3])
            src = _diag_dom_mat(m_r, n, depth, rng, singularity=False) if cn == 1 and depth in F_DEPTHS else make_mat(m_r, n, typ, rng)
        elif method in (0, 2, 3):  # LU, EIG, CHOLESKY: square non-UB shapes
            n = rng.choice([1, 2, 3, 4, 5, 6])
            if method == 3 and rng.random() < 0.4:
                # symmetric possibly non-PD for Cholesky return-code verification
                src = _sym_mat(n, depth, rng, dist_gap=rng.choice([10.0, 0.5])) if cn == 1 and depth in F_DEPTHS else make_mat(n, n, typ, rng)
            elif rng.random() < 0.15 and n >= 2:
                src = _diag_dom_mat(n, n, depth, rng, singularity=True) if cn == 1 and depth in F_DEPTHS else make_mat(n, n, typ, rng)
            else:
                src = _diag_dom_mat(n, n, depth, rng) if cn == 1 and depth in F_DEPTHS else make_mat(n, n, typ, rng)
        else:
            r, c = rng.choice([(3, 3), (2, 4), (4, 2), (0, 0)])
            src = make_mat(r, c, typ, rng, mode="random")
        out_r, out_c = (src.cols(), src.rows()) if (method == 1) else (src.rows(), src.cols())
        pre = _pre_dst_for(out_r, out_c, typ, rng, "match") if src.typ in (5, 6) else []
        return [("i64", flags)], [src], pre

    if op == "core.solve":
        good = rng.random() < 0.85
        flags = rng.choice([0, 0, 1, 1, 2, 3, 4, 16, 17, 19, 20]) if good else rng.choice([5, 99, 0])
        depth = rng.choice(F_DEPTHS)
        typ = make_type(depth, 1)
        n = rng.choice([1, 2, 3, 4, 5, 6])
        method = flags & 15
        is_normal = (flags & 16) != 0
        if method == 2 and not is_normal:
            # DECOMP_EIG without DECOMP_NORMAL: upstream Jacobi requires symmetric n x n input;
            # non-square DECOMP_EIG leads to OOB reads in SVBkSb -> exclude UB shapes.
            m_r = n
            nrhs = rng.choice([1, 2, 3])
        elif method in (0, 3) and not is_normal:
            m_r = n if rng.random() < 0.88 else n + rng.choice([1, 2])
            nrhs = rng.choice([1, 1, 2, 3])
        else:
            m_r = n if rng.random() < 0.6 else n + rng.choice([1, 2])
            nrhs = rng.choice([1, 2])
        if method != 2 and rng.random() < 0.08:
            m_r = max(1, n - 1)
        singular = (rng.random() < 0.12) and method in (0, 3)
        if method == 2 and not is_normal:
            a = _sym_mat(n, depth, rng)
            m_r = n
        else:
            a = _diag_dom_mat(m_r, n, depth, rng, singularity=singular) if m_r > 0 and n > 0 else make_mat(m_r, n, typ, rng)
        # src2 B: always rows == m_r so upstream never OOB reads rows of B!
        b = _diag_dom_mat(m_r, nrhs, depth, rng) if m_r > 0 else make_mat(0, nrhs, typ, rng)
        out_r = n
        # Always deterministic preallocated dst so upstream-unwritten slots (e.g. small singular dst) compare equal.
        pre = _pre_dst_for(out_r, nrhs, typ, rng, "match")
        return [("i64", flags)], [a, b], pre

    if op == "core.eigen":
        good = rng.random() < 0.85
        if good:
            depth = rng.choice(F_DEPTHS)
            n = rng.choice([0, 1, 2, 3, 4, 5, 7, 9])
            if n == 0:
                m = make_mat(0, 0, make_type(depth, 1), rng)
            else:
                m = _sym_mat(n, depth, rng)
        else:
            r, c = rng.choice([(2, 3), (3, 2), (1, 1)])
            typ = rng.choice([make_type(CV_8U, 1), make_type(CV_32F, 2), make_type(CV_64F, 1), make_type(CV_32F, 1)])
            m = make_mat(r, c, typ, rng, mode="random")
        return [], [m], []

    if op == "core.SVDecomp":
        flags = rng.choice([0, 0, 1, 2, 4, 5, 6])
        depth = rng.choice(F_DEPTHS)
        rows, cols = rng.choice([(1, 1), (1, 7), (8, 1), (3, 3), (4, 9), (9, 4), (8, 8), (11, 12)])
        if idx % 16 == 0:
            depth = rng.choice([CV_8U, CV_32S, make_type(CV_32F, 2)])
        if idx % 16 == 1:
            # FULL_UV on 0xN or Nx0 (N>0) dereferences a null work buffer upstream.
            rows, cols = (0, 0) if flags & 4 else rng.choice([(0, 0), (0, 5), (4, 0)])
        mode = {2: "zeros", 3: "ones", 4: "boundary"}.get(idx % 16, "random")
        src = make_mat(rows, cols, depth, rng, pad=_pad_for(depth, rng),
                       roi_parent=rng.randrange(2), mode=mode)
        return [("i64", flags)], [src], []

    if op == "core.adjustROI":
        rows, cols = rng.randint(1, 23), rng.randint(1, 31)
        typ = make_type(rng.randrange(8), rng.randint(1, 5))
        parent = make_mat(rows, cols, typ, rng, pad=_pad_for(typ, rng))
        x, y = rng.randrange(cols), rng.randrange(rows)
        rect = [x, y, rng.randint(1, cols - x), rng.randint(1, rows - y)]
        if idx % 13 == 0:
            rect = [0, 0, cols, rows]
        if idx % 13 == 1:
            rect[2] = cols - x + 1
        delta = [rng.randint(-12, 16) for _ in range(4)]
        return [("i64vec", rect), ("i64vec", delta)], [parent], []

    # Matrix utilities
    if op == "core.LUT":
        if idx % 10 == 1:
            cn = rng.randint(1, 4)
            typ = make_type(rng.choice([CV_8U, CV_8S]), cn)
            shape = [rng.randint(1, 7) for _ in range(rng.choice([3, 4]))]
            steps = []
            length = elem_size(typ)
            for n in reversed(shape):
                steps.insert(0, length)
                length *= n
            src = MatSpec(shape[0], shape[1], typ, rng.randbytes(length),
                          ndims=len(shape), sizes=shape, steps=steps)
            tt = make_type(rng.randrange(8), rng.choice([1, cn]))
            return [], [src, MatSpec(1, 256, tt, rng.randbytes(256 * elem_size(tt)))], []
        if idx % 25 == 0:
            # True 16-bit LUTs, including negative samples indexed by their raw bit pattern.
            cn = rng.randint(1, 4)
            src = make_mat(11, 17, make_type(rng.choice([CV_16U, CV_16S]), cn), rng,
                           pad=12, mode=rng.choice(["boundary", "random"]))
            typ = make_type(rng.randrange(8), rng.choice([1, cn]))
            lut = MatSpec(256, 256, typ, rng.randbytes(65536 * elem_size(typ)))
            return [], [src, lut], []
        depth = rng.choice([CV_8U, CV_8U, CV_8U, CV_8S, CV_16U])
        cn = rng.choice([1, 1, 2, 3, 4])
        r, c = rng.choice([(1, 1), (4, 5), (8, 8), (13, 7)])
        src = make_mat(r, c, make_type(depth, cn), rng, pad=(4 if rng.random() < 0.3 else 0), mode="boundary")
        l_shape = rng.choice([(1, 256), (256, 1), (1, 256), (16, 16), (2, 256)])
        l_cn = rng.choice([1, cn, cn, 2])
        l_depth = rng.randrange(8)
        lut = make_mat(l_shape[0], l_shape[1], make_type(l_depth, l_cn), rng, pad=8 if idx % 11 == 0 else 0)
        out_typ = make_type(l_depth, cn)
        pre = _pre_dst_for(r, c, out_typ, rng, rng.choice(["none", "match"])) if rng.random() < 0.4 else []
        return [], [src, lut], pre

    concat = op.removesuffix("Pair").removesuffix("Array")
    if concat in ("core.hconcat", "core.vconcat"):
        n_mats = 2 if op.endswith("Pair") else rng.choice([0, 1, 2, 3, 3, 4])
        cn = rng.choice([1, 2, 3])
        depth = rng.randrange(8)
        typ = make_type(depth, cn)
        base_r, base_c = rng.choice([(1, 4), (3, 3), (5, 2), (8, 6)])
        ins = []
        for k in range(n_mats):
            if concat == "core.hconcat":
                rr, cc = (base_r if rng.random() < 0.85 else base_r + 1), rng.choice([1, 2, 4, 6])
            else:
                rr, cc = rng.choice([1, 2, 4, 6]), (base_c if rng.random() < 0.85 else base_c + 1)
            t = typ if rng.random() < 0.88 else make_type(depth, (cn % 3) + 1)
            ins.append(make_mat(rr, cc, t, rng, pad=_pad_for(t, rng), roi_parent=rng.randrange(2)))
        return [], ins, []

    if op in ("core.sort", "core.sortIdx"):
        cn = 1 if rng.random() < 0.9 else 2
        depth = rng.choice([CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F])
        typ = make_type(depth, cn)
        r, c = rng.choice([(1, 1), (1, 16), (16, 1), (5, 7), (8, 8), (13, 9), (0, 5), (17, 33), (65, 19), (1, 257), (193, 1)])
        if cn == 1 and depth != CV_16F:
            if rng.random() < 0.7:
                m = _heavy_tie_mat(r, c, depth, rng)
            else:
                m = make_mat(r, c, typ, rng, pad=(8 if rng.random() < 0.3 else 0), roi_parent=rng.choice([0, 1]), mode="boundary")
        else:
            m = make_mat(r, c, typ, rng, pad=0, mode="random")
        flags = rng.choice([0, 1, 16, 17, 0, 16]) if rng.random() < 0.9 else rng.choice([2, 4, 32, 3, 255])
        pre = _pre_dst_for(r, c, (make_type(CV_32S, 1) if op == "core.sortIdx" else typ), rng, rng.choice(["none", "match"])) if rng.random() < 0.4 and r > 0 else []
        return [("i64", flags)], [m], pre

    if op == "core.borderInterpolate":
        p = rng.choice([-30, -21, -11, -10, -7, -3, -2, -1, 0, 1, 2, 4, 8, 9, 10, 11, 12, 20, 25])
        ln = rng.choice([1, 2, 3, 5, 10, 10, 16])
        bt = rng.choice([0, 1, 2, 3, 4, 5, 16 | 1, 16 | 2, 16 | 3, 16 | 4, 99, -1])
        return [("i64", p), ("i64", ln), ("i64", bt)], [], []

    if op == "core.copyMakeBorder":
        depth = rng.randrange(8)
        cn = rng.choice([1, 2, 3, 4, 5])
        typ = make_type(depth, cn)
        r, c = rng.choice([(1, 1), (2, 3), (4, 4), (6, 5), (0, 5)])
        src = make_mat(r, c, typ, rng, pad=(8 if rng.random() < 0.3 else 0), roi_parent=rng.choice([0, 1]), mode="random")
        if rng.random() < 0.85:
            top, bot, left, right = [rng.choice([0, 1, 2, 3]) for _ in range(4)]
        else:
            top, bot, left, right = rng.choice([-1, -2]), 0, 0, 0
        bt = rng.choice([0, 1, 2, 3, 4, 16 | 0, 16 | 1, 16 | 4, 5])
        # Empty images have no samples to reflect or wrap. Only constant
        # extension is defined for them in OpenCV (copy.cpp:copyMakeBorder_8u).
        if r == 0:
            bt = rng.choice([0, 16])
        val = [rng.choice([-300.0, -1.5, 0.0, 0.5, 2.5, 127.5, 255.0, 70000.0]) for _ in range(4)]
        orow = max(0, r + top + bot)
        ocol = max(0, c + left + right)
        pre = _pre_dst_for(orow, ocol, typ, rng, rng.choice(["mismatch", "match"])) if rng.random() < 0.3 else []
        return [("i64", top), ("i64", bot), ("i64", left), ("i64", right), ("i64", bt), ("scalar", val)], [src], pre

    if op == "core.checkRange":
        depth = rng.choice([CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F])
        cn = rng.choice([1, 1, 2, 3])
        typ = make_type(depth, cn)
        r, c = rng.choice([(1, 1), (4, 4), (5, 7), (0, 5)])
        if depth in (CV_32F, CV_64F) and rng.random() < 0.6:
            m = _float_special_mat(r, c, depth, rng, cn)
        else:
            m = make_mat(r, c, typ, rng, mode="random")
        quiet = rng.choice([1, 1, 0])
        rng_mode = rng.choice(["wide", "narrow", "neg", "pos", "inv"])
        if rng_mode == "wide":
            mn, mx = -1e308, 1e308
        elif rng_mode == "narrow":
            mn, mx = -10.0, 10.0
        elif rng_mode == "neg":
            mn, mx = -1e4, 0.0
        elif rng_mode == "pos":
            mn, mx = 0.0, 100.0
        else:
            mn, mx = 10.0, -10.0
        params = [("i64", quiet), ("f64", mn), ("f64", mx)]
        if idx % 4 == 0:
            shape = [2, 3, 4] if idx % 8 else [3, 1, 4, 5]
            steps = []
            length = elem_size(typ)
            for n in reversed(shape):
                steps.insert(0, length)
                length *= n
            m = MatSpec(shape[0], shape[1], typ, rng.randbytes(length),
                        ndims=len(shape), sizes=shape, steps=steps)
            params.append(("i64", int(idx % 20 == 0)))  # Position must be null for N-D.
        elif idx % 4 == 1:
            params.append(("i64", 0))
        return params, [m], []

    return None
