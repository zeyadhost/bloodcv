"""Case generators for BloodCV core arithm/stat/norm/minmax/reduce and DFT differential tests.

Every generator returns `(params, ins, pre)` (or `None` if op is not handled here). Uses deterministic
`random.Random` passed by the caller; avoids uninitialized-output comparisons by supplying
deterministic preallocated `dst` where algorithms leave outside-mask pixels untouched.
"""

import random
import struct
from diff_test import (
    CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F,
    make_type, type_depth, type_channels, elem_size, MatSpec,
    make_mat, empty_mat_spec, no_array_spec, pack_mat_pixels,
)

DEPTHS_ALL = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F]
DEPTHS_STD = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F]
SHAPES = [(0, 0), (0, 5), (1, 1), (1, 7), (7, 1), (2, 3), (3, 4), (4, 4), (5, 7), (8, 8), (9, 13), (16, 16), (17, 11)]
SHAPES_NE = [s for s in SHAPES if s[0] > 0 and s[1] > 0]


def _pad_for(typ, rng):
    rb = elem_size(typ)
    return rng.choice([0, 0, 0, rb * 2, 16, 32])



# Upstream CV_32S add/sub/absdiff use raw C++ `int` arithmetic (signed overflow is UB; OpenCV's own
# scalar tail vs SIMD loops disagree on INT_MIN-1: measured -2147483648 vs 2147483647). Exclude
# overflowing int32 inputs so tests exercise defined upstream behavior. See TESTING.md.
SAFE_32S_SPECIALS = [0, 1, -1, 2, -2, 32767, -32768, 65535, -65536, 1000000, -1000000, 5000000, -5000000]

def safe_32s_mat(r, c, typ, rng, pad=0, roi_parent=0, mode="random"):
    d = typ & 7
    if d != CV_32S:
        m = rng.choice(["random", "boundary", "zeros"]) if mode == "auto" else mode
        return make_mat(r, c, typ, rng, pad=pad, roi_parent=roi_parent, mode=m)
    # Pack safe int32 values into a MatSpec with the requested pad/roi layout.
    vals = []
    n = max(0, r) * max(0, c) * ((typ - (typ & 7)) // 8 + 1)
    for _ in range(n):
        if rng.random() < 0.4:
            vals.append(rng.choice(SAFE_32S_SPECIALS))
        else:
            vals.append(rng.randint(-5000000, 5000000))
    esz = elem_size(typ)
    row_bytes = max(0, c) * esz
    step0 = row_bytes + pad * (4 if (typ & 7) != 6 else 8)
    # Use make_mat stride convention via MatSpec and bytes packing row by row.
    import struct as _struct
    full_step = c * esz if pad == 0 else (c * esz + pad * 4)
    buf = bytearray()
    vi = 0
    for rr in range(max(0, r)):
        rowb = bytearray()
        for _k in range(len(vals) // max(1, r) if r > 0 else 0):
            if vi >= len(vals):
                break
            rowb += _struct.pack('<i', vals[vi])
            vi += 1
        while len(rowb) < row_bytes:
            rowb += _struct.pack('<i', 0)
        rowb = rowb[:row_bytes]
        buf += rowb
        if rr < max(0, r) - 1:
            buf += b"\x00" * (full_step - row_bytes)
    ms = MatSpec(max(0, r), max(0, c), typ, bytes(buf), step0=full_step if r > 0 else full_step, roi_parent=roi_parent)
    return ms

def is_check_scalar_py(r, c, typ):
    if r <= 0 or c <= 0:
        return False
    if c != 1 and r != 1:
        return False
    cn = (typ - (typ & 7)) // 8 + 1
    return ((c == 1 and r == 1) or (c == 1 and r == cn) or (r == 1 and c == cn) or
            (c == 1 and r == 4 and (typ & 7) == CV_64F and cn <= 4))


def _pre_dst_for(r, c, typ, rng, kind):
    if kind == "none":
        return []
    if kind == "empty":
        return [empty_mat_spec()]
    # Preallocated matching or wrong shape filled with deterministic random pixels.
    rr, cc, tt = (r, c, typ)
    if kind == "mismatch":
        rr, cc = 2, 3
        tt = make_type(CV_32F, 1)
    if rr <= 0 or cc <= 0:
        return [MatSpec(max(0, rr), max(0, cc), tt, b"")]
    rb = cc * elem_size(tt)
    data = bytes(rng.randint(0, 255) for _ in range(rr * rb))
    return [MatSpec(rr, cc, tt, data, roi_parent=0)]


def _mask_for(r, c, cn, rng, allow_8s=True, allow_mcn=False):
    mode = rng.choice(["noarray", "absent", "valid", "valid", "valid", "bad_type", "bad_size", "bad_ch"])
    if mode == "noarray":
        return [no_array_spec()]
    if mode == "absent":
        return []
    if mode == "valid":
        d = CV_8S if (allow_8s and rng.random() < 0.15) else CV_8U
        mcn = cn if (allow_mcn and rng.random() < 0.2) else 1
        mtyp = make_type(d, mcn)
        n = max(0, r) * max(0, c) * mcn
        raw = bytes(rng.choice([0, 0, 1, 128, 255]) for _ in range(n))
        return [MatSpec(r, c, mtyp, raw, roi_parent=rng.choice([0, 1]))]
    if mode == "bad_type":
        return [make_mat(r, c, make_type(CV_32F, 1), rng)]
    if mode == "bad_size":
        return [make_mat(max(0, r) + 1, max(0, c), CV_8U, rng)]
    # bad channel count (3-ch mask on 1-ch or 2-ch src)
    mcn = 3 if cn != 3 else 2
    mtyp = make_type(CV_8U, mcn)
    return [make_mat(r, c, mtyp, rng)]



def _hermitian_spectrum_mat(r, c, depth, rng, rows_mode=False):
    import cmath, math, struct
    if rows_mode or r == 1 or c == 1:
        if rows_mode:
            vals_rows = [[rng.uniform(-5, 5) for _ in range(c)] for _ in range(r)]
            rows_out = []
            for rowv in vals_rows:
                F = [sum(rowv[x]*cmath.exp(-2j*math.pi*kx*x/c) for x in range(c)) for kx in range(c)]
                rows_out.append(F)
            flat = [z for row in rows_out for z in row]
            data = []
            for z in flat:
                data.extend([z.real, z.imag])
            return MatSpec(r, c, make_type(depth, 2), struct.pack('<%d%s' % (len(data), 'f' if depth == CV_32F else 'd'), *data))
        n = r * c
        rv = [rng.uniform(-5, 5) for _ in range(n)]
        F = [sum(rv[j]*cmath.exp(-2j*math.pi*k*j/n) for j in range(n)) for k in range(n)]
        data = []
        for z in F:
            data.extend([z.real, z.imag])
        return MatSpec(r, c, make_type(depth, 2), struct.pack('<%d%s' % (len(data), 'f' if depth == CV_32F else 'd'), *data))
    vals = [[rng.uniform(-5, 5) for _ in range(c)] for _ in range(r)]
    # 2D DFT of real vals
    F = [[0j]*c for _ in range(r)]
    for kx in range(c):
        # separable columns/rows simple direct sum on small sizes
        pass
    for ky in range(r):
        for kx in range(c):
            s = 0j
            for y in range(r):
                for x in range(c):
                    s += vals[y][x]*cmath.exp(-2j*math.pi*(ky*y/r + kx*x/c))
            F[ky][kx] = s
    data = []
    for y in range(r):
        for x in range(c):
            data.extend([F[y][x].real, F[y][x].imag])
    fmt = 'f' if depth == CV_32F else 'd'
    return MatSpec(r, c, make_type(depth, 2), struct.pack('<%d%s' % (len(data), fmt), *data))

def gen_case(op: str, spec: dict, rng: random.Random, idx: int):
    params = []
    ins = []
    pre = []

    if op in ("core.mixChannels", "core.mixChannelsArray", "core.mixChannelsVector"):
        return mix_channels_case(op, rng, idx)

    if op in ("core.add", "core.subtract", "core.multiply", "core.divide"):
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD if op in ("core.add", "core.subtract") else DEPTHS_COMMON_8)
        typ = make_type(depth, cn)
        if op in ("core.add", "core.subtract"):
            m1 = safe_32s_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode="auto")
        else:
            m1 = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary", "zeros"]))
        # Occasional mismatched src2 size/depth/channel to verify exact assert codes.
        bad = rng.random() < 0.15
        r2, c2, t2 = r, c, typ
        if bad:
            choice = rng.randint(0, 2)
            if choice == 0:
                r2 = max(0, r) + 1
            elif choice == 1:
                t2 = make_type((depth + 1) % 6, cn)
            else:
                t2 = make_type(depth, (cn % 4) + 1)
            if op != "core.multiply":
                # Ensure bad src2 is not scalar-like (`checkScalar`) to avoid scalar-swap UB paths.
                guard = 0
                while is_check_scalar_py(r2, c2, t2) and guard < 20:
                    r2 += 1
                    guard += 1
        if op in ("core.add", "core.subtract"):
            m2 = safe_32s_mat(r2, c2, t2, rng, pad=0, roi_parent=rng.choice([0, 1]), mode="auto")
        else:
            m2 = make_mat(r2, c2, t2, rng, pad=0, roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary"]))
        ins = [m1, m2]
        dtype = rng.choice([-1, -1, -1, 0, 1, 2, 3, 4, 5, 6])
        if op in ("core.multiply", "core.divide"):
            scale = rng.choice([1.0, 2.0, 0.5, -1.5, 0.0, 3.14159, 255.0, 1e-3])
            params = [("f64", scale), ("i64", dtype)]
            pre = _pre_dst_for(r, c, make_type(type_depth(dtype) if dtype >= 0 else depth, cn), rng, rng.choice(["none", "empty", "match"]))
        else:
            params = [("i64", dtype)]
            if op == "core.add":
                masks = _mask_for(r, c, cn, rng, allow_8s=True, allow_mcn=False)
                ins += masks
            else:
                masks = _mask_for(r, c, cn, rng, allow_8s=True, allow_mcn=False)
                ins += masks
            pre = _pre_dst_for(r, c, make_type(type_depth(dtype) if dtype >= 0 else depth, cn), rng, rng.choice(["match", "match", "none", "empty"]))
        return params, ins, pre

    if op in ("core.addScalar", "core.subtractScalar", "core.subtractScalarFrom", "core.multiplyScalar", "core.divideScalar", "core.absdiffScalar"):
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        if op in ("core.addScalar", "core.subtractScalar", "core.subtractScalarFrom", "core.absdiffScalar"):
            m1 = safe_32s_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode="auto")
        else:
            m1 = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary", "zeros"]))
        s = [rng.choice([-3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 10.0, 255.0]) for _ in range(4)]
        ins = [m1]
        dtype = rng.choice([-1, -1, 0, 3, 5, 6])
        if op in ("core.multiplyScalar", "core.divideScalar"):
            scale = rng.choice([1.0, 0.5, 2.0, -1.0, 3.7])
            params = [("scalar", s), ("f64", scale), ("i64", dtype)]
            pre = _pre_dst_for(r, c, make_type(type_depth(dtype) if dtype >= 0 else depth, cn), rng, "match")
        elif op == "core.absdiffScalar":
            params = [("scalar", s)]
            pre = _pre_dst_for(r, c, typ, rng, rng.choice(["match", "none"]))
        else:
            params = [("scalar", s), ("i64", dtype)]
            masks = _mask_for(r, c, cn, rng, allow_8s=True, allow_mcn=False)
            ins += masks
            pre = _pre_dst_for(r, c, make_type(type_depth(dtype) if dtype >= 0 else depth, cn), rng, rng.choice(["match", "none"]))
        return params, ins, pre

    if op == "core.absdiff":
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [safe_32s_mat(r, c, typ, rng, pad=pad_p(rng), roi_parent=rng.choice([0, 1]), mode="auto"),
               safe_32s_mat(r, c, typ, rng, pad=0, roi_parent=rng.choice([0, 1]), mode="auto")]
        return [], ins, _pre_dst_for(r, c, typ, rng, "match")

    if op == "core.scaleAdd":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_p(rng)), make_mat(r, c, typ, rng, pad=0)]
        return [("f64", rng.choice([0.5, 1.0, 2.5, -3.0]))], ins, _pre_dst_for(r, c, typ, rng, "match")

    if op == "core.addWeighted":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng), make_mat(r, c, typ, rng)]
        alpha = rng.choice([0.5, 0.25, 0.75, 1.0, -0.3, 0.3, 2.5])
        beta = rng.choice([0.5, 0.25, 0.75, -0.2, 1.3])
        gamma = rng.choice([0.0, 5.0, -3.5])
        dtype = rng.choice([-1, 0, 5, 6])
        return [("f64", alpha), ("f64", beta), ("f64", gamma), ("i64", dtype)], ins, _pre_dst_for(r, c, make_type(type_depth(dtype) if dtype >= 0 else depth, cn), rng, "match")

    if op in ("core.bitwise_and", "core.bitwise_or", "core.bitwise_xor", "core.bitwise_not"):
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_p(rng), roi_parent=rng.choice([0, 1]))]
        if op != "core.bitwise_not":
            ins.append(make_mat(r, c, typ, rng, pad=0))
        ins += _mask_for(r, c, cn, rng, allow_8s=True, allow_mcn=False)
        pre = _pre_dst_for(r, c, typ, rng, rng.choice(["match", "none"]))
        return [], ins, pre

    if op in ("core.min", "core.max", "core.minInput", "core.maxInput", "core.compare"):
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD if op != "core.compare" else DEPTHS_ALL)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, mode=rng.choice(["random", "boundary"]), roi_parent=rng.choice([0, 1])),
               make_mat(r, c, typ, rng, mode=rng.choice(["random", "boundary"]))]
        if rng.random() < 0.1:
            ins[1] = make_mat(r, c + 1, typ, rng)
        params = [("i64", rng.choice([0, 1, 2, 3, 4, 5, 6, -1]))] if op == "core.compare" else []
        return params, ins, _pre_dst_for(r, c, typ if op != "core.compare" else make_type(CV_8U, cn), rng, "match")

    if op in ("core.minScalar", "core.maxScalar"):
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3, 4])
        typ = make_type(rng.choice(DEPTHS_STD), cn)
        ins = [make_mat(r, c, typ, rng, mode="boundary")]
        s = [rng.choice([-100.0, 0.0, 50.5, 128.0, 300.0]) for _ in range(4)]
        return [("scalar", s)], ins, _pre_dst_for(r, c, typ, rng, "match")

    if op == "core.inRange":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3, 4])
        typ = make_type(rng.choice(DEPTHS_STD), cn)
        ins = [make_mat(r, c, typ, rng, mode="boundary")]
        lo = [rng.choice([-50.0, 0.0, 50.0]) for _ in range(4)]
        hi = [rng.choice([100.0, 150.0, 255.0]) for _ in range(4)]
        return [("scalar", lo), ("scalar", hi)], ins, _pre_dst_for(r, c, make_type(CV_8U, 1), rng, "match")

    if op == "core.sqrt":
        # Defined domain only: upstream `cv::sqrt` = `pow(src, 0.5)` writes doubles via sqrt64f into
        # non-float buffers on integer/16F input (proven guard-page SIGSEGV at hal::sqrt64f).
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3])
        depth = rng.choice([CV_32F, CV_64F])
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, mode="boundary")]
        return [], ins, _pre_dst_for(r, c, typ, rng, "match")

    if op == "core.pow":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3])
        # Defined domains verified non-crashing on oracle:
        # - float 32F/64F: any power;
        # - unsigned int (8U/16U): integer powers (incl negative tab path);
        # - signed int (8S/16S/32S): non-negative integer powers (avoid cv_abs(INT_MIN) OOB tab UB);
        # - 16F: {0, 1} special paths and {2, 3} exact -215 asserts.
        choice_d = rng.choice(['float', 'float', 'uint', 'sint', 'f16'])
        if choice_d == 'float':
            depth = rng.choice([CV_32F, CV_64F])
            power = rng.choice([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 2.5])
        elif choice_d == 'uint':
            depth = rng.choice([CV_8U, CV_16U])
            power = rng.choice([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        elif choice_d == 'sint':
            depth = rng.choice([CV_8S, CV_16S, CV_32S])
            power = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        else:
            depth = CV_16F
            power = rng.choice([0.0, 1.0, 2.0, 3.0])
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, mode="boundary")]
        return [("f64", power)], ins, _pre_dst_for(r, c, typ, rng, "match")

    if op in ("core.exp", "core.log", "core.patchNaNs", "core.absMat"):
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3])
        depth = rng.choice([CV_32F, CV_64F] if op in ("core.exp", "core.log", "core.patchNaNs") and rng.random() < 0.85 else DEPTHS_STD)
        typ = make_type(depth, cn)
        m = make_mat(r, c, typ, rng, mode=rng.choice(["random", "boundary", "zeros"]))
        # Inject NaNs for patchNaNs and log/float ops occasionally.
        if depth in (CV_32F, CV_64F) and rng.random() < 0.5:
            rb = c * elem_size(typ)
            raw = bytearray(pack_mat_pixels(r, c, typ, rng))
            esz1 = 4 if depth == CV_32F else 8
            for k in range(0, len(raw) // esz1, 7):
                off = k * esz1
                raw[off : off + esz1] = (b"\x00\x00\xc0\x7f" if depth == CV_32F else b"\x00\x00\x00\x00\x00\x00\xf8\x7f")
            m = MatSpec(r, c, typ, bytes(raw))
        ins = [m]
        params = [("f64", rng.choice([0.0, -1.5, 42.0]))] if op == "core.patchNaNs" else []
        return params, ins, _pre_dst_for(r, c, typ, rng, "match")

    if op == "core.sum":
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4, 5])
        typ = make_type(rng.choice(DEPTHS_STD), cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_p(rng), roi_parent=rng.choice([0, 1]), mode="boundary")]
        return [], ins, []

    if op in ("core.mean", "core.meanStdDev", "core.minMaxLoc"):
        r, c = rng.choice(SHAPES)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_p(rng), roi_parent=rng.choice([0, 1]), mode="boundary")]
        if op in ("core.mean", "core.meanStdDev"):
            if r <= 0 or c <= 0:
                # Upstream `cv::mean` on empty `src` with non-empty mask segfaults in sum8u/sum16u
                # (`mean.dispatch.cpp:21` lacks mask.sameSize(src) check) — UB crash excluded.
                ins += [no_array_spec()]
            else:
                ins += _mask_for(r, c, cn, rng, allow_8s=False, allow_mcn=True)
        else:
            # minMaxLoc requires 1ch src; pass cn=1 mostly
            if rng.random() < 0.85:
                ins = [make_mat(r, c, make_type(depth, 1), rng, pad=pad_p(rng)), ]
            if ins[0].rows() <= 0 or ins[0].cols() <= 0:
                # Upstream `cv::minMaxLoc` segfaults in minMaxIdx_simd_ on empty src + non-empty mask.
                ins += [no_array_spec()]
            else:
                ins += _mask_for(r, c, 1, rng, allow_8s=False, allow_mcn=False)
        return [], ins, []

    if op == "core.minMaxIdx":
        r, c = rng.choice(SHAPES_NE)
        depth = rng.choice(DEPTHS_STD)
        ins = [make_mat(r, c, make_type(depth, 1), rng, roi_parent=rng.choice([0, 1]))]
        ins += _mask_for(r, c, 1, rng, allow_8s=False, allow_mcn=False)
        return [], ins, []

    if op == "core.countNonZero":
        r, c = rng.choice(SHAPES)
        cn = 1 if rng.random() < 0.85 else rng.choice([2, 3])
        typ = make_type(rng.choice(DEPTHS_STD), cn)
        m = make_mat(r, c, typ, rng, mode=rng.choice(["zeros", "boundary", "random"]))
        ins = [m]
        return [], ins, []

    if op == "core.findNonZero":
        r, c = rng.choice(SHAPES)
        depth = rng.choice([CV_8U, CV_8U, CV_32S, CV_32F])
        typ = make_type(depth, 1)
        m = make_mat(r, c, typ, rng, mode="zeros" if rng.random() < 0.2 else "boundary")
        ins = [m]
        return [], ins, []

    if op in ("core.norm", "core.normDiff"):
        r, c = rng.choice(SHAPES_NE)
        is_diff = op == "core.normDiff"
        depth = rng.choice([CV_8U, CV_8U, CV_8U, CV_16U, CV_32F, CV_64F])
        cn = 1 if rng.random() < 0.85 else 2
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, mode=rng.choice(["random", "boundary"]))]
        if is_diff:
            ins.append(make_mat(r, c, typ, rng, mode=rng.choice(["random", "boundary"])))
        norm_types = [1, 2, 4, 5, 6, 7, 9, 10, 12, 32, -1]
        nt = rng.choice(norm_types)
        params = [("i64", nt)]
        masks = _mask_for(r, c, cn if cn == 1 else 1, rng, allow_8s=True, allow_mcn=False)
        ins += masks
        return params, ins, []

    if op == "core.normalize":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3, 4])
        depth = rng.choice([CV_8U, CV_16U, CV_16S, CV_32F, CV_64F])
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, mode="boundary")]
        nt = rng.choice([1, 2, 4, 32, 16, -5])
        dtype = rng.choice([-1, 0, 5, 6, 2])
        alpha = rng.choice([0.0, 1.0, 2.5, 100.0, 255.0])
        beta = rng.choice([0.0, 1.0, 50.0, 10.0])
        params = [("f64", alpha), ("f64", beta), ("i64", nt), ("i64", dtype)]
        masks = _mask_for(r, c, cn, rng, allow_8s=False, allow_mcn=False)
        ins += masks
        out_typ = make_type(type_depth(dtype) if dtype >= 0 else depth, cn)
        return params, ins, _pre_dst_for(r, c, out_typ, rng, "match")

    if op == "core.reduce":
        r, c = rng.choice(SHAPES_NE)
        cn = rng.choice([1, 2, 3])
        depth = rng.choice(DEPTHS_STD)
        typ = make_type(depth, cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_p(rng), roi_parent=rng.choice([0, 1]))]
        dim = rng.choice([0, 0, 1, 1, 2, -1])
        rtype = rng.choice([0, 1, 2, 3, 4, 7])
        dtype = rng.choice([-1, -1, 0, 4, 5, 6, 2, 3])
        out_depth = type_depth(dtype) if dtype >= 0 else depth
        out_r, out_c = (1, c) if dim == 0 else (r, 1)
        return [("i64", dim), ("i64", rtype), ("i64", dtype)], ins, _pre_dst_for(out_r, out_c, make_type(out_depth, cn), rng, "match")

    if op in ("core.dft", "core.idft"):
        bad = rng.random() < 0.1
        depth = rng.choice([CV_32F, CV_64F])
        cn = rng.choice([1, 1, 2]) if not bad else rng.choice([3, 4])
        typ = make_type(depth, cn)
        shapes = [(1, 1), (1, 6), (1, 7), (6, 1), (7, 1), (4, 4), (5, 4), (4, 5), (5, 5), (8, 8), (7, 6), (3, 9), (6, 7), (16, 16), (12, 10)]
        r, c = rng.choice(shapes)
        if not bad:
            if op == "core.dft":
                if cn == 1:
                    flags = rng.choice([0, 0, 2, 4, 6, 16, 18, 20, 22, 64])
                else:
                    flags = rng.choice([0, 1, 2, 3, 4, 5, 6, 16, 32, 33, 34, 35, 36, 37, 64, 65])
            else:
                # idft ORs DFT_INVERSE internally: flags with or without DFT_INVERSE set are fine.
                if cn == 1:
                    flags = rng.choice([1, 3, 5, 7, 0, 2, 4, 32 | 1, 32 | 1 | 2])
                else:
                    flags = rng.choice([1, 3, 33, 35, 0, 2, 33 | 4, 64 | 1, 32, 34, 36])
        else:
            flags = rng.choice([64, 0])

        eff_flags = (flags | 1) if op == "core.idft" else flags
        eff_inv = (eff_flags & 1) != 0
        # Mirror OpenCV dst type rule (for dst_cn computation):
        if not eff_inv and cn == 1 and (eff_flags & 16):
            out_cn = 2
        elif eff_inv and cn == 2 and (eff_flags & 32):
            out_cn = 1
        else:
            out_cn = cn
        out_typ = make_type(depth, out_cn) if cn in (1, 2) else typ

        rows_mode = (eff_flags & 4) != 0
        # InvComplexToReal (inv, src_cn=2, dst_cn=1) requires true Hermitian spectrum input.
        if (not bad) and eff_inv and cn == 2 and out_cn == 1 and (eff_flags & 64) == 0:
            m = _hermitian_spectrum_mat(r, c, depth, rng, rows_mode=rows_mode)
        else:
            m = make_mat(r, c, typ, rng, pad=pad_p(rng) if rng.random() < 0.3 else 0, roi_parent=0, mode="random")
        ins = [m]
        nz = rng.choice([0, 0, 0, 1, 2, r, r + 2, -1])
        # Always pass deterministic preallocated dst of expected output type (when not bad) so
        # any elements OpenCV's FwdRealToComplex leaves unwritten on odd rows-mode widths are defined.
        pre = []
        if not bad and r >= 0 and c >= 0:
            esz_out = (2 if out_cn == 2 else 1) * (4 if depth == CV_32F else 8)
            rb_out = c * esz_out
            pdata = bytes(rng.randint(0, 255) for _ in range(max(0, (r - 1) * rb_out + (rb_out if r > 0 else 0))))
            # Note pre MatSpec data_len must match span; simpler use make_mat of exact out_typ with seed.
            pre = [make_mat(r, c, out_typ, rng, pad=0)]
        return [("i64", flags), ("i64", nz)], ins, pre

    if op == "core.mulSpectrums":
        bad = rng.random() < 0.12
        r, c = rng.choice([(1, 7), (7, 1), (4, 4), (5, 4), (4, 5), (5, 5), (3, 3), (8, 8)])
        cn = rng.choice([1, 1, 2])
        depth = rng.choice([CV_32F, CV_64F])
        typ = make_type(depth, cn)
        a = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode="random")
        if bad:
            b = make_mat(r + 1, c, typ, rng)
        else:
            b = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng), roi_parent=rng.choice([0, 1]), mode="random")
        flags = rng.choice([0, 4])
        conj_b = rng.choice([0, 1])
        return [("i64", flags), ("i64", conj_b)], [a, b], _pre_dst_for(r, c, typ, rng, rng.choice(["match", "none"]))

    if op == "core.getOptimalDFTSize":
        v = rng.choice([0, 1, 2, 3, 4, 5, 7, 11, 16, 17, 100, 1024, 9999, 100000, 1000000, 2125763999, 2125764000, -1, 2147483647])
        return [("i64", v)], [], []

    if op == "core.gemm":
        good = rng.random() < 0.88
        typ = rng.choice([CV_32F, CV_64F, make_type(CV_32F, 2), make_type(CV_64F, 2)]) if good else rng.choice([CV_8U, make_type(CV_16S, 1), CV_32F, CV_64F])
        flags = rng.choice([0, 1, 2, 4, 3, 5, 6, 7, 1 | 4, 2 | 4])
        m = rng.choice([1, 2, 3, 4, 5, 7, 8, 12])
        n = rng.choice([1, 2, 3, 4, 5, 7, 9, 12])
        k = rng.choice([1, 2, 3, 4, 5, 8, 11])
        r1, c1 = (k, m) if (flags & 1) else (m, k)
        r2, c2 = (n, k) if (flags & 2) else (k, n)
        t2 = typ if rng.random() < 0.92 else make_type(CV_64F if type_depth(typ) == CV_32F else CV_32F, type_channels(typ))
        k2 = (k + rng.choice([1, 2])) if (not good and rng.random() < 0.5) else k
        if t2 != typ and not (flags & 2):
            r2, c2 = k2, n
        elif t2 != typ and (flags & 2):
            r2, c2 = n, k2
        elif (flags & 2):
            r2, c2 = n, k2
        else:
            r2, c2 = k2, n
        m1 = make_mat(r1, c1, typ, rng, pad=_pad_for(typ, rng) if rng.random() < 0.3 else 0, roi_parent=rng.choice([0, 1]), mode="random")
        m2 = make_mat(r2, c2, t2, rng, pad=_pad_for(t2, rng) if rng.random() < 0.3 else 0, roi_parent=rng.choice([0, 1]), mode="random")
        alpha = rng.choice([1.0, -1.0, 0.5, 2.5, 0.0, 3.25])
        beta = rng.choice([0.0, 0.0, 0.5, 1.0, -2.0, 3.5])
        # src3 presence / type: empty noArray 30%, present 50%, omitted 20%; when beta==0 sometimes wrong type/size to verify ignored src3.
        s3_mode = rng.choice(["noarray", "present", "omitted"])
        ins = [m1, m2]
        if s3_mode == "noarray":
            ins.append(no_array_spec())
        elif s3_mode == "present":
            if (flags & 4):
                sr3, sc3 = n, m
            else:
                sr3, sc3 = m, n
            t3 = typ
            if not good and rng.random() < 0.4 and beta != 0.0:
                sr3, sc3 = m + 1, n
            m3 = make_mat(sr3, sc3, t3, rng, pad=_pad_for(typ, rng) if rng.random() < 0.3 else 0, roi_parent=rng.choice([0, 1]), mode="random")
            ins.append(m3)
        pre = _pre_dst_for(m, n, typ, rng, rng.choice(["match", "none"])) if typ in (CV_32F, CV_64F, make_type(CV_32F, 2), make_type(CV_64F, 2)) else []
        return [("f64", alpha), ("f64", beta), ("i64", flags)], ins, pre

    if op == "core.mulTransposed":
        good = rng.random() < 0.8
        cn = 1 if good else rng.choice([2, 3])
        depth = rng.choice([CV_8U, CV_16U, CV_16S, CV_32F, CV_64F]) if rng.random() < 0.88 else rng.choice([CV_8S, CV_32S])
        typ = make_type(depth, cn)
        r, c = rng.choice([(1, 1), (1, 5), (5, 1), (4, 7), (8, 3), (13, 6), (9, 11), (16, 16)])
        m = make_mat(r, c, typ, rng, pad=_pad_for(typ, rng) if rng.random() < 0.25 else 0, roi_parent=rng.choice([0, 1]), mode="random")
        ins = [m]
        dmode = rng.choice(["noarray", "absent", "scalar", "rowcol", "full", "bad"])
        if dmode == "noarray":
            ins.append(no_array_spec())
        elif dmode == "absent":
            pass
        elif dmode in ("scalar", "rowcol", "full"):
            dd = rng.choice([depth if depth in (CV_8U, CV_16U, CV_16S, CV_32F, CV_64F) else CV_32F, CV_32F, CV_64F])
            dr, dc = (1, 1) if dmode == "scalar" else ((1, c) if (dmode == "rowcol" and rng.random() < 0.5) else (r, 1))
            if dmode == "full":
                dr, dc = r, c
            ins.append(make_mat(dr, dc, make_type(dd, 1), rng, mode="random"))
        else:
            # malformed delta shape / channels for -215 check
            ins.append(make_mat(max(1, r) + 2, max(1, c) + 1, make_type(CV_32F, 1), rng, mode="random"))
        a_ta = rng.choice([0, 1])
        scale = rng.choice([1.0, 0.5, 2.0, -1.5, 0.0, 3.14])
        dtype = rng.choice([-1, -1, 5, 6, 4, 0]) if good else rng.choice([5, 6, 7, -1])
        # Preallocated dst target depth estimate for reuse tests (use dtype if >=0 else src depth or 32F)
        est_d = dtype & 7 if dtype >= 0 else (depth if depth in (5, 6) else CV_32F)
        out_r, out_c = (c, c) if a_ta else (r, r)
        pre = []
        if dtype in (-1, 5, 6):
            pre = _pre_dst_for(out_r, out_c, make_type(est_d, 1), rng, rng.choice(["none", "match"]))
        return [("i64", a_ta), ("f64", scale), ("i64", dtype)], ins, pre

    return None


DEPTHS_COMMON_8 = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F]



def pad_p(rng):
    return rng.choice([0, 0, 8, 16])


SPAN_OPS = ("core.add", "core.subtract", "core.multiply", "core.absdiff", "core.addWeighted", "core.convertTo")


def arithmetic_spans(op, rng, idx):
    """Same-depth, unit-scale arithmetic around vector boundaries, including odd strides."""
    if idx == 0 and op not in ("core.addWeighted", "core.convertTo"):
        rows, cols = 512, 1025
        return [], [MatSpec(rows, cols, CV_8U, rng.randbytes(rows * cols)) for _ in range(2)], []
    depth = CV_8U if op == "core.addWeighted" else (CV_8U, CV_32F)[idx % 2]
    unit = elem_size(depth)
    width = 32 // unit
    cols = width * (1, 2, 3, 4)[idx // 6 % 4] + (idx // 2 % 3 - 1)
    cn = (1, 3, 4)[idx // 24 % 3]
    typ = make_type(depth, cn)
    rows = rng.choice([1, 2, 3, 7])
    layout = idx // 72 % 5

    def matrix(pad):
        stride = cols * elem_size(typ) + pad * unit
        count = (rows - 1) * stride + cols * elem_size(typ)
        if depth == CV_8U:
            raw = rng.randbytes(count)
        else:
            # Exercise signed zeros, subnormals, cancellation and large finite values.
            edge = (0.0, -0.0, 1.0, -1.0, 2**-149, -2**-149, 2**60, -2**60)
            vals = [rng.choice(edge) if rng.randrange(3) == 0 else rng.uniform(-1000, 1000)
                    for _ in range(count // unit)]
            raw = struct.pack(f"<{len(vals)}f", *vals)
        return MatSpec(rows, cols, typ, raw, step0=stride)

    a = matrix(3 if layout in (1, 4) else 0)
    if op == "core.convertTo":
        dst_depth = CV_32F if depth == CV_8U else CV_8U
        scale, bias = rng.choice([(1., 0.), (0.5, 0.), (1., 0.5), (-3.5, 123.), (1. / 255., 0.),
                                  (0.25, -1.), (1.125, 0.75), (512., 128.)])
        if depth == CV_32F and idx % 9 == 1:
            edge = (-1., 0.5, 1.5, 2.5, 253.5, 254.5, 255.5, float("nan"), float("inf"),
                    float("-inf"), 2**31, 2**31 - 128, -2**31)
            count = len(a.data) // 4
            a.data = struct.pack(f"<{count}f", *(edge[i % len(edge)] for i in range(count)))
        pre = [make_mat(rows, cols, make_type(dst_depth, cn), rng, pad=12)] if layout in (3, 4) else []
        return [("i64", dst_depth), ("f64", scale), ("f64", bias)], [a], pre
    b = matrix(7 if layout in (2, 4) else 0)
    pre = [matrix(5 if layout in (3, 4) else 0)] if idx % 7 else []
    if op == "core.addWeighted":
        coeffs = rng.choice([(0.6, 0.4, 3.), (0.5, 0.5, 0.), (0.3, -0.2, 100.), (-1.3, 1., 0.),
                             (0.125, 0.375, -0.5), (1e8, -1e8, 17.), (1.5, 0., 0.)])
        return [("f64", value) for value in coeffs], [a, b], pre
    return [], [a, b], pre


def mix_channels_case(op, rng, idx):
    """Exercise channel numbering across source and destination boundaries."""
    depth = DEPTHS_ALL[idx % len(DEPTHS_ALL)]
    src_cn = [rng.randint(1, 5) for _ in range(rng.randint(1, 4))]
    dst_cn = [rng.randint(1, 5) for _ in range(rng.randint(1, 4))]
    shape = rng.choice([(1, 1), (3, 7), (9, 17), (2, 129), (16, 16)])
    if idx % 11 == 0:
        shape = rng.choice([(2, 3, 5), (4, 1, 3, 7)])

    def matrix(cn, d, dims):
        typ = make_type(d, cn)
        if len(dims) == 2:
            pad = elem_size(d) * rng.choice([0, 0, 1, 5])
            return make_mat(*dims, typ, rng, pad=pad, roi_parent=rng.randrange(2))
        steps = []
        length = elem_size(typ)
        for n in reversed(dims):
            steps.insert(0, length)
            length *= n
        return MatSpec(dims[0], dims[1], typ, rng.randbytes(length),
                       ndims=len(dims), sizes=dims, steps=steps)

    src = [matrix(cn, depth, shape) for cn in src_cn]
    dst = [matrix(cn, depth, shape) for cn in dst_cn]
    nin, nout = sum(src_cn), sum(dst_cn)
    ft = [nin - 1, 0, 0, nout - 1]
    for _ in range(rng.randrange(12)):
        ft.extend([rng.randrange(-2, nin), rng.randrange(nout)])
    # Use a cycle coprime to the number of depths, so each depth exercises
    # positive cases and every kind of error. All untouched pixels are initialized.
    mode = idx % 23
    if mode == 0:
        ft = []
    elif mode == 1:
        ft.extend([nin, 0])
    elif mode == 2:
        ft.extend([0, nout])
    elif mode == 3:
        ft.extend([0, -1])
    elif mode == 4:
        src[0] = matrix(src_cn[0], (depth + 1) % 7, shape)
    elif mode == 5:
        dst[0] = matrix(dst_cn[0], depth, (shape[0] + 1, *shape[1:]))
    elif mode == 6 and op == "core.mixChannelsVector":
        ft.append(0)
    elif mode == 7:
        ft = [-1, nout - 1, -2, 0]
    elif mode == 8:
        dst = []
    elif mode == 9:
        src = []
    return [("i64vec", ft)], src, dst
