"""Case generators for imgproc batch 1: cvtColor (implemented codes), threshold, adaptiveThreshold,
histograms. Only feeds `cvtColor` codes BloodCV implements (plus out-of-range invalid codes for error
parity); unimplemented valid OpenCV codes remain tracked as `pending` in `PORTING.md`."""

import random
from diff_test import (
    CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F,
    make_type, type_channels, elem_size, MatSpec,
    make_mat, empty_mat_spec, no_array_spec, pack_mat_pixels,
)

# Retain the first 500 seeded cases from the original conversion families.
CVT_CODES_60 = (
    list(range(0, 42))
    + [52, 53, 54, 55, 60, 61]
    + list(range(66, 74))
    + [82, 83, 84, 85]
)

# Forward 3ch->1ch gray codes (scn 3/4, dst 1ch)
GRAY_FWD = {6, 7, 10, 11}
# Permutation codes 0..5 (scn 3/4)
PERM_CODES = {0, 1, 2, 3, 4, 5}
# GRAY2BGR[A] 8, 9 (scn 1)
GRAY_UP = {8, 9}
# 565/555 codes: out channels 2 for forward or scn 2 for inverse
C565_CODES = set(range(12, 32))

DEPTHS = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F]
SHAPES = [(0, 0), (1, 1), (1, 7), (7, 1), (2, 3), (3, 4), (4, 4), (5, 7), (8, 8), (9, 13), (16, 16), (17, 11)]
SHAPES_NE = [s for s in SHAPES if s[0] > 0 and s[1] > 0]


def _mat_with_channel(r, c, depth, cn, rng):
    typ = make_type(depth, cn)
    pad = rng.choice([0, 0, 0, 16, elem_size(typ) * 2])
    return make_mat(r, c, typ, rng, pad=pad, roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary"]))


def gen_case(op: str, spec: dict, rng: random.Random, idx: int):
    params = []
    ins = []
    pre = []

    if op == "imgproc.cvtColor":
        if idx >= 500:
            # A complete byte × alpha grid in each direction, then strided
            # rows, short scalar tails, malformed layouts and arbitrary dstCn.
            code = 125 + idx % 2
            if idx in (500, 501):
                raw = bytes(v for a in range(256) for x in range(256) for v in (x, 255-x, x^a, a))
                return [("i64", code)], [MatSpec(256, 256, make_type(CV_8U, 4), raw)], []
            r, c = rng.choice(SHAPES_NE)
            if idx % 7 == 0:
                c = rng.choice((3, 7, 8, 9, 31, 32, 33, 129, 1025))
            depth, cn = CV_8U, 4
            if idx % 13 == 0:
                cn = rng.choice((1, 2, 3, 5))
            elif idx % 11 == 0:
                depth = rng.choice((CV_8S, CV_16U, CV_32F, CV_64F))
            elif idx % 19 == 0:
                r = 0
            m = _mat_with_channel(r, c, depth, cn, rng)
            pre = [_mat_with_channel(r, c, CV_8U, 4, rng)] if idx % 3 == 0 else []
            return [("i64", code), ("i64", rng.choice((-1, 0, 1, 3, 4, 5)))], [m], pre
        # 90% implemented valid codes, 10% out-of-range invalid codes (OpenCV -206 parity).
        if rng.random() < 0.9:
            code = rng.choice(CVT_CODES_60)
        else:
            code = rng.choice([-1, -5, 9999, 500])
        # Choose valid src channels for code family most of the time; bad channels 15% to verify -15.
        good_scn = True
        if code in GRAY_FWD:
            scn = rng.choice([3, 4]) if rng.random() < 0.85 else rng.choice([1, 2, 5])
        elif code in PERM_CODES:
            scn = rng.choice([3, 4]) if rng.random() < 0.85 else rng.choice([1, 2])
        elif code in GRAY_UP:
            scn = 1 if rng.random() < 0.85 else rng.choice([3, 2])
        elif code in C565_CODES:
            # Forward 5x5 (12,13,16,17,20,22,23,26,27,30) scn=2 or 3; inverse scn=2 -> pass 2 or 3 mix (15% wrong)
            scn = rng.choice([2, 2, 3]) if rng.random() < 0.85 else rng.choice([1, 4])
        else:
            # XYZ, YCrCb, HSV, HLS, YUV families: forward scn 3/4, inverse scn 3
            if code in (34, 35, 38, 39, 54, 55, 60, 61, 70, 71, 72, 73, 84, 85):
                scn = 3 if rng.random() < 0.85 else rng.choice([4, 1])
            else:
                scn = rng.choice([3, 4]) if rng.random() < 0.85 else rng.choice([1, 5])

        depth = rng.choice([CV_8U, CV_8U, CV_8U, CV_16U, CV_32F]) if rng.random() < 0.88 else rng.choice([CV_8S, CV_32S, CV_64F])
        r, c = rng.choice(SHAPES)
        m = _mat_with_channel(r, c, depth, scn, rng)
        dst_cn = rng.choice([0, 0, 0, 1, 3, 4, 2]) if code in (PERM_CODES | GRAY_UP) else rng.choice([0, 0, 0, 1, 3, 4])
        params = [("i64", code), ("i64", dst_cn)]
        ins = [m]
        return params, ins, []

    if op == "imgproc.threshold":
        depth = rng.choice([CV_8U, CV_8U, CV_16U, CV_16S, CV_32F, CV_64F]) if rng.random() < 0.88 else rng.choice([CV_8S, CV_32S])
        cn = rng.choice([1, 1, 1, 3, 4])
        r, c = rng.choice(SHAPES)
        m = _mat_with_channel(r, c, depth, cn, rng)
        ins = [m]
        typ_mode = rng.choice([0, 0, 1, 2, 3, 4, 8, 16, 128, 5, 24, 0 + 8])
        thresh = rng.choice([-20.0, 0.0, 50.5, 100.0, 128.0, 180.0, 300.0])
        maxv = rng.choice([0.0, 10.0, 255.0, -5.0])
        params = [("f64", thresh), ("f64", maxv), ("i64", typ_mode)]
        # Preallocate deterministic dst especially for DRYRUN / invalid cases that may not write dst.
        rb = c * elem_size(make_type(depth, cn))
        pre_dst = MatSpec(r, c, make_type(depth, cn), bytes([0x3C]) * (r * rb)) if r > 0 and c > 0 else empty_mat_spec()
        return params, ins, [pre_dst]

    if op == "imgproc.adaptiveThreshold":
        good = rng.random() < 0.85
        depth = CV_8U if good else rng.choice([CV_16U, CV_32F])
        cn = 1 if good else rng.choice([3])
        r, c = rng.choice(SHAPES)
        m = _mat_with_channel(r, c, depth, cn, rng)
        ins = [m]
        maxv = rng.choice([-10.0, 0.0, 100.0, 255.0])
        method = rng.choice([0, 1, 1, 0, 2])
        ttype = rng.choice([0, 1, 0, 1, 2])
        bsize = rng.choice([3, 5, 7, 11, 21, 2, 4, -3])
        C = rng.choice([-5.0, -2.5, 0.0, 2.0, 10.0])
        params = [("f64", maxv), ("i64", method), ("i64", ttype), ("i64", bsize), ("f64", C)]
        rb = c * elem_size(make_type(depth, cn))
        pre_dst = MatSpec(r, c, make_type(depth, cn), bytes([0x5A]) * (r * rb)) if r > 0 and c > 0 else empty_mat_spec()
        return params, ins, [pre_dst]

    if op == "imgproc.equalizeHist":
        good = rng.random() < 0.88
        typ = make_type(CV_8U, 1) if good else make_type(rng.choice([CV_8U, CV_16U, CV_32F]), rng.choice([1, 3]))
        r, c = rng.choice(SHAPES)
        m = make_mat(r, c, typ, rng, pad=16 if rng.random() < 0.3 else 0, roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "ones", "boundary"]))
        ins = [m]
        return [], ins, []

    if op == "imgproc.calcHist":
        dims = 1 if rng.random() < 0.75 else 2
        cn = 3 if (dims == 2 or rng.random() < 0.4) else 1
        r, c = rng.choice(SHAPES_NE)
        m = _mat_with_channel(r, c, CV_8U, cn, rng)
        ins = [m]
        if dims == 1:
            ch = [rng.choice([0, 0, cn - 1])]
            n0 = rng.choice([2, 4, 16, 32, 256])
            hs = [n0]
            rg = [0.0, 256.0]
            # Preallocated accumulate dst for 1D
            pre = []
            if rng.random() < 0.4:
                vals = [float(rng.randint(0, 5)) for _ in range(n0)]
                import struct
                pre = [MatSpec(n0, 1, CV_32F, struct.pack("<%df" % n0, *vals))]
        else:
            ch = [0, 1]
            hs = [rng.choice([2, 4, 8]), rng.choice([2, 4])]
            rg = [0.0, 256.0, 0.0, 256.0]
            pre = []
        acc = 1 if (pre and rng.random() < 0.5) else rng.choice([0, 0, 1])
        # Mask
        mask_mode = rng.choice(["noarray", "absent", "mask"])
        if mask_mode == "noarray":
            ins.append(no_array_spec())
        elif mask_mode == "mask":
            mdata = bytes(rng.choice([0, 1, 255]) for _ in range(r * c))
            ins.append(MatSpec(r, c, CV_8U, mdata))
        params = [("i64vec", ch), ("i64vec", hs), ("f64vec", rg), ("i64", acc)]
        return params, ins, pre

    if op == "imgproc.calcBackProject":
        dims = 1 if rng.random() < 0.75 else 2
        r, c = rng.choice(SHAPES_NE)
        import struct
        if dims == 1:
            m = _mat_with_channel(r, c, CV_8U, 1, rng)
            n0 = rng.choice([8, 16, 32, 64])
            hist_vals = [float(rng.randint(0, 50)) for _ in range(n0)]
            hist = MatSpec(n0, 1, CV_32F, struct.pack("<%df" % n0, *hist_vals))
            ch = [0]
            rg = [0.0, 256.0]
        else:
            m = _mat_with_channel(r, c, CV_8U, 2, rng)
            n0, n1 = rng.choice([(8, 8), (4, 16)])
            total_h = n0 * n1
            hist_vals = [float(rng.randint(0, 50)) for _ in range(total_h)]
            # OpenCV 2D hist shape is n0 x n1 CV_32F
            hist = MatSpec(n0, n1, CV_32F, struct.pack("<%df" % total_h, *hist_vals))
            ch = [0, 1]
            rg = [0.0, 256.0, 0.0, 256.0]
        scale = rng.choice([0.5, 1.0, 2.0])
        params = [("i64vec", ch), ("f64vec", rg), ("f64", scale)]
        return params, [m, hist], []

    if op == "imgproc.compareHist":
        n = rng.choice([4, 8, 16, 64])
        import struct
        h1v = [float(rng.randint(0, 100)) for _ in range(n)]
        h2v = h1v if rng.random() < 0.2 else [float(rng.randint(0, 100)) for _ in range(n)]
        h1 = MatSpec(n, 1, CV_32F, struct.pack("<%df" % n, *h1v))
        r2 = n if rng.random() < 0.88 else n + 1
        h2 = MatSpec(r2, 1, CV_32F, struct.pack("<%df" % r2, *[float(rng.randint(0, 100)) for _ in range(r2)]))
        method = rng.choice([0, 1, 2, 3, 4, 5, 6])
        params = [("i64", method)]
        return params, [h1, h2], []

    return None
