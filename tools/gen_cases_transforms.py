"""Point2f transformation matrices and strided affine inverses."""

import struct

from diff_test import CV_8U, CV_16S, CV_32F, CV_64F, MatSpec, make_mat, make_type


def _point_pairs(n, rng, idx):
    unit = [0., 0., 1., 0., 1., 1., 0., 1.][:2 * n]
    src = [rng.uniform(-512, 512) for _ in unit]
    dst = [rng.uniform(-512, 512) for _ in unit]
    mode = idx % 16
    if mode == 0:
        src = dst = unit
    elif mode == 1:
        # Collinear source points force a failed LU solve.
        src = [v for i in range(n) for v in (i, 2 * i)]
    elif mode == 2:
        src = [0.] * (2 * n)
        dst = unit
    elif mode == 3:
        # Repeated points exercise the homogeneous SVD branch for n=4.
        src[-2:] = src[:2]
        dst[-2:] = dst[:2]
    elif mode == 4:
        src = unit
        dst = [0.] * (2 * n)
    elif mode == 5:
        if rng.choice([True, False]):
            src = src[:rng.randrange(2 * n)]
        else:
            dst = dst[:rng.randrange(2 * n)]
    elif mode == 6:
        src.extend([7., 11.])
        dst.append(-2.)
    elif mode == 7:
        src = unit
        dst = [v * 8.5 - 20 for v in unit]
    elif mode == 8 and n == 4:
        # Full-rank homography with h22=0: (x,y) -> (1/x,y/x).
        src = [1., 0., 2., 0., 2., 2., 1., 2.]
        dst = [1., 0., .5, 0., .5, 1., 1., 2.]
    return [("f64vec", src), ("f64vec", dst)], [], []


def _point_matrix(n, rng, variant):
    rows, cols, cn = rng.choice([(1, n, 2), (n, 1, 2), (n, 2, 1)])
    typ = make_type(CV_32F, cn)
    pad = 0
    if variant == 0:
        pad = 16
    elif variant == 1:
        rows, cols = 2, n
        typ = CV_32F
    elif variant == 2:
        typ = make_type(rng.choice([CV_8U, CV_64F]), cn)
    elif variant == 3:
        rows, cols = 0, 0
    elif variant == 4:
        rows, cols = n + 1, 1
        typ = make_type(CV_32F, 2)
    elif variant == 5:
        typ = make_type(CV_32F, 3)
    elif variant in (6, 7, 8):
        # Continuous 3D vectors, plus an invalid trailing dimension.
        shape = {6: (1, n, 2), 7: (n, 1, 2), 8: (1, 2, n)}[variant]
        data = make_mat(n, 2, CV_32F, rng).data
        return MatSpec(shape[0], shape[1], CV_32F, data, ndims=3, sizes=shape,
                       steps=[4 * shape[1] * shape[2], 4 * shape[2], 4])
    return make_mat(rows, cols, typ, rng, pad=pad, roi_parent=rng.randrange(2),
                    mode=rng.choice(["random", "random", "boundary"]))


def gen_case(op, spec, rng, idx):
    if op in ("imgproc.getAffineTransformMat", "imgproc.getPerspectiveTransformMat"):
        n = 3 if op == "imgproc.getAffineTransformMat" else 4
        ins = [_point_matrix(n, rng, idx % 20), _point_matrix(n, rng, 19)]
        if rng.randrange(2):
            ins.reverse()
        params = []
        if n == 4:
            params = [("i64", rng.choice([0, 0, 0, 1, 2, 3, 4, 16, 17, 99]))]
        return params, ins, []
    if op == "imgproc.getAffineTransform":
        return _point_pairs(3, rng, idx)
    if op == "imgproc.getPerspectiveTransform":
        params, ins, pre = _point_pairs(4, rng, idx)
        if idx >= 1000:
            params.append(("i64", (0, 1, 2, 3, 4, 16, 17, 18, 19, 20, 99)[idx % 11]))
        return params, ins, pre
    if op == "imgproc.getRotationMatrix2D":
        center = [rng.uniform(-2048, 2048), rng.uniform(-2048, 2048)]
        if idx % 8 == 0:
            center = rng.choice([[], [2.5], [0., 0.], [1.5, -2.75, 32.]])
        angle = rng.choice([0., 90., -90., 180., 360., rng.uniform(-1440, 1440),
                            rng.uniform(-180, 180)])
        scale = rng.choice([0., -1., 1., 0.5, rng.uniform(-4, 4)])
        return [("f64vec", center), ("f64", angle), ("f64", scale)], [], []
    if op == "imgproc.invertAffineTransform":
        typ = rng.choice([CV_32F, CV_64F])
        rows, cols = 2, 3
        mode = idx % 12
        if mode == 0:
            rows, cols = rng.choice([(0, 0), (3, 2), (1, 6), (2, 2), (3, 3)])
        if mode == 1:
            typ = rng.choice([CV_8U, CV_16S, make_type(typ, 2)])
        if mode in (2, 3, 4):
            vals = {
                2: [1, 2, 3, 2, 4, 6],
                3: [1, 1, 1, 1, 1 + 2**-22, 2],
                4: [1.125, -2.75, -3.5, 0.5, 2.375, 0.25],
            }[mode]
            src = MatSpec(2, 3, typ, struct.pack("<6f" if typ == CV_32F else "<6d", *vals))
        else:
            src = make_mat(rows, cols, typ, rng, pad=rng.choice([0, 8, 24]),
                           roi_parent=rng.randrange(2), mode=rng.choice(["random", "boundary"]))
        pre = []
        if rng.randrange(2):
            pre = [make_mat(2, 3, typ, rng, pad=16)]
        elif rng.randrange(2):
            pre = [make_mat(8, 8, CV_8U, rng)]
        return [], [src], pre
    return None
