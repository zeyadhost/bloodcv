"""Exercise every CPU depth triple from OpenCV sumpixels.dispatch.cpp."""

from diff_test import (
    CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F,
    MatSpec, elem_size, make_mat, make_type,
)

# (source, sum, squared sum). The two-output and tilted paths support
# integer squared sums for 8U + 32S, even though imgproc.hpp omits it.
_DEPTHS = (
    (CV_8U, CV_32S, CV_64F), (CV_8U, CV_32S, CV_32F), (CV_8U, CV_32S, CV_32S),
    (CV_8U, CV_32F, CV_64F), (CV_8U, CV_32F, CV_32F), (CV_8U, CV_64F, CV_64F),
    (CV_16U, CV_64F, CV_64F), (CV_16S, CV_64F, CV_64F),
    (CV_32F, CV_32F, CV_64F), (CV_32F, CV_32F, CV_32F),
    (CV_32F, CV_64F, CV_64F), (CV_64F, CV_64F, CV_64F),
)
_INVALID = (
    (CV_8S, -1, -1), (CV_16F, -1, -1), (CV_32S, -1, -1),
    (CV_8U, CV_16S, -1), (CV_16U, CV_32S, -1), (CV_32F, CV_32S, CV_32F),
    (CV_8U, CV_32F, CV_32S), (CV_32F, CV_64F, CV_32F), (CV_64F, CV_32F, CV_64F),
)
_SHAPES = ((1, 1), (1, 17), (13, 1), (2, 3), (5, 9), (8, 32), (17, 15),
           (16, 16), (13, 65), (7, 21), (24, 64), (2, 129))


def gen_case(op, spec, rng, idx):
    if op not in {"imgproc.integral", "imgproc.integralSqSum", "imgproc.integralTilted"}:
        return None
    single = op == "imgproc.integral"
    tilted = op == "imgproc.integralTilted"
    # First cycle hits all valid combinations even in a smoke run.
    depth, sd, qd = _DEPTHS[idx % len(_DEPTHS)]
    rows, cols = rng.choice(_SHAPES)
    cn = rng.choice([1, 1, 2, 3, 4, 5, 7])
    if idx >= len(_DEPTHS):
        if idx % 7 == 0:
            depth, sd, qd = rng.choice(_INVALID)
        elif idx % 5 == 0:
            sd, qd = rng.choice([-1, 0, -3]), rng.choice([-1, 0])
        elif idx % 11 == 0:
            # The public function masks supplied type codes down to depths.
            sd, qd = make_type(sd, 3), make_type(qd, 4)
        # OpenCV's tilted implementation unconditionally reads its first
        # source row, or first column for subsequent rows. Empty axes are
        # safe for sum/sqsum, and unsafe for the tilted oracle.
        if not tilted and idx % 19 == 0:
            rows, cols = rng.choice([(0, 0), (0, 5), (7, 0)])
    if idx % 137 == 23:
        rows, cols, cn, depth, sd, qd = 193, 181, 1, CV_8U, CV_32S, CV_32S
        src = MatSpec(rows, cols, CV_8U, bytes([255]) * (rows * cols))
    else:
        typ = make_type(depth, cn)
        pad = rng.choice([0, 0, 8, 3 * elem_size(depth)]) if rows and cols else 0
        src = make_mat(rows, cols, typ, rng, pad=pad, roi_parent=int(bool(rows and cols and rng.randrange(2))),
                       mode=rng.choice(["boundary", "random", "random", "ones"]))
    params = [("i64", sd)]
    pre = []
    if single and idx % 4 == 1:
        resolved = (CV_32S if depth == CV_8U else CV_64F) if sd <= 0 else sd
        pre.append(make_mat(rows + 1, cols + 1, make_type(resolved, cn), rng, pad=16))
    if not single:
        params.append(("i64", qd))
    return params, [src], pre
