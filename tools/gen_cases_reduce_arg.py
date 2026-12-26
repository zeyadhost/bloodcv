"""OpenCV Core_reduceArgMinMax, plus errors, ties, padded rows and empty axes."""

from diff_test import (
    CV_8U,
    CV_32F,
    CV_32S,
    CV_64F,
    MatSpec,
    elem_size,
    make_mat,
    make_type,
    pack_mat_pixels,
)


def _matrix(shape, typ, rng, mode):
    if len(shape) == 2:
        rows, cols = shape
        pad = rng.choice((0, 0, 1, 3, 13)) * elem_size(typ) if rows and cols else 0
        roi = rng.randrange(2) if rows and cols else 0
        return make_mat(rows, cols, typ, rng, pad=pad, roi_parent=roi, mode=mode)
    steps = []
    length = elem_size(typ)
    for size in reversed(shape):
        steps.insert(0, length)
        length *= size
    if mode == "bits":
        data = rng.randbytes(length)
    else:
        data = pack_mat_pixels(1, length // elem_size(typ), typ, rng, mode=mode)
    return MatSpec(
        shape[0], shape[1], typ, data, ndims=len(shape), sizes=shape, steps=steps
    )


def gen_case(op, spec, rng, idx):
    if op not in ("core.reduceArgMin", "core.reduceArgMax"):
        return None
    depth = idx % 8
    cn = 1
    shape = [rng.randint(1, 7) for _ in range(rng.choice([2, 2, 2, 3, 4, 5]))]
    if idx % 17 == 0:
        shape = list(rng.choice([(0, 4), (5, 0), (0, 0), (2, 0, 5), (0, 3, 4)]))
    elif idx % 13 == 0:
        # Block boundaries, singleton dimensions and the maximum number of axes.
        shape = list(
            rng.choice(
                [
                    (3, 127),
                    (11, 128),
                    (17, 129),
                    (7, 259),
                    (2, 7, 257),
                    (5, 3, 5, 26),
                    (2,) + (1,) * 30 + (3,),
                ]
            )
        )
    elif idx % 19 == 0:
        cn = rng.choice([2, 3, 4])
    elif idx == 1:
        shape, depth = [257, 513], CV_8U
    dims = len(shape)
    axis = rng.randrange(-dims, dims)
    if idx % 11 == 0:
        # Signed remainder in (axis + dims) % dims. Addition must not overflow int.
        axis = rng.choice(
            [dims, dims + 1, -2 * dims, -dims - 1, -(2**31), 2**31 - 1 - dims]
        )
    last = rng.randrange(2)
    params = [("i64", axis)]
    if last or idx % 3:
        params.append(("i64", last))
    mode = rng.choice(["random", "random", "boundary", "boundary", "ones"])
    if depth in (CV_32F, CV_64F) and idx % 3 == 0 and dims > 2:
        # NaN placement is unspecified by the header. Exercise the pinned CPU comparator.
        mode = "bits"
    src = _matrix(shape, make_type(depth, cn), rng, mode)
    pre = []
    if idx % 3 == 1:
        reduced = shape.copy()
        reduced[axis % dims] = 1
        pre = [_matrix(reduced, CV_32S, rng, "boundary")]
    elif idx % 3 == 2:
        pre = [make_mat(2, 2, CV_8U, rng)]
    return params, [src], pre
