"""Byte-preserving axis transforms for the pinned OpenCV CPU implementation."""

from itertools import permutations

from diff_test import CV_8U, CV_32F, MatSpec, elem_size, make_type, no_array_spec


def _dense(shape, typ, rng, pad=0, roi=False):
    steps = []
    length = elem_size(typ)
    for n in reversed(shape):
        steps.insert(0, length)
        length *= n
    if len(shape) == 2 and length:
        steps[0] += pad
        length += (shape[0] - 1) * pad
    return MatSpec(shape[0], shape[1], typ, rng.randbytes(length),
                   ndims=len(shape), sizes=shape, steps=steps, roi_parent=int(roi))


def _upstream(transpose):
    # test_arithm.cpp TransposeND.basic and FlipND.basic use all these
    # parameter combinations. Arbitrary bytes also cover NaN payloads.
    for shape in ((2, 3, 4), (5, 10)):
        axes = range(len(shape))
        for typ in (CV_8U, CV_32F):
            if transpose:
                for order in permutations(axes):
                    yield shape, typ, ("i64vec", order)
            else:
                for axis in range(-len(shape), len(shape)):
                    yield shape, typ, ("i64", axis)


_BASIC = {op: list(_upstream(op == "core.transposeND")) for op in ("core.transposeND", "core.flipND")}


def gen_case(op, spec, rng, idx):
    if op == "core.flip" and idx >= 500:
        # Force both sides of the vector boundary, including pixel widths
        # that do not divide the 16-byte window and widths larger than it.
        widths = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32)
        typ = make_type(CV_8U, widths[idx % len(widths)])
        if idx % 4 == 0:
            typ = rng.choice((CV_32F, make_type(5, 3), make_type(6, 3), make_type(2, 3)))
        rows = rng.choice((1, 2, 3, 9, 15))
        cols = rng.choice((1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257))
        if idx in (888, 889):
            rows, cols, typ = 511, 1025, make_type(CV_8U, 3)
        src = _dense((rows, cols), typ, rng, pad=rng.choice((0, 8, 24)), roi=idx % 2)
        dst = _dense((rows, cols), typ, rng, pad=rng.choice((0, 16, 32)), roi=idx % 3 == 0)
        return [("i64", rng.choice((-2, -1, 0, 1, 3)))], [src], [dst]
    if op == "core.transpose" and idx >= 500:
        # Keep the original general cases, then probe every dispatch-table
        # width, all partial tiles, arbitrary float bits and preallocated strides.
        if idx < 533:
            typ = make_type(CV_8U, idx - 499)
        else:
            typ = rng.choice([CV_8U, CV_32F, make_type(CV_8U, 4), make_type(2, 2)])
        if idx % 19 == 0:
            return [], [_dense((5, 3, 2), typ, rng)], []
        side = (1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 129)
        rows, cols = rng.choice(side), rng.choice(side)
        if idx in (700, 701):
            rows, cols = 511, 1025
            typ = CV_8U if idx == 700 else CV_32F
        src = _dense((rows, cols), typ, rng, pad=rng.choice([0, 8, 20]))
        dst = _dense((cols, rows), typ, rng, pad=rng.choice([0, 12, 24]))
        return [], [src], [dst]
    if op not in _BASIC:
        return None
    if idx < len(_BASIC[op]):
        shape, typ, param = _BASIC[op][idx]
        return [param], [_dense(shape, typ, rng)], []

    transpose = op == "core.transposeND"
    mode = idx % 29
    depth = rng.randrange(8)
    channels = 1 if transpose and mode != 6 else rng.choice([2, 3, 4, 5, 8])
    if not transpose and idx % 3 == 0:
        channels = 1
    typ = make_type(depth, channels)
    shape = rng.choice([(2, 5, 7), (3, 1, 2, 8), (4, 3, 2, 1, 5), (1, 5, 1),
                        (2, 3, 4, 5, 6), (2, 2, 1, 3, 1, 2, 3), (9, 11), (1, 37)])
    pad = 0
    if mode in (0, 1, 2, 3, 4):
        shape = rng.choice([(3, 17), (7, 11), (1, 9), (15, 1)])
        if mode in (0, 1):
            pad = elem_size(typ) * rng.randint(1, 7)
    elif mode == 5:
        shape = rng.choice([(0, 5), (3, 0), (0, 0)])
    elif mode == 7:
        shape = (2, 3) + (1,) * 29 + (4,)
    elif mode == 8:
        shape = (13, 17, 65)
    elif mode == 9:
        return [("i64vec", []) if transpose else ("i64", 0)], [no_array_spec()], []
    elif mode == 10:
        shape = (0, 3, 4)
    n = len(shape)
    src = _dense(shape, typ, rng, pad=pad, roi=bool(pad and rng.randrange(2)))
    pre = []
    if transpose:
        order = list(range(n))
        rng.shuffle(order)
        if mode in (2, 10, 11):
            order = list(range(n))
        elif mode == 3:
            order = [1, 0]
        elif mode == 12:
            order = order[:-1]
        elif mode == 13:
            order[-1] = order[0]
        elif mode == 14:
            order[-1] = -1
        elif mode == 15:
            order[0] = n
        elif mode == 16:
            order.append(0)
        elif mode == 17:
            order = [1, 0, *range(2, n)]
        elif mode == 18:
            order = list(reversed(range(n)))
        if len(order) == n and sorted(order) == list(range(n)) and all(shape):
            if mode in (2, 3):
                pre = [_dense([shape[i] for i in order], typ, rng, pad=3 * elem_size(typ))]
            elif rng.randrange(3) == 0:
                pre = [_dense([shape[i] for i in order], typ, rng)]
        return [("i64vec", order)], [src], pre

    axis = rng.randrange(-n, n)
    if mode == 10:
        axis = 0
    elif mode == 11:
        axis = -n - 1
    elif mode == 12:
        axis = n
    elif mode == 13:
        axis = rng.choice([-2147483648, 2147483647])
    elif mode == 14:
        axis = -n
    elif mode == 15:
        axis = n - 1
    if mode in (2, 3):
        # On axis zero flipNDImpl swaps the entire stride. On padded outputs
        # the last stride reaches beyond the allocation, so only give that
        # case a padded source. Reuse padded outputs safely on axis one.
        axis = rng.choice([-1, 1])
        pre = [_dense(shape, typ, rng, pad=3 * elem_size(typ))]
    elif all(shape) and rng.randrange(3) == 0:
        pre = [_dense(shape, typ, rng)]
    return [("i64", axis)], [src], pre
