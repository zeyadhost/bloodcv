"""Byte-preserving BroadcastTo and completeSymm, including native assertions."""

import struct

from diff_test import CV_8U, CV_32F, CV_32S, MatSpec, elem_size, make_type


def _matrix(rng, dims, typ, pad=0, roi=False):
    stride = elem_size(typ)
    steps = []
    for size in reversed(dims):
        steps.insert(0, stride)
        stride *= size
    if len(dims) == 2:
        steps[0] += pad
        stride += max(0, dims[0] - 1) * pad
    # Random bytes also exercise signed zero, nonfinite values and NaN payloads.
    return MatSpec(dims[0], dims[1], typ, rng.randbytes(stride), roi_parent=int(roi),
                   ndims=len(dims), sizes=dims, steps=steps)


def _shape(dims, column):
    row, col = (len(dims), 1) if column else (1, len(dims))
    return MatSpec(row, col, CV_32S, struct.pack(f"<{len(dims)}i", *dims))


def _broadcast(rng, idx):
    # Generate only positive expanded dimensions. In the native zero-extent
    # fallback, total / ptr_shape[i] is undefined for ptr_shape[i] == 0.
    depth = idx % 8
    mode = idx % 29
    rank = rng.randint(2, 5)
    src = [rng.choice([1, 1, 2, 3, 4]) for _ in range(rank)]
    target = [rng.choice([1, 2, 3]) for _ in range(rng.randrange(3))]
    target += [rng.randint(1, 5) if n == 1 else n for n in src]
    src_pad = 0
    pre = []
    if mode == 0:
        src, target = [2, 1], [4, 2, 3]
    elif mode == 1:
        src, target = [2, 3, 4], [2, 1, 2, 3, 4]
    elif mode == 2:
        src, target = [2, 1], [1, 1, 2, 1]
    elif mode == 3:
        target = src[:]
    elif mode == 4:
        src, target = [2, 3], [2, 4]
    elif mode == 5:
        target = src[1:]
    elif mode == 6:
        depth = make_type(depth, rng.randint(2, 4))
    elif mode == 7:
        src, target = [1, 2], [-1, 2]
    elif mode == 8:
        src, target, src_pad = [2, 1], [2, 7], elem_size(depth) * 3
    elif mode == 9:
        src, target = [1, 1], [3, 1]  # CV_Assert(dst_dp == 1)
    elif mode in (10, 11):
        src, target = [1, 7], [3, 7]
        pre = [_matrix(rng, target, depth, 4 * elem_size(depth) if mode == 11 else 0)]
    elif mode == 12:
        src, target = [3, 2], [1] * 31 + [3, 2]
    elif mode == 13:
        src, target = [1, 1], [1] * 30 + [3, 4]
    elif mode == 14:
        pre = [_matrix(rng, [5, 9], CV_8U)]
    elif mode == 15:
        src, target = [3, 1], [2, 3, 17]
        pre = [_matrix(rng, target, depth)]
    elif mode == 16:
        src, target = [1, 1], [2, 3, 4, 5, 2, 7]
    elif mode == 17:
        src, target = [3, 5, 1, 1], [3, 5, 2, 8]
    elif mode == 18:
        src, target = [1, 1, 2, 1], [3, 2, 2, 6]
    elif mode == 19:
        src, target = [2, 1], [2, 31]
    elif mode == 20:
        src, target = [1, 1], [1, 4097]
    elif mode == 21:
        src, target = [1, 3], [1, 3]
        src_pad = 2 * elem_size(depth)
    elif mode == 22:
        src, target = [3, 1], [2, 2, 3, 7]
    a = _matrix(rng, src, depth, src_pad, len(src) == 2 and rng.randrange(2))
    shape = _shape(target, rng.randrange(2))
    if mode == 23:
        shape.typ = CV_32F
    elif mode == 24:
        shape = _matrix(rng, [1, rank], make_type(CV_32S, 2))
    return [], [a, shape], pre


def gen_case(op, spec, rng, idx):
    if op == "core.broadcast":
        return _broadcast(rng, idx)
    if op == "core.completeSymm":
        n = rng.choice([1, 2, 3, 4, 7, 16, 31, 32, 33])
        depth = idx % 8
        typ = make_type(depth, rng.choice([1, 2, 3, 4, 5, 9]))
        pad = elem_size(depth) * rng.choice([0, 0, 3, 11])
        rows = [n, n]
        if idx % 13 == 1:
            rows = [n + 1, n]
        elif idx % 13 == 2:
            rows = [2, n, n]
        elif idx % 13 == 3:
            rows, pad = [0, 0], 0
        roi = len(rows) == 2 and rows[0] > 0 and rng.randrange(2)
        m = _matrix(rng, rows, typ, pad, roi)
        params = [] if idx % 3 == 0 else [("i64", idx % 3 - 1)]
        return params, [], [m]
    return None
