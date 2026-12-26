"""SVBackSubst with thin/full factors, vector/diagonal W and optional RHS."""

import struct

from diff_test import (
    CV_8U, CV_32F, CV_64F, elem_size, empty_mat_spec, make_mat,
    make_type, no_array_spec,
)
from gen_cases_core2 import _pad_for


def _matrix(rows, cols, typ, rng):
    return make_mat(rows, cols, typ, rng, pad=_pad_for(typ, rng),
                    roi_parent=rng.randrange(2), mode=rng.choice(["random", "boundary"]))


def _orthogonal(rows, cols, typ, rng):
    # Truncate a Householder reflector to obtain orthonormal rows or
    # columns without using either implementation to manufacture inputs.
    mat = _matrix(rows, cols, typ, rng)
    data = bytearray(mat.data)
    v = [rng.uniform(.25, 2.) for _ in range(max(rows, cols))]
    scale = 2. / sum(x * x for x in v)
    for r in range(rows):
        for c in range(cols):
            value = float(r == c) - scale * v[r] * v[c]
            struct.pack_into("<f" if typ == CV_32F else "<d", data,
                             r * mat.step0 + c * elem_size(typ), value)
    mat.data = bytes(data)
    return mat


def _weights(k, ucols, vtrows, typ, rng, mode):
    rows, cols = rng.choice([(1, k), (k, 1), (ucols, vtrows)])
    mat = _matrix(rows, cols, typ, rng)
    if typ not in (CV_32F, CV_64F):
        return mat
    # Nonzero off-diagonal entries and row padding catch wrong wstep handling.
    data = bytearray(mat.data)
    stride = (mat.step0 if rows > 1 else 0) + (elem_size(typ) if cols > 1 else 0)
    values = sorted((rng.uniform(0.125, 12) for _ in range(k)), reverse=True)
    if mode == 0:
        values = [0.] * k
    elif mode == 1:
        values[-1] = 0.
    elif mode == 2:
        values[-1] = 1e-18
    elif mode == 3:
        values[-1] = 1e-12
    elif mode == 4:
        values = [-x for x in values]
    for i, value in enumerate(values):
        struct.pack_into("<f" if typ == CV_32F else "<d", data, i * stride, value)
    mat.data = bytes(data)
    return mat


def gen_case(op, spec, rng, idx):
    if op != "core.SVBackSubst":
        return None
    m, n = rng.choice([(1, 1), (1, 5), (4, 1), (2, 2), (3, 7), (6, 3), (5, 5),
                       (11, 9), (8, 13), (17, 23)])
    k = min(m, n)
    ucols, vtrows = rng.choice([(k, k), (m, n), (k + 1, k + 2)])
    issue = idx % 32
    typ = rng.choice([CV_32F, CV_64F])
    if issue == 0:
        typ = rng.choice([CV_8U, make_type(CV_32F, 2)])
    w = _weights(k, ucols, vtrows, typ, rng, idx % 11)
    factor = _orthogonal if issue >= 8 and ucols <= m and vtrows <= n else _matrix
    u = factor(m, ucols, typ, rng)
    vt = factor(vtrows, n, typ, rng)
    nb = rng.choice([1, 1, 2, 4, 7, 16, 100])
    rhs = [_matrix(m, nb, typ, rng)]
    if issue == 1:
        u = _matrix(m, k - 1, typ, rng)
    elif issue == 2:
        vt = _matrix(k - 1, n, typ, rng)
    elif issue == 3:
        w = _matrix(k + 5, k + 5, typ, rng)
    elif issue == 4:
        w = empty_mat_spec()
    elif issue == 5:
        u = _matrix(m, ucols, CV_8U, rng)
    elif issue == 6:
        rhs = [_matrix(m + 1, nb, typ, rng)]
    elif issue == 7:
        rhs = [_matrix(m, nb, CV_8U, rng)]
    elif rng.randrange(3) == 0:
        rhs = rng.choice([[], [empty_mat_spec()], [no_array_spec()]])
        nb = m
    pre = []
    if rng.randrange(2):
        pre = [_matrix(n, nb, typ, rng)]
    elif rng.randrange(2):
        pre = [_matrix(2, 3, CV_8U, rng)]
    return [], [w, u, vt] + rhs, pre
