"""Single-array and two-plane 4:2:0 and packed 4:2:2 cases for OpenCV 4.14 cvtColor."""

from diff_test import CV_8U, CV_16U, CV_32F, MatSpec, elem_size, make_mat, make_type

# imgproc.hpp leaves 109, 110, 113 and 114 (VYUY) unassigned.
_CODES = (
    *range(90, 109),
    111,
    112,
    *range(115, 125),
    *range(127, 135),
    *range(143, 155),
)
_GRAY = (106, 123, 124)
_ALPHA = (
    *range(94, 98),
    *range(102, 106),
    111,
    112,
    *range(119, 123),
    129,
    130,
    133,
    134,
    145,
    146,
    *range(151, 155),
)
_WIDTHS = (
    2,
    6,
    8,
    10,
    14,
    16,
    18,
    30,
    32,
    34,
    62,
    64,
    66,
    126,
    128,
    130,
    254,
    256,
    258,
)
_BOUNDARY = (
    0,
    1,
    15,
    16,
    17,
    126,
    127,
    128,
    129,
    130,
    234,
    235,
    236,
    239,
    240,
    241,
    254,
    255,
)


def _image(rows, cols, cn, pad, rng, boundary=False):
    # For planar 420, chroma half-rows share a physical row. Padding is
    # present only between full-width rows, even where the U/V planes meet.
    row = cols * cn
    span = rows * row + (rows - 1) * pad
    data = bytes(rng.choices(_BOUNDARY, k=span)) if boundary else rng.randbytes(span)
    return MatSpec(
        rows,
        cols,
        make_type(CV_8U, cn),
        data,
        step0=row + pad,
        roi_parent=int(bool(pad)),
    )


def _two_plane(rng, idx):
    # Each of the eight NV codes sees every hint and independent Y / UV steps.
    code = 90 + idx % 8
    hint = idx // 8 % 3
    rows = rng.choice((2, 4, 6, 8, 14, 24))
    cols = rng.choice(_WIDTHS)
    if idx in (9, 20):
        rows, cols = 240, 320
    uv_rows, uv_cols = rows // 2, cols // 2
    depth = CV_8U
    if idx >= 24 and idx % 5 == 4:
        fault = idx // 5 % 5
        if fault == 0:
            code = rng.choice((-1, 0, 89, 98, 106, 123, 155))
        elif fault == 1:
            rows += 1
        elif fault == 2:
            uv_cols += 1
        elif fault == 3:
            depth = rng.choice((CV_16U, CV_32F))
        else:
            uv_rows += 1
    yp, up = rng.choice(((0, 0), (7, 7), (12, 4), (8, 16), (0, 5), (5, 0)))
    y = (_image(rows, cols, 1, yp, rng, idx % 4 == 0) if depth == CV_8U else
         make_mat(rows, cols, depth, rng))
    uv = _image(uv_rows, uv_cols, 2, up, rng, idx % 3 == 0)
    pre = []
    if idx % 3 == 1:
        pre = [_image(rows, cols, 4 if code >= 94 else 3, 11, rng)]
    params = [("i64", code), ("i64", hint)]
    if idx % 37 == 0:
        params.pop()
    return params, [y, uv], pre


def gen_case(op, spec, rng, idx):
    if op == "imgproc.cvtColorTwoPlane":
        return _two_plane(rng, idx)
    if op != "imgproc.cvtColor" or idx < 1500:
        return None
    n = idx - 1500
    cycle, slot = divmod(n, len(_CODES))
    code = _CODES[slot]
    encode = code >= 127
    planar = code <= 106 or 127 <= code <= 134
    gray = code in _GRAY
    packed_cn = 1 if planar else 2
    color_cn = 4 if code in _ALPHA else 3

    # Every code first runs with its nominal format, then with the other
    # RGB(A) width, non-contiguous input and a reusable strided destination.
    if cycle % 2:
        color_cn = 7 - color_cn
    scn = color_cn if encode else packed_cn
    dcn = packed_cn if encode else (1 if gray else color_cn)
    if cycle == 0:
        dst_cn = 0
    elif encode or gray:
        dst_cn = rng.choice((-1, 1, 2, 3, 4, 5))
    else:
        dst_cn = color_cn if cycle % 2 else rng.choice((-1, 0, color_cn))

    cols = _WIDTHS[n % len(_WIDTHS)]
    height = (
        rng.choice((2, 4, 6, 8, 10, 14, 18)) if planar else rng.choice((1, 2, 3, 7, 13))
    )
    if cycle == 1 and planar:
        height = 6  # I420/YV12 plane transition in the middle of a row
    if cycle == 2 and code in (90, 99, 108, 127, 152):
        height, cols = 240, 320  # upstream parallel-for threshold
    if code in (123, 124) and cycle % 2:
        cols -= 1  # extractChannel accepts odd widths for packed gray
    rows = height * 3 // 2 if planar and not encode else height
    out_rows = height * 3 // 2 if planar and encode else height

    depth = CV_8U
    if cycle >= 2 and n % 5 == 4:
        fault = (n // 5) % 7
        if fault == 0:
            rows = 0
        elif fault == 1:
            depth = rng.choice((CV_16U, CV_32F))
        elif fault == 2:
            scn = rng.choice((1, 2, 5)) if encode else 3
        elif fault == 3 and not (encode or gray):
            dst_cn = rng.choice((1, 2, 5))
        elif fault == 4 and planar:
            rows += 1
        elif fault == 5:
            cols = 0
        elif code in (123, 124):
            scn = 1
        else:
            cols |= 1
        src = make_mat(rows, cols, make_type(depth, scn), rng, pad=elem_size(depth))
        return [("i64", code), ("i64", dst_cn)], [src], []

    pad = rng.choice((1, 7, 16)) if cycle % 2 else rng.choice((0, 0, 3, 12))
    src = _image(rows, cols, scn, pad, rng, boundary=cycle % 3 == 0)
    pre = []
    if cycle % 2:
        pre = [_image(out_rows, cols, dcn, rng.choice((3, 11, 24)), rng)]
    elif cycle and rng.randrange(4) == 0:
        pre = [_image(3, 5, 1, 0, rng)]  # force reallocation
    return [("i64", code), ("i64", dst_cn)], [src], pre
