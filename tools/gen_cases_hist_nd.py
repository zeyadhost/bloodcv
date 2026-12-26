"""Dense, uniform histograms for OpenCV's vector-of-images overloads."""

import math
import struct

from diff_test import (
    CV_8U,
    CV_16S,
    CV_16U,
    CV_32F,
    MatSpec,
    elem_size,
    make_mat,
    make_type,
    no_array_spec,
)


def _hist(shape, rng, pad=0, zero=False):
    # Half-integer counts exercise cvRound when reusing an accumulator.
    count = math.prod(shape)
    values = [0] * count if zero else [rng.randrange(129) / 2 for _ in range(count)]
    data = struct.pack(f"<{count}f", *values)
    stride = 4
    steps = []
    for size in reversed(shape):
        steps.insert(0, stride)
        stride *= size
    if pad:
        row = steps[0]
        gap = struct.pack("<f", 10000.0) * pad
        data = gap.join(data[i : i + row] for i in range(0, len(data), row))
        steps[0] += len(gap)
    return MatSpec(
        shape[0],
        shape[1],
        CV_32F,
        data,
        ndims=len(shape),
        sizes=shape,
        steps=steps,
        roi_parent=int(bool(pad)),
    )


def _padded_hist(shape, rng, idx):
    # Padding markers must never contribute to a score or be projected.
    # Exercise explicit gaps and implicit outer strides derived from them.
    h = _hist(shape, rng)
    row = 4 * shape[-1]
    step = row + 4 * (1 + idx % 5)
    chunk = struct.pack("<f", 10000.0)
    data = bytearray()
    for offset in range(0, len(h.data), row):
        if offset:
            data += chunk * ((step - row) // 4)
        data += h.data[offset:offset + row]
    h.data = bytes(data)
    h.steps[-2] = step
    for axis in range(len(shape) - 3, -1, -1):
        h.steps[axis] = h.steps[axis + 1] * shape[axis + 1]
    if idx % 2:
        h.steps[:-2] = [0] * (len(shape) - 2)
    return h


def _compare(rng, idx):
    # Hit all six methods at each rank before introducing errors.
    method = idx % 6
    dims = 2 + idx // 6 % 4
    shape = [rng.randint(2, 5) for _ in range(dims)]
    if dims == 2:
        shape[1] = rng.choice((3, 7, 16, 19))
    a = _hist(shape, rng, pad=3 if dims == 2 else 0, zero=idx % 13 == 12)
    other = shape.copy()
    if idx >= 24 and idx % 7 == 3:
        if idx % 2:
            other[-1] += 1
        else:
            method = 6
    if shape == other and idx % 11 == 10:
        b = a
    else:
        b = _hist(
            other, rng, pad=1 if dims == 2 and idx % 2 else 0, zero=idx % 17 == 16
        )
    return [("i64", method)], [a, b], []


_DEPTHS = (CV_8U, CV_16U, CV_32F)
_RANGES = {
    CV_8U: ((0, 256), (1, 255), (0, 128), (32, 224)),
    CV_16U: ((0, 65536), (1, 65535), (0, 32768), (256, 65536)),
    CV_32F: ((-50, 50), (-2.5, 2.5), (-32, 48), (-1, 1)),
}
_ERRORS = (
    "negative",
    "overflow",
    "few_channels",
    "few_ranges",
    "empty_interval",
    "size",
    "depth",
    "unsupported",
    "implicit",
)


def gen_case(op, spec, rng, idx):
    if op == "imgproc.compareHistND":
        if idx >= 1000:
            shape = [rng.randint(2, 5) for _ in range(3 + idx % 3)]
            a = _padded_hist(shape, rng, idx)
            b = a if idx % 7 == 0 else _padded_hist(shape, rng, idx + 1)
            return [("i64", idx % 6)], [a, b], []
        return _compare(rng, idx)
    if op not in ("imgproc.calcHistND", "imgproc.calcBackProjectND"):
        return None

    project = op == "imgproc.calcBackProjectND"
    errors = _ERRORS if project else _ERRORS + ("mask_size", "mask_type")
    fault = errors[(idx - 9) // 5 % len(errors)] if idx >= 9 and idx % 5 == 4 else None
    dims = 3 + idx % 3
    shape = [rng.randint(2, 5) for _ in range(dims)]
    depth = _DEPTHS[idx // 3 % 3]
    rows, cols = rng.choice(((1, 1), (1, 17), (11, 1), (3, 5), (9, 13), (17, 32)))
    mode = rng.choice(("random", "boundary"))
    ranges = []
    for _ in shape:
        ranges.extend(
            rng.choice(_RANGES[depth][:2] if rng.randrange(2) else _RANGES[depth])
        )

    # Channels are numbered across the concatenation of images. For size
    # and depth errors ensure that the mismatched image is actually read.
    layout = idx % 4
    if fault or layout == 0:
        widths = [2, dims - 1]
        channels = [dims, *range(dims - 1)]
    elif layout == 1:
        widths = [dims]
        channels = rng.sample(range(dims), dims)
    elif layout == 2:
        widths = [1] * dims
        channels = []
    else:
        widths = [1, 2, 1]
        channels = [3, 0, 3] + [rng.randrange(4) for _ in range(dims - 3)]
    if fault == "negative":
        channels[-1] = -1
    elif fault == "overflow":
        channels[-1] = sum(widths)
    elif fault == "few_channels":
        channels.pop()
    elif fault == "implicit":
        channels = []
    elif fault == "few_ranges":
        ranges.pop()
    elif fault == "empty_interval":
        ranges[-1] = ranges[-2]
    elif fault == "unsupported":
        depth = CV_16S

    images = []
    for i, width in enumerate(widths):
        d = CV_16S if fault == "depth" and i == 1 else depth
        n = rows + 1 if fault == "size" and i == 1 else rows
        pad = rng.choice((0, 0, 3, 7)) * elem_size(d)
        images.append(
            make_mat(
                n,
                cols,
                make_type(d, width),
                rng,
                pad=pad,
                roi_parent=rng.randrange(2),
                mode=mode,
            )
        )

    if project:
        scale = rng.choice((-1.0, 0.0, 0.5, 1.0, 1.5, 8.0, 2048.0))
        params = [("i64vec", channels), ("f64vec", ranges), ("f64", scale)]
        histogram = _padded_hist(shape, rng, idx) if idx >= 1000 else _hist(shape, rng)
        return params, [histogram, *images], []

    mask = no_array_spec()
    if fault in ("mask_size", "mask_type") or idx % 7 in (1, 3, 4, 5):
        mask_type = CV_16U if fault == "mask_type" else CV_8U
        mask = make_mat(
            rows + int(fault == "mask_size"),
            cols,
            mask_type,
            rng,
            pad=rng.choice((0, 8)),
            mode="boundary",
        )
    accumulate = rng.randrange(2)
    pre = [_hist(shape, rng)] if idx % 5 in (0, 2, 3) else []
    params = [
        ("i64vec", channels),
        ("i64vec", shape),
        ("f64vec", ranges),
        ("i64", accumulate),
    ]
    return params, [mask, *images], pre
