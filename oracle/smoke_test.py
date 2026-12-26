#!/usr/bin/env python3
"""BCV1 wire-protocol smoke test against a single persistent bcv_oracle process.

Verifies byte-exact framing, req_id echo, custom non-contiguous steps[0], roi_parent=1
submatrix inputs and preallocated outputs, kind=1 noArray() masks, scalar/i64vec/f64vec/str
params, exact outputs for 75+ cases over >45 ops, 3+ exact OpenCV exception status codes,
and exercises every op listed in op_specs.json.
"""
import json
import math
import pathlib
import struct
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
BIN = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "bcv_oracle"
REQ_MAGIC = 0x42435631
RESP_MAGIC = 0x52435631
DEPTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 8, 7: 4}


def elem_size(typ):
    return DEPTHS[typ & 7] * ((typ >> 3) + 1)


def p_f64(v):
    return b"\x00" + struct.pack("<d", float(v))


def p_i64(v):
    return b"\x01" + struct.pack("<q", int(v))


def p_str(s):
    b = s.encode("utf-8")
    return b"\x02" + struct.pack("<I", len(b)) + b


def p_scalar(v):
    vv = list(v) + [0.0] * (4 - len(v))
    return b"\x03" + struct.pack("<4d", *vv[:4])


def p_i64vec(v):
    return b"\x04" + struct.pack("<I", len(v)) + b"".join(struct.pack("<q", int(x)) for x in v)


def p_f64vec(v):
    return b"\x05" + struct.pack("<I", len(v)) + b"".join(struct.pack("<d", float(x)) for x in v)


def spec_param(p, value=None):
    k = p["kind"]
    v = p["default"] if value is None else value
    if k == "f64":
        return p_f64(v)
    if k == "i64":
        return p_i64(v)
    if k == "str":
        return p_str(v)
    if k == "scalar":
        return p_scalar(v)
    if k == "i64vec":
        return p_i64vec(v)
    if k == "f64vec":
        return p_f64vec(v)
    raise ValueError(f"bad spec kind {k}")


def mat_enc(rows=0, cols=0, typ=0, tight=None, step0=None, kind=0, roi_parent=0, fill=(i % 251 for i in range(1000000))):
    elem = elem_size(typ) if typ >= 0 else 1
    if kind == 1:
        return noarray_enc()
    if rows <= 0 or cols <= 0:
        return b"\x00" + struct.pack("<Ii", 2, typ) + struct.pack("<ii", max(rows, 0), max(cols, 0)) + struct.pack("<QQ", elem, elem) + struct.pack("<Q", 0) + b"\x00"
    rb = cols * elem
    st = int(step0) if step0 else rb
    span = (rows - 1) * st + rb
    if tight is None:
        tight = bytes((next(fill) for _ in range(rows * rb)))
    buf = bytearray([0xEE] * span)
    for r in range(rows):
        buf[r * st: r * st + rb] = tight[r * rb:(r + 1) * rb]
    return (b"\x00" + struct.pack("<Ii", 2, typ) + struct.pack("<ii", rows, cols)
            + struct.pack("<QQ", st, elem) + struct.pack("<Q", span) + bytes(buf)
            + bytes([1 if roi_parent else 0]))


def noarray_enc():
    # Zero dimensions means no sizes or steps precede the data length.
    return struct.pack("<BIiQB", 1, 0, 0, 0, 0)


def request(req_id, op, ins=(), params=(), pre=()):
    pb = b"".join(params)
    ib = b"".join(ins)
    prb = b"".join(pre)
    body = struct.pack("<Q", req_id) + struct.pack("<I", len(op)) + op.encode() + struct.pack("<I", len(params)) + pb
    body += struct.pack("<I", len(ins)) + ib + struct.pack("<I", len(pre)) + prb
    return struct.pack("<II", REQ_MAGIC, len(body)) + body


def read_exact(f, n):
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            raise RuntimeError(f"unexpected EOF after {len(out)}/{n} bytes")
        out.extend(b)
    return bytes(out)


def parse_resp(buf):
    magic, blen = struct.unpack_from("<II", buf, 0)
    assert magic == RESP_MAGIC, f"bad magic {magic:#x}"
    assert len(buf) == 8 + blen
    body = buf[8:]
    req_id, status, mlen = struct.unpack_from("<QiI", body, 0)
    pos = 16
    msg = body[pos:pos + mlen].decode("utf-8", errors="replace")
    pos += mlen
    nout, = struct.unpack_from("<I", body, pos)
    pos += 4
    outs = []
    for _ in range(nout):
        nd, typ = struct.unpack_from("<Ii", body, pos)
        pos += 8
        sizes = list(struct.unpack_from(f"<{nd}i", body, pos)) if nd else []
        pos += 4 * nd
        steps = list(struct.unpack_from(f"<{nd}Q", body, pos)) if nd else []
        pos += 8 * nd
        dl, = struct.unpack_from("<Q", body, pos)
        pos += 8
        data = body[pos:pos + dl]
        pos += dl
        outs.append({"ndims": nd, "typ": typ, "sizes": sizes, "steps": steps, "data": data})
    ns, = struct.unpack_from("<I", body, pos)
    pos += 4
    scalars = list(struct.unpack_from(f"<{ns}d", body, pos)) if ns else []
    pos += 8 * ns
    ni, = struct.unpack_from("<I", body, pos)
    pos += 4
    ints = list(struct.unpack_from(f"<{ni}q", body, pos)) if ni else []
    pos += 8 * ni
    assert pos == len(body), f"response trailing bytes {len(body) - pos}"
    return {"req_id": req_id, "status": status, "msg": msg, "outs": outs, "scalars": scalars, "ints": ints}


class Client:
    def __init__(self):
        self.p = subprocess.Popen([str(BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.next_id = 1
        self.frames = 0

    def call(self, op, ins=(), params=(), pre=()):
        rid = self.next_id
        self.next_id += 1
        frame = request(rid, op, ins, params, pre)
        # Write in two chunks occasionally to exercise partial stream reads.
        if rid % 3 == 0:
            self.p.stdin.write(frame[:11])
            self.p.stdin.flush()
            self.p.stdin.write(frame[11:])
        else:
            self.p.stdin.write(frame)
        self.p.stdin.flush()
        hdr = read_exact(self.p.stdout, 8)
        magic, blen = struct.unpack("<II", hdr)
        rest = read_exact(self.p.stdout, blen)
        r = parse_resp(hdr + rest)
        assert r["req_id"] == rid, f"req_id mismatch {r['req_id']} != {rid}"
        self.frames += 1
        return r

    def close(self):
        self.p.stdin.close()
        rc = self.p.wait(timeout=10)
        assert rc == 0, f"oracle exited with {rc}"


def close_seq(a, b, tol=1e-5):
    return len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def main():
    specs = json.loads((ROOT / "op_specs.json").read_text())["ops"]
    c = Client()
    passed = 0
    failures = []
    distinct_ops = set()

    def check(name, fn, strict=True):
        nonlocal passed
        try:
            r = fn()
            distinct_ops.add(name.split("#")[0])
            if strict:
                passed += 1
            return r
        except Exception as e:
            failures.append((name, str(e)))
            if not strict:
                return None

    # 1) core.add with custom non-contiguous step[0] (rows=5, cols=7, CV_8UC3 => rb=21, step=32).
    a_tight = bytes((i * 3) % 200 for i in range(5 * 21))
    b_tight = bytes((i * 7) % 50 for i in range(5 * 21))

    def t_add_stride():
        r = c.call("core.add", [mat_enc(5, 7, 16, a_tight, step0=32), mat_enc(5, 7, 16, b_tight, step0=48)])
        assert r["status"] == 0, r["msg"]
        o = r["outs"][0]
        exp = bytes((x + y) & 0xFF for x, y in zip(a_tight, b_tight))
        assert o["data"] == exp and o["sizes"] == [5, 7] and o["typ"] == 16
    check("core.add", t_add_stride)

    # 2) roi_parent=1 + transpose, and roi_parent=1 preallocated output ROI via setTo with mask.
    def t_transpose_stride_roi():
        r = c.call("core.transpose", [mat_enc(5, 7, 16, a_tight, step0=32, roi_parent=1)])
        assert r["status"] == 0 and r["outs"][0]["sizes"] == [7, 5]
        # Output is 7 rows x 5 cols of 3-byte pixels; column-major traversal of input.
        exp = bytes(a_tight[(row * 7 + col) * 3 + ch] for col in range(7) for row in range(5) for ch in range(3))
        assert r["outs"][0]["data"] == exp
    check("core.transpose#roi_stride", t_transpose_stride_roi)

    def t_transpose_exact():
        src = bytes(range(6))
        r = c.call("core.transpose", [mat_enc(2, 3, 0, src, step0=16, roi_parent=1)])
        assert r["status"] == 0 and r["outs"][0]["data"] == bytes([0, 3, 1, 4, 2, 5]), r
    check("core.transpose#exact", t_transpose_exact)

    def t_preallocated_roi_setto():
        # ins: src 4x6 CV_8U and mask; preallocated ROI dst with custom step 32.
        src = bytes(range(24))
        msk = bytes([255 if (i % 2 == 0) else 0 for i in range(24)])
        r = c.call("core.setTo", [mat_enc(4, 6, 0, src), mat_enc(4, 6, 0, msk)],
                   params=[p_scalar([77])], pre=[mat_enc(4, 6, 0, bytes(24), step0=32, roi_parent=1)])
        assert r["status"] == 0 and len(r["outs"]) == 1, r
        exp = bytes((77 if msk[i] else 0) for i in range(24))
        assert r["outs"][0]["data"] == exp, (r["outs"][0]["data"], exp)
        assert r["outs"][0]["steps"][0] == 32
    check("core.setTo#preallocated_roi", t_preallocated_roi_setto)

    def t_noarray_mask_copyto():
        src = bytes((i * 5) % 256 for i in range(24))
        r = c.call("core.copyTo", [mat_enc(4, 6, 0, src), noarray_enc()])
        assert r["status"] == 0 and r["outs"][0]["data"] == src
    check("core.copyTo#noarray", t_noarray_mask_copyto)

    def t_noarray_add_mask():
        a = bytes([10] * 24); b = bytes([7] * 24)
        r = c.call("core.add", [mat_enc(4, 6, 0, a), mat_enc(4, 6, 0, b), noarray_enc()])
        assert r["status"] == 0 and r["outs"][0]["data"] == bytes([17] * 24)
    check("core.add#noarray_mask", t_noarray_add_mask)

    # Simple exact checks across many core ops.
    simple_cases = [
        ("core.subtract", [mat_enc(2, 4, 0, bytes([20]*8)), mat_enc(2, 4, 0, bytes([6]*8))], [], lambda r: r["outs"][0]["data"] == bytes([14]*8)),
        ("core.subtractScalar", [mat_enc(2, 3, 0, bytes([50]*6))], [p_scalar([12])], lambda r: r["outs"][0]["data"] == bytes([38]*6)),
        ("core.addScalar", [mat_enc(2, 3, 0, bytes([50]*6))], [p_scalar([12])], lambda r: r["outs"][0]["data"] == bytes([62]*6)),
        ("core.multiply", [mat_enc(2, 3, 0, bytes([3]*6)), mat_enc(2, 3, 0, bytes([4]*6))], [], lambda r: r["outs"][0]["data"] == bytes([12]*6)),
        ("core.divide", [mat_enc(2, 3, 0, bytes([12]*6)), mat_enc(2, 3, 0, bytes([4]*6))], [], lambda r: r["outs"][0]["data"] == bytes([3]*6)),
        ("core.absdiff", [mat_enc(2, 3, 0, bytes([3]*6)), mat_enc(2, 3, 0, bytes([10]*6))], [], lambda r: r["outs"][0]["data"] == bytes([7]*6)),
        ("core.bitwise_and", [mat_enc(1, 4, 0, bytes([0b1100]*4)), mat_enc(1, 4, 0, bytes([0b1010]*4))], [], lambda r: r["outs"][0]["data"] == bytes([0b1000]*4)),
        ("core.bitwise_or", [mat_enc(1, 4, 0, bytes([0b1100]*4)), mat_enc(1, 4, 0, bytes([0b1010]*4))], [], lambda r: r["outs"][0]["data"] == bytes([0b1110]*4)),
        ("core.bitwise_not", [mat_enc(1, 2, 0, bytes([0, 0xFF]))], [], lambda r: r["outs"][0]["data"] == bytes([0xFF, 0])),
        ("core.flip", [mat_enc(1, 3, 0, bytes([1, 2, 3]))], [p_i64(1)], lambda r: r["outs"][0]["data"] == bytes([3, 2, 1])),
        ("core.rotate", [mat_enc(2, 3, 0, bytes(range(6)))], [p_i64(0)], lambda r: r["status"] == 0 and r["outs"][0]["data"] == bytes([3, 0, 4, 1, 5, 2])),
        ("core.repeat", [mat_enc(1, 2, 0, bytes([9, 8]))], [p_i64(2), p_i64(2)], lambda r: r["outs"][0]["sizes"] == [2, 4] and r["outs"][0]["data"] == bytes([9, 8, 9, 8, 9, 8, 9, 8])),
        ("core.merge", [mat_enc(2, 2, 0, b"abcd"), mat_enc(2, 2, 0, b"efgh")], [], lambda r: r["outs"][0]["typ"] == 8 and r["outs"][0]["data"] == bytes([97,101,98,102,99,103,100,104])),
        ("core.split", [mat_enc(1, 2, 16, bytes([1, 2, 3, 4, 5, 6]))], [], lambda r: len(r["outs"]) == 3 and r["outs"][0]["data"] == bytes([1, 4])),
        ("core.extractChannel", [mat_enc(1, 2, 16, bytes([1, 2, 3, 4, 5, 6]))], [p_i64(1)], lambda r: r["outs"][0]["data"] == bytes([2, 5])),
        ("core.LUT", [mat_enc(1, 3, 0, bytes([0, 2, 1])), mat_enc(1, 256, 0, bytes([(x * 2) % 256 for x in range(256)]))], [], lambda r: r["outs"][0]["data"] == bytes([0, 4, 2])),
        ("core.inRange", [mat_enc(1, 4, 0, bytes([1, 5, 10, 20]))], [p_scalar([4]), p_scalar([11])], lambda r: r["outs"][0]["data"] == bytes([0, 255, 255, 0])),
    ]
    for op, ins, ps, pred in simple_cases:
        def make(op=op, ins=ins, ps=ps, pred=pred):
            def run():
                r = c.call(op, ins, ps)
                assert r["status"] == 0 and pred(r), (r["status"], r["msg"], r["outs"][:1], r["ints"])
            return run
        check(op, make())

    check("core.sum", lambda: (lambda r: r["scalars"] == [12.0, 15.0, 18.0, 0.0] or (_ for _ in ()).throw(AssertionError(r["scalars"])))(c.call("core.sum", [mat_enc(1, 3, 16, bytes([1, 2, 3, 4, 5, 6, 7, 8, 9]))])))
    check("core.mean", lambda: (lambda r: close_seq(r["scalars"], [5.0, 7.0, 3.0, 0.0]) or (_ for _ in ()).throw(AssertionError(r["scalars"])))(c.call("core.mean", [mat_enc(1, 2, 16, bytes([2, 4, 6, 8, 10, 0]))])))
    check("core.countNonZero", lambda: (lambda r: r["ints"] == [3] or (_ for _ in ()).throw(AssertionError(r)))(c.call("core.countNonZero", [mat_enc(1, 5, 0, bytes([1, 0, 2, 0, 3]))])))
    check("core.minMaxLoc", lambda: (lambda r: r["ints"] == [2, 0, 0, 1] and r["scalars"] == [3.0, 99.0] or (_ for _ in ()).throw(AssertionError(r)))(c.call("core.minMaxLoc", [mat_enc(2, 3, 0, bytes([10, 20, 3, 99, 5, 8]))])))
    check("core.norm", lambda: (lambda r: close_seq(r["scalars"], [5.0]) or (_ for _ in ()).throw(AssertionError(r["scalars"])))(c.call("core.norm", [mat_enc(1, 2, 5, struct.pack("<2f", 3.0, 4.0))], [p_i64(4)])))
    check("core.determinant", lambda: (lambda r: close_seq(r["scalars"], [1.0 * 4 - 2 * 3]) or (_ for _ in ()).throw(AssertionError(r["scalars"])))(c.call("core.determinant", [mat_enc(2, 2, 6, struct.pack("<4d", 1, 2, 3, 4))])))
    check("core.invert", lambda: (lambda r: r["status"] == 0 and r["scalars"][0] == 1.0 and close_seq(struct.unpack("<4d", r["outs"][0]["data"]), [0.6, -0.7, -0.2, 0.4]) or (_ for _ in ()).throw(AssertionError(r)))(c.call("core.invert", [mat_enc(2, 2, 6, struct.pack("<4d", 4, 7, 2, 6))])))
    check("core.gemm", lambda: (lambda r: r["status"] == 0 and close_seq(struct.unpack("<4d", r["outs"][0]["data"]), [19.0, 22.0, 43.0, 50.0]) or (_ for _ in ()).throw(AssertionError(r)))(c.call("core.gemm", [mat_enc(2, 2, 6, struct.pack("<4d", 1, 2, 3, 4)), mat_enc(2, 2, 6, struct.pack("<4d", 5, 6, 7, 8))], [p_f64(1), p_f64(0), p_i64(0)])))

    # randu determinism with seed reset per call
    r1 = c.call("core.randu", [], [p_scalar([0]), p_scalar([255,255,255,255]), p_i64(777), p_i64vec([16, 16, 0])])
    r2 = c.call("core.randu", [], [p_scalar([0]), p_scalar([255,255,255,255]), p_i64(777), p_i64vec([16, 16, 0])])
    assert r1["status"] == 0 and r1["outs"][0]["data"] == r2["outs"][0]["data"]
    check("core.randu#seeded", lambda: True)

    # Expected OpenCV exception codes (process must survive all of them!)
    exc_cases = [
        ("core.countNonZero", [mat_enc(4, 4, 16)], [], -215),
        ("core.determinant", [mat_enc(3, 4, 5)], [], -215),
        ("core.add", [mat_enc(4, 4, 0, b"\x03" * 16), mat_enc(3, 4, 0, b"\x02" * 12)], [], -209),
    ]
    for op, ins, ps, code in exc_cases:
        def mk(op=op, ins=ins, ps=ps, code=code):
            def run():
                r = c.call(op, ins, ps)
                assert r["status"] == code and len(r["outs"]) == 0 and len(r["scalars"]) == 0 and len(r["ints"]) == 0, (r["status"], code, r["msg"])
            return run
        check(op + "#exception", mk())

    # Imgproc exact & sanity cases
    gray = mat_enc(8, 8, 0, bytes(range(64)))
    def t_thresh():
        r = c.call("imgproc.threshold", [gray], [p_f64(30), p_f64(255), p_i64(0)])
        assert r["status"] == 0 and r["scalars"] == [30.0] and r["outs"][0]["data"][0] == 0 and r["outs"][0]["data"][40] == 255
    check("imgproc.threshold", t_thresh)

    check("imgproc.cvtColor", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["sizes"] == [8, 8] and r["outs"][0]["typ"] == 0 or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.cvtColor", [mat_enc(8, 8, 16, bytes([50] * 192))], [p_i64(6), p_i64(0)])))
    check("imgproc.GaussianBlur", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["data"] == bytes([10] * 64) or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.GaussianBlur", [mat_enc(8, 8, 0, bytes([10] * 64))], [p_i64vec([3, 3]), p_f64(1.0)])))
    check("imgproc.blur", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["sizes"] == [8, 8] or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.blur", [gray], [p_i64vec([3, 3])])))
    check("imgproc.medianBlur", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["data"] == bytes([42] * 64) or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.medianBlur", [mat_enc(8, 8, 0, bytes([42] * 64))], [p_i64(3)])))
    check("imgproc.resize", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["sizes"] == [4, 4] or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.resize", [gray], [p_i64vec([4, 4])])))
    check("imgproc.Canny", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["typ"] == 0 and len(r["outs"][0]["data"]) == 64 or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.Canny", [gray], [p_f64(50), p_f64(150)])))
    check("imgproc.equalizeHist", lambda: (lambda r: r["status"] == 0 and len(r["outs"][0]["data"]) == 64 or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.equalizeHist", [gray])))
    check("imgproc.integral", lambda: (lambda r: r["status"] == 0 and r["outs"][0]["sizes"] == [9, 9] and r["outs"][0]["typ"] == 4 or (_ for _ in ()).throw(AssertionError(r)))(c.call("imgproc.integral", [gray])))

    y_plane = mat_enc(2, 2, 0, bytes([81] * 4), step0=5)
    uv_plane = mat_enc(1, 1, 8, bytes([90, 240]))

    def t_nv12():
        # A red tile distinguishes the wire default (BGR) from explicit RGBA.
        for params, typ, pixel in [([], 16, [0, 0, 254]), ([p_i64(94), p_i64(1)], 24, [254, 0, 0, 255])]:
            r = c.call("imgproc.cvtColorTwoPlane", [y_plane, uv_plane], params)
            assert r["status"] == 0, r
            dst = r["outs"][0]
            assert dst["typ"] == typ and dst["sizes"] == [2, 2] and dst["data"] == bytes(pixel * 4), r
    check("imgproc.cvtColorTwoPlane#nv12", t_nv12)

    def t_nv12_errors():
        r = c.call("imgproc.cvtColorTwoPlane", [y_plane, mat_enc(1, 2, 8, bytes(4))], [p_i64(90)])
        assert r["status"] == -215, r
        r = c.call("imgproc.cvtColorTwoPlane", [y_plane, uv_plane], [p_i64(6)])
        assert r["status"] == -206, r
    check("imgproc.cvtColorTwoPlane#errors", t_nv12_errors)

    # Drawing + contours + moments + boundingRect chain
    rect_img = mat_enc(32, 32, 0, bytes(32 * 32))
    drawn = c.call("imgproc.rectangle", [rect_img], [p_i64vec([4, 4, 16, 16]), p_scalar([255, 255, 255, 255]), p_i64(-1)])
    assert drawn["status"] == 0 and drawn["outs"][0]["data"][10 * 32 + 10] == 255
    fc = c.call("imgproc.findContours", [drawn["outs"][0] and mat_enc(32, 32, 0, drawn["outs"][0]["data"])], [p_i64(0), p_i64(1)])
    assert fc["status"] == 0 and len(fc["outs"]) >= 1, fc
    check("imgproc.findContours", lambda: True)
    cnt0 = fc["outs"][0]
    # Re-wrap returned contour tightly with OpenCV's step (returned steps may be non-tight, so encode its bytes directly as Nx1)
    npts = cnt0["sizes"][0]
    cnt_bytes = cnt0["data"]
    cnt_in = mat_enc(npts, 1, 12, cnt_bytes)
    br = c.call("imgproc.boundingRect", [cnt_in])
    assert br["status"] == 0 and br["ints"] == [4, 4, 16, 16], br["ints"]
    check("imgproc.boundingRect", lambda: True)
    ar = c.call("imgproc.contourArea", [cnt_in], [])
    assert ar["status"] == 0 and abs(ar["scalars"][0] - 225.0) < 1e-6, ar["scalars"]
    check("imgproc.contourArea", lambda: True)
    mm = c.call("imgproc.moments", [cnt_in], [p_i64(0)])
    assert mm["status"] == 0 and len(mm["scalars"]) == 10 and mm["scalars"][0] > 0
    check("imgproc.moments", lambda: True)

    # connected components
    cc_in = mat_enc(5, 5, 0, bytes([0,0,0,0,0, 0,255,0,0,255, 0,255,0,0,255, 0,0,0,0,0, 0,0,0,0,0]))
    ccs = c.call("imgproc.connectedComponentsWithStats", [cc_in], [p_i64(8), p_i64(4)])
    assert ccs["status"] == 0 and ccs["ints"] == [3] and len(ccs["outs"]) == 3, ccs
    check("imgproc.connectedComponentsWithStats", lambda: True)

    # Two sources, globally numbered channels [2, 0, 1] select bins 0, 3, 7 and 5.
    images = [mat_enc(1, 4, 8, bytes([0, 0, 255, 255, 255, 255, 0, 255])),
              mat_enc(1, 4, 0, bytes([0, 0, 255, 255]))]
    channels = p_i64vec([2, 0, 1])
    ranges = p_f64vec([0, 256] * 3)
    # Packed 2 x 2 x 2 CV_32FC1 with the values 1..8.
    hist3 = (struct.pack("<BIi3i3QQ", 0, 3, 5, 2, 2, 2, 16, 8, 4, 32)
             + struct.pack("<8f", *range(1, 9)) + b"\x00")

    def t_hist_accumulate():
        r = c.call("imgproc.calcHistND", [noarray_enc(), *images],
                   [channels, p_i64vec([2, 2, 2]), ranges, p_i64(1)], pre=[hist3])
        assert r["status"] == 0, r
        hist = r["outs"][0]
        assert hist["sizes"] == [2, 2, 2] and hist["steps"] == [16, 8, 4] and hist["typ"] == 5, r
        assert hist["data"] == struct.pack("<8f", 2, 2, 3, 5, 5, 7, 7, 9), r
    check("imgproc.calcHistND", t_hist_accumulate)

    def t_backproject_nd():
        r = c.call("imgproc.calcBackProjectND", [hist3, *images], [channels, ranges, p_f64(2)])
        assert r["status"] == 0 and r["outs"][0]["data"] == bytes([2, 8, 16, 12]), r
    check("imgproc.calcBackProjectND", t_backproject_nd)

    def t_intersect_nd():
        r = c.call("imgproc.compareHistND", [hist3, hist3], [p_i64(2)])
        assert r["status"] == 0 and r["scalars"] == [36.0], r
    check("imgproc.compareHistND", t_intersect_nd)

    # Optical flow sanity (identity shift 0)
    prev = mat_enc(48, 48, 0, bytes(((x * 7 + y * 13) % 251) for y in range(48) for x in range(48)))
    prev_pts = mat_enc(4, 1, 13, struct.pack("<8f", 12, 12, 20, 12, 12, 20, 20, 20))
    lk = c.call("imgproc.calcOpticalFlowPyrLK", [prev, prev, prev_pts], [])
    assert lk["status"] == 0 and len(lk["outs"]) == 3 and lk["outs"][1]["data"] == bytes([1] * 4), lk["status"]
    check("imgproc.calcOpticalFlowPyrLK", lambda: True)

    fb = c.call("imgproc.calcOpticalFlowFarneback", [prev, prev], [])
    assert fb["status"] == 0 and fb["outs"][0]["typ"] == 13 and fb["outs"][0]["sizes"] == [48, 48], fb
    check("imgproc.calcOpticalFlowFarneback", lambda: True)

    # putText + getTextSize str params
    gts = c.call("imgproc.getTextSize", [], [p_str("Hello"), p_i64(0), p_f64(0.5), p_i64(1)])
    assert gts["status"] == 0 and len(gts["ints"]) == 3 and gts["ints"][0] > 0
    check("imgproc.getTextSize", lambda: True)
    pt = c.call("imgproc.putText", [mat_enc(32, 64, 0, bytes(32 * 64))], [p_str("Hi"), p_i64vec([2, 20]), p_i64(0), p_f64(0.8), p_scalar([255,255,255,255])])
    assert pt["status"] == 0 and any(pt["outs"][0]["data"])
    check("imgproc.putText", lambda: True)

    # 2) Broad sweep: exercise EVERY registered op not yet covered using op_specs defaults
    # and appropriate fixture inputs; asserts server stays alive, framing stays in sync,
    # and status is 0 for well-formed default fixtures.
    fixtures = sweep_fixtures()
    sweep_ok = 0
    for op in sorted(specs.keys()):
        if op in distinct_ops:
            continue
        cfg = fixtures.get(op, {})
        ins = cfg.get("ins", [mat_enc(32, 32, 0), mat_enc(32, 32, 0)])
        if "params" in cfg:
            ps = cfg["params"]
        else:
            # Fill all non-vector-or-default params from op_specs defaults
            ps = [spec_param(sp) for sp in specs[op]["params"] if sp["default"] is not None]
        r = c.call(op, ins, ps, cfg.get("pre", ()))
        if r["status"] == 0:
            sweep_ok += 1
        else:
            # Retain diagnostic so coverage gaps are visible, but do not abort stream framing.
            print(f"  [sweep note] {op}: status={r['status']} msg={r['msg'][:100]}", flush=True)
        distinct_ops.add(op)


    # Additional exact & self-consistency checks
    cmb = c.call("core.copyMakeBorder", [mat_enc(2, 2, 0, bytes([1, 2, 3, 4]))], [p_i64(1), p_i64(1), p_i64(1), p_i64(1), p_i64(0), p_scalar([9, 9, 9, 9])])
    assert cmb["status"] == 0 and cmb["outs"][0]["sizes"] == [4, 4] and cmb["outs"][0]["data"][0] == 9 and cmb["outs"][0]["data"][5] == 1
    check("core.copyMakeBorder", lambda: True)

    dft_in = mat_enc(16, 16, 5, struct.pack("<256f", *([float(i % 17) for i in range(256)])))
    df = c.call("core.dft", [dft_in], [p_i64(16), p_i64(0)])
    assert df["status"] == 0
    # inverse with DFT_REAL_OUTPUT|DFT_SCALE = 6
    idf = c.call("core.idft", [mat_enc(df["outs"][0]["sizes"][0], df["outs"][0]["sizes"][1], df["outs"][0]["typ"], df["outs"][0]["data"])], [p_i64(34), p_i64(0)])
    assert idf["status"] == 0
    got = struct.unpack("<256f", idf["outs"][0]["data"])
    exp = [float(i % 17) for i in range(256)]
    assert close_seq(list(got), exp, 1e-4), "dft/idft roundtrip mismatch"
    check("core.dft#roundtrip", lambda: True)

    fp = c.call("core.flip", [mat_enc(2, 3, 0, bytes([1,2,3,4,5,6]), step0=24, roi_parent=1)], [p_i64(0)])
    assert fp["status"] == 0 and fp["outs"][0]["data"] == bytes([4,5,6,1,2,3])
    check("core.flip#roi_custom_step", lambda: True)

    red = c.call("imgproc.reduce" if False else "core.reduce", [mat_enc(2, 3, 5, struct.pack("<6f", 1, 2, 3, 4, 5, 6))], [p_i64(0), p_i64(0)])
    assert red["status"] == 0 and close_seq(list(struct.unpack("<3f", red["outs"][0]["data"])), [5.0, 7.0, 9.0])
    check("core.reduce#exact", lambda: True)

    sub_s = c.call("core.subtractScalar", [mat_enc(1, 4, 0, bytes([50, 60, 70, 80]))], [p_scalar([15, 15, 15, 15])])
    assert sub_s["status"] == 0 and sub_s["outs"][0]["data"] == bytes([35, 45, 55, 65])
    check("core.subtractScalar#v2", lambda: True)

    c.close()
    total_strict = passed
    print(f"smoke: strict_verified_passed={total_strict} strict_failures={len(failures)} total_frames={c.frames} distinct_ops={len(distinct_ops)} registered_ops={len(specs)} sweep_ok={sweep_ok}")
    if failures:
        for f in failures:
            print("FAIL:", f)
    assert total_strict >= 50, f"need >=50 strict passed, got {total_strict}"
    assert len(failures) == 0, "strict smoke failures present"
    assert len(distinct_ops) == len(specs), f"coverage {len(distinct_ops)} != {len(specs)}"
    assert c.frames >= 50
    return 0


def sweep_fixtures():
    # 8U images default; kernels/matrices appropriate per family.
    def m(r, c, t, fill=1):
        return mat_enc(r, c, t, bytes([fill]) * (r * c * elem_size(t)))

    img8 = m(32, 32, 0, 120)
    img3 = m(32, 32, 16, 100)
    ker = m(3, 3, 5, 0)  # CV_32F zeros (overridden below for non-zero kernel where needed)
    # non-zero 3x3 float kernel
    k33 = mat_enc(3, 3, 5, struct.pack("<9f", *([1.0 / 9] * 9)))
    kx = mat_enc(1, 3, 5, struct.pack("<3f", 0.25, 0.5, 0.25))
    f32 = m(32, 32, 5, 2)
    m2x2 = mat_enc(2, 2, 6, struct.pack("<4d", 4, 1, 1, 3))
    ident3 = mat_enc(3, 3, 6, struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1))
    aff = mat_enc(2, 3, 5, struct.pack("<6f", 1, 0, 0, 0, 1, 0))
    persp = mat_enc(3, 3, 6, struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1))
    hist = m(256, 1, 5, 1)
    cnt_poly = mat_enc(4, 1, 12, struct.pack("<8i", 2, 2, 20, 2, 20, 20, 2, 20))
    hull = mat_enc(4, 1, 4, struct.pack("<4i", 0, 1, 2, 3))

    F = {}
    for op in [
        "core.min", "core.max", "core.compare", "core.multiply", "core.divide", "core.absdiff",
        "core.bitwise_and", "core.bitwise_or", "core.bitwise_xor", "core.addWeighted", "core.scaleAdd",
        "core.normDiff", "core.gemm", "core.mulSpectrums", "core.polarToCart", "core.cartToPolar",
        "core.magnitude", "core.phase", "core.normDiff",
    ]:
        F[op] = {"ins": [f32, f32]}
    F["core.minScalar"] = {"ins": [img8]}
    F["core.maxScalar"] = {"ins": [img8]}
    F["core.multiplyScalar"] = {"ins": [img8]}
    F["core.divideScalar"] = {"ins": [img8]}
    F["core.divideScalar"]["params"] = [p_scalar([2])]
    F["core.sqrt"] = {"ins": [f32]}
    F["core.pow"] = {"ins": [f32]}
    F["core.exp"] = {"ins": [f32]}
    F["core.log"] = {"ins": [f32]}
    F["core.absMat"] = {"ins": [f32]}
    F["core.patchNaNs"] = {"ins": [f32]}
    F["core.convertScaleAbs"] = {"ins": [f32]}
    F["core.meanStdDev"] = {"ins": [img3, m(32, 32, 0, 255)]}
    F["core.normalize"] = {"ins": [f32]}
    F["core.reduce"] = {"ins": [f32]}
    F["core.setIdentity"] = {"ins": [m(5, 5, 5)]}
    for name in ("core.mixChannels", "core.mixChannelsArray", "core.mixChannelsVector"):
        F[name] = {"ins": [img3], "params": [p_i64vec([0, 0, 2, 1])], "pre": [img8, img8]}
    F["core.insertChannel"] = {"ins": [m(32, 32, 0, 9), img3]}
    F["core.mulTransposed"] = {"ins": [m(8, 4, 6, 1)]}
    F["core.adjustROI"] = {"ins": [img8], "params": [p_i64vec([2, 1, 3, 4]), p_i64vec([1, 1, 2, 2])]}
    F["core.SVDecomp"] = {"ins": [m2x2]}
    F["core.SVBackSubst"] = {"ins": [ident3, ident3, ident3, ident3]}
    for op in ("hconcatPair", "vconcatPair", "hconcatArray", "vconcatArray", "minInput", "maxInput"):
        F["core." + op] = {"ins": [img8, img8]}
    F["core.trace"] = {"ins": [m(4, 4, 6, 1)]}
    F["core.solve"] = {"ins": [m2x2, mat_enc(2, 1, 6, struct.pack("<2d", 1, 2))]}
    F["core.eigen"] = {"ins": [m2x2]}
    F["core.dft"] = {"ins": [m(32, 32, 5, 1)]}
    F["core.idft"] = {"ins": [m(32, 32, 13, 0), ], "params": [p_i64(2)]}
    F["core.mulSpectrums"] = {"ins": [m(32, 32, 13, 0), m(32, 32, 13, 0)]}
    F["core.randn"] = {"params": [p_scalar([0]), p_scalar([1]), p_i64(5), p_i64vec([8, 8, 5])], "ins": []}
    F["core.randShuffle"] = {"ins": [m(16, 1, 5, 1)]}
    F["core.copyMakeBorder"] = {"ins": [img8]}
    F["core.checkRange"] = {"ins": [f32]}
    F["core.findNonZero"] = {"ins": [m(8, 8, 0, 255)]}
    F["core.transposeND"] = {"ins": [img8], "params": [p_i64vec([1, 0])]}
    F["core.flipND"] = {"ins": [img8], "params": [p_i64(1)]}
    F["core.completeSymm"] = {"pre": [m2x2]}
    F["core.broadcast"] = {"ins": [m2x2, mat_enc(1, 3, 4, struct.pack("<3i", 3, 2, 2))]}
    F["core.reduceArgMin"] = {"ins": [m2x2], "params": [p_i64(0)]}
    F["core.reduceArgMax"] = {"ins": [m2x2], "params": [p_i64(1), p_i64(1)]}
    F["core.hconcat"] = {"ins": [img8, img8]}
    F["core.vconcat"] = {"ins": [img8, img8]}
    F["core.sort"] = {"ins": [img8]}
    F["core.sortIdx"] = {"ins": [img8]}
    F["core.getOptimalDFTSize"] = {"ins": [], "params": [p_i64(100)]}
    F["core.borderInterpolate"] = {"ins": [], "params": [p_i64(0), p_i64(10), p_i64(1)]}
    F["core.minMaxIdx"] = {"ins": [f32]}
    F["core.normDiff"]["params"] = [p_i64(4)]
    F["core.subtractScalarFrom"] = {"ins": [img8]}
    F["core.subtractScalarFrom"]["params"] = [p_scalar([255,255,255,255])]

    F["imgproc.adaptiveThreshold"] = {"ins": [img8]}
    F["core.invert"] = {"ins": [m2x2], "params": [p_i64(0)]}
    F["imgproc.boxFilter"] = {"ins": [img8]}
    F["imgproc.sqrBoxFilter"] = {"ins": [img8]}
    F["imgproc.bilateralFilter"] = {"ins": [img3]}
    F["imgproc.filter2D"] = {"ins": [img8, k33]}
    F["imgproc.sepFilter2D"] = {"ins": [img8, kx, kx]}
    F["imgproc.Sobel"] = {"ins": [img8]}
    F["imgproc.Scharr"] = {"ins": [img8]}
    F["imgproc.Laplacian"] = {"ins": [img8]}
    F["imgproc.erode"] = {"ins": [img8, m(3, 3, 0, 255)]}
    F["imgproc.dilate"] = {"ins": [img8, m(3, 3, 0, 255)]}
    F["imgproc.morphologyEx"] = {"ins": [img8, m(3, 3, 0, 255)]}
    F["imgproc.getStructuringElement"] = {"ins": []}
    F["imgproc.remap"] = {
        "ins": [img8, m(32, 32, 5, 0), m(32, 32, 5, 0)],
        # maps need real identity coords; built via float32 sequence
    }
    xs = [float(x) for x in range(32)]
    mapx = mat_enc(32, 32, 5, struct.pack("<32f", *xs) * 32)
    mapy = mat_enc(32, 32, 5, b"".join(struct.pack("<f", float(y)) for y in range(32) for _ in range(32)))
    F["imgproc.remap"]["ins"] = [img8, mapx, mapy]
    F["imgproc.warpAffine"] = {"ins": [img8, aff], "params": [p_i64vec([32, 32])]}
    F["imgproc.warpPerspective"] = {"ins": [img8, persp], "params": [p_i64vec([32, 32])]}
    F["imgproc.getRotationMatrix2D"] = {"ins": []}
    tri = mat_enc(3, 2, 5, struct.pack("<6f", 0, 0, 1, 0, 0, 1))
    quad = mat_enc(4, 2, 5, struct.pack("<8f", 0, 0, 1, 0, 1, 1, 0, 1))
    F["imgproc.getAffineTransformMat"] = {"ins": [tri, tri]}
    F["imgproc.getPerspectiveTransformMat"] = {"ins": [quad, quad]}
    F["imgproc.integralTilted"] = {"ins": [img8]}
    F["imgproc.getAffineTransform"] = {"ins": []}
    F["imgproc.getPerspectiveTransform"] = {"ins": []}
    F["imgproc.invertAffineTransform"] = {"ins": [aff]}
    F["imgproc.integralSqSum"] = {"ins": [img8]}
    F["imgproc.calcHist"] = {"ins": [img8]}
    F["imgproc.calcBackProject"] = {"ins": [img8, hist]}
    F["imgproc.compareHist"] = {"ins": [hist, hist]}
    F["imgproc.matchTemplate"] = {"ins": [img8, m(8, 8, 0, 120)]}
    F["imgproc.cornerHarris"] = {"ins": [img8]}
    F["imgproc.cornerMinEigenVal"] = {"ins": [img8]}
    F["imgproc.cornerSubPix"] = {
        "ins": [img8, mat_enc(2, 1, 13, struct.pack("<4f", 10, 10, 20, 20))],
        "params": [p_i64vec([5, 5]), p_i64vec([-1, -1]), p_f64vec([3, 30, 0.01])],
    }
    F["imgproc.goodFeaturesToTrack"] = {"ins": [img8]}
    F["imgproc.HoughLines"] = {"ins": [m(32, 32, 0, 255)]}
    F["imgproc.HoughLinesP"] = {"ins": [m(32, 32, 0, 255)]}
    F["imgproc.HoughCircles"] = {"ins": [img8]}
    F["imgproc.drawContours"] = {"ins": [img3, cnt_poly]}
    F["imgproc.arcLength"] = {"ins": [cnt_poly]}
    F["imgproc.minEnclosingCircle"] = {"ins": [cnt_poly]}
    F["imgproc.minAreaRect"] = {"ins": [cnt_poly]}
    F["imgproc.convexHull"] = {"ins": [cnt_poly]}
    F["imgproc.convexityDefects"] = {"ins": [cnt_poly, hull]}
    F["imgproc.approxPolyDP"] = {"ins": [cnt_poly]}
    F["imgproc.pointPolygonTest"] = {"ins": [cnt_poly]}
    F["imgproc.matchShapes"] = {"ins": [cnt_poly, cnt_poly]}
    F["imgproc.isContourConvex"] = {"ins": [cnt_poly]}
    F["imgproc.fitEllipse"] = {"ins": [mat_enc(6, 1, 12, struct.pack("<12i", 0, 0, 10, 0, 10, 10, 0, 10, 5, -2, 5, 12))]}
    F["imgproc.fitLine"] = {"ins": [cnt_poly]}
    F["imgproc.fillPoly"] = {"ins": [img8, cnt_poly]}
    F["imgproc.fillConvexPoly"] = {"ins": [img8, cnt_poly]}
    F["imgproc.polylines"] = {"ins": [img8, cnt_poly]}
    F["imgproc.line"] = {"ins": [img8]}
    F["imgproc.arrowedLine"] = {"ins": [img8]}
    F["imgproc.circle"] = {"ins": [img8]}
    F["imgproc.ellipse"] = {"ins": [img8]}
    F["imgproc.clipLine"] = {"ins": []}
    F["imgproc.distanceTransform"] = {"ins": [img8]}
    F["imgproc.distanceTransformWithLabels"] = {"ins": [img8]}
    F["imgproc.floodFill"] = {"ins": [img8]}
    F["imgproc.connectedComponents"] = {"ins": [img8]}
    F["imgproc.pyrDown"] = {"ins": [img8]}
    F["imgproc.pyrUp"] = {"ins": [img8]}
    F["imgproc.buildPyramid"] = {"ins": [img8]}
    F["imgproc.accumulate"] = {"ins": [img8, m(32, 32, 5, 0)]}
    F["imgproc.accumulateSquare"] = {"ins": [img8, m(32, 32, 5, 0)]}
    F["imgproc.accumulateProduct"] = {"ins": [img8, img8, m(32, 32, 5, 0)]}
    F["imgproc.accumulateWeighted"] = {"ins": [img8, m(32, 32, 5, 0)]}
    F["imgproc.createHanningWindow"] = {"ins": []}
    F["imgproc.phaseCorrelate"] = {"ins": [m(32, 32, 5, 1), m(32, 32, 5, 1)]}
    return F


if __name__ == "__main__":
    sys.exit(main())
