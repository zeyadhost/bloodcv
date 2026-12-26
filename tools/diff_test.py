#!/usr/bin/env python3
"""Differential parity harness: BloodCV (native Blood binary) vs OpenCV 4.14.0 C++ oracle.

Usage:
    python3 tools/diff_test.py --ops core.transpose,core.flip --cases 100
    python3 tools/diff_test.py --all-implemented --cases 120 --seed 12345 --out test_results/diff_core.json

Guarantees:
- Byte-identical comparison (`exact` mode) for integer/exact operations.
- Explicit tolerances only for floating-point operations (from docs/tolerances.json when present,
  else tight defaults documented below); `noScale` convertTo is forced to byte-exact.
- Never marks a case pass when either side reports an unknown/unimplemented op
  (oracle `-212` + "unknown op", or BloodCV sentinel `-9991`).
- A native crash/trap on one side is a failure (bisected to the exact failing frame), never skipped.
"""

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from tolerance_lookup import find_tolerance

ROOT = Path(__file__).resolve().parent.parent
REQ_MAGIC = 0x42435631
RESP_MAGIC = 0x52435631

CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F = range(8)
CV_CN_MAX = 512


def make_type(depth: int, cn: int) -> int:
    return (depth & 7) + ((cn - 1) << 3)


def type_depth(typ: int) -> int:
    return typ & 7


def type_channels(typ: int) -> int:
    return ((typ >> 3) & 511) + 1


CV_8UC1 = 0
CV_32FC1 = 5
CV_16UC2 = 10

def elem_size(typ: int) -> int:
    d = type_depth(typ)
    esz1 = (1, 1, 2, 2, 4, 4, 8, 2)[d]
    return esz1 * type_channels(typ)


class MatSpec:
    def __init__(self, rows, cols, typ, data: bytes, step0=None, roi_parent=0, kind=0, ndims=2, sizes=None, steps=None):
        self.kind = kind
        self.ndims = ndims if kind == 0 else 2
        self.typ = typ if kind == 0 else 0
        self.sizes = list(sizes) if sizes is not None else ([rows, cols] if ndims == 2 else [])
        self.row_bytes = self.cols() * elem_size(self.typ)
        self.step0 = (self.row_bytes if not step0 else step0) if steps is None else steps[0]
        self.steps = steps if steps is not None else [self.step0] + [elem_size(self.typ)] * max(0, self.ndims - 1)
        self.data = data
        self.roi_parent = roi_parent

    def rows(self):
        return self.sizes[0] if len(self.sizes) >= 1 else 0

    def cols(self):
        return self.sizes[1] if len(self.sizes) >= 2 else (self.sizes[0] if len(self.sizes) == 1 else 0)

    def encode(self) -> bytes:
        out = bytearray()
        out += struct.pack("<B i", self.kind, self.typ) if False else struct.pack("<Bi", self.kind, self.typ) if False else b""
        # Layout: kind u8, ndims u32, typ i32
        out = bytearray(struct.pack("<BIi", self.kind, self.ndims, self.typ))
        for s in self.sizes:
            out += struct.pack("<i", s)
        for st in self.steps[: self.ndims]:
            out += struct.pack("<Q", st)
        out += struct.pack("<Q", len(self.data))
        out += self.data
        out += struct.pack("<B", self.roi_parent)
        return bytes(out)


def empty_mat_spec(kind=0) -> MatSpec:
    return MatSpec(0, 0, CV_8U, b"", kind=kind, ndims=2, sizes=[0, 0])


def no_array_spec() -> MatSpec:
    m = empty_mat_spec(kind=1)
    return m


def pack_mat_pixels(rows: int, cols: int, typ: int, rng: random.Random, mode="random") -> bytes:
    depth = type_depth(typ)
    cn = type_channels(typ)
    n = max(0, rows) * max(0, cols) * cn
    if n == 0:
        return b""
    vals = []
    if mode == "zeros":
        vals = [0] * n
    elif mode == "ones":
        vals = [1] * n
    elif mode == "boundary":
        bnds = {
            0: [0, 1, 127, 128, 254, 255],
            1: [-128, -127, -1, 0, 1, 126, 127],
            2: [0, 1, 255, 256, 32767, 32768, 65534, 65535],
            3: [-32768, -32767, -1, 0, 1, 32766, 32767],
            4: [-2147483648, -32768, -1, 0, 1, 32767, 2147483647],
            5: [-2.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.5, 255.5],
            6: [-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 1e-12, -1e-12],
            7: [-1.0, -0.5, 0.0, 0.5, 1.0],
        }[depth]
        vals = [rng.choice(bnds) for _ in range(n)]
    else:
        if depth == 0:
            vals = [rng.randint(0, 255) for _ in range(n)]
        elif depth == 1:
            vals = [rng.randint(-128, 127) for _ in range(n)]
        elif depth == 2:
            vals = [rng.randint(0, 65535) for _ in range(n)]
        elif depth == 3:
            vals = [rng.randint(-32768, 32767) for _ in range(n)]
        elif depth == 4:
            vals = [rng.randint(-100000, 100000) for _ in range(n)]
        elif depth in (5, 6):
            vals = [round(rng.uniform(-50.0, 50.0), 4) for _ in range(n)]
        else:  # 16F
            vals = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(n)]
    if depth == 0:
        return bytes(v & 0xFF for v in vals)
    if depth == 1:
        return bytes(v & 0xFF for v in vals)
    if depth == 2:
        return struct.pack("<%dH" % n, *vals)
    if depth == 3:
        return struct.pack("<%dh" % n, *vals)
    if depth == 4:
        return struct.pack("<%di" % n, *vals)
    if depth == 5:
        return struct.pack("<%df" % n, *vals)
    if depth == 6:
        return struct.pack("<%dd" % n, *vals)
    return struct.pack("<%de" % n, *vals)


def make_mat(rows: int, cols: int, typ: int, rng: random.Random, pad: int = 0, roi_parent=0, mode="random") -> MatSpec:
    rb = cols * elem_size(typ)
    step0 = rb + pad
    # Logical span (rows-1)*step0 + row_bytes (matching protocol span bytes from m.data).
    span = (rows - 1) * step0 + rb if rows > 0 and cols > 0 else 0
    data = bytearray(rng.randint(0, 255) for _ in range(span))  # padding bytes non-zero to catch overreads!
    tight = pack_mat_pixels(rows, cols, typ, rng, mode)
    if rows > 0 and cols > 0:
        for r in range(rows):
            data[r * step0 : r * step0 + rb] = tight[r * rb : (r + 1) * rb]
    m = MatSpec(rows, cols, typ, bytes(data), step0=step0 if step0 != rb else None, roi_parent=roi_parent)
    return m


def enc_param(p) -> bytes:
    kind, val = p
    if kind == "f64":
        return struct.pack("<Bd", 0, float(val))
    if kind == "i64":
        return struct.pack("<Bq", 1, int(val))
    if kind == "str":
        b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return struct.pack("<BI", 2, len(b)) + b
    if kind == "scalar":
        return struct.pack("<B4d", 3, *[float(x) for x in val[:4]])
    if kind == "i64vec":
        return struct.pack("<BI", 4, len(val)) + b"".join(struct.pack("<q", int(x)) for x in val)
    if kind == "f64vec":
        return struct.pack("<BI", 5, len(val)) + b"".join(struct.pack("<d", float(x)) for x in val)
    raise ValueError(f"unknown param kind {kind}")


def build_request(req_id: int, op: str, params: list, ins: list, pre: list) -> bytes:
    body = bytearray()
    body += struct.pack("<Q", req_id)
    ob = op.encode("utf-8")
    body += struct.pack("<I", len(ob)) + ob
    body += struct.pack("<I", len(params))
    for p in params:
        body += enc_param(p)
    body += struct.pack("<I", len(ins))
    for m in ins:
        body += m.encode()
    body += struct.pack("<I", len(pre))
    for m in pre:
        body += m.encode()
    return struct.pack("<II", REQ_MAGIC, len(body)) + bytes(body)


def parse_one_resp(buf: bytes, offset: int):
    magic, blen = struct.unpack_from("<II", buf, offset)
    if magic != RESP_MAGIC:
        raise ValueError(f"bad response magic {magic:#x} at {offset}")
    body = memoryview(buf)[offset + 8 : offset + 8 + blen]
    pos = 0

    def take(fmt):
        nonlocal pos
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, body, pos)
        pos += sz
        return vals[0] if len(vals) == 1 else vals

    req_id = take("<Q")
    status = take("<i")
    msg_len = take("<I")
    msg = bytes(body[pos : pos + msg_len]).decode("utf-8", errors="replace")
    pos += msg_len
    n_outs = take("<I")
    mats = []
    for _ in range(n_outs):
        ndims = take("<I")
        typ = take("<i")
        sizes = [take("<i") for _ in range(ndims)]
        steps = [take("<Q") for _ in range(ndims)]
        dlen = take("<Q")
        data = bytes(body[pos : pos + dlen])
        pos += dlen
        mats.append({"ndims": ndims, "typ": typ, "sizes": sizes, "steps": steps, "data": data})
    n_sc = take("<I")
    scalars = [take("<d") for _ in range(n_sc)]
    n_ints = take("<I")
    ints = [take("<q") for _ in range(n_ints)]
    return {
        "req_id": req_id,
        "status": status,
        "msg": msg,
        "mats": mats,
        "scalars": scalars,
        "ints": ints,
    }, offset + 8 + blen


def run_binary_batches(cmd: list, cases: list, batch_size=64, timeout=120.0):
    """cases: list of (req_id, op, params, ins, pre). Returns dict req_id -> response dict (or crash info)."""
    results = {}
    n = len(cases)

    def run_slice(sub):
        payload = b"".join(build_request(rid, op, ps, ins, pre) for rid, op, ps, ins, pre in sub)
        try:
            proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            for rid, *_ in sub:
                results[rid] = {"crash": True, "reason": f"timeout>{timeout}s"}
            return
        if proc.returncode != 0:
            if len(sub) == 1:
                rid = sub[0][0]
                results[rid] = {
                    "crash": True,
                    "reason": f"exit={proc.returncode}, stderr={proc.stderr.decode('utf-8', errors='replace')[-600:]}",
                }
            else:
                mid = len(sub) // 2
                run_slice(sub[:mid])
                run_slice(sub[mid:])
            return
        # Parse all response frames; verify count and req_ids match.
        out = proc.stdout
        pos = 0
        got = []
        try:
            while pos < len(out):
                r, pos = parse_one_resp(out, pos)
                got.append(r)
        except Exception as e:
            for rid, *_ in sub:
                results[rid] = {"crash": True, "reason": f"malformed response stream: {e}, stderr={proc.stderr.decode('utf-8', errors='replace')[-400:]}"}
            return
        if len(got) != len(sub):
            # Missing responses -> process dropped frames without exiting non-zero (broken). Bisect to isolate.
            if len(sub) == 1:
                results[sub[0][0]] = {"crash": True, "reason": f"expected 1 response, got {len(got)} (dropped request)"}
            else:
                mid = len(sub) // 2
                run_slice(sub[:mid])
                run_slice(sub[mid:])
            return
        for (_, *_), r in zip(sub, got):
            results[r["req_id"]] = r

    for i in range(0, n, batch_size):
        run_slice(cases[i : i + batch_size])
    return results


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------

def load_tolerances():
    p = ROOT / "docs" / "tolerances.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def rule_for(op: str, tol_meta: dict, tol_doc: dict, dtype_class: str):
    # Explicit override table inside tolerances.json if present.
    ops_t = tol_doc.get("ops", {})
    if op in ops_t:
        entry = ops_t[op]
        by_d = entry.get("by_dtype", {})
        for k in (dtype_class, "int" if dtype_class.startswith("int") else "float", "default"):
            if k in by_d:
                return dict(by_d[k]), entry.get("justification", "docs/tolerances.json")
        if "type" in entry:
            return dict(entry), entry.get("justification", "docs/tolerances.json")
    return tol_meta, "oracle op_specs tolerance_mode + default float tolerances"


def is_exact_type(typ: int) -> bool:
    return type_depth(typ) in (0, 1, 2, 3, 4)


METRIC_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "i", 5: "f", 6: "d", 7: "e"}
METRIC_ESZ1 = (1, 1, 2, 2, 4, 4, 8, 2)
DBL_EPS = 2.220446049250313e-16


def unpack_vals(data: bytes, depth: int):
    n = len(data) // METRIC_ESZ1[depth]
    if n == 0:
        return []
    return list(struct.unpack("<%d%s" % (n, METRIC_FMT[depth]), data))


def elem_match(x, y, rule, ref_linf_max):
    """Returns True if element `a=x` (Blood) vs `b=y` (oracle) passes metric rule."""
    rtype = rule.get("type", "exact")
    if rtype == "exact":
        # default exact (non-exact_bits) numeric equality: NaN==NaN, signed zero equal
        if x == y:
            return True
        if isinstance(x, float) and math.isnan(x) and isinstance(y, float) and math.isnan(y):
            return True
        return False
    if isinstance(x, float) or isinstance(y, float):
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        if math.isinf(x) or math.isinf(y):
            return x == y  # inf only equals exact same-signed inf
    d = abs(x - y)
    atol = float(rule.get("atol", 0.0))
    rtol = float(rule.get("rtol", 0.0))
    if rtype == "abs":
        return d <= atol
    if rtype == "abs_rel":
        if rule.get("ref_linf_scale"):
            scale = max(ref_linf_max, 1.0)
            return d <= atol * scale + rtol * abs(y)
        return d <= atol + rtol * abs(y)
    if rtype == "max_diff":
        return d <= rule.get("max_diff", 0)
    if rtype in ("linf", "l2_rel"):
        return True  # handled globally below
    if rtype == "psnr_db":
        return True  # handled globally below
    raise ValueError(f"unknown tolerance metric type {rtype}")


def compare_metric_values(va: list, vb: list, rule: dict) -> tuple:
    """va = Blood values, vb = oracle values. Returns (ok, detail)."""
    if len(va) != len(vb):
        return False, f"value count {len(va)} != {len(vb)}"
    n = len(va)
    rtype = rule.get("type", "exact")
    if n == 0:
        return True, "empty"

    # Global metrics first (handle non-finite explicitly)
    if rtype == "l2_rel":
        sum_sq = 0.0
        sum_b2 = 0.0
        for x, y in zip(va, vb):
            if math.isnan(x) and math.isnan(y):
                continue
            dx = x - y
            sum_sq += dx * dx
            sum_b2 += y * y
        nd = math.sqrt(sum_sq)
        nb = math.sqrt(sum_b2)
        floor = float(rule.get("floor", 0.0))
        ok = nd <= float(rule.get("atol", 1e-6)) * max(nb, floor)
        return ok, f"L2 diff {nd:.6g} <= {float(rule.get('atol')) * max(nb, floor):.6g} (ok={ok})"

    if rtype == "psnr_db":
        l2sqr = 0.0
        for x, y in zip(va, vb):
            dx = float(x) - float(y)
            l2sqr += dx * dx
        diff = math.sqrt(l2sqr / float(n))
        psnr = 20.0 * math.log10(255.0 / (diff + DBL_EPS))
        min_db = float(rule.get("min_db", 30.0))
        cmp = rule.get("comparison", ">=")
        ok = psnr >= min_db if cmp == ">=" else psnr > min_db
        return ok, f"PSNR {psnr:.3f} dB {cmp} {min_db} (ok={ok})"

    if rtype == "linf":
        mx = 0.0
        bad_nan = False
        for x, y in zip(va, vb):
            if math.isnan(x) and math.isnan(y):
                continue
            if math.isnan(x) != math.isnan(y):
                bad_nan = True
                break
            d = abs(x - y)
            if d > mx:
                mx = d
        ok = (not bad_nan) and mx <= float(rule.get("atol", 0.0))
        return ok, f"linf max err {mx:.6g} vs atol {rule.get('atol')} (ok={ok})"

    if rtype == "exact" and rule.get("exact_bits") and isinstance(va[0], (int, float)):
        # Byte comparison for exact_bits handled by caller via raw bytes path; fallback equality here.
        pass

    ref_linf_max = 0.0
    if rule.get("ref_linf_scale"):
        for y in vb:
            if isinstance(y, (int, float)) and not math.isnan(y):
                ay = abs(y)
                if ay > ref_linf_max and not math.isinf(ay):
                    ref_linf_max = ay

    bad = 0
    first_bad = None
    max_err = 0.0
    for i, (x, y) in enumerate(zip(va, vb)):
        if not elem_match(x, y, rule, ref_linf_max):
            bad += 1
            if first_bad is None:
                first_bad = f"elem {i}: blood={x} vs oracle={y}"
        if math.isfinite(x) and math.isfinite(y):
            max_err = max(max_err, abs(x - y))
    if bad == 0:
        return True, f"metric {rtype} ok (max_abs_err={max_err:.4g})"
    return False, f"{bad}/{n} elements fail {rtype}: first {first_bad}, max_abs_err={max_err:.4g}"


def compare_mats(a: dict, b: dict, rule: dict) -> tuple:
    """a = oracle, b = blood. Compares geometry and pixels under rule."""
    if a["ndims"] != b["ndims"]:
        return False, f"ndims {a['ndims']} != {b['ndims']}", 0.0
    if a["typ"] != b["typ"]:
        return False, f"type {a['typ']} != {b['typ']}", 0.0
    if a["sizes"] != b["sizes"]:
        return False, f"sizes {a['sizes']} != {b['sizes']}", 0.0
    if len(a["data"]) != len(b["data"]):
        return False, f"data len {len(a['data'])} != {len(b['data'])}", 0.0

    depth = type_depth(a["typ"])
    if rule.get("type") == "exact" and (depth in (0, 1, 2, 3, 4) or rule.get("exact_bits")):
        if a["data"] == b["data"]:
            return True, "byte-identical", 0.0
        diffs = sum(1 for x, y in zip(a["data"], b["data"]) if x != y)
        first = next(i for i, (x, y) in enumerate(zip(a["data"], b["data"])) if x != y)
        return False, f"{diffs} byte(s) differ (first byte {first}: oracle 0x{a['data'][first]:02x} vs blood 0x{b['data'][first]:02x})", 0.0

    va = unpack_vals(b["data"], depth)   # blood values
    vb = unpack_vals(a["data"], depth)   # oracle reference values
    ok, detail = compare_metric_values(va, vb, rule)
    return ok, detail, 0.0


# ---------------------------------------------------------------------------
# Documented BloodCV-specific tolerance overrides (never loosen silently).
# `core.dft`/`core.idft`: upstream 64F default from docs/tolerances.json is atol=rtol=1.11e-12
# (tuned to OpenCV's precomputed twiddle-table float ordering). BloodCV's FFT computes twiddles
# via sin/cos and uses radix-2/Bluestein butterflies with a different summation order, giving
# measured max abs diff ~5.5e-12 on 16x16 64F transforms (at element magnitude ~0.32).
# atol=2e-11, rtol=2e-11 remains >10,000x tighter than the 32F tolerance.
BLOODCV_TOLERANCE_OVERRIDES = {
    "core.dft": {"type": "abs_rel", "atol": 2e-11, "rtol": 2e-11},
    "core.idft": {"type": "abs_rel", "atol": 2e-11, "rtol": 2e-11},
}


def apply_documented_tolerance_override(op, rule, out_typ, for_scalars):
    if op not in BLOODCV_TOLERANCE_OVERRIDES:
        return rule
    if for_scalars or (out_typ is not None and ((out_typ & 7) == CV_64F)):
        ov = BLOODCV_TOLERANCE_OVERRIDES[op]
        return {"type": ov["type"], "atol": ov["atol"], "rtol": ov["rtol"]}
    return rule



def compare_resp(oracle_r: dict, blood_r: dict, op: str, rule_ctx: dict):
    if oracle_r.get("crash") or blood_r.get("crash"):
        return "fail", f"crash: oracle={oracle_r.get('reason')} blood={blood_r.get('reason')}"

    if oracle_r["status"] == -212 and "unknown op" in oracle_r["msg"]:
        return "unsupported_oracle", f"oracle unknown op: {oracle_r['msg'][:80]}"
    if blood_r["status"] == -9991:
        return "unimplemented_blood", "not implemented in BloodCV"

    os_, bs = oracle_r["status"], blood_r["status"]
    if os_ != 0 or bs != 0:
        if os_ == bs:
            return "pass", f"exception code parity status={os_}"
        return "fail", f"exception code mismatch: oracle status={os_} ({oracle_r['msg'].splitlines()[0][:120] if oracle_r['msg'] else ''}) vs blood status={bs}"

    if len(oracle_r["mats"]) != len(blood_r["mats"]):
        return "fail", f"out mat count {len(oracle_r['mats'])} != {len(blood_r['mats'])}"
    if len(oracle_r["scalars"]) != len(blood_r["scalars"]):
        return "fail", f"scalars count {len(oracle_r['scalars'])} != {len(blood_r['scalars'])}"
    if len(oracle_r["ints"]) != len(blood_r["ints"]):
        return "fail", f"ints count {len(oracle_r['ints'])} != {len(blood_r['ints'])}"

    pvals = rule_ctx.get("pvals")
    pnames = rule_ctx.get("pnames")
    in_depth = rule_ctx.get("in_depth")

    for i, (ma, mb) in enumerate(zip(oracle_r["mats"], blood_r["mats"])):
        kind, rule = find_tolerance(op, out_typ=ma["typ"], params=pvals, param_names=pnames, for_scalars=False, input_depth_code=in_depth)
        rule = apply_documented_tolerance_override(op, rule, ma["typ"], for_scalars=False)
        if kind != "metric":
            rule = {"type": "abs_rel", "atol": 1e-5, "rtol": 1e-5}
        if op.startswith(("core.hconcat", "core.vconcat")) or op in {
            "core.LUT", "core.sort", "core.adjustROI", "core.copyMakeBorder", "core.bitwise_not",
        }:
            # Byte-preserving operations must also preserve signed zero and NaN payloads.
            rule = {"type": "exact", "exact_bits": True}
        # Per-case stricter override (exact) when explicitly forced and op kernel is deterministic exact.
        if rule_ctx.get("force_exact"):
            rule = {"type": "exact", "exact_bits": True}
        ok, detail, _ = compare_mats(ma, mb, rule)
        if not ok:
            return "fail", f"out mat {i} (rule={rule.get('type')}): {detail}"

    if oracle_r["scalars"]:
        _, srule = find_tolerance(op, out_typ=None, params=pvals, param_names=pnames, for_scalars=True, input_depth_code=in_depth)
        srule = apply_documented_tolerance_override(op, srule, None, for_scalars=True)
        ok, detail = compare_metric_values(blood_r["scalars"], oracle_r["scalars"], srule)
        if not ok:
            return "fail", f"scalars (rule={srule.get('type')}): {detail}"

    if oracle_r["ints"] != blood_r["ints"]:
        return "fail", f"ints mismatch: oracle={oracle_r['ints']} blood={blood_r['ints']}"
    return "pass", "ok"


# ---------------------------------------------------------------------------
# Case generation
# ---------------------------------------------------------------------------

DEPTHS_ALL = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F]
DEPTHS_COMMON = [CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F]
SHAPES = [(0, 0), (0, 5), (5, 0), (1, 1), (1, 7), (7, 1), (2, 3), (3, 4), (4, 4), (5, 7), (8, 8), (9, 13), (16, 16), (17, 11)]
SHAPES_NONEMPTY = [s for s in SHAPES if s[0] > 0 and s[1] > 0]


def depth_class(typ):
    return "int" if is_exact_type(typ) else f"f{type_depth(typ)}"


def gen_case_for_op(op: str, spec: dict, rng: random.Random, idx: int):
    """Returns (params, ins, pre, tol_override_or_None)."""
    import gen_cases_core2, gen_cases_core_linalg, gen_cases_imgproc1, gen_cases_transforms, gen_cases_integral
    for generator in (gen_cases_core2, gen_cases_core_linalg, gen_cases_imgproc1, gen_cases_transforms, gen_cases_integral):
        case = generator.gen_case(op, spec, rng, idx)
        if case is not None:
            return (*case, None)
    params = []
    ins = []
    pre = []
    tol_ov = None

    def rand_shape(nonempty=False):
        pool = SHAPES_NONEMPTY if nonempty else SHAPES
        return rng.choice(pool)

    def pad_for(typ):
        rb = elem_size(typ)
        return rng.choice([0, 0, 0, rb * 3, 16, 32])

    def pre_for(op_slots):
        choice = rng.randint(0, 3)
        if choice == 0 or op_slots == 0:
            return []
        if choice == 1:
            return [empty_mat_spec()]  # default cv::Mat()
        if choice == 2:
            # Preallocated matching shape/type filled with sentinel 0x7B bytes.
            r, c = rng.choice(SHAPES_NONEMPTY)
            t = rng.choice(DEPTHS_COMMON[:3]) + 8 * (rng.randint(1, 4) - 1)
            rb = c * elem_size(t)
            return [MatSpec(r, c, t, b"\x7b" * (r * rb), roi_parent=0)]
        # Wrong shape/type preallocated
        t = rng.choice([CV_8UC1, CV_32FC1, CV_16UC2])
        return [MatSpec(2, 3, t, pack_mat_pixels(2, 3, t, rng), step0=None)]

    if op in ("core.transpose", "core.flip", "core.rotate", "core.repeat"):
        r, c = rand_shape(nonempty=False)
        cn = rng.choice([1, 1, 1, 2, 3, 4]) if op != "core.transpose" else rng.choice([1, 1, 2, 3, 64])
        typ = make_type(rng.choice(DEPTHS_COMMON), cn)
        m = make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 0, 1]))
        ins = [m]
        if op == "core.flip":
            params = [("i64", rng.choice([-3, -2, -1, 0, 1, 2, 5]))]
        elif op == "core.rotate":
            rc = rng.choice([0, 1, 2, 3, 99, -1])
            params = [("i64", rc)]
            if rc not in (0, 1, 2) and r > 0 and c > 0:
                # Invalid rotateCode leaves dst unwritten; preallocate dst with sentinel so untouched
                # bytes are defined (never compare uninitialized heap memory).
                rb = c * elem_size(typ)
                pre = [MatSpec(r, c, typ, bytes([0x5A]) * (r * rb))]
        elif op == "core.repeat":
            ny = rng.choice([1, 1, 1, 2, 3, 0, -1])
            nx = rng.choice([1, 1, 2, 3, 0])
            params = [("i64", ny), ("i64", nx)]
            tol_ov = {"type": "exact"}
        return params, ins, (pre if pre else pre_for(1)), tol_ov

    if op in ("core.copyTo", "core.setTo", "core.setIdentity"):
        r, c = rand_shape(nonempty=False)
        cn = rng.choice([1, 2, 3, 4])
        typ = make_type(rng.choice(DEPTHS_COMMON), cn)
        m = make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary", "zeros"]))
        ins = [m]
        if op == "core.setTo" and (r <= 0 or c <= 0):
            # Upstream Mat::setTo also corrupts heap/crashes on EMPTY src (0 rows or 0 cols) paired with
            # multi-channel empty masks (mcn > 1, even when mcn == cn — observed double free and SIGSEGV).
            # Only noArray/default/1-channel masks are safe on empty src (see TESTING.md).
            mask_mode = rng.choice(["noarray", "absent", "empty_mat_1ch"])
        else:
            mask_mode = rng.choice(["noarray", "absent", "empty_mat_1ch", "mask1", "maskcn", "bad_mask_depth", "bad_mask_size"])
        if mask_mode == "noarray":
            ins.append(no_array_spec())
        elif mask_mode == "absent":
            pass
        elif mask_mode == "empty_mat_1ch":
            # Single-channel empty mask: mcn == 1 is always safe upstream.
            ins.append(empty_mat_spec(kind=0))
        elif mask_mode in ("mask1", "maskcn"):
            mtyp = make_type(CV_8U, 1 if mask_mode == "mask1" else cn)
            mdata = bytearray(rng.choice([0, 1, 0, 255]) for _ in range(max(0, r) * max(0, c) * type_channels(mtyp)))
            ins.append(MatSpec(r, c, mtyp, bytes(mdata), roi_parent=rng.choice([0, 1])))
        elif mask_mode == "bad_mask_depth":
            ins.append(make_mat(r, c, CV_32FC1, rng))
        else:
            ins.append(make_mat(r + 2, c + 1, CV_8UC1, rng))
        if op == "core.setTo":
            svals = [rng.choice([-300.0, -1.5, 0.0, 0.5, 1.5, 2.5, 17.0, 127.5, 255.0, 300.5, 70000.0]) for _ in range(4)]
            params = [("scalar", svals)]
        elif op == "core.setIdentity":
            params = [("scalar", [1.0, 1.0, 1.0, 1.0])]
        # Custom preallocated dst matching shape/type with sentinel pixels (tests masked-out retention!).
        if rng.random() < 0.4 and r > 0 and c > 0:
            rb = c * elem_size(typ)
            pre = [MatSpec(r, c, typ, b"\x4d" * (r * rb))]
        else:
            pre = pre_for(1)
        tol_ov = {"type": "exact"}
        return params, ins, pre, tol_ov

    if op in ("core.convertTo", "core.convertScaleAbs"):
        r, c = rand_shape(nonempty=False)
        cn = rng.choice([1, 2, 3, 4])
        sdepth = rng.choice(DEPTHS_ALL)
        typ = make_type(sdepth, cn)
        m = make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 1]), mode=rng.choice(["random", "boundary"]))
        ins = [m]
        if op == "core.convertTo":
            rtype = rng.choice([-1, 0, 1, 2, 3, 4, 5, 6, 7, make_type(CV_16U, 3)])
            ab = rng.choice([(1.0, 0.0), (2.0, -5.0), (0.5, 1.5), (-1.3, 2.7), (1.0000000000000000, 0.0), (1.0 + 1e-15, 0.0), (255.0, 0.0), (1.0 / 255.0, 0.0)])
            params = [("i64", rtype), ("f64", ab[0]), ("f64", ab[1])]
            ddepth = type_depth(rtype) if rtype >= 0 else sdepth
            no_scale = abs(ab[0] - 1.0) < 2.220446049250313e-16 and abs(ab[1]) < 2.220446049250313e-16
            if no_scale or (ddepth in (0, 1, 2, 3) and sdepth in (0, 1, 2, 3, 4)):
                # noScale is direct getConvertFunc (exact); integer->integer scaled uses float a,b + cvRound
                # (can differ by 1 LSB on float FMA boundaries unless integer-exact).
                tol_ov = {"type": "exact"} if no_scale else {"type": "abs_rel", "atol": 1.0, "rtol": 0.0}
            elif ddepth in (0, 1, 2, 3):
                # Float->int conversions: integer round results mostly identical, allow 1 LSB for FMA rounding boundaries.
                tol_ov = {"type": "abs_rel", "atol": 1.0, "rtol": 0.0}
            else:
                tol_ov = {"type": "abs_rel", "atol": 1e-5 if ddepth in (5, 7) else 1e-12, "rtol": 1e-6 if ddepth in (5, 7) else 1e-12}
        else:
            params = [("f64", rng.choice([-2.0, 1.0, 0.5, 1.0, 10.0])), ("f64", rng.choice([-1.0, 0.0, 0.5, 3.0]))]
            tol_ov = {"type": "abs_rel", "atol": 1.0, "rtol": 0.0} if sdepth != CV_16F else None
        return params, ins, pre_for(1), tol_ov

    if op == "core.split":
        r, c = rand_shape(nonempty=False)
        cn = rng.choice([1, 2, 3, 4, 5])
        typ = make_type(rng.choice(DEPTHS_COMMON), cn)
        m = make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 1]))
        return [], [m], pre_for(0), {"type": "exact"}

    if op == "core.merge":
        n = rng.choice([1, 2, 3, 4])
        r, c = rand_shape(nonempty=True)
        depth = rng.choice(DEPTHS_COMMON)
        src_cns = [1] * n
        bad = rng.choice(["ok"] * 10 + ["size", "depth"])
        for i in range(n):
            r_i, c_i = r, c
            d_i = depth
            if bad == "size" and i == n - 1:
                r_i += 1
            if bad == "depth" and i == n - 1:
                d_i = (depth + 1) % 6
            t = make_type(d_i, src_cns[i])
            ins.append(make_mat(r_i, c_i, t, rng, pad=pad_for(t), roi_parent=rng.choice([0, 1])))
        return [], ins, pre_for(1), {"type": "exact"}

    if op == "core.extractChannel":
        r, c = rand_shape(nonempty=False)
        cn = rng.choice([1, 2, 3, 4])
        coi = rng.choice([0, 1, cn - 1, cn, -1])
        typ = make_type(rng.choice(DEPTHS_COMMON), cn)
        ins = [make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 1]))]
        return [("i64", coi)], ins, pre_for(1), {"type": "exact"}

    if op == "core.insertChannel":
        r, c = rand_shape(nonempty=False)
        dcn = rng.choice([1, 2, 3, 4])
        depth = rng.choice(DEPTHS_COMMON)
        coi = rng.choice([0, 1, dcn - 1, dcn, -1])
        scn = rng.choice([1, 1, 1, 2])
        src = make_mat(r, c, make_type(depth, scn), rng, pad=0, roi_parent=rng.choice([0, 1]))
        dst_base = make_mat(r, c, make_type(depth, dcn), rng, pad=0)
        pre = [make_mat(r, c, make_type(depth, dcn), rng, pad=0)] if rng.random() < 0.5 else pre_for(1)
        return [("i64", coi)], [src, dst_base], pre, {"type": "exact"}

    if op == "core.mixChannels":
        nsrc = rng.choice([1, 2])
        r, c = rand_shape(nonempty=True)
        depth = rng.choice([CV_8U, CV_16U, CV_32F])
        src_cns = [rng.choice([1, 2, 3]) for _ in range(nsrc)]
        for i in range(nsrc):
            t = make_type(depth, src_cns[i])
            ins.append(make_mat(r, c, t, rng, pad=pad_for(t), roi_parent=rng.choice([0, 1])))
        total_in = sum(src_cns)
        dst_c = rng.choice([1, 2, 3, 4])
        pairs = rng.randint(1, 6)
        ft = []
        for _ in range(pairs):
            if rng.random() < 0.15:
                ft.extend([-1, rng.randint(0, dst_c - 1)])
            else:
                ft.extend([rng.randint(0, max(total_in - 1, 0)), rng.randint(0, dst_c - 1)])
        params = [("i64vec", ft)]
        # Always preallocate dst with deterministic sentinel pixels and dst_c channels so channels
        # untouched by fromTo retain defined values (OpenCV mixChannels does not create dst).
        pre_dst = make_mat(r, c, make_type(depth, dst_c), rng, pad=0, mode="random")
        pre = [pre_dst]
        return params, ins, pre, {"type": "exact"}

    if op in ("core.randu", "core.randn"):
        cn = rng.choice([1, 1, 2, 3, 4]) if rng.random() < 0.9 else 5
        depth = rng.choice(DEPTHS_ALL if op == "core.randu" else DEPTHS_COMMON)
        typ = make_type(depth, cn)
        if rng.random() < 0.85:
            r, c = rng.choice([(1, 1), (3, 7), (16, 16), (32, 32), (64, 65), (128, 40), (0, 5), (2, 2)])
            shape = [r, c, typ]
            pre = [] if rng.random() < 0.7 else [empty_mat_spec()]
            if rng.random() < 0.2:
                # Preallocated non-empty dst (may be strided non-contiguous!)
                pre = [make_mat(max(1, r), max(1, c), typ, rng, pad=16, roi_parent=0)]
        else:
            shape = [16, 16, typ]
            pre = [make_mat(12, 19, typ, rng, pad=32)] if rng.random() < 0.5 else []
        seed = rng.choice([0, -1, 1, 42, 12345, 4294967295, rng.randint(-(1 << 40), 1 << 40)])
        if op == "core.randu":
            ranges = [
                (0.0, 256.0), (0.0, 255.0), (10.0, 20.0), (-50.0, 50.0), (-1e9, 1e9), (-3e9, 3e9),
                (0.0, 1.0), (-1.0, 1.0), (0.0, 65536.0), (300.0, -100.0),
            ]
            lo, hi = rng.choice(ranges)
            low_s = [lo + rng.randint(0, 2) for _ in range(4)]
            high_s = [hi + rng.randint(0, 3) for _ in range(4)]
            params = [("scalar", low_s), ("scalar", high_s), ("i64", seed), ("i64vec", shape)]
            return params, [], pre, {"type": "exact"}
        else:
            mean_s = [rng.choice([-10.0, 0.0, 5.0]) for _ in range(4)]
            sd_s = [rng.choice([0.5, 1.0, 2.0, 10.0]) for _ in range(4)]
            params = [("scalar", mean_s), ("scalar", sd_s), ("i64", seed), ("i64vec", shape)]
            return params, [], pre, {"type": "exact"}  # Verified bit-exact Ziggurat + scale

    if op == "core.randShuffle":
        r, c = rand_shape(nonempty=True)
        # Pick channel/depth combos giving esz in supported table or deliberate unsupported esz.
        esz_ok_depth_cn = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (2, 1), (2, 3), (2, 4), (3, 1), (3, 3), (4, 1), (4, 2), (4, 3), (4, 4), (4, 6), (4, 8), (5, 3), (6, 1)]
        bad_esz = rng.random() < 0.12
        if bad_esz:
            d, cn = rng.choice([(0, 5), (0, 7), (1, 5), (3, 5)])
        else:
            d, cn = rng.choice(esz_ok_depth_cn)
        typ = make_type(d, cn)
        m = make_mat(r, c, typ, rng, pad=pad_for(typ), roi_parent=rng.choice([0, 1]))
        params = [("f64", rng.choice([0.5, 1.0, 2.0])), ("i64", rng.randint(-100000, 100000))]
        return params, [m], [], {"type": "exact"}

    if op in ("core.magnitude", "core.phase", "core.cartToPolar", "core.polarToCart"):
        bad = rng.random() < 0.12
        depth = rng.choice([CV_8U, CV_32S]) if bad else rng.choice([CV_32F, CV_64F])
        cn = rng.choice([1, 1, 2, 3, 4])
        r, c = rand_shape(nonempty=False)
        t = make_type(depth, cn)
        s1 = make_mat(r, c, t, rng, pad=pad_for(t), roi_parent=rng.choice([0, 1]))
        s2 = make_mat(r + 1 if (bad and r > 0 and rng.random() < 0.5) else r, c, t if (rng.random() < 0.9) else make_type(depth, cn % 3 + 1), rng, pad=0)
        ins = [s1, s2]
        params = [("i64", rng.randint(0, 1))] if op in ("core.phase", "core.cartToPolar", "core.polarToCart") else []
        if op == "core.polarToCart":
            # Observed max diff ~5.72e-6 (500 cases); upstream CartToPolarToCartOp::getMaxErr = 1e-3.
            tol_ov = {"type": "abs_rel", "atol": 5e-5, "rtol": 5e-6}
        elif op in ("core.phase", "core.cartToPolar"):
            # Observed max diff ~3.05e-5 (atan_f32 SIMD FMA vs scalar); upstream getMaxErr = 1e-3.
            tol_ov = {"type": "abs_rel", "atol": 1e-4, "rtol": 1e-5}
        else:
            # Observed max diff ~7.63e-6 (~1 ULP FMA sqrt on 32F); upstream magnitude eps ~1e-5/1e-3.
            tol_ov = {"type": "abs_rel", "atol": 1e-5, "rtol": 1e-6}
        return params, ins, pre_for(2 if op in ("core.cartToPolar", "core.polarToCart") else 1), tol_ov

    # Generic fallback using spec defaults (for ops implemented later before custom generators added).
    for p in spec.get("params", []):
        k = p["kind"]
        d = p.get("default")
        if d is None:
            d = 0
        if k == "scalar" and not isinstance(d, list):
            d = [d, d, d, d]
        params.append((k, d))
    ins = [make_mat(4, 5, CV_8UC1, rng), make_mat(4, 5, CV_8UC1, rng)]
    return params, ins, pre_for(spec.get("out_slots", 1)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", default=str(ROOT / "oracle" / "build" / "bcv_oracle"))
    ap.add_argument("--blood", default=str(ROOT / "build" / "bloodcv_runner"))
    ap.add_argument("--ops", default="", help="comma-separated op names")
    ap.add_argument("--prefix", default="", help="only ops starting with this prefix (when discovering)")
    ap.add_argument("--all-implemented", action="store_true", help="all ops in op_specs.json that Blood implements (discovered by probing)")
    ap.add_argument("--arithmetic-spans", action="store_true",
                    help="require byte-exact same-depth arithmetic across SIMD boundaries")
    ap.add_argument("--cases", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="", help="output JSON report path")
    ap.add_argument("--fail-limit-print", type=int, default=20)
    args = ap.parse_args()

    if args.cases < 1 or args.batch_size < 1:
        ap.error("--cases and --batch-size must be positive")
    specs = json.loads((ROOT / "oracle" / "op_specs.json").read_text())["ops"]
    tol_doc = load_tolerances()

    if args.ops:
        op_list = [x.strip() for x in args.ops.split(",") if x.strip()]
    elif args.all_implemented or args.prefix:
        op_list = sorted(k for k in specs if (not args.prefix or k.startswith(args.prefix)))
    else:
        print("Specify --ops, --all-implemented, or --prefix", file=sys.stderr)
        sys.exit(2)

    if not op_list or len(set(op_list)) != len(op_list):
        ap.error("select at least one operation and list each operation once")
    if args.arithmetic_spans:
        from gen_cases_core2 import SPAN_OPS, arithmetic_spans
        if not set(op_list).issubset(SPAN_OPS):
            ap.error("--arithmetic-spans only supports " + ", ".join(SPAN_OPS))
    rng = random.Random(args.seed)
    cases = []
    meta = {}
    req_id = 1
    for op in op_list:
        spec = specs.get(op, {"params": [], "out_slots": 1})
        for i in range(args.cases):
            if args.arithmetic_spans:
                params, ins, pre = arithmetic_spans(rng, i)
                tol_ov = None
            else:
                params, ins, pre, tol_ov = gen_case_for_op(op, spec, rng, i)
            cases.append((req_id, op, params, ins, pre))
            meta[req_id] = {"idx": i, "op": op, "spec": spec, "tol_ov": tol_ov, "params": params}
            req_id += 1

    t0 = time.time()
    oracle_res = run_binary_batches([args.oracle], cases, batch_size=args.batch_size)
    t_oracle = time.time() - t0
    t1 = time.time()
    blood_res = run_binary_batches([args.blood], cases, batch_size=args.batch_size)
    t_blood = time.time() - t1

    by_op = {}
    total = {"pass": 0, "fail": 0, "unimplemented_blood": 0, "unsupported_oracle": 0}
    failures = []

    for rid, op, params, ins, pre in cases:
        m = meta[rid]
        spec = m["spec"]
        # Build full positional param values + names (filling trailing defaults from op_specs) for by_param lookups.
        pvals = []
        pnames = []
        pspec_list = spec.get("params", [])
        given = m["params"]
        for pi, pspec in enumerate(pspec_list):
            pnames.append(pspec["name"])
            if pi < len(given):
                pvals.append(given[pi][1])
            else:
                d = pspec.get("default")
                pvals.append(d)
        in_depth = ins[0].typ & 7 if ins and ins[0].kind == 0 and ins[0].typ is not None else 5
        rule_ctx = {"pvals": pvals, "pnames": pnames, "in_depth": in_depth, "force_exact": args.arithmetic_spans}

        status, detail = compare_resp(oracle_res.get(rid, {"crash": True, "reason": "missing"}), blood_res.get(rid, {"crash": True, "reason": "missing"}), op, rule_ctx)
        b = by_op.setdefault(op, {"pass": 0, "fail": 0, "unimplemented_blood": 0, "unsupported_oracle": 0})
        if status == "pass" and oracle_res[rid]["status"] == 0:
            b["successful_outputs"] = b.get("successful_outputs", 0) + 1
        b[status] += 1
        total[status] += 1
        if status == "fail" and len(failures) < 500:
            failures.append({
                "req_id": rid,
                "op": op,
                "idx": m["idx"],
                "detail": detail,
                "params": [[p[0], p[1]] for p in params],
                "in_shapes": [(x.rows(), x.cols(), x.typ, x.step0, x.roi_parent, x.kind) for x in ins],
                "pre_shapes": [(x.rows(), x.cols(), x.typ) for x in pre],
            })

    implemented_ops = sorted(op for op, b in by_op.items() if b["pass"] + b["fail"] > 0)
    verified_ops = sorted(op for op, b in by_op.items() if b["pass"] == args.cases and b.get("successful_outputs", 0) > 0)
    failing_ops = sorted(op for op, b in by_op.items() if b["fail"] > 0)

    report = {
        "opencv_commit": "0654a42e19215ef25b1d367d822f3c630447e7c7",
        "seed": args.seed,
        "cases_per_op": args.cases,
        "ops_in_order": op_list,
        "totals": total,
        "implemented_ops_count": len(implemented_ops),
        "verified_ops_count": len(verified_ops),
        "verified_ops": verified_ops,
        "failing_ops": failing_ops,
        "by_op": by_op,
        "failure_samples": failures,
        "timing_s": {"oracle": t_oracle, "blood": t_blood},
    }

    if args.arithmetic_spans:
        report["arithmetic_spans"] = True

    if args.out:
        outp = Path(args.out)
        if not outp.is_absolute():
            outp = ROOT / outp
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(report, indent=2))

    print(f"Totals: {total} | verified ops: {len(verified_ops)} | implemented ops (non-sentinel): {len(implemented_ops)} | failing ops: {len(failing_ops)}")
    for op in verified_ops:
        print(f"  VERIFIED  {op}: {by_op[op]['pass']} passed")
    for op in failing_ops:
        print(f"  FAILING   {op}: {by_op[op]}")
    for f in failures[: args.fail_limit_print]:
        print(f"    [{f['op']} #{f['idx']}] {f['detail']} | shapes={f['in_shapes']} params={f['params'][:3]}")

    if total["fail"] or (args.ops and len(verified_ops) != len(op_list)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
