"""Verbatim reference lookup from docs/TOLERANCES.md (Audit worker verified)."""
import json, math

from pathlib import Path as _P
DATA = json.load(open(str(_P(__file__).resolve().parent.parent / "docs" / "tolerances.json")))
DEPTH_TO_KEY = {0: "8u", 1: "8s", 2: "16u", 3: "16s", 4: "32s", 5: "32f", 6: "64f", 7: "16f"}
INT_DEPTHS = {0, 1, 2, 3, 4}  # CV_8U, CV_8S, CV_16U, CV_16S, CV_32S

def is_tol_obj(d):
    return isinstance(d, dict) and "type" in d

def from_by_dtype(bd, depth_code):
    if not bd:
        return None
    dkey = DEPTH_TO_KEY.get(depth_code, "float")
    cls = "int" if depth_code in INT_DEPTHS else "float"
    for k in (dkey, cls, "default"):
        if k in bd and is_tol_obj(bd[k]):
            return bd[k]
    return None

def find_tolerance(op_name, out_typ=None, params=None, param_names=None,
                   for_scalars=False, input_depth_code=None):
    """Return ('metric', tol_obj) for successful outputs, or ('roundtrip', entry).
    Must ONLY be called after status comparison has passed (both sides status == 0).
    For scalar-only checks pass for_scalars=True. For n_ints compare exact separately.
    """
    ops = DATA["ops"]
    entry = ops.get(op_name) or ops.get(DATA["aliases"].get(op_name))

    # 1. Special comparison mode override (imgcodecs.imencode compressed formats)
    if entry and entry.get("comparison_mode_override") == "roundtrip_decode_then_compare":
        return ("roundtrip", entry)

    # 2. Op-level param override -> tolerance object or by_dtype dict
    if entry and params is not None and param_names and "by_param" in entry:
        bp = entry["by_param"]
        if bp["param"] in param_names:
            pv = params[param_names.index(bp["param"])]
            vals = bp["values"]
            cand_keys = [str(pv)]
            if isinstance(pv, (int, float)) and not isinstance(pv, bool) and float(pv).is_integer():
                cand_keys.extend([str(int(pv)), f"{float(pv):.1f}"])
            hit = next((vals[k] for k in cand_keys if k in vals), None)
            if hit is not None:
                if is_tol_obj(hit):
                    return ("metric", hit)
                r = from_by_dtype(hit, out_typ if out_typ is not None else (input_depth_code or 5))
                if r is not None:
                    return ("metric", r)

    # 3. Scalar returns (n_scalars)
    if for_scalars:
        if entry and "scalars" in entry:
            return ("metric", entry["scalars"])
        d = input_depth_code if input_depth_code is not None else 5
        r = entry and from_by_dtype(entry.get("by_dtype"), d)
        if r is not None:
            return ("metric", r)
        return ("metric", DATA["default"])

    # 4. Matrix output: select by OUTPUT matrix depth
    depth_code = (out_typ & 7) if out_typ is not None else (input_depth_code if input_depth_code is not None else 5)
    is_int = depth_code in INT_DEPTHS

    if entry:
        r = from_by_dtype(entry.get("by_dtype"), depth_code)
        if r is not None:
            return ("metric", r)
        if is_tol_obj(entry):
            return ("metric", entry)

    mod_name = op_name.split(".", 1)[0]
    mod = DATA["modules"].get(mod_name)
    if mod:
        r = from_by_dtype(mod.get("by_dtype"), depth_code)
        if r is not None:
            return ("metric", r)
        if is_tol_obj(mod):
            return ("metric", mod)

    return ("metric", DATA["int_default"] if is_int else DATA["default"])

