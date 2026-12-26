#!/usr/bin/env python3
"""Generate BloodCV's upstream OpenCV 4.14.0 inventory and parity matrix data.

Reads pinned OpenCV headers (READ ONLY), CMake module declarations, upstream
GoogleTest / perf tests, and OpenCV's own header parser (hdr_parser.py).
Writes deterministic JSON files under inventory/ and refreshes PORTING.md.

Usage:
  python3 tools/gen_inventory.py                 # full regeneration
  python3 tools/gen_inventory.py --update-status # merge status_*.json + render PORTING.md (<5s)
"""
from __future__ import annotations

import argparse
import ast
import bisect
import contextlib
import glob
import io
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO / "tools"
INVENTORY_DIR = REPO / "inventory"

LOCK = json.loads((REPO / "upstream.lock.json").read_text())
OPENCV_SRC = Path(LOCK["opencv"]["checkout"])
OPENCV_BUILD = Path(LOCK["opencv"]["build_dir"])
OPENCV_COMMIT = LOCK["opencv"]["commit"]
OPENCV_VERSION = LOCK["opencv"]["tag"]
BLOOD_COMMIT = LOCK["blood"]["commit"]
BLOOD_VERSION = LOCK["blood"]["compiler_version"]

HDR_PARSER_DIR = OPENCV_SRC / "modules" / "python" / "src2"
sys.path.insert(0, str(HDR_PARSER_DIR))
import hdr_parser  # noqa: E402

CXX_MODULES = [
    "core", "imgproc", "imgcodecs", "videoio", "highgui", "video", "photo", "ml",
    "features2d", "flann", "calib3d", "objdetect", "stitching", "dnn", "gapi",
]
TEST_FRAMEWORK_MODULE = "ts"
FEATURE_MODULES = CXX_MODULES + [TEST_FRAMEWORK_MODULE]
LANGUAGE_BINDING_MODULES = {"java", "js", "objc", "python"}
CLASSIFICATION = {}
for _m in CXX_MODULES:
    CLASSIFICATION[_m] = "cxx_library"
CLASSIFICATION["ts"] = "test_framework"
CLASSIFICATION["world"] = "umbrella"
for _m in LANGUAGE_BINDING_MODULES:
    CLASSIFICATION[_m] = "language_binding"

ALLOWED_STATUSES = {
    "pending", "in_progress", "implemented_unverified", "verified", "blocked", "not_applicable",
}
KIND_ORDER = {
    "class": 0, "struct": 1, "method": 2, "function": 3,
    "enum": 4, "constant": 5, "typedef": 6,
}
TS_NOTE = "test framework module; BloodCV uses native tests + Python differential harness"
PLATFORM_NOTE = "platform backend API (OpenCL/CUDA disabled in pinned reference build)"

CMAKE_KEYWORDS = {
    "REQUIRED", "OPTIONAL", "PRIVATE_REQUIRED", "PRIVATE_OPTIONAL", "WRAP",
}


# ---------------------------------------------------------------------------
# Safe constant / preprocessor expression evaluation
# ---------------------------------------------------------------------------

_SUFFIX_INT = re.compile(r"\b(0[xX][0-9a-fA-F]+|[0-9]+)(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?)\b")
_SUFFIX_FLT = re.compile(r"\b((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)[fFlL]?\b")


def _clean_cpp_expr(expr: str) -> str:
    s = expr.strip()
    s = _SUFFIX_INT.sub(r"\1", s)
    s = _SUFFIX_FLT.sub(r"\1", s)
    # strip simple C-style scalar casts like (int), (unsigned int), (uchar)
    s = re.sub(
        r"\(\s*(?:unsigned\s+|signed\s+)?(?:int|char|short|long|size_t|uchar|uint\d+_t|int\d+_t)\s*\)",
        "",
        s,
    )
    s = s.replace("true", "1").replace("false", "0").replace("NULL", "0")
    return s


_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: (
        (lambda q: -q if (a < 0) != (b < 0) else q)(abs(a) // abs(b))
        if isinstance(a, int) and isinstance(b, int)
        else a / b
    ),
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.LShift: lambda a, b: a << b,
    ast.RShift: lambda a, b: a >> b,
    ast.BitAnd: lambda a, b: a & b,
    ast.BitOr: lambda a, b: a | b,
    ast.BitXor: lambda a, b: a ^ b,
}
_ALLOWED_UNARY = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a, ast.Invert: lambda a: ~a}


def eval_ast_numeric(node: ast.AST, env: dict):
    if isinstance(node, ast.Expression):
        return eval_ast_numeric(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("non-numeric constant")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        a = eval_ast_numeric(node.left, env)
        b = eval_ast_numeric(node.right, env)
        return _ALLOWED_BINOPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](eval_ast_numeric(node.operand, env))
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise KeyError(node.id)
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def eval_cpp_const(expr: str, env: dict):
    """Evaluate a C++ integer/float constant expression with restricted AST semantics."""
    if expr is None:
        raise ValueError("empty expr")
    s = _clean_cpp_expr(expr)
    if not s or '"' in s or "'" in s:
        raise ValueError("string/char literal or empty")
    # Rewrite C++ scope resolution a::b::C into lookup-friendly identifiers.
    def _scope_repl(m):
        tok = m.group(0)
        key = tok.replace("::", "__")
        if key in env:
            return key
        tail = tok.split("::")[-1]
        if tail in env:
            return tail
        return tail
    s = re.sub(r"\b[A-Za-z_]\w*(?:::[A-Za-z_]\w*)+\b", _scope_repl, s)
    tree = ast.parse(s, mode="eval")
    val = eval_ast_numeric(tree, env)
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError("non-finite")
    return val


_ORIG_COND_EVAL = hdr_parser.evaluate_conditional_inclusion_directive


def safe_conditional_eval(directive, preprocessor_definitions):
    """Safe replacement for hdr_parser's #if evaluator (undefined identifiers -> 0)."""
    merged = dict(preprocessor_definitions or {})
    try:
        return _ORIG_COND_EVAL(directive, merged)
    except Exception:
        pass
    s = directive.strip()
    s = re.sub(r"^#(if|elif)\s+", "", s)
    s = re.sub(
        r"\bdefined\s*(?:\(\s*(\w+)\s*\)|(\w+))",
        lambda m: "1" if (m.group(1) or m.group(2)) in merged else "0",
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!\s*(?!=)", " not ", s)
    s = re.sub(r"\b(?!and\b|or\b|not\b)[A-Za-z_]\w*\b", lambda m: str(merged.get(m.group(0), 0)), s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


hdr_parser.evaluate_conditional_inclusion_directive = safe_conditional_eval


# ---------------------------------------------------------------------------
# Naming helpers (snake_case / UpperCamel, acronym aware)
# ---------------------------------------------------------------------------

_OP_NAMES = {
    "+": "plus", "-": "minus", "*": "mul", "/": "div", "%": "mod",
    "==": "eq", "!=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge",
    "<<": "shl", ">>": "shr", "&": "bitand", "|": "bitor", "^": "bitxor",
    "()": "call", "[]": "index",
}


def to_snake(name: str) -> str:
    s = name.strip()
    if s.startswith("operator"):
        op = s[len("operator"):].strip()
        if op in _OP_NAMES:
            s = "operator_" + _OP_NAMES[op]
        else:
            s = "operator_" + op
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if s and s[0].isdigit():
        s = "_" + s
    return s.lower() or "value"


def to_upper_camel(name: str) -> str:
    raw = name.strip()
    trailing = raw.endswith("_")
    sn = to_snake(raw)
    parts = [p for p in sn.split("_") if p]
    out = "".join(p.capitalize() for p in parts) or "Type"
    if trailing and not out.endswith("_"):
        out += "_"
    return out


def upper_const(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    return s.upper()


# ---------------------------------------------------------------------------
# Subclass of OpenCV hdr_parser.CppHeaderParser
# ---------------------------------------------------------------------------

class BloodHeaderParser(hdr_parser.CppHeaderParser):
    """Runs hdr_parser's parse loop / access control and records clean C++ metadata."""

    def __init__(self, hname: str, preproc_defs: dict):
        super().__init__(generate_umat_decls=False, generate_gpumat_decls=False,
                         preprocessor_definitions=dict(preproc_defs))
        self.hname = hname
        self.records = []
        self.enums = []
        self.hdr_parser_decl_count = 0

    def get_dotted_name(self, name):
        try:
            return super().get_dotted_name(name)
        except SystemExit:
            return name

    def parse_arg(self, arg_str, argno):
        try:
            return super().parse_arg(arg_str, argno)
        except SystemExit:
            return arg_str.strip(), "arg", [], argno

    def parse_func_decl(self, decl_str, mat="Mat", docstring=""):
        try:
            return super().parse_func_decl(decl_str, mat=mat, docstring=docstring)
        except SystemExit:
            return []

    def _safe_super_stmt(self, stmt, end_token, mat, docstring):
        try:
            return super().parse_stmt(stmt, end_token, mat=mat, docstring=docstring)
        except SystemExit:
            if end_token == "{" and stmt.startswith(("class", "struct")):
                m = re.match(r"(?:class|struct)\s+(?:[A-Z_]+\s+)*([A-Za-z_]\w*)", stmt)
                cname = m.group(1) if m else "UnknownBlock"
                return stmt.split()[0], cname, True, ["class " + cname, "", [], [], None, docstring]
            return ("", "", False, None) if end_token == ";" else ("block", "", False, None)

    def parse_stmt(self, stmt, end_token, mat="Mat", docstring=""):
        stack = [[b[0], b[1], b[2], b[3]] for b in self.block_stack]
        in_active = bool(stack[-1][2])
        is_public = bool(stack[-1][3])

        # 1) typedef / using-alias (hdr_parser skips typedefs in parse_stmt)
        if end_token == ";" and in_active and is_public:
            if stmt.startswith("typedef ") or (stmt.startswith("using ") and not stmt.startswith("using namespace")):
                rec = self._extract_typedef(stmt, stack)
                if rec:
                    self.records.append(rec)
                return ("", "", False, None)

        # 2) templates: strip template<...> prefix for class/struct & function declarations
        stmt_for_super = stmt
        template_prefix = False
        if stmt.startswith("template"):
            rest = self._strip_template_head(stmt)
            if rest and end_token == "{" and rest.startswith(("class ", "struct ")) and in_active and is_public:
                stmt_for_super = rest
                template_prefix = True
                res = self._safe_super_stmt(stmt_for_super, end_token, mat, docstring)
                if res and res[0] in ("class", "struct") and res[1]:
                    self._record_class(rest, res[0], res[1], stack, True)
                return res
            if rest and end_token in (";", "{") and "(" in rest:
                stmt_for_super = rest
                template_prefix = True
            elif end_token == "{":
                # non-class template block (e.g. template specialization body): let super skip it
                res = self._safe_super_stmt(stmt, end_token, mat, docstring)
                return res
            else:
                res = self._safe_super_stmt(stmt, end_token, mat, docstring)
                return res

        # 3) enum closing: super().parse_stmt returns context enum, name, False, decl
        if end_token == "}" and stack[-1][0].startswith("enum"):
            enum_decl = None
            try:
                enum_decl = self._parse_enum_body(stmt, stack)
            except Exception:
                enum_decl = None
            if enum_decl is not None:
                self.enums.append(enum_decl)
            # Keep hdr_parser's enum result for block cleanup
            return self._safe_super_stmt(stmt, end_token, mat, docstring)

        res = self._safe_super_stmt(stmt_for_super, end_token, mat, docstring)
        if not in_active or not is_public:
            return res

        if end_token == "{" and stmt_for_super.startswith(("class ", "struct ")):
            if res and res[0] in ("class", "struct") and res[1]:
                self._record_class(stmt_for_super, res[0], res[1], stack, template_prefix)
            return res

        if end_token in (";", "{") and "(" in stmt_for_super:
            rec = self._extract_function(stmt_for_super, stack)
            if rec:
                self.records.append(rec)
        return res

    @staticmethod
    def _strip_template_head(stmt: str) -> str:
        p = stmt.find("<")
        if p < 0:
            return ""
        depth = 0
        for i in range(p, len(stmt)):
            if stmt[i] == "<":
                depth += 1
            elif stmt[i] == ">":
                depth -= 1
                if depth == 0:
                    return stmt[i + 1:].strip()
        return ""

    def _ns_and_class(self, stack, include_top_class=True):
        upto = stack if include_top_class else stack[:-1]
        ns_parts = []
        for b in upto:
            if b[0] == "namespace" and b[1]:
                for piece in re.split(r"::|\.", b[1]):
                    if piece and piece not in ns_parts:
                        ns_parts.append(piece)
        cls_b = None
        for b in upto:
            if b[0] in ("class", "struct") and b[2]:
                cls_b = b[1]
        cls_full = None
        if cls_b:
            mcs = re.search(r"([A-Za-z_]\w*)", cls_b)
            short_cls = mcs.group(1) if mcs else cls_b
            short_cls_out = short_cls
            cls_full = ("::".join(ns_parts) + "::" + short_cls) if ns_parts else short_cls
        else:
            short_cls_out = None
        ns_str = "::".join(ns_parts)
        return ns_str, cls_full, short_cls_out

    def _record_class(self, stmt, kind, raw_name, stack, is_template):
        ns_str, _, _ = self._ns_and_class(stack, include_top_class=True)
        msc = re.search(r"([A-Za-z_]\w*)", raw_name)
        short_cls = msc.group(1) if msc else raw_name
        if not re.match(r"^[A-Za-z_]\w*$", short_cls):
            return
        # Extract base classes if present (for documentation/signature)
        sig_stmt = clean_export_macros(stmt)
        bases = ""
        cm = re.search(r"\s:\s*(.+)$", sig_stmt)
        if cm and ":" not in stmt.split("{")[0][:8]:
            # Only inheritance colon outside template angle list (approx: after class name)
            cm2 = re.search(r"\b" + re.escape(short_cls) + r"\b\s*:\s*(.+)$", sig_stmt)
            if cm2:
                bases = ": " + cm2.group(1).strip()
        qual = f"{ns_str}::{short_cls}" if ns_str else short_cls
        notes = []
        if is_template:
            notes.append("C++ class template declaration")
        self.records.append({
            "kind": "class" if kind == "class" else "struct",
            "cpp_name": short_cls,
            "namespace": ns_str,
            "class_name": None,
            "qualified_name": qual,
            "signature": f"{kind} {short_cls}" + (f" {bases}" if bases else ""),
            "defaults": [],
            "enum_value": None,
            "enum_name": None,
            "base_notes": notes,
        })

    def _extract_typedef(self, stmt, stack):
        ns_str, cls_full, _ = self._ns_and_class(stack)
        s = clean_export_macros(stmt).strip()
        name = None
        underlying = s
        if s.startswith("using "):
            m = re.match(r"using\s+([A-Za-z_]\w*)\s*=\s*(.+)$", s)
            if not m:
                return None
            name, underlying = m.group(1), m.group(2).strip()
        else:
            if "(" in s and "*" in s:
                # function pointer typedef: typedef void (*Name)(args)
                m = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)", s)
                if m:
                    name = m.group(1)
            if not name:
                body = s[len("typedef"):].strip()
                # struct Foo { ... } Name; or plain typedef Type Name;
                body = re.sub(r"^(?:struct|class|enum)\s+", "", body)
                m = re.match(r"^(.+?)([A-Za-z_]\w*)$", body)
                if not m:
                    return None
                left, name = m.group(1), m.group(2)
                underlying = (left + " " + name).strip()
            else:
                underlying = s[len("typedef"):].strip()
        if not name or not re.match(r"^[A-Za-z_]\w*$", name):
            return None
        qual = f"{ns_str}::{name}" if ns_str else name
        sig = clean_type_string(underlying)
        notes = [f"typedef target: {sig}"]
        return {
            "kind": "typedef",
            "cpp_name": name,
            "namespace": ns_str,
            "class_name": cls_full,
            "qualified_name": qual,
            "signature": f"typedef {sig} {name}" if not stmt.startswith("using ") else stmt_clean(stmt),
            "defaults": [],
            "enum_value": None,
            "enum_name": None,
            "base_notes": notes,
        }

    def _extract_function(self, stmt, stack):
        s = clean_export_macros(stmt).strip()
        if s.startswith(("typedef", "using ", "static_assert", "namespace ", "return ", "enum ")):
            return None
        # Find args opening '('
        op_m = re.search(r"\boperator\s*\(\s*\)\s*\(", s)
        if op_m:
            args_open = s.rfind("(", op_m.start(), op_m.end())
        else:
            # Skip operator() name parens
            op_pos = s.find("operator")
            args_open = s.find("(")
            if op_pos >= 0 and op_pos < args_open:
                after_op = s[op_pos + len("operator"):].lstrip()
                if after_op.startswith("("):
                    # could be operator() followed by (args), or operator (args)
                    close1 = match_paren(s, s.find("(", op_pos))
                    if close1 >= 0 and s[close1 + 1:].lstrip().startswith("("):
                        args_open = s.find("(", close1 + 1)
        if args_open < 0:
            return None
        args_close = match_paren(s, args_open)
        if args_close < 0:
            return None  # truncated fragment (e.g. default arg brace initializers)

        decl_start = s[:args_open].strip()
        args_raw = s[args_open + 1:args_close].strip()
        tail = s[args_close + 1:].strip()
        suffix_parts = []
        for w in ("const", "noexcept", "override", "final"):
            if re.search(r"\b" + w + r"\b", tail.split(":")[0].split("=")[0]):
                suffix_parts.append(w)
        suffix = (" " + " ".join(suffix_parts)) if suffix_parts else ""

        # Strip declarator prefixes
        ds = decl_start
        ds = re.sub(r"^(?:(?:static|inline|virtual|explicit|friend|constexpr|consteval|CV_CONSTEXPR)\s+)+", "", ds).strip()

        # Operator name handling in decl_start
        if "operator" in ds:
            op_idx = ds.rfind("operator")
            ret = ds[:op_idx].strip()
            cpp_name = re.sub(r"\s+", " ", ds[op_idx:].strip())
            cpp_name = re.sub(r"^operator\s+(?=[+\-*/%&|^~!=<>\[\]()])", "operator", cpp_name)
            cpp_name = cpp_name.replace("operator (", "operator(")
        else:
            # last token is function name (may be prefixed by * or &)
            m = re.search(r"([*&\s]*~?[A-Za-z_]\w*(?:::[~A-Za-z_]\w*)*)$", ds)
            if not m:
                return None
            name_tok = m.group(1).strip()
            ret = ds[:m.start(1)].strip()
            cpp_name = name_tok.lstrip("*&").strip()
            ret = (ret + " " + name_tok[: len(name_tok) - len(cpp_name)]).strip() if name_tok[:1] in "*&" else ret

        if not ret and "::" not in cpp_name and "(" not in stmt:
            pass

        ns_str, enclosing_cls_full, enclosing_cls_short = self._ns_and_class(stack)

        # Out-of-line qualified method definition like void Mat::foo(...) inside namespace cv
        if "::" in cpp_name and not cpp_name.startswith("operator"):
            scope, _, bare = cpp_name.rpartition("::")
            cpp_name = bare
            scope_clean = scope.replace("::", "::")
            # scope may be 'cv::Mat' or 'Mat' relative to current ns
            if "::" in scope_clean:
                parts = scope_clean.split("::")
                cls_part = parts[-1]
                scope_ns_parts = parts[:-1]
                ns_str = "::".join(scope_ns_parts)
            else:
                cls_part = scope_clean
            enclosing_cls_short = cls_part
            enclosing_cls_full = f"{ns_str}::{cls_part}" if ns_str else cls_part

        # Validate return type & function name
        if "=" in ret or ";" in ret or "," in ret:
            return None
        if not ret and cpp_name.isupper() and not cpp_name.startswith("~"):
            return None  # macro instantiation without return type (e.g. CV_ENUM_FLAGS(...))
        if not re.match(r"^(~?[A-Za-z_]\w*|operator.*)$", cpp_name):
            return None

        # Constructor / destructor inside class
        class_name = None
        kind = "function"
        if enclosing_cls_full:
            bare_cls = enclosing_cls_short or enclosing_cls_full.split("::")[-1]
            is_ctor = cpp_name == bare_cls and (ret == "" or ret.split()[-1] == bare_cls)
            is_dtor = cpp_name == "~" + bare_cls and (ret == "" or ret.split()[-1] == "~" + bare_cls)
            if is_ctor or is_dtor or ret == "" or cpp_name.startswith("operator"):
                # A member function with empty return type is either ctor/dtor/conversion operator
                kind = "method"
                class_name = enclosing_cls_full
            else:
                # static / ordinary member method -> still a method on the class
                kind = "method"
                class_name = enclosing_cls_full
        elif cpp_name in ("Mat",) and ret == "":
            return None

        if ret in ("typedef", "class", "struct", "enum"):
            return None

        norm_args, defaults, def_notes = normalize_args(args_raw)
        args_sig = ", ".join(norm_args)
        # Signature: 'ret name(args) const' (methods carry class scope via class_name/qualified_name)
        sig_left = (ret + " ") if ret else ""
        signature = f"{sig_left}{cpp_name}({args_sig}){suffix}"
        if kind == "method" and class_name:
            qualified = f"{class_name}::{cpp_name}"
        else:
            qualified = f"{ns_str}::{cpp_name}" if ns_str else cpp_name

        notes = list(def_notes)
        if class_name and class_name.endswith("::" + cpp_name.lstrip("~")) and cpp_name.startswith("~"):
            notes.append("C++ destructor (Blood uses deterministic value ownership)")
        elif class_name and cpp_name == (enclosing_cls_short or ""):
            notes.append("C++ constructor")

        return {
            "kind": kind,
            "cpp_name": cpp_name,
            "namespace": ns_str,
            "class_name": class_name,
            "qualified_name": qualified,
            "signature": signature,
            "defaults": defaults,
            "enum_value": None,
            "enum_name": None,
            "base_notes": notes,
        }

    def _parse_enum_body(self, body_stmt: str, stack):
        # stack top is the enum block itself: [stmt_type ('enum', 'enum class'...), name, ...]
        enum_block = stack[-1]
        enum_kw = enum_block[0]  # 'enum' or 'enum class' or 'enum struct'
        enum_name = enum_block[1]
        if enum_name == "<unnamed>":
            enum_name = ""
        ns_str, cls_full, _ = self._ns_and_class(stack[:-1])
        scoped = enum_kw in ("enum class", "enum struct")
        items = []
        for pair in split_top_level_commas(body_stmt):
            p = pair.strip()
            if not p:
                continue
            # Strip attributes like [[deprecated]]
            p = re.sub(r"\[\[.*?\]\]", "", p).strip()
            eq = find_top_level_char(p, "=")
            if eq >= 0:
                ename = p[:eq].strip()
                expr = p[eq + 1:].strip()
            else:
                ename = p.strip()
                expr = None
            m = re.search(r"([A-Za-z_]\w*)$", ename)
            if not m:
                continue
            ename = m.group(1)
            items.append((ename, expr))
        sig = f"{enum_kw} {enum_name}".strip()
        return {
            "enum_name": enum_name,
            "enum_kw": enum_kw,
            "scoped": scoped,
            "namespace": ns_str,
            "class_name": cls_full,
            "signature": sig,
            "items": items,
        }


# ---------------------------------------------------------------------------
# Text cleaning helpers
# ---------------------------------------------------------------------------

_EXPORT_MACROS_RE = re.compile(
    r"\b(?:CV_EXPORTS_W_MAP|CV_EXPORTS_W_SIMPLE|CV_EXPORTS_W|CV_EXPORTS|"
    r"GAPI_EXPORTS_W_SIMPLE|GAPI_EXPORTS_W|GAPI_EXPORTS|CV_WRAP|GAPI_WRAP|"
    r"CV_OUT|CV_IN_OUT|CV_CDECL|CV_STDCALL|CV_NODISCARD_STD|CV_NORETURN|CV_NOEXCEPT|CV_CONSTEXPR)\b"
)


def clean_export_macros(stmt: str) -> str:
    s = stmt
    # G-API attributes like GAPI_WRAP( something )? Most are token macros; strip known ones cleanly.
    s = re.sub(r"\bCV_EXPORTS_AS\s*\([^()]*\)", "", s)
    s = re.sub(r"\bCV_WRAP_AS\s*\([^()]*\)", "", s)
    s = re.sub(r"\bCV_WRAP_PHANTOM\b", "", s)
    s = re.sub(r"\bCV_WRAP_MAPPABLE\s*\([^()]*\)", "", s)
    s = re.sub(r"\bCV_DEPRECATED(?:_EXTERNAL)?\b", "", s)
    s = _EXPORT_MACROS_RE.sub(" ", s)
    # CV_DEFAULT(x) / CV_WRAP_DEFAULT(x) -> = x
    for _ in range(3):
        s2 = re.sub(r"\bCV_(?:WRAP_)?DEFAULT\s*\(([^()]*)\)", r"= \1", s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\bCV_GAUSSIAN\s*\(", "(", s)
    return " ".join(s.split())


def stmt_clean(s: str) -> str:
    return " ".join(clean_export_macros(s).split())


def clean_type_string(s: str) -> str:
    return " ".join(s.split())


def match_paren(s: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(s)):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_top_level_char(s: str, ch: str) -> int:
    par = ang = br = brk = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == "(":
            par += 1
        elif c == ")":
            par -= 1
        elif c == "[":
            brk += 1
        elif c == "]":
            brk -= 1
        elif c == "{":
            br += 1
        elif c == "}":
            br -= 1
        elif c == "<" and par == 0:
            # Treat '<' after identifier or '>' as template angle (ignore '<<' and '<=')
            nxt = s[i + 1] if i + 1 < len(s) else ""
            prev = s[i - 1] if i > 0 else ""
            if prev not in "<=!" and nxt not in "<=":
                ang += 1
        elif c == ">" and par == 0:
            prv2 = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if ang > 0 and prv2 != "-" and nxt != "=" and nxt != ">":
                ang -= 1
        elif c == ch and par == 0 and br == 0 and brk == 0:
            if ch == "=":
                nxt = s[i + 1] if i + 1 < len(s) else ""
                prv = s[i - 1] if i > 0 else ""
                if nxt == "=" or prv in "<>=!":
                    i += 1
                    continue
            if ch != "," or ang == 0:
                return i
        i += 1
    return -1


def split_top_level_commas(s: str):
    out = []
    start = 0
    while True:
        idx = find_top_level_char(s[start:], ",")
        if idx < 0:
            out.append(s[start:])
            break
        pos = start + idx
        out.append(s[start:pos])
        start = pos + 1
    return out


def normalize_args(args_raw: str):
    args_raw = args_raw.strip()
    if not args_raw or args_raw == "void":
        return [], [], []
    norm_args = []
    defaults = []
    def_names = []
    for raw in split_top_level_commas(args_raw):
        a = clean_export_macros(raw).strip()
        if not a:
            continue
        eq = find_top_level_char(a, "=")
        if eq >= 0:
            lhs = " ".join(a[:eq].strip().split())
            rhs = " ".join(a[eq + 1:].strip().split())
            # strip surrounding parens around simple default expr like (= (0))
            if rhs.startswith("(") and match_paren(rhs, 0) == len(rhs) - 1:
                rhs_inner = rhs[1:-1].strip()
                if rhs_inner:
                    rhs = rhs_inner
            norm_args.append(f"{lhs} = {rhs}")
            defaults.append(rhs)
            idm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", lhs)
            def_names.append((idm.group(1) if idm else lhs) + "=" + rhs)
        else:
            lhs = " ".join(a.split())
            norm_args.append(lhs)
    notes = []
    if defaults:
        notes.append(f"{len(defaults)} default args: " + ", ".join(def_names))
    return norm_args, defaults, notes


# ---------------------------------------------------------------------------
# CMake module parsing & module inventory
# ---------------------------------------------------------------------------

def strip_cmake_comments(text: str) -> str:
    out_lines = []
    for ln in text.splitlines():
        # OpenCV CMake comments are '#' to end of line (no '#' in quoted args here except hex which isn't in module() calls)
        pos = ln.find("#")
        if pos >= 0:
            ln = ln[:pos]
        out_lines.append(ln)
    return "\n".join(out_lines)


def find_macro_calls(text: str, names):
    calls = []
    pattern = re.compile(r"\b(" + "|".join(names) + r")\s*\(")
    for m in pattern.finditer(text):
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        body = text[start:i - 1] if depth == 0 else text[start:]
        tokens = re.findall(r"[A-Za-z0-9_]+|\$\{[A-Za-z0-9_]+\}", body)
        calls.append((m.group(1), tokens))
    return calls


def parse_module_cmake(mod_dir: Path, known_modules: set):
    cm_path = mod_dir / "CMakeLists.txt"
    deps, opt_deps, priv_req, priv_opt, wrap = [], [], [], [], []
    macros_used = []
    if cm_path.exists():
        txt = strip_cmake_comments(cm_path.read_text(errors="ignore"))
        calls = find_macro_calls(txt, ("ocv_add_module", "ocv_define_module"))
        for macro, tokens in calls:
            if macro not in macros_used:
                macros_used.append(macro)
            if not tokens:
                continue
            args = tokens[1:]
            # drop leading INTERNAL / BINDINGS flags (module category flags)
            while args and args[0] in ("INTERNAL", "BINDINGS"):
                args = args[1:]
            section = "REQ_DEPS"
            for tok in args:
                if tok in CMAKE_KEYWORDS:
                    section = tok
                    continue
                if tok == "EXCLUDE_CUDA" or tok.startswith("${"):
                    continue
                short = tok[len("opencv_"):] if tok.startswith("opencv_") else tok
                if section in ("REQ_DEPS", "REQUIRED"):
                    if short not in deps:
                        deps.append(short)
                elif section in ("OPTIONAL", "PRIVATE_OPTIONAL"):
                    if short not in opt_deps:
                        opt_deps.append(short)
                elif section == "PRIVATE_REQUIRED":
                    if short not in priv_req:
                        priv_req.append(short)
                elif section == "WRAP":
                    if tok not in wrap:
                        wrap.append(tok)
    return deps, opt_deps, priv_req, priv_opt, wrap, macros_used


def line_count(path: Path) -> int:
    try:
        data = path.read_bytes()
        return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    except OSError:
        return 0


def topological_sort(names, deps_map):
    name_set = set(names)
    remaining = {n: set(d for d in deps_map.get(n, []) if d in name_set and d != n) for n in names}
    order = []
    while len(order) < len(names):
        ready = sorted(n for n in names if n not in order and not remaining[n])
        if not ready:
            # cycle guard: append remaining in sorted order (should not happen in OpenCV CMake deps)
            order.extend(sorted(n for n in names if n not in order))
            break
        prio = {"cxx_library": 0, "test_framework": 1, "umbrella": 2, "language_binding": 3}
        ready.sort(key=lambda n: (prio.get(CLASSIFICATION.get(n, "cxx_library"), 9), n))
        nxt = ready[0]
        order.append(nxt)
        for m in names:
            if m not in order:
                remaining[m].discard(nxt)
    return order


def collect_modules():
    all_dirs = sorted(p.name for p in (OPENCV_SRC / "modules").iterdir() if p.is_dir())
    known = set(all_dirs)
    raw = {}
    for m in all_dirs:
        mdir = OPENCV_SRC / "modules" / m
        deps, opt_deps, priv_req, priv_opt, wrap, macros_used = parse_module_cmake(mdir, known)
        cls = CLASSIFICATION.get(m, "language_binding" if m in LANGUAGE_BINDING_MODULES else "cxx_library")
        # Restrict depends to known upstream module names
        req_deps = sorted(set(d for d in deps if d in known))
        opt_deps_clean = sorted(set(d for d in opt_deps if d in known and d not in req_deps))

        src_files = sorted(str(p) for p in (mdir / "src").rglob("*.cpp")) if (mdir / "src").is_dir() else []
        src_rel = [str(Path(p).relative_to(OPENCV_SRC)) for p in src_files]
        src_lines = sum(line_count(Path(p)) for p in src_files)

        hdr_files = []
        if (mdir / "include").is_dir():
            hdr_files = sorted(p for p in (mdir / "include").rglob("*") if p.is_file() and p.suffix in (".hpp", ".h"))
        hdr_rel = [str(p.relative_to(OPENCV_SRC)) for p in hdr_files]

        tdir = mdir / "test"
        test_all = sorted(tdir.glob("*.cpp")) if tdir.is_dir() else []
        test_non = [p for p in test_all if "cuda" not in p.name and "ocl" not in p.name]
        test_rel = [str(p.relative_to(OPENCV_SRC)) for p in test_non]

        pdir = mdir / "perf"
        perf_files = sorted(pdir.glob("*.cpp")) if pdir.is_dir() else []
        perf_rel = [str(p.relative_to(OPENCV_SRC)) for p in perf_files]

        umb = mdir / "include" / "opencv2" / f"{m}.hpp"
        bin_path = OPENCV_BUILD / "bin" / f"opencv_test_{m}"
        raw[m] = {
            "name": m,
            "classification": cls,
            "cmake_macro": macros_used[0] if macros_used else None,
            "depends": req_deps,
            "optional_deps": opt_deps_clean,
            "private_required_deps": sorted(set(d for d in priv_req if d in known)),
            "wrap": sorted(wrap),
            "sources_count": len(src_files),
            "source_lines": src_lines,
            "sources": src_rel,
            "public_headers_count": len(hdr_rel),
            "public_headers": hdr_rel,
            "test_files_count": len(test_rel),
            "test_files": test_rel,
            "test_files_total_cpp": len(test_all),
            "perf_files_count": len(perf_rel),
            "perf_files": perf_rel,
            "umbrella_header": str(umb.relative_to(OPENCV_SRC)) if umb.exists() else None,
            "test_binary": str(bin_path),
            "test_binary_exists": bin_path.exists(),
        }
    deps_map = {m: raw[m]["depends"] for m in all_dirs}
    topo = topological_sort(all_dirs, deps_map)
    # Ensure core first among its dependency level (topological_sort already places core at position 0)
    for m in all_dirs:
        raw[m]["topo_rank"] = topo.index(m)
    return raw, topo


# ---------------------------------------------------------------------------
# Macro extraction via g++ -E -dM and exact preprocessor stringification
# ---------------------------------------------------------------------------

def include_flags_for_all():
    flags = [f"-I{OPENCV_BUILD}", f"-I{OPENCV_BUILD / 'opencv2'}"]
    for m in FEATURE_MODULES:
        inc = OPENCV_SRC / "modules" / m / "include"
        if inc.is_dir():
            flags.append(f"-I{inc}")
    return flags


def extract_module_macros(mod: str, allowed_names=None):
    mdir = OPENCV_SRC / "modules" / mod
    umb_rel = f"opencv2/{mod}.hpp"
    extra_h = []
    pub_mdir = mdir / "include" / "opencv2" / mod
    if pub_mdir.is_dir():
        for hp in sorted(pub_mdir.glob("*.h")):
            if not hp.name.endswith(".private.h") and hp.name != "ts_gtest.h":
                extra_h.append(f"opencv2/{mod}/{hp.name}")
    tu = f'#include "{umb_rel}"\n' + "".join(f'#include "{h}"\n' for h in extra_h)
    flags = include_flags_for_all()
    p = subprocess.run(
        ["g++", "-std=c++17", "-E", "-dM", "-x", "c++", "-"] + flags,
        input=tu, text=True, capture_output=True,
    )
    obj_macros = {}
    for line in p.stdout.splitlines():
        if not line.startswith("#define "):
            continue
        rest = line[8:]
        sp = rest.find(" ")
        if sp < 0:
            key, val = rest.strip(), ""
        else:
            key, val = rest[:sp], rest[sp + 1:]
        if "(" in key:
            continue  # function-like macro
        obj_macros[key] = val

    candidates = [
        k for k in obj_macros
        if not k.startswith("__") and not k.endswith("_H") and not k.endswith("_HPP")
        and not k.startswith("HAVE_") and not k.startswith("GTEST_")
        and (allowed_names is None or k in allowed_names)
    ]
    candidates.sort()
    if not candidates:
        return mod, obj_macros, {}
    # Stringify expanded macro values so every macro yields exactly one C string line.
    strat_lines = [
        "#define BCV_STR2(x) #x",
        "#define BCV_STR(x) BCV_STR2(x)",
    ]
    for i, k in enumerate(candidates):
        strat_lines.append(f'static const char* bcv_m_{i} = BCV_STR({k});')
    stu = tu + "\n".join(strat_lines) + "\n"
    p2 = subprocess.run(
        ["g++", "-std=c++17", "-E", "-P", "-x", "c++", "-"] + flags,
        input=stu, text=True, capture_output=True,
    )
    raw_vals = {}
    pat = re.compile(r'^\s*static const char\* bcv_m_(\d+) = "(.*)";\s*$')
    for line in p2.stdout.splitlines():
        m = pat.match(line)
        if m:
            idx = int(m.group(1))
            try:
                unesc = ast.literal_eval('"' + m.group(2) + '"')
            except Exception:
                continue
            raw_vals[candidates[idx]] = unesc

    # Evaluate numeric values iteratively (macro refs like CV_8U inside CV_8UC1 env)
    numeric = {}
    for _ in range(8):
        changed = False
        for k, expr in sorted(raw_vals.items()):
            if k in numeric:
                continue
            # strip C integer/float literal suffixes for AST parse
            e = _clean_cpp_expr(expr)
            # strip string quotes inside stringified string literals -> fails AST numeric anyway
            try:
                val = eval_ast_numeric(ast.parse(e, mode="eval"), numeric)
                if isinstance(val, float) and not math.isfinite(val):
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    numeric[k] = val
                    changed = True
            except Exception:
                continue
        if not changed:
            break
    return mod, obj_macros, numeric


def collect_macro_locations(mod_headers_by_module):
    locs = {}
    define_re = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)(?!\()\s*(.*)$")
    for m in sorted(mod_headers_by_module):
        for hrel in sorted(mod_headers_by_module[m]):
            if hrel.endswith(".private.hpp") or hrel.endswith("ts_gtest.h"):
                continue
            path = OPENCV_SRC / hrel
            try:
                lines = path.read_text(errors="ignore").splitlines()
            except OSError:
                continue
            for i, ln in enumerate(lines, 1):
                mm = define_re.match(ln)
                if mm:
                    name = mm.group(1)
                    if name not in locs:
                        locs[name] = (hrel, i)
    return locs


# ---------------------------------------------------------------------------
# Header parsing worker (hdr_parser-based)
# ---------------------------------------------------------------------------

_PREPROC_DEFS = None


def build_preproc_defs(modules_info):
    defs = {
        "CV_VERSION_MAJOR": 4,
        "CV_VERSION_MINOR": 14,
        "CV_VERSION_REVISION": 0,
        "__OPENCV_BUILD": 0,
        "OPENCV_BINDING_PARSER": 1,
        "OPENCV_BINDINGS_PARSER": 1,
        "__cplusplus": 201703,
    }
    # Seed numeric #define macros from public headers and cvconfig.h so hdr_parser #if conditions work.
    for extra in [OPENCV_BUILD / "cvconfig.h", OPENCV_BUILD / "opencv2" / "cvconfig.h"]:
        if extra.exists():
            for ln in extra.read_text(errors="ignore").splitlines():
                mm = re.match(r"\s*#\s*define\s+([A-Za-z_]\w*)\s+(-?\d+)\s*$", ln)
                if mm:
                    defs.setdefault(mm.group(1), int(mm.group(2)))
    for m in FEATURE_MODULES:
        for hrel in modules_info[m]["public_headers"]:
            p = OPENCV_SRC / hrel
            try:
                txt = p.read_text(errors="ignore")
            except OSError:
                continue
            for mm in re.finditer(r"(?m)^\s*#\s*define\s+([A-Za-z_]\w*)\s+(-?\d+)\s*$", txt):
                defs.setdefault(mm.group(1), int(mm.group(2)))
    return defs


def list_public_headers(m: str):
    inc = OPENCV_SRC / "modules" / m / "include"
    paths = sorted(p for p in inc.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h"))
    out = []
    for p in paths:
        rel = str(p.relative_to(OPENCV_SRC))
        if rel.endswith(".private.hpp"):
            continue  # explicitly private shipped headers; documented in README
        if m == "ts" and rel.endswith("ts_gtest.h"):
            continue  # vendored GoogleTest header, not cvtest API; documented in README
        out.append(rel)
    return out


def parse_header_worker(args):
    m, hrel, preproc_defs = args
    p = BloodHeaderParser(str(OPENCV_SRC / hrel), preproc_defs)
    full_decl_count = 0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            decls = p.parse(str(OPENCV_SRC / hrel), wmode=False)
            full_decl_count = len(decls)
    except (SystemExit, Exception):
        full_decl_count = len(p.records)
    # Attach header & line info (line approximated from hdr_parser line or resolved via search)
    try:
        lines = (OPENCV_SRC / hrel).read_text(errors="ignore").splitlines()
    except OSError:
        lines = []
    # Build approximate line lookup by searching a distinctive snippet from signature/name
    line_cursor = {}
    recs = []
    for r in p.records:
        r = dict(r)
        r["module"] = m
        r["header"] = hrel
        r["line"] = find_decl_line(lines, r, line_cursor)
        recs.append(r)
    # Enum header/line
    enums = []
    for e in p.enums:
        e = dict(e)
        e["module"] = m
        e["header"] = hrel
        # find enum line near items or enum name
        e["line"] = find_enum_line(lines, e)
        enums.append(e)
    # ts: only cvtest namespace entities (prompt specifies cvtest namespace for ts)
    if m == "ts":
        recs = [r for r in recs if r["namespace"] == "cvtest" or r["namespace"].startswith("cvtest::")]
        enums = [e for e in enums if e["namespace"] == "cvtest" or e["namespace"].startswith("cvtest::")]
    return m, hrel, recs, enums, full_decl_count


def find_decl_line(lines, r, cursor):
    cpp = r["cpp_name"]
    if not cpp:
        return 0
    # search for name token followed soon by '(' for functions or boundary for types/constants
    if r["kind"] in ("function", "method"):
        pat = re.compile(r"\b" + re.escape(cpp) + r"\s*\(") if not cpp.startswith("operator") else re.compile(r"\boperator\b")
    else:
        pat = re.compile(r"\b" + re.escape(cpp) + r"\b")
    start_idx = cursor.get(r["kind"] + ":" + cpp, 0)
    for i in range(start_idx, min(len(lines), start_idx + 4000)):
        if pat.search(lines[i]):
            cursor[r["kind"] + ":" + cpp] = i + 1
            return i + 1
    for i, ln in enumerate(lines):
        if pat.search(ln):
            return i + 1
    return 0


def find_enum_line(lines, e):
    if not e["items"]:
        return 0
    first = e["items"][0][0]
    pat = re.compile(r"\b" + re.escape(first) + r"\b")
    for i, ln in enumerate(lines):
        if pat.search(ln):
            # walk back up to 5 lines for enum keyword
            for j in range(max(0, i - 8), i + 1):
                if re.search(r"\benum\b", lines[j]):
                    return j + 1
            return i + 1
    return 0


# ---------------------------------------------------------------------------
# Build feature list with exact enum & macro values
# ---------------------------------------------------------------------------

def is_platform_header(hrel: str, namespace: str):
    return ("/cuda/" in hrel or "/opencl/" in hrel or hrel.endswith("/cuda_types.hpp")
            or "cuda" in namespace.split("::") or "ocl" in namespace.split("::"))


def type_blood_ns(module: str, namespace: str):
    if namespace.startswith("cv::"):
        return "cv." + ".".join(to_snake(p) for p in namespace[4:].split("::") if p)
    if namespace == "cv" or namespace == "":
        if module == "core":
            return "cv"
        return f"cv.{module}"
    return f"cv.{module}"


def compute_blood_name(f):
    kind = f["kind"]
    m = f["module"]
    ns = f["namespace"]
    if kind in ("class", "struct", "enum"):
        if not f["cpp_name"] or f["cpp_name"] == "<unnamed>":
            return None
        return f"{type_blood_ns(m, ns)}.{to_upper_camel(f['cpp_name'])}"
    if kind == "method":
        cls_full = f.get("class_name") or ""
        cls_short = cls_full.split("::")[-1] if cls_full else "Class"
        tns = type_blood_ns(m, ns)
        if f["cpp_name"] == cls_short:
            mname = "init"  # C++ constructor -> proposed Blood constructor method
        elif f["cpp_name"] == "~" + cls_short:
            mname = "drop"  # C++ destructor -> proposed Blood destructor method
        else:
            mname = to_snake(f["cpp_name"])
        return f"{tns}.{to_upper_camel(cls_short)}.{mname}"
    if kind == "function":
        return f"{type_blood_ns(m, ns)}.{to_snake(f['cpp_name'])}"
    if kind == "typedef":
        return f"{type_blood_ns(m, ns)}.{to_upper_camel(f['cpp_name'])}"
    if kind == "constant":
        up = upper_const(f["cpp_name"])
        if ns == "cv" or (ns == "" and m == "core"):
            return f"cv.{up}"
        if ns.startswith("cv::"):
            return "cv." + ".".join(to_snake(p) for p in ns[4:].split("::") if p) + "." + up
        return f"cv.{m}.{up}"
    return None


def compute_tolerance_mode(f):
    s = (f.get("signature") or "") + " " + f.get("cpp_name", "")
    if re.search(r"\b(double|float|float64|float32|CV_32F|CV_64F|CV_32FC\d|CV_64FC\d)\b", s):
        return "float"
    return "exact"


def compute_overload_group(f):
    if f["kind"] == "method" and f.get("class_name"):
        return f"{f['module']}:{f['namespace']}:{f['class_name']}::{f['cpp_name']}"
    return f"{f['module']}:{f['namespace']}:{f['cpp_name']}"


def extract_system_macro_values():
    flags = include_flags_for_all()
    src = "#include <limits.h>\n#include <float.h>\n"
    p = subprocess.run(["g++", "-std=c++17", "-E", "-dM", "-x", "c++", "-"] + flags,
                       input=src, text=True, capture_output=True)
    names = []
    for ln in p.stdout.splitlines():
        if ln.startswith("#define "):
            k = ln[8:].split(None, 1)[0]
            if "(" not in k and k.isupper() and (k.endswith("_MAX") or k.endswith("_MIN")):
                names.append(k)
    names = sorted(set(names))
    sl = "#define BCV_SYS_STR2(x) #x\n#define BCV_SYS_STR(x) BCV_SYS_STR2(x)\n"
    for i, n in enumerate(names):
        sl += f'static const char* bcv_sys_{i} = BCV_SYS_STR({n});\n'
    p2 = subprocess.run(["g++", "-std=c++17", "-E", "-P", "-x", "c++", "-"] + flags,
                        input=src + sl, text=True, capture_output=True)
    env = {}
    pat = re.compile(r'^\s*static const char\* bcv_sys_(\d+) = "(.*)";\s*$')
    raw = {}
    for line in p2.stdout.splitlines():
        m = pat.match(line)
        if m:
            try:
                raw[names[int(m.group(1))]] = ast.literal_eval('"' + m.group(2) + '"')
            except Exception:
                pass
    for _ in range(5):
        for k, expr in raw.items():
            if k in env:
                continue
            try:
                v = eval_ast_numeric(ast.parse(_clean_cpp_expr(expr), mode="eval"), env)
                env[k] = v
            except Exception:
                pass
    return env


def assemble_features(modules_info, topo, macro_numeric_by_mod, macro_owner, macro_values, macro_locs, system_env=None):
    preproc = build_preproc_defs(modules_info)
    jobs = []
    for m in FEATURE_MODULES:
        for hrel in sorted(list_public_headers(m)):
            jobs.append((m, hrel, preproc))
    # Ensure worker uses fork so patched hdr_parser + defs are present
    recs_by_mod = {m: [] for m in FEATURE_MODULES}
    enums_by_mod = {m: [] for m in FEATURE_MODULES}
    hdr_parser_counts = {}
    with multiprocessing.get_context("fork").Pool(processes=min(12, os.cpu_count() or 4)) as pool:
        # Duplicated declarations (e.g. SIMD nlanes) retain the first header.
        # Parse concurrently but consume headers in a stable order before deduplication.
        for m, hrel, recs, enums, hpc in pool.imap(parse_header_worker, jobs, chunksize=4):
            recs_by_mod[m].extend(recs)
            enums_by_mod[m].extend(enums)
            hdr_parser_counts[m] = hdr_parser_counts.get(m, 0) + 1

    # Global enum constant environment (two-pass resolution across modules in topo order)
    global_env = dict(macro_values)
    if system_env:
        for k, v in system_env.items():
            global_env.setdefault(k, v)
    all_enum_defs = []  # per module ordered list of enum dicts with computed values map
    resolved_flags = {}  # id(item) -> bool, value stored on item tuple replaced

    enum_entries_by_mod = {m: [] for m in FEATURE_MODULES}
    for m in FEATURE_MODULES:
        seen_enums = set()
        ordered_enums = []
        for e in enums_by_mod[m]:
            key = (e["namespace"], e["class_name"] or "", e["enum_name"], tuple((n, x or "") for n, x in e["items"]))
            if key in seen_enums:
                continue
            seen_enums.add(key)
            ordered_enums.append(e)
        ordered_enums.sort(key=lambda e: (e["header"], e["line"], e["enum_name"]))
        for e in ordered_enums:
            computed = []
            for ename, expr in e["items"]:
                computed.append([ename, expr, None])
            enum_entries_by_mod[m].append((e, computed))

    for _pass in range(4):
        changed = False
        for m in FEATURE_MODULES:
            for e, computed in enum_entries_by_mod[m]:
                local_env = dict(global_env)
                prev_resolved = None
                for idx, (ename, expr, val) in enumerate(computed):
                    if val is None:
                        if expr is None:
                            val = (prev_resolved + 1) if prev_resolved is not None else 0
                        else:
                            try:
                                v = eval_cpp_const(expr, local_env)
                                if isinstance(v, float) and v.is_integer():
                                    v = int(v)
                                if isinstance(v, (int, float)) and not isinstance(v, bool):
                                    val = v
                            except Exception:
                                val = None
                        if val is not None:
                            computed[idx][2] = val
                            changed = True
                    cur_val = computed[idx][2]
                    if cur_val is not None:
                        local_env[ename] = cur_val
                        global_env.setdefault(ename, cur_val)
                        scope_key = (e["namespace"] + "::" if e["namespace"] else "") + ename
                        global_env[scope_key] = cur_val
                        prev_resolved = cur_val if isinstance(cur_val, int) else None
                    else:
                        prev_resolved = None
        if not changed:
            break

    # Also fill sequential successors when previous resolved and current expr is None (already handled),
    # plus resolve C++ helper fallback for remaining None entries
    unresolved = []
    for m in FEATURE_MODULES:
        for e, computed in enum_entries_by_mod[m]:
            for idx, (ename, expr, val) in enumerate(computed):
                # Template-parameter-dependent anonymous enum values cannot be resolved by naming a C++ enumerator
                if expr and ("sizeof(" in expr or "type_traits_detail" in expr or "DataType<" in expr
                             or "_Tp" in expr or "makeF()" in expr or re.search(r"\b(rows|cols|channels|n|m|N|T1|T2)\b", expr)):
                    continue
                if val is None:
                    if e["scoped"]:
                        cpp_ref_scope = (e["namespace"] + "::" if e["namespace"] else "")
                        if e["class_name"]:
                            cpp_ref_scope = e["class_name"] + "::"
                        cpp_ref = f"{cpp_ref_scope}{e['enum_name']}::{ename}" if e["enum_name"] else None
                    else:
                        if e["class_name"]:
                            cpp_ref = f"{e['class_name']}::{ename}"
                        else:
                            cpp_ref = (e["namespace"] + "::" if e["namespace"] else "") + ename
                    if cpp_ref:
                        unresolved.append((m, id(e), idx, cpp_ref, expr))
    resolved_by_cpp = {}
    if unresolved:
        resolved_by_cpp = run_cpp_enum_fallback(unresolved)

    for (m, eid, idx, cpp_ref, expr), val in resolved_by_cpp.items():
        for e, computed in enum_entries_by_mod[m]:
            if id(e) == eid:
                computed[idx][2] = val

    features_by_mod = {m: [] for m in FEATURE_MODULES}
    for m in FEATURE_MODULES:
        # Regular non-constant/enum records deduped
        seen = {}
        for r in recs_by_mod[m]:
            if r["kind"] not in ("class", "struct", "method", "function", "typedef"):
                continue
            key = (r["kind"], r["namespace"], r.get("class_name") or "", r["cpp_name"], r["signature"])
            prev = seen.get(key)
            if prev is None or (r["header"], r["line"]) < (prev["header"], prev["line"]):
                seen[key] = r
        for key in sorted(seen):
            features_by_mod[m].append(seen[key])

        # Enum types + enum constants
        for e, computed in enum_entries_by_mod[m]:
            enum_name = e["enum_name"] or "<unnamed>"
            ns = e["namespace"]
            notes = []
            if e["scoped"]:
                notes.append("scoped C++ enum (enum class)")
            if is_platform_header(e["header"], ns):
                notes.append(PLATFORM_NOTE)
            enum_type_feat = None
            if e["enum_name"]:
                qual = f"{ns}::{enum_name}" if ns else enum_name
                if e["class_name"]:
                    qual = f"{e['class_name']}::{enum_name}"
                enum_type_feat = {
                    "kind": "enum",
                    "cpp_name": enum_name,
                    "namespace": ns,
                    "class_name": e["class_name"] if e["class_name"] and not e["scoped"] else (e["class_name"] or None),
                    "qualified_name": qual,
                    "signature": e["signature"],
                    "header": e["header"],
                    "line": e["line"],
                    "defaults": [],
                    "enum_value": None,
                    "enum_name": enum_name,
                    "base_notes": notes,
                }
                features_by_mod[m].append(enum_type_feat)
            for ename, expr, val in computed:
                if e["class_name"] and e["scoped"]:
                    cns = ns
                    qual = f"{e['class_name']}::{enum_name}::{ename}"
                elif e["scoped"]:
                    cns = ns
                    qual = f"{ns}::{enum_name}::{ename}" if ns else f"{enum_name}::{ename}"
                elif e["class_name"]:
                    cns = ns
                    qual = f"{e['class_name']}::{ename}"
                else:
                    cns = ns
                    qual = f"{ns}::{ename}" if ns else ename
                cnotes = list(notes)
                if val is None and expr:
                    cnotes.append(f"enum initializer expression: {expr}")
                features_by_mod[m].append({
                    "kind": "constant",
                    "cpp_name": ename,
                    "namespace": cns,
                    "class_name": None,
                    "qualified_name": qual,
                    "signature": f"{ename} = {val}" if val is not None else (f"{ename} = {expr}" if expr else ename),
                    "header": e["header"],
                    "line": e["line"],
                    "defaults": [],
                    "enum_value": val,
                    "enum_name": enum_name if e["enum_name"] else None,
                    "base_notes": cnotes,
                })

        # Macro constants owned by this module (dedupe against enum constant names)
        enum_const_names = set(f["cpp_name"] for f in features_by_mod[m] if f["kind"] == "constant")
        macro_ns = "cv" if m == "core" else ""
        for mname, owner in sorted(macro_owner.items()):
            if owner != m or mname in enum_const_names:
                continue
            val = macro_values.get(mname)
            if val is None:
                continue
            hrel, ln = macro_locs.get(mname, (modules_info[m]["umbrella_header"] or "", 0))
            notes = []
            if is_platform_header(hrel or "", macro_ns):
                notes.append(PLATFORM_NOTE)
            if isinstance(val, float) and val.is_integer():
                val = int(val)
            features_by_mod[m].append({
                "kind": "constant",
                "cpp_name": mname,
                "namespace": macro_ns,
                "class_name": None,
                "qualified_name": mname,
                "signature": f"#define {mname} {val}",
                "header": hrel or "",
                "line": ln,
                "defaults": [],
                "enum_value": val,
                "enum_name": None,
                "base_notes": notes,
            })

    all_features = []
    topo_rank = {m: i for i, m in enumerate(topo)}

    # Final per-module dedupe + sort, then assign overload_group and deterministic overload ids
    for m in FEATURE_MODULES:
        dedup = {}
        for f in features_by_mod[m]:
            f["module"] = m
            dk = (f["kind"], f.get("qualified_name") or "", f["signature"] if f["kind"] != "constant" else str(f["enum_value"]))
            # For non-constant features, key on kind+qualified_name+signature
            if f["kind"] != "constant":
                dk = (f["kind"], f["qualified_name"], f["signature"])
            else:
                # constants unique by qualified_name (scoped enum constants include enum name in qualified_name)
                dk = ("constant", f["qualified_name"])
            if dk not in dedup:
                dedup[dk] = f
            else:
                # prefer entry with non-null enum_value / earlier header
                cur = dedup[dk]
                if cur.get("enum_value") is None and f.get("enum_value") is not None:
                    dedup[dk] = f
        lst = sorted(
            dedup.values(),
            key=lambda f: (KIND_ORDER.get(f["kind"], 9), f["cpp_name"], f["signature"], f["header"], f["line"]),
        )
        # Group overloads by overload_group
        groups = {}
        for f in lst:
            f["overload_group"] = compute_overload_group(f)
            groups.setdefault(f["overload_group"], []).append(f)
        indexed = []
        for og in sorted(groups):
            members = sorted(groups[og], key=lambda f: (f["signature"], f["header"], f["line"]))
            for i, f in enumerate(members):
                f["id"] = f"{og}#{i}"
                indexed.append(f)
        # Final sort by kind order then cpp_name then signature (module order applied globally below)
        indexed.sort(key=lambda f: (KIND_ORDER.get(f["kind"], 9), f["cpp_name"], f["signature"], f["overload_group"], f["id"]))
        for f in indexed:
            base_notes = list(f.pop("base_notes", []))
            f["blood_name"] = compute_blood_name(f)
            f["blood_symbol"] = None
            f["blood_files"] = []
            if m == "ts":
                f["status"] = "not_applicable"
                base_notes.insert(0, TS_NOTE)
            else:
                f["status"] = "pending"
            f["tests"] = {"blood": [], "differential": [], "upstream": []}
            f["tolerance_mode"] = compute_tolerance_mode(f)
            f["notes"] = "; ".join(n for n in base_notes if n)
            f["verified_evidence"] = None
            f["module_classification"] = modules_info[m]["classification"]
            all_features.append(f)

    # Sort deterministically by module topological order, then kind, cpp_name, signature, id
    all_features.sort(key=lambda f: (
        topo_rank[f["module"]], KIND_ORDER.get(f["kind"], 9), f["cpp_name"], f["signature"], f["id"],
    ))
    return all_features, hdr_parser_counts


def _compile_enum_refs(td: Path, m: str, tag: str, refs, flags):
    if not refs:
        return {}, True
    cpp_path = td / f"enum_{m}_{tag}.cpp"
    bin_path = td / f"enum_{m}_{tag}.bin"
    body = "\n".join(f'  std::printf("%d %lld\\n", {i}, (long long)({r}));' for i, r in enumerate(refs))
    src = f'#include <cstdio>\n#include <climits>\n#include "opencv2/{m}.hpp"\nint main() {{\n{body}\nreturn 0;\n}}\n'
    cpp_path.write_text(src)
    try:
        comp = subprocess.run(["g++", "-std=c++17", "-O0", str(cpp_path), "-o", str(bin_path)] + flags,
                              capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return {}, False
    if comp.returncode != 0:
        return {}, False
    try:
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return {}, False
    vals = {}
    for ln in run.stdout.splitlines():
        parts = ln.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].lstrip("-").isdigit():
            vals[refs[int(parts[0])]] = int(parts[1])
    return vals, len(vals) == len(refs)


def run_cpp_enum_fallback(unresolved):
    """Bounded parallel per-module C++ helper to resolve remaining enum constant values."""
    flags = include_flags_for_all()
    by_mod = {}
    for u in unresolved:
        by_mod.setdefault(u[0], []).append(u)
    ref_to_val = {}

    def work_mod(item):
        m, entries = item
        refs = sorted(set(e[3] for e in entries))
        with tempfile.TemporaryDirectory(prefix=f"bcv_enum_{m}_") as tds:
            td = Path(tds)
            vals, ok = _compile_enum_refs(td, m, "all", refs, flags)
            budget = [0]

            def solve(subrefs):
                if not subrefs or budget[0] >= 16:
                    return
                budget[0] += 1
                tag = f"b{budget[0]}"
                v, ok2 = _compile_enum_refs(td, m, tag, subrefs, flags)
                if ok2:
                    vals.update(v)
                    return
                if len(subrefs) == 1:
                    return
                mid = len(subrefs) // 2
                solve(subrefs[:mid])
                solve(subrefs[mid:])

            if not ok:
                solve(refs)
            return vals

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(work_mod, sorted(by_mod.items())):
            ref_to_val.update(res)
    out = {}
    for m, eid, idx, cpp_ref, expr in unresolved:
        if cpp_ref in ref_to_val:
            out[(m, eid, idx, cpp_ref, expr)] = ref_to_val[cpp_ref]
    return out


# ---------------------------------------------------------------------------
# Upstream tests & perf tests
# ---------------------------------------------------------------------------

TEST_RE = re.compile(r"\b(TEST|TEST_F|TEST_P)\s*\(\s*([^,()]+?)\s*,\s*([^,()]*?)\s*(?=[,)])", re.S)
PERF_RE = re.compile(r"\b(PERF_TEST|PERF_TEST_P)\s*\(\s*([^,()]+?)\s*,\s*([^,()]*?)\s*(?=[,)])", re.S)


def strip_comments_preserve_lines(text: str) -> str:
    # Replace comment characters with spaces, keeping newlines intact so line numbers stay exact
    def _repl(m):
        s = m.group(0)
        return "".join("\n" if c == "\n" else " " for c in s)
    s = re.sub(r"/\*.*?\*/", _repl, text, flags=re.S)
    s = re.sub(r"//[^\n]*", _repl, s)
    # handle line continuations inside macro invocations? Replace backslash-newline with space-newline
    s = re.sub(r"\\(\n)", r" \1", s)
    return s


def collect_upstream_tests(modules_info):
    tests = []
    for m in CXX_MODULES:
        binary = modules_info[m]["test_binary"]
        for frel in modules_info[m]["test_files"]:
            raw = (OPENCV_SRC / frel).read_text(errors="ignore")
            stripped = strip_comments_preserve_lines(raw)
            nl = [i for i, ch in enumerate(raw) if ch == "\n"]
            for mt in TEST_RE.finditer(stripped):
                line = bisect.bisect_left(nl, mt.start()) + 1
                tests.append({
                    "module": m,
                    "file": frel,
                    "line": line,
                    "suite": mt.group(2).strip(),
                    "name": mt.group(3).strip() or "<unnamed>",
                    "kind": mt.group(1),
                    "status": "not_ported",
                    "covered_by": [],
                    "binary": binary,
                })
    tests.sort(key=lambda t: (CXX_MODULES.index(t["module"]), t["file"], t["line"], t["suite"], t["name"]))
    return {
        "schema_version": 1,
        "opencv_version": OPENCV_VERSION,
        "opencv_commit": OPENCV_COMMIT,
        "binaries": {m: modules_info[m]["test_binary"] for m in CXX_MODULES},
        "test_count": len(tests),
        "tests": tests,
    }


def collect_upstream_perf(modules_info):
    perfs = []
    for m in CXX_MODULES:
        binary = str(OPENCV_BUILD / "bin" / f"opencv_perf_{m}")
        for frel in modules_info[m]["perf_files"]:
            raw = (OPENCV_SRC / frel).read_text(errors="ignore")
            stripped = strip_comments_preserve_lines(raw)
            nl = [i for i, ch in enumerate(raw) if ch == "\n"]
            for mt in PERF_RE.finditer(stripped):
                line = bisect.bisect_left(nl, mt.start()) + 1
                perfs.append({
                    "module": m,
                    "file": frel,
                    "line": line,
                    "suite": mt.group(2).strip(),
                    "name": mt.group(3).strip() or "<unnamed>",
                    "kind": mt.group(1),
                    "status": "not_run",
                    "baseline": None,
                    "bloodcv": None,
                    "binary": binary,
                })
    perfs.sort(key=lambda t: (CXX_MODULES.index(t["module"]), t["file"], t["line"], t["suite"], t["name"]))
    return {
        "schema_version": 1,
        "opencv_version": OPENCV_VERSION,
        "opencv_commit": OPENCV_COMMIT,
        "binaries": {m: str(OPENCV_BUILD / "bin" / f"opencv_perf_{m}") for m in CXX_MODULES},
        "perf_count": len(perfs),
        "perf_tests": perfs,
    }


def preserve_prior_test_state(new_doc, prior_doc, key_list_name, item_key_fields, fields_to_keep):
    if not prior_doc or not isinstance(prior_doc, dict):
        return
    prior_map = {}
    for it in prior_doc.get(key_list_name, []):
        k = tuple(it.get(f) for f in item_key_fields)
        prior_map[k] = it
    for it in new_doc[key_list_name]:
        k = tuple(it.get(f) for f in item_key_fields)
        if k in prior_map:
            p = prior_map[k]
            for fld in fields_to_keep:
                if fld in p:
                    it[fld] = p[fld]
    # recompute test_count convenience fields if present


# ---------------------------------------------------------------------------
# Status overrides / curated overrides merging
# ---------------------------------------------------------------------------

MERGEABLE_FIELDS = {
    "status", "blood_symbol", "blood_files", "tests", "tolerance_mode", "notes", "verified_evidence",
}


def load_overrides_and_statuses():
    ov_path = INVENTORY_DIR / "overrides.json"
    if not ov_path.exists():
        INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
        ov_path.write_text("{}\n")
    overrides_doc = json.loads(ov_path.read_text() or "{}")
    feature_overrides = dict(overrides_doc.get("feature_overrides", {})) if isinstance(overrides_doc, dict) else {}
    status_overrides = {}
    for sp in sorted(INVENTORY_DIR.glob("status_*.json")):
        data = json.loads(sp.read_text() or "{}")
        if not isinstance(data, dict):
            raise ValueError(f"{sp} must be a JSON object mapping feature_id or 'group:...' to override dict")
        for k, v in data.items():
            if not isinstance(v, dict):
                raise ValueError(f"{sp}: value for {k!r} must be an object")
            status_overrides[k] = v
    return feature_overrides, status_overrides


def apply_override_maps(features, override_maps):
    by_id = {f["id"]: f for f in features}
    by_group = {}
    for f in features:
        by_group.setdefault(f["overload_group"], []).append(f)

    # Apply in order: group entries first, exact id entries second so id overrides win
    for mapping in override_maps:
        group_items = []
        exact_items = []
        for k, v in mapping.items():
            if k.startswith("group:"):
                group_items.append((k[6:], v))
            elif k in by_id:
                exact_items.append((k, v))
            elif k in by_group:
                group_items.append((k, v))
            else:
                raise ValueError(f"Override key {k!r} does not match any feature id or overload_group")
        ordered_targets = []
        for g, v in sorted(group_items):
            for f in by_group.get(g, []):
                ordered_targets.append((f, v))
        for fid, v in sorted(exact_items):
            ordered_targets.append((by_id[fid], v))

        for f, ov in ordered_targets:
            for field, val in ov.items():
                if field in ("notes_mode",):
                    continue
                if field not in MERGEABLE_FIELDS:
                    continue
                if field == "status":
                    if val not in ALLOWED_STATUSES:
                        raise ValueError(f"Invalid status {val!r} in override for {f['id']}")
                    f["status"] = val
                elif field == "notes":
                    f.setdefault("upstream_notes", f["notes"])
                    mode = ov.get("notes_mode", "append")
                    if mode == "replace" or not f.get("notes"):
                        f["notes"] = str(val)
                    elif mode == "append":
                        if val and f["notes"] != str(val):
                            f["notes"] += "; " + str(val)
                    else:
                        raise ValueError(f"notes_mode must be 'append' or 'replace', got {mode!r}")
                elif field == "tests":
                    if not isinstance(val, dict):
                        raise ValueError("tests override must be an object")
                    t = dict(f.get("tests") or {"blood": [], "differential": [], "upstream": []})
                    for cat in ("blood", "differential", "upstream"):
                        if cat in val:
                            t[cat] = list(val[cat])
                    f["tests"] = t
                elif field == "blood_files":
                    f["blood_files"] = list(val)
                else:
                    f[field] = val
    return features


def write_json(path: Path, obj):
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text)


def run_gen_porting_md():
    subprocess.run([sys.executable, str(TOOLS_DIR / "gen_porting_md.py")], check=True)


def update_status_fast():
    features_path = INVENTORY_DIR / "features.json"
    if not features_path.exists():
        return full_generate()
    doc = json.loads(features_path.read_text())
    if not isinstance(doc, dict) or not doc.get("preserves_upstream_notes"):
        # A legacy snapshot cannot distinguish header notes from old overrides.
        return full_generate()
    features = doc["features"]
    # Reconstruct the same base as assemble_features before applying the
    # current overrides. Changed and removed mappings must leave no stale text,
    # evidence or test links. Notes can themselves contain semicolons.
    for f in features:
        f["notes"] = f.pop("upstream_notes", f["notes"])
        f["blood_symbol"] = None
        f["blood_files"] = []
        f["status"] = "not_applicable" if f["module"] == "ts" else "pending"
        f["tests"] = {"blood": [], "differential": [], "upstream": []}
        f["tolerance_mode"] = compute_tolerance_mode(f)
        f["verified_evidence"] = None
    feature_overrides, status_overrides = load_overrides_and_statuses()
    apply_override_maps(features, [feature_overrides, status_overrides])
    write_json(features_path, doc)
    run_gen_porting_md()
    return features


def full_generate():
    INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
    modules_info, topo = collect_modules()
    write_json(INVENTORY_DIR / "modules.json", {
        "schema_version": 1,
        "opencv_version": OPENCV_VERSION,
        "opencv_commit": OPENCV_COMMIT,
        "topological_order": topo,
        "modules": modules_info,
    })

    macro_locs = collect_macro_locations({m: modules_info[m]["public_headers"] for m in FEATURE_MODULES})
    allowed_macro_names = set(macro_locs)
    # Extract per-module macros in parallel (16 g++ -E invocations)
    macro_numeric_by_mod = {}
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        for m, _objm, numeric in ex.map(lambda mm: extract_module_macros(mm, allowed_macro_names), FEATURE_MODULES):
            macro_numeric_by_mod[m] = numeric

    # First macro owner in module topological order owns shared macro definitions
    macro_values = {}
    macro_owner = {}
    for m in sorted(FEATURE_MODULES, key=lambda x: topo.index(x)):
        for k, v in macro_numeric_by_mod[m].items():
            if k not in macro_owner:
                macro_owner[k] = m
                macro_values[k] = v

    system_env = extract_system_macro_values()
    features, _hdr_counts = assemble_features(modules_info, topo, macro_numeric_by_mod, macro_owner, macro_values, macro_locs, system_env)
    feature_overrides, status_overrides = load_overrides_and_statuses()
    apply_override_maps(features, [feature_overrides, status_overrides])

    write_json(INVENTORY_DIR / "features.json", {
        "schema_version": 1,
        "opencv_version": OPENCV_VERSION,
        "opencv_commit": OPENCV_COMMIT,
        "blood_version": BLOOD_VERSION,
        "blood_commit": BLOOD_COMMIT,
        "feature_count": len(features),
        "preserves_upstream_notes": True,
        "features": features,
    })

    tests_doc = collect_upstream_tests(modules_info)
    perf_doc = collect_upstream_perf(modules_info)
    tests_path = INVENTORY_DIR / "upstream_tests.json"
    perf_path = INVENTORY_DIR / "upstream_perf.json"
    prior_tests = json.loads(tests_path.read_text()) if tests_path.exists() else None
    prior_perf = json.loads(perf_path.read_text()) if perf_path.exists() else None
    preserve_prior_test_state(tests_doc, prior_tests, "tests", ("module", "file", "line", "suite", "name"),
                              ("status", "covered_by"))
    preserve_prior_test_state(perf_doc, prior_perf, "perf_tests", ("module", "file", "line", "suite", "name"),
                              ("status", "baseline", "bloodcv"))
    tests_doc["test_count"] = len(tests_doc["tests"])
    perf_doc["perf_count"] = len(perf_doc["perf_tests"])
    write_json(tests_path, tests_doc)
    write_json(perf_path, perf_doc)

    run_gen_porting_md()
    return features


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update-status", action="store_true",
                    help="Fast merge of inventory/status_*.json and overrides.json into features.json, then render PORTING.md")
    args = ap.parse_args()
    if args.update_status:
        feats = update_status_fast()
    else:
        feats = full_generate()
    from collections import Counter
    c = Counter(f["status"] for f in feats)
    print(f"Features: {len(feats)} | status counts: {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
