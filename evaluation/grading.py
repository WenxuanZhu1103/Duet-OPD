import ast
import math
import operator
import re

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: math.pow,
}


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_number(node.left), _number(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (-1 if isinstance(node.op, ast.USub) else 1) * _number(node.operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        return math.sqrt(_number(node.args[0]))
    raise ValueError("Invalid expression")


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
        k += 1
    return None


def _strip(s):
    s = str(s).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(mathrm|mathbf|textbf)\{([^}]*)\}", r"\2", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\ ", " ").replace("$", "").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("°", "").replace("\\%", "").replace("%", "").replace("\\dfrac", "\\frac")
    s = s.replace("\\tfrac", "\\frac")
    return s.strip().rstrip(".").strip()


def _to_float(s):
    s = _strip(s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\d+)", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("π", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**").replace("{", "(").replace("}", ")").replace(",", "")
    s = re.sub(r"(\d|\))\s*(sqrt|pi|\()", r"\1*\2", s)
    s = re.sub(r"\s*[a-zA-Z]+(\^?\d)?$", "", s) if re.match(r"^[-\d.]+\s*[a-zA-Z]+", s) else s
    if not re.fullmatch(r"[\d\s.+\-*/()sqrtpi]+", s) or not s:
        return None

    s = re.sub(
        r"\d*\.\d+|\d+\.?", lambda m: m.group(0) if "." in m.group(0) else m.group(0) + ".", s
    )
    try:
        return _number(ast.parse(s, mode="eval").body)
    except (ArithmeticError, ValueError, TypeError, SyntaxError, RecursionError):
        return None


def _letter(s):
    s = _strip(s)
    m = re.fullmatch(r"\(?([A-Ja-j])\)?[.:)]?(\s.*)?", s)
    return m.group(1).upper() if m else None


def extract_choice(text):
    t = text.strip()
    m = re.match(r"^\**\(?([A-J])\)?\**(?![A-Za-z])", t)
    if m:
        return m.group(1)
    b = last_boxed(t)
    if b is not None and _letter(b):
        return _letter(b)
    for pat in (
        r"(?:[Aa]nswer|[Oo]ption|[Cc]hoice)\s*(?:is|:)\s*:?\s*\**\(?([A-J])\)?(?![A-Za-z])",
        r"\*\*\(?([A-J])\)?(?![A-Za-z])[.:)]?\s*[^*\n]{0,80}\*\*",
        r"[Oo]ption\s*\(?([A-J])\)?(?![A-Za-z])",
    ):
        hits = re.findall(pat, t)
        if hits:
            return hits[-1]
    return None


def grade(pred_text, item):
    kind, gt = item["kind"], item["answer"]
    if kind in ("boxed", "math") and "<answer>" in pred_text and last_boxed(pred_text) is None:
        b = _box(pred_text)
        if b is not None:
            pred_text = pred_text + "\\boxed{" + b + "}"
    if kind == "boxed":
        p = last_boxed(pred_text)
        if p is None:
            return False, None
        if re.fullmatch(r"[A-J]", str(gt).strip()):
            return _letter(p) == gt.strip(), p
        a, b = _to_float(p), _to_float(gt)
        if a is not None and b is not None:
            if item["meta"].get("relaxed"):
                return abs(a - b) <= 0.05 * abs(b) if b != 0 else a == 0, p
            return abs(a - b) <= 1e-2 * max(1.0, abs(b)), p
        return _strip(p).replace(" ", "").lower() == _strip(gt).replace(" ", "").lower(), p
    if kind == "math":
        p = last_boxed(pred_text)
        if p is None:
            return False, None
        if _strip(p).replace(" ", "") == _strip(gt).replace(" ", ""):
            return True, p
        return _mv(gt, p), p
    if kind == "multiletter":
        p = last_boxed(pred_text)

        def norm(x):
            return "".join(sorted(set(re.findall(r"[A-J]", x.upper()))))

        return p is not None and norm(p) == norm(gt), p
    if kind == "mcq":
        p = extract_choice(pred_text)
        return p == gt, p

    if kind == "mc_opt":
        return _g_mc_opt(pred_text, item)
    if kind == "letter":
        return _g_letter(pred_text, item)
    raise ValueError(kind)


LET = "ABCDEFGHIJKLMNOP"
_UNIT = (
    r"(?:\\mathrm\{[^{}]*\}|\\text\s*\{[^{}]*\}|\\(?:mbox|textrm)\{[^{}]*\}|square units|cubic units|units?|"
    r"metres|meters|litres|liters|Litres|km\s*/\s*h|cm|mm|km|kg|m|g)"
)
_UNIT_TEX = r"(?:\\mathrm\{[^{}]*\}|\\text\s*\{[^{}]*\}|\\(?:mbox|textrm)\{[^{}]*\})"


def _answer_region(text):
    i = text.rfind("<answer>")
    return text[i + len("<answer>") :] if i >= 0 else text


def _box(text):
    b = last_boxed(_answer_region(text))
    if b is None:
        b = last_boxed(text)
    if b is None and "<answer>" in text:
        r = _answer_region(text).split("</answer>")[0].strip()
        b = r if r and len(r) <= 200 else None
    return b


def clean_ans(s, plain_units=True):
    s = str(s).replace("掳", "°").strip()
    s = re.sub(r"^\\\[|\\\]\.?$", "", s).strip()
    s = s.replace("$", "").strip().rstrip(".").strip()
    m = re.match(
        r"^((?:\\mathrm\{)?[A-Za-z][A-Za-z.]*\}?(?:\s+[A-Za-z.]+)+|(?:\\mathrm\{)?[A-Za-z][A-Za-z.]+\}?)\s*=\s*(.+)$",
        s,
    )
    if m and not re.search(r"[\d^(]", m.group(1)):
        s = m.group(2).strip()
    s = re.sub(r"^=\s*", "", s)
    unit = _UNIT if plain_units else _UNIT_TEX
    for _ in range(3):
        s2 = re.sub(r"(?<=[\d}\s.)])\s*" + unit + r"\s*(\^\s*\{?\s*[23]\s*\}?)?\s*$", "", s).strip()
        if s2 == s or not s2:
            break
        s = s2
    return s.rstrip(".").strip()


def _num(s, plain_units=True):
    s = _strip(clean_ans(s, plain_units)).replace("^\\circ", "").replace("^{\\circ}", "")
    if "," in s and not re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s.replace(" ", "")):
        return None
    return _to_float(s)


def _mv(gt, p):
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gt}$"), parse(f"${p}$")))
    except (
        ImportError,
        ArithmeticError,
        ValueError,
        TypeError,
        SyntaxError,
        RecursionError,
        TimeoutError,
    ):
        return False


def math_eq(p, gt, tol=None, plain_units=True):
    if p is None:
        return False
    cp, cg = clean_ans(p, plain_units), clean_ans(gt, plain_units)

    def norm(x):
        return _strip(x).replace(" ", "").replace("^\\circ", "").replace("^{\\circ}", "").lower()

    if norm(cp) == norm(cg):
        return True
    a, b = _num(cp, plain_units), _num(cg, plain_units)
    if a is not None and b is not None:
        if re.fullmatch(r"-?\d+", _strip(cg).replace(" ", "").replace(",", "")):
            return a == b
        t = tol if tol is not None else 1e-3 * max(1.0, abs(b))
        if abs(a - b) <= t:
            return True
    if _mv(cg, cp):
        return True
    if "=" in cp and "=" in cg:
        return (
            math_eq(cp.split("=")[-1], cg.split("=")[-1], tol, plain_units)
            if cp.count("=") == cg.count("=") == 1
            else False
        )
    if "=" in cp and "=" not in cg and re.fullmatch(r"\s*[A-Za-z](_\{?\w+\}?)?\s*=.*", cp):
        return math_eq(cp.split("=", 1)[1], cg, tol, plain_units)
    if "=" in cg and "=" not in cp and re.fullmatch(r"\s*[A-Za-z](_\{?\w+\}?)?\s*=.*", cg):
        return math_eq(cp, cg.split("=", 1)[1], tol, plain_units)
    return False


def _mc_map(b, opts, letters):
    s = _strip(b)
    s = re.sub(r"^(?:option|choice|answer)\s*:?\s*", "", s, flags=re.IGNORECASE).strip()
    m = re.fullmatch(r"\(?([A-P])\)?", s)
    if m:
        return m.group(1) if m.group(1) in letters else None

    def normalize(x):
        return _strip(clean_ans(x)).replace(" ", "").rstrip(".")

    if opts:
        for f in (normalize, lambda x: normalize(x).lower()):
            exact = [letters[i] for i, o in enumerate(opts) if f(o) == f(b)]
            if len(exact) == 1:
                return exact[0]
            if len(exact) > 1:
                return None

    def lower(x):
        return normalize(x).lower()

    m = re.fullmatch(r"\(?([A-P])\)?(?:(?:[.:)]|\s)\s*(.*))?", s, re.DOTALL)
    if m and m.group(1) in letters:
        L1, rest = m.group(1), (m.group(2) or "").strip()
        if not rest or not opts:
            return L1
        if lower(rest) == lower(opts[letters.index(L1)]) or math_eq(rest, opts[letters.index(L1)]):
            return L1
        if any(lower(rest) == lower(o) for o in opts) or (
            _num(rest) is not None and _num(opts[letters.index(L1)]) is not None
        ):
            return None
        return L1
    if opts:
        eq = [letters[i] for i, o in enumerate(opts) if _num(o) is not None and math_eq(s, o)]
        if len(eq) == 1:
            return eq[0]
    return None


def _g_mc_opt(pred_text, item):
    m, gt = item["meta"], item["answer"]
    opts = m.get("options") or []
    letters = LET[: len(opts) or m.get("nopt", 5)]
    b = _box(pred_text)
    if b is not None:
        r = _mc_map(b, opts, letters)
        if r is not None:
            return r == gt or r in m.get("alt", []), r
    t = _answer_region(pred_text)
    for pat in (
        r"ANSWER\s*:\s*\**\s*\(?([A-P])\)?(?![A-Za-z])",
        r"(?:[Aa]nswer|[Oo]ption|[Cc]hoice)\s*(?:is|:)\s*:?\s*\**\s*\(?([A-P])\)?(?![A-Za-z])",
    ):
        hits = [h for h in re.findall(pat, t) if h in letters]
        if hits:
            return hits[-1] == gt or hits[-1] in m.get("alt", []), hits[-1]
    return False, b


def _g_letter(pred_text, item):
    letters = LET[: item["meta"].get("nopt", 4)]
    t = pred_text.strip()
    t1 = re.sub(r"[*`_]", "", t)
    m = re.fullmatch(r"\W*\(?([A-P])\)?\W*", t1)
    if m and m.group(1) in letters:
        return m.group(1) == item["answer"], m.group(1)
    for pat in (
        r"\\boxed\{\s*\(?([A-P])\)?",
        r"(?:[Aa]nswer|[Cc]hoice|[Oo]ption)\s*(?:is|:)?\s*:?\s*\(?([A-P])\)?(?![A-Za-z])",
    ):
        hits = [h for h in re.findall(pat, t1) if h in letters]
        if hits:
            return hits[-1] == item["answer"], hits[-1]
    m = re.match(r"^\W*\(?([A-P])\)?(?:[.:)]|\s|$)", t1)
    if m and m.group(1) in letters:
        return m.group(1) == item["answer"], m.group(1)
    m = re.search(r"(?<![A-Za-z])\(?([A-P])\)?\W*$", t1)
    if m and m.group(1) in letters:
        return m.group(1) == item["answer"], m.group(1)
    return False, None
