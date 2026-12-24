# ======================================================================
# csg_import.py - safe reader for OpenSCAD ".csg" files
# (OpenSCAD: File > Export > Export as CSG).
#
# A .csg file is the evaluated OpenSCAD tree: only primitives (cube,
# sphere, cylinder, polyhedron, circle, square, polygon), transforms
# (multmatrix) and operations (union, difference, intersection,
# linear_extrude, rotate_extrude). There are no variables or functions
# left, so it can be read WITHOUT running any code: this module is a
# plain tokenizer + recursive-descent parser with hard size / depth
# limits. Nothing in the file is ever executed or evaluated.
#
# .scad files need the OpenSCAD program itself to evaluate - not supported.
# ======================================================================
import os

import numpy as np

MAX_BYTES = 512 * 1024 ** 2
MAX_DEPTH = 300
MAX_NODES = 2_000_000

CONTAINERS = {"group", "union", "render", "color", "assign", "intersection_for"}
OPS3 = {"difference", "intersection"}
PRIMS3 = {"cube", "sphere", "cylinder", "polyhedron"}
PRIMS2 = {"square", "circle", "polygon"}
EXTRUDE = {"linear_extrude", "rotate_extrude"}
SUPPORTED = CONTAINERS | OPS3 | PRIMS3 | PRIMS2 | EXTRUDE | {"multmatrix"}
HINTS = {
    "hull": "hull()", "minkowski": "minkowski()", "offset": "offset()",
    "projection": "projection()", "resize": "resize()", "text": "text()",
    "import": "import() of another file", "surface": "surface()", "roof": "roof()",
}


class CsgError(Exception):
    pass


class Node:
    __slots__ = ("name", "args", "pos", "children", "line")

    def __init__(self, name, args, pos, children, line):
        self.name, self.args, self.pos, self.children, self.line = name, args, pos, children, line


# ----------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------
def _tokens(text):
    i, n, line = 0, len(text), 1
    punct = set("(){}[],;=")
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c in " \t\r\f\v":
            i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            if j < 0:
                raise CsgError("unterminated comment (line %d)" % line)
            line += text.count("\n", i, j)
            i = j + 2
        elif c in punct:
            yield c, c, line
            i += 1
        elif c == '"':
            j = i + 1
            out = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    j += 1
                out.append(text[j])
                j += 1
                if j - i > 10000:
                    raise CsgError("string too long (line %d)" % line)
            if j >= n:
                raise CsgError("unterminated string (line %d)" % line)
            yield "str", "".join(out), line
            i = j + 1
        elif c.isdigit() or c in "+-." :
            j = i + 1
            while j < n and (text[j].isdigit() or text[j] in ".eE" or
                             (text[j] in "+-" and text[j - 1] in "eE")):
                j += 1
            s = text[i:j]
            if s in ("-", "+"):
                yield "sign", s, line
            else:
                try:
                    yield "num", float(s), line
                except ValueError:
                    raise CsgError("bad number %r (line %d)" % (s[:30], line))
            i = j
        elif c.isalpha() or c in "_$":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            yield "id", text[i:j], line
            i = j
        else:
            raise CsgError("unexpected character %r (line %d)" % (c, line))
    yield "eof", None, line


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------
class _Parser:
    def __init__(self, text):
        self.it = _tokens(text)
        self.tok = next(self.it)
        self.nodes = 0

    def take(self, kind=None):
        t = self.tok
        if kind is not None and t[0] != kind:
            raise CsgError("expected %r but found %r (line %d)" % (kind, t[1], t[2]))
        self.tok = next(self.it)
        return t

    def value(self, depth):
        if depth > MAX_DEPTH:
            raise CsgError("nesting too deep")
        k, v, line = self.tok
        if k == "num":
            self.take()
            return v
        if k == "sign":
            self.take()
            x = self.value(depth + 1)
            if not isinstance(x, float):
                raise CsgError("bad value (line %d)" % line)
            return -x if v == "-" else x
        if k == "str":
            self.take()
            return v
        if k == "id":
            self.take()
            if v == "true":
                return True
            if v == "false":
                return False
            if v == "undef":
                return None
            if v in ("inf", "nan"):
                raise CsgError("infinite / NaN number (line %d)" % line)
            raise CsgError("unexpected name %r in a value (line %d)" % (v, line))
        if k == "[":
            self.take()
            out = []
            while self.tok[0] != "]":
                out.append(self.value(depth + 1))
                if self.tok[0] == ",":
                    self.take()
                elif self.tok[0] != "]":
                    raise CsgError("expected ',' or ']' (line %d)" % self.tok[2])
            self.take("]")
            return out
        raise CsgError("unexpected %r (line %d)" % (v, line))

    def statement(self, depth):
        if depth > MAX_DEPTH:
            raise CsgError("nesting too deep")
        # OpenSCAD modifier characters (!, #, %, *) never appear in exported csg
        k, name, line = self.take("id")
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise CsgError("too many objects")
        self.take("(")
        args, pos = {}, []
        while self.tok[0] != ")":
            if self.tok[0] == "id":
                # either name = value, or a bare value like true/false/undef
                save = self.tok
                self.take()
                if self.tok[0] == "=":
                    self.take()
                    args[save[1]] = self.value(depth + 1)
                else:
                    self.tok_back = None
                    if save[1] in ("true", "false", "undef"):
                        pos.append({"true": True, "false": False, "undef": None}[save[1]])
                    else:
                        raise CsgError("unexpected %r (line %d)" % (save[1], save[2]))
            else:
                pos.append(self.value(depth + 1))
            if self.tok[0] == ",":
                self.take()
            elif self.tok[0] != ")":
                raise CsgError("expected ',' or ')' (line %d)" % self.tok[2])
        self.take(")")
        children = []
        if self.tok[0] == ";":
            self.take()
        elif self.tok[0] == "{":
            self.take()
            while self.tok[0] != "}":
                if self.tok[0] == ";":
                    self.take()
                    continue
                children.append(self.statement(depth + 1))
            self.take("}")
        else:
            children.append(self.statement(depth + 1))
        return Node(name, args, pos, children, line)

    def program(self):
        out = []
        while self.tok[0] != "eof":
            if self.tok[0] == ";":
                self.take()
                continue
            out.append(self.statement(0))
        return Node("group", {}, [], out, 0)


def parse_file(path):
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise CsgError("file is larger than %d MB" % (MAX_BYTES // 1024 ** 2))
    if size == 0:
        raise CsgError("file is empty")
    with open(path, "rb") as f:
        raw = f.read()
    if b"\x00" in raw[:4096]:
        raise CsgError("not a text file (is it really an OpenSCAD .csg export?)")
    try:
        text = raw.decode("utf-8-sig")      # files saved by Notepad start with a BOM
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    root = _Parser(text).program()
    check(root)
    return root


def check(node, depth=0):
    """Rejects anything this converter cannot build, with a clear reason."""
    if depth > MAX_DEPTH:
        raise CsgError("nesting too deep")
    if node.name not in SUPPORTED:
        h = HINTS.get(node.name)
        if h:
            raise CsgError("the model uses %s, which needs OpenSCAD itself to compute. In OpenSCAD "
                           "press F6 (Render) and export as STL, then convert the STL." % h)
        raise CsgError("unknown OpenSCAD object '%s' (line %d)" % (node.name, node.line))
    for c in node.children:
        check(c, depth + 1)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def num(v, default=0.0, name="value"):
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, float):
        raise CsgError("%s must be a number" % name)
    if not np.isfinite(v):
        raise CsgError("%s is not finite" % name)
    return float(v)


def vec(v, n, default, name="value"):
    if v is None:
        return list(default)
    if isinstance(v, float):
        return [num(v, name=name)] * n
    if not isinstance(v, list) or len(v) < n:
        raise CsgError("%s must be a list of %d numbers" % (name, n))
    return [num(x, name=name) for x in v[:n]]


def matrix(node):
    m = node.args.get("m", node.pos[0] if node.pos else None)
    if not isinstance(m, list) or len(m) < 3:
        raise CsgError("bad multmatrix (line %d)" % node.line)
    M = np.eye(4)
    for i, row in enumerate(m[:4]):
        M[i, :] = vec(row, 4, [0, 0, 0, 0], "multmatrix")
    if not np.isfinite(M).all() or abs(np.linalg.det(M[:3, :3])) < 1e-300:
        raise CsgError("degenerate transform (line %d)" % node.line)
    return M


def is_mesh_only(node):
    """True if the tree is only polyhedra combined by union / transforms
    (e.g. exported surfaces) - then the mesh pipeline handles it."""
    if node.name == "polyhedron":
        return True
    if node.name in CONTAINERS or node.name == "multmatrix":
        return all(is_mesh_only(c) for c in node.children)
    return False


def count(node):
    return 1 + sum(count(c) for c in node.children)


def polyhedra_mesh(node, M=None, out=None):
    """All polyhedra of a mesh-only tree -> one triangle mesh (P, F)."""
    if M is None:
        M = np.eye(4)
    if out is None:
        out = []
    if node.name == "multmatrix":
        M = M @ matrix(node)
    if node.name == "polyhedron":
        pts = node.args.get("points", node.pos[0] if node.pos else None)
        fcs = node.args.get("faces", node.args.get("triangles"))
        if fcs is None and len(node.pos) > 1:
            fcs = node.pos[1]
        if not isinstance(pts, list) or not isinstance(fcs, list) or not pts or not fcs:
            raise CsgError("polyhedron without points / faces (line %d)" % node.line)
        P = np.array([vec(p, 3, [0, 0, 0], "point") for p in pts], dtype=np.float64)
        P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
        tris = []
        import meshcore as mc
        for f in fcs:
            if not isinstance(f, list) or len(f) < 3:
                continue
            idx = []
            for x in f:
                if not isinstance(x, float) or x != int(x) or not (0 <= x < len(P)):
                    raise CsgError("polyhedron face uses a point that does not exist (line %d)"
                                   % node.line)
                idx.append(int(x))
            if len(idx) == 3:
                tris.append(idx)
            else:
                t = mc._ear_clip(P, idx)
                if t is None:
                    t = [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
                tris.extend(list(x) for x in t)
        if np.linalg.det(M[:3, :3]) < 0:
            tris = [t[::-1] for t in tris]
        out.append((P, np.array(tris, dtype=np.int64)))
    for c in node.children:
        polyhedra_mesh(c, M, out)
    return out


def to_json(node):
    """Plain-data tree for the CAD-kernel process (no objects, no code)."""
    def clean(v):
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    return {"n": node.name, "a": {k: clean(v) for k, v in node.args.items()},
            "p": [clean(v) for v in node.pos], "c": [to_json(c) for c in node.children],
            "l": node.line}
