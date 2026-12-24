# ======================================================================
# kernel_ops - CAD-kernel tasks run in their OWN short-lived process, so a
# crash inside FreeCAD/OpenCASCADE can never take the conversion down
# (the caller just falls back). Data is exchanged through .npz/.json files
# in the private session folder.
#
#   python -I -B kernel_ops.py selfint  <mesh.npz> <out.json>
#   python -I -B kernel_ops.py decimate <mesh.npz> <out.npz> <tol> <reduction>
#   python -I -B kernel_ops.py verify   <file.step> <out.json>
#   python -I -B kernel_ops.py compare  <file.step> <out.npz> <tessellation mm>
#   python -I -B kernel_ops.py tessellate <file.step> <out.npz> <tolerance mm>
#   python -I -B kernel_ops.py holes    <file.step> <tools.json> <out.step> <out.json>
#   python -I -B kernel_ops.py sewsolid <surfaces.step> <out.step> <out.json> <max tol mm>
#   python -I -B kernel_ops.py tessfaces <file.step> <out.npz> <tolerance mm>
# ======================================================================
import json
import math
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # see stl2step_worker.py - avoids a 2 GB reservation

import numpy as np  # noqa: E402


def _mesh(path):
    import FreeCAD  # noqa: F401
    import Mesh
    with np.load(path, allow_pickle=False) as d:
        P, F = d["P"].copy(), d["F"].copy()
    return Mesh.Mesh(([FreeCAD.Vector(*r) for r in P.tolist()],
                      [tuple(r) for r in F.tolist()])), P, F


def selfint(src, dst):
    m, P, F = _mesh(src)
    pairs = m.getSelfIntersections()
    out = [[int(a), int(b)] for a, b, *_ in pairs]
    with open(dst, "w") as f:
        json.dump({"pairs": out}, f)


def decimate(src, dst, tol, red):
    import FreeCAD  # noqa: F401
    m, P, F = _mesh(src)
    m.decimate(float(tol), float(red))
    pts, fac = m.Topology
    np.savez(dst, P=np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64),
             F=np.array(fac, dtype=np.int64))


def verify(step, dst):
    import FreeCAD  # noqa: F401
    import Part
    t = time.time()
    s = Part.read(step)
    res = {
        "solids": len(s.Solids),
        "shells": len(s.Shells),
        "closed": all(x.isClosed() for x in s.Shells),
        "valid": bool(s.isValid()),
        "volume": float(s.Volume),
        "faces": len(s.Faces),
        "seconds": time.time() - t,
    }
    try:                    # exact outer box of the real geometry (curves included)
        bb = s.optimalBoundingBox(False, False)
        res["bbox"] = [bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax]
    except Exception:
        pass
    with open(dst, "w") as f:
        json.dump(res, f)


def tessellate(step, dst, tol):
    """STEP -> triangle mesh (for the surface texture). Shared edge points
    are identical in every face, so welding exact duplicates closes it."""
    import FreeCAD  # noqa: F401
    import Part
    s = Part.read(step)
    if not s.Solids:
        raise SystemExit(3)                     # caller: "no solid in the STEP"
    pts, tri = s.tessellate(float(tol))
    P = np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64)
    F = np.array(tri, dtype=np.int64).reshape(-1, 3)
    P, inv = np.unique(P, axis=0, return_inverse=True)
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    np.savez(dst, P=P, F=F, n=np.array([len(s.Solids)]))


def _solid_info(s):
    return {"solids": len(s.Solids), "shells": len(s.Shells),
            "closed": bool(s.Shells) and all(x.isClosed() for x in s.Shells),
            "valid": bool(s.isValid()), "volume": float(abs(s.Volume)), "faces": len(s.Faces)}


def holes(step, tools_json, dst_step, dst_json):
    """Cuts exact cylinders (the filled round holes) out of the solid."""
    import FreeCAD
    import Part
    t = time.time()
    s = Part.read(step)
    with open(tools_json) as f:
        tl = json.load(f)
    cyl = []
    for c in tl:
        cyl.append(Part.makeCylinder(c["r"], c["length"], FreeCAD.Vector(*c["base"]),
                                     FreeCAD.Vector(*c["dir"])))
    res = {"before": _solid_info(s)}
    try:
        cut = s.cut(cyl if len(cyl) > 1 else cyl[0])
        if not cut.isValid():
            cut = cut.copy()
            cut.fix(1e-7, 1e-7, 1e-7)
        res["after"] = _solid_info(cut)
        res["round_faces"] = sum(1 for fc in cut.Faces if fc.Surface.__class__.__name__ == "Cylinder")
        cut.exportStep(dst_step)
    except Exception as e:  # noqa: BLE001 - reported, the caller keeps the plain file
        res["error"] = str(e)[:300]
    res["seconds"] = time.time() - t
    with open(dst_json, "w") as f:
        json.dump(res, f)


def fuse(step, dst_step, dst_json):
    """All solids of the file fused into as few as possible (boolean union)."""
    import FreeCAD  # noqa: F401  (sets up the module path)
    import Part
    t = time.time()
    s = Part.read(step)
    sol = s.Solids
    res = {"before": _solid_info(s)}
    try:
        r = sol[0].fuse(sol[1:]) if len(sol) > 1 else sol[0]
        try:
            r = r.removeSplitter()
        except Exception:  # noqa: BLE001
            pass
        if not r.isValid():
            r = r.copy()
            r.fix(1e-7, 1e-7, 1e-7)
        res["after"] = _solid_info(r)
        r.exportStep(dst_step)
    except Exception as e:  # noqa: BLE001
        res["error"] = str(e)[:300]
    res["seconds"] = time.time() - t
    with open(dst_json, "w") as f:
        json.dump(res, f)


def sewsolid(step, dst_step, dst_json, max_tol):
    """Surfaces (a surface / shell STEP) -> ONE closed solid, exact
    surfaces kept: sewn at growing tolerances, every closed shell made a
    solid, the solids fused into one."""
    import FreeCAD  # noqa: F401  (sets up the module path)
    import Part
    t = time.time()
    s = Part.read(step)
    res = {"input": _solid_info(s), "input_faces": len(s.Faces)}
    faces = s.Faces
    if not faces:
        res["error"] = "the file has no faces"
    best = None
    size = s.BoundBox.DiagonalLength if faces else 1.0
    tols = [x for x in (1e-5, 1e-3, 0.01, 0.05, 0.2) if x <= max(max_tol, 1e-5) and x <= 0.02 * size + 1e-9]
    for tol in tols if faces else []:
        if time.time() - t > 90:          # messy surface sets: the mesh route is faster
            res["budget"] = True
            break
        # 1) general fuse with a fuzzy tolerance: edges / faces closer than
        #    tol become shared - works where plain sewing leaves faces out
        shells = []
        loose = 0
        try:
            gf, _ = faces[0].generalFuse(faces[1:], tol) if len(faces) > 1 else (faces[0], None)
            sh = Part.Shell(gf.Faces)
            if sh.isClosed() and sh.isValid():
                shells = [sh]
        except Exception:  # noqa: BLE001
            pass
        method = "fuzzy fuse"
        if not shells:
            # 2) classic sewing
            method = "sewing"
            sh = Part.Compound(faces).copy()
            try:
                sh.sewShape(tol)
            except Exception:  # noqa: BLE001
                continue
            shells = sh.Shells
            loose = len(sh.Faces) - sum(len(x.Faces) for x in shells)
        nclosed = sum(1 for x in shells if x.isClosed())
        res.setdefault("tries", []).append({"tol": tol, "shells": len(shells), "closed": nclosed,
                                           "loose_faces": loose, "method": method})
        if not shells or nclosed < len(shells) or loose:
            continue
        sols = []
        for x in shells:
            so = Part.Solid(x)
            if so.Volume < 0:
                so.reverse()
            sols.append(so)
        r = sols[0] if len(sols) == 1 else sols[0].fuse(sols[1:])
        if len(r.Solids) > 1:
            try:
                r = r.removeSplitter()
            except Exception:  # noqa: BLE001
                pass
        if not r.isValid():
            r = r.copy()
            r.fix(tol, tol, tol)
        best = (tol, r)
        break
    if best is not None:
        tol, r = best
        res["tol"] = tol
        res["result"] = _solid_info(r)
        r.exportStep(dst_step)
    res["seconds"] = time.time() - t
    with open(dst_json, "w") as f:
        json.dump(res, f)
    if best is None:
        raise SystemExit(4)


def tessellate_faces(step, dst, tol):
    """Every face of a STEP (solid or loose surfaces) as triangles, faces
    NOT joined - for surface STEPs that the mesh tools then sew / rebuild."""
    import FreeCAD  # noqa: F401  (sets up the module path)
    import Part
    s = Part.read(step)
    Ps, Fs, n = [], [], 0
    for fc in s.Faces:
        try:
            pts, tri = fc.tessellate(float(tol))
        except Exception:  # noqa: BLE001
            continue
        if not tri:
            continue
        Ps.append(np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64))
        Fs.append(np.array(tri, dtype=np.int64).reshape(-1, 3) + n)
        n += len(pts)
    if not Fs:
        raise SystemExit(3)
    np.savez(dst, P=np.concatenate(Ps), F=np.concatenate(Fs),
             info=np.array([len(s.Solids), len(s.Faces), len(s.Shells)]))


def compare(step, dst, tess):
    """Dimension check: the finished STEP as the CAD kernel sees it - exact
    outer box, volume, area and a fine triangulation (for the distances)."""
    import FreeCAD  # noqa: F401
    import Part
    t = time.time()
    s = Part.read(step)
    load_s = time.time() - t
    try:
        bb = s.optimalBoundingBox(False, False)
    except Exception:
        bb = s.BoundBox
    vol = float(sum(abs(x.Volume) for x in s.Solids)) if s.Solids else float(abs(s.Volume))
    pts, tri = s.tessellate(float(tess))
    np.savez(dst, P=np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64),
             F=np.array(tri, dtype=np.int64).reshape(-1, 3),
             bbox=np.array([bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax], dtype=np.float64),
             info=np.array([vol, float(s.Area), len(s.Faces), load_s], dtype=np.float64))


# ----------------------------------------------------------------------
# OpenSCAD CSG tree -> exact OpenCASCADE solid
# ----------------------------------------------------------------------
POLY_FN_MAX = 8        # $fn <= 8: the user wants a polygon (hex nut, square...)


class _Csg:
    def __init__(self):
        import FreeCAD
        import Part
        self.FC, self.Part = FreeCAD, Part
        self.notes = set()

    # -- values
    @staticmethod
    def num(v, d=0.0):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else d

    def vec(self, v, n, d):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return [float(v)] * n
        if isinstance(v, list) and len(v) >= n:
            return [self.num(x) for x in v[:n]]
        return list(d)

    def arg(self, nd, key, idx=None, default=None):
        if key in nd["a"]:
            return nd["a"][key]
        if idx is not None and len(nd["p"]) > idx:
            return nd["p"][idx]
        return default

    def fn(self, nd):
        return int(self.num(nd["a"].get("$fn"), 0))

    def V(self, x, y, z=0.0):
        return self.FC.Vector(x, y, z)

    def matrix(self, nd):
        m = self.arg(nd, "m", 0)
        M = self.FC.Matrix()
        vals = []
        for i in range(4):
            row = m[i] if i < len(m) else [0, 0, 0, 1 if i == 3 else 0]
            vals += [self.num(x) for x in (list(row) + [0, 0, 0, 0])[:4]]
        M.A = vals
        return M

    def transform(self, s, M):
        s = s.copy()
        s.transformShape(M, False, True)          # non-uniform scale -> geometry transform
        return s

    # -- combine
    def fuse(self, shapes):
        shapes = [s for s in shapes if s is not None and not s.isNull()]
        if not shapes:
            return None
        if len(shapes) == 1:
            return shapes[0]
        r = shapes[0].multiFuse(shapes[1:])
        return self.clean(r)

    def clean(self, s):
        try:
            r = s.removeSplitter()
            return r if not r.isNull() else s
        except Exception:
            return s

    # -- 3-D
    def build(self, nd):
        n = nd["n"]
        kids = nd["c"]
        if n in ("group", "union", "render", "color", "assign", "intersection_for"):
            return self.fuse([self.build(c) for c in kids])
        if n == "multmatrix":
            s = self.fuse([self.build(c) for c in kids])
            return None if s is None else self.transform(s, self.matrix(nd))
        if n == "difference":
            parts = [self.build(c) for c in kids]
            if not parts or parts[0] is None:
                return None
            rest = self.fuse(parts[1:])
            return parts[0] if rest is None else self.clean(parts[0].cut(rest))
        if n == "intersection":
            parts = [p for p in (self.build(c) for c in kids)]
            if not parts or any(p is None for p in parts):
                return None
            s = parts[0]
            for p in parts[1:]:
                s = s.common(p)
            return self.clean(s)
        if n == "cube":
            sz = self.vec(self.arg(nd, "size", 0, 1.0), 3, [1, 1, 1])
            if min(sz) <= 0:
                return None
            b = self.Part.makeBox(*sz)
            if self.arg(nd, "center", 1, False) is True:
                b.translate(self.V(-sz[0] / 2, -sz[1] / 2, -sz[2] / 2))
            return b
        if n == "sphere":
            r = self.num(self.arg(nd, "r", 0), 1.0)
            if "d" in nd["a"]:
                r = self.num(nd["a"]["d"]) / 2
            if r <= 0:
                return None
            if 0 < self.fn(nd) <= POLY_FN_MAX:
                self.notes.add("sphere with $fn <= %d written as a true sphere" % POLY_FN_MAX)
            return self.Part.makeSphere(r)
        if n == "cylinder":
            h = self.num(self.arg(nd, "h", 0), 1.0)
            r1 = self.num(nd["a"].get("r1", nd["a"].get("r", 1.0)), 1.0)
            r2 = self.num(nd["a"].get("r2", nd["a"].get("r", r1)), r1)
            if h <= 0 or (r1 <= 0 and r2 <= 0):
                return None
            z0 = -h / 2 if self.arg(nd, "center", None, False) is True else 0.0
            k = self.fn(nd)
            if 0 < k <= POLY_FN_MAX:
                s = self.prism_poly(k, r1, r2, h)
            elif abs(r1 - r2) < 1e-12:
                s = self.Part.makeCylinder(r1, h)
            else:
                s = self.Part.makeCone(r1, r2, h)
            s.translate(self.V(0, 0, z0))
            return s
        if n == "polyhedron":
            return self.polyhedron(nd)
        if n == "linear_extrude":
            return self.linear_extrude(nd)
        if n == "rotate_extrude":
            return self.rotate_extrude(nd)
        if n in ("square", "circle", "polygon"):
            self.notes.add("a flat 2-D shape outside an extrusion was ignored")
            return None
        raise ValueError("unsupported object %s" % n)

    def ngon(self, k, r, z=0.0):
        import math
        pts = [self.V(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k), z)
               for i in range(k)]
        return self.Part.makePolygon(pts + [pts[0]])

    def prism_poly(self, k, r1, r2, h):
        if r2 <= 0 or r1 <= 0:
            base = self.ngon(k, max(r1, r2), 0 if r1 > 0 else h)
            apex = self.V(0, 0, h if r1 > 0 else 0)
            faces = [self.Part.Face(base)]
            for e in base.Edges:
                a, b = e.Vertexes[0].Point, e.Vertexes[1].Point
                faces.append(self.Part.Face(self.Part.makePolygon([a, b, apex, a])))
            return self.Part.Solid(self.Part.Shell(faces))
        return self.Part.makeLoft([self.ngon(k, r1, 0), self.ngon(k, r2, h)], True)

    def polyhedron(self, nd):
        pts = self.arg(nd, "points", 0)
        fcs = nd["a"].get("faces", nd["a"].get("triangles", nd["p"][1] if len(nd["p"]) > 1 else None))
        P = [self.V(*self.vec(p, 3, [0, 0, 0])) for p in pts]
        faces = []
        for f in fcs:
            idx = [int(x) for x in f]
            if len(idx) < 3:
                continue
            ring = [P[i] for i in idx]
            try:
                w = self.Part.makePolygon(ring + [ring[0]])
                face = self.Part.Face(w)
                if face.isNull() or face.Area <= 0:
                    raise ValueError
                faces.append(face)
            except Exception:
                for k in range(1, len(ring) - 1):     # non-planar: fan of triangles
                    tri = [ring[0], ring[k], ring[k + 1]]
                    faces.append(self.Part.Face(self.Part.makePolygon(tri + [tri[0]])))
        sh = self.Part.Shell(faces)
        sh = sh.copy()
        sewn = self.Part.Shape(sh)
        sewn.sewShape()
        shells = sewn.Shells
        if not shells:
            raise ValueError("polyhedron could not be closed")
        solid = self.Part.Solid(shells[0])
        if solid.Volume < 0:
            solid.reverse()
        return solid

    # -- 2-D (faces in the XY plane)
    def build2d(self, nd):
        n = nd["n"]
        kids = nd["c"]
        if n in ("group", "union", "render", "color", "assign"):
            return self.fuse2d([self.build2d(c) for c in kids])
        if n == "multmatrix":
            s = self.fuse2d([self.build2d(c) for c in kids])
            return None if s is None else self.transform(s, self.matrix(nd))
        if n == "difference":
            parts = [self.build2d(c) for c in kids]
            if not parts or parts[0] is None:
                return None
            rest = self.fuse2d(parts[1:])
            return parts[0] if rest is None else self.clean(parts[0].cut(rest))
        if n == "intersection":
            parts = [self.build2d(c) for c in kids]
            if not parts or any(p is None for p in parts):
                return None
            s = parts[0]
            for p in parts[1:]:
                s = s.common(p)
            return self.clean(s)
        if n == "square":
            sz = self.vec(self.arg(nd, "size", 0, 1.0), 2, [1, 1])
            if min(sz) <= 0:
                return None
            f = self.Part.makePlane(sz[0], sz[1])
            if self.arg(nd, "center", 1, False) is True:
                f.translate(self.V(-sz[0] / 2, -sz[1] / 2))
            return f
        if n == "circle":
            r = self.num(self.arg(nd, "r", 0), 1.0)
            if "d" in nd["a"]:
                r = self.num(nd["a"]["d"]) / 2
            if r <= 0:
                return None
            k = self.fn(nd)
            if 0 < k <= POLY_FN_MAX:
                return self.Part.Face(self.ngon(k, r))
            return self.Part.Face(self.Part.Wire(self.Part.makeCircle(r)))
        if n == "polygon":
            pts = [self.V(*self.vec(p, 2, [0, 0])) for p in self.arg(nd, "points", 0, [])]
            paths = self.arg(nd, "paths", 1, None)
            if not paths:
                paths = [list(range(len(pts)))]
            face = None
            for k, path in enumerate(paths):
                ring = [pts[int(i)] for i in path]
                if len(ring) < 3:
                    continue
                f = self.Part.Face(self.Part.makePolygon(ring + [ring[0]]))
                if face is None:
                    face = f
                else:                                   # OpenSCAD: later paths are holes
                    face = face.cut(f)
            return face
        raise ValueError("object %s cannot be used inside an extrusion" % n)

    def fuse2d(self, shapes):
        shapes = [s for s in shapes if s is not None and not s.isNull()]
        if not shapes:
            return None
        s = shapes[0]
        for t in shapes[1:]:
            s = s.fuse(t)
        return self.clean(s)

    def linear_extrude(self, nd):
        base = self.fuse2d([self.build2d(c) for c in nd["c"]])
        if base is None:
            return None
        h = self.num(self.arg(nd, "height", 0), 100.0)
        if h <= 0:
            return None
        if abs(self.num(nd["a"].get("twist"), 0)) > 1e-12:
            raise ValueError("linear_extrude with twist is not supported - export as STL instead")
        sc = self.vec(nd["a"].get("scale", 1.0), 2, [1, 1])
        if abs(sc[0] - 1) > 1e-12 or abs(sc[1] - 1) > 1e-12:
            solids = []
            for f in base.Faces:
                if len(f.Wires) != 1:
                    raise ValueError("linear_extrude with scale on a shape with holes is not supported")
                w2 = f.OuterWire.copy()
                M = self.FC.Matrix()
                M.scale(sc[0], sc[1], 1)
                w2 = self.transform(w2, M)
                w2.translate(self.V(0, 0, h))
                solids.append(self.Part.makeLoft([f.OuterWire, w2], True))
            s = self.fuse(solids)
        else:
            s = base.extrude(self.V(0, 0, h))
        if self.arg(nd, "center", None, False) is True:
            s.translate(self.V(0, 0, -h / 2))
        return s

    def rotate_extrude(self, nd):
        base = self.fuse2d([self.build2d(c) for c in nd["c"]])
        if base is None:
            return None
        ang = self.num(nd["a"].get("angle"), 360.0)
        bb = base.BoundBox
        if bb.XMin < -1e-9:
            raise ValueError("rotate_extrude: the 2-D shape must lie at x >= 0")
        M = self.FC.Matrix()
        M.rotateX(1.5707963267948966)                   # XY plane -> XZ plane
        f = self.transform(base, M)
        return f.revolve(self.V(0, 0, 0), self.V(0, 0, 1), ang)


def csg(src, dst_step, dst_json):
    import FreeCAD  # noqa: F401  (sets up the module path)
    import Part  # noqa: F401
    with open(src) as f:
        tree = json.load(f)
    t = time.time()
    b = _Csg()
    try:
        s = b.build(tree)
        if s is None or s.isNull() or not s.Solids:
            raise ValueError("the model produced no solid (empty result)")
    except Exception as e:
        with open(dst_json, "w") as f:
            json.dump({"error": str(e)[:300]}, f)
        raise SystemExit(4)
    if not s.isValid():
        s = s.copy()
        s.fix(1e-7, 1e-7, 1e-7)
    kinds = {}
    for fc in s.Faces:
        k = fc.Surface.__class__.__name__
        kinds[k] = kinds.get(k, 0) + 1
    s.exportStep(dst_step)
    with open(dst_json, "w") as f:
        json.dump({"solids": len(s.Solids), "valid": bool(s.isValid()), "volume": float(s.Volume),
                   "faces": len(s.Faces), "kinds": kinds, "notes": sorted(b.notes),
                   "seconds": time.time() - t}, f)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "selfint":
        selfint(sys.argv[2], sys.argv[3])
    elif task == "decimate":
        decimate(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif task == "verify":
        verify(sys.argv[2], sys.argv[3])
    elif task == "tessellate":
        tessellate(sys.argv[2], sys.argv[3], sys.argv[4])
    elif task == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    elif task == "csg":
        csg(sys.argv[2], sys.argv[3], sys.argv[4])
    elif task == "holes":
        holes(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif task == "sewsolid":
        sewsolid(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))
    elif task == "tessfaces":
        tessellate_faces(sys.argv[2], sys.argv[3], sys.argv[4])
    elif task == "fuse":
        fuse(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(2)
