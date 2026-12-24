# ======================================================================
# adaptive.py - "CAD-friendly" adaptive conversion of a closed mesh.
#
#   * Round areas are recognised and written as TRUE analytic surfaces:
#       cylinders (holes, bosses, pins, fillets), cones (chamfers,
#       countersinks), spheres (fillet corners, domes) - exact radius,
#       so CAD can measure / mate / edit them.
#   * Flat areas become single planes (within a tolerance).
#   * Borders between them become exact lines, circles or ellipses.
#     A surface is only made exact if ALL its borders can be represented
#     exactly; every border is checked numerically on both surfaces.
#   * Everything else (free-form, texture, small curves) is simplified
#     within the chosen tolerance by a quadric edge-collapse simplifier
#     that never touches the recognised surfaces.
#   * Hole-like round areas that cannot be made exact are protected:
#     their triangles are kept unchanged (full precision).
#
# Pure numpy (no CAD kernel needed). Output: faces for meshcore.write_step
# plus the curved edges.
# ======================================================================
import time
from collections import deque

import numpy as np

import meshcore as mc

TOL_LEVELS = {1: 0.05, 2: 0.2, 3: 0.5}       # mode -> free-form tolerance (mm)
MAX_PATCHES_FOR_SPHERES = 300_000            # sphere / cone search cost limit
DEBUG = None
LOOSE = 0.0      # loose plane merging breaks exact corners - free-form simplifier flattens instead
TWO_PI = 2 * np.pi


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-300)


def basis(a):
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(a, t))
    return e1, np.cross(a, e1)


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def fit_circle(Q):
    """Geometric circle fit to 2-D points. Returns (center, r, max |residual|)."""
    if len(Q) < 3:
        return None, 0.0, np.inf
    x, y = Q[:, 0], Q[:, 1]
    A = np.c_[x, y, np.ones(len(x))]
    try:
        sol = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)[0]
    except np.linalg.LinAlgError:
        return None, 0.0, np.inf
    c = -0.5 * sol[:2]
    r2 = c @ c - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None, 0.0, np.inf
    r = np.sqrt(r2)
    for _ in range(6):                         # Gauss-Newton on the true distance
        d = Q - c
        rho = np.linalg.norm(d, axis=1)
        if (rho == 0).any():
            break
        J = np.c_[-d / rho[:, None], -np.ones(len(Q))]
        try:
            step = np.linalg.lstsq(J, -(rho - r), rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        c = c + step[:2]
        r = r + step[2]
        if np.abs(step).max() < 1e-14 * max(1.0, r):
            break
    res = np.abs(np.linalg.norm(Q - c, axis=1) - r)
    return c, float(r), float(res.max())


def fit_sphere(X):
    if len(X) < 4:
        return None, 0.0, np.inf
    A = np.c_[2 * X, np.ones(len(X))]
    try:
        sol, *_ = np.linalg.lstsq(A, (X * X).sum(1), rcond=None)
    except np.linalg.LinAlgError:
        return None, 0.0, np.inf
    c = sol[:3]
    r2 = sol[3] + c @ c
    if not np.isfinite(r2) or r2 <= 0:
        return None, 0.0, np.inf
    for _ in range(5):
        d = X - c
        rho = np.linalg.norm(d, axis=1)
        if (rho == 0).any():
            break
        r = np.sqrt(r2) if _ == 0 else r
        J = np.c_[-d / rho[:, None], -np.ones(len(X))]
        try:
            step = np.linalg.lstsq(J, -(rho - r), rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        c = c + step[:3]
        r = r + step[3]
    else:
        pass
    r = float(np.linalg.norm(X - c, axis=1).mean())
    return c, r, float(np.abs(np.linalg.norm(X - c, axis=1) - r).max())


# ----------------------------------------------------------------------
# Surfaces: signed distance + gradient
# ----------------------------------------------------------------------
def sdist(s, X):
    t = s["type"]
    if t == "plane":
        return X @ s["n"] - s["d"], np.broadcast_to(s["n"], X.shape)
    if t == "cyl":
        q = X - s["c"]
        a = s["a"]
        qp = q - (q @ a)[:, None] * a
        rho = np.linalg.norm(qp, axis=1)
        return rho - s["r"], qp / np.maximum(rho, 1e-300)[:, None]
    if t == "cone":
        q = X - s["A"]
        a = s["a"]
        h = q @ a
        qp = q - h[:, None] * a
        rho = np.linalg.norm(qp, axis=1)
        ca, sa = np.cos(s["al"]), np.sin(s["al"])
        return rho * ca - h * sa, ca * qp / np.maximum(rho, 1e-300)[:, None] - sa * a
    q = X - s["c"]
    rho = np.linalg.norm(q, axis=1)
    return rho - s["R"], q / np.maximum(rho, 1e-300)[:, None]


def axis_of(s):
    if s["type"] == "cyl":
        return s["c"], s["a"]
    if s["type"] == "cone":
        return s["A"], s["a"]
    return None, None


# ----------------------------------------------------------------------
# Lossless planar patches and their adjacency
# ----------------------------------------------------------------------
class Patches:
    def __init__(self, P, F, T, pid):
        nv = len(P)
        self.pid = pid
        npc = int(pid.max()) + 1
        self.npc = npc
        cr = mc.tri_normals(P, F)
        self.area = 0.5 * np.bincount(pid, np.linalg.norm(cr, axis=1), npc)
        self.n = unit(np.stack([np.bincount(pid, cr[:, k], npc) for k in range(3)], 1))
        self.nfaces = np.bincount(pid, minlength=npc)
        key = np.unique(np.repeat(pid, 3).astype(np.int64) * nv + F.ravel())
        self.vv = key % nv
        self.vptr = np.searchsorted(key // nv, np.arange(npc + 1))
        tw = T.twin
        h = np.nonzero(tw >= 0)[0]
        t = tw[h]
        pa, pb = pid[h // 3], pid[t // 3]
        sel = (pa != pb) & (h < t)
        self.epa, self.epb = pa[sel], pb[sel]
        self.eu, self.ev = T.he_from[h[sel]], T.he_to[h[sel]]
        a = np.r_[self.epa, self.epb].astype(np.int64)
        b = np.r_[self.epb, self.epa]
        k = np.unique(a * npc + b)
        self.nb = k % npc
        self.nptr = np.searchsorted(k // npc, np.arange(npc + 1))
        self.cen = np.stack([np.bincount(np.repeat(np.arange(npc), np.diff(self.vptr)),
                                         P[self.vv][:, k], npc) for k in range(3)], 1) \
            / np.maximum(np.diff(self.vptr), 1)[:, None]

    def verts(self, p):
        return self.vv[self.vptr[p]:self.vptr[p + 1]]

    def nbrs(self, p):
        return self.nb[self.nptr[p]:self.nptr[p + 1]]

    def verts_of(self, members):
        return np.unique(np.concatenate([self.verts(p) for p in members]))


def _ruling_edges(P, pat):
    """Patch edges that look like a ruling of a cylinder / cone: the bend
    axis (n1 x n2) runs along the edge."""
    na, nb = pat.n[pat.epa], pat.n[pat.epb]
    cosang = (na * nb).sum(1)
    cr = np.cross(na, nb)
    crn = np.linalg.norm(cr, axis=1)
    e = P[pat.ev] - P[pat.eu]
    el = np.linalg.norm(e, axis=1)
    axial = np.abs((cr * e).sum(1)) / np.maximum(crn * el, 1e-300)
    ok = (cosang < np.cos(np.radians(0.2))) & (cosang > np.cos(np.radians(50))) & (axial > 0.999)
    return ok, cr / np.maximum(crn, 1e-300)[:, None], el


# ----------------------------------------------------------------------
# Generic region growing with a surface model
# ----------------------------------------------------------------------
def _grow(P, pat, owner, start, model, fit, tolC, max_refit=True):
    """BFS over patches from `start`, accepting patches whose vertices lie
    within tolC of `model` and whose normal matches it. Refits at doubling."""
    members = list(start)
    tested = set(members)
    Vall = [pat.verts(p) for p in members]
    nV = sum(len(v) for v in Vall)
    lastfit = nV
    queue = deque(int(x) for p in members for x in pat.nbrs(p))
    sense = model["sense"]
    while queue:
        q = queue.popleft()
        if q in tested:
            continue
        tested.add(q)
        if owner[q] >= 0:
            continue
        Vq = pat.verts(q)
        d, g = sdist(model, P[Vq])
        if np.abs(d).max() > tolC:
            continue
        _, gc = sdist(model, pat.cen[q][None])
        if float(gc[0] @ pat.n[q]) * sense < 0.95:
            continue
        members.append(q)
        Vall.append(Vq)
        nV += len(Vq)
        queue.extend(int(x) for x in pat.nbrs(q) if int(x) not in tested)
        if max_refit and nV >= 2 * lastfit:
            lastfit = nV
            m2 = fit(np.unique(np.concatenate(Vall)), members)
            if m2 is not None:
                m2["sense"] = sense
                d2, _ = sdist(m2, P[np.unique(np.concatenate(Vall))])
                if np.abs(d2).max() <= tolC:
                    model = m2
    return members, model


def _coverage(P, V, s):
    """Angular coverage (radians) of the vertices around the axis / center."""
    c, a = axis_of(s)
    if a is None:
        return TWO_PI
    e1, e2 = basis(a)
    q = P[V] - c
    phi = np.sort(np.arctan2(q @ e2, q @ e1))
    gaps = np.diff(np.r_[phi, phi[0] + TWO_PI])
    return float(TWO_PI - gaps.max()), phi


def _sense(P, pat, members, s):
    _, g = sdist(s, pat.cen[members])
    dots = (g * pat.n[members]).sum(1)
    w = pat.area[members]
    sgn = 1.0 if (dots * w).sum() > 0 else -1.0
    return sgn, float((dots * sgn).min())


# --- cylinders ------------------------------------------------------------
def _cyl_fit_axis(P, V, a):
    e1, e2 = basis(a)
    c2, r, res = fit_circle(P[V] @ np.c_[e1, e2])
    if c2 is None or r > 1e5:
        return None
    return dict(type="cyl", c=c2[0] * e1 + c2[1] * e2, a=a.copy(), r=r)


def _cyl_fit(P, pat, members, a0):
    """Cylinder through the patches: axis from the face normals (they are all
    perpendicular to it) when well determined, else a0; then circle fit."""
    N = pat.n[members]
    w = pat.area[members]
    M = (N * w[:, None]).T @ N
    ev, vec = np.linalg.eigh(M)
    a = a0
    if ev[1] > 20 * max(ev[0], 1e-300) and ev[1] > 1e-6 * ev[2]:
        a = vec[:, 0] * (1.0 if vec[:, 0] @ a0 > 0 else -1.0)
    return _cyl_fit_axis(P, pat.verts_of(members), a)


_BUDGET = {"end": float("inf"), "hit": False}


def _out_of_time(i):
    """Search time budget (very large organic meshes have millions of
    candidate seeds; past the budget the rest stays triangles)."""
    if i & 255 == 0 and time.time() > _BUDGET["end"]:
        _BUDGET["hit"] = True
    return _BUDGET["hit"]


def find_cylinders(P, pat, owner, surfs, tolC, ruling, rdir, el, min_cov=25, skip_failed=False):
    """skip_failed: seeds inside a small region that already failed are not
    retried - a different (greedy) order, which wins on some parts."""
    seeds = np.nonzero(ruling)[0]
    seeds = seeds[np.argsort(-el[seeds], kind="stable")]
    dead = np.zeros(pat.npc, bool)
    for i, s_ in enumerate(seeds.tolist()):
        if _out_of_time(i):
            return
        pa, pb = int(pat.epa[s_]), int(pat.epb[s_])
        if owner[pa] >= 0 or owner[pb] >= 0 or (dead[pa] and dead[pb]):
            continue
        a = rdir[s_]
        V = pat.verts_of([pa, pb])
        m = _cyl_fit_axis(P, V, a)
        if m is None or np.abs(sdist(m, P[V])[0]).max() > tolC:
            continue
        m["sense"], worst = _sense(P, pat, [pa, pb], m)
        if worst < 0.95:
            continue
        members, m = _grow(P, pat, owner, [pa, pb], m,
                           lambda VV, mem, a=a: _cyl_fit(P, pat, mem, a), tolC)
        if not _accept(P, pat, owner, surfs, members, m, tolC, min_cov) \
                and skip_failed and len(members) <= 3:
            dead[members] = True


def _accept(P, pat, owner, surfs, members, m, tolC, min_cov=25):
    V = pat.verts_of(members)
    if np.abs(sdist(m, P[V])[0]).max() > tolC:
        return False
    if m["type"] in ("cyl", "cone"):
        cov, phi = _coverage(P, V, m)
        scale = m.get("r", 1.0)
        q = np.unique(np.round(phi * scale / max(tolC, 1e-9)))
        if len(q) < 4 or cov < np.radians(min_cov):
            return False
        # a hexagon / octagon is a deliberate polygon, not a coarse circle:
        # round only with >= 16 segments per full turn (steps <= 22.5 deg)
        ph = np.unique(np.round(phi, 6))
        steps = np.diff(np.r_[ph, ph[0] + TWO_PI])
        steps = np.sort(steps)[:-1] if cov < TWO_PI - 1e-6 or len(steps) < 2 else steps
        if len(steps) and steps.max() > np.radians(22.5) + 1e-9:
            return False
        m["cov"] = cov
    else:
        m["cov"] = TWO_PI
        if len(members) < 4:
            return False
    m["sense"], worst = _sense(P, pat, members, m)
    if worst < 0.9:
        return False
    m["patches"] = np.array(members, dtype=np.int64)
    owner[members] = len(surfs)
    surfs.append(m)
    return True


# --- cones -------------------------------------------------------------------
def _cone_fit(P, pat, members):
    N = pat.n[members]
    if len(members) < 3:
        return None
    w = np.sqrt(pat.area[members])
    M = np.c_[N, -np.ones(len(N))] * w[:, None]
    try:
        _, sv, vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    x = vt[-1]
    na = np.linalg.norm(x[:3])
    if na < 1e-9:
        return None
    a = x[:3] / na
    b = np.array([pat.n[p] @ P[pat.verts(p)[0]] for p in members])
    try:
        A, *_ = np.linalg.lstsq(N * w[:, None], b * w, rcond=None)
    except np.linalg.LinAlgError:
        return None
    V = pat.verts_of(members)
    q = P[V] - A
    h = q @ a
    if np.median(h) < 0:
        a, h = -a, -h
    rho = np.linalg.norm(q - h[:, None] * a, axis=1)
    if (h <= 0).any():
        return None
    al = float(np.arctan2(rho, h).mean())
    if not (np.radians(3) < al < np.radians(87)):
        return None
    return dict(type="cone", A=A, a=a, al=al, h0=float(np.median(h)))


def find_cones(P, pat, owner, surfs, tolC, ruling, el, min_cov=25):
    # ruling adjacency restricted to free patches
    sel = np.nonzero(ruling)[0]
    adj = {}
    for e in sel.tolist():
        a_, b_ = int(pat.epa[e]), int(pat.epb[e])
        adj.setdefault(a_, []).append(b_)
        adj.setdefault(b_, []).append(a_)
    seeds = sel[np.argsort(-el[sel], kind="stable")]
    tried = set()
    for i, s_ in enumerate(seeds.tolist()):
        if _out_of_time(i):
            return
        pa = int(pat.epa[s_])
        if owner[pa] >= 0 or pa in tried:
            continue
        strip, q = [pa], deque([pa])
        seen = {pa}
        while q and len(strip) < 48:
            x = q.popleft()
            for y in adj.get(x, []):
                if y not in seen and owner[y] < 0:
                    seen.add(y)
                    strip.append(y)
                    q.append(y)
        tried.update(strip)
        if len(strip) < 3:
            continue
        m = _cone_fit(P, pat, strip)
        if m is None:
            continue
        V = pat.verts_of(strip)
        if np.abs(sdist(m, P[V])[0]).max() > tolC:
            continue
        m["sense"], worst = _sense(P, pat, strip, m)
        if worst < 0.95:
            continue
        members, m = _grow(P, pat, owner, strip, m, lambda VV, mem: _cone_fit(P, pat, mem), tolC)
        m["r"] = m["h0"] * np.tan(m["al"])
        _accept(P, pat, owner, surfs, members, m, tolC, min_cov)


# --- spheres -----------------------------------------------------------------
def _sph_fit(P, V):
    c, R, res = fit_sphere(P[V])
    if c is None or R > 1e5:
        return None
    return dict(type="sph", c=c, R=R)


def find_spheres(P, pat, owner, surfs, tolC):
    free = np.nonzero(owner < 0)[0]
    if len(free) > MAX_PATCHES_FOR_SPHERES:
        return
    order = free[np.argsort(-pat.area[free], kind="stable")]
    tried = np.zeros(pat.npc, bool)
    for i, p in enumerate(order.tolist()):
        if _out_of_time(i):
            return
        if owner[p] >= 0 or tried[p]:
            continue
        tried[p] = True
        nb = [int(x) for x in pat.nbrs(p) if owner[x] < 0]
        if len(nb) < 3:
            continue
        start = [p] + nb
        V = pat.verts_of(start)
        m = _sph_fit(P, V)
        if m is None or np.abs(sdist(m, P[V])[0]).max() > tolC:
            continue
        # must be doubly curved: normals not all perpendicular to one axis
        N = pat.n[start]
        sv = np.linalg.svd(N - 0 * N, compute_uv=False)
        if sv[-1] < 0.05 * sv[0]:
            continue
        m["sense"], worst = _sense(P, pat, start, m)
        if worst < 0.95:
            continue
        members, m = _grow(P, pat, owner, start, m, lambda VV, mem: _sph_fit(P, VV), tolC)
        if _accept(P, pat, owner, surfs, members, m, tolC):
            tried[members] = True


def merge_same(P, pat, owner, surfs, tolC):
    """Neighbouring regions on the same cylinder / sphere (split by the
    growing order) are merged into one."""
    pa, pb = owner[pat.epa], owner[pat.epb]
    sel = (pa >= 0) & (pb >= 0) & (pa != pb)
    pairs = np.unique(np.sort(np.c_[pa[sel], pb[sel]], axis=1), axis=0)
    parent = list(range(len(surfs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in pairs.tolist():
        s, t = surfs[i], surfs[j]
        if s is None or t is None or s["type"] != t["type"] or s["sense"] != t["sense"]:
            continue
        if s["type"] == "cyl":
            lim = max(tolC, 0.02 * max(s["r"], t["r"]))
            if abs(s["a"] @ t["a"]) < np.cos(np.radians(1.0)) or abs(s["r"] - t["r"]) > lim:
                continue
            d = t["c"] - s["c"]
            if np.linalg.norm(d - (d @ s["a"]) * s["a"]) > lim:
                continue
            mem = np.r_[s["patches"], t["patches"]].tolist()
            m = _cyl_fit(P, pat, mem, s["a"])
            V = pat.verts_of(mem)
            if m is None or np.abs(sdist(m, P[V])[0]).max() > tolC:
                continue
        elif s["type"] == "sph":
            lim = max(tolC, 0.02 * max(s["R"], t["R"]))
            if abs(s["R"] - t["R"]) > lim or np.linalg.norm(s["c"] - t["c"]) > lim:
                continue
            V = pat.verts_of(np.r_[s["patches"], t["patches"]].tolist())
            m = _sph_fit(P, V)
            if m is None or np.abs(sdist(m, P[V])[0]).max() > tolC:
                continue
        else:
            continue
        parent[find(i)] = find(j)
    groups = {}
    for i in range(len(surfs)):
        if surfs[i] is not None:
            groups.setdefault(find(i), []).append(i)
    for root, ids in groups.items():
        if len(ids) < 2:
            continue
        mem = np.concatenate([surfs[i]["patches"] for i in ids])
        big = max(ids, key=lambda i: len(surfs[i]["patches"]))
        s = surfs[big]
        V = pat.verts_of(mem.tolist())
        m = _cyl_fit(P, pat, mem.tolist(), s["a"]) if s["type"] == "cyl" else _sph_fit(P, V)
        if m is None or np.abs(sdist(m, P[V])[0]).max() > tolC:
            continue
        m["sense"] = s["sense"]
        m["patches"] = mem
        m["cov"] = _coverage(P, V, m)[0] if m["type"] == "cyl" else TWO_PI
        for i in ids:
            surfs[i] = None
        surfs[big] = m
        owner[mem] = big


# ----------------------------------------------------------------------
# Planes (lossless patches, optionally merged within a tolerance)
# ----------------------------------------------------------------------
def find_planes(P, pat, owner, surfs, dtol, eps, min_area=0.0, all_small=False):
    """Flat patches smaller than min_area are left free for the simplifier
    when they are facets of a curved surface (every edge to a neighbour
    bends less than 20 deg - e.g. the flat quads of a tessellated slat), or
    always when all_small (very large meshes). Small flats with sharp edges
    (chamfers, steps) stay exact."""
    loose = dtol > eps * 1.5
    order = np.argsort(-pat.area, kind="stable")
    cosb = (pat.n[pat.epa] * pat.n[pat.epb]).sum(1)
    sharp = np.zeros(pat.npc, bool)
    sh = cosb < np.cos(np.radians(20))
    sharp[pat.epa[sh]] = True
    sharp[pat.epb[sh]] = True
    # flats touching a found round face (tangent walls of slots, flats next
    # to fillets) are needed for its clean border - keep them too
    ra, rb = owner[pat.epa] >= 0, owner[pat.epb] >= 0
    sharp[pat.epb[ra]] = True
    sharp[pat.epa[rb]] = True
    for s in order.tolist():
        if owner[s] >= 0:
            continue
        n = pat.n[s].copy()
        V = pat.verts(s)
        if not loose:
            if pat.nfaces[s] < 2 or (pat.area[s] < min_area and (all_small or not sharp[s])):
                continue
            owner[s] = len(surfs)
            surfs.append(dict(type="plane", n=n, d=float((P[V] @ n).mean()), lossless=True,
                              patches=np.array([s]), area=float(pat.area[s])))
            continue
        d = float((P[V] @ n).mean())
        members, tested = [s], {s}
        Vall = [V]
        nV, lastfit = len(V), len(V)
        queue = deque(int(x) for x in pat.nbrs(s))
        while queue:
            q = queue.popleft()
            if q in tested:
                continue
            tested.add(q)
            if owner[q] >= 0 or pat.n[q] @ n < 0.9:
                continue
            Vq = pat.verts(q)
            if np.abs(P[Vq] @ n - d).max() > dtol:
                continue
            members.append(q)
            Vall.append(Vq)
            nV += len(Vq)
            queue.extend(int(x) for x in pat.nbrs(q) if int(x) not in tested)
            if nV >= 2 * lastfit and nV > 8:
                lastfit = nV
                Vc = np.unique(np.concatenate(Vall))
                Q = P[Vc]
                cen = Q.mean(0)
                w, vec = np.linalg.eigh((Q - cen).T @ (Q - cen))
                nn = vec[:, 0] * (1 if vec[:, 0] @ n > 0 else -1)
                dn = float(cen @ nn)
                if nn @ n > 0.99 and np.abs(Q @ nn - dn).max() <= dtol:
                    n, d = nn, dn
        if len(members) == 1 and pat.nfaces[s] < 2:
            continue
        lossless = len(members) == 1
        if lossless:
            d = float((P[V] @ n).mean())
        owner[members] = len(surfs)
        surfs.append(dict(type="plane", n=n, d=d, lossless=lossless,
                          patches=np.array(members), area=float(pat.area[members].sum())))


# ----------------------------------------------------------------------
# Region boundaries
# ----------------------------------------------------------------------
def region_loops(F, T, fs, rid, sid):
    """Boundary loops (vertex lists, same direction as the triangles) of the
    faces fs (all with rid == sid) + {vertex: half-edge}. None if pinched."""
    hs = (fs[:, None] * 3 + np.arange(3)).ravel()
    t = T.twin[hs]
    bnd = hs[(t < 0) | (rid[np.maximum(t, 0) // 3] != sid)]
    if len(bnd) == 0:
        return None, None
    nxt, hof = {}, {}
    for h in bnd.tolist():
        u = int(T.he_from[h])
        if u in nxt:
            return None, None
        nxt[u] = int(T.he_to[h])
        hof[u] = h
    loops, seen = [], set()
    for u0 in nxt:
        if u0 in seen:
            continue
        loop, u = [], u0
        while u not in seen:
            seen.add(u)
            loop.append(u)
            u = nxt.get(u)
            if u is None:
                return None, None
        if u != u0:
            return None, None
        loops.append(loop)
    return loops, hof


def chains_of(loops, hof, T, rid):
    """Split loops into chains with one neighbour each.
    Returns [(vertex list, neighbour sid or -1, closed)]."""
    out = []
    for loop in loops:
        L = len(loop)
        nb = [int(rid[T.twin[hof[u]] // 3]) for u in loop]
        if all(x == nb[0] for x in nb):
            out.append((loop + [loop[0]], nb[0], True))
            continue
        k0 = next(k for k in range(L) if nb[k] != nb[k - 1])
        k = k0
        while k < k0 + L:
            cur = nb[k % L]
            ch = [loop[k % L]]
            while k < k0 + L and nb[k % L] == cur:
                k += 1
                ch.append(loop[k % L])
            out.append((ch, cur, False))
    return out


# ----------------------------------------------------------------------
# Joint projection of vertices onto the surfaces they lie on
# ----------------------------------------------------------------------
def project(P, F, kind, rid, surfs, move_cap, res_tol, plane_tol=0.0):
    fa = np.nonzero((kind == 1) | (kind == 2))[0]
    P2 = P.copy()
    if not len(fa):
        return P2, np.zeros(0, np.int64), {}
    nv = len(P)
    key = np.unique(np.repeat(rid[fa], 3).astype(np.int64) * nv + F[fa].ravel())
    vs, ss = key % nv, key // nv
    o = np.argsort(vs, kind="stable")
    vs, ss = vs[o], ss[o]
    uv, start, cnt = np.unique(vs, return_index=True, return_counts=True)
    K = int(min(cnt.max(), 6))
    N = len(uv)
    slot = np.arange(len(vs)) - np.repeat(start, cnt)
    keep = slot < K
    row = np.searchsorted(uv, vs)[keep]
    col = slot[keep]
    sidk = ss[keep]
    S = len(surfs)
    typ = np.zeros(S, np.int64)
    A3 = np.zeros((S, 3))
    B3 = np.zeros((S, 3))
    s1 = np.zeros(S)
    for i, s in enumerate(surfs):
        if s is None:
            continue
        t = s["type"]
        if t == "plane":
            A3[i], s1[i] = s["n"], s["d"]
        elif t == "cyl":
            typ[i], A3[i], B3[i], s1[i] = 1, s["a"], s["c"], s["r"]
        elif t == "cone":
            typ[i], A3[i], B3[i], s1[i] = 2, s["a"], s["A"], s["al"]
        else:
            typ[i], B3[i], s1[i] = 3, s["c"], s["R"]
    ty, Ak, Bk, sk = typ[sidk], A3[sidk], B3[sidk], s1[sidk]
    x = P[uv].copy()
    x0 = x.copy()
    scale = max(1.0, float(np.abs(P).max()))

    def entries(x, e):
        """Residual d and gradient g of the surface entries e."""
        xp = x[row[e]]
        t, A, B, s = ty[e], Ak[e], Bk[e], sk[e]
        d = np.zeros(len(e))
        g = np.zeros((len(e), 3))
        m0 = t == 0
        d[m0] = (xp[m0] * A[m0]).sum(1) - s[m0]
        g[m0] = A[m0]
        q = xp - B
        h = (q * A).sum(1)
        qp = q - h[:, None] * A
        rho = np.linalg.norm(qp, axis=1)
        rad = qp / np.maximum(rho, 1e-300)[:, None]
        m1 = t == 1
        d[m1] = rho[m1] - s[m1]
        g[m1] = rad[m1]
        m2 = t == 2
        if m2.any():
            ca, sa = np.cos(s[m2]), np.sin(s[m2])
            d[m2] = rho[m2] * ca - h[m2] * sa
            g[m2] = ca[:, None] * rad[m2] - sa[:, None] * A[m2]
        m3 = t == 3
        if m3.any():
            r3 = np.linalg.norm(q[m3], axis=1)
            d[m3] = r3 - s[m3]
            g[m3] = q[m3] / np.maximum(r3, 1e-300)[:, None]
        return d, g

    def residuals(x, nodes=None):
        if nodes is None:
            nodes = np.arange(N)
        loc = np.full(N, -1, np.int64)
        loc[nodes] = np.arange(len(nodes))
        e = np.nonzero(loc[row] >= 0)[0]
        d, g = entries(x, e)
        G = np.zeros((len(nodes), K, 3))
        f = np.zeros((len(nodes), K))
        G[loc[row[e]], col[e]] = g
        f[loc[row[e]], col[e]] = d
        return G, f

    # Gauss-Newton, only on vertices not yet on all their surfaces.
    # Damped normal equations (batched 3x3) instead of a batched SVD
    # pseudo-inverse: same step (min-norm when constraints are fewer
    # than 3), a fraction of the cost on million-vertex meshes.
    act = np.arange(N)
    eye = np.eye(3)
    for it in range(40):
        if not len(act):
            break
        G, f = residuals(x, act)
        go = np.abs(f).max(1) >= 1e-13 * scale
        act, G, f = act[go], G[go], f[go]
        if not len(act):
            break
        GtG = np.einsum("nki,nkj->nij", G, G)
        Gtf = np.einsum("nki,nk->ni", G, f)
        lam = 1e-10 * np.trace(GtG, axis1=1, axis2=2) + 1e-300
        dx = np.linalg.solve(GtG + lam[:, None, None] * eye, Gtf[..., None])[..., 0]
        x[act] -= dx
        act = act[np.linalg.norm(dx, axis=1) > 1e-15 * scale]
    G, f = residuals(x)
    resid = np.abs(f).max(1)
    move = np.linalg.norm(x - x0, axis=1)
    curved_row = np.zeros(N, bool)
    curved_row[row[ty > 0]] = True
    lim = np.where(curved_row, res_tol, max(res_tol, plane_tol))
    bad_rows = np.nonzero((resid > lim) | (move > move_cap) | ((cnt > K) & curved_row)
                          | ~np.isfinite(resid))[0]
    good = np.ones(N, bool)
    good[bad_rows] = False
    P2[uv[good]] = x[good]
    inc = {}
    for b in bad_rows.tolist():
        inc[int(uv[b])] = ss[start[b]:start[b] + cnt[b]].tolist()
    return P2, uv[bad_rows], inc


# ----------------------------------------------------------------------
# Border curves between two surfaces
# ----------------------------------------------------------------------
def _frame(nrm):
    e1, e2 = basis(nrm)
    return e1


def curve_point(cv, t):
    return cv["c"] + cv["r1"] * np.cos(t)[:, None] * cv["ref"] \
        + cv["r2"] * np.sin(t)[:, None] * np.cross(cv["ax"], cv["ref"])


def curve_param(cv, X):
    q = X - cv["c"]
    y = np.cross(cv["ax"], cv["ref"])
    return np.arctan2((q @ y) / cv["r2"], (q @ cv["ref"]) / cv["r1"])


def _circle(c, ax, r):
    ax = unit(ax)
    return dict(kind="circle", c=c, ax=ax, ref=_frame(ax), r1=r, r2=r)


def special_curve(s, t, X):
    """Exact intersection curve of two analytic surfaces near points X
    (circle / ellipse), or None."""
    if s["type"] != "plane" and t["type"] == "plane":
        s, t = t, s
    if s["type"] == "plane":
        n, d = s["n"], s["d"]
        if t["type"] == "sph":
            dist = t["c"] @ n - d
            r2 = t["R"] ** 2 - dist ** 2
            return _circle(t["c"] - dist * n, n, np.sqrt(r2)) if r2 > 0 else None
        if t["type"] in ("cyl", "cone"):
            o, a = axis_of(t)
            ca = n @ a
            if abs(ca) < 1e-9:
                return None
            lam = (d - n @ o) / ca
            cen = o + lam * a
            if t["type"] == "cyl":
                if abs(ca) > 1 - 1e-12:
                    return _circle(cen, a, t["r"])
                u = unit(np.cross(n, a))
                wv = unit(a - ca * n)
                return dict(kind="ellipse", c=cen, ax=unit(np.cross(wv, u)), ref=wv,
                            r1=t["r"] / abs(ca), r2=t["r"])
            if abs(ca) > 1 - 1e-12 and lam > 0:
                return _circle(cen, a, lam * np.tan(t["al"]))
        return None
    # two axisymmetric / spherical surfaces sharing an axis -> circle
    if s["type"] == "sph" and t["type"] == "sph":
        dv = t["c"] - s["c"]
        dl = np.linalg.norm(dv)
        if dl == 0:
            return None
        nn = dv / dl
        xx = (dl * dl + s["R"] ** 2 - t["R"] ** 2) / (2 * dl)
        r2 = s["R"] ** 2 - xx * xx
        return _circle(s["c"] + xx * nn, nn, np.sqrt(r2)) if r2 > 0 else None
    o, a = axis_of(s) if s["type"] != "sph" else axis_of(t)
    if a is None:
        return None
    for u in (s, t):
        if u["type"] == "sph":
            dv = u["c"] - o
            if np.linalg.norm(dv - (dv @ a) * a) > 1e-7:
                return None
        else:
            o2, a2 = axis_of(u)
            dv = o2 - o
            if abs(a2 @ a) < 1 - 1e-10 or np.linalg.norm(dv - (dv @ a) * a) > 1e-7:
                return None
    h = float(((X - o) @ a).mean())
    q = X - o
    rho = float(np.linalg.norm(q - (q @ a)[:, None] * a, axis=1).mean())
    return _circle(o + h * a, a, rho)


def fitted_curve(X):
    """Circle through >= 3 points (None if they are not on one circle)."""
    U = np.unique(np.round(X, 12), axis=0)
    if len(U) < 3:
        return None
    cen = U.mean(0)
    _, sv, vt = np.linalg.svd(U - cen)
    if sv[1] < 1e-9 * max(1.0, sv[0]):
        return None                                # collinear
    nrm = vt[2]
    e1, e2 = vt[0], vt[1]
    c2, r, res = fit_circle((U - cen) @ np.c_[e1, e2])
    if c2 is None:
        return None
    return _circle(cen + c2[0] * e1 + c2[1] * e2, nrm, r)


def check_chain(P, chain, s, t, ex_tol):
    """Decide how a border chain between surface s and t (t None = triangles)
    is written. Returns ('lines', None) / ('curve', curve) / (None, reason)."""
    X = P[chain]
    A, B = X[:-1], X[1:]
    ts = (0.25, 0.5, 0.75)

    def on(surf, Y):
        return surf is None or np.abs(sdist(surf, Y)[0]).max() <= ex_tol
    straight = all(on(s, A + f * (B - A)) and on(t, A + f * (B - A)) for f in ts)
    if straight:
        return "lines", None
    if t is None:
        return None, "border with triangles not straight"
    cands = []
    sc = special_curve(s, t, X)
    if sc is not None:
        cands.append(sc)
    if len(chain) >= 4 or (len(chain) == 3 and chain[0] != chain[-1]):
        fc = fitted_curve(X)
        if fc is not None:
            cands.append(fc)
    for cv in cands:
        if np.abs(curve_point(cv, curve_param(cv, X)) - X).max() > 10 * ex_tol:
            continue
        t0 = curve_param(cv, A)
        dt = wrap(curve_param(cv, B) - t0)
        if (np.abs(dt) > np.radians(120)).any() or (np.abs(dt) < 1e-12).any():
            continue
        if (np.sign(dt) != np.sign(dt[0])).any():
            continue
        ok = True
        AB = B - A
        L2 = np.maximum((AB * AB).sum(1), 1e-300)
        for f in ts:
            Y = curve_point(cv, t0 + f * dt)
            if not (on(s, Y) and on(t, Y)):
                ok = False
                break
            # the curve must stay near the mesh border it replaces: a plane
            # almost parallel to a cylinder axis gives an ellipse kilometres
            # long, whose arc between two close points can bulge far away
            u = np.clip(((Y - A) * AB).sum(1) / L2, 0, 1)
            gap = np.linalg.norm(Y - (A + u[:, None] * AB), axis=1)
            if (gap > 0.3 * np.sqrt(L2) + ex_tol).any():
                ok = False
                break
        if ok:
            if dt.sum() < 0:
                cv = dict(cv)
                cv["ax"] = -cv["ax"]
            return "curve", cv
    return None, "border is not a line, circle or ellipse"


# ----------------------------------------------------------------------
# Quadric edge-collapse simplification with locked vertices (vectorised)
# ----------------------------------------------------------------------
_IU = np.triu_indices(4)
_W = np.where(_IU[0] == _IU[1], 1.0, 2.0)


def _face_quadrics(P, F):
    n = mc.tri_normals(P, F)
    ln = np.linalg.norm(n, axis=1)
    un = n / np.maximum(ln, 1e-300)[:, None]
    q = np.c_[un, -(un * P[F[:, 0]]).sum(1)]
    q[ln == 0] = 0
    return q[:, _IU[0]] * q[:, _IU[1]]


def _cost(Q, X):
    Xh = np.c_[X, np.ones(len(X))]
    return (Q * (Xh[:, _IU[0]] * Xh[:, _IU[1]]) * _W).sum(1)


def simplify_locked(P, F, labels, locked, tol, max_passes=80, min_gain=0.002, log=None,
                    hmin=1e-4):
    """Collapses edges whose new point stays within `tol` of every original
    plane it replaces (quadric error, conservative). Locked vertices never
    move; only faces made of free vertices change. Returns (P, F, labels)."""
    P = P.copy()
    F = F.copy()
    labels = labels.copy()
    n = len(P)
    Qf = _face_quadrics(P, F)
    Qv = np.zeros((n, 10))
    flat = F.ravel()
    for j in range(10):
        Qv[:, j] = np.bincount(flat, np.repeat(Qf[:, j], 3), n)
    tol2 = tol * tol
    for it in range(max_passes):
        m = len(F)
        e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
        ek = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1])
        u, v = ek // n, ek % n
        lu, lv = locked[u], locked[v]
        c = ~(lu & lv)
        u, v, lu, lv = u[c], v[c], lu[c], lv[c]
        if not len(u):
            break
        Q = Qv[u] + Qv[v]
        pu, pv = P[u], P[v]
        pm = 0.5 * (pu + pv)
        cu, cv, cm = _cost(Q, pu), _cost(Q, pv), _cost(Q, pm)
        cu[lv] = np.inf
        cv[lu] = np.inf
        cm[lu | lv] = np.inf
        best = np.argmin(np.c_[cu, cv, cm], axis=1)
        cost = np.choose(best, [cu, cv, cm])
        pos = np.choose(best[:, None], [pu, pv, pm])
        ok = cost <= tol2
        if not ok.any():
            break
        u, v, pos, cost = u[ok], v[ok], pos[ok], cost[ok]
        lv = lv[ok]
        nc = len(u)
        src = np.r_[e[:, 0], e[:, 1]].astype(np.int64)
        dst = np.r_[e[:, 1], e[:, 0]]
        ak = np.unique(src * n + dst)
        aptr = np.searchsorted(ak // n, np.arange(n + 1))
        anb = ak % n
        deg = np.diff(aptr)
        lens = deg[u]
        rep = np.repeat(np.arange(nc), lens)
        off = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        xs = anb[aptr[u][rep] + off]
        kk = v[rep].astype(np.int64) * n + xs
        pk = np.searchsorted(ak, kk)
        found = (pk < len(ak)) & (ak[np.minimum(pk, len(ak) - 1)] == kk)
        common = np.bincount(rep, found, nc)
        good = (common == 2) & (deg[u] + deg[v] - 4 >= 3)
        fo = np.argsort(flat, kind="stable")
        vptr = np.searchsorted(flat[fo], np.arange(n + 1))
        vfac = fo // 3
        cidx, fidx = [], []
        for w in (u, v):
            ln_ = vptr[w + 1] - vptr[w]
            r_ = np.repeat(np.arange(nc), ln_)
            o_ = np.arange(ln_.sum()) - np.repeat(np.cumsum(ln_) - ln_, ln_)
            cidx.append(r_)
            fidx.append(vfac[vptr[w][r_] + o_])
        cidx = np.concatenate(cidx)
        fidx = np.concatenate(fidx)
        # fold-over check, in chunks: on multi-million-triangle meshes the
        # full arrays (every candidate x every triangle around it) would
        # need many GB
        flipbad = np.zeros(len(cidx), bool)
        CH = 1_000_000
        for a0 in range(0, len(cidx), CH):
            ci, fi = cidx[a0:a0 + CH], fidx[a0:a0 + CH]
            Ff = F[fi]
            mu = Ff == u[ci][:, None]
            mvv = Ff == v[ci][:, None]
            dying = mu.any(1) & mvv.any(1)
            T0 = P[Ff]
            n0 = np.cross(T0[:, 1] - T0[:, 0], T0[:, 2] - T0[:, 0])
            T1 = np.where((mu | mvv)[:, :, None], pos[ci][:, None, :], T0)
            n1 = np.cross(T1[:, 1] - T1[:, 0], T1[:, 2] - T1[:, 0])
            l0 = np.linalg.norm(n0, axis=1)
            l1 = np.linalg.norm(n1, axis=1)
            # no new paper-thin triangles (CAD kernels see them as zero-area):
            # height after >= hmin, unless it was that thin already
            e0 = np.linalg.norm(T0[:, [1, 2, 0]] - T0, axis=2).max(1)
            e1 = np.linalg.norm(T1[:, [1, 2, 0]] - T1, axis=2).max(1)
            h0 = l0 / np.maximum(e0, 1e-300)
            h1 = l1 / np.maximum(e1, 1e-300)
            thick = (h1 >= hmin) | (h1 >= h0)
            flipbad[a0:a0 + CH] = ~(dying | (((n0 * n1).sum(1) > 0.3 * l0 * l1)
                                             & (l1 > 1e-12 * np.maximum(l0, 1e-300)) & thick))
        good &= np.bincount(cidx, flipbad, nc) == 0
        if not good.any():
            break
        # independent set: collapses may run together if they share no
        # triangle; lowest cost wins, several rounds fill the gaps
        big = np.iinfo(np.int64).max
        rank = np.empty(nc, np.int64)
        rank[np.argsort(cost, kind="stable")] = np.arange(nc)
        alive = good.copy()
        taken = np.zeros(m, bool)
        sel = np.zeros(nc, bool)
        for _r in range(8):
            g = alive[cidx]
            if not g.any():
                break
            fz = fidx[g]
            rz = rank[cidx[g]]
            minr = np.full(m, big)
            np.minimum.at(minr, fz, rz)
            win = alive & (np.bincount(cidx[g], minr[fz] != rz, nc) == 0)
            if not win.any():
                break
            sel |= win
            taken[fidx[win[cidx]]] = True
            alive &= ~win
            alive &= np.bincount(cidx, taken[fidx], nc) == 0
        ns = int(sel.sum())
        if ns == 0:
            break
        su, sv, sp, slv = u[sel], v[sel], pos[sel], lv[sel]
        keep = np.where(slv, sv, su)
        rem = np.where(slv, su, sv)
        P[keep] = sp
        Qv[keep] += Qv[rem]
        remap = np.arange(n)
        remap[rem] = keep
        F = remap[F]
        alive = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[alive]
        labels = labels[alive]
        flat = F.ravel()
        if ns < min_gain * m:
            break
    used = np.unique(F)
    remap = np.full(n, -1, np.int64)
    remap[used] = np.arange(len(used))
    return P[used], remap[F], labels


# ----------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------
TRY_BOTH_MAX = 300_000   # meshes up to this size try both seed orders


def run(P, F, tol, log=print, stage=lambda s: None):
    """Returns dict(P, F, faces, arcs, counts..., vol_tol) where faces are
    ready for meshcore.make_bodies(faces_all=...).
    Which round faces end up exact depends on the (greedy) order cylinders
    are grown in; for small / medium meshes both orders are tried and the
    one with more exact round faces (then fewer faces) is kept."""
    if len(F) > TRY_BOTH_MAX:
        return _run_once(P, F, tol, log, stage, False)
    best, err = None, None
    for variant in (False, True):
        buf = []
        t0 = time.time()
        try:
            r = _run_once(P.copy(), F.copy(), tol, lambda *a: buf.append(a), stage, variant)
        except Exception as e:  # noqa: BLE001 - the other variant may still work
            err = e
            continue
        score = (r["ncyl"] + r["ncone"] + r["nsph"], -len(r["faces"]))
        if best is None or score > best[0]:
            best = (score, r, buf)
        # the other order only changes which round faces win; not worth it
        # when there are none, or when one run is already slow
        if score[0] == 0 or time.time() - t0 > 120:
            break
    if best is None:
        raise err
    for a in best[2]:
        log(*a)
    return best[1]


def _run_once(P, F, tol, log, stage, skip_failed):
    eps = mc.model_eps(P)
    scale = max(1.0, float(np.abs(P).max()))
    ex_tol = max(1e-5, 1e-9 * scale)       # = Parasolid (SolidWorks) resolution 1e-8 m
    htol = max(1e-6, 1e-10 * scale)        # thinner faces count as zero-area in CAD kernels
    tolC = float(np.clip(0.2 * tol, 0.005, 0.05))
    dtolP = max(eps, LOOSE * tol)
    move_cap = max(tolC, dtolP) * 2 + 10 * eps
    stage("Adaptive: finding holes, round and flat faces...")
    T = mc.Topo(P, F)
    pid = mc.planar_regions(P, F, T, eps)
    pat = Patches(P, F, T, pid)
    owner = np.full(pat.npc, -1, np.int64)
    surfs = []
    ruling, rdir, el = _ruling_edges(P, pat)
    # search time budget, split so the hole pass always gets its share
    budget = 90.0 + 3e-5 * len(F)
    t_start = time.time()
    _BUDGET["end"] = t_start + 0.65 * budget
    _BUDGET["hit"] = False
    hit_any = False
    if len(F) > 100_000:
        skip_failed = True   # big meshes: never retry inside a failed region
    # pass 1: CAD-exact surfaces (vertices on them within float32 noise)
    tolT = max(2e-4, 3e-6 * scale)
    find_cylinders(P, pat, owner, surfs, tolT, ruling, rdir, el, skip_failed=skip_failed)
    find_cones(P, pat, owner, surfs, tolT, ruling, el)
    find_spheres(P, pat, owner, surfs, tolT)
    merge_same(P, pat, owner, surfs, tolT)
    # pass 2: less precise meshes - only hole-like round areas (>= half round)
    if tolC > tolT:
        hit_any = _BUDGET["hit"]
        _BUDGET["end"] = max(t_start + budget, time.time() + 0.35 * budget)
        _BUDGET["hit"] = False
        find_cylinders(P, pat, owner, surfs, tolC, ruling, rdir, el, min_cov=180,
                       skip_failed=skip_failed)
        find_cones(P, pat, owner, surfs, tolC, ruling, el, min_cov=180)
        merge_same(P, pat, owner, surfs, tolC)
    if _BUDGET["hit"] or hit_any:
        log("    search time limit reached (very large mesh): round faces found so far are "
            "kept, the remaining areas stay simplified triangles")
    # very large meshes (scans): hundreds of thousands of tiny coplanar
    # triangle pairs would each become a locked flat face - leave small
    # ones to the simplifier. CAD-made meshes keep every flat face.
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    find_planes(P, pat, owner, surfs, dtolP, eps, min_area=min(4.0 * tol, 0.01 * diag) ** 2,
                all_small=len(F) > 300_000)
    m = len(F)
    kind = np.zeros(m, np.int64)          # 0 free, 1 plane, 2 curved, 3 protected
    rid = np.full(m, -1, np.int64)
    fo = owner[pid]
    sel = fo >= 0
    rid[sel] = fo[sel]
    kind[sel] = np.array([1 if (s is not None and s["type"] == "plane") else 2
                          for s in surfs] or [0], np.int64)[fo[sel]]
    cnt = {}
    for s in surfs:
        if s is not None:
            cnt[s["type"]] = cnt.get(s["type"], 0) + 1
    log("    found: %d cylinder(s), %d cone(s), %d sphere(s), %d flat face(s) "
        "(fit tolerance: round %.3f mm, flat %.3f mm)" % (
            cnt.get("cyl", 0), cnt.get("cone", 0), cnt.get("sph", 0), cnt.get("plane", 0),
            tolC, dtolP))
    reasons = {}
    flist = {}

    def regroup():
        flist.clear()
        idx = np.nonzero(rid >= 0)[0]
        o = idx[np.argsort(rid[idx], kind="stable")]
        r_ = rid[o]
        st = np.r_[0, np.nonzero(np.diff(r_))[0] + 1, len(o)]
        for i in range(len(st) - 1):
            if st[i + 1] > st[i]:
                flist[int(r_[st[i]])] = o[st[i]:st[i + 1]]

    def faces_of(sid):
        return flist.get(sid, np.zeros(0, np.int64))

    def demote(sid, why):
        s = surfs[sid]
        if s is None:
            return
        fs = faces_of(sid)
        flist.pop(sid, None)
        holeish = s["type"] in ("cyl", "cone") and s.get("cov", 0) >= np.pi
        kind[fs] = 3 if holeish else 0
        rid[fs] = -1
        surfs[sid] = None
        reasons[why] = reasons.get(why, 0) + 1
        if DEBUG is not None:
            DEBUG[(s["type"], why)] = DEBUG.get((s["type"], why), 0) + 1
            DEBUG.setdefault("list", []).append((sid, s["type"], round(s.get("r", s.get("R", 0)), 3), why))

    curves = {}
    Pp = P
    regroup()
    for rnd in range(60):
        changed = False
        loops_of = {}
        for sid, s in enumerate(surfs):
            if s is None:
                continue
            lp, hof = region_loops(F, T, faces_of(sid), rid, sid)
            if lp is None:
                demote(sid, "border not a clean loop")
                changed = True
                continue
            if s["type"] == "plane":
                thin = False
                for l_ in lp:
                    q = P[l_]
                    per = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()
                    if np.linalg.norm(mc._vec_area(P, l_)) < 0.25 * htol * per:
                        thin = True
                if thin:
                    demote(sid, "paper-thin")
                    changed = True
                    continue
            loops_of[sid] = (lp, hof)
        if changed:
            continue
        _snap_axes(P, F, rid, surfs, loops_of, T, tolC, dtolP)
        _snap_tangent(P, F, rid, surfs, loops_of, T, tolC, flist)
        Pp, bad, inc = project(P, F, kind, rid, surfs, move_cap, ex_tol, eps)
        if len(bad):
            flat_only = []
            for v in bad.tolist():
                ss = [x for x in inc.get(v, []) if surfs[x] is not None]
                cu = [x for x in ss if surfs[x]["type"] != "plane"]
                if cu:
                    demote(min(cu, key=lambda x: len(surfs[x]["patches"])),
                           "corner cannot be made exact")
                elif ss:
                    flat_only.append(v)
            if flat_only:
                # only flat faces meet here: take just the triangles around
                # this corner out of them (they stay flat triangles, exact)
                # instead of the whole face - else every hole in that face
                # would lose its exact border too
                tri = np.nonzero(np.isin(F, flat_only).any(1) & (kind == 1))[0]
                touched = set(rid[tri].tolist())
                # ...but only for flat faces that border a round face; a flat
                # face without holes is better dropped whole: its triangles
                # then simplify freely (lighter file, e.g. grilles / ribs)
                for sid in sorted(touched):
                    fl = faces_of(sid)
                    tw = T.twin[(3 * fl[:, None] + np.arange(3)).ravel()]
                    nr = np.unique(rid[tw[tw >= 0] // 3])
                    if not any(x >= 0 and surfs[x] is not None and surfs[x]["type"] != "plane"
                               for x in nr.tolist()):
                        demote(sid, "corner cannot be made exact")
                        touched.discard(sid)
                tri = tri[kind[tri] == 1]
                kind[tri] = 3
                rid[tri] = -1
                for sid in touched:
                    fl = faces_of(sid)
                    rest_ = fl[rid[fl] == sid]
                    if len(rest_):
                        flist[sid] = rest_
                    else:
                        demote(sid, "corner cannot be made exact")
                if len(tri):
                    reasons["flat corner, only the triangles next to it"] = \
                        reasons.get("flat corner, only the triangles next to it", 0) + len(flat_only)
            continue
        for sid in sorted(loops_of):
            s = surfs[sid]
            if s is None or s["type"] != "plane":
                continue
            for l_ in loops_of[sid][0]:
                q = Pp[l_]
                per = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()
                if np.linalg.norm(mc._vec_area(Pp, l_)) < 0.25 * htol * per:
                    demote(sid, "paper-thin")
                    changed = True
                    break
        if changed:
            continue
        curves = {}
        for sid in sorted(loops_of):
            s = surfs[sid]
            if s is None:
                continue
            lp, hof = loops_of[sid]
            for chain, nsid, closed in chains_of(lp, hof, T, rid):
                if surfs[sid] is None:
                    break
                t = surfs[nsid] if nsid >= 0 else None
                if nsid >= 0 and t is None:
                    continue                     # neighbour demoted this round
                if t is not None and nsid < sid:
                    continue                     # done from the other side
                if s["type"] == "plane" and (t is None or t["type"] == "plane"):
                    continue                     # straight edges, always exact
                how, info = check_chain(Pp, chain, s, t, ex_tol)
                if how is None:
                    victim = sid
                    if t is not None and (s["type"] == "plane" or (
                            t["type"] != "plane" and len(t["patches"]) < len(s["patches"]))):
                        victim = nsid
                    demote(victim, info)
                    changed = True
        if not changed:
            break
    else:
        raise mc.MeshError("adaptive: could not settle the surfaces")
    P = Pp
    cnt = {}
    for s in surfs:
        if s is not None:
            cnt[s["type"]] = cnt.get(s["type"], 0) + 1
    if reasons:
        log("    kept as triangles: " + ", ".join("%d (%s)" % (v, k) for k, v in reasons.items()))
    log("    EXACT surfaces: %d cylinder(s), %d cone(s), %d sphere(s), %d flat face(s)"
        % (cnt.get("cyl", 0), cnt.get("cone", 0), cnt.get("sph", 0), cnt.get("plane", 0)))
    nprot = int((kind == 3).sum())
    if nprot:
        log("    %d triangles of hole-like round areas kept unchanged (full precision)" % nprot)

    free = kind == 0
    if free.any():
        locked = np.zeros(len(P), bool)
        locked[F[~free].ravel()] = True
        nfree = int(free.sum())
        stage("Adaptive: simplifying free-form areas (%d triangles)..." % nfree)
        P2, F2, lab = simplify_locked(P, F, np.c_[kind, rid], locked, tol,
                                      hmin=max(1e-4, 100 * htol))
        log("    free-form areas: %d -> %d triangles (tolerance %.2f mm)"
            % (nfree, int((lab[:, 0] == 0).sum()), tol))
        P, F = P2, F2
        kind, rid = lab[:, 0].copy(), lab[:, 1].copy()
    stage("Adaptive: building CAD faces...")
    faces, arcs, F = build(P, F, kind, rid, surfs, eps, ex_tol)
    vol_tol = 0.0
    sag = 0.0
    for sid, s in enumerate(surfs):
        if s is None or s["type"] == "plane":
            continue
        fs = np.nonzero(rid == sid)[0]
        if not len(fs):
            continue
        Tq = P[F[fs]]
        probe = np.r_[Tq.mean(1), 0.5 * (Tq[:, 0] + Tq[:, 1]), 0.5 * (Tq[:, 1] + Tq[:, 2]),
                      0.5 * (Tq[:, 2] + Tq[:, 0])]
        dev = float(np.abs(sdist(s, probe)[0]).max())
        sag = max(sag, dev)
        area = 0.5 * np.linalg.norm(mc.tri_normals(P, F[fs]), axis=1).sum()
        vol_tol += area * 1.5 * dev
    return dict(P=P, F=F, faces=faces, arcs=arcs, ncyl=cnt.get("cyl", 0),
                ncone=cnt.get("cone", 0), nsph=cnt.get("sph", 0), nplanes=cnt.get("plane", 0),
                nprot=nprot, vol_tol=vol_tol, sagitta=sag)


def _neighbours(loops_of, sid, T, rid):
    lp, hof = loops_of[sid]
    out = set()
    for loop in lp:
        for u in loop:
            ns = int(rid[T.twin[hof[u]] // 3])
            if ns >= 0:
                out.add(ns)
    return out


def _snap_tangent(P, F, rid, surfs, loops_of, T, tolC, flist):
    """Fillets run smoothly into flat faces / into each other. Fitted surfaces
    are ~1e-6 mm off, so tangent ones would not meet exactly: make the
    tangency exact (cylinder touching its flat faces, corner sphere sitting
    on the fillet axes)."""
    for sid, s in enumerate(surfs):
        if s is None or s["type"] != "cyl" or sid not in loops_of:
            continue
        tan = []
        for ns in _neighbours(loops_of, sid, T, rid):
            pl = surfs[ns]
            if pl is None or pl["type"] != "plane":
                continue
            if abs(pl["n"] @ s["a"]) < 0.01:
                dl = pl["n"] @ s["c"] - pl["d"]
                if abs(abs(dl) - s["r"]) < tolC:
                    tan.append((pl["area"], pl["n"], pl["d"], np.sign(dl)))
        if not tan:
            continue
        tan.sort(key=lambda x: -x[0])
        n1 = tan[0][1]
        a = s["a"]
        two = None
        r = s["r"]
        for t2 in tan[1:]:
            if np.linalg.norm(np.cross(n1, t2[1])) > 0.01:
                two = t2
                break
        par = [t2 for t2 in tan[1:] if np.linalg.norm(np.cross(n1, t2[1])) < 1e-6
               and abs(t2[2] * np.sign(t2[1] @ n1) - tan[0][2]) > tolC]
        if par and two is None:
            # slot end: half-round between two parallel walls -> radius =
            # half the wall distance, axis exactly in the middle
            t2 = par[0]
            d2 = t2[2] * np.sign(t2[1] @ n1)          # wall 2 as n1 . x = d2
            r_new = abs(d2 - tan[0][2]) / 2
            if abs(r_new - r) < tolC:
                r = r_new
                mid = 0.5 * (d2 + tan[0][2])
                a = unit(a - (a @ n1) * n1)
                a = a if a @ s["a"] > 0 else -a
                c = s["c"] + (mid - n1 @ s["c"]) * n1
                c = c - ((c - s["c"]) @ a) * a
                m = dict(type="cyl", c=c, a=a, r=r)
                V = np.unique(F[flist.get(sid, [])].ravel()) if sid in flist else None
                if V is not None and len(V) and np.abs(sdist(m, P[V])[0]).max() <= tolC:
                    s["c"], s["a"], s["r"] = c, a, r
                continue
        if two is not None:
            a = unit(np.cross(n1, two[1]))
        else:
            a = unit(a - (a @ n1) * n1)
        a = a if a @ s["a"] > 0 else -a
        rows = [n1]
        rhs = [tan[0][2] + tan[0][3] * s["r"]]
        if two is not None:
            rows.append(two[1])
            rhs.append(two[2] + two[3] * s["r"])
        rows.append(a)
        rhs.append(a @ s["c"])
        Mx = np.array(rows)
        c = s["c"] + np.linalg.lstsq(Mx, np.array(rhs) - Mx @ s["c"], rcond=None)[0]
        m = dict(type="cyl", c=c, a=a, r=s["r"])
        V = np.unique(F[flist.get(sid, [])].ravel()) if sid in flist else None
        if V is not None and len(V) and np.abs(sdist(m, P[V])[0]).max() <= tolC:
            s["c"], s["a"] = c, a
    for sid, s in enumerate(surfs):
        if s is None or s["type"] != "sph" or sid not in loops_of:
            continue
        axes = []
        for ns in _neighbours(loops_of, sid, T, rid):
            cy = surfs[ns]
            if cy is None or cy["type"] != "cyl" or abs(cy["r"] - s["R"]) > tolC:
                continue
            dv = s["c"] - cy["c"]
            if np.linalg.norm(dv - (dv @ cy["a"]) * cy["a"]) <= tolC:
                axes.append(cy)
        if not axes:
            continue
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for cy in axes:
            Pm = np.eye(3) - np.outer(cy["a"], cy["a"])
            A += Pm
            b += Pm @ cy["c"]
        if len(axes) == 1:
            dv = s["c"] - axes[0]["c"]
            c = axes[0]["c"] + (dv @ axes[0]["a"]) * axes[0]["a"]
        else:
            c = np.linalg.lstsq(A, b, rcond=None)[0]
        m = dict(type="sph", c=c, R=float(np.mean([cy["r"] for cy in axes])))
        V = np.unique(F[flist.get(sid, [])].ravel()) if sid in flist else None
        if V is not None and len(V) and np.abs(sdist(m, P[V])[0]).max() <= tolC:
            s["c"], s["R"] = m["c"], m["R"]


def _snap_axes(P, F, rid, surfs, loops_of, T, tolC, dtolP):
    """Cylinder axes that are within ~1 degree of a neighbouring flat face's
    normal are made exactly parallel to it (then the border is a true circle)."""
    for sid, s in enumerate(surfs):
        if s is None or s["type"] != "cyl" or sid not in loops_of:
            continue
        lp, hof = loops_of[sid]
        best = None
        for loop in lp:
            for u in loop:
                ns = int(rid[T.twin[hof[u]] // 3])
                if ns < 0 or surfs[ns] is None or surfs[ns]["type"] != "plane":
                    continue
                pl = surfs[ns]
                c = abs(pl["n"] @ s["a"])
                if 0.9998 < c < 1 - 1e-13:
                    key = (pl["lossless"], pl["area"])
                    if best is None or key > best[0]:
                        best = (key, pl["n"])
        if best is None:
            continue
        a = best[1] * (1.0 if best[1] @ s["a"] > 0 else -1.0)
        V = np.unique(F[rid == sid].ravel())
        m = _cyl_fit_axis(P, V, a)
        if m is not None and np.abs(sdist(m, P[V])[0]).max() <= tolC:
            s["a"], s["c"], s["r"] = m["a"], m["c"], m["r"]


# ----------------------------------------------------------------------
# Faces for the STEP writer
# ----------------------------------------------------------------------
def _fix_thin(P, F, kind, htol, passes=8):
    """Triangles thinner than htol (CAD kernels treat them as zero-area) in
    the triangle areas are removed by flipping their long edge with the
    neighbouring triangle. Shape unchanged."""
    F = F.copy()
    kind = kind.copy()
    for ps in range(passes):
        # from the 3rd pass on, a neighbour in a flat face may be taken out of
        # it (both become plain triangle faces - same shape, still exact)
        take_plane = ps >= 2
        t = P[F]
        e = t[:, [1, 2, 0]] - t
        L2 = (e ** 2).sum(axis=2)
        a2 = np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)
        h = a2 / np.sqrt(L2.max(axis=1))
        bad = np.nonzero((h < htol) & ((kind == 0) | (kind == 3)))[0]
        if not len(bad):
            return F, kind, 0
        T = mc.Topo(P, F)
        busy = set()
        progress = False
        for f in bad.tolist():
            if f in busy:
                continue
            k = int(np.argmax(L2[f]))
            tw = int(T.twin[3 * f + k])
            if tw < 0:
                continue
            n = tw // 3
            if n in busy or not (kind[n] in (0, 3) or (take_plane and kind[n] == 1)):
                continue
            a, c, b = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
            d = [x for x in F[n] if x != a and x != c]
            if len(d) != 1:
                continue
            d = d[0]
            F[f] = (a, d, b)
            F[n] = (d, c, b)
            kind[f] = kind[n] = 3 if kind[n] == 1 else max(kind[f], kind[n])
            busy.update((f, n))
            progress = True
        if not progress:
            break
    t = P[F]
    e = t[:, [1, 2, 0]] - t
    L2 = (e ** 2).sum(axis=2)
    a2 = np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)
    left = int(((a2 / np.sqrt(L2.max(axis=1)) < htol) & ((kind == 0) | (kind == 3))).sum())
    return F, kind, left


def _split_flat(P, loops, pos, n):
    """A flat region may fall apart into several pieces (e.g. after corner
    triangles were taken out): one face per outer border, each hole put in
    the smallest outer border that contains it."""
    if len(pos) == 1:
        return [(loops[pos[0]], [lp for k, lp in enumerate(loops) if k != pos[0]])]
    e1, e2 = basis(n)

    def inside(pt, lp):
        q = P[lp] @ np.c_[e1, e2]
        x, y = pt @ e1, pt @ e2
        x0, y0 = q[:, 0], q[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        cross = (y0 > y) != (y1 > y)
        xi = x0 + (y - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1e-300)
        return bool(np.count_nonzero(cross & (x < xi)) % 2)

    area = {k: np.linalg.norm(mc._vec_area(P, loops[k])) for k in pos}
    out = {k: [] for k in pos}
    for k, lp in enumerate(loops):
        if k in out:
            continue
        pt = P[lp].mean(0)                 # a point of the hole's area
        hosts = [j for j in pos if inside(pt, loops[j])]
        if not hosts:
            raise mc.MeshError("adaptive: flat face with odd borders")
        out[min(hosts, key=lambda j: area[j])].append(lp)
    return [(loops[k], out[k]) for k in pos]


def build(P, F, kind, rid, surfs, eps, ex_tol):
    htol = max(1e-6, 1e-10 * float(np.abs(P).max()))
    F, kind, left = _fix_thin(P, F, kind, htol)
    if left:
        raise mc.MeshError("adaptive: %d paper-thin triangle(s) could not be removed" % left)
    T = mc.Topo(P, F)
    m = len(F)
    nrm = mc.tri_normals(P, F)
    S = len(surfs)
    region = np.where((kind == 1) | (kind == 2), rid, -1).astype(np.int64)
    rest = np.nonzero(region < 0)[0]
    if len(rest):
        pl = mc.planar_regions(P, F, T, eps)
        region[rest] = S + pl[rest]
    order = np.argsort(region, kind="stable")
    rs = region[order]
    starts = np.r_[0, np.nonzero(np.diff(rs))[0] + 1, m]
    faces = []
    curved = []
    for i in range(len(starts) - 1):
        fs = order[starts[i]:starts[i + 1]]
        g = int(rs[starts[i]])
        if g < S:
            s = surfs[g]
            loops, hof = region_loops(F, T, fs, region, g)
            if loops is None:
                raise mc.MeshError("adaptive: region border changed")
            if s["type"] == "plane":
                na = np.sum([mc._vec_area(P, lp) for lp in loops], axis=0)
                n = s["n"] * (1.0 if s["n"] @ na >= 0 else -1.0)
                areas = [mc._vec_area(P, lp) @ n for lp in loops]
                pos = [k for k, x in enumerate(areas) if x > 0]
                if not pos:
                    raise mc.MeshError("adaptive: flat face with odd borders")
                for outer, holes in _split_flat(P, loops, pos, n):
                    faces.append([n, [outer] + holes, None])
            else:
                faces.append([np.zeros(3), loops, s])
            curved.append((g, loops, hof))
            continue
        if len(fs) > 1:
            res = mc._region_loops(P, F, fs, region, g, T.twin, T.he_from, T.he_to, nrm)
            if res is not None:
                thin = False
                for lp in res[1]:
                    q = P[lp]
                    per = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()
                    thin |= np.linalg.norm(mc._vec_area(P, lp)) < 0.25 * htol * per
                if not thin:
                    faces.append([res[0], res[1], None])
                    continue
        for f in fs.tolist():
            faces.append([nrm[f], [[int(F[f, 0]), int(F[f, 1]), int(F[f, 2])]], None])
    # curved borders between analytic surfaces
    R = np.int64(region.max() + 1)
    vk = np.unique(F.ravel().astype(np.int64) * R + np.repeat(region, 3))
    vr = vk % R
    vstart = np.searchsorted(vk // R, np.arange(len(P) + 1))
    arcs, drop, keepv = {}, set(), set()
    for sid, loops, hof in curved:
        s = surfs[sid]
        for chain, nsid, closed in chains_of(loops, hof, T, region):
            t = surfs[nsid] if 0 <= nsid < S else None
            if t is not None and nsid < sid:
                continue
            if s["type"] == "plane" and (t is None or t["type"] == "plane"):
                continue
            how, cv = check_chain(P, chain, s, t, ex_tol)
            if how is None:
                raise mc.MeshError("adaptive: border check failed after simplification")
            if how == "curve":
                _arc_chain(P, chain, closed, cv, arcs, drop, keepv, vr, vstart)
    drop -= keepv
    if drop:
        for f in faces:
            f[1] = [[v for v in lp if v not in drop] for lp in f[1]]
    faces = [tuple(f) for f in faces]
    faces = _drop_collinear(P, faces, eps, keepv)
    htol = max(1e-6, 1e-10 * float(np.abs(P).max()))
    for f in faces:
        for lp in f[1]:
            if len(lp) < 2 or (len(lp) == 2 and f[2] is None):
                raise mc.MeshError("adaptive: degenerate face loop")
            if f[2] is None and not any((lp[k], lp[(k + 1) % len(lp)]) in arcs
                                        or (lp[(k + 1) % len(lp)], lp[k]) in arcs
                                        for k in range(len(lp))):
                q = P[lp]
                per = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()
                if np.linalg.norm(mc._vec_area(P, lp)) < 0.25 * htol * per:
                    raise mc.MeshError("adaptive: paper-thin flat face")
    return faces, arcs, F


def _arc_chain(P, chain, closed, cv, arcs, drop, keepv, vr, vstart):
    t = curve_param(cv, P[chain])
    dt = wrap(np.diff(t))
    n = len(chain) - 1
    total = abs(dt.sum())
    maxpiece = np.radians(90) if not closed else min(np.radians(90), total / 3 + 1e-9)
    kept = [0]
    acc = 0.0
    for i in range(1, n):
        acc += dt[i - 1]
        if abs(acc + dt[i]) > maxpiece:
            kept.append(i)
            acc = 0.0
    kept.append(n)
    if closed and len(kept) < 4:
        kept = sorted(set([0, n // 3, (2 * n) // 3, n]))
        if len(kept) < 4:
            raise mc.MeshError("adaptive: circle with too few points")
    ks = set(kept)
    for i in range(1, n):
        v = chain[i]
        if i in ks or vstart[v + 1] - vstart[v] != 2:
            keepv.add(v)
        else:
            drop.add(v)
    idx = [i for i in range(n + 1) if i in ks or chain[i] in keepv]
    for i0, i1 in zip(idx, idx[1:]):
        va, vb = chain[i0], chain[i1]
        if (vb, va) in arcs or (va, vb) in arcs:
            raise mc.MeshError("adaptive: duplicate arc")
        arcs[(va, vb)] = cv
        keepv.add(va)
        keepv.add(vb)


def _drop_collinear(P, faces, dtol, keep):
    from collections import defaultdict
    nbrs = defaultdict(set)
    uses = defaultdict(int)
    for f in faces:
        for lp in f[1]:
            L = len(lp)
            for i in range(L):
                a, b = lp[i], lp[(i + 1) % L]
                nbrs[a].add(b)
                nbrs[b].add(a)
                uses[a] += 1
    removable = set()
    for v, ns in nbrs.items():
        if v in keep or len(ns) != 2 or uses[v] != 2:
            continue
        a, c = tuple(ns)
        pa, pc, pv = P[a], P[c], P[v]
        d = pc - pa
        L = np.linalg.norm(d)
        if L == 0:
            continue
        if np.linalg.norm(np.cross(pv - pa, d)) / L <= dtol and 0 < np.dot(pv - pa, d) / (L * L) < 1:
            removable.add(v)
    while removable:
        blocked = set()
        for f in faces:
            for lp in f[1]:
                if sum(1 for v in lp if v not in removable) < 3:
                    blocked.update(v for v in lp if v in removable)
        if not blocked:
            break
        removable -= blocked
    if not removable:
        return faces
    return [(f[0], [[v for v in lp if v not in removable] for lp in f[1]], f[2]) for f in faces]
