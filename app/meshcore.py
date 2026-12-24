# ======================================================================
# meshcore - mesh analysis, repair, planar-face merging and a streaming
# STEP (AP214, faceted B-rep) writer + verifier.
#
# Pure numpy, no CAD kernel needed. Memory use is roughly
# 0.5 - 1 KB per triangle, independent of how big the STEP file gets,
# because the STEP file is streamed to disk.
#
# Terminology:
#   P  (n,3) float64  vertex coordinates
#   F  (m,3) int64    triangles (indices into P), counter-clockwise seen
#                     from outside = outward normal
#   half-edge h = 3*f + k goes from F[f,k] to F[f,(k+1)%3]
# ======================================================================

import math
import os
import struct
import time

import numpy as np

MAX_FILE_BYTES = 4 * 1024 ** 3
MAX_FACETS = 30_000_000
MAX_NM_PAIRING = 200_000


class MeshError(Exception):
    pass


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def read_stl(path, log=print):
    """Validated STL reader. Returns (P float64, F int64) with exact
    (bit-identical) vertices welded."""
    if not os.path.isfile(path):
        raise MeshError("Input file does not exist.")
    size = os.path.getsize(path)
    if size < 15:
        raise MeshError("File is too small to be an STL.")
    if size > MAX_FILE_BYTES:
        raise MeshError("File is larger than 4 GB - refusing.")
    with open(path, "rb") as f:
        head = f.read(84)
    tri = None
    if len(head) == 84:
        (n,) = struct.unpack("<I", head[80:84])
        if 84 + 50 * n == size:
            if n == 0:
                raise MeshError("Binary STL contains 0 triangles.")
            if n > MAX_FACETS:
                raise MeshError("Too many triangles (%d)." % n)
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")])
            data = np.fromfile(path, dtype=dt, count=n, offset=84)
            if data.shape[0] != n:
                raise MeshError("Binary STL is truncated.")
            tri = data["v"].reshape(-1, 3)
            del data
    if tri is None:
        tri = _read_ascii(path, head)
    if not np.isfinite(tri).all():
        raise MeshError("STL contains NaN/Inf coordinates.")
    # weld bit-identical float32 vertices
    P32, inv = np.unique(tri, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3).astype(np.int64)
    return P32.astype(np.float64), F


def _read_ascii(path, head):
    if not head.lstrip().lower().startswith(b"solid"):
        raise MeshError("Not a valid STL file (neither binary nor ASCII structure).")
    vals = []
    nfacet = 0
    with open(path, "rb") as f:
        for raw in f:
            if len(raw) > 4096:
                raise MeshError("ASCII STL has an absurdly long line.")
            s = raw.split()
            if not s:
                continue
            w = s[0].lower()
            if w == b"vertex":
                if len(s) != 4:
                    raise MeshError("Malformed vertex line in ASCII STL.")
                try:
                    vals.extend(float(x) for x in s[1:4])
                except ValueError:
                    raise MeshError("Invalid number in ASCII STL.")
            elif w == b"facet":
                nfacet += 1
                if nfacet > MAX_FACETS:
                    raise MeshError("Too many triangles.")
            elif w not in (b"outer", b"endloop", b"endfacet", b"solid", b"endsolid"):
                raise MeshError("Unexpected content in ASCII STL.")
    if not vals or len(vals) % 9:
        raise MeshError("ASCII STL has no (or incomplete) triangles.")
    return np.array(vals, dtype=np.float32).reshape(-1, 3)


# ----------------------------------------------------------------------
# Basic geometry helpers
# ----------------------------------------------------------------------
def tri_normals(P, F):
    t = P[F]
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])     # length = 2*area


def signed_volume(P, F):
    t = P[F]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def model_eps(P):
    """Distance below which two things are 'the same' for this model:
    a few float32 ULPs of the largest coordinate."""
    m = float(np.abs(P).max()) if P.size else 1.0
    return max(m, 1.0) * 1.2e-7 * 4


# ----------------------------------------------------------------------
# Topology (half-edges, twins, components)
# ----------------------------------------------------------------------
class Topo:
    """Half-edge connectivity of a triangle mesh."""

    def __init__(self, P, F):
        self.P, self.F = P, F
        m = len(F)
        a = F.ravel()
        b = F[:, [1, 2, 0]].ravel()
        self.he_from, self.he_to = a, b
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * np.int64(len(P) + 1) + hi
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
        counts = np.diff(np.r_[starts, len(ks)])
        twin = np.full(3 * m, -1, dtype=np.int64)
        # manifold edges
        s2 = starts[counts == 2]
        h1, h2 = order[s2], order[s2 + 1]
        twin[h1], twin[h2] = h2, h1
        self.same_dir = int((a[h1] == a[h2]).sum())        # orientation conflicts
        self.n_boundary = int((counts == 1).sum())
        self.boundary_he = order[starts[counts == 1]]
        nm = np.nonzero(counts > 2)[0]
        self.n_nonmanifold = len(nm)
        self.n_edges = len(starts)
        # resolve non-manifold edges by pairing around the edge (per-edge
        # Python work: skipped when there are absurdly many, e.g. a file with
        # every triangle stored twice - repair removes those duplicates first)
        self.nm_unpaired = len(nm) > MAX_NM_PAIRING
        for g in ([] if self.nm_unpaired else nm):
            hs = order[starts[g]:starts[g] + counts[g]]
            for x, y in _pair_nonmanifold(P, F, hs, a, b):
                twin[x], twin[y] = y, x
        self.twin = twin

    def face_components(self):
        m = len(self.F)
        h = np.nonzero(self.twin >= 0)[0]
        fa, fb = h // 3, self.twin[h] // 3
        return _union_find(m, fa, fb)


def _pair_nonmanifold(P, F, hs, a, b):
    """Pair the half-edges of a non-manifold edge so that each pair bounds
    one solid wedge (sorted by angle around the edge)."""
    u0 = min(a[hs[0]], b[hs[0]])
    v0 = max(a[hs[0]], b[hs[0]])
    axis = P[v0] - P[u0]
    L = np.linalg.norm(axis)
    if L == 0:
        return []
    axis /= L
    ref = None
    items = []
    for h in hs:
        f = h // 3
        w = [x for x in F[f] if x != a[h] and x != b[h]]
        if not w:
            continue
        r = P[w[0]] - P[u0]
        r = r - axis * np.dot(r, axis)
        if ref is None:
            ref = r / (np.linalg.norm(r) or 1.0)
        ang = math.atan2(np.dot(np.cross(ref, r), axis), np.dot(ref, r))
        fwd = a[h] == u0                                   # runs u0 -> v0
        items.append((ang, h, fwd, r))
    items.sort()
    n = len(items)
    best = []
    for off in (0, 1):
        pairs, ok, score = [], True, 0
        for i in range(off, n + off - 1, 2):
            p, q = items[i % n], items[(i + 1) % n]
            if p[2] == q[2]:
                ok = False
                break
            pairs.append((p[1], q[1]))
            # face p is the wedge start: its outward normal must point to
            # decreasing angle
            nrm = tri_normals(P, F[[p[1] // 3]])[0]
            if np.dot(nrm, np.cross(axis, p[3])) < 0:
                score += 1
        if ok and (not best or score > best[0]):
            best = (score, pairs)
    return best[1] if best else []


def _union_find(n, ea, eb):
    lab = np.arange(n, dtype=np.int64)
    if len(ea) == 0:
        return lab
    for _ in range(200):
        la, lb = lab[ea], lab[eb]
        mn = np.minimum(la, lb)
        changed = (la != lb).any()
        np.minimum.at(lab, la, mn)
        np.minimum.at(lab, lb, mn)
        while True:
            nl = lab[lab]
            if (nl == lab).all():
                break
            lab = nl
        if not changed:
            break
    _, lab = np.unique(lab, return_inverse=True)
    return lab


# Per-component helpers (vectorised: files can contain tens of thousands of
# separate bodies, so nothing may loop over the whole mesh once per body).
def comp_index(comp, nc):
    """Faces of component c are order[starts[c]:starts[c+1]]."""
    order = np.argsort(comp, kind="stable")
    starts = np.searchsorted(comp[order], np.arange(nc + 1))
    return order, starts


def comp_signed_volumes(P, F, comp, nc):
    t = P[F]
    v = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
    return np.bincount(comp, weights=v, minlength=nc)


def comp_bboxes(P, F, order, starts):
    t = P[F[order]]
    return (np.minimum.reduceat(t.min(1), starts[:-1], axis=0),
            np.maximum.reduceat(t.max(1), starts[:-1], axis=0))


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
def analyse(P, F):
    """Return a dict describing the mesh quality."""
    T = Topo(P, F)
    nrm = tri_normals(P, F)
    area2 = np.linalg.norm(nrm, axis=1)
    eps = model_eps(P)
    t = P[F]
    L = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)
    zero_area = int((area2 <= 1e-12 * L.max(axis=1) ** 2 + 1e-30).sum())
    comp = T.face_components()
    ncomp = int(comp.max()) + 1 if len(comp) else 0
    bodies = []
    if ncomp and not T.nm_unpaired:       # bodies are meaningless until repair
        vols = comp_signed_volumes(P, F, comp, ncomp)
        areas = np.bincount(comp, weights=area2 / 2, minlength=ncomp)
        nfc = np.bincount(comp, minlength=ncomp)
        open_c = np.bincount(comp, weights=(T.twin < 0).reshape(-1, 3).sum(1),
                             minlength=ncomp).astype(np.int64)
        vkey = np.unique(np.repeat(comp, 3) * np.int64(len(P)) + F.ravel())
        Vc = np.bincount(vkey // np.int64(len(P)), minlength=ncomp)
        Ec = (3 * nfc + open_c) // 2
        chic = Vc - Ec + nfc
        for c in range(ncomp):
            closed = open_c[c] == 0
            chi = int(chic[c])
            genus = (2 - chi) // 2 if closed and chi % 2 == 0 else None
            bodies.append(dict(faces=int(nfc[c]), volume=float(vols[c]), area=float(areas[c]),
                               closed=bool(closed), open_edges=int(open_c[c]), genus=genus))
    dup = _duplicate_faces(F)
    return dict(
        triangles=len(F), points=len(P),
        open_edges=T.n_boundary, nonmanifold_edges=T.n_nonmanifold,
        orientation_conflicts=T.same_dir, zero_area=zero_area,
        duplicate_faces=int(len(dup)), bodies=bodies,
        volume=signed_volume(P, F), area=float(area2.sum() / 2),
        bbox=(P.min(0).tolist(), P.max(0).tolist()) if len(P) else None,
        shortest_edge=float(L[L > 0].min()) if (L > 0).any() else 0.0,
        eps=eps,
    )


def _duplicate_faces(F):
    s = np.sort(F, axis=1)
    _, idx, cnt = np.unique(s, axis=0, return_index=True, return_counts=True)
    dup_keys = cnt > 1
    if not dup_keys.any():
        return np.zeros(0, dtype=np.int64)
    key = s[:, 0] * (F.max() + 1) ** 2 + s[:, 1] * (F.max() + 1) + s[:, 2]
    dk = key[idx[dup_keys]]
    return np.nonzero(np.isin(key, dk))[0]


def is_clean(a):
    return (a["open_edges"] == 0 and a["nonmanifold_edges"] == 0
            and a["orientation_conflicts"] == 0 and a["zero_area"] == 0
            and a["duplicate_faces"] == 0 and all(b["closed"] for b in a["bodies"]))


def summary_lines(a, title):
    bl = a["bodies"]
    holes = [b["genus"] for b in bl]
    nb = ("%d bod%s" % (len(bl), "y" if len(bl) == 1 else "ies")) if bl else "bodies not determinable yet"
    lines = [
        "%s: %d triangles, %s, volume %.3f mm3" % (title, a["triangles"], nb, abs(a["volume"])),
        "    open edges (gaps): %d   non-manifold edges: %d   flipped-normal conflicts: %d"
        % (a["open_edges"], a["nonmanifold_edges"], a["orientation_conflicts"]),
        "    zero-area triangles: %d   duplicate triangles: %d   through-holes per body: %s"
        % (a["zero_area"], a["duplicate_faces"],
           ", ".join("?" if g is None else str(g) for g in holes[:12])
           + (" ..." if len(holes) > 12 else "")),
    ]
    return lines


# ----------------------------------------------------------------------
# Repair
# ----------------------------------------------------------------------
def repair(P, F, log=print):
    """Make the mesh a set of closed, consistently oriented, manifold
    shells. Returns (P, F, report_list). Never moves existing vertices
    except where noted; never changes the outer shape."""
    rep = []

    # 1) degenerate index triangles + duplicates
    bad = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    if bad.any():
        F = F[~bad]
        rep.append("removed %d triangle(s) with repeated corners" % int(bad.sum()))
    F, n = _remove_duplicates(F)
    if n:
        rep.append("removed %d duplicate/back-to-back triangle(s)" % n)

    # 2) zero-volume junk pieces (e.g. 2 coincident triangles)
    eps = model_eps(P)
    if len(F):
        T = Topo(P, F)
        comp = T.face_components()
        nc = int(comp.max()) + 1
        a2 = np.bincount(comp, weights=np.linalg.norm(tri_normals(P, F), axis=1) / 2, minlength=nc)
        vol = np.abs(comp_signed_volumes(P, F, comp, nc))
        cnt = np.bincount(comp, minlength=nc)
        bad = (cnt < 4) | (a2 < (10 * eps) ** 2) | (vol < (10 * eps) ** 3)
        if bad.any():
            F = F[~bad[comp]]
            rep.append("removed %d empty/zero-volume fragment(s)" % int(bad.sum()))
    if not len(F):
        raise MeshError("Nothing solid in this file: it contains only flat or zero-volume "
                        "pieces (surfaces without any enclosed volume), so no solid can be made.")

    # 3) fill open boundaries (gaps)
    T = Topo(P, F)
    if T.n_boundary:
        P, F, nloops, nnew = fill_holes(P, F, T)
        rep.append("closed %d gap(s) in the surface with %d new triangle(s)" % (nloops, nnew))

    # 4) zero-area slivers -> edge flips
    F, fixed, left = fix_slivers(P, F)
    if fixed:
        rep.append("fixed %d zero-area sliver triangle(s) by edge flip" % fixed)
    if left:
        rep.append("WARNING: %d zero-area triangle(s) could not be fixed" % left)

    # 5) orientation: consistent per body, outward, cavities inward
    F, nflip, ncav, ninside = orient(P, F)
    if nflip:
        rep.append("re-oriented %d triangle(s) (normals pointed the wrong way)" % nflip)
    if ncav:
        rep.append("found %d internal cavit%s (kept as void%s)" %
                   (ncav, "y" if ncav == 1 else "ies", "" if ncav == 1 else "s"))
    if ninside:
        rep.append("%d bod%s lie%s inside another body - kept as separate solid%s (overlapping "
                   "material, NOT turned into a cavity)" % (
                       ninside, "y" if ninside == 1 else "ies", "s" if ninside == 1 else "",
                       "" if ninside == 1 else "s"))
    return P, F, rep


def _remove_duplicates(F):
    s = np.sort(F, axis=1)
    _, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    dup = cnt[inv] > 1
    if not dup.any():
        return F, 0
    # Per group of identical triangles: opposite-facing pairs are an internal
    # double wall -> both go; of what is left (all facing one way) keep one.
    # Vectorised: files exist where EVERY triangle is stored twice.
    even = ((F[:, 0] < F[:, 1]).astype(np.int8) + (F[:, 1] < F[:, 2])
            + (F[:, 2] < F[:, 0])) == 2           # orientation parity (== _cyc)
    npos = np.bincount(inv, weights=even, minlength=len(cnt)).astype(np.int64)
    nneg = cnt - npos
    survive = npos != nneg
    maj = npos > nneg
    cand = np.nonzero(dup & survive[inv] & (even == maj[inv]))[0]
    _, first = np.unique(inv[cand], return_index=True)
    keep = ~dup
    keep[cand[first]] = True
    return F[keep], int((~keep).sum())


def _cyc(t):
    a, b, c = int(t[0]), int(t[1]), int(t[2])
    m = min(a, b, c)
    while a != m:
        a, b, c = b, c, a
    return b < c


def fill_holes(P, F, T):
    """Close every boundary loop by triangulating it (ear clipping in the
    loop's best-fit plane; centroid fan as fallback)."""
    bnd = T.boundary_he
    frm, to = T.he_from[bnd], T.he_to[bnd]
    # the fill triangles must use each boundary edge reversed: walk to->from
    nxt = {}
    for u, v in zip(frm.tolist(), to.tolist()):
        nxt.setdefault(v, []).append(u)
    used = set()
    loops = []
    for v0 in list(nxt.keys()):
        while nxt.get(v0):
            loop = [v0]
            cur = nxt[v0].pop()
            guard = 0
            while cur != v0 and guard < 1_000_000:
                loop.append(cur)
                if not nxt.get(cur):
                    loop = None
                    break
                cur = nxt[cur].pop()
                guard += 1
            if loop and len(loop) >= 3:
                loops.append(loop)
    newF = []
    newP = []
    np_ = len(P)
    for loop in loops:
        tris = _ear_clip(P, loop)
        if tris is None:
            c = P[loop].mean(axis=0)
            ci = np_ + len(newP)
            newP.append(c)
            tris = [(loop[i], loop[(i + 1) % len(loop)], ci) for i in range(len(loop))]
        newF.extend(tris)
    if newP:
        P = np.vstack([P, np.array(newP)])
    if newF:
        F = np.vstack([F, np.array(newF, dtype=np.int64)])
    return P, F, len(loops), len(newF)


def _ear_clip(P, loop):
    pts = P[loop]
    n = len(loop)
    if n == 3:
        return [tuple(loop)]
    # Newell normal
    nrm = np.zeros(3)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        nrm += np.cross(a, b)
    ln = np.linalg.norm(nrm)
    if ln == 0:
        return None
    nrm /= ln
    u = pts[1] - pts[0]
    u -= nrm * np.dot(u, nrm)
    if np.linalg.norm(u) == 0:
        return None
    u /= np.linalg.norm(u)
    w = np.cross(nrm, u)
    q = np.c_[pts @ u, pts @ w]
    idx = list(range(n))
    out = []
    guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        found = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = q[i0], q[i1], q[i2]
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cr <= 1e-15:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = q[j]
                if (_cr(a, b, p) >= 0 and _cr(b, c, p) >= 0 and _cr(c, a, p) >= 0):
                    ok = False
                    break
            if ok:
                out.append((loop[i0], loop[i1], loop[i2]))
                idx.pop(k)
                found = True
                break
        if not found:
            return None
    if len(idx) == 3:
        out.append((loop[idx[0]], loop[idx[1]], loop[idx[2]]))
    return out


def _cr(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def fix_slivers(P, F, passes=10, max_slivers=20000, min_height=0.0):
    """Zero-area triangles (3 collinear corners) are merged with the
    neighbour across their long edge and re-split (edge flip). Shape and
    watertightness are unchanged. min_height > 0: also triangles thinner
    than that (mm) - CAD programs treat them as zero-area and fail to sew
    the solid (the shape changes by less than min_height)."""
    F = F.copy()
    fixed = 0
    for _ in range(passes):
        bad = _sliver_idx(P, F, min_height)
        if bad.size == 0 or bad.size > max_slivers:
            return F, fixed, int(bad.size)
        t = P[F]
        L2 = ((t[:, [1, 2, 0]] - t) ** 2).sum(axis=2)
        T = Topo(P, F)
        busy = set()
        progress = False
        for f in bad.tolist():
            if f in busy:
                continue
            k = int(np.argmax(L2[f]))
            h = 3 * f + k
            tw = int(T.twin[h])
            if tw < 0:
                continue
            n = tw // 3
            if n in busy:
                continue
            a, c, b = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
            d = [x for x in F[n] if x != a and x != c]
            if len(d) != 1:
                continue
            d = d[0]
            if min_height > 0 and not _flip_ok(P, F[n], (a, d, b), (d, c, b), t[f]):
                continue                    # thin needles: only a flip that really makes it better
            F[f] = (a, d, b)
            F[n] = (d, c, b)
            busy.update((f, n))
            fixed += 1
            progress = True
        if not progress:
            break
    return F, fixed, int(_sliver_idx(P, F, min_height).size)


def _tri_height(T):
    e = T[[1, 2, 0]] - T
    L = np.sqrt((e ** 2).sum(1)).max()
    return float(np.linalg.norm(np.cross(e[0], -e[2]))) / max(L, 1e-300), np.cross(e[0], -e[2])


def _flip_ok(P, nb, t1, t2, needle):
    """A needle flip is kept only if both new triangles face the way the
    neighbour faced (no fold) and are clearly thicker than the needle."""
    h0, _ = _tri_height(needle)
    _, n_nb = _tri_height(P[list(nb)])
    nn = np.linalg.norm(n_nb)
    if nn <= 0:
        return False
    for tri in (t1, t2):
        h, n = _tri_height(P[list(tri)])
        if h <= 2 * h0 or np.dot(n, n_nb) <= 0.5 * np.linalg.norm(n) * nn:
            return False
    return True


def _sliver_idx(P, F, min_height=0.0):
    t = P[F]
    e = t[:, [1, 2, 0]] - t
    L2 = (e ** 2).sum(axis=2)
    a2 = np.linalg.norm(np.cross(e[:, 0], -e[:, 2]), axis=1)
    lim = 1e-12 * L2.max(axis=1)
    if min_height > 0:                      # height = 2 x area / longest side
        lim = np.maximum(lim, min_height * np.sqrt(L2.max(axis=1)))
    return np.nonzero(a2 <= lim)[0]


def orient(P, F):
    """Consistent orientation inside each body (BFS), then outward-facing
    for bodies and inward for cavities (bodies nested inside others)."""
    T = Topo(P, F)
    m = len(F)
    nflip = 0
    flip = np.zeros(m, bool)
    if T.same_dir:
        # BFS: neighbour across twin must traverse the shared edge oppositely
        visited = np.zeros(m, bool)
        from collections import deque
        tw = T.twin
        hf = T.he_from
        for s in range(m):
            if visited[s]:
                continue
            visited[s] = True
            dq = deque([s])
            while dq:
                f = dq.popleft()
                for k in range(3):
                    h = 3 * f + k
                    t = tw[h]
                    if t < 0:
                        continue
                    g = t // 3
                    if visited[g]:
                        continue
                    same = hf[h] == hf[t]
                    flip[g] = flip[f] ^ same
                    visited[g] = True
                    dq.append(g)
        F = F.copy()
        F[flip] = F[flip][:, [0, 2, 1]]
        nflip = int(flip.sum())
        T = Topo(P, F)
    comp = T.face_components()
    nc = int(comp.max()) + 1 if m else 0
    if not nc:
        return F, nflip, 0, 0
    vols = comp_signed_volumes(P, F, comp, nc)
    # How was each body oriented in the FILE? (majority of its triangles,
    # since the BFS above may have flipped the majority)
    share = np.bincount(comp, weights=flip.astype(float), minlength=nc) / np.bincount(comp, minlength=nc)
    file_pos = (vols > 0) ^ (share > 0.5)
    depth = nesting_depth(P, F, comp, nc)
    outer = depth == 0
    if outer.any() and (~file_pos[outer]).sum() * 2 > outer.sum():
        file_pos = ~file_pos            # whole file written inside-out
    # A body inside another one is a CAVITY only if the file says so
    # (inward-facing). An outward-facing body inside another is solid material
    # that overlaps it (e.g. merged parts) - turning it into a hole would
    # remove material.
    want_pos = outer | file_pos
    F = F.copy()
    wrong = (vols > 0) != want_pos
    if wrong.any():
        sel = wrong[comp]
        F[sel] = F[sel][:, [0, 2, 1]]
        nflip += int(sel.sum())
    return F, nflip, int((~want_pos).sum()), int((want_pos & (depth % 2 == 1)).sum())


def nesting_depth(P, F, comp, nc):
    """How many other closed bodies enclose each body (ray casting)."""
    depth = np.zeros(nc, dtype=np.int64)
    if nc < 2:
        return depth
    order, starts = comp_index(comp, nc)
    bmin, bmax = comp_bboxes(P, F, order, starts)
    probe = P[F[order[starts[:-1]], 0]]          # one vertex of each body
    rng = np.random.default_rng(12345)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    # candidate (inner a, outer b): a's box inside b's box - vectorised in chunks
    for s in range(0, nc, 512):
        a_idx = np.arange(s, min(s + 512, nc))
        inside = np.ones((len(a_idx), nc), bool)
        for k in range(3):          # 2-D compares are ~10x faster than .all() over a 3rd axis
            inside &= bmin[a_idx, None, k] >= bmin[None, :, k]
            inside &= bmax[a_idx, None, k] <= bmax[None, :, k]
        inside[np.arange(len(a_idx)), a_idx] = False
        for ia, b in zip(*np.nonzero(inside)):
            a = a_idx[ia]
            if _point_inside(P, F[order[starts[b]:starts[b + 1]]], probe[a], d):
                depth[a] += 1
    return depth


def _point_inside(P, Fb, o, d):
    """Parity of ray-triangle crossings (Moller-Trumbore, vectorised)."""
    t = P[Fb]
    v0, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-18
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    tv = o - v0
    u = np.einsum("ij,ij->i", tv, pv) * inv
    qv = np.cross(tv, e1)
    v = (qv @ d) * inv
    tt = np.einsum("ij,ij->i", e2, qv) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 1e-12)
    return bool(hit.sum() % 2)


# ----------------------------------------------------------------------
# Self-intersection repair (pairs come from the CAD kernel's detector)
# ----------------------------------------------------------------------
def fix_self_intersections(P, F, pairs, max_move, comp=None, sep=2e-4):
    """Resolve small self-intersections by nudging the few vertices that
    poke through (or lie on) another triangle back to its own side, by
    at most `max_move` mm. Pairs between different bodies (overlapping
    bodies) are left alone. Returns (P, n_fixed_pairs, max_moved, n_skipped)."""
    P = P.copy()
    # separation left between the surfaces after the nudge: clearly above
    # the detector's tolerance, still far below anything visible/printable
    eps = max(2 * model_eps(P), sep)
    nrm = tri_normals(P, F)
    un = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
    moved_total = {}
    kissed = set()
    fixed = skipped = 0
    for a, b in pairs:
        if comp is not None and comp[a] != comp[b]:
            skipped += 1
            continue
        dAB = (P[F[b]] - P[F[a, 0]]) @ un[a]
        dBA = (P[F[a]] - P[F[b, 0]]) @ un[b]
        if (np.abs(dAB) <= eps).all() and (np.abs(dBA) <= eps).all() and un[a] @ un[b] < -0.99:
            # "kissing" walls: coplanar, facing each other = material on both
            # sides with zero gap. Pull each wall back into its own material.
            for X in (a, b):
                for v in F[X]:
                    v = int(v)
                    if v in kissed:
                        continue
                    kissed.add(v)
                    P[v] -= un[X] * eps
                    moved_total[v] = moved_total.get(v, 0.0) + eps
            fixed += 1
            continue
        best = None
        for X, Y in ((a, b), (b, a)):
            n = un[X]
            d = (P[F[Y]] - P[F[X, 0]]) @ n
            k = int(np.argmax(np.abs(d)))
            s = 1.0 if d[k] > 0 else -1.0
            poke = d * s <= eps
            if poke.all() or not poke.any():
                continue
            move = float(np.max(eps - d[poke] * s))
            if best is None or move < best[0]:
                best = (move, X, Y, n, s, poke, d)
        if best is None or best[0] > max_move:
            skipped += 1
            continue
        move, X, Y, n, s, poke, d = best
        for j in np.nonzero(poke)[0]:
            v = int(F[Y, j])
            delta = n * (s * eps - d[j])
            P[v] += delta
            moved_total[v] = moved_total.get(v, 0.0) + float(np.linalg.norm(delta))
        fixed += 1
    mx = max(moved_total.values()) if moved_total else 0.0
    return P, fixed, mx, skipped


def confirm_intersections(P, F, pairs, tol=None):
    """Exact triangle-triangle test (Moller) on candidate pairs from the
    kernel's detector, which also reports near-touching triangles.
    Returns only pairs that really cross (or overlap in-plane)."""
    if tol is None:
        tol = model_eps(P) * 0.25
    out = []
    for a, b in pairs:
        if len(set(F[a].tolist()) & set(F[b].tolist())):
            continue
        A, B = P[F[a]], P[F[b]]
        if _tri_tri(A, B, tol):
            out.append((a, b))
    return out


def _tri_tri(A, B, tol):
    nA = np.cross(A[1] - A[0], A[2] - A[0])
    nB = np.cross(B[1] - B[0], B[2] - B[0])
    la, lb = np.linalg.norm(nA), np.linalg.norm(nB)
    if la == 0 or lb == 0:
        return False
    nA, nB = nA / la, nB / lb
    dB = (B - A[0]) @ nA
    if (dB > tol).all() or (dB < -tol).all():
        return False
    dA = (A - B[0]) @ nB
    if (dA > tol).all() or (dA < -tol).all():
        return False
    if (np.abs(dA) <= tol).all() and (np.abs(dB) <= tol).all():
        return _coplanar_overlap(A, B, nA, tol)
    D = np.cross(nA, nB)
    ia = _interval(A, dA, D, tol)
    ib = _interval(B, dB, D, tol)
    if ia is None or ib is None:
        return False
    return min(ia[1], ib[1]) - max(ia[0], ib[0]) > tol


def _interval(T, d, D, tol):
    p = T @ D
    pts = []
    for i in range(3):
        j = (i + 1) % 3
        if abs(d[i]) <= tol:
            pts.append(p[i])
        if (d[i] > tol and d[j] < -tol) or (d[i] < -tol and d[j] > tol):
            pts.append(p[i] + (p[j] - p[i]) * d[i] / (d[i] - d[j]))
    if not pts:
        return None
    return min(pts), max(pts)


def _coplanar_overlap(A, B, n, tol):
    k = int(np.argmax(np.abs(n)))
    ax = [i for i in range(3) if i != k]
    a, b = A[:, ax], B[:, ax]

    def cross2(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def seg_x(p1, p2, q1, q2):
        d1, d2 = cross2(q1, q2, p1), cross2(q1, q2, p2)
        d3, d4 = cross2(p1, p2, q1), cross2(p1, p2, q2)
        return d1 * d2 < -tol * tol and d3 * d4 < -tol * tol

    for i in range(3):
        for j in range(3):
            if seg_x(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]):
                return True

    def inside(t, p):
        s = [cross2(t[i], t[(i + 1) % 3], p) for i in range(3)]
        return all(x > tol * tol for x in s) or all(x < -tol * tol for x in s)

    return inside(a, b.mean(0)) or inside(b, a.mean(0))


# ----------------------------------------------------------------------
# Point-to-surface distance (for the quality / deviation guarantee)
# ----------------------------------------------------------------------
def max_deviation(Q, P, F, limit, chunk=200000):
    """Largest distance from points Q to the surface (P,F), exact for
    distances <= limit; anything farther is reported as > limit (inf).
    Staged: a cheap small-radius pass settles almost every point; only the
    few points left are searched with larger radii (a big radius on its own
    makes grid cells huge - tens of minutes on dense scans)."""
    if not len(Q):
        return 0.0
    idx = np.arange(len(Q))
    worst = 0.0
    for lim in ((limit / 64, limit / 8, limit) if limit > 0.2 else (limit,)):
        d = _point_dists(Q[idx], P, F, lim, chunk)
        ok = np.isfinite(d)
        if ok.any():
            worst = max(worst, float(d[ok].max()))
        idx = idx[~ok]
        if not len(idx):
            return worst
    return float("inf")


def _point_dists(Q, P, F, limit, chunk=200000):
    """Per-point distance to the surface, exact where <= limit, else inf.
    Uniform grid; memory stays bounded by `chunk`."""
    t = P[F]
    ext = (t.max(axis=1) - t.min(axis=1)).max(axis=1) + 2 * limit
    h = max(float(np.percentile(ext, 75)), 2 * limit, 1e-9)
    lo = t.min(axis=1) - limit
    hi = t.max(axis=1) + limit
    org = np.minimum(Q.min(0), lo.min(0)) - h
    c0 = np.floor((lo - org) / h).astype(np.int64)
    c1 = np.floor((hi - org) / h).astype(np.int64)
    span = c1 - c0 + 1
    ncell = span.prod(axis=1)
    dims = np.floor((np.maximum(Q.max(0), hi.max(0)) - org) / h).astype(np.int64) + 2
    # expand triangles into (cell, tri) pairs, limited size per batch
    tri_ids = np.repeat(np.arange(len(t)), ncell)
    off = np.arange(ncell.sum()) - np.repeat(np.cumsum(ncell) - ncell, ncell)
    sp = span[tri_ids]
    ix = c0[tri_ids, 0] + off % sp[:, 0]
    iy = c0[tri_ids, 1] + (off // sp[:, 0]) % sp[:, 1]
    iz = c0[tri_ids, 2] + off // (sp[:, 0] * sp[:, 1])
    key = (ix * dims[1] + iy) * dims[2] + iz
    order = np.argsort(key, kind="stable")
    key, tri_ids = key[order], tri_ids[order]
    qc = np.floor((Q - org) / h).astype(np.int64)
    qkey = (qc[:, 0] * dims[1] + qc[:, 1]) * dims[2] + qc[:, 2]
    s = np.searchsorted(key, qkey, "left")
    e = np.searchsorted(key, qkey, "right")
    cnt = e - s
    best = np.full(len(Q), np.inf)
    idx = np.nonzero(cnt > 0)[0]
    pos = 0
    while pos < len(idx):
        # take as many query points as fit into `chunk` pairs
        cs = np.cumsum(cnt[idx[pos:]])
        n = max(1, int(np.searchsorted(cs, chunk)))
        sel = idx[pos:pos + n]
        pos += n
        c = cnt[sel]
        qi = np.repeat(sel, c)
        start = np.repeat(s[sel], c)
        o = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        ti = tri_ids[start + o]
        d = _pt_tri_dist(Q[qi], t[ti])
        np.minimum.at(best, qi, d)
    best[best > limit] = np.inf
    return best


def _pt_tri_dist(p, tri):
    """Vectorised exact point-triangle distance (Ericson)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    res = np.empty_like(a)
    done = np.zeros(len(p), bool)

    def setm(mask, val):
        m = mask & ~done
        res[m] = val[m]
        done[m] = True

    setm((d1 <= 0) & (d2 <= 0), a)
    setm((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        setm((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)
        setm((d6 >= 0) & (d5 <= d6), c)
        w = d2 / (d2 - d6)
        setm((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        setm((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b))
        den = 1.0 / (va + vb + vc)
        v2 = vb * den
        w3 = vc * den
        setm(np.ones(len(p), bool), a + ab * v2[:, None] + ac * w3[:, None])
    r = np.linalg.norm(p - res, axis=1)
    r[~np.isfinite(r)] = np.inf
    return r


# ----------------------------------------------------------------------
# Planar regions (lossless merge of coplanar neighbouring triangles)
# ----------------------------------------------------------------------
def planar_regions(P, F, T, dtol):
    """Group edge-connected triangles lying in one plane (every vertex
    within dtol of the seed triangle's plane). Returns region id per face."""
    m = len(F)
    nrm = tri_normals(P, F)
    a2 = np.linalg.norm(nrm, axis=1)
    un = nrm / np.maximum(a2, 1e-300)[:, None]
    region = np.full(m, -1, dtype=np.int64)
    tw = T.twin
    # quick pre-test: neighbour normal almost parallel
    h = np.arange(3 * m)
    nb = np.where(tw >= 0, tw // 3, -1)
    par = np.zeros(3 * m, bool)
    okh = nb >= 0
    par[okh] = np.einsum("ij,ij->i", un[h[okh] // 3], un[nb[okh]]) > 0.99999
    cand_faces = np.nonzero(par.reshape(-1, 3).any(axis=1))[0]
    rid = 0
    order = cand_faces[np.argsort(-a2[cand_faces])]
    for s in order.tolist():
        if region[s] >= 0:
            continue
        n0 = un[s]
        d0 = float(np.dot(n0, P[F[s, 0]]))
        region[s] = rid
        stack = [s]
        while stack:
            f = stack.pop()
            for k in range(3):
                hh = 3 * f + k
                if not par[hh]:
                    continue
                g = int(nb[hh])
                if region[g] >= 0:
                    continue
                if np.dot(un[g], n0) < 0.99999:
                    continue
                if np.abs(P[F[g]] @ n0 - d0).max() > dtol:
                    continue
                region[g] = rid
                stack.append(g)
        rid += 1
    single = region < 0
    region[single] = rid + np.arange(int(single.sum()))
    return region


def build_faces(P, F, T, region, dtol):
    """Turn regions into B-rep faces: list of (normal, [outer_loop, holes...])
    loops are vertex index lists, counter-clockwise around normal.
    Regions whose boundary is not a clean set of loops fall back to
    individual triangles. Collinear vertices shared by exactly two faces
    are removed from both (lossless)."""
    m = len(F)
    order = np.argsort(region, kind="stable")
    rs = region[order]
    starts = np.r_[0, np.nonzero(np.diff(rs))[0] + 1, m]
    nrm = tri_normals(P, F)
    faces = []           # (normal, loops)
    face_of_region = {}
    tw, hf, ht = T.twin, T.he_from, T.he_to
    # pass 1: loops per region (with fallback)
    pending = []
    for i in range(len(starts) - 1):
        fs = order[starts[i]:starts[i + 1]]
        if len(fs) == 1:
            f = int(fs[0])
            pending.append((nrm[f], [[int(F[f, 0]), int(F[f, 1]), int(F[f, 2])]]))
            continue
        rid = rs[starts[i]]
        res = _region_loops(P, F, fs, region, rid, tw, hf, ht, nrm)
        if res is None:
            for f in fs.tolist():
                pending.append((nrm[f], [[int(F[f, 0]), int(F[f, 1]), int(F[f, 2])]]))
        else:
            pending.append(res)
    faces = pending
    # pass 2: collinear vertex removal
    faces = _drop_collinear(P, faces, dtol)
    return faces


def _region_loops(P, F, fs, region, rid, tw, hf, ht, nrm):
    hs = (fs[:, None] * 3 + np.arange(3)).ravel()
    t = tw[hs]
    bnd = hs[(t < 0) | (region[np.maximum(t, 0) // 3] != rid)]
    if len(bnd) == 0:
        return None
    nxt = {}
    for h in bnd.tolist():
        u = int(hf[h])
        if u in nxt:
            return None                       # pinch vertex -> fallback
        nxt[u] = int(ht[h])
    loops = []
    seen = set()
    for u0 in nxt:
        if u0 in seen:
            continue
        loop = []
        u = u0
        while u not in seen:
            seen.add(u)
            loop.append(u)
            u = nxt.get(u)
            if u is None:
                return None
        if u != u0:
            return None
        loops.append(loop)
    n = nrm[fs].sum(axis=0)
    ln = np.linalg.norm(n)
    if ln == 0:
        return None
    n = n / ln
    areas = [np.dot(_vec_area(P, lp), n) for lp in loops]
    pos = [i for i, a in enumerate(areas) if a > 0]
    if len(pos) != 1 or any(abs(a) == 0 for a in areas):
        return None
    outer = loops[pos[0]]
    holes = [lp for i, lp in enumerate(loops) if i != pos[0]]
    return (n, [outer] + holes)


def _vec_area(P, loop):
    q = P[loop]
    return 0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)


def _drop_collinear(P, faces, dtol):
    # count how many face-loop edges touch each vertex
    from collections import defaultdict
    nbrs = defaultdict(set)
    uses = defaultdict(int)
    for fi, (n, loops) in enumerate(faces):
        for lp in loops:
            L = len(lp)
            for i in range(L):
                a, b = lp[i], lp[(i + 1) % L]
                nbrs[a].add(b)
                nbrs[b].add(a)
                uses[a] += 1
    removable = set()
    for v, ns in nbrs.items():
        if len(ns) != 2 or uses[v] != 2:
            continue
        a, c = tuple(ns)
        pa, pc, pv = P[a], P[c], P[v]
        d = pc - pa
        L = np.linalg.norm(d)
        if L == 0:
            continue
        dist = np.linalg.norm(np.cross(pv - pa, d)) / L
        t = np.dot(pv - pa, d) / (L * L)
        if dist <= dtol and 0 < t < 1:
            removable.add(v)
    # never let a loop shrink below 3 vertices (both faces must agree)
    while removable:
        blocked = set()
        for n, loops in faces:
            for lp in loops:
                if sum(1 for v in lp if v not in removable) < 3:
                    blocked.update(v for v in lp if v in removable)
        if not blocked:
            break
        removable -= blocked
    if not removable:
        return faces
    out = []
    for n, loops in faces:
        out.append((n, [[v for v in lp if v not in removable] for lp in loops]))
    return out


# ----------------------------------------------------------------------
# STEP writer (streaming)
# ----------------------------------------------------------------------
def _fr(x):
    s = "%.15G" % x
    if "E" in s:
        m, e = s.split("E")
        if "." not in m:
            m += "."
        return m + "E" + e
    return s if "." in s else s + "."


def _fr9(x):
    """Coordinates: shortest text that reads back as the *identical*
    double. (9 digits would be exact only for float32 readers - CAD
    systems read doubles, and the error then exceeds their tolerance.)"""
    s = repr(float(x)).upper()
    if "E" in s:
        m, e = s.split("E")
        if "." not in m:
            m += "."
        return m + "E" + e
    return s if "." in s else s + "."


class StepWriter:
    def __init__(self, path, name):
        self.f = open(path, "w", encoding="ascii", newline="\n", buffering=4 * 1024 * 1024)
        self.n = 0
        self.name = name

    def add(self, body):
        self.n += 1
        self.f.write("#%d=%s;\n" % (self.n, body))
        return self.n

    def reserve(self):
        self.n += 1
        return self.n

    def put(self, i, body):
        self.f.write("#%d=%s;\n" % (i, body))

    def close(self):
        self.f.write("ENDSEC;\nEND-ISO-10303-21;\n")
        self.f.close()


APP_ID = "Facetwright"          # written into the STEP header (no personal data)


def write_step(path, P, bodies, product_name="Body", log=print, progress=None, arcs=None):
    """bodies: list of dict(faces=[(normal, loops[, surface])], voids=[faces...])
    Each body becomes one MANIFOLD_SOLID_BREP (or BREP_WITH_VOIDS).
    surface: None = plane, or dict(type='cyl', c, a, r, sense).
    arcs: {(v1, v2): (center, axis, radius)} - edges written as circular arcs
    (v1 -> v2 counter-clockwise about axis) instead of straight lines."""
    pname = "".join(ch for ch in product_name if 32 <= ord(ch) < 127 and ch not in "'\\")[:60]
    w = StepWriter(path, pname)
    w.arcs = arcs or {}
    f = w.f
    f.write("ISO-10303-21;\nHEADER;\n")
    f.write("FILE_DESCRIPTION(('%s'),'2;1');\n" % ("Solid with exact cylinders and planes"
                                                     if arcs else "Faceted solid"))
    f.write("FILE_NAME('%s','%s',(''),(''),'%s','%s','');\n"
            % (pname, time.strftime("%Y-%m-%dT%H:%M:%S"), APP_ID, APP_ID))
    f.write("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    apc = w.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    w.add("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#%d)" % apc)
    pctx = w.add("PRODUCT_CONTEXT('',#%d,'mechanical')" % apc)
    prod = w.add("PRODUCT('%s','%s','',(#%d))" % (pname, pname, pctx))
    w.add("PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#%d))" % prod)
    pdf = w.add("PRODUCT_DEFINITION_FORMATION('','',#%d)" % prod)
    pdc = w.add("PRODUCT_DEFINITION_CONTEXT('part definition',#%d,'design')" % apc)
    pd = w.add("PRODUCT_DEFINITION('design','',#%d,#%d)" % (pdf, pdc))
    pds = w.add("PRODUCT_DEFINITION_SHAPE('','',#%d)" % pd)
    mm = w.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    rad = w.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    sr = w.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    unc = w.add("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#%d,"
                "'distance_accuracy_value','confusion accuracy')" % mm)
    ctx = w.add("( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#%d)) "
                "GLOBAL_UNIT_ASSIGNED_CONTEXT((#%d,#%d,#%d)) REPRESENTATION_CONTEXT('Context #1',"
                "'3D Context with UNIT and UNCERTAINTY') )" % (unc, mm, rad, sr))
    o = w.add("CARTESIAN_POINT('',(0.,0.,0.))")
    dz = w.add("DIRECTION('',(0.,0.,1.))")
    dx = w.add("DIRECTION('',(1.,0.,0.))")
    ax = w.add("AXIS2_PLACEMENT_3D('',#%d,#%d,#%d)" % (o, dz, dx))

    solids = []
    total_faces = sum(len(b["faces"]) + sum(len(v) for v in b["voids"]) for b in bodies)
    done = [0]
    for bi, b in enumerate(bodies):
        shell = _write_shell(w, P, b["faces"], done, total_faces, progress)
        if b["voids"]:
            vs = []
            for vf in b["voids"]:
                cs = _write_shell(w, P, vf, done, total_faces, progress)
                vs.append(w.add("ORIENTED_CLOSED_SHELL('',*,#%d,.F.)" % cs))
            solids.append(w.add("BREP_WITH_VOIDS('Body%d',#%d,(%s))"
                                % (bi + 1, shell, ",".join("#%d" % x for x in vs))))
        else:
            solids.append(w.add("MANIFOLD_SOLID_BREP('Body%d',#%d)" % (bi + 1, shell)))
    rep = w.add("ADVANCED_BREP_SHAPE_REPRESENTATION('',(#%d,%s),#%d)"
                % (ax, ",".join("#%d" % s for s in solids), ctx))
    w.add("SHAPE_DEFINITION_REPRESENTATION(#%d,#%d)" % (pds, rep))
    w.close()
    return w.n


def _write_shell(w, P, faces, done, total, progress):
    vmap = {}     # vertex index -> VERTEX_POINT id
    pmap = {}     # vertex index -> CARTESIAN_POINT id
    emap = {}     # (a,b) directed as stored -> (EDGE_CURVE id, DIRECTION id)
    add = w.add

    def pt(v):
        i = pmap.get(v)
        if i is None:
            x, y, z = P[v]
            i = add("CARTESIAN_POINT('',(%s,%s,%s))" % (_fr9(x), _fr9(y), _fr9(z)))
            pmap[v] = i
        return i

    def vx(v):
        i = vmap.get(v)
        if i is None:
            i = add("VERTEX_POINT('',#%d)" % pt(v))
            vmap[v] = i
        return i

    arcs = getattr(w, "arcs", None) or {}

    def dirn(d):
        d = d / np.linalg.norm(d)
        return add("DIRECTION('',(%s,%s,%s))" % (_fr(d[0]), _fr(d[1]), _fr(d[2])))

    def cpt(x):
        return add("CARTESIAN_POINT('',(%s,%s,%s))" % (_fr9(x[0]), _fr9(x[1]), _fr9(x[2])))

    def edge(a, b):
        """Returns (EDGE_CURVE id, forward?, DIRECTION id or None)."""
        st = emap.get((b, a))
        if st:                                  # second use: reversed
            e = st.pop()
            if not st:
                del emap[(b, a)]
            return e[0], False, e[1]
        geo = arcs.get((a, b))
        rev = False
        if geo is None:
            geo = arcs.get((b, a))
            rev = geo is not None
        if geo is not None:                     # circular / elliptic arc
            a2 = add("AXIS2_PLACEMENT_3D('',#%d,#%d,#%d)" % (cpt(geo["c"]), dirn(geo["ax"]),
                                                             dirn(geo["ref"])))
            if geo["kind"] == "circle":
                ci = add("CIRCLE('',#%d,%s)" % (a2, _fr(geo["r1"])))
            else:
                ci = add("ELLIPSE('',#%d,%s,%s)" % (a2, _fr(geo["r1"]), _fr(geo["r2"])))
            ec = add("EDGE_CURVE('',#%d,#%d,#%d,%s)" % (vx(a), vx(b), ci, ".F." if rev else ".T."))
            emap.setdefault((a, b), []).append((ec, None))
            return ec, True, None
        d = P[b] - P[a]
        di = dirn(d)
        ve = add("VECTOR('',#%d,1.)" % di)
        ln = add("LINE('',#%d,#%d)" % (pt(a), ve))
        ec = add("EDGE_CURVE('',#%d,#%d,#%d,.T.)" % (vx(a), vx(b), ln))
        emap.setdefault((a, b), []).append((ec, di))
        return ec, True, di

    face_ids = []
    for fc in faces:
        n, loops = fc[0], fc[1]
        surf = fc[2] if len(fc) > 2 else None
        bound_ids = []
        ref_dir = None
        for li, lp in enumerate(loops):
            oes = []
            L = len(lp)
            for i in range(L):
                a, b = lp[i], lp[(i + 1) % L]
                ec, fwd, di = edge(a, b)
                if ref_dir is None and di is not None:
                    ref_dir = di
                oes.append(add("ORIENTED_EDGE('',*,*,#%d,%s)" % (ec, ".T." if fwd else ".F.")))
            el = add("EDGE_LOOP('',(%s))" % ",".join("#%d" % x for x in oes))
            outer = li == 0 and surf is None
            bound_ids.append(add("%s('',#%d,.T.)" % ("FACE_OUTER_BOUND" if outer else "FACE_BOUND", el)))
        if surf is not None:                    # exact cylinder / cone / sphere
            t = surf["type"]
            ax = np.array([0, 0, 1.0]) if t == "sph" else surf["a"] / np.linalg.norm(surf["a"])
            ref = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
            if t == "cyl":
                loc = surf["c"]
            elif t == "cone":
                loc = surf["A"] + surf["h0"] * ax
            else:
                loc = surf["c"]
            a2 = add("AXIS2_PLACEMENT_3D('',#%d,#%d,#%d)" % (cpt(loc), dirn(ax), dirn(ref)))
            if t == "cyl":
                sf = add("CYLINDRICAL_SURFACE('',#%d,%s)" % (a2, _fr(surf["r"])))
            elif t == "cone":
                sf = add("CONICAL_SURFACE('',#%d,%s,%s)" % (
                    a2, _fr(surf["h0"] * np.tan(surf["al"])), _fr(surf["al"])))
            else:
                sf = add("SPHERICAL_SURFACE('',#%d,%s)" % (a2, _fr(surf["R"])))
            face_ids.append(add("ADVANCED_FACE('',(%s),#%d,%s)"
                                % (",".join("#%d" % x for x in bound_ids), sf,
                                   ".T." if surf["sense"] > 0 else ".F.")))
        else:
            n = n / np.linalg.norm(n)
            nd = dirn(n)
            if ref_dir is None:                 # face bounded by arcs only
                lp = loops[0]
                d = P[lp[1]] - P[lp[0]]
                d = d - (d @ n) * n
                ref_dir = dirn(d)
            a2 = add("AXIS2_PLACEMENT_3D('',#%d,#%d,#%d)" % (pt(loops[0][0]), nd, ref_dir))
            pl = add("PLANE('',#%d)" % a2)
            face_ids.append(add("ADVANCED_FACE('',(%s),#%d,.T.)"
                                % (",".join("#%d" % x for x in bound_ids), pl)))
        done[0] += 1
        if progress and done[0] % 20000 == 0:
            progress(done[0], total)
    if emap:
        raise MeshError("internal: %d edge(s) used only once - shell not closed" % len(emap))
    # wrap the face list (STEP lines can be long; keep them reasonable)
    chunks = []
    for i in range(0, len(face_ids), 12):
        chunks.append(",".join("#%d" % x for x in face_ids[i:i + 12]))
    return add("CLOSED_SHELL('',(%s))" % ",\n".join(chunks))


def plane_ref_ok(P, faces):
    return True


# ----------------------------------------------------------------------
# Body assembly: components -> faces (+ voids)
# ----------------------------------------------------------------------
def split_shared_vertices(P, F):
    """Bodies that touch at a point or along an edge share vertices; give
    every body its own copies so each one is written as its own closed
    shell. Returns (P, F, number_of_vertices_duplicated)."""
    if not len(F):
        return P, F, 0
    comp = Topo(P, F).face_components()
    key = np.repeat(comp, 3).astype(np.int64) * np.int64(len(P)) + F.ravel()
    uk, inv = np.unique(key, return_inverse=True)
    n_split = len(uk) - len(np.unique(F))
    if n_split == 0:
        return P, F, 0
    return P[uk % np.int64(len(P))], inv.reshape(-1, 3).astype(np.int64), int(n_split)


def make_bodies(P, F, merge=True, log=print, faces_all=None):
    if not len(F):
        raise MeshError("no closed volume left in this file - nothing to convert")
    T = Topo(P, F)
    if T.n_boundary:
        raise MeshError("mesh still has %d open edge(s)" % T.n_boundary)
    comp = T.face_components()
    nc = int(comp.max()) + 1
    depth = nesting_depth(P, F, comp, nc)
    if faces_all is None:
        dtol = model_eps(P) if merge else -1.0
        region = planar_regions(P, F, T, dtol) if merge else np.arange(len(F))
        faces_all = build_faces(P, F, T, region, max(dtol, 0.0))
    # map face list back to components: every face's first vertex belongs to one component
    vcomp = np.full(len(P), -1, dtype=np.int64)
    vcomp[F.ravel()] = np.repeat(comp, 3)
    per = [[] for _ in range(nc)]
    for fc in faces_all:
        per[int(vcomp[fc[1][0][0]])].append(fc)
    # voids = inward-facing bodies (set by orient()); each is attached to the
    # smallest outward body that really encloses it
    vols = comp_signed_volumes(P, F, comp, nc)
    order, starts = comp_index(comp, nc)
    bmin, bmax = comp_bboxes(P, F, order, starts)
    rng = np.random.default_rng(12345)
    ray = rng.normal(size=3)
    ray /= np.linalg.norm(ray)
    is_void = (vols < 0) & (depth > 0)
    bodies = []
    idx_of = {}
    for c in range(nc):
        if not is_void[c]:
            idx_of[c] = len(bodies)
            bodies.append(dict(faces=per[c], voids=[], comp=c))
    pos = np.array(sorted(idx_of), dtype=np.int64)
    for c in np.nonzero(is_void)[0]:
        cand = pos[(bmin[pos] <= bmin[c]).all(1) & (bmax[pos] >= bmax[c]).all(1)]
        cand = cand[np.argsort(np.abs(vols[cand]))]
        probe = P[F[order[starts[c]], 0]]
        best = None
        for b in cand:
            if _point_inside(P, F[order[starts[b]:starts[b + 1]]], probe, ray):
                best = b
                break
        # void faces must be written as a normal (outward) shell: flip loops
        flipped = [_flip_face(fc) for fc in per[c]]
        if best is None:
            bodies.append(dict(faces=per[c], voids=[], comp=c))
        else:
            bodies[idx_of[int(best)]]["voids"].append(flipped)
    return bodies, len(F), len(faces_all)


def _flip_face(fc):
    n, loops = fc[0], [lp[::-1] for lp in fc[1]]
    if len(fc) > 2 and fc[2] is not None:
        s = dict(fc[2])
        s["sense"] = -s["sense"]
        return (-n, loops, s)
    return (-n, loops)


# ----------------------------------------------------------------------
# Verification of a written STEP file (independent re-parse)
# ----------------------------------------------------------------------
def verify_step(path, analytic=False):
    """Re-reads the STEP file written by write_step and checks topology
    and geometry from the file alone. Returns dict. analytic=True: the
    file has curved faces - topology / holes are checked, the volume is
    not (the CAD kernel measures it)."""
    import re
    ent = re.compile(r"#(\d+)=([A-Z_0-9]+)\((.*)\);$")
    pts, vtx, edges, oe, loops, bounds, faces, shells, solids, voids = {}, {}, {}, {}, {}, {}, {}, {}, [], {}
    with open(path, "r", encoding="ascii") as f:
        head = f.read(12)
        if head != "ISO-10303-21":
            raise MeshError("not a STEP file")
        f.seek(0)
        buf = ""
        for line in f:
            buf += line.rstrip("\n")
            if not buf.endswith(";"):
                continue
            mm = ent.match(buf)
            buf = ""
            if not mm:
                continue
            i, typ, args = int(mm.group(1)), mm.group(2), mm.group(3)
            if typ == "CARTESIAN_POINT":
                c = args[args.index("(", 1) + 1:args.rindex(")")]
                pts[i] = tuple(float(x) for x in c.split(","))
            elif typ == "VERTEX_POINT":
                vtx[i] = int(args.split("#")[1])
            elif typ == "EDGE_CURVE":
                r = [int(x) for x in re.findall(r"#(\d+)", args)]
                edges[i] = (r[0], r[1])
            elif typ == "ORIENTED_EDGE":
                r = int(re.findall(r"#(\d+)", args)[0])
                oe[i] = (r, args.endswith(".T."))
            elif typ == "EDGE_LOOP":
                loops[i] = [int(x) for x in re.findall(r"#(\d+)", args)]
            elif typ in ("FACE_OUTER_BOUND", "FACE_BOUND"):
                bounds[i] = (int(re.findall(r"#(\d+)", args)[0]), args.endswith(".T."))
            elif typ == "ADVANCED_FACE":
                r = [int(x) for x in re.findall(r"#(\d+)", args)]
                faces[i] = (r[:-1], args.endswith(".T."))
            elif typ == "CLOSED_SHELL":
                shells[i] = [int(x) for x in re.findall(r"#(\d+)", args)]
            elif typ == "MANIFOLD_SOLID_BREP":
                solids.append((int(re.findall(r"#(\d+)", args)[0]), []))
            elif typ == "ORIENTED_CLOSED_SHELL":
                voids[i] = int(re.findall(r"#(\d+)", args)[0])
            elif typ == "BREP_WITH_VOIDS":
                r = [int(x) for x in re.findall(r"#(\d+)", args)]
                solids.append((r[0], [voids[x] for x in r[1:]]))
    res = dict(solids=len(solids), problems=[], bodies=[])
    for outer, vs in solids:
        vol_total = 0.0
        genus = None
        for k, sh in enumerate([outer] + vs):
            use = {}
            V, E, Fn, Ln = set(), set(), 0, 0
            vol = 0.0
            for fid in shells[sh]:
                bl, sense = faces[fid]
                Fn += 1
                vec = np.zeros(3)
                for bid in bl:
                    lid, bs = bounds[bid]
                    Ln += 1
                    seq = []
                    for o in loops[lid]:
                        e, fw = oe[o]
                        a, b = edges[e]
                        if not fw:
                            a, b = b, a
                        seq.append((a, b))
                        use[e] = use.get(e, 0) + (1 if fw else -1) * 1j + 1
                        E.add(e)
                    for (a, b), (c, d) in zip(seq, seq[1:] + seq[:1]):
                        if b != c:
                            res["problems"].append("open loop in face #%d" % fid)
                    q = np.array([pts[vtx[a]] for a, b in seq])
                    for a, b in seq:
                        V.add(a)
                    vec += np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
                if np.linalg.norm(vec) == 0 and not analytic:
                    res["problems"].append("zero-area face #%d" % fid)
                vol += np.dot(q[0], vec) / 6.0
            bad = [e for e, u in use.items() if u != 2]
            if bad:
                res["problems"].append("%d edge(s) not used exactly twice in opposite directions"
                                       % len(bad))
            chi = len(V) - len(E) + Fn - (Ln - Fn)
            if k == 0:
                genus = (2 - chi) // 2
                vol_total += vol
            else:
                vol_total -= vol
        res["bodies"].append(dict(volume=vol_total, genus=genus, faces=sum(
            len(shells[s]) for s in [outer] + vs)))
    res["volume"] = sum(b["volume"] for b in res["bodies"])
    res["faces"] = sum(b["faces"] for b in res["bodies"])
    return res
