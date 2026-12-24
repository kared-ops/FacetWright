# ======================================================================
# texture - surface texture generator (rough stone / blocky / checkerboard
# / pyramids / stripes) for any closed mesh. Pure numpy, no SciPy and no
# PyMeshLab: remeshing uses this module's edge splitting plus FreeCAD's own
# mesh tools (decimate, edge swaps) in a separate kernel process.
#
# Based on Karel Dada's rough_surface.py and even_surface.py: the same
# parameters and the same patterns, with the parts that needed PyMeshLab /
# SciPy rebuilt here (vectorised).
#
# Pipeline (see texture_worker.py):
#   1. mesh in (STL / OBJ / STEP tessellated by the CAD kernel)
#   2. remesh to an even edge length ("cell"): coarsen very dense meshes,
#      split long edges, swap edges of thin triangles, relax flat areas
#   3. pattern -> height per vertex (and optional sideways jitter)
#   4. move every vertex along its normal; low-poly pyramids are built
#      directly as flat facets (few STEP faces)
#   5. the result goes through the normal STL -> STEP conversion (repair,
#      solid, checks)
# ======================================================================
import math

import numpy as np

PATTERNS = {   # key: (label, family)
    "noise": ("Rough stone (smooth noise)", "rough"),
    "blocky": ("Blocky stone (low-poly facets)", "rough"),
    "checker": ("Checkerboard (low / high cells)", "rough"),
    "pyramid-lowpoly": ("Pyramids, low-poly (light STEP)", "even"),
    "pyramid": ("Pyramids, smooth", "even"),
    "stripes": ("Stripes (parallel grooves)", "even"),
    "bricks": ("Brick wall (raised bricks, mortar joints)", "even"),
}


# ----------------------------------------------------------------------
# Mesh helpers
# ----------------------------------------------------------------------
def unique_edges(F):
    """(edges (m,2) sorted, inverse (3*nf,)) - face f, side k -> edge inverse[3f+k]
    sides: 0 = v0v1, 1 = v1v2, 2 = v2v0."""
    E = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
    E = np.sort(E, axis=1)
    key = E[:, 0].astype(np.int64) * (int(E.max()) + 1 if len(E) else 1) + E[:, 1]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return E[first], inv.reshape(-1)


def components(n, a, b):
    """Connected labels (smallest index of each group) for the undirected
    pairs (a[i], b[i]) - vectorised label propagation with pointer jumping."""
    lab = np.arange(n)
    if not len(a):
        return lab
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    while True:
        ra, rb = lab[a], lab[b]
        d = ra != rb
        if not d.any():
            return lab
        a, b, ra, rb = a[d], b[d], ra[d], rb[d]   # pairs already joined are done for good
        lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
        np.minimum.at(lab, hi, lo)        # hook the larger root under the smaller one
        while True:                       # pointer jumping: everyone points at its root
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl


def drop_degenerate(F):
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    return F[ok]


def weld(P, F, tol):
    key = np.round(P / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return P[first], drop_degenerate(inv.reshape(-1)[F])


def weld_seams(P, F, tol):
    """Joins points of OPEN edges that lie within `tol` of each other (CAD
    exports often store a seam twice). Points of closed areas are never
    touched - dense meshes have edges far shorter than tol."""
    P, F = weld(P, F, 1e-9 * max(1.0, float(np.abs(P).max())))   # exact duplicates
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, inv, cnt = np.unique(E[:, 0] * len(P) + E[:, 1], return_inverse=True, return_counts=True)
    open_e = E[cnt[inv] == 1]
    if not len(open_e):
        return P, F, 0
    bv = np.unique(open_e)
    key = np.round(P[bv] / tol).astype(np.int64)
    _, first, ginv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    target = np.arange(len(P))
    target[bv] = bv[first[ginv.reshape(-1)]]
    n = int((target[bv] != bv).sum())
    return P, drop_degenerate(target[F]), n


def collapse_short_edges(P, F, min_len, keep=None):
    """Merges points joined by an EXISTING edge shorter than min_len (never
    by mere closeness - two sides of a thin wall can never be glued).
    Points marked in `keep` are never merged."""
    E, _ = unique_edges(F)
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    short = L < min_len
    if keep is not None:
        short &= ~keep[E[:, 0]] & ~keep[E[:, 1]]
    s = E[short]
    if not len(s):
        return P, F, 0
    lab = components(len(P), s[:, 0], s[:, 1])
    roots, inv = np.unique(lab, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    Pn = np.zeros((len(roots), 3))
    np.add.at(Pn, inv, P)
    Pn /= cnt[:, None]
    return Pn, drop_degenerate(inv[F]), len(s)


def face_normals(P, F, unit=True):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if unit:
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    return n


def vertex_normals(P, F):
    fn = face_normals(P, F, unit=False)          # area weighted
    acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(acc, F[:, k], fn)
    ln = np.linalg.norm(acc, axis=1)
    ln[ln < 1e-12] = 1.0
    return acc / ln[:, None]


def min_adjacent_edge(P, F):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    lab, lbc, lca = (np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1),
                     np.linalg.norm(c - a, axis=1))
    m = np.full(len(P), np.inf)
    np.minimum.at(m, F[:, 0], np.minimum(lab, lca))
    np.minimum.at(m, F[:, 1], np.minimum(lab, lbc))
    np.minimum.at(m, F[:, 2], np.minimum(lbc, lca))
    return m


def surface_area(P, F):
    return float(np.linalg.norm(face_normals(P, F, unit=False), axis=1).sum() / 2)


# ----------------------------------------------------------------------
# Remeshing (even edge length)
# ----------------------------------------------------------------------
def split_long_edges(P, F, L, max_tris=4_000_000, max_passes=14):
    """Splits every edge longer than L at its middle (both neighbours of an
    edge always agree - no cracks) until all edges are <= L."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    for _ in range(max_passes):
        E, inv = unique_edges(F)
        long_e = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) > L
        if not long_e.any() or len(F) + 3 * int(long_e.sum()) > max_tris:
            break
        mid_id = np.full(len(E), -1, dtype=np.int64)
        mid_id[long_e] = len(P) + np.arange(int(long_e.sum()))
        P = np.vstack([P, 0.5 * (P[E[long_e, 0]] + P[E[long_e, 1]])])
        S = long_e[inv].reshape(-1, 3)            # which side of each face is split
        M = mid_id[inv].reshape(-1, 3)
        cnt = S.sum(1)
        out = [F[cnt == 0]]
        # rotate each face so its pattern is canonical
        rows = np.arange(len(F))

        def rot(sel, r):
            idx = (np.arange(3)[None, :] + r[:, None]) % 3
            rr = rows[sel][:, None]
            return F[rr, idx], M[rr, idx]
        sel = cnt == 1                            # split side -> side 0 (a-b)
        if sel.any():
            r = np.argmax(S[sel], axis=1)
            V, Mm = rot(sel, r)
            a, b, c, m = V[:, 0], V[:, 1], V[:, 2], Mm[:, 0]
            out += [np.stack([a, m, c], 1), np.stack([m, b, c], 1)]
        sel = cnt == 2                            # unsplit side -> side 2 (c-a)
        if sel.any():
            r = (np.argmin(S[sel], axis=1) + 1) % 3
            V, Mm = rot(sel, r)
            a, b, c, m0, m1 = V[:, 0], V[:, 1], V[:, 2], Mm[:, 0], Mm[:, 1]
            out.append(np.stack([m0, b, m1], 1))
            d1 = np.linalg.norm(P[a] - P[m1], axis=1)      # shorter diagonal of quad a,m0,m1,c
            d2 = np.linalg.norm(P[m0] - P[c], axis=1)
            u = d1 <= d2
            out += [np.stack([a, m0, m1], 1)[u], np.stack([a, m1, c], 1)[u],
                    np.stack([a, m0, c], 1)[~u], np.stack([m0, m1, c], 1)[~u]]
        sel = cnt == 3
        if sel.any():
            v0, v1, v2 = F[sel, 0], F[sel, 1], F[sel, 2]
            m0, m1, m2 = M[sel, 0], M[sel, 1], M[sel, 2]
            out += [np.stack([v0, m0, m2], 1), np.stack([v1, m1, m0], 1),
                    np.stack([v2, m2, m1], 1), np.stack([m0, m1, m2], 1)]
        F = np.concatenate(out)
    return P, F


def _csr(keys, n):
    """Grouping helper: order of `keys` sorted, start and count per key 0..n-1."""
    order = np.argsort(keys, kind="stable")
    cnt = np.bincount(keys, minlength=n)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return order, start, cnt


def _gather(order, start, cnt, items):
    """For each item i: all positions of its group -> (owner index, position)."""
    c = cnt[items]
    tot = int(c.sum())
    own = np.repeat(np.arange(len(items)), c)
    off = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
    return own, order[np.repeat(start[items], c) + off]


def _faces_of(F, verts, n):
    """Faces around each vertex of `verts` (no sorting of the whole mesh):
    (owner index into verts, face index, corner 0-2)."""
    mark = np.full(n, -1, dtype=np.int64)
    mark[verts] = np.arange(len(verts))
    mF = mark[F]
    r, k = np.nonzero(mF >= 0)
    return mF[r, k], r, k


def _collapse_check(P, F, fn, a, b, tol, longest):
    """Position for collapsing each edge (a, b): 0 = middle, 1 = a, 2 = b,
    -1 = not allowed (link condition fails, leaves the shape by more than
    tol, flips a face, or makes a new edge longer than `longest` / than the
    edge it replaces). The edges' neighbourhoods must not overlap."""
    n = len(P)
    m = len(a)
    oa, fa, _ = _faces_of(F, a, n)
    ob, fb, _ = _faces_of(F, b, n)
    # link condition: a and b share exactly two neighbours
    na = np.unique(oa[:, None] * n + F[fa]).astype(np.int64)
    nbk = np.unique(ob[:, None] * n + F[fb]).astype(np.int64)
    com = np.intersect1d(na, nbk, assume_unique=True)
    own_c = com // n
    vv = com % n
    real = (vv != a[own_c]) & (vv != b[own_c])
    link_ok = np.bincount(own_c[real], minlength=m) == 2
    own = np.concatenate([oa, ob])
    fac = np.concatenate([fa, fb])
    end = np.concatenate([a[oa], b[ob]])
    Ff = F[fac]
    both = (Ff == a[own][:, None]).any(1) & (Ff == b[own][:, None]).any(1)
    q0 = P[Ff[:, 0]]
    nf = fn[fac]
    choice = np.full(m, -1)
    st = ~both
    Fs, ends, owns, nfs = Ff[st], end[st], own[st], nf[st]
    mk = Fs == ends[:, None]
    Tb = P[Fs]
    pe = P[ends]
    # reference direction: the face's own normal - for (near) zero-area slivers,
    # whose normal means nothing, the area-weighted normal of the whole fan
    na_ = np.cross(Tb[:, 1] - Tb[:, 0], Tb[:, 2] - Tb[:, 0])
    ar = np.sqrt((na_ * na_).sum(1))
    fan = np.zeros((m, 3))
    np.add.at(fan, owns, na_)
    fan /= np.maximum(np.linalg.norm(fan, axis=1, keepdims=True), 1e-300)
    e2 = np.maximum.reduce([((Tb[:, 1] - Tb[:, 0]) ** 2).sum(1), ((Tb[:, 2] - Tb[:, 1]) ** 2).sum(1),
                            ((Tb[:, 0] - Tb[:, 2]) ** 2).sum(1)])
    thin = ar < 0.02 * e2                       # height < ~2 % of the longest side
    ref = np.where(thin[:, None], fan[owns], nfs)
    lim = np.where(thin, 0.0, 0.5)              # slivers: only "not turned over"
    for kk, x in enumerate((0.5 * (P[a] + P[b]), P[a], P[b])):
        und = (choice < 0) & link_ok
        if not und.any():
            break
        bad = np.zeros(m, dtype=bool)
        dev = np.abs(((x[own] - q0) * nf).sum(1))
        bad[own[dev > tol]] = True
        xo = x[owns]
        T = Tb.copy()
        T[mk] = xo
        nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.sqrt((nn * nn).sum(1))
        flip = (ln < 1e-14) | ((nn * ref).sum(1) < lim * np.maximum(ln, 1e-300))
        bad[owns[flip]] = True
        for jj in range(3):
            v = Tb[:, jj]
            dn = v - xo
            do = v - pe
            newl = (dn * dn).sum(1)
            oldl = np.maximum(longest * longest, 1.21 * (do * do).sum(1))   # long sides may grow 10 %
            bad[owns[~mk[:, jj] & (newl > oldl * (1 + 1e-9))]] = True
        choice[und & ~bad] = kk
    return choice


def collapse_fast(P, F, short, longest, tol, frozen=None, max_passes=80, target_faces=0, log=None,
                  max_valence=14, return_used=False, face_lab=None):
    """Removes edges shorter than `short` - the same safety rules as
    collapse_edges (manifold edge, link condition: a thin wall is never glued
    and no hole closes; the merged point stays within `tol` of the planes of
    all faces around both ends; no face flips; no new edge longer than
    `longest` unless it replaces an even longer one), but many edges per pass
    (vectorised): the shortest edges of their neighbourhoods are picked so
    that no two collapses touch the same faces, then checked and done
    together. Points where very many thin triangles meet wait until their
    neighbours merged. For closed, consistently oriented meshes.
    Fast on dense CAD exports with millions of long thin triangles.
    Returns (P, F, number of collapses) [+ used points] [+ face_lab: a value
    per triangle, kept for the triangles that remain]."""
    P = np.array(P, dtype=np.float64)
    F = np.array(F, dtype=np.int64)
    if face_lab is not None:
        face_lab = np.asarray(face_lab).copy()
    n = len(P)
    fz = np.zeros(n, dtype=bool) if frozen is None else np.asarray(frozen, dtype=bool).copy()
    total = 0
    s2 = short * short
    for it in range(max_passes):
        if target_faces and len(F) <= target_faces:
            break
        # closed oriented mesh: every edge is two half-edges u->v, v->u; keep u < v
        U = F.ravel()
        V = F[:, [1, 2, 0]].ravel()
        one = U < V
        E = np.stack([U[one], V[one]], 1)
        deg = np.bincount(U, minlength=n)
        L2 = ((P[E[:, 0]] - P[E[:, 1]]) ** 2).sum(1)
        cand = (L2 < s2) & ~fz[E[:, 0]] & ~fz[E[:, 1]]
        crowded = cand & ((deg[E[:, 0]] > max_valence) | (deg[E[:, 1]] > max_valence))
        if (cand & ~crowded).sum() > 0.02 * cand.sum():
            cand &= ~crowded                  # crowded points: after their neighbours
        ci = np.nonzero(cand)[0]
        if not len(ci):
            break
        a, b = E[ci, 0], E[ci, 1]
        pr = L2[ci] * (1 + 1e-9 * (np.arange(len(ci)) % 997))      # shortest first, ties broken
        blocked = np.zeros(n, dtype=bool)
        take = np.zeros(len(ci), dtype=bool)
        for _ in range(8):
            live = ~take & ~blocked[a] & ~blocked[b]
            if not live.any():
                break
            mv = np.full(n, np.inf)
            np.minimum.at(mv, a[live], pr[live])
            np.minimum.at(mv, b[live], pr[live])
            m1 = mv.copy()
            np.minimum.at(m1, E[:, 0], mv[E[:, 1]])
            np.minimum.at(m1, E[:, 1], mv[E[:, 0]])
            new = live & (pr <= m1[a]) & (pr <= m1[b])
            if not new.any():
                break
            take |= new
            blk = np.zeros(n, dtype=bool)
            blk[a[new]] = True
            blk[b[new]] = True
            nb = blk.copy()
            nb[E[blk[E[:, 0]], 1]] = True
            nb[E[blk[E[:, 1]], 0]] = True
            blocked |= nb
        a, b = a[take], b[take]
        fn = face_normals(P, F)
        choice = _collapse_check(P, F, fn, a, b, tol, longest)
        ok = choice >= 0
        a, b, choice = a[ok], b[ok], choice[ok]
        if not len(a):
            break
        X = np.where((choice == 0)[:, None], 0.5 * (P[a] + P[b]), np.where((choice == 1)[:, None], P[a], P[b]))
        P[b] = X
        fz[b] |= fz[a]
        mp = np.arange(n)
        mp[a] = b
        F = mp[F]
        keepf = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[keepf]
        if face_lab is not None:
            face_lab = face_lab[keepf]
        total += len(a)
        if log:
            log("      collapse pass %d: %d removed, %d triangles" % (it + 1, len(a), len(F)))
        if len(a) < 0.0005 * len(F) and it > 3:
            break
    used, inv = np.unique(F, return_inverse=True)
    out = (P[used], inv.reshape(-1, 3), total) + ((used,) if return_used else ())
    return out + ((face_lab,) if face_lab is not None else ())


WORKERS = 1                 # processes for the big collapse jobs (set by the worker process)


def _collapse_part(args):
    P, F, short, longest, tol, frozen, max_passes, target = args
    return collapse_fast(P, F, short, longest, tol, frozen=frozen, max_passes=max_passes,
                         target_faces=target, return_used=True)


def collapse_parallel(P, F, short, longest, tol, frozen=None, max_passes=80, target_faces=0, log=None,
                      workers=None, return_used=False):
    """collapse_fast on several processor cores: the mesh is cut into slabs
    along its longest side, the points on the cuts stay fixed, every slab is
    coarsened in its own process; then one more (fast) run over the whole
    part removes what is left along the cuts. Same rules, same result
    quality - only faster on big meshes."""
    workers = WORKERS if workers is None else workers
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if workers <= 1 or len(F) < 300_000:
        return collapse_fast(P, F, short, longest, tol, frozen=frozen, max_passes=max_passes,
                             target_faces=target_faces, log=log, return_used=return_used)
    import concurrent.futures
    import multiprocessing
    k = int(min(workers, max(2, len(F) // 150_000)))
    n = len(P)
    ax = int(np.argmax(np.ptp(P, axis=0)))
    c = P[F, ax].mean(1)
    cuts = np.quantile(c, np.linspace(0, 1, k + 1)[1:-1])
    slab = np.searchsorted(cuts, c)
    lo = np.full(n, k)
    hi = np.full(n, -1)
    for j in range(3):
        np.minimum.at(lo, F[:, j], slab)
        np.maximum.at(hi, F[:, j], slab)
    fz = lo != hi                                    # on a cut: stays
    if frozen is not None:
        fz |= np.asarray(frozen, dtype=bool)
    jobs, verts = [], []
    tgt = int(target_faces / k) if target_faces else 0
    for i in range(k):
        Fi = F[slab == i]
        Vi, Fl = np.unique(Fi, return_inverse=True)
        verts.append(Vi)
        jobs.append((P[Vi], Fl.reshape(-1, 3), short, longest, tol, fz[Vi], max_passes, tgt))
    Pg = P.copy()
    parts = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=k, mp_context=ctx) as ex:
        for Vi, (Po, Fo, nc, used) in zip(verts, ex.map(_collapse_part, jobs)):
            g = Vi[used]
            Pg[g] = Po
            parts.append(g[Fo])
    Fg = np.concatenate(parts)
    used, inv = np.unique(Fg, return_inverse=True)
    P2, F2 = Pg[used], inv.reshape(-1, 3)
    if log:
        log("      %d cores: %d -> %d triangles" % (k, len(F), len(F2)))
    fr2 = None if frozen is None else np.asarray(frozen, dtype=bool)[used]
    P2, F2, nc2, used2 = collapse_fast(P2, F2, short, longest, tol, frozen=fr2, max_passes=max_passes,
                                       target_faces=target_faces, log=log, return_used=True)
    if return_used:
        return P2, F2, len(F) - len(F2), used[used2]
    return P2, F2, len(F) - len(F2)


def collapse_edges(P, F, short, longest, tol, max_rounds=6, frozen=None):
    """Removes edges shorter than `short` one at a time, safely:
      * the edge must have exactly two faces and pass the link condition
        (the two ends share exactly the two opposite points) - so the two
        sides of a thin wall can never be glued and no hole can close
      * the merged point goes to the middle, or to one end, whichever keeps
        it within `tol` of the planes of ALL faces around both ends (edges,
        corners and curved areas keep their shape) and flips no face
      * no new edge longer than `longest`.
    Returns (P, F, number of collapses)."""
    P = np.array(P, dtype=np.float64)
    F = np.array(F, dtype=np.int64)
    nv = len(P)
    alive = np.ones(len(F), dtype=bool)
    vf = [[] for _ in range(nv)]
    for fi, (a, b, c) in enumerate(F.tolist()):
        vf[a].append(fi)
        vf[b].append(fi)
        vf[c].append(fi)
    vf = [set(x) for x in vf]
    Fl = F.tolist()
    Pl = P.tolist()
    total = 0
    s2, l2, tol = short * short, longest * longest, float(tol)

    def sub(u, v):
        return (u[0] - v[0], u[1] - v[1], u[2] - v[2])

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def fnorm(t):
        n = cross(sub(t[1], t[0]), sub(t[2], t[0]))
        ln = dot(n, n) ** 0.5
        return (n[0] / ln, n[1] / ln, n[2] / ln) if ln > 1e-300 else None

    for _ in range(max_rounds):
        E, _i = unique_edges(F[alive])
        Pa = np.array(Pl)
        L = ((Pa[E[:, 0]] - Pa[E[:, 1]]) ** 2).sum(1)
        sel = L < s2
        if frozen is not None:              # protected points never move
            sel &= ~frozen[E[:, 0]] & ~frozen[E[:, 1]]
        cand = E[sel][np.argsort(L[sel])].tolist()
        done = 0
        dead = set()
        for a, b in cand:
            if a in dead or b in dead:
                continue
            common = vf[a] & vf[b]
            if len(common) != 2:
                continue
            ring_a = {v for f in vf[a] for v in Fl[f]} - {a}
            ring_b = {v for f in vf[b] for v in Fl[f]} - {b}
            opp = {v for f in common for v in Fl[f]} - {a, b}
            if (ring_a & ring_b) != opp or len(opp) != 2:
                continue
            around = vf[a] | vf[b]
            keep = around - common
            planes = []
            for f in around:
                t = [Pl[v] for v in Fl[f]]
                n = fnorm(t)
                if n is not None:
                    planes.append((n, t[0]))
            pa, pb = Pl[a], Pl[b]
            ok_x = None
            for x in (((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2), pa, pb):
                if any(abs(dot(sub(x, q), n)) > tol for n, q in planes):
                    continue
                good = True
                for f in keep:
                    t = [x if v in (a, b) else Pl[v] for v in Fl[f]]
                    n_old = fnorm([Pl[v] for v in Fl[f]])
                    n_new = fnorm(t)
                    if n_new is None or (n_old is not None and dot(n_old, n_new) < 0.5):
                        good = False
                        break
                    for v in Fl[f]:
                        if v not in (a, b):
                            d = sub(Pl[v], x)
                            if dot(d, d) > l2:
                                good = False
                                break
                    if not good:
                        break
                if good:
                    ok_x = x
                    break
            if ok_x is None:
                continue
            # collapse a -> b
            Pl[b] = list(ok_x)
            for f in common:
                alive[f] = False
                for v in Fl[f]:
                    if v != a and v != b:
                        vf[v].discard(f)
            for f in vf[a] - common:
                Fl[f] = [b if v == a else v for v in Fl[f]]
                vf[b].add(f)
            vf[b] -= common
            vf[a] = set()
            dead.add(a)
            dead |= opp           # their rings changed - next round
            dead.add(b)
            done += 1
        F = np.array(Fl, dtype=np.int64)
        total += done
        if not done:
            break
    P = np.array(Pl)
    F = F[alive]
    used, inv = np.unique(F, return_inverse=True)
    return P[used], inv.reshape(-1, 3), total


def flip_edges_fast(P, F, max_angle_deg=10.0, rounds=6, face_ok=None):
    """Vectorised flip_edges (same rules): in each round every face takes
    part in at most one flip - the edge with the biggest Delaunay violation
    among the edges of its two faces wins. For closed oriented meshes.
    face_ok: only edges between two such triangles are flipped."""
    F = np.array(F, dtype=np.int64)
    cmax = math.cos(math.radians(max_angle_deg))
    nvert = len(P)
    total = 0
    un = lambda n: n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)  # noqa: E731
    for _ in range(rounds):
        U = F.ravel()
        V = F[:, [1, 2, 0]].ravel()
        key_uv = U * nvert + V
        srt = np.argsort(key_uv, kind="stable")
        ks = key_uv[srt]
        one = np.nonzero(U < V)[0]                    # half-edge a->b of face f0
        twin_key = V[one] * nvert + U[one]
        pos = np.minimum(np.searchsorted(ks, twin_key), len(ks) - 1)
        has = ks[pos] == twin_key
        h0, h1 = one[has], srt[pos[has]]
        f0, k0, f1, k1 = h0 // 3, h0 % 3, h1 // 3, h1 % 3
        a, b = F[f0, k0], F[f0, (k0 + 1) % 3]
        c0, c1 = F[f0, (k0 + 2) % 3], F[f1, (k1 + 2) % 3]
        ok = c0 != c1
        if face_ok is not None:
            ok &= face_ok[f0] & face_ok[f1]
        pa, pb, p0, p1 = P[a], P[b], P[c0], P[c1]

        def ang(p, u, v):
            x, y = u - p, v - p
            c = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-300)
            return np.arccos(np.clip(c, -1, 1))
        viol = ang(p0, pa, pb) + ang(p1, pa, pb) - math.pi
        n0u = un(np.cross(pb - pa, p0 - pa))
        n1u = un(np.cross(pa - pb, p1 - pb))
        na, nb = un(np.cross(p1 - pa, p0 - pa)), un(np.cross(p0 - pb, p1 - pb))
        ok &= (viol > 1e-6) & ((n0u * n1u).sum(1) > cmax)
        ok &= ((na * n0u).sum(1) > 0.5) & ((nb * n0u).sum(1) > 0.5)
        # the new edge c0-c1 must not exist already
        lo_, hi_ = np.minimum(c0, c1), np.maximum(c0, c1)
        nk = lo_ * nvert + hi_
        ex = np.sort(np.minimum(U, V) * nvert + np.maximum(U, V))
        pos2 = np.minimum(np.searchsorted(ex, nk), len(ex) - 1)
        ok &= ex[pos2] != nk
        cand = np.nonzero(ok)[0]
        if not len(cand):
            break
        # one flip per face: the biggest violation of the face's edges wins
        pr = viol[cand] + 1e-12 * (np.arange(len(cand)) % 991)
        best = np.full(len(F), -np.inf)
        np.maximum.at(best, f0[cand], pr)
        np.maximum.at(best, f1[cand], pr)
        win = cand[(pr >= best[f0[cand]]) & (pr >= best[f1[cand]])]
        # two winners must not create the same new edge
        _, first = np.unique(nk[win], return_index=True)
        win = win[np.sort(first)]
        if not len(win):
            break
        F[f0[win]] = np.stack([a[win], c1[win], c0[win]], 1)
        F[f1[win]] = np.stack([b[win], c0[win], c1[win]], 1)
        total += len(win)
    return F, total


def split_flip(P, F, L, max_passes=14, max_tris=6_000_000):
    """Splits edges longer than L one pass at a time, with Delaunay flips in
    between: a long thin triangle becomes a strip of small ones instead of
    a fan of new long edges (CAD exports with very long slivers)."""
    for _ in range(max_passes):
        n0 = len(F)
        P, F = split_long_edges(P, F, L, max_passes=1, max_tris=max_tris)
        if len(F) == n0:
            break
        F, _ = flip_edges_fast(P, F, max_angle_deg=20.0, rounds=4)
    return P, F


def flip_edges(P, F, max_angle_deg=10.0, rounds=6):
    """Delaunay edge flips on near-flat areas (thin triangles become round).
    A flip is done only if: the edge has exactly two consistently oriented
    faces, they are within max_angle of each other, the new edge does not
    exist yet, and both new triangles face the same way as before."""
    F = np.array(F, dtype=np.int64)
    cmax = math.cos(math.radians(max_angle_deg))
    total = 0
    for _ in range(rounds):
        E, inv = unique_edges(F)
        cnt = np.bincount(inv, minlength=len(E))
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        two = np.nonzero(cnt == 2)[0]
        i0, i1 = order[starts[two]], order[starts[two] + 1]
        f0, k0, f1, k1 = i0 // 3, i0 % 3, i1 // 3, i1 % 3
        a, b = F[f0, k0], F[f0, (k0 + 1) % 3]
        c0, c1 = F[f0, (k0 + 2) % 3], F[f1, (k1 + 2) % 3]
        ok = (F[f1, k1] == b) & (c0 != c1)
        pa, pb, p0, p1 = P[a], P[b], P[c0], P[c1]

        def ang(p, u, v):
            x, y = u - p, v - p
            c = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-300)
            return np.arccos(np.clip(c, -1, 1))
        viol = ang(p0, pa, pb) + ang(p1, pa, pb) - math.pi
        n0 = np.cross(pb - pa, p0 - pa)
        n1 = np.cross(pa - pb, p1 - pb)
        un = lambda n: n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)  # noqa: E731
        n0u, n1u = un(n0), un(n1)
        na, nb = un(np.cross(p1 - pa, p0 - pa)), un(np.cross(p0 - pb, p1 - pb))  # (a,c1,c0), (b,c0,c1)
        ok &= (viol > 1e-6) & ((n0u * n1u).sum(1) > cmax)
        ok &= ((na * n0u).sum(1) > 0.5) & ((nb * n0u).sum(1) > 0.5)
        cand = np.nonzero(ok)[0]
        if not len(cand):
            break
        cand = cand[np.argsort(-viol[cand])]
        nvert = len(P)
        edges = set((E[:, 0] * nvert + E[:, 1]).tolist())
        touched = np.zeros(len(F), dtype=bool)
        done = 0
        A, B, C0, C1, FF0, FF1 = (x.tolist() for x in (a, b, c0, c1, f0, f1))
        for j in cand.tolist():
            g0, g1 = FF0[j], FF1[j]
            if touched[g0] or touched[g1]:
                continue
            x, y = (C0[j], C1[j]) if C0[j] < C1[j] else (C1[j], C0[j])
            key = x * nvert + y
            if key in edges:
                continue
            aa, bb, cc0, cc1 = A[j], B[j], C0[j], C1[j]
            F[g0] = (aa, cc1, cc0)
            F[g1] = (bb, cc0, cc1)
            touched[g0] = touched[g1] = True
            edges.add(key)
            done += 1
        total += done
        if not done:
            break
    return F, total


def collapse_groups(F, nv, gkey, allowed, max_rounds=20, normals=None):
    """Merges points that share the same group key along existing edges,
    one edge at a time and only when the link condition holds (the result
    stays a clean manifold surface - no pinches, no back-to-back faces).
    Points whose normals differ by more than 60 deg never merge (the two
    sides of a thin wall / fin must not become one point).
    Returns (faces, owner) - owner[i] = surviving point that i merged into."""
    F = [list(f) for f in np.asarray(F, dtype=np.int64).tolist()]
    alive = [True] * len(F)
    vf = [set() for _ in range(nv)]
    for fi, (a, b, c) in enumerate(F):
        vf[a].add(fi)
        vf[b].add(fi)
        vf[c].add(fi)
    owner = list(range(nv))
    for _ in range(max_rounds):
        Fa = np.array([F[i] for i in range(len(F)) if alive[i]], dtype=np.int64)
        E, _ = unique_edges(Fa)
        sel = (gkey[E[:, 0]] == gkey[E[:, 1]]) & allowed[E[:, 0]] & allowed[E[:, 1]]
        if normals is not None:
            sel &= (normals[E[:, 0]] * normals[E[:, 1]]).sum(1) > 0.5
        cand = E[sel].tolist()
        done = 0
        touched = set()
        for a, b in cand:
            if a in touched or b in touched:
                continue
            common = vf[a] & vf[b]
            if len(common) != 2:
                continue
            ring_a = {v for f in vf[a] for v in F[f]} - {a}
            ring_b = {v for f in vf[b] for v in F[f]} - {b}
            opp = {v for f in common for v in F[f]} - {a, b}
            if (ring_a & ring_b) != opp or len(opp) != 2:
                continue
            for f in common:
                alive[f] = False
                for v in F[f]:
                    if v != a and v != b:
                        vf[v].discard(f)
            for f in vf[a] - common:
                F[f] = [b if v == a else v for v in F[f]]
                vf[b].add(f)
            vf[b] -= common
            vf[a] = set()
            owner[a] = b
            touched |= {a, b} | opp
            done += 1
        if not done:
            break
    own = np.array(owner)
    while True:                                   # follow merge chains to the survivor
        nxt = own[own]
        if np.array_equal(nxt, own):
            break
        own = nxt
    Fo = np.array([F[i] for i in range(len(F)) if alive[i]], dtype=np.int64)
    return Fo, own


def untangle(P, F, cell, rounds=30, movable=None):
    """Repairs folds left by the remesh (a triangle folded back over its
    neighbour - the two face opposite ways): the points of folded triangles
    move to the centre of their neighbours. Only on smooth areas (the part's
    edges and corners never move) and never more than half a cell per round.
    Returns (P, folds before, folds after)."""
    P0 = P
    P = P.copy()
    E, _ = unique_edges(F)
    deg = np.bincount(E.ravel(), minlength=len(P)).astype(np.float64)
    first = None
    for _ in range(rounds):
        Ee, f0, f1 = edge_faces(F)
        n = face_normals(P, F)
        fold = (n[f0] * n[f1]).sum(1) < -0.5
        if first is None:
            first = int(fold.sum())
        if not fold.any():
            return P, first, 0
        badf = np.zeros(len(F), dtype=bool)
        badf[f0[fold]] = True
        badf[f1[fold]] = True
        # a point is "smooth" if its good (unfolded) faces all point the same way
        good = ~badf
        vn = np.zeros_like(P)
        for k in range(3):
            np.add.at(vn, F[good, k], n[good])
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
        cmin = np.ones(len(P))
        for k in range(3):
            np.minimum.at(cmin, F[good, k], (n[good] * vn[F[good, k]]).sum(1))
        smooth = cmin > math.cos(math.radians(25))
        move = np.zeros(len(P), dtype=bool)
        move[F[badf].ravel()] = True
        move &= smooth
        if movable is not None:
            move &= movable
        if not move.any():
            break
        acc = np.zeros_like(P)
        np.add.at(acc, E[:, 0], P[E[:, 1]])
        np.add.at(acc, E[:, 1], P[E[:, 0]])
        d = acc / np.maximum(deg, 1)[:, None] - P
        d -= (d * vn).sum(1, keepdims=True) * vn          # slide in the surface, keep the shape
        ln = np.linalg.norm(d, axis=1, keepdims=True)
        d *= np.minimum(1.0, 0.5 * cell / np.maximum(ln, 1e-300))
        P[move] += d[move]
    Ee, f0, f1 = edge_faces(F)
    n = face_normals(P, F)
    last = int(((n[f0] * n[f1]).sum(1) < -0.5).sum())
    if last > first:                       # made it worse - keep the original
        return P0, first, first
    return P, first, last


def remesh_steps(P, F, cell, tol, log=None, rounds=3):
    """Even edge length ~cell: collapse short edges (safely), split long ones,
    flip the edges of thin triangles, relax flat areas. Very long edges
    (CAD exports: fillets as hundreds of narrow strips along the whole part)
    are refined coarse to fine - split at 8, 4, 2 cells with a collapse in
    between, so the narrow strips merge before they are cut into millions of
    tiny triangles."""
    E, _ = unique_edges(F)
    lmax = float(np.sqrt(((P[E[:, 0]] - P[E[:, 1]]) ** 2).sum(1).max())) if len(E) else 0.0
    for L in (8.0, 4.0, 2.0):
        if lmax > 1.5 * L * cell:
            P, F = split_long_edges(P, F, L * cell)
            P, F, _ = collapse_parallel(P, F, cell * 0.8, L * cell, tol, max_passes=60)
            if log:
                log("    long thin strips refined (%g mm): %d triangles" % (L * cell, len(F)))
    for r in range(rounds):
        P, F = split_long_edges(P, F, cell * 4.0 / 3.0)
        P, F, nc = collapse_parallel(P, F, cell * 0.8, cell * 4.0 / 3.0, tol, max_passes=60)
        F, nf = flip_edges_fast(P, F)
        P = relax(P, F)
        if log:
            log("    remesh round %d: %d triangles (%d short edges removed, %d flipped)"
                % (r + 1, len(F), nc, nf))
    P, nb, na = untangle(P, F, cell)
    if log and nb:
        log("    folded triangles repaired: %d -> %d" % (nb, na))
    # zero-area slivers of the input (a point exactly on the opposite side)
    # can leave two points at the same place after a split: merge them
    P, F, nz = merge_doubled_points(P, F)
    if log and nz:
        log("    %d doubled point(s) merged" % nz)
    return P, F


def merge_doubled_points(P, F, eps=1e-6, face_lab=None):
    """Edges of (almost) zero length -> the two points become one (the
    flat triangles on that edge vanish). A merge that would break the closed
    surface (an edge used by more than two triangles) is skipped.
    face_lab: a value per triangle, returned for the triangles that remain."""
    done = 0
    lab = None if face_lab is None else np.asarray(face_lab).copy()

    def nondeg(G):
        return (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])
    for _ in range(20):
        E, _ = unique_edges(F)
        z = np.nonzero(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) < eps)[0]
        if not len(z):
            break
        progress = False
        used = np.zeros(len(P), dtype=bool)
        mp = np.arange(len(P))
        for e in z:                                # one merge per point per round
            a, b = E[e]
            if used[a] or used[b]:
                continue
            used[a] = used[b] = True
            mp[b] = a
        F2 = mp[F]
        k2 = nondeg(F2)
        F2 = F2[k2]
        E2, inv2 = unique_edges(F2)
        if (np.bincount(inv2, minlength=len(E2)) == 2).all():
            done += int((mp != np.arange(len(P))).sum())
            F = F2
            if lab is not None:
                lab = lab[k2]
            progress = True
        else:                                      # try them one by one
            for e in z:
                a, b = E[e]
                m1 = np.arange(len(P)); m1[b] = a
                F3 = m1[F]
                k3 = nondeg(F3)
                F3 = F3[k3]
                E3, inv3 = unique_edges(F3)
                if (np.bincount(inv3, minlength=len(E3)) == 2).all():
                    F = F3
                    if lab is not None:
                        lab = lab[k3]
                    done += 1
                    progress = True
        if not progress:
            break
    if done:
        u, inv = np.unique(F, return_inverse=True)
        P, F = P[u], inv.reshape(-1, 3)
    if face_lab is not None:
        return P, F, done, lab
    return P, F, done

def split_where(P, F, allow, L, labs=(), max_tris=4_000_000, max_passes=14):
    """Splits (at the middle) every edge longer than L that belongs to a
    triangle with allow True - the triangle across such an edge is split
    too (no cracks), always in its own plane: the shape never changes.
    labs: arrays with a value per triangle - new triangles keep the value of
    the one they came from. Returns (P, F, allow, labs)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    allow = np.asarray(allow, dtype=bool)
    labs = [np.asarray(x) for x in labs]
    for _ in range(max_passes):
        if not allow.any():
            break
        E, inv = unique_edges(F)
        ok = np.zeros(len(E), dtype=bool)
        ok[inv.reshape(-1, 3)[allow].ravel()] = True
        long_e = ok & (np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) > L)
        nl = int(long_e.sum())
        if not nl or len(F) + 3 * nl > max_tris:
            break
        mid = np.full(len(E), -1, dtype=np.int64)
        mid[long_e] = len(P) + np.arange(nl)
        P = np.vstack([P, 0.5 * (P[E[long_e, 0]] + P[E[long_e, 1]])])
        F, par = _split_marked(F, E, long_e, mid, return_parent=True)
        allow = allow[par]
        labs = [x[par] for x in labs]
    return P, F, allow, labs


def _pairs_within(Q, C, g):
    """Candidate pairs (i, j) with |Q[i] - C[j]| possibly <= g (grid hash,
    cells g wide, neighbouring cells included) - check the exact distance."""
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
    C = np.asarray(C, dtype=np.float64).reshape(-1, 3)
    if not len(Q) or not len(C):
        e = np.zeros(0, dtype=np.int64)
        return e, e
    g = max(float(g), 1e-9)
    lo = np.minimum(Q.min(0), C.min(0)) - g
    kq = np.floor((Q - lo) / g).astype(np.int64)
    kc = np.floor((C - lo) / g).astype(np.int64)
    dims = np.maximum(kq.max(0), kc.max(0)) + 3

    def kid(k):
        return ((k[:, 0] + 1) * dims[1] + (k[:, 1] + 1)) * dims[2] + (k[:, 2] + 1)
    key = kid(kc)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    oi, oj = [], []
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for s0 in range(0, len(Q), 50000):
        idx = np.arange(s0, min(s0 + 50000, len(Q)))
        for o in offs:
            nk = kid(kq[idx] + np.array(o))
            a = np.searchsorted(ks, nk, "left")
            cnt = np.searchsorted(ks, nk, "right") - a
            if not cnt.any():
                continue
            rep = np.repeat(np.arange(len(idx)), cnt)
            j = order[np.repeat(a - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())]
            oi.append(idx[rep])
            oj.append(j)
    if not oi:
        e = np.zeros(0, dtype=np.int64)
        return e, e
    return np.concatenate(oi), np.concatenate(oj)


def _tris_near(P, F, C, R, reach):
    """bool per triangle: within R[j] + reach of some centre C[j]."""
    C = np.asarray(C, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64)
    out = np.zeros(len(F), dtype=bool)
    if not len(C):
        return out
    cap = float(R.max()) + reach
    # only triangles whose box reaches the box of the brush points (a stroke
    # is small compared with the part: most of the mesh is skipped at once)
    lo, hi = C.min(0) - cap, C.max(0) + cap
    T = P[F]
    tlo, thi = T.min(1), T.max(1)
    box = np.nonzero((thi >= lo).all(1) & (tlo <= hi).all(1))[0]
    if not len(box):
        return out
    T = T[box]
    c = T.mean(1)
    rt = np.sqrt(((T - c[:, None, :]) ** 2).sum(2).max(1))
    small = rt <= cap
    i, j = _pairs_within(c[small], C, 2 * cap)
    si = np.nonzero(small)[0][i]
    d = np.sqrt(((c[si] - C[j]) ** 2).sum(1))
    out[box[si[d <= rt[si] + R[j] + reach]]] = True
    big = np.nonzero(~small)[0]                   # big triangles (CAD flats): few - all centres
    for s0 in range(0, len(big), 2000):
        b = big[s0:s0 + 2000]
        d = np.sqrt(((c[b, None, :] - C[None, :, :]) ** 2).sum(2))
        out[box[b[(d <= rt[b, None] + R[None, :] + reach).any(1)]]] = True
    return out


def _seg_dist(q, A, B):
    """Distance from points q to segments A-B (row by row)."""
    d = B - A
    t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
    return np.linalg.norm(A + d * t[:, None] - q, axis=1)


def refine_near(P, F, labs, C, R, L, max_tris=2_000_000, max_passes=12):
    """Along the outline of the brush circles (points C, radius R) the mesh
    gets sides of at most L, split in their own plane (the shape never
    changes): a painted area can end inside a big flat triangle of a CAD
    export. Triangles wholly inside a circle stay as they are; thin CAD
    strips are cut only where they cross the outline. labs: per-triangle
    arrays carried along. Returns (P, F, labs)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    C = np.asarray(C, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64)
    labs = [np.asarray(x) for x in labs]
    reach = R + L
    cap = float(R.max()) + L
    lo, hi = C.min(0) - cap, C.max(0) + cap
    # work only on the triangles around the strokes: the rest of the part
    # (Fo) never changes - new triangles always lie inside the one they
    # were split from (sorting the whole part every pass made painting slow)
    Tall = P[F]
    act = (Tall.max(1) >= lo).all(1) & (Tall.min(1) <= hi).all(1)
    del Tall
    Fo, Fs = F[~act], F[act]
    lo_, ls_ = [x[~act] for x in labs], [x[act] for x in labs]
    for _ in range(max_passes):
        if not len(Fs):
            break
        Ts = P[Fs]                                  # only triangles with a side still longer than L
        lng = np.nonzero((np.linalg.norm(Ts - np.roll(Ts, -1, axis=1), axis=2) > L).any(1))[0]
        del Ts
        if not len(lng):
            break
        cand = lng[_tris_near(P, Fs[lng], C, R, L)]
        if not len(cand):
            break
        # exact (triangle, brush point) pairs within reach
        T = P[Fs[cand]]
        c = T.mean(1)
        rt = np.sqrt(((T - c[:, None, :]) ** 2).sum(2).max(1))
        small = rt <= cap
        i, j = _pairs_within(c[small], C, 2 * cap)
        ti = np.nonzero(small)[0][i]
        big = np.nonzero(~small)[0]
        bi, bj = [ti], [j]
        for s0 in range(0, len(big), 500):        # big triangles: only brush points within their reach
            b = big[s0:s0 + 500]
            d = np.sqrt(((c[b, None, :] - C[None, :, :]) ** 2).sum(2))
            r_, c_ = np.nonzero(d <= rt[b, None] + reach[None, :])
            bi.append(b[r_])
            bj.append(c_)
        ti, j = np.concatenate(bi), np.concatenate(bj)
        X = _closest_on_tris(C[j], T[ti, 0], T[ti, 1], T[ti, 2])
        ok = np.linalg.norm(X - C[j], axis=1) <= reach[j]
        ti, j = ti[ok], j[ok]
        if not len(ti):
            break
        side = np.zeros((len(cand), 3), dtype=bool)
        tpos = np.full((len(cand), 3), 0.5)                            # where a side is split (from corner k)
        Ls = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)        # side k: corner k -> k+1
        # thin strips (CAD exports): halving them near the brush makes swarms
        # of needles - they are cut only where they cross the brush outline
        hgt = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / np.maximum(Ls.max(1), 1e-300)
        thin = hgt < 0.5 * L
        # normal triangles on the brush OUTLINE: halve the LONGEST side
        # (always - halving another side makes ever thinner triangles and
        # never ends). A triangle wholly inside a brush circle needs nothing:
        # it is selected whole - only the outline has to be exact.
        hit = np.zeros(len(cand), dtype=bool)
        hit[ti] = True
        far = np.linalg.norm(T[ti] - C[j][:, None, :], axis=2).max(1)
        inside = np.zeros(len(cand), dtype=bool)
        inside[ti[far <= R[j]]] = True
        hit &= ~inside
        lk = np.argmax(Ls, axis=1)
        need = hit & ~thin & (Ls[np.arange(len(cand)), lk] > L)
        side[np.nonzero(need)[0], lk[need]] = True
        for k in range(3):
            A_, B_ = T[ti, k], T[ti, (k + 1) % 3]
            dk = _seg_dist(C[j], A_, B_)
            s = np.nonzero((dk <= R[j]) & (Ls[ti, k] > L) & thin[ti])[0]
            if not len(s):
                continue
            d_ = B_[s] - A_[s]
            w_ = A_[s] - C[j[s]]
            qa = (d_ * d_).sum(1)
            qb = 2 * (d_ * w_).sum(1)
            qc = (w_ * w_).sum(1) - R[j[s]] ** 2
            disc = np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0.0))
            t1 = (-qb - disc) / (2 * qa)
            t2 = (-qb + disc) / (2 * qa)
            for tt in (t1, t2):
                good = (tt > 0.02) & (tt < 0.98)
                if not good.any():
                    continue
                g_ = s[good]
                Xc = A_[g_] + (B_[g_] - A_[g_]) * tt[good][:, None]
                # a crossing inside another brush circle of the stroke is no outline
                ii, kk = _pairs_within(Xc, C, float(R.max()))
                inner = np.zeros(len(g_), dtype=bool)
                dd = np.linalg.norm(Xc[ii] - C[kk], axis=1)
                inner[ii[(dd < 0.999 * R[kk]) & (kk != j[g_][ii])]] = True
                g_, tg = g_[~inner], tt[good][~inner]
                side[ti[g_], k] = True
                tpos[ti[g_], k] = tg
        if not side.any():
            break
        ok_split = False
        for _grow in range(4):
            E, inv = unique_edges(Fs)
            mark = np.zeros(len(E), dtype=bool)
            mark[inv.reshape(-1, 3)[cand][side]] = True
            # a marked edge must have both its triangles in the active part
            # (else a crack): if not, the triangles around its points join it
            once = np.bincount(inv, minlength=len(E)) == 1
            out_e = mark & once
            if not out_e.any():
                ok_split = True
                break
            mv = np.isin(Fo, np.unique(E[out_e])).any(1)
            if not mv.any():
                break                                           # (never expected) - stop safely
            Fs = np.concatenate([Fs, Fo[mv]])                   # appended: cand / side rows stay valid
            ls_ = [np.concatenate([a, b[mv]]) for a, b in zip(ls_, lo_)]
            Fo = Fo[~mv]
            lo_ = [b[~mv] for b in lo_]
        if not ok_split:
            break
        nl = int(mark.sum())
        if len(Fo) + len(Fs) + 3 * nl > max_tris:
            break
        mid = np.full(len(E), -1, dtype=np.int64)
        mid[mark] = len(P) + np.arange(nl)
        tE = np.full(len(E), 0.5)                       # split position along each edge, from E[:, 0]
        rr, kk = np.nonzero(side)
        e_ = inv.reshape(-1, 3)[cand][rr, kk]
        tt = tpos[rr, kk]
        tE[e_] = np.where(Fs[cand[rr], kk] == E[e_, 0], tt, 1.0 - tt)
        P = np.vstack([P, P[E[mark, 0]] + tE[mark][:, None] * (P[E[mark, 1]] - P[E[mark, 0]])])
        Fs, par = _split_marked(Fs, E, mark, mid, return_parent=True)
        ls_ = [x[par] for x in ls_]
    F = np.concatenate([Fo, Fs])
    labs = [np.concatenate([a, b]) for a, b in zip(lo_, ls_)]
    return P, F, labs


BRUSH_FACING = -0.3          # a brush paints triangles facing at most ~107 deg away (not the far side of a wall)


def brush_resolution(picks):
    """Triangle size near the brush strokes: a third of the smallest brush."""
    r = [abs(q[6]) for q in picks if len(q) >= 7 and q[6] != 0]
    return float(np.clip(min(r) / 3.0, 0.15, 2.0)) if r else None


def apply_picks(P, F, rid, picks, refine_from=0):
    """The picks, in the order they were made, on the pick mesh (P, F) with
    faces rid: (x, y, z, nx, ny, nz) = a whole face; with a 7th value r:
    r > 0 paints, r < 0 erases every triangle within |r| mm of the point
    (facing roughly the same way). Near brush strokes the mesh is refined
    first, so a painted area ends where it was painted, not at the next
    big triangle. refine_from: picks before this index were already refined
    on this mesh (the preview adds one stroke at a time) - only the newer
    ones are. Returns (P, F, rid, selected bool per triangle)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    rid = np.asarray(rid, dtype=np.int64)
    picks = [list(map(float, q)) for q in picks]
    strokes = [q for q in picks if len(q) >= 7 and q[6] != 0]
    new = [q for q in picks[refine_from:] if len(q) >= 7 and q[6] != 0]
    if new:
        S = np.array([q[:7] for q in new])
        P, F, (rid,) = refine_near(P, F, [rid], S[:, :3], np.abs(S[:, 6]), brush_resolution(strokes))
    sel = np.zeros(len(F), dtype=bool)
    if not picks:
        return P, F, rid, sel
    c = P[F].mean(1)
    n = face_normals(P, F)
    i = 0
    while i < len(picks):
        q = picks[i]
        if len(q) < 7 or q[6] == 0:                 # a whole face
            r = picked_regions(P, F, rid, [q[:6]])
            if len(r):
                sel |= np.isin(rid, r)
            i += 1
            continue
        j = i                                       # a run of brush points of the same kind
        while j < len(picks) and len(picks[j]) >= 7 and picks[j][6] != 0 \
                and (picks[j][6] > 0) == (q[6] > 0):
            j += 1
        S = np.array([p[:7] for p in picks[i:j]])
        R = np.abs(S[:, 6])
        inb = np.nonzero((c >= S[:, :3].min(0) - R.max()).all(1) & (c <= S[:, :3].max(0) + R.max()).all(1))[0]
        a, b = _pairs_within(c[inb], S[:, :3], float(R.max()))
        a = inb[a]
        ok = (((c[a] - S[b, :3]) ** 2).sum(1) <= R[b] ** 2) & ((n[a] * S[b, 3:6]).sum(1) > BRUSH_FACING)
        hit = np.zeros(len(F), dtype=bool)
        hit[a[ok]] = True
        if q[6] > 0:
            sel |= hit
        else:
            sel &= ~hit
        i = j
    return P, F, rid, sel


def hybrid_mesh(P, F, sel, cell, tol, P0=None, F0=None, log=None, rounds=3):
    """Even ~cell triangles ONLY on the selected triangles (sel, the faces
    that get the texture); every other triangle stays exactly as it is - the
    part's own mesh, so plain faces keep their exact shape (no ripples from
    a remesh). Along the border the points are ~cell apart; the plain
    triangle next to it is split in its own plane. The new points are put
    back on the original surface (P0, F0). Returns (P, F, sel)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    lab = np.asarray(sel, dtype=bool).copy()
    if P0 is None:
        P0, F0 = P, F
    if not lab.any():
        return P, F, lab

    def free():
        fz = np.zeros(len(P), dtype=bool)
        fz[F[~lab].ravel()] = True                   # points of plain triangles never move
        return ~fz
    E, _ = unique_edges(F[lab])
    lmax = float(np.sqrt(((P[E[:, 0]] - P[E[:, 1]]) ** 2).sum(1).max())) if len(E) else 0.0
    for Ls in (8.0, 4.0, 2.0):                        # long CAD strips: coarse to fine
        if lmax > 1.5 * Ls * cell:
            P, F, lab, _ = split_where(P, F, lab, Ls * cell)
            P, F, _, lab = collapse_fast(P, F, cell * 0.8, Ls * cell, tol, frozen=~free(), max_passes=60,
                                         face_lab=lab)
    for r in range(rounds):
        P, F, lab, _ = split_where(P, F, lab, cell * 4.0 / 3.0)
        P, F, nc, lab = collapse_fast(P, F, cell * 0.8, cell * 4.0 / 3.0, tol, frozen=~free(), max_passes=60,
                                      face_lab=lab)
        F, nf = flip_edges_fast(P, F, face_ok=lab)
        P = relax(P, F, movable=free())
        if log:
            log("    remesh round %d (picked faces only): %d triangles, %d of them picked"
                % (r + 1, len(F), int(lab.sum())))
    P, nb, na = untangle(P, F, cell, movable=free())
    if log and nb:
        log("    folded triangles repaired: %d -> %d" % (nb, na))
    P, F, nz, lab = merge_doubled_points(P, F, face_lab=lab)
    if log and nz:
        log("    %d doubled point(s) merged" % nz)
    P, _ = project_to_surface(P, F, P0, F0, max(3 * tol, 0.25), log=log, only=free())
    return P, F, lab


def _closest_on_tris(q, A, B, C):
    """Closest points on triangles (A, B, C) to points q (row by row)."""
    ab, ac, ap = B - A, C - A, q - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = q - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = q - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1e-300)
    X = A + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    t = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-300, d1 - d3, 1e-300), 0, 1)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    X[m] = (A + ab * t[:, None])[m]
    t = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-300, d2 - d6, 1e-300), 0, 1)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    X[m] = (A + ac * t[:, None])[m]
    den2 = (d4 - d3) + (d5 - d6)
    t = np.clip((d4 - d3) / np.where(np.abs(den2) > 1e-300, den2, 1e-300), 0, 1)
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    X[m] = (B + (C - B) * t[:, None])[m]
    m = (d1 <= 0) & (d2 <= 0)
    X[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3)
    X[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6)
    X[m] = C[m]
    return X


def corner_normals(P0, F0, smooth_deg=25.0, chunk=2000000):      # ~200 MB per chunk at most
    """Normal at each corner of each triangle of (P0, F0) of the curved
    surface the triangles stand for: area-weighted mean of the faces around
    that point that are within smooth_deg of this triangle (sharp edges stay
    sharp). Returns (m, 3, 3)."""
    m = len(F0)
    fn = face_normals(P0, F0)
    # area weights: a big flat face next to a tiny round keeps its own normal
    # (stays flat, the round meets it tangentially); equal strips of a round
    # share their normals evenly
    T = P0[F0]
    ang = np.empty((m, 3))
    for k in range(3):                    # x corner angle: independent of how a strip is split
        u = T[:, (k + 1) % 3] - T[:, k]
        w = T[:, (k + 2) % 3] - T[:, k]
        cu = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300)
        ang[:, k] = np.arccos(np.clip(cu, -1, 1))
    ang = (ang * np.linalg.norm(face_normals(P0, F0, unit=False), axis=1)[:, None]).ravel()
    flat = F0.ravel()
    cs = np.argsort(flat, kind="stable")                 # corners grouped by point
    cnt = np.bincount(flat, minlength=len(P0))
    start = np.concatenate([[0], np.cumsum(cnt)])
    cos_s = math.cos(math.radians(smooth_deg))
    out = np.zeros((3 * m, 3))
    i = 0
    while i < len(cs):                                    # chunks of whole point groups
        v0 = flat[cs[i]]
        tot = np.cumsum(cnt[v0:] ** 2)
        v1 = v0 + max(1, int(np.searchsorted(tot, chunk)))
        v1 = min(v1, len(P0))
        j = start[v1]
        pos = np.arange(i, j)
        v = flat[cs[pos]]
        c = cnt[v]
        rep = np.repeat(pos, c)                            # corner position i paired with every corner of its point
        other = np.repeat(start[v] - np.concatenate([[0], np.cumsum(c)[:-1]]), c) + np.arange(c.sum())
        ca, cb = cs[rep], cs[other]
        fa, fb = ca // 3, cb // 3
        ok = (fn[fa] * fn[fb]).sum(1) > cos_s
        acc = np.zeros((len(pos), 3))
        np.add.at(acc, (rep - i)[ok], fn[fb[ok]] * ang[cb[ok]][:, None])
        out[cs[pos]] = acc
        i = j
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    fb = np.repeat(fn, 3, axis=0)
    out = np.where(ln > 1e-12, out / np.maximum(ln, 1e-300), fb)
    return out.reshape(m, 3, 3)


def phong_point(X, t, P0, F0, CN, alpha=0.5):      # 0.5: exact circle within 1 %
    """Point X on the flat triangle t of (P0, F0) moved onto the curved
    surface given by the corner normals CN (Phong tessellation): a faceted
    round becomes round again, flat faces stay flat."""
    A, B, C = P0[F0[t, 0]], P0[F0[t, 1]], P0[F0[t, 2]]
    v0, v1, v2 = B - A, C - A, X - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-300, d00 * d11 - d01 * d01, 1e-300)
    bv = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    bw = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    bu = np.clip(1 - bv - bw, 0, 1)
    s = np.maximum(bu + bv + bw, 1e-300)
    b = np.stack([bu / s, bv / s, bw / s], 1)
    Q = np.zeros_like(X)
    for k, V in enumerate((A, B, C)):
        n = CN[t, k]
        Q += b[:, k:k + 1] * (X - ((X - V) * n).sum(1, keepdims=True) * n)
    return (1 - alpha) * X + alpha * Q


def project_to_surface(P, F, P0, F0, max_move, log=None, curved=True, only=None, side_cos=0.3,
                       fold_cos=0.7):
    """Points of the remeshed (P, F) put exactly back on the original surface
    (P0, F0): the remesh lets them drift a few hundredths of a mm, which at
    1-2 mm triangles tilts neighbouring triangles by a few degrees - visible
    as a dimpled, uneven surface on smooth faces. Each point goes to the
    closest point on the triangles around its nearest original point (same
    side of the part, at most max_move away); moves that would flip a
    triangle are undone."""
    P = np.asarray(P, dtype=np.float64)
    P0 = np.asarray(P0, dtype=np.float64)
    F0 = np.asarray(F0, dtype=np.int64)
    if not len(P) or not len(F0):
        return P, 0
    vn = vertex_normals(P, F)
    n0 = face_normals(P0, F0)
    # nearest original point: grid hash, cells about two original edges wide
    L0 = float(np.median(np.linalg.norm(P0[F0[:, 0]] - P0[F0[:, 1]], axis=1)))
    best = np.full(len(P), np.inf)
    near = np.full(len(P), -1, dtype=np.int64)
    ext = float(np.ptp(np.vstack([P0.min(0), P0.max(0)]), axis=0).max())
    g = max(2.0 * L0, 0.5 * max_move, 1e-6)
    if only is not None:                        # these points only (the rest stays exactly as it is)
        near[~np.asarray(only, dtype=bool)] = -2
    while g < 4 * ext:                          # big original triangles: search wider for those points
        todo = np.nonzero(near == -1)[0]
        if not len(todo):
            break
        _nearest_points(P0, P, todo, g, best, near)
        g *= 4.0
    has = np.nonzero(near >= 0)[0]
    # exact closest point on the triangles around that original point
    tord = np.argsort(F0.ravel(), kind="stable") // 3
    start = np.concatenate([[0], np.cumsum(np.bincount(F0.ravel(), minlength=len(P0)))])
    v = near[has]
    cnt = start[v + 1] - start[v]
    rep = np.repeat(np.arange(len(has)), cnt)
    t = tord[np.repeat(start[v] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())]
    q = P[has[rep]]
    X = _closest_on_tris(q, P0[F0[t, 0]], P0[F0[t, 1]], P0[F0[t, 2]])
    d = ((X - q) ** 2).sum(1)
    d = np.where((n0[t] * vn[has[rep]]).sum(1) > side_cos, d, np.inf)    # same side of the part only
    o2 = np.lexsort((d, rep))
    rep, X, d, t = rep[o2], X[o2], d[o2], t[o2]
    first = np.concatenate([[True], rep[1:] != rep[:-1]])
    rep, X, d, t = rep[first], X[first], d[first], t[first]
    ok = d <= max_move * max_move
    nround = 0
    if curved and ok.any():
        # the original is often a coarse polygon (flat strips for a round):
        # points on rounds go onto the round itself, not onto the strips -
        # otherwise the strips show through as blotches
        CN = corner_normals(P0, F0)
        cosd = (CN * n0[:, None, :]).sum(2)                    # tilt of each corner normal
        tt = t[ok]
        isflat = (cosd[tt] > math.cos(math.radians(0.3))).any(1)   # part of a flat face
        Xc = phong_point(X[ok], tt, P0, F0, CN)
        T0 = P0[F0[tt]]
        sag = np.zeros(len(tt))
        for k in range(3):                                      # how far the round can be off its strips
            L = np.linalg.norm(T0[:, (k + 1) % 3] - T0[:, k], axis=1)
            a = np.arccos(np.clip((CN[tt, k] * CN[tt, (k + 1) % 3]).sum(1), -1, 1))
            sag = np.maximum(sag, L * a / 8)
        dv = Xc - X[ok]
        lv = np.linalg.norm(dv, axis=1)
        lim = np.minimum(1.5 * sag, max_move)
        sc = np.where(lv > lim, lim / np.maximum(lv, 1e-300), 1.0)
        sc[isflat] = 0.0
        Xok = X[ok] + dv * sc[:, None]
        nround = int((sc * lv > 1e-4).sum())
        X = X.copy()
        X[ok] = Xok
    Pn = P.copy()
    Pn[has[rep[ok]]] = X[ok]
    fn = face_normals(P, F)
    for _ in range(4):                       # never flip or fold a triangle
        bad = (face_normals(Pn, F) * fn).sum(1) < fold_cos
        if not bad.any():
            break
        back = np.unique(F[bad].ravel())
        Pn[back] = P[back]
    moved = int((np.abs(Pn - P).sum(1) > 0).sum())
    if log:
        log("    points put back exactly on the original surface: %d of %d (%d onto the true round, "
            "not its flat strips)" % (moved, len(P), nround))
    return Pn, moved


def _nearest_points(P0, P, todo, g, best, near):
    """Nearest point of P0 for the points P[todo] within about g (grid hash);
    fills best (squared distance) and near (index)."""
    Q = P[todo]
    lo = np.minimum(P0.min(0), Q.min(0)) - g
    k0 = np.floor((P0 - lo) / g).astype(np.int64)
    kq = np.floor((Q - lo) / g).astype(np.int64)
    dims = np.maximum(k0.max(0), kq.max(0)) + 3
    kid = lambda k: ((k[:, 0] + 1) * dims[1] + (k[:, 1] + 1)) * dims[2] + (k[:, 2] + 1)
    key = kid(k0)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    for s0 in range(0, len(todo), 20000):
        idx = np.arange(s0, min(s0 + 20000, len(todo)))
        for o in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]:
            nk = kid(kq[idx] + np.array(o))
            a = np.searchsorted(ks, nk, "left")
            cnt = np.searchsorted(ks, nk, "right") - a
            if not cnt.any():
                continue
            rep = np.repeat(np.arange(len(idx)), cnt)
            v = order[np.repeat(a - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())]
            p = todo[idx[rep]]
            d = ((P0[v] - P[p]) ** 2).sum(1)
            o2 = np.lexsort((d, p))
            p, v, d = p[o2], v[o2], d[o2]
            first = np.concatenate([[True], p[1:] != p[:-1]])
            p, v, d = p[first], v[first], d[first]
            b = d < best[p]
            best[p[b]] = d[b]
            near[p[b]] = v[b]


def _split_marked(F, E, mark, mid, return_parent=False):
    """Conforming split of the triangles of F: edges E[mark] get the new
    point mid[edge]; a triangle with 1, 2 or 3 split sides becomes 2, 3 or 4
    triangles (orientation kept). return_parent: also the index of the
    triangle each new one came from."""
    n = int(max(F.max(), E.max())) + 1
    key = np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1])
    o = np.argsort(key)
    ks = key[o]
    side = np.full((len(F), 3), -1, dtype=np.int64)
    for j in range(3):
        a, b = F[:, j], F[:, (j + 1) % 3]
        q = np.minimum(a, b) * n + np.maximum(a, b)
        pos = np.minimum(np.searchsorted(ks, q), len(ks) - 1)
        e = o[pos]
        ok = (ks[pos] == q) & mark[e]
        side[ok, j] = mid[e[ok]]
    cnt = (side >= 0).sum(1)
    i0 = np.nonzero(cnt == 0)[0]
    out = [F[i0]]
    par = [i0]
    # one split side: rotate it to side 0
    i1 = np.nonzero(cnt == 1)[0]
    if len(i1):
        r = np.argmax(side[i1] >= 0, axis=1)
        v = np.stack([F[i1, (r + k) % 3] for k in range(3)], 1)
        m = side[i1, r]
        out += [np.stack([v[:, 0], m, v[:, 2]], 1), np.stack([m, v[:, 1], v[:, 2]], 1)]
        par += [i1, i1]
    # two split sides: rotate the unsplit one to side 2
    i2 = np.nonzero(cnt == 2)[0]
    if len(i2):
        r = (np.argmin(side[i2] >= 0, axis=1) + 1) % 3
        v = np.stack([F[i2, (r + k) % 3] for k in range(3)], 1)
        m01 = side[i2, r]
        m12 = side[i2, (r + 1) % 3]
        out += [np.stack([m01, v[:, 1], m12], 1), np.stack([v[:, 0], m01, m12], 1),
                np.stack([v[:, 0], m12, v[:, 2]], 1)]
        par += [i2, i2, i2]
    i3 = np.nonzero(cnt == 3)[0]
    if len(i3):
        v, s = F[i3], side[i3]
        out += [np.stack([v[:, 0], s[:, 0], s[:, 2]], 1), np.stack([v[:, 1], s[:, 1], s[:, 0]], 1),
                np.stack([v[:, 2], s[:, 2], s[:, 1]], 1), s.copy()]
        par += [i3, i3, i3, i3]
    if return_parent:
        return np.concatenate(out), np.concatenate(par)
    return np.concatenate(out)


def refine_smooth(P, F, vmask, sag=0.005, rounds=4, min_len=0.25, sharp_deg=30.0, log=None,
                  max_faces=80000, max_growth=1.0):
    """Smoother untextured curved surfaces: where a flat triangle side is
    visibly off the curved surface (estimated sag L x angle / 8 above `sag`
    mm), the side is split and the new point put on the curve given by the
    normals at its ends (cubic, like PN triangles) - flat areas stay big,
    rounds get finer and truly round. The normals are taken per triangle
    CORNER from the faces on the same side of any sharp edge, so a round
    whose points all lie on its sharp rims (a bore made of long strips, as
    CAD exports write it) gets rounded too, and sharp edges stay sharp.
    Only triangles whose 3 points are in vmask (untextured) change.
    Face budget: at most max_growth x more faces and max_faces in all -
    but a part already over max_faces may still grow 15 % (worst places
    first), so big parts are not left faceted."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    vmask = np.asarray(vmask, dtype=bool)
    added = 0
    n0 = len(F)
    limit = int(min(n0 * (1 + max_growth), max(max_faces or 0, n0 * 1.15)))
    cos_s = math.cos(math.radians(sharp_deg))
    for _ in range(rounds):
        fn = face_normals(P, F)
        CN = corner_normals(P, F, smooth_deg=sharp_deg)
        E, f0, f1 = edge_faces(F)
        a, b = E[:, 0], E[:, 1]
        dih = (fn[f0] * fn[f1]).sum(1)
        # degenerate (zero-area) triangles have no direction: never next to them
        area2 = np.linalg.norm(face_normals(P, F, unit=False), axis=1)
        Lm = np.linalg.norm(P[F] - np.roll(P[F], -1, axis=1), axis=2).max(1)
        fok = vmask[F].all(1) & (area2 > 1e-6 * Lm * Lm) & np.isfinite(fn).all(1) \
            & np.isfinite(CN).all((1, 2))
        cand = np.nonzero(fok[f0] & fok[f1] & (dih > cos_s))[0]
        if not len(cand):
            break

        def cnorm(f, v):                        # corner normal of point v in triangle f
            k = np.argmax(F[f] == v[:, None], axis=1)
            return CN[f, k]

        fa, fb, ea, eb = f0[cand], f1[cand], a[cand], b[cand]
        Na = cnorm(fa, ea) + cnorm(fb, ea)      # the two faces share the edge: average their view
        Nb = cnorm(fa, eb) + cnorm(fb, eb)
        Na /= np.maximum(np.linalg.norm(Na, axis=1, keepdims=True), 1e-300)
        Nb /= np.maximum(np.linalg.norm(Nb, axis=1, keepdims=True), 1e-300)
        d = P[eb] - P[ea]
        L = np.linalg.norm(d, axis=1)
        ang = np.arccos(np.clip((Na * Nb).sum(1), -1, 1))
        est = L * ang / 8
        want = (est > sag) & (L > 2 * min_len) & np.isfinite(est)
        room = (limit - len(F)) // 3            # the STEP must stay usable in CAD: worst places first
        if room <= 0:
            break
        sel = np.nonzero(want)[0]
        if len(sel) > room:
            sel = sel[np.argsort(-est[sel])[:room]]
        if not len(sel):
            break
        ia = cand[sel]
        Na, Nb, d = Na[sel], Nb[sel], d[sel]
        wa = (d * Na).sum(1)
        wb = (-d * Nb).sum(1)
        M = (P[a[ia]] + P[b[ia]]) / 2 - (wa[:, None] * Na + wb[:, None] * Nb) / 8
        nan = ~np.isfinite(M).all(1)
        M[nan] = ((P[a[ia]] + P[b[ia]]) / 2)[nan]
        mark = np.zeros(len(E), dtype=bool)
        mark[ia] = True
        mid = np.full(len(E), -1, dtype=np.int64)
        mid[ia] = len(P) + np.arange(len(ia))
        F2, par = _split_marked(F, E, mark, mid, return_parent=True)
        P2 = np.vstack([P, M])
        # never fold: a new point that tilts a piece too far from the triangle
        # it was cut from (> 30 deg) goes back to the straight midpoint
        bad = (face_normals(P2, F2) * fn[par]).sum(1) < cos_s
        if bad.any():
            nb = np.unique(F2[bad].ravel())
            nb = nb[nb >= len(P)]
            P2[nb] = ((P[a[ia]] + P[b[ia]]) / 2)[nb - len(P)]
        added += len(ia)
        vmask = np.concatenate([vmask, np.ones(len(ia), dtype=bool)])
        P, F = P2, F2
    if log and added:
        log("    smooth (untextured) rounds made finer and round: %d points added" % added)
    return P, F, vmask


def relax(P, F, iterations=6, max_angle_deg=12.0, lam=0.5, movable=None):
    """Tangential smoothing of points on smooth areas only (all faces around
    the point within max_angle of its normal): triangles become even, the
    shape stays (points slide in their tangent plane; edges and corners of
    the part do not move at all). Any step that would flip a triangle is
    undone for that triangle's points."""
    P = P.copy()
    E, _ = unique_edges(F)
    fn0 = face_normals(P, F)
    vn = vertex_normals(P, F)
    cosmin = np.full(len(P), 1.0)
    for k in range(3):
        np.minimum.at(cosmin, F[:, k], (fn0 * vn[F[:, k]]).sum(1))
    smooth = cosmin > math.cos(math.radians(max_angle_deg))
    if movable is not None:
        smooth &= movable
    deg = np.bincount(E.ravel(), minlength=len(P)).astype(np.float64)
    for _ in range(iterations):
        acc = np.zeros_like(P)
        np.add.at(acc, E[:, 0], P[E[:, 1]])
        np.add.at(acc, E[:, 1], P[E[:, 0]])
        c = acc / np.maximum(deg, 1)[:, None]
        d = c - P
        d -= (d * vn).sum(1, keepdims=True) * vn
        d[~smooth] = 0
        Pn = P + lam * d
        bad = (face_normals(Pn, F) * fn0).sum(1) < 0.5
        if bad.any():
            Pn[F[bad].ravel()] = P[F[bad].ravel()]
        P = Pn
    return P


# ----------------------------------------------------------------------
# Masks (where the texture is applied)
# ----------------------------------------------------------------------
def inner_wall_factor(pos, normals, center_xy, wall_dot=-0.15, transition=0.30, cap_nz=0.75,
                      sharp=False):
    """1 = textured, 0 = smooth: walls facing the vertical centre axis of the
    part (inside of a central opening) stay smooth; near-horizontal faces
    are always textured."""
    nz = normals[:, 2]
    rx, ry = pos[:, 0] - center_xy[0], pos[:, 1] - center_xy[1]
    rl = np.sqrt(rx * rx + ry * ry)
    rl[rl < 1e-9] = 1.0
    rx, ry = rx / rl, ry / rl
    nx, ny = normals[:, 0], normals[:, 1]
    nl = np.sqrt(nx * nx + ny * ny)
    nl = np.where(nl < 1e-9, 1.0, nl)
    dot = nx / nl * rx + ny / nl * ry
    t = np.clip((dot - wall_dot) / max(1e-6, transition), 0.0, 1.0)
    f = t * t * (3 - 2 * t)
    ct = np.clip((np.abs(nz) - cap_nz) / max(1e-6, transition), 0.0, 1.0)
    f = np.maximum(f, ct * ct * (3 - 2 * ct))
    return np.round(f) if sharp else f


def curvature(P, F, normals, min_edge):
    """~1 / local radius (1/mm), umbrella Laplacian along the normal."""
    E, _ = unique_edges(F)
    acc = np.zeros_like(P)
    cnt = np.bincount(E.ravel(), minlength=len(P)).astype(np.float64)
    np.add.at(acc, E[:, 0], P[E[:, 1]])
    np.add.at(acc, E[:, 1], P[E[:, 0]])
    lap = acc / np.maximum(cnt, 1)[:, None] - P
    return np.abs((lap * normals).sum(1)) * 2.0 / np.maximum(min_edge, 1e-6) ** 2


def corner_factor(curv, radius_mm, transition_fraction=0.6):
    """Texture fades out where the part is rounded tighter than radius_mm."""
    if radius_mm <= 0:
        return np.ones_like(curv)
    th = 1.0 / radius_mm
    t = np.clip((th - curv) / max(th * transition_fraction, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------
# Patterns (0..1 per point)
# ----------------------------------------------------------------------
def _hash01(ix, iy, iz, seed, salt):
    with np.errstate(over="ignore"):
        h = (np.int64(seed) + ix.astype(np.int64) * 73856093 + iy.astype(np.int64) * 19349663
             + iz.astype(np.int64) * 83492791 + np.int64(salt) * 2654435761)
        h = h.astype(np.uint64)
        h ^= (h >> np.uint64(33))
        h *= np.uint64(0xff51afd7ed558ccd)
        h ^= (h >> np.uint64(33))
        h *= np.uint64(0xc4ceb9fe1a85ec53)
        h ^= (h >> np.uint64(33))
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def value_noise3(pos, wavelength, seed, salt):
    p = pos / wavelength
    i = np.floor(p)
    f = p - i
    u, v, w = _fade(f[:, 0]), _fade(f[:, 1]), _fade(f[:, 2])
    xi, yi, zi = i[:, 0], i[:, 1], i[:, 2]
    c = {}
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                c[dx, dy, dz] = _hash01(xi + dx, yi + dy, zi + dz, seed, salt)
    x00 = c[0, 0, 0] + (c[1, 0, 0] - c[0, 0, 0]) * u
    x10 = c[0, 1, 0] + (c[1, 1, 0] - c[0, 1, 0]) * u
    x01 = c[0, 0, 1] + (c[1, 0, 1] - c[0, 0, 1]) * u
    x11 = c[0, 1, 1] + (c[1, 1, 1] - c[0, 1, 1]) * u
    y0 = x00 + (x10 - x00) * v
    y1 = x01 + (x11 - x01) * v
    return y0 + (y1 - y0) * w


def fractal_noise(pos, wavelength, seed, salt, octaves):
    total = np.zeros(len(pos))
    amp, amp_sum, wl = 1.0, 0.0, wavelength
    for o in range(max(1, octaves)):
        total += value_noise3(pos, wl, seed, salt + o * 97) * amp
        amp_sum += amp
        amp *= 0.5
        wl *= 0.5
    return total / amp_sum


def sharpen(n01, sharpness):
    """0 = round bumps, 1 = sharp ridges."""
    if sharpness <= 0:
        return n01
    ridged = 1.0 - np.abs(n01 * 2.0 - 1.0)
    return (n01 * (1.0 - sharpness) + ridged * sharpness) ** (1.0 + sharpness)


def sharpen_grid(n01, sharpness):
    """even patterns: 0 = hard step, more = softer slope."""
    if sharpness <= 0:
        return n01
    return n01 ** (1.0 / (1.0 + sharpness * 3.0))


def rand01_position(pos, seed, salt):
    q = np.round(pos * 1000.0).astype(np.int64)
    return _hash01(q[:, 0], q[:, 1], q[:, 2], seed, salt)


def mirror_position(pos, center_xy, mx, my):
    p = pos.copy()
    if mx:
        p[:, 0] = center_xy[0] + np.abs(p[:, 0] - center_xy[0])
    if my:
        p[:, 1] = center_xy[1] + np.abs(p[:, 1] - center_xy[1])
    return p


def blocky_noise(pos, facet, seed, salt):
    q = np.round(pos / max(facet, 1e-6)).astype(np.int64)
    return _hash01(q[:, 0], q[:, 1], q[:, 2], seed, salt)


def checkerboard(pos, cell):
    q = np.round(pos / max(cell, 1e-6)).astype(np.int64)
    return ((q[:, 0] + q[:, 1] + q[:, 2]) % 2).astype(np.float64)


def pyramid_3d(pos, normals, cell):
    q = pos / max(cell, 1e-6)
    frac = np.abs(q - np.round(q))
    frac[np.arange(len(pos)), np.argmax(np.abs(normals), axis=1)] = 0.0   # skip the "dead" axis
    return np.clip(1.0 - 2.0 * frac.max(1), 0.0, 1.0)


def stripes(pos, cell, angle_deg, center_xy):
    r = math.radians(angle_deg)
    t = (pos[:, 0] - center_xy[0]) * math.cos(r) + (pos[:, 1] - center_xy[1]) * math.sin(r)
    return (np.round(t / max(cell, 1e-6)).astype(np.int64) % 2).astype(np.float64)


BRICK_RATIO = 2.0            # brick length / brick height (a real brick face is about 2 : 1)
BRICK_JOINT = 0.18           # mortar joint width / brick height
BRICK_BEVEL = 0.12           # slope from joint to brick face / brick height


def _brick_layout(pos, dead, size, angle_deg, center_xy, rnd=0.0, seed=777):
    """Where each point lies in a running-bond wall. size = brick height.
    Each point is laid out on the plane its normal faces most (dead axis):
    on side walls the rows stay horizontal (v = Z), on top / bottom faces
    they run along X (turned by angle). rnd 0..1 = how hand-laid it looks:
    bricks of slightly different length, rows a little out of line, mortar
    joints of uneven width, worn (softer) edges.
    Returns (raw, row, brick, ru, rv): raw <= 0 in the joint, >= 1 on the
    brick face; row / brick = integer id of the brick; ru, rv = position on
    the brick face (0..1)."""
    H = max(size, 1e-6)
    L = BRICK_RATIO * H
    x = pos[:, 0] - center_xy[0]
    y = pos[:, 1] - center_xy[1]
    z = pos[:, 2]
    r = math.radians(angle_deg)
    c, s = math.cos(r), math.sin(r)
    top = dead == 2
    u = np.where(dead == 0, y, x)
    v = np.where(top, y, z)
    u, v = np.where(top, c * u + s * v, u), np.where(top, -s * u + c * v, v)
    row = np.floor(v / H).astype(np.int64)
    dk = dead.astype(np.int64)
    zero = np.zeros_like(row)
    # every second row shifted by half a brick; hand-laid: each row a bit off
    u = u + (row % 2) * 0.5 * L + rnd * 0.2 * L * (_hash01(row, dk, zero, seed, 11) - 0.5)
    # head joints (between bricks of a row) moved a little: bricks of different length
    b0 = np.floor(u / L).astype(np.int64)

    def joint_u(k):
        return k * L + rnd * 0.24 * L * (_hash01(row, k, dk, seed, 12) - 0.5)

    jl, jr = joint_u(b0), joint_u(b0 + 1)
    left = u < jl
    right = u >= jr
    b = b0 - left + right
    jl = np.where(left, joint_u(b0 - 1), np.where(right, jr, jl))
    jr = np.where(left, joint_u(b0), np.where(right, joint_u(b0 + 2), jr))
    fv = v - row * H
    # mortar half-widths: one value per joint (the same seen from both bricks)
    J = 0.5 * BRICK_JOINT * H
    jw = lambda a, k1, k2, salt: J * (1.0 + rnd * 0.7 * (_hash01(a, k1, k2, seed, salt) - 0.5))
    du = np.minimum((u - jl) - jw(row, b, dk, 13), (jr - u) - jw(row, b + 1, dk, 13))
    dv = np.minimum(fv - jw(row, dk, zero, 14), (H - fv) - jw(row + 1, dk, zero, 14))
    # worn bricks: a wider, uneven slope from joint to face
    bev = BRICK_BEVEL * H * (1.0 + rnd * 1.2 * _hash01(row, b, dk, seed, 15))
    raw = np.minimum(du, dv) / bev
    ru = np.clip((u - jl) / np.maximum(jr - jl, 1e-9), 0.0, 1.0)
    return raw, row, b, ru, np.clip(fv / H, 0.0, 1.0)


def bricks(pos, dead, size, angle_deg, center_xy, rnd=0.0, seed=777):
    """Running-bond brick wall: 1 on a brick face, 0 in the mortar joints,
    a short slope between (see _brick_layout). rnd > 0: hand-laid look -
    besides the uneven layout every brick sits at its own depth and tilt,
    with slightly rough, rounded faces. Returns values 0..1."""
    raw, row, b, ru, rv = _brick_layout(pos, dead, size, angle_deg, center_xy, rnd, seed)
    t = np.clip(raw, 0.0, 1.0)
    if rnd <= 0:
        return t
    t = t * t * (3 - 2 * t)                                 # worn: rounded edges instead of a straight chamfer
    dk = dead.astype(np.int64)
    depth = 1.0 - rnd * 0.5 * _hash01(row, b, dk, seed, 21)                 # some bricks sit deeper
    tilt = rnd * 0.25 * ((_hash01(row, b, dk, seed, 22) - 0.5) * (ru - 0.5)
                         + (_hash01(row, b, dk, seed, 23) - 0.5) * (rv - 0.5)) * 2
    rough = rnd * 0.22 * (fractal_noise(pos, 0.45 * size, seed, 24, 2) - 0.5)   # weathered surface
    return np.clip(t * np.clip(depth + tilt + rough, 0.3, 1.0), 0.0, 1.0)


def bricks_raw(pos, dead, size, angle_deg, center_xy, rnd=0.0, seed=777):
    """bricks() outline before clipping: <= 0 in the joint, >= 1 on the brick face."""
    return _brick_layout(pos, dead, size, angle_deg, center_xy, rnd, seed)[0]


def cut_brick_joints(P, F, size, angle_deg, center_xy, active=None, carry=(), passes=4, log=None,
                     rnd=0.0, seed=777):
    """Cuts the mesh exactly along the brick outlines (where the joint slope
    starts and ends), splitting triangles in their own plane: the joints
    then come out straight and crisp at any mesh detail instead of jagged.
    active: per-point mask - only edges touching an active point are cut
    (smooth areas keep their triangles). carry: per-point (array, how) pairs
    passed on to the new points, how = "lerp" | "min" | "and".
    Returns (P, F, list of carried arrays)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    vals = [np.asarray(x) for x, _ in carry]
    hows = [h for _, h in carry]
    act = None if active is None else np.asarray(active, dtype=bool)
    n0 = len(F)
    total = 0
    for _ in range(passes):
        N = vertex_normals(P, F)
        dead, _ = smoothed_dead_axis(P, F, N)
        raw = bricks_raw(P, dead, size, angle_deg, center_xy, rnd, seed)
        E, _ = unique_edges(F)
        a, b = E[:, 0], E[:, 1]
        ok = dead[a] == dead[b]
        if act is not None:
            ok &= act[a] | act[b]
        t = np.full(len(E), -1.0)
        for level in (1.0, 0.0):                        # brick face edge first, then joint edge
            ra, rb = raw[a] - level, raw[b] - level
            cross = ok & (ra * rb < 0) & (t < 0)
            tt = ra[cross] / (ra[cross] - rb[cross])
            t[np.nonzero(cross)[0]] = tt
        mark = (t > 0.1) & (t < 0.9)                    # crossing right at a point: that point is the outline
        nl = int(mark.sum())
        if not nl or len(F) + 3 * nl > 4 * n0:
            break
        mid = np.full(len(E), -1, dtype=np.int64)
        mid[mark] = len(P) + np.arange(nl)
        ea, eb, tm = a[mark], b[mark], t[mark]
        P = np.vstack([P, P[ea] + tm[:, None] * (P[eb] - P[ea])])
        for i, (x, how) in enumerate(zip(vals, hows)):
            if how == "lerp":
                nx = (1 - tm) * x[ea] + tm * x[eb]
            elif how == "min":
                nx = np.minimum(x[ea], x[eb])
            else:
                nx = x[ea] & x[eb]
            vals[i] = np.concatenate([x, nx.astype(x.dtype)])
        if act is not None:
            act = np.concatenate([act, act[ea] | act[eb]])
        F = _split_marked(F, E, mark, mid)
        total += nl
    if log and total:
        log("    brick outlines cut into the mesh: %d -> %d triangles" % (n0, len(F)))
    return P, F, vals


def smoothed_dead_axis(P, F, normals):
    """Axis most parallel to each point's normal, smoothed by a neighbour vote
    (otherwise the border between axes is jagged on rounded corners)."""
    n = len(P)
    dead = np.argmax(np.abs(normals), axis=1)
    E, _ = unique_edges(F)
    a = np.concatenate([E[:, 0], E[:, 1]])
    b = np.concatenate([E[:, 1], E[:, 0]])
    for _ in range(15):
        votes = np.zeros((n, 3), dtype=np.int64)
        np.add.at(votes, (a, dead[b]), 1)
        votes[np.arange(n), dead] += 2
        nd = np.argmax(votes, axis=1)
        if np.array_equal(nd, dead):
            break
        dead = nd
    return dead, E


def hash01(*keys, seed=777):
    """Deterministic pseudo-random numbers in [0, 1) from integer keys
    (same keys -> same number; no state, no random module)."""
    M = np.uint64(0xFFFFFFFF)
    x = np.full(np.broadcast(*keys).shape if len(keys) > 1 else np.shape(keys[0]),
                np.uint64(seed * 2654435761 % 4294967296), dtype=np.uint64)
    for i, k in enumerate(keys):
        k = np.asarray(k).astype(np.int64).astype(np.uint64) & M
        x = (x ^ (k * np.uint64(0x9E3779B1 + 0x632BE5AB * i))) & M
        x = (x ^ (x >> np.uint64(15))) * np.uint64(0x2C1B3C6D) & M
        x = (x ^ (x >> np.uint64(12))) * np.uint64(0x297A2D39) & M
        x = x ^ (x >> np.uint64(15))
    return (x & M).astype(np.float64) / 4294967296.0


PICK_SPLIT_RADIUS = 5.0     # rounds tighter than this (fillets) also separate faces for picking
FACE_BUDGET = 40000         # STEP faces that still open in CAD in about a minute
SMOOTH_SAG = 0.005          # mm: untextured curved areas get finer triangles where flat ones show more


def _flat_faces(P, E, rid, f0, f1, n, A, max_angle_deg=6.0, min_width=1.2):
    """Per region: True if it is a flat face (all normals within max_angle of
    its mean) at least min_width mm wide (2 x area / border length). Such
    faces are real faces of the part even when small - unlike the narrow
    flat strips a CAD export makes of a rounded edge."""
    k = rid.max() + 1
    area = np.maximum(np.bincount(rid, weights=A, minlength=k), 1e-300)
    m = np.stack([np.bincount(rid, weights=n[:, j] * A, minlength=k) for j in range(3)], 1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-300)
    cmin = np.ones(k)
    np.minimum.at(cmin, rid, (n * m[rid]).sum(1))
    b = rid[f0] != rid[f1]
    L = np.linalg.norm(P[E[b, 0]] - P[E[b, 1]], axis=1)
    per = np.bincount(rid[f0[b]], weights=L, minlength=k) + np.bincount(rid[f1[b]], weights=L, minlength=k)
    width = 2 * area / np.maximum(per, 1e-300)
    return (cmin > math.cos(math.radians(max_angle_deg))) & (width >= min_width)


def face_regions(P, F, angle_deg=30.0, split_radius=PICK_SPLIT_RADIUS, scale=1.0):
    """Faces of the part: groups of triangles bounded by sharp edges (more
    than angle_deg) and by tight rounds (fillets with a radius below
    split_radius - so a filleted floor, wall and rim are separate faces).
    Returns region id per triangle.

    Tight rounds are found with normals averaged over ~scale mm (a single
    noisy triangle cannot open a gap) and marked as a closed band of
    triangles one ring wider than the round - faces cannot leak through it
    into the next face (outer wall into a lip, a boss top into the floor)."""
    E, f0, f1, sharp = crease_edges(P, F, angle_deg)
    nF = len(F)
    nu = face_normals(P, F, unit=False)
    A = np.linalg.norm(nu, axis=1) / 2
    n = nu / np.maximum(2 * A, 1e-300)[:, None]
    soft = sharp.copy()
    band = np.zeros(nF, dtype=bool)
    if split_radius:
        ok = ~sharp
        a0, a1 = f0[ok], f1[ok]
        L = float(np.median(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1))) if len(E) else 1.0
        rounds = int(np.clip(math.ceil(scale / max(L, 1e-9)), 1, 40))
        ns = n * A[:, None]
        for _ in range(rounds):                # area-weighted average, never across a sharp edge
            acc = ns.copy()
            for j in range(3):
                acc[:, j] += np.bincount(a0, weights=ns[a1, j], minlength=nF) \
                    + np.bincount(a1, weights=ns[a0, j], minlength=nF)
            ns = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-300) * A[:, None]
        ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-300)
        c = P[F].mean(1)
        ang = np.arccos(np.clip((ns[a0] * ns[a1]).sum(1), -1, 1))
        # distance ACROSS the shared edge (long strips along a round have
        # their centres far apart along the edge - that is not curvature)
        Eo = E[ok]
        ed = P[Eo[:, 1]] - P[Eo[:, 0]]
        ed /= np.maximum(np.linalg.norm(ed, axis=1, keepdims=True), 1e-300)
        dc = c[a1] - c[a0]
        dc -= (dc * ed).sum(1, keepdims=True) * ed
        k = ang / np.maximum(np.linalg.norm(dc, axis=1), 1e-9)
        kt = np.zeros(nF)
        np.maximum.at(kt, a0, k)
        np.maximum.at(kt, a1, k)
        tight = kt > 1.0 / split_radius
        band = tight.copy()                        # the round + one ring across smooth edges: no gaps
        T = P[F]                                   # (never across a sharp edge, never into a wide CAD
        lmax = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(1)    # triangle of a flat face;
        small = 2 * A / np.maximum(lmax, 1e-300) <= scale                 # narrow strips are fine)
        # ... and never a flat-face triangle (a fan sliver lies in one plane
        # with a neighbour; the strips of a round do not)
        araw = np.arccos(np.clip((n[a0] * n[a1]).sum(1), -1, 1))
        amin = np.full(nF, np.pi)
        np.minimum.at(amin, a0, araw)
        np.minimum.at(amin, a1, araw)
        vm = np.zeros(len(P), dtype=bool)
        vm[F[tight].ravel()] = True
        band |= vm[F].any(1) & small & (amin > math.radians(0.5))
        sharp = sharp | (band[f0] != band[f1])
    lab = components(nF, f0[~sharp], f1[~sharp])
    rid = np.unique(lab, return_inverse=True)[1]
    if split_radius:
        # tiny pieces and narrow round strips join the neighbouring face they
        # share the most smooth edge with - they get picked together
        smooth = ~soft
        own = _flat_faces(P, E, rid, f0, f1, n, A)  # small FLAT faces (a lip, the top of a boss) stay faces
        for _ in range(8):
            k_ = rid.max() + 1
            cnt = np.bincount(rid, weights=A, minlength=k_)    # by area: CAD meshes have few, big triangles
            rb = np.zeros(k_, dtype=bool)
            rb[rid[band]] = True
            bd = rid[f0] != rid[f1]
            Lb = np.linalg.norm(P[E[bd, 0]] - P[E[bd, 1]], axis=1)
            per = np.bincount(rid[f0[bd]], weights=Lb, minlength=k_) \
                + np.bincount(rid[f1[bd]], weights=Lb, minlength=k_)
            narrow = rb & (2 * cnt / np.maximum(per, 1e-300) < 2.0)
            small = (((cnt < 0.003 * A.sum()) & ~own[:k_]) | narrow)[rid]
            a, b = rid[f0], rid[f1]
            m = smooth & (a != b)
            src = np.concatenate([a[m & small[f0]], b[m & small[f1]]])
            dst = np.concatenate([b[m & small[f0]], a[m & small[f1]]])
            if not len(src):
                break
            big = cnt[dst] >= cnt[src]
            src, dst = src[big], dst[big]
            if not len(src):
                break
            key = src * (rid.max() + 1) + dst
            uk, kc = np.unique(key, return_counts=True)
            s_, d_ = uk // (rid.max() + 1), uk % (rid.max() + 1)
            order = np.lexsort((-kc, s_))
            s_, d_ = s_[order], d_[order]
            first = np.concatenate([[True], s_[1:] != s_[:-1]])
            remap = np.arange(rid.max() + 1)
            remap[s_[first]] = d_[first]
            rid = remap[rid]
        rid = np.unique(rid, return_inverse=True)[1]
    return rid


def point_triangle_dist2(q, A, B, C):
    """Squared distance from point q to each triangle (A, B, C) (vectorised,
    exact: inside, edges and corners)."""
    ab, ac, ap = B - A, C - A, q - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = q - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = q - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.maximum(va + vb + vc, 1e-300)
    v = vb / den
    w = vc / den
    X = A + ab * v[:, None] + ac * w[:, None]                 # inside
    t = np.clip(d1 / np.maximum(d1 - d3, 1e-300), 0, 1)       # edge AB
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    X[m] = (A + ab * t[:, None])[m]
    t = np.clip(d2 / np.maximum(d2 - d6, 1e-300), 0, 1)       # edge AC
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    X[m] = (A + ac * t[:, None])[m]
    t = np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-300), 0, 1)   # edge BC
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    X[m] = (B + (C - B) * t[:, None])[m]
    m = (d1 <= 0) & (d2 <= 0)
    X[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3)
    X[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6)
    X[m] = C[m]
    return ((X - q) ** 2).sum(1)


def picked_regions(P, F, rid, picks):
    """Regions hit by picked points (x, y, z, nx, ny, nz): the triangle that
    the point lies on (nearest by true distance, not by triangle centre -
    long thin triangles have their centre far away) among the triangles
    that face the same way. Works on any mesh of the same part."""
    if not len(picks):
        return np.zeros(0, dtype=np.int64)
    T = P[F]
    c = T.mean(1)
    n = face_normals(P, F)
    lo, hi = T.min(1), T.max(1)
    out = set()
    for q in np.asarray(picks, dtype=np.float64).reshape(-1, 6):
        ok = (n @ q[3:]) > 0.7
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        r = np.sqrt(((c[idx] - q[:3]) ** 2).sum(1).min())           # an upper bound
        near = idx[((lo[idx] - r) <= q[:3]).all(1) & ((hi[idx] + r) >= q[:3]).all(1)]
        if not len(near):
            near = idx
        d2 = point_triangle_dist2(q[:3], T[near, 0], T[near, 1], T[near, 2])
        out.add(int(rid[near[np.argmin(d2)]]))
    return np.array(sorted(out), dtype=np.int64)


def transfer_selection(Pl, Fl, sel, P, F, h):
    """Selection made on a light mesh (bool per triangle) carried over to
    another mesh of the same part: each triangle of (P, F) takes the state of
    the nearest point of the light mesh that faces the same way."""
    return transfer_labels(Pl, Fl, np.asarray(sel).astype(np.int64), P, F, h) == 1


def transfer_labels(Pl, Fl, lab, P, F, h):
    """Labels per triangle of (Pl, Fl) carried over to another mesh (P, F) of
    the same part: each triangle of (P, F) takes the label of the nearest
    point of (Pl, Fl) that faces the same way. (Pl, Fl) is sampled with
    points about h apart (grid hash, no extra libraries)."""
    sel = np.asarray(lab, dtype=np.int64)
    T = Pl[Fl]
    e = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2)
    nl = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ar = np.linalg.norm(nl, axis=1) / 2
    nl /= np.maximum(2 * ar, 1e-300)[:, None]
    k = np.clip(np.ceil(ar / (0.4 * h * h) + e.max(1) / h), 1, 20000).astype(np.int64)
    tri = np.repeat(np.arange(len(Fl)), k)
    j = np.arange(len(tri)) - np.repeat(np.cumsum(k) - k, k)
    r1 = (j * 0.7548776662 + 0.5) % 1.0                 # even spread over the triangle
    r2 = (j * 0.5698402910 + 0.5) % 1.0
    flip = r1 + r2 > 1
    r1, r2 = np.where(flip, 1 - r1, r1), np.where(flip, 1 - r2, r2)
    S = T[tri, 0] + r1[:, None] * (T[tri, 1] - T[tri, 0]) + r2[:, None] * (T[tri, 2] - T[tri, 0])
    Sn, Ss = nl[tri], sel[tri]
    Q = P[F].mean(1)
    Qn = face_normals(P, F)
    g = 1.0 * h
    lo3 = np.minimum(S.min(0), Q.min(0))
    k3s = np.floor((S - lo3) / g).astype(np.int64)
    k3q = np.floor((Q - lo3) / g).astype(np.int64)
    dims = np.maximum(k3s.max(0), k3q.max(0)) + 3
    def kid(k3):
        return ((k3[:, 0] + 1) * dims[1] + (k3[:, 1] + 1)) * dims[2] + (k3[:, 2] + 1)
    key = kid(k3s)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    best = np.full(len(Q), np.inf)
    blab = np.full(len(Q), -1, dtype=np.int64)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for s0 in range(0, len(Q), 3000):
        idx = np.arange(s0, min(s0 + 3000, len(Q)))
        for o in offs:
            nk = kid(k3q[idx] + np.array(o))
            lo = np.searchsorted(ks, nk, "left")
            cnt = np.searchsorted(ks, nk, "right") - lo
            if not cnt.any():
                continue
            rep = np.repeat(np.arange(len(idx)), cnt)
            start = np.repeat(lo - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
            q = order[start + np.arange(cnt.sum())]
            p = idx[rep]
            d = S[q] - Q[p]
            dot = (Sn[q] * Qn[p]).sum(1)
            score = (d * d).sum(1) + np.where(dot > 0.5, 0.0, 100.0 * g * g) + (1 - dot) * 0.05 * h * h
            o2 = np.lexsort((score, p))                # best sample per target triangle
            p, q, score = p[o2], q[o2], score[o2]
            first = np.concatenate([[True], p[1:] != p[:-1]])
            p, q, score = p[first], q[first], score[first]
            better = score < best[p]
            best[p[better]] = score[better]
            blab[p[better]] = Ss[q[better]]
    return blab


def region_border_sides(F, rid):
    """(m x 3) bool: side j of triangle i (corner j -> corner j+1) lies on the
    border between two faces (or on an open edge) - drawn as a line."""
    F = np.asarray(F, dtype=np.int64)
    m = len(F)
    U = F.ravel()
    V = F[:, [1, 2, 0]].ravel()
    n = int(F.max()) + 1 if m else 1
    key = U * n + V
    okey = V * n + U
    o = np.argsort(key)
    pos = np.searchsorted(key[o], okey)
    pos = np.minimum(pos, len(key) - 1)
    hit = key[o][pos] == okey
    other = np.where(hit, o[pos] // 3, -1)
    me = np.repeat(np.arange(m), 3)
    out = ~hit | (rid[me] != rid[np.maximum(other, 0)])
    return out.reshape(m, 3)


def carry_regions(P, F, rid, P2, F2, used):
    """Faces (rid per triangle of P, F) for a coarsened copy (P2, F2) whose
    points are the points used[] of P: each triangle of the copy takes the
    face of the original triangle at one of its corners that faces the same
    way best (exact - no search in space)."""
    nF = len(F)
    order = np.argsort(F.ravel(), kind="stable")
    tri = order // 3
    start = np.concatenate([[0], np.cumsum(np.bincount(F.ravel(), minlength=len(P)))])
    n0 = face_normals(P, F)
    n2 = face_normals(P2, F2)
    best = np.full(len(F2), -2.0)
    out = np.zeros(len(F2), dtype=np.int64)
    for j in range(3):
        v = used[F2[:, j]]
        cnt = start[v + 1] - start[v]
        rep = np.repeat(np.arange(len(F2)), cnt)
        pos = np.repeat(start[v] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())
        t = tri[pos]
        s = (n0[t] * n2[rep]).sum(1)
        o = np.lexsort((-s, rep))
        rep, t, s = rep[o], t[o], s[o]
        first = np.concatenate([[True], rep[1:] != rep[:-1]])
        rep, t, s = rep[first], t[first], s[first]
        b = s > best[rep]
        best[rep[b]] = s[b]
        out[rep[b]] = rid[t[b]]
    return np.unique(out, return_inverse=True)[1] if nF else out


def picked_triangles(P, F, picks, pick_mesh=None, h=1.0):
    """Triangles of (P, F) inside the faces the user picked. The picks were
    clicked on pick_mesh (the light pick-preview mesh) - faces are found there
    and carried over, so the result is exactly what the user saw."""
    if pick_mesh is None:
        Pl, Fl, rl = P, F, face_regions(P, F)
    else:
        Pl, Fl = pick_mesh[0], pick_mesh[1]
        rl = pick_mesh[2] if len(pick_mesh) > 2 and pick_mesh[2] is not None else face_regions(Pl, Fl)
    if pick_mesh is not None and len(pick_mesh) > 3 and pick_mesh[3] is not None:
        sl = np.asarray(pick_mesh[3], dtype=bool)      # selection as shown in the pick view
    else:
        Pl, Fl, rl, sl = apply_picks(Pl, Fl, rl, picks)
    if not sl.any():
        return np.zeros(len(F), dtype=bool)
    if len(Fl) == len(F) and np.array_equal(Fl, F) and np.array_equal(Pl, P):
        return sl
    return transfer_selection(Pl, Fl, sl, P, F, h)


def lowpoly_pyramids(P, F, normals, facet, roughness, factor, min_height=0.0, angle_deg=0.0,
                     keep=None, hcap=None, randomness=0.0, seed=777, smooth_sag=0.0, log=None,
                     plain_tol=0.01):
    """Pyramid grid built directly as flat facets: the points of the fine
    mesh that share a grid cell's apex (or a grid corner) and are joined by
    an existing edge become ONE point - few triangles, flat sides.
    randomness 0 = regular pyramids, 1 = faceted rock: apexes and corners
    shifted sideways and their heights varied at random (still flat facets)."""
    n = len(P)
    dead, E = smoothed_dead_axis(P, F, normals)
    role = np.zeros(n, dtype=np.int64)
    gkey = np.zeros(n, dtype=np.int64)
    OFF = 1 << 20
    r = math.radians(angle_deg)
    ca, sa = math.cos(r), math.sin(r)
    for da in (0, 1, 2):
        idx = np.nonzero(dead == da)[0]
        if not len(idx):
            continue
        live = [ax for ax in (0, 1, 2) if ax != da]
        ur, vr = P[idx, live[0]], P[idx, live[1]]
        u, v = ur * ca + vr * sa, -ur * sa + vr * ca
        cu, cv = np.floor(u / facet), np.floor(v / facet)
        ku, kv = np.round(u / facet), np.round(v / facet)
        ju = jv = qu = qv = 0.0
        if randomness > 0:                      # irregular grid: apexes / corners shifted
            ju = randomness * 0.35 * (hash01(cu, cv, da, 1, seed=seed) * 2 - 1)
            jv = randomness * 0.35 * (hash01(cu, cv, da, 2, seed=seed) * 2 - 1)
            qu = randomness * 0.3 * (hash01(ku, kv, da, 3, seed=seed) * 2 - 1)
            qv = randomness * 0.3 * (hash01(ku, kv, da, 4, seed=seed) * 2 - 1)
        dc = np.hypot(u - (cu + 0.5 + ju) * facet, v - (cv + 0.5 + jv) * facet)
        dk = np.hypot(u - (ku + qu) * facet, v - (kv + qv) * facet)
        apex = dc < dk
        role[idx] = apex
        su = np.where(apex, cu, ku).astype(np.int64) + OFF // 2
        sv = np.where(apex, cv, kv).astype(np.int64) + OFF // 2
        gkey[idx] = ((da * 2 + apex) * OFF + su) * OFF + sv
    allowed = np.ones(n, dtype=bool) if keep is None else ~keep   # holes / sharp edges stay single
    F, lab = collapse_groups(F, n, gkey, allowed, normals=normals)
    roots, inv = np.unique(lab, return_inverse=True)
    g = len(roots)
    cnt = np.bincount(inv, minlength=g).astype(np.float64)
    sp = np.zeros((g, 3))
    sn = np.zeros((g, 3))
    np.add.at(sp, inv, P)
    np.add.at(sn, inv, normals)
    cf = np.bincount(inv, weights=factor, minlength=g) / cnt
    grole = np.zeros(g)
    np.maximum.at(grole, inv, role)
    sp /= cnt[:, None]
    sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-9)
    if randomness > 0:                          # rock: every apex / corner its own height
        rk = hash01(gkey[roots], 5, seed=seed)
        h = np.where(grole > 0, roughness * (1 - 0.45 * randomness * rk),
                     min_height + 0.3 * randomness * roughness * rk) * cf
    else:
        h = np.where(grole > 0, roughness, min_height) * cf
    if hcap is not None:                          # narrow gaps: never grow into the other side
        gcap = np.full(g, np.inf)
        np.minimum.at(gcap, inv, hcap)
        h = np.minimum(h, gcap)
    Pn = sp + sn * h[:, None]
    Fn = drop_degenerate(inv[F])
    gkeep = None
    if keep is not None:
        gkeep = np.zeros(g, dtype=bool)
        np.logical_or.at(gkeep, inv, keep)
    # tiny leftover edges (where a group could not merge completely) - safely
    keepP = Pn[gkeep] if gkeep is not None else None
    Pn, Fn, _ = collapse_edges(Pn, Fn, facet * 0.2, facet * 1.5, 0.1 * facet, frozen=gkeep)
    if gkeep is not None:
        gkeep = _rows_in(Pn, keepP)          # points were removed: find the kept ones again (they did not move)
    if gkeep is not None and gkeep.any():
        # the smooth parts (hole walls, bands along edges) still have the fine
        # working mesh: thin it out there only - the textured points never
        # move, flat bands stay exactly flat, curved walls move <= 0.01 mm
        Pn, Fn, _ = collapse_fast(Pn, Fn, facet * 1.5, facet * 3.0, plain_tol, frozen=~gkeep, max_passes=40)
        # big parts with mostly plain surface: still over the face budget that
        # keeps the STEP usable in CAD -> thin the plain curved walls a bit
        # more (flat faces stay exactly flat whatever the tolerance)
        for tl in (0.02, 0.04):
            if len(Fn) <= FACE_BUDGET or tl <= plain_tol:
                break
            n0 = len(Fn)
            fz = ~_rows_in(Pn, keepP)
            Pn, Fn, _ = collapse_fast(Pn, Fn, facet * 1.5, facet * 3.0, tl, frozen=fz, max_passes=40)
            if log:
                log("    plain areas thinned more (within %.2f mm): %d -> %d triangles" % (tl, n0, len(Fn)))
        if smooth_sag > 0:
            # untextured curved walls / rounds: finer where 1-2 mm flat triangles show
            Pn, Fn, _ = refine_smooth(Pn, Fn, _rows_in(Pn, keepP), smooth_sag, log=log)
    return Pn, Fn


def _rows_in(A, B):
    """bool per row of A: the exact same point is a row of B."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    vt = np.dtype((np.void, 24))
    return np.isin(A.view(vt).ravel(), B.view(vt).ravel())

# ----------------------------------------------------------------------
# Apply
# ----------------------------------------------------------------------
def edge_faces(F):
    """For every edge with exactly two faces: (edges, face0, face1)."""
    E, inv = unique_edges(F)
    cnt = np.bincount(inv, minlength=len(E))
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    two = np.nonzero(cnt == 2)[0]
    return E[two], order[starts[two]] // 3, order[starts[two] + 1] // 3


def crease_edges(P, F, angle_deg=30.0):
    """Sharp edges of the part: faces meeting at more than angle_deg."""
    E, f0, f1 = edge_faces(F)
    n = face_normals(P, F)
    sharp = (n[f0] * n[f1]).sum(1) < math.cos(math.radians(angle_deg))
    return E, f0, f1, sharp


def distance_to(P, E, seeds, limit):
    """Distance along the mesh edges from the seed points (inf beyond limit)."""
    d = np.full(len(P), np.inf)
    d[seeds] = 0.0
    if not len(E):
        return d
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    a, b = E[:, 0], E[:, 1]
    for _ in range(10000):
        old = d.copy()
        np.minimum.at(d, a, d[b] + L)
        np.minimum.at(d, b, d[a] + L)
        d[d > limit] = np.inf
        if np.array_equal(d, old):
            break
    return d


def edge_factor(P, F, margin, angle_deg=30.0):
    """1 = full texture, 0 = untouched: the texture fades out towards the
    sharp edges of the part, so edges stay straight and crisp for CAD."""
    E, _, _, sharp = crease_edges(P, F, angle_deg)
    seeds = np.unique(E[sharp])
    if margin <= 0 or not len(seeds):
        return np.ones(len(P)), len(seeds)
    Ea, _ = unique_edges(F)
    d = distance_to(P, Ea, seeds, margin)
    # first half of the margin stays exactly flat (an exact plane next to an
    # edge / hole - lets CAD write holes as true cylinders), then fade in
    t = np.clip((np.where(np.isfinite(d), d, margin) - 0.5 * margin) / (0.5 * margin), 0.0, 1.0)
    return t * t * (3 - 2 * t), len(seeds)


def _circle_fit(X):
    """Least-squares circle through 2D points: (centre, radius, rms)."""
    A = np.column_stack([2 * X, np.ones(len(X))])
    b = (X * X).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = math.sqrt(max(sol[2] + c @ c, 0.0))
    res = np.linalg.norm(X - c, axis=1) - r
    return c, r, float(np.sqrt((res * res).mean()))


def find_holes(P, F, max_width=50.0, tol=0.05, angle_deg=30.0):
    """Holes = smooth walls (bounded by sharp edges) that run all the way
    around an axis and face inwards: round holes, slots, rounded cut-outs
    up to max_width across. Returns (point mask, list of (kind, size text))."""
    E, f0, f1, sharp = crease_edges(P, F, angle_deg)
    lab = components(len(F), f0[~sharp], f1[~sharp])
    roots, rid = np.unique(lab, return_inverse=True)
    nrm = face_normals(P, F)
    area = np.linalg.norm(face_normals(P, F, unit=False), axis=1) / 2
    cen = P[F].mean(1)
    order = np.argsort(rid, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(rid))])
    mask = np.zeros(len(P), dtype=bool)
    holes = []
    for k in range(len(roots)):
        fs = order[bounds[k]:bounds[k + 1]]
        if len(fs) < 8:
            continue
        N, w = nrm[fs], area[fs]
        M = (N * w[:, None]).T @ N / max(w.sum(), 1e-300)
        ev, evec = np.linalg.eigh(M)              # ascending
        if ev[0] > 0.02 or ev[1] < 0.1:           # not a straight wall (plane / sphere / free-form)
            continue
        ax = evec[:, 0]
        u = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        V = np.unique(F[fs])
        X = np.column_stack([P[V] @ u, P[V] @ v])
        ext = X.max(0) - X.min(0)
        if ext.max() > max_width:
            continue
        N2 = np.column_stack([N @ u, N @ v])
        nang = np.degrees(np.arctan2(N2[:, 1], N2[:, 0]))
        if len(np.unique(np.floor((nang + 180) / 10).astype(int))) < 27:   # wall not all around
            continue
        C2 = np.column_stack([cen[fs] @ u, cen[fs] @ v])
        C2 = C2 - (C2 * w[:, None]).sum(0) / w.sum()
        if ((C2 * N2).sum(1) * w).sum() >= 0:     # facing outwards = a boss / pin, not a hole
            continue
        c, r, rms = _circle_fit(X)
        mask[V] = True
        if rms <= max(tol, 0.02 * r):
            holes.append(("round", r, "d%.1f" % (2 * r)))
        else:
            holes.append(("slot", ext.max(), "%.1fx%.1f" % (ext.max(), ext.min())))
    return mask, holes


def clearance(P, N, radius, chunk=4000, only=None):
    """Free space in front of every point (along its outward normal) up to
    `radius`: distance to the nearest point of a surface facing back at it
    (the other side of a narrow gap / slot, or the wall of an inner corner); inf if
    there is none within radius. Grid hash, no extra libraries."""
    n = len(P)
    out = np.full(n, np.inf)
    if n == 0 or radius <= 0:
        return out
    key3 = np.floor((P - P.min(0)) / radius).astype(np.int64)
    dims = key3.max(0) + 3
    def kid(k):
        return ((k[:, 0] + 1) * dims[1] + (k[:, 1] + 1)) * dims[2] + (k[:, 2] + 1)
    key = kid(key3)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    r2 = radius * radius
    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    query = np.arange(n) if only is None else np.nonzero(only)[0]
    for s0 in range(0, len(query), chunk):
        idx = query[s0:s0 + chunk]
        best = np.full(len(idx), np.inf)
        for o in offs:
            nk = kid(key3[idx] + np.array(o))
            lo = np.searchsorted(ks, nk, "left")
            hi = np.searchsorted(ks, nk, "right")
            cnt = hi - lo
            if not cnt.any():
                continue
            rep = np.repeat(np.arange(len(idx)), cnt)
            start = np.repeat(lo - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
            q = order[start + np.arange(cnt.sum())]
            p = idx[rep]
            d = P[q] - P[p]
            dd = (d * d).sum(1)
            fwd = (d * N[p]).sum(1)
            lat2 = dd - fwd * fwd
            dot = (N[q] * N[p]).sum(1)
            facing = (fwd > 0) & (dot < -0.3) & (lat2 < (1.5 * fwd) ** 2 + 0.0625 * r2)
            # inner corner (floor meets wall, tight inner round): each point
            # lies in front of the other - outward growth there folds the
            # surface over itself, so the height fades towards the corner
            dl = np.sqrt(dd)
            corner = (fwd > 0.2 * dl) & ((-d * N[q]).sum(1) > 0.2 * dl) & (dot < 0.6)
            ok = (dd < r2) & (facing | corner)
            if ok.any():
                np.minimum.at(best, rep[ok], np.sqrt(dd[ok]))
        out[idx] = best
    return out


def flatten_planes(P, F, tol, angle_deg=30.0, min_faces=8):
    """Flat faces of the part, bounded by sharp edges, made exactly flat
    again (the remesh leaves them up to `tol` off): every point goes onto
    the fitted plane of each flat face it touches - points on an edge
    between two flat faces go onto their intersection line, corners onto
    the corner point. Returns (P, number of flat faces)."""
    E, f0, f1, sharp = crease_edges(P, F, angle_deg)
    lab = components(len(F), f0[~sharp], f1[~sharp])
    roots, rid = np.unique(lab, return_inverse=True)
    nf = face_normals(P, F, unit=False)
    area = np.linalg.norm(nf, axis=1)
    nrm = nf / np.maximum(area, 1e-300)[:, None]
    g = len(roots)
    cnt = np.bincount(rid, minlength=g)
    sn = np.zeros((g, 3))
    np.add.at(sn, rid, nf)
    n = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-300)
    cen = P[F].mean(1)
    w = np.bincount(rid, weights=area, minlength=g)
    d = np.bincount(rid, weights=area * (cen * n[rid]).sum(1), minlength=g) / np.maximum(w, 1e-300)
    # a region is flat if every face points the same way and every point is near the plane
    cosmin = np.ones(g)
    np.minimum.at(cosmin, rid, (nrm * n[rid]).sum(1))
    vr = np.repeat(rid, 3)
    vv = F.ravel()
    dev = np.zeros(g)
    np.maximum.at(dev, vr, np.abs((P[vv] * n[vr]).sum(1) - d[vr]))
    flat = (cnt >= min_faces) & (cosmin > math.cos(math.radians(6))) & (dev <= 2 * tol)
    if not flat.any():
        return P, 0
    sel = flat[vr]
    pr = np.unique(np.column_stack([vv[sel], vr[sel]]), axis=0)     # (point, flat region)
    eps = 1e-4
    A = np.zeros((len(P), 3, 3))
    b = np.zeros((len(P), 3))
    nn = n[pr[:, 1]]
    np.add.at(A, pr[:, 0], nn[:, :, None] * nn[:, None, :])
    np.add.at(b, pr[:, 0], nn * d[pr[:, 1]][:, None])
    idx = np.unique(pr[:, 0])
    A = A[idx] + eps * np.eye(3)
    b = b[idx] + eps * P[idx]
    Pn = P.copy()
    Pn[idx] = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    move = np.linalg.norm(Pn - P, axis=1)
    Pn[move > 2 * tol] = P[move > 2 * tol]                   # never a big jump
    bad = (face_normals(Pn, F) * nrm).sum(1) < 0.5             # no flipped triangle
    if bad.any():
        Pn[F[bad].ravel()] = P[F[bad].ravel()]
    return Pn, int(flat.sum())

REGIONS = {"all": "all faces", "outside": "outside (inner walls smooth)", "top": "top faces",
           "picked": "picked faces",
           "bottom": "bottom faces", "sides": "side walls"}


def apply_texture(P, F, o, log=print):
    """P, F: remeshed (even) mesh. o: dict of options. Returns (P, F)."""
    pat = o["pattern"]
    family = PATTERNS[pat][1]
    cell = o["cell"]
    facet = o["facet"] if o["facet"] > 0 else cell
    lo = min(o["min_height"], o["roughness"])
    hi = o["roughness"]
    center = ((P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2)
    N = vertex_normals(P, F)
    me = min_adjacent_edge(P, F)
    factor = np.ones(len(P))
    region = o.get("region") or ("outside" if o.get("inner_wall") else "all")
    pick_in = None
    if region == "outside":
        factor *= inner_wall_factor(P, N, center, sharp=(family == "even"))
    elif region == "picked":                    # faces the user clicked in the preview
        sel = o.get("pick_sel")                    # precomputed (preview cache)
        if sel is None or len(sel) != len(F):
            sel = picked_triangles(P, F, o.get("picks", []), o.get("pick_mesh"), 0.5 * o["cell"])
        allin = np.ones(len(P), dtype=bool)        # point inside a picked face (not on its border)
        for k in range(3):
            np.logical_and.at(allin, F[:, k], sel)
        factor *= allin
        pick_in = allin
    elif region in ("top", "bottom", "sides"):
        nz = N[:, 2]
        t = {"top": (nz - 0.35) / 0.3, "bottom": (-nz - 0.35) / 0.3,
             "sides": 1.0 - (np.abs(nz) - 0.55) / 0.3}[region]
        t = np.clip(t, 0.0, 1.0)
        factor *= t * t * (3 - 2 * t)
    off = factor <= 1e-6 if region != "all" else None   # faces left out by "Texture on"
    if region != "all":
        log("    texture only on: %s (%d of %d points stay smooth)"
            % (REGIONS.get(region, region), int((factor < 0.5).sum()), len(P)))
    calm = o.get("calm")
    if calm is not None and len(calm):           # spots where the texture crossed itself: smooth there
        r = float(o.get("calm_radius", facet))
        dmin = np.full(len(P), np.inf)
        C = np.asarray(calm, dtype=np.float64).reshape(-1, 3)
        for i in range(0, len(C), 64):
            d = np.sqrt(((P[:, None, :] - C[None, i:i + 64, :]) ** 2).sum(2)).min(1)
            dmin = np.minimum(dmin, d)
        t = np.clip((dmin - r) / r, 0.0, 1.0)
        factor *= t * t * (3 - 2 * t)
        calm_keep = dmin <= r                     # exact there: no facet planes through the corner
    else:
        calm_keep = None
    # faces the user picked by hand get the texture even if they are a hole or
    # a tight round: an explicit pick wins over the automatic "keep smooth" rules
    chosen = pick_in if pick_in is not None else np.zeros(len(P), dtype=bool)
    hybrid = bool(o.get("hybrid")) and pick_in is not None
    if o["corner_radius"] > 0 and not hybrid:      # (picked faces: the pick wins anyway)
        cf = corner_factor(curvature(P, F, N, me), o["corner_radius"])
        cf[chosen] = 1.0
        log("    texture faded in %d points (rounded tighter than R %.1f mm)"
            % (int((cf < 0.99).sum()), o["corner_radius"]))
        factor *= cf

    keep = np.zeros(len(P), dtype=bool)              # points that must not move or merge
    if o.get("keep_holes") or o.get("edge_margin", 0) > 0:
        P, nflat = flatten_planes(P, F, max(0.03, 0.05 * cell))
        if nflat:
            log("    %d flat faces made exactly flat again (clean planes for CAD)" % nflat)
    if o.get("keep_holes") and not hybrid:          # picked faces: unpicked holes stay as they are anyway
        hm, holes = find_holes(P, F, tol=max(0.03, 0.05 * cell))
        if (hm & chosen).any():
            log("    picked faces on holes / slots get the texture anyway (%d points)" % int((hm & chosen).sum()))
            hm &= ~chosen
        if len(holes):
            log("    holes kept smooth: %d (%s)" % (len(holes), ", ".join(
                h[2] for h in sorted(holes, key=lambda h: h[1])[:12]) + (" ..." if len(holes) > 12 else "")))
        factor[hm] = 0.0
        keep |= hm
    if o.get("edge_margin", 0) > 0:
        ef, nseed = edge_factor(P, F, o["edge_margin"])
        factor *= ef
        keep |= ef < 1e-3
        log("    clean edges: texture fades out within %.1f mm of %d sharp-edge points"
            % (o["edge_margin"], nseed))
        if pick_in is not None and pick_in.any() and not pick_in.all():
            # the border of the picked faces is an edge too: the texture fades
            # out towards it instead of stopping in a step
            mg = o["edge_margin"]
            Ea, _ = unique_edges(F)
            d = distance_to(P, Ea, np.nonzero(~pick_in)[0], mg)
            t = np.clip((np.where(np.isfinite(d), d, mg) - 0.5 * mg) / (0.5 * mg), 0.0, 1.0)
            factor *= t * t * (3 - 2 * t)
            keep |= t < 1e-3
            log("    clean edges also along the border of the picked faces")

    # narrow gaps / slots / acute inner corners: the texture on both sides
    # grows outwards and would meet - each side gets at most 40 % of the gap
    gap = clearance(P, N, 2.5 * hi + cell, only=factor > 0)
    hcap = np.where(np.isfinite(gap), 0.4 * gap, np.inf)
    nlim = int(((hcap < hi) & (factor > 0)).sum())
    if nlim:
        log("    narrow gaps / inner corners: texture height limited on %d points (no folds)" % nlim)
    if off is not None:                              # faces left out (not picked...) stay exactly as they were
        keep |= off
    if calm_keep is not None:
        keep |= calm_keep
    if pat == "pyramid-lowpoly":
        return lowpoly_pyramids(P, F, N, facet, hi, factor, lo, o["angle"], keep=keep, hcap=hcap,
                                randomness=o.get("randomness", 0.0), seed=o["seed"],
                                smooth_sag=o.get("smooth_sag", SMOOTH_SAG), log=log,
                                plain_tol=0.002 if hybrid else 0.01)
    if pat == "bricks":
        # cut the brick outlines in now - after every fade / keep rule was
        # worked out on the even mesh (its tiny new edges would look like
        # tight rounds); the new points get those values interpolated
        P, F, (factor, hcap, keep) = cut_brick_joints(
            P, F, facet, o["angle"], center, active=factor > 1e-6,
            carry=((factor, "lerp"), (hcap, "min"), (keep, "and")), log=log,
            rnd=o.get("randomness", 0.0), seed=o["seed"])
        N = vertex_normals(P, F)
        me = min_adjacent_edge(P, F)
    sp = mirror_position(P, center, o["mirror_x"], o["mirror_y"]) if (o["mirror_x"] or o["mirror_y"]) else P
    jitter = o["jitter"]
    if pat == "checker":
        n01, jscale, jitter = checkerboard(sp, facet), facet, 0.0
    elif pat == "blocky":
        n01, jscale = sharpen(blocky_noise(sp, facet, o["seed"], 1000), o["sharpness"]), facet
    elif pat == "noise":
        grain = o["facet"] if o["facet"] > 0 else 2.0
        n01, jscale = sharpen(fractal_noise(sp, grain, o["seed"], 1000, o["octaves"]), o["sharpness"]), grain
    elif pat == "pyramid":
        n01, jscale = sharpen_grid(pyramid_3d(P, N, facet), o["sharpness"]), facet
    elif pat == "stripes":
        n01, jscale = sharpen_grid(stripes(P, facet, o["angle"], center), o["sharpness"]), facet
    elif pat == "bricks":
        dead, _ = smoothed_dead_axis(P, F, N)
        n01, jscale = bricks(P, dead, facet, o["angle"], center, o.get("randomness", 0.0), o["seed"]), facet
    else:
        raise ValueError("unknown pattern")
    h = np.minimum((lo + n01 * (hi - lo)) * factor, hcap)
    cap = me * o["max_height_ratio"]                # no spikes on small triangles
    if pat == "bricks":                             # flat brick faces cut exactly: small triangles there are no spikes
        cap = np.full(len(P), np.inf)
    clamped = h > cap
    if clamped.any():
        log("    height limited on %d points (small triangles - no spikes)" % int(clamped.sum()))
        if pat == "checker":
            mid = (lo + hi) / 2.0 * factor
            low = clamped & (cap < mid)
            h = np.where(low, np.minimum(lo * factor, cap), np.minimum(h, cap))
        else:
            h = np.minimum(h, cap)
    nx, ny, nz = N[:, 0], N[:, 1], N[:, 2]
    sign = np.where(nz >= 0, 1.0, -1.0)
    a = -1.0 / (sign + nz)
    b = nx * ny * a
    tU = np.stack([1.0 + sign * nx * nx * a, sign * b, -sign * nx], axis=1)
    tV = np.stack([b, sign + ny * ny * a, -ny], axis=1)
    if jitter > 0:
        ju = (rand01_position(sp, o["seed"], 2000) * 2 - 1) * jitter * jscale * factor
        jv = (rand01_position(sp, o["seed"], 3000) * 2 - 1) * jitter * jscale * factor
        # sideways: at most 0.3 x the shortest edge at the point - a bigger
        # shift folds triangles over each other (self-intersecting surface)
        jcap = me * 0.3
        ju, jv = np.clip(ju, -jcap, jcap), np.clip(jv, -jcap, jcap)
    else:
        ju = jv = np.zeros(len(P))
    Pout = P + N * h[:, None] + tU * ju[:, None] + tV * jv[:, None]
    if pat == "bricks":
        # brick faces and joint floors are flat: merge their small triangles
        # (each point stays within tol of all its planes - outlines stay sharp)
        n0 = len(F)
        keepP = Pout[keep]
        Pout, F, _ = collapse_fast(Pout, F, facet, 2.5 * facet, 0.002 if hybrid else 0.01, max_passes=40)
        keep = _rows_in(Pout, keepP)
        log("    flat brick faces merged: %d -> %d triangles" % (n0, len(F)))
    if o.get("smooth_sag", SMOOTH_SAG) > 0 and keep.any():
        # fine patterns: the plain areas already have small triangles - only
        # the tightest rounds get finer, at most a quarter more faces
        Pout, F, _ = refine_smooth(Pout, F, keep, 2 * o.get("smooth_sag", SMOOTH_SAG), log=log,
                                   max_growth=0.25)
    return Pout, F
