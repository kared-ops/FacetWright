# ======================================================================
# sew - joins a "surface soup" into closed shells: meshes exported from
# CAD surfaces (each surface triangulated on its own) whose patches only
# TOUCH along their borders - the points of neighbouring patches do not
# match, so every seam is an open edge.
#
# Only OPEN (border) edges and points ever change; closed areas are never
# touched. In rounds, with a slowly growing tolerance:
#   1. border points closer than tol are merged into one point;
#   2. a border point lying ON another border edge (a "T-junction": the
#      other surface had more points along the same seam) splits that edge,
#      so both sides of the seam get the same points.
# What stays open afterwards (real gaps, missing surfaces) is left to the
# normal repair (it fills the remaining holes).
# Pure numpy.
# ======================================================================
import math

import numpy as np

import texture as tx

SEW_TOLS = (1e-4, 5e-4, 2e-3, 0.01, 0.03, 0.1)    # mm, tried in this order


def open_sides(F):
    """(face, side) of every border edge: side k runs F[f,k] -> F[f,k+1]."""
    E, inv = tx.unique_edges(F)
    cnt = np.bincount(inv, minlength=len(E))
    s = np.nonzero(cnt[inv] == 1)[0]
    return s // 3, s % 3


def _border_loops(P, F, f, k):
    """Label of the border chain each point belongs to (points not on a
    border: their own index)."""
    return tx.components(len(P), F[f, k], F[f, (k + 1) % 3])


def _merge_close(P, F, tol, cross_only=False):
    """Border points within tol of each other become one point (at their
    mean). cross_only: only points of two DIFFERENT border chains (bridges a
    gap between two surfaces, never shrinks one surface's own border).
    Returns (P, F, number of points merged)."""
    f, k = open_sides(F)
    if not len(f):
        return P, F, 0
    bv = np.unique(np.concatenate([F[f, k], F[f, (k + 1) % 3]]))
    i, j = tx._pairs_within(P[bv], P[bv], tol)
    keep = (i < j)
    if cross_only:
        loop = _border_loops(P, F, f, k)
        keep &= loop[bv[i]] != loop[bv[j]]
    i, j = i[keep], j[keep]
    d = np.linalg.norm(P[bv[i]] - P[bv[j]], axis=1)
    i, j, d = i[d <= tol], j[d <= tol], d[d <= tol]
    if not len(i):
        return P, F, 0
    if cross_only:                        # each point joins only its nearest partner (no chains across a wall)
        o = np.lexsort((d, i))
        first = np.concatenate([[True], i[o][1:] != i[o][:-1]])
        i, j = i[o][first], j[o][first]
    lab = tx.components(len(bv), i, j)
    moved = lab != np.arange(len(bv))
    # the merged point sits at the mean of its group (moves at most ~tol)
    P = P.copy()
    cnt = np.bincount(lab, minlength=len(bv)).astype(np.float64)
    for ax in range(3):
        P[bv, ax] = (np.bincount(lab, weights=P[bv, ax], minlength=len(bv)) / np.maximum(cnt, 1))[lab]
    target = np.arange(len(P))
    target[bv] = bv[lab]
    F = tx.drop_degenerate(target[F])
    return P, F, int(moved.sum())


def _split_tjunctions(P, F, tol, cross_only=False):
    """Border points lying on another border edge (closer than tol, not near
    its ends) are put into that edge. cross_only: only edges of a different
    border chain. Returns (F, number of splits)."""
    f, k = open_sides(F)
    if not len(f):
        return F, 0
    a, b = F[f, k], F[f, (k + 1) % 3]
    loop = _border_loops(P, F, f, k) if cross_only else None
    bv = np.unique(np.concatenate([a, b]))
    L = np.linalg.norm(P[b] - P[a], axis=1)
    # sample points along the border edges -> candidate (point, edge) pairs
    h = max(4 * tol, float(L.sum()) / 400000.0, 1e-6)
    ns = np.maximum(np.ceil(L / h).astype(np.int64), 1) + 1
    eid = np.repeat(np.arange(len(f)), ns)
    t = (np.arange(len(eid)) - np.repeat(np.cumsum(ns) - ns, ns)) / (ns[eid] - 1)
    S = P[a[eid]] + t[:, None] * (P[b[eid]] - P[a[eid]])
    pi, sj = tx._pairs_within(P[bv], S, 0.5 * h + tol)
    if not len(pi):
        return F, 0
    v, e = bv[pi], eid[sj]
    key = np.unique(v * len(f) + e)                  # each (point, edge) once
    v, e = key // len(f), key % len(f)
    ok = (v != a[e]) & (v != b[e])
    if cross_only:
        ok &= loop[v] != loop[a[e]]
    v, e = v[ok], e[ok]
    d = P[b[e]] - P[a[e]]
    tt = ((P[v] - P[a[e]]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300)
    dist = np.linalg.norm(P[a[e]] + tt[:, None] * d - P[v], axis=1)
    inner = (tt * L[e] > tol) & ((1 - tt) * L[e] > tol)       # near an end: merging handles it
    ok = (dist <= tol) & inner & (tt > 0) & (tt < 1)
    v, e, tt = v[ok], e[ok], tt[ok]
    if not len(v):
        return F, 0
    # one split edge per triangle per round (the others follow next round)
    fe = f[e]
    order = np.lexsort((tt, e))
    v, e, tt, fe = v[order], e[order], tt[order], fe[order]
    first_e = {}
    for ee, ff in zip(e.tolist(), fe.tolist()):
        if ff not in first_e:
            first_e[ff] = ee
    take = np.array([first_e[ff] == ee for ee, ff in zip(e.tolist(), fe.tolist())], dtype=bool)
    v, e = v[take], e[take]
    keep = np.ones(len(F), dtype=bool)
    new = []
    starts = np.nonzero(np.concatenate([[True], e[1:] != e[:-1]]))[0]
    ends = np.concatenate([starts[1:], [len(e)]])
    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        ee = int(e[s0])
        fi, ki = int(f[ee]), int(k[ee])
        A, B, C = int(F[fi, ki]), int(F[fi, (ki + 1) % 3]), int(F[fi, (ki + 2) % 3])
        chain = [A] + [int(x) for x in v[s0:s1]] + [B]
        for p, q in zip(chain[:-1], chain[1:]):
            new.append((p, q, C))
        keep[fi] = False
    F2 = np.vstack([F[keep], np.array(new, dtype=np.int64).reshape(-1, 3)])
    return tx.drop_degenerate(F2), int(len(v))


GAP_TOLS = (0.15, 0.2)                          # mm: bridging real gaps between surfaces


def sew_patches(P, F, tols=SEW_TOLS, max_tol=None, max_gap=None, log=None):
    """Joins touching surface patches into closed shells (see the module
    notes). max_tol: largest tolerance for seams (default: 0.2 % of the part
    size, at most 0.1 mm). max_gap: then real gaps up to this wide are
    bridged, only between two DIFFERENT border chains (default: 1 % of the
    part size, at most 0.2 mm; 0 = never). Returns (P, F, report dict)."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    size = float(np.ptp(P, axis=0).max()) if len(P) else 1.0
    if max_tol is None:
        max_tol = min(0.1, 0.002 * size)
    if max_gap is None:
        max_gap = min(0.2, 0.01 * size)
    P, F = tx.weld(P, F, 1e-9 * max(1.0, float(np.abs(P).max())))   # exact duplicates
    n0 = len(open_sides(F)[0])
    merged = splits = 0
    used = 0.0
    steps = [(t, False) for t in tols if t <= max_tol + 1e-12] + \
            [(t, True) for t in GAP_TOLS if max_tol < t <= max_gap + 1e-12]
    for tol, cross in steps:
        if not len(open_sides(F)[0]):
            break
        used = tol
        for _ in range(12):
            P, F, m = _merge_close(P, F, tol, cross)
            F, s = _split_tjunctions(P, F, tol, cross)
            merged += m
            splits += s
            if not (m or s):
                break
    # drop points no triangle uses any more
    usedv = np.zeros(len(P), dtype=bool)
    usedv[F.ravel()] = True
    remap = np.cumsum(usedv) - 1
    P, F = P[usedv], remap[F]
    n1 = len(open_sides(F)[0])
    rep = dict(open_before=n0, open_after=n1, merged=merged, splits=splits, tol=used)
    if log:
        log("    sewing touching surfaces: open edges %d -> %d (%d points joined, %d seam points "
            "added, tolerance %.4g mm)" % (n0, n1, merged, splits, used))
    return P, F, rep


def looks_like_patches(P, F, a=None):
    """True when the mesh is a soup of open surface patches worth sewing:
    many open edges and more than one piece."""
    import meshcore as mc
    a = a or mc.analyse(P, F)
    return a["open_edges"] > 0 and len(a["bodies"]) > 1 and \
        sum(1 for b in a["bodies"] if not b["closed"]) >= 2
