# ======================================================================
# holes - "clean round holes": round holes of a faceted mesh become TRUE
# cylinders in the STEP.
#
#   1. find full-round holes (concave cylinders, >= 16 facets per turn)
#      whose ends lie on flat faces square to the axis: through holes, and
#      blind holes with a flat bottom;
#   2. fill them in the mesh (the facets of the hole wall and bottom are
#      removed, the openings closed with flat caps);
#   3. the CAD kernel (kernel_ops.py "holes") cuts an exact cylinder of the
#      fitted radius back in - one round face per hole, exact circular
#      edges, the flat face around it keeps one clean round opening.
#
# Holes that do not fit this (countersunk / chamfered rims, holes that cut
# into each other, rims on a slope) are left exactly as they are.
# ======================================================================
import time

import numpy as np

import adaptive as ad
import meshcore as mc


def _loops(T, region):
    """Boundary loops (vertex lists, unordered) of the face set `region`:
    half-edges of region faces whose twin face is not in the region."""
    nf = len(region)
    he = np.nonzero(np.repeat(region, 3))[0]
    tw = T.twin[he]
    out = (tw < 0) | ~region[np.maximum(tw, 0) // 3]
    he = he[out]
    if not len(he):
        return [], he
    a, b = T.he_from[he], T.he_to[he]
    import texture as tx
    lab = tx.components(int(max(a.max(), b.max())) + 1, a, b)
    loops = []
    for L in np.unique(lab[a]):
        m = lab[a] == L
        loops.append((np.unique(np.r_[a[m], b[m]]), he[m]))
    return loops, he


def find(P, F, log=print, tol=None, time_budget=60.0):
    """Holes that can be made exact. Returns (list of hole dicts, faces to
    remove (bool per face), counts dict). A hole: c (point on axis), a
    (unit axis), r, h0 < h1 (cut range along a from c), ext0 / ext1 (the
    ends that open to the outside and get a little extra length)."""
    t0 = time.time()
    P = np.asarray(P, dtype=np.float64)
    eps = mc.model_eps(P)
    scale = max(1.0, float(np.abs(P).max()))
    T = mc.Topo(P, F)
    pid = mc.planar_regions(P, F, T, eps)
    pat = ad.Patches(P, F, T, pid)
    owner = np.full(pat.npc, -1, np.int64)
    surfs = []
    ruling, rdir, el = ad._ruling_edges(P, pat)
    ad._BUDGET["end"] = t0 + time_budget
    ad._BUDGET["hit"] = False
    tolT = max(2e-4, 3e-6 * scale)
    tolC = tol if tol is not None else 0.01
    ad.find_cylinders(P, pat, owner, surfs, tolT, ruling, rdir, el, min_cov=300)
    if tolC > tolT:
        ad.find_cylinders(P, pat, owner, surfs, tolC, ruling, rdir, el, min_cov=300)
    nrm = ad.unit(mc.tri_normals(P, F))
    face_used = np.zeros(len(F), dtype=bool)
    holes = []
    why = {}

    def no(k):
        why[k] = why.get(k, 0) + 1

    for s in surfs:
        if s["type"] != "cyl" or s["sense"] > 0 or s.get("cov", 0) < np.radians(300):
            continue
        c, a, r = s["c"], ad.unit(s["a"]), float(s["r"])
        region = np.isin(pid, s["patches"])
        if (region & face_used).any():
            no("touches another hole")
            continue
        tl = max(tolC, 1e-3 * r)
        loops, _ = _loops(T, region)
        # a flat bottom (blind hole): a flat patch square to the axis that
        # lies wholly inside the circle and borders the wall
        bottom = None
        for V, hs in loops:
            tw = T.twin[hs]
            if (tw < 0).any():
                continue
            nb = np.unique(pid[tw // 3])
            for q in nb.tolist():
                fq = pid == q
                vq = np.unique(F[fq])
                dq = P[vq] - c
                hq = dq @ a
                rho = np.linalg.norm(dq - hq[:, None] * a, axis=1)
                if np.ptp(hq) <= tl and rho.max() <= r + tl and \
                        np.abs(nrm[fq] @ a).min() > 0.999:
                    bottom = fq
                    break
            if bottom is not None:
                break
        if bottom is not None:
            region = region | bottom
            loops, _ = _loops(T, region)
        if len(loops) not in (1, 2) or (bottom is None) != (len(loops) == 2):
            no("not a plain through / blind hole")
            continue
        ends, ok = [], True
        for V, hs in loops:
            d = P[V] - c
            h = d @ a
            rho = np.linalg.norm(d - h[:, None] * a, axis=1)
            if np.ptp(h) > tl or np.abs(rho - r).max() > tl:
                ok = False
                no("rim not a flat circle (slope or chamfer)")
                break
            tw = T.twin[hs]
            if (tw < 0).any() or np.abs(nrm[tw // 3] @ a).min() < 0.999:
                ok = False
                no("face around the rim not flat / square to the hole")
                break
            ends.append(float(h.mean()))
        if not ok:
            continue
        if bottom is not None:
            hb = float(((P[np.unique(F[bottom])] - c) @ a).mean())
            h_open = ends[0]
            lo_, hi_ = min(hb, h_open), max(hb, h_open)
            open_lo, open_hi = h_open < hb, h_open >= hb
        else:
            lo_, hi_ = min(ends), max(ends)
            open_lo = open_hi = True
        if hi_ - lo_ < 1e-3:
            no("too short")
            continue
        holes.append(dict(c=c, a=a, r=r, h0=lo_, h1=hi_, open0=bool(open_lo), open1=bool(open_hi),
                          faces=region))
        face_used |= region
    counts = dict(found=len(holes), skipped=why, seconds=time.time() - t0)
    return holes, face_used, counts


def check_outside(P, F, holes):
    """Each open end gets a little extra length so the cut runs clean
    through the face; only where there is nothing (no material) right
    beyond the rim. Returns the holes that pass, with e0 / e1 set."""
    import winding as wn
    keep = []
    if not holes:
        return keep
    Q, idx = [], []
    for i, H in enumerate(holes):
        H["ext"] = max(0.05, min(0.5, 0.25 * H["r"]))
        e1, e2 = ad.basis(H["a"])
        for end, sgn, hh in ((H["open0"], -1, H["h0"]), (H["open1"], 1, H["h1"])):
            if not end:
                continue
            for k in range(6):
                ang = k * np.pi / 3
                Q.append(H["c"] + H["a"] * (hh + sgn * H["ext"]) +
                         0.8 * H["r"] * (np.cos(ang) * e1 + np.sin(ang) * e2))
                idx.append(i)
    w = wn.winding_numbers(P, F, np.array(Q)) if Q else np.zeros(0)
    bad = set(np.array(idx)[np.abs(w) > 0.3].tolist()) if len(w) else set()
    for i, H in enumerate(holes):
        if i in bad:
            continue
        H["e0"] = H["h0"] - (H["ext"] if H["open0"] else 0.0)
        H["e1"] = H["h1"] + (H["ext"] if H["open1"] else 0.0)
        keep.append(H)
    return keep


def fill(P, F, holes):
    """Removes the hole faces and closes the openings with flat caps.
    Returns (P, F)."""
    rm = np.zeros(len(F), dtype=bool)
    for H in holes:
        rm |= H["faces"]
    F2 = F[~rm]
    T = mc.Topo(P, F2)
    if T.n_boundary:
        P, F2, _, _ = mc.fill_holes(P, F2, T)
    return P, F2


def tools(holes):
    """Plain data for the CAD kernel: one cylinder per hole."""
    out = []
    for H in holes:
        base = H["c"] + H["a"] * H["e0"]
        out.append(dict(base=[float(x) for x in base], dir=[float(x) for x in H["a"]],
                        r=float(H["r"]), length=float(H["e1"] - H["e0"]),
                        depth=float(H["h1"] - H["h0"])))
    return out
