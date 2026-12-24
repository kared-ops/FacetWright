# ======================================================================
# solidify - rebuilds ONE closed solid from surfaces that do not close:
# gaps between surfaces, doubled surfaces, surfaces facing any way. Used
# when sewing the seams (sew.py) cannot close the part.
#
#   1. inside / outside on a fine grid: rays along X, Y and Z through the
#      grid; along each ray the surface hits alternate outside / inside.
#      A gap or a doubled surface spoils only some rays, so a point is
#      inside when at least 2 of its 3 rays say so.
#   2. the grid is made "well-composed" (no two inside cells touching only
#      along an edge or at a corner) - then its outline is always a clean,
#      closed, manifold surface;
#   3. that outline (cell faces) is smoothed a little and every point is put
#      back onto the nearest original surface: flat faces come out flat and
#      true; sharp edges are within about one grid step.
# Pure numpy.
# ======================================================================
import math

import numpy as np

import texture as tx


def _ray_hits(P, F, h, lo, dims, axis):
    """Surface hits along rays parallel to `axis` through the centres of the
    grid columns. Returns (column id, depth) for every hit."""
    u, v = [a for a in range(3) if a != axis]
    T = P[F]
    tu, tv, tw = T[:, :, u] - lo[u], T[:, :, v] - lo[v], T[:, :, axis] - lo[axis]
    nu, nv = dims[u], dims[v]
    # plane of each triangle: w = w0 + gu * (u - u0) + gv * (v - v0)
    e1u, e1v, e1w = tu[:, 1] - tu[:, 0], tv[:, 1] - tv[:, 0], tw[:, 1] - tw[:, 0]
    e2u, e2v, e2w = tu[:, 2] - tu[:, 0], tv[:, 2] - tv[:, 0], tw[:, 2] - tw[:, 0]
    nU = e1v * e2w - e1w * e2v
    nV = e1w * e2u - e1u * e2w
    nW = e1u * e2v - e1v * e2u
    keep = np.abs(nW) > 1e-14 * (np.abs(nU) + np.abs(nV) + 1e-300)     # not edge-on to the ray
    gu = np.where(keep, -nU / np.where(keep, nW, 1.0), 0.0)
    gv = np.where(keep, -nV / np.where(keep, nW, 1.0), 0.0)
    # scanlines over grid rows (v), exact covered columns (u)
    r0 = np.clip(np.ceil(tv.min(1) / h - 0.5), 0, nv).astype(np.int64)
    r1 = np.clip(np.floor(tv.max(1) / h - 0.5), -1, nv - 1).astype(np.int64)
    nr = np.where(keep, np.maximum(r1 - r0 + 1, 0), 0)
    out_c, out_d = [], []
    tri_all = np.nonzero(nr)[0]
    for s0 in range(0, len(tri_all), 200000):
        tri = tri_all[s0:s0 + 200000]
        cnt = nr[tri]
        t = np.repeat(tri, cnt)
        row = np.arange(len(t)) - np.repeat(np.cumsum(cnt) - cnt, cnt) + r0[t]
        vc = (row + 0.5) * h
        lo_u = np.full(len(t), np.inf)
        hi_u = np.full(len(t), -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            va, vb = tv[t, a], tv[t, b]
            ua, ub = tu[t, a], tu[t, b]
            cr = (np.minimum(va, vb) <= vc) & (vc <= np.maximum(va, vb)) & (va != vb)
            x = np.where(cr, ua + (vc - va) * (ub - ua) / np.where(va != vb, vb - va, 1.0), 0.0)
            lo_u = np.where(cr, np.minimum(lo_u, x), lo_u)
            hi_u = np.where(cr, np.maximum(hi_u, x), hi_u)
        c0 = np.clip(np.ceil(lo_u / h - 0.5), 0, nu).astype(np.int64)
        c1 = np.clip(np.floor(hi_u / h - 0.5), -1, nu - 1).astype(np.int64)
        nc = np.where(np.isfinite(lo_u), np.maximum(c1 - c0 + 1, 0), 0)
        tot = int(nc.sum())
        if not tot:
            continue
        k = np.repeat(np.arange(len(t)), nc)
        col = np.arange(tot) - np.repeat(np.cumsum(nc) - nc, nc) + c0[k]
        tt = t[k]
        uc = (col + 0.5) * h
        d = tw[tt, 0] + gu[tt] * (uc - tu[tt, 0]) + gv[tt] * (vc[k] - tv[tt, 0])
        out_c.append(row[k] * nu + col)
        out_d.append(d)
    if not out_c:
        e = np.zeros(0)
        return e.astype(np.int64), e
    return np.concatenate(out_c), np.concatenate(out_d)


def occupancy(P, F, h, lo, dims):
    """Inside / outside of every grid cell by 3-axis ray voting (see notes)."""
    votes = np.zeros(dims, dtype=np.uint8)
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        col, dep = _ray_hits(P, F, h, lo, dims, axis)
        if not len(col):
            continue
        o = np.lexsort((dep, col))
        col, dep = col[o], dep[o]
        # one surface hit twice (a doubled surface, a seam shared by two
        # triangles): hits closer than 0.3 cell on one ray count once
        dup = np.concatenate([[False], (col[1:] == col[:-1]) & (dep[1:] - dep[:-1] < 0.3 * h)])
        col, dep = col[~dup], dep[~dup]
        start = np.concatenate([[True], col[1:] != col[:-1]])
        gid = np.cumsum(start) - 1
        n_in = np.bincount(gid)
        rank = np.arange(len(col)) - np.nonzero(start)[0][gid]
        ok = (n_in[gid] % 2 == 0)                      # odd number of hits: the ray leaked - no vote
        ent = ok & (rank % 2 == 0)
        idx = np.nonzero(ent)[0]
        c, d_in, d_out = col[idx], dep[idx], dep[idx + 1]
        k0 = np.clip(np.ceil(d_in / h - 0.5), 0, dims[axis]).astype(np.int64)
        k1 = np.clip(np.floor(d_out / h - 0.5), -1, dims[axis] - 1).astype(np.int64)
        nk = np.maximum(k1 - k0 + 1, 0)
        rep = np.repeat(np.arange(len(c)), nk)
        kk = np.arange(int(nk.sum())) - np.repeat(np.cumsum(nk) - nk, nk) + k0[rep]
        cu, cv = c[rep] % dims[u], c[rep] // dims[u]
        ix = [None, None, None]
        ix[u], ix[v], ix[axis] = cu, cv, kk
        flat = (ix[0] * dims[1] + ix[1]) * dims[2] + ix[2]
        votes += np.bincount(flat, minlength=votes.size).astype(np.uint8).reshape(votes.shape)
    return votes


def _grow(o, inside=True):
    """One step of growing (inside=True) or shrinking the inside region
    (6 face neighbours)."""
    src = o if inside else ~o
    g = src.copy()
    g[1:] |= src[:-1]
    g[:-1] |= src[1:]
    g[:, 1:] |= src[:, :-1]
    g[:, :-1] |= src[:, 1:]
    g[:, :, 1:] |= src[:, :, :-1]
    g[:, :, :-1] |= src[:, :, 1:]
    return g if inside else ~g


def close_gaps(occ, r, allowed):
    """Gaps (up to about 2 r cells) between parts that should touch are
    filled: grow the inside r cells, then shrink it back - but only cells
    `allowed` (at least one ray saw them inside) may be filled, so a real
    slot or groove of the part (no ray sees it inside) is never closed."""
    o = np.pad(occ, r + 1)
    for _ in range(r):
        o = _grow(o, True)
    for _ in range(r):
        o = _grow(o, False)
    s = r + 1
    return occ | (o[s:-s, s:-s, s:-s] & allowed)


def well_composed(occ, max_iter=50):
    """Fills cells until no two inside cells touch only along an edge or at a
    corner (then the outline is a clean manifold surface)."""
    o = occ.copy()
    added = 0
    for _ in range(max_iter):
        ch = 0
        for ax in range(3):
            a, b = [x for x in range(3) if x != ax]
            s = [slice(None)] * 3

            def sl(da, db):
                q = list(s)
                q[a] = slice(da, o.shape[a] - 1 + da)
                q[b] = slice(db, o.shape[b] - 1 + db)
                return tuple(q)
            A, B, C, D = o[sl(0, 0)], o[sl(1, 0)], o[sl(0, 1)], o[sl(1, 1)]
            m1 = A & D & ~B & ~C
            m2 = B & C & ~A & ~D
            if m1.any():
                o[sl(1, 0)] |= m1
                ch += int(m1.sum())
            if m2.any():
                o[sl(0, 0)] |= m2
                ch += int(m2.sum())
        # corners only: two opposite cells of a 2x2x2 block, the other six empty
        c = {}
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    c[dx, dy, dz] = o[dx:o.shape[0] - 1 + dx, dy:o.shape[1] - 1 + dy, dz:o.shape[2] - 1 + dz]
        tot = sum(x.astype(np.uint8) for x in c.values())
        for (dx, dy, dz) in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)):
            opp = (1 - dx, 1 - dy, 1)
            m = c[dx, dy, dz] & c[opp] & (tot == 2)
            if m.any():
                fill = (dx, 1 - dy, dz)                     # a face neighbour of the first cell
                q = o[fill[0]:o.shape[0] - 1 + fill[0], fill[1]:o.shape[1] - 1 + fill[1],
                      fill[2]:o.shape[2] - 1 + fill[2]]
                q |= m
                ch += int(m.sum())
        added += ch
        if not ch:
            break
    return o, added


def keep_big(occ, min_frac=0.01):
    """Drops loose specks: inside regions smaller than min_frac of the biggest."""
    idx = np.nonzero(occ.ravel())[0]
    if not len(idx):
        return occ
    nx, ny, nz = occ.shape
    pos = -np.ones(occ.size, dtype=np.int64)
    pos[idx] = np.arange(len(idx))
    a, b = [], []
    for step, n in ((ny * nz, nx), (nz, ny), (1, nz)):
        nb = idx + step
        ok = (nb < occ.size) & ((idx // step) % n != n - 1)
        ok[ok] &= occ.ravel()[nb[ok]]
        a.append(pos[idx[ok]])
        b.append(pos[nb[ok]])
    lab = tx.components(len(idx), np.concatenate(a), np.concatenate(b))
    sizes = np.bincount(lab, minlength=len(idx))
    keep = sizes[lab] >= min_frac * sizes.max()
    out = np.zeros(occ.size, dtype=bool)
    out[idx[keep]] = True
    return out.reshape(occ.shape)


def outline(occ, h, lo):
    """Closed outline of the inside cells: every cell face between inside and
    outside, two triangles each, facing out. Returns (P, F)."""
    o = np.pad(occ, 1)
    nx, ny, nz = o.shape
    quads = []
    # corner (grid point) index of padded corner (i, j, k)
    cid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    for ax in range(3):
        d = [0, 0, 0]
        d[ax] = 1
        A = o[:nx - d[0], :ny - d[1], :nz - d[2]]
        B = o[d[0]:, d[1]:, d[2]:]
        for inside_first in (True, False):
            m = (A & ~B) if inside_first else (B & ~A)
            i, j, k = np.nonzero(m)
            if not len(i):
                continue
            # the shared face lies at index+1 along ax
            p = [i, j, k]
            p[ax] = p[ax] + 1
            u, v = [x for x in range(3) if x != ax]
            c = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                q = list(p)
                q[u] = q[u] + du
                q[v] = q[v] + dv
                c.append(cid(*q))
            c = np.stack(c, 1)
            # outward normal +ax when the inside cell comes first; (u, v, ax) right-handed?
            rh = ((u, v, ax) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
            if inside_first != rh:
                c = c[:, ::-1]
            quads.append(c)
    Q = np.concatenate(quads)
    used, inv = np.unique(Q.ravel(), return_inverse=True)
    Q = inv.reshape(-1, 4)
    k = used % (nz + 1)
    j = (used // (nz + 1)) % (ny + 1)
    i = used // ((nz + 1) * (ny + 1))
    P = np.stack([i, j, k], 1).astype(np.float64) - 1.0          # undo the padding
    P = lo + P * h
    F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    return P, F


def _boundary_tris(P0, F0, occ, h, lo):
    """The original triangles that really bound the rebuilt solid - air on
    one side, material on the other - turned to face out. Doubled surfaces,
    loose faces floating in a gap and walls inside the material are left
    out (points must not be pulled onto them)."""
    n = tx.face_normals(P0, F0)
    c = P0[F0].mean(1)
    shape = np.array(occ.shape)

    def inside(x):
        q = np.floor((x - lo) / h).astype(np.int64)
        ok = ((q >= 0) & (q < shape)).all(1)
        r = np.zeros(len(x), dtype=bool)
        r[ok] = occ[q[ok, 0], q[ok, 1], q[ok, 2]]
        return r
    front, back = inside(c + 0.9 * h * n), inside(c - 0.9 * h * n)
    keep = front != back
    F0 = F0.copy()
    F0[front] = F0[front][:, ::-1]                # material in front: it faced in
    return F0[keep]


def _split_long(P, F, lim):
    """Projection target: every triangle halved across its longest side
    until no side is longer than lim (each on its own - the pieces need not
    share points)."""
    T = P[F]
    out = []
    for _ in range(40):
        Ls = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)      # side k: corner k -> k+1
        k = np.argmax(Ls, axis=1)
        long = Ls[np.arange(len(T)), k] > lim
        out.append(T[~long])
        T, k = T[long], k[long]
        if not len(T):
            break
        i = np.arange(len(T))
        a, b, c = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]
        m = (a + b) / 2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    out.append(T)
    T = np.concatenate(out)
    return T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3)


def _smooth(P, E, deg, n, lam=0.5):
    for _ in range(n):                              # plain neighbour average: takes the steps off
        s = np.zeros_like(P)
        for ax in range(3):
            s[:, ax] = np.bincount(E[:, 0], weights=P[E[:, 1], ax], minlength=len(P)) + \
                np.bincount(E[:, 1], weights=P[E[:, 0], ax], minlength=len(P))
        P = P + lam * (s / np.maximum(deg, 1)[:, None] - P)
    return P


def solidify(P0, F0, h=None, max_cells=40_000_000, surf_cells=600_000, max_gap=None, flat_tol=0.004,
             close_any=2, log=None):
    """One closed solid from any surface soup (see the module notes).
    max_gap: gaps between surfaces up to this wide (mm) are bridged
    (default 0.6 % of the part size, at most 0.15 mm - wider would also
    close real slots that are nearly closed off).
    flat_tol: afterwards the many small triangles are merged where the
    surface stays within this (mm). Returns (P, F, report dict)."""
    P0 = np.asarray(P0, dtype=np.float64)
    F0 = np.asarray(F0, dtype=np.int64)
    ext = np.ptp(P0, axis=0)
    area = tx.surface_area(P0, F0)
    if h is None:
        h = max(math.sqrt(area / surf_cells), (float(np.prod(ext + 1e-9)) / max_cells) ** (1 / 3),
                float(ext.max()) / 4000)
    if max_gap is None:
        max_gap = min(0.15, 0.006 * float(ext.max()))
    lo = P0.min(0) - 2 * h
    dims = np.ceil((ext + 4 * h) / h).astype(np.int64)
    votes = occupancy(P0, F0, h, lo, dims)
    occ = votes >= 2
    # channels / tunnels / specks of air up to ~2 grid steps wide are below
    # what the grid can show - they would only become tiny false holes
    occ = close_gaps(occ, close_any, np.ones(occ.shape, dtype=bool))
    r = int(math.ceil(0.5 * max_gap / h))
    if r > 1:
        occ = close_gaps(occ, r, votes >= 1)
    del votes
    occ = keep_big(occ)
    occ, added = well_composed(occ)
    P, F = outline(occ, h, lo)
    # smooth the staircase, then put every point on the original surface
    Pt, Ft = _split_long(P0, F0, 2 * h)
    Pt, Ft = tx.weld(Pt, Ft, 1e-9 * max(1.0, float(np.abs(Pt).max())))
    Ft = _boundary_tris(Pt, Ft, occ, h, lo)
    E, _ = tx.unique_edges(F)
    deg = np.bincount(E.ravel(), minlength=len(P)).astype(np.float64)
    P = _smooth(P, E, deg, 4)
    for lam in (0.3, 0.15, 0.0):
        P, _ = tx.project_to_surface(P, F, Pt, Ft, 2.5 * h, curved=False)
        if lam:
            P = _smooth(P, E, deg, 1, lam)
    n_full = len(F)
    if flat_tol:
        # the grid gives very many small triangles: merge them wherever the
        # surface stays within flat_tol (flat faces become a few big ones)
        P, F, _ = tx.collapse_fast(P, F, 40 * h, 80 * h, flat_tol, max_passes=60)
    rep = dict(cell=h, cells=int(np.prod(dims)), inside=int(occ.sum()), filled=added, tris=len(F),
               tris_full=n_full)
    if log:
        log("    rebuilt as one solid from the enclosed volume: grid %.3g mm (%d x %d x %d), "
            "%d -> %d triangles" % (h, dims[0], dims[1], dims[2], n_full, len(F)))
    return P, F, rep
