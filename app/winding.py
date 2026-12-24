# ======================================================================
# winding - generalized winding number of a triangle soup: for a point,
# how many times the surfaces wrap around it (about 1 inside the part,
# 0 outside). Unlike ray counting it does not break on gaps, doubled
# surfaces or missing walls - it simply measures how much of the view from
# the point is covered by the part's surface, front or back side.
#
# Near triangles exactly (solid angle of a triangle, Van Oosterom &
# Strackee); far groups of triangles as one small patch (dipole).
# Pure numpy.
# ======================================================================
import math

import numpy as np

FOUR_PI = 4.0 * math.pi


def _exact(Q, A, B, C):
    """Solid angles / 4 pi of the triangles (A, B, C) seen from Q (pairs
    row by row)."""
    a, b, c = A - Q, B - Q, C - Q
    la = np.sqrt((a * a).sum(1))
    lb = np.sqrt((b * b).sum(1))
    lc = np.sqrt((c * c).sum(1))
    det = (a * np.cross(b, c)).sum(1)
    den = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
    return np.arctan2(det, den) / (2.0 * math.pi)


def winding_numbers(P, F, Q, far=3.0, cluster=None, chunk=4_000_000):
    """Winding number of the triangles (P, F) at every point of Q."""
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(Q))
    if not len(F) or not len(Q):
        return out
    T0, T1, T2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cen = (T0 + T1 + T2) / 3.0
    av = 0.5 * np.cross(T1 - T0, T2 - T0)                       # area vector (normal * area)
    ext = float(np.ptp(cen, axis=0).max()) or 1.0
    if cluster is None:                                          # about 2000 groups
        cluster = ext / max(4.0, (len(F) / 12.0) ** (1 / 3) * 1.0)
        cluster = max(cluster, ext / 64)
    key = np.floor((cen - cen.min(0)) / cluster).astype(np.int64)
    _, gid = np.unique(key, axis=0, return_inverse=True)
    gid = gid.ravel()
    ng = int(gid.max()) + 1
    cnt = np.bincount(gid, minlength=ng).astype(np.float64)
    gA = np.stack([np.bincount(gid, weights=av[:, k], minlength=ng) for k in range(3)], 1)
    w = np.linalg.norm(av, axis=1) + 1e-300
    gC = np.stack([np.bincount(gid, weights=cen[:, k] * w, minlength=ng) for k in range(3)], 1) \
        / np.bincount(gid, weights=w, minlength=ng)[:, None]
    # radius of every group (farthest triangle corner from its centre)
    rad = np.zeros(ng)
    for T in (T0, T1, T2):
        np.maximum.at(rad, gid, np.linalg.norm(T - gC[gid], axis=1))
    order = np.argsort(gid, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(gid, minlength=ng))])
    step = max(1, chunk // max(ng, 1))
    for s0 in range(0, len(Q), step):
        q = Q[s0:s0 + step]
        d = gC[None, :, :] - q[:, None, :]                         # (nq, ng, 3)
        dist = np.sqrt((d * d).sum(2))
        isfar = dist > far * rad[None, :]
        # far groups: one small patch each
        dd = np.where(isfar, dist, 1.0)
        out[s0:s0 + len(q)] += np.where(isfar, (gA[None, :, :] * d).sum(2) / (dd ** 3), 0.0).sum(1) / FOUR_PI
        # near groups: every triangle exactly
        qi, gi = np.nonzero(~isfar)
        if not len(qi):
            continue
        n = cnt[gi].astype(np.int64)
        tot = int(n.sum())
        for c0 in range(0, len(qi), max(1, len(qi) * chunk // max(tot, 1))):
            c1 = c0 + max(1, len(qi) * chunk // max(tot, 1))
            qq, gg, nn = qi[c0:c1], gi[c0:c1], n[c0:c1]
            rep = np.repeat(np.arange(len(qq)), nn)
            t = order[np.repeat(start[gg] - np.concatenate([[0], np.cumsum(nn)[:-1]]), nn)
                      + np.arange(int(nn.sum()))]
            wv = _exact(q[qq[rep]], T0[t], T1[t], T2[t])
            out[s0:s0 + len(q)] += np.bincount(qq[rep], weights=wv, minlength=len(q))
    return out
