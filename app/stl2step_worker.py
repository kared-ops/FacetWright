# ======================================================================
# STL -> STEP (solid) converter - worker process.
#
# Pipeline:
#   1. read + validate STL, analyse ("before" check)
#   2. repair: duplicates, junk fragments, gaps, slivers, orientation,
#      cavities, non-manifold edges
#   3. self-intersections: detected by the CAD kernel (separate process),
#      fixed by moving the few offending vertices by a tiny amount
#   4. optional simplification (quality slider) with a GUARANTEED maximum
#      deviation, keeping every body closed and every through-hole
#   5. lossless merge of flat areas into single faces
#   6. STEP written by a streaming writer (low RAM)
#   7. "after" check: the STEP file is re-read and checked independently
#      (closed shells, edges, volume, through-holes) and - if the RAM
#      budget allows - loaded and validated by the OpenCASCADE CAD kernel
#
# Usage: python -I -B stl2step_worker.py <in.stl> <out.step>
#            [--quality 0-4] [--ram GB] [--repair 0/1] [--verify 0/1]
#            [--maxfaces N] [--adaptive 0-3] [--dimcheck 0/1]
#            [--onesolid 0/1] [--roundholes 0/1]
#   --onesolid 1: open surfaces / patches / overlapping bodies -> ONE solid
#                 (sewing; if needed rebuilt from the enclosed volume)
#   --roundholes 1: plain round holes become exact cylinders
#   Input may also be a .step / .stp (e.g. loose surfaces): it is sewn into
#   one solid (exact surfaces) or, if that is impossible, joined as a mesh.
#   --dimcheck 1: after saving, compare the STEP with the original file
#                 (size, position, volume, area, surface distance both ways)
# Progress: one JSON object per line on stdout.
#
# Security: no network code; input validated before parsing; paths only
# via argv; output written to a temp file and moved into place only
# after it passed the checks; worker + its children run inside a Windows
# job object with a hard memory limit.
# ======================================================================

import json
import os
import subprocess
import sys
import time

# numpy's OpenBLAS reserves ~60 MB of memory PER CPU THREAD at import (2 GB on a
# 32-thread CPU) - must be set before numpy loads; child processes inherit it.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import meshcore as mc  # noqa: E402

QUALITY = {  # level: (label, max deviation mm)
    4: ("Exact (lossless)", 0.0),
    3: ("High", 0.01),
    2: ("Medium", 0.025),
    1: ("Low", 0.05),
    0: ("Draft", 0.1),
}
SNAP_MAX = 0.05            # max vertex move for self-intersection repair (mm)
CORE_BYTES_PER_TRI = 1500  # measured ~1.2 KB
OCCT_BYTES_PER_FACE = 24000  # measured ~22 KB
OCCT_TIMEOUT = 15 * 60
LIGHT_CAP_MM = 0.5         # Light for CAD never moves the surface more than
LIGHT_CAP_REL = 0.01       # max(0.5 mm, 1 % of the part's size)


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def log(msg):
    emit({"type": "log", "msg": msg})


def stage(name):
    emit({"type": "stage", "msg": name})


def finish(ok, msg, kind=None, issues=None):
    emit({"type": "done", "ok": ok, "msg": msg, "kind": kind, "issues": issues or []})
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------
# Hard memory limit (Windows job object; children inherit it)
# ----------------------------------------------------------------------
def set_memory_limit(gb):
    import ctypes
    from ctypes import wintypes as wt
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in
                    ("r", "w", "o", "rb", "wb", "ob")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD),
                    ("SchedulingClass", wt.DWORD)]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return False
    info = EXT()
    JOB_MEMORY = 0x200
    KILL_ON_CLOSE = 0x2000
    info.Basic.LimitFlags = JOB_MEMORY | KILL_ON_CLOSE
    info.JobMemoryLimit = int(gb * 1024 ** 3)
    ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    ok = ok and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
    set_memory_limit.job = job          # keep handle alive

    def peak():
        q = EXT()
        k32.QueryInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                  wt.DWORD, ctypes.c_void_p]
        if k32.QueryInformationJobObject(job, 9, ctypes.byref(q), ctypes.sizeof(q), None):
            return q.PeakJobMemoryUsed / 1024 ** 3
        return None
    set_memory_limit.peak = peak
    return bool(ok)


def peak_ram_gb():
    f = getattr(set_memory_limit, "peak", None)
    return f() if f else None


# ----------------------------------------------------------------------
# Kernel child processes
# ----------------------------------------------------------------------
def kernel(task, args, timeout):
    cmd = [sys.executable, "-I", "-B", os.path.join(HERE, "kernel_ops.py"), task] + args
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=timeout, cwd=os.environ.get("TEMP") or None,
                           creationflags=0x08000000)       # CREATE_NO_WINDOW
        return r.returncode == 0, ("exit code %d" % r.returncode if r.returncode else "")
    except subprocess.TimeoutExpired:
        return False, "timed out after %d s" % timeout


def tmpfile(name):
    return os.path.join(os.environ.get("TEMP") or HERE, "%d_%s" % (os.getpid(), name))


def detect_selfint(P, F):
    """Kernel finds candidates fast; an exact test confirms real crossings."""
    src, dst = tmpfile("si.npz"), tmpfile("si.json")
    np.savez(src, P=P, F=F)
    ok, why = kernel("selfint", [src, dst], timeout=20 * 60)
    try:
        if not ok:
            return None, why
        with open(dst) as f:
            cand = json.load(f)["pairs"]
        return mc.confirm_intersections(P, F, cand), ""
    finally:
        for p in (src, dst):
            if os.path.exists(p):
                os.remove(p)


def kernel_decimate(P, F, tol, red):
    src, dst = tmpfile("dec_in.npz"), tmpfile("dec_out.npz")
    np.savez(src, P=P, F=F)
    try:
        ok, why = kernel("decimate", [src, dst, repr(tol), repr(red)], timeout=20 * 60)
        if not ok:
            return None, None, why
        with np.load(dst, allow_pickle=False) as d:      # closes the file before removal
            return d["P"].copy(), d["F"].copy(), ""
    finally:
        for p in (src, dst):
            if os.path.exists(p):
                os.remove(p)


# ----------------------------------------------------------------------
def _short(g, n=12):
    return ", ".join(map(str, g[:n])) + (" ... (%d bodies)" % len(g) if len(g) > n else "")


def report(a, title):
    for line in mc.summary_lines(a, title):
        log(line)


def genus_list(a, solids_only=False):
    """Through-holes per body. solids_only: skip inward-facing shells (cavities),
    which the STEP stores inside their solid, not as bodies of their own."""
    return sorted(b["genus"] if b["genus"] is not None else -1 for b in a["bodies"]
                  if not solids_only or b["volume"] > 0)


def self_intersection_pass(P, F, label):
    stage("Checking self-intersections (%s)..." % label)
    pairs, why = detect_selfint(P, F)
    if pairs is None:
        log("    self-intersection check unavailable (%s) - skipped" % why)
        return P, None
    log("    self-intersecting triangle pairs: %d" % len(pairs))
    rounds = 0
    total_fixed, max_move = 0, 0.0
    while pairs and rounds < 4:
        rounds += 1
        comp = mc.Topo(P, F).face_components()
        P, fixed, mv, skipped = mc.fix_self_intersections(P, F, pairs, SNAP_MAX, comp)
        total_fixed += fixed
        max_move = max(max_move, mv)
        if not fixed:
            break
        pairs, why = detect_selfint(P, F)
        if pairs is None:
            break
    if total_fixed:
        CHECK["repaired"] = True
        log("    fixed %d self-intersection(s); largest vertex move %.4f mm" % (total_fixed, max_move))
    remaining = len(pairs) if pairs is not None else None
    if remaining:
        log("    WARNING: %d self-intersecting pair(s) remain (larger than %.2f mm or between "
            "separate bodies)" % (remaining, SNAP_MAX))
    elif remaining == 0:
        log("    no self-intersections left.")
    return P, remaining


CAD_TINY = 2e-4            # mm: edges / triangle heights below this are "nothing" for CAD programs


def cad_tidy(P, F):
    """CAD programs sew the faces of a solid with a tolerance of about
    0.0001 mm: an edge shorter than that, or a needle triangle thinner than
    that, falls apart there and the solid is imported as loose SURFACES.
    Such edges are collapsed and such needles flipped away (the surface moves
    by less than 0.0002 mm). Returns (P, F, list of report lines)."""
    import texture as tx
    rep = []
    tiny = max(CAD_TINY, 4 * mc.model_eps(P))
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    n_short = int((L < tiny).sum() // 2)
    if n_short:
        P2, F2, nc = tx.collapse_fast(P, F, tiny, 1e9, tiny, max_passes=20)
        a2 = mc.analyse(P2, F2)
        if nc and mc.is_clean(a2) and len(a2["bodies"]) == len(mc.analyse(P, F)["bodies"]):
            P, F = P2, F2
            rep.append("%d edge(s) shorter than %.4f mm removed (CAD programs cannot sew them)" % (nc, tiny))
    F2, fixed, left = mc.fix_slivers(P, F, min_height=tiny)
    if fixed:
        F = F2
        rep.append("%d needle triangle(s) thinner than %.4f mm flipped away" % (fixed, tiny))
    if left:
        rep.append("%d needle triangle(s) thinner than %.4f mm remain" % (left, tiny))
    return P, F, rep


def simplify(P, F, dev, a_ref, keep_holes=True):
    """Decimate as much as possible while: max deviation <= dev (both
    directions), every body closed, same bodies, same through-holes.
    keep_holes=False (a solid rebuilt on a grid): tiny holes may close -
    they are grid artefacts; the number of bodies must still match."""
    want_genus = genus_list(a_ref)

    def solids(a):                     # bodies with material (cavities left out)
        return sum(1 for b in a["bodies"] if b["volume"] > 0)
    want_bodies = solids(a_ref)

    def attempt(red):
        stage("Simplifying (trying %d%% fewer triangles)..." % int(red * 100))
        P2, F2, why = kernel_decimate(P, F, dev, red)
        if P2 is None:
            log("    %d%%: simplification step failed (%s)" % (int(red * 100), why))
            return None
        try:
            P2, F2, _ = mc.repair(P2, F2, log=lambda *_: None)
        except mc.MeshError:
            log("    %d%%: rejected (simplified mesh not repairable)" % int(red * 100))
            return None
        a2 = mc.analyse(P2, F2)
        if not mc.is_clean(a2) or (genus_list(a2) != want_genus if keep_holes
                                   else solids(a2) != want_bodies):
            log("    %d%%: rejected (would change topology / holes)" % int(red * 100))
            return None
        d = measure_dev(P, F, P2, F2, dev, dev)
        if not np.isfinite(d) or d > dev:
            log("    %d%%: rejected (deviation over %.3f mm)" % (int(red * 100), dev))
            return None
        log("    %d%%: OK - %d -> %d triangles, max deviation %.4f mm"
            % (int(red * 100), len(F), len(F2), d))
        return P2, F2, d

    # bisection on the KEPT fraction (1 - reduction), so it can go as far as
    # 99.5 % fewer triangles on dense organic meshes; strongest reduction that
    # passes all checks wins
    lo, hi, best = 0.0, 0.995, None
    red = 0.7
    for _ in range(6):
        r = attempt(red)
        if r is not None:
            best, lo = r, red
        else:
            hi = red
        if (1 - lo) / (1 - hi) < 1.25:          # within 25 % of the optimum
            break
        if best is None:
            red = round(hi / 2, 3)
            if red < 0.1:
                break
        else:
            red = round(1 - ((1 - lo) * (1 - hi)) ** 0.5, 4)   # geometric midpoint
    return best


def _writable(path):
    """True if `path` can be replaced now (not open in a CAD program, not read-only)."""
    if not os.path.exists(path):
        return True
    try:
        with open(path, "r+b"):
            pass
        return True
    except OSError:
        return False


def check_output(out_path, issues):
    """Checked BEFORE the (possibly long) conversion: folder exists and is
    writable; if the target file is locked (open in CAD), pick 'name (1).step'."""
    out_dir = os.path.dirname(out_path)
    if not os.path.isdir(out_dir):
        raise mc.MeshError("Output folder does not exist: %s" % out_dir)
    probe = os.path.join(out_dir, ".~stl2step_%d.step" % os.getpid())
    try:
        with open(probe, "wb"):
            pass
        os.remove(probe)
    except OSError:
        raise mc.MeshError("Cannot write into the output folder (no permission?): %s" % out_dir)
    if _writable(out_path):
        return out_path
    base, ext = os.path.splitext(out_path)
    for i in range(1, 1000):
        alt = "%s (%d)%s" % (base, i, ext)
        if not os.path.exists(alt):
            log("NOTE: %s is open in another program (or read-only) - saving as %s"
                % (os.path.basename(out_path), os.path.basename(alt)))
            issues.append("%s was open in another program - saved as %s instead"
                          % (os.path.basename(out_path), os.path.basename(alt)))
            return alt
    raise mc.MeshError("Output file is locked by another program: %s" % out_path)


def surface_samples(P, F, fine, cap=500_000):
    """Corners, plus edge midpoints and centres of triangles longer than
    `fine`: the largest gap between two meshes is often inside a big
    triangle, not at a corner. Tiny triangles (dense scans) need only their
    corners - inside them the distance can change by less than their size.
    The biggest triangles are taken first if there are more than `cap`."""
    T = P[F]
    L = np.linalg.norm(T - T[:, [1, 2, 0]], axis=2).max(axis=1)
    big = np.nonzero(L > fine)[0]
    if len(big) > cap:
        big = big[np.argpartition(-L[big], cap)[:cap]]
    T = T[big]
    return np.vstack([P, 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]),
                      0.5 * (T[:, 2] + T[:, 0]), T.mean(axis=1)])


def measure_dev(P0, F0, P2, F2, limit, tol):
    """Max distance between the two surfaces, both directions (inf if > limit)."""
    fine = tol
    return max(mc.max_deviation(surface_samples(P0, F0, fine), P2, F2, limit * 1.0001),
               mc.max_deviation(surface_samples(P2, F2, fine), P0, F0, limit * 1.0001))


def lighten(P0, F0, P, F, nf, limit, want_genus):
    """Light for CAD: simplify (P,F) until the STEP has <= `limit` faces.
    May exceed the Quality deviation, but never: closes/opens a hole, breaks
    the solid, or moves the surface more than max(0.5 mm, 1 % of part size).
    Returns ((P, F, bodies, ntri, nfaces, deviation) or None, cap)."""
    diag = float(np.linalg.norm(P0.max(0) - P0.min(0)))
    cap = max(LIGHT_CAP_MM, LIGHT_CAP_REL * diag)
    log("Light for CAD: %d STEP faces, limit %d - simplifying further "
        "(holes are kept; surface may move up to %.2f mm)" % (nf, limit, cap))
    target = limit * 0.85 * len(F) / nf           # triangles expected to give ~85 % of limit
    best = None

    def milder(target, got):
        # the simplifier has a floor: asking for fewer triangles than it can
        # reach returns the same mesh again - so step above what it returned
        return max(target * 1.6, got * 1.3)

    failed_at = []                  # triangle counts the simplifier produced that failed
    for i in range(7):
        if target >= len(F) * 0.98:
            break
        if best is not None and any(target <= b * 1.25 for b in failed_at):
            break                   # we would only get a mesh that already failed
        red = min(0.995, max(0.02, 1 - target / len(F)))
        ntarget = int(len(F) * (1 - red))
        stage("Light for CAD: simplifying to ~%d triangles..." % ntarget)
        P2, F2, why = kernel_decimate(P, F, cap, red)
        if P2 is None:
            log("    simplification step failed (%s)" % why)
            break
        got = len(F2)
        if got > ntarget * 1.2:
            ntarget = got
        try:
            P2, F2, _ = mc.repair(P2, F2, log=lambda *_: None)
            a2 = mc.analyse(P2, F2)
            ok = mc.is_clean(a2) and genus_list(a2) == want_genus
        except mc.MeshError:
            ok = False
        if not ok:
            log("    ~%d triangles: rejected (would close holes / break the solid)" % ntarget)
            failed_at.append(got)
            target = milder(target, got)
            continue
        d = measure_dev(P0, F0, P2, F2, cap, cap)
        if not np.isfinite(d) or d > cap:
            log("    ~%d triangles: rejected (surface would move more than %.2f mm)" % (ntarget, cap))
            failed_at.append(got)
            target = milder(target, got)
            continue
        P2, F2, _ = mc.split_shared_vertices(P2, F2)
        b2, nt2, nf2 = mc.make_bodies(P2, F2, merge=True)
        log("    %d triangles -> %d STEP faces, max deviation %.3f mm" % (nt2, nf2, d))
        cand = (P2, F2, b2, nt2, nf2, d)
        if nf2 <= limit:
            if best is None or best[4] > limit or nf2 > best[4]:
                best = cand
            if nf2 >= 0.6 * limit:
                break
        elif best is None or (best[4] > limit and nf2 < best[4]):
            best = cand
        target *= limit * 0.85 / nf2
    if best is not None and best[4] >= nf:
        best = None
    return best, cap


def occt_verify(path, ram_gb, nfaces):
    """Loads the STEP in the OpenCASCADE kernel (separate process).
    Returns (result dict or None, reason)."""
    est = 0.3 + OCCT_BYTES_PER_FACE * nfaces / 1024 ** 3
    if est > ram_gb:
        return None, "needs ~%.1f GB RAM, limit is %g GB" % (est, ram_gb)
    stage("CAD-kernel check (OpenCASCADE loads the STEP)...")
    dst = tmpfile("verify.json")
    ok, why = kernel("verify", [path, dst], timeout=OCCT_TIMEOUT)
    if not ok:
        return None, why
    with open(dst) as f:
        k = json.load(f)
    os.remove(dst)
    return k, ""


# Filled in by the conversion for the optional dimension check:
#   out = the saved STEP, allowed = promised max deviation (mm),
#   mesh = original mesh when it did not come from an STL file,
#   skip = reason the check does not apply, repaired = the repair changed the mesh
CHECK = {}


def _dists(Q, P, F, limit):
    """Per-point distance to the surface (P,F), exact up to `limit`, else inf.
    Staged like meshcore.max_deviation: a small radius settles most points fast."""
    d = np.full(len(Q), np.inf)
    idx = np.arange(len(Q))
    for lim in ((limit / 64, limit / 8, limit) if limit > 0.2 else (limit,)):
        if not len(idx):
            break
        dd = mc._point_dists(Q[idx], P, F, lim)
        ok = np.isfinite(dd)
        d[idx[ok]] = dd[ok]
        idx = idx[~ok]
    return d


def dimension_check(in_path, ram_gb):
    """Optional: compares the SAVED STEP with the ORIGINAL input (the file as
    it was read, before any repair) - outer size and position per axis,
    volume, area and the surface distance both ways. Returns notes for the
    result list (empty if everything is within the promised deviation)."""
    if CHECK.get("skip"):
        log("Dimension check: not applicable (%s)" % CHECK["skip"])
        return []
    out_path, allowed = CHECK.get("out"), float(CHECK.get("allowed", 0.0))
    if not out_path or not os.path.isfile(out_path):
        return []
    stage("Dimension check: comparing the STEP with the original...")
    if CHECK.get("mesh") is not None:
        P0, F0 = CHECK["mesh"]
    else:
        P0, F0 = mc.read_stl(in_path, log=lambda *_: None)
    T = P0[F0]
    used = P0[np.unique(F0)]
    lo, hi = used.min(0), used.max(0)
    del used
    diag = float(np.linalg.norm(hi - lo))
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    vol0 = abs(float(np.einsum("ij,ij->i", T[:, 0], cr).sum()) / 6)
    area0 = float(np.linalg.norm(cr, axis=1).sum() / 2)
    del T, cr
    nfaces = CHECK.get("faces", 0)
    est = 0.3 + OCCT_BYTES_PER_FACE * nfaces / 1024 ** 3
    if est > ram_gb:
        log("Dimension check skipped: loading the STEP needs ~%.1f GB, limit is %g GB" % (est, ram_gb))
        return ["dimension check skipped - it needs ~%.0f GB RAM (limit %g GB)" % (est + 0.49, ram_gb)]
    tess = min(0.002, 1e-4 * diag)          # chord error of the STEP triangulation
    dst = tmpfile("compare.npz")
    ok, why = kernel("compare", [out_path, dst, "%.6g" % tess], timeout=OCCT_TIMEOUT)
    if not ok or not os.path.isfile(dst):
        log("Dimension check could not run (%s) - the saved file is not affected" % why)
        return ["dimension check did not finish (%s)" % why]
    try:
        with np.load(dst, allow_pickle=False) as z:
            SP, SF, bb, info = z["P"], z["F"], z["bbox"], z["info"]
    finally:
        os.remove(dst)
    vol1, area1 = float(info[0]), float(info[1])
    # what counts as "the same": the promised deviation + the triangulation
    # error of this check + float rounding of the STL's own numbers
    big = float(np.abs(np.concatenate([lo, hi])).max())
    eps = tess + 1.2e-7 * big + 1e-6 * diag + 1e-6   # float32 STL: ~2 steps of its resolution
    limit = allowed + eps
    size0, size1 = hi - lo, bb[3:] - bb[:3]
    d_size = np.abs(size1 - size0)
    d_pos = np.maximum(np.abs(bb[:3] - lo), np.abs(bb[3:] - hi))
    search = max(4 * limit, 0.5, 0.002 * diag)
    fine = max(allowed, 0.002 * diag)
    stage("Dimension check: measuring the surface distance...")
    QA = surface_samples(P0, F0, fine, cap=300_000)
    dA = _dists(QA, SP, SF, search)                 # original -> STEP
    QB = surface_samples(SP, SF, fine, cap=300_000)
    dB = _dists(QB, P0, F0, search)                 # STEP -> original
    worst, where = 0.0, None
    for Q, d in ((QA, dA), (QB, dB)):
        i = int(np.argmax(d))
        if d[i] > worst:
            worst, where = float(d[i]), Q[i]

    def mm(x):
        return "more than %.3g" % search if not np.isfinite(x) else "%.4f" % x
    axes = "XYZ"
    log("DIMENSION CHECK (saved STEP vs original %s):" % ("model" if CHECK.get("mesh") is not None
                                                         else "STL"))
    log("    size     STL : %s mm" % " x ".join("%.4f" % x for x in size0))
    log("    size     STEP: %s mm" % " x ".join("%.4f" % x for x in size1))
    log("    size difference: %s mm, position difference: %s mm" % (
        " / ".join("%s %.4f" % (a, x) for a, x in zip(axes, d_size)),
        " / ".join("%s %.4f" % (a, x) for a, x in zip(axes, d_pos))))
    log("    volume %.3f -> %.3f mm3 (%+.3f %%), area %.3f -> %.3f mm2 (%+.3f %%)" % (
        vol0, vol1, 100 * (vol1 - vol0) / max(vol0, 1e-12),
        area0, area1, 100 * (area1 - area0) / max(area0, 1e-12)))
    log("    surface distance: STL->STEP max %s mm, STEP->STL max %s mm (allowed %.4f mm)" % (
        mm(float(dA.max())), mm(float(dB.max())), allowed))
    notes = []
    bad_box = max(float(d_size.max()), float(d_pos.max())) > limit
    if worst > limit or bad_box:
        big_d = max(worst, float(d_pos.max()), float(d_size.max()))
        msg = ("dimension check: the STEP differs from the original by %s mm (allowed "
               "%.4f mm)" % (("up to %.4f" % big_d) if np.isfinite(big_d) else
                             ("more than %.3g" % search), allowed))
        if where is not None and worst > limit:
            msg += ", largest near X %.2f Y %.2f Z %.2f" % tuple(where)
        if CHECK.get("repaired"):
            msg += " - the repair changed the mesh (see the repair lines above)"
        notes.append(msg)
        log("    RESULT: OUTSIDE the allowed deviation - " + msg.split(": ", 1)[1])
    else:
        log("    RESULT: OK - every dimension within %.4f mm" % limit)
    return notes


def finish_file(tmp_path, out_path, issues):
    try:
        os.replace(tmp_path, out_path)
    except PermissionError:          # got locked while converting - don't lose the work
        alt = check_output(out_path, issues)
        if alt == out_path:
            raise
        os.replace(tmp_path, alt)
        out_path = alt
    return out_path


def convert_adaptive(P, F, a0, a1, mode, out_path, ram_gb, issues, t0, do_verify=True):
    """CAD-friendly output: exact cylinders / cones / spheres / planes, the
    rest simplified within the tolerance. Raises MeshError if anything is not
    perfect - the caller then writes the normal faceted solid instead."""
    import adaptive as ad
    tol = ad.TOL_LEVELS[mode]
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    if tol > 0.01 * diag:                # never more than 1 % of the part size
        tol = 0.01 * diag
    log("Adaptive (CAD-friendly): holes and round faces made exact, flat faces merged, "
        "other surfaces simplified within %s mm" % ("%.2f" % tol if tol >= 0.01 else "%.2g" % tol))
    r = ad.run(P, F, tol, log=log, stage=stage)
    stage("Adaptive: checking the result...")
    a2 = mc.analyse(r["P"], r["F"])
    if not mc.is_clean(a2) or genus_list(a2) != genus_list(a1):
        raise mc.MeshError("simplified mesh changed the solid / its holes")
    d = measure_dev(P, F, r["P"], r["F"], max(4 * tol, 0.5), tol)
    if not np.isfinite(d) or d > 1.5 * tol:
        raise mc.MeshError("result would move the surface %.3f mm (limit %.2f mm)" % (d, tol))
    bodies, ntri, nfaces = mc.make_bodies(r["P"], r["F"], faces_all=r["faces"])
    vol_mesh = abs(mc.signed_volume(r["P"], r["F"]))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    tmp_path = os.path.join(out_dir, ".~stl2step_%d.step" % os.getpid())
    try:
        stage("Writing STEP...")
        name = os.path.splitext(os.path.basename(out_path))[0]
        mc.write_step(tmp_path, r["P"], bodies, name, arcs=r["arcs"])
        stage("Checking STEP file (after)...")
        nround = r["ncyl"] + r["ncone"] + r["nsph"]
        curved = bool(r["arcs"]) or nround > 0
        v = mc.verify_step(tmp_path, analytic=curved)
        if v["problems"]:
            raise mc.MeshError("STEP self-check: " + "; ".join(v["problems"][:3]))
        g_after = sorted(b["genus"] for b in v["bodies"])
        g_want = genus_list(a1, solids_only=True)
        if g_after != g_want:
            raise mc.MeshError("through-holes changed (%s -> %s)" % (_short(g_want), _short(g_after)))
        if curved:                       # exact surfaces: only the CAD kernel can check them
            k, why = occt_verify(tmp_path, ram_gb, nfaces)
            if k is None:
                raise mc.MeshError("CAD-kernel check needed for exact surfaces did not run (%s)" % why)
        else:                            # all flat: the app's own check measures the volume
            if abs(v["volume"] - vol_mesh) > 1e-5 * max(vol_mesh, 1e-12):
                raise mc.MeshError("STEP volume does not match the mesh")
            k, why = occt_verify(tmp_path, ram_gb, nfaces) if do_verify else (None, "off")
            if k is None:
                k = dict(volume=v["volume"], valid=True, closed=True, solids=v["solids"],
                         seconds=None)
                log("    (no exact round faces found - checked like a faceted solid; CAD-kernel "
                    "check %s)" % ("off" if why == "off" else "skipped: " + why))
        # sanity bound only (a missing / flipped face is caught by the kernel's
        # closed + valid test and the deviation check); 0.01 % covers the
        # rounding of thousands of small faces on big scans
        lim = 1.5 * r["vol_tol"] + 1e-4 * vol_mesh
        log("AFTER : %d solid bod%s, %d faces (%d exact round), volume %.3f mm3, CAD kernel: "
            "valid=%s closed=%s%s" % (
                v["solids"], "y" if v["solids"] == 1 else "ies", nfaces,
                r["ncyl"] + r["ncone"] + r["nsph"], k["volume"], k["valid"], k["closed"],
                "" if k["seconds"] is None else ", opened in %.1f s" % k["seconds"]))
        if not (k["valid"] and k["closed"] and k["solids"] == v["solids"]):
            raise mc.MeshError("CAD kernel reports valid=%s closed=%s solids=%d"
                               % (k["valid"], k["closed"], k["solids"]))
        if abs(k["volume"] - vol_mesh) > lim:
            raise mc.MeshError("volume differs %.3f mm3 (allowed %.3f)" % (k["volume"] - vol_mesh, lim))
        if k.get("bbox"):                # an exact edge or face must never reach outside the part
            out = max(float(np.max(P.min(0) - np.array(k["bbox"][:3]))),
                      float(np.max(np.array(k["bbox"][3:]) - P.max(0))))
            if out > 1.5 * tol + r["sagitta"] + 1e-6 * diag:
                raise mc.MeshError("an exact face reaches %.3f mm outside the part" % out)
        log("    through-holes per body: %s (mesh: %s)" % (_short(g_after), _short(g_want)))
        if nround:
            log("    max deviation from the STL: %.3f mm (round faces are true circles - the "
                "STL facets cut across them by up to %.3f mm)" % (d, r["sagitta"]))
        else:
            log("    max deviation from the STL: %.3f mm" % d)
        if a0["open_edges"] and genus_list(a0) != genus_list(a1):
            log("    note: through-holes differ from the original STL because gaps were closed")
        emit({"type": "result", "faces": nfaces, "cad_seconds": k["seconds"]})
        out_path = finish_file(tmp_path, out_path, issues)
        CHECK.update(out=out_path, faces=nfaces, allowed=1.5 * tol + r["sagitta"])
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    size_mb = os.path.getsize(out_path) / 1024 ** 2
    pk = peak_ram_gb()
    if pk is not None:
        log("Peak RAM used: %.2f GB (limit %g GB)" % (pk, ram_gb))
    kind = "clean" if not issues else "warn"
    msg = "%s: %d solid bod%s, %d faces (%d exact cylinders/cones/spheres), %.1f MB, %.0f s" % (
        "CLEAN SOLID" if kind == "clean" else "SOLID (see notes)", v["solids"],
        "y" if v["solids"] == 1 else "ies", nfaces, r["ncyl"] + r["ncone"] + r["nsph"],
        size_mb, time.time() - t0)
    return kind, msg, issues


def convert(in_path, out_path, quality, ram_gb, do_repair, do_verify, max_faces=0, adaptive=0,
            mesh=None, one_solid=False, round_holes=False):
    t0 = time.time()
    issues = []
    label, dev = QUALITY[quality]
    if adaptive:
        log("Settings: ADAPTIVE (CAD-friendly, tolerance %.2f mm), RAM limit %g GB, repair %s"
            % (__import__("adaptive").TOL_LEVELS[adaptive], ram_gb, "on" if do_repair else "off"))
    else:
        log("Settings: quality %s%s, Light for CAD %s, RAM limit %g GB, repair %s, "
            "CAD-kernel check %s" % (
                label, "" if dev == 0 else " (max deviation %.3f mm)" % dev,
                ("max %d faces" % max_faces) if max_faces else "off", ram_gb,
                "on" if do_repair else "off", "on" if do_verify else "off"))

    out_path = check_output(out_path, issues)
    CHECK["mesh"] = mesh
    if mesh is None:
        stage("Reading STL...")
        P, F = mc.read_stl(in_path)
    else:
        P, F = mesh
    need = 0.3 + CORE_BYTES_PER_TRI * len(F) / 1024 ** 3
    if need > ram_gb:
        raise mc.MeshError("this file needs about %.1f GB of RAM - raise the RAM limit" % need)
    stage("Checking mesh (before)...")
    a0 = mc.analyse(P, F)
    report(a0, "BEFORE")
    size = (P.max(0) - P.min(0)) if len(P) else np.zeros(3)
    log("    size: %s mm" % " x ".join("%.4g" % x for x in size))
    if len(P) and size.max() < 1.0:
        issues.append("the part is only %.3g mm big - if the STL was exported in metres (or "
                      "cm), set millimetres in the exporting program; STEP is written in mm"
                      % size.max())
        log("    NOTE: " + issues[-1])

    rebuilt = False
    open_soup = a0["open_edges"] > 0 and len(a0["bodies"]) > 1 and \
        sum(1 for b in a0["bodies"] if not b["closed"]) >= 2
    if do_repair and (one_solid or open_soup):
        if one_solid:
            P, F, rep, note = make_one_solid(P, F, a0)
            if note:
                issues.append(note)
                log("    NOTE: " + note)
                # the rebuilt surface is only as exact as its grid: simplify it
                # within half a grid step (far fewer STEP faces)
                rebuilt = True
                cell = getattr(make_one_solid, "cell", 0.0)
                if 0.5 * cell > dev:
                    dev = 0.5 * cell
                    log("    the rebuilt surface is simplified within %.3f mm" % dev)
                if not max_faces:
                    # a rebuilt surface is never perfectly flat, so flat areas
                    # merge poorly - keep the file light enough to open in CAD
                    max_faces = 30000
                    log("    Light for CAD set to 30 000 faces for the rebuilt solid")
        else:
            # separate open surface patches (each CAD face exported on its
            # own): sew the seams first, then the normal repair fills the rest
            import sew
            stage("Sewing touching surfaces...")
            P, F, _ = sew.sew_patches(P, F, max_gap=0, log=log)
            P, F, rep = mc.repair(P, F)
        CHECK["repaired"] = True
        for r in rep:
            log("    repair: " + r)
        if mc.is_clean(mc.analyse(P, F)):
            P, F, rep2 = cad_tidy(P, F)
            for r in rep2:
                log("    CAD tolerance: " + r)
        P, si_left = self_intersection_pass(P, F, "before conversion")
    elif do_repair:
        stage("Repairing mesh...")
        P, F, rep = mc.repair(P, F)
        CHECK["repaired"] = bool(rep)
        for r in rep:
            log("    repair: " + r)
        if not rep:
            log("    nothing to repair.")
        if mc.is_clean(mc.analyse(P, F)):
            P, F, rep2 = cad_tidy(P, F)
            for r in rep2:
                log("    CAD tolerance: " + r)
            if rep2:
                CHECK["repaired"] = True
        P, si_left = self_intersection_pass(P, F, "before conversion")
    else:
        si_left = None
    P, F, nsplit = mc.split_shared_vertices(P, F)
    if nsplit:
        log("    %d point(s) shared by touching bodies - each body gets its own copy" % nsplit)
    a1 = mc.analyse(P, F)
    if not mc.is_clean(a1):
        issues.append("mesh is not a clean closed solid (repair %s)" % ("failed" if do_repair else "off"))
    elif adaptive:
        try:
            return convert_adaptive(P, F, a0, a1, adaptive, out_path, ram_gb, list(issues), t0,
                                    do_verify)
        except mc.MeshError as e:
            log("    adaptive output not possible for this part (%s) - writing the normal "
                "faceted solid instead (exact copy of the mesh)" % e)
            issues.append("adaptive mode was not possible (%s) - saved as a normal faceted solid" % e)
            quality, label, dev = 4, QUALITY[4][0], 0.0
    if adaptive and not mc.is_clean(a1):
        issues.append("adaptive mode needs a clean closed mesh - saved as a normal faceted solid")
        quality, label, dev = 4, QUALITY[4][0], 0.0

    stage("Building faces (merging flat areas)...")
    bodies, ntri, nfaces = mc.make_bodies(P, F, merge=True)
    P0, F0, genus_ref = P, F, genus_list(a1)      # exact reference for Light for CAD
    simplified = False
    if dev > 0:
        res = simplify(P, F, dev, a1, keep_holes=not rebuilt)
        if res is None:
            log("    no simplification possible within %.3f mm - keeping full detail" % dev)
        else:
            P2, F2, _ = res
            si2 = si_left
            if do_repair:
                P2, si2 = self_intersection_pass(P2, F2, "after simplification")
            stage("Building faces (merging flat areas)...")
            P2, F2, _ = mc.split_shared_vertices(P2, F2)
            b2, ntri2, nf2 = mc.make_bodies(P2, F2, merge=True)
            if nf2 < nfaces:
                log("    simplified: %d STEP faces instead of %d" % (nf2, nfaces))
                P, F, bodies, ntri, nfaces, si_left = P2, F2, b2, ntri2, nf2, si2
                a1 = mc.analyse(P, F)
                simplified = True
            else:
                log("    simplified mesh would need MORE STEP faces (%d vs %d: flat areas are "
                    "already merged losslessly) - keeping full detail" % (nf2, nfaces))
            del P2, F2, b2
    if max_faces and nfaces > max_faces:
        best, cap = lighten(P0, F0, P, F, nfaces, max_faces, genus_ref)
        if best is None:
            log("    Light for CAD: not possible without closing holes or moving the surface "
                "more than %.2f mm - keeping %d faces" % (cap, nfaces))
            issues.append("Light for CAD: could not get below %d faces without closing holes or "
                          "moving the surface more than %.2f mm - kept %d faces"
                          % (max_faces, cap, nfaces))
        else:
            P2, F2, b2, ntri2, nf2, d = best
            si2 = None
            if do_repair:
                Pm, si2 = self_intersection_pass(P2, F2, "after Light for CAD")
                if not np.array_equal(Pm, P2):           # vertices moved: rebuild faces
                    P2 = Pm
                    b2, ntri2, nf2 = mc.make_bodies(P2, F2, merge=True)
            P, F, bodies, ntri, nfaces, si_left = P2, F2, b2, ntri2, nf2, si2
            a1 = mc.analyse(P, F)
            simplified = True
            dev = max(dev, cap)                # what Light for CAD may move the surface
            log("    Light for CAD: %d STEP faces, max deviation from the STL %.3f mm"
                % (nfaces, d))
            if nfaces > max_faces:
                issues.append("Light for CAD: got down to %d faces (limit %d) - more would close "
                              "holes or move the surface more than %.2f mm" % (nfaces, max_faces, cap))
        P0 = F0 = None
    if do_repair and simplified:
        # simplified: the simplifier may have made new tiny edges / needles
        Pt, Ft, rep2 = cad_tidy(P, F)
        if rep2:
            for r in rep2:
                log("    CAD tolerance (after simplifying): " + r)
            P, F = Pt, Ft
            P, F, _ = mc.split_shared_vertices(P, F)
            bodies, ntri, nfaces = mc.make_bodies(P, F, merge=True)
            a1 = mc.analyse(P, F)
    if si_left:
        issues.append("%d self-intersection(s) remain - the mesh crosses itself there; some CAD programs "
                      "may refuse such a solid (Repair on, or a lower Quality, usually removes them)" % si_left)
    log("    %d triangles -> %d STEP faces (%.1fx fewer)" % (ntri, nfaces, ntri / max(nfaces, 1)))

    out_dir = os.path.dirname(os.path.abspath(out_path))
    tmp_path = os.path.join(out_dir, ".~stl2step_%d.step" % os.getpid())
    try:
        name = os.path.splitext(os.path.basename(out_path))[0]
        base_issues = list(issues)
        for attempt in (0, 1):
            issues = list(base_issues)
            stage("Writing STEP...")
            mc.write_step(tmp_path, P, bodies, name)

            stage("Checking STEP file (after)...")
            v = mc.verify_step(tmp_path)
            vol_mesh = abs(a1["volume"])
            rel = abs(v["volume"] - vol_mesh) / max(vol_mesh, 1e-12)
            g_after = sorted(b["genus"] for b in v["bodies"])
            log("AFTER : %d solid bod%s, %d faces, volume %.3f mm3 (mesh %.3f, diff %.1e)" % (
                v["solids"], "y" if v["solids"] == 1 else "ies", v["faces"], v["volume"], vol_mesh, rel))
            g_want = genus_list(a1, solids_only=True)
            log("    through-holes per body: %s (mesh: %s)" % (
                _short(g_after), _short(g_want)))
            if v["problems"]:
                raise mc.MeshError("STEP self-check failed: " + "; ".join(v["problems"][:3]))
            if rel > 1e-5:
                raise mc.MeshError("STEP volume does not match the mesh (%.2e)" % rel)
            if g_after != g_want:
                issues.append("through-hole count changed (%s -> %s)" % (_short(g_want), _short(g_after)))
            if a0["open_edges"] and genus_list(a0) != genus_list(a1):
                log("    note: through-holes differ from the original STL because gaps were closed")

            pk = peak_ram_gb()
            if pk is not None:
                log("    peak RAM so far (conversion): %.2f GB" % pk)
            cad_s = None
            surfaces = invalid = None          # what the CAD kernel saw, if it is not a clean solid
            if do_verify:
                est = 0.3 + OCCT_BYTES_PER_FACE * nfaces / 1024 ** 3
                if est > ram_gb:
                    log("    CAD-kernel check skipped: needs ~%.1f GB, limit is %g GB" % (est, ram_gb))
                    issues.append("independent CAD-kernel check skipped - it needs ~%.0f GB RAM "
                                  "(limit %g GB). The app's own STEP check passed." % (est + 0.49, ram_gb))
                else:
                    stage("CAD-kernel check (OpenCASCADE loads the STEP)...")
                    dst = tmpfile("verify.json")
                    ok, why = kernel("verify", [tmp_path, dst], timeout=OCCT_TIMEOUT)
                    if ok:
                        with open(dst) as f:
                            k = json.load(f)
                        os.remove(dst)
                        cad_s = k["seconds"]
                        log("    CAD kernel: %d solid(s), closed=%s, valid=%s, volume %.3f mm3 (%.0f s)" % (
                            k["solids"], k["closed"], k["valid"], k["volume"], k["seconds"]))
                        if k["seconds"] > 120 and quality > 0:
                            log("    hint: loading took %.0f s - a lower Quality setting gives a "
                                "lighter file that opens faster in CAD." % k["seconds"])
                        what = "%d solid(s), closed=%s, valid=%s (the app wrote %d solid%s)" % (
                            k["solids"], k["closed"], k["valid"], v["solids"], "" if v["solids"] == 1 else "s")
                        if not (k["closed"] and k["solids"] == v["solids"]):
                            surfaces = what
                        elif not k["valid"]:
                            invalid = what
                    else:
                        log("    CAD-kernel check did not finish (%s) - result not affected" % why)
                        issues.append("independent CAD-kernel check did not finish (%s). The app's "
                                      "own STEP check passed." % why)
                        if quality > 0:
                            issues.append("this model is slow to load in CAD at this detail level - "
                                          "for faster opening convert it again with a lower Quality "
                                          "setting (e.g. Medium or Draft).")
            if (surfaces or invalid) and attempt == 0:
                # merged flat faces with odd outlines are the usual reason: every
                # triangle its own face is the simplest form a CAD kernel can read
                log("    the CAD kernel does not read this as a clean solid (%s) - writing every "
                    "triangle as its own face and checking again" % (surfaces or invalid))
                first_problem = surfaces or invalid
                bodies, ntri, nfaces = mc.make_bodies(P, F, merge=False)
                continue
            if attempt == 1 and cad_s is None:
                issues.append("the first STEP was not read as a clean solid by the CAD kernel (%s); the "
                              "rewritten one (every triangle its own face) could not be checked - it may "
                              "open as surfaces in CAD" % first_problem)
            elif attempt == 1 and not (surfaces or invalid):
                log("    rewritten with every triangle as its own face: the CAD kernel reads it as a "
                    "clean solid")
            break
        if one_solid and v["solids"] > 1 and not (surfaces or invalid):
            fz = fuse_pass(tmp_path, name, v["solids"])
            if fz is not None:
                nfaces = fz["faces"]
                v = dict(v, solids=fz["solids"])
                CHECK["skip"] = "the bodies were fused into one - the check compares meshes"
            if v["solids"] > 1:
                issues.append("%d separate solid bodies - they do not touch each other, so they cannot "
                              "be joined into one" % v["solids"])
        if round_holes and not (surfaces or invalid):
            rh = round_holes_pass(P, F, tmp_path, name, nfaces, ram_gb, issues)
            if rh is not None:
                nfaces = rh["faces"]
                CHECK["skip"] = "round holes were made exact cylinders - the check compares meshes"
        if surfaces:
            # never save a "solid" that CAD programs open as loose surfaces
            raise mc.MeshError(
                "the CAD kernel reads the result as SURFACES, not as a closed solid (%s) - nothing was "
                "saved. The mesh probably crosses itself (see the self-intersection lines in the log): "
                "turn Repair on, or use a lower Quality / Light for CAD, or fix the model where it "
                "crosses itself." % surfaces)
        if invalid:
            issues.append("the CAD kernel reads one closed solid but reports it as not fully valid (%s) - "
                          "some CAD programs may import it as surfaces" % invalid)
        if nfaces > 150000 and cad_s is None:
            issues.append("very big faceted STEP (%d faces) that could not be checked by the CAD kernel - "
                          "many CAD programs open such a file very slowly or import it as surfaces. "
                          "Light for CAD (30 000 faces) or a lower Quality gives a solid that opens well."
                          % nfaces)
        emit({"type": "result", "faces": nfaces, "cad_seconds": cad_s})
        out_path = finish_file(tmp_path, out_path, issues)
        CHECK.update(out=out_path, faces=nfaces, allowed=dev)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    size_mb = os.path.getsize(out_path) / 1024 ** 2
    pk = peak_ram_gb()
    if pk is not None:
        log("Peak RAM used: %.2f GB (limit %g GB)" % (pk, ram_gb))
    kind = "clean" if not issues else "warn"
    msg = "%s: %d solid bod%s, %d faces, %.1f MB, %.0f s" % (
        "CLEAN SOLID" if kind == "clean" else "SOLID (see notes)", v["solids"],
        "y" if v["solids"] == 1 else "ies", nfaces, size_mb, time.time() - t0)
    return kind, msg, issues


def _clean_step_header(path, name, desc="Exact solid from OpenSCAD CSG"):
    """The CAD kernel's STEP writer puts the file path and default author
    strings into the header - replace the header with a neutral one."""
    with open(path, "r", encoding="latin-1", newline="") as f:
        text = f.read()
    a = text.find("HEADER;")
    b = text.find("FILE_SCHEMA", a)
    if a < 0 or b < 0:
        raise mc.MeshError("unexpected STEP header from the CAD kernel")
    pname = "".join(ch for ch in name if 32 <= ord(ch) < 127 and ch not in "'\\")[:60]
    head = ("HEADER;\nFILE_DESCRIPTION(('%s'),'2;1');\n"
            "FILE_NAME('%s','%s',(''),(''),'%s','%s','');\n"
            % (desc, pname, time.strftime("%Y-%m-%dT%H:%M:%S"), mc.APP_ID, mc.APP_ID))
    text = text[:a] + head + text[b:]
    # product names the kernel invents ('Open CASCADE STEP translator ...')
    import re
    text = re.sub(r"PRODUCT\(\s*'[^']*'\s*,\s*'[^']*'", "PRODUCT('%s','%s'" % (pname, pname), text)
    text = text.replace("Open CASCADE STEP translator", "Facetwright")
    with open(path, "w", encoding="latin-1", newline="") as f:
        f.write(text)


def _rm(*paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def convert_step(in_path, out_path, quality, ram_gb, do_repair, do_verify, max_faces, adaptive,
                 round_holes=False):
    """STEP in (typically loose SURFACES that CAD could not knit) -> ONE
    closed solid. First exactly in the CAD kernel (sewing at growing
    tolerances, shells -> solids -> fused); if that cannot close it, the
    surfaces are triangulated and joined / rebuilt by the mesh tools."""
    t0 = time.time()
    issues = []
    out_path = check_output(out_path, issues)
    CHECK["skip"] = "STEP input - there is no original mesh to compare with"
    log("Settings: STEP input -> one solid, RAM limit %g GB" % ram_gb)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    tmp_path = os.path.join(out_dir, ".~stl2step_%d.step" % os.getpid())
    info = tmpfile("sew.json")
    npz = tmpfile("faces.npz")
    try:
        stage("Sewing the surfaces in the CAD kernel...")
        ok, why = kernel("sewsolid", [in_path, tmp_path, info, "0.2"], timeout=6 * 60)
        res = None
        if os.path.exists(info):
            with open(info) as f:
                res = json.load(f)
        if res is None and "timed out" in (why or ""):
            log("    joining in the CAD kernel takes too long (%s) - joining them as a mesh" % why)
            res = {"input": {}, "input_faces": 0}
        elif res is None:
            raise mc.MeshError("the STEP file could not be read (%s)" % (why or "unknown error"))
        inp = res.get("input", {})
        log("BEFORE: %d face(s), %d shell(s), %d solid(s)%s" % (
            res.get("input_faces", 0), inp.get("shells", 0), inp.get("solids", 0),
            "" if inp.get("closed") else " - not closed (surfaces)"))
        for tr in res.get("tries", []):
            log("    joining at %.4g mm (%s): %d shell(s), %d closed, %d loose face(s)" % (
                tr["tol"], tr.get("method", "sewing"), tr["shells"], tr["closed"], tr["loose_faces"]))
        r = res.get("result")
        if ok and r and r["valid"] and r["closed"] and r["solids"] >= 1:
            log("    sewn into %d closed solid%s at %.4g mm (exact surfaces kept)" % (
                r["solids"], "" if r["solids"] == 1 else "s", res["tol"]))
            if r["solids"] > 1:
                issues.append("%d separate solids - the surfaces form bodies that do not touch, so "
                              "they cannot be one solid" % r["solids"])
            name = os.path.splitext(os.path.basename(out_path))[0]
            _clean_step_header(tmp_path, name, "Solid sewn from surfaces")
            stage("Checking STEP file (after)...")
            k, why = occt_verify(tmp_path, ram_gb, r["faces"])
            if k is None:
                raise mc.MeshError("CAD-kernel check of the result did not run (%s)" % why)
            log("AFTER : %d solid(s), %d faces, volume %.3f mm3, valid=%s closed=%s" % (
                k["solids"], k["faces"], k["volume"], k["valid"], k["closed"]))
            if not (k["valid"] and k["closed"]) or k["solids"] != r["solids"]:
                raise mc.MeshError("the sewn solid did not read back as a valid closed solid")
            emit({"type": "result", "faces": k["faces"], "cad_seconds": k["seconds"]})
            out_path = finish_file(tmp_path, out_path, issues)
            size_mb = os.path.getsize(out_path) / 1024 ** 2
            kind = "clean" if not issues else "warn"
            return kind, "%s: %d solid bod%s sewn from surfaces, %d faces, %.2f MB, %.0f s" % (
                "CLEAN SOLID" if kind == "clean" else "SOLID (see notes)", k["solids"],
                "y" if k["solids"] == 1 else "ies", k["faces"], size_mb, time.time() - t0), issues
        log("    the CAD kernel cannot close these surfaces (gaps, overlapping or doubled "
            "surfaces) - joining them as a mesh instead")
        _rm(tmp_path)
        stage("Triangulating the surfaces...")
        ok, why = kernel("tessfaces", [in_path, npz, "0.005"], timeout=OCCT_TIMEOUT)
        if not ok:
            raise mc.MeshError("the STEP surfaces could not be triangulated (%s)" % why)
        with np.load(npz, allow_pickle=False) as d:
            P, F = d["P"].copy(), d["F"].copy()
        log("    %d triangles from the surfaces" % len(F))
    finally:
        _rm(info, npz, tmp_path)
    kind, msg, iss = convert(in_path, out_path, quality, ram_gb, True, do_verify, max_faces, adaptive,
                             mesh=(P, F), one_solid=True, round_holes=round_holes)
    return kind, msg, issues + list(iss)


def make_one_solid(P, F, a0):
    """Open surface patches -> closed solid(s): sew the seams (and small
    gaps); if the normal repair still cannot close it cleanly, rebuild one
    solid from the volume the surfaces enclose."""
    import sew
    import solidify
    stage("Joining surfaces into one solid...")
    Ps, Fs, _ = sew.sew_patches(P, F, log=log)
    P2, F2, rep = mc.repair(Ps, Fs)
    a2 = mc.analyse(P2, F2)
    if mc.is_clean(a2):
        # closed bodies (overlapping ones are fused exactly after writing)
        for r in rep:
            log("    repair: " + r)
        return P2, F2, rep, None
    log("    sewing + repair give no clean closed solid - rebuilding ONE solid from the "
        "enclosed volume")
    stage("Rebuilding one solid from the enclosed volume...")
    P3, F3, info = solidify.solidify(P, F, log=log)
    P3, F3, rep3 = mc.repair(P3, F3)
    for r in rep3:
        log("    repair: " + r)
    note = ("rebuilt as one solid from the volume the surfaces enclose (grid %.3g mm): flat faces lie "
            "on the original surfaces, sharp edges and details smaller than about %.2g mm "
            "are approximated" % (info["cell"], 2 * info["cell"]))
    make_one_solid.cell = info["cell"]
    return P3, F3, ["rebuilt from the enclosed volume"] + rep3, note


def fuse_pass(tmp_path, name, nsolids):
    """Overlapping / touching solid bodies -> fused (CAD-kernel boolean
    union, exact). Replaces tmp_path when the result checks out."""
    stage("Fusing the bodies into one solid...")
    out, js = tmpfile("fused.step"), tmpfile("fused.json")
    try:
        ok, why = kernel("fuse", [tmp_path, out, js], timeout=OCCT_TIMEOUT)
        res = None
        if os.path.exists(js):
            with open(js) as f:
                res = json.load(f)
        if not ok or not res or "error" in res:
            log("    fusing the %d bodies failed (%s) - kept as separate solids"
                % (nsolids, (res or {}).get("error") or why))
            return None
        a = res["after"]
        if not (a["valid"] and a["closed"]) or a["solids"] >= nsolids:
            log("    fusing gave no fewer valid solids (%d) - kept as %d separate solids"
                % (a["solids"], nsolids))
            return None
        _clean_step_header(out, name, "Solid fused from overlapping bodies")
        os.replace(out, tmp_path)
        log("    %d bodies fused into %d solid%s (%d faces, volume %.3f mm3)" % (
            nsolids, a["solids"], "" if a["solids"] == 1 else "s", a["faces"], a["volume"]))
        return a
    finally:
        _rm(out, js)


def round_holes_pass(P, F, tmp_path, name, nfaces, ram_gb, issues):
    """Clean round holes: holes filled in the mesh, true cylinders cut back
    in by the CAD kernel. Replaces tmp_path when everything checks out."""
    import holes as ho
    stage("Clean round holes: finding holes...")
    H, _, cnt = ho.find(P, F)
    H = ho.check_outside(P, F, H)
    sk = cnt["skipped"]
    if not H:
        log("    clean round holes: no plain round hole found%s" % (
            " (left as they are: %s)" % ", ".join("%d %s" % (v, k) for k, v in sk.items()) if sk else ""))
        return None
    log("    clean round holes: %d hole(s) (%s)%s" % (
        len(H), ", ".join(sorted({"%.3g mm" % (2 * h["r"]) for h in H})),
        "; left as they are: " + ", ".join("%d %s" % (v, k) for k, v in sk.items()) if sk else ""))
    Pf, Ff = ho.fill(P, F, H)
    af = mc.analyse(Pf, Ff)
    if not mc.is_clean(af):
        log("    clean round holes: filling the holes did not give a clean solid - skipped")
        return None
    plain = tmpfile("filled.step")
    tools = tmpfile("holes.json")
    outj = tmpfile("holes_out.json")
    cut = tmpfile("holes_cut.step")
    try:
        Pf, Ff, _ = mc.split_shared_vertices(Pf, Ff)
        bodies, _, _ = mc.make_bodies(Pf, Ff, merge=True)
        mc.write_step(plain, Pf, bodies, name)
        with open(tools, "w") as f:
            json.dump(ho.tools(H), f)
        stage("Clean round holes: cutting exact cylinders...")
        ok, why = kernel("holes", [plain, tools, cut, outj], timeout=OCCT_TIMEOUT)
        res = None
        if os.path.exists(outj):
            with open(outj) as f:
                res = json.load(f)
        if not ok or not res or "error" in res or "after" not in res:
            log("    clean round holes: the CAD kernel could not cut the holes (%s) - kept faceted"
                % ((res or {}).get("error") or why))
            return None
        b, a = res["before"], res["after"]
        hv = sum(np.pi * h["r"] ** 2 * (h["h1"] - h["h0"]) for h in H)
        want = b["volume"] - hv
        if not (a["valid"] and a["closed"]) or a["solids"] != b["solids"] or \
                abs(a["volume"] - want) > 0.03 * hv + 1e-6 * b["volume"] or res["round_faces"] < len(H):
            log("    clean round holes: result did not check out (%d solid(s), valid=%s, volume %.3f, "
                "expected %.3f) - kept faceted" % (a["solids"], a["valid"], a["volume"], want))
            return None
        _clean_step_header(cut, name, "Solid with exact round holes")
        os.replace(cut, tmp_path)
        log("    clean round holes: %d exact cylinder face(s), %d faces in total (was %d)" % (
            res["round_faces"], a["faces"], nfaces))
        return a
    finally:
        _rm(plain, tools, outj, cut)


def convert_csg(in_path, out_path, quality, ram_gb, do_repair, do_verify, max_faces, adaptive):
    import csg_import as ci
    t0 = time.time()
    issues = []
    stage("Reading OpenSCAD CSG...")
    try:
        root = ci.parse_file(in_path)
    except ci.CsgError as e:
        raise mc.MeshError("OpenSCAD file: %s" % e)
    nobj = ci.count(root) - 1
    if ci.is_mesh_only(root):
        try:
            parts = ci.polyhedra_mesh(root)
        except ci.CsgError as e:
            raise mc.MeshError("OpenSCAD file: %s" % e)
        if not parts:
            raise mc.MeshError("OpenSCAD file contains no objects")
        Ps, Fs, off = [], [], 0
        for P_, F_ in parts:
            Ps.append(P_)
            Fs.append(F_ + off)
            off += len(P_)
        P = np.concatenate(Ps)
        F = np.concatenate(Fs) if Fs else np.zeros((0, 3), np.int64)
        if not np.isfinite(P).all() or not len(F) or len(F) > mc.MAX_FACETS:
            raise mc.MeshError("OpenSCAD file: invalid or too large polyhedron data")
        # same as an STL: one triangle soup (shared points kept)
        log("OpenSCAD file: %d polyhedron(s), %d points, %d triangles - converted like a mesh "
            "(all mesh options apply)" % (len(parts), len(P), len(F)))
        return convert(in_path, out_path, quality, ram_gb, True, do_verify, max_faces, adaptive,
                       mesh=(P, F))
    log("OpenSCAD file: %d objects (primitives, transforms, booleans) - building an EXACT CAD "
        "solid: true cylinders, cones and spheres, flat faces as planes" % nobj)
    if quality != 4 or max_faces or adaptive:
        log("    (Quality / Light / Adaptive settings are not needed: the result is exact)")
    out_path = check_output(out_path, issues)
    CHECK["skip"] = "exact OpenSCAD model - there is no original mesh to compare with"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    tmp_path = os.path.join(out_dir, ".~stl2step_%d.step" % os.getpid())
    src, info = tmpfile("csg.json"), tmpfile("csg_info.json")
    try:
        with open(src, "w") as f:
            json.dump(ci.to_json(root), f)
        stage("Building the solid in the CAD kernel (booleans)...")
        ok, why = kernel("csg", [src, tmp_path, info], timeout=30 * 60)
        res = None
        if os.path.exists(info):
            with open(info) as f:
                res = json.load(f)
        if not ok or res is None or "error" in res:
            raise mc.MeshError("OpenSCAD model could not be built: %s"
                               % ((res or {}).get("error") or why or "unknown error"))
        for n in res.get("notes", []):
            log("    note: " + n)
        kinds = res.get("kinds", {})
        names = {"Plane": "flat", "Cylinder": "cylinder", "Cone": "cone", "Sphere": "sphere",
                 "Toroid": "torus", "BSplineSurface": "free-form"}
        log("    built in %.1f s: %d solid(s), %d faces (%s)" % (
            res["seconds"], res["solids"], res["faces"],
            ", ".join("%d %s" % (v, names.get(k, k)) for k, v in sorted(kinds.items()))))
        if not res["valid"]:
            raise mc.MeshError("the CAD kernel produced an invalid solid for this model")
        name = os.path.splitext(os.path.basename(out_path))[0]
        _clean_step_header(tmp_path, name)
        stage("Checking STEP file (after)...")
        k, why = occt_verify(tmp_path, ram_gb, res["faces"])
        if k is None:
            raise mc.MeshError("CAD-kernel check of the result did not run (%s)" % why)
        log("AFTER : %d solid(s), %d faces, volume %.3f mm3 (built %.3f), valid=%s closed=%s, "
            "opened in %.1f s" % (k["solids"], k["faces"], k["volume"], res["volume"], k["valid"],
                                  k["closed"], k["seconds"]))
        if not (k["valid"] and k["closed"]) or k["solids"] != res["solids"] or \
                abs(k["volume"] - res["volume"]) > 1e-6 * max(abs(res["volume"]), 1.0):
            raise mc.MeshError("the written STEP did not read back identically")
        emit({"type": "result", "faces": res["faces"], "cad_seconds": k["seconds"]})
        out_path = finish_file(tmp_path, out_path, issues)
    finally:
        for p in (src, info, tmp_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    size_mb = os.path.getsize(out_path) / 1024 ** 2
    kind = "clean" if not issues else "warn"
    msg = "%s: %d exact solid(s), %d faces, %.2f MB, %.0f s" % (
        "CLEAN SOLID" if kind == "clean" else "SOLID (see notes)", k["solids"], res["faces"],
        size_mb, time.time() - t0)
    return kind, msg, issues


def main():
    argv = sys.argv[1:]
    if len(argv) < 2:
        finish(False, "Internal error: bad arguments.")
    in_path, out_path = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    opts = {"--quality": "4", "--ram": "8", "--repair": "1", "--verify": "1", "--maxfaces": "0",
            "--adaptive": "0", "--dimcheck": "0", "--onesolid": "0", "--roundholes": "0"}
    i = 2
    while i < len(argv) - 1:
        if argv[i] in opts:
            opts[argv[i]] = argv[i + 1]
        i += 2
    try:
        quality = int(opts["--quality"])
        ram = float(opts["--ram"])
        max_faces = int(opts["--maxfaces"])
        adaptive = int(opts["--adaptive"])
        if adaptive not in (0, 1, 2, 3):
            raise ValueError
        if quality not in QUALITY or not (1 <= ram <= 64) or not (
                max_faces == 0 or 1000 <= max_faces <= 10_000_000):
            raise ValueError
    except ValueError:
        finish(False, "Internal error: bad options.")
    is_csg = in_path.lower().endswith(".csg")
    is_step = in_path.lower().endswith((".step", ".stp"))
    if not (in_path.lower().endswith(".stl") or is_csg or is_step):
        finish(False, "Input must be an .stl, a .step / .stp or an OpenSCAD .csg file.")
    if not out_path.lower().endswith((".step", ".stp")):
        finish(False, "Output must be a .step / .stp file.")
    if is_step and os.path.normcase(in_path) == os.path.normcase(out_path):
        finish(False, "Choose a different name for the output - it would overwrite the input STEP.")
    if not set_memory_limit(ram):
        log("note: could not set the hard memory limit on this system")
    one_solid = opts["--onesolid"] == "1"
    round_holes = opts["--roundholes"] == "1"
    try:
        args = (in_path, out_path, quality, ram, opts["--repair"] == "1", opts["--verify"] == "1",
                max_faces, adaptive)
        if is_csg:
            kind, msg, issues = convert_csg(*args)
        elif is_step:
            kind, msg, issues = convert_step(*args, round_holes=round_holes)
        else:
            kind, msg, issues = convert(*args, one_solid=one_solid, round_holes=round_holes)
    except MemoryError:
        finish(False, "Ran out of the allowed memory (%g GB) - raise the RAM limit "
                      "or lower the quality." % ram)
    except mc.MeshError as e:
        finish(False, str(e))
    except Exception as e:
        finish(False, "%s: %s" % (type(e).__name__, e))
    if opts["--dimcheck"] == "1":        # the STEP is already saved - this only reports
        try:
            notes = dimension_check(in_path, ram)
        except MemoryError:
            notes = ["dimension check ran out of the allowed memory (%g GB) - skipped" % ram]
            log("Dimension check: " + notes[0])
        except Exception as e:
            notes = ["dimension check could not run (%s: %s)" % (type(e).__name__, e)]
            log("Dimension check: " + notes[0])
        if notes:
            issues = list(issues) + notes
            if kind == "clean":
                kind = "warn"
                msg = msg.replace("CLEAN SOLID", "SOLID (see notes)", 1)
        pk = peak_ram_gb()
        if pk is not None:
            log("Peak RAM used incl. dimension check: %.2f GB (limit %g GB)" % (pk, ram))
    finish(True, msg, kind, issues)


if __name__ == "__main__":
    main()
