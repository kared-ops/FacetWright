# ======================================================================
# Surface texture -> solid STEP - worker process.
#
#   python -I -B texture_worker.py <in.stl|.obj|.step|.stp> <out.step> [options]
#     --pattern noise|blocky|checker|pyramid-lowpoly|pyramid|stripes|bricks
#     --cell mm      even triangle size of the working mesh (shape accuracy)
#     --size mm      pattern size (stone grain / facet / pyramid / stripe width)
#     --height mm    max texture height      --minh mm   min texture height
#     --jitter 0-0.4 sideways shift (share of the size)
#     --sharp 0-1    rough: round -> ridged; even: hard step -> soft slope
#     --octaves N    rough stone: 1 = even grain, more = mixed sizes
#     --seed N       other seed = other random pattern
#     --angle deg    rotation of the pyramid grid / stripe direction
#     --corner mm    fade the texture where the part is rounded tighter (0 = off)
#     --innerwall 0/1  keep the wall of a central opening smooth (= --region outside)
#     --region all|outside|top|bottom|sides   where the texture goes
#     --mirrorx 0/1 --mirrory 0/1  symmetric random pattern
#     --ram GB --verify 0/1 --stl 0/1 (also save the textured STL)
#     --keepholes 0/1   holes and slots stay smooth (no texture)
#     --edgemargin mm   texture fades out towards sharp edges (0 = off)
#     --autofaces N  coarser mesh steps until the part has <= N triangles (0 = off)
#     --autothin 0/1 finer mesh steps while thin walls break / cross the mesh
#     --random 0-1   low-poly pyramids: 0 = regular, 1 = faceted rock (random);
#                    bricks: 0 = machine-laid, 1 = hand-laid, worn bricks
#     --picks "x,y,z,nx,ny,nz[,r];..."  picks made in the preview (with --region picked):
#                    6 values = a whole face; r > 0 paints, r < 0 erases within r mm
#     --picksfile f.json  the same picks as a JSON list (no command-line length limit)
#     --prepare 1    preview: only remesh, write the working mesh to <out>.npz
#                    (picked faces: only the picked area is remeshed, see prepare_hybrid)
#     --pickprep 1   pick preview: the part as it is (light mesh, no remesh) -> <out>.npz
#     --pickmesh file  the light mesh the faces were picked on (with --region picked),
#                    optionally with the selection exactly as shown ("sel")
#     --work file    reuse such a working mesh (same cell) instead of remeshing
# Progress: one JSON object per line on stdout (same as stl2step_worker).
#
# Security: same as stl2step_worker - no network, input validated before
# use, the OBJ reader reads only points and faces (no material/texture
# files are opened), CAD-kernel work in separate processes, hard RAM limit.
# ======================================================================
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import meshcore as mc  # noqa: E402
import stl2step_worker as sw  # noqa: E402
import texture as tx  # noqa: E402

# big collapse jobs run on several cores (separate processes, same RAM limit)
tx.WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))

MAX_OBJ_BYTES = 2 * 1024 ** 3
MAX_WORK_TRIS = 3_000_000          # working mesh after remeshing
PICK_MAX_TRIS = 80_000             # light mesh for picking faces (fast to show and click)


def read_obj(path):
    """Points and faces only ('v' and 'f' lines); polygons are fanned into
    triangles; negative (relative) indices supported; everything else ignored."""
    size = os.path.getsize(path)
    if size > MAX_OBJ_BYTES:
        raise mc.MeshError("OBJ file is larger than 2 GB - refusing.")
    with open(path, "rb") as f:
        data = f.read().decode("utf-8", "replace")
    V, Fs = [], []
    nv = 0
    for ln in data.splitlines():
        if ln.startswith("v "):
            p = ln.split()
            if len(p) < 4:
                raise mc.MeshError("OBJ: bad point line")
            V.append((float(p[1]), float(p[2]), float(p[3])))
            nv += 1
        elif ln.startswith("f "):
            idx = []
            for tok in ln.split()[1:]:
                k = int(tok.split("/")[0])
                k = k - 1 if k > 0 else nv + k
                if not (0 <= k < nv):
                    raise mc.MeshError("OBJ: face refers to a missing point")
                idx.append(k)
            for i in range(1, len(idx) - 1):
                Fs.append((idx[0], idx[i], idx[i + 1]))
            if len(Fs) > mc.MAX_FACETS:
                raise mc.MeshError("OBJ: too many faces")
    if not Fs:
        raise mc.MeshError("OBJ file contains no faces")
    P = np.array(V, dtype=np.float64)
    if not np.isfinite(P).all():
        raise mc.MeshError("OBJ contains invalid numbers (NaN/Inf)")
    return P, np.array(Fs, dtype=np.int64)


def read_input(path, cell):
    low = path.lower()
    if low.endswith(".stl"):
        sw.stage("Reading STL...")
        return mc.read_stl(path, log=lambda *_: None)
    if low.endswith(".obj"):
        sw.stage("Reading OBJ...")
        return read_obj(path)
    sw.stage("Reading STEP (CAD kernel)...")
    dst = sw.tmpfile("tess.npz")
    ok, why = sw.kernel("tessellate", [path, dst, "%.6g" % min(0.05, 0.05 * cell)], timeout=30 * 60)
    if not ok or not os.path.isfile(dst):
        if "exit code 3" in why:
            raise mc.MeshError("the STEP file contains no solid body")
        raise mc.MeshError("the STEP file could not be read (%s)" % why)
    with np.load(dst, allow_pickle=False) as d:
        P, F, n = d["P"].copy(), d["F"].copy(), int(d["n"][0])
    os.remove(dst)
    sw.log("    STEP: %d solid bod%s, triangulated into %d triangles" % (n, "y" if n == 1 else "ies", len(F)))
    return P, F


def write_stl(path, P, F):
    T = P[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    tmp = path + ".~tmp"
    with open(tmp, "wb") as f:
        f.write(b"Facetwright surface texture".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())
    os.replace(tmp, path)


CELL_LEVELS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)   # same steps as the GUI (stl2step_gui.CELL_LEVELS)


def est_faces(area, cell):
    return area / (0.433 * cell ** 2)


def coarser(cell):
    c = [x for x in CELL_LEVELS if x > cell + 1e-9]
    return c[0] if c else None


def finer(cell):
    c = [x for x in CELL_LEVELS if x < cell - 1e-9]
    return c[-1] if c else None


def remesh(P, F, cell, area):
    # shape accuracy of the working mesh. Small / medium parts: tight, so
    # small rounded edges keep their own row of points (no crumpled triangles
    # across them). Big parts: looser - a tight one makes them much heavier
    # and the texture collides more often around the extra tiny details
    target = est_faces(area, cell)
    tol = min(0.03, 0.05 * cell) if target < 20000 else min(0.1, 0.05 * cell)
    P0, F0 = P, F
    if len(F) > 1.5 * target:                      # dense (CAD export): fast safe coarsening first
        t = time.time()
        n0 = len(F)
        P, F, _ = tx.collapse_parallel(P, F, 0.8 * cell, 4.0 / 3.0 * cell, tol)
        sw.log("    dense input coarsened first: %d -> %d triangles (within %.2f mm, %.0f s)"
               % (n0, len(F), tol, time.time() - t))
    P, F = tx.remesh_steps(P, F, cell, tol, log=sw.log)
    # smooth faces stay smooth: no drift left from the remesh
    P, _ = tx.project_to_surface(P, F, P0, F0, max(3 * tol, 0.25), log=sw.log)
    return P, F


def prepare_mesh(in_path, o, ram):
    """Read + repair + remesh to even triangles of o['cell'] mm."""
    P, F = read_input(in_path, o["cell"])
    need = 0.3 + 1500 * len(F) / 1024 ** 3
    if need > ram:
        raise mc.MeshError("this file needs about %.1f GB of RAM - raise the RAM limit" % need)
    size = P.max(0) - P.min(0)
    sw.log("Input: %d triangles, size %s mm" % (len(F), " x ".join("%.4g" % x for x in size)))
    P, F, nw = tx.weld_seams(P, F, o["weld"])     # seams with doubled points (CAD exports)
    if nw:
        sw.log("    %d seam point(s) joined (open edges within %.3f mm)" % (nw, o["weld"]))
    sw.stage("Checking / repairing the input mesh...")
    P, F, rep = mc.repair(P, F, log=lambda *_: None)
    for r in rep:
        sw.log("    input repair: " + r)
    a = mc.analyse(P, F)
    if a["open_edges"] or a["nonmanifold_edges"]:     # zero-area slivers are fine - remeshed away
        raise mc.MeshError("the input is not a closed solid even after repair - the texture needs "
                           "a closed body")
    area = tx.surface_area(P, F)
    if o.get("auto_faces"):                       # patterns of small faces: keep the STEP usable
        while est_faces(area, o["cell"]) > o["auto_faces"] and coarser(o["cell"]):
            o["cell"] = coarser(o["cell"])
    est = area / (0.433 * o["cell"] ** 2)

    if est > MAX_WORK_TRIS:
        raise mc.MeshError("cell %.2f mm is too fine for this part (~%.1f million triangles) - use "
                           "at least %.2f mm" % (o["cell"], est / 1e6,
                                                 (area / (0.433 * MAX_WORK_TRIS)) ** 0.5 * 1.05))
    P0, F0 = P, F
    while True:
        sw.stage("Remeshing to even %.2f mm triangles..." % o["cell"])
        t = time.time()
        P, F = remesh(P0, F0, o["cell"], area)
        a = mc.analyse(P, F)
        broken = a["open_edges"] or a["nonmanifold_edges"]
        crossings = None
        if not broken and o.get("auto_thin"):
            pairs, _ = sw.detect_selfint(P, F)
            crossings = len(pairs) if pairs is not None else None
        finer_c = finer(o["cell"])
        bad = broken or (crossings is not None and crossings > max(10, 0.005 * len(F)))
        if bad and finer_c and est_faces(area, finer_c) <= MAX_WORK_TRIS and o.get("auto_thin"):
            sw.log("NOTE: walls / details thinner than %.2g mm triangles - the mesh %s; using finer "
                   "%.2g mm triangles" % (o["cell"], "broke" if broken else
                                          "crossed itself in %d places" % crossings, finer_c))
            o["cell"] = finer_c
            continue
        break
    if broken:
        raise mc.MeshError("remeshing broke the mesh (%d open, %d non-manifold edges) - the part has "
                           "details too thin for this pattern size" % (a["open_edges"], a["nonmanifold_edges"]))

    sw.log("    working mesh: %d triangles of ~%.2f mm, closed (%.0f s)" % (len(F), o["cell"],
                                                                         time.time() - t))
    return P, F, area


def prepare_hybrid(o, ram):
    """Picked faces: only they are remeshed into even triangles; every other
    face keeps the part's own triangles exactly (no remesh ripples on the
    plain faces). Built on the pick mesh - the same mesh and the same
    selection the user saw while picking."""
    P, F, rid, sel = o["pick_mesh"]
    if sel is None or len(sel) != len(F):
        P, F, rid, sel = tx.apply_picks(P, F, rid, o["picks"])
    if not sel.any():
        raise mc.MeshError("no faces are picked for this file - choose them in the Preview (Pick faces)")
    a = mc.analyse(P, F)
    if a["open_edges"] or a["nonmanifold_edges"]:
        raise mc.MeshError("the input is not a closed solid even after repair - the texture needs a closed body")
    area = tx.surface_area(P, F)
    area_sel = tx.surface_area(P, F[sel])
    if est_faces(area_sel, o["cell"]) > MAX_WORK_TRIS:
        raise mc.MeshError("cell %.2f mm is too fine for the picked area - use a bigger Size" % o["cell"])
    sw.log("Picked area: %.0f of %.0f mm2 (%d of %d triangles of the part) - only this area is remeshed, "
           "all other faces keep the part's own triangles" % (area_sel, area, int(sel.sum()), len(F)))
    while True:
        sw.stage("Remeshing the picked faces to even %.2f mm triangles..." % o["cell"])
        t = time.time()
        target = est_faces(area_sel, o["cell"])
        tol = min(0.03, 0.05 * o["cell"]) if target < 20000 else min(0.1, 0.05 * o["cell"])
        P2, F2, s2 = tx.hybrid_mesh(P, F, sel, o["cell"], tol, log=sw.log)
        a = mc.analyse(P2, F2)
        broken = a["open_edges"] or a["nonmanifold_edges"]
        crossings = None
        if not broken and o.get("auto_thin"):
            pairs, _ = sw.detect_selfint(P2, F2)
            crossings = len(pairs) if pairs is not None else None
        finer_c = finer(o["cell"])
        bad = broken or (crossings is not None and crossings > max(10, 0.005 * len(F2)))
        if bad and finer_c and est_faces(area_sel, finer_c) <= MAX_WORK_TRIS and o.get("auto_thin"):
            sw.log("NOTE: walls / details thinner than %.2g mm triangles - the mesh %s; using finer "
                   "%.2g mm triangles" % (o["cell"], "broke" if broken else
                                          "crossed itself in %d places" % crossings, finer_c))
            o["cell"] = finer_c
            continue
        break
    if broken:
        raise mc.MeshError("remeshing broke the mesh (%d open, %d non-manifold edges) - the part has "
                           "details too thin for this pattern size" % (a["open_edges"], a["nonmanifold_edges"]))
    sw.log("    working mesh: %d triangles (%d in the picked area, ~%.2f mm), closed (%.0f s)"
           % (len(F2), int(s2.sum()), o["cell"], time.time() - t))
    return P2, F2, area, s2


def build_pick_mesh(in_path):
    """The part as it is (no remesh) for picking faces: read + join seams +
    repair; very dense files are coarsened in the CAD kernel. Seconds instead
    of minutes - the faces found on it are carried over to the working mesh."""
    P, F = read_input(in_path, 1.0)
    P, F, _ = tx.weld_seams(P, F, 0.01)
    P, F, _ = mc.repair(P, F, log=lambda *_: None)
    rid = None
    if len(F) > PICK_MAX_TRIS:
        a = mc.analyse(P, F)
        if not (a["open_edges"] or a["nonmanifold_edges"]):
            # faces are found on the full, exact mesh (clean normals), then
            # carried over to the light copy point by point (it keeps the
            # original points) - so the picked faces end exactly at the edges
            sw.stage("Finding the faces of the part (%d triangles)..." % len(F))
            rid0 = tx.face_regions(P, F)
            sw.stage("Making a light copy for picking (%d triangles)..." % len(F))
            L = 0.9 * (tx.surface_area(P, F) / (0.433 * PICK_MAX_TRIS)) ** 0.5
            # edges at most 5 x L: no huge triangles that span several faces
            P2, F2, _, used = tx.collapse_parallel(P, F, L, 5 * L, 0.05, target_faces=PICK_MAX_TRIS,
                                                   return_used=True)
            rid = tx.carry_regions(P, F, rid0, P2, F2, used)
            P, F = P2, F2
        else:                                      # not closed: the CAD kernel's decimation
            P2, F2, _ = sw.kernel_decimate(P, F, 0.05, min(0.98, 1 - PICK_MAX_TRIS / len(F)))
            if P2 is not None:
                P, F, _ = mc.repair(P2, F2, log=lambda *_: None)
    if rid is None:
        rid = tx.face_regions(P, F)
    return P, F, rid


def get_pick_mesh(in_path, pm):
    """The pick mesh saved by the preview, else made again from the file."""
    got = load_pick_mesh(pm) if pm.lower().endswith(".npz") and os.path.isfile(pm) else None
    if got is None:
        sw.stage("Finding the picked faces...")
        got = build_pick_mesh(in_path) + (None,)
    return got


def load_pick_mesh(path):
    """(P, F, rid, sel): the pick mesh, its faces and - if the preview saved
    it - the selection exactly as shown (sel None otherwise)."""
    try:
        with np.load(path, allow_pickle=False) as d:
            P, F = d["P"].astype(np.float64), d["F"].astype(np.int64)
            rid = d["rid"].astype(np.int64) if "rid" in d.files else None
            sel = d["sel"].astype(bool) if "sel" in d.files else None
    except Exception:
        return None
    if P.ndim != 2 or P.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3 or not len(F) \
            or not np.isfinite(P).all() or F.min() < 0 or F.max() >= len(P):
        return None
    if rid is None or rid.shape != (len(F),) or rid.min() < 0:
        rid = tx.face_regions(P, F)
    if sel is not None and sel.shape != (len(F),):
        sel = None
    return P, F, rid, sel


def load_work(path, cell, picked=False):
    """Working mesh prepared earlier by --prepare (preview) - reused if it
    was made with the same cell size and is a valid closed mesh (and, for
    picked faces, carries its selection)."""
    try:
        with np.load(path, allow_pickle=False) as d:
            P, F, meta = d["P"].astype(np.float64), d["F"].astype(np.int64), d["meta"]
            sel = d["sel"].astype(bool) if "sel" in d.files else None
    except Exception:
        return None
    if abs(float(meta[0]) - cell) > 1e-9 or P.ndim != 2 or P.shape[1] != 3 or F.ndim != 2 \
            or F.shape[1] != 3 or not np.isfinite(P).all() or F.min() < 0 or F.max() >= len(P):
        return None
    if picked != (sel is not None) or (sel is not None and sel.shape != (len(F),)):
        return None
    a = mc.analyse(P, F)
    if a["open_edges"] or a["nonmanifold_edges"]:
        return None
    return P, F, float(meta[1]), sel


def texture_mesh(in_path, o, ram, work=None):
    picked = o.get("region") == "picked"
    got = load_work(work, o["cell"], picked) if work and os.path.isfile(work) else None
    if got:
        P, F, _, sel = got
        sw.log("Working mesh from the preview reused: %d triangles of ~%.2f mm" % (len(F), o["cell"]))
    elif picked:
        P, F, _, sel = prepare_hybrid(o, ram)
    else:
        P, F, _ = prepare_mesh(in_path, o, ram)
        sel = None
    if sel is not None:
        o["pick_sel"], o["hybrid"] = sel, True
    sw.stage("Applying the texture...")
    t = time.time()
    P0, F0 = P, F
    P, F = tx.apply_texture(P0, F0, o, log=sw.log)
    sw.log("    textured mesh: %d triangles (%.1f s)" % (len(F), time.time() - t))
    # safety net: where the texture still crosses itself (tight inner corners,
    # tiny details next to big facets), it is smoothed out in small spots
    # and applied again - the finished body has no crossings
    calm = []
    facet = o["facet"] if o["facet"] > 0 else o["cell"]
    radius = 0.6 * max(facet, o["cell"])
    sw.stage("Checking the texture for crossings...")
    pairs, _ = sw.detect_selfint(P, F)
    for attempt in range(3):
        if not pairs:
            break
        pr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)[:400]
        calm += list(P[F[pr.ravel()]].mean(1))
        P2, F2 = tx.apply_texture(P0, F0, dict(o, calm=np.array(calm), calm_radius=radius), log=lambda *_: None)
        pairs2, _ = sw.detect_selfint(P2, F2)
        if pairs2 is not None and len(pairs2) >= len(pairs):
            break                                  # not the texture's doing (left to the final repair)
        sw.log("    texture crossed itself in %d place(s) - kept smooth there (spots of %.1f mm); %s"
               % (len(pr), radius, "now none" if not pairs2 else "%d left" % len(pairs2)))
        P, F, pairs = P2, F2, pairs2
    return P, F


MAX_PICK_ITEMS = 6000


def _check_pick(v):
    """A pick: x, y, z, nx, ny, nz (a whole face) [, r: brush radius mm,
    > 0 paint, < 0 erase]."""
    v = [float(x) for x in v]
    if len(v) not in (6, 7) or not all(np.isfinite(v)) or any(abs(x) > 1e7 for x in v):
        raise ValueError
    if len(v) == 7 and abs(v[6]) > 1000:
        raise ValueError
    return v


def parse_picks(text):
    """"x,y,z,nx,ny,nz[,r];..." -> list of picks."""
    out = [_check_pick(part.split(",")) for part in text.split(";") if part.strip()]
    if len(out) > MAX_PICK_ITEMS:
        raise ValueError
    return out


def read_picks_file(path):
    """Picks saved by the preview (JSON list of number lists) - read as plain
    data and checked; anything else is refused."""
    if not path.lower().endswith(".json") or os.path.getsize(path) > 8 * 1024 ** 2:
        raise ValueError
    import json
    with open(path, "r", encoding="ascii") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) > MAX_PICK_ITEMS:
        raise ValueError
    out = []
    for q in data:
        if not isinstance(q, list) or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                              for x in q):
            raise ValueError
        out.append(_check_pick(q))
    return out


def main():
    argv = sys.argv[1:]
    if len(argv) < 2:
        sw.finish(False, "Internal error: bad arguments.")
    in_path, out_path = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    opts = {"--pattern": "noise", "--cell": "1", "--size": "2", "--height": "1", "--minh": "0",
            "--jitter": "0.35", "--sharp": "0", "--octaves": "1", "--seed": "777", "--angle": "0",
            "--corner": "0", "--innerwall": "0", "--mirrorx": "0", "--mirrory": "0", "--ram": "8",
            "--verify": "1", "--stl": "0", "--prepare": "0", "--work": "", "--keepholes": "0",
            "--edgemargin": "0", "--region": "", "--autofaces": "0", "--autothin": "0", "--random": "0", "--picks": "",
            "--pickprep": "0", "--pickmesh": "", "--picksfile": ""}
    i = 2
    while i < len(argv) - 1:
        if argv[i] in opts:
            opts[argv[i]] = argv[i + 1]
        i += 2
    try:
        o = dict(pattern=opts["--pattern"], cell=float(opts["--cell"]), facet=float(opts["--size"]),
                 roughness=float(opts["--height"]), min_height=float(opts["--minh"]),
                 jitter=float(opts["--jitter"]), sharpness=float(opts["--sharp"]),
                 octaves=int(opts["--octaves"]), seed=int(opts["--seed"]), angle=float(opts["--angle"]),
                 corner_radius=float(opts["--corner"]), inner_wall=opts["--innerwall"] == "1",
                 mirror_x=opts["--mirrorx"] == "1", mirror_y=opts["--mirrory"] == "1",
                 max_height_ratio=0.8, weld=0.01, keep_holes=opts["--keepholes"] == "1",
                 edge_margin=float(opts["--edgemargin"]), region=opts["--region"] or None,
                 auto_faces=int(opts["--autofaces"]), auto_thin=opts["--autothin"] == "1",
                 randomness=float(opts["--random"]), picks=parse_picks(opts["--picks"]))
        pf = opts["--picksfile"]
        if pf:
            o["picks"] = read_picks_file(os.path.abspath(pf))
        if not (0 <= o["randomness"] <= 1):
            raise ValueError
    except (ValueError, OSError):
        sw.finish(False, "Internal error: bad options.")
    try:
        pm_path = opts["--pickmesh"]
        pm_ok = pm_path.lower().endswith(".npz") and os.path.isfile(pm_path)
        if o["region"] == "picked" and not o["picks"] and not pm_ok:
            sw.finish(False, "No faces picked for this file - choose them in the Preview (Pick faces).")
        if o["region"] is not None and o["region"] not in tx.REGIONS:
            raise ValueError
        ram = float(opts["--ram"])
        if not (0 <= o["edge_margin"] <= 50):
            raise ValueError
        vals = [o["cell"], o["facet"], o["roughness"], o["min_height"], o["jitter"], o["sharpness"],
                o["angle"], o["corner_radius"]]
        if (o["pattern"] not in tx.PATTERNS or not all(np.isfinite(vals)) or not (0.05 <= o["cell"] <= 50)
                or not (0.1 <= o["facet"] <= 500) or not (0 <= o["roughness"] <= 50)
                or not (0 <= o["min_height"] <= 50) or not (0 <= o["jitter"] <= 0.5)
                or not (0 <= o["sharpness"] <= 1) or not (1 <= o["octaves"] <= 6)
                or not (0 <= o["corner_radius"] <= 500) or not (1 <= ram <= 64)
                or not (0 <= o["seed"] < 2 ** 31) or not (0 <= o["auto_faces"] <= 10 ** 7)):
            raise ValueError
    except ValueError:
        sw.finish(False, "Internal error: bad options.")
    if not in_path.lower().endswith((".stl", ".obj", ".step", ".stp")):
        sw.finish(False, "Input must be an .stl, .obj or .step file.")
    prepare = opts["--prepare"] == "1"
    pickprep = opts["--pickprep"] == "1"
    if not out_path.lower().endswith((".npz",) if prepare or pickprep else (".step", ".stp")):
        sw.finish(False, "Output must be a .step / .stp file.")
    if not sw.set_memory_limit(ram):
        sw.log("note: could not set the hard memory limit on this system")
    if pickprep:                    # pick preview: light mesh of the part as it is
        try:
            P, F, rid = build_pick_mesh(in_path)
            tmp = out_path + ".~tmp.npz"
            np.savez(tmp, P=P, F=F, rid=rid)
            os.replace(tmp, out_path)
        except MemoryError:
            sw.finish(False, "Ran out of the allowed memory (%g GB)." % ram)
        except mc.MeshError as e:
            sw.finish(False, str(e))
        except Exception as e:
            sw.finish(False, "%s: %s" % (type(e).__name__, e))
        sw.finish(True, "pick mesh ready: %d triangles" % len(F))
    if prepare:                     # preview: only the working mesh, saved for the GUI
        try:
            tmp = out_path + ".~tmp.npz"
            if o["region"] == "picked":     # only the picked faces are remeshed
                o["pick_mesh"] = get_pick_mesh(in_path, opts["--pickmesh"])
                P, F, area, sel = prepare_hybrid(o, ram)
                np.savez(tmp, P=P, F=F, meta=np.array([o["cell"], area]), sel=sel)
            else:
                P, F, area = prepare_mesh(in_path, o, ram)
                np.savez(tmp, P=P, F=F, meta=np.array([o["cell"], area]))    # actual cell (may be auto-changed)
            os.replace(tmp, out_path)
        except MemoryError:
            sw.finish(False, "Ran out of the allowed memory (%g GB)." % ram)
        except mc.MeshError as e:
            sw.finish(False, str(e))
        except Exception as e:
            sw.finish(False, "%s: %s" % (type(e).__name__, e))
        sw.finish(True, "working mesh ready: %d triangles of %.2g mm" % (len(F), o["cell"]))
    label = tx.PATTERNS[o["pattern"]][0]
    if o["pattern"] == "noise" and o["cell"] > o["facet"] / 2:
        sw.log("NOTE: cell %.2f mm is coarser than half the grain (%.2f mm) - a coarser mesh cannot "
               "show the stones well" % (o["cell"], o["facet"]))
    sw.log("Settings: SURFACE TEXTURE - %s, size %.2f mm, height %.2f mm (min %.2f), cell %.2f mm, "
           "jitter %.2f, sharpness %.2f%s%s%s%s, RAM limit %g GB" % (
               label, o["facet"], o["roughness"], o["min_height"], o["cell"], o["jitter"],
               o["sharpness"],
               ", octaves %d" % o["octaves"] if o["pattern"] == "noise" else "",
               ", angle %.0f deg" % o["angle"] if o["pattern"] in ("pyramid-lowpoly", "stripes", "bricks") else "",
               ", corners R<%.1f mm smooth" % o["corner_radius"] if o["corner_radius"] > 0 else "",
               ", texture on %s" % tx.REGIONS[o["region"]] if o["region"] not in (None, "all") else
               (", inner wall smooth" if o["inner_wall"] else ""), ram))
    if o["roughness"] > 0.8 * min(o["cell"], o["facet"]) and o["pattern"] not in ("pyramid-lowpoly", "bricks"):
        sw.log("NOTE: height %.2f mm is more than this mesh (%.2g mm triangles) can show without "
               "spikes (~%.2f mm) - the height is cut on many points; a lower Height gives an even "
               "result" % (o["roughness"], o["cell"], 0.8 * min(o["cell"], o["facet"])))
    t0 = time.time()
    try:
        work = opts["--work"]
        if work and not (work.lower().endswith(".npz") and os.path.isfile(work)):
            work = ""
        if o["region"] == "picked":     # faces were picked on the light mesh - same mesh here
            o["pick_mesh"] = get_pick_mesh(in_path, opts["--pickmesh"])
        P, F = texture_mesh(in_path, o, ram, work)
        issues_pre = []
        if opts["--stl"] == "1":
            stl_path = os.path.splitext(out_path)[0] + ".stl"
            try:
                write_stl(stl_path, P, F)
                sw.log("    textured STL saved: %s" % os.path.basename(stl_path))
            except OSError as e:
                issues_pre.append("textured STL could not be saved (%s)" % e)
        if len(F) > 30000:
            sw.log("NOTE: ~%d STEP faces - opening in CAD will take minutes (about %s). Low-poly "
                   "pyramids or a bigger cell give a much lighter file."
                   % (len(F), "%.0f min" % max(1, (0.3 + 9.0 * (len(F) / 12700.0) ** 2) / 60)))
        # a textured surface may move a little more to undo a crossing than an
        # exact part (0.05 mm): up to 20 % of the texture height, at most 0.3 mm
        sw.SNAP_MAX = max(sw.SNAP_MAX, min(0.3, 0.2 * o["roughness"]))
        sw.log("Converting the textured mesh to a solid STEP...")
        kind, msg, issues = sw.convert(in_path, out_path, 4, ram, True, opts["--verify"] == "1",
                                       0, 0, mesh=(P, F))
        issues = issues_pre + list(issues)
        if issues and kind == "clean":
            kind = "warn"
            msg = msg.replace("CLEAN SOLID", "SOLID (see notes)", 1)
        msg += " (texture total %.0f s)" % (time.time() - t0)
    except MemoryError:
        sw.finish(False, "Ran out of the allowed memory (%g GB) - raise the RAM limit or use a "
                         "coarser cell." % ram)
    except mc.MeshError as e:
        sw.finish(False, str(e))
    except Exception as e:
        sw.finish(False, "%s: %s" % (type(e).__name__, e))
    sw.finish(True, msg, kind, issues)


if __name__ == "__main__":
    main()
