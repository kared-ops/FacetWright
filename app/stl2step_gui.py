# ======================================================================
# Facetwright - portable, offline GUI.
#
# Layout:
#   [ Action: (dropdown) ]          <- future: rough surface, etc.
#   [ action-specific options ]
#   [ dashed box: click to add files ]
#   [ file list ]
#   [ Output folder: ______ [Browse] ]
#   [ Convert ] [ Cancel ]
#   [ log ]
#
# Adding a new action later = add one class to ACTIONS below (and its
# worker script in this folder). Nothing else in the GUI has to change.
#
# Privacy / security:
#   * Never touches the network.
#   * Qt's own (non-native) file dialog is used on purpose - the native
#     Windows dialog writes "recent files/folders" lists into the registry.
#   * No settings are saved anywhere. FreeCAD config + temp files go to a
#     session folder inside the app folder, deleted when the app closes.
#   * The CAD work runs in a separate worker process with a minimal,
#     explicitly built environment (nothing inherited from the user's
#     PATH/PYTHONPATH etc.).
# ======================================================================

import json
import math
import os
import shutil
import sys
import tempfile

from PySide6 import QtCore, QtGui, QtWidgets

APP_NAME = "Facetwright"
APP_VERSION = "2.7"
APP_CREDIT = "made by Karel Dada and Claude (Anthropic)"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:     # started with -I (isolated): the app folder is not on the path
    sys.path.insert(0, APP_DIR)
COL_EST, COL_CAD, COL_STATUS = 2, 3, 4      # file list columns
ROOT_DIR = os.path.dirname(APP_DIR)
RUNTIME_BIN = os.path.join(ROOT_DIR, "runtime", "bin")
WORKER_PYTHON = os.path.join(RUNTIME_BIN, "python.exe")
QT_PLUGINS = os.path.join(ROOT_DIR, "runtime", "lib", "qt6", "plugins")

# Qt plugins only from inside the app folder - never from elsewhere.
os.environ.pop("QT_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
QtCore.QCoreApplication.setLibraryPaths([QT_PLUGINS])


# ----------------------------------------------------------------------
# Session folder (FreeCAD config + temp) - inside app folder, wiped on exit
# ----------------------------------------------------------------------
def _cleanup_stale_sessions(base):
    """Delete session folders left behind by crashed runs (lock not held)."""
    for name in os.listdir(base):
        d = os.path.join(base, name)
        lock_path = d + ".lock"
        if not os.path.isdir(d):
            continue
        lock = QtCore.QLockFile(lock_path)
        lock.setStaleLockTime(0)
        if lock.tryLock(0):            # nobody alive holds it -> stale
            shutil.rmtree(d, ignore_errors=True)
            lock.unlock()
            try:
                os.remove(lock_path)
            except OSError:
                pass


def make_session_dir():
    """Returns (session_dir, lock). Each running copy gets its own folder."""
    base = os.path.join(ROOT_DIR, "_session")
    try:
        os.makedirs(base, exist_ok=True)
        _cleanup_stale_sessions(base)
        d = tempfile.mkdtemp(prefix="s", dir=base)
        lock = QtCore.QLockFile(d + ".lock")
        lock.setStaleLockTime(0)
        lock.tryLock(0)
        return d, lock
    except OSError:
        # app folder is read-only (e.g. locked USB stick) -> system temp,
        # still deleted on exit
        return tempfile.mkdtemp(prefix="facetwright_"), None


def remove_session_dir(d, lock):
    shutil.rmtree(d, ignore_errors=True)
    if lock is not None:
        lock.unlock()
        try:
            os.remove(d + ".lock")
        except OSError:
            pass
        base = os.path.dirname(d)
        try:
            os.rmdir(base)              # only succeeds if empty
        except OSError:
            pass


def worker_environment(session_dir):
    """Minimal clean environment for the worker process."""
    env = QtCore.QProcessEnvironment()
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    env.insert("SystemRoot", sysroot)
    env.insert("PATH", os.pathsep.join([RUNTIME_BIN, os.path.join(sysroot, "System32")]))
    for k in ("FREECAD_USER_HOME", "FREECAD_USER_DATA", "FREECAD_USER_TEMP"):
        env.insert(k, session_dir)
    for k in ("TEMP", "TMP"):
        env.insert(k, session_dir)
    env.insert("USERPROFILE", session_dir)
    env.insert("APPDATA", session_dir)
    env.insert("LOCALAPPDATA", session_dir)
    env.insert("PYTHONDONTWRITEBYTECODE", "1")
    env.insert("PYTHONIOENCODING", "utf-8")
    env.insert("NUMBER_OF_PROCESSORS", os.environ.get("NUMBER_OF_PROCESSORS", "1"))
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.insert(k, "1")      # numpy would otherwise reserve ~60 MB per CPU thread
    return env


# ----------------------------------------------------------------------
# Actions (the dropdown). Add future actions here.
# ----------------------------------------------------------------------
_BAD_NAME_CHARS = set('<>:"/\\|?*') | {chr(c) for c in range(32)}
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(1, 10)} \
    | {"LPT%d" % i for i in range(1, 10)}


def safe_stem(name):
    """Make a user-typed output name safe: one plain file name, no folders,
    no device names, no extension games. Returns '' if nothing usable is left."""
    name = str(name or "").strip()
    low = name.lower()
    for ext in (".step", ".stp"):
        if low.endswith(ext):
            name = name[:-len(ext)]
            break
    name = "".join("_" if ch in _BAD_NAME_CHARS else ch for ch in name)
    name = name.strip(" .")
    if name.split(".")[0].upper() in _RESERVED:
        name = "_" + name
    return name[:120]


class Action:
    title = ""
    description = ""
    input_exts = (".stl",)
    output_ext = ""
    button_text = "Run"
    worker_script = ""

    def build_options(self, parent):
        """Return a QWidget with this action's options."""
        return QtWidgets.QWidget(parent)

    def output_name(self, in_path, stem=None):
        stem = safe_stem(stem) if stem else ""
        if not stem:
            stem = safe_stem(os.path.splitext(os.path.basename(in_path))[0]) or "output"
        return stem + self.output_ext

    def worker_args(self, in_path, out_path):
        raise NotImplementedError

    def estimate(self, path):
        return "", "", ""


def system_ram_gb():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ae", ctypes.c_ulonglong)]
    m = MS()
    m.len = ctypes.sizeof(m)
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 1024 ** 3
    except Exception:
        return 8.0


SURFACE_MODES = [  # (combo text, worker --adaptive value)
    ("Triangles - exact copy of the mesh (uses Quality / Light below)", 0),
    ("Adaptive fine - exact holes & round faces, rest within 0.05 mm", 1),
    ("Adaptive medium - exact holes & round faces, rest within 0.2 mm", 2),
    ("Adaptive coarse - exact holes & round faces, rest within 0.5 mm (lightest)", 3),
]


# ----------------------------------------------------------------------
# Time estimates (rough guide, calibrated on test parts on the author's PC)
# ----------------------------------------------------------------------
def stl_triangles(path):
    """Triangle count from the STL header (binary) or file size (ASCII)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(84)
        if len(head) == 84:
            n = int.from_bytes(head[80:84], "little")
            if 84 + 50 * n == size:
                return n
        return max(1, size // 250)          # ASCII: ~250 bytes per facet
    except OSError:
        return 0


def cad_open_seconds(faces, exact_surfaces=False):
    """Opening time of a STEP in a CAD kernel - measured with OpenCASCADE
    (12.7k faces 9 s, 29k 23 s, 37.6k 98 s, 120k > 15 min)."""
    s = 0.3 + 9.0 * (faces / 12700.0) ** 2
    return s * (0.7 if exact_surfaces else 1.0)


def fmt_time(s):
    if s < 5:
        return "< 5 s"
    if s < 60:
        return "~%d s" % (int(round(s / 5.0)) * 5)
    if s < 15 * 60:
        return "~%d min" % max(1, int(round(s / 60.0)))
    if s < 3 * 3600:
        return "%d+ min" % (int(s / 60 / 5) * 5)
    return "hours"


LIGHT_LEVELS = [  # (combo text, max STEP faces; 0 = off)
    ("Off - keep the Quality setting", 0),
    ("Very light - max 15 000 faces", 15000),
    ("Light - max 30 000 faces (recommended for scans / organic parts)", 30000),
    ("Medium - max 60 000 faces", 60000),
    ("max 100 000 faces", 100000),
]

QUALITY_LEVELS = [  # slider position -> (name, max deviation text, explanation)
    ("Draft", "max 0.1 mm deviation", "smallest file, fastest to load in CAD"),
    ("Low", "max 0.05 mm deviation", ""),
    ("Medium", "max 0.025 mm deviation", ""),
    ("High", "max 0.01 mm deviation", ""),
    ("Exact", "lossless - every triangle kept", "flat areas still merged (lossless)"),
]


class ConvertStlToStep(Action):
    title = "Convert STL \u2192 STEP (solid)"
    description = ("Checks and repairs the mesh, writes a closed solid STEP body, then "
                   "re-checks the result (watertight, volume, through-holes).")
    output_ext = ".step"
    button_text = "Convert"
    worker_script = "stl2step_worker.py"

    on_change = None          # set by the main window: refresh the estimates

    def build_options(self, parent):
        w = QtWidgets.QWidget(parent)
        form = QtWidgets.QFormLayout(w)
        form.setContentsMargins(0, 0, 0, 0)

        # surfaces: faceted copy or adaptive CAD-friendly
        self.surfaces = QtWidgets.QComboBox(w)
        for text, v in SURFACE_MODES:
            self.surfaces.addItem(text, v)
        form.addRow("Surfaces:", self.surfaces)
        self.surfaces.setToolTip(
            "Triangles: every triangle of the mesh becomes a flat STEP face (flat areas merged).\n\n"
            "Adaptive (best for editing in CAD): holes, pins, bosses, fillets, chamfers and\n"
            "spheres are recognised and written as TRUE cylinders / cones / spheres with\n"
            "exact circular edges - CAD can measure, mate and modify them. Flat faces become\n"
            "single planes. All other surfaces (free-form, texture, small curves) are\n"
            "simplified within the chosen tolerance, so the file is much lighter.\n"
            "Hole-like round areas that cannot be made exact keep every triangle.\n"
            "Every result is checked by the CAD kernel; if anything is not perfect the\n"
            "normal faceted solid is saved instead (with a note).")

        # quality / speed
        qrow = QtWidgets.QHBoxLayout()
        qrow.addWidget(QtWidgets.QLabel("Speed", w))
        self.quality = QtWidgets.QSlider(QtCore.Qt.Horizontal, w)
        self.quality.setRange(0, 4)
        self.quality.setValue(4)
        self.quality.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.quality.setPageStep(1)
        qrow.addWidget(self.quality, 1)
        qrow.addWidget(QtWidgets.QLabel("Quality", w))
        self.quality_lbl = QtWidgets.QLabel(w)
        self.quality_lbl.setMinimumWidth(250)
        qrow.addWidget(self.quality_lbl)
        form.addRow("Quality / speed:", qrow)
        self.quality.setToolTip(
            "Exact keeps every triangle (lossless).\nLower levels simplify curved areas "
            "within the shown maximum deviation (measured) -\nsmaller STEP, much faster to "
            "open in CAD. Bodies, closedness and through-holes are always kept.\n"
            "If simplifying would not give fewer STEP faces (typical for CAD-made meshes\n"
            "with flat areas), the exact version is kept automatically.")

        # Light for CAD (face limit)
        self.light = QtWidgets.QComboBox(w)
        for text, n in LIGHT_LEVELS:
            self.light.addItem(text, n)
        self.light.setCurrentIndex(0)
        form.addRow("Light for CAD:", self.light)
        self.light.setToolTip(
            "Limits the number of STEP faces so the file opens quickly in CAD\n"
            "(SolidWorks, Fusion, FreeCAD...). Simplifies further than the Quality\n"
            "slider if needed - but never closes or opens a hole, never breaks the\n"
            "solid and never moves the surface more than 0.5 mm (or 1 % of the part\n"
            "size for big parts). The log shows the real maximum deviation.\n"
            "Under ~25k faces: opens in seconds. Over ~100k: very slow in CAD.")

        # RAM
        self.sys_ram = system_ram_gb()
        rrow = QtWidgets.QHBoxLayout()
        self.ram = QtWidgets.QSlider(QtCore.Qt.Horizontal, w)
        self.ram.setRange(1, 24)
        self.ram.setValue(int(max(1, min(8, self.sys_ram * 0.6))))
        self.ram.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.ram.setTickInterval(1)
        self.ram.setPageStep(1)
        rrow.addWidget(self.ram, 1)
        self.ram_lbl = QtWidgets.QLabel(w)
        self.ram_lbl.setMinimumWidth(250)
        rrow.addWidget(self.ram_lbl)
        form.addRow("Max RAM:", rrow)
        self.ram.setToolTip(
            "Hard memory limit for the conversion (enforced by Windows).\nThe conversion "
            "itself needs little RAM (~1.5 KB per triangle).\nThe optional CAD-kernel check "
            "needs ~24 KB per STEP face and is skipped\nif it would not fit.")

        # switches
        self.repair = QtWidgets.QCheckBox("Repair mesh automatically (gaps, flipped normals, "
                                          "slivers, self-intersections, junk pieces)", w)
        self.repair.setChecked(True)
        form.addRow("", self.repair)
        self.verify = QtWidgets.QCheckBox("Independent CAD-kernel check of the finished STEP "
                                          "(slower, needs more RAM)", w)
        self.verify.setChecked(True)
        form.addRow("", self.verify)
        self.dimcheck = QtWidgets.QCheckBox("Dimension check: compare the finished STEP with the "
                                            "original STL (size, volume, deviation)", w)
        self.dimcheck.setChecked(False)
        form.addRow("", self.dimcheck)
        self.onesolid = QtWidgets.QCheckBox("Make ONE solid (join loose surfaces / overlapping "
                                            "bodies; rebuild if they do not close)", w)
        self.onesolid.setChecked(False)
        form.addRow("", self.onesolid)
        self.onesolid.setToolTip(
            "For meshes exported from SURFACES (each CAD face on its own, not knitted) or\n"
            "made of several overlapping bodies:\n"
            "  1. touching surfaces are sewn together (seams, small gaps up to 0.2 mm);\n"
            "  2. overlapping closed bodies are fused into one by the CAD kernel (exact);\n"
            "  3. if the surfaces still do not close (missing walls, doubled or floating\n"
            "     surfaces), ONE solid is rebuilt from the volume they enclose: flat faces\n"
            "     lie on the original surfaces, sharp edges and details smaller than about\n"
            "     0.1 mm are approximated (the log says so); Light for CAD is then set to\n"
            "     30 000 faces unless you chose a limit.\n"
            "Separate bodies that do not touch stay separate solids.")
        self.roundholes = QtWidgets.QCheckBox("Clean round holes (holes become true cylinders "
                                              "with exact round edges)", w)
        self.roundholes.setChecked(False)
        form.addRow("", self.roundholes)
        self.roundholes.setToolTip(
            "Plain round holes (through holes and flat-bottom blind holes, rims on flat\n"
            "faces square to the hole) are filled and cut again as TRUE cylinders by the\n"
            "CAD kernel: one round face per hole, exact circular edges, the fitted radius.\n"
            "CAD can measure and mate them. The rest stays as set above (Triangles mode).\n"
            "Countersunk / chamfered holes, slots and holes that cut into each other are\n"
            "left as they are (the log lists them). Adaptive mode makes holes exact by\n"
            "itself, so this option is for the Triangles mode.")
        self.dimcheck.setToolTip(
            "After the STEP is saved, it is loaded by the CAD kernel and compared with the\n"
            "ORIGINAL STL file (as it was, before any repair):\n"
            "  - outer size and position per axis\n"
            "  - volume and surface area\n"
            "  - surface distance both ways (STL to STEP and STEP to STL)\n"
            "The log shows all values. If anything differs by more than the chosen\n"
            "Quality / Adaptive tolerance, the result gets a note with the place of the\n"
            "largest difference. The saved file is never changed by this check.\n"
            "Extra time: one more opening of the STEP plus up to ~2 minutes of\n"
            "measuring (included in \"Est. time\").")

        self.quality.valueChanged.connect(self._upd)
        self.ram.valueChanged.connect(self._upd)
        self.surfaces.currentIndexChanged.connect(self._upd)
        self.light.currentIndexChanged.connect(self._upd)
        self.verify.toggled.connect(self._upd)
        self.dimcheck.toggled.connect(self._upd)
        self._upd()
        return w

    def _upd(self):
        name, dev, note = QUALITY_LEVELS[self.quality.value()]
        self.quality_lbl.setText("<b>%s</b> - %s" % (name, dev))
        g = self.ram.value()
        warn = (" <span style='color:#c0392b'>(more than this PC has: %.0f GB)</span>"
                % self.sys_ram) if g > self.sys_ram else (" (this PC: %.0f GB)" % self.sys_ram)
        self.ram_lbl.setText("<b>%d GB</b>%s" % (g, warn))
        adaptive = bool(self.surfaces.currentData())
        self.quality.setEnabled(not adaptive)
        self.light.setEnabled(not adaptive)
        self.roundholes.setEnabled(not adaptive)
        if self.on_change:
            self.on_change()

    def estimate(self, path):
        """(convert text, CAD-open text, tooltip) - a rough guide."""
        n = stl_triangles(path)
        if n <= 0:
            return "?", "?", ""
        adaptive = int(self.surfaces.currentData() or 0)
        q = self.quality.value()
        light = int(self.light.currentData() or 0)
        t = 2.0 + n * 3.0e-5                       # read, check, repair, write
        exact = 0.45 * n                           # flat areas merged
        if adaptive:
            if n <= 300_000:                       # two detection orders tried
                t += n * 2.7e-4
                faces = {1: 0.2, 2: 0.15, 3: 0.12}[adaptive] * n
            else:                                  # big scans: time-limited search
                t += n * 1.9e-4
                faces = min(0.15 * n, {1: 40, 2: 20, 3: 13}[adaptive] * n ** 0.5)
        elif q < 4:
            t += n * 1.5e-4                        # several simplification attempts
            faces = min(exact, {0: 45, 1: 65, 2: 90, 3: 130}[q] * n ** 0.5)
        else:
            faces = exact
        if light and not adaptive and faces > light:
            t += n * 4.0e-5
            faces = light * 0.9
        topen = cad_open_seconds(faces, bool(adaptive))
        fits = 0.3 + 24000 * faces / 1024 ** 3 <= self.ram.value()
        if (self.verify.isChecked() or adaptive) and fits:
            t += min(topen, 15 * 60)               # the CAD-kernel check opens it once
        if self.dimcheck.isChecked() and fits:
            t += min(topen, 15 * 60) + min(n * 1.2e-3, 120)  # opens it again + distances
        tip =("%d triangles. Rough guide only (measured on test parts with the OpenCASCADE "
               "CAD kernel); other PCs / CAD programs differ.\nAfter converting, the "
               "real number of faces and the measured opening time are shown." % n)
        return fmt_time(t), "%s (~%s faces)" % (fmt_time(topen), _kfmt(faces)), tip

    def worker_args(self, in_path, out_path):
        return [in_path, out_path,
                "--quality", str(self.quality.value()),
                "--ram", str(self.ram.value()),
                "--repair", "1" if self.repair.isChecked() else "0",
                "--verify", "1" if self.verify.isChecked() else "0",
                "--maxfaces", str(int(self.light.currentData() or 0)),
                "--adaptive", str(int(self.surfaces.currentData() or 0)),
                "--dimcheck", "1" if self.dimcheck.isChecked() else "0",
                "--onesolid", "1" if self.onesolid.isChecked() else "0",
                "--roundholes", "1" if (self.roundholes.isChecked() and
                                        not self.surfaces.currentData()) else "0"]


class ConvertSurfaceStep(ConvertStlToStep):
    title = "Surface STEP \u2192 one solid STEP"
    description = ("For STEP files made of loose SURFACES (faces CAD could not knit into a solid). "
                   "The CAD kernel joins them into one closed solid and keeps the exact surfaces; "
                   "if they cannot close (gaps, doubled or missing surfaces), they are joined as a "
                   "mesh or rebuilt as one solid - the options below then apply. Saved as "
                   "<name>_solid.step, the input is never changed.")
    input_exts = (".step", ".stp")

    def build_options(self, parent):
        w = super().build_options(parent)
        self.onesolid.setChecked(True)
        self.onesolid.setVisible(False)            # always on for surface STEPs
        self.dimcheck.setChecked(False)
        self.dimcheck.setVisible(False)            # there is no mesh to compare with
        return w

    def output_name(self, in_path, stem=None):
        stem = safe_stem(stem) if stem else ""
        if not stem:
            stem = (safe_stem(os.path.splitext(os.path.basename(in_path))[0]) or "output") + "_solid"
        return stem + self.output_ext

    def estimate(self, path):
        try:
            size = os.path.getsize(path)
        except OSError:
            return "?", "?", ""
        t = 3.0 + size / 1e6 * 4.0
        return fmt_time(t) + " - more if rebuilt", "fast if sewn (exact surfaces)", \
            "Sewing in the CAD kernel takes seconds; if the surfaces cannot be closed, the " \
            "mesh route / rebuild takes minutes."


def _kfmt(n):
    n = int(n)
    return "%.1fk" % (n / 1000.0) if n >= 1000 else str(n)


class ConvertCsgToStep(ConvertStlToStep):
    title = "Convert OpenSCAD (.csg) to STEP (solid)"
    description = ("OpenSCAD: File > Export > Export as CSG. Cubes, cylinders, spheres, "
                   "extrusions and booleans become an EXACT CAD solid (true cylinders / cones / "
                   "spheres). Files made only of polyhedra (surfaces) are converted like an STL "
                   "with all options below. The file is only read, never run.")
    input_exts = (".csg",)

    def estimate(self, path):
        try:
            with open(path, "rb") as f:
                head = f.read(65536)
        except OSError:
            return "?", "?", ""
        prims = any(k in head for k in (b"cube(", b"cylinder(", b"sphere(", b"_extrude("))
        if prims:
            return "< 30 s", "fast (exact surfaces)", "Exact CAD solid: few faces, opens quickly."
        size = os.path.getsize(path)
        n = max(1, size // 60)                     # ~60 bytes per point/face entry
        t = 2.0 + n * 3.0e-5
        return fmt_time(t), "%s (~%s faces)" % (fmt_time(cad_open_seconds(0.45 * n)),
                                                _kfmt(0.45 * n)), \
            "Polyhedron file: converted like a mesh (~%d triangles)." % n


class SliderSpin(QtWidgets.QWidget):
    """Slider + number box showing the same value; the range can change."""
    changed = QtCore.Signal()

    def __init__(self, parent, lo, hi, value, step, decimals=1, suffix=" mm"):
        super().__init__(parent)
        self.k = 10 ** decimals
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.spin = QtWidgets.QDoubleSpinBox(self)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(suffix)
        self.spin.setMinimumWidth(80)
        self.spin.setKeyboardTracking(False)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.setRange(lo, hi)
        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / self.k))
        self.spin.valueChanged.connect(self._spin)
        self.setValue(value)

    def setRange(self, lo, hi):
        self.slider.blockSignals(True)
        self.slider.setRange(int(round(lo * self.k)), int(round(hi * self.k)))
        self.slider.blockSignals(False)
        self.spin.setRange(lo, hi)          # clamps the value (emits if it changed)
        self._spin(self.spin.value(), emit=False)

    def _spin(self, v, emit=True):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * self.k)))
        self.slider.blockSignals(False)
        if emit:
            self.changed.emit()

    def value(self):
        return self.spin.value()

    def setValue(self, v):
        self.spin.setValue(v)


TEXTURE_PATTERNS = [  # (combo text, worker --pattern, what "size" means, size / mesh detail, max height / size)
    ("Facets - pyramids to rock (low-poly, light STEP)", "pyramid-lowpoly", "Facet size", 4.0, 0.3),
    ("Stone grit (random bumps)", "noise", "Grain size", 3.0, 0.25),
    ("Grooves (parallel stripes)", "stripes", "Groove width", 4.0, 0.2),
    ("Brick wall (raised bricks, mortar joints)", "bricks", "Brick height", 4.0, 0.2),
]
ROTATING = ("pyramid-lowpoly", "stripes", "bricks")     # patterns with an Angle
RANDOM = ("pyramid-lowpoly", "bricks")                 # patterns with Randomness
PATTERN_INFO = {p[1]: p for p in TEXTURE_PATTERNS}

TEXTURE_REGIONS = [  # (combo text, worker --region)
    ("Whole part", "all"),
    ("Outside only (inner walls of a tray / frame stay smooth)", "outside"),
    ("Top faces only", "top"),
    ("Bottom faces only", "bottom"),
    ("Side walls only", "sides"),
    ("Picked faces (click them in the Preview)", "picked"),
]
MAX_PICKS = 300               # whole faces per file
MAX_BRUSH = 4000              # brush points per file (paint + erase)

TEXTURE_PRESETS = [  # name, settings
    ("Custom", None),
    ("Faceted rock 5 mm (random)", dict(pattern="pyramid-lowpoly", size=5, height=1.2, random=100, angle=0,
                                        region="all", holes=True, edges=0, rounds=True)),
    ("Rough cover 6 mm (random, outside)", dict(pattern="pyramid-lowpoly", size=6, height=1.5, random=100,
                                                angle=0, region="outside", holes=True, edges=0, rounds=False)),
    ("Pyramids 4 mm (regular)", dict(pattern="pyramid-lowpoly", size=4, height=0.8, random=0, angle=0,
                                     region="outside", holes=True, edges=0, rounds=True)),
    ("Pyramids 5 mm at 20°", dict(pattern="pyramid-lowpoly", size=5, height=0.6, random=0, angle=20,
                                       region="all", holes=True, edges=0, rounds=True)),
    ("Clean pyramids for CAD", dict(pattern="pyramid-lowpoly", size=4, height=0.6, random=0, angle=0,
                                    region="all", holes=True, edges=1.5, rounds=True)),
    ("Stone grit 3 mm", dict(pattern="noise", size=3, height=0.5, random=0, angle=0, region="all",
                             holes=True, edges=1, rounds=True)),
    ("Grooves 3 mm", dict(pattern="stripes", size=3, height=0.5, random=0, angle=0, region="all",
                          holes=True, edges=1, rounds=True)),
    ("Brick wall 5 mm (natural)", dict(pattern="bricks", size=5, height=0.7, random=70, angle=0,
                                       region="sides", holes=True, edges=1, rounds=True)),
    ("Brick wall 5 mm (regular)", dict(pattern="bricks", size=5, height=0.6, random=0, angle=0,
                                       region="sides", holes=True, edges=1, rounds=True)),
]

FACES_OK, FACES_SLOW = 15000, 40000       # STEP faces: opens in seconds / still usable
CELL_LEVELS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)   # mesh detail steps (each one is prepared once)


def auto_cell(pattern, size, area=None):
    """Mesh detail (triangle size) chosen from the pattern size: fine enough
    to show the pattern, never finer than needed (a few fixed steps, so
    moving the Size slider rarely needs a new mesh). Patterns built from
    small faces get a coarser mesh on big parts so the STEP stays usable."""
    want = size / PATTERN_INFO[pattern][3]
    i = max([0] + [k for k, c in enumerate(CELL_LEVELS) if c <= want + 1e-9])
    if area and pattern != "pyramid-lowpoly":
        cmin = (area / (0.433 * FACES_SLOW)) ** 0.5
        while i < len(CELL_LEVELS) - 1 and CELL_LEVELS[i] < cmin:
            i += 1
    return CELL_LEVELS[i]


def texture_options(v):
    """Options dict for texture.apply_texture (preview) from SurfaceTexture.values()
    - the fixed values are the ones the worker uses too."""
    return dict(pattern=v["pattern"], cell=v["cell"], facet=v["size"], roughness=v["height"],
                min_height=0.0, jitter=0.0, sharpness=0.0, octaves=2 if v["pattern"] == "noise" else 1,
                seed=777, angle=v["angle"], randomness=v["random"], picks=v.get("picks", []),
                corner_radius=v["corner"], inner_wall=False, region=v["region"], mirror_x=False,
                mirror_y=False, max_height_ratio=0.8, weld=0.01, keep_holes=v["holes"],
                edge_margin=v["edges"])


def rasterize(X, Y, D, tris, col, W, H, edges=None, tol=0.0, line_col=0x28283A):
    """Fast software drawing of a shaded mesh (numpy, no per-triangle Python
    loop): tris (n x 3 point indices) in drawing order (far first, D = depth
    per point, bigger = farther), col (n) 0xRRGGBB per triangle. Every pixel
    centre gets the colour of the last (nearest) triangle covering it - the
    same result as painting them one by one. edges: optional (m x 2 point
    indices, per-triangle mean depth n) - lines drawn where no triangle lies
    more than tol in front of them. Returns (H x W uint32 image, per-pixel
    index into tris or -1) - the second one makes clicking instant."""
    import numpy as np
    n = len(tris)
    buf = np.full(W * H, -1, dtype=np.int32)
    if n:
        # scanlines: for every (triangle, pixel row) the covered columns are
        # worked out exactly, so the work is the number of pixels covered
        tx, ty = X[tris], Y[tris]
        r0 = np.clip(np.ceil(ty.min(1) - 0.5), 0, H).astype(np.int64)        # first row centre inside
        r1 = np.clip(np.floor(ty.max(1) - 0.5), -1, H - 1).astype(np.int64)  # last row centre inside
        nr = np.maximum(r1 - r0 + 1, 0)
        t = np.repeat(np.arange(n), nr)
        row = np.arange(len(t)) - np.repeat(np.cumsum(nr) - nr, nr) + r0[t]
        yc = row + 0.5
        lo = np.full(len(t), np.inf)
        hi = np.full(len(t), -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ya, yb = ty[t, a], ty[t, b]
            xa, xb = tx[t, a], tx[t, b]
            cr = (np.minimum(ya, yb) <= yc) & (yc <= np.maximum(ya, yb)) & (ya != yb)
            x = np.where(cr, xa + (yc - ya) * (xb - xa) / np.where(ya != yb, yb - ya, 1.0), 0.0)
            lo = np.where(cr, np.minimum(lo, x), lo)
            hi = np.where(cr, np.maximum(hi, x), hi)
        c0 = np.clip(np.ceil(lo - 0.5), 0, W).astype(np.int64)
        c1 = np.clip(np.floor(hi - 0.5), -1, W - 1).astype(np.int64)
        nc = np.maximum(c1 - c0 + 1, 0)
        nc[~np.isfinite(lo)] = 0
        tot = int(nc.sum())
        if tot:
            k = np.repeat(np.arange(len(t)), nc)
            col_ = np.arange(tot) - np.repeat(np.cumsum(nc) - nc, nc) + c0[k]
            np.maximum.at(buf, row[k] * W + col_, t[k].astype(np.int32))
    flat = np.full(W * H, 0xF6F6F8, dtype=np.uint32)
    hit = buf >= 0
    flat[hit] = np.asarray(col, dtype=np.uint32)[buf[hit]]
    if edges is not None and len(edges[0]) and n:
        E, er = edges
        ex0, ey0, ex1, ey1 = X[E[:, 0]], Y[E[:, 0]], X[E[:, 1]], Y[E[:, 1]]
        ln = np.maximum(np.abs(ex1 - ex0), np.abs(ey1 - ey0))
        cnt = np.clip(np.ceil(ln * 1.5).astype(np.int64) + 1, 2, 4000)
        rep = np.repeat(np.arange(len(E)), cnt)
        start = np.repeat(np.cumsum(cnt) - cnt, cnt)
        f = (np.arange(len(rep)) - start) / (cnt[rep] - 1)
        sx = np.floor(ex0[rep] + f * (ex1[rep] - ex0[rep])).astype(np.int64)
        sy = np.floor(ey0[rep] + f * (ey1[rep] - ey0[rep])).astype(np.int64)
        sd = D[E[:, 0]][rep] + f * (D[E[:, 1]][rep] - D[E[:, 0]][rep])     # depth along the line
        ok = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        pid = sy[ok] * W + sx[ok]
        # visible unless the triangle shown there lies clearly in front of the line
        top = buf[pid]
        vis = (top >= 0) & (er[np.maximum(top, 0)] >= sd[ok] - tol)
        flat[pid[vis]] = line_col
    return (flat | np.uint32(0xFF000000)).reshape(H, W), buf


class MeshView(QtWidgets.QWidget):
    """Simple shaded 3D view (software drawn): drag = rotate, wheel = zoom,
    double-click = reset view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.P = self.F = None
        self.msg = "No preview yet."
        self.az, self.el, self.zoom = -35.0, 30.0, 1.0
        self.drag = None
        self.img = None
        self.fit = None
        self.dirty = True
        self.fcol = None          # optional per-face tint (m x 3), e.g. picked faces
        self.on_pick = None       # callback(face index) for a click (not a drag)
        self.proj = None
        self.brush = None         # ("paint" | "erase", radius mm): left button paints, right rotates
        self.on_paint = None      # callback(tool, radius, [(face index, x, y, z), ...]) after a stroke
        self.stroke = None        # current stroke: [(face, point 3D, screen x, screen y)]
        self.center = None
        self.scale = 1.0

    def set_mesh(self, P, F, keep_view=True, fcol=None, borders=None):
        import numpy as np
        self.borders = None if borders is None else np.asarray(borders, dtype=bool)
        self.P = np.asarray(P, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64)
        c = (self.P.min(0) + self.P.max(0)) / 2
        self.P = self.P - c
        self.center = c
        self.R = max(float(np.linalg.norm(self.P, axis=1).max()), 1e-9)
        if not keep_view:
            self.az, self.el, self.zoom = -35.0, 30.0, 1.0
            self.fit = None
        self.fcol = None if fcol is None else np.asarray(fcol, dtype=np.float64)
        self.proj = None          # old screen positions belong to the old mesh
        self.msg = ""
        self.dirty = True
        self.update()

    def set_message(self, msg):
        self.msg = msg
        self.dirty = True
        self.update()

    def mousePressEvent(self, e):
        if self.brush is not None and self.on_paint is not None and self.proj is not None \
                and e.button() == QtCore.Qt.LeftButton:
            self.stroke = []
            self._stroke_add(e.position())
            return
        self.drag = (e.position(), self.az, self.el)

    def _stroke_add(self, pos):
        """A brush point where the mouse is (on the part), at least ~1/3 of the
        brush radius from the previous one."""
        import numpy as np
        hit = self.pick_point(pos.x(), pos.y())
        if hit is None:
            return
        fi, X = hit
        if self.stroke and np.linalg.norm(X - self.stroke[-1][1]) < 0.33 * self.brush[1]:
            return
        if len(self.stroke) < 4000:
            self.stroke.append((fi, X, pos.x(), pos.y()))
            self.update()

    def mouseMoveEvent(self, e):
        if self.stroke is not None:
            self._stroke_add(e.position())
            return
        if self.drag:
            d = e.position() - self.drag[0]
            self.az = self.drag[1] + d.x() * 0.5
            self.el = max(-89.0, min(89.0, self.drag[2] + d.y() * 0.5))
            self.dirty = True
            self.update()

    def mouseReleaseEvent(self, e):
        if self.stroke is not None:
            st, self.stroke = self.stroke, None
            if st and self.on_paint is not None:
                self.on_paint(self.brush[0], self.brush[1], [(f, X) for f, X, _, _ in st])
            self.update()
            return
        d = self.drag
        self.drag = None
        if d is None or self.on_pick is None or self.proj is None:
            return
        if self.brush is not None and e.button() != QtCore.Qt.LeftButton:
            return                                # right button while painting: rotate only
        q = e.position() - d[0]
        if abs(q.x()) + abs(q.y()) > 10:          # it was a drag (rotate), not a click
            return
        if abs(q.x()) + abs(q.y()) > 0:           # tiny wobble while clicking: undo the rotation
            self.az, self.el = d[1], d[2]
            self.dirty = True
            self.repaint()
        fi = self.pick(e.position().x(), e.position().y())
        if fi is not None:
            self.on_pick(fi)

    def pick(self, x, y):
        """Triangle under the screen point (the nearest one), or None."""
        import numpy as np
        X, Y, vis = self.proj
        if not len(vis):
            return None
        hb = getattr(self, "_hitbuf", None)
        if hb is not None and getattr(self, "_hitsize", None) == (max(self.width(), 1), max(self.height(), 1)) \
                and len(hb) == self._hitsize[0] * self._hitsize[1]:
            ix, iy = int(math.floor(x)), int(math.floor(y))
            if not (0 <= ix < self._hitsize[0] and 0 <= iy < self._hitsize[1]):
                return None
            k = int(hb[iy * self._hitsize[0] + ix])           # the triangle drawn at this pixel
            return int(vis[k]) if k >= 0 else None
        tx, ty = X[self.F[vis]], Y[self.F[vis]]
        d = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        a = ((ty[:, 1] - ty[:, 2]) * (x - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (y - ty[:, 2])) / d
        b = ((ty[:, 2] - ty[:, 0]) * (x - tx[:, 2]) + (tx[:, 0] - tx[:, 2]) * (y - ty[:, 2])) / d
        hit = np.nonzero((a >= 0) & (b >= 0) & (a + b <= 1))[0]
        return int(vis[hit.max()]) if len(hit) else None    # drawn last = nearest

    def pick_point(self, x, y):
        """(triangle, 3D point in the part's coordinates) under the screen
        point, or None. The view has no perspective, so the screen position
        inside the triangle gives the 3D point exactly."""
        import numpy as np
        fi = self.pick(x, y)
        if fi is None:
            return None
        X, Y, _ = self.proj
        v = self.F[fi]
        tx, ty = X[v], Y[v]
        d = (ty[1] - ty[2]) * (tx[0] - tx[2]) + (tx[2] - tx[1]) * (ty[0] - ty[2])
        if abs(d) < 1e-12:
            w = np.array([1 / 3, 1 / 3, 1 / 3])
        else:
            a = ((ty[1] - ty[2]) * (x - tx[2]) + (tx[2] - tx[1]) * (y - ty[2])) / d
            b = ((ty[2] - ty[0]) * (x - tx[2]) + (tx[0] - tx[2]) * (y - ty[2])) / d
            w = np.clip(np.array([a, b, 1 - a - b]), 0, 1)
            w /= max(w.sum(), 1e-12)
        return fi, w @ self.P[v] + self.center

    def mouseDoubleClickEvent(self, e):
        self.az, self.el, self.zoom = -35.0, 30.0, 1.0
        self.fit = None
        self.dirty = True
        self.update()

    def wheelEvent(self, e):
        self.zoom = max(0.3, min(20.0, self.zoom * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15)))
        self.dirty = True
        self.update()

    def resizeEvent(self, e):
        self.fit = None
        self.dirty = True

    def render(self):
        import numpy as np
        W, H = max(self.width(), 1), max(self.height(), 1)
        img = None
        if self.P is not None and not self.msg:
            az, el = np.radians(self.az), np.radians(self.el)
            Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
            Q = self.P @ Rz.T @ Rx.T                 # x right, z up, y depth (into screen)
            if self.fit is None:                     # fill the window at this view angle
                dx = max(float(np.ptp(Q[:, 0])), 1e-9)
                dz = max(float(np.ptp(Q[:, 2])), 1e-9)
                self.fit = (0.9 * min(W / dx, H / dz), float(Q[:, 0].min() + Q[:, 0].max()) / 2,
                            float(Q[:, 2].min() + Q[:, 2].max()) / 2, W, H)
            s = self.fit[0] * self.zoom
            self.scale = s                           # pixels per mm
            X = W / 2 + s * (Q[:, 0] - self.fit[1])
            Y = H / 2 - s * (Q[:, 2] - self.fit[2])
            T = Q[self.F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            vis = np.nonzero(n[:, 1] < 0)[0]       # facing the viewer
            depth = T[vis, :, 1].mean(1)
            vis = vis[np.argsort(-depth)]            # far first
            L = np.array([-0.35, -0.75, 0.55])
            L /= np.linalg.norm(L)
            sh = np.clip((n[vis] * L).sum(1), 0, 1)
            base = 60 + 180 * sh
            tint = np.array([1.0, 1.0, 1.05]) if self.fcol is None else self.fcol[vis]
            rgb = np.clip(base[:, None] * tint, 0, 255).astype(int)
            col = (rgb[:, 0] << 16 | rgb[:, 1] << 8 | rgb[:, 2]) if rgb.ndim == 2 else rgb
            self.proj = (X, Y, vis)
            Fv = self.F[vis]
            edges = None
            bd = getattr(self, "borders", None)
            if bd is not None and len(bd) == len(self.F):     # face borders (pick mode)
                bv = bd[vis]
                k, j = np.nonzero(bv)
                edges = (np.stack([Fv[k, j], Fv[k, (j + 1) % 3]], 1), T[vis, :, 1].mean(1))
            arr, self._hitbuf = rasterize(X, Y, Q[:, 1], Fv, col, W, H, edges=edges, tol=0.004 * self.R)
            self._hitsize = (W, H)
            self._arr = arr                                   # keeps the pixels alive for the QImage
            img = QtGui.QImage(arr.data, W, H, 4 * W, QtGui.QImage.Format_RGB32)
        if img is None:
            img = QtGui.QImage(W, H, QtGui.QImage.Format_RGB32)
            img.fill(QtGui.QColor(246, 246, 248))
        pt = QtGui.QPainter(img)
        pt.setPen(QtGui.QColor(110, 110, 110))
        if self.msg:
            pt.drawText(QtCore.QRect(0, 0, W, H), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self.msg)
        elif self.brush is not None:
            pt.drawText(8, H - 8, "left button = %s, right-drag = rotate, wheel = zoom, double-click = reset"
                        % self.brush[0])
        else:
            pt.drawText(8, H - 8, "drag = rotate, wheel = zoom, double-click = reset"
                        + (", click = pick / unpick a face" if self.on_pick else ""))
        pt.end()
        self.img = img
        self.dirty = False

    def paintEvent(self, e):
        if self.dirty or self.img is None or self.img.size() != self.size():
            self.render()
        p = QtGui.QPainter(self)
        p.drawImage(0, 0, self.img)
        if self.stroke:                               # the stroke being painted (before it is applied)
            r = max(2.0, self.brush[1] * self.scale)
            col = QtGui.QColor(235, 140, 40, 90) if self.brush[0] == "paint" else QtGui.QColor(60, 110, 220, 90)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(col)
            for _, _, x, y in self.stroke:
                p.drawEllipse(QtCore.QPointF(x, y), r, r)
        p.end()


class PreviewWindow(QtWidgets.QWidget):
    def __init__(self, owner):
        super().__init__(None, QtCore.Qt.Window)
        self.owner = owner
        self.setWindowTitle("%s - texture preview" % APP_NAME)
        self.resize(760, 560)
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("")
        self.title.setStyleSheet("font-weight: bold")
        top.addWidget(self.title, 1)
        self.pick_btn = QtWidgets.QPushButton("Pick faces...")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Choose where the texture goes: click whole faces, or Paint / Erase\n"
                                 "any area with a brush (tools appear above the part). A face = the area\n"
                                 "bounded by the part's sharp edges. Click the button again to see the texture.")
        self.pick_btn.toggled.connect(lambda on: self.owner.set_pick_mode(on))
        top.addWidget(self.pick_btn)
        lay.addLayout(top)
        # pick tools: whole faces, or paint / erase any area with a round brush
        self.tools = QtWidgets.QWidget(self)
        tl = QtWidgets.QHBoxLayout(self.tools)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(QtWidgets.QLabel("Click:", self.tools))
        self.tool_face = QtWidgets.QRadioButton("Whole face", self.tools)
        self.tool_paint = QtWidgets.QRadioButton("Paint", self.tools)
        self.tool_erase = QtWidgets.QRadioButton("Erase", self.tools)
        self.tool_face.setChecked(True)
        self.tool_face.setToolTip("Click a face to pick it (orange), click it again to remove it.")
        self.tool_paint.setToolTip("Paint any area with a round brush: click or drag with the LEFT mouse button.\n"
                                   "Rotate the part with the RIGHT mouse button while painting.")
        self.tool_erase.setToolTip("Erase painted or picked areas with the brush (left button; right button rotates).")
        for b in (self.tool_face, self.tool_paint, self.tool_erase):
            tl.addWidget(b)
            b.toggled.connect(lambda on: on and self.owner._tool_changed())
        tl.addSpacing(12)
        self.brush_lbl = QtWidgets.QLabel("Brush:", self.tools)
        tl.addWidget(self.brush_lbl)
        self.brush = SliderSpin(self.tools, 0.5, 25.0, 3.0, 0.5)
        self.brush.setToolTip("Brush radius (mm) for Paint / Erase.")
        self.brush.slider.setMinimumWidth(110)
        self.brush.changed.connect(self.view_update)
        tl.addWidget(self.brush, 1)
        self.btn_undo = QtWidgets.QPushButton("Undo", self.tools)
        self.btn_undo.setToolTip("Takes back the last click or brush stroke.")
        self.btn_clear = QtWidgets.QPushButton("Clear", self.tools)
        self.btn_clear.setToolTip("Removes all picks of this file.")
        self.btn_undo.clicked.connect(lambda: self.owner._undo_pick())
        self.btn_clear.clicked.connect(lambda: self.owner._clear_picks())
        tl.addWidget(self.btn_undo)
        tl.addWidget(self.btn_clear)
        self.tools.setVisible(False)
        lay.addWidget(self.tools)
        self.view = MeshView(self)
        lay.addWidget(self.view, 1)
        self.stats = QtWidgets.QLabel("")
        self.stats.setWordWrap(True)
        lay.addWidget(self.stats)
        note = QtWidgets.QLabel("The preview updates when you change a setting. A much bigger / smaller "
                                "Size first prepares a matching mesh (once per step, takes a moment). The finished STEP is "
                                "made from exactly this mesh.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        lay.addWidget(note)

    def tool(self):
        return "paint" if self.tool_paint.isChecked() else ("erase" if self.tool_erase.isChecked() else "face")

    def view_update(self):
        v = getattr(self, "view", None)
        if v is not None and v.brush is not None:
            v.brush = (v.brush[0], self.brush.value())

    def closeEvent(self, e):
        self.pick_btn.setChecked(False)
        self.owner.preview_closed()
        e.accept()


class SurfaceTexture(Action):
    title = "Surface texture to STEP (solid)"
    description = ("Covers a part with a texture (pyramids / faceted rock, stone grit, grooves) and saves "
                   "it as a closed solid STEP. Input: STL, OBJ or STEP. Click Preview to see the "
                   "result before generating.")
    input_exts = (".stl", ".obj", ".step", ".stp")
    output_ext = ".step"
    button_text = "Generate"
    worker_script = "texture_worker.py"
    on_change = None
    main = None                  # set by the main window

    def output_name(self, in_path, stem=None):
        stem = safe_stem(stem) if stem else ""
        if not stem:
            stem = (safe_stem(os.path.splitext(os.path.basename(in_path))[0]) or "output") + " - texture"
        return stem + self.output_ext

    # ---------------------------------------------------------------- options
    def build_options(self, parent):
        w = QtWidgets.QWidget(parent)
        grid = QtWidgets.QGridLayout(w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        self.preset = QtWidgets.QComboBox(w)
        for name, _ in TEXTURE_PRESETS:
            self.preset.addItem(name)
        self.pattern = QtWidgets.QComboBox(w)
        for p in TEXTURE_PATTERNS:
            self.pattern.addItem(p[0], p[1])
        self.region = QtWidgets.QComboBox(w)
        for text, key in TEXTURE_REGIONS:
            self.region.addItem(text, key)
        for cb in (self.preset, self.pattern, self.region):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(16)
        self.size = SliderSpin(w, 1, 15, 4, 0.5)
        self.height = SliderSpin(w, 0.1, 2.0, 0.8, 0.1)
        self.angle = SliderSpin(w, 0, 90, 0, 5, decimals=0, suffix="°")
        self.random = SliderSpin(w, 0, 100, 0, 10, decimals=0, suffix=" %")
        self.random_lbl = QtWidgets.QLabel("Randomness:", w)
        self.edges = SliderSpin(w, 0, 5, 0, 0.5)
        self.edges.spin.setSpecialValueText("off")
        self.holes = QtWidgets.QCheckBox("Keep holes and slots smooth", w)
        self.rounds = QtWidgets.QCheckBox("Keep tight rounds smooth", w)
        self.stl = QtWidgets.QCheckBox("Also save textured STL", w)
        self.size_lbl = QtWidgets.QLabel("Size:", w)
        self.angle_lbl = QtWidgets.QLabel("Rotation:", w)
        self.btn_preview = QtWidgets.QPushButton("Preview...", w)
        self.info = QtWidgets.QLabel("", w)
        self.info.setWordWrap(True)

        rows = [("Preset:", self.preset, "Pattern:", self.pattern),
                (self.size_lbl, self.size, "Height:", self.height),
                (self.random_lbl, self.random, self.angle_lbl, self.angle),
                ("Texture on:", self.region, "Clean edges:", self.edges)]
        for r, (l1, w1, l2, w2) in enumerate(rows):
            grid.addWidget(l1 if isinstance(l1, QtWidgets.QLabel) else QtWidgets.QLabel(l1, w), r, 0)
            grid.addWidget(w1, r, 1)
            grid.addWidget(l2 if isinstance(l2, QtWidgets.QLabel) else QtWidgets.QLabel(l2, w), r, 2)
            grid.addWidget(w2, r, 3)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.holes)
        bottom.addWidget(self.rounds)
        bottom.addWidget(self.stl)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_preview)
        grid.addLayout(bottom, 4, 0, 1, 4)
        grid.addWidget(self.info, 5, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        tips = {
            self.preset: "Ready-made settings. Changing any value switches to Custom.",
            self.pattern: "Pyramids low-poly: every pyramid side is one flat face - light STEP,\n"
                          "opens fast in CAD. The other patterns are built from many small faces.",
            self.size: "Size of one pyramid / stone / square / stripe.\n"
                       "The mesh the texture is built from follows it automatically.",
            self.height: "How far the texture rises above the original surface.\n"
                         "At most 20 - 30 % of Size (depends on the pattern), max 2 mm -\n"
                         "steeper would fold the surface.",
            self.region: "Which faces get the texture:\n"
                         "  Whole part - everything\n"
                         "  Outside only - walls facing the part's vertical centre axis (inside of a\n"
                         "    tray, ring or frame) stay smooth; outside and flat faces get the texture\n"
                         "  Top / Bottom faces only - faces pointing up / down (Z)\n"
                         "  Side walls only - the vertical walls\n"
                         "  Picked faces - you click the faces in the Preview",
            self.angle: "Rotation of the pyramid grid / direction of the grooves.",
            self.random: "0 % = regular pyramids (logical pattern).\n"
                         "100 % = faceted rock: the peaks and valleys move sideways and get\n"
                         "different heights - a natural rough surface, still flat facets (light STEP).\n"
                         "Brick wall: 0 % = machine-laid, 100 % = hand-laid old wall - bricks of\n"
                         "slightly different length, depth and tilt, uneven joints, worn edges.",
            self.edges: "Clean edges for further CAD work: within this distance of the part's sharp\n"
                        "edges the texture fades out - the first half stays exactly flat, so edges stay\n"
                        "straight and crisp and faces next to them can still be picked and measured.\n"
                        "Costs more STEP faces. off = texture right up to the edges.",
            self.holes: "Holes, slots and cut-outs (walls that go all the way around, up to 50 mm\n"
                        "across) get no texture: the wall stays smooth and true to size, so you can\n"
                        "still put screws / pins in and pick the hole in CAD.",
            self.rounds: "Where the part is rounded tighter than 2 x Size (fillets, small radii),\n"
                         "the texture fades out - no crushed pyramids / stones there.",
            self.stl: "Also saves the textured mesh as .stl next to the STEP (3D printing).",
            self.btn_preview: "Shows the textured part (the file selected in the list, or the first\n"
                              "one) in a window that updates when you change a setting.",
        }
        for wd, t in tips.items():
            wd.setToolTip(t)

        # preview state
        self.prev_win = None
        self.prev_proc = None
        self.prev_buf = b""
        self.work = {}            # (path, mtime, size, cell) -> npz path in the session folder
        self.work_mesh = None     # (key, P, F, area, picked-area bool per triangle or None)
        self.areas = {}           # path -> surface area (mm2), known after the first preview
        self.actual = {}          # key -> mesh step the worker really used
        self.prev_timer = QtCore.QTimer(w)
        self.prev_timer.setSingleShot(True)
        self.prev_timer.timeout.connect(self.update_preview)
        self.btn_preview.clicked.connect(self.open_preview)

        self._loading = False
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.picks = {}           # file path -> picked points (x, y, z, nx, ny, nz)
        self.pick_mode = False
        self.regions = None       # (pick key, region id per triangle of the pick mesh)
        self.pick_files = {}      # (path, mtime, size) -> light pick mesh npz in the session folder
        self.pick_mesh = None     # (pick key, P, F): the part as it is, for clicking faces
        self.pick_proc = None
        self.pick_sel = None      # ((pick key, picks tag), (P, F, rid, sel, borders)) - pick view cache
        self.failed = {}          # key -> why a preview / pick job failed (shown, not retried in a loop)
        self.watch = QtCore.QTimer()
        self.watch.timeout.connect(self._watchdog)
        for wd in (self.size, self.height, self.angle, self.edges, self.random):
            wd.changed.connect(self._edited)
        for cb in (self.pattern, self.region):
            cb.currentIndexChanged.connect(self._edited)
        self.region.currentIndexChanged.connect(self._region_changed)
        for cb in (self.holes, self.rounds):
            cb.toggled.connect(self._edited)
        self.preset.setCurrentIndex(2)
        self._upd()
        return w

    def _apply_preset(self, i):
        s = TEXTURE_PRESETS[i][1]
        if not s:
            return
        self._loading = True
        self.pattern.setCurrentIndex([p[1] for p in TEXTURE_PATTERNS].index(s["pattern"]))
        self._limits()
        self.size.setValue(s["size"])
        self._limits()
        self.height.setValue(s["height"])
        self.angle.setValue(s["angle"])
        self.random.setValue(s["random"])
        self.region.setCurrentIndex([k for _, k in TEXTURE_REGIONS].index(s["region"]))
        self.holes.setChecked(s["holes"])
        self.edges.setValue(s["edges"])
        self.rounds.setChecked(s["rounds"])
        self._loading = False
        self._upd()

    def _edited(self, *_):
        if self._loading:
            return
        if self.preset.currentIndex() != 0:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)
        self._upd()

    def _area(self):
        p = self.preview_file()
        return self.areas.get(p) if p else None

    def cell_value(self):
        return auto_cell(self.pattern.currentData(), self.size.value(), self._area())

    def _limits(self):
        """Slider ranges that keep the result usable:
        * height: at most 20 - 30 % of the size (by pattern), max 2 mm - steeper
          sides cross each other in inner corners / make spikes
        * size: patterns made of small faces need a mesh of about size / 3; on big
          parts the mesh is limited (STEP under ~40 000 faces), so the smallest
          size grows once the part's area is known (first preview)."""
        key = self.pattern.currentData()
        info = PATTERN_INFO[key]
        smin = 1.0
        area = self._area()
        if area and key != "pyramid-lowpoly":
            cmin = (area / (0.433 * FACES_SLOW)) ** 0.5    # finest mesh the part allows
            smin = max(1.0, math.ceil(cmin * info[3] * 2) / 2)
        elif area:                                         # facets: ~4 STEP faces each (x2.3 with smooth areas)
            k = 2.3 if (self.edges.value() > 0 or self.holes.isChecked()) else 1.0
            smin = max(1.0, math.ceil((4 * k * area / FACES_SLOW) ** 0.5 * 2) / 2)
        self.size.setRange(min(smin, 15.0), 15.0)
        hmax = info[4] * self.size.value()
        p = self.preview_file()
        real = self.actual.get(self._key(p)) if p else None
        if real and key not in ("pyramid-lowpoly", "bricks"):   # finer mesh (thin walls): no spikes above 0.8 x mesh
            hmax = min(hmax, 0.8 * real)
        self.height.setRange(0.1, max(0.1, min(2.0, math.floor(hmax * 10 + 1e-6) / 10)))

    def _upd(self):
        if self._loading:
            return
        self._limits()
        i = self.pattern.currentIndex()
        key = self.pattern.currentData()
        self.size_lbl.setText(TEXTURE_PATTERNS[i][2] + ":")
        rot = key in ROTATING
        self.angle.setVisible(rot)
        self.angle_lbl.setVisible(rot)
        self.random.setVisible(key in RANDOM)
        self.random_lbl.setVisible(key in RANDOM)
        self.info.setText(self._estimate_text())
        if self.on_change:
            self.on_change()
        if self.prev_win is not None and self.prev_win.isVisible():
            self.prev_timer.start(250)

    def _estimate_text(self, faces=None):
        p = self.preview_file()
        cell = self.actual.get(self._key(p), self.cell_value()) if p else self.cell_value()
        detail = "<span style='color:gray'> &nbsp;|&nbsp; mesh detail %.2g mm (automatic)</span>" % cell
        area = self._area()
        if faces is None and area:
            if self.pattern.currentData() == "pyramid-lowpoly":
                faces = 4 * area / self.size.value() ** 2
                if self.edges.value() > 0 or self.holes.isChecked():   # smooth areas keep fine triangles
                    faces *= 2.3
            else:
                faces = area / (0.433 * cell ** 2)
        if faces is None:
            return ("<span style='color:gray'>Click Preview to see the result and the size of the "
                    "STEP.</span>" + detail)
        t = cad_open_seconds(faces)
        col = "#1e8449" if faces < FACES_OK else ("#b9770e" if faces < FACES_SLOW else "#c0392b")
        word = "light" if faces < FACES_OK else ("heavier" if faces < FACES_SLOW else "heavy")
        return ("<span style='color:%s'><b>~%s STEP faces</b> (%s) - opens in CAD in about %s</span>%s"
                % (col, _kfmt(faces), word, fmt_time(t).replace("<", "&lt;"), detail))

    def values(self):
        key = self.pattern.currentData()
        size = round(self.size.value(), 2)
        return dict(pattern=key, cell=self.cell_value(), size=size,
                    height=round(self.height.value(), 2),
                    angle=self.angle.value() if key in ROTATING else 0.0,
                    random=round(self.random.value() / 100, 2) if key in RANDOM else 0.0,
                    region=self.region.currentData(), holes=self.holes.isChecked(),
                    edges=round(self.edges.value(), 2),
                    corner=round(2 * size, 2) if self.rounds.isChecked() else 0.0)


    # ---------------------------------------------------------------- preview
    def _key(self, path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        # picked faces: the working mesh is made for exactly this selection
        sel = self._sel_tag(path) if self.region.currentData() == "picked" else None
        return (path, st.st_mtime_ns, st.st_size, self.cell_value(),
                self.pattern.currentData() == "pyramid-lowpoly", sel)

    def preview_file(self):
        m = self.main
        if m is None:
            return None
        items = m.file_list.selectedItems() or [m.file_list.topLevelItem(i)
                                                for i in range(m.file_list.topLevelItemCount())]
        for it in items:
            p = it.data(0, QtCore.Qt.UserRole)
            if p and p.lower().endswith(self.input_exts):
                return p
        return None

    def open_preview(self):
        if self.prev_win is None:
            self.prev_win = PreviewWindow(self)
            if self.main is not None:       # another file selected / added -> show that one
                self.main.file_list.itemSelectionChanged.connect(lambda: self.prev_timer.start(250))
                self.main.file_list.model().rowsInserted.connect(lambda *_: self.prev_timer.start(250))
        self.failed.clear()                 # reopening the preview retries what failed
        self.prev_win.show()
        self.prev_win.raise_()
        self.prev_win.activateWindow()
        self.update_preview()
        self.watch.start(2000)

    def preview_closed(self):
        self.prev_timer.stop()

    def update_preview(self):
        win = self.prev_win
        if win is None or not win.isVisible():
            return
        p = self.preview_file()
        if not p:
            win.title.setText("")
            win.view.set_message("Add a file to the list first (STL, OBJ or STEP).")
            win.stats.setText("")
            return
        key = self._key(p)
        win.title.setText(os.path.basename(p))
        if self.pick_mode:
            self._update_picking(p, key)
            return
        if self.region.currentData() == "picked" and key[5] is None:
            win.view.set_message("Nothing picked yet for this file.\nClick 'Pick faces...' and choose the "
                                 "faces or paint the areas that get the texture.")
            win.stats.setText("")
            return
        if self.work_mesh and self.work_mesh[0] == key:
            self._show_textured()
            return
        npz = self.work.get(key)
        if npz and os.path.isfile(npz):
            if self._load_work(key, npz):
                self._show_textured()
            return
        self._start_prepare(p, key)

    def _load_work(self, key, npz):
        import numpy as np
        try:
            with np.load(npz, allow_pickle=False) as d:
                sel = d["sel"].astype(bool) if "sel" in d.files else None
                self.work_mesh = (key, d["P"].copy(), d["F"].copy(), float(d["meta"][1]), sel)
                real = float(d["meta"][0])
            self.areas[key[0]] = self.work_mesh[3]
            self.actual[key] = real     # the worker may pick a finer / coarser step
            k2 = key[:3] + (self.actual[key],) + key[4:]    # also findable under the step it really has
            self.work.setdefault(k2, npz)
            self.actual.setdefault(k2, self.actual[key])
        except Exception:
            self.work.pop(key, None)
            return False
        self._limits()
        return True

    def _start_prepare(self, path, key):
        win = self.prev_win
        if self.prev_proc is not None and getattr(self, "prev_key", None) == key:
            if not self.pick_mode:              # already preparing this one (started while picking)
                win.view.set_message("Preparing the part (even %.2g mm triangles)...\nStarted while you "
                                     "picked faces; done once per file and mesh step." % key[3])
            return
        if key in self.failed:                  # failed before: say why (reopen the preview to retry)
            if not self.pick_mode:
                win.view.set_message("Preview not possible:\n" + self.failed[key])
            return
        if self.prev_proc is not None:          # a newer request replaces the running one
            old, self.prev_proc = self.prev_proc, None
            old.kill()
            old.waitForFinished(3000)
        m = self.main
        npz = os.path.join(m.session_dir, "preview_%d.npz" % (abs(hash(key)) % 10 ** 12))
        if not self.pick_mode:
            win.view.set_message("Preparing the part (even %.2g mm triangles)...\nThis is done once per "
                                 "file and mesh step." % key[3])
            win.stats.setText("")
        self.prev_key = key
        extra = []
        if key[5] is not None:                  # picked faces: only they are remeshed
            pm, js = self._sel_files(path)
            extra = ["--region", "picked", "--picksfile", js] + (["--pickmesh", pm] if pm else [])
            if not self.pick_mode:
                win.view.set_message("Preparing the picked area (even %.2g mm triangles)...\nThe other "
                                     "faces keep the part's own triangles." % key[3])
        proc = QtCore.QProcess()
        proc.setProcessEnvironment(worker_environment(m.session_dir))
        proc.setWorkingDirectory(m.session_dir)
        proc.readyReadStandardOutput.connect(self._prev_stdout)
        proc.finished.connect(lambda code, st, k=key, f=npz, pr=proc: self._prepared(k, f, code, pr))
        proc.errorOccurred.connect(lambda err, k=key, pr=proc: self._proc_error(err, k, pr, False))
        self.prev_buf = b""
        self.prev_last = ""
        self.prev_proc = proc
        proc.start(WORKER_PYTHON, ["-I", "-B", os.path.join(APP_DIR, self.worker_script), path, npz,
                                   "--prepare", "1", "--cell", "%.4g" % key[3]] + self._auto_args(key[4]) + extra + [
                                   "--ram", str(int(max(1, min(5, system_ram_gb() * 0.4))))])

    def _prev_stdout(self):
        proc = self.prev_proc
        if proc is None:
            return
        self.prev_buf += bytes(proc.readAllStandardOutput())
        while b"\n" in self.prev_buf:
            line, self.prev_buf = self.prev_buf.split(b"\n", 1)
            try:
                msg = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            if msg.get("type") == "done" and not msg.get("ok"):
                self.prev_last = msg.get("msg", "")
            if self.prev_win is None or self.pick_mode:
                continue
            if msg.get("type") == "stage":
                self.prev_win.view.set_message("Preparing the part...\n" + msg.get("msg", ""))
            elif msg.get("type") == "done" and not msg.get("ok"):
                self.prev_win.view.set_message("Preview not possible:\n" + msg.get("msg", ""))

    def _prepared(self, key, npz, code, proc=None):
        current = proc is None or proc is self.prev_proc
        if current:
            self.prev_proc = None
        if code == 0 and os.path.isfile(npz):
            self.work[key] = npz
            if self.on_change:
                self.on_change()            # file list: time estimate is now "< 1 min"
            if current and self._load_work(key, npz) and not self.pick_mode:
                self.update_preview()
        elif current:                       # failed: never leave "Preparing..." on screen
            if proc is not None:
                self.prev_buf += bytes(proc.readAllStandardOutput())
                self._prev_stdout_lines()
            why = self.prev_last or "the preparing step stopped (exit code %s)" % code
            self.failed[key] = why
            if self.prev_win is not None and not self.pick_mode:
                self.prev_win.view.set_message("Preview not possible:\n" + why)

    def _prev_stdout_lines(self):
        for line in self.prev_buf.split(b"\n"):
            try:
                msg = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            if msg.get("type") == "done" and not msg.get("ok"):
                self.prev_last = msg.get("msg", "")
        self.prev_buf = b""

    def _proc_error(self, err, key, proc, pick):
        """A worker that could not even start sends no 'finished' - without this
        the preview would wait for it forever."""
        if err != QtCore.QProcess.ProcessError.FailedToStart:
            return
        why = "the worker process could not be started (%s)" % proc.errorString()
        if pick:
            if proc is self.pick_proc:
                self.pick_proc = None
                self.failed[key] = why
        elif proc is self.prev_proc:
            self.prev_proc = None
            self.failed[key] = why
        if self.prev_win is not None:
            self.prev_win.view.set_message("Preview not possible:\n" + why)

    def _watchdog(self):
        """Every 2 s while the preview is open: if nothing is running and the
        view is not showing what it should (a lost job, a missed signal), the
        missing step is started again - the preview never hangs."""
        win = self.prev_win
        if win is None or not win.isVisible():
            self.watch.stop()
            return
        p = self.preview_file()
        if not p:
            return
        if self.pick_mode:
            pkey = self._pick_key(p)
            ok = self.pick_mesh is not None and self.pick_mesh[0] == pkey and not win.view.msg
            if not ok and self.pick_proc is None and pkey not in self.failed:
                self.update_preview()
        else:
            key = self._key(p)
            ok = self.work_mesh is not None and self.work_mesh[0] == key and not win.view.msg
            if not ok and self.prev_proc is None and key not in self.failed:
                self.update_preview()

    def _show_textured(self):
        import numpy as np
        win = self.prev_win
        if APP_DIR not in sys.path:
            sys.path.insert(0, APP_DIR)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        import texture as tx
        v = self.values()
        v["cell"] = self.actual.get(self.work_mesh[0], v["cell"])
        v["picks"] = self.picks.get(self.work_mesh[0][0], [])
        o = texture_options(v)
        _, P, F, area, wsel = self.work_mesh
        win.view.on_pick = None
        win.view.on_paint = None
        win.view.brush = None
        if v["region"] == "picked" and wsel is not None:
            o["pick_sel"], o["hybrid"] = wsel, True     # only the picked area was remeshed
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            P2, F2 = tx.apply_texture(P, F, o, log=lambda *_: None)
        except Exception as e:
            win.view.set_message("Preview failed: %s" % e)
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        first = win.view.P is None or win.view.msg
        win.view.set_mesh(P2, F2, keep_view=not first)
        ext = P2.max(0) - P2.min(0)
        win.stats.setText("%s<br><span style='color:gray'>size %s mm, working mesh %d triangles</span>"
                          % (self._estimate_text(len(F2)), " x ".join("%.1f" % x for x in ext), len(F)))
        self.info.setText(self._estimate_text(len(F2)))

    # ---------------------------------------------------------------- face picking
    def _region_changed(self, *_):
        """'Picked faces' chosen: open the preview ready for clicking faces."""
        if self.region.currentData() == "picked" and not self._loading and self.main is not None:
            QtCore.QTimer.singleShot(0, self._start_picking)

    def _start_picking(self):
        self.open_preview()
        if self.prev_win is not None and not self.prev_win.pick_btn.isChecked():
            self.prev_win.pick_btn.setChecked(True)

    def set_pick_mode(self, on):
        self.pick_mode = bool(on)
        if self.prev_win is not None:
            self.prev_win.tools.setVisible(self.pick_mode)
            if not on:
                self.prev_win.view.brush = None
                self.prev_win.view.on_paint = None
        if on and self.region.currentData() != "picked":
            self.region.setCurrentIndex([k for _, k in TEXTURE_REGIONS].index("picked"))
        if not on and self.on_change:
            self.on_change()                    # the file list estimate depends on the picks
        self.update_preview()

    def _pick_key(self, path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (path, st.st_mtime_ns, st.st_size)

    def _load_pick_mesh(self, pkey):
        import numpy as np
        npz = self.pick_files.get(pkey)
        if not npz or not os.path.isfile(npz):
            return False
        try:
            with np.load(npz, allow_pickle=False) as d:
                self.pick_mesh = (pkey, d["P"].astype(np.float64), d["F"].astype(np.int64))
                rid = d["rid"].astype(np.int64) if "rid" in d.files else None
            if rid is not None and rid.shape == (len(self.pick_mesh[2]),) and rid.min() >= 0:
                self.regions = (pkey, rid)          # faces found on the full mesh by the worker
        except Exception:
            self.pick_files.pop(pkey, None)
            return False
        return True

    def _update_picking(self, path, key):
        """Pick mode: show the part as it is (light mesh, ready in seconds); the
        even working mesh for the textured view is prepared meanwhile."""
        import texture as tx
        pkey = self._pick_key(path)
        if self.pick_mesh is None or self.pick_mesh[0] != pkey:
            if not self._load_pick_mesh(pkey):
                self._start_pick_prepare(path, pkey)
                return
        self._show_picking(tx)
        # (the textured view is prepared when picking is finished: only the
        # picked area is remeshed, so it depends on what is picked)

    def _start_pick_prepare(self, path, pkey):
        win = self.prev_win
        if pkey in self.failed:
            win.view.set_message("The part could not be loaded for picking:\n" + self.failed[pkey])
            return
        if self.pick_proc is not None:
            if getattr(self, "pick_proc_key", None) == pkey:
                win.view.set_message("Loading the part for picking faces...")
                return
            old, self.pick_proc = self.pick_proc, None
            old.kill()
            old.waitForFinished(3000)
        m = self.main
        npz = os.path.join(m.session_dir, "pick_%d.npz" % (abs(hash(pkey)) % 10 ** 12))
        win.view.set_message("Loading the part for picking faces...")
        win.stats.setText("")
        proc = QtCore.QProcess()
        proc.setProcessEnvironment(worker_environment(m.session_dir))
        proc.setWorkingDirectory(m.session_dir)
        proc.finished.connect(lambda code, st, k=pkey, f=npz, pr=proc: self._pick_prepared(k, f, code, pr))
        proc.errorOccurred.connect(lambda err, k=pkey, pr=proc: self._proc_error(err, k, pr, True))
        self.pick_proc, self.pick_proc_key = proc, pkey
        proc.start(WORKER_PYTHON, ["-I", "-B", os.path.join(APP_DIR, self.worker_script), path, npz,
                                   "--pickprep", "1", "--ram", str(int(max(1, min(3, system_ram_gb() * 0.2))))])

    def _pick_prepared(self, pkey, npz, code, proc=None):
        if proc is not None and proc is not self.pick_proc:     # an old, replaced job
            if code == 0 and os.path.isfile(npz):
                self.pick_files[pkey] = npz
            return
        proc, self.pick_proc = self.pick_proc, None
        if code == 0 and os.path.isfile(npz):
            self.pick_files[pkey] = npz
            self.update_preview()
            return
        why = ""
        if proc is not None:
            for line in bytes(proc.readAllStandardOutput()).decode("utf-8", "replace").splitlines():
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("type") == "done":
                    why = msg.get("msg", "")
        why = why or "the loading step stopped (exit code %s)" % code
        self.failed[pkey] = why
        if self.prev_win is not None and self.pick_mode:
            self.prev_win.view.set_message("The part could not be loaded for picking:\n" + why)

    def _sel_tag(self, path):
        """Short fingerprint of the picks of a file (None = nothing picked):
        the textured preview is prepared for exactly this selection."""
        import hashlib
        picks = self.picks.get(path) or []
        if not picks:
            return None
        txt = ";".join(",".join("%.4f" % x for x in q) for q in picks)
        return hashlib.sha1(txt.encode("ascii")).hexdigest()[:16]

    def _face_regions(self, tx):
        key = self.pick_mesh[0]
        if self.regions is None or self.regions[0] != key:
            self.regions = (key, tx.face_regions(self.pick_mesh[1], self.pick_mesh[2]))
        return self.regions[1]

    def _pick_view(self, tx):
        """The pick mesh with the picks applied in order (whole faces, painted
        and erased areas; refined near brush strokes): (P, F, rid, sel, borders).
        Cached until the picks change."""
        key, P, F = self.pick_mesh
        tag = (key, self._sel_tag(key[0]))
        if self.pick_sel is not None and self.pick_sel[0] == tag:
            return self.pick_sel[1]
        rid = self._face_regions(tx)
        picks = self.picks.get(key[0], [])
        # a stroke added to the same file: go on from the mesh already refined
        # for the earlier strokes (only the new stroke's area is refined)
        prev = self.pick_sel
        done = 0
        if prev is not None and prev[0][0] == key and len(prev[2]) <= len(picks) \
                and picks[:len(prev[2])] == prev[2]:
            P, F, rid = prev[1][0], prev[1][1], prev[1][2]
            done = len(prev[2])                        # their areas are refined already
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            P2, F2, rid2, sel = tx.apply_picks(P, F, rid, picks, refine_from=done)
            borders = tx.region_border_sides(F2, rid2)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.pick_sel = (tag, (P2, F2, rid2, sel, borders), [list(q) for q in picks])
        return self.pick_sel[1]

    def _show_picking(self, tx):
        import numpy as np
        win = self.prev_win
        key = self.pick_mesh[0]
        P, F, rid, sel, borders = self._pick_view(tx)
        fcol = np.tile([1.0, 1.0, 1.05], (len(F), 1))
        fcol[sel] = [1.15, 0.72, 0.32]
        first = win.view.P is None or win.view.msg
        win.view.on_pick = self._picked
        win.view.on_paint = self._painted
        tool = win.tool()
        win.view.brush = None if tool == "face" else (tool, win.brush.value())
        win.view.set_mesh(P, F, keep_view=not first, fcol=fcol, borders=borders)
        picks = self.picks.get(key[0], [])
        nf = sum(1 for q in picks if len(q) == 6)
        ns = len({q[7] for q in picks if len(q) == 8}) if picks else 0
        area = float(np.linalg.norm(tx.face_normals(P, F[sel], unit=False), axis=1).sum() / 2) if sel.any() else 0.0
        win.stats.setText("<b>Pick faces:</b> <i>Whole face</i> - click a face to make it rough (orange), click "
                          "again to remove it. <i>Paint / Erase</i> - brush any area (left button; right button "
                          "rotates). %d face%s picked, %d brush stroke%s, %.0f mm² textured. Click <i>Pick "
                          "faces</i> again to see the texture."
                          % (nf, "" if nf == 1 else "s", ns, "" if ns == 1 else "s", area))

    def _tool_changed(self):
        if self.prev_win is not None and self.pick_mode and self.pick_mesh is not None:
            import texture as tx
            self._show_picking(tx)

    def _after_pick_change(self):
        import texture as tx
        self._show_picking(tx)
        if self.on_change:
            self.on_change()

    def _picked(self, fi):
        """Whole-face tool: click = pick the face (or remove it again)."""
        import texture as tx
        import numpy as np
        if self.prev_win is not None and self.prev_win.tool() != "face":
            return
        key = self.pick_mesh[0]
        P, F, rid, sel, _ = self._pick_view(tx)
        r = int(rid[fi])
        cur = self.picks.setdefault(key[0], [])
        mine = [q for q in cur if len(q) == 6 and r in tx.picked_regions(P, F, rid, [q])]
        if mine:
            self.picks[key[0]] = [q for q in cur if q not in mine]
        elif sum(1 for q in cur if len(q) == 6) < MAX_PICKS:
            c = P[F[fi]].mean(0)
            nrm = np.cross(P[F[fi, 1]] - P[F[fi, 0]], P[F[fi, 2]] - P[F[fi, 0]])
            nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-300)
            cur.append([float(x) for x in c] + [float(x) for x in nrm])
        self._after_pick_change()

    def _painted(self, tool, radius, points):
        """Paint / Erase stroke: brush points (x, y, z, normal, +-radius, stroke number)."""
        import texture as tx
        import numpy as np
        key = self.pick_mesh[0]
        P, F, _, _, _ = self._pick_view(tx)
        cur = self.picks.setdefault(key[0], [])
        room = MAX_BRUSH - sum(1 for q in cur if len(q) == 8)
        if room <= 0 or not points:
            if self.prev_win is not None:
                self.prev_win.stats.setText("<b>Too many brush strokes</b> - Undo some, or pick whole faces.")
            return
        sid = 1 + max([int(q[7]) for q in cur if len(q) == 8] or [0])
        r = float(radius) if tool == "paint" else -float(radius)
        for fi, X in points[:room]:
            nrm = np.cross(P[F[fi, 1]] - P[F[fi, 0]], P[F[fi, 2]] - P[F[fi, 0]])
            nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-300)
            cur.append([float(x) for x in X] + [float(x) for x in nrm] + [r, float(sid)])
        self._after_pick_change()

    def _undo_pick(self):
        if self.pick_mesh is None:
            return
        path = self.pick_mesh[0][0]
        cur = self.picks.get(path, [])
        if not cur:
            return
        if len(cur[-1]) == 8:                       # a whole stroke
            sid = cur[-1][7]
            while cur and len(cur[-1]) == 8 and cur[-1][7] == sid:
                cur.pop()
        else:
            cur.pop()
        self._after_pick_change()

    def _clear_picks(self):
        if self.pick_mesh is None:
            return
        self.picks[self.pick_mesh[0][0]] = []
        self._after_pick_change()

    def _picks_for_worker(self, path):
        """Picks as the worker reads them: (x, y, z, nx, ny, nz[, r])."""
        return [q[:7] for q in self.picks.get(path, [])]

    def _sel_files(self, path):
        """Files for the worker: the pick mesh with the selection exactly as shown
        (npz) and the picks (json) - in the session folder. Returns (npz or
        None, json)."""
        import numpy as np
        import texture as tx
        tag = self._sel_tag(path) or "none"
        m = self.main
        js = os.path.join(m.session_dir, "picks_%s.json" % tag)
        if not os.path.isfile(js):
            with open(js, "w", encoding="ascii") as f:
                json.dump(self._picks_for_worker(path), f)
        pkey = self._pick_key(path)
        npz = os.path.join(m.session_dir, "picksel_%s_%d.npz" % (tag, abs(hash(pkey)) % 10 ** 9))
        if os.path.isfile(npz):
            return npz, js
        if not ((self.pick_mesh is not None and self.pick_mesh[0] == pkey) or self._load_pick_mesh(pkey)):
            return None, js
        P, F, rid, sel, _ = self._pick_view(tx)
        tmp = npz + ".~tmp.npz"
        np.savez(tmp, P=P, F=F, rid=rid, sel=sel)
        os.replace(tmp, npz)
        return npz, js

    def shutdown(self):
        if self.pick_proc is not None:
            self.pick_proc.kill()
            self.pick_proc.waitForFinished(3000)
        if self.prev_proc is not None:
            self.prev_proc.kill()
            self.prev_proc.waitForFinished(3000)
        if self.prev_win is not None:
            self.prev_win.close()

    # ---------------------------------------------------------------- run
    def estimate(self, path):
        tip = ("Time depends on the part's surface area and the pattern size. Use Preview to see the result "
               "and the number of STEP faces.")
        key = self._key(path)
        quick = key in self.work or (self.work_mesh and self.work_mesh[0] == key)
        if quick:
            return "< 1 min", "see preview", tip
        return ("~1-5 min" if self.cell_value() < 2 else "< 1 min",
                "fast (low-poly)" if self.pattern.currentData() == "pyramid-lowpoly" else "see preview",
                tip)

    def worker_args(self, in_path, out_path):
        v = self.values()
        key = self._key(in_path)
        v["cell"] = self.actual.get(key, v["cell"])
        args = [in_path, out_path, "--pattern", v["pattern"], "--cell", "%.4g" % v["cell"],
                "--size", "%.4g" % v["size"], "--height", "%.4g" % v["height"], "--minh", "0",
                "--jitter", "0", "--sharp", "0", "--octaves", "1", "--seed", "777",
                "--angle", "%.4g" % v["angle"], "--corner", "%.4g" % v["corner"],
                "--innerwall", "0", "--region", v["region"], "--mirrorx", "0", "--mirrory", "0",
                "--random", "%.3g" % v["random"],
                "--keepholes", "1" if v["holes"] else "0", "--edgemargin", "%.4g" % v["edges"],
                "--ram", str(int(max(1, min(8, system_ram_gb() * 0.6)))), "--verify", "1",
                "--stl", "1" if self.stl.isChecked() else "0"]
        if v["region"] == "picked":
            # picks go in a file (a command line is limited to ~32 000 characters)
            if self.picks.get(in_path):
                pm, js = self._sel_files(in_path)
                args += ["--picksfile", js]
                if pm:
                    args += ["--pickmesh", pm]
        npz = self.work.get(key)
        if npz and os.path.isfile(npz):
            args += ["--work", npz]
        else:
            args += self._auto_args(key[4] if key else v["pattern"] == "pyramid-lowpoly")
        return args

    @staticmethod
    def _auto_args(lowpoly):
        """Worker picks the final mesh step: finer if thin walls break the mesh,
        coarser if a pattern of small faces would make the STEP too heavy."""
        return ["--autothin", "1", "--autofaces", "0" if lowpoly else str(FACES_SLOW)]


class ComingSoon(Action):
    """Placeholder entry so the dropdown shows where future tools will go."""
    def __init__(self, title):
        self.title = title
        self.description = "Not available yet - planned for a future version."


ACTIONS = [
    ConvertStlToStep(),
    ConvertSurfaceStep(),
    ConvertCsgToStep(),
    SurfaceTexture(),
]


# ----------------------------------------------------------------------
# Drop zone
# ----------------------------------------------------------------------
class DropZone(QtWidgets.QFrame):
    """Click-to-browse area. Dragging files in is switched off on purpose:
    it did not work reliably on Windows - files are chosen with the app's own
    picker (which remembers nothing)."""
    clicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(False)
        self.setMinimumHeight(110)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.label = QtWidgets.QLabel(self)
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setWordWrap(True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.label)
        self.set_exts((".stl",))
        self._style(False)

    def set_exts(self, exts):
        self.exts = tuple(e.lower() for e in exts)
        names = ", ".join(e.upper().lstrip(".") for e in self.exts)
        self.label.setText("<span style='font-size:15pt'>Click here to add %s file(s)</span>" % names)

    def _style(self, active):
        self.setStyleSheet(
            "DropZone { border: 2px dashed %s; border-radius: 10px; background: %s; }"
            % (("#2a7de1", "#e8f1fc") if active else ("#9a9a9a", "palette(base)")))

    def enterEvent(self, event):
        self._style(True)

    def leaveEvent(self, event):
        self._style(False)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()


# ----------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------
class PathPicker(QtWidgets.QDialog):
    """Minimal file/folder chooser that remembers NOTHING.
    (Both the Windows dialog and Qt's QFileDialog store recent folders in the
    registry; this one keeps no history anywhere.)"""

    def __init__(self, parent, title, folders_only, exts=(), start=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 480)
        self.folders_only = folders_only
        self.exts = tuple(e.lower() for e in exts)
        lay = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        self.btn_up = QtWidgets.QPushButton("Move up")
        self.path_edit = QtWidgets.QLineEdit()
        self.path_edit.setPlaceholderText("Type or paste a folder path and press Enter")
        top.addWidget(self.btn_up)
        top.addWidget(self.path_edit, 1)
        lay.addLayout(top)

        body = QtWidgets.QHBoxLayout()
        self.places = QtWidgets.QListWidget()
        self.places.setMaximumWidth(170)
        home = os.path.expanduser("~")
        for name, p in [("Home", home), ("Desktop", os.path.join(home, "Desktop")),
                        ("Documents", os.path.join(home, "Documents")),
                        ("Downloads", os.path.join(home, "Downloads"))]:
            if os.path.isdir(p):
                it = QtWidgets.QListWidgetItem(name)
                it.setData(QtCore.Qt.UserRole, p)
                self.places.addItem(it)
        for d in QtCore.QDir.drives():
            it = QtWidgets.QListWidgetItem(d.absolutePath())
            it.setData(QtCore.Qt.UserRole, d.absolutePath())
            self.places.addItem(it)
        body.addWidget(self.places)

        self.model = QtWidgets.QFileSystemModel(self)
        self.model.setReadOnly(True)
        self.model.setRootPath("")
        flt = QtCore.QDir.AllDirs | QtCore.QDir.NoDotAndDotDot | QtCore.QDir.Drives
        if not folders_only:
            flt |= QtCore.QDir.Files
            self.model.setNameFilters(["*" + e for e in self.exts])
            self.model.setNameFilterDisables(False)
        self.model.setFilter(flt)
        self.view = QtWidgets.QTreeView()
        self.view.setModel(self.model)
        self.view.setRootIsDecorated(False)
        self.view.setItemsExpandable(False)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(0, QtCore.Qt.AscendingOrder)
        self.view.setColumnWidth(0, 320)
        self.view.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection if folders_only
                                   else QtWidgets.QAbstractItemView.ExtendedSelection)
        body.addWidget(self.view, 1)
        lay.addLayout(body, 1)

        hint = ("Open a folder, then click OK to choose it." if folders_only else
                "Select one or more %s files (Ctrl/Shift for several), then click OK."
                % "/".join(self.exts))
        lay.addWidget(QtWidgets.QLabel(hint))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                        | QtWidgets.QDialogButtonBox.Cancel)
        lay.addWidget(bb)

        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        self.btn_up.clicked.connect(self._up)
        self.path_edit.returnPressed.connect(lambda: self.go(self.path_edit.text()))
        self.places.itemClicked.connect(lambda it: self.go(it.data(QtCore.Qt.UserRole)))
        self.view.doubleClicked.connect(self._activated)
        self._result = []
        self.cur = ""
        self.go(start if os.path.isdir(start) else home)

    def go(self, path):
        path = os.path.normpath(os.path.abspath(str(path).strip().strip('"')))
        if not os.path.isdir(path):
            QtWidgets.QMessageBox.warning(self, APP_NAME, "Folder not found:\n%s" % path)
            return
        self.cur = path
        self.view.setRootIndex(self.model.index(path))
        self.path_edit.setText(path)

    def _up(self):
        parent = os.path.dirname(self.cur)
        if parent and parent != self.cur:
            self.go(parent)

    def _activated(self, idx):
        p = self.model.filePath(idx)
        if self.model.isDir(idx):
            self.go(p)
        elif not self.folders_only:
            self._result = [os.path.normpath(p)]
            self.accept()

    def _ok(self):
        if self.folders_only:
            sel = [i for i in self.view.selectionModel().selectedRows(0) if self.model.isDir(i)]
            self._result = [os.path.normpath(self.model.filePath(sel[0]))] if sel else [self.cur]
        else:
            self._result = [os.path.normpath(self.model.filePath(i))
                            for i in self.view.selectionModel().selectedRows(0)
                            if not self.model.isDir(i)
                            and self.model.filePath(i).lower().endswith(self.exts)]
            if not self._result:
                QtWidgets.QMessageBox.information(self, APP_NAME, "Select at least one file.")
                return
        self.accept()

    def selected(self):
        return self._result


class MainWindow(QtWidgets.QWidget):
    def __init__(self, session_dir):
        super().__init__()
        self.session_dir = session_dir
        # Any Qt component that uses default-format QSettings writes to an INI file
        # in the session folder (deleted on close) instead of the registry.
        # (QFileDialog ignores this - which is why PathPicker is used instead.)
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        for scope in (QtCore.QSettings.UserScope, QtCore.QSettings.SystemScope):
            QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, scope, session_dir)
        self.queue = []
        self.current = None
        self.proc = None
        self.cancelled = False
        self.stdout_buf = b""

        self.setWindowTitle("%s %s" % (APP_NAME, APP_VERSION))
        self.resize(780, 800)
        root = QtWidgets.QVBoxLayout(self)

        # --- Action dropdown + options
        act_box = QtWidgets.QGroupBox("Action")
        act_lay = QtWidgets.QVBoxLayout(act_box)
        self.action_combo = QtWidgets.QComboBox()
        for a in ACTIONS:
            self.action_combo.addItem(a.title)
        act_lay.addWidget(self.action_combo)
        self.action_desc = QtWidgets.QLabel()
        self.action_desc.setWordWrap(True)
        self.action_desc.setStyleSheet("color: gray")
        act_lay.addWidget(self.action_desc)
        self.options_stack = QtWidgets.QStackedWidget()
        for a in ACTIONS:
            self.options_stack.addWidget(a.build_options(self.options_stack))
            a.on_change = self.refresh_estimates
            a.main = self
        act_lay.addWidget(self.options_stack)
        root.addWidget(act_box)

        # --- Drop zone + file list
        self.drop = DropZone()
        root.addWidget(self.drop)
        self.file_list = QtWidgets.QTreeWidget()
        self.file_list.setHeaderLabels(["Input file", "Output name (double-click to rename)",
                                        "Est. time", "Opens in CAD", "Status"])
        self.file_list.headerItem().setToolTip(
            COL_EST, "Estimated conversion time (rough guide; updates with the settings)")
        self.file_list.headerItem().setToolTip(
            COL_CAD, "Estimated time to open the finished STEP in a CAD program.\nAfter "
            "converting: real face count, and the measured time when the CAD-kernel check ran.")
        self.file_list.setRootIsDecorated(False)
        self.file_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.file_list.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked
                                       | QtWidgets.QAbstractItemView.EditKeyPressed)
        hdr = self.file_list.header()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for c in (COL_EST, COL_CAD, COL_STATUS):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        self.file_list.setMinimumHeight(110)
        self.file_list.itemChanged.connect(self.on_item_changed)
        root.addWidget(self.file_list)
        fl_btns = QtWidgets.QHBoxLayout()
        self.btn_remove = QtWidgets.QPushButton("Remove selected")
        self.btn_clear = QtWidgets.QPushButton("Clear list")
        fl_btns.addStretch(1)
        fl_btns.addWidget(self.btn_remove)
        fl_btns.addWidget(self.btn_clear)
        root.addLayout(fl_btns)

        # --- Output folder
        out_box = QtWidgets.QGroupBox("Output folder")
        out_lay = QtWidgets.QHBoxLayout(out_box)
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("Same folder as each input file")
        self.btn_out = QtWidgets.QPushButton("Browse\u2026")
        out_lay.addWidget(self.out_edit, 1)
        out_lay.addWidget(self.btn_out)
        root.addWidget(out_box)

        # --- Run / cancel
        run_lay = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("Convert")
        self.btn_run.setMinimumHeight(36)
        f = self.btn_run.font()
        f.setBold(True)
        self.btn_run.setFont(f)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.setMinimumHeight(36)
        self.btn_cancel.setEnabled(False)
        run_lay.addWidget(self.btn_run, 3)
        run_lay.addWidget(self.btn_cancel, 1)
        root.addLayout(run_lay)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        root.addWidget(self.progress)
        self.stage_label = QtWidgets.QLabel("")
        self.stage_label.setStyleSheet("color: gray")
        root.addWidget(self.stage_label)

        # --- Log
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        root.addWidget(self.log_view, 1)
        about = QtWidgets.QLabel("%s %s  |  %s  |  offline, nothing is sent anywhere"
                                 % (APP_NAME, APP_VERSION, APP_CREDIT))
        about.setStyleSheet("color: gray; font-size: 8pt")
        about.setAlignment(QtCore.Qt.AlignRight)
        root.addWidget(about)

        # --- Signals
        self.action_combo.currentIndexChanged.connect(self.on_action_changed)
        self.drop.clicked.connect(self.browse_files)
        self.btn_out.clicked.connect(self.browse_out)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.file_list.clear)
        self.btn_run.clicked.connect(self.start)
        self.btn_cancel.clicked.connect(self.cancel)
        self.on_action_changed(0)
        self.setAcceptDrops(False)                  # no drag & drop anywhere (text boxes included)
        for wdg in self.findChildren(QtWidgets.QWidget):
            wdg.setAcceptDrops(False)

        if not os.path.isfile(WORKER_PYTHON):
            self.log("ERROR: runtime not found (%s). The app folder is incomplete." % WORKER_PYTHON)
            self.btn_run.setEnabled(False)

    # ---------------- helpers
    @property
    def action(self):
        return ACTIONS[self.action_combo.currentIndex()]

    def log(self, msg):
        self.log_view.appendPlainText(msg)

    def on_action_changed(self, idx):
        a = ACTIONS[idx]
        self.options_stack.setCurrentIndex(idx)
        self.action_desc.setText(a.description)
        self.drop.set_exts(a.input_exts)
        self.btn_run.setText(a.button_text)
        self.btn_run.setEnabled(bool(a.worker_script) and os.path.isfile(WORKER_PYTHON)
                                and self.proc is None)
        self.refresh_estimates()

    def refresh_estimates(self):
        if not hasattr(self, "file_list") or self.proc is not None:
            return
        a = self.action
        for i in range(self.file_list.topLevelItemCount()):
            it = self.file_list.topLevelItem(i)
            p = it.data(0, QtCore.Qt.UserRole)
            if not p.lower().endswith(a.input_exts):
                conv, cad, tip = "-", "-", "Not an input for this action"
            else:
                conv, cad, tip = a.estimate(p)
            self.file_list.blockSignals(True)
            it.setText(COL_EST, conv)
            it.setText(COL_CAD, cad)
            it.setToolTip(COL_EST, tip)
            it.setToolTip(COL_CAD, tip)
            self.file_list.blockSignals(False)

    def browse_files(self):
        if self.proc is not None:
            return
        start = self.out_edit.text().strip() or os.path.expanduser("~")
        dlg = PathPicker(self, "Choose input file(s)", folders_only=False,
                         exts=self.action.input_exts, start=start)
        if dlg.exec():
            self.add_files(dlg.selected())

    def browse_out(self):
        start = self.out_edit.text().strip() or os.path.expanduser("~")
        dlg = PathPicker(self, "Choose output folder", folders_only=True, start=start)
        if dlg.exec():
            self.out_edit.setText(dlg.selected()[0])

    def add_files(self, paths):
        if self.proc is not None:
            return
        existing = {self.file_list.topLevelItem(i).data(0, QtCore.Qt.UserRole)
                    for i in range(self.file_list.topLevelItemCount())}
        for p in paths:
            p = os.path.normpath(os.path.abspath(p))
            if p in existing or not os.path.isfile(p):
                continue
            stem = os.path.splitext(self.action.output_name(p))[0]
            it = QtWidgets.QTreeWidgetItem([os.path.basename(p), stem, "", "", "waiting"])
            it.setToolTip(0, p)
            it.setToolTip(1, "Double-click to rename. '%s' is added automatically."
                          % (self.action.output_ext or ""))
            it.setData(0, QtCore.Qt.UserRole, p)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsEditable)
            self.file_list.addTopLevelItem(it)
            existing.add(p)
        self.refresh_estimates()

    def on_item_changed(self, it, col):
        """Sanitise a renamed output (column 1)."""
        if col != 1:
            return
        p = it.data(0, QtCore.Qt.UserRole)
        clean = os.path.splitext(self.action.output_name(p, it.text(1)))[0]
        if clean != it.text(1):
            self.file_list.blockSignals(True)
            it.setText(1, clean)
            self.file_list.blockSignals(False)

    def remove_selected(self):
        if self.proc is not None:
            return
        for it in self.file_list.selectedItems():
            self.file_list.takeTopLevelItem(self.file_list.indexOfTopLevelItem(it))

    def set_busy(self, busy):
        for w in (self.action_combo, self.options_stack, self.drop, self.btn_remove,
                  self.btn_clear, self.out_edit, self.btn_out, self.btn_run):
            w.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        self.file_list.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers if busy else
            QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        if not busy:
            self.stage_label.setText("")
            self.on_action_changed(self.action_combo.currentIndex())

    # ---------------- run
    def start(self):
        a = self.action
        if not a.worker_script:
            return
        n = self.file_list.topLevelItemCount()
        if n == 0:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Add some files first (click the dashed box).")
            return
        out_dir = self.out_edit.text().strip()
        if out_dir:
            out_dir = os.path.abspath(out_dir)
            if not os.path.isdir(out_dir):
                r = QtWidgets.QMessageBox.question(
                    self, APP_NAME, "Output folder does not exist:\n%s\n\nCreate it?" % out_dir)
                if r != QtWidgets.QMessageBox.Yes:
                    return
                try:
                    os.makedirs(out_dir, exist_ok=True)
                except OSError as e:
                    QtWidgets.QMessageBox.warning(self, APP_NAME, "Cannot create folder:\n%s" % e)
                    return

        self.queue = []
        overwrite_all = None
        planned = set()
        for i in range(n):
            it = self.file_list.topLevelItem(i)
            in_path = it.data(0, QtCore.Qt.UserRole)
            if not in_path.lower().endswith(a.input_exts):
                it.setText(COL_STATUS, "skipped (wrong file type for this action)")
                continue
            target_dir = out_dir or os.path.dirname(in_path)
            out_path = os.path.join(target_dir, a.output_name(in_path, it.text(1)))
            key = os.path.normcase(os.path.abspath(out_path))
            if key in planned:
                QtWidgets.QMessageBox.warning(
                    self, APP_NAME, "Two files would be saved under the same name:\n%s\n\n"
                    "Rename one of them (double-click its output name)." % out_path)
                for j in range(n):
                    self.file_list.topLevelItem(j).setText(COL_STATUS, "waiting")
                return
            planned.add(key)
            if os.path.exists(out_path):
                if overwrite_all is None:
                    box = QtWidgets.QMessageBox(self)
                    box.setWindowTitle(APP_NAME)
                    box.setIcon(QtWidgets.QMessageBox.Question)
                    box.setText("Output file already exists:\n%s" % out_path)
                    b_over = box.addButton("Overwrite", QtWidgets.QMessageBox.AcceptRole)
                    b_over_all = box.addButton("Overwrite all", QtWidgets.QMessageBox.AcceptRole)
                    b_skip = box.addButton("Skip", QtWidgets.QMessageBox.RejectRole)
                    b_skip_all = box.addButton("Skip all", QtWidgets.QMessageBox.RejectRole)
                    box.exec()
                    c = box.clickedButton()
                    if c is b_over_all:
                        overwrite_all = True
                    elif c is b_skip_all:
                        overwrite_all = False
                    do_it = c in (b_over, b_over_all)
                else:
                    do_it = overwrite_all
                if not do_it:
                    it.setText(COL_STATUS, "skipped")
                    continue
            it.setText(COL_STATUS, "queued")
            self.queue.append((it, in_path, out_path))

        if not self.queue:
            return
        self.cancelled = False
        self.set_busy(True)
        self.next_job()

    def next_job(self):
        if not self.queue or self.cancelled:
            self.current = None
            self.set_busy(False)
            self.log("=== finished ===" if not self.cancelled else "=== cancelled ===")
            return
        it, in_path, out_path = self.queue.pop(0)
        self.current = (it, in_path, out_path, False)
        it.setText(COL_STATUS, "working\u2026")
        self.job_timer = QtCore.QElapsedTimer()
        self.job_timer.start()
        self.log("")
        self.log(">>> %s   [%s %s]" % (in_path, APP_NAME, APP_VERSION))
        self.log("    -> %s" % out_path)

        script = os.path.join(APP_DIR, self.action.worker_script)
        self.stdout_buf = b""
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessEnvironment(worker_environment(self.session_dir))
        self.proc.setWorkingDirectory(self.session_dir)
        self.proc.setProgram(WORKER_PYTHON)
        self.proc.setArguments(["-I", "-B", "-X", "utf8", script]
                               + self.action.worker_args(in_path, out_path))
        self.proc.readyReadStandardOutput.connect(self.on_stdout)
        self.proc.readyReadStandardError.connect(self.on_stderr)
        self.proc.finished.connect(self.on_finished)
        self.proc.errorOccurred.connect(self.on_proc_error)
        self.proc.start()
        self.proc_pid = self.proc.processId()

    def _remove_partial(self, out_path):
        """A killed/crashed worker may leave its temporary file - remove it."""
        pid = getattr(self, "proc_pid", 0)
        if pid:
            p = os.path.join(os.path.dirname(out_path), ".~stl2step_%d.step" % pid)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass

    def on_stdout(self):
        self.stdout_buf += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.stdout_buf:
            line, self.stdout_buf = self.stdout_buf.split(b"\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue    # FreeCAD's own console chatter - ignore
            mtype = msg.get("type")
            if mtype == "log":
                self.log("    " + str(msg.get("msg", "")))
            elif mtype == "result" and self.current:
                try:
                    faces = int(msg.get("faces") or 0)
                    cs = msg.get("cad_seconds")
                    it = self.current[0]
                    if cs is not None:
                        txt = "%.0f s measured (%s faces)" % (float(cs), _kfmt(faces)) \
                            if float(cs) >= 1 else "< 1 s measured (%s faces)" % _kfmt(faces)
                    else:
                        txt = "%s (%s faces)" % (fmt_time(cad_open_seconds(faces)), _kfmt(faces))
                    it.setText(COL_CAD, txt)
                except (TypeError, ValueError):
                    pass
            elif mtype == "stage" and self.current:
                stage = str(msg.get("msg", ""))[:200]
                self.stage_label.setText(stage)
                self.current[0].setText(COL_STATUS, stage if len(stage) <= 40 else stage[:39] + "\u2026")
            elif mtype == "done" and self.current:
                it, i, o, _ = self.current
                ok = bool(msg.get("ok"))
                self.current = (it, i, o, True)
                secs = self.job_timer.elapsed() / 1000.0
                it.setText(COL_EST, "took %s" % ("%.0f s" % secs if secs < 120 else "%.1f min" % (secs / 60)))
                text = str(msg.get("msg", ""))
                if ok and msg.get("kind") == "clean":
                    it.setText(COL_STATUS, "\u2714 clean solid")
                    it.setForeground(COL_STATUS, QtGui.QBrush(QtGui.QColor("#1b7f2a")))
                elif ok:
                    it.setText(COL_STATUS, "\u26a0 solid, see notes")
                    it.setForeground(COL_STATUS, QtGui.QBrush(QtGui.QColor("#b36b00")))
                else:
                    it.setText(COL_STATUS, "\u2716 failed")
                    it.setForeground(COL_STATUS, QtGui.QBrush(QtGui.QColor("#c0392b")))
                self.log(("    OK: " if ok else "    FAILED: ") + text)
                for issue in msg.get("issues") or []:
                    self.log("    NOTE: " + str(issue))

    def on_stderr(self):
        # FreeCAD writes noise to stderr; only show lines that look like errors
        data = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
        for line in data.splitlines():
            if "Error" in line or "Traceback" in line or "Exception" in line:
                self.log("    [kernel] " + line.strip())

    def on_proc_error(self, err):
        if err == QtCore.QProcess.FailedToStart:
            self.log("    FAILED: could not start the worker process.")

    def on_finished(self, code, status):
        self.on_stdout()
        if self.current:
            it, _, out_path, reported = self.current
            self._remove_partial(out_path)
            if not reported:
                if self.cancelled:
                    it.setText(COL_STATUS, "cancelled")
                else:
                    it.setText(COL_STATUS, "\u2716 crashed")
                    it.setForeground(COL_STATUS, QtGui.QBrush(QtGui.QColor("#c0392b")))
                    self.log("    FAILED: worker stopped unexpectedly (exit code %s) - "
                             "possibly out of memory." % code)
        self.proc.deleteLater()
        self.proc = None
        self.next_job()

    def cancel(self):
        self.cancelled = True
        for it, _, _ in self.queue:
            it.setText(COL_STATUS, "cancelled")
        self.queue = []
        if self.proc is not None:
            self.log("    cancelling\u2026")
            self.proc.kill()

    def closeEvent(self, event):
        if self.proc is not None:
            r = QtWidgets.QMessageBox.question(
                self, APP_NAME, "A conversion is running. Stop it and quit?")
            if r != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self.cancel()
            self.proc.waitForFinished(5000)
        for a in ACTIONS:
            if hasattr(a, "shutdown"):
                a.shutdown()
        event.accept()


def main():
    # Keep Qt from writing anything to the user profile.
    QtCore.QCoreApplication.setOrganizationName("")
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    session_dir, lock = make_session_dir()
    try:
        w = MainWindow(session_dir)

        def show_error(t, v, tb):
            # no console (pythonw): an error inside a button / mouse handler would
            # vanish silently - show it in the log and the preview instead (nothing
            # is written to disk)
            import html
            import traceback
            text = "".join(traceback.format_exception(t, v, tb))
            try:
                w.log("INTERNAL ERROR (please report):\n" + text)
                for a in ACTIONS:
                    pw = getattr(a, "prev_win", None)
                    if pw is not None and pw.isVisible():
                        pw.stats.setText("<span style='color:#c0392b'><b>Internal error:</b> %s - see the log "
                                         "in the main window</span>" % html.escape(str(v)[:200]))
            except Exception:
                pass
        sys.excepthook = show_error
        w.show()
        rc = app.exec()
    finally:
        remove_session_dir(session_dir, lock)
    sys.exit(rc)


if __name__ == "__main__":
    main()
