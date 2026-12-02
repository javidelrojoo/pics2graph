"""
gui
===

Graphical interface for pics2graph, built on napari.

    python gui.py                    # empty viewer
    python gui.py path/to/image.tif  # open a micrograph directly

The panel on the right has one tab per step. The method is chosen first, in
the Image tab, and only the steps of that method are shown, in order:

    Wire tracing (default)          Skeleton
    1. Image                        1. Image
    2. Electrodes (optional)        2. Binarize
    3. Trace wires                  3. Electrodes (optional)
    4. Results                      4. Skeleton
                                    5. Results

    Image       - choose the method; open a micrograph (or, for the skeleton
                  method, a binary image) or stitch tiles with Fiji; scale.
    Binarize    - adaptive binarization with live preview. The result is an
                  editable layer: paint to add wire pixels, erase to remove.
    Electrodes  - paint, load or detect the Vin / Vout electrode masks.
    Trace wires - wire-tracing parameters, areas to ignore, trace.
    Skeleton    - cleaning before skeletonizing, extract the graph.
    Results     - summary, histogram of the wire lengths, view the graph over
                  the image, delete wires by hand, export.

Every layer can be toggled, zoomed and edited with napari's own tools; the
panel only adds the pipeline steps on top.

Startup: only Qt is imported at first, so a loading window appears right away;
napari and the image-analysis libraries (which can take tens of seconds the
first time after installing or rebooting) are loaded afterwards, reporting each
step both in that window and in the terminal.
"""

import importlib.util
import os
import sys
import time

# Prefer Qt6 (PyQt6 / PySide6) when installed, even if PyQt5 is also present:
# qtpy would pick PyQt5 first, and napari's PyQt5 support is deprecated.
# Set the QT_API environment variable to override this choice.
if "QT_API" not in os.environ:
    for _api, _module in (("pyqt6", "PyQt6"), ("pyside6", "PySide6")):
        if importlib.util.find_spec(_module) is not None:
            os.environ["QT_API"] = _api
            break

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor, QFont, QPainter, QPixmap
from qtpy.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QProgressBar, QSpinBox, QSplashScreen, QTabWidget, QVBoxLayout, QWidget,
)

_T0 = time.time()
_LOADED = False


def _load_modules(report=print):
    """
    Import the heavy dependencies (napari, OpenCV, scikit-image, skan,
    matplotlib) into this module's namespace, calling ``report(msg)`` before
    each step so the user can see that the program is loading, not frozen.
    """
    global _LOADED, cv2, np, napari, thread_worker, show_error, show_info, show_warning
    global pre, st, er, SkeletonAnalysis, WireAnalysis
    global get_line_graph_positions, get_node_positions
    global plot_line_graph_on_image, plot_network_on_image, plot_wires_on_image
    global plot_wire_length_histogram
    if _LOADED:
        return

    report("Loading napari (the slowest step, especially the first time)...")
    import napari
    from napari.qt.threading import thread_worker
    from napari.utils.notifications import show_error, show_info, show_warning

    report("Loading OpenCV and NumPy...")
    import cv2
    import numpy as np

    report("Loading scikit-image and skan...")
    import preprocessing as pre
    from SkeletonAnalysis import SkeletonAnalysis
    from WireTracing import WireAnalysis

    report("Loading matplotlib and the stitching module...")
    import matplotlib
    matplotlib.use("Agg")       # figures are only saved to disk, never shown
    import stitching as st
    import electrode_registration as er
    from visualization import (get_line_graph_positions, get_node_positions,
                               plot_line_graph_on_image, plot_network_on_image,
                               plot_wire_length_histogram, plot_wires_on_image)
    _LOADED = True

# Layer names
RAW = "micrograph"
BINARY = "binary"
ELECTRODES = "electrodes"
PHOTO = "electrode photo (aligned)"
SKELETON = "skeleton"
WIRES = "wires"
DANGLING = "wires left out (dead ends)"
EXCLUDE = "areas to ignore"
EXCLUDE_SHAPES = "rectangles to ignore"
SCALE_IMG = "scale-bar picture"
SCALE_LINE = "scale bar"
EDGES = "graph edges"
NODES = "graph nodes"


def _hms(seconds):
    """A duration as '45 s', '16 min 33 s' or '1 h 05 min 12 s'."""
    t = int(round(max(seconds, 0)))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min {s:02d} s"
    if m:
        return f"{m} min {s:02d} s"
    return f"{s} s"


RECENT_WINDOW = 60.0        # s of the current stage used for its recent pace


def _stage_end(stage):
    """Overall fraction at which a WireAnalysis stage ends (1.0 if unknown)."""
    wt = sys.modules.get("WireTracing")
    stages = getattr(getattr(wt, "WireAnalysis", None), "STAGES", None) or []
    end = 0.0
    for name, w in stages:
        end += w
        if name == stage:
            return min(end, 1.0)
    return 1.0


def _time_left(frac, elapsed, stage, recent, now):
    """
    Seconds left of a job at overall fraction ``frac`` after ``elapsed`` s,
    or None while there is too little to go on. The rest of the current
    stage goes at its pace over the last minute (``recent`` = [(time,
    fraction)] of this stage), which follows a stage that speeds up or slows
    down; the later stages at the average pace of the whole job so far.
    """
    if frac <= 0.05 or elapsed <= 0:
        return None
    avg_rate = frac / elapsed
    end = max(_stage_end(stage), frac)
    rate = avg_rate
    if len(recent) >= 2:
        (t0, f0), (t1, f1) = recent[0], recent[-1]
        if t1 - t0 >= 10.0 and f1 > f0:
            # bounded, so a pause in the reports does not blow up the estimate
            rate = min(max((f1 - f0) / (t1 - t0), avg_rate / 3), 3 * avg_rate)
    # the reported time of the last update is a bit old: count that too
    left = (end - frac) / rate + (1.0 - end) / avg_rate
    if recent:
        left -= min(now - recent[-1][0], left)
    return max(left, 0.0)


VIN, VOUT = 1, 2            # label values in the electrodes layer

# Binarization presets: (block size, C, intensity threshold, opening radius,
# closing radius, min object size). The SEM values were tuned on Zeiss SEM
# tiles of AgNW networks (8192 x 6144 px, wires 4-6 px wide at full
# resolution), choosing the settings whose graph best matched the graph of a
# reference segmentation at the same resolution, in both dark and bright
# regions. Treat them as starting points and check the result visually.
PRESETS = {
    "Optical dark-field (default)": (151, 15, 55, 1, 0, 0),
    # Dense dark-field networks with 1-2 px wide wires (e.g. JTA_Ag_I1): a small
    # window and negative C separate the wires from the halo around them.
    "Optical dark-field, dense / thin wires": (31, -8, 0, 0, 1, 10),
    "SEM, tiles downsampled 4x": (21, -11, 0, 0, 1, 10),
    "SEM, tiles downsampled 2x": (61, -23, 0, 0, 2, 10),
}

IMAGE_FILTER = "Images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.JPG *.TIF);;All files (*)"


# =============================================================================
#  I/O helpers (work with non-ASCII paths on Windows, unlike cv2.imread)
# =============================================================================
def imread(path, flags=-1):          # -1 == cv2.IMREAD_UNCHANGED
    # also merges the channels of an ImageJ/Fiji composite TIFF into color
    return er.imread(path, flags)


def imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".tif"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Could not write {path}")
    buf.tofile(path)


def to_rgb(img):
    """OpenCV image (gray / BGR / BGRA) -> gray or RGB for display."""
    if img.ndim == 3:
        img = img[..., :3][..., ::-1]
    return np.ascontiguousarray(img)


def to_gray_uint8(img):
    """Gray or RGB image of any dtype -> uint8 grayscale."""
    if img.ndim == 3:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def _label_colormap(colors):
    """Colormap for a labels layer, compatible with old and new napari."""
    try:
        from napari.utils.colormaps import DirectLabelColormap
        return DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", **colors})
    except ImportError:
        return None


# =============================================================================
#  Small widget helpers
# =============================================================================
def _spin(lo, hi, value, step=1):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def _dspin(lo, hi, value, step=0.05, decimals=2):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def _combo(items, current=None):
    w = QComboBox()
    w.addItems(list(items))
    # let the panel shrink instead of growing to the longest item
    w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(8)
    if current is not None:
        w.setCurrentText(current)
    return w


def _hbox(*widgets):
    """Widgets side by side, in a QWidget that fits in a form row."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    return w


def _scrollable(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


# =============================================================================
#  Main panel
# =============================================================================
class Pics2GraphWidget(QWidget):
    # Steps (tabs) of each method, in the order to follow
    STEPS = {
        0: ("image", "electrodes", "trace", "results"),                # wire tracing
        1: ("image", "binarize", "electrodes", "skeleton", "results"),  # skeleton
    }
    TAB_TITLES = {"image": "Image", "binarize": "Binarize", "electrodes": "Electrodes",
                  "trace": "Trace wires", "skeleton": "Skeleton", "results": "Results"}

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.raw_path = None        # path of the micrograph, if any
        self.raw_gray = None        # uint8 grayscale copy used for binarization
        self.SA = None              # last SkeletonAnalysis / WireAnalysis
        self._workers = []          # keep references to running threads

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(300)
        self._preview_timer.timeout.connect(self.binarize)

        # One page per step; only those of the chosen method are shown as tabs
        self._next_buttons = {}
        self._extract_slots = {}
        self._build_extract_box()
        self._pages = {
            "image": _scrollable(self._build_image_tab()),
            "binarize": _scrollable(self._build_binarize_tab()),
            "electrodes": _scrollable(self._build_electrodes_tab()),
            "trace": _scrollable(self._build_trace_tab()),
            "skeleton": _scrollable(self._build_skeleton_tab()),
            "results": _scrollable(self._build_results_tab()),
        }
        self.tabs = QTabWidget()
        self.g_method.currentIndexChanged.connect(self._update_method)
        self._update_method()

        self.status = QLabel("Choose the method, then open a micrograph or stitch a folder of tiles.")
        self.status.setWordWrap(True)
        # Progress of long tasks that report it (wire tracing)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        self._progress_state = None
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(200)
        self._progress_timer.timeout.connect(self._show_progress)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(self.status)
        layout.addWidget(self.progress_bar)
        self.setMinimumWidth(400)

    # -------------------------------------------------------------------------
    #  Generic helpers
    # -------------------------------------------------------------------------
    def _say(self, msg, level="info"):
        self.status.setText(msg)
        {"info": show_info, "warning": show_warning, "error": show_error}[level](msg)

    def _layer(self, name):
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def _remove(self, *names):
        for n in names:
            if n in self.viewer.layers:
                self.viewer.layers.remove(n)

    def _shape(self):
        """(H, W) of the current image (binary or micrograph)."""
        for name in (BINARY, RAW):
            layer = self._layer(name)
            if layer is not None:
                return layer.data.shape[:2]
        return None

    def _show_progress(self):
        st = self._progress_state
        if not st or "frac" not in st:
            return
        frac, stage, detail = st["frac"], st["stage"], st["detail"]
        now = time.time()
        el = now - st["t0"]
        txt = f"{stage}: {detail}" if detail else stage
        left = _time_left(frac, el, stage, list(st["recent"]), now)
        if left is not None:
            txt += f"  ({_hms(el)}, about {_hms(left)} left)"
        else:
            txt += f"  ({_hms(el)})"
        self.status.setText(txt)
        self.progress_bar.setValue(int(round(1000 * frac)))
        self.progress_bar.setFormat(f"{100 * frac:.0f} %  {stage}")

    def _progress_callback(self):
        """
        A thread-safe progress(stage, fraction, detail) for a background job:
        it only stores the latest values, and a timer shows them in the GUI.
        It also keeps the (time, fraction) of the last minute of the current
        stage, to estimate the time left from its recent pace.
        """
        from collections import deque
        state = {"t0": time.time(), "recent": deque()}
        self._progress_state = state

        def cb(stage, frac, detail=""):
            now = time.time()
            recent = state["recent"]
            if stage != state.get("stage"):
                recent.clear()
            recent.append((now, frac))
            while len(recent) > 2 and now - recent[0][0] > RECENT_WINDOW:
                recent.popleft()
            state.update(stage=stage, frac=frac, detail=detail)
        return cb

    def _run(self, fn, on_done, button, busy_msg, progress=False):
        """
        Run ``fn`` in a background thread, then ``on_done(result)`` in the GUI.
        With ``progress`` a progress bar shows what the job reports through
        the callback from ``_progress_callback``.
        """
        # ignore_errors: errors are shown by _errored below instead of being
        # re-raised in the GUI thread (which would close the whole program)
        worker = thread_worker(fn, ignore_errors=True)()
        button.setEnabled(False)
        self.status.setText(busy_msg)

        def _errored(e):
            self._say(f"{type(e).__name__}: {e}", "error")

        if progress:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("starting...")
            self.progress_bar.show()
            self._progress_timer.start()

        def _finished():
            if progress:
                self._progress_timer.stop()
                self.progress_bar.hide()
                self._progress_state = None
            button.setEnabled(True)
            if worker in self._workers:
                self._workers.remove(worker)

        worker.returned.connect(on_done)
        worker.errored.connect(_errored)
        worker.finished.connect(_finished)
        self._workers.append(worker)
        worker.start()
        return worker

    def _path_row(self, kind="open", file_filter=IMAGE_FILTER, placeholder=""):
        """A line edit with a '...' browse button. ``kind``: open, save or dir."""
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setMinimumWidth(60)
        btn = QPushButton("...")
        btn.setFixedWidth(30)

        def browse():
            start = edit.text() or os.getcwd()
            if kind == "dir":
                path = QFileDialog.getExistingDirectory(self, "Choose folder", start)
            elif kind == "save":
                path, _ = QFileDialog.getSaveFileName(self, "Save as", start, file_filter)
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Open", start, file_filter)
            if path:
                edit.setText(path)

        btn.clicked.connect(browse)
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(edit)
        lay.addWidget(btn)
        return row, edit

    # -------------------------------------------------------------------------
    #  Image / stitching
    # -------------------------------------------------------------------------
    def _build_image_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        box = QGroupBox("Method")
        v = QVBoxLayout(box)
        self.g_method = _combo(["Trace wires on the micrograph (node = whole wire)",
                                "Skeleton of the binary image (node = wire segment)"])
        self.g_method.setToolTip(
            "Trace wires: follows each wire on the grayscale micrograph, without binarizing\n"
            "or skeletonizing it; wires keep their identity through crossings, so each node\n"
            "of the graph is a whole wire.\n"
            "Skeleton: the original pipeline (binary image -> skeleton -> graph).\n"
            "The tabs below show the steps of the chosen method.")
        self.method_help = QLabel()
        self.method_help.setWordWrap(True)
        v.addWidget(self.g_method)
        v.addWidget(self.method_help)
        lay.addWidget(box)

        box = QGroupBox("Open")
        b = QVBoxLayout(box)
        btn_raw = QPushButton("Open micrograph...")
        btn_raw.clicked.connect(self._ask_open_raw)
        self.btn_open_bin = QPushButton("Open binary image (skip binarization)...")
        self.btn_open_bin.clicked.connect(self._ask_open_binary)
        b.addWidget(btn_raw)
        b.addWidget(self.btn_open_bin)
        lay.addWidget(box)

        box = QGroupBox("Scale")
        f = QFormLayout(box)
        self.sc_pixel = _dspin(0, 100000, 0, 0.01, 4)
        self.sc_pixel.setSpecialValueText("not set")
        self.sc_pixel.setSuffix(" \u00b5m/px")
        self.sc_pixel.setToolTip(
            "Micrometers per pixel of the micrograph. With it the lengths and widths of the\n"
            "wires are also given in \u00b5m. Read from the TIFF when it has a calibration\n"
            "(ImageJ / Fiji 'Set Scale'); otherwise type it or take it from a picture with\n"
            "the microscope's scale bar.")
        self.sc_pixel.valueChanged.connect(lambda _: self._scale_changed())
        self.sc_bar_um = _dspin(0, 10 ** 6, 100, 10, 2)
        self.sc_bar_um.setSuffix(" \u00b5m")
        self.sc_bar_um.setToolTip("Length written on the scale bar.")
        self.sc_bar_um.valueChanged.connect(lambda _: self.use_scale_line(quiet=True))
        self.sc_downsample = _spin(1, 32, 1)
        self.sc_downsample.setToolTip(
            "If the micrograph is a mosaic of tiles reduced by this factor before stitching,\n"
            "its pixels are this many times larger than those of the scale-bar picture.")
        self.sc_downsample.valueChanged.connect(lambda _: self.use_scale_line(quiet=True))
        btn_sc = QPushButton("Picture with scale bar...")
        btn_sc.setToolTip(
            "Open a picture taken with the same camera and objective that has the microscope's\n"
            "overlay (e.g. a single frame saved with the scale bar). The bar is found by itself\n"
            "and marked with a line; type the length written on it. If the line is wrong, draw\n"
            "a new one along the bar and press 'Use drawn line'.")
        btn_sc.clicked.connect(self._ask_scale_picture)
        btn_line = QPushButton("Use drawn line")
        btn_line.clicked.connect(lambda: self.use_scale_line())
        f.addRow("Pixel size", self.sc_pixel)
        f.addRow(_hbox(btn_sc, btn_line))
        f.addRow("Bar length", self.sc_bar_um)
        f.addRow("Mosaic downsample", self.sc_downsample)
        lay.addWidget(box)

        box = QGroupBox("Stitch tiles with Fiji")
        f = QFormLayout(box)
        row, self.st_tiles = self._path_row("dir", placeholder="folder with the tiles")
        f.addRow("Tiles folder", row)
        self.st_pattern = QLineEdit("*")
        f.addRow("File pattern", self.st_pattern)
        self.st_mode = _combo(["unknown", "grid", "positions"])
        self.st_mode.setToolTip("unknown: the plugin finds the arrangement by itself\n"
                                "grid: regular grid acquisition\n"
                                "positions: approximate positions from a TileConfiguration file")
        f.addRow("Mode", self.st_mode)

        self.st_grid_box = QGroupBox("Grid")
        g = QFormLayout(self.st_grid_box)
        self.st_grid_type = _combo(st.GRID_TYPES, "snake-by-rows")
        self.st_order = _combo(st.ROW_ORDERS)
        self.st_grid_type.currentTextChanged.connect(self._update_orders)
        self.st_cols = _spin(1, 1000, 2)
        self.st_rows = _spin(1, 1000, 2)
        self.st_overlap = _dspin(0, 99, 20, 1, 1)
        self.st_file_names = QLineEdit()
        self.st_file_names.setPlaceholderText("e.g. Image_{iiiii}.tif")
        self.st_first = _spin(0, 10 ** 9, 1)
        g.addRow("Type", self.st_grid_type)
        g.addRow("Order", self.st_order)
        g.addRow("Columns", self.st_cols)
        g.addRow("Rows", self.st_rows)
        g.addRow("Overlap (%)", self.st_overlap)
        g.addRow("File names", self.st_file_names)
        g.addRow("First index", self.st_first)
        f.addRow(self.st_grid_box)

        self.st_layout_box = QGroupBox("Positions")
        p = QFormLayout(self.st_layout_box)
        row, self.st_layout = self._path_row(
            "open", "Text files (*.txt);;All files (*)",
            placeholder="default: <tiles>/TileConfiguration.txt")
        p.addRow("Layout file", row)
        f.addRow(self.st_layout_box)

        self.st_fusion = _combo(st.FUSION_METHODS, "Linear Blending")
        self.st_regression = _dspin(0, 1, 0.30)
        self.st_maxavg = _dspin(0, 100, 2.50)
        self.st_absolute = _dspin(0, 100, 3.50)
        self.st_compute_overlap = QCheckBox("Compute overlap")
        self.st_compute_overlap.setChecked(True)
        self.st_subpixel = QCheckBox("Subpixel accuracy")
        self.st_subpixel.setChecked(True)
        self.st_computation = _combo(("auto",) + tuple(st.COMPUTATION), "auto")
        self.st_computation.setToolTip("auto: low-memory mode when the tiles add up to more than 2 GB")
        self.st_extra = QLineEdit()
        self.st_extra.setPlaceholderText("extra plugin options (verbatim)")
        f.addRow("Fusion", self.st_fusion)
        f.addRow("Regression threshold", self.st_regression)
        f.addRow("Max/avg displacement", self.st_maxavg)
        f.addRow("Absolute displacement", self.st_absolute)
        f.addRow(self.st_compute_overlap)
        f.addRow(self.st_subpixel)
        f.addRow("Optimize for", self.st_computation)
        self.st_downsample = _spin(1, 32, 1)
        self.st_downsample.setToolTip(
            "Reduce each tile by this factor before stitching (n x n pixels are averaged).\n"
            "Needed for large sets: ImageJ cannot hold a mosaic over ~2150 Mpx.")
        f.addRow("Downsample tiles", self.st_downsample)
        self.st_gray = QCheckBox("Convert tiles to 8-bit gray")
        self.st_gray.setToolTip("3x less memory for color tiles, 2x for 16-bit (e.g. SEM).")
        f.addRow(self.st_gray)
        f.addRow("Extra options", self.st_extra)

        row, self.st_fiji = self._path_row("dir", placeholder="Fiji.app folder")
        try:
            self.st_fiji.setText(st.find_fiji())
        except FileNotFoundError:
            pass
        f.addRow("Fiji", row)
        self.st_memory = QLineEdit()
        self.st_memory.setPlaceholderText("e.g. 8g (default: Fiji's)")
        f.addRow("Java memory", self.st_memory)
        row, self.st_output = self._path_row(
            "save", "TIFF (*.tif)", placeholder="default: <tiles>/Fused.tif")
        f.addRow("Output", row)

        btn_check = QPushButton("Check size")
        btn_check.setToolTip("Estimate the mosaic size with the current settings, without running Fiji.")
        btn_check.clicked.connect(self.check_stitch_size)
        self.btn_stitch = QPushButton("Stitch")
        self.btn_stitch.clicked.connect(self.stitch)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(btn_check)
        rl.addWidget(self.btn_stitch)
        f.addRow(row)
        lay.addWidget(box)
        lay.addWidget(self._next_button("image"))
        lay.addStretch()

        self.st_mode.currentTextChanged.connect(self._update_stitch_mode)
        self._update_stitch_mode()
        return w

    def _update_orders(self):
        orders = st.COLUMN_ORDERS if "column" in self.st_grid_type.currentText() else st.ROW_ORDERS
        self.st_order.clear()
        self.st_order.addItems(list(orders))

    def _update_stitch_mode(self):
        mode = self.st_mode.currentText()
        self.st_grid_box.setVisible(mode == "grid")
        self.st_layout_box.setVisible(mode == "positions")
        self.st_compute_overlap.setEnabled(mode != "unknown")

    def _ask_open_raw(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open micrograph", self.raw_path or "", IMAGE_FILTER)
        if path:
            self.open_raw(path)

    def _ask_open_binary(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open binary image", "", IMAGE_FILTER)
        if path:
            self.open_binary(path)

    def open_raw(self, path):
        img = to_rgb(imread(path))
        self.raw_path = path
        self.raw_gray = to_gray_uint8(img)
        self._remove(RAW)
        self.viewer.add_image(img, name=RAW, rgb=img.ndim == 3)
        self.viewer.layers.move(self.viewer.layers.index(RAW), 0)   # keep it at the bottom
        self.viewer.reset_view()
        h, w = img.shape[:2]
        msg = f"Opened {os.path.basename(path)} ({w} x {h} px). "
        from scalebar import read_pixel_size
        ps = read_pixel_size(path)
        if ps:
            self.sc_pixel.setValue(ps)
            msg += f"Scale read from the file: {ps:.4f} \u00b5m/px. "
        self._say(msg + ("Next: Electrodes (optional), then Trace wires." if self._wire_method()
                         else "Next: Binarize."))

    def open_binary(self, path):
        mask = imread(path, cv2.IMREAD_GRAYSCALE) > 0
        self.set_binary(mask)
        if self._layer(RAW) is None:
            self.viewer.reset_view()
        self._say(f"Opened binary image {os.path.basename(path)}. Next: Electrodes (optional), then Skeleton.")

    # ------------------------------------------------------------------ scale
    def pixel_size(self):
        """Micrometers per pixel of the micrograph, or None if not set."""
        return self.sc_pixel.value() or None

    def _ask_scale_picture(self):
        path, _ = QFileDialog.getOpenFileName(self, "Picture with the scale bar",
                                              os.path.dirname(self.raw_path or ""), IMAGE_FILTER)
        if path:
            self.open_scale_picture(path)

    def open_scale_picture(self, path):
        from scalebar import find_scale_bar
        img = to_rgb(imread(path))
        self._remove(SCALE_IMG, SCALE_LINE)
        self.viewer.add_image(img, name=SCALE_IMG, rgb=img.ndim == 3)
        bar = find_scale_bar(img)
        layer = self.viewer.add_shapes(name=SCALE_LINE, ndim=2, edge_width=3,
                                       edge_color="cyan", shape_type="line")
        if bar is not None:
            x0, y0, x1, y1, _ = bar
            layer.add_lines([np.array([[y0, x0], [y1, x1]], float)], edge_color="cyan")
        h, w = img.shape[:2]
        scene = getattr(self.viewer, "scene", None)
        cam = scene.camera if scene is not None and hasattr(scene, "camera") else self.viewer.camera
        cam.center = (h / 2, w / 2) if bar is None else ((y0 + y1) / 2, (x0 + x1) / 2)
        cam.zoom = 1.0 if bar is None else 4.0
        self.viewer.layers.selection.active = layer
        if bar is None:
            layer.mode = "add_line"
            self._say("No scale bar found: draw a line along the bar (click both ends), "
                      "type its length and press 'Use drawn line'.", "warning")
            return
        layer.mode = "select"
        self.use_scale_line(quiet=True)
        self._say(f"Scale bar found ({bar[4]:.0f} px, cyan line). Type the length written on it: "
                  f"pixel size = {self.sc_pixel.value():.4f} \u00b5m/px. You can delete the "
                  f"'{SCALE_IMG}' and '{SCALE_LINE}' layers afterwards.")

    def use_scale_line(self, quiet=False):
        """Pixel size from the last line of the scale-bar layer."""
        layer = self._layer(SCALE_LINE)
        lines = [np.asarray(d) for d, t in zip(layer.data, layer.shape_type)
                 if t in ("line", "path")] if layer is not None else []
        if not lines:
            if not quiet:
                self._say("Open a picture with the scale bar first, or draw a line along the bar "
                          f"in the '{SCALE_LINE}' layer.", "warning")
            return
        p = lines[-1][:, -2:]
        length = float(np.hypot(*(p[-1] - p[0])))
        if length <= 0 or self.sc_bar_um.value() <= 0:
            return
        ps = self.sc_bar_um.value() / length * self.sc_downsample.value()
        self.sc_pixel.setValue(ps)
        if not quiet:
            self._say(f"Scale bar: {length:.1f} px = {self.sc_bar_um.value():g} \u00b5m"
                      + (f", mosaic downsampled x{self.sc_downsample.value()}"
                         if self.sc_downsample.value() > 1 else "")
                      + f" -> {ps:.4f} \u00b5m/px.")

    def _scale_changed(self):
        SA = self.SA
        if SA is not None and getattr(SA, "measurements", None) is not None \
                and hasattr(SA, "set_pixel_size"):
            SA.set_pixel_size(self.pixel_size())
            self._update_stats()

    def check_stitch_size(self):
        tiles_dir = self.st_tiles.text().strip()
        if not tiles_dir or not os.path.isdir(tiles_dir):
            self._say("Choose the folder with the tiles.", "warning")
            return
        out = self.st_output.text().strip() or os.path.join(tiles_dir, "Fused.tif")
        tiles = st.list_tiles(tiles_dir, self.st_pattern.text().strip() or "*",
                              exclude=(os.path.abspath(out),))
        if len(tiles) < 2:
            self._say(f"Found {len(tiles)} tiles in that folder.", "warning")
            return
        ds = self.st_downsample.value()
        e = st.estimate_mosaic(tiles, ds, self.st_gray.isChecked())
        tw, th = e["tile_size"]
        ok = e["mosaic_pixels"] <= st.IMAGEJ_MAX_PIXELS
        msg = (f"{len(tiles)} tiles of {tw} x {th} px -> mosaic ~{e['mosaic_pixels'] / 1e6:,.0f} Mpx "
               f"(~{e['mosaic_bytes'] / 1024 ** 3:.1f} GB). ")
        if not ok:
            msg += (f"Too large for ImageJ: use downsample >= {e['min_downsample']} "
                    f"(suggested {e['suggested_downsample']}).")
        elif ds < e["suggested_downsample"]:
            msg += (f"Fits in ImageJ; downsample {e['suggested_downsample']} would keep "
                    "binarization and graph extraction comfortable on ~16 GB of RAM.")
        else:
            msg += "OK."
        self._say(msg, "info" if ok else "warning")

    def stitch(self):
        tiles = self.st_tiles.text().strip()
        if not tiles or not os.path.isdir(tiles):
            self._say("Choose the folder with the tiles.", "warning")
            return
        mode = self.st_mode.currentText()
        kwargs = dict(
            output_path=self.st_output.text().strip() or None,
            mode=mode, pattern=self.st_pattern.text().strip() or "*",
            fusion_method=self.st_fusion.currentText(),
            regression_threshold=self.st_regression.value(),
            max_avg_displacement_threshold=self.st_maxavg.value(),
            absolute_displacement_threshold=self.st_absolute.value(),
            compute_overlap=self.st_compute_overlap.isChecked(),
            subpixel_accuracy=self.st_subpixel.isChecked(),
            computation=self.st_computation.currentText(),
            downsample=self.st_downsample.value(),
            tiles_to_gray=self.st_gray.isChecked(),
            extra_options=self.st_extra.text().strip(),
            fiji_path=self.st_fiji.text().strip() or None,
            memory=self.st_memory.text().strip() or None,
            verbose=True,
        )
        if mode == "grid":
            kwargs.update(grid_type=self.st_grid_type.currentText(),
                          order=self.st_order.currentText(),
                          grid_size=(self.st_cols.value(), self.st_rows.value()),
                          tile_overlap=self.st_overlap.value(),
                          file_names=self.st_file_names.text().strip() or None,
                          first_index=self.st_first.value())
        elif mode == "positions":
            kwargs["layout_file"] = self.st_layout.text().strip() or None

        def job():
            return st.stitch(tiles, **kwargs)

        self._run(job, self._stitch_done, self.btn_stitch,
                  "Stitching with Fiji... (progress is printed in the terminal)")

    def _stitch_done(self, path):
        self.open_raw(path)
        self.sc_downsample.setValue(self.st_downsample.value())
        self._say(f"Mosaic saved to {path}. Next: 2. Binarize.")

    # -------------------------------------------------------------------------
    #  Binarize
    # -------------------------------------------------------------------------
    def _build_binarize_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        box = QGroupBox("Adaptive binarization")
        f = QFormLayout(box)
        self.bin_preset = _combo(list(PRESETS))
        self.bin_preset.setToolTip(
            "Starting values for each kind of image. They also set the cleaning\n"
            "used before skeletonizing (Skeleton tab): thin SEM wires need no opening.")
        self.bin_preset.currentTextChanged.connect(self.apply_preset)
        f.addRow("Preset", self.bin_preset)
        self.bin_block = _spin(3, 4001, 151, 2)
        self.bin_block.setToolTip("Size of the local window (odd).")
        self.bin_C = _spin(-255, 255, 15)
        self.bin_C.setToolTip("Constant subtracted from the local mean: higher = more wire pixels.\n"
                              "Negative values (e.g. -22) keep only pixels clearly brighter than "
                              "their surroundings (SEM).")
        self.bin_thresh = _spin(0, 255, 55)
        self.bin_thresh.setToolTip("Pixels darker than this are always background.")
        self.bin_live = QCheckBox("Live preview")
        self.bin_live.setChecked(True)
        f.addRow("Block size", self.bin_block)
        f.addRow("C", self.bin_C)
        f.addRow("Intensity threshold", self.bin_thresh)
        f.addRow(self.bin_live)
        btn = QPushButton("Binarize")
        btn.clicked.connect(self.binarize)
        f.addRow(btn)
        for s in (self.bin_block, self.bin_C, self.bin_thresh):
            s.valueChanged.connect(self._schedule_preview)
        lay.addWidget(box)

        box = QGroupBox("Edit / save")
        v = QVBoxLayout(box)
        help_ = QLabel(
            "The 'binary' layer is editable: select it and use napari's brush "
            "(label 1) to add wire pixels or the eraser to remove them. "
            "Lower its opacity or toggle it to compare with the micrograph.")
        help_.setWordWrap(True)
        v.addWidget(help_)
        btn = QPushButton("Save binary image...")
        btn.clicked.connect(self.save_binary)
        v.addWidget(btn)
        lay.addWidget(box)
        lay.addWidget(self._next_button("binarize"))
        lay.addStretch()
        return w

    def apply_preset(self, name):
        if name not in PRESETS:
            return
        block, C, thresh, opening_r, closing_r, min_obj = PRESETS[name]
        for w, v in ((self.bin_block, block), (self.bin_C, C), (self.bin_thresh, thresh)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.g_opening.setValue(opening_r)
        self.g_closing.setValue(closing_r)
        self.g_min_obj.setValue(min_obj)
        self._schedule_preview()
        self.status.setText(f"Preset '{name}': block {block}, C {C}, threshold {thresh}; "
                            f"cleaning: closing {closing_r}, opening {opening_r}, "
                            f"specks up to {min_obj} px removed.")

    def _schedule_preview(self):
        if self.bin_live.isChecked() and self.raw_gray is not None:
            self._preview_timer.start()

    def binarize(self):
        if self.raw_gray is None:
            self._say("Open a micrograph first (Image tab).", "warning")
            return
        block = self.bin_block.value()
        if block % 2 == 0:
            block += 1
            self.bin_block.blockSignals(True)
            self.bin_block.setValue(block)
            self.bin_block.blockSignals(False)
        mask = pre.adaptive_binarize(self.raw_gray.copy(), block_size=block,
                                     C=self.bin_C.value(),
                                     intensity_thresh=self.bin_thresh.value())
        self.set_binary(mask > 0)
        frac = 100.0 * np.count_nonzero(mask) / mask.size
        self.status.setText(f"Binarized: {frac:.1f} % of pixels are wire. "
                            "Adjust the parameters, then go on to Electrodes and Skeleton.")

    def set_binary(self, mask):
        data = np.asarray(mask, dtype=np.uint8)
        layer = self._layer(BINARY)
        if layer is not None and layer.data.shape == data.shape:
            layer.data = data
            return
        self._remove(BINARY)
        layer = self.viewer.add_labels(data, name=BINARY, opacity=0.6)
        cmap = _label_colormap({1: "yellow"})
        if cmap is not None:
            layer.colormap = cmap
        layer.selected_label = 1

    def binary_mask(self):
        layer = self._layer(BINARY)
        return None if layer is None else (np.asarray(layer.data) > 0)

    def save_binary(self):
        mask = self.binary_mask()
        if mask is None:
            self._say("There is no binary image yet.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + "_binary.tif") if self.raw_path else ""
        path, _ = QFileDialog.getSaveFileName(self, "Save binary image", default, "TIFF (*.tif)")
        if path:
            imwrite(path, mask.astype(np.uint8) * 255)
            self._say(f"Binary image saved to {path}.")

    # -------------------------------------------------------------------------
    #  Electrodes
    # -------------------------------------------------------------------------
    def _build_electrodes_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        box = QGroupBox("Draw")
        v = QVBoxLayout(box)
        help_ = QLabel(
            "Optional: without electrodes the graph is extracted on its own. "
            "Paint the input electrode (Vin, red) and the output electrode "
            "(Vout, blue) over the image. Use the polygon tool for large areas, "
            "or fill to flood a closed contour.")
        help_.setWordWrap(True)
        v.addWidget(help_)
        btn = QPushButton("Create / clear electrode layer")
        btn.clicked.connect(self.new_electrodes)
        v.addWidget(btn)

        f = QFormLayout()
        self.el_label = _combo(["Vin (red)", "Vout (blue)"])
        self.el_label.currentIndexChanged.connect(lambda _: self._set_el_tool(None))
        f.addRow("Electrode", self.el_label)
        self.el_brush = _spin(1, 500, 30)
        self.el_brush.valueChanged.connect(self._set_brush)
        f.addRow("Brush size", self.el_brush)
        v.addLayout(f)
        row = QHBoxLayout()
        for name, mode in (("Brush", "paint"), ("Polygon", "polygon"),
                           ("Fill", "fill"), ("Erase", "erase")):
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, m=mode: self._set_el_tool(m))
            row.addWidget(b)
        v.addLayout(row)
        lay.addWidget(box)

        box = QGroupBox("From a later photo")
        f = QFormLayout(box)
        help_ = QLabel(
            "Use a photo taken after depositing the electrodes (it may have another "
            "magnification, rotation and position). It is aligned with the open "
            "micrograph by matching the wire network and shown as a layer, so the "
            "electrodes can be painted over it. Unless 'Electrodes look' is 'none', the "
            "two electrodes found in it are also transferred (left/top = Vin, "
            "right/bottom = Vout); if they are not found, the aligned photo is still shown.")
        help_.setWordWrap(True)
        f.addRow(help_)
        row, self.el_photo = self._path_row("open", placeholder="photo with the electrodes")
        f.addRow("Photo", row)
        self.el_scale = _dspin(0, 20, 0, 0.5, 2)
        self.el_scale.setSpecialValueText("auto")
        self.el_scale.setToolTip("Image pixels per photo pixel, e.g. 2 for a 5x photo on a 10x "
                                 "mosaic. 'auto' tries several scales (slower).")
        f.addRow("Scale", self.el_scale)
        self.el_feature = _combo(("auto", "warm", "bright", "dark", "none"))
        self.el_feature.setToolTip(
            "How the electrodes differ from the bare network in the photo:\n"
            "warm = more reddish, bright = brighter, dark = darker, auto = best separating,\n"
            "none = only align the photo and paint the electrodes by hand.")
        f.addRow("Electrodes look", self.el_feature)
        self.el_sigma = _spin(1, 200, 15)
        self.el_sigma.setToolTip("Smoothing (photo px) before detecting the electrodes; "
                                 "larger than the spacing between wires.")
        f.addRow("Smoothing", self.el_sigma)
        self.btn_el_photo = QPushButton("Align photo (&& detect electrodes)")
        self.btn_el_photo.clicked.connect(self.electrodes_from_photo)
        f.addRow(self.btn_el_photo)
        lay.addWidget(box)

        box = QGroupBox("Load / save masks")
        f = QFormLayout(box)
        row, self.el_vin = self._path_row("open", placeholder="Vin mask")
        f.addRow("Vin", row)
        row, self.el_vout = self._path_row("open", placeholder="Vout mask")
        f.addRow("Vout", row)
        btn = QPushButton("Load masks")
        btn.clicked.connect(self.load_electrodes)
        f.addRow(btn)
        btn = QPushButton("Save masks...")
        btn.clicked.connect(self.save_electrodes)
        f.addRow(btn)
        lay.addWidget(box)

        self.el_reuse_box = box = QGroupBox("Already traced without electrodes?")
        v = QVBoxLayout(box)
        help_ = QLabel(
            "If the wires were already traced (Results tab, or loaded with 'Load traced "
            "wires'), the electrodes can be added to that graph without tracing again: "
            "the wires are cut at the electrodes and only the contacts and the graph are "
            "rebuilt (seconds). Wires deleted by hand stay deleted.")
        help_.setWordWrap(True)
        v.addWidget(help_)
        self.btn_el_apply = QPushButton("Apply electrodes to the traced graph")
        self.btn_el_apply.setToolTip("Connect the graph of the Results tab to these Vin / Vout\n"
                                     "electrodes without tracing the wires again.")
        self.btn_el_apply.clicked.connect(lambda: self.apply_electrodes_to_graph(self.btn_el_apply))
        self.el_clean = self._clean_checkbox()
        v.addWidget(self.el_clean)
        v.addWidget(self.btn_el_apply)
        lay.addWidget(box)
        lay.addWidget(self._next_button("electrodes"))
        lay.addStretch()
        return w

    def _electrodes_layer(self, create=True):
        layer = self._layer(ELECTRODES)
        if layer is None and create:
            shape = self._shape()
            if shape is None:
                self._say("Open an image first (Image tab).", "warning")
                return None
            layer = self.viewer.add_labels(np.zeros(shape, np.uint8), name=ELECTRODES, opacity=0.4)
            cmap = _label_colormap({VIN: "red", VOUT: "blue"})
            if cmap is not None:
                layer.colormap = cmap
            layer.brush_size = self.el_brush.value()
        return layer

    def new_electrodes(self):
        layer = self._layer(ELECTRODES)
        if layer is not None:
            layer.data = np.zeros_like(layer.data)
        else:
            layer = self._electrodes_layer()
        if layer is not None:
            self._set_el_tool("paint")

    def _set_el_tool(self, mode):
        layer = self._electrodes_layer()
        if layer is None:
            return
        self.viewer.layers.selection.active = layer
        layer.selected_label = VIN if self.el_label.currentIndex() == 0 else VOUT
        if mode is not None:
            layer.mode = mode

    def _set_brush(self, size):
        layer = self._layer(ELECTRODES)
        if layer is not None:
            layer.brush_size = size

    def load_electrodes(self):
        p1, p2 = self.el_vin.text().strip(), self.el_vout.text().strip()
        if not (p1 and p2):
            self._say("Choose both mask files.", "warning")
            return
        m1 = imread(p1, cv2.IMREAD_GRAYSCALE) > 0
        m2 = imread(p2, cv2.IMREAD_GRAYSCALE) > 0
        shape = self._shape()
        if shape is not None and m1.shape != tuple(shape):
            self._say(f"The masks {m1.shape} do not match the image {tuple(shape)}.", "error")
            return
        layer = self._electrodes_layer()
        if layer is None:
            return
        data = np.zeros(m1.shape, np.uint8)
        data[m1] = VIN
        data[m2] = VOUT
        layer.data = data
        self._say("Electrode masks loaded.")

    def electrodes_from_photo(self):
        path = self.el_photo.text().strip()
        if not path or not os.path.isfile(path):
            self._say("Choose the photo that shows the electrodes.", "warning")
            return
        if self.raw_gray is None:
            self._say("Open the micrograph of the network first (Image tab): the alignment "
                      "needs the image itself, not only the binary one.", "warning")
            return
        image = self.raw_gray
        scale = self.el_scale.value() or None
        feature = self.el_feature.currentText()
        sigma = self.el_sigma.value()

        def job():
            photo = er.imread(path, cv2.IMREAD_COLOR)
            m1, m2, info = er.electrodes_from_photo(image, photo, scale=scale,
                                                    feature=feature, sigma=sigma)
            return m1, m2, info, er.warp_photo(photo, info["M"], image.shape)

        self._run(job, self._photo_done, self.btn_el_photo,
                  "Aligning the photo with the image (can take ~30 s, longer with 'auto' scale)...")

    def _photo_done(self, result):
        m1, m2, info, warped = result
        layer = self._electrodes_layer()
        if layer is None:
            return
        detected = m1 is not None
        if layer.data.shape != warped.shape[:2]:
            self._say(f"The electrode layer {layer.data.shape} does not match the micrograph "
                      f"{warped.shape[:2]}; clear it ('Create / clear electrode layer') and "
                      "retry.", "error")
            return
        if detected:
            data = np.zeros(m1.shape, np.uint8)
            data[m1] = VIN
            data[m2] = VOUT
            layer.data = data
        self._remove(PHOTO)
        self.viewer.add_image(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), name=PHOTO, rgb=True,
                              opacity=0.5)
        if RAW in self.viewer.layers:
            self.viewer.layers.move(self.viewer.layers.index(PHOTO),
                                    self.viewer.layers.index(RAW) + 1)
        self.viewer.layers.selection.active = layer
        msg = (f"Photo aligned: scale {info['scale']:.3f}, rotation {info['rotation_deg']:.2f} deg, "
               f"{info['inliers']} matching points, residual {info['residual_median']:.2f} px. ")
        if detected:
            msg += (f"Electrodes detected by '{info['detect_feature']}' ({info['detect_layout']}). "
                    f"Check them against the '{PHOTO}' layer, touch them up with the tools above, "
                    "then 'Save masks...'.")
        else:
            msg += (f"Paint the electrodes over the '{PHOTO}' layer with the tools above, "
                    "then 'Save masks...'.")
        if info["warnings"]:
            msg += " Note: " + " ".join(info["warnings"])
        self._say(msg, "warning" if info["warnings"] else "info")

    def electrode_masks(self):
        """(Vin, Vout) masks as uint8 0/255, or None if nothing was painted."""
        layer = self._layer(ELECTRODES)
        if layer is None:
            return None
        data = np.asarray(layer.data)
        m1, m2 = data == VIN, data == VOUT
        if not m1.any() or not m2.any():
            return None
        return m1.astype(np.uint8) * 255, m2.astype(np.uint8) * 255

    def save_electrodes(self):
        masks = self.electrode_masks()
        if masks is None:
            self._say("Paint both electrodes first.", "warning")
            return
        default = os.path.splitext(self.raw_path)[0] if self.raw_path else ""
        # The chosen name is only a base: the files written are <base>_electrode_mask1/2.tif.
        # So the dialog must not complain that <base>.tif (usually the micrograph) exists;
        # we check the real output files ourselves below.
        base, _ = QFileDialog.getSaveFileName(
            self, "Base name for the masks (adds _electrode_mask1/2.tif)", default, "TIFF (*.tif)",
            options=QFileDialog.DontConfirmOverwrite)
        if base:
            base = os.path.splitext(base)[0]
            for suffix in ("_electrode_mask1", "_electrode_mask2"):
                if base.endswith(suffix):  # user picked an existing mask file
                    base = base[: -len(suffix)]
            existing = [os.path.basename(base + s) for s in
                        ("_electrode_mask1.tif", "_electrode_mask2.tif") if os.path.exists(base + s)]
            if existing and QMessageBox.question(
                    self, "Overwrite masks?",
                    "Already exists:\n" + "\n".join(existing) + "\n\nReplace?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            imwrite(base + "_electrode_mask1.tif", masks[0])
            imwrite(base + "_electrode_mask2.tif", masks[1])
            self._say(f"Saved {base}_electrode_mask1.tif and _electrode_mask2.tif.")

    # -------------------------------------------------------------------------
    #  Trace wires (wire-tracing method)
    # -------------------------------------------------------------------------
    def _build_trace_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        intro = QLabel(
            "Follows each wire on the grayscale micrograph, without binarizing it: wires "
            "keep their identity through crossings, so each node of the graph is a whole "
            "wire. Every parameter defaults to auto: trace first and change them only if "
            "the result needs it.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        box = QGroupBox("Parameters")
        wf = QFormLayout(box)
        self.g_width = _dspin(0, 50, 0, 0.1, 1)
        self.g_width.setSpecialValueText("auto")
        self.g_width.setToolTip("Width of a wire in px (auto = measured on the image).")
        self.g_seed = _dspin(0, 255, 0, 1, 0)
        self.g_seed.setSpecialValueText("auto")
        self.g_seed.setToolTip("Minimum contrast (gray levels over the background) to start a wire.\n"
                               "Raise it if noise or dust is traced; auto = max(10, 6 x noise).")
        self.g_low = _dspin(0, 255, 0, 1, 0)
        self.g_low.setSpecialValueText("auto")
        self.g_low.setToolTip("Contrast below which a wire ends. Lower it if dim wires are cut\n"
                              "short; auto = max(5, 3 x noise).")
        self.g_gap = _spin(0, 20, 1)
        self.g_gap.setToolTip("Dim stretches bridged while following a wire (steps of 1.5 px).")
        self.g_join = _dspin(0, 200, 0, 1, 0)
        self.g_join.setSpecialValueText("auto")
        self.g_join.setToolTip("Join two pieces of a wire when their ends are this close (px) and\n"
                               "their directions continue smoothly and no dark gap separates them;\n"
                               "auto = 3 x wire width.")
        self.g_contact = _dspin(0, 50, 0, 0.1, 1)
        self.g_contact.setSpecialValueText("auto")
        self.g_contact.setToolTip("Two wires touch when their center lines come this close (px);\n"
                                  "auto = 0.8 x wire width.")
        self.g_invert = QCheckBox("Wires darker than background (bright field)")
        self.g_short = QCheckBox("Short or beaded wires")
        self.g_short.setToolTip(
            "For samples of short rods (a few widths long) or of beaded wires (rows of\n"
            "bright dots with dimmer gaps), which are otherwise taken for dust and not traced.\n"
            "Traces wires from 2.5 widths long and judges continuity over 3 widths\n"
            "instead of 5. It also traces some more dust: leave it off when the\n"
            "wires are long and continuous.")
        wf.addRow("Wire width (px)", self.g_width)
        wf.addRow("Start contrast", self.g_seed)
        wf.addRow("End contrast", self.g_low)
        wf.addRow("Max gap (steps)", self.g_gap)
        wf.addRow("Join distance (px)", self.g_join)
        wf.addRow("Contact distance (px)", self.g_contact)
        wf.addRow(self.g_invert)
        wf.addRow(self.g_short)
        lay.addWidget(box)

        box = QGroupBox("Areas to ignore (optional)")
        v = QVBoxLayout(box)
        help_ = QLabel("Mark dust, rows of dots or substrate outside the network that get "
                       "traced as wires, then trace again.")
        help_.setWordWrap(True)
        v.addWidget(help_)
        self.btn_exclude = QPushButton("Paint areas to ignore")
        self.btn_exclude.setToolTip(
            "Creates the 'areas to ignore' layer and selects the brush: paint over dust,\n"
            "rows of dots or substrate outside the network that get traced as wires.\n"
            "Then extract the graph again.")
        self.btn_exclude.clicked.connect(self.paint_exclusion)
        self.btn_exclude_rect = QPushButton("Draw rectangles to ignore")
        self.btn_exclude_rect.setToolTip(
            "Creates the 'rectangles to ignore' layer and selects the rectangle tool:\n"
            "drag over each area to leave out (an electrode region, a dirty corner...).\n"
            "The layer's other tools (ellipse, polygon) work too; select a shape and\n"
            "press Delete to remove it. Then extract the graph again.")
        self.btn_exclude_rect.clicked.connect(self.draw_exclusion_rectangles)
        self.btn_exclude_clear = QPushButton("Clear")
        self.btn_exclude_clear.setToolTip("Erase the painted areas and the rectangles to ignore.")
        self.btn_exclude_clear.clicked.connect(self.clear_exclusion)
        v.addWidget(_hbox(self.btn_exclude, self.btn_exclude_rect))
        v.addWidget(self.btn_exclude_clear)
        lay.addWidget(box)

        self._extract_slots["trace"] = QVBoxLayout()
        lay.addLayout(self._extract_slots["trace"])
        lay.addWidget(self._next_button("trace"))
        lay.addStretch()
        return w

    # -------------------------------------------------------------------------
    #  Skeleton (skeleton method)
    # -------------------------------------------------------------------------
    def _build_skeleton_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        intro = QLabel(
            "Cleans and skeletonizes the binary image of the Binarize tab (or the one "
            "opened in the Image tab) and builds the graph of its junctions: each node of "
            "the line graph L is a wire segment between two junctions.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        box = QGroupBox("Cleaning before skeletonizing")
        f = QFormLayout(box)
        self.g_opening = _spin(0, 10, 1)
        self.g_opening.setToolTip(
            "Morphological opening before skeletonizing: removes structures thinner than\n"
            "~2 x radius + 1 px. Use 0 when the wires are 1-2 px wide (downsampled SEM).")
        self.g_closing = _spin(0, 10, 0)
        self.g_closing.setToolTip(
            "Morphological closing before skeletonizing: bridges small gaps so thin, noisy\n"
            "wires stay continuous (SEM). Without it the network can fall apart into fragments.")
        self.g_min_obj = _spin(0, 100000, 0)
        self.g_min_obj.setToolTip("Remove isolated specks of up to this many pixels "
                                  "(keeps thin wires, unlike the opening).")
        f.addRow("Closing radius", self.g_closing)
        f.addRow("Opening radius", self.g_opening)
        f.addRow("Remove specks up to (px)", self.g_min_obj)
        lay.addWidget(box)

        self._extract_slots["skeleton"] = QVBoxLayout()
        lay.addLayout(self._extract_slots["skeleton"])
        lay.addWidget(self._next_button("skeleton"))
        lay.addStretch()
        return w

    def _build_extract_box(self):
        """Options and button shared by both methods; shown in the tab of the chosen one."""
        box = QGroupBox("Extract the graph")
        f = QFormLayout(box)
        self.g_clean = QCheckBox("Clean network (keep only the Vin-Vout paths)")
        self.g_clean.setChecked(False)
        self.g_clean.setToolTip("With electrodes: keep only the wires (segments) that lie on some path\n"
                                "from Vin to Vout. Dead ends, also those starting at an electrode,\n"
                                "and anything not connected to both electrodes are removed.\n"
                                "Does nothing without electrodes.")
        self.g_use_el = QCheckBox("Use electrodes")
        self.g_use_el.setChecked(True)
        self.g_use_el.setToolTip("Connect the graph to the Vin / Vout electrodes of the Electrodes tab.")
        self.btn_extract = QPushButton("Trace wires")
        self.btn_extract.clicked.connect(self.extract_graph)
        self.btn_load_wires = QPushButton("Load traced wires (.npz)...")
        self.btn_load_wires.setToolTip(
            "Rebuild the graph from wires traced before on this same micrograph\n"
            "(saved with 'Save traced wires' in the Results tab), without tracing again.\n"
            "With 'Use electrodes', the electrodes of the Electrodes tab are applied.")
        self.btn_load_wires.clicked.connect(self.load_traced_wires)
        f.addRow(self.g_clean)
        f.addRow(self.g_use_el)
        f.addRow(self.btn_extract)
        f.addRow(self.btn_load_wires)
        self.extract_box = box

    # -------------------------------------------------------------------------
    #  Results: view, edit and export the graph
    # -------------------------------------------------------------------------
    def _build_results_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        box = QGroupBox("Summary")
        v = QVBoxLayout(box)
        self.g_stats = QLabel("Nothing extracted yet.")
        self.g_stats.setWordWrap(True)
        self.g_stats.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        v.addWidget(self.g_stats)
        lay.addWidget(box)

        self.g_hist_box = box = QGroupBox("Wire lengths")
        v = QVBoxLayout(box)
        self.hist_canvas = None
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            # explicit dpi: the global rcParams may be set for saved figures
            self.hist_fig = Figure(figsize=(4, 2.6), dpi=100)
            self.hist_canvas = FigureCanvasQTAgg(self.hist_fig)
            self.hist_canvas.setMinimumHeight(240)
            self.hist_canvas.setMaximumHeight(320)
            v.addWidget(self.hist_canvas)
        except Exception as e:                      # no Qt backend for matplotlib
            msg = QLabel(f"The histogram cannot be shown here ({e}); it can still be saved.")
            msg.setWordWrap(True)
            v.addWidget(msg)
        self.hist_truncated = QCheckBox("Include truncated wires")
        self.hist_truncated.setToolTip(
            "Also count the wires cut by the border, an electrode or an area to ignore\n"
            "(stacked in gray): their length is only a lower bound.")
        self.hist_truncated.toggled.connect(lambda _: self.draw_histogram())
        self.hist_bins = _spin(0, 500, 0)
        self.hist_bins.setSpecialValueText("auto")
        self.hist_bins.setPrefix("bins: ")
        self.hist_bins.valueChanged.connect(lambda _: self.draw_histogram())
        v.addWidget(_hbox(self.hist_truncated, self.hist_bins))
        btn = QPushButton("Save histogram...")
        btn.setToolTip("Lengths in \u00b5m when the scale is set (Image tab), otherwise in px.")
        btn.clicked.connect(self.save_histogram)
        v.addWidget(btn)
        lay.addWidget(box)

        box = QGroupBox("View")
        f = QFormLayout(box)
        self.g_view = _combo(["Spatial graph G (nodes = junctions)",
                              "Line graph L (nodes = wires)",
                              "Wires (one color per wire; wire tracing)"])
        self.g_view.currentIndexChanged.connect(lambda _: self.draw_graph())
        self.g_node_size = _spin(1, 200, 8)
        self.g_edge_width = _dspin(0.5, 50, 2.0, 0.5, 1)
        self.g_node_size.valueChanged.connect(lambda _: self.draw_graph())
        self.g_edge_width.valueChanged.connect(lambda _: self.draw_graph())
        self.g_skeleton = QCheckBox("Show skeleton")
        self.g_skeleton.toggled.connect(self._toggle_skeleton)
        f.addRow("Show", self.g_view)
        f.addRow("Node size", self.g_node_size)
        f.addRow("Edge width", self.g_edge_width)
        f.addRow(self.g_skeleton)
        lay.addWidget(box)

        self.g_edit_box = box = QGroupBox("Edit")
        f = QFormLayout(box)
        self.btn_delete = QPushButton("Delete wires by clicking")
        self.btn_delete.setCheckable(True)
        self.btn_delete.setToolTip(
            "While pressed, a click on a wire deletes it from the graph (with its contacts);\n"
            "the graph is rebuilt at once, so wires left with fewer than two contacts turn\n"
            "gray. Works in the Wires view.")
        self.btn_delete.toggled.connect(self._toggle_delete_mode)
        self.btn_undo_delete = QPushButton("Undo")
        self.btn_undo_delete.clicked.connect(self.undo_delete)
        self.btn_restore = QPushButton("Restore all")
        self.btn_restore.clicked.connect(self.restore_deleted)
        f.addRow(self.btn_delete)
        f.addRow(_hbox(self.btn_undo_delete, self.btn_restore))
        lay.addWidget(box)

        self.g_el_box = box = QGroupBox("Electrodes (without tracing again)")
        f = QFormLayout(box)
        self.btn_res_apply = QPushButton("Apply electrodes of the Electrodes tab")
        self.btn_res_apply.setToolTip(
            "Cut the traced wires at the Vin / Vout electrodes painted or loaded in the\n"
            "Electrodes tab and rebuild contacts and graph, without tracing again.\n"
            "Use it again after changing the masks.")
        self.btn_res_apply.clicked.connect(lambda: self.apply_electrodes_to_graph(self.btn_res_apply))
        self.btn_res_remove = QPushButton("Remove electrodes")
        self.btn_res_remove.setToolTip("Back to the graph as traced (wires under the electrodes\n"
                                       "come back if they were traced without electrodes).")
        self.btn_res_remove.clicked.connect(lambda: self.apply_electrodes_to_graph(
            self.btn_res_remove, remove=True))
        self.res_clean = self._clean_checkbox()
        f.addRow(self.res_clean)
        f.addRow(_hbox(self.btn_res_apply, self.btn_res_remove))
        lay.addWidget(box)

        box = QGroupBox("Export")
        f = QFormLayout(box)
        self.g_save_kind = _combo(["line graph L", "spatial graph G",
                                   "segment graph S (wire tracing)"])
        self.g_save_kind.setToolTip(
            "L: one node per wire. G: nodes = contacts.\n"
            "S (wire tracing only): one node per wire segment between two contacts;\n"
            "each edge has kind = 'wire' (same wire continues), 'junction' (contact\n"
            "between two wires) or 'electrode'. Without 'Clean network' it includes the end\n"
            "pieces (tips) beyond the first and last contact of each wire.")
        f.addRow("Graph to save", self.g_save_kind)
        btn = QPushButton("Save graph (.graphml)...")
        btn.clicked.connect(self.save_graph)
        f.addRow(btn)
        self.btn_save_meas = btn = QPushButton("Save wire measurements (.csv)...")
        btn.setToolTip("One row per wire of the graph: length, width (FWHM), truncated, degree;\n"
                       "also in µm when the scale is set (Image tab).")
        btn.clicked.connect(self.save_measurements)
        f.addRow(btn)
        self.btn_save_wires = btn = QPushButton("Save traced wires (.npz)...")
        btn.setToolTip("Keep the traced wires to rebuild the graph later (e.g. with electrodes)\n"
                       "without tracing again: 'Load traced wires' in the Trace wires tab, or\n"
                       "python main.py --load-wires.")
        btn.clicked.connect(self.save_traced_wires)
        f.addRow(btn)
        btn = QPushButton("Save figure (graph over image)...")
        btn.clicked.connect(self.save_figure)
        f.addRow(btn)
        btn = QPushButton("Save screenshot of the view...")
        btn.clicked.connect(self.save_screenshot)
        f.addRow(btn)
        lay.addWidget(box)
        lay.addStretch()
        return w

    def paint_exclusion(self):
        layer = self._layer(EXCLUDE)
        if layer is None:
            shape = self._shape()
            if shape is None:
                self._say("Open an image first (Image tab).", "warning")
                return
            layer = self.viewer.add_labels(np.zeros(shape, np.uint8), name=EXCLUDE, opacity=0.4)
            layer.brush_size = 40
        self.viewer.layers.selection.active = layer
        layer.selected_label = 1
        layer.mode = "paint"
        self._say("Paint the areas to ignore, then extract the graph again.")

    def draw_exclusion_rectangles(self):
        layer = self._layer(EXCLUDE_SHAPES)
        if layer is None:
            if self._shape() is None:
                self._say("Open an image first (Image tab).", "warning")
                return
            layer = self.viewer.add_shapes(
                name=EXCLUDE_SHAPES, ndim=2, edge_width=4, edge_color="red",
                face_color=[1.0, 0.0, 0.0, 0.25], opacity=1.0)
        self.viewer.layers.selection.active = layer
        layer.mode = "add_rectangle"
        self._say("Drag rectangles over the areas to ignore, then extract the graph again.")

    def clear_exclusion(self):
        layer = self._layer(EXCLUDE)
        if layer is not None:
            layer.data = np.zeros_like(layer.data)
        layer = self._layer(EXCLUDE_SHAPES)
        if layer is not None and len(layer.data):
            layer.selected_data = set(range(len(layer.data)))
            layer.remove_selected()

    def exclusion_mask(self):
        """Painted areas and drawn shapes to ignore, as one mask (None if empty)."""
        shape = self._shape()
        mask = None
        layer = self._layer(EXCLUDE)
        if layer is not None:
            data = np.asarray(layer.data) > 0
            if shape is None or data.shape == tuple(shape):
                mask = data
        layer = self._layer(EXCLUDE_SHAPES)
        if layer is not None and len(layer.data) and shape is not None:
            drawn = np.asarray(layer.to_labels(labels_shape=tuple(shape))) > 0
            mask = drawn if mask is None else (mask | drawn)
        return mask if mask is not None and mask.any() else None

    def _wire_method(self):
        return self.g_method.currentIndex() == 0

    def _update_method(self, *_):
        """Show only the tabs of the chosen method, numbered in the order to follow."""
        wires = self._wire_method()
        steps = self.STEPS[self.g_method.currentIndex()]
        current = self.tabs.currentWidget()
        while self.tabs.count():
            self.tabs.removeTab(0)
        for i, key in enumerate(steps, 1):
            self.tabs.addTab(self._pages[key], f"{i}. {self.TAB_TITLES[key]}")
        self.tabs.setCurrentIndex(max(self.tabs.indexOf(current), 0))
        for key, btn in self._next_buttons.items():
            i = steps.index(key) if key in steps else len(steps)
            if i + 1 < len(steps):
                btn.setText(f"Next: {i + 2}. {self.TAB_TITLES[steps[i + 1]]} \u2192")
            btn.setVisible(i + 1 < len(steps))
        # the extraction controls go to the tab of the chosen method
        self._extract_slots["trace" if wires else "skeleton"].addWidget(self.extract_box)
        self.btn_extract.setText("Trace wires" if wires else "Extract graph")
        self.btn_open_bin.setVisible(not wires)
        self.g_skeleton.setVisible(not wires)
        self.g_edit_box.setVisible(wires)
        self.g_hist_box.setVisible(wires)
        self.btn_save_meas.setVisible(wires)
        self.btn_save_wires.setVisible(wires)
        self.btn_load_wires.setVisible(wires)
        self.g_el_box.setVisible(wires)
        self.el_reuse_box.setVisible(wires)
        names = " \u2192 ".join(f"{i}. {self.TAB_TITLES[k]}" + (" (optional)" if k == "electrodes" else "")
                                for i, k in enumerate(steps, 1))
        self.method_help.setText(
            ("Wires are followed on the grayscale micrograph, with no binarization; each node "
             "of the line graph is a whole wire." if wires else
             "The micrograph is binarized and skeletonized; each node of the line graph is a "
             "wire segment between junctions.") + "\nSteps: " + names)

    def _relayout(self, key):
        """Fit the scrolled page of a tab to its content after a wrapped text changed."""
        area = self._pages[key]
        w = area.widget()
        w.layout().invalidate()
        w.layout().activate()
        width = area.viewport().width()
        h = w.heightForWidth(width) if w.hasHeightForWidth() else w.sizeHint().height()
        w.resize(width, max(h, w.minimumSizeHint().height(), area.viewport().height()))

    def _go(self, key):
        """Bring the tab of a step to the front."""
        if self.tabs.indexOf(self._pages[key]) >= 0:
            self.tabs.setCurrentWidget(self._pages[key])

    def _next_button(self, key):
        """'Next' button at the bottom of the tab of a step (its text is set by _update_method)."""
        btn = QPushButton("Next")

        def go():
            steps = self.STEPS[self.g_method.currentIndex()]
            if key in steps and steps.index(key) + 1 < len(steps):
                self._go(steps[steps.index(key) + 1])
        btn.clicked.connect(go)
        self._next_buttons[key] = btn
        return btn

    def extract_graph(self):
        if self._wire_method():
            return self.extract_wires()
        mask = self.binary_mask()
        if mask is None:
            self._say("There is no binary image yet (Binarize tab, or open one in the Image tab).", "warning")
            return
        binary = mask.astype(np.uint8) * 255
        masks = self.electrode_masks() if self.g_use_el.isChecked() else None
        if self.g_use_el.isChecked() and masks is None:
            show_warning("No electrodes painted (both Vin and Vout are needed): "
                         "extracting the graph without electrodes.")
        clean = self.g_clean.isChecked()
        opening_r, min_obj = self.g_opening.value(), self.g_min_obj.value()
        closing_r = self.g_closing.value()
        raw_path = self.raw_path

        def job():
            SA = SkeletonAnalysis(img=binary)
            SA.original_img_path = raw_path
            SA.img_cleaning(opening_radius=opening_r, min_object_size=min_obj,
                            closing_radius=closing_r)
            if masks is not None:
                SA.load_electrodes(*masks)
            SA.skeletonize()
            SA.get_network()
            if clean:
                SA.clean_network()
            SA.convert_to_line_graph()
            return SA

        self._run(job, self._graph_done, self.btn_extract, "Extracting graph...")

    def extract_wires(self):
        if self.raw_gray is not None:
            img = self.raw_gray
        else:
            mask = self.binary_mask()
            if mask is None:
                self._say("Open a micrograph first (Image tab).", "warning")
                return
            img = mask.astype(np.uint8) * 255
            show_warning("No micrograph open: tracing the wires on the binary image, "
                         "which is less faithful than the original micrograph.")
        masks = self.electrode_masks() if self.g_use_el.isChecked() else None
        if self.g_use_el.isChecked() and masks is None:
            show_warning("No electrodes painted (both Vin and Vout are needed): "
                         "extracting the graph without electrodes.")
        auto = lambda w: w.value() or None          # noqa: E731  (0 = auto)
        width, seed, low = auto(self.g_width), auto(self.g_seed), auto(self.g_low)
        join, contact = auto(self.g_join), auto(self.g_contact)
        gap, invert, clean = self.g_gap.value(), self.g_invert.isChecked(), self.g_clean.isChecked()
        short = self.g_short.isChecked()
        exclude = self.exclusion_mask()
        raw_path = self.raw_path
        pixel_size = self.pixel_size()
        for name in (SCALE_IMG, SCALE_LINE):       # it would hide part of the result
            if self._layer(name) is not None:
                self._layer(name).visible = False

        progress = self._progress_callback()

        def job():
            progress("Measuring the wire width", 0.0, "on the strongest ridges" if width is None else "")
            WA = WireAnalysis(img=img, wire_width=width, invert=invert)
            WA.original_img_path = raw_path
            WA.complete_analysis(electrodes_path=masks, clean_network=clean, progress=progress,
                                 seed_threshold=seed, low_threshold=low, max_gap=gap,
                                 short_wires=short,
                                 join_distance=join, contact_distance=contact,
                                 exclude_mask=exclude, pixel_size=pixel_size)
            return WA

        self._run(job, self._graph_done, self.btn_extract,
                  "Tracing wires (this can take a minute on large images)...", progress=True)

    def _graph_done(self, SA):
        self.SA = SA
        self._deleted_stack = []
        self._go("results")                 # first, so the summary is laid out at its width
        QApplication.processEvents()
        self._update_stats()
        if self._is_wires():
            if self.g_view.currentIndex() == 0:
                self.g_view.setCurrentIndex(2)
        elif self.g_view.currentIndex() == 2:
            self.g_view.setCurrentIndex(1)
        if self.g_skeleton.isChecked():
            self._toggle_skeleton(True)
        self.draw_graph()
        self._say("Graph extracted: check it here and export it. To change the parameters, "
                  "go back to the previous tab and extract it again.")

    def _clean_checkbox(self):
        """A copy of 'Clean network' (Trace wires tab), kept in sync with it."""
        box = QCheckBox(self.g_clean.text())
        box.setToolTip(self.g_clean.toolTip())
        box.setChecked(self.g_clean.isChecked())
        box.toggled.connect(self.g_clean.setChecked)
        self.g_clean.toggled.connect(box.setChecked)
        return box

    def apply_electrodes_to_graph(self, button, remove=False):
        """Add / change / remove the electrodes of the traced graph, without tracing again."""
        if not self._is_wires():
            self._say("Trace the wires first (or load traced wires).", "warning")
            return
        SA = self.SA
        if remove:
            masks = None
        else:
            masks = self.electrode_masks()
            if masks is None:
                self._say("Paint or load both electrodes (Vin and Vout) in the Electrodes tab first.",
                          "warning")
                return
            if masks[0].shape != SA.img.shape[:2]:
                self._say(f"The electrode masks {masks[0].shape} do not match the traced image "
                          f"{SA.img.shape[:2]}.", "error")
                return
            if SA.traced_with_electrodes:
                show_warning("These wires were traced with electrodes: what lay under the first "
                             "electrodes was never traced, so new masks can only take wires away.")
        clean = self.g_clean.isChecked()
        pixel_size = self.pixel_size()
        progress = self._progress_callback()

        def job():
            SA.progress = progress
            SA.pixel_size = pixel_size
            if masks is None:
                SA.apply_electrodes(clean_network=clean)
            else:
                SA.apply_electrodes(*masks, clean_network=clean)
            return SA

        def done(SA):
            self._graph_done(SA)
            n_vin = sum(1 for n in SA.L if isinstance(n, str) and n.startswith("Vin_"))
            n_vout = sum(1 for n in SA.L if isinstance(n, str) and n.startswith("Vout_"))
            self._say("Electrodes removed: graph as traced." if masks is None else
                      f"Electrodes applied without tracing again: {n_vin} contacts with Vin, "
                      f"{n_vout} with Vout.")

        self._run(job, done, button, "Applying the electrodes to the traced wires...", progress=True)

    def save_traced_wires(self):
        if not self._is_wires():
            self._say("Trace the wires first.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + "_traced.npz") if self.raw_path else "traced.npz"
        path, _ = QFileDialog.getSaveFileName(self, "Save traced wires", default, "Traced wires (*.npz)")
        if path:
            self.SA.set_pixel_size(self.pixel_size())
            self.SA.save_wires(path)
            self._say(f"Traced wires saved to {path}. Load them later with 'Load traced wires' "
                      "(Trace wires tab) to add the electrodes without tracing again.")

    def load_traced_wires(self):
        if self.raw_gray is None:
            self._say("Open the micrograph the wires were traced on first (Image tab).", "warning")
            return
        start = (os.path.splitext(self.raw_path)[0] + "_traced.npz") if self.raw_path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Load traced wires", start, "Traced wires (*.npz)")
        if not path:
            return
        masks = self.electrode_masks() if self.g_use_el.isChecked() else None
        img, raw_path = self.raw_gray, self.raw_path
        clean, pixel_size = self.g_clean.isChecked(), self.pixel_size()
        progress = self._progress_callback()

        def job():
            WA = WireAnalysis.load_wires(path, img=img, electrodes=masks, clean_network=clean,
                                         pixel_size=pixel_size, progress=progress)
            WA.original_img_path = raw_path
            return WA

        def done(WA):
            self._graph_done(WA)
            self._say(f"Graph rebuilt from {os.path.basename(path)} without tracing again"
                      + (" and with the electrodes of the Electrodes tab." if masks is not None else "."))

        self._run(job, done, self.btn_load_wires, "Rebuilding the graph from the traced wires...",
                  progress=True)

    def _update_stats(self):
        SA = self.SA
        G, L = SA.G, SA.L
        n_vin = sum(1 for n in L if isinstance(n, str) and n.startswith("Vin_")) if self._is_wires() \
            else sum(1 for n in G if isinstance(n, str) and n.startswith("Vin_"))
        n_vout = sum(1 for n in L if isinstance(n, str) and n.startswith("Vout_")) if self._is_wires() \
            else sum(1 for n in G if isinstance(n, str) and n.startswith("Vout_"))
        if self._is_wires():
            n_w = sum(1 for n in L if not isinstance(n, str))
            txt = ""
            if getattr(SA, "measurements", None):
                st = SA.measurement_summary()
                lq, wq = st["length_q"], st["width_q"]
                u = self.pixel_size()
                um = "\u00b5m"
                txt = (f"Wire length (median [quartiles], complete wires): "
                       f"{lq[1]:.0f} px [{lq[0]:.0f}-{lq[2]:.0f}]"
                       + (f" = {lq[1] * u:.1f} {um} [{lq[0] * u:.1f}-{lq[2] * u:.1f}]" if u else "")
                       + f"\nWire width (FWHM): {wq[1]:.2f} px [{wq[0]:.2f}-{wq[2]:.2f}]"
                       + (f" = {wq[1] * u:.2f} {um}" if u else "")
                       + f"\n{st['n_truncated']} wires truncated (border, electrode or ignored area)"
                       + ("" if u else "; set the scale in the Image tab for \u00b5m") + "\n")
            txt += (f"L: {n_w} wires, {L.number_of_edges() - n_vin - n_vout} contacts "
                    f"({len(SA.wires)} wires found before cleaning)\n"
                    f"G: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n"
                    f"Traced with: width {SA.wire_width:.1f} px, start contrast "
                    f"{SA.seed_threshold:.0f}, end contrast {SA.low_threshold:.0f}")
            if SA.removed_wires:
                txt += f"\n{len(SA.removed_wires)} wires deleted by hand"
        else:
            txt = (f"G: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n"
                   f"L: {L.number_of_nodes()} nodes, {L.number_of_edges()} edges")
        if n_vin or n_vout:
            txt += f"\nElectrode contacts: {n_vin} Vin, {n_vout} Vout"
        self.g_stats.setText(txt)
        QTimer.singleShot(0, lambda: self._relayout("results"))
        self.draw_histogram()

    # ------------------------------------------------------ histogram of the wire lengths
    def _has_lengths(self):
        return self._is_wires() and bool(getattr(self.SA, "measurements", None))

    def _hist_options(self):
        return dict(include_truncated=self.hist_truncated.isChecked(),
                    bins=self.hist_bins.value() or "auto")

    def _theme_colors(self):
        """Background and text colors of napari's theme, for the embedded histogram."""
        try:
            from napari.utils.theme import get_theme
            t = get_theme(self.viewer.theme)
            return t.background.as_hex(), t.text.as_hex()
        except Exception:
            return "white", "black"

    def draw_histogram(self):
        if self.hist_canvas is None:
            return
        fig = self.hist_fig
        fig.clear()
        ax = fig.add_subplot(111)
        if self._has_lengths():
            plot_wire_length_histogram(self.SA, ax=ax, **self._hist_options())
        else:
            ax.text(0.5, 0.5, "Trace the wires to see their lengths",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        bg, fg = self._theme_colors()
        fig.patch.set_facecolor(bg)
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg, labelsize=8)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        for spine in ax.spines.values():
            spine.set_color(fg)
        for text in [ax.xaxis.label, ax.yaxis.label] + list(ax.texts):
            text.set_color(fg)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_color(fg)
                text.set_fontsize(8)
        # the canvas may have been resized while its tab was hidden
        w, h = self.hist_canvas.width(), self.hist_canvas.height()
        if w > 1 and h > 1:
            fig.set_size_inches(w / fig.dpi, h / fig.dpi, forward=False)
        try:
            fig.tight_layout()
        except Exception:
            pass
        self.hist_canvas.draw()

    def save_histogram(self):
        if not self._has_lengths():
            self._say("Trace the wires first.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + "_wire_lengths.png") if self.raw_path \
            else "wire_lengths.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save histogram", default,
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        from matplotlib.figure import Figure
        fig = Figure(figsize=(6, 4))
        plot_wire_length_histogram(self.SA, ax=fig.add_subplot(111), save_path=path, dpi=300,
                                   **self._hist_options())
        self._say(f"Histogram saved to {path}.")

    # ------------------------------------------------------ deleting wires by hand
    def _toggle_delete_mode(self, on):
        cbs = self.viewer.mouse_drag_callbacks
        if on:
            if not self._is_wires():
                self._say("Extract the graph with wire tracing first.", "warning")
                self.btn_delete.setChecked(False)
                return
            if self.g_view.currentIndex() != 2:
                self.g_view.setCurrentIndex(2)
            if self._on_click_delete not in cbs:
                cbs.append(self._on_click_delete)
            # pan/zoom mode in the selected layer, so the click does not paint
            layer = self._layer(WIRES)
            if layer is not None:
                self.viewer.layers.selection.active = layer
                layer.mode = "pan_zoom"
            self._say("Click on a wire to delete it. Press the button again to stop.")
        else:
            if self._on_click_delete in cbs:
                cbs.remove(self._on_click_delete)
            self._say("Deleting finished.")

    def _on_click_delete(self, viewer, event):
        if event.type != "mouse_press" or not self.btn_delete.isChecked():
            return
        y, x = event.position[-2:]
        self.delete_wire_at(x, y)

    def delete_wire_at(self, x, y):
        """Delete the wire under (x, y), in image coordinates."""
        SA = self.SA
        if not self._is_wires():
            return None
        i = SA.wire_at(x, y)
        if i is None:
            self.status.setText("No wire there (click on the center of a colored wire).")
            return None
        before = set(SA.L.nodes)
        SA.remove_wires([i])
        self._deleted_stack.append(i)
        lost = sum(1 for n in before - set(SA.L.nodes) if not isinstance(n, str)) - 1
        self._update_stats()
        self.draw_graph()
        self.status.setText(f"Wire {i} deleted" + (f"; {lost} more wires were left with fewer "
                            "than two contacts and turned gray." if lost > 0 else ".")
                            + " Undo restores it.")
        return i

    def undo_delete(self):
        if not self._is_wires() or not self._deleted_stack:
            return
        i = self._deleted_stack.pop()
        self.SA.restore_wires([i])
        self._update_stats()
        self.draw_graph()
        self.status.setText(f"Wire {i} restored.")

    def restore_deleted(self):
        if not self._is_wires() or not self.SA.removed_wires:
            return
        n = len(self.SA.removed_wires)
        self.SA.restore_wires()
        self._deleted_stack = []
        self._update_stats()
        self.draw_graph()
        self.status.setText(f"{n} deleted wires restored.")

    def _is_wires(self):
        return self.SA is not None and hasattr(self.SA, "wires")

    def draw_graph(self):
        SA = self.SA
        if SA is None:
            return
        view = self.g_view.currentIndex()
        self._remove(WIRES, DANGLING)
        if view == 2:
            if not self._is_wires():
                self._say("The wires view needs the wire-tracing method.", "warning")
                return
            self._remove(EDGES, NODES)
            keep = [n for n in SA.L.nodes if not isinstance(n, str)]
            thick = max(1, int(round(SA.wire_width)))
            kept = set(keep)
            gone = [i for i in range(len(SA.wires)) if i not in kept and i not in SA.removed_wires]
            if gone:
                # detected, but left out of the graph by the cleaning (not on a
                # Vin-Vout path)
                dang = SA.wire_label_image(thickness=thick, wires=gone) > 0
                self.viewer.add_image(dang.astype(np.uint8), name=DANGLING, colormap="gray",
                                      contrast_limits=(0, 2), blending="additive", opacity=0.9)
            lab = SA.wire_label_image(thickness=thick, wires=keep)
            self.viewer.add_labels(lab, name=WIRES, opacity=0.8)
            for name, opacity in ((BINARY, 0.3), (ELECTRODES, 0.25)):
                layer = self._layer(name)
                if layer is not None and layer.opacity > opacity:
                    layer.opacity = opacity
            self.status.setText("Each color is one wire (one node of L). Hover over a wire: "
                                "its label minus 1 is its node id in the .graphml. Gray: "
                                "wires detected but left out (fewer than two contacts).")
            return
        line = view == 1
        if line:
            graph, pos = SA.L, get_line_graph_positions(SA)

            def is_el(n, p):
                if not isinstance(n, tuple):
                    return isinstance(n, str) and n.startswith(p)
                return any(isinstance(m, str) and m.startswith(p) for m in (n[0], n[1]))
        else:
            graph, pos = SA.G, get_node_positions(SA)

            def is_el(n, p):
                return isinstance(n, str) and n.startswith(p)

        nodes = list(graph.nodes)
        index = {n: i for i, n in enumerate(nodes)}
        coords = np.array([[pos[n][1], pos[n][0]] for n in nodes], dtype=float).reshape(-1, 2)
        colors, sizes = [], []
        base = self.g_node_size.value()
        for n in nodes:
            if is_el(n, "Vin_"):
                colors.append("red"); sizes.append(base * 2)
            elif is_el(n, "Vout_"):
                colors.append("blue"); sizes.append(base * 2)
            else:
                colors.append("deepskyblue"); sizes.append(base)

        edges = np.array([[index[u], index[v]] for u, v in graph.edges], dtype=int).reshape(-1, 2)
        vectors = np.zeros((len(edges), 2, 2))
        if len(edges):
            vectors[:, 0] = coords[edges[:, 0]]
            vectors[:, 1] = coords[edges[:, 1]] - coords[edges[:, 0]]

        self._remove(EDGES, NODES)
        self.viewer.add_vectors(vectors, name=EDGES, edge_width=self.g_edge_width.value(),
                                edge_color="magenta" if line else "white")
        try:
            self.viewer.add_points(coords, name=NODES, size=sizes, face_color=colors,
                                   border_width=0)
        except TypeError:                                   # older napari
            self.viewer.add_points(coords, name=NODES, size=sizes, face_color=colors,
                                   edge_width=0)
        # fade the layers underneath so the graph stands out
        for name, opacity in ((BINARY, 0.3), (ELECTRODES, 0.25)):
            layer = self._layer(name)
            if layer is not None and layer.opacity > opacity:
                layer.opacity = opacity
        self.viewer.layers.selection.active = self._layer(NODES)

    def _toggle_skeleton(self, show):
        if not show:
            self._remove(SKELETON)
            return
        if self.SA is None or getattr(self.SA, "skeleton_img", None) is None:
            return
        self._remove(SKELETON)
        self.viewer.add_image(self.SA.skeleton_img.astype(np.uint8), name=SKELETON,
                              colormap="gray", blending="additive", contrast_limits=(0, 1))
        for name in (EDGES, NODES):          # skeleton under the graph
            if name in self.viewer.layers:
                self.viewer.layers.move(self.viewer.layers.index(name), len(self.viewer.layers))

    def save_graph(self):
        if self.SA is None:
            self._say("Extract the graph first.", "warning")
            return
        kind = self.g_save_kind.currentIndex()
        line = kind == 0
        if kind == 2 and not self._is_wires():
            self._say("The segment graph needs wire tracing: the skeleton does not know "
                      "which segments belong to the same wire.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + ".graphml") if self.raw_path else "graph.graphml"
        path, _ = QFileDialog.getSaveFileName(self, "Save graph", default, "GraphML (*.graphml)")
        if path:
            if self._is_wires():
                self.SA.set_pixel_size(self.pixel_size())
            if kind == 2:
                self.SA.save_graph(path, segments=True)
            else:
                self.SA.save_graph(path, save_line_graph=line)
            self._say(f"{('Line', 'Spatial', 'Segment')[kind]} graph saved to {path}.")

    def save_measurements(self):
        if self.SA is None or not self._is_wires():
            self._say("Extract the graph with wire tracing first.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + "_wires.csv") if self.raw_path else "wires.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Save wire measurements", default, "CSV (*.csv)")
        if path:
            self.SA.set_pixel_size(self.pixel_size())
            self.SA.measurement_table(path)
            self._say(f"Measurements of {self.SA.L.number_of_nodes()} wires saved to {path}.")

    def save_figure(self):
        if self.SA is None:
            self._say("Extract the graph first.", "warning")
            return
        default = (os.path.splitext(self.raw_path)[0] + "_graph.png") if self.raw_path else "graph.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", default,
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        import matplotlib.pyplot as plt
        if self.g_view.currentIndex() == 2 and self._is_wires():
            ax = plot_wires_on_image(self.SA, save_path=path, dpi=400)
        elif self.g_view.currentIndex() == 1:
            ax = plot_line_graph_on_image(self.SA, save_path=path, dpi=400)
        else:
            ax = plot_network_on_image(self.SA, save_path=path, dpi=400)
        plt.close(ax.figure)
        self._say(f"Figure saved to {path}.")

    def save_screenshot(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", "view.png", "PNG (*.png)")
        if path:
            self.viewer.screenshot(path, canvas_only=True)
            self._say(f"Screenshot saved to {path}.")


# =============================================================================
#  Entry point
# =============================================================================
class _Splash(QSplashScreen):
    """Small loading window shown while the heavy libraries are imported."""

    def __init__(self):
        pix = QPixmap(520, 170)
        pix.fill(QColor("#262930"))                      # napari's dark background
        p = QPainter(pix)
        p.setPen(QColor("#f0f1f2"))
        font = QFont()
        font.setPointSize(22)
        font.setBold(True)
        p.setFont(font)
        p.drawText(28, 62, "pics2graph")
        font.setPointSize(10)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor("#9da3ae"))
        p.drawText(30, 90, "photomicrograph -> graph")
        p.end()
        super().__init__(pix)
        self._start = time.time()

    def report(self, msg):
        elapsed = time.time() - self._start
        self.showMessage(f"   {msg}   ({elapsed:.0f} s)\n",
                         Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                         QColor("#f0f1f2"))
        QApplication.processEvents()


def _console(msg):
    print(f"[pics2graph {time.time() - _T0:5.1f} s] {msg}", flush=True)


def launch(image_path=None, show=True, report=None):
    """Create the viewer with the pics2graph panel and return (viewer, panel)."""
    report = report or _console
    _load_modules(report)
    report("Opening the window...")
    viewer = napari.Viewer(title="pics2graph", show=show)
    panel = Pics2GraphWidget(viewer)
    viewer.window.add_dock_widget(panel, name="pics2graph", area="right")
    if image_path:
        report(f"Opening {os.path.basename(image_path)}...")
        panel.open_raw(image_path)
    return viewer, panel


def main():
    _console("Starting (the first run after installing or rebooting can take "
             "up to a minute)...")
    app = QApplication.instance() or QApplication(sys.argv)
    splash = _Splash()
    splash.show()
    app.processEvents()

    def report(msg):
        _console(msg)
        splash.report(msg)

    try:
        viewer, _ = launch(sys.argv[1] if len(sys.argv) > 1 else None, report=report)
    except Exception:
        splash.close()
        raise
    splash.finish(viewer.window._qt_window)
    _console("Ready.")
    napari.run()


if __name__ == "__main__":
    main()
