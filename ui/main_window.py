"""Main window for the desktop planner.

Top: a bar with the plan versions and the Plan button. Middle: the map with its tools (or the 3-D
view, or two plans side by side) and the flights in order under it. Right: Result (what the plan
answers, its scans and lines, the ground cell clicked, files) and Setup (DTM, polygon, settings).
"""
import csv
import json
import math
import os
import re

from PySide6.QtCore import Qt, QSettings, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFormLayout, QDoubleSpinBox, QSpinBox, QComboBox, QGroupBox,
    QSplitter, QScrollArea, QFileDialog, QMessageBox, QFrame, QProgressBar,
    QApplication, QAbstractSpinBox, QTabWidget, QStackedWidget, QToolButton, QButtonGroup,
)

from .planning import (PlanParams, compute_plan, load_dtm,
                       scan_lines_for_square_pattern, build_manual_pass,
                       estimate_for_route, polygon_area_m2, MAX_AOI_M2,
                       _pass_altitude, band_pass_altitudes, band_route_altitudes,
                       _LAT_M)
from .collapsible import CollapsibleSection
from .download_terrain import DownloadTerrainDialog
from .flowlayout import FlowLayout
from .geo import from_utm
from .paperc import (CellSource, PaperCPlan, PaperCWorker, density_grid, geojson, planning_job,
                     settings_changed, summary_html, waypoint_rows)
from .paperc_settings import SettingsPanel
from .paperc_viewer import WHOLE, PartChart, PlanTree
from .plan_review import CellCard, FlightBar, VerdictPanel
from .view3d import View3DPanel
from lidarplan import edit as line_edit, gedtm
from lidarplan.export import build_zip
from lidarplan.pipeline import with_home
from .version import __version__
from .route_csv import (_looks_like_wkt, _locate_wkt_column,  # noqa: F401
                        read_route_table, row_segments, write_route_table)

try:
    from .canvasmap import CanvasMap, FAILURE_REASON_STYLE, FAILURE_REASON_LABEL
    _MAPVIEW_ERR = None
except Exception as _e:
    CanvasMap = None
    _MAPVIEW_ERR = str(_e)
    # Qt-free fallback so the summary legend still renders without the map backend.
    FAILURE_REASON_STYLE = {
        "range": ("#8c959f", 130), "shadow": ("#8250df", 120), "thin": ("#ff9900", 95),
    }
    FAILURE_REASON_LABEL = {
        "range": ("Beyond scanner range", "lower AGL or PRR"),
        "shadow": ("Shadow / faces away", "needs a cross-line, or accept"),
        "thin": ("Under target", "lower AGL / tighter spacing"),
    }

from shapely.geometry import (shape as shapely_shape, box as shapely_box,
                              LineString, MultiLineString, Point)
from shapely.wkt import loads as wkt_loads

PULSE_FREQS = (150_000, 300_000, 600_000, 1_200_000, 1_800_000, 2_400_000)

# Passes are always floored at least this far above their highest point. Fixed (not
# exposed in the UI) — it's a safety clearance, not a routine tuning knob.
_MIN_PEAK_CLEARANCE_M = 50.0

def _densify_polyline(xy, step):
    """Sample points along a polyline `xy` [(x,y)] at ~`step` spacing (map units), so a
    two-vertex pass gets enough terrain samples for the altitude rule."""
    if len(xy) < 2 or step <= 0:
        return list(xy)
    out = [xy[0]]
    for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        out.extend((x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
                   for i in range(1, n + 1))
    return out


# Column names a CSV might use to name each polygon.
_NAME_COLUMNS = ('name', 'id', 'fid', 'label', 'title', 'polygon', 'poly', 'area')


def _read_wkt_geoms(path, with_names=False):
    """Geometries from a `.wkt` (plain text, one geometry) or a `.csv` with a WKT column
    (one geometry per row). Raises ValueError with a clear message on failure.

    with_names=True returns [(name, geometry)] instead: the name comes from a CSV column
    such as 'name'/'id' (see _NAME_COLUMNS) when there is one, else None; a .wkt file is
    named after the file."""
    if os.path.splitext(path)[1].lower() != '.csv':
        with open(path, 'r', encoding='utf-8') as f:
            txt = f.read().strip()
        if not txt:
            raise ValueError('File is empty.')
        g = wkt_loads(txt)
        return [(os.path.splitext(os.path.basename(path))[0], g)] if with_names else [g]
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        content = f.read()
    if not content.strip():
        raise ValueError('CSV is empty.')
    lines = content.splitlines()
    parse_err = None
    for delim in (',', ';', '\t', '|'):         # pick the delimiter that yields a WKT column
        rows = [r for r in csv.reader(lines, delimiter=delim)
                if any((c or '').strip() for c in r)]
        if not rows:
            continue
        col, data_rows = _locate_wkt_column(rows)
        if col is None:
            continue
        name_col = None
        if data_rows is not rows:                   # the first row was a header
            hdr = [(h or '').strip().lower() for h in rows[0]]
            name_col = next((hdr.index(n) for n in _NAME_COLUMNS
                             if n in hdr and hdr.index(n) != col), None)
        named = []
        try:
            for r in data_rows:
                v = (r[col] if col < len(r) else '').strip()
                if v:
                    nm = (r[name_col].strip() if name_col is not None and name_col < len(r)
                          else '') or None
                    named.append((nm, wkt_loads(v)))
        except Exception as e:                  # this separator cut the WKT apart (e.g. a
            parse_err = e                       # ';' CSV read with ',') — try the next one
            continue
        if named:
            return named if with_names else [g for _, g in named]
    if parse_err is not None:
        raise ValueError(f'Could not read the WKT in the CSV: {parse_err}')
    raise ValueError('No WKT column found (expected a "WKT"/"geometry" column, or WKT '
                     'text in a column).')


def _read_files(paths, with_names=False):
    """Read several .wkt / .csv files. Returns (geometries — or (name, geometry) pairs with
    with_names — from all of them, problems) where problems = [(file name, reason)] for files
    that couldn't be read (the others still count). With several files, a geometry without a
    name of its own is named after its file: '<file>' or '<file> <n>'."""
    out, problems = [], []
    for path in paths:
        try:
            named = _read_wkt_geoms(path, with_names=True)
        except Exception as e:
            problems.append((os.path.basename(path), str(e).splitlines()[0][:150]))
            continue
        if len(paths) > 1:
            stem = os.path.splitext(os.path.basename(path))[0]
            named = [(nm or (stem if len(named) == 1 else f'{stem} {i}'), g)
                     for i, (nm, g) in enumerate(named, 1)]
        out.extend(named if with_names else [g for _, g in named])
    return out, problems


def _unique_names(items):
    """[(name, x)] with repeated names made unique: 'A', 'A (2)', 'A (3)', …"""
    seen, out = {}, []
    taken = {n for n, _ in items}
    for name, x in items:
        if name in seen:
            k = seen[name]
            while True:
                k += 1
                cand = f'{name} ({k})'
                if cand not in taken:
                    break
            seen[name] = k
            taken.add(cand)
            out.append((cand, x))
        else:
            seen[name] = 1
            out.append((name, x))
    return out


def _polygons_from_named(named):
    """[(name|None, geometry)] -> ([(name, Polygon)], [(name, problem)]). Each Polygon is
    one survey area; a MultiPolygon is split into its parts ('name (1)', 'name (2)', ...);
    invalid rings are repaired with buffer(0); unnamed ones become 'Polygon <n>'."""
    items, bad = [], []
    for k, (name, g) in enumerate(named, 1):
        base = (name or '').strip() or None
        if g.geom_type == 'Polygon':
            parts = [g]
        elif g.geom_type in ('MultiPolygon', 'GeometryCollection'):
            parts = [x for x in g.geoms if x.geom_type == 'Polygon']
        else:
            bad.append((base or f'Row {k}', f'not a polygon ({g.geom_type})'))
            continue
        for j, poly in enumerate(parts, 1):
            if not poly.is_valid:
                poly = poly.buffer(0)
                if poly.geom_type == 'MultiPolygon':        # repaired into pieces: keep the
                    poly = max(poly.geoms, key=lambda q: q.area)   # main one
            nm = (f'{base} ({j})' if base and len(parts) > 1 else base) \
                or f'Polygon {len(items) + 1}'
            if poly.is_empty or poly.geom_type != 'Polygon':
                bad.append((nm, 'empty or invalid polygon'))
            else:
                items.append((nm, poly))
    return items, bad


# Uploaded-line pieces shorter than this (m) after cropping to a polygon are dropped.
_MIN_PIECE_M = 10.0


def _clip_segment(a, b, poly, min_len):
    """The parts of the straight segment a→b inside `poly`, each as ((x, y, z), (x, y, z))
    in a→b direction (z None for 2D input; for 3D, interpolated along the segment at the
    cut points). A concave polygon can cut one segment into several parts; parts shorter
    than `min_len` (map units) are dropped."""
    seg = LineString([(a[0], a[1]), (b[0], b[1])])
    inter = seg.intersection(poly)
    out = []
    for g in getattr(inter, 'geoms', [inter]):
        if g.is_empty or g.geom_type != 'LineString' or g.length < min_len:
            continue
        p0, p1 = g.coords[0], g.coords[-1]
        if math.hypot(p0[0] - a[0], p0[1] - a[1]) > math.hypot(p1[0] - a[0], p1[1] - a[1]):
            p0, p1 = p1, p0                              # keep the a→b direction

        def z_at(q):
            if len(a) < 3 or len(b) < 3:
                return None
            t = seg.project(Point(q[0], q[1]), normalized=True)
            return float(a[2]) + (float(b[2]) - float(a[2])) * t
        out.append(((float(p0[0]), float(p0[1]), z_at(p0)),
                    (float(p1[0]), float(p1[1]), z_at(p1))))
    return out


def _route_pass_pts(route):
    """[(pass_id, [(x, y) start, (x, y) end])] of a route — the selectable passes."""
    groups, order = {}, []
    for w in route:
        pid = w.get('pass_id')
        if pid not in groups:
            order.append(pid)
        groups.setdefault(pid, []).append((w['x'], w['y']))
    return [(pid, [groups[pid][0], groups[pid][-1]]) for pid in order
            if len(groups[pid]) >= 2]


# Per-polygon working state: what each loaded polygon remembers while you work on another.
_SLOT_FIELDS = ('base_result', 'result', 'survey_route', '_edit_undo', '_edit_redo',
                '_route_active', '_route_auto_alt', 'loaded_route', '_route_src',
                '_route_picked', 'paper_plan', '_paper_undo', '_paper_redo', 'home_point',
                '_plans', '_poly_undo', '_poly_redo')


def _empty_slot():
    return {'base_result': None, 'result': None, 'survey_route': [], '_edit_undo': [],
            '_edit_redo': [], '_route_active': False, '_route_auto_alt': False,
            'loaded_route': None, '_route_src': {}, '_route_picked': set(),
            'paper_plan': None, '_paper_undo': [], '_paper_redo': [], 'home_point': None,
            '_plans': [], '_poly_undo': [], '_poly_redo': []}


def _breakable(path):
    """The path with invisible places where a label may wrap it: a Windows path has none of its
    own, and would push the sidebar's contents out of view."""
    return re.sub(r'([\\/_.\- ])', '\\1\u200b', path)


def _hr():
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'LiDAR Drone Route Planner (Civilian) — {__version__}')
        self.resize(1280, 820)

        self.dtm = None
        self.dtm_path = None
        self.is_geo = True
        self.base_result = None          # survey result (route + density estimate)
        self.survey_route = []           # survey waypoints
        self._edit_undo = []             # snapshots of survey_route for undo (route edits)
        self._edit_redo = []             # snapshots for redo
        self.result = None               # current result shown in the UI
        self.drawn_polygon = None        # shapely Polygon drawn on the map
        self._poly_undo, self._poly_redo = [], []       # earlier / undone polygons
        self.loaded_route = None         # operator route from .wkt (list of waypoints), for pass selection
        self._route_auto_alt = False     # loaded route had no Z (altitudes auto-assigned -> band on confirm)
        # Route CSV round-trip: the CSVs of the last route load (every row kept), and per
        # polygon which row/segment each pass came from + which passes were confirmed —
        # so Export CSV can write the original file back with the edits applied.
        self._route_tables = []          # [RouteTable] of the last load
        self._route_rows = {}            # (table, row) -> original geometry
        self._route_gen = 0              # load counter; older keys are ignored
        self._route_src = {}             # pass_id -> (gen, table, row, segment, t0, t1, order)
        self._route_picked = set()       # pass_ids confirmed from the loaded lines
        self._route_active = False       # a confirmed uploaded route is active (Compute re-estimates it)
        self._pending_aoi = None         # AOI loaded before a DTM — crop to it on the next Open DTM
        self._aoi_set = []               # several polygons from one file: [{'name','poly','slot'}]
        self._aoi_active = -1            # index of the polygon being worked on
        self._pending_aoi_set = None     # several polygons loaded before a DTM
        self.paper_plan = None           # finished Paper C plan (PaperCPlan) shown now, or None
        self._paper_undo, self._paper_redo = [], []     # earlier / undone PaperCPlans
        self.home_point = None           # take-off point (x, y) in the DTM's CRS, or None
        self._chart_closed = False       # the user closed the chart: don't open it by itself
        self._plans = []                 # every plan made for this polygon, edits included
        self._view3d = None              # 3-D view, once opened
        self._compare = None             # side-by-side view, once opened
        self._planning_from = None       # (polygon, settings) of the plan being made
        self._keep_view = False          # selecting a part must not move the map
        self._paper_worker = None        # running PaperCWorker, or None
        self._paper_locked = []          # widgets switched off while it runs

        self._build_menu()
        self._build_body()
        self._update_scan_freq()                 # derive the initial scan freq
        self._load_settings()                    # restore last-used params + η
        self._update_workflow()                  # seed the ✓ checklist state
        self.lbl_summary.setText(self._empty_summary_html())   # guided empty state
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)            # indeterminate "busy" bar
        self._progress.setMaximumWidth(170)
        self._progress.hide()
        self.statusBar().addPermanentWidget(self._progress)
        self.btn_cancel = QPushButton('Cancel')  # beside the bar: always in view while planning
        self.btn_cancel.clicked.connect(self._cancel_planning)
        self.btn_cancel.hide()
        self.statusBar().addPermanentWidget(self.btn_cancel)
        self.statusBar().showMessage('Pick an area on the map, or open a DTM, to begin.')

    def _set_busy(self, on, msg=None):
        """Show/hide the busy bar + wait cursor and repaint so it's visible
        before a blocking call."""
        self._progress.setVisible(on)
        if msg:
            self.statusBar().showMessage(msg)
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()
        QApplication.processEvents()

    # ---------------------------------------------------------------- UI build
    def _build_menu(self):
        self.menu_file = m = self.menuBar().addMenu('&File')
        a_dtm = QAction('Open DTM…', self); a_dtm.triggered.connect(self._open_dtm)
        a_get = QAction('Pick area on map…', self); a_get.triggered.connect(self._download_dtm)
        a_wkt = QAction('Load polygons (.wkt/.csv, one or more files)…', self)
        a_wkt.triggered.connect(self._load_wkt_aoi)
        a_route = QAction('Load routes (.wkt/.csv, one or more files)…', self)
        a_route.triggered.connect(self._load_wkt_route)
        self.act_save_route = QAction('Save route (.wkt)…', self)
        self.act_save_route.setEnabled(False)
        self.act_save_route.triggered.connect(self._save_wkt_route)
        a_quit = QAction('Quit', self); a_quit.triggered.connect(self.close)
        m.addAction(a_dtm); m.addAction(a_get); m.addAction(a_wkt); m.addAction(a_route)
        m.addAction(self.act_save_route)
        self.act_flight = QAction('Export flight files (.zip)…', self)
        self.act_flight.triggered.connect(self._export_flight_files)
        self.act_helios = QAction('Export HELIOS++ surveys…', self)
        self.act_helios.triggered.connect(self._export_helios)
        for a in (self.act_flight, self.act_helios):
            a.setEnabled(False); m.addAction(a)
        m.addSeparator(); m.addAction(a_quit)

        # Undo/redo of route edits — keyboard only (Ctrl+Z / Ctrl+Y), no menu. The
        # actions are added to the window so their shortcuts fire application-wide.
        self.act_undo = QAction('Undo', self)
        self.act_undo.setShortcut(QKeySequence.Undo)          # Ctrl+Z
        self.act_undo.triggered.connect(self._undo_edit)
        self.act_redo = QAction('Redo', self)
        self.act_redo.setShortcuts([QKeySequence.Redo,        # Ctrl+Y / Ctrl+Shift+Z
                                    QKeySequence('Ctrl+Shift+Z')])
        self.act_redo.triggered.connect(self._redo_edit)
        self.addAction(self.act_undo); self.addAction(self.act_redo)
        self._update_undo_actions()
        for keys, step in (('Ctrl+Right', 1), ('Ctrl+Left', -1)):
            QShortcut(QKeySequence(keys), self, activated=lambda step=step: self.plan_tree.step(step))

        mv = self.menuBar().addMenu('&View')
        self.act_profile = QAction('Elevation profile', self, checkable=True)
        self.act_profile.setChecked(False)
        self.act_profile.setShortcut('Ctrl+E')
        self.act_profile.toggled.connect(self._toggle_profile)
        self.act_profile.triggered.connect(lambda on: setattr(self, '_chart_closed', not on))
        mv.addAction(self.act_profile)
        self.act_3d = QAction('3-D view', self)
        self.act_3d.setShortcut('Ctrl+3')
        self.act_3d.setEnabled(False)
        self.act_3d.triggered.connect(self._open_3d)
        mv.addAction(self.act_3d)
        mt = self.menuBar().addMenu('&Tools')
        self.act_constant = QAction('Constant-altitude planner', self, checkable=True)
        self.act_constant.setToolTip('The earlier planner: straight passes, each at one altitude. Also used '
                                     'for routes loaded from a file.')
        self.act_constant.toggled.connect(self._on_mode_changed)
        mt.addAction(self.act_constant)

    def _build_body(self):
        top = QSplitter(Qt.Horizontal)
        setup = self._build_sidebar()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.addTab(self._build_summary(), 'Result')
        self.tabs.addTab(setup, 'Setup')
        self.tabs.setCurrentIndex(1)
        # Only the map flexes; the panel can't be collapsed or squeezed narrower than its
        # contents (its scroll areas track the content width).
        top.setChildrenCollapsible(False)
        self.main_split = top

        from .profile import ProfilePanel
        self.profile_panel = ProfilePanel()            # full-width strip below
        self.profile_panel.setVisible(False)           # opened on demand via View menu
        self.profile_panel.passClicked.connect(self._highlight_pass_on_map)
        self.profile_panel.passAltitudeChanged.connect(self._on_pass_altitude_changed)

        outer = QSplitter(Qt.Vertical)                 # map and flights | chart
        outer.addWidget(self._build_centre())
        outer.addWidget(self.profile_panel)
        self.part_chart = PartChart()                  # the same strip for Paper C plans
        self.part_chart.setVisible(False)
        outer.addWidget(self.part_chart)
        outer.setStretchFactor(0, 1)
        outer.setStretchFactor(1, 0)
        outer.setStretchFactor(2, 0)
        outer.setCollapsible(1, True)                  # drag-collapse the profile
        outer.setCollapsible(2, True)
        self.body_splitter = outer
        top.addWidget(outer); top.addWidget(self.tabs)
        top.setStretchFactor(0, 1)
        top.setStretchFactor(1, 0)
        whole = QWidget()
        wl = QVBoxLayout(whole); wl.setContentsMargins(0, 0, 0, 0); wl.setSpacing(0)
        wl.addWidget(self._build_top_bar()); wl.addWidget(top, 1)
        self.setCentralWidget(whole)
        self._on_mode_changed()

    def _build_top_bar(self):
        """Polygon and plan being worked on, the three views, and the Plan button."""
        bar = QWidget(); bar.setObjectName('topbar')
        bar.setStyleSheet('#topbar { background:#16191d; border-bottom:1px solid #2c323a; }')
        row = FlowLayout(bar, spacing=8); row.setContentsMargins(10, 7, 10, 7)
        self.views = QButtonGroup(self); self.views.setExclusive(True)
        self.btn_map, self.btn_3d, self.btn_compare = QToolButton(), QToolButton(), QToolButton()
        for k, (b, text, tip) in enumerate((
                (self.btn_map, 'Map', 'The map'), (self.btn_3d, '3-D view', 'Terrain and flight in 3-D (Ctrl+3)'),
                (self.btn_compare, 'Compare', 'Two plans side by side. Needs two plans of this polygon.'))):
            b.setText(text); b.setToolTip(tip); b.setCheckable(True)
            self.views.addButton(b, k)
        self.btn_map.setChecked(True)
        self.btn_3d.setEnabled(False); self.btn_compare.setEnabled(False)
        self.views.idClicked.connect(self._show_view)
        self.plan_row = QWidget()
        pr = QHBoxLayout(self.plan_row); pr.setContentsMargins(0, 0, 0, 0)
        self.cmb_plan = QComboBox()
        self.cmb_plan.setMinimumWidth(190)
        self.cmb_plan.setToolTip('Every plan made for this polygon since it was opened. Choose one to go back to it.')
        self.cmb_plan.activated.connect(self._show_version)
        pr.addWidget(self.cmb_plan)
        self.plan_row.setVisible(False)
        for w in (self.aoi_row, self.btn_map, self.btn_3d, self.btn_compare, self.plan_row, self.btn_compute):
            row.addWidget(w)
        return bar

    def _build_centre(self):
        box = QWidget()
        v = QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        self.centre = QStackedWidget()
        self.centre.addWidget(self._build_map())
        v.addWidget(self.centre, 1)
        self.flight_bar = FlightBar()
        self.flight_bar.scanPicked.connect(lambda i: self.plan_tree.select(('scan', i)))
        self.flight_bar.droneMoved.connect(self._on_drone_moved)
        v.addWidget(self.flight_bar)
        return box

    def _show_view(self, k):
        """0 = map, 1 = 3-D, 2 = compare. Falls back to the map when there is nothing to show."""
        if k == 1 and self.paper_plan is not None:
            if self._view3d is None:
                self._view3d = View3DPanel()
                self.centre.addWidget(self._view3d)
            key = self.plan_tree.key()
            self._view3d.set_plan(self.paper_plan, None if key == WHOLE else key[1])
            page = self._view3d
        elif k == 2 and len(self._plans) > 1:
            if self._compare is None:
                from .compare import ComparePanel
                self._compare = ComparePanel()
                self.centre.addWidget(self._compare)
            page = self._compare
        else:
            k, page = 0, self.centre.widget(0)
        self.views.button(k).setChecked(True)
        self.centre.setCurrentWidget(page)
        if k == 2:
            self._compare.set_plans(self.dtm, self._plans, self.paper_plan)
        self.flight_bar.setVisible(self.paper_plan is not None and k != 2)

    def _on_drone_moved(self, at, text):
        res = self.paper_plan
        if self.mapview is not None:
            xy = None if at is None or res is None else [float(c) for c in res.plan.T.to_src(at[0], at[1])]
            self.mapview.show_drone(xy, text)
        if self._view3d is not None and self._view3d.isVisible():
            self._view3d.show_drone(at)

    def _build_sidebar(self):
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setSpacing(10)
        v.setContentsMargins(12, 12, 12, 12)

        # ── Data ── (workflow step ①; titles get a ✓ via _update_workflow)
        self.gb_data = gb_data = QGroupBox('① Data')
        dl = QVBoxLayout(gb_data)
        self.lbl_dtm = QLabel('DTM: (none)'); self.lbl_dtm.setWordWrap(True)
        dtm_row = QHBoxLayout()
        b_dtm = QPushButton('Open DTM…'); b_dtm.clicked.connect(self._open_dtm)
        b_dtm_clear = QPushButton('Clear'); b_dtm_clear.clicked.connect(self._clear_dtm)
        dtm_row.addWidget(b_dtm); dtm_row.addWidget(b_dtm_clear)
        self.btn_get_dtm = QPushButton('Pick area on map…')
        self.btn_get_dtm.setToolTip('Draw the polygon on a street map and get open 30 m terrain (GEDTM30) for it. '
                                    'Needs internet.')
        self.btn_get_dtm.clicked.connect(self._download_dtm)
        dl.addWidget(self.lbl_dtm); dl.addLayout(dtm_row); dl.addWidget(self.btn_get_dtm)
        v.addWidget(gb_data)

        # ── AOI ── (workflow step ②)
        self.gb_aoi = gb_aoi = QGroupBox('② Survey area')
        al = QVBoxLayout(gb_aoi)
        self.lbl_aoi = QLabel('Draw a polygon on the map.')
        self.lbl_aoi.setWordWrap(True); self.lbl_aoi.setStyleSheet('color:#888;')
        b_enter_aoi = QPushButton('Enter coordinates…')
        b_enter_aoi.clicked.connect(self._enter_aoi_coords)
        b_clear_aoi = QPushButton('Clear drawn polygon')
        b_clear_aoi.clicked.connect(self._clear_aoi)
        # several polygons from one file: pick which one to work on (hidden otherwise)
        self.aoi_row = QWidget()
        ar = QHBoxLayout(self.aoi_row); ar.setContentsMargins(0, 0, 0, 0)
        ar.addWidget(QLabel('Polygon'))
        self.cmb_aoi = QComboBox()
        self.cmb_aoi.setToolTip('Polygons from the loaded file. Each keeps its own route, '
                                'results and edits while you work on another.')
        self.cmb_aoi.currentIndexChanged.connect(self._switch_aoi)
        ar.addWidget(self.cmb_aoi, 1)
        self.aoi_row.setVisible(False)
        al.addWidget(self.lbl_aoi)
        al.addWidget(b_enter_aoi); al.addWidget(b_clear_aoi)
        v.addWidget(gb_aoi)

        # shown while the earlier planner is on (Tools menu, or a loaded route)
        self.gb_mode = QGroupBox('Constant-altitude planner')
        ml = QVBoxLayout(self.gb_mode)
        note = QLabel('Straight passes, each at one altitude.'); note.setWordWrap(True)
        b_back = QPushButton('Back to the terrain planner')
        b_back.clicked.connect(lambda: self._set_mode('paperc'))
        ml.addWidget(note); ml.addWidget(b_back)
        self.gb_mode.setVisible(False)
        v.addWidget(self.gb_mode)

        self.gb_paper = QGroupBox('③ Settings')
        pl = QVBoxLayout(self.gb_paper)
        self.settings_panel = SettingsPanel()
        self.settings_panel.changed.connect(self._sync_stale)
        pl.addWidget(self.settings_panel)
        self.lbl_home = QLabel('Home point: not set'); self.lbl_home.setWordWrap(True)
        self.lbl_home.setToolTip('Where the drone takes off and lands. Needed for flight files and '
                                 'for checking the battery time.')
        home_row = QHBoxLayout()
        self.btn_home = QPushButton('Set on map'); self.btn_home.setCheckable(True)
        self.btn_home.clicked.connect(self._pick_home)
        self.btn_home_clear = QPushButton('Clear')
        self.btn_home_clear.clicked.connect(lambda: self._set_home(None))
        home_row.addWidget(self.btn_home); home_row.addWidget(self.btn_home_clear)
        pl.addWidget(self.lbl_home); pl.addLayout(home_row)
        self.gb_paper.setVisible(False)
        v.addWidget(self.gb_paper)

        # ── Flight ── (workflow step ③)
        self.gb_flight = gb_flight = QGroupBox('③ Flight')
        fl = QFormLayout(gb_flight)
        fl.setRowWrapPolicy(QFormLayout.WrapLongRows)          # field drops under label
        fl.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)  # when the pane is narrow
        self.sp_alt = self._dspin(1, 1000, 100, ' m', 5)
        self.sp_overlap = self._dspin(20, 50, 20, ' %', 1)
        fl.addRow('Altitude AGL', self.sp_alt)
        fl.addRow('Overlap', self.sp_overlap)
        v.addWidget(gb_flight)

        # ── Scanner & density ── (workflow step ④) — routine knobs up top, the
        # set-once scanner internals tucked behind an "Advanced" disclosure.
        self.gb_scan = gb_scan = QGroupBox('④ Scanner & density')
        scl = QFormLayout(gb_scan)
        scl.setRowWrapPolicy(QFormLayout.WrapLongRows)
        scl.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.sp_minpts = QSpinBox(); self.sp_minpts.setRange(1, 100000); self.sp_minpts.setValue(100)
        self.sp_speed = self._dspin(0.1, 50, 6.0, ' m/s', 0.5)
        self.cmb_pulse = QComboBox()
        for f in PULSE_FREQS:
            self.cmb_pulse.addItem(f'{f:,}', f)
        self.cmb_pulse.setCurrentText('600,000')
        # Scan freq is DERIVED for a square point pattern from AGL/speed/PRR/FOV,
        # not entered: read-only + locked, and recomputed whenever those change.
        self.sp_scanfreq = self._dspin(1, 5000, 224.4, ' Hz', 10)
        self.sp_scanfreq.setReadOnly(True)
        self.sp_scanfreq.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_scanfreq.setToolTip(
            'Derived for a square (isotropic) point pattern from AGL, speed, pulse '
            'rate and FOV, clamped to the mirror’s 50–400 lines/s (locked).')
        self.cmb_pulse.currentIndexChanged.connect(self._update_scan_freq)
        self.sp_alt.valueChanged.connect(self._update_scan_freq)
        self.sp_speed.valueChanged.connect(self._update_scan_freq)
        scl.addRow('Min points / m²', self.sp_minpts)
        scl.addRow('Drone speed', self.sp_speed)

        self.scan_advanced = CollapsibleSection('Advanced')
        adv = QFormLayout()
        adv.setContentsMargins(0, 2, 0, 0)
        adv.setRowWrapPolicy(QFormLayout.WrapLongRows)
        adv.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        adv.addRow('Pulse freq', self.cmb_pulse)
        adv.addRow('Scan freq (auto)', self.sp_scanfreq)
        adv.addRow(QLabel('FOV fixed at 100° (±50°)'))
        self.scan_advanced.set_content_layout(adv)
        scl.addRow(self.scan_advanced)
        v.addWidget(gb_scan)

        self.btn_compute = QPushButton('Compute Route')
        self.btn_compute.setObjectName('primary')
        self.btn_compute.setEnabled(False)
        self.btn_compute.clicked.connect(self._compute)

        v.addStretch(1)

        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        # Adaptive: form rows wrap the field under the label when narrow, so the panel
        # can compress a long way; the floor is the content's OWN minimum width (which
        # scales with the font/DPI, not a hard-coded number) plus the scrollbar. With
        # the horizontal scrollbar off and a non-collapsible splitter, the pane is
        # exactly as wide as its contents need — never clipping, never scrolling
        # sideways — and the map absorbs any width the results panel gives up.
        self.sidebar_scroll = scroll
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sb_w = scroll.verticalScrollBar().sizeHint().width()
        # Floor = content's own minimum (DPI-aware) + scrollbar + a little comfort
        # padding. The 3-pane splitter opens each side panel at its minimum, so this
        # padding is also the sidebar's opening width — a touch roomier than a tight fit.
        # Measure with the Advanced disclosure EXPANDED so its (wider) rows are counted:
        # a hidden child contributes nothing to the size hint, so measuring collapsed
        # would let the floor clip the advanced rows when the user opens them later.
        self.scan_advanced.set_expanded(True)
        width = panel.minimumSizeHint().width() + 44
        self.scan_advanced.set_expanded(False)
        # the same for the Paper C mode, with every settings section open
        was_open = {k: x.toggle.isChecked() for k, x in self.settings_panel.sections.items()}
        for x in self.settings_panel.sections.values():
            x.set_expanded(True)
        for g, on in ((self.gb_flight, False), (self.gb_scan, False), (self.gb_paper, True)):
            g.setVisible(on)
        width = max(width, panel.minimumSizeHint().width() + 8)
        for g, on in ((self.gb_flight, True), (self.gb_scan, True), (self.gb_paper, False)):
            g.setVisible(on)
        for k, x in self.settings_panel.sections.items():
            x.set_expanded(was_open[k])
        scroll.setMinimumWidth(width + sb_w)
        return scroll

    def _dspin(self, lo, hi, val, suffix, step):
        s = QDoubleSpinBox(); s.setRange(lo, hi); s.setValue(val)
        s.setSuffix(suffix); s.setSingleStep(step)
        return s

    def _update_scan_freq(self):
        """Derive the scan (mirror) line rate for an isotropic 'square' point pattern
        from the current flight geometry — scan = sqrt(v·PRR / (2·AGL·tanθ)), clamped
        to the datasheet 50–400 lines/s. Tracks AGL, speed and pulse rate; replaces
        the old fixed nominal anchor."""
        half = 100.0 / 2.0                       # FOV fixed at 100° (±50°)
        self.sp_scanfreq.setValue(scan_lines_for_square_pattern(
            self.cmb_pulse.currentData(), self.sp_alt.value(), half,
            self.sp_speed.value()))

    # -------------------------------------------------------- settings persistence
    def _settings(self):
        # per-user store (Windows registry HKCU); survives restarts on the air-gapped
        # machine. Only planning PARAMETERS + calibration are persisted, not the DTM/
        # AOI mission state (which belongs to a mission, not to preferences).
        return QSettings('AutoRoutePlanning', 'RoutePlannerCivilian')

    def _save_settings(self):
        s = self._settings()
        s.setValue('flight/agl', self.sp_alt.value())
        s.setValue('flight/overlap', self.sp_overlap.value())
        s.setValue('scan/min_points', self.sp_minpts.value())
        s.setValue('scan/speed', self.sp_speed.value())
        s.setValue('scan/pulse_freq', self.cmb_pulse.currentData())
        s.setValue('window/geometry', self.saveGeometry())
        self.settings_panel.save(s)

    def _load_settings(self):
        s = self._settings()
        self.sp_alt.setValue(s.value('flight/agl', self.sp_alt.value(), type=float))
        self.sp_overlap.setValue(
            s.value('flight/overlap', self.sp_overlap.value(), type=float))
        self.sp_minpts.setValue(
            s.value('scan/min_points', self.sp_minpts.value(), type=int))
        self.sp_speed.setValue(s.value('scan/speed', self.sp_speed.value(), type=float))
        pf = s.value('scan/pulse_freq', self.cmb_pulse.currentData(), type=int)
        idx = self.cmb_pulse.findData(pf)
        if idx >= 0:
            self.cmb_pulse.setCurrentIndex(idx)           # re-derives the scan freq
        self.settings_panel.load(s)
        geo = s.value('window/geometry')
        if geo is not None:
            self.restoreGeometry(geo)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_fitted_to_screen', False):     # once, on first show
            self._fitted_to_screen = True
            self._fit_to_screen()

    def _fit_to_screen(self, avail=None):
        """Keep the whole window on the screen it opens on: never larger than the screen's
        free area (taskbar excluded) and moved back on-screen if its saved position isn't
        (e.g. it was last used on a bigger or since-disconnected monitor, or at a different
        Windows scaling). `avail` (a QRect) overrides the screen area — for tests."""
        if self.isMaximized() or self.isFullScreen():
            return
        if avail is None:
            scr = self.screen() or QApplication.primaryScreen()
            if scr is None:
                return
            avail = scr.availableGeometry()
        frame, inner = self.frameGeometry(), self.geometry()
        dw, dh = frame.width() - inner.width(), frame.height() - inner.height()  # title bar
        w = min(self.width(), avail.width() - dw)
        h = min(self.height(), avail.height() - dh)
        self.resize(max(w, self.minimumSizeHint().width()), max(h, 1))
        w, h = self.width() + dw, self.height() + dh
        x = min(max(frame.x(), avail.left()), avail.right() + 1 - w)
        y = min(max(frame.y(), avail.top()), avail.bottom() + 1 - h)
        self.move(max(x, avail.left()), max(y, avail.top()))

    def closeEvent(self, event):
        self._save_settings()
        self.flight_bar.stop()
        if self._paper_worker is not None:       # stop planning; a live QThread can't be destroyed
            self._paper_worker.cancel()
            self.hide()
            self._paper_worker.wait()
        if self.mapview is not None:
            self.mapview.terrain.close()
        if self._compare is not None:
            self._compare.close_maps()
        super().closeEvent(event)

    def _build_map(self):
        # Native Qt map canvas (offline) — DTM relief, draw the AOI here.
        if CanvasMap is not None:
            self.mapview = CanvasMap()
            self.mapview.polygonDrawn.connect(self._on_polygon_drawn)
            self.mapview.passDrawn.connect(self._on_pass_drawn)
            m = self.mapview
            m.message.connect(lambda t: self.statusBar().showMessage(t))
            m.lineClicked.connect(self._on_line_clicked)
            m.cellPicked.connect(self._on_cell_picked)
            m.colourChanged.connect(lambda _: self._draw_part(self.plan_tree.key()))
            m.homeTool.connect(self._home_tool)
            m.undoAsked.connect(self._undo_edit)
            m.redoAsked.connect(self._redo_edit)
            self.mapview.passesConfirmed.connect(self._confirm_selected_passes)
            self.mapview.passEditDelete.connect(self._on_edit_delete)
            self.mapview.passEditGeom.connect(self._on_edit_geom)
            self.mapview.passEditSplit.connect(self._on_edit_split)
            self.mapview.curveSelected.connect(self._on_curve_selected)
            self.mapview.curveDragged.connect(self._on_curve_dragged)
            self.mapview.curveDelete.connect(self._delete_line)
            self.mapview.curve_preview = self._curve_preview
            self.mapview.homePicked.connect(self._on_home_picked)
            return self.mapview
        self.mapview = None
        return self._stub('🗺  Map canvas failed to load.\n' + (_MAPVIEW_ERR or ''))

    def _build_summary(self):
        panel = QWidget(); sv = QVBoxLayout(panel)
        sv.setContentsMargins(12, 10, 12, 12); sv.setSpacing(8)
        self.verdict = VerdictPanel()            # is it safe, is the data good, how long, checks
        self.verdict.setVisible(False)
        self.verdict.goTo.connect(self._go_to)
        self.verdict.planAgain.connect(self._compute)
        self.verdict.useInputs.connect(self._use_plan_inputs)
        self.lbl_summary = QLabel('Compute a route to see results.')
        self.lbl_summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_summary.setTextFormat(Qt.RichText)
        self.lbl_summary.setWordWrap(True)
        self.cell_card = CellCard()              # the ground cell clicked on the map
        self.cell_card.closed.connect(lambda: self.mapview.pin_cell(None))
        self.cell_card.zoomAsked.connect(lambda: self.mapview.zoom_to_cell(self.mapview.pinned))
        self.plan_tree = PlanTree()              # scans and lines of a Paper C plan
        self.plan_tree.setVisible(False)
        self.plan_tree.selected.connect(self._on_part_selected)
        self.plan_tree.speedSet.connect(self._set_line_speed)
        self.plan_tree.liftSet.connect(self._set_line_lift)
        self.plan_tree.deleteLine.connect(self._delete_line)
        for w in (self.verdict, self.cell_card, self.plan_tree, self.lbl_summary):
            sv.addWidget(w)

        self.gb_exp = gb_exp = QGroupBox('Export lines'); el = QHBoxLayout(gb_exp)
        self.btn_geojson = QPushButton('GeoJSON'); self.btn_geojson.setEnabled(False)
        self.btn_geojson.clicked.connect(self._export_geojson)
        self.btn_csv = QPushButton('CSV'); self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self._export_csv)
        el.addWidget(self.btn_geojson); el.addWidget(self.btn_csv)
        self.gb_exp_paper = QGroupBox('Plan files')
        xl = QVBoxLayout(self.gb_exp_paper)
        self.btn_flight = QPushButton('Flight files…')
        self.btn_flight.setToolTip('One QGroundControl .plan and one JSON per scan, and a KML for '
                                   'Google Earth. Needs a home point.')
        self.btn_flight.clicked.connect(self._export_flight_files)
        self.btn_helios = QPushButton('HELIOS++ surveys…')
        self.btn_helios.setToolTip('Simulation input: a terrain mesh and one survey per scan.')
        self.btn_helios.clicked.connect(self._export_helios)
        for b in (self.btn_flight, self.btn_helios):
            b.setEnabled(False); xl.addWidget(b)
        self.gb_exp_paper.setVisible(False)
        sv.addWidget(self.gb_exp_paper); sv.addWidget(gb_exp)
        sv.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # wrap, don't scroll sideways
        scroll.setMinimumWidth(330)
        self.result_scroll = scroll
        return scroll

    def _update_workflow(self):
        """Flip the ✓ on the numbered workflow groups as each step is satisfied, so
        the sidebar reads as a checklist of where you are."""
        self.gb_data.setTitle('① Data ✓' if self.dtm is not None else '① Data')
        self.gb_aoi.setTitle('② Survey area ✓' if self.drawn_polygon is not None
                             else '② Survey area')

    def _empty_summary_html(self):
        """A guided placeholder for the results panel before a route exists: the
        three gating steps, with done ones checked and the next one highlighted."""
        steps = [('Pick an area on the map, or open a DTM', self.dtm is not None),
                 ('Draw a survey area', self.drawn_polygon is not None),
                 ('Compute the route', False)]
        cur = next((i for i, (_, done) in enumerate(steps) if not done), len(steps))
        nums = ['①', '②', '③']
        out = ['<div style="color:#8b96a3;">Get started</div>',
               '<table cellspacing=5 style="margin-top:6px;">']
        for i, (name, done) in enumerate(steps):
            if done:
                mark, color = '✓', '#4f9d7a'
            elif i == cur:
                mark, color = '→', '#e3e6e9'
            else:
                mark, color = '', '#74808c'
            out.append(f'<tr><td style="color:{color};">{nums[i]}</td>'
                       f'<td style="color:{color};">{name}</td>'
                       f'<td style="color:{color};">{mark}</td></tr>')
        out.append('</table>')
        return ''.join(out)

    def _stub(self, text):
        w = QWidget(); l = QVBoxLayout(w)
        lab = QLabel(text); lab.setAlignment(Qt.AlignCenter)
        lab.setStyleSheet('color:#888; font-size:15px;')
        l.addStretch(1); l.addWidget(lab); l.addStretch(1)
        return w

    # ---------------------------------------------------------------- actions
    def _open_dtm(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open DTM', '', 'GeoTIFF (*.tif *.tiff);;All files (*)')
        if not path:
            return
        if not self._pending_aoi_set and not self._confirm_discard_set():
            return
        self._open_dtm_file(path)

    def _download_dtm(self):
        """Draw a polygon on a street map and open the terrain around it. A polygon loaded or
        drawn before is kept if no new one is drawn."""
        drawn, polys, crs = None, [], None
        if self._pending_aoi_set:
            polys = [p for _, p in self._pending_aoi_set]
        elif self._pending_aoi is not None:
            polys = [self._pending_aoi]
        elif self.dtm is not None and self.drawn_polygon is not None:
            drawn, crs = self.drawn_polygon, self.dtm.src.crs
            polys = [drawn]
        dlg = DownloadTerrainDialog(polys, crs, self._settings(), self)
        if dlg.exec() != DownloadTerrainDialog.Accepted:
            return
        if not self._pending_aoi_set and not self._confirm_discard_set():
            return
        if dlg.polygon is not None:
            self._pending_aoi, self._pending_aoi_set = dlg.polygon, None
        elif drawn is not None:
            self._pending_aoi = drawn
        if self._open_dtm_file(dlg.path) and gedtm.below_floor(dlg.path):
            QMessageBox.warning(
                self, 'Terrain', 'Part of this area is lower than '
                f'{gedtm.FLOOR_M:.0f} m. Around the Dead Sea this model stops near -320 m, so its '
                'heights there can be about 100 m too high.\n\nDo not fly a plan made from it '
                'there: use a better DTM.')

    def _open_dtm_file(self, path):
        """Open a DTM file, at the polygon if one is waiting. True if it opened."""
        try:
            self.dtm = load_dtm(path)
        except Exception as e:
            QMessageBox.critical(self, 'DTM error', str(e)); return False
        self.dtm_path = path
        self.home_point = None; self._show_home_label()
        crs = self.dtm.src.crs
        self.is_geo = crs.is_geographic if crs else True
        w, h = self.dtm.src.width, self.dtm.src.height     # native size (array may be windowed)
        self.lbl_dtm.setText(f'DTM: {_breakable(path)}\n{w}×{h} px · CRS {crs}')
        self.lbl_dtm.setToolTip(path)
        self.loaded_route = None; self._set_route_mode(False)
        self._poly_undo, self._poly_redo = [], []
        self._clear_results()
        pending_set, self._pending_aoi_set = self._pending_aoi_set, None
        self._clear_aoi_set()
        if pending_set:                           # several polygons were loaded first
            if not self._start_aoi_set(pending_set):
                self._open_dtm_full()
        elif self._pending_aoi is not None:
            poly, self._pending_aoi = self._pending_aoi, None
            self._open_dtm_cropped(poly)
        else:
            self._open_dtm_full()
        return True

    def _open_dtm_full(self):
        """Show the whole-extent overview (default DTM view)."""
        self.drawn_polygon = None
        self.btn_compute.setEnabled(False)
        self.lbl_aoi.setText('Draw a polygon on the map.')
        self._refresh_map()
        self.statusBar().showMessage('DTM loaded. Draw a polygon on the map, then Plan.')

    def _open_dtm_cropped(self, poly):
        """Render the just-opened DTM cropped to a pending AOI instead of the whole extent
        — reads only that window, so a giga-pixel DTM opens without the slow full-extent
        scan. Falls back to the full view if the AOI doesn't fit the DTM."""
        b = self.dtm.src.bounds
        area = polygon_area_m2(poly, self.is_geo)
        if not poly.intersects(shapely_box(b.left, b.bottom, b.right, b.top)):
            QMessageBox.warning(
                self, 'Polygon', 'The loaded polygon does not overlap this DTM — showing the full '
                'extent. Its coordinates must be in the DTM CRS.')
            self._open_dtm_full(); return
        if area > MAX_AOI_M2:
            QMessageBox.warning(
                self, 'Polygon', f'The loaded polygon is {area / 1e6:.2f} km² — over the '
                f'{MAX_AOI_M2 / 1e6:.0f} km² limit; showing the full extent.')
            self._open_dtm_full(); return
        self.drawn_polygon = poly
        self._set_busy(True, 'Cropping the DTM to the polygon…')
        try:
            self.mapview.set_dtm(self.dtm, self.dtm_path, focus_polygon=poly)
            self.mapview.set_aoi_polygon(list(poly.exterior.coords))
        finally:
            self._set_busy(False)
        self._sync_focus_button()
        self.btn_compute.setEnabled(True)
        self.lbl_aoi.setText('✓ polygon loaded.')
        self.statusBar().showMessage('DTM opened at the polygon.')

    def _clear_dtm(self):
        """Drop the loaded DTM (and the AOI/results that depend on it) and blank the
        map."""
        if not self._confirm_discard_set():
            return
        self._clear_aoi_set()
        self.dtm = None; self.dtm_path = None
        self.is_geo = True
        self.drawn_polygon = None
        self._poly_undo, self._poly_redo = [], []
        self.loaded_route = None; self._set_route_mode(False)
        self.lbl_dtm.setText('DTM: (none)')
        self.lbl_aoi.setText('Draw a polygon on the map.')
        self.btn_compute.setEnabled(False)
        self._clear_results()
        if self.mapview is not None:
            self.mapview.clear()
        self.statusBar().showMessage('Pick an area on the map, or open a DTM, to begin.')

    def _enter_aoi_coords(self):
        """Set the AOI from manually-typed vertices instead of drawing on the map."""
        if self.dtm is None:
            QMessageBox.information(self, 'Polygon', 'Open a DTM first.'); return
        from PySide6.QtWidgets import QDialog, QPlainTextEdit, QDialogButtonBox
        dlg = QDialog(self); dlg.setWindowTitle('Enter polygon')
        lay = QVBoxLayout(dlg)
        info = QLabel('One vertex per line as  <b>easting, northing</b>  (UTM 36N, '
                      'matching the map readout). At least 3 vertices; the polygon is '
                      'closed automatically.')
        info.setWordWrap(True); info.setTextFormat(Qt.RichText)
        txt = QPlainTextEdit()
        txt.setPlaceholderText('500000, 3450000\n500500, 3450000\n'
                               '500500, 3450500\n500000, 3450500')
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        lay.addWidget(info); lay.addWidget(txt); lay.addWidget(bb)
        dlg.resize(360, 320)
        if dlg.exec() != QDialog.Accepted:
            return
        coords = self._parse_coords(txt.toPlainText())
        if coords is None:
            return
        geom = {'type': 'Polygon', 'coordinates': [coords + [coords[0]]]}
        self.mapview.set_aoi_polygon(coords)
        self._on_polygon_drawn(geom)
        self.lbl_aoi.setText('✓ polygon set from entered coordinates.')

    def _parse_coords(self, text):
        """Parse 'easting, northing' (UTM 36N) lines into a list of [lon, lat] vertices
        in the DTM frame, or None."""
        crs = self.dtm.src.crs if self.dtm is not None else None
        coords = []
        for ln in text.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.replace(',', ' ').split()
            if len(parts) < 2:
                QMessageBox.warning(self, 'Polygon',
                                    f'Bad line: "{ln}"\nUse: easting, northing')
                return None
            try:
                easting, northing = float(parts[0]), float(parts[1])
            except ValueError:
                QMessageBox.warning(self, 'Polygon', f'Not numbers: "{ln}"')
                return None
            lon, lat = from_utm(crs, easting, northing)
            coords.append([lon, lat])
        if len(coords) < 3:
            QMessageBox.warning(self, 'Polygon', 'Enter at least 3 vertices.')
            return None
        return coords

    def _load_wkt_aoi(self):
        """Load AOI polygon(s) from a .wkt file or a .csv with a WKT column (coordinates in
        the DTM's CRS). ONE polygon becomes the survey area (map focused on it). SEVERAL
        (e.g. one per CSV row) are all kept and you choose which to work on — each keeps its
        own route, results and edits when you switch. Without a DTM, remember them and
        crop to the (first) polygon on the next Open DTM."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Load polygons — select one or more files', '',
            'WKT or CSV (*.wkt *.csv *.txt);;All files (*)')
        if not paths:
            return
        named, problems = _read_files(paths, with_names=True)
        items, bad = _polygons_from_named(named)
        items = _unique_names(items)
        bad = [(f, f'could not read the file ({why})') for f, why in problems] + bad
        if not items:
            msg = 'No polygon found in the file' + ('s.' if len(paths) > 1 else '.')
            if problems:
                msg += '\n\n' + '\n'.join(f'  • {f}: {why}' for f, why in problems)
            QMessageBox.warning(self, 'Polygon', msg); return
        src = os.path.basename(paths[0]) if len(paths) == 1 else f'{len(paths)} files'
        if not self._confirm_discard_set():
            return
        if len(items) > 1:
            if self.dtm is None:
                self._warn_unusable(bad)
                self._pending_aoi_set, self._pending_aoi = items, None
                self.lbl_aoi.setText(f'{len(items)} polygons loaded from {src} — open a DTM '
                                     f'to start working on them.')
                self.statusBar().showMessage(
                    f'{len(items)} polygons stored. File > Open DTM to start on the first one.')
                return
            self._clear_aoi_set()
            self._start_aoi_set(items, bad)
            return
        # ── a single polygon ──
        self._clear_aoi_set(); self._pending_aoi_set = None
        self._warn_unusable(bad)
        poly = items[0][1]
        if self.dtm is None:
            # No DTM yet — remember it; Open DTM will crop to it (CRS is checked then).
            self._pending_aoi = poly
            self.lbl_aoi.setText('Polygon loaded — open a DTM to crop straight to it.')
            self.statusBar().showMessage(
                'Polygon stored. File > Open DTM to render only this area (skips the full map).')
            return
        # WKT carries no CRS, so its coordinates must be in the DTM's frame; require overlap.
        b = self.dtm.src.bounds
        if not poly.intersects(shapely_box(b.left, b.bottom, b.right, b.top)):
            QMessageBox.warning(
                self, 'Polygon', 'The polygon does not overlap the DTM.\nIts coordinates '
                'must be in the same CRS as the DTM.'); return
        # Reuse the drawn-polygon path: applies the area cap, sets state, enables Compute.
        ext = [list(c) for c in poly.exterior.coords]
        if not self._on_polygon_drawn({'type': 'Polygon', 'coordinates': [ext]}):
            return
        self._render_map(focus=True)
        self.statusBar().showMessage(f'Polygon loaded from {src}.')

    def _load_wkt_route(self):
        """Load an operator-built route from a .wkt or a .csv with a WKT column (each
        LINESTRING = one pass). If vertices carry Z, that's the flight altitude; a 2D
        route gets automatic altitudes the same way the planner does (mean terrain + the
        sidebar AGL, floored to clear the pass's peak). Draw the passes; the operator
        clicks the relevant ones and Confirm runs the density estimate over the CURRENT
        AOI exactly like an auto-computed plan. Requires an AOI first; coords in DTM CRS."""
        if self.dtm is None:
            QMessageBox.information(self, 'Route', 'Open a DTM first.'); return
        if self.drawn_polygon is None:
            QMessageBox.information(
                self, 'Route', 'Set a polygon first (draw one, or Load polygon), then load a '
                'route to estimate inside it.'); return
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Load routes — select one or more files', '',
            'WKT or CSV (*.wkt *.csv *.txt);;All files (*)')
        if not paths:
            return
        # CSVs are read keeping every row (for Export CSV); .wkt files as plain geometry.
        items, problems, tables = [], [], []           # items: (geometry, (table, row) | None)
        for path in paths:
            try:
                if os.path.splitext(path)[1].lower() == '.csv':
                    table, rows = read_route_table(path)
                    items += [(g, (len(tables), ri)) for ri, g in rows]
                    tables.append(table)
                else:
                    items += [(g, None) for g in _read_wkt_geoms(path)]
            except Exception as e:
                problems.append((os.path.basename(path), str(e).splitlines()[0][:150]))
        geoms = [g for g, _ in items]
        if problems:
            listing = '\n'.join(f'  • {f}: {why}' for f, why in problems)
            if not geoms:
                QMessageBox.critical(self, 'Route', f'Could not read the file(s):\n\n{listing}')
                return
            QMessageBox.warning(self, 'Route', f'Some files could not be read and were left '
                                               f'out:\n\n{listing}')
        src = os.path.basename(paths[0]) if len(paths) == 1 else f'{len(paths)} files'
        # Every straight segment of every line: LINESTRINGs, and the parts of
        # MULTILINESTRINGs (a route CSV may put one MULTILINESTRING in a row, or one
        # LINESTRING per row). Each remembers its CSV row + segment number, if any.
        gen = self._route_gen + 1
        segments = []                                    # (a, b, (gen, table, row, seg) | None)
        for g, where in items:
            for k, (a, b) in enumerate(row_segments(g)):
                segments.append((a, b, (gen, *where, k) if where is not None else None))
        if not segments:
            QMessageBox.warning(self, 'Route', 'No line passes found in the file.')
            return
        # Each straight segment (vertex A -> vertex B) is one selectable pass, CROPPED to
        # the polygon: the part inside is kept, the rest dropped. With several polygons
        # loaded, every polygon gets the parts of the lines inside it — the current one
        # shows them now, the others keep theirs for when you switch. 3D -> vertex Z is
        # the flight altitude (interpolated at a cut); 2D -> automatic altitude per pass
        # (mean terrain + sidebar AGL, floored to clear the pass peak), as the planner does.
        have_z = all(g.has_z for g, _ in items
                     if g.geom_type in ('LineString', 'MultiLineString', 'GeometryCollection'))
        params = self._params()
        to_m = _LAT_M if self.is_geo else 1.0
        step_map = params.step_m / to_m
        res_map = min(abs(self.dtm.src.res[0]), abs(self.dtm.src.res[1]))
        elev_step = min(step_map, res_map)
        multi = len(self._aoi_set) > 1
        targets = list(range(len(self._aoi_set))) if multi else [None]
        polys = {k: (self._aoi_set[k]['poly'] if k is not None else self.drawn_polygon)
                 for k in targets}
        active = self._aoi_active if multi else None
        polys[active] = self.drawn_polygon               # the live (maybe redrawn) one
        pieces = {k: [] for k in targets}
        outside = 0
        for a, b, key in segments:
            hit = False
            seg_len = max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-12)
            for k in targets:
                got = _clip_segment(a, b, polys[k], _MIN_PIECE_M / to_m)
                for piece in got:                        # its stretch [t0, t1] of a→b
                    t0 = math.hypot(piece[0][0] - a[0], piece[0][1] - a[1]) / seg_len
                    t1 = math.hypot(piece[1][0] - a[0], piece[1][1] - a[1]) / seg_len
                    pieces[k].append((piece, (*key, t0, t1, ())
                                      if key is not None else None))
                hit = hit or bool(got)
            if not hit:
                outside += 1

        def build(parts):
            route, skipped, pid, rows_of = [], 0, 0, {}
            for ((x0, y0, z0), (x1, y1, z1)), key in parts:
                seg = [(x0, y0), (x1, y1)]
                if have_z:
                    zs, td = [z0, z1], None
                else:
                    zc = _pass_altitude(self.dtm, _densify_polyline(seg, step_map),
                                        params.altitude_m, step_map, elev_step,
                                        params.min_peak_clearance_m)
                    if math.isnan(zc):                   # no valid terrain under this pass
                        skipped += 1; continue
                    zs, td = [zc, zc], params.altitude_m
                pid += 1
                rows_of[pid] = key
                for (x, y), z in zip(seg, zs):
                    route.append({'x': x, 'y': y, 'z': z, 'pass_id': pid,
                                  'target_distance': td})
            return route, skipped, rows_of

        built = {k: build(pieces[k]) for k in targets}
        route, skipped, pass_rows = built[active]
        others = {k: (r, s) for k, (r, _, s) in built.items() if k != active and r}
        if not route and not others:
            QMessageBox.warning(
                self, 'Route', 'No part of the lines lies inside the polygon'
                + ('s' if multi else '') + '.\nCoordinates must be in the same CRS as '
                'the DTM.'); return
        # Lines for OTHER polygons replace whatever route those polygons have — ask first.
        busy = [self._aoi_set[k]['name'] for k in others if self._slot_has_route(k)]
        if busy and QMessageBox.question(
                self, 'Route', f'This file also has lines for {len(busy)} other polygon(s) '
                f'that already have a route ({", ".join(busy[:4])}'
                f'{"…" if len(busy) > 4 else ""}).\n\nReplace their routes with these lines?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        # Accepted: this load's CSVs become the ones Export CSV writes back.
        self._route_gen = gen
        self._route_tables = tables
        self._route_rows = {(ti, ri): g for g, (ti, ri) in
                            ((g, w) for g, w in items if w is not None)}
        for k, (r, s) in others.items():                 # waiting for that polygon
            slot = _empty_slot()
            slot['loaded_route'] = r
            slot['_route_auto_alt'] = not have_z
            slot['_route_src'] = s
            self._aoi_set[k]['slot'] = slot
        other_note = (f'; lines kept for {len(others)} other polygon(s): '
                      + ', '.join(self._aoi_set[k]['name'] for k in others)) if others else ''
        out_note = f'; {outside} segment(s) outside every polygon ignored' if outside else ''
        skip_note = f'; {skipped} skipped — off terrain' if skipped else ''
        alt_note = ('altitude from Z' if have_z
                    else f'auto altitude at {params.altitude_m:.0f} m AGL')
        if not route:                                    # nothing for the current polygon
            self._refresh_aoi_combo()
            self.statusBar().showMessage(
                f'No lines inside this polygon{other_note}{out_note}.')
            return
        # Keep the AOI; drop any previous route/estimate. Show the AOI + passes and let
        # the operator pick the relevant passes.
        self.loaded_route = route
        self._route_src, self._route_picked = pass_rows, set()
        self._route_auto_alt = not have_z    # band the altitudes on confirm (2D route only)
        self._clear_results()
        self._set_route_mode(False)          # active again once passes are confirmed
        self._render_map(focus=True)
        self._show_loaded_passes()
        self._refresh_aoi_combo()
        self.statusBar().showMessage(
            f'Route from {src}: {len(_route_pass_pts(route))} passes '
            f'inside the polygon (cropped to it), {alt_note}{skip_note}{other_note}'
            f'{out_note}. Click the relevant ones, then Confirm.')

    def _show_loaded_passes(self):
        """Show the uploaded passes waiting to be selected + confirmed for this polygon."""
        if self.mapview is None or not self.loaded_route:
            return
        self._set_mode('constant')
        self.mapview.show_route_passes(_route_pass_pts(self.loaded_route))
        self.lbl_aoi.setText('Route loaded — click the passes relevant for point-cloud '
                             'production, then ✓ Confirm passes.')

    def _confirm_selected_passes(self):
        """Estimate the selected passes over the CURRENT AOI, then behave exactly like an
        auto-computed plan (same result, summary, overlays, and enabled actions)."""
        if not self.loaded_route or self.drawn_polygon is None:
            return
        ids = set(self.mapview.selected_pass_ids())
        if not ids:
            QMessageBox.information(
                self, 'Passes', 'Click at least one pass on the map to select it, '
                'then Confirm.'); return
        # Copy the waypoints (banding rewrites z in place) so the stored route stays
        # intact for re-selection.
        route = [dict(wp) for wp in self.loaded_route if wp['pass_id'] in ids]
        if self._route_auto_alt:
            # Auto-altitude route: group consecutive passes onto shared heights the same
            # way the planner does (only raises; fewer z-calibrations). 3D routes keep
            # the operator's altitudes untouched.
            route = band_pass_altitudes(route, self.dtm, self._params().altitude_m,
                                        is_geo=self.is_geo)
        self.mapview.clear_route_passes()            # leave selection mode
        self._route_picked = set(ids)                # for Export CSV: picked vs deleted
        self.lbl_aoi.setText(f'✓ polygon + {len(ids)} selected passes (uploaded route).')
        self._estimate_uploaded_route(route)

    def _estimate_uploaded_route(self, route):
        """Estimate a fixed (uploaded/selected) route over the current AOI with the
        CURRENT params, then present it exactly like an auto-computed plan. Runs on
        Confirm and again on Compute after the operator changes params (speed, PRR, …)."""
        self._set_busy(True, 'Estimating density on the uploaded route…')
        self.setEnabled(False)
        try:
            self.base_result = estimate_for_route(
                self.dtm, self.drawn_polygon, route, self._params(),
                is_geo=self.is_geo)
            self.survey_route = route
            self.result = self.base_result
        except Exception as e:
            self.setEnabled(True); self._set_busy(False)
            QMessageBox.critical(self, 'Estimate', str(e))
            self.statusBar().showMessage('Estimate failed.'); return
        self._set_route_mode(True)
        self._finish_result(
            f'Done — {self.result.n_waypoints} waypoints (uploaded route, current params)')

    def _refresh_map(self):
        if self.mapview is not None and self.dtm is not None:
            self._set_busy(True, 'Rendering terrain…')
            try:
                self.mapview.set_dtm(self.dtm, self.dtm_path)
                self._sync_focus_button()
            finally:
                self._set_busy(False)

    def _sync_focus_button(self):
        """The map's Zoom to button works while there is a polygon."""
        if self.mapview is not None:
            self.mapview.btn_focus.setEnabled(self.drawn_polygon is not None)

    def _render_map(self, focus):
        """Draw the polygon and everything planned on it again; focus = also zoom to it."""
        m = self.mapview
        if m is None or self.dtm is None:
            return
        m.leave_tools()
        m.clear_overlays(); m.clear_route_passes()
        self._sync_focus_button()
        if self.drawn_polygon is not None:
            m.set_aoi_polygon(list(self.drawn_polygon.exterior.coords))
        else:
            m.clear_aoi()
        self._draw_other_polygons()
        has = bool(self.result and self.result.route)
        m.btn_edit.setEnabled(has or self.paper_plan is not None)
        m.set_editable_route(self.survey_route if has else [])
        if has:
            self._render_map_overlays(self.result)
        elif self.paper_plan is not None:
            self._draw_paper()
        m.show_home(self.home_point)
        if focus:
            m.zoom_to_polygon()
        else:
            m._fit()

    def _clear_results(self):
        """Drop the computed route/estimate and its on-screen traces, so stale
        results never linger next to a changed (or absent) route."""
        self.result = None
        self.base_result = None
        self.paper_plan = None
        self._paper_undo, self._paper_redo = [], []
        self._plans = []
        self._sync_paper_tools()
        self.survey_route = []
        self._reset_edit_history()
        self.lbl_summary.setText(self._empty_summary_html())
        self._update_workflow()
        if self.mapview is not None:
            self.mapview.clear_overlays()
            self.mapview.btn_pass.setChecked(False)
            self.mapview._toggle_pass(False)
            self.mapview.btn_pass.setEnabled(False)
            self.mapview.btn_edit.setChecked(False)
            self.mapview._toggle_edit(False)
            self.mapview.btn_edit.setEnabled(False)
            self.mapview.set_editable_route([])
        self.btn_geojson.setEnabled(False)
        self.btn_csv.setEnabled(False)
        self.act_save_route.setEnabled(False)
        if getattr(self, 'profile_panel', None) is not None:
            self.profile_panel.clear()

    def _on_polygon_drawn(self, geom):
        """A polygon was drawn, changed, typed or loaded. A finished plan stays, marked out of
        date. Returns whether the polygon was accepted; if not, the one before it stays."""
        try:
            poly = shapely_shape(geom)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception as e:
            self.statusBar().showMessage(f'Bad polygon: {e}'); return False
        area = polygon_area_m2(poly, self.is_geo)
        old = self.drawn_polygon
        if area > MAX_AOI_M2:
            text = (f'Polygon too large ({area / 1e6:.2f} km²); at most {MAX_AOI_M2 / 1e6:.0f} km².'
                    + (' The one before it stays.' if old is not None else ''))
            self._show_polygon(old)
            self.btn_compute.setEnabled(old is not None)
            self.lbl_aoi.setText('⚠ ' + text)
            self.statusBar().showMessage(text)
            return False
        if old is not None:
            self._poly_undo.append(old)
            del self._poly_undo[:-self._EDIT_HISTORY_MAX]
        self._poly_redo.clear()
        self._set_polygon(poly)
        self.statusBar().showMessage('Polygon changed. Plan again to bring the plan up to date.'
                                     if self.paper_plan is not None else 'Polygon set. Click Plan.')
        return True

    def _show_polygon(self, poly):
        """Draw `poly` on the map if it shows another one."""
        m = self.mapview
        if m is None or m.dtm is None:
            return
        ring = [] if poly is None else [tuple(c[:2]) for c in poly.exterior.coords][:-1]
        if ring != m._poly:
            m.clear_aoi()
            if ring:
                m.set_aoi_polygon(ring)

    def _set_polygon(self, poly):
        """Work with this polygon. A Paper C plan stays on screen; a constant-altitude route,
        which has no versions to go back to, is dropped."""
        self.drawn_polygon = poly
        if 0 <= self._aoi_active < len(self._aoi_set):    # redrawn: replaces this polygon
            self._aoi_set[self._aoi_active]['poly'] = poly
        if self.paper_plan is None:
            self._clear_results()
        self.loaded_route = None; self._set_route_mode(False)   # new AOI -> auto-plan mode
        self._show_polygon(poly)
        self.lbl_aoi.setText(f'✓ polygon set · {polygon_area_m2(poly, self.is_geo) / 1e6:.3f} km²')
        self.btn_compute.setEnabled(True)
        self._sync_focus_button()
        self._refresh_aoi_combo()
        self._sync_stale()
        self._update_undo_actions()
        self._update_workflow()

    def _step_polygon(self, back, forward, what):
        """Undo / redo a change of the polygon."""
        if self._paper_worker is not None or not back:
            return
        forward.append(self.drawn_polygon)
        self._set_polygon(back.pop())
        self.statusBar().showMessage(what)

    # ---- several polygons from one file: switch between them, each keeps its work ----
    def _start_aoi_set(self, items, bad=()):
        """Start working on several polygons [(name, Polygon)]. Drops ones off the DTM or
        over the area cap (listed in a warning), opens the first. False if none usable."""
        b = self.dtm.src.bounds
        dtm_box = shapely_box(b.left, b.bottom, b.right, b.top)
        ok, bad = [], list(bad)
        for name, poly in items:
            area = polygon_area_m2(poly, self.is_geo)
            if not poly.intersects(dtm_box):
                bad.append((name, "outside the DTM (coordinates must be in the DTM's CRS)"))
            elif area > MAX_AOI_M2:
                bad.append((name, f'{area / 1e6:.2f} km² — over the '
                                  f'{MAX_AOI_M2 / 1e6:.0f} km² limit'))
            else:
                ok.append((name, poly))
        self._warn_unusable(bad)
        if not ok:
            return False
        self._clear_results()
        self.loaded_route = None
        self._aoi_set = [{'name': n, 'poly': p, 'slot': _empty_slot()} for n, p in ok]
        self._aoi_active = 0
        for f, v in _empty_slot().items():
            setattr(self, f, v)
        self.drawn_polygon = ok[0][1]
        self._present_current()
        self.lbl_aoi.setText(f'✓ {len(ok)} polygons loaded — pick one below. Each keeps its '
                             f'own route and edits.')
        self.statusBar().showMessage(
            f'{len(ok)} polygons loaded; working on "{ok[0][0]}". Click Compute.')
        return True

    def _warn_unusable(self, bad):
        if bad:
            lines = [f'  • {n}: {why}' for n, why in bad[:15]]
            if len(bad) > 15:
                lines.append(f'  … and {len(bad) - 15} more')
            QMessageBox.warning(
                self, 'Polygons',
                "These polygons can't be used and were left out:\n\n" + '\n'.join(lines))

    def _stash_active(self):
        """Save the active polygon's working state into its slot."""
        a = self._aoi_active
        if 0 <= a < len(self._aoi_set):
            e = self._aoi_set[a]
            e['slot'] = {f: getattr(self, f) for f in _SLOT_FIELDS}
            if self.drawn_polygon is not None:
                e['poly'] = self.drawn_polygon

    def _switch_aoi(self, i):
        """Switch to polygon i: keep the current one's route/results/edits, restore i's."""
        if not 0 <= i < len(self._aoi_set) or i == self._aoi_active:
            return
        self._stash_active()
        self._aoi_active = i
        e = self._aoi_set[i]
        for f, v in e['slot'].items():
            setattr(self, f, v)
        self.drawn_polygon = e['poly']
        self._present_current()
        has = bool(self.result and self.result.route) or self.paper_plan is not None
        waiting = not has and bool(self.loaded_route)
        if not waiting:
            self.lbl_aoi.setText(f'✓ working on "{e["name"]}" ({i + 1} of {len(self._aoi_set)}).')
        self.statusBar().showMessage(
            f'Switched to "{e["name"]}"' + (' — its route is restored.' if has else
                                             ' — its uploaded lines are waiting: select them, '
                                             'then Confirm.' if waiting else
                                             ' — no route yet; click Compute.'))

    def _present_current(self):
        """Show the active polygon's state: map (focused on it, others outlined), route
        overlays, results, profile, buttons and undo — without resetting its edit history."""
        has = bool(self.result and self.result.route)
        self._set_route_mode(self._route_active)
        self.btn_compute.setEnabled(self.drawn_polygon is not None)
        if self.mapview is not None and self.dtm is not None:
            if self.mapview.dtm is not self.dtm:          # a just-opened DTM: crop straight to it
                self._set_busy(True, 'Cropping the DTM to the polygon…')
                try:
                    self.mapview.set_dtm(self.dtm, self.dtm_path,
                                         focus_polygon=self.drawn_polygon)
                finally:
                    self._set_busy(False)
            self._render_map(focus=True)
            if not has and self.paper_plan is None and self.loaded_route:   # uploaded lines waiting here
                self._show_loaded_passes()
        self._show_summary()
        self._sync_paper_tools()
        self._show_home_label()
        self.btn_geojson.setEnabled(has or self.paper_plan is not None)
        self.btn_csv.setEnabled(has or self.paper_plan is not None)
        self.act_save_route.setEnabled(has)
        self._refresh_profile()
        self._update_undo_actions()
        self._update_workflow()
        self._refresh_aoi_combo()

    def _slot_has_route(self, k):
        if k == self._aoi_active:
            return bool(self.result and self.result.route) or self.paper_plan is not None
        slot = self._aoi_set[k]['slot']
        r = slot.get('result')
        return bool(r and r.route) or slot.get('paper_plan') is not None

    def _refresh_aoi_combo(self):
        """The 'Working on' selector: one entry per polygon (✓ = has a route)."""
        if not hasattr(self, 'cmb_aoi'):
            return
        self.aoi_row.setVisible(len(self._aoi_set) > 1)
        self.cmb_aoi.blockSignals(True)
        self.cmb_aoi.clear()
        for k, e in enumerate(self._aoi_set):
            lr = self.loaded_route if k == self._aoi_active else e['slot'].get('loaded_route')
            tag = ('   ✓ route' if self._slot_has_route(k)
                   else '   • lines to confirm' if lr else '')
            self.cmb_aoi.addItem(e['name'] + tag)
        if 0 <= self._aoi_active < len(self._aoi_set):
            self.cmb_aoi.setCurrentIndex(self._aoi_active)
        self.cmb_aoi.blockSignals(False)

    def _draw_other_polygons(self):
        if self.mapview is not None:
            self.mapview.set_other_polygons(
                [(e['name'], list(e['poly'].exterior.coords))
                 for k, e in enumerate(self._aoi_set) if k != self._aoi_active])

    def _clear_aoi_set(self):
        """Leave multi-polygon mode (the active polygon's state stays as the current one)."""
        self._aoi_set = []
        self._aoi_active = -1
        if self.mapview is not None:
            self.mapview.set_other_polygons([])
        self._refresh_aoi_combo()

    def _confirm_discard_set(self):
        """Before an action that closes the loaded polygons: ask if any have routes."""
        if len(self._aoi_set) < 2:
            return True
        busy = [e['name'] for k, e in enumerate(self._aoi_set) if self._slot_has_route(k)]
        if not busy:
            return True
        names = ', '.join(busy[:4]) + ('…' if len(busy) > 4 else '')
        return QMessageBox.question(
            self, 'Polygons',
            f'This closes the {len(self._aoi_set)} loaded polygons and discards the routes '
            f'planned on {len(busy)} of them ({names}).\n\nContinue?',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _active_aoi_name(self):
        a = self._aoi_active
        return self._aoi_set[a]['name'] if 0 <= a < len(self._aoi_set) else ''

    def _export_name(self, default):
        """Default export file name, prefixed with the active polygon's name if any."""
        name = re.sub(r'[^A-Za-z0-9_\-]+', '_', self._active_aoi_name()).strip('_')
        return f'{name}_{default}' if name else default

    def _clear_aoi(self):
        if not self._confirm_discard_set():
            return
        self._clear_aoi_set()
        self.drawn_polygon = None
        self._poly_undo, self._poly_redo = [], []
        self.loaded_route = None; self._set_route_mode(False)
        self.btn_compute.setEnabled(False)
        self.lbl_aoi.setText('Draw a polygon on the map.')
        self._clear_results()
        if self.mapview is not None:
            self.mapview.leave_tools()
            self.mapview.clear_aoi()
            self.mapview.clear_route_passes()
        self._sync_focus_button()

    def _survey_end(self):
        """Last valid survey waypoint — where a manually drawn pass chains from."""
        return next((w for w in reversed(self.survey_route or [])
                     if not (isinstance(w['z'], float) and math.isnan(w['z']))), None)

    def _params(self):
        return PlanParams(
            altitude_m=self.sp_alt.value(),
            min_peak_clearance_m=_MIN_PEAK_CLEARANCE_M,
            overlap_pct=self.sp_overlap.value(),
            adaptive_spacing=True,          # always on (no longer a UI option)
            edge_margin=False,              # edge fly-past removed
            min_points=self.sp_minpts.value(),
            speed_ms=self.sp_speed.value(),
            pulse_freq_hz=self.cmb_pulse.currentData(),
            scan_freq_hz=self.sp_scanfreq.value(),
        )

    # ------------------------------------------------------------ Paper C plan
    def _paper_mode(self):
        return not self.act_constant.isChecked()

    def _set_mode(self, mode):
        self.act_constant.setChecked(mode == 'constant')

    def _on_mode_changed(self, *_):
        paper = self._paper_mode()
        self.gb_mode.setVisible(not paper)
        self.gb_flight.setVisible(not paper)
        self.gb_scan.setVisible(not paper)
        self.gb_paper.setVisible(paper)
        self.gb_exp_paper.setVisible(self.paper_plan is not None)
        self._update_compute_button()

    def _update_compute_button(self):
        self.btn_compute.setText(
            'Cancel planning' if self._paper_worker is not None else
            ('Plan again' if self.paper_plan is not None else 'Plan') if self._paper_mode() else
            'Re-estimate route' if self._route_active else 'Compute Route')

    def _show_summary(self):
        """Results panel for whatever is planned on the current polygon."""
        if self.result and self.result.route:
            self._render_summary(self.result)
        elif self.paper_plan is not None:
            self.lbl_summary.setText(summary_html(self.paper_plan, self._active_aoi_name()))
        else:
            self.lbl_summary.setText(self._empty_summary_html())

    def _start_paper_plan(self):
        """Plan the polygon with lidarplan on a worker thread. What is on screen stays until
        the new plan is ready, and stays for good if planning is cancelled or fails."""
        bad = self.settings_panel.problems()
        if bad:
            QMessageBox.warning(self, 'Paper C plan', '\n\n'.join(bad))
            return
        if (self._edit_undo or self._route_active or self.loaded_route) and QMessageBox.question(
                self, 'Paper C plan',
                'A finished plan replaces the route on this polygon, with your edits '
                'or uploaded lines.\n\nContinue?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._planning_from = (self.drawn_polygon, self.settings_panel.params())
        self._run_paper_job(
            planning_job(self.dtm_path, *self._planning_from, self.home_point), self._on_paper_planned)
        if self.paper_plan is None:
            self.tabs.setCurrentIndex(0)
            self.lbl_summary.setText('<i style="color:#8b96a3;">Planning… this can take a few '
                                     'minutes. You can move around the map meanwhile.</i>')

    _PLANS_MAX = 8                       # versions kept per polygon

    def _run_paper_job(self, job, done):
        """Run job(progress) -> plan on a worker thread, then done(PaperCPlan) back here. While
        it runs, everything that could change the plan's input is switched off."""
        if self._paper_worker is not None:
            return
        w = PaperCWorker(job, parent=self)
        w.progress.connect(self._on_paper_progress)
        w.done.connect(done)
        w.failed.connect(self._on_paper_failed)
        w.cancelled.connect(self._on_paper_cancelled)
        self._paper_worker = w
        self._lock_for_planning()
        self._update_compute_button()
        self._progress.setRange(0, 100); self._progress.setValue(0)
        self._progress.show()
        self.btn_cancel.setEnabled(True); self.btn_cancel.show()
        w.start()

    def _lock_for_planning(self):
        """Switch off everything that could change the DTM, polygon or route under the running
        plan. Panning, zooming and Cancel keep working."""
        m = self.mapview
        things = [self.menu_file, self.act_undo, self.act_redo, self.gb_data, self.gb_aoi,
                  self.act_constant, self.gb_mode, self.verdict.stale, self.cmb_plan, self.gb_exp, self.gb_paper, self.gb_exp_paper, self.act_flight,
                  self.act_helios, self.plan_tree.gb_edit, self.profile_panel]
        if m is not None:
            if m.drawing or m.poly_editing:
                m._leave_others(None)
            if m.picking_home:
                self.btn_home.setChecked(False); m.pick_home(False)
            if m.editing and self.paper_plan is None:
                m.btn_edit.setChecked(False); m._toggle_edit(False)
            things += [m.btn_draw, m.btn_edit, m.btn_pass, m.btn_del, m.btn_home_tool, m.btn_undo,
                       m.btn_redo, m.btn_all, m.btn_confirm]
        self._paper_locked = [t for t in things if t.isEnabled()]
        for t in self._paper_locked:
            t.setEnabled(False)

    def _end_planning(self):
        w, self._paper_worker = self._paper_worker, None
        w.wait()                                 # its last signal comes just before it ends
        w.deleteLater()
        for t in self._paper_locked:
            t.setEnabled(True)
        self._paper_locked = []
        self._progress.hide(); self._progress.setRange(0, 0)
        self.btn_cancel.hide()
        self.btn_compute.setEnabled(True)
        self._update_compute_button()

    def _cancel_planning(self):
        self._paper_worker.cancel()
        self.btn_cancel.setEnabled(False)
        self.btn_compute.setEnabled(False)
        self.btn_compute.setText('Cancelling…')
        self.statusBar().showMessage('Cancelling…')

    def _on_paper_progress(self, frac, text):
        self._progress.setValue(int(100 * frac))
        if self.btn_compute.isEnabled():         # not while cancelling
            self.statusBar().showMessage(f'{text}…')

    def _on_paper_planned(self, res):
        self._end_planning()
        if self.mapview is not None:
            self.mapview.clear_route_passes()
        self.loaded_route = None; self._set_route_mode(False)
        plans = self._plans
        self._clear_results()
        res.polygon, res.params = self._planning_from
        res.name = f'Plan {1 + max((int(p.name.split()[1]) for p in plans), default=0)}'
        self._plans = (plans + [res])[-self._PLANS_MAX:]
        self._present_paper(res)
        self.tabs.setCurrentIndex(0)
        every = [q[:2] for s in res.scans for piece in s['pieces'] for q in piece['pts']]
        if self.mapview is not None and not self.mapview.in_view(every):
            self.mapview.zoom_to(every, margin=0.05)
        self._refresh_aoi_combo()
        self.lbl_aoi.setText('✓ polygon planned.')
        self.statusBar().showMessage(
            f'{res.name}: {len(res.plan.lines)} lines in {len(res.scans)} scans')

    def _on_paper_failed(self, msg):
        self._end_planning()
        self._restore_after_job()
        self.statusBar().showMessage('Planning failed.')
        QMessageBox.critical(self, 'Plan', msg)

    def _on_paper_cancelled(self):
        self._end_planning()
        self._restore_after_job()
        self.statusBar().showMessage('Planning cancelled.')

    def _restore_after_job(self):
        self._show_summary()
        if self.paper_plan is not None and self.mapview is not None:
            self.mapview.set_editable_curves(self.paper_plan.curves)      # drop a dragged preview

    def _present_paper(self, res):
        """Show a Paper C plan everywhere: panel, map, chart, 3-D view, flight bar."""
        self.paper_plan = res
        self._plans = [res if p.name == res.name else p for p in self._plans]
        self._show_summary()
        self._sync_paper_tools()
        self._draw_paper()
        self._update_undo_actions()

    def _sync_paper_tools(self):
        """Everything that shows or acts on self.paper_plan follows it."""
        res = self.paper_plan
        on = res is not None
        self.verdict.setVisible(on)
        if on:
            self.verdict.show_plan(res)
        self._on_cell_picked(None)
        self.plan_tree.setVisible(on)
        if self.plan_tree.res is not res:
            self.plan_tree.show_plan(res)
        for w in (self.btn_3d, self.btn_flight, self.btn_helios, self.act_3d, self.act_flight, self.act_helios):
            w.setEnabled(on)
        self.gb_exp_paper.setVisible(on)
        if on:
            self.btn_geojson.setEnabled(True); self.btn_csv.setEnabled(True)
        if self.flight_bar.res is not res:
            self.flight_bar.show_plan(res)
        self._sync_versions()
        self._show_view(self.views.checkedId())
        self._update_compute_button()
        self._sync_stale()
        self._sync_strip()

    # ---- versions of the plan
    def _sync_versions(self):
        self.cmb_plan.blockSignals(True)
        self.cmb_plan.clear()
        for p in self._plans:
            self.cmb_plan.addItem(f"{p.name} · {sum(s['time'] for s in p.scans) / 60:.1f} min · "
                                  f"{100 * p.plan.density['share']:.1f}%")
        now = next((i for i, p in enumerate(self._plans) if p is self.paper_plan), -1)
        self.cmb_plan.setCurrentIndex(now)
        self.cmb_plan.blockSignals(False)
        self.plan_row.setVisible(bool(self._plans))
        self.btn_compare.setEnabled(len(self._plans) > 1)
        if self._compare is not None and len(self._plans) < 2:
            self._compare.clear()

    def _show_version(self, i):
        """Go back to plan i of this polygon. The polygon and settings stay as they are; the
        panel says if they differ from the plan's."""
        if self._paper_worker is not None or self._plans[i] is self.paper_plan:
            return
        self._paper_undo, self._paper_redo = [], []
        self._present_paper(self._at_home(self._plans[i]))
        self.statusBar().showMessage(f'Showing {self.paper_plan.name}.')

    def _stale(self):
        """Why the plan shown no longer matches what is set, as sentences."""
        res, out = self.paper_plan, []
        if res is None or res.polygon is None:
            return out
        if self.drawn_polygon is not None and not res.polygon.equals(self.drawn_polygon):
            out.append(f'The polygon changed after {res.name}.')
        n = len(settings_changed(res.params, self.settings_panel.params()))
        if n:
            out.append(f"{n} setting{'s' if n > 1 else ''} changed after {res.name}.")
        return out

    def _sync_stale(self):
        if getattr(self, 'verdict', None) is not None:         # not while the window is being built
            self.verdict.show_stale(self._stale())

    def _use_plan_inputs(self):
        """Put back the polygon and settings the shown plan was made from."""
        res = self.paper_plan
        self.settings_panel.set_params(res.params)
        if not res.polygon.equals(self.drawn_polygon):
            self._poly_undo.append(self.drawn_polygon); self._poly_redo.clear()
            self._set_polygon(res.polygon)
        self._sync_stale()

    def _draw_paper(self):
        m, res = self.mapview, self.paper_plan
        if m is None or res is None:
            return
        m.show_scans(res.scans)
        m.btn_edit.setEnabled(self._paper_worker is None)
        m.set_editable_curves(res.curves)
        m.show_home(self.home_point)
        m.show_colour_box(True, res.plan.p.rho)
        m.set_cells(CellSource(res))
        self._draw_part(self.plan_tree.key())

    def _draw_part(self, key):
        """Ground colours: the selected part's own density, or the whole plan's."""
        m, res = self.mapview, self.paper_plan
        if m is None or res is None or m.cells is None:
            return
        part = None if key == WHOLE else self.plan_tree.metrics
        P, colour = res.plan, m.colour()
        m.cells.show_part(part)
        if colour == 'none':
            m.show_part_density(None)
        elif part is None:
            m.show_part_density(*density_grid(P, low_only=colour == 'low'))
        else:
            m.show_part_density(*density_grid(P, part['cells'], part['own']))
        m._label_cells()
        m.set_one_part(part is not None)
        self.flight_bar.set_current(None if part is None else key[1])
        if part is None:
            m.highlight_pass(None)
            m.select_curve(None)
            return
        pieces = res.scans[key[1]]['pieces']
        pieces = pieces if key[0] == 'scan' else [pieces[key[2]]]
        pts = [p[:2] for q in pieces for p in q['pts']]
        m.highlight_pass(pts)
        m.select_curve(self.plan_tree.line_index())

    def _on_line_clicked(self, key):
        """A line clicked on the map: show it in the panel, leaving the map where it is."""
        self.tabs.setCurrentIndex(0)
        self._keep_view = True
        try:
            self.plan_tree.select(key)
        finally:
            self._keep_view = False

    def _on_cell_picked(self, i):
        source = self.mapview.cells if self.mapview is not None else None
        self.cell_card.show_cell(source, i if source is not None else None)
        if i is not None and source is not None:
            self.tabs.setCurrentIndex(0)
            QTimer.singleShot(0, lambda: self.result_scroll.ensureWidgetVisible(self.cell_card, 0, 10))

    def _go_to(self, where):
        """Show on the map what one of the checks is about."""
        self._show_view(0)
        m = self.mapview
        if where[0] == 'low':
            self.plan_tree.select(WHOLE)
            m.cmb_colour.setCurrentIndex(m.cmb_colour.findData('low'))
            P = self.paper_plan.plan
            m.zoom_to(m.cells._src(P.cells[P.density['rho'] < P.p.rho]))
        elif where[0] == 'scan':
            self.plan_tree.select(where)
        else:
            self.plan_tree.select_line(where[1])
            m.zoom_to(self.paper_plan.curves[where[1]])

    def _on_part_selected(self, key):
        self.lbl_summary.setVisible(key == WHOLE)        # a part shows its own figures instead
        if self.paper_plan is None:
            return
        self._draw_part(key)
        if key != WHOLE and not self._chart_closed:
            self.act_profile.setChecked(True)            # opens the chart strip
        self._sync_strip()
        if self._view3d is not None and self._view3d.isVisible():
            self._view3d.set_plan(self.paper_plan, None if key == WHOLE else key[1])
        if key == WHOLE:
            self.result_scroll.verticalScrollBar().setValue(0)
        else:                                            # once the chart has taken its room
            QTimer.singleShot(0, lambda move=not self._keep_view: self._bring_into_view(key, move))

    def _bring_into_view(self, key, move):
        """Scroll the panel to the figures of the selected part, and move the map to it if some of
        it is out of sight."""
        if self.paper_plan is None or self.plan_tree.key() != key:
            return
        self.result_scroll.ensureWidgetVisible(self.plan_tree.lbl, 0, 10)
        pieces = self.paper_plan.scans[key[1]]['pieces']
        pts = [p[:2] for q in (pieces if key[0] == 'scan' else [pieces[key[2]]]) for p in q['pts']]
        if move and self.mapview is not None and not self.mapview.in_view(pts):
            self.mapview.zoom_to(pts)

    def _sync_strip(self):
        """The strip under the map: the constant-altitude profile, or the chart of the selected
        part of a Paper C plan."""
        if getattr(self, 'part_chart', None) is None:
            return
        on, paper = self.act_profile.isChecked(), self.paper_plan is not None
        self.profile_panel.setVisible(on and not paper)
        self.part_chart.setVisible(on and paper)
        if on and paper:
            sizes = self.body_splitter.sizes()
            if sizes[2] < 60:
                total = sum(sizes) or self.height()
                self.body_splitter.setSizes([max(int(total * 0.6), total - 300), 0, 300])
            key = self.plan_tree.key()
            if self.plan_tree.metrics is not None:
                self.part_chart.show_part(self.paper_plan, key, self.plan_tree.metrics)
            else:
                self.part_chart.clear()

    # ---- changing the lines of a Paper C plan
    def _edit_paper(self, change, what):
        """Run change(plan, progress) -> plan in the background, with undo."""
        old = self.paper_plan
        if old is None or self._paper_worker is not None:
            return

        def done(res):
            self._end_planning()
            res = PaperCPlan.from_plan(res.plan, old)
            self._paper_undo.append(old)
            del self._paper_undo[:-self._EDIT_HISTORY_MAX]
            self._paper_redo.clear()
            self._present_paper(res)
            self.statusBar().showMessage(f'{what}.')
        self._run_paper_job(lambda progress: change(old.plan, progress), done)

    def _to_plan(self, xy):
        return [float(c) for c in self.paper_plan.plan.T.from_src(*xy)]

    def _curve_track(self, k, end, a, b):
        """Ground track (local metres) of line k after dragging it from a to b (map points)."""
        import numpy as np
        P = self.paper_plan.plan
        xy, a, b = P.lines[k].xy, self._to_plan(a), self._to_plan(b)
        if end is not None:
            return line_edit.move_end_track(xy, end, b, P.p)
        i = int(np.argmin(np.hypot(xy[:, 0] - a[0], xy[:, 1] - a[1])))
        return line_edit.bend_track(xy, i, (b[0] - a[0], b[1] - a[1]), P.p)

    def _curve_preview(self, k, end, a, b):
        xy = self._curve_track(k, end, a, b)[::8]
        x, y = self.paper_plan.plan.T.to_src(xy[:, 0], xy[:, 1])
        return list(zip(x.tolist(), y.tolist()))

    def _on_curve_selected(self, k):
        self.plan_tree.select_line(k)

    def _on_curve_dragged(self, move):
        k, end, a, b = move
        xy = self._curve_track(k, end, a, b)
        what = f'Line {k + 1} bent' if end is None else f'Line {k + 1} changed length'
        self._edit_paper(lambda P, prog: line_edit.set_track(P, k, xy, prog), what)

    def _set_line_speed(self, k, v):
        self._edit_paper(lambda P, prog: line_edit.set_speed(P, k, v, prog), f'Line {k + 1} set to {v:.1f} m/s')

    def _set_line_lift(self, k, dz):
        self._edit_paper(lambda P, prog: line_edit.set_lift(P, k, dz, prog), f'Line {k + 1} raised by {dz:.0f} m')

    def _delete_line(self, k):
        self._edit_paper(lambda P, prog: line_edit.delete(P, [k], prog), f'Line {k + 1} deleted')

    # ---- home point
    def _home_tool(self, on):
        self.btn_home.setChecked(on)
        self._pick_home(on)

    def _at_home(self, res):
        """The plan with take-offs from the home point set now."""
        P = res.plan
        have = tuple(P.T.to_src(*P.home)) if P.home else None
        if (have is None) != (self.home_point is None) or have and math.hypot(
                *(a - b for a, b in zip(P.home, P.T.from_src(*self.home_point)))) > 0.1:
            return PaperCPlan.from_plan(with_home(P, self.home_point, log=lambda m: None), res)
        return res

    def _pick_home(self, on):
        if self.dtm is None or self.mapview is None:
            self.btn_home.setChecked(False)
            if self.mapview is not None:
                self.mapview.pick_home(False)
            self.statusBar().showMessage('Open a DTM first.')
            return
        self.mapview.pick_home(on)
        self.statusBar().showMessage('Click the take-off point on the map.' if on else '')

    def _on_home_picked(self, xy):
        self.btn_home.setChecked(False)
        z = self.dtm.elevation_at(*xy)
        if z != z:
            self.statusBar().showMessage('The DTM has no data there: choose another home point.')
            return
        self._set_home(tuple(xy))

    def _set_home(self, xy):
        """Set or clear the home point; a finished plan gets its take-offs and transits again."""
        if self.paper_plan is not None:
            self._set_busy(True, 'Planning take-off, transit and landing…')
            try:
                P = with_home(self.paper_plan.plan, xy, log=lambda m: None)
            except Exception as e:
                QMessageBox.warning(self, 'Home point', str(e))
                return
            finally:
                self._set_busy(False)
            self.home_point = xy
            self._present_paper(PaperCPlan.from_plan(P, self.paper_plan))
        self.home_point = xy
        self._show_home_label()
        if self.mapview is not None and self.dtm is not None:
            self.mapview.show_home(xy)
        self.statusBar().showMessage('Home point set.' if xy else 'Home point removed.')

    def _show_home_label(self):
        if self.home_point is None:
            self.lbl_home.setText('Home point: not set')
        else:
            from .geo import fmt_utm
            self.lbl_home.setText('Home point: ' + fmt_utm(self.dtm.src.crs, *self.home_point))
        self.btn_home_clear.setEnabled(self.home_point is not None)

    # ---- 3-D view and plan files
    def _open_3d(self):
        self._show_view(1)

    def _export_flight_files(self):
        if self.paper_plan is None:
            return
        if not self.paper_plan.plan.sorties:
            QMessageBox.information(self, 'Flight files', 'Set a home point first: the files contain '
                                    'take-off, transit and landing.')
            return
        old = self._stale()
        if old and QMessageBox.question(
                self, 'Flight files', f'{" ".join(old)} These files would fly {self.paper_plan.name} as it was '
                'planned.\n\nExport anyway?', QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        over = [f['text'] for f in self.paper_plan.plan.flags if f.get('rule') == 'endurance']
        if over and QMessageBox.question(
                self, 'Flight files', 'Some flights are longer than the battery allows:\n\n'
                + '\n'.join(over[:6]) + '\n\nExport anyway?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export flight files',
                                              self._export_name('flight_files.zip'), 'Zip (*.zip)')
        if not path:
            return
        try:
            data = build_zip(self.paper_plan.plan)
            with open(path, 'wb') as f:
                f.write(data)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, 'Flight files', str(e)); return
        self.statusBar().showMessage(f'Wrote {len(self.paper_plan.scans)} scans → {path}. Check them '
                                     'in QGroundControl before flying.')

    def _export_helios(self):
        if self.paper_plan is None:
            return
        folder = QFileDialog.getExistingDirectory(self, 'Folder for the HELIOS++ surveys')
        if not folder:
            return
        from helios_export import export_surveys
        folder = os.path.join(folder, self._export_name('helios_surveys'))
        self._set_busy(True, 'Writing the HELIOS++ surveys…')
        try:
            files = export_surveys(self.paper_plan.plan, folder)
        except Exception as e:
            QMessageBox.critical(self, 'HELIOS++ surveys', str(e)); return
        finally:
            self._set_busy(False)
        self.statusBar().showMessage(f'Wrote {len(files)} surveys → {folder}')

    def _compute(self):
        if self._paper_worker is not None:       # the button reads "Cancel planning"
            self._cancel_planning()
            return
        if self.dtm is None:
            return
        if self.drawn_polygon is None:
            QMessageBox.information(self, 'Polygon', 'Draw a polygon on the map first.')
            return
        if self._paper_mode():
            self._start_paper_plan()
            return
        if self.paper_plan is not None and QMessageBox.question(
                self, 'Compute route',
                f'This replaces the {len(self._plans)} plan(s) made for this polygon.\n\nContinue?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if self._route_active and self.survey_route:
            # Uploaded route: re-run the estimate on the same passes with current params.
            self._estimate_uploaded_route(self.survey_route)
            return
        if self._edit_undo:          # net manual edits vs the last computed baseline
            if QMessageBox.question(
                    self, 'Re-plan route',
                    'Auto-planning a new route will discard your manual edits '
                    '(added / moved / deleted passes).\n\nContinue and replace them?',
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        poly = self.drawn_polygon
        self.lbl_summary.setText(
            '<i style="color:#8b96a3;">Computing route + density estimate…</i>')
        self._set_busy(True, 'Computing route + density estimate…')
        self.setEnabled(False)
        try:
            self.base_result = compute_plan(self.dtm, poly, self._params(),
                                            is_geo=self.is_geo)
            self.survey_route = self.base_result.route
            self._route_auto_alt = True     # program-assigned altitudes -> re-band on edits
            self.result = self.base_result
        except Exception as e:
            self.setEnabled(True)
            self._set_busy(False)
            self._show_summary()                                   # drop the busy line
            QMessageBox.critical(self, 'Compute error', str(e))
            self.statusBar().showMessage('Compute failed.')
            return
        self._finish_result()

    def _set_route_mode(self, active):
        """Enter/leave 'uploaded-route' mode. In this mode Compute re-estimates the
        confirmed route with the current params instead of auto-planning a new one."""
        self._route_active = active
        if active:                               # an uploaded route uses the constant-altitude tools
            self._set_mode('constant')
        self._update_compute_button()

    def _finish_result(self, status_msg=None):
        """Render the summary + map overlays + profile for the current result and
        enable the result-dependent actions. Shared by auto-compute and the loaded-route
        path, so both end up in exactly the same state once a result exists."""
        self.paper_plan = None
        self._paper_undo, self._paper_redo = [], []
        self._plans = []
        self._sync_paper_tools()
        self.setEnabled(True)
        self.tabs.setCurrentIndex(0)
        self._render_summary(self.result)
        self._render_map_overlays(self.result)
        self._refresh_profile()
        has_route = bool(self.result and self.result.route)
        self.btn_geojson.setEnabled(has_route)
        self.btn_csv.setEnabled(has_route)
        self.act_save_route.setEnabled(has_route)
        if self.mapview is not None:
            self.mapview.btn_edit.setEnabled(has_route)   # Add Pass lives inside Edit Route
            self.mapview.set_editable_route(self.survey_route if has_route else [])
        self._reset_edit_history()                        # this route is a fresh baseline
        self._set_busy(False)
        if status_msg is None:
            status_msg = (f'Done — {self.result.n_waypoints} waypoints' if has_route
                          else 'Done — no route produced')
        self.statusBar().showMessage(status_msg)
        self._refresh_aoi_combo()

    def _on_pass_drawn(self, payload):
        """Add Pass (Edit Route sub-tool): two free clicks define the pass — payload is
        ((lon,lat) start, (lon,lat) end). Build it (altitude from terrain), append to the
        survey with a fresh pass id, and re-estimate."""
        if self.paper_plan is not None:
            pts = [self._to_plan(q) for q in payload]
            self._edit_paper(lambda P, prog: line_edit.add(P, pts, prog), 'Line added')
            return
        if not (self.survey_route and self.dtm and self.drawn_polygon is not None):
            return
        p0, p1 = payload
        pid = max([w.get('pass_id', 0) for w in self.survey_route
                   if isinstance(w.get('pass_id'), int)]
                  + [k for k in self._route_src if isinstance(k, int)], default=-1) + 1
        new_pass = build_manual_pass(self.dtm, p0, p1, self._params(), self.is_geo, pid)
        if not new_pass:
            self.statusBar().showMessage('Drawn pass has no valid terrain — not added.')
            return
        pre = self._snapshot_route(self.survey_route)
        if self._reestimate_survey(list(self.survey_route) + new_pass,
                                   'Pass added — re-estimating density…'):
            self._record_edit(pre)
            self.statusBar().showMessage(
                f'Pass added at {new_pass[0]["z"]:.0f} m — {self.result.n_waypoints} '
                f'waypoints. Click two points for another, or untick Add Pass.')

    # ------------------------------------------------------------- edit route
    def _reestimate_survey(self, new_survey, busy_msg, reband=True):
        """Swap in an edited survey route, re-run the density estimate + effective
        route, and repaint everything (summary, map, edit overlay, profile). Restores
        the previous route on failure. Returns True on success. Shared by Edit Route.

        reband=False keeps the incoming per-pass altitudes exactly as given (used by the
        manual altitude editor) — otherwise auto-banding would overwrite the operator's
        hand-set height."""
        if not (self.dtm and self.drawn_polygon is not None):
            return False
        prev = self.survey_route
        self._set_busy(True, busy_msg)
        try:
            # Re-group the (possibly edited) passes onto the fewest shared altitudes —
            # unless the route carries operator-supplied 3D altitudes, which we leave be.
            if reband and self._route_auto_alt:
                band_route_altitudes(self.dtm, new_survey, self._params(), self.is_geo)
            self.survey_route = new_survey
            self.base_result = estimate_for_route(
                self.dtm, self.drawn_polygon, self.survey_route,
                self._params(), is_geo=self.is_geo)
            self.result = self.base_result
        except Exception as e:
            self.survey_route = prev
            QMessageBox.critical(self, 'Re-estimate error', str(e))
            return False
        finally:
            self._set_busy(False)
        self._render_summary(self.result)
        self._render_map_overlays(self.result)
        if self.mapview is not None:
            self.mapview.set_editable_route(self.survey_route)
        self._refresh_profile()
        return True

    # ---- undo / redo of route edits (snapshot history of survey_route) ----
    _EDIT_HISTORY_MAX = 50

    def _snapshot_route(self, route):
        """A shallow, independent copy of a route (waypoints are flat scalar dicts)."""
        return [dict(w) for w in route]

    def _record_edit(self, pre_edit_route):
        """Push the pre-edit survey snapshot onto the undo stack and clear redo. Call
        only after an edit has successfully re-estimated."""
        self._edit_undo.append(pre_edit_route)
        del self._edit_undo[:-self._EDIT_HISTORY_MAX]     # cap history depth
        self._edit_redo.clear()
        self._update_undo_actions()

    def _reset_edit_history(self):
        """Drop all edit history — a new baseline route makes old edits meaningless."""
        self._edit_undo.clear(); self._edit_redo.clear()
        self._update_undo_actions()

    def _undoing_polygon(self, steps, edits):
        """Undo / redo acts on the polygon while its tool is on, or when nothing else is left."""
        tool = self.mapview is not None and (self.mapview.poly_editing or self.mapview.drawing)
        return bool(steps) and (tool or not edits)

    def _update_undo_actions(self):
        if getattr(self, 'act_undo', None) is None:
            return
        for act, name, steps in (
                (self.act_undo, 'btn_undo', self._edit_undo or self._paper_undo or self._poly_undo),
                (self.act_redo, 'btn_redo', self._edit_redo or self._paper_redo or self._poly_redo)):
            act.setEnabled(bool(steps))
            if getattr(self, 'mapview', None) is not None:
                getattr(self.mapview, name).setEnabled(bool(steps))

    def _step_paper(self, back, forward, what):
        """Undo / redo on a Paper C plan: swap to the plan kept in `back`."""
        if self._paper_worker is not None or not back:
            return
        forward.append(self.paper_plan)
        res = self._at_home(back.pop())
        self._present_paper(res)
        self.statusBar().showMessage(what)

    def _undo_edit(self):
        if self._undoing_polygon(self._poly_undo, self._edit_undo or self._paper_undo):
            self._step_polygon(self._poly_undo, self._poly_redo, 'Undo — polygon restored.')
            return
        if self.paper_plan is not None:
            self._step_paper(self._paper_undo, self._paper_redo, 'Undo — plan restored.')
            return
        if not self._edit_undo:
            return
        current = self._snapshot_route(self.survey_route)
        target = self._snapshot_route(self._edit_undo[-1])
        if self._reestimate_survey(target, 'Undoing route edit…'):
            self._edit_undo.pop()
            self._edit_redo.append(current)
            self.statusBar().showMessage('Undo — route restored.')
        self._update_undo_actions()

    def _redo_edit(self):
        if self._undoing_polygon(self._poly_redo, self._edit_redo or self._paper_redo):
            self._step_polygon(self._poly_redo, self._poly_undo, 'Redo — polygon changed again.')
            return
        if self.paper_plan is not None:
            self._step_paper(self._paper_redo, self._paper_undo, 'Redo — change applied again.')
            return
        if not self._edit_redo:
            return
        current = self._snapshot_route(self.survey_route)
        target = self._snapshot_route(self._edit_redo[-1])
        if self._reestimate_survey(target, 'Redoing route edit…'):
            self._edit_redo.pop()
            self._edit_undo.append(current)
            self.statusBar().showMessage('Redo — route re-applied.')
        self._update_undo_actions()

    def _on_edit_delete(self, pids):
        """Edit Route: delete the selected pass(es) from the survey and re-estimate."""
        if not self.survey_route:
            return
        pidset = set(pids)
        remaining = [w for w in self.survey_route if w.get('pass_id') not in pidset]
        if len(remaining) == len(self.survey_route):
            return                                   # nothing matched
        if not remaining:
            QMessageBox.information(self, 'Delete pass',
                                    "That's the last pass — a route needs at least one.")
            return
        n = len(pidset)
        pre = self._snapshot_route(self.survey_route)
        if self._reestimate_survey(
                remaining, f'Deleting {n} pass{"es" if n != 1 else ""} — re-estimating…'):
            self._record_edit(pre)
            left = len({w.get('pass_id') for w in self.survey_route})
            self.statusBar().showMessage(
                f'Deleted {n} pass{"es" if n != 1 else ""} — {left} passes, '
                f'{self.result.n_waypoints} waypoints.')

    def _on_edit_geom(self, updates):
        """Edit Route: one or more endpoints were dragged — rebuild each affected pass
        (altitude re-derived from terrain) and re-estimate once. A shared point moves
        every pass meeting there as a joint, so `updates` may carry several passes.
        Snaps back if any moved line has no valid terrain."""
        if not self.survey_route or not updates:
            return
        rebuilt = {}                                 # pass_id -> new waypoints
        for pid, p0, p1 in updates:
            wps = build_manual_pass(self.dtm, p0, p1, self._params(), self.is_geo, pid)
            if not wps:
                self.statusBar().showMessage('Moved pass has no valid terrain — edit ignored.')
                if self.mapview is not None:
                    self.mapview.set_editable_route(self.survey_route)   # snap handles back
                return
            rebuilt[pid] = wps
        new_survey, seen = [], set()
        for w in self.survey_route:                  # splice each rebuilt pass in place
            pid = w.get('pass_id')
            if pid in rebuilt:
                if pid not in seen:
                    new_survey.extend(rebuilt[pid]); seen.add(pid)
            else:
                new_survey.append(w)
        for pid, wps in rebuilt.items():             # any not already present (shouldn't happen)
            if pid not in seen:
                new_survey.extend(wps)
        pre = self._snapshot_route(self.survey_route)
        if self._reestimate_survey(new_survey, 'Pass moved — re-estimating density…'):
            self._record_edit(pre)
            n = len(rebuilt)
            self.statusBar().showMessage(
                f'Moved {n} pass{"es" if n != 1 else ""} — {self.result.n_waypoints} waypoints.')

    def _on_edit_split(self, payload):
        """Edit Route: the middle of a line was dragged — bend it at a new joint: the line
        becomes two (start → joint keeps its pass id, joint → end gets a new one), each
        rebuilt from the terrain like a moved line, then re-estimate once. A line from a
        route CSV keeps both halves in its original row (one more vertex on export)."""
        if not self.survey_route:
            return
        pid, a, joint, b = payload
        new_pid = max([w.get('pass_id', 0) for w in self.survey_route
                       if isinstance(w.get('pass_id'), int)]
                      + [k for k in self._route_src if isinstance(k, int)], default=-1) + 1
        first = build_manual_pass(self.dtm, a, joint, self._params(), self.is_geo, pid)
        second = build_manual_pass(self.dtm, joint, b, self._params(), self.is_geo, new_pid)
        if not (first and second):
            self.statusBar().showMessage('The bent line has no valid terrain — edit ignored.')
            if self.mapview is not None:
                self.mapview.set_editable_route(self.survey_route)   # straighten it back
            return
        new_survey, done = [], False
        for w in self.survey_route:                  # the two halves where the line was
            if w.get('pass_id') == pid:
                if not done:
                    new_survey.extend(first + second); done = True
            else:
                new_survey.append(w)
        if not done:
            return
        key = self._route_src.get(pid)
        if key is not None:                          # both halves stay in the CSV row,
            *stretch, order = key                    # in this order along the line
            self._route_src[pid] = (*stretch, order + (0,))
            self._route_src[new_pid] = (*stretch, order + (1,))
        pre = self._snapshot_route(self.survey_route)
        if self._reestimate_survey(new_survey, 'Line bent at a new joint — re-estimating…'):
            self._record_edit(pre)
            self.statusBar().showMessage(
                f'Line split in two at the new joint — {self.result.n_waypoints} waypoints. '
                'Drag the joint to move it.')

    # ---------------------------------------------------------------- profile
    def _toggle_profile(self, on):
        """Show/hide the bottom elevation-profile bar (View menu / Ctrl+E)."""
        if getattr(self, 'profile_panel', None) is None:
            return
        self._sync_strip()
        if on and self.paper_plan is None:
            sizes = self.body_splitter.sizes()
            if sizes[1] == 0:                          # give the bar room when opening
                total = sum(sizes) or self.height()
                self.body_splitter.setSizes([max(int(total * 0.72), total - 220), 220, 0])
            self._refresh_profile()

    def _refresh_profile(self):
        """Redraw the elevation-profile bar for the current route (skips work while
        the bar is hidden; reopening refreshes it)."""
        if getattr(self, 'profile_panel', None) is None or not self.profile_panel.isVisible():
            return
        if not (self.result and self.result.route and self.dtm):
            self.profile_panel.clear()
            return
        from .profile import route_profile
        # Draw each pass as its own segment with no turnaround/connector line between them
        # (join_passes=False): the connectors add clutter and, when a pass is dragged to a
        # new altitude, would show as a spurious jump to the neighbouring pass.
        dist, terr, flight, spans, pids = route_profile(
            self.result.route, self.dtm, self.is_geo, join_passes=False)
        # current altitude per pass, so the profile's inline editor shows the live value
        pass_alt = {}
        for w in (self.survey_route or []):
            pid, z = w.get('pass_id'), w.get('z')
            if (pid is not None and pid not in pass_alt
                    and not (isinstance(z, float) and math.isnan(z))):
                pass_alt[pid] = z
        self.profile_panel.update_profile(dist, terr, flight, agl=self.sp_alt.value(),
                                          spans=spans, pass_alt=pass_alt, pids=pids)

    def _on_pass_altitude_changed(self, pass_id, new_z):
        """Set one pass's constant altitude from the elevation-profile editor. Snap rule:
        if the new altitude is within ±10 m of the pass immediately to the RIGHT (the next
        pass along the route), adopt that pass's altitude exactly — so nearby passes share
        a height. Re-estimates without re-banding, so the hand-set altitude is kept."""
        if not self.survey_route:
            return
        # passes in route order (survey pass_ids are ints; skip any non-survey markers)
        order, z_of = [], {}
        for w in self.survey_route:
            pid, z = w.get('pass_id'), w.get('z')
            if isinstance(pid, int) and pid not in z_of \
                    and not (isinstance(z, float) and math.isnan(z)):
                order.append(pid); z_of[pid] = z
        if pass_id not in z_of:
            return
        new_z = float(new_z)
        i = order.index(pass_id)
        did_snap = False
        if i + 1 < len(order):                        # snap to the pass on the right
            z_right = z_of[order[i + 1]]
            if abs(new_z - z_right) <= 10.0 and abs(new_z - z_right) > 1e-9:
                new_z = float(z_right)
                did_snap = True

        new_survey = [dict(w) for w in self.survey_route]
        changed = False
        for w in new_survey:
            if w.get('pass_id') == pass_id \
                    and not (isinstance(w['z'], float) and math.isnan(w['z'])):
                if abs(w['z'] - new_z) > 1e-9:
                    changed = True
                w['z'] = new_z
        if not changed:
            return
        pre = self._snapshot_route(self.survey_route)
        if self._reestimate_survey(new_survey, f'Line {pass_id} altitude → {new_z:.0f} m — '
                                   're-estimating…', reband=False):
            self._record_edit(pre)
            self.statusBar().showMessage(
                f'Line {pass_id} altitude set to {new_z:.0f} m'
                f'{" (matched the line to the right)" if did_snap else ""}.')

    def _highlight_pass_on_map(self, pass_id):
        """A pass was clicked in the elevation profile — outline it on the map, or clear
        the outline when pass_id is None (the pass was toggled off)."""
        if self.mapview is None or not (self.result and self.result.route):
            return
        if pass_id is None:
            self.mapview.highlight_pass([]); return
        coords = [(w['x'], w['y']) for w in self.result.route
                  if w.get('pass_id') == pass_id
                  and not (isinstance(w['z'], float) and math.isnan(w['z']))]
        self.mapview.highlight_pass(coords)

    # ---------------------------------------------------------------- export
    def _export_paper(self, title, name, kinds, write):
        path, _ = QFileDialog.getSaveFileName(self, title, self._export_name(name), kinds)
        if path:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                write(f)
            self.statusBar().showMessage(f'Wrote {len(self.paper_plan.scans)} scans → {path}')

    def _export_geojson(self):
        if self.paper_plan is not None:
            self._export_paper('Export plan GeoJSON', 'plan.geojson', 'GeoJSON (*.geojson)',
                               lambda f: json.dump(geojson(self.paper_plan), f, indent=1))
            return
        if not (self.result and self.result.route):
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export route GeoJSON',
                                              self._export_name('route.geojson'), 'GeoJSON (*.geojson)')
        if not path:
            return
        feats = [{
            'type': 'Feature',
            'geometry': {'type': 'Point', 'coordinates': [w['x'], w['y'], w['z']]},
            'properties': {'altitude_m': w['z'],
                           'target_agl_m': w.get('target_distance'),
                           'pass_id': w.get('pass_id')},
        } for w in self.result.route
            if not (isinstance(w['z'], float) and math.isnan(w['z']))]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'type': 'FeatureCollection', 'features': feats}, f, indent=2)
        self.statusBar().showMessage(f'Wrote {len(feats)} waypoints → {path}')

    def _export_csv(self):
        if self.paper_plan is not None:
            self._export_paper('Export plan CSV', 'plan.csv', 'CSV (*.csv)', lambda f: csv.writer(f).writerows(
                [('scan', 'line', 'x', 'y', 'altitude_m', 'agl_m', 'speed_ms')] + waypoint_rows(self.paper_plan)))
            return
        if not (self.result and self.result.route):
            return
        if self._route_tables and self._route_active:
            self._export_original_csv()
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export route CSV',
                                              self._export_name('route.csv'), 'CSV (*.csv)')
        if not path:
            return
        wps = [w for w in self.result.route
               if not (isinstance(w['z'], float) and math.isnan(w['z']))]
        with open(path, 'w', newline='', encoding='utf-8') as f:
            wr = csv.writer(f)
            wr.writerow(['index', 'x', 'y', 'z', 'target_agl_m', 'pass_id'])
            for i, w in enumerate(wps):
                wr.writerow([i, w['x'], w['y'], w['z'],
                             w.get('target_distance'), w.get('pass_id')])
        self.statusBar().showMessage(f'Wrote {len(wps)} waypoints → {path}')

    def _polygon_route_states(self):
        """(survey route, pass -> source key, picked passes) of every polygon whose
        route is a confirmed uploaded route — the active one live, the others stashed."""
        states = []
        multi = len(self._aoi_set) > 1
        for i in (range(len(self._aoi_set)) if multi else [None]):
            if i is None or i == self._aoi_active:
                st = {f: getattr(self, f) for f in _SLOT_FIELDS}
            else:
                st = self._aoi_set[i].get('slot') or {}
            if st.get('_route_active') and st.get('survey_route'):
                states.append((st['survey_route'], st.get('_route_src') or {},
                               st.get('_route_picked') or set()))
        return states

    def _csv_edits(self):
        """What changed per original CSV: ({table: {row: {segment: [(t0, t1, piece)]}}},
        {table: [added lines]}). Each flown stretch [t0, t1] of an edge with its piece as
        flown now ((x, y, z), (x, y, z)), or None if it was deleted."""
        edits = {ti: {} for ti in range(len(self._route_tables))}
        added = {ti: [] for ti in range(len(self._route_tables))}
        for survey, src, picked in self._polygon_route_states():
            ends = {}                                    # pass -> (first, last) waypoint
            for w in survey:
                pid, z = w.get('pass_id'), w.get('z')
                if pid is None or (isinstance(z, float) and math.isnan(z)):
                    continue
                pt = (float(w['x']), float(w['y']), float(z))
                ends[pid] = (ends[pid][0], pt) if pid in ends else (pt, pt)
            placed = {}                          # (ti, ri, k) -> [(t0, order, t1, piece)]
            for pid in set(picked) | set(ends):
                key = src.get(pid)
                if key is None or key[0] != self._route_gen:
                    if pid in ends:                      # drawn with Add Pass (no row)
                        added.setdefault('?', []).append(ends[pid])
                    continue
                _, ti, ri, k, t0, t1, order = key
                placed.setdefault((ti, ri, k), []).append(
                    (t0, order, t1, ends.get(pid)))      # None: deleted in Edit Route
            for (ti, ri, k), lst in placed.items():
                cur = edits[ti].setdefault(ri, {}).setdefault(k, [])
                # along the edge, and the halves of a bent line in their order
                cur.extend((t0, t1, pc) for t0, _, t1, pc in
                           sorted(lst, key=lambda e: (e[0], e[1])))
        # Added lines go to the file of the nearest original line.
        for a, b in added.pop('?', []):
            mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            ti = min(self._route_rows.items(), key=lambda kv: kv[1].distance(mid))[0][0]
            added[ti].append((a, b))
        return edits, added

    def _export_original_csv(self):
        """Export CSV for a route loaded from CSV: write each original file back — every
        row and column kept — with your edits applied to the lines (moved, altitudes,
        deleted parts removed, Add Pass lines as new rows; X/Y = new midpoint). Cropping
        to the polygon is not an edit: the parts outside it stay in the file."""
        tables = self._route_tables
        edits, added = self._csv_edits()
        if len(tables) == 1:
            t = tables[0]
            stem, ext = os.path.splitext(t.path)
            path, _ = QFileDialog.getSaveFileName(self, 'Export route CSV (original format)',
                                                  f'{stem}_edited{ext or ".csv"}',
                                                  'CSV (*.csv)')
            if not path:
                return
            targets = [(0, path)]
        else:
            folder = QFileDialog.getExistingDirectory(
                self, f'Export {len(tables)} route CSVs (original format) — choose a folder',
                os.path.dirname(tables[0].path))
            if not folder:
                return
            targets = [(ti, os.path.join(folder, f'{os.path.splitext(t.name)[0]}_edited.csv'))
                       for ti, t in enumerate(tables)]
        rows_geo = {ti: {} for ti in range(len(tables))}
        for (ti, ri), g in self._route_rows.items():
            rows_geo[ti][ri] = g
        done = []
        for ti, path in targets:
            if os.path.abspath(path) == os.path.abspath(tables[ti].path):
                QMessageBox.warning(self, 'Export CSV', 'Choose a new file name — the '
                                    'original CSV is kept as it is.'); return
            try:
                ch, rm, ad = write_route_table(tables[ti], rows_geo[ti], edits[ti],
                                               added[ti], path)
            except OSError as e:
                QMessageBox.critical(self, 'Export CSV', f'Could not write the file:\n{e}')
                return
            done.append(f'{os.path.basename(path)}: {ch} changed, {rm} removed, {ad} added')
        self.statusBar().showMessage('Exported — ' + '; '.join(done))

    def _survey_pass_lines(self):
        """The survey passes as shapely LineString Z (one per pass, endpoint→endpoint),
        in route order."""
        groups = {}
        order = []
        for w in self.survey_route:
            if isinstance(w['z'], float) and math.isnan(w['z']):
                continue
            pid = w.get('pass_id')
            if pid is None:
                continue
            if pid not in groups:
                order.append(pid)
            groups.setdefault(pid, []).append((w['x'], w['y'], w['z']))
        return [LineString([groups[p][0], groups[p][-1]])
                for p in order if len(groups[p]) >= 2]

    def _save_wkt_route(self):
        """Save the (possibly edited) survey passes as a WKT MULTILINESTRING Z — one
        LINESTRING per pass, vertices carrying the flight altitude. This is exactly the
        format Load route reads, so an edited route round-trips: edit → Save → Load."""
        if not self.survey_route:
            return
        lines = self._survey_pass_lines()
        if not lines:
            QMessageBox.warning(self, 'Save route', 'No valid passes to save.')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save route WKT',
                                              self._export_name('route.wkt'), 'WKT (*.wkt)')
        if not path:
            return
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(MultiLineString(lines).wkt)
        except OSError as e:
            QMessageBox.critical(self, 'Save route', f'Could not write the file:\n{e}')
            return
        self.statusBar().showMessage(f'Saved {len(lines)} passes → {path}')

    def _render_map_overlays(self, r):
        if self.mapview is None:
            return
        wps = [w for w in r.route
               if not (isinstance(w['z'], float) and math.isnan(w['z']))]
        est = r.estimate or {}
        rad = max(float(est.get('cell_size_m', 2.0)), 3.0)
        # An uploaded route is a set of INDEPENDENT passes — don't draw connectors
        # between them (the auto-planned route stays connected in flight order).
        connect = not self._route_active
        by_reason = est.get('failing_cells_by_reason')
        if by_reason:
            self.mapview.show_plan(wps, None, density_radius_m=rad,
                                   cells_by_reason=by_reason, connect_passes=connect)
        else:                       # older result shape: single-colour fallback
            self.mapview.show_plan(wps, est.get('failing_cells_geo', []),
                                   density_color='#ff9900', density_radius_m=rad,
                                   connect_passes=connect)

    # ---------------------------------------------------------------- render
    def _render_summary(self, r):
        if not r.route:
            self.lbl_summary.setText('No route produced (polygon too small or off the DTM).')
            return
        est = r.estimate or {}
        area = (f'{r.area_m2 / 1e6:.3f} km²' if r.area_m2 >= 1e6
                else f'{r.area_m2:,.0f} m²')
        plen_m = r.path_len_m
        plen = (f'{plen_m / 1000:.2f} km' if plen_m >= 1000
                else f'{plen_m:.0f} m')
        ncell = max(est.get('n_cells', 0), 1)
        cov = 100.0 * (est.get('n_cells', 0) - est.get('n_fail', 0)) / ncell
        n_passes = len({w.get('pass_id', 0) for w in r.route
                        if not (isinstance(w['z'], float) and math.isnan(w['z']))})

        rows = [
            ('<b>Polygon</b>', self._active_aoi_name()),
            ('Area', area),
            ('<b>Route</b>', ''),
            ('Passes', f'{n_passes}'),
            ('Path length', plen),
            ('Alt range', f'{r.alt_min:.0f} – {r.alt_max:.0f} m'),
        ]
        rows += [
            ('<b>Density estimate</b>', ''),
            ('Coverage', f'{cov:.1f}%'),
            ('Median density', f"{est.get('median_density', 0):.0f} pts/m²"),
            ('Average density', f"{est.get('mean_density', 0):.0f} pts/m²"),
        ]
        # Density bands: what fraction of AOI blocks fall in each 50-wide density band,
        # anchored at the target (min_points). Answers "how much of the area is well over
        # target vs just scraping it vs under."
        vals = est.get('in_region_density')
        thr = int(self._params().min_points)
        if vals is not None and getattr(vals, 'size', 0) and thr > 0:
            import numpy as np
            edges = [0]
            x = 50
            while x < thr:
                edges.append(x); x += 50
            edges.append(thr)
            counts, _ = np.histogram(vals, bins=edges + [np.inf])
            total = int(vals.size)
            rows.append((f'<b>Density bands</b> (target {thr})', ''))
            rows.append((f'≥ {thr} pts/m²', f'{100.0 * counts[-1] / total:.1f}%'))
            for i in range(len(counts) - 2, -1, -1):
                lo, hi = edges[i], edges[i + 1]
                lbl = f'below {hi}' if lo == 0 else f'{lo} – {hi}'
                rows.append((lbl, f'{100.0 * counts[i] / total:.1f}%'))
        # Failure breakdown by CAUSE — swatch colours match the map overlay, so the
        # operator reads why each patch is orange/red/etc. and what lever fixes it.
        # 'thin' folds in the uncovered (gap) cells — both are "under target coverage"
        # and share the density gradient; range & shadow stay distinct causes.
        _reason_counts = {'range': est.get('n_beyond_range', 0),
                          'shadow': est.get('n_shadow', 0),
                          'thin': est.get('n_thin', 0) + est.get('n_gap', 0)}
        if any(_reason_counts.values()):
            rows.append(('<b>Why cells fail</b>', ''))
            for key in ('range', 'shadow', 'thin'):
                n = _reason_counts[key]
                if not n:
                    continue
                label, lever = FAILURE_REASON_LABEL[key]
                if key == 'thin':
                    # gradient swatch: red (empty / uncovered) → yellow (at target)
                    swatch = ('<span style="color:#ff0000">■</span>'
                              '<span style="color:#ff9900">■</span>'
                              '<span style="color:#ffee00">■</span>')
                    label = 'Under target (empty → target)'
                else:
                    swatch = f'<span style="color:{FAILURE_REASON_STYLE[key][0]}">■</span>'
                rows.append((f'{swatch} {label}', f'{n:,} cells · <i>{lever}</i>'))

        html = ['<table cellspacing=6>']
        for k, val in rows:
            html.append(f'<tr><td>{k}</td><td><b>{val}</b></td></tr>')
        html.append('</table>')
        self.lbl_summary.setText(''.join(html))
