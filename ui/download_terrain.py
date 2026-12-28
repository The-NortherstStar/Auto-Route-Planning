"""The "Pick area on map" window: draw the survey polygon on a street map (or type a place) and get
the open terrain model GEDTM30 around it."""
import threading

from pyproj import Transformer
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QVBoxLayout)
from shapely.geometry import Polygon
from shapely.ops import transform

from lidarplan import gedtm
from lidarplan.terrain import utm_epsg

from .geo import UTM_EPSG
from .planning import MAX_AOI_M2
from .tile_map import TILE_HOST, TileMap

MARGIN_M = 1500.0            # terrain kept around a polygon: turns, transit and the view need it


def parse_centre(text):
    """'easting, northing' (UTM 36N) or 'latitude, longitude' -> (lon, lat). ValueError if neither."""
    parts = text.replace(',', ' ').split()
    if len(parts) != 2:
        raise ValueError('Enter two numbers.')
    try:
        a, b = map(float, parts)
    except ValueError:
        raise ValueError('Enter two numbers.') from None
    if abs(a) <= 90 and abs(b) <= 180:
        return b, a
    if 100_000 <= a <= 900_000 and 0 <= b <= 10_000_000:
        return Transformer.from_crs(UTM_EPSG, 4326, always_xy=True).transform(a, b)
    raise ValueError('Not a UTM 36N easting, northing or a latitude, longitude.')


def area_around_point(lon, lat, side_km):
    """(bounds, crs) of a square around a point, in the UTM zone it lies in."""
    epsg = utm_epsg(lon, lat)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    x, y, r = round(x, -1), round(y, -1), side_km * 500.0
    return (x - r, y - r, x + r, y + r), f'EPSG:{epsg}'


def area_around_polygons(polys, crs=None):
    """(bounds, crs) around polygons, in their own CRS so that they fit the terrain. A polygon
    file does not name its CRS: lon/lat if the numbers can be that, otherwise UTM 36N."""
    x0, y0 = min(p.bounds[0] for p in polys), min(p.bounds[1] for p in polys)
    x1, y1 = max(p.bounds[2] for p in polys), max(p.bounds[3] for p in polys)
    lonlat = -180 <= x0 and x1 <= 180 and -90 <= y0 and y1 <= 90
    crs = crs or ('EPSG:4326' if lonlat else f'EPSG:{UTM_EPSG}')
    rx, ry = gedtm.cell_size(gedtm.CRS.from_user_input(crs), (x0, y0, x1, y1))
    mx, my = MARGIN_M / gedtm.RES_M * rx, MARGIN_M / gedtm.RES_M * ry
    return (x0 - mx, y0 - my, x1 + mx, y1 + my), crs


def to_utm_polygon(corners):
    """[(lon, lat)] -> (polygon, crs) in the UTM zone it lies in."""
    p = Polygon(corners)
    epsg = utm_epsg(p.centroid.x, p.centroid.y)
    return transform(Transformer.from_crs(4326, epsg, always_xy=True).transform, p), f'EPSG:{epsg}'


class DownloadTerrainDialog(QDialog):
    """`polys` in `crs` = the polygons loaded or drawn before, if any: they are shown, and the
    terrain is taken around them unless a new one is drawn. After the dialog is accepted, `path` is
    the terrain file and `polygon` the newly drawn polygon in that file's CRS, or None.
    `store` (QSettings) remembers the place last looked at."""

    def __init__(self, polys=(), crs=None, store=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Pick area on map')
        self.area = area_around_polygons(polys, crs) if polys else None
        self.store, self.path, self.polygon, self._job = store, None, None, None
        lay = QVBoxLayout(self)
        self.map = TileMap(); lay.addWidget(self.map, 1)
        row = QHBoxLayout()
        self.lbl_poly = QLabel(); self.lbl_poly.setWordWrap(True); row.addWidget(self.lbl_poly, 1)
        self.btn_clear = QPushButton('Clear'); self.btn_clear.clicked.connect(self.map.clear)
        self.btn_out = QPushButton('−'); self.btn_out.clicked.connect(lambda: self.map.zoom_by(-1))
        self.btn_in = QPushButton('+'); self.btn_in.clicked.connect(lambda: self.map.zoom_by(1))
        for b in (self.btn_clear, self.btn_out, self.btn_in):
            row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.ed_centre = QLineEdit()
        self.ed_centre.setPlaceholderText('700000, 3615000   or   32.687, 35.390')
        self.ed_centre.setToolTip('UTM 36N easting, northing, or latitude, longitude')
        self.ed_centre.returnPressed.connect(self._go)
        self.btn_go = QPushButton('Go'); self.btn_go.clicked.connect(self._go)
        self.sp_side = QDoubleSpinBox()
        self.sp_side.setRange(1, gedtm.MAX_SIDE_M / 1000); self.sp_side.setDecimals(0)
        self.sp_side.setValue(8); self.sp_side.setSuffix(' km')
        self.sp_side.setToolTip('Side of the square downloaded when there is no polygon')
        row.addWidget(QLabel('Go to')); row.addWidget(self.ed_centre, 1); row.addWidget(self.btn_go)
        self.lbl_side = QLabel('Area without a polygon'); row.addWidget(self.lbl_side)
        row.addWidget(self.sp_side)
        lay.addLayout(row)
        info = QLabel('Terrain: <b>GEDTM30</b> (OpenGeoHub), bare earth, 30 m cells, heights above EGM2008. '
                      'Narrow gullies and cliffs are smoothed, so use a better DTM where you have one. '
                      f'The places you look at are sent to {TILE_HOST}, the area to {gedtm.HOST}.')
        info.setWordWrap(True)
        lay.addWidget(info)
        self.lbl_state = QLabel(''); self.lbl_state.setWordWrap(True)
        self.bar = QProgressBar(); self.bar.setRange(0, 0); self.bar.hide()
        lay.addWidget(self.lbl_state); lay.addWidget(self.bar)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.btn_get = self.buttons.addButton('Get terrain', QDialogButtonBox.ActionRole)
        self.btn_get.clicked.connect(self._start)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)                      # Enter belongs to the map and to Go
        self._timer = QTimer(self); self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self.map.changed.connect(self._show_polygon)
        self.resize(900, 720)
        self.map.resize(880, 480)                        # for fit() before the first layout
        if polys:
            back = Transformer.from_crs(self.area[1], 4326, always_xy=True).transform
            self.map.shown = [list(transform(back, p).exterior.coords) for p in polys]
            self.map.fit([c for ring in self.map.shown for c in ring])
        elif store is not None and store.contains('map/zoom'):
            self.map.look_at(store.value('map/lon', type=float), store.value('map/lat', type=float),
                             store.value('map/zoom', type=int))
        self._show_polygon()

    def _show_polygon(self):
        """Describe the polygon, or how to draw one, and allow the download if it can be used."""
        m = self.map
        ok = True
        if m.closed:
            p, _ = to_utm_polygon(m.corners)
            km2 = p.area / 1e6
            if not p.is_valid:
                ok, text = False, '⚠ The sides cross each other. Drag a corner, or clear it.'
            elif p.area > MAX_AOI_M2:
                ok, text = False, f'⚠ {km2:.2f} km²: at most {MAX_AOI_M2 / 1e6:.0f} km² can be planned.'
            else:
                text = f'✓ Polygon of {km2:.2f} km². Drag its corners to change it.'
        elif m.corners:
            ok, text = False, ('Click the next corner. Double-click or Enter finishes, Backspace takes one back.'
                               if len(m.corners) > 1 else 'Click the next corner.')
        elif self.area is not None:
            text = 'Terrain will cover the dashed polygon. Click on the map to draw a new one instead.'
        else:
            text = 'Click on the map to draw the survey polygon. Drag to move, wheel to zoom.'
        self.lbl_poly.setText(text)
        self.btn_get.setEnabled(ok and self._job is None)
        self.btn_clear.setEnabled(bool(m.corners))
        free = not m.corners and self.area is None
        self.lbl_side.setEnabled(free); self.sp_side.setEnabled(free)

    def _go(self):
        try:
            lon, lat = parse_centre(self.ed_centre.text())
        except ValueError as e:
            self.lbl_state.setText(str(e)); return
        self.lbl_state.setText('')
        self.map.look_at(lon, lat, max(self.map.zoom, 14))
        self.map.retry()

    def _start(self):
        self.polygon = None
        if self.map.closed:
            self.polygon, crs = to_utm_polygon(self.map.corners)
            area = area_around_polygons([self.polygon], crs)
        else:
            area = self.area or area_around_point(*self.map.centre(), self.sp_side.value())
        # GDAL cannot be stopped in the middle of a read. A daemon thread that only fills `job`
        # lets the window (and the app) close meanwhile; its result is then ignored.
        job = self._job = {}

        def work():
            try:
                job['path'] = gedtm.fetch(*area)
            except Exception as e:
                job['error'] = str(e) or type(e).__name__
        self._busy(True)
        threading.Thread(target=work, daemon=True).start()
        self._timer.start()

    def _busy(self, on):
        self.bar.setVisible(on)
        for w in (self.map, self.btn_get, self.btn_clear, self.ed_centre, self.btn_go, self.sp_side):
            w.setEnabled(not on)
        if on:
            self.lbl_state.setText('Downloading terrain…')

    def _poll(self):
        if not self._job:
            return
        self._timer.stop()
        job, self._job = self._job, None
        self._busy(False); self._show_polygon()
        if 'error' in job:
            self.lbl_state.setText(job['error']); return
        self.path = job['path']
        self.accept()

    def done(self, result):
        self._timer.stop()
        if self.store is not None:
            lon, lat = self.map.centre()
            for k, v in (('lon', lon), ('lat', lat), ('zoom', self.map.zoom)):
                self.store.setValue(f'map/{k}', v)
        super().done(result)
