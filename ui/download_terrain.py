"""The "Download terrain" window: choose an area, get the open GEDTM30 model for it."""
import threading

from pyproj import Transformer
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QLayout, QLineEdit, QProgressBar, QVBoxLayout)

from lidarplan import gedtm
from lidarplan.terrain import utm_epsg

from .geo import UTM_EPSG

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


class DownloadTerrainDialog(QDialog):
    """`area` = (bounds, crs) already known from a polygon, or None to ask for a centre and size.
    After it is accepted, `path` is the downloaded file."""

    def __init__(self, area=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Download terrain')
        self.area, self.path, self._job = area, None, None
        lay = QVBoxLayout(self)
        info = QLabel('Open terrain model <b>GEDTM30</b> (OpenGeoHub): bare earth, 30 m cells, heights '
                      'above EGM2008. Narrow gullies and cliffs are smoothed, so use a better DTM '
                      f'where you have one.<br><br>The area is sent to {gedtm.HOST}.')
        info.setWordWrap(True); info.setFixedWidth(400)
        lay.addWidget(info)
        form = QFormLayout()
        self.ed_centre = QLineEdit()
        self.ed_centre.setPlaceholderText('700000, 3615000   or   32.687, 35.390')
        self.ed_centre.setToolTip('UTM 36N easting, northing, or latitude, longitude')
        self.sp_side = QDoubleSpinBox()
        self.sp_side.setRange(1, gedtm.MAX_SIDE_M / 1000); self.sp_side.setDecimals(0)
        self.sp_side.setValue(8); self.sp_side.setSuffix(' km')
        if area is None:
            form.addRow('Centre', self.ed_centre)
            form.addRow('Side length', self.sp_side)
        else:
            form.addRow('Area', QLabel(f'around the polygon, with {MARGIN_M / 1000:g} km on each side'))
        lay.addLayout(form)
        self.lbl_state = QLabel(''); self.lbl_state.setWordWrap(True)
        self.lbl_state.setFixedWidth(400)
        self.bar = QProgressBar(); self.bar.setRange(0, 0); self.bar.hide()
        lay.addWidget(self.lbl_state); lay.addWidget(self.bar)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.btn_get = self.buttons.addButton('Download', QDialogButtonBox.ActionRole)
        self.btn_get.setDefault(True)
        self.btn_get.clicked.connect(self._start)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self._timer = QTimer(self); self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        lay.setSizeConstraint(QLayout.SetFixedSize)      # grows with the message shown

    def _start(self):
        area = self.area
        if area is None:
            try:
                area = area_around_point(*parse_centre(self.ed_centre.text()), self.sp_side.value())
            except ValueError as e:
                self.lbl_state.setText(str(e)); return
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
        for w in (self.btn_get, self.ed_centre, self.sp_side):
            w.setEnabled(not on)
        if on:
            self.lbl_state.setText('Downloading…')

    def _poll(self):
        if not self._job:
            return
        self._timer.stop()
        self._busy(False)
        if 'error' in self._job:
            self.lbl_state.setText(self._job['error']); return
        self.path = self._job['path']
        self.accept()

    def reject(self):
        self._timer.stop()
        super().reject()
