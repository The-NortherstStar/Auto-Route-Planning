"""Downloading open terrain (GEDTM30), against a local stand-in for the online file."""
import os
import sys
import time
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src'), os.path.join(_ROOT, 'tests')]
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np                                          # noqa: E402
import pytest                                               # noqa: E402
import rasterio                                             # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, QUrl                        # noqa: E402
from PySide6.QtGui import QColor, QPixmap                    # noqa: E402
from PySide6.QtTest import QTest                            # noqa: E402
from PySide6.QtWidgets import QApplication                  # noqa: E402
from rasterio.transform import from_origin                  # noqa: E402
from shapely.geometry import Polygon, mapping               # noqa: E402

_app = QApplication.instance() or QApplication([])
from lidarplan import gedtm                                 # noqa: E402
from lidarplan.terrain import build_terrain                 # noqa: E402
from lidarplan_site import CX, CY, hexagon                  # noqa: E402
from ui import download_terrain as dt                       # noqa: E402
from ui import tile_map                                     # noqa: E402
from ui.main_window import MainWindow                       # noqa: E402

LON, LAT = 35.1337, 32.6545                                 # about CX, CY
FMAX = 3.4028234663852886e+38


@pytest.fixture(autouse=True)
def tiles(tmp_path, monkeypatch):
    """No test asks the real map server: green tiles from a folder, for zoom 14 only."""
    root = tmp_path / 'tiles'; root.mkdir()
    pic = QPixmap(256, 256); pic.fill(QColor('#00ff00')); pic.save(str(root / 'green.png'))
    monkeypatch.setenv('LIDARPLAN_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setattr(tile_map, 'TILE_URL', QUrl.fromLocalFile(str(root)).toString() + '/green.png?{z}/{x}/{y}')
    return root


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A lon/lat file like the online one: 1 arc-second, float-max nodata, a wrong scale of 0.1.
    Heights rise 1000 m per degree east; no data (sea) west of 35.05."""
    n, r = 720, 1 / 3600
    lon = 35.03 + (np.arange(n) + 0.5) * r
    z = np.tile(100 + 1000 * (lon - 35.03), (n, 1)).astype('float32')
    z[:, lon < 35.05] = FMAX
    path = str(tmp_path / 'model.tif')
    with rasterio.open(path, 'w', driver='GTiff', width=n, height=n, count=1, dtype='float32',
                       crs='EPSG:4326', nodata=FMAX, transform=from_origin(35.03, 32.75, r, r)) as d:
        d.write(z, 1)
        d.scales = (0.1,)
    monkeypatch.setattr(gedtm, 'URL', path)
    monkeypatch.setenv('LIDARPLAN_CACHE', str(tmp_path / 'cache'))
    return path


def test_heights_are_metres_in_the_survey_crs_and_cached(model, monkeypatch):
    area = dt.area_around_point(LON, LAT, 4)
    path = gedtm.fetch(*area)
    with rasterio.open(path) as d:
        assert d.crs.to_epsg() == 32636 and d.res == (10, 10) and d.shape == (400, 400)
        x, y = d.transform * (200, 200)
        lon = dt.Transformer.from_crs(32636, 4326, always_xy=True).transform(x, y)[0]
        assert abs(d.read(1)[199:201, 199:201].mean() - (100 + 1000 * (lon - 35.03))) < 0.1
        assert d.tags()['VERTICAL_DATUM'] == gedtm.DATUM
    monkeypatch.setattr(gedtm, 'URL', 'gone.tif')
    assert gedtm.fetch(*area) == path                       # no second download


def test_sea_failure_and_size(model, monkeypatch):
    part = gedtm.fetch(*dt.area_around_point(35.05, LAT, 2))
    with rasterio.open(part) as d:
        a = d.read(1)
    assert (a == gedtm.NODATA).any() and a[a != gedtm.NODATA].min() > 100
    with pytest.raises(ValueError, match='no heights'):
        gedtm.fetch(*dt.area_around_point(35.038, LAT, 1))
    with pytest.raises(ValueError, match='30 km'):
        gedtm.fetch((0, 0, 40_000, 1000), 'EPSG:32636')
    monkeypatch.setattr(gedtm, 'URL', 'gone.tif')
    with pytest.raises(OSError, match=gedtm.HOST):
        gedtm.fetch(*dt.area_around_point(LON, LAT, 3))
    assert len(list(gedtm.cache_dir().glob('*.tif'))) == 1      # failures leave nothing behind


def test_centre_and_polygon_areas():
    assert dt.parse_centre('32.5, 35.1') == (35.1, 32.5)
    assert dt.parse_centre(f'{CX}, {CY}') == pytest.approx((LON, LAT), abs=0.01)
    for bad in ('', '1', 'a b', '5, 200000', '1 2 3'):
        with pytest.raises(ValueError):
            dt.parse_centre(bad)
    b, crs = dt.area_around_polygons([Polygon(hexagon())])
    assert crs == 'EPSG:32636' and b[0] == pytest.approx(CX - 450 - dt.MARGIN_M)
    assert dt.area_around_polygons([Polygon(hexagon(epsg=4326))])[1] == 'EPSG:4326'


@pytest.fixture
def win(tmp_path):
    store = str(tmp_path / 'settings.ini')
    with mock.patch.object(MainWindow, '_settings', lambda self: QSettings(store, QSettings.IniFormat)):
        w = MainWindow(); w.show(); _app.processEvents()
        yield w
        w.close()


def _run(dlg, end):
    """Click Download and run the event loop until end(dlg)."""
    dlg.show(); dlg.btn_get.click()
    t0 = time.monotonic()
    while not end(dlg):
        assert time.monotonic() - t0 < 60, 'timed out'
        _app.processEvents(); time.sleep(0.01)
    return dlg.result()


def _accepting(dlg):
    return _run(dlg, lambda d: d.path is not None)


@pytest.mark.parametrize('epsg', [32636, 4326])
def test_window_downloads_around_a_waiting_polygon_and_keeps_it(win, model, epsg):
    poly = Polygon(hexagon(epsg=epsg))
    win._pending_aoi = poly
    with mock.patch.object(dt.DownloadTerrainDialog, 'exec', _accepting):
        win.btn_get_dtm.click()
        assert win.dtm.src.crs.to_epsg() == epsg and win.drawn_polygon.equals(poly)
        assert win.btn_compute.isEnabled()
        T = build_terrain(win.dtm_path, list(poly.exterior.coords))
        assert not T.missing.any()                          # the margin is enough for the planner
        # again, now around the polygon on the map
        win._on_polygon_drawn(mapping(poly.buffer(poly.length / 50)))
        now = win.drawn_polygon
        win._download_dtm()
    assert win.drawn_polygon.equals(now) and win._pending_aoi is None


def test_low_ground_is_reported(win, model):
    with mock.patch.object(dt.DownloadTerrainDialog, 'exec', _accepting), \
            mock.patch.object(gedtm, 'FLOOR_M', 5000.0), \
            mock.patch('ui.main_window.QMessageBox.warning') as warn:
        win._pending_aoi = Polygon(hexagon())
        win._download_dtm()
    assert 'Dead Sea' in warn.call_args[0][2]


def _pump(until, timeout=20):
    t0 = time.monotonic()
    while not until():
        assert time.monotonic() - t0 < timeout, 'timed out'
        _app.processEvents(); time.sleep(0.01)


def _click(m, lonlat):
    QTest.mouseClick(m, Qt.LeftButton, pos=m.pos_of(*lonlat).toPoint())


SQUARE = [(LON - .004, LAT - .004), (LON + .004, LAT - .004), (LON + .004, LAT + .004), (LON - .004, LAT + .004)]


def test_map_positions_zoom_and_tiles(tiles):
    m = tile_map.TileMap(); m.resize(600, 400); m.look_at(LON, LAT, 14); m.show()
    for p in ((0, 0), (300, 200), (599, 399)):
        q = m.pos_of(*m.lonlat_at(QPointF(*p)))
        assert (q.x(), q.y()) == pytest.approx(p, abs=1e-3)
    assert m.lonlat_at(QPointF(300, 200)) == pytest.approx((LON, LAT))
    at = QPointF(100, 50); before = m.lonlat_at(at)
    m.zoom_by(2, at)
    assert m.zoom == 16 and m.lonlat_at(at) == pytest.approx(before)
    # the known tile of a known place: zoom 10, Jerusalem
    u, v = tile_map.to_world(35.2137, 31.7683)
    assert (int(u * 1024), int(v * 1024)) == (612, 416)
    _pump(lambda: m._tiles and not m._asked)
    assert m.grab().toImage().pixelColor(300, 100) == QColor('#00ff00') and not m.offline
    m.fit(SQUARE)
    assert all(m.rect().contains(m.pos_of(*c).toPoint()) for c in SQUARE)
    m.close()


def test_map_says_when_it_cannot_load(monkeypatch):
    monkeypatch.setattr(tile_map, 'TILE_URL', 'file:///nowhere/{z}/{x}/{y}.png')
    m = tile_map.TileMap(); m.show()
    _pump(lambda: m.offline)
    n = len(m._failed); m.grab(); _app.processEvents()
    assert not m._asked and len(m._failed) == n            # does not keep asking
    m.close()


def test_drawing_with_the_mouse():
    dlg = dt.DownloadTerrainDialog(); dlg.show(); _app.processEvents()
    m = dlg.map; m.look_at(LON, LAT, 14)
    assert dlg.btn_get.isEnabled()
    for c in SQUARE[:3]:
        _click(m, c)
    assert len(m.corners) == 3 and not m.closed and not dlg.btn_get.isEnabled()
    # moving the map neither adds a corner nor moves those there are
    at = m.pos_of(LON, LAT).toPoint()
    QTest.mousePress(m, Qt.LeftButton, pos=at)
    for d in (10, 40):
        QTest.mouseMove(m, at + QPoint(d, 0))
    QTest.mouseRelease(m, Qt.LeftButton, pos=at + QPoint(40, 0))
    assert len(m.corners) == 3 and m.pos_of(LON, LAT).x() == pytest.approx(at.x() + 40, abs=1.5)
    QTest.keyClick(m, Qt.Key_Backspace); assert len(m.corners) == 2
    _click(m, SQUARE[2]); time.sleep(0.01)
    end = m.pos_of(*SQUARE[3]).toPoint()
    QTest.mouseClick(m, Qt.LeftButton, pos=end); QTest.mouseDClick(m, Qt.LeftButton, pos=end)
    assert m.closed and len(m.corners) == 4 and dlg.btn_get.isEnabled()
    assert '0.67 km²' in dlg.lbl_poly.text()
    for a, b in zip(m.corners, SQUARE):
        assert a == pytest.approx(b, abs=1e-4)
    # drag a corner across: the sides cross
    a, b = m.pos_of(*m.corners[0]).toPoint(), m.pos_of(LON + .008, LAT + .001).toPoint()
    QTest.mousePress(m, Qt.LeftButton, pos=a); QTest.mouseMove(m, b); QTest.mouseRelease(m, Qt.LeftButton, pos=b)
    assert m.corners[0] == pytest.approx((LON + .008, LAT + .001), abs=1e-4)
    assert 'cross' in dlg.lbl_poly.text() and not dlg.btn_get.isEnabled()
    m.corners = [(LON + 10 * (x - LON), LAT + 10 * (y - LAT)) for x, y in SQUARE]; m.changed.emit()
    assert 'at most 6 km²' in dlg.lbl_poly.text() and not dlg.btn_get.isEnabled()
    dlg.btn_clear.click()
    assert not m.corners and dlg.btn_get.isEnabled()
    for c in SQUARE[:3]:
        _click(m, c)
    QTest.keyClick(m, Qt.Key_Return)
    assert m.closed and dlg.isVisible() and dlg._job is None      # Enter closed the polygon only
    dlg.reject()


def _drawing(dlg):
    dlg.map.look_at(LON, LAT, 14); dlg.show(); _app.processEvents()
    for c in SQUARE:
        _click(dlg.map, c)
    _click(dlg.map, SQUARE[0])                              # on the first corner: closed
    return _accepting(dlg)


def test_polygon_drawn_on_the_map_is_ready_to_plan(win, model):
    with mock.patch.object(dt.DownloadTerrainDialog, 'exec', _drawing):
        win.btn_get_dtm.click()
        poly = win.drawn_polygon
        assert win.dtm.src.crs.to_epsg() == 32636 and win.btn_compute.isEnabled()
        assert poly.area == pytest.approx(0.67e6, rel=0.02)
        assert not build_terrain(win.dtm_path, list(poly.exterior.coords)).missing.any()
        win._pending_aoi_set = [('a', poly), ('b', poly)]    # drawing wins over polygons loaded before
        win._download_dtm()
    assert win._pending_aoi_set is None and win._pending_aoi is None and len(win._aoi_set) == 0
    # the place is remembered, and the polygon there is shown
    dlg = dt.DownloadTerrainDialog(store=win._settings())
    assert dlg.map.centre() == pytest.approx((LON, LAT), abs=1e-3) and dlg.map.zoom == 14
    dlg = dt.DownloadTerrainDialog([poly], 'EPSG:32636')
    assert dlg.map.centre() == pytest.approx((LON, LAT), abs=1e-3) and len(dlg.map.shown) == 1


def test_go_to_errors_and_closing_while_downloading(model, monkeypatch):
    dlg = dt.DownloadTerrainDialog()
    dlg.show(); dlg.btn_go.click()
    assert dlg.lbl_state.text() == 'Enter two numbers.'
    dlg.ed_centre.setText(f'{LAT}, {LON}')
    QTest.keyClick(dlg.ed_centre, Qt.Key_Return)
    assert dlg.map.centre() == pytest.approx((LON, LAT)) and dlg._job is None and dlg.isVisible()
    monkeypatch.setattr(gedtm, 'URL', 'gone.tif')
    _run(dlg, lambda d: gedtm.HOST in d.lbl_state.text())
    assert dlg.path is None and dlg.btn_get.isEnabled() and dlg.isVisible()
    monkeypatch.setattr(gedtm, 'fetch', lambda *a: time.sleep(0.5) or 'late.tif')
    dlg.btn_get.click(); dlg.reject()
    time.sleep(0.7); _app.processEvents()
    assert dlg.path is None and not dlg.isVisible()
