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
from PySide6.QtCore import QSettings                        # noqa: E402
from PySide6.QtWidgets import QApplication                  # noqa: E402
from rasterio.transform import from_origin                  # noqa: E402
from shapely.geometry import Polygon, mapping               # noqa: E402

_app = QApplication.instance() or QApplication([])
from lidarplan import gedtm                                 # noqa: E402
from lidarplan.terrain import build_terrain                 # noqa: E402
from lidarplan_site import CX, CY, hexagon                  # noqa: E402
from ui import download_terrain as dt                       # noqa: E402
from ui.main_window import MainWindow                       # noqa: E402

LON, LAT = 35.1337, 32.6545                                 # about CX, CY
FMAX = 3.4028234663852886e+38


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
    assert len(list(gedtm.cache_dir().iterdir())) == 1      # failures leave nothing behind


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


def test_window_shows_errors_and_can_be_closed_while_downloading(model, monkeypatch):
    dlg = dt.DownloadTerrainDialog()
    dlg.show(); dlg.btn_get.click()
    assert dlg.lbl_state.text() == 'Enter two numbers.' and dlg.btn_get.isEnabled()
    dlg.ed_centre.setText(f'{LAT}, {LON}')
    monkeypatch.setattr(gedtm, 'URL', 'gone.tif')
    _run(dlg, lambda d: gedtm.HOST in d.lbl_state.text())
    assert dlg.path is None and dlg.btn_get.isEnabled() and dlg.isVisible()
    monkeypatch.setattr(gedtm, 'fetch', lambda *a: time.sleep(0.5) or 'late.tif')
    dlg.btn_get.click(); dlg.reject()
    time.sleep(0.7); _app.processEvents()
    assert dlg.path is None and not dlg.isVisible()
