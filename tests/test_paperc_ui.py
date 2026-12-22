"""The "Paper C plan" mode in the real main window (offscreen Qt): planning runs off the UI
thread, can be cancelled, draws one colour per scan, and shares the window with the
constant-altitude planner."""
import os
import sys
import time
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src'), os.path.join(_ROOT, 'tests')]
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest                                               # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox     # noqa: E402
from shapely.geometry import Polygon, mapping               # noqa: E402

_app = QApplication.instance() or QApplication([])
from lidarplan_site import hexagon, write_dtm               # noqa: E402
from ui.main_window import MainWindow                    # noqa: E402


def _pump(until, timeout=120):
    """Run the UI's event loop until `until()`; returns the longest time it was blocked."""
    t0 = last = time.monotonic()
    worst = 0.0
    while not until():
        assert time.monotonic() - t0 < timeout, 'timed out'
        _app.processEvents()
        time.sleep(0.005)
        now = time.monotonic()
        worst, last = max(worst, now - last), now
    return worst


@pytest.fixture
def win(tmp_path):
    """Main window with the synthetic DTM open, a polygon drawn and Paper C mode chosen."""
    w = MainWindow(); w.resize(1280, 820); w.show(); _app.processEvents()
    dtm = write_dtm(tmp_path / 'd.tif', 2039)
    with mock.patch('ui.main_window.QFileDialog.getOpenFileName', return_value=(dtm, '')):
        w._open_dtm()
    w._on_polygon_drawn(mapping(Polygon(hexagon(r=300, epsg=2039))))
    w._set_mode('paperc')
    yield w
    w.close()


def _plan(w):
    w.btn_compute.click()
    worst = _pump(lambda: w._paper_worker is None)
    assert w.paper_plan is not None, w.statusBar().currentMessage()
    return worst


def test_mode_switches_the_sidebar(win):
    assert win.btn_compute.text() == 'Plan with Paper C'
    assert win.gb_paper.isVisible() and not win.gb_flight.isVisible() and not win.gb_scan.isVisible()
    win._set_mode('constant')
    assert win.btn_compute.text() == 'Compute Route'
    assert not win.gb_paper.isVisible() and win.gb_flight.isVisible() and win.gb_scan.isVisible()


def test_plan_runs_off_the_ui_thread_and_is_drawn(win):
    win.btn_compute.click()
    assert win._paper_worker is not None and win.btn_compute.text() == 'Cancel planning'
    assert not win.menu_file.isEnabled() and not win.gb_aoi.isEnabled()
    assert not win.mapview.btn_draw.isEnabled()
    worst = _pump(lambda: win._paper_worker is None)
    assert worst < 2.0, f'the window froze for {worst:.1f} s'
    res = win.paper_plan
    assert res is not None and win.menu_file.isEnabled() and win.mapview.btn_draw.isEnabled()
    # every scan drawn, in its own colour, inside the window's own coordinate frame
    assert len(res.scans) == len(res.plan.scans) >= 2
    assert all(a['color'] != b['color'] for a, b in zip(res.scans, res.scans[1:]))
    m = win.mapview
    assert m._scan_group is not None
    area = Polygon(hexagon(r=300, epsg=2039)).buffer(400)
    assert all(area.contains(Polygon([(x, y), (x + 1, y), (x, y + 1)]))
               for s in res.scans for q in s['pieces'] for x, y, _ in q['pts'])
    text = win.lbl_summary.text()
    for part in ('Paper C plan', 'Scans', 'Time', 'pts/m²', f"{100 * res.plan.density['share']:.1f}%"):
        assert part in text
    # the constant-altitude tools would misread these lines: they stay off
    assert win.result is None
    assert not any(b.isEnabled() for b in (win.btn_csv, win.btn_geojson, win.act_save_route, m.btn_edit))
    # hovering a line names its scan and altitude
    ax, ay, bx, by, za, zb, _ = m._scan_segs[0]
    from PySide6.QtCore import QPointF
    tip = m.hover_tip_text(QPointF((ax + bx) / 2, (ay + by) / 2))
    assert 'Scan 1' in tip and f'{(za + zb) / 2:.0f} m' in tip
    # survives the map being redrawn
    m.btn_focus.click(); assert m._scan_group is not None
    win._clear_results()
    assert win.paper_plan is None and m._scan_group is None and m._scan_segs == []


def test_cancel_keeps_the_previous_result(win):
    win._set_mode('constant'); win._compute()
    before = win.result
    assert before.route
    win._set_mode('paperc'); win.btn_compute.click()
    _pump(lambda: win._progress.value() >= 5)
    assert win.btn_cancel.isVisible()
    t = time.monotonic(); win.btn_cancel.click()
    assert not win.btn_compute.isEnabled()
    _pump(lambda: win._paper_worker is None)
    assert time.monotonic() - t < 10 and not win.btn_cancel.isVisible()
    assert win.result is before and win.paper_plan is None
    assert win.mapview.btn_edit.isEnabled() and win.btn_csv.isEnabled()
    assert win.btn_compute.isEnabled() and win.btn_compute.text() == 'Plan with Paper C'
    assert 'Density estimate' in win.lbl_summary.text()


def test_each_planner_replaces_the_other(win):
    _plan(win)
    win._set_mode('constant')
    with mock.patch('ui.main_window.QMessageBox.question', return_value=QMessageBox.No):
        win._compute()
    assert win.paper_plan is not None and win.result is None
    with mock.patch('ui.main_window.QMessageBox.question', return_value=QMessageBox.Yes):
        win._compute()
    assert win.paper_plan is None and win.result.route and win.mapview._scan_group is None


def test_failure_is_reported(win):
    with mock.patch('ui.paperc.run', side_effect=ValueError('no terrain here')), \
            mock.patch('ui.main_window.QMessageBox.critical') as crit:
        win.btn_compute.click()
        _pump(lambda: win._paper_worker is None)
    assert 'no terrain here' in crit.call_args[0] and win.paper_plan is None
    assert win.gb_data.isEnabled()


def test_switching_polygons_keeps_each_plan(win):
    a = Polygon(hexagon(r=300, epsg=2039))
    from shapely.affinity import translate
    assert win._start_aoi_set([('a', a), ('b', translate(a, 500, 0))])
    _plan(win)
    plan = win.paper_plan
    win._switch_aoi(1)
    assert win.paper_plan is None and win.mapview._scan_group is None
    assert win._slot_has_route(0) and not win._slot_has_route(1)
    win._switch_aoi(0)
    assert win.paper_plan is plan and win.mapview._scan_group is not None
    assert 'Paper C plan' in win.lbl_summary.text()


def test_closing_the_window_stops_planning(win):
    win.btn_compute.click()
    w = win._paper_worker
    _pump(lambda: win._progress.value() >= 5)
    win.close()
    assert w.isFinished()


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
