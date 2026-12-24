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

import numpy as np                                          # noqa: E402
import pytest                                               # noqa: E402
from PySide6.QtCore import QPointF, QSettings               # noqa: E402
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
    # settings go to a file of this test: never read or change the user's own
    store = str(tmp_path / 'settings.ini')
    with mock.patch.object(MainWindow, '_settings', lambda self: QSettings(store, QSettings.IniFormat)):
        yield from _window(tmp_path)


def _window(tmp_path):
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
    assert win.btn_compute.text() == 'Plan'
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
    # the constant-altitude results stay out of it
    assert win.result is None and not win.act_save_route.isEnabled()
    assert all(b.isEnabled() for b in (win.btn_csv, win.btn_geojson, win.btn_3d, m.btn_edit))
    # hovering a line names its scan and altitude
    ax, ay, bx, by, za, zb, _ = m._scan_segs[0]
    tip = m.hover_tip_text(QPointF((ax + bx) / 2, (ay + by) / 2))
    assert 'Scan 1' in tip and f'{(za + zb) / 2:.0f} m' in tip
    # survives the map being redrawn
    m.btn_focus.click(); win._render_map(focus=True); assert m._scan_group is not None
    win._clear_results()
    assert win.paper_plan is None and m._scan_group is None and m._scan_segs == []


def test_cancel_keeps_the_previous_result(win):
    win._on_polygon_drawn(mapping(Polygon(hexagon(r=700, epsg=2039))))     # big enough to be caught planning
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
    assert win.btn_compute.isEnabled() and win.btn_compute.text() == 'Plan'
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
    assert 'Paper C plan' in win.lbl_summary.text() and win.plan_tree.res is plan


# ------------------------------------------------------------ step 2: settings
def test_every_setting_can_be_edited_and_reset(win):
    from dataclasses import fields
    from lidarplan.params import Params
    s = win.settings_panel
    names = [f.name for f in fields(Params)]
    assert sorted(s.fields) == sorted(names)
    assert s.params() == Params() and not any(b.isEnabled() for b in s.resets.values())
    for n in names:
        default = getattr(Params(), n)
        w = s.fields[n]
        new = 1 - default if hasattr(w, 'isChecked') else (
            default + w.singleStep() if default + w.singleStep() <= w.maximum() else default - w.singleStep())
        s.set_value(n, new)
        assert getattr(s.params(), n) == pytest.approx(new) and new != default
        assert s.resets[n].isEnabled() and s.resets[n].text().startswith('↺ ')
        assert 'Default' in w.toolTip()
        s.resets[n].click()
        assert getattr(s.params(), n) == default and not s.resets[n].isEnabled()
    s.set_value('rho', 100); s.set_value('K', 600)
    s.btn_reset.click()
    assert s.params() == Params()


def test_scrolling_over_a_setting_does_not_change_it(win):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QWheelEvent
    w = win.settings_panel.fields['rho']
    win.setFocus(); w.clearFocus()
    c = QPointF(w.rect().center())
    e = QWheelEvent(c, w.mapToGlobal(c), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    _app.sendEvent(w, e)
    assert w.value() == 250


def test_planning_uses_the_settings_and_they_are_remembered(win):
    s = win.settings_panel
    for n, v in dict(calm=0, rho=120, hlo=60, hhi=90, wup=3.0, K=600).items():
        s.set_value(n, v)
    _plan(win)
    P = win.paper_plan.plan
    assert (P.p.rho, P.p.hlo, P.p.hhi, P.p.wup, P.p.K) == (120, 60, 90, 3.0, 600)
    agl = np.concatenate([L.z - L.g for L in P.flown])
    assert agl.min() >= 59.9 and np.median(agl) < 91
    assert '≥ 120 pts/m²' in win.lbl_summary.text()
    win._save_settings()
    other = MainWindow()
    assert other.settings_panel.params() == s.params()
    other.close()


def test_settings_that_cannot_work_are_explained(win):
    win.settings_panel.set_value('calm', 0)
    win.settings_panel.set_value('hlo', 120)                    # above the ceiling
    assert 'below the AGL ceiling' in win.settings_panel.lbl_state.text()
    with mock.patch('ui.main_window.QMessageBox.warning') as warn:
        win.btn_compute.click()
    assert 'below the AGL ceiling' in warn.call_args[0][2] and win._paper_worker is None
    win.settings_panel.reset_all()
    win.settings_panel.set_value('rho', 900)
    assert 'minimum speed' in win.settings_panel.lbl_state.text()


def test_lift_settings_drive_the_plan(win):
    s = win.settings_panel
    assert s.fields['h'].isEnabled() and not s.fields['hlo'].isEnabled()
    s.set_value('h', 80); s.set_value('htol', 0.2); s.set_value('azmax', 0.1)
    _plan(win)
    P = win.paper_plan.plan
    assert (P.p.h, P.p.hlo, P.p.hhi) == (80, pytest.approx(64), pytest.approx(96))
    agl = np.concatenate([L.z - L.g for L in P.flown])
    assert agl.min() >= 63.9 and max(L.prof['az_max'] for L in P.flown) <= 0.102
    text = win.lbl_summary.text()
    assert 'Vertical speed changed' in text and 'MTA zone 1' in text
    win.plan_tree.select_line(0)
    assert 'Vertical speed' in win.plan_tree.lbl.text()
    # pulses too fast for the height: refused, with the reason
    s.set_value('fp', 1_800_000)
    assert 'MTA zone' in s.lbl_state.text()
    s.set_value('calm', 0)
    assert s.fields['hlo'].isEnabled() and not s.fields['h'].isEnabled()


# ------------------------------------------------------------ step 3: scans and lines
def test_tree_shows_each_scan_and_line(win):
    _plan(win)
    P, t = win.paper_plan.plan, win.plan_tree
    assert t.isVisible() and t.tree.topLevelItemCount() == 1 + len(P.scans)
    for i, s in enumerate(P.scans):
        item = t.tree.topLevelItem(i + 1)
        lines = [q for q in s['pieces'] if q['kind'] == 'line']
        assert item.childCount() == len(lines) and f"Scan {s['index']}" in item.text(0)
    t.select(('scan', 0))
    scan = dict(t.metrics)
    assert win.part_chart.isVisible() and not win.lbl_summary.isVisible()
    j = next(j for j, q in enumerate(P.scans[0]['pieces']) if q['kind'] == 'line')
    t.select(('line', 0, j))
    m, text = t.metrics, t.lbl.text()
    assert m['length'] < scan['length'] and m['time'] < scan['time']
    for part in (f"{m['density']:.0f} pts/m²", f"{100 * m['overlap']:.0f}%", f"{m['agl'][0]:.0f}–{m['agl'][2]:.0f} m",
                 f"{m['speed'][0]:.1f} m/s", 'Density', 'Side overlap', 'Above ground', 'Speed', 'Time', 'Altitude'):
        assert part in text, part
    # map: its own ground density and a highlight; chart: profile, height above ground, overlap
    assert win.mapview._part_item is not None and win.mapview._pass_highlight_item is not None
    altitude, agl, vertical, overlap = win.part_chart.axes
    vz = vertical.lines[1].get_ydata()
    assert np.nanmin(vz) == pytest.approx(m['vz'][0], abs=0.02) and np.nanmax(vz) == pytest.approx(m['vz'][1], abs=0.02)
    x, z = next(ln for ln in altitude.lines if ln.get_label() == 'Flight').get_data()
    assert np.allclose(z, m['profile'][2]) and x[-1] == pytest.approx(m['length'], abs=1)
    assert np.allclose(agl.lines[0].get_ydata(), m['profile'][2] - m['profile'][1])
    assert len(overlap.lines) == 1 + len(m['overlaps'])         # neighbours + the required overlap
    t.select(('plan',))
    assert win.lbl_summary.isVisible() and t.metrics is None


# ------------------------------------------------------------ step 4: editing
def _drag(win, k, end, move):
    """Drag line k on the map: its body (end None) or an end, by `move` scene pixels."""
    m = win.mapview
    if not m.editing:
        m.btn_edit.setChecked(True); m._toggle_edit(True)
        m.view.scale(4, 4)                                      # zoomed in, as when editing by hand
    pts = m._curves[k]['pts']
    a = pts[len(pts) // 2] if end is None else pts[-end]
    b = QPointF(a.x() + move[0], a.y() + move[1])
    assert m.edit_press(a) and m.edit_dragging()
    m.edit_drag_move(b)
    assert not m._curve_drag['item'].path().isEmpty()           # the preview
    m.edit_drag_release(b)


def test_lines_are_edited_on_the_map_with_undo(win):
    _plan(win)
    first = win.paper_plan
    L = first.plan.lines[1]
    _drag(win, 1, None, (0, 5))
    _pump(lambda: win._paper_worker is None)
    bent = win.paper_plan
    assert bent is not first and 'bent' in win.statusBar().currentMessage()
    moved = max(np.hypot(*(bent.plan.lines[1].xy - q).T).min() for q in L.xy)
    assert 25 < moved < 60                                      # 5 pixels of 10 m
    assert win.plan_tree.line_index() == 1 and win.mapview.editing
    _drag(win, 1, 1, tuple(
        12 * c / np.hypot(*(L.xy[-1] - L.xy[-20])) for c in (L.xy[-20] - L.xy[-1]) * (1, -1)))
    _pump(lambda: win._paper_worker is None)
    assert win.paper_plan.plan.lines[1].length < bent.plan.lines[1].length - 20
    win.act_undo.trigger(); assert win.paper_plan is bent
    win.act_undo.trigger(); assert win.paper_plan is first and not win.act_undo.isEnabled()
    win.act_redo.trigger(); assert win.paper_plan is bent
    # a click without a drag only selects
    m = win.mapview
    p = m._curves[0]['pts'][len(m._curves[0]['pts']) // 2]
    m.edit_press(p); m.edit_drag_release(p)
    assert win._paper_worker is None and win.plan_tree.line_index() == 0
    m._delete_selected_edit()
    _pump(lambda: win._paper_worker is None)
    assert len(win.paper_plan.plan.lines) == len(bent.plan.lines) - 1


def test_speed_height_delete_and_add_from_the_panel(win):
    _plan(win)
    t, n = win.plan_tree, len(win.paper_plan.plan.lines)
    t.select_line(0)
    assert t.gb_edit.isVisible()
    t.sp_lift.setValue(15); t.liftSet.emit(t.line_index(), t.sp_lift.value())
    _pump(lambda: win._paper_worker is None)
    L = win.paper_plan.plan.lines[0]
    assert (L.z - L.g).min() >= win.paper_plan.plan.p.hlo + 14.9
    t.speedSet.emit(0, 7.0)
    _pump(lambda: win._paper_worker is None)
    assert win.paper_plan.plan.lines[0].prof['v'] == 7.0
    x, y = win.paper_plan.curves[0][0], win.paper_plan.curves[0][-1]
    t.btn_delete.click()
    _pump(lambda: win._paper_worker is None)
    assert len(win.paper_plan.plan.lines) == n - 1
    win.mapview.passDrawn.emit((x, y))                          # the Add Pass tool
    _pump(lambda: win._paper_worker is None)
    assert len(win.paper_plan.plan.lines) == n
    before = win.paper_plan
    with mock.patch('ui.main_window.QMessageBox.critical') as crit:
        win._edit_paper(lambda P, prog: (_ for _ in ()).throw(ValueError('cannot')), 'x')
        _pump(lambda: win._paper_worker is None)
    assert crit.called and win.paper_plan is before and len(win._paper_undo) == 4


# ------------------------------------------------------------ step 5: home, files, 3-D
def test_home_point_and_plan_files(win, tmp_path):
    import csv
    import json
    import zipfile
    _plan(win)
    with mock.patch('ui.main_window.QMessageBox.information') as info:
        win.btn_flight.click()
    assert 'home point' in info.call_args[0][2]
    win.btn_home.click()
    assert win.mapview.picking_home
    x, y = hexagon(r=450, epsg=2039)[3]
    win.mapview.pick_home(False); win.mapview.homePicked.emit((x, y))
    P = win.paper_plan.plan
    assert len(P.sorties) == len(P.scans) and win.mapview._home_item is not None
    assert 'not set' not in win.lbl_home.text() and 'allowed' in win.lbl_summary.text()

    def save(name, button):
        path = str(tmp_path / name)
        with mock.patch('ui.main_window.QFileDialog.getSaveFileName', return_value=(path, '')):
            button.click()
        return path
    assert len(zipfile.ZipFile(save('f.zip', win.btn_flight)).namelist()) == 2 + 2 * len(P.scans)
    gj = json.load(open(save('p.geojson', win.btn_geojson), encoding='utf-8'))
    lines = [f for f in gj['features'] if f['properties']['kind'] == 'line']
    assert {f['properties']['scan'] for f in lines} == {s['index'] for s in P.scans}
    assert len({round(c[2], 1) for f in lines for c in f['geometry']['coordinates']}) > 2      # real altitudes
    rows = list(csv.reader(open(save('p.csv', win.btn_csv), encoding='utf-8')))
    assert rows[0][:3] == ['scan', 'line', 'x'] and min(float(r[5]) for r in rows[1:] if r[1]) >= P.p.hlo - 0.1
    with mock.patch('ui.main_window.QFileDialog.getExistingDirectory', return_value=str(tmp_path)):
        win.btn_helios.click()
    assert len(list((tmp_path / 'helios_surveys').glob('scan_*/survey.xml'))) == len(P.scans)
    win.btn_home_clear.click()
    assert win.paper_plan.plan.sorties == [] and win.mapview._home_item is None


def test_3d_view(win):
    _plan(win)
    win.plan_tree.select(('scan', 0))
    win.btn_3d.click(); _app.processEvents()
    d = win._view3d
    v = d.view
    assert d.isVisible() and d.cmb.count() == 1 + len(win.paper_plan.scans) and d.cmb.currentData() == 0

    def pixels():
        im = v.grab().toImage().convertToFormat(v.grab().toImage().Format.Format_RGBA8888)
        return np.frombuffer(bytes(im.constBits()), np.uint8).reshape(im.height(), im.width(), 4)[..., :3].astype(int)
    a = pixels()
    assert (np.abs(a - (22, 24, 27)).sum(axis=2) > 30).mean() > 0.15          # terrain fills much of the view
    blue = np.array([0x33, 0x8c, 0xed])
    assert (np.abs(a - blue).sum(axis=2) < 40).sum() > 50                     # and scan 1 is on it
    v.az += 0.8
    assert (pixels() != a).any()
    # the camera: north is up, higher is higher, and nearer is nearer
    v.reset(); v.az = 0.0
    c = v.centre
    x, y, w = v.project(np.array([c, c + (0, 100, 0), c + (0, 0, 100), c + (100, 0, 0)]))
    assert y[1] < y[0] and y[2] < y[0] and x[3] > x[0] and w[1] > w[0]
    # flying the plan moves the drone in 3-D: scan 1 ends where its last piece ends
    win.flight_bar.show_time(win.flight_bar.strip.blocks[0][1] - 1e-6)
    last = win.paper_plan.plan.scans[0]['pieces'][-1]
    assert np.allclose(v.marker, [*last['xy'][-1], last['z'][-1]], atol=0.01)
    assert 'above ground' in win.flight_bar.lbl.text()
    win.plan_tree.select(('scan', 1))
    assert d.cmb.currentData() == 1
    win.flight_bar.stop()
    assert v.marker is None
    win._clear_results()
    assert not d.isVisible()


def test_closing_the_window_stops_planning(win):
    win.btn_compute.click()
    w = win._paper_worker
    _pump(lambda: win._progress.value() >= 5)
    win.close()
    assert w.isFinished()


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
