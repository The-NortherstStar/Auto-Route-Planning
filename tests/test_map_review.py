"""Reviewing and changing a plan on the map, with real mouse events: moving around, the polygon's
corners, looking into ground cells, plan versions, comparing, and playing the flights."""
import os
import sys
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src'), os.path.join(_ROOT, 'tests')]
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np                                          # noqa: E402
import pytest                                               # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt              # noqa: E402
from PySide6.QtGui import QWheelEvent                       # noqa: E402
from PySide6.QtTest import QTest                            # noqa: E402
from PySide6.QtWidgets import QMessageBox                   # noqa: E402

from test_paperc_ui import _app, _plan, _pump, win          # noqa: E402,F401
from ui.paperc import checks, verdicts                      # noqa: E402


def _at(m, xy):
    """Where the map shows (x, y)."""
    return m.view.mapFromScene(m._scene(*xy))


def _drag(m, a, b, button=Qt.LeftButton, steps=6):
    v = m.view.viewport()
    QTest.mousePress(v, button, pos=a)
    for k in range(1, steps + 1):
        QTest.mouseMove(v, a + (b - a) * k / steps)
        _app.processEvents()
    QTest.mouseRelease(v, button, pos=b)
    _app.processEvents()


def _click(m, at, button=Qt.LeftButton):
    QTest.mouseClick(m.view.viewport(), button, pos=at)
    _app.processEvents()


def _wheel(m, at, notches):
    v = m.view.viewport()
    p = QPointF(at)
    _app.sendEvent(v, QWheelEvent(p, v.mapToGlobal(p), QPoint(), QPoint(0, 120 * notches), Qt.NoButton,
                                  Qt.NoModifier, Qt.NoScrollPhase, False))


def _near(a, b, tol):
    return np.hypot(a[0] - b[0], a[1] - b[1]) < tol


# ------------------------------------------------------------ moving around
def test_drag_and_wheel_move_the_map_and_reach_past_the_dtm(win):       # noqa: F811
    m = win.mapview
    m.zoom_to_polygon()
    c = m.view.viewport().rect().center()
    a = m._world(m.view.mapToScene(c))
    _drag(m, c, c + QPoint(120, 60))
    assert _at(m, a) == c + QPoint(120, 60) or (_at(m, a) - c - QPoint(120, 60)).manhattanLength() <= 2
    spot = c + QPoint(-90, 40)                              # zooming keeps the point under the cursor
    b, z = m._world(m.view.mapToScene(spot)), m.zoom()
    _wheel(m, spot, 2)
    assert m.zoom() > 1.4 * z and (_at(m, b) - spot).manhattanLength() <= 3
    for _ in range(40):
        _wheel(m, spot, -3)
    lo = m.zoom()
    for _ in range(60):
        _wheel(m, spot, 3)
    assert lo < z < m.zoom() < 200 * m._pixel_m()                       # both ends are limited
    m._fit()
    for _ in range(6):                                      # the DTM's corner can be brought to the middle
        _drag(m, c, c + QPoint(c.x() - 5, c.y() - 5))
    assert (_at(m, m._world(QPointF(0, 0))) - c).x() > -40


def test_the_map_moves_while_drawing(win):                              # noqa: F811
    m, old = win.mapview, win.drawn_polygon
    m._fit()
    m.btn_draw.click()
    m.btn_new.click()
    assert m.drawing and win.drawn_polygon is old
    c = m.view.viewport().rect().center()
    _click(m, c + QPoint(-60, -60))
    first = m._world(m._verts[0])
    _drag(m, c, c + QPoint(50, 30))                         # a drag moves the map, and adds nothing
    assert len(m._verts) == 1 and (_at(m, first) - c - QPoint(-10, -30)).manhattanLength() <= 3
    _click(m, c + QPoint(70, -30))
    _click(m, c + QPoint(90, 60))
    QTest.keyClick(m.view, Qt.Key_Backspace)
    assert len(m._verts) == 2
    _click(m, c + QPoint(80, 70))
    at = c + QPoint(-20, 80)
    _click(m, at)
    QTest.mouseDClick(m.view.viewport(), Qt.LeftButton, pos=at)
    assert not m.drawing and len(m._poly) == 4
    new = win.drawn_polygon
    assert new is not old and _near(new.exterior.coords[0], first, 1e-6)
    win.act_undo.trigger()
    assert win.drawn_polygon.equals(old) and len(m._poly) == 6
    m.btn_draw.click(); m.btn_new.click(); _click(m, c)     # Esc leaves everything as it was
    QTest.keyClick(m.view, Qt.Key_Escape)
    assert not m.drawing and win.drawn_polygon.equals(old) and m._draw_items == []


# ------------------------------------------------------------ the polygon's corners
def test_corners_are_moved_added_and_removed_with_undo(win):            # noqa: F811
    m = win.mapview
    m.zoom_to_polygon()
    start = win.drawn_polygon
    corners = list(m._poly)
    m.btn_draw.click()
    assert m.poly_editing and not m.drawing
    a = _at(m, corners[1])
    _drag(m, a, a + QPoint(40, -20))
    moved = win.drawn_polygon
    assert len(m._poly) == 6 and (_at(m, m._poly[1]) - a - QPoint(40, -20)).manhattanLength() <= 3
    assert m._poly[2:] == corners[2:] and not moved.equals(start)
    mid = (_at(m, m._poly[3]) + _at(m, m._poly[4])) / 2
    _drag(m, mid, mid + QPoint(-50, 0))                     # an edge dot becomes a corner
    assert len(m._poly) == 7 and len(win.drawn_polygon.exterior.coords) == 8
    _click(m, _at(m, m._poly[4]), Qt.RightButton)
    assert len(m._poly) == 6 and win.drawn_polygon.equals(moved)
    # an outline that crosses itself is refused
    q = _at(m, m._poly[0])
    _drag(m, q, 2 * _at(m, m._poly[3]) - q)
    assert win.drawn_polygon.equals(moved) and 'cross' in win.statusBar().currentMessage()
    for _ in range(3):
        win.act_undo.trigger()
    assert win.drawn_polygon.equals(start) and not win.act_undo.isEnabled()
    win.act_redo.trigger()
    assert win.drawn_polygon.equals(moved)
    inside = _at(m, win.drawn_polygon.centroid.coords[0])   # inside it, the map still moves
    _drag(m, inside, inside + QPoint(30, 30))
    assert win.drawn_polygon.equals(moved)


def test_a_polygon_over_the_limit_keeps_the_one_before(win):            # noqa: F811
    old = win.drawn_polygon
    with mock.patch('ui.main_window.MAX_AOI_M2', old.area):
        x0, y0, x1, y1 = old.bounds
        ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        assert not win._on_polygon_drawn({'type': 'Polygon', 'coordinates': [ring]})
    assert win.drawn_polygon is old and len(win.mapview._poly) == 6 and 'too large' in win.lbl_aoi.text()


def test_the_plan_stays_when_its_inputs_change(win):                    # noqa: F811
    _plan(win)
    plan, poly = win.paper_plan, win.drawn_polygon
    assert not win.verdict.stale.isVisible()
    m = win.mapview
    m.btn_draw.click()
    a = _at(m, m._poly[0])
    _drag(m, a, a + QPoint(-30, 10))
    assert win.paper_plan is plan and m._scan_group is not None
    assert win.verdict.stale.isVisible() and 'polygon changed' in win.verdict.lbl_stale.text()
    win.settings_panel.set_value('fov_deg', 90)
    assert '1 setting changed' in win.verdict.lbl_stale.text()
    win._set_home(tuple(poly.exterior.coords[2]))
    with mock.patch('ui.main_window.QMessageBox.question', return_value=QMessageBox.No) as ask, \
            mock.patch('ui.main_window.QFileDialog.getSaveFileName') as save:
        win.btn_flight.click()                              # old files are not written unasked
    assert 'polygon changed' in ask.call_args[0][2] and not save.called
    win.verdict.btn_inputs.click()
    assert win.drawn_polygon.equals(poly) and win.settings_panel.value('fov_deg') == 100
    assert not win.verdict.stale.isVisible()


# ------------------------------------------------------------ ground cells
def test_hovering_and_clicking_a_cell_explains_its_density(win):        # noqa: F811
    _plan(win)
    m, P = win.mapview, win.paper_plan.plan
    i = int(np.argsort(P.density['rho'])[len(P.cells) // 50])
    m.zoom_to_cell(i); _app.processEvents()
    at = _at(m, m.cells.rays(i)[0])
    sp = m.view.mapToScene(at)
    assert m._scan_at(sp, 6 / m.zoom()) is None and m.cell_under(sp) == i
    QTest.mouseMove(m.view.viewport(), at); _app.processEvents()
    tip = m.hover_tip_text(sp)
    assert tip.startswith(f"{P.density['rho'][i]:.0f} pts/m²") and 'Line ' in tip
    assert m._hovered == i and 'hover' in m._cell_marks
    _click(m, at)
    e = m.cells.explain(i)
    assert m.pinned == i and win.cell_card.isVisible()
    text = win.cell_card.lbl.text()
    assert f"{e['density']:.0f} pts/m²" in text
    assert all(f"{q['range']:.0f} m" in text for q in e['lines'] if not q['why'])
    m.cmb_colour.setCurrentIndex(m.cmb_colour.findData('none'))
    assert m.hover_tip_text(sp) is None and m._part_item is None
    QTest.keyClick(m.view, Qt.Key_Escape)
    assert m.pinned is None and not win.cell_card.isVisible()


def test_every_number_stands_in_its_own_cell(win):                      # noqa: F811
    _plan(win)
    m, P = win.mapview, win.paper_plan.plan
    i = len(P.cells) // 2
    m.zoom_to_polygon(); m._view_settled()
    assert m.labels == []                                   # too small to read from here
    at = _at(m, m.cells.rays(i)[0])
    QTest.mouseDClick(m.view.viewport(), Qt.LeftButton, pos=at)       # zooms to the cell there
    m._view_settled()
    near = m.pinned
    assert near is not None and len(m.labels) > 40
    r = m.view.viewport().rect()
    assert r.contains(_at(m, m.cells.rays(near)[0]))
    for mark, text in m.labels:
        rho = P.density['rho'][mark.cell]
        assert text.text() == f'{rho:.0f}'
        shown = text.deviceTransform(m.view.viewportTransform()).map(text.boundingRect().center())
        want = _at(m, m.cells.rays(mark.cell)[0])
        assert _near((shown.x(), shown.y()), (want.x(), want.y()), 1.5)
        assert m.cell_under(m.view.mapToScene(shown.toPoint())) == mark.cell
    # with a line selected the numbers are that line's own
    win.plan_tree.select_line(0)
    own = dict(zip(win.plan_tree.metrics['cells'].tolist(), win.plan_tree.metrics['own'].tolist()))
    m.zoom_to_cell(next(iter(own))); m._view_settled()
    assert m.labels and all(t.text() == f'{own[k.cell]:.0f}' for k, t in m.labels)


def test_ground_colours_lie_on_their_cells(win):                        # noqa: F811
    _plan(win)
    m, P = win.mapview, win.paper_plan.plan
    m.cmb_colour.setCurrentIndex(m.cmb_colour.findData('all'))
    img, t = m._part_item.pixmap().toImage(), m._part_item.sceneTransform().inverted()[0]
    for i in range(0, len(P.cells), 61):
        q = t.map(m._scene(*m.cells.rays(i)[0]))
        c = img.pixelColor(int(q.x()), int(q.y()))
        assert c.alpha() > 0 and (c.red() > c.blue()) == (P.density['rho'][i] < P.p.rho)


# ------------------------------------------------------------ lines, checks, flights
def test_lines_are_picked_on_the_map_and_stepped_through(win):          # noqa: F811
    _plan(win)
    m, t = win.mapview, win.plan_tree
    win._chart_closed = True                                # keep the map's size
    pts = win.paper_plan.scans[0]['pieces'][0]['pts']
    p = pts[len(pts) // 2]
    before = m.view.viewportTransform()
    _click(m, _at(m, p[:2])); _app.processEvents()
    assert t.key() == ('line', 0, 0) and win.tabs.currentIndex() == 0
    assert m.view.viewportTransform() == before             # picking does not move the map
    order = [q['line'] for s in win.paper_plan.plan.scans for q in s['pieces'] if q['kind'] == 'line']
    seen = [t.line_index()]
    for _ in order[1:]:
        t.btn_next.click(); seen.append(t.line_index())
    assert seen == order
    t.btn_next.click(); assert t.key() == ('line', 0, 0)
    t.btn_prev.click(); assert t.line_index() == order[-1]
    m.zoom_to_cell(0); _app.processEvents()
    t.btn_next.click(); _app.processEvents(); _app.processEvents()
    assert m.in_view([q[:2] for q in pts])                  # out of sight: the map goes there


def test_answers_and_checks(win):                                       # noqa: F811
    _plan(win)
    res = win.paper_plan
    P = res.plan
    safe, data, time_ = verdicts(res)
    assert safe[1] == 'good' and time_[1] == 'open' and f'{len(P.scans)} flight' in time_[2]
    assert (data[1] == 'good') == (P.density['share'] >= P.p.qstar and min(
        o['min'] for o in P.overlaps if o) >= P.p.omega - 0.005)
    assert all(any(f['text'] in text for text, _ in checks(res)) for f in P.flags)
    k = next(i for i, (_, where) in enumerate(checks(res)) if where == ('low',))
    win.verdict._follow(str(k))
    low = P.cells[P.density['rho'] < P.p.rho]
    assert win.mapview.in_view(win.mapview.cells._src(low))
    # a line that dips below the floor is not safe
    q = P.scans[0]['pieces'][0]
    keep, q['z'] = q['z'], q['z'] - 40
    assert verdicts(res)[0][1] == 'bad'
    q['z'] = keep
    P.p.endurance_min, was = 1.0, P.p.endurance_min
    win._set_home(tuple(win.drawn_polygon.exterior.coords[0]))
    assert verdicts(win.paper_plan)[2][1] == 'bad'
    assert ('scan', 0) in [w for _, w in checks(win.paper_plan)]
    P.p.endurance_min = was


def test_the_flight_is_played_on_the_map(win):                          # noqa: F811
    _plan(win)
    b, P, m = win.flight_bar, win.paper_plan.plan, win.mapview
    assert b.isVisible() and len(b.strip.blocks) == len(P.scans)
    assert b.strip.blocks[-1][1] == pytest.approx(sum(s['time'] for s in P.scans), rel=0.02)
    first = P.scans[0]['pieces'][0]
    b.show_time(0.0)
    want = m._scene(*(float(c) for c in P.T.to_src(*first['xy'][0])))
    assert _near((m._drone.pos().x(), m._drone.pos().y()), (want.x(), want.y()), 0.01)
    assert 'line 1' in m._drone.lbl.text()
    b.btn_play.click()
    _pump(lambda: b.strip.at > 10)
    b.btn_play.click(); assert not b.timer.isActive()
    QTest.mouseClick(b.strip, Qt.LeftButton, pos=QPoint(b.strip.width() - 5, 10))
    assert win.plan_tree.key() == ('scan', len(P.scans) - 1) and b.strip.current == len(P.scans) - 1
    b.play(True); _pump(lambda: not b.timer.isActive())     # stops at the end by itself
    assert b.strip.at == b.strip.blocks[-1][1]
    b.btn_stop.click(); assert m._drone is None


# ------------------------------------------------------------ versions and compare
def test_versions_are_kept_and_compared(win):                           # noqa: F811
    _plan(win)
    one = win.paper_plan
    assert not win.btn_compare.isEnabled()
    win.settings_panel.set_value('fov_deg', 80)
    _plan(win)
    two = win.paper_plan
    assert [p.name for p in win._plans] == ['Plan 1', 'Plan 2'] and win.cmb_plan.currentIndex() == 1
    win.btn_compare.click(); _app.processEvents()
    c = win._compare
    assert c.isVisible() and c.chosen()[0] is one and c.chosen()[1] is two
    rows = {c.table.item(r, 0).text(): [c.table.item(r, k).text() for k in (1, 2, 3)] for r in range(c.table.rowCount())}
    assert rows['Lines'][:2] == [str(len(p.plan.flown)) for p in (one, two)]
    assert rows['Flights'][:2] == [str(len(p.plan.scans)) for p in (one, two)]
    assert '100 → 80' in c.lbl.text() and 'different polygon' not in c.lbl.text()
    left, right = (m for _, m in c.sides)
    _drag(left, left.view.viewport().rect().center(), left.view.viewport().rect().center() + QPoint(40, 25))
    _wheel(left, QPoint(50, 50), 2); _app.processEvents()
    a, b = (m._world(m.view.mapToScene(m.view.viewport().rect().center())) for m in (left, right))
    assert left.zoom() == right.zoom() and _near(a, b, 3 * left._pixel_m() / left.zoom() + 1e-6)
    # an edit changes its own version only; the other can be gone back to
    win.btn_map.click()
    win.plan_tree.deleteLine.emit(0)
    _pump(lambda: win._paper_worker is None)
    assert win._plans[0] is one and win._plans[1] is win.paper_plan is not two and win.paper_plan.name == 'Plan 2'
    win.cmb_plan.setCurrentIndex(0); win.cmb_plan.activated.emit(0)
    assert win.paper_plan is one and '1 setting changed' in win.verdict.lbl_stale.text()
    win._clear_results()
    assert win._plans == [] and not win.btn_compare.isEnabled() and win.centre.currentIndex() == 0


# ------------------------------------------------------------ very large DTMs
def test_a_large_dtm_sharpens_where_you_look(win, monkeypatch):         # noqa: F811
    import dtm as dtm_module
    from dtm import DTM
    from ui import terrain_layer
    monkeypatch.setattr(dtm_module, '_MAX_CELLS', 1000)                 # treat the file as giant
    monkeypatch.setattr(DTM.overview_grid, '__defaults__', (4000,))
    monkeypatch.setattr(DTM.overview_array, '__defaults__', (4000,))
    big = DTM(win.dtm_path)
    assert big.array is None and big.overview_grid()[1] > 4
    m = win.mapview
    m.set_dtm(big, focus_polygon=win.drawn_polygon)
    layer = m.terrain
    assert layer.detail is not None and layer.base is None              # the polygon at once ...
    _pump(lambda: layer.base is not None, 20)                           # ... the rest when it is read
    k = layer.per_native()

    def sharp():
        r = m.view.mapToScene(m.view.viewport().rect()).boundingRect() & m.scene.sceneRect()
        return layer._step == 1 and layer.detail.sceneBoundingRect().adjusted(-.1, -.1, .1, .1).contains(r)
    x, y = 60 * k[0], 60 * k[1]                                         # travel to a far corner
    m.view.centerOn(x, y)
    for _ in range(6):
        _wheel(m, m.view.viewport().rect().center(), 1)
    _pump(sharp, 20)
    # and the sharp picture shows the ground of that very place
    box = layer._box
    rgb = terrain_layer.shaded_relief(terrain_layer.read_window(win.dtm_path, None, big.nodata, box, 1),
                                      big.nodata, layer.cell_m, layer.zrange)
    img = layer.detail.pixmap().toImage()
    for r, c in ((55, 58), (62, 61)):
        q = layer.detail.sceneTransform().inverted()[0].map(QPointF((c + 0.5) * k[0], (r + 0.5) * k[1]))
        px = img.pixelColor(int(q.x()), int(q.y()))
        assert np.abs(np.array([px.red(), px.green(), px.blue()]) - rgb[r - box[1], c - box[0]].astype(int)).max() <= 2


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
