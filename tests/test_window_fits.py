"""The window must fit small / high-scaling screens: the top bar wraps instead of
forcing the window wide, every map tool stays reachable, and the window is
fitted to the screen's free area on first show (also pulled back if off-screen).

Runs standalone (`python tests/test_window_fits.py`) and under pytest (offscreen Qt).
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, 'src')]
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import QRect                         # noqa: E402
from PySide6.QtWidgets import QApplication              # noqa: E402

_app = QApplication.instance() or QApplication([])
from ui.main_window import MainWindow, _breakable        # noqa: E402


def _rail_ok(w):
    """Every visible tool lies inside the rail, unclipped sideways, and none overlap."""
    m = w.mapview
    items = [b for b, _, _ in m._rail if b.isVisibleTo(w)]
    inner = m.rail.widget()
    inside = all(inner.rect().contains(b.geometry()) and b.width() >= b.minimumSizeHint().width() for b in items)
    overlap = any(a.geometry().intersects(b.geometry())
                  for i, a in enumerate(items) for b in items[i + 1:])
    return inside and not overlap and inner.width() <= m.rail.viewport().width()


def _floor(w):
    """Narrowest the window could be: the minimums of the map and of the panel beside it."""
    sp = w.main_split
    return sum(sp.widget(i).minimumSizeHint().width() for i in range(sp.count()))


def test_minimum_width_fits_small_screens():
    w = MainWindow(); w.show(); _app.processEvents()
    # neither the tools nor the top bar add up all their buttons into the window's minimum width
    assert w.minimumSizeHint().width() <= _floor(w) + 60, (w.minimumSizeHint(), _floor(w))
    assert w.minimumSizeHint().width() <= 900
    w.close()


def test_tools_stay_reachable_in_a_low_window():
    w = MainWindow(); w.show(); _app.processEvents()
    lo = w.minimumSizeHint().width()
    m = w.mapview
    for edit in (False, True):                             # Lines shows extra buttons
        m.btn_edit.setEnabled(True); m.btn_edit.setChecked(edit); m._toggle_edit(edit)
        for height in (780, 600, 420):
            w.resize(lo, height); _app.processEvents(); _app.processEvents()
            assert w.width() == lo and _rail_ok(w), (edit, height)
            # all in sight, or the rail scrolls to them
            bar = m.rail.verticalScrollBar()
            assert m.rail.widget().height() <= m.rail.viewport().height() + bar.maximum()
    w.close()


def test_top_bar_wraps():
    w = MainWindow(); w.show(); _app.processEvents()
    w.plan_row.setVisible(True); w.aoi_row.setVisible(True)
    bar = w.btn_compute.parentWidget()
    for width in (w.minimumSizeHint().width(), 1400):
        w.resize(width, 700); _app.processEvents(); _app.processEvents()
        items = [b for b in (w.aoi_row, w.btn_map, w.btn_3d, w.btn_compare, w.plan_row, w.btn_compute)]
        assert all(bar.rect().contains(b.geometry()) for b in items), width
        assert not any(a.geometry().intersects(b.geometry()) for i, a in enumerate(items) for b in items[i + 1:])
    w.close()


def test_window_fitted_to_screen():
    w = MainWindow(); w.show(); _app.processEvents()
    w.resize(1600, 1000); w.move(3000, 2000); _app.processEvents()   # too big, off-screen
    avail = QRect(0, 0, 1280, 680)                                   # e.g. 1920@150 %, taskbar
    w._fit_to_screen(avail); _app.processEvents()
    f = w.frameGeometry()
    assert avail.contains(f), (f, avail)
    w.close()


def test_sidebar_never_cuts_off_its_contents():
    w = MainWindow(); w.resize(1100, 700); w.show(); _app.processEvents()
    room = w.sidebar_scroll.viewport().width
    need = w.sidebar_scroll.widget().minimumSizeHint
    long_path = 'C:\\Users\\someone\\Documents\\Survey_Projects_2026\\terrain_model_final_version.tif'
    w.lbl_dtm.setText('DTM: ' + _breakable(long_path))
    assert _breakable(long_path).replace('\u200b', '') == long_path
    for mode in ('constant', 'paperc'):
        w._set_mode(mode)
        w.scan_advanced.set_expanded(True)
        for s in w.settings_panel.sections.values():
            s.set_expanded(True)
        _app.processEvents(); _app.processEvents()
        assert need().width() <= room(), (mode, need().width(), room())
    w.close()


if __name__ == '__main__':
    ok = True
    for fn in (test_minimum_width_fits_small_screens, test_tools_stay_reachable_in_a_low_window, test_top_bar_wraps,
               test_window_fitted_to_screen, test_sidebar_never_cuts_off_its_contents):
        try:
            fn(); print(f'PASS  {fn.__name__}')
        except AssertionError as e:
            ok = False; print(f'FAIL  {fn.__name__}: {e}')
    os._exit(0 if ok else 1)
