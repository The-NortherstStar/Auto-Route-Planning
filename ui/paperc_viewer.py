"""Look at a Paper C plan part by part: a tree of its scans and their lines, the figures of the
selected part, and a chart of its altitude profile, height above ground and side overlap."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from lidarplan.metrics import describe

WHOLE = ('plan',)


def _min(seconds):
    return f'{seconds / 60:.1f} min' if seconds >= 60 else f'{seconds:.0f} s'


def part_key(item):
    return item.data(0, Qt.UserRole) if item is not None else WHOLE


def part_metrics(res, key):
    """Figures of ('scan', i) or ('line', i, j): piece j of scan i (indices from 0)."""
    scan = res.plan.scans[key[1]]
    return describe(res.plan, scan, None if key[0] == 'scan' else [scan['pieces'][key[2]]])


def metrics_rows(m, target):
    lo, hi = m['speed']
    a0, a1 = m['altitude']
    g0, gm, g1 = m['agl']
    return [
        ('Density, median', f"{m['density']:.0f} pts/m²"),
        (f'Reaches {target:.0f} alone', f"{100 * m['share_alone']:.0f}% of its ground"),
        ('… with all lines', f"{100 * m['share_all']:.1f}%"),
        ('Side overlap, lowest', '–' if m['overlap'] is None else f"{100 * m['overlap']:.0f}%"),
        ('Altitude', f'{a0:.0f}–{a1:.0f} m'),
        ('Above ground', f'{g0:.0f}–{g1:.0f} m (mean {gm:.0f})'),
        ('Vertical speed', f"{m['vz'][0]:+.1f} to {m['vz'][1]:+.1f} m/s"),
        ('… changed', 'never' if not m['changes'] else f"{m['changes']}×, at most {m['az_max']:.2f} m/s²"),
        ('Speed', f'{lo:.1f} m/s' if hi - lo < 0.05 else f'{lo:.1f}–{hi:.1f} m/s'),
        ('Time', _min(m['time'])),
        ('Length', f"{m['length']:,.0f} m"),
        ('Level / climb / descent', f"{100 * m['level']:.0f} / {100 * m['climb']:.0f} / {100 * m['descent']:.0f}%"),
    ]


class PlanTree(QWidget):
    """Tree of scans and lines with the selected part's figures under it, and the controls to
    change the selected line."""
    selected = Signal(object)            # ('plan',) | ('scan', i) | ('line', i, j)
    speedSet = Signal(int, float)        # (line index, m/s)
    liftSet = Signal(int, float)         # (line index, metres)
    deleteLine = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.res = None
        self.metrics = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(['Scan / line', 'Time', 'AGL'])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2):
            self.tree.header().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.setIndentation(14)
        self.tree.setMinimumHeight(210)
        self.tree.currentItemChanged.connect(lambda cur, _old: self._show(part_key(cur)))
        v.addWidget(self.tree)
        row = QHBoxLayout()
        self.btn_prev, self.btn_next = QPushButton('◂ Previous line'), QPushButton('Next line ▸')
        for b, d, keys in ((self.btn_prev, -1, 'Ctrl+Left'), (self.btn_next, 1, 'Ctrl+Right')):
            b.setToolTip(f'In the order they are flown ({keys})')
            b.clicked.connect(lambda _=False, d=d: self.step(d))
            row.addWidget(b)
        v.addLayout(row)
        self.lbl = QLabel()
        self.lbl.setTextFormat(Qt.RichText)
        self.lbl.setWordWrap(True)
        v.addWidget(self.lbl)
        self.tree.setToolTip('Select a scan or a line to see its own figures.')

        self.gb_edit = QGroupBox('Change this line')
        f = QFormLayout(self.gb_edit)
        f.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.sp_speed = QDoubleSpinBox()
        self.sp_speed.setDecimals(1)
        self.sp_speed.setSingleStep(0.1)
        self.sp_speed.setSuffix(' m/s')
        self.sp_lift = QDoubleSpinBox()
        self.sp_lift.setDecimals(0)
        self.sp_lift.setRange(0, 300)
        self.sp_lift.setSingleStep(5)
        self.sp_lift.setSuffix(' m')
        self.sp_lift.setToolTip('Raise the line\'s whole height band. It cannot go below the AGL floor.')
        for name, w, sig in (('Speed', self.sp_speed, self.speedSet), ('Fly higher by', self.sp_lift, self.liftSet)):
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            b = QPushButton('Set')
            b.clicked.connect(lambda _=False, w=w, sig=sig: sig.emit(self.line_index(), w.value()))
            h.addWidget(w, 1)
            h.addWidget(b)
            f.addRow(name, row)
        self.btn_delete = QPushButton('Delete line')
        self.btn_delete.clicked.connect(lambda: self.deleteLine.emit(self.line_index()))
        f.addRow(self.btn_delete)
        hint = QLabel('On the map: the Lines tool, then drag a line to bend it or its ends to '
                      'shorten or lengthen it.')
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#8b96a3;font-weight:400;')
        f.addRow(hint)
        v.addWidget(self.gb_edit)
        self.show_plan(None)

    # ---------------------------------------------------------------- content
    def show_plan(self, res):
        """Fill the tree. The same scan or line stays selected if it still exists."""
        keep = part_key(self.tree.currentItem()) if self.res is not None else WHOLE
        self.res = res
        self.tree.blockSignals(True)
        self.tree.clear()
        again = None
        if res is not None:
            P = res.plan
            marked = {f['line'] - 1 for f in P.flags if f.get('line')}
            top = QTreeWidgetItem(['Whole plan', _min(sum(s['time'] for s in P.scans)), ''])
            top.setData(0, Qt.UserRole, WHOLE)
            self.tree.addTopLevelItem(top)
            again = top
            for i, (s, t) in enumerate(zip(P.scans, res.scans)):
                item = QTreeWidgetItem([f"■ Scan {s['index']}", _min(s['time']), ''])
                item.setData(0, Qt.UserRole, ('scan', i))
                item.setForeground(0, QBrush(QColor(t['color'])))
                self.tree.addTopLevelItem(item)
                again = item if keep == ('scan', i) else again
                for j, q in enumerate(s['pieces']):
                    if q['kind'] != 'line':
                        continue
                    L = P.flown[q['line']]
                    agl = q['z'] - L.g[q['i0']:q['i1'] + 1]
                    part = q['i0'] > 0 or q['i1'] < len(L.s) - 1
                    name = f"Line {q['line'] + 1}" + (' · valley' if L.valley else '') + (' · part' if part else '') \
                        + (' ⚠' if q['line'] in marked else '')
                    child = QTreeWidgetItem([name, _min((q['s1'] - q['s0']) / q['v']),
                                             f'{agl.min():.0f}–{agl.max():.0f} m'])
                    child.setData(0, Qt.UserRole, ('line', i, j))
                    item.addChild(child)
                    again = child if keep == ('line', i, j) else again
                item.setExpanded(True)
        self.tree.blockSignals(False)
        if again is not None:
            self.tree.setCurrentItem(again)
        self._show(part_key(again))

    def key(self):
        return part_key(self.tree.currentItem())

    def select(self, key):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for item in [top] + [top.child(c) for c in range(top.childCount())]:
                if part_key(item) == tuple(key):
                    self.tree.setCurrentItem(item)
                    return

    def select_line(self, k):
        """Select the first piece of flown line k."""
        for i, s in enumerate(self.res.plan.scans):
            for j, q in enumerate(s['pieces']):
                if q['kind'] == 'line' and q['line'] == k:
                    self.select(('line', i, j))
                    return

    def step(self, by):
        """Select the next (1) or previous (-1) line in flight order, round and round."""
        if self.res is None:
            return
        keys = [('line', i, j) for i, s in enumerate(self.res.plan.scans)
                for j, q in enumerate(s['pieces']) if q['kind'] == 'line']
        now = self.key()
        if now in keys:
            self.select(keys[(keys.index(now) + by) % len(keys)])
        else:                                    # from a scan: its first line, or the one before it
            after = next((n for n, k in enumerate(keys) if now != WHOLE and k[1] >= now[1]), 0)
            self.select(keys[after if by > 0 else after - 1])

    def line_index(self):
        """Index of the selected line, or None."""
        key = self.key()
        return self.res.plan.scans[key[1]]['pieces'][key[2]]['line'] if key[0] == 'line' else None

    def _show(self, key):
        self.metrics = None
        k = self.line_index() if self.res is not None and key[0] == 'line' else None
        self.gb_edit.setVisible(k is not None)
        if self.res is None or key == WHOLE:
            self.lbl.setText('')
        else:
            P = self.res.plan
            self.metrics = m = part_metrics(self.res, key)
            if k is not None:
                L = P.lines[k]
                self.sp_speed.setRange(P.p.vmin, P.p.vmax)
                self.sp_speed.setValue(L.prof['v'])
                self.sp_lift.setValue(L.lift)
            name = f"Scan {P.scans[key[1]]['index']}" if k is None else f'Line {k + 1}'
            self.lbl.setText(f'<b>{name}</b><table cellspacing=4>' + ''.join(
                f'<tr><td>{a}</td><td><b>{b}</b></td></tr>' for a, b in metrics_rows(m, P.p.rho)) + '</table>')
        self.selected.emit(tuple(key))


class PartChart(QWidget):
    """Altitude profile (ground, height band, flight), height above ground, and side overlap of
    the selected part, over the distance flown."""

    INK, MUTED, GRID = '#c9ccd1', '#9aa0a6', '#2b2f33'
    GROUND, FLIGHT, BAND = '#8a6d4b', '#338ced', '#5b6570'
    BEFORE, AFTER = '#e76624', '#00a888'

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(2)
        self.lbl = QLabel()
        self.lbl.setStyleSheet(f'color:{self.MUTED};')
        v.addWidget(self.lbl)
        self.fig = Figure(figsize=(8, 4), dpi=100)
        self.fig.patch.set_facecolor('#232629')
        self.canvas = FigureCanvas(self.fig)
        self.canvas.mpl_connect('motion_notify_event', self._hover)
        v.addWidget(self.canvas, 1)
        self._title = ''
        self._data = None
        self.axes = ()
        self.clear()

    def clear(self):
        self._title, self._data = 'Select a scan or a line to see its altitude profile.', None
        self.lbl.setText(self._title)
        self.fig.clear()
        self.axes = ()
        self.canvas.draw_idle()

    def _ax(self, pos, ylabel, share=None):
        ax = self.fig.add_subplot(pos, sharex=share)
        ax.set_facecolor('#1b1d21')
        ax.tick_params(colors=self.MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color('#383c42')
        ax.grid(True, color=self.GRID, lw=0.6)
        ax.set_ylabel(ylabel, color=self.INK, fontsize=8)
        return ax

    def _legend(self, ax):
        leg = ax.legend(loc='upper right', fontsize=7, ncol=4, facecolor='#232629', edgecolor='#383c42',
                        framealpha=0.85)
        for t in leg.get_texts():
            t.set_color(self.INK)

    def show_part(self, res, key, m):
        """Draw the part `key`; m = its metrics."""
        P = res.plan
        d, g, z, on = m['profile']
        name = f"Scan {P.scans[key[1]]['index']}" if key[0] == 'scan' else f"Line {m['lines'][0]}"
        self._title = f'{name}: altitude, height above ground, vertical speed and side overlap along the flight'
        self.lbl.setText(self._title)
        self.fig.clear()
        grid = self.fig.add_gridspec(4, 1, height_ratios=(2, 1, 1, 1), left=0.06, right=0.99, top=0.97,
                                     bottom=0.14, hspace=0.12)
        a = self._ax(grid[0], 'Altitude m')
        a.fill_between(d, g, g.min() - 15, color=self.GROUND, alpha=0.55, lw=0, label='Ground')
        lo, hi = np.where(on, g + P.p.hlo, np.nan), np.where(on, g + P.p.hhi, np.nan)
        a.fill_between(d, lo, hi, color=self.BAND, alpha=0.35, lw=0,
                       label=f'Height band {P.p.hlo:.0f}–{P.p.hhi:.0f} m')
        a.plot(d, z, color=self.FLIGHT, lw=2, label='Flight')
        a.set_ylim(g.min() - 15, max(np.nanmax(hi), z.max()) + 25)
        b = self._ax(grid[1], 'AGL m', a)
        b.axhspan(P.p.hlo, P.p.hhi, color=self.BAND, alpha=0.35, lw=0)
        b.plot(d, z - g, color=self.FLIGHT, lw=1.6)
        w = self._ax(grid[2], 'Vert. m/s', a)
        w.axhline(0, color=self.MUTED, lw=0.8)
        step = np.maximum(np.diff(d), 1e-9)
        line = on[1:] & on[:-1] & (np.diff(d) > 1e-6)
        speed = np.interp(d[1:], d[on], self._speeds(P, m, key)[on]) if on.any() else np.zeros(len(step))
        w.step(d[1:], np.where(line, np.diff(z) / step * speed, np.nan), color=self.FLIGHT, lw=1.6)
        c = self._ax(grid[3], 'Overlap %', a)
        self._overlaps(P, m, c)
        for ax in (a, b, w):
            ax.tick_params(labelbottom=False)
        c.set_xlabel('Distance flown (m)', color=self.INK, fontsize=8)
        a.set_xlim(d[0], d[-1])
        self._legend(a)
        self._data, self.axes = (d, g, z, on), (a, b, w, c)
        self.canvas.draw_idle()

    @staticmethod
    def _speeds(P, m, key):
        """Speed along the ground per sample of the profile (0 in turns)."""
        pieces = P.scans[key[1]]['pieces']
        pieces = pieces if key[0] == 'scan' else [pieces[key[2]]]
        return np.concatenate([np.full(len(q['xy']), q.get('v', 0.0)) for q in pieces])

    def _overlaps(self, P, m, ax):
        named = set()
        for k, other, s, o in m['overlaps']:
            side = 'previous line' if other < k else 'next line'
            ax.plot(m['starts'][k] + s, 100 * o, lw=1.6, color=self.BEFORE if other < k else self.AFTER,
                    label=None if side in named else f'with the {side}')
            named.add(side)
        ax.axhline(100 * P.p.omega, color=self.INK, lw=1, ls='--')
        ax.set_ylim(0, 100)
        if named:
            self._legend(ax)
        else:
            ax.text(0.5, 0.5, 'no line beside it', transform=ax.transAxes, color=self.MUTED, fontsize=8,
                    ha='center', va='center')

    def _hover(self, e):
        if self._data is None or e.xdata is None:
            self.lbl.setText(self._title)
            return
        d, g, z, on = self._data
        i = int(np.argmin(np.abs(d - e.xdata)))
        self.lbl.setText(f'{d[i]:,.0f} m · altitude {z[i]:.0f} m · ground {g[i]:.0f} m · '
                         f'{z[i] - g[i]:.0f} m above ground' + ('' if on[i] else ' · turn'))
