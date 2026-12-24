"""Two plans side by side: maps that move together, and a table of what differs."""
import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QHeaderView, QLabel, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from PySide6.QtGui import QColor

from .canvasmap import CanvasMap
from .paperc import CellSource, density_grid, figures, settings_changed

BETTER, WORSE = '#9fd6b8', '#e7a8a2'


class ComparePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.plans, self._busy = [], False
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Vertical)
        maps = QWidget()
        h = QHBoxLayout(maps)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self.sides = []                  # (combo, map)
        for _ in range(2):
            col = QVBoxLayout()
            col.setSpacing(0)
            cmb = QComboBox()
            cmb.currentIndexChanged.connect(self._refresh)
            m = CanvasMap()
            m.setMinimumWidth(150)
            m.rail.hide()
            m.viewMoved.connect(lambda m=m: self._follow(m))
            m.colourChanged.connect(lambda key, m=m: self._recolour(m, key))
            col.addWidget(cmb)
            col.addWidget(m, 1)
            h.addLayout(col, 1)
            self.sides.append((cmb, m))
        split.addWidget(maps)
        self.table = QTableWidget(0, 4)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        box = QWidget()
        b = QVBoxLayout(box)
        b.setContentsMargins(8, 6, 8, 6)
        self.lbl = QLabel()
        self.lbl.setWordWrap(True)
        self.lbl.setTextFormat(Qt.RichText)
        b.addWidget(self.lbl)
        b.addWidget(self.table, 1)
        split.addWidget(box)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split)

    def chosen(self):
        return [cmb.currentData() for cmb, _ in self.sides]

    def set_plans(self, dtm, plans, current):
        """Offer these plans; the current one on the right, the one before it on the left."""
        keep = [p for p in self.chosen() if p is not None and any(p is q for q in plans)]
        self.plans, self.dtm = list(plans), dtm
        k = next((i for i, p in enumerate(plans) if p is current), len(plans) - 1)
        pick = [self.plans[k - 1 if k else min(1, len(plans) - 1)], self.plans[k]]
        if len(keep) == 2 and keep[0] is not keep[1] and any(p is current for p in keep):
            pick = keep
        for (cmb, _), p in zip(self.sides, pick):
            cmb.blockSignals(True)
            cmb.clear()
            for q in self.plans:
                cmb.addItem(q.name, q)
            cmb.setCurrentIndex(next(i for i, q in enumerate(self.plans) if q is p))
            cmb.blockSignals(False)
        self._refresh()

    def clear(self):
        for cmb, m in self.sides:
            cmb.blockSignals(True)
            cmb.clear()
            cmb.blockSignals(False)
            m.clear()
        self.plans = []

    def close_maps(self):
        for _, m in self.sides:
            m.terrain.close()

    def _refresh(self, *_):
        a, b = self.chosen()
        if a is None or b is None:
            return
        self._busy = True
        try:
            for (_, m), res in zip(self.sides, (a, b)):
                fresh = m.dtm is not self.dtm
                if fresh:
                    m.set_dtm(self.dtm)
                m.set_aoi_polygon(list(res.polygon.exterior.coords))
                m.show_scans(res.scans)
                m.show_colour_box(True, res.plan.p.rho)
                m.set_cells(CellSource(res))
                self._colour_ground(m, res)
                if fresh:
                    m.zoom_to_polygon()
        finally:
            self._busy = False
        self._follow(self.sides[1][1])
        self._fill(a, b)

    @staticmethod
    def _colour_ground(m, res):
        key = m.colour()
        m.show_part_density(*((None,) if key == 'none' else density_grid(res.plan, low_only=key == 'low')))

    def _recolour(self, m, key):
        """Both maps are coloured the same way."""
        for (_, other), res in zip(self.sides, self.chosen()):
            if other.colour() != key:
                other.cmb_colour.blockSignals(True)
                other.cmb_colour.setCurrentIndex(other.cmb_colour.findData(key))
                other.cmb_colour.blockSignals(False)
                other._sync_legend()
            if res is not None:
                self._colour_ground(other, res)

    def _follow(self, m):
        """The other map shows the same place at the same scale."""
        if self._busy:
            return
        self._busy = True
        try:
            other = next(o for _, o in self.sides if o is not m)
            if other.dtm is m.dtm and m.dtm is not None:
                other.view.setTransform(m.view.transform())
                other.view.centerOn(m.view.mapToScene(m.view.viewport().rect().center()))
                other._settle.start()
        finally:
            self._busy = False

    def _fill(self, a, b):
        fa, fb = ({n: rest for n, *rest in figures(p)} for p in (a, b))
        names = list(dict.fromkeys(list(fa) + list(fb)))
        self.table.setHorizontalHeaderLabels(['', a.name, b.name, 'Change'])
        self.table.setRowCount(len(names))
        for r, n in enumerate(names):
            x, y = fa.get(n), fb.get(n)
            cells = [n, x[1] if x else '–', y[1] if y else '–', '']
            color = None
            if x and y:
                d = y[0] - x[0]
                if abs(d) >= 0.05:
                    cells[3] = f'{d:+.1f}' if isinstance(d, float) else f'{d:+d}'
                    color = None if not x[2] else BETTER if d * x[2] > 0 else WORSE
                else:
                    cells[3] = 'same'
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 3 and color:
                    item.setForeground(QColor(color))
                self.table.setItem(r, c, item)
        diff = [f'{html.escape(lab)}: <b>{x:g} → {y:g}</b>' for lab, x, y in settings_changed(a.params, b.params)]
        if not a.polygon.equals(b.polygon):
            diff.insert(0, '<b>a different polygon</b>')
        self.lbl.setText(f'<b>What changed from {a.name} to {b.name}:</b> ' + (' · '.join(diff) or 'same polygon and settings'
                         + (' (the same plan)' if a is b else ', lines edited')))
