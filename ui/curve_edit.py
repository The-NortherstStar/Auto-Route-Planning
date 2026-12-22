"""Edit Route for the curved lines of a Paper C plan, mixed into CanvasMap.

Click a line to select it; drag its body to bend it, drag an end to shorten or lengthen it, press
Delete to remove it. The dashed preview is what the line will become: it comes from
`curve_preview`, which the main window supplies."""
import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItemGroup, QGraphicsPathItem

DRAG_MIN_PX = 6.0


def _dist(p, a, b):
    dx, dy = b.x() - a.x(), b.y() - a.y()
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / L2))
    return math.hypot(p.x() - a.x() - t * dx, p.y() - a.y() - t * dy)


class CurveEditMixin:
    def _init_curves(self):
        self._curve_src = {}             # line index -> [(x, y)] in the DTM's CRS; {} = no Paper C plan
        self._curves = {}                # line index -> {'pts', 'item', 'handles'} while editing
        self._curve_group = None
        self._curve_sel = None
        self._curve_drag = None          # {'k', 'end' (0 | 1 | None = body), 'start', 'item'}
        self.curve_preview = None        # f(k, end, from, to) -> [(x, y)] or None

    def set_editable_curves(self, lines):
        """Hand Edit Route the lines of a Paper C plan: {index: [(x, y)]}; {} when there is none."""
        self._curve_src = dict(lines or {})
        if self._curve_sel not in self._curve_src:
            self._curve_sel = None
        if self.editing:
            self._build_curves()

    def _forget_curves(self):
        """The scene was cleared: its items are gone."""
        self._curves, self._curve_group, self._curve_drag = {}, None, None

    def _clear_curves(self):
        if self._curve_drag is not None and self._curve_drag['item'] is not None:
            self.scene.removeItem(self._curve_drag['item'])
        if self._curve_group is not None:
            self.scene.removeItem(self._curve_group)
        self._forget_curves()

    def _build_curves(self):
        self._clear_curves()
        if not self._curve_src or self._inv is None:
            return
        grp = QGraphicsItemGroup()
        grp.setZValue(25)
        for k, coords in self._curve_src.items():
            pts = [self._scene(x, y) for x, y in coords]
            item = QGraphicsPathItem(self._path(pts))
            grp.addToGroup(item)
            handles = []
            for p in (pts[0], pts[-1]):
                h = QGraphicsEllipseItem(-5, -5, 10, 10)
                h.setPen(QPen(Qt.black, 1.0))
                h.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
                h.setPos(p)
                grp.addToGroup(h)
                handles.append(h)
            self._curves[k] = {'pts': pts, 'item': item, 'handles': handles}
        self.scene.addItem(grp)
        self._curve_group = grp
        self.select_curve(self._curve_sel)

    @staticmethod
    def _path(pts):
        path = QPainterPath()
        path.addPolygon(QPolygonF(pts))
        return path

    def select_curve(self, k):
        """Mark line k as selected (None = none)."""
        self._curve_sel = k if k in self._curve_src else None
        for i, c in self._curves.items():
            on = i == self._curve_sel
            pen = QPen(QColor('#ffd400' if on else '#e8eaed'), 4 if on else 2)
            pen.setCosmetic(True)
            c['item'].setPen(pen)
            for h in c['handles']:
                h.setBrush(QBrush(QColor('#ffd400' if on else '#e8eaed')))
        if self.editing and self._curve_src:
            self.btn_del.setEnabled(self._curve_sel is not None)

    def _curve_press(self, sp):
        tol = 9.0 / (abs(self.view.transform().m11()) or 1.0)
        best = None
        for k, c in self._curves.items():
            for end, p in ((0, c['pts'][0]), (1, c['pts'][-1])):
                d = math.hypot(sp.x() - p.x(), sp.y() - p.y())
                if d <= tol and (best is None or d < best[0]):
                    best = (d, k, end)
        if best is None:
            for k, c in self._curves.items():
                d = min(_dist(sp, a, b) for a, b in zip(c['pts'], c['pts'][1:]))
                if d <= tol and (best is None or d < best[0]):
                    best = (d, k, None)
        if best is None:
            return False
        _, k, end = best
        self.select_curve(k)
        self.curveSelected.emit(k)
        self._curve_drag = {'k': k, 'end': end, 'start': QPointF(sp), 'item': None}
        return True

    def _curve_moved(self, sp):
        """The drag so far as (k, end, from, to), or None while it is still just a click."""
        d = self._curve_drag
        scale = abs(self.view.transform().m11()) or 1.0
        if math.hypot(sp.x() - d['start'].x(), sp.y() - d['start'].y()) * scale < DRAG_MIN_PX:
            return None
        return d['k'], d['end'], self._world(d['start']), self._world(sp)

    def _curve_drag_move(self, sp):
        move, d = self._curve_moved(sp), self._curve_drag
        coords = self.curve_preview(*move) if move and self.curve_preview else None
        if d['item'] is None:
            d['item'] = QGraphicsPathItem()
            pen = QPen(QColor('#ffd400'), 2)
            pen.setCosmetic(True)
            pen.setStyle(Qt.DashLine)
            d['item'].setPen(pen)
            d['item'].setZValue(26)
            self.scene.addItem(d['item'])
        d['item'].setPath(self._path([self._scene(x, y) for x, y in coords]) if coords else QPainterPath())

    def _curve_drag_release(self, sp):
        move, d = self._curve_moved(sp), self._curve_drag
        self._curve_drag = None
        if d['item'] is not None:
            self.scene.removeItem(d['item'])
        if move:
            self.curveDragged.emit(move)
