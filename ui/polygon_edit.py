"""Changing the survey polygon on the map, mixed into CanvasMap: drag a corner to move it, click or
drag an edge to add one, right-click or Delete to remove one."""
import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem, QGraphicsItemGroup, QGraphicsPolygonItem, QGraphicsRectItem,
)
from shapely.geometry import Polygon

RED = QColor('#ff3333')
MAX_DOTS = 60               # with more corners than this, edges get no dot of their own


def _near(p, a, b):
    """Distance from p to the segment a-b."""
    dx, dy = b.x() - a.x(), b.y() - a.y()
    n = dx * dx + dy * dy
    t = 0.0 if n < 1e-12 else max(0.0, min(1.0, ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / n))
    return math.hypot(p.x() - a.x() - t * dx, p.y() - a.y() - t * dy)


class PolygonEditMixin:
    def _init_polygon(self):
        self.poly_editing = False
        self._poly = []                  # corners [(x, y)] in the DTM's CRS, not closed
        self._poly_group = None
        self._poly_marks = []
        self._poly_sel = None            # selected corner
        self._poly_drag = None           # {'before': corners, 'start': scene point, 'new': bool}

    # ---------------------------------------------------------------- drawing it
    def set_aoi_polygon(self, coords):
        """Show the polygon with these [(x, y)] corners (DTM's CRS) in place of the current one."""
        if self.dtm is None or not coords:
            return
        self.clear_aoi()
        pts = [tuple(c[:2]) for c in coords]
        self._poly = pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts
        self._aoi_item = QGraphicsPolygonItem()
        self._aoi_item.setBrush(QBrush(QColor(255, 51, 51, 18)))
        self.scene.addItem(self._aoi_item)
        self._show_polygon()

    def _show_polygon(self):
        """Outline and corner marks where the corners are now."""
        pts = [self._scene(*c) for c in self._poly]
        self._aoi_item.setPolygon(QPolygonF(pts))
        ok = self._polygon_ok()
        pen = QPen(RED if ok else QColor('#ffb020'), 2, Qt.SolidLine if ok else Qt.DashLine)
        pen.setCosmetic(True)
        self._aoi_item.setPen(pen)
        self._drop_marks()
        if not self.poly_editing:
            return
        grp = QGraphicsItemGroup()
        grp.setZValue(30)
        if len(pts) <= MAX_DOTS:
            for a, b in zip(pts, pts[1:] + pts[:1]):
                dot = QGraphicsEllipseItem(-4, -4, 8, 8)
                dot.setBrush(QBrush(QColor(255, 51, 51, 150)))
                self._mark(grp, dot, (a + b) / 2, 1.2)
        for i, q in enumerate(pts):
            box = QGraphicsRectItem(-5, -5, 10, 10)
            box.setBrush(QBrush(QColor('#ffd400' if i == self._poly_sel else '#ffffff')))
            self._mark(grp, box, q, 2, RED)
        self.scene.addItem(grp)
        self._poly_group = grp

    @staticmethod
    def _mark(grp, item, at, width, color=QColor('#ffffff')):
        item.setPen(QPen(color, width))
        item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setPos(at)
        grp.addToGroup(item)

    def _drop_marks(self):
        if self._poly_group is not None:
            self.scene.removeItem(self._poly_group)
            self._poly_group = None

    def _polygon_ok(self):
        return len(self._poly) >= 3 and Polygon(self._poly).is_valid

    def edit_polygon(self, on):
        """Show the corners so that they can be moved, or hide them."""
        self.poly_editing = bool(on and self._poly)
        self._poly_sel = self._poly_drag = None
        if self._aoi_item is not None and self._poly:
            self._show_polygon()

    # ---------------------------------------------------------------- mouse
    def _corner_at(self, sp, px=10.0):
        tol = px / self.zoom()
        best = min(((math.hypot(q.x() - sp.x(), q.y() - sp.y()), i)
                    for i, q in enumerate(self._scene(*c) for c in self._poly)), default=(tol + 1, None))
        return best[1] if best[0] <= tol else None

    def poly_press(self, sp):
        """Grab the corner under the cursor, or a new one on the edge there. True if one was."""
        i, new = self._corner_at(sp), False
        before = list(self._poly)
        if i is None:
            pts = [self._scene(*c) for c in self._poly]
            d, k = min((_near(sp, a, b), k) for k, (a, b) in enumerate(zip(pts, pts[1:] + pts[:1])))
            if d > 8.0 / self.zoom():
                self._poly_sel = None
                self._show_polygon()
                return False
            i, new = k + 1, True
            self._poly.insert(i, self._world(sp))
        self._poly_sel = i
        self._poly_drag = {'before': before, 'start': QPointF(sp), 'new': new, 'moved': new}
        self._show_polygon()
        return True

    def poly_drag_move(self, sp):
        d = self._poly_drag
        if not d['moved'] and math.hypot(sp.x() - d['start'].x(), sp.y() - d['start'].y()) * self.zoom() < 4:
            return
        d['moved'] = True
        self._poly[self._poly_sel] = self._world(sp)
        self._show_polygon()

    def poly_drag_release(self):
        d, self._poly_drag = self._poly_drag, None
        if d['moved']:
            self._polygon_changed(d['before'], 'The outline would cross itself: corner put back.')

    def remove_corner(self, i=None):
        """Remove corner i, or the selected one."""
        i = self._poly_sel if i is None else i
        if i is None:
            return
        if len(self._poly) <= 3:
            self.message.emit('A polygon needs at least three corners.')
            return
        before = list(self._poly)
        del self._poly[i]
        self._poly_sel = None
        self._polygon_changed(before, 'The outline would cross itself without that corner.')

    def _polygon_changed(self, before, problem):
        if not self._polygon_ok():
            self._poly, self._poly_sel = before, None
            self._show_polygon()
            self.message.emit(problem)
            return
        self._show_polygon()
        ring = [list(c) for c in self._poly]
        self.polygonDrawn.emit({'type': 'Polygon', 'coordinates': [ring + ring[:1]]})
