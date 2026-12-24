"""Ground cells of a plan on the map, mixed into CanvasMap: colours by density, the density written
in every cell once they are large enough on screen, and, under the cursor, the cell's outline with
a ray to each line that sees it. What a cell says comes from `cells`, a ui.paperc.CellSource."""
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QGraphicsItemGroup, QGraphicsLineItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
    QGraphicsRectItem, QGraphicsSimpleTextItem,
)

LABEL_PX = 32.0             # cells at least this wide on screen show their density
MAX_LABELS = 700
ZOOM_CELLS = 9              # zooming to a cell shows about this many across


def density_colors(ratio):
    """RGBA for density / target: orange to red below 1, light to dark blue from 1 up; NaN is
    left clear."""
    r = np.nan_to_num(ratio, nan=0.0)
    k = np.clip(r - 1, 0, 1)
    low = np.stack([198 + 57 * r, 20 + 150 * r, 20 - 20 * r, np.full_like(r, 185)], -1)
    high = np.stack([120 - 99 * k, 190 - 130 * k, 255 - 95 * k, np.full_like(r, 125)], -1)
    out = np.where((r < 1)[..., None], low, high)
    out[np.isnan(ratio)] = 0
    return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))


class CellViewMixin:
    def _init_cells(self):
        self.cells = None                # CellSource of the plan shown, or None
        self._part_item = None           # ground colours
        self.pinned = None               # index of the cell clicked
        self._hovered = None
        self._forget_cells()

    def _forget_cells(self):
        """The scene was cleared: its items are gone."""
        self._part_item = self._label_group = None
        self.labels = []                 # (mark at the cell's middle, its text)
        self._cell_marks = {}            # 'hover' | 'pin' -> item group

    def set_cells(self, source):
        """The cells to look into: a CellSource, or None."""
        self.cells = source
        self.pinned = self._hovered = None
        for name in list(self._cell_marks):
            self._mark_cell(name, None)
        self._label_cells()

    # ---------------------------------------------------------------- colours
    def show_part_density(self, grid, corners=None):
        """Colour the ground: grid (rows, columns) of density / target, NaN = nothing there, and
        the (x, y) of its first corner, of the end of its first row and of its first column. None
        removes the colours."""
        if self._part_item is not None:
            self.scene.removeItem(self._part_item)
            self._part_item = None
        if grid is None or self._inv is None:
            return
        rgba = density_colors(grid)
        h, w, _ = rgba.shape
        a, b, c = (self._scene(*q) for q in corners)
        self._part_item = QGraphicsPixmapItem(QPixmap.fromImage(QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)))
        self._part_item.setTransform(QTransform((b.x() - a.x()) / w, (b.y() - a.y()) / w, (c.x() - a.x()) / h,
                                                (c.y() - a.y()) / h, a.x(), a.y()))
        self._part_item.setZValue(5)                    # under the lines
        self.scene.addItem(self._part_item)

    # ---------------------------------------------------------------- one cell
    def cell_under(self, sp):
        if self.cells is None or self._inv is None or self.colour() == 'none':
            return None
        return self.cells.at(self._world(sp))

    def hover_cell(self, i):
        """Outline cell i (None = none) and return its tooltip."""
        if i != self._hovered:
            self._hovered = i
            self._mark_cell('hover', None if i == self.pinned else i)
        return self.cells.tip(i) if i is not None else None

    def pin_cell(self, i):
        """Keep cell i marked and tell the window (None = let go)."""
        self.pinned = i
        self._mark_cell('hover', None)
        self._mark_cell('pin', i)
        self.cellPicked.emit(i)

    def zoom_to_cell(self, i):
        self.zoom_to(self.cells.outline(i), margin=(ZOOM_CELLS - 1) / 2)

    def _mark_cell(self, name, i):
        old = self._cell_marks.pop(name, None)
        if old is not None:
            self.scene.removeItem(old)
        if i is None:
            return
        grp = QGraphicsItemGroup()
        grp.setZValue(24 if name == 'pin' else 23)
        mid, rays = self.cells.rays(i)
        for (x, y), color in rays:
            ray = QGraphicsLineItem()
            a, b = self._scene(*mid), self._scene(x, y)
            ray.setLine(a.x(), a.y(), b.x(), b.y())
            ray.setPen(self._thin(color, 2, Qt.DotLine))
            grp.addToGroup(ray)
        box = QGraphicsPolygonItem(QPolygonF([self._scene(*q) for q in self.cells.outline(i)]))
        box.setPen(self._thin('#ffd400' if name == 'pin' else '#ffffff', 2.5))
        grp.addToGroup(box)
        self.scene.addItem(grp)
        self._cell_marks[name] = grp

    @staticmethod
    def _thin(color, width, style=Qt.SolidLine):
        pen = QPen(QColor(color), width, style)
        pen.setCosmetic(True)
        return pen

    # ---------------------------------------------------------------- numbers in the cells
    def _label_cells(self):
        """Write the density into the cells in view while they are large enough to read."""
        if self._label_group is not None:
            self.scene.removeItem(self._label_group)
            self._label_group = None
        self.labels = []
        if self.cells is None or self._inv is None or self.cells.size_m / self._pixel_m() * self.zoom() < LABEL_PX:
            return
        r = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        found = self.cells.within([self._world(q) for q in (r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft())])
        if not 0 < len(found) <= MAX_LABELS:
            return
        grp = QGraphicsItemGroup()
        grp.setZValue(5.5)
        for i, x, y, value, low in found:
            box = QGraphicsPolygonItem(QPolygonF([self._scene(*q) for q in self.cells.outline(i)]))
            box.setPen(self._thin(QColor(255, 255, 255, 60), 1))
            grp.addToGroup(box)
            # the text hangs on a mark of fixed screen size: a group moves items that both ignore the
            # zoom and carry an offset of their own
            mark = QGraphicsRectItem(0, 0, 0, 0)
            mark.setPen(QPen(Qt.NoPen))
            mark.setFlag(QGraphicsRectItem.ItemIgnoresTransformations)
            mark.setPos(self._scene(x, y))
            mark.cell = i
            t = QGraphicsSimpleTextItem(f'{value:.0f}', mark)
            f = t.font()
            f.setPixelSize(12)
            f.setBold(bool(low))
            t.setFont(f)
            t.setBrush(QBrush(QColor('#ffe1b0' if low else '#ffffff')))
            t.setPos(-t.boundingRect().center())
            grp.addToGroup(mark)
            self.labels.append((mark, t))
        self.scene.addItem(grp)
        self._label_group = grp

    def zoom_to(self, coords, margin=0.12):
        """Show all these (x, y), with `margin` of their size around them."""
        pts = [self._scene(*q[:2]) for q in coords]
        if not pts:
            return
        r = QPolygonF(pts).boundingRect()
        m = max(r.width(), r.height(), 1e-6) * margin
        self.view.show_rect(r.adjusted(-m, -m, m, m))

    def in_view(self, coords):
        """Whether these (x, y) are all on screen."""
        r = self.view.viewport().rect()
        return all(r.contains(self.view.mapFromScene(QPointF(self._scene(*q[:2])))) for q in coords)
