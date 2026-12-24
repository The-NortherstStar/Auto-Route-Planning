"""Native Qt map canvas (offline).

The scene coordinate system is the pixel grid of the DTM's whole-extent overview, so screen <->
map coordinates is just the raster transform. The terrain picture sharpens as you zoom in
(terrain_layer). Drag moves the map in every mode; a click without a drag uses the chosen tool, or
picks the line or ground cell there. No internet, no web engine.
"""
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

from PySide6.QtCore import Qt, Signal, QPointF, QRectF, QRect, QEvent, QTimer
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QBrush, QCursor, QTransform,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGraphicsView, QGraphicsScene,
    QGraphicsPixmapItem, QGraphicsEllipseItem, QGraphicsPathItem,
    QToolButton, QLabel, QGraphicsItemGroup, QToolTip, QComboBox, QScrollArea,
    QMenu, QGraphicsSimpleTextItem, QGraphicsRectItem, QSizePolicy,
)
from PySide6.QtGui import QPainterPath
from .cell_view import CellViewMixin
from .curve_edit import CurveEditMixin
from .polygon_edit import PolygonEditMixin
from .terrain_layer import TerrainLayer

_LAT_M = 111139.0

# Under-density overlay palette, keyed by the estimator's failure CAUSE. Shared
# with the summary legend so map colours and text agree. (hex, alpha).
FAILURE_REASON_STYLE = {
    "range": ("#8c959f", 130),    # beyond scanner max range — lower AGL/PRR (grey)
    "shadow": ("#8250df", 120),   # shadow / faces away — cross-line or accept (purple)
    "thin": ("#ff9900", 95),      # under target (incl. uncovered) — drawn as a gradient
}
# Human labels + the operator's lever, for the legend.
FAILURE_REASON_LABEL = {
    "range": ("Beyond scanner range", "lower AGL or PRR"),
    "shadow": ("Shadow / faces away", "needs a cross-line, or accept"),
    "thin": ("Under target", "lower AGL / tighter spacing"),
}
# Under-target cells (thin + uncovered) are shaded by density/target: 0 → red, target → yellow.
_THIN_CMAP = plt.get_cmap('autumn')

# Hover tooltips (a point's coordinate, a line's altitude) stay up this long while the
# cursor rests on the thing; moving off it hides them at once.
_TIP_MS = 60_000

# Edit Route: a drag shorter than this (in screen pixels) is treated as a click, not a
# move — so a tap or tiny nudge on a joint doesn't trigger a re-estimate.
_EDIT_DRAG_MIN_PX = 6.0


def _point_seg_dist(px, py, ax, ay, bx, by):
    """Shortest distance from point (px,py) to segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    d2 = dx * dx + dy * dy
    if d2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / d2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class _View(QGraphicsView):
    """The map's viewport: drag to move, wheel to zoom; clicks and drags of things go to the
    owner."""
    CLICK_PX = 4                                     # a press that moves less is a click

    def __init__(self, scene, owner):
        super().__init__(scene)
        self._owner = owner
        self._press = None                           # (where, button) of a press not yet a drag
        self._pan = None                             # last position while moving the map
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.NoDrag)       # moving the map is done here, in every mode
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)

    def viewportEvent(self, e):
        # When the mouse rests, Qt sends a ToolTip event; the scene answers with the
        # hovered ITEM's tooltip and - our dots and lines have none - would HIDE the
        # point / altitude tooltip. Answer it ourselves so the tooltip stays up.
        if e.type() == QEvent.ToolTip:
            tip = self._owner.hover_tip_text(self.mapToScene(e.pos()))
            if tip:
                self._owner._show_tip(tip)
                return True
        return super().viewportEvent(e)

    def leaveEvent(self, e):
        self._owner.leave_hover()                    # cursor left the map: hide readouts
        super().leaveEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._owner._place_overlays()
        self._owner._view_changed()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._owner._view_changed()

    # ---- zoom
    def _limits(self):
        """Smallest and largest zoom: the whole DTM at a third of the window, 80 pixels a metre."""
        r, v = self.scene().sceneRect(), self.viewport().rect()
        whole = min(v.width() / max(r.width(), 1), v.height() / max(r.height(), 1))
        return whole / 3, max(80 * self._owner._pixel_m(), whole)

    def zoom_by(self, factor, at):
        """Zoom around the viewport position `at`, which stays where it is."""
        if self._owner.dtm is None:
            return
        lo, hi = self._limits()
        now = self._owner.zoom()
        factor = min(hi, max(lo, now * factor)) / now
        before = self.mapToScene(at)
        self.scale(factor, factor)
        d = self.mapToScene(at) - before
        self.translate(d.x(), d.y())
        self._owner._view_changed()

    def show_rect(self, r):
        """Fit scene rect r into the window, within the zoom limits."""
        if r.width() <= 0 or r.height() <= 0:
            return
        lo, hi = self._limits()
        v = self.viewport().rect()
        k = min(hi, max(lo, min(v.width() / r.width(), v.height() / r.height())))
        self.setTransform(QTransform.fromScale(k, k))
        self.centerOn(r.center())
        self._owner._view_changed()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120
        if steps:
            self.zoom_by(1.25 ** max(-3.0, min(3.0, steps)), e.position().toPoint())
        e.accept()

    # ---- mouse
    def mousePressEvent(self, e):
        o, at = self._owner, e.position().toPoint()
        sp = self.mapToScene(at)
        if e.button() == Qt.RightButton:             # right-click a point: its menu (any mode)
            k = o.point_index_at(sp)
            if k is not None:
                o.show_point_menu(k, e.globalPosition().toPoint())
            elif o.poly_editing and o._corner_at(sp) is not None:
                o.remove_corner(o._corner_at(sp))
        elif e.button() == Qt.LeftButton and (
                o.editing and not o.drawing_pass and not o.picking_home and o.edit_press(sp)
                or o.poly_editing and not o.picking_home and o.poly_press(sp)):
            pass                                     # holding a line or a corner
        elif e.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._press = (at, e.button())
        e.accept()

    def mouseMoveEvent(self, e):
        o, at = self._owner, e.position().toPoint()
        if self._press is not None and self._pan is None and (
                at - self._press[0]).manhattanLength() > self.CLICK_PX:
            self._pan = self._press[0]
            o.leave_hover()
            self.viewport().setCursor(Qt.ClosedHandCursor)
        if self._pan is not None:
            d, self._pan = at - self._pan, at
            for bar, step in ((self.horizontalScrollBar(), d.x()), (self.verticalScrollBar(), d.y())):
                bar.setValue(bar.value() - step)
        elif o.edit_dragging():
            o.edit_drag_move(self.mapToScene(at))
        elif o._poly_drag is not None:
            o.poly_drag_move(self.mapToScene(at))
        else:
            o.on_hover(self.mapToScene(at))
        e.accept()

    def mouseReleaseEvent(self, e):
        o, at = self._owner, e.position().toPoint()
        press, pan, self._press, self._pan = self._press, self._pan, None, None
        if pan is not None:
            self.viewport().unsetCursor()
            o._sync_cursor()
        elif press is not None:
            if press[1] == Qt.LeftButton:
                o.click(self.mapToScene(at))
        elif o.edit_dragging():
            o.edit_drag_release(self.mapToScene(at))
        elif o._poly_drag is not None:
            o.poly_drag_release()
        e.accept()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._owner.double_click(self.mapToScene(e.position().toPoint()))
        e.accept()

    def keyPressEvent(self, e):
        if not self._owner.key(e.key()):
            super().keyPressEvent(e)


class CanvasMap(CurveEditMixin, PolygonEditMixin, CellViewMixin, QWidget):
    polygonDrawn = Signal(object)        # emits a GeoJSON Polygon geometry dict
    passDrawn = Signal(object)           # emits ((lon,lat) start, (lon,lat) end) for a new pass
    message = Signal(str)                # a short note for the status bar
    lineClicked = Signal(object)         # key of the scan piece clicked: ('line', scan, piece)
    cellPicked = Signal(object)          # index of the ground cell clicked, or None
    colourChanged = Signal(str)          # what the ground is coloured by: 'low', 'all', 'none'
    homeTool = Signal(bool)              # the Home button
    undoAsked = Signal()
    redoAsked = Signal()
    viewMoved = Signal()                 # the map was moved or zoomed
    passSelectionChanged = Signal(int)   # # of route passes currently selected
    passesConfirmed = Signal()           # operator confirmed the selected passes
    passEditDelete = Signal(object)      # list[int] pass_ids to delete (Edit Route mode)
    passEditGeom = Signal(object)        # list[(pass_id, (lon0,lat0), (lon1,lat1))] after a drag
    curveSelected = Signal(int)          # Paper C line clicked in Edit Route
    curveDragged = Signal(object)        # (line, end 0/1 or None = body, from, to) after a drag
    curveDelete = Signal(int)            # Paper C line to delete
    homePicked = Signal(object)          # (lon, lat) clicked with the home tool
    passEditSplit = Signal(object)       # (pass_id, start, joint, end) lon/lat: bend into two
    #   (a shared endpoint moves every pass meeting there — a joint — in one batch)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dtm = None
        self._inv = None                 # world -> pixel
        self.selecting_passes = False     # route-pass selection mode (Load route .wkt)
        self._route_passes = {}          # pass_id -> {'items','segs','selected'}
        self.editing = False             # Edit Route mode (select / drag / delete passes)
        self._edit_route = []            # route wps currently editable (survey passes)
        self._edit_passes = {}           # pass_id -> {'item','handles','seg','coords','selected'}
        self._edit_group = None          # scene group holding the edit overlay
        self._edit_drag = None           # [(pass_id, end_idx), …] the joint being dragged
        self._edit_drag_start = None     # scene point where the drag began (dead-zone test)
        self._edit_split = None          # body drag = new joint: {'pid','start','seg0','handle'}
        self._disp_transform = None      # scene(overview) pixel -> world; None until loaded
        self.drawing = False
        self.drawing_pass = False
        self._verts = []                 # scene QPointF vertices in progress
        self._draw_items = []
        self._pass_anchor = None         # scene point a drawn pass starts from (route end)
        self._pass_preview = None        # rubber-band line to the cursor
        self._aoi_item = None
        self._other_aoi_item = None       # faint outlines of the other loaded polygons
        self._route_group = None
        self._density_item = None
        self._helios_item = None
        self._pass_highlight_item = None  # one pass highlighted from the elevation profile
        self._pass_segs = []             # [(ax, ay, bx, by, z)] scene coords, for hover
        self._init_curves()
        self._init_polygon()
        self._label_group = None
        self._init_cells()
        self._scan_keys = []             # key of each of _scan_segs
        self._drone = None               # marker of the flight being played
        self._shape = None               # (rows, columns) of the scene
        self.picking_home = False        # the next click sets the home point
        self._home_item = None
        self._scan_group = None          # Paper C plan: curved lines + turns, coloured by scan
        self._scan_segs = []             # [(ax, ay, bx, by, za, zb, text)] scene coords, for hover
        self.adding_point = False        # 'Add point' tool on: clicks drop a marker
        self._points = []                # [(lon, lat)] dropped points (world coords)
        self._points_group = None        # scene group drawing them

        row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(0)
        row.addWidget(self._build_rail())

        self.scene = QGraphicsScene(self)
        self.terrain = TerrainLayer(self.scene, self)
        self.view = _View(self.scene, self)
        self.view.setBackgroundBrush(QColor('#16181b'))
        self.view.setFrameShape(self.view.Shape.NoFrame)
        row.addWidget(self.view, 1)
        self.setMinimumWidth(340)
        self._settle = QTimer(self)                  # what waits until the map stands still
        self._settle.setSingleShot(True); self._settle.setInterval(120)
        self._settle.timeout.connect(self._view_settled)

        # cursor coordinate readout: a small overlay in the map's bottom-left corner,
        # shown while the cursor is over the terrain
        self.lbl_coord = self._overlay_label()
        self.lbl_hint = self._overlay_label()        # what the chosen tool does, top left
        self._build_colour_box()

    def _overlay_label(self):
        lab = QLabel('', self.view)
        lab.setStyleSheet('color:#e8eaed; background:rgba(22,24,27,215); '
                          'border-radius:4px; padding:4px 8px;')
        lab.setAttribute(Qt.WA_TransparentForMouseEvents)
        lab.hide()
        return lab

    def _build_colour_box(self):
        """What the ground is coloured by, top right on the map while a plan is shown."""
        self.colour_box = QWidget(self.view)
        self.colour_box.setObjectName('colourBox')
        self.colour_box.setStyleSheet('#colourBox { background:rgba(22,24,27,215); border-radius:4px; }')
        v = QVBoxLayout(self.colour_box); v.setContentsMargins(8, 6, 8, 6); v.setSpacing(4)
        self.cmb_colour = QComboBox()
        for text, key in (('Low density only', 'low'), ('Density everywhere', 'all'), ('Terrain only', 'none')):
            self.cmb_colour.addItem(text, key)
        self.cmb_colour.setToolTip('What the ground is coloured by. Point at a cell to see its density and '
                                   'why; click to keep it, double-click to zoom to it.')
        self.cmb_colour.currentIndexChanged.connect(
            lambda _: (self._sync_legend(), self.colourChanged.emit(self.colour())))
        self.lbl_legend = QLabel(); self.lbl_legend.setTextFormat(Qt.RichText)
        v.addWidget(self.cmb_colour); v.addWidget(self.lbl_legend)
        self._target, self._one_part = 0, False
        self.colour_box.hide()

    def colour(self):
        return self.cmb_colour.currentData()

    def show_colour_box(self, on, target=0):
        self._target = target
        self.colour_box.setVisible(on)
        self._sync_legend()

    def set_one_part(self, on):
        """One scan or line is coloured, by its own density: the legend shows the whole scale."""
        self._one_part = on
        self._sync_legend()

    def _sync_legend(self):
        chip = '<span style="color:%s">■</span> %s'
        low = chip % ('#d85a14', f'below {self._target:.0f}')
        high = '&nbsp; ' + chip % ('#78beff', f'{self._target:.0f}') + '&nbsp; ' + chip % ('#153ca0', f'{2 * self._target:.0f}+')
        self.lbl_legend.setText((low if self.colour() == 'low' and not self._one_part else low + high) + ' pts/m²'
                                + ('<br>from the selected part alone' if self._one_part else ''))
        self.lbl_legend.setVisible(self.colour() != 'none')
        self._place_overlays()

    def _place_overlays(self):
        if not hasattr(self, 'colour_box'):
            return                                   # still being built
        self.colour_box.layout().activate()
        self.colour_box.adjustSize()
        self.colour_box.move(self.view.width() - self.colour_box.width() - 10, 10)
        self.lbl_coord.move(8, self.view.height() - self.lbl_coord.height() - 8)
        if not self.lbl_hint.text():
            return
        self.lbl_hint.setWordWrap(True)
        room = self.view.width() - 20 - (self.colour_box.width() + 10 if self.colour_box.isVisibleTo(self.view) else 0)
        want = self.lbl_hint.fontMetrics().horizontalAdvance(self.lbl_hint.text()) + 22
        w = max(120, min(want, room))
        self.lbl_hint.setFixedSize(w, self.lbl_hint.heightForWidth(w))
        self.lbl_hint.move(10, 10)

    # ----------------------------------------------------------- tools
    def _build_rail(self):
        """The tools, in a column left of the map. Buttons that only make sense inside a tool show
        while it is on. The column shortens its buttons, then scrolls, when the window is low."""
        def tool(glyph, name, tip, slot, check=False, on=True, shown=True):
            b = QToolButton(); b.setText(f'{glyph}\n{name}'); b.setToolTip(f'<b>{name}</b><br>{tip}')
            b.setCheckable(check); b.setEnabled(on); b.setVisible(shown)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(slot if check else lambda _=False: slot())
            self._rail.append((b, f'{glyph}\n{name}', name))
            col.addWidget(b)
            return b
        inner = QWidget(); inner.setObjectName('rail')
        inner.setStyleSheet('#rail { background:#1b1d21; } QToolButton { padding:4px 3px; font-size:11px; }')
        col = QVBoxLayout(inner); col.setContentsMargins(5, 6, 5, 6); col.setSpacing(4)
        self._rail = []                              # (button, full text, short text)
        self.btn_draw = tool('▱', 'Polygon', 'Draw the survey polygon, or change the one there is: drag a corner to '
                             'move it, click an edge to add one, right-click a corner to remove it.',
                             self._polygon_tool, check=True)
        self.btn_new = tool('✚', 'New', 'Draw a new polygon. The current one stays until the new one is finished.',
                            lambda: self._toggle_draw(True), shown=False)
        self.btn_edit = tool('✎', 'Lines', 'Change the planned lines: click one to select it, drag it to bend it, drag '
                             'its ends, press Delete to remove it.', self._toggle_edit, check=True, on=False)
        self.btn_pass = tool('✚', 'Add', 'Add a line: click its start, then its end. Stays on for more.',
                             self._toggle_pass, check=True, on=False, shown=False)
        self.btn_del = tool('🗑', 'Delete', 'Remove the selected line (or press Delete).',
                            self._delete_selected_edit, on=False, shown=False)
        self.btn_home_tool = tool('H', 'Home', 'Click the take-off point on the map.', self.homeTool.emit, check=True)
        self.btn_point = tool('📍', 'Point', 'Click the map to drop a point. Point at it to see its UTM coordinate; '
                              'right-click it to delete it. Stays on for more.', self._toggle_point, check=True, on=False)
        self.btn_fit = tool('⤢', 'All', 'Zoom out to the whole DTM.', self._fit)
        self.btn_focus = tool('◎', 'Area', 'Zoom to the polygon.', self.zoom_to_polygon, on=False)
        self.btn_undo = tool('↶', 'Undo', 'Undo the last change to the lines, or to the polygon while the Polygon tool '
                             'is on (Ctrl+Z).', self.undoAsked.emit, on=False)
        self.btn_redo = tool('↷', 'Redo', 'Redo (Ctrl+Y).', self.redoAsked.emit, on=False)
        # Shown only while selecting passes from a loaded route (.wkt).
        self.btn_all = tool('☑', 'All lines', 'Select every loaded line, or none.', self._toggle_select_all,
                            on=False, shown=False)
        self.btn_confirm = tool('✓', 'Confirm', 'Estimate the density of the selected lines.', self.passesConfirmed.emit,
                                on=False, shown=False)
        col.addStretch(1)
        self.rail = QScrollArea(); self.rail.setWidget(inner); self.rail.setWidgetResizable(True)
        self.rail.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rail.setMinimumHeight(60)
        width = max(b.sizeHint().width() for b, _, _ in self._rail) + 10
        self.rail.setFixedWidth(width + self.rail.verticalScrollBar().sizeHint().width() // 2)
        self._rail_short, self._rail_busy = False, False
        self.rail.installEventFilter(self); inner.installEventFilter(self)
        return self.rail

    # ----------------------------------------------------------- data
    def _forget_items(self):
        """The scene was emptied: forget every item in it."""
        self.terrain.clear()
        self._scan_group = None; self._scan_segs = []; self._scan_keys = []
        self._home_item = self._drone = None; self._forget_curves(); self._forget_cells()
        self._poly_group = None
        self._poly, self._poly_sel, self._poly_drag = [], None, None
        self._aoi_item = self._route_group = self._density_item = None
        self._other_aoi_item = self._helios_item = self._pass_highlight_item = None
        self._verts = []; self._draw_items = []; self._pass_segs = []; self._draw_line = None
        self._pass_anchor = None; self._pass_preview = None
        self._route_passes = {}; self.selecting_passes = False
        self._edit_group = None; self._edit_passes = {}; self._edit_drag = None
        self._edit_split = None; self._edit_route = []
        self._points_group = None
        self._disp_transform = None; self._inv = None

    def leave_tools(self):
        """Switch every tool off."""
        if self.drawing:
            self._toggle_draw(False)
        if self.poly_editing:
            self.edit_polygon(False)
        if self.editing:
            self._toggle_edit(False)
        if self.adding_point:
            self._toggle_point(False)
        if self.picking_home:
            self.pick_home(False)
        for b in (self.btn_draw, self.btn_edit, self.btn_pass, self.btn_point):
            b.setChecked(False)
        self.btn_new.setVisible(False)
        self._sync_cursor()

    def _sync_cursor(self):
        """Cursor and hint of the tool in use."""
        click = self.drawing or self.drawing_pass or self.adding_point or self.picking_home
        self.view.viewport().setCursor(Qt.CrossCursor if click else Qt.ArrowCursor)
        hint = ('Click the take-off point.' if self.picking_home else
                'Click to add corners · double-click or Enter to finish · Backspace removes the last · Esc cancels'
                if self.drawing else
                'Drag a corner to move it · click an edge to add one · right-click a corner to remove it'
                if self.poly_editing else
                'Click the start of the line, then its end' if self.drawing_pass else
                'Click a line to select it · drag it to bend it · drag its ends' if self.editing else
                'Click to drop a point' if self.adding_point else
                'Click the lines to use, then Confirm' if self.selecting_passes else '')
        self.lbl_hint.setText(hint)
        self.lbl_hint.setVisible(bool(hint))
        self._place_overlays()

    # ----------------------------------------------------------- clicks and keys
    def click(self, sp):
        """A left click (no drag) at scene position sp: the tool in use, or pick what is there."""
        if self.dtm is None or self._inv is None:
            return
        if self.picking_home:
            self.pick_home(False)
            self.homePicked.emit(self._world(sp))
        elif self.drawing:
            self.add_vertex(sp)
        elif self.drawing_pass:
            self.add_pass_vertex(sp)
        elif self.adding_point:
            self.add_point(sp)
        elif self.selecting_passes:
            self.toggle_pass_at(sp)
        elif not self.poly_editing:
            k = self._scan_at(sp, 7.0 / self.zoom())
            if k is not None:
                self.lineClicked.emit(self._scan_keys[k])
            elif self.cells is not None:
                self.pin_cell(self.cell_under(sp))

    def double_click(self, sp):
        if self.drawing:
            self.finish_draw()
        elif not (self.drawing_pass or self.adding_point or self.picking_home or self.selecting_passes
                  or self.poly_editing):
            i = self.cell_under(sp)
            if i is not None:
                self.pin_cell(i)
                self.zoom_to_cell(i)

    def key(self, k):
        """Handle a key; False = not for the map."""
        delete = k in (Qt.Key_Delete, Qt.Key_Backspace)
        if self.drawing and k == Qt.Key_Escape:
            self.btn_draw.setChecked(False); self._polygon_tool(False)
        elif self.drawing and delete:
            self.drop_vertex()
        elif self.drawing and k in (Qt.Key_Return, Qt.Key_Enter):
            self.finish_draw()
        elif self.poly_editing and delete:
            self.remove_corner()
        elif self.editing and delete:
            self._delete_selected_edit()
        elif k == Qt.Key_Escape and self.pinned is not None:
            self.pin_cell(None)
        else:
            return False
        return True

    def leave_hover(self):
        self._set_coord('')
        self._show_tip(None)
        if self._hovered is not None:
            self.hover_cell(None)

    # ----------------------------------------------------------- following the view
    def zoom(self):
        """Screen pixels per scene unit."""
        return abs(self.view.transform().m11()) or 1.0

    def _view_changed(self):
        if self.dtm is not None and self._inv is not None:
            self._settle.start()
            self.viewMoved.emit()

    def _view_settled(self):
        if self.dtm is None or self._inv is None:
            return
        self.terrain.look(self.view.mapToScene(self.view.viewport().rect()).boundingRect(),
                          self.zoom() * self.devicePixelRatioF())
        self._label_cells()

    # ------------------------------------------- loaded route: pass selection
    def show_route_passes(self, passes):
        """Draw a loaded route as individually SELECTABLE passes and enter selection
        mode. `passes` = list of (pass_id, [(lon, lat), ...]). Passes start unselected
        (dim); clicking one on the map toggles it. Requires a rendered map (focus first)."""
        self.clear_route_passes()
        if self._inv is None:
            return
        for pid, pts in passes:
            sp = [self._scene(lon, lat) for lon, lat in pts]
            if len(sp) < 2:
                continue
            path = QPainterPath(sp[0])
            for p in sp[1:]:
                path.lineTo(p)
            item = QGraphicsPathItem(path); item.setZValue(10)
            self.scene.addItem(item)
            segs = [(sp[i].x(), sp[i].y(), sp[i + 1].x(), sp[i + 1].y())
                    for i in range(len(sp) - 1)]
            self._route_passes[pid] = {'item': item, 'segs': segs, 'selected': False}
            self._style_pass(pid)
        self.selecting_passes = True
        self.btn_confirm.setVisible(True)
        self.btn_confirm.setEnabled(False)
        self.btn_all.setVisible(True)
        self.btn_all.setEnabled(bool(self._route_passes))
        self._sync_all_button()
        self._sync_cursor()
        self.passSelectionChanged.emit(0)

    def _style_pass(self, pid):
        d = self._route_passes[pid]
        pen = QPen(QColor('#3fb950' if d['selected'] else '#8c959f'),
                   3 if d['selected'] else 2)
        pen.setCosmetic(True)
        d['item'].setPen(pen)

    def toggle_pass_at(self, sp):
        """Toggle the pass nearest the click point (within a few screen pixels)."""
        if not self._route_passes:
            return
        tol = 8.0 / self.zoom()
        best_pid, best_d = None, tol
        for pid, d in self._route_passes.items():
            for ax, ay, bx, by in d['segs']:
                dist = _point_seg_dist(sp.x(), sp.y(), ax, ay, bx, by)
                if dist <= best_d:
                    best_d, best_pid = dist, pid
        if best_pid is None:
            return
        d = self._route_passes[best_pid]
        d['selected'] = not d['selected']
        self._style_pass(best_pid)
        n = len(self.selected_pass_ids())
        self.btn_confirm.setEnabled(n > 0)
        self._sync_all_button()
        self.passSelectionChanged.emit(n)

    def _toggle_select_all(self):
        """Select every pass at once — or clear all when they're already all selected —
        so the operator isn't forced to click each pass of a loaded route by hand."""
        if not self._route_passes:
            return
        want = not all(d['selected'] for d in self._route_passes.values())
        for pid, d in self._route_passes.items():
            d['selected'] = want
            self._style_pass(pid)
        n = len(self.selected_pass_ids())
        self.btn_confirm.setEnabled(n > 0)
        self._sync_all_button()
        self.passSelectionChanged.emit(n)

    def _sync_all_button(self):
        """Label the toggle for the action it will perform next."""
        all_sel = bool(self._route_passes) and all(
            d['selected'] for d in self._route_passes.values())
        self.btn_all.setText('☐\nNone' if all_sel else '☑\nAll lines')

    def selected_pass_ids(self):
        return [pid for pid, d in self._route_passes.items() if d['selected']]

    def clear_route_passes(self):
        for d in self._route_passes.values():
            self.scene.removeItem(d['item'])
        self._route_passes = {}
        self.selecting_passes = False
        self.btn_confirm.setVisible(False); self.btn_confirm.setEnabled(False)
        self.btn_all.setVisible(False); self.btn_all.setEnabled(False)
        self._sync_cursor()

    def _set_coord(self, text):
        """Show `text` in the bottom-left map overlay ('' hides it)."""
        self.lbl_coord.setText(text)
        if not text:
            self.lbl_coord.hide(); return
        self.lbl_coord.adjustSize()
        self.lbl_coord.move(8, self.view.height() - self.lbl_coord.height() - 8)
        self.lbl_coord.show()

    def eventFilter(self, obj, e):
        if e.type() in (QEvent.Resize, QEvent.LayoutRequest) and obj in (self.rail, self.rail.widget()):
            self._fit_rail()
        return super().eventFilter(obj, e)

    def _fit_rail(self):
        """Buttons with their symbol, or just their name when they do not all fit."""
        if self._rail_busy:
            return
        shown = [b for b, _, _ in self._rail if not b.isHidden()]
        fm = self.btn_fit.fontMetrics()
        pad = self.btn_fit.sizeHint().height() - fm.lineSpacing() * (1 if self._rail_short else 2)
        need = 12 + sum(pad + 2 * fm.lineSpacing() + 4 for _ in shown)
        short = need > self.rail.height()
        if short == self._rail_short:
            return
        self._rail_busy = True
        try:
            self._rail_short = short
            for b, full, name in self._rail:
                b.setText(name if short else full)
        finally:
            self._rail_busy = False

    def set_dtm(self, dtm, dtm_path=None, focus_polygon=None):
        """Show a DTM: the whole of it, or zoomed to `focus_polygon` (shapely, DTM's CRS), which
        is drawn first while the rest of a very large file is still being read."""
        if dtm is not self.dtm:
            self._points = []                        # different terrain: old points don't apply
        self.leave_tools()
        self.scene.clear()
        self._forget_items()
        self.dtm = dtm
        self._disp_transform, self._disp_stride, self._shape = dtm.overview_grid()
        self._inv = ~self._disp_transform
        h, w = self._shape
        self.scene.setSceneRect(QRectF(0, 0, w, h))
        self.view.setSceneRect(QRectF(-w, -h, 3 * w, 3 * h))      # room to move past the edges
        first = None
        if focus_polygon is not None:
            first = self._native_box(focus_polygon.bounds)
        self.terrain.start(dtm, self._pixel_m() / self._disp_stride, first)
        self.btn_point.setEnabled(True)
        self._draw_points()                          # dropped points survive re-renders
        if focus_polygon is not None:
            self.zoom_to(focus_polygon.exterior.coords)
        else:
            self._fit()

    def _native_box(self, bounds, margin=0.3):
        """Native pixels (c0, r0, c1, r1) covering these bounds with a margin, or None."""
        x0, y0, x1, y1 = bounds
        m = margin * max(x1 - x0, y1 - y0)
        inv = ~self.dtm.transform
        cs, rs = zip(*(inv * q for q in ((x0 - m, y0 - m), (x1 + m, y1 + m), (x0 - m, y1 + m), (x1 + m, y0 - m))))
        c0, r0 = max(0, int(min(cs))), max(0, int(min(rs)))
        c1, r1 = min(self.dtm.width, math.ceil(max(cs))), min(self.dtm.height, math.ceil(max(rs)))
        return (c0, r0, c1, r1) if c1 > c0 and r1 > r0 else None

    def _fit(self):
        if self.dtm is not None:
            self.view.show_rect(self.scene.sceneRect())

    def zoom_to_polygon(self):
        if self._poly:
            self.zoom_to(self._poly)

    def closeEvent(self, e):
        self.terrain.close()
        super().closeEvent(e)

    # ----------------------------------------------------------- coords
    def _world(self, sp):
        x, y = self._disp_transform * (sp.x(), sp.y())
        return x, y

    def _scene(self, lon, lat):
        c, r = self._inv * (lon, lat)
        return QPointF(c, r)

    def on_hover(self, sp):
        if self.dtm is None:
            return
        lon, lat = self._world(sp)
        z = self.dtm.elevation_at(lon, lat)
        ztxt = f'{z:.0f} m' if z == z else '000 m'      # NaN check
        try:
            from .geo import fmt_utm
        except ImportError:                              # standalone import fallback
            from geo import fmt_utm
        crs = self.dtm.src.crs if self.dtm is not None else None
        self._set_coord(f'{fmt_utm(crs, lon, lat)}   ·   {ztxt}')
        if self.drawing_pass:
            self._update_pass_preview(sp)
        elif self.drawing and self._verts:
            self._update_draw_line(sp)
        tip = self.hover_tip_text(sp)
        if tip or not self.drawing_pass:             # (pass drawing keeps its own preview)
            self._show_tip(tip)

    def hover_tip_text(self, sp):
        """Tooltip text for scene position `sp`: a dropped point's coordinate, else the
        altitude of a pass line under the cursor, else None."""
        k = self.point_index_at(sp)
        if k is not None:                            # hovering a dropped point: its coordinate
            return self._point_text(*self._points[k]) + '\nright-click to delete'
        if self.drawing_pass or self.drawing or not (self._pass_segs or self._scan_segs):
            return None
        # hover tolerance: a few screen pixels expressed in scene units
        tol = 6.0 / self.zoom()
        if self._scan_segs:
            tip = self._scan_tip(sp, tol)
            i = None if tip else self.cell_under(sp)
            return tip or self.hover_cell(i) if self.cells is not None else tip
        best_z, best_d = None, tol
        for ax, ay, bx, by, z in self._pass_segs:
            d = _point_seg_dist(sp.x(), sp.y(), ax, ay, bx, by)
            if d <= best_d:
                best_d, best_z = d, z
        return f'Pass altitude: {best_z:.0f} m' if best_z is not None else None

    def _scan_at(self, sp, tol):
        """Index into _scan_segs of the piece of flight under sp, or None."""
        if not self._scan_segs:
            return None
        ax, ay, bx, by = self._scan_xy.T
        dx, dy = bx - ax, by - ay
        n = np.maximum(dx * dx + dy * dy, 1e-12)
        t = np.clip(((sp.x() - ax) * dx + (sp.y() - ay) * dy) / n, 0, 1)
        d = np.hypot(sp.x() - ax - t * dx, sp.y() - ay - t * dy)
        k = int(np.argmin(d))
        return k if d[k] <= tol else None

    def _scan_tip(self, sp, tol):
        """Scan, line, speed and altitude of the Paper C line under the cursor, or None."""
        k = self._scan_at(sp, tol)
        if k is None:
            return None
        if self._hovered is not None:
            self.hover_cell(None)
        ax, ay, bx, by, za, zb, name = self._scan_segs[k]
        n = (bx - ax) ** 2 + (by - ay) ** 2
        t = ((sp.x() - ax) * (bx - ax) + (sp.y() - ay) * (by - ay)) / n if n else 0.0
        return f'{name}\nAltitude: {za + (zb - za) * min(1.0, max(0.0, t)):.0f} m'

    def _show_tip(self, text):
        """Show `text` at the cursor for _TIP_MS (moving off hides it), or hide."""
        if text:
            QToolTip.showText(QCursor.pos(), text, self.view.viewport(), QRect(), _TIP_MS)
        else:
            QToolTip.hideText()

    # ----------------------------------------------------------- drawing
    def _polygon_tool(self, on):
        """The Polygon button: change the polygon there is, or draw one when there is none."""
        if on:
            self._leave_others('draw')
        if self.drawing and not on:
            self._toggle_draw(False)
        if on and not self._poly:
            self._toggle_draw(True)
        else:
            self.edit_polygon(on)
        self.btn_new.setVisible(self.btn_draw.isChecked() and bool(self._poly))
        self._sync_cursor()

    def _leave_others(self, keep):
        """Tools are exclusive: switch the others off."""
        for name, on, button, off in (
                ('draw', self.drawing or self.poly_editing, self.btn_draw, self._polygon_tool),
                ('edit', self.editing, self.btn_edit, self._toggle_edit),
                ('point', self.adding_point, self.btn_point, self._toggle_point)):
            if on and name != keep:
                button.setChecked(False); off(False)

    def _toggle_draw(self, on):
        """Start or stop drawing a new polygon. The current one stays until the new is finished."""
        if on:
            self._leave_others('draw')
            self.edit_polygon(False)
            self.btn_draw.setChecked(True)
        self._drop_vertices()
        self.drawing = on
        if self._aoi_item is not None:
            self._aoi_item.setOpacity(0.35 if on else 1.0)
        self._sync_cursor()

    # ----------------------------------------------------------- manual passes
    def _toggle_pass(self, on):
        """The Add Pass sub-tool of Edit Route mode: free two-click pass drawing. Keeps
        edit mode on (they coexist); resets any half-drawn pass."""
        self.drawing_pass = on
        self._pass_anchor = None                 # drop any pending start point
        if not on:
            self._clear_pass_temp()
        self._sync_cursor()

    def add_pass_vertex(self, sp):
        """Free two-click draw: 1st click = the pass START, 2nd click = the pass END.
        Emits ((lon,lat) start, (lon,lat) end). Stays on for drawing more passes."""
        if self._pass_anchor is None:
            self._pass_anchor = sp               # start; the preview rubber-bands to the cursor
            return
        p0 = self._world(self._pass_anchor)
        p1 = self._world(sp)
        self._pass_anchor = None
        self._clear_pass_temp()
        self.passDrawn.emit((p0, p1))

    def _update_pass_preview(self, sp):
        if self._pass_anchor is None:
            return
        path = QPainterPath(self._pass_anchor); path.lineTo(sp)
        if self._pass_preview is None:
            self._pass_preview = QGraphicsPathItem()
            pen = QPen(QColor('#3fb950'), 2); pen.setCosmetic(True); pen.setStyle(Qt.DashLine)
            self._pass_preview.setPen(pen)
            self.scene.addItem(self._pass_preview)
        self._pass_preview.setPath(path)

    def _clear_pass_temp(self):
        if self._pass_preview is not None:
            self.scene.removeItem(self._pass_preview); self._pass_preview = None

    # ----------------------------------------------------------- points
    def _toggle_point(self, on):
        """'Add point' tool: left-click drops a labelled marker at that coordinate,
        right-click on a marker removes it. Exclusive with polygon drawing and Edit Route;
        stays on for more points."""
        if on:
            self._leave_others('point')
        self.adding_point = on
        self._sync_cursor()

    def add_point(self, sp):
        """Drop a point at scene position `sp` (stored as world lon/lat)."""
        if self.dtm is None or self._disp_transform is None:
            return
        self._points.append(self._world(sp))
        self._draw_points()

    def point_index_at(self, sp):
        """Index of the dropped point under scene position `sp` (within a few screen
        pixels), or None."""
        if not self._points or self._inv is None:
            return None
        tol = 10.0 / self.zoom()
        best, best_d = None, tol
        for k, (lon, lat) in enumerate(self._points):
            q = self._scene(lon, lat)
            dd = math.hypot(q.x() - sp.x(), q.y() - sp.y())
            if dd <= best_d:
                best, best_d = k, dd
        return best

    def delete_point(self, k):
        if 0 <= k < len(self._points):
            del self._points[k]
            QToolTip.hideText()
            self._draw_points()

    def _point_menu(self, k):
        """Context menu for point `k`: delete it, or delete every point."""
        menu = QMenu(self.view)
        menu.addAction(f'Delete point  ({self._point_text(*self._points[k])})',
                       lambda: self.delete_point(k))
        if len(self._points) > 1:
            menu.addAction(f'Delete all points ({len(self._points)})', self.clear_points)
        return menu

    def show_point_menu(self, k, global_pos):
        self._point_menu(k).exec(global_pos)

    def clear_points(self):
        self._points = []
        QToolTip.hideText()
        self._draw_points()

    def _point_text(self, lon, lat):
        """'E … N … · z m' — the point's UTM coordinate and ground height."""
        try:
            from .geo import fmt_utm
        except ImportError:                          # standalone import fallback
            from geo import fmt_utm
        z = self.dtm.elevation_at(lon, lat) if self.dtm is not None else float('nan')
        return fmt_utm(self.dtm.src.crs, lon, lat) + (f'  ·  {z:.0f} m' if z == z else '')

    def points(self):
        """The dropped points as [(lon, lat)] in the DTM's CRS."""
        return list(self._points)

    def _draw_points(self):
        """(Re)draw every dropped point as a dot of fixed screen size, above the route and
        overlays. Its coordinate shows on hover (see on_hover), not as a permanent label."""
        if self._points_group is not None:
            self.scene.removeItem(self._points_group); self._points_group = None
        if self.dtm is None or self._inv is None or not self._points:
            return
        grp = QGraphicsItemGroup(); grp.setZValue(40); self.scene.addItem(grp)
        for lon, lat in self._points:
            dot = QGraphicsEllipseItem(-5, -5, 10, 10)
            dot.setBrush(QBrush(QColor('#ff5c8a'))); dot.setPen(QPen(Qt.white, 1.5))
            dot.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
            dot.setPos(self._scene(lon, lat)); grp.addToGroup(dot)
        self._points_group = grp

    # ----------------------------------------------------------- edit route
    def _toggle_edit(self, on):
        """Enter/leave Edit Route mode. Add Pass and Delete are sub-tools of this mode,
        shown only while it's on; polygon-drawing is exclusive with it."""
        if on:
            self._leave_others('edit')
        self.editing = on
        self.btn_del.setVisible(on)
        self.btn_pass.setVisible(on); self.btn_pass.setEnabled(on)
        if on:
            self.view.setFocus()                 # so the Delete key reaches keyPressEvent
            self._build_edit_overlay()
            self._build_curves()
        else:
            if self.btn_pass.isChecked():        # leaving edit closes the Add Pass sub-tool
                self.btn_pass.setChecked(False); self._toggle_pass(False)
            self._edit_drag = None; self._edit_split = None
            self._clear_edit_overlay()
            self._clear_curves()
        self.btn_del.setEnabled(on and (bool(self._selected_edit_pids()) or self._curve_sel is not None))
        self._sync_cursor()

    def set_editable_route(self, route):
        """Hand Edit Route mode the current survey passes (endpoint waypoints); rebuilds
        the overlay in place when edit mode is on. Call after any route change."""
        self._edit_route = list(route or [])
        if self.editing:
            self._build_edit_overlay()
            self.btn_del.setEnabled(bool(self._selected_edit_pids()))

    def _edit_pass_coords(self):
        """{pass_id: [(lon,lat) start, (lon,lat) end]} from the editable route, using the
        two endpoints of each pass (skips NaN-altitude / single-point passes)."""
        groups = {}
        for w in self._edit_route:
            if isinstance(w.get('z'), float) and math.isnan(w['z']):
                continue
            pid = w.get('pass_id')
            if pid is None:
                continue
            groups.setdefault(pid, []).append((w['x'], w['y']))
        return {pid: [p[0], p[-1]] for pid, p in groups.items() if len(p) >= 2}

    def _clear_edit_overlay(self):
        if self._edit_group is not None:
            self.scene.removeItem(self._edit_group); self._edit_group = None
        self._edit_passes = {}

    def _build_edit_overlay(self):
        """Draw each editable pass as a thick clickable line with two round endpoint
        handles, preserving the current selection across rebuilds."""
        prev = set(self._selected_edit_pids())
        self._clear_edit_overlay()
        if self.dtm is None or self._inv is None:
            return
        grp = QGraphicsItemGroup(); grp.setZValue(25); self.scene.addItem(grp)
        for pid, coords in self._edit_pass_coords().items():
            pa = self._scene(*coords[0]); pb = self._scene(*coords[1])
            path = QPainterPath(pa); path.lineTo(pb)
            item = QGraphicsPathItem(path); grp.addToGroup(item)
            handles = []
            for _ in (0, 1):
                h = QGraphicsEllipseItem(-5, -5, 10, 10)
                h.setPen(QPen(Qt.black, 1.0))
                h.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
                grp.addToGroup(h); handles.append(h)
            self._edit_passes[pid] = {
                'item': item, 'handles': handles,
                'seg': (pa.x(), pa.y(), pb.x(), pb.y()),
                'coords': [coords[0], coords[1]], 'selected': pid in prev}
            self._place_handles(pid); self._style_edit_pass(pid)
        self._edit_group = grp

    def _place_handles(self, pid):
        d = self._edit_passes[pid]
        ax, ay, bx, by = d['seg']
        d['handles'][0].setPos(ax, ay); d['handles'][1].setPos(bx, by)

    def _style_edit_pass(self, pid):
        d = self._edit_passes[pid]
        hexc = '#ffd400' if d['selected'] else '#3fb950'
        pen = QPen(QColor(hexc), 4 if d['selected'] else 3)
        pen.setCosmetic(True); pen.setCapStyle(Qt.RoundCap)
        d['item'].setPen(pen)
        for h in d['handles']:
            h.setBrush(QBrush(QColor(hexc)))

    def _selected_edit_pids(self):
        return [pid for pid, d in self._edit_passes.items() if d['selected']]

    def _select_only(self, pid):
        self._select_pids({pid})

    def _select_pids(self, pids):
        for p, d in self._edit_passes.items():
            d['selected'] = (p in pids); self._style_edit_pass(p)
        self.btn_del.setEnabled(bool(pids))

    def _joint_at(self, hx, hy, tol):
        """Every (pass_id, endpoint_idx) whose handle sits on the scene point (hx, hy)
        within `tol` — i.e. the passes meeting at that joint."""
        group = []
        for pid, d in self._edit_passes.items():
            ax, ay, bx, by = d['seg']
            for idx, (gx, gy) in enumerate(((ax, ay), (bx, by))):
                if math.hypot(gx - hx, gy - hy) <= tol:
                    group.append((pid, idx))
        return group

    def edit_press(self, sp):
        """Left-click in edit mode: grab an endpoint handle to drag — together with any
        other pass endpoints sharing that point, so a joint moves as one — else select
        the nearest pass; dragging its body then bends it at a new joint. Returns True
        when the click was consumed."""
        if self._curve_src:
            return self._curve_press(sp)
        scale = abs(self.view.transform().m11()) or 1.0
        htol = 9.0 / scale
        for pid, d in self._edit_passes.items():
            ax, ay, bx, by = d['seg']
            for idx, (hx, hy) in enumerate(((ax, ay), (bx, by))):
                if math.hypot(sp.x() - hx, sp.y() - hy) <= htol:
                    self._edit_drag = self._joint_at(hx, hy, htol)   # the whole joint
                    self._edit_drag_start = QPointF(sp)              # for the dead-zone test
                    self._select_pids({p for p, _ in self._edit_drag})
                    return True
        tol = 8.0 / scale
        best_pid, best_d = None, tol
        for pid, d in self._edit_passes.items():
            ax, ay, bx, by = d['seg']
            dist = _point_seg_dist(sp.x(), sp.y(), ax, ay, bx, by)
            if dist <= best_d:
                best_d, best_pid = dist, pid
        if best_pid is None:
            return False
        self._select_only(best_pid)
        # Arm a split: dragging the line's body puts a new joint under the cursor and
        # bends the line there (two lines sharing the joint); a press with no drag stays
        # a plain selection click.
        self._edit_split = {'pid': best_pid, 'start': QPointF(sp),
                            'seg0': self._edit_passes[best_pid]['seg'], 'handle': None}
        return True

    def edit_dragging(self):
        """True while an edit-mode drag is in progress (a joint, or bending a line)."""
        return self._edit_drag is not None or self._edit_split is not None or self._curve_drag is not None

    def _set_edit_seg(self, pid, seg):
        d = self._edit_passes[pid]
        d['seg'] = tuple(seg)
        path = QPainterPath(QPointF(seg[0], seg[1])); path.lineTo(QPointF(seg[2], seg[3]))
        d['item'].setPath(path); self._place_handles(pid)

    def edit_drag_move(self, sp):
        if self._curve_drag is not None:
            self._curve_drag_move(sp); return
        sp_ = self._edit_split
        if sp_ is not None:                         # bending: start → cursor → end
            d = self._edit_passes.get(sp_['pid'])
            if d is None:
                return
            ax, ay, bx, by = sp_['seg0']
            path = QPainterPath(QPointF(ax, ay))
            path.lineTo(sp); path.lineTo(QPointF(bx, by))
            d['item'].setPath(path)
            if sp_['handle'] is None:               # the new joint's handle
                h = QGraphicsEllipseItem(-5, -5, 10, 10)
                h.setPen(QPen(Qt.black, 1.0)); h.setBrush(QBrush(QColor('#ffd400')))
                h.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
                h.setZValue(26); self.scene.addItem(h); sp_['handle'] = h
            sp_['handle'].setPos(sp)
            self.view.viewport().setCursor(Qt.ClosedHandCursor)
            return
        for pid, idx in (self._edit_drag or []):     # move every endpoint at the joint
            d = self._edit_passes.get(pid)
            if d is None:
                continue
            seg = list(d['seg'])
            seg[2 * idx], seg[2 * idx + 1] = sp.x(), sp.y()
            d['seg'] = tuple(seg)
            path = QPainterPath(QPointF(seg[0], seg[1])); path.lineTo(QPointF(seg[2], seg[3]))
            d['item'].setPath(path); self._place_handles(pid)

    def edit_drag_release(self, sp):
        if self._curve_drag is not None:
            self._curve_drag_release(sp); return
        sp_ = self._edit_split
        if sp_ is not None:
            self._edit_split = None
            self._sync_cursor()
            if sp_['handle'] is not None:
                self.scene.removeItem(sp_['handle'])
            scale = abs(self.view.transform().m11()) or 1.0
            moved_px = math.hypot(sp.x() - sp_['start'].x(),
                                  sp.y() - sp_['start'].y()) * scale
            d = self._edit_passes.get(sp_['pid'])
            if d is None:
                return
            if moved_px < _EDIT_DRAG_MIN_PX:        # just a click: keep the line straight
                self._set_edit_seg(sp_['pid'], sp_['seg0'])
                return
            a, b = d['coords']                       # the line's ends stay put (lon, lat)
            self.passEditSplit.emit((sp_['pid'], a, self._world(sp), b))
            return
        group = self._edit_drag or []
        start = self._edit_drag_start
        self._edit_drag = None
        self._edit_drag_start = None
        if not group:
            return
        # Dead zone: a drag shorter than _EDIT_DRAG_MIN_PX on screen is a click, not a
        # move — snap the handles back to where they were and don't re-estimate.
        scale = abs(self.view.transform().m11()) or 1.0
        if start is not None and \
                math.hypot(sp.x() - start.x(), sp.y() - start.y()) * scale < _EDIT_DRAG_MIN_PX:
            self.set_editable_route(self._edit_route)
            return
        updates = []
        for pid, idx in group:
            d = self._edit_passes.get(pid)
            if d is None:
                continue
            moved = self._world(QPointF(d['seg'][2 * idx], d['seg'][2 * idx + 1]))
            other = d['coords'][1 - idx]             # this pass's untouched endpoint (lon,lat)
            p0, p1 = (moved, other) if idx == 0 else (other, moved)
            updates.append((pid, p0, p1))
        if updates:
            self.passEditGeom.emit(updates)

    def _delete_selected_edit(self):
        if self._curve_src:
            if self._curve_sel is not None:
                self.curveDelete.emit(self._curve_sel)
            return
        pids = self._selected_edit_pids()
        if pids:
            self.passEditDelete.emit(list(pids))

    def add_vertex(self, sp):
        if self._verts and math.hypot(sp.x() - self._verts[-1].x(), sp.y() - self._verts[-1].y()) * self.zoom() < 3:
            return                                   # the second click of a double-click
        self._verts.append(sp)
        dot = QGraphicsEllipseItem(-4, -4, 8, 8)
        dot.setPos(sp); dot.setBrush(QBrush(QColor('#ff3333')))
        dot.setPen(QPen(Qt.white, 1))
        dot.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        dot.setZValue(30)
        self.scene.addItem(dot); self._draw_items.append(dot)
        self._update_draw_line(None)

    def drop_vertex(self):
        """Take back the last corner."""
        if self._verts:
            self._verts.pop()
            self.scene.removeItem(self._draw_items.pop())
            self._update_draw_line(None)

    def _update_draw_line(self, sp):
        """The outline so far, and on to the cursor at sp."""
        if self._draw_line is None:
            self._draw_line = QGraphicsPathItem()
            pen = QPen(QColor('#ff3333'), 2); pen.setCosmetic(True)
            self._draw_line.setPen(pen); self._draw_line.setZValue(29)
            self.scene.addItem(self._draw_line)
        path = QPainterPath()
        if self._verts:
            path.moveTo(self._verts[0])
            for q in self._verts[1:] + ([sp] if sp is not None else []):
                path.lineTo(q)
        self._draw_line.setPath(path)

    def _drop_vertices(self):
        for it in self._draw_items + ([self._draw_line] if self._draw_line is not None else []):
            self.scene.removeItem(it)
        self._draw_items, self._verts, self._draw_line = [], [], None

    def finish_draw(self):
        """Close the polygon being drawn; it replaces the one there was."""
        if len(self._verts) < 3:
            self.message.emit('A polygon needs at least three corners.')
            return
        before, self._poly = self._poly, [self._world(q) for q in self._verts]
        ok, ring = self._polygon_ok(), self._poly
        self._poly = before
        if not ok:
            self.message.emit('The outline crosses itself: remove corners with Backspace, or start again with Esc.')
            return
        self._toggle_draw(False)
        self.btn_draw.setChecked(False)
        self.btn_new.setVisible(False)
        self.set_aoi_polygon(ring)
        self.polygonDrawn.emit({'type': 'Polygon', 'coordinates': [[list(c) for c in ring + ring[:1]]]})

    def clear_aoi(self):
        """Remove the polygon."""
        self._drop_vertices()
        self._drop_marks()
        if self._aoi_item is not None:
            self.scene.removeItem(self._aoi_item); self._aoi_item = None
        self._poly, self._poly_sel, self._poly_drag = [], None, None

    def set_other_polygons(self, polys):
        """Faint dashed outlines, each with its name, of the OTHER polygons from a
        multi-polygon file, as far as they lie on the DTM - so you can see where they are
        while working on one. `polys` = [(name, [(x, y), …]), …] in the DTM's CRS; [] clears."""
        if self._other_aoi_item is not None:
            self.scene.removeItem(self._other_aoi_item); self._other_aoi_item = None
        if self.dtm is None or self._inv is None or not polys:
            return
        from shapely.geometry import Polygon as _Poly, box as _box
        r = self.scene.sceneRect()
        (x0, y0), (x1, y1) = self._world(r.topLeft()), self._world(r.bottomRight())
        view = _box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        grp = QGraphicsItemGroup(); grp.setZValue(4)    # under the route and the AOI
        pen = QPen(QColor('#d0d4da'), 1.5); pen.setCosmetic(True); pen.setStyle(Qt.DashLine)
        for name, coords in polys:
            poly = _Poly(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.intersects(view):
                continue                                 # out of view: don't draw it
            edge = poly.boundary.intersection(view)      # its real outline, inside the view
            path = QPainterPath()
            for ln in getattr(edge, 'geoms', [edge]):
                if ln.is_empty or ln.geom_type not in ('LineString', 'LinearRing'):
                    continue
                pts = [self._scene(x, y) for x, y in ln.coords]
                path.moveTo(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
            item = QGraphicsPathItem(path); item.setPen(pen)
            grp.addToGroup(item)
            # name inside the visible part: white on a dark box, fixed screen size
            inside = poly.intersection(view)
            if inside.is_empty or inside.area <= 0:
                continue
            c = inside.representative_point()
            box = QGraphicsRectItem()
            box.setBrush(QBrush(QColor(0, 0, 0, 150))); box.setPen(QPen(Qt.NoPen))
            box.setFlag(QGraphicsRectItem.ItemIgnoresTransformations)
            lbl = QGraphicsSimpleTextItem(name, box)
            lbl.setBrush(QBrush(QColor('#e6e8eb')))
            rr = lbl.boundingRect()
            box.setRect(rr.adjusted(-4, -2, 4, 2))
            box.setPos(self._scene(c.x, c.y))
            box.setTransform(box.transform().translate(-rr.width() / 2, -rr.height() / 2))
            grp.addToGroup(box)
        self.scene.addItem(grp)
        self._other_aoi_item = grp

    def clear(self):
        """Full reset to the empty state (used when the DTM is cleared)."""
        self.leave_tools()
        self.set_cells(None)
        self.scene.clear()
        self._forget_items()
        self._points = []
        self.dtm = None
        for b in (self.btn_point, self.btn_pass, self.btn_edit, self.btn_focus, self.btn_all, self.btn_confirm):
            b.setEnabled(False)
        for b in (self.btn_all, self.btn_confirm):
            b.setVisible(False)
        self.show_colour_box(False)
        self._set_coord('')

    # ----------------------------------------------------------- overlays
    def show_plan(self, route_wps, density_cells, density_color='#ff9900',
                  density_radius_m=3.0, max_density_pts=20000,
                  cells_by_reason=None, connect_passes=True):
        if self.dtm is None:
            return
        # clear previous overlays
        self._clear_scans()
        if self._route_group is not None:
            self.scene.removeItem(self._route_group); self._route_group = None
        if self._density_item is not None:
            self.scene.removeItem(self._density_item); self._density_item = None

        # ── under-density: overlay image of ground-sized dots (scales w/ zoom) ──
        # Prefer the cause-coloured breakdown when the estimate provides it; fall
        # back to a single colour for older results / callers.
        if cells_by_reason:
            # thin cells are drawn as a density gradient (see _paint_cell_layers), the
            # rest as their flat cause colour.
            layers = [(cells_by_reason.get(k, []), hexc, alpha)
                      for k, (hexc, alpha) in FAILURE_REASON_STYLE.items() if k != 'thin']
            self._density_item = self._paint_cell_layers(
                layers, cells_by_reason.get('thin', []), density_radius_m, max_density_pts)
        elif density_cells:
            self._density_item = self._paint_cells(
                density_cells, density_color, 90, density_radius_m, max_density_pts)

        # ── route: altitude-coloured cosmetic polylines + start/end markers ──
        wps = [w for w in (route_wps or [])
               if not (isinstance(w['z'], float) and math.isnan(w['z']))]
        self._pass_segs = []
        if len(wps) >= 2:
            grp = QGraphicsItemGroup(); self.scene.addItem(grp)
            zs = [w['z'] for w in wps]; zmin, zmax = min(zs), max(zs)
            cmap = plt.get_cmap('cool')
            for a, b in zip(wps, wps[1:]):
                same_pass = (a.get('pass_id') is not None
                             and a.get('pass_id') == b.get('pass_id'))
                if not same_pass and not connect_passes:
                    continue                 # independent passes — don't draw a connector
                t = (a['z'] - zmin) / max(zmax - zmin, 1e-9)
                pa = self._scene(a['x'], a['y']); pb = self._scene(b['x'], b['y'])
                seg = QPainterPath(pa); seg.lineTo(pb)
                item = QGraphicsPathItem(seg)
                pen = QPen(QColor(mcolors.to_hex(cmap(t))), 2); pen.setCosmetic(True)
                item.setPen(pen); grp.addToGroup(item)
                # remember the pass lines (both ends same pass_id) for hover readout;
                # skip the inter-pass connector legs.
                if same_pass:
                    self._pass_segs.append((pa.x(), pa.y(), pb.x(), pb.y(), a['z']))
            self._marker(grp, self._scene(wps[0]['x'], wps[0]['y']), '#1a7f37')
            self._marker(grp, self._scene(wps[-1]['x'], wps[-1]['y']), '#cf222e')
            self._route_group = grp

    def _clear_scans(self):
        if self._scan_group is not None:
            self.scene.removeItem(self._scan_group); self._scan_group = None
        self._scan_segs = []; self._scan_keys = []
        self.show_drone(None)

    def show_scans(self, scans):
        """Draw a Paper C plan: every scan (one flight) in its own colour, its lines solid
        and its turns thin and dashed, with the scan's number where it starts. `scans` =
        PaperCPlan.scans."""
        self.clear_overlays()
        if self.dtm is None or self._inv is None or not scans:
            return
        grp = QGraphicsItemGroup(); grp.setZValue(6)
        labels = []
        for i, s in enumerate(scans):
            for j, q in enumerate(s['pieces']):
                pts = [self._scene(x, y) for x, y, _ in q['pts']]
                path = QPainterPath(pts[0])
                for b in pts[1:]:
                    path.lineTo(b)
                line = q['kind'] == 'line'
                # a dark edge keeps every colour readable on light and dark terrain
                for color, width in ((QColor(16, 18, 20, 190), 5.5 if line else 3.0),
                                     (QColor(s['color']), 3.0 if line else 1.5)):
                    item = QGraphicsPathItem(path)
                    pen = QPen(color, width); pen.setCosmetic(True)
                    pen.setJoinStyle(Qt.RoundJoin); pen.setCapStyle(Qt.FlatCap)
                    if not line:
                        pen.setStyle(Qt.DashLine if color.alpha() == 255 else Qt.SolidLine)
                    item.setPen(pen); grp.addToGroup(item)
                self._scan_segs += [
                    (a.x(), a.y(), b.x(), b.y(), pa[2], pb[2], q['text'])
                    for a, b, pa, pb in zip(pts, pts[1:], q['pts'], q['pts'][1:])]
                # a click on a turn means the line before it
                self._scan_keys += [('line', i, j if line else max(j - 1, 0))] * (len(pts) - 1)
            x, y, _ = s['pieces'][0]['pts'][0]
            labels.append((self._scene(x, y), s))
        for sp, s in labels:                             # above every line
            self._scan_label(grp, sp, str(s['index']), s['color'])
        self._scan_xy = np.array([q[:4] for q in self._scan_segs], float)
        self.scene.addItem(grp)
        self._scan_group = grp

    def pick_home(self, on):
        """Home tool: while on, the next click on the map emits homePicked."""
        self.picking_home = on
        self.btn_home_tool.setChecked(on)
        self._sync_cursor()

    def show_drone(self, xy, text=''):
        """Mark where the drone is while a flight is played, (x, y) in the DTM's CRS; None = hide."""
        if xy is None or self._inv is None:
            if self._drone is not None:
                self.scene.removeItem(self._drone)
            self._drone = None
            return
        if self._drone is None:
            self._drone = QGraphicsEllipseItem(-7, -7, 14, 14)
            self._drone.setBrush(QBrush(QColor('#ffd400'))); self._drone.setPen(QPen(QColor('#16181b'), 2))
            self._drone.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
            self._drone.setZValue(35)
            box = QGraphicsRectItem(self._drone); box.setPos(12, -26)
            box.setBrush(QBrush(QColor(22, 24, 27, 215))); box.setPen(QPen(Qt.NoPen))
            lbl = QGraphicsSimpleTextItem(box); lbl.setPos(6, 3); lbl.setBrush(QBrush(QColor('#e8eaed')))
            self._drone.box, self._drone.lbl = box, lbl
            self.scene.addItem(self._drone)
        self._drone.lbl.setText(text)
        self._drone.box.setRect(self._drone.lbl.boundingRect().adjusted(0, 0, 12, 6))
        self._drone.setPos(self._scene(*xy))

    def show_home(self, xy):
        """Mark the home point (lon, lat); None removes it."""
        if self._home_item is not None:
            self.scene.removeItem(self._home_item); self._home_item = None
        if xy is None or self._inv is None:
            return
        disc = QGraphicsEllipseItem(-9, -9, 18, 18)
        disc.setBrush(QBrush(QColor('#e8eaed'))); disc.setPen(QPen(QColor('#16181b'), 2))
        disc.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        t = QGraphicsSimpleTextItem('H', disc)
        f = t.font(); f.setPixelSize(12); f.setBold(True); t.setFont(f)
        r = t.boundingRect(); t.setPos(-r.center())
        disc.setPos(self._scene(*xy)); disc.setZValue(8)
        self.scene.addItem(disc)
        self._home_item = disc

    def _scan_label(self, grp, sp, text, hexcolor):
        """A scan's number in a dark disc ringed in its colour; same size at every zoom."""
        disc = QGraphicsEllipseItem(-10, -10, 20, 20)
        disc.setBrush(QBrush(QColor('#16181b'))); disc.setPen(QPen(QColor(hexcolor), 2.5))
        disc.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        num = QGraphicsSimpleTextItem(text, disc)
        f = num.font(); f.setPixelSize(11); f.setBold(True); num.setFont(f)
        num.setBrush(QBrush(QColor('#ffffff')))
        r = num.boundingRect(); num.setPos(-r.center())
        disc.setPos(sp); grp.addToGroup(disc)

    def _paint_cells(self, cells, color_hex, alpha, radius_m, max_pts=20000):
        """Paint cells (lon,lat) as ground-sized dots, returned as a scene item."""
        return self._paint_cell_layers([(cells, color_hex, alpha)], [], radius_m, max_pts)

    def _paint_cell_layers(self, layers, thin_cells, radius_m, max_pts=20000):
        """Paint the flat-colour cause layers plus the THIN cells as a density gradient
        onto ONE overlay image. `layers` = [(cells[(lon,lat)], color_hex, alpha), …];
        `thin_cells` = [(lon, lat, frac), …] with frac = density/target in [0,1] — drawn
        via a red→yellow heat map (0 = empty, target = yellow), so the operator sees HOW
        thin, not just that a cell is thin. Each set is down-sampled to keep it bounded.
        The image covers just the cells, finely enough for the dots to stay round."""
        def _sub(cells):
            if len(cells) <= max_pts:
                return cells
            step = len(cells) / max_pts
            return [cells[int(i * step)] for i in range(max_pts)]
        dots = []                                          # (scene point, colour)
        for cells, color_hex, alpha in layers:
            col = QColor(color_hex); col.setAlpha(alpha)
            dots += [(self._scene(lon, lat), col) for lon, lat in _sub(cells)]
        for lon, lat, frac in _sub(thin_cells):
            rr, gg, bb, _a = _THIN_CMAP(float(frac))       # 0→red, 1(target)→yellow
            dots.append((self._scene(lon, lat), QColor(int(rr * 255), int(gg * 255), int(bb * 255), 150)))
        if not dots:
            return None
        rad = max(radius_m / self._pixel_m(), 1e-6)
        xs, ys = [q.x() for q, _ in dots], [q.y() for q, _ in dots]
        x0, y0 = min(xs) - rad, min(ys) - rad
        w, h = max(xs) + rad - x0, max(ys) + rad - y0
        k = min(4 / rad, 3000 / max(w, h))                 # image pixels per scene unit
        ov = QImage(int(w * k) + 2, int(h * k) + 2, QImage.Format_RGBA8888); ov.fill(0)
        p = QPainter(ov); p.setPen(QPen(Qt.NoPen))
        for q, col in dots:
            p.setBrush(QBrush(col))
            p.drawEllipse(QPointF((q.x() - x0) * k, (q.y() - y0) * k), max(1.0, rad * k), max(1.0, rad * k))
        p.end()
        item = QGraphicsPixmapItem(QPixmap.fromImage(ov))
        item.setTransform(QTransform(1 / k, 0, 0, 1 / k, x0, y0))
        self.scene.addItem(item)
        return item

    def show_helios(self, cells, radius_m=3.0):
        """Paint HELIOS++ under-density cells (red), separate from the estimate."""
        if self._helios_item is not None:
            self.scene.removeItem(self._helios_item); self._helios_item = None
        if cells:
            self._helios_item = self._paint_cells(cells, '#e5484d', 130, radius_m)

    def highlight_pass(self, coords):
        """Bright-outline one pass on the map (from an elevation-profile click). `coords`
        is the pass's [(lon, lat), …]; pass [] or None to clear. Replaces any previous
        highlight, drawn above the route so it reads clearly."""
        if self._pass_highlight_item is not None:
            self.scene.removeItem(self._pass_highlight_item)
            self._pass_highlight_item = None
        if self.dtm is None or self._inv is None or not coords or len(coords) < 2:
            return
        pts = [self._scene(lon, lat) for lon, lat in coords]
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        item = QGraphicsPathItem(path)
        pen = QPen(QColor('#ffd400'), 5); pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin)
        item.setPen(pen); item.setZValue(20)          # above the route polylines
        self.scene.addItem(item)
        self._pass_highlight_item = item

    def clear_overlays(self):
        """Remove route + density + HELIOS overlays (keeps the DTM and drawn AOI)."""
        self._clear_scans()
        self.set_editable_curves({})
        self.show_part_density(None)
        self.set_cells(None)
        self.show_colour_box(False)
        for attr in ('_route_group', '_density_item', '_helios_item',
                     '_pass_highlight_item'):
            it = getattr(self, attr, None)
            if it is not None:
                self.scene.removeItem(it)
                setattr(self, attr, None)
        self._pass_segs = []

    def _marker(self, grp, sp, hexcolor):
        m = QGraphicsEllipseItem(-5, -5, 10, 10)
        m.setPos(sp); m.setBrush(QBrush(QColor(hexcolor)))
        m.setPen(QPen(Qt.white, 1))
        m.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        grp.addToGroup(m)

    def _pixel_m(self):
        # metres per SCENE pixel = stride native pixels (the scene is the display overview).
        s = getattr(self, '_disp_stride', 1)
        rx, ry = abs(self.dtm.src.res[0]), abs(self.dtm.src.res[1])
        crs = self.dtm.src.crs
        if crs is not None and crs.is_geographic:
            lat0 = (self.dtm.src.bounds.bottom + self.dtm.src.bounds.top) / 2
            return s * (rx * _LAT_M * math.cos(math.radians(lat0)) + ry * _LAT_M) / 2
        return s * (rx + ry) / 2
