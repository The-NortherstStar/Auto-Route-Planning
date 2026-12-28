"""An online street map (OpenStreetMap) to find a place and draw a polygon on, before any terrain
is open. Positions are longitude, latitude. Only the tiles in view are asked for, and they are
kept on disk, as OpenStreetMap's tile usage policy wants."""
import math
import os

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtNetwork import (QNetworkAccessManager, QNetworkDiskCache, QNetworkProxyFactory,
                               QNetworkReply, QNetworkRequest)
from PySide6.QtWidgets import QWidget

from lidarplan.gedtm import cache_dir

from .version import __version__

TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
TILE_HOST = 'tile.openstreetmap.org'
CREDIT = '© OpenStreetMap contributors'
TILE = 256
ZMIN, ZMAX = 3, 19
_KEEP = 400                  # tiles kept in memory
_GRAB = 9                    # pixels: how close to a corner counts as on it


def to_world(lon, lat):
    """lon, lat -> position on the whole map, 0..1 each way, y down (Web Mercator)."""
    lat = math.radians(max(-85.05, min(85.05, lat)))
    return (lon + 180) / 360, (1 - math.asinh(math.tan(lat)) / math.pi) / 2


def to_lonlat(u, v):
    return u * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * v))))


class TileMap(QWidget):
    """Drag to move, wheel to zoom. Click puts a corner; double-click, Enter or a click on the
    first corner closes the polygon; Backspace takes the last corner back; Esc starts over.
    Corners of a closed polygon can be dragged."""
    changed = Signal()                                   # corners or closed changed

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.corners, self.closed = [], False            # [(lon, lat)]
        self.shown = []                                  # polygons only shown: [[(lon, lat)]]
        self.zoom = 8
        self._centre = to_world(35.0, 31.9)
        self._press = self._drag = self._mouse = None
        self._moved = False
        self._tiles, self._asked, self._failed = {}, {}, set()
        self.offline = False                             # the last tile could not be had
        QNetworkProxyFactory.setUseSystemConfiguration(True)
        self._net = QNetworkAccessManager(self)
        cache = QNetworkDiskCache(self._net)
        cache.setCacheDirectory(os.path.join(str(cache_dir()), 'map'))
        cache.setMaximumCacheSize(200 * 1024 * 1024)
        self._net.setCache(cache)
        self._net.finished.connect(self._got)
        # tiles are asked for after painting, never during it
        self._wanted = []
        self._load = QTimer(self); self._load.setSingleShot(True); self._load.setInterval(0)
        self._load.timeout.connect(self._ask)

    # ---------------------------------------------------------- view
    def centre(self):
        return to_lonlat(*self._centre)

    def look_at(self, lon, lat, zoom=None):
        if zoom is not None:
            self.zoom = max(ZMIN, min(ZMAX, int(zoom)))
        self._set_centre(*to_world(lon, lat))

    def fit(self, points):
        """Show all of these positions."""
        w = [to_world(*p) for p in points]
        u0, u1 = min(p[0] for p in w), max(p[0] for p in w)
        v0, v1 = min(p[1] for p in w), max(p[1] for p in w)
        z = 17
        while z > ZMIN and ((u1 - u0) * TILE * 2 ** z > 0.7 * self.width()
                            or (v1 - v0) * TILE * 2 ** z > 0.7 * self.height()):
            z -= 1
        self.zoom = z
        self._set_centre((u0 + u1) / 2, (v0 + v1) / 2)

    def _set_centre(self, u, v):
        self._centre = (min(1.0, max(0.0, u)), min(1.0, max(0.0, v)))
        self.update()

    def _size(self):
        return TILE * 2 ** self.zoom                     # the whole map, in pixels

    def pos_of(self, lon, lat):
        u, v = to_world(lon, lat)
        s = self._size()
        return QPointF((u - self._centre[0]) * s + self.width() / 2,
                       (v - self._centre[1]) * s + self.height() / 2)

    def lonlat_at(self, p):
        s = self._size()
        return to_lonlat(self._centre[0] + (p.x() - self.width() / 2) / s,
                         self._centre[1] + (p.y() - self.height() / 2) / s)

    def zoom_by(self, step, at=None):
        """Zoom, keeping the place under `at` (default: the middle) where it is."""
        z = max(ZMIN, min(ZMAX, self.zoom + step))
        if z == self.zoom:
            return
        at = at or QPointF(self.width() / 2, self.height() / 2)
        u, v = to_world(*self.lonlat_at(at))
        self.zoom = z
        self._failed.clear()                             # zooming also tries again
        s = self._size()
        self._set_centre(u - (at.x() - self.width() / 2) / s, v - (at.y() - self.height() / 2) / s)

    # ---------------------------------------------------------- polygon
    def clear(self):
        self.corners, self.closed = [], False
        self.changed.emit(); self.update()

    def close_polygon(self):
        if not self.closed and len(self.corners) >= 3:
            self.closed = True
            self.changed.emit(); self.update()

    def _corner_at(self, p):
        for k, c in enumerate(self.corners):
            d = self.pos_of(*c) - p
            if math.hypot(d.x(), d.y()) <= _GRAB:
                return k
        return None

    # ---------------------------------------------------------- mouse and keys
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        self._press, self._moved = e.position(), False
        self._from = self._centre
        self._drag = self._corner_at(e.position()) if self.closed else None

    def mouseMoveEvent(self, e):
        self._mouse = e.position()
        if self._press is not None:
            d = e.position() - self._press
            if self._moved or math.hypot(d.x(), d.y()) > 4:
                self._moved = True
                if self._drag is not None:
                    self.corners[self._drag] = self.lonlat_at(e.position())
                    self.changed.emit()
                else:
                    s = self._size()
                    self._set_centre(self._from[0] - d.x() / s, self._from[1] - d.y() / s)
        elif self.closed:
            over = self._corner_at(e.position()) is not None
            self.setCursor(Qt.SizeAllCursor if over else Qt.OpenHandCursor)
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or self._press is None:
            return
        self._press = self._drag = None
        if self._moved or self.closed:
            return
        if len(self.corners) >= 3 and self._corner_at(e.position()) == 0:
            self.close_polygon(); return
        if self.corners and self._corner_at(e.position()) == len(self.corners) - 1:
            return                                       # the same spot twice
        self.setCursor(Qt.CrossCursor)
        self.corners.append(self.lonlat_at(e.position()))
        self.changed.emit(); self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:                  # its first click put the last corner
            self.close_polygon()

    def wheelEvent(self, e):
        if e.angleDelta().y():
            self.zoom_by(1 if e.angleDelta().y() > 0 else -1, e.position())
        e.accept()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.close_polygon()                         # never passed on: it would press Download
        elif e.key() == Qt.Key_Backspace and self.corners:
            self.corners.pop(); self.closed = False
            self.changed.emit(); self.update()
        elif e.key() == Qt.Key_Escape and self.corners:
            self.clear()
        else:
            super().keyPressEvent(e)

    def hideEvent(self, e):
        self.stop()
        super().hideEvent(e)

    # ---------------------------------------------------------- tiles
    def _ask(self):
        """Ask for the tiles in view that are missing; drop requests for those no longer in view."""
        for key in [k for k in self._asked if k not in self._wanted]:
            self._asked.pop(key).abort()
        for key in self._wanted:
            if key in self._tiles or key in self._asked or key in self._failed:
                continue
            z, x, y = key
            req = QNetworkRequest(QUrl(TILE_URL.format(z=z, x=x, y=y)))
            req.setHeader(QNetworkRequest.UserAgentHeader, f'LidarRoutePlannerCivilian/{__version__}')
            req.setAttribute(QNetworkRequest.CacheLoadControlAttribute, QNetworkRequest.PreferCache)
            req.setTransferTimeout(20_000)
            self._asked[key] = self._net.get(req)

    def _got(self, reply):
        key = next((k for k, q in self._asked.items() if q is reply), None)
        if key is not None:                              # else: dropped by _ask
            del self._asked[key]
            pic = QPixmap()
            if reply.error() == QNetworkReply.NoError and pic.loadFromData(reply.readAll()):
                self._tiles[key] = pic
                while len(self._tiles) > _KEEP:
                    self._tiles.pop(next(iter(self._tiles)))
                self.offline = False
            else:
                self._failed.add(key)
                self.offline = True
            self.update()
        reply.deleteLater()

    def stop(self):
        """Drop every request, before the window goes away."""
        self._load.stop(); self._wanted = []
        self._ask()

    def retry(self):
        self._failed.clear(); self.offline = False
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#d9dde0'))
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        n, s = 2 ** self.zoom, self._size()
        left, top = self._centre[0] * s - self.width() / 2, self._centre[1] * s - self.height() / 2
        want = []
        for x in range(max(0, int(left // TILE)), min(n, int((left + self.width()) // TILE) + 1)):
            for y in range(max(0, int(top // TILE)), min(n, int((top + self.height()) // TILE) + 1)):
                key = (self.zoom, x, y); want.append(key)
                box = QRectF(round(x * TILE - left), round(y * TILE - top), TILE, TILE)
                pic = self._tiles.get(key)
                if pic is not None:
                    p.drawPixmap(box, pic, QRectF(pic.rect()))
                    continue
                for up in range(1, 5):                   # meanwhile, part of a coarser tile
                    pic = self._tiles.get((self.zoom - up, x >> up, y >> up))
                    if pic is not None:
                        c = TILE / 2 ** up
                        p.drawPixmap(box, pic, QRectF((x % 2 ** up) * c, (y % 2 ** up) * c, c, c))
                        break
        if want != self._wanted or any(k not in self._tiles and k not in self._asked
                                       and k not in self._failed for k in want):
            self._wanted = want
            self._load.start()
        p.setRenderHint(QPainter.Antialiasing)
        for ring in self.shown:
            p.setPen(QPen(QColor('#6b7280'), 2, Qt.DashLine)); p.setBrush(QColor(107, 114, 128, 40))
            p.drawPolygon(QPolygonF([self.pos_of(*c) for c in ring]))
        pts = [self.pos_of(*c) for c in self.corners]
        p.setPen(QPen(QColor('#d6336c'), 2.5)); p.setBrush(QColor(214, 51, 108, 50))
        if self.closed:
            p.drawPolygon(QPolygonF(pts))
        elif pts:
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF(pts + ([self._mouse] if self._mouse is not None else [])))
        p.setBrush(QColor('white'))
        for q in pts:
            p.drawEllipse(q, 4.5, 4.5)
        self._label(p, CREDIT, right=True)
        if self.offline:
            self._label(p, f'No map from {TILE_HOST}. Check the internet connection.', right=False)
        p.end()

    def _label(self, p, text, right):
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 10, fm.height() + 4
        box = QRectF(self.width() - w if right else 0, self.height() - h if right else 0, w, h)
        p.fillRect(box, QColor(255, 255, 255, 215))
        p.setPen(QColor('#222')); p.drawText(box, Qt.AlignCenter, text)
