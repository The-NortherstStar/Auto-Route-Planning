"""3-D view of a Paper C plan: shaded terrain with the lines, turns, transits and the polygon.

Drawn with QPainter, back to front, so it needs no graphics driver and also works over remote
desktop. While the view is being turned a coarser terrain keeps it quick."""
import math

import numpy as np
from matplotlib import colormaps
from PySide6.QtCore import QPointF, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget,
)

FINE, COARSE = 130, 55          # terrain tiles along the longer side
FOV = math.radians(40)


def _drape(P, xy, up):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    t = np.linspace(0, s[-1], max(2, int(s[-1] / 25)))
    q = np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])
    return np.column_stack([q, P.T.h(q[:, 0], q[:, 1]) + up])


def _thin(pts, step=12):
    return np.vstack([pts[::step], pts[-1:]]) if len(pts) > step else pts


def scene_paths(res, scan=None):
    """Lines to draw: [{'pts' (n, 3), 'color', 'width', 'dash'}], for one scan (index) or all."""
    P = res.plan
    out = [dict(pts=_drape(P, np.array(P.poly.exterior.coords), 3.0), color='#ff5a5a', width=2.0, dash=False)]
    for i, (s, shown) in enumerate(zip(P.scans, res.scans)):
        if scan is not None and i != scan:
            continue
        for q in s['pieces']:
            line = q['kind'] == 'line'
            out.append(dict(pts=_thin(np.column_stack([q['xy'], q['z']])), color=shown['color'],
                            width=3.0 if line else 1.6, dash=not line))
        if P.sorties:
            t = P.sorties[i]
            for leg in ('out', 'back'):
                pts = np.asarray(t[leg]['pts'], float)
                far = [np.linspace(a, b, max(2, int(math.hypot(*(b - a)[:2]) / 60)))[:-1] for a, b in zip(pts, pts[1:])]
                out.append(dict(pts=np.vstack(far + [pts[-1:]]), color='#b9c0c8', width=1.2, dash=True))
    return out


def flight_track(res, scan):
    """The scan as flown over time: (t [s], xyz, line number or 0 in turns)."""
    P = res.plan
    t, xyz, line = [], [], []
    now = 0.0
    for q in P.scans[scan]['pieces']:
        pts = np.column_stack([q['xy'], q['z']])
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q['xy'], axis=0).T))])
        if q['kind'] == 'line':
            took = d[-1] / q['v']
        else:
            took = next(e['time'] for e in P.path if e['kind'] == 'turn' and e['after'] == q['after'])
        t.append(now + took * d / max(d[-1], 1e-9))
        xyz.append(pts)
        line.append(np.full(len(pts), q['line'] + 1 if q['kind'] == 'line' else 0))
        now += took
    return np.concatenate(t), np.vstack(xyz), np.concatenate(line)


class View3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setCursor(Qt.OpenHandCursor)
        self.res, self.paths, self.marker = None, [], None
        self.exag, self.colour = 1.0, True
        self._mesh = {}
        self._drag = None
        self._moving = False
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(180)
        self._settle.timeout.connect(self._stop_moving)
        self.reset()

    def reset(self):
        """Look from the south, down at 35 degrees, with the whole survey in view."""
        self.az, self.el, self.zoom = math.radians(-20), math.radians(35), 1.0
        self.pan = np.zeros(3)
        self.update()

    # ---------------------------------------------------------------- content
    def set_plan(self, res, scan=None):
        if res is not self.res:
            self.res, self._mesh = res, {}
            P = res.plan
            x0, y0, x1, y1 = P.poly.bounds
            every = np.vstack([e['xy'] for e in P.path] + [np.array([[x0, y0], [x1, y1]])])
            lo, hi = every.min(axis=0) - 200, every.max(axis=0) + 200
            ex = P.T.extent
            self.box = (max(lo[0], ex[0]), max(lo[1], ex[1]), min(hi[0], ex[2]), min(hi[1], ex[3]))
            z = P.T.h(*np.meshgrid(np.linspace(self.box[0], self.box[2], 40), np.linspace(self.box[1], self.box[3], 40)))
            self.zrange = (float(z.min()), float(z.max()))
            self.centre = np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2, float(np.median(z))])
            self.size_m = math.hypot(self.box[2] - self.box[0], self.box[3] - self.box[1])
        self.paths = scene_paths(res, scan)
        self.update()

    def _terrain(self, n):
        """Corners (tiles, 4, 3) and colours of the terrain tiles, about n along the longer side."""
        if n not in self._mesh:
            T = self.res.plan.T
            x0, y0, x1, y1 = self.box
            step = max(x1 - x0, y1 - y0) / n
            xs, ys = np.arange(x0, x1 + step / 2, step), np.arange(y0, y1 + step / 2, step)
            X, Y = np.meshgrid(xs, ys)
            Z = T.h(X, Y)
            V = np.stack([X, Y, Z], -1)
            q = np.stack([V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1]], 2).reshape(-1, 4, 3)
            gy, gx = np.gradient(Z, step)
            nz = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
            light = np.clip((-gx * -0.5 + -gy * 0.5 + 0.707) * nz, 0, 1)
            c = 0.25 * (light[:-1, :-1] + light[:-1, 1:] + light[1:, 1:] + light[1:, :-1])
            zc = q[:, :, 2].mean(axis=1)
            lo, hi = self.zrange
            rgb = colormaps['gist_earth'](0.15 + 0.7 * np.clip((zc - lo) / max(hi - lo, 1e-9), 0, 1))[:, :3]
            col = (255 * rgb * (0.35 + 0.65 * c.ravel()[:, None])).astype(int)
            self._mesh[n] = (q, [QColor(*k) for k in col.tolist()])
        return self._mesh[n]

    # ---------------------------------------------------------------- camera
    def project(self, pts):
        """Screen x, y and distance from the eye of world points (n, 3)."""
        q = (np.asarray(pts, float) - self.centre) * (1, 1, self.exag) - self.pan
        ca, sa, ce, se = math.cos(self.az), math.sin(self.az), math.cos(self.el), math.sin(self.el)
        right = q[:, 0] * ca + q[:, 1] * sa
        ahead = -q[:, 0] * sa + q[:, 1] * ca
        up = q[:, 2] * ce + ahead * se
        away = ahead * ce - q[:, 2] * se + 0.75 * self.size_m / (2 * math.tan(FOV / 2)) / self.zoom
        f = min(self.width(), self.height()) / (2 * math.tan(FOV / 2))
        w = np.maximum(away, 1.0)
        return self.width() / 2 + f * right / w, self.height() / 2 - f * up / w, away

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#16181b'))
        if self.res is None:
            return
        quads, colours = self._terrain(COARSE if self._moving else FINE)
        x, y, w = self.project(quads.reshape(-1, 3))
        x, y, w = x.reshape(-1, 4), y.reshape(-1, 4), w.reshape(-1, 4)
        ok = (w.min(axis=1) > 5) & (x.max(axis=1) > 0) & (x.min(axis=1) < self.width()) \
            & (y.max(axis=1) > 0) & (y.min(axis=1) < self.height())
        idx = np.flatnonzero(ok)
        depth, kind, ref = [w[idx].mean(axis=1)], [np.zeros(len(idx), int)], [idx]
        segs = []
        for path in self.paths:
            sx, sy, sw = self.project(path['pts'])
            near = np.minimum(sw[:-1], sw[1:])
            keep = np.flatnonzero(near > 5)
            base = len(segs)
            segs += [(sx[i], sy[i], sx[i + 1], sy[i + 1], path) for i in keep]
            # a little nearer than its true depth, so that tiles beside a line do not cover it
            depth.append(near[keep] - 0.012 * self.size_m)
            kind.append(np.ones(len(keep), int))
            ref.append(np.arange(base, base + len(keep)))
        depth, kind, ref = np.concatenate(depth), np.concatenate(kind), np.concatenate(ref)
        shown = None
        X, Y = x.tolist(), y.tolist()
        for i in np.argsort(-depth).tolist():
            r = int(ref[i])
            if kind[i] == 0:
                if shown is not None:
                    shown = None
                    p.setRenderHint(QPainter.Antialiasing, False)
                c = colours[r]
                p.setPen(c)
                p.setBrush(c)
                a, b = X[r], Y[r]
                p.drawConvexPolygon(QPolygonF([QPointF(a[0], b[0]), QPointF(a[1], b[1]),
                                               QPointF(a[2], b[2]), QPointF(a[3], b[3])]))
            else:
                x0, y0, x1, y1, path = segs[r]
                if shown is not path:
                    shown = path
                    p.setRenderHint(QPainter.Antialiasing, True)
                    pen = QPen(QColor(path['color']), path['width'])
                    pen.setCapStyle(Qt.FlatCap if path['dash'] else Qt.RoundCap)
                    if path['dash']:
                        pen.setStyle(Qt.DashLine)
                    p.setPen(pen)
                p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
        p.setRenderHint(QPainter.Antialiasing, True)
        self._draw_marker(p)
        self._draw_north(p)

    def _draw_marker(self, p):
        if self.marker is None:
            return
        m = np.asarray(self.marker, float)
        g = float(self.res.plan.T.h(np.array(m[0]), np.array(m[1])))
        x, y, w = self.project(np.array([m, [m[0], m[1], g]]))
        if w.min() <= 5:
            return
        p.setPen(QPen(QColor('#ffffff'), 1.2, Qt.DotLine))
        p.drawLine(QPointF(x[0], y[0]), QPointF(x[1], y[1]))
        p.setPen(QPen(QColor('#16181b'), 1.5))
        p.setBrush(QColor('#ffd400'))
        p.drawEllipse(QPointF(x[0], y[0]), 6, 6)

    def _draw_north(self, p):
        cx, cy = self.width() - 34, 34
        dx, dy = 18 * math.sin(self.az), -18 * math.cos(self.az)
        p.setPen(QPen(QColor('#c9ccd1'), 2))
        p.drawLine(QPointF(cx - dx, cy - dy), QPointF(cx + dx, cy + dy))
        p.setFont(QFont(p.font().family(), 9, QFont.Bold))
        p.drawText(QPointF(cx + 1.5 * dx - 4, cy + 1.5 * dy + 4), 'N')

    # ---------------------------------------------------------------- mouse
    def _move(self):
        self._moving = True
        self._settle.start()
        self.update()

    def _stop_moving(self):
        self._moving = False
        self.update()

    def mousePressEvent(self, e):
        self._drag = e.position()

    def mouseReleaseEvent(self, _e):
        self._drag = None

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        d = e.position() - self._drag
        self._drag = e.position()
        if e.buttons() & Qt.LeftButton:
            self.az += d.x() * 0.008
            self.el = min(math.radians(89), max(math.radians(3), self.el + d.y() * 0.006))
        else:                                    # slide over the ground
            k = 0.75 * self.size_m / self.zoom / min(self.width(), self.height())
            ca, sa = math.cos(self.az), math.sin(self.az)
            self.pan += np.array([-d.x() * ca - d.y() * sa, -d.x() * sa + d.y() * ca, 0]) * k
        self._move()

    def wheelEvent(self, e):
        self.zoom = min(40.0, max(0.3, self.zoom * (1.2 if e.angleDelta().y() > 0 else 1 / 1.2)))
        self._move()


class View3DDialog(QDialog):
    """The 3-D view with its controls: which scan, height stretch, and a slider that flies along
    the chosen scan."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('3-D view')
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1000, 680)
        self.res, self._track = None, None
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        self.cmb = QComboBox()
        self.cmb.currentIndexChanged.connect(self._pick)
        self.sp_exag = QDoubleSpinBox()
        self.sp_exag.setRange(0.5, 5)
        self.sp_exag.setSingleStep(0.5)
        self.sp_exag.setDecimals(1)
        self.sp_exag.setValue(1)
        self.sp_exag.setPrefix('× ')
        self.sp_exag.valueChanged.connect(self._stretch)
        self.view = View3D()
        self.chk_drone = QCheckBox('Drone')
        self.chk_drone.setChecked(True)
        self.chk_drone.toggled.connect(lambda _on: self._fly(self.slider.value()))
        for w in (QLabel('Show'), self.cmb, QLabel('Height'), self.sp_exag, self.chk_drone):
            bar.addWidget(w)
        bar.addStretch(1)
        hint = QLabel('Drag: turn · right-drag: move · wheel: zoom')
        hint.setStyleSheet('color:#8b96a3;')
        bar.addWidget(hint)
        v.addLayout(bar)
        v.addWidget(self.view, 1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._fly)
        self.lbl = QLabel()
        v.addWidget(self.slider)
        v.addWidget(self.lbl)

    def set_plan(self, res, scan=None):
        """Show a plan; scan = index of the scan to start with, None = all."""
        self.res = res
        self.cmb.blockSignals(True)
        self.cmb.clear()
        self.cmb.addItem('All scans', None)
        for i, s in enumerate(res.scans):
            self.cmb.addItem(f"Scan {s['index']}", i)
        self.cmb.setCurrentIndex(0 if scan is None else scan + 1)
        self.cmb.blockSignals(False)
        self._pick()

    def _pick(self, *_):
        scan = self.cmb.currentData()
        self.view.set_plan(self.res, scan)
        self._track = None if scan is None else flight_track(self.res, scan)
        self.slider.setEnabled(scan is not None)
        self._fly(self.slider.value())

    def _stretch(self, k):
        self.view.exag = k
        self.view.update()

    def _fly(self, at):
        if self._track is None:
            self.view.marker = None
            self.lbl.setText('Choose one scan to fly along it.')
        else:
            t, xyz, line = self._track
            now = t[-1] * at / 1000
            m = np.array([np.interp(now, t, xyz[:, k]) for k in range(3)])
            self.view.marker = m if self.chk_drone.isChecked() else None
            i = min(int(np.searchsorted(t, now)), len(t) - 1)
            g = float(self.res.plan.T.h(np.array(m[0]), np.array(m[1])))
            where = f'line {line[i]}' if line[i] else 'turn'
            self.lbl.setText(f'{int(now // 60)}:{int(now % 60):02d} · {where} · altitude {m[2]:.0f} m · '
                             f'{m[2] - g:.0f} m above ground')
        self.view.update()
