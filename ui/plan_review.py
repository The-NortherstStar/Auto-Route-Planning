"""Reviewing a plan: the panel that answers the operator's questions, the card about one ground
cell, and the bar that shows the flights in order and plays them."""
import html

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from .paperc import checks, verdicts
from .view3d import flight_track

COLORS = {'good': '#4f9d7a', 'warn': '#c9973f', 'bad': '#c1584f', 'open': '#74808c'}
SIGNS = {'good': '✓', 'warn': '!', 'bad': '✕', 'open': '–'}
MAX_CHECKS = 8


def _label(text='', wrap=True):
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setTextFormat(Qt.RichText)
    return lab


class VerdictPanel(QWidget):
    """One row per question with its answer, then the things to check as links to the map."""
    goTo = Signal(object)                # ('line', k) | ('scan', i) | ('low',)
    planAgain = Signal()
    useInputs = Signal()                 # take over the polygon and settings the plan was made from

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(5)
        self.stale = QFrame()
        self.stale.setObjectName('stale')
        self.stale.setStyleSheet('#stale { background:#2a2318; border:1px solid #52411f; border-radius:6px; }')
        s = QVBoxLayout(self.stale)
        s.setContentsMargins(10, 8, 10, 8)
        self.lbl_stale = _label()
        row = QHBoxLayout()
        self.btn_again = QPushButton('Plan again')
        self.btn_again.clicked.connect(lambda: self.planAgain.emit())
        self.btn_inputs = QPushButton('Go back to its inputs')
        self.btn_inputs.setToolTip('Put back the polygon and the settings this plan was made from.')
        self.btn_inputs.clicked.connect(lambda: self.useInputs.emit())
        row.addWidget(self.btn_again)
        row.addWidget(self.btn_inputs)
        s.addWidget(self.lbl_stale)
        s.addLayout(row)
        v.addWidget(self.stale)
        self.rows = []
        for _ in range(3):
            f = QFrame()
            f.setObjectName('answer')
            lab = _label()
            box = QVBoxLayout(f)
            box.setContentsMargins(10, 6, 8, 6)
            box.addWidget(lab)
            v.addWidget(f)
            self.rows.append((f, lab))
        self.lbl_checks = _label()
        self.lbl_checks.linkActivated.connect(self._follow)
        v.addWidget(self.lbl_checks)
        self._checks = []

    def show_plan(self, res):
        for (frame, lab), (question, state, answer, more) in zip(self.rows, verdicts(res)):
            c = COLORS[state]
            frame.setStyleSheet(f'#answer {{ background:#1b1f24; border:1px solid #2c323a; border-left:4px solid {c}; '
                                'border-radius:4px; }')
            lab.setText(f"<span style='color:#8b96a3;'>{question}</span><br><span style='color:{c};'><b>{SIGNS[state]}</b></span> "
                        f"<b style='font-size:14px;'>{html.escape(answer)}</b><br>"
                        f"<span style='color:#aab2bb;'>{html.escape(more)}</span>")
        self._checks = checks(res)
        self._show_checks(MAX_CHECKS)

    def _show_checks(self, n):
        out = [f"<b>{len(self._checks)} thing{'s' if len(self._checks) != 1 else ''} to check</b>" if self._checks else
               '<b>Nothing to check</b>']
        for i, (text, where) in enumerate(self._checks[:n]):
            t = html.escape(text[:1].upper() + text[1:])
            out.append(f"<div style='margin-top:3px;'>• {t}" + (
                f" <a style='color:#8fc1ea;' href='{i}'>show&nbsp;›</a>" if where else '') + '</div>')
        if len(self._checks) > n:
            out.append(f"<div style='margin-top:3px;'><a style='color:#8fc1ea;' href='all'>{len(self._checks) - n} more</a></div>")
        self.lbl_checks.setText(''.join(out))

    def _follow(self, link):
        if link == 'all':
            self._show_checks(len(self._checks))
        else:
            self.goTo.emit(self._checks[int(link)][1])

    def show_stale(self, reasons):
        """Say why the plan no longer matches the polygon or settings ([] = it does)."""
        self.stale.setVisible(bool(reasons))
        self.lbl_stale.setText('<b>Out of date.</b> ' + ' '.join(reasons))


class CellCard(QFrame):
    """The ground cell clicked on the map."""
    zoomAsked = Signal()
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('cell')
        self.setStyleSheet('#cell { background:#1b1f24; border:1px solid #6b5a10; border-radius:6px; }')
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 8, 8)
        top = QHBoxLayout()
        top.addWidget(_label('<b>Ground cell</b>', wrap=False))
        top.addStretch(1)
        for text, tip, sig in (('Zoom', 'Zoom to this cell', self.zoomAsked), ('✕', 'Close', self.closed)):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, sig=sig: sig.emit())
            top.addWidget(b)
        v.addLayout(top)
        self.lbl = _label()
        v.addWidget(self.lbl)
        self.hide()

    def show_cell(self, source, i):
        self.setVisible(i is not None)
        self.lbl.setText('' if i is None else source.card(i))


class _Strip(QWidget):
    """The flights as blocks, as long as they take, with a cursor at the time being shown."""
    picked = Signal(int, float)          # flight, time on the whole axis [s]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.blocks, self.current, self.at = [], None, None    # blocks: (start, end, colour, title, text)

    def sizeHint(self):
        return QSize(200, 40)

    def minimumSizeHint(self):
        return QSize(60, 40)

    def _x(self, t):
        return t / max(self.blocks[-1][1], 1e-9) * self.width()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fm = p.fontMetrics()
        for i, (a, b, color, title, text) in enumerate(self.blocks):
            r = QRectF(self._x(a) + 1, 1, max(self._x(b) - self._x(a) - 2, 2), self.height() - 2)
            on = i == self.current
            p.setPen(QPen(QColor('#ffffff'), 2) if on else Qt.NoPen)
            p.setBrush(QColor(color).darker(115 if on else 190))
            p.drawRoundedRect(r, 4, 4)
            p.setPen(QColor('#ffffff'))
            room = int(r.width()) - 10
            if fm.horizontalAdvance(title) > room:         # '3 · 2–3' instead of '3 · lines 2–3'
                title = title.replace('lines ', '').replace('line ', '')
            if room > 8:
                for k, line in enumerate((title, text)):
                    p.drawText(QRectF(r.x() + 6, 3 + 17 * k, room, 17), Qt.AlignLeft | Qt.AlignVCenter,
                               fm.elidedText(line, Qt.ElideRight, room))
        if self.at is not None and self.blocks:
            x = self._x(self.at)
            p.setPen(QPen(QColor('#ffd400'), 2))
            p.drawLine(int(x), 0, int(x), self.height())

    def _pick(self, e, press):
        if not self.blocks:
            return
        t = min(max(e.position().x() / max(self.width(), 1), 0), 1) * self.blocks[-1][1]
        i = next((i for i, b in enumerate(self.blocks) if t <= b[1]), len(self.blocks) - 1)
        if press:
            self.picked.emit(i, t)
        self.setToolTip(f'{self.blocks[i][3]}\n{self.blocks[i][4]}')

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pick(e, True)

    def mouseMoveEvent(self, e):
        self._pick(e, bool(e.buttons() & Qt.LeftButton))


class FlightBar(QWidget):
    """What happens in what order: every flight, and a drone that flies them on the map."""
    scanPicked = Signal(int)
    droneMoved = Signal(object, str)     # (x, y, z) in local metres, or None, and what it is doing
    SPEED = 20                           # times real time

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 10, 8)
        v.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(_label('<b>Flight order</b>', wrap=False))
        self.btn_play = QToolButton()
        self.btn_play.setText('▶ Play')
        self.btn_play.setToolTip(f'Fly the plan on the map, {self.SPEED} times as fast as it will be.')
        self.btn_play.clicked.connect(lambda: self.play(not self.timer.isActive()))
        self.btn_stop = QToolButton()
        self.btn_stop.setText('■')
        self.btn_stop.setToolTip('Stop and take the drone off the map')
        self.btn_stop.clicked.connect(self.stop)
        self.lbl = QLabel()
        self.lbl.setStyleSheet('color:#8b96a3;')
        self.lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (self.btn_play, self.btn_stop):
            top.addWidget(w)
        top.addWidget(self.lbl, 1)
        v.addLayout(top)
        self.strip = _Strip()
        self.strip.picked.connect(self._picked)
        v.addWidget(self.strip)
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)
        self.res, self.tracks = None, []
        self.show_plan(None)

    def show_plan(self, res):
        self.stop()
        self.res = res
        self.setVisible(res is not None)
        blocks, at = [], 0.0
        self.tracks = []
        for i, s in enumerate(res.scans if res is not None else []):
            t, xyz, line = flight_track(res, i)
            self.tracks.append((at, t, xyz, line))
            ends = sorted(set(s['lines']))
            text = f"{s['time'] / 60:.1f} min"
            if res.plan.sorties:
                text += f" · flight {res.plan.sorties[i]['times']['total'] / 60:.1f} min"
            blocks.append((at, at + float(t[-1]), s['color'], f"{s['index']} · " + (
                f'line {ends[0]}' if len(ends) == 1 else f'lines {ends[0]}–{ends[-1]}'), text))
            at += float(t[-1])
        self.strip.blocks = blocks
        self.strip.update()

    def set_current(self, scan):
        self.strip.current = scan
        self.strip.update()

    def _picked(self, scan, t):
        self.scanPicked.emit(scan)
        self.show_time(t)

    def play(self, on):
        if on and self.tracks:
            end = self.strip.blocks[-1][1]
            if self.strip.at is None or self.strip.at >= end:
                self.show_time(0.0)
            self.timer.start()
        else:
            self.timer.stop()
        self.btn_play.setText('❚❚ Pause' if self.timer.isActive() else '▶ Play')

    def stop(self):
        self.play(False)
        self.strip.at = None
        self.strip.update()
        self.lbl.setText('click a flight to select it')
        self.droneMoved.emit(None, '')

    def _tick(self):
        t = self.strip.at + self.SPEED * self.timer.interval() / 1000
        end = self.strip.blocks[-1][1]
        self.show_time(min(t, end))
        if t >= end:
            self.play(False)

    def show_time(self, now):
        """Put the drone where it is `now` seconds into the scans (transits not counted)."""
        self.strip.at = now
        self.strip.update()
        i = max(k for k, tr in enumerate(self.tracks) if tr[0] <= now + 1e-9)
        t0, t, xyz, line = self.tracks[i]
        at = [float(np.interp(now - t0, t, xyz[:, k])) for k in range(3)]
        j = min(int(np.searchsorted(t, now - t0)), len(t) - 1)
        up = at[2] - float(self.res.plan.T.h(np.array(at[0]), np.array(at[1])))
        what = f"Scan {self.res.scans[i]['index']} · {f'line {line[j]}' if line[j] else 'turn'} · {up:.0f} m above ground"
        self.lbl.setText(f'{int(now // 60)}:{int(now % 60):02d} · {what}')
        self.droneMoved.emit(at, what)
