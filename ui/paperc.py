"""The "Paper C plan" mode: runs the lidarplan planner off the UI thread and turns its result
into what the map and the results panel show.

Its lines curve and change altitude, so none of the constant-altitude tools (density
estimate, pass editing, elevation profile, route export) apply to it. The density share shown
is lidarplan's own.
"""
import html
import threading
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QThread, Signal

from lidarplan.missions import path_lines
from lidarplan.params import Params
from lidarplan.pipeline import run
from lidarplan.progress import Cancelled
from lidarplan.transit import rdp

# One colour per scan. With more scans than colours they repeat, so every scan also carries
# its number on the map; scans that touch always differ (neighbours in this order stay
# distinguishable with colour-blind vision).
SCAN_COLORS = ('#338ced', '#e76624', '#00a888', '#d28e05',
               '#e24d8b', '#0aac23', '#9887ef', '#eb6263')

_MAX_NOTES = 8


def scan_color(index):
    return SCAN_COLORS[(index - 1) % len(SCAN_COLORS)]


@dataclass
class PaperCPlan:
    """A finished plan: `plan` is lidarplan's own result, the rest is for display."""
    plan: object
    scans: list = field(default_factory=list)
    # [{'index', 'color', 'time', 'lines': [1, 2], 'pieces': [{'kind', 'text', 'pts': [(x, y, z)]}]}]
    # pts are in the DTM's CRS, altitudes in the DTM's height system

    @classmethod
    def from_plan(cls, P):
        scans = []
        for s in P.scans:
            pieces, lines = [], []
            for q in s['pieces']:
                pts = np.column_stack([q['xy'], q['z']])
                pts = pts[rdp(pts, 0.5)]                    # drop points that change nothing
                x, y = P.T.to_src(pts[:, 0], pts[:, 1])
                if q['kind'] == 'line':
                    lines.append(q['line'] + 1)
                    text = f"line {q['line'] + 1} · {q['v']:.1f} m/s"
                else:
                    text = f"turn after line {q['after'] + 1}"
                pieces.append({'kind': q['kind'], 'text': f"Scan {s['index']} · {text}",
                               'pts': list(zip(x.tolist(), y.tolist(), pts[:, 2].tolist()))})
            scans.append({'index': s['index'], 'color': scan_color(s['index']),
                          'time': s['time'], 'lines': lines, 'pieces': pieces})
        return cls(P, scans)


class PaperCWorker(QThread):
    """Runs one plan. Opens the DTM file itself: GDAL datasets must not be shared between
    threads. Emits exactly one of planned / failed / cancelled."""
    progress = Signal(float, str)
    planned = Signal(object)         # PaperCPlan
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, dtm_path, polygon, params=None, parent=None):
        super().__init__(parent)
        self.dtm_path, self.polygon, self.params = dtm_path, polygon, params or Params()
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            P = run(self.polygon, self.dtm_path, self.params, log=lambda m: None,
                    progress=lambda f, text: self.progress.emit(f, text),
                    cancelled=self._stop.is_set)
            res = PaperCPlan.from_plan(P)
        except Cancelled:
            self.cancelled.emit()
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)
        else:
            self.planned.emit(res)


def settings_html(p=None):
    """The planner settings in use, for the sidebar."""
    p = p or Params()
    rows = [('Density target', f'{p.rho:.0f} pts/m²'),
            ('Height above ground', f'{p.hlo:.0f}–{p.hhi:.0f} m'),
            ('Side overlap', f'≥ {p.omega * 100:.0f} %'),
            ('Pulse rate', f'{p.fp / 1000:.0f} kHz'),
            ('Speed', f'{p.vmin:.0f}–{p.vmax:.0f} m/s'),
            ('Climb / descent', f'+{p.wup:g} / −{p.wdn:g} m/s'),
            ('Time per scan', f'≤ {p.K / 60:g} min')]
    return ('<table cellspacing=3>'
            + ''.join(f'<tr><td>{k}</td><td><b>{v}</b></td></tr>' for k, v in rows) + '</table>')


def _span(lines):
    a, b = min(lines), max(lines)
    return f'{a}' if a == b else f'{a}–{b}'


def summary_html(res, name=''):
    P = res.plan
    p = P.p
    lines = sum(e['t1'] - e['t0'] for e in P.path if e['kind'] == 'line') / 60
    turns = sum(e['time'] for e in P.path if e['kind'] == 'turn') / 60
    rows = [('<b>Polygon</b>', html.escape(name)),
            ('Area', f'{P.poly.area / 1e6:.3f} km²'),
            ('<b>Paper C plan</b>', ''),
            ('Lines', f'{len(path_lines(P.path))}'),
            ('Scans', f'{len(res.scans)}'),
            ('Time', f'{lines + turns:.1f} min'),
            ('&nbsp;&nbsp;on lines', f'{lines:.1f} min'),
            ('&nbsp;&nbsp;in turns', f'{turns:.1f} min'),
            (f'Area at ≥ {p.rho:.0f} pts/m²', f"{100 * P.density['share']:.1f}%")]
    out = ['<table cellspacing=6>']
    out += [f'<tr><td>{k}</td><td><b>{v}</b></td></tr>' for k, v in rows]
    out.append('</table><p style="color:#8b96a3;">Take-off, transit and landing are not in '
               'these times.</p><table cellspacing=6>'
               '<tr><td><b>Scan</b></td><td><b>Lines</b></td><td><b>Time</b></td></tr>')
    out += [f'<tr><td><span style="color:{s["color"]}">■</span> {s["index"]}</td>'
            f'<td>{_span(s["lines"])}</td><td>{s["time"] / 60:.1f} min</td></tr>' for s in res.scans]
    out.append('</table>')
    notes = list(dict.fromkeys(
        (f'Line {f["line"]}: ' if f.get('line') and not f['text'].startswith('line ') else '')
        + f['text'] for f in P.flags))
    if notes:
        out.append('<p><b>Check</b></p>')
        out += [f'<p style="margin:3px 0;">• {html.escape(t)}</p>' for t in notes[:_MAX_NOTES]]
        if len(notes) > _MAX_NOTES:
            out.append(f'<p style="margin:3px 0;">… and {len(notes) - _MAX_NOTES} more</p>')
    return ''.join(out)
