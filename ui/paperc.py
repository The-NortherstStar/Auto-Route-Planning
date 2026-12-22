"""The "Paper C plan" mode: runs the lidarplan planner off the UI thread and turns its result
into what the map and the results panel show.

Its lines curve and change altitude, so it has its own density figures, line editing, chart and
exports; the constant-altitude tools do not apply to it.
"""
import html
import threading
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QThread, Signal

from lidarplan import calm
from lidarplan.missions import path_lines
from lidarplan.pipeline import run
from lidarplan.progress import Cancelled, cancel_scope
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
    curves: dict = field(default_factory=dict)     # line index -> [(x, y)] for editing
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
        curves = {}
        for k, L in enumerate(P.lines):
            xy = L.xy[rdp(L.xy, 0.5)]
            x, y = P.T.to_src(xy[:, 0], xy[:, 1])
            curves[k] = list(zip(x.tolist(), y.tolist()))
        return cls(P, scans, curves)


class PaperCWorker(QThread):
    """Runs one job(progress, cancelled) -> lidarplan plan. Emits exactly one of done / failed /
    cancelled."""
    progress = Signal(float, str)
    done = Signal(object)            # PaperCPlan
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            with cancel_scope(self._stop.is_set):
                res = PaperCPlan.from_plan(self.job(self.progress.emit))
        except Cancelled:
            self.cancelled.emit()
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)
        else:
            self.done.emit(res)


def planning_job(dtm_path, polygon, params, home=None):
    """The job of planning a polygon. It opens the DTM file itself: GDAL datasets must not be
    shared between threads."""
    return lambda progress: run(polygon, dtm_path, params, home=home, log=lambda m: None, progress=progress)


def density_cells(P, cells=None, rho=None):
    """Rows (x, y, density / target) in the DTM's CRS: these cells with this density, or by
    default the plan's cells that stay below the target."""
    if cells is None:
        cells = np.flatnonzero(P.density['rho'] < P.p.rho)
        rho = P.density['rho'][cells]
    if not len(cells):
        return np.zeros((0, 3))
    x, y = P.T.to_src(P.cells[cells, 0], P.cells[cells, 1])
    return np.column_stack([x, y, rho / P.p.rho])


def waypoint_rows(res):
    """Every scan's waypoints for CSV: scan, line (empty in turns), x, y, altitude, height above
    ground, speed [m/s]."""
    P, out = res.plan, []
    for s in P.scans:
        for q in s['pieces']:
            pts = np.column_stack([q['xy'], q['z']])
            pts = pts[rdp(pts, 0.5)]
            g = P.T.h(pts[:, 0], pts[:, 1])
            x, y = P.T.to_src(pts[:, 0], pts[:, 1])
            line = q['line'] + 1 if q['kind'] == 'line' else ''
            v = f"{q['v']:.1f}" if q['kind'] == 'line' else ''
            out += [(s['index'], line, a, b, round(c, 2), round(c - h, 2), v)
                    for a, b, c, h in zip(x.tolist(), y.tolist(), pts[:, 2].tolist(), g.tolist())]
    return out


def geojson(res):
    """The lines and turns of every scan as GeoJSON LineStrings with altitude, in the DTM's CRS."""
    feats = []
    for s, shown in zip(res.plan.scans, res.scans):
        for q, d in zip(s['pieces'], shown['pieces']):
            props = {'scan': s['index'], 'kind': q['kind']}
            if q['kind'] == 'line':
                props.update(line=q['line'] + 1, speed_ms=q['v'])
            feats.append({'type': 'Feature', 'properties': props,
                          'geometry': {'type': 'LineString', 'coordinates': [list(p) for p in d['pts']]}})
    return {'type': 'FeatureCollection', 'features': feats}


def summary_html(res, name=''):
    P = res.plan
    p = P.p
    lines = sum(e['t1'] - e['t0'] for e in P.path if e['kind'] == 'line') / 60
    turns = sum(e['time'] for e in P.path if e['kind'] == 'turn') / 60
    valley = sum(L.valley for L in P.lines)
    rows = [('<b>Polygon</b>', html.escape(name)),
            ('Area', f'{P.poly.area / 1e6:.3f} km²'),
            ('<b>Paper C plan</b>', ''),
            ('Lines', f'{len(path_lines(P.path))}'),
            ('Scans', f'{len(res.scans)}'),
            *([('Terrain regions', f'{len(P.regions)}')] if len(P.regions) > 1 else []),
            *([('Side valley lines', f'{valley}')] if valley else []),
            ('Time', f'{lines + turns:.1f} min'),
            ('&nbsp;&nbsp;on lines', f'{lines:.1f} min'),
            ('&nbsp;&nbsp;in turns', f'{turns:.1f} min'),
            (f'Area at ≥ {p.rho:.0f} pts/m²', f"{100 * P.density['share']:.1f}%")]
    n = sum(L.prof.get('changes', 0) if p.calm else calm.changes(L.z, L.prof['v'], p.du)[0] for L in P.flown)
    rows.append(('Vertical speed changed', f'{n} times'))
    if P.mta is not None:
        rows.append(('Pulses past MTA zone 1', f"{100 * P.mta['share']:.1f}%"))
    out = ['<table cellspacing=6>']
    out += [f'<tr><td>{k}</td><td><b>{v}</b></td></tr>' for k, v in rows]
    out.append('</table>')
    if P.sorties:
        worst = max(P.sorties, key=lambda q: q['times']['total'])['times']
        out.append(f'<p>With take-off, transit and landing the longest flight takes '
                   f'<b>{worst["total"] / 60:.1f} min</b> of {worst["budget"] / 60:.1f} min allowed.</p>')
    else:
        out.append('<p style="color:#8b96a3;">Take-off, transit and landing are not in these times: '
                   'set a home point to plan them.</p>')
    notes = list(dict.fromkeys(
        (f'Line {f["line"]}: ' if f.get('line') else '')
        + f['text'] for f in P.flags))
    if notes:
        out.append('<p><b>Check</b></p>')
        out += [f'<p style="margin:3px 0;">• {html.escape(t)}</p>' for t in notes[:_MAX_NOTES]]
        if len(notes) > _MAX_NOTES:
            out.append(f'<p style="margin:3px 0;">… and {len(notes) - _MAX_NOTES} more</p>')
    return ''.join(out)
