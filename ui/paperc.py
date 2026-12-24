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
from lidarplan.inspect import cell_at, explain
from lidarplan.missions import path_lines
from lidarplan.params import LABELS, Params
from lidarplan.pipeline import run
from lidarplan.progress import Cancelled, cancel_scope
from lidarplan.transit import rdp

# One colour per scan. With more scans than colours they repeat, so every scan also carries
# its number on the map; scans that touch always differ (neighbours in this order stay
# distinguishable with colour-blind vision).
SCAN_COLORS = ('#338ced', '#e76624', '#00a888', '#d28e05',
               '#e24d8b', '#0aac23', '#9887ef', '#eb6263')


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
    name: str = ''                                 # 'Plan 2'
    polygon: object = None                         # what it was planned from, as drawn
    params: object = None                          # ... and with which settings

    @classmethod
    def from_plan(cls, P, like=None):
        """Wrap lidarplan's result; `like` = the plan it was made from by an edit."""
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
        kept = (like.name, like.polygon, like.params) if like is not None else ()
        return cls(P, scans, curves, *kept)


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


def density_grid(P, cells=None, rho=None, low_only=False):
    """Density / target of these cells (default: all, with the plan's density) as an image: a grid
    (rows, columns) with NaN where there is nothing to show, and the corners CanvasMap wants."""
    if cells is None:
        cells, rho = np.arange(len(P.cells)), P.density['rho']
    if low_only:
        cells, rho = cells[rho < P.p.rho], rho[rho < P.p.rho]
    X, Y, ins = P.grid.X, P.grid.Y, P.grid.ins
    flat = np.full(ins.size, np.nan)
    flat[np.flatnonzero(ins)[cells]] = rho / P.p.rho
    s = P.p.dens_cell
    x0, y0 = X[0, 0] - s / 2, Y[0, 0] - s / 2
    x, y = P.T.to_src(np.array([x0, x0 + s * X.shape[1], x0]), np.array([y0, y0, y0 + s * X.shape[0]]))
    return flat.reshape(ins.shape), list(zip(x.tolist(), y.tolist()))


class CellSource:
    """The ground cells of a plan as the map asks for them, positions in the DTM's CRS."""

    def __init__(self, res):
        self.res = res
        self.size_m = res.plan.p.dens_cell
        self._known = {}
        self.show_part(None)

    def show_part(self, metrics):
        """Write the density of one scan or line into the cells, or (None) of the whole plan."""
        P = self.res.plan
        if metrics is None:
            self.values = P.density['rho']
        else:
            self.values = np.full(len(P.cells), np.nan)
            self.values[metrics['cells']] = metrics['own']

    def at(self, xy):
        """Index of the cell at (x, y), or None."""
        x, y = self.res.plan.T.from_src(*xy)
        return cell_at(self.res.plan, float(x), float(y))

    def explain(self, i):
        if i not in self._known:
            if len(self._known) > 500:
                self._known.clear()
            self._known[i] = explain(self.res.plan, i)
        return self._known[i]

    def _src(self, pts):
        pts = np.asarray(pts, float)
        x, y = self.res.plan.T.to_src(pts[:, 0], pts[:, 1])
        return list(zip(np.ravel(x).tolist(), np.ravel(y).tolist()))

    def outline(self, i):
        x, y = self.res.plan.cells[i, :2]
        h = self.size_m / 2
        return self._src([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)])

    def rays(self, i):
        """The cell's middle, and where each line that sees it scans it from: [((x, y), colour)]."""
        e = self.explain(i)
        see = [q for q in e['lines'] if not q['why']]
        pts = self._src([e['xy']] + [q['source'][:2] for q in see])
        return pts[0], [(xy, scan_color(q['scans'][0]) if q['scans'] else '#e8eaed') for xy, q in zip(pts[1:], see)]

    def within(self, corners):
        """Cells in the box around these (x, y): [(index, x, y, density, below target)]."""
        P = self.res.plan
        c = np.array([np.ravel(P.T.from_src(*q)) for q in corners], float)
        lo, hi = c.min(axis=0), c.max(axis=0)
        xy = P.cells[:, :2]
        i = np.flatnonzero(((xy >= lo) & (xy <= hi)).all(axis=1) & ~np.isnan(self.values))
        return [(int(k), x, y, float(v), bool(v < P.p.rho))
                for k, (x, y), v in zip(i, self._src(xy[i]), self.values[i])] if len(i) else []

    def tip(self, i):
        """What the map shows beside the cursor."""
        e = self.explain(i)
        out = [f"{e['density']:.0f} pts/m²" + (f" · below {e['target']:.0f}" if e['reason'] else '')]
        out += [f"Line {q['line'] + 1}: " + (q['why'] if q['why'] else f"{q['density']:.0f} from {q['range']:.0f} m, "
                f"{q['incidence']:.0f}° off square") for q in e['lines'][:5]]
        if e['reason']:
            out.append(e['reason'])
        return '\n'.join(out)

    def card(self, i):
        """The same in full, as HTML for the panel."""
        e = self.explain(i)
        ok = not e['reason']
        out = [f"<b style='font-size:15px;color:{'#9fd6b8' if ok else '#e6c98a'};'>{e['density']:.0f} pts/m²</b> "
               f"&nbsp;target {e['target']:.0f}<br><span style='color:#8b96a3;'>{e['size']:g} × {e['size']:g} m cell · "
               f"ground {e['ground']:.0f} m · slope {e['slope']:.0f}°</span>"]
        if not ok:
            out.append(f"<p style='margin:6px 0;'>{html.escape(e['reason'])}</p>")
        see = [q for q in e['lines'] if not q['why']]
        if see:
            head = ''.join(f"<td style='color:#8b96a3;'>{t}</td>" for t in ('Line', 'pts/m²', 'Range', 'Scan', 'Slant', 'm/s'))
            rows = ''.join(
                f"<tr><td><span style='color:{scan_color(q['scans'][0]) if q['scans'] else '#e8eaed'};'>■</span> {q['line'] + 1}</td>"
                f"<td><b>{q['density']:.0f}</b></td><td>{q['range']:.0f} m</td><td>{q['scan_angle']:.0f}°</td>"
                f"<td>{q['incidence']:.0f}°</td><td>{q['speed']:.1f}</td></tr>" for q in see)
            out.append(f'<table cellspacing=5>{"<tr>" + head + "</tr>"}{rows}</table>')
        out += [f"<div style='color:#8b96a3;'>Line {q['line'] + 1}: {q['why']}.</div>" for q in e['lines'] if q['why']]
        return ''.join(out)


def lowest_agl(P):
    """Lowest height above ground anywhere on the scans, turns included, and highest on lines."""
    low, high = np.inf, -np.inf
    for s in P.scans:
        for q in s['pieces']:
            agl = np.asarray(q['z']) - P.T.h(q['xy'][:, 0], q['xy'][:, 1])
            low = min(low, float(agl.min()))
            if q['kind'] == 'line':
                high = max(high, float(agl.max()))
    return low, high


def _overlap_low(P):
    return min((o['min'] for o in P.overlaps if o and o['min'] is not None), default=None)


def verdicts(res):
    """The questions a plan has to answer: [(question, 'good' | 'warn' | 'bad' | 'open', answer,
    details)]."""
    P, p = res.plan, res.plan.p
    low, high = lowest_agl(P)
    gaps = [f['text'] for f in P.flags if f.get('rule') == 'terrain']
    safe = 'bad' if low < p.hlo - 1 else 'warn' if gaps else 'good'
    out = [('Is it safe?', safe, f'{low:.0f}–{high:.0f} m above ground',
            (f'goes below the {p.hlo:.0f} m floor' if safe == 'bad' else f'never below {p.hlo:.0f} m · '
             + ('some ground is not in the DTM' if gaps else 'the DTM covers every line'))
            + ' · trees, buildings and power lines are not in a DTM: check them yourself')]
    share, over = P.density['share'], _overlap_low(P)
    good = share >= p.qstar and (over is None or over >= p.omega - 0.005)
    more = [] if over is None else [f'lowest side overlap {100 * over:.0f}%']
    if P.mta is not None:
        more.append(f"{100 * P.mta['share']:.1f}% of pulses past MTA zone 1")
    out.append(('Is the data good?', 'good' if good else 'warn', f'{100 * share:.1f}% reaches {p.rho:.0f} pts/m²', ' · '.join(more)))
    n = f"{len(P.scans)} flight{'s' if len(P.scans) != 1 else ''}"
    if P.sorties:
        t = [s['times'] for s in P.sorties]
        worst = max(t, key=lambda q: q['total'])
        ok = worst['total'] <= worst['budget']
        out.append(('How long?', 'good' if ok else 'bad', f"{n} · {sum(q['total'] for q in t) / 60:.0f} min in the air",
                    f"longest {worst['total'] / 60:.1f} min · battery allows {worst['budget'] / 60:.1f} min"))
    else:
        out.append(('How long?', 'open', f"{n} · {sum(s['time'] for s in P.scans) / 60:.0f} min of scanning",
                    'set a home point to add take-off, transit and landing'))
    return out


def checks(res):
    """What needs a look: [(text, where)], where = ('line', index), ('scan', index), ('low',) or
    None."""
    P, out = res.plan, {}
    for f in P.flags:
        rule, k = f.get('rule'), f.get('line')
        where = ('line', k - 1) if k else ('low',) if rule == 'density' else None
        if rule in ('endurance', 'climb'):
            where = ('scan', int(f['text'].split()[1].rstrip(':')) - 1)
        out.setdefault((f'Line {k}: ' if k else '') + f['text'], where)
    return list(out.items())


def figures(res):
    """Figures to compare plans by: [(name, value, text, better)], better = 1 when more is better,
    -1 when less is, 0 when neither."""
    P = res.plan
    low, high = lowest_agl(P)
    over = _overlap_low(P)
    changes = sum(L.prof.get('changes', 0) if P.p.calm else calm.changes(L.z, L.prof['v'], P.p.du)[0] for L in P.flown)
    total = sum(s['time'] for s in P.scans) / 60
    km = sum(L.length for L in P.flown) / 1000
    out = [('Scanning time', total, f'{total:.1f} min', -1), ('Flights', len(P.scans), f'{len(P.scans)}', -1)]
    if P.sorties:
        worst = max(s['times']['total'] for s in P.sorties) / 60
        out.append(('Longest flight', worst, f'{worst:.1f} min', -1))
    out += [('Lines', len(P.flown), f'{len(P.flown)}', -1), ('Length of the lines', km, f'{km:.1f} km', -1),
            (f'Ground at {P.p.rho:.0f} pts/m²', 100 * P.density['share'], f"{100 * P.density['share']:.1f}%", 1),
            ('Median density', float(np.median(P.density['rho'])), f"{np.median(P.density['rho']):.0f} pts/m²", 1),
            ('Lowest side overlap', 0 if over is None else 100 * over, '–' if over is None else f'{100 * over:.0f}%', 1),
            ('Lowest above ground', low, f'{low:.0f} m', 0), ('Highest above ground', high, f'{high:.0f} m', 0),
            ('Vertical speed changes', changes, f'{changes}', -1)]
    if P.mta is not None:
        out.append(('Pulses past MTA zone 1', 100 * P.mta['share'], f"{100 * P.mta['share']:.1f}%", -1))
    return out


def settings_changed(a, b):
    """Settings in which two Params differ: [(label, value in a, value in b)]."""
    x, y = (a or Params()).to_dict(), (b or Params()).to_dict()
    return [(LABELS[k], x[k], y[k]) for k in x if abs(x[k] - y[k]) > 1e-9]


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
    total = sum(s['time'] for s in P.scans) / 60
    lines = sum((q['s1'] - q['s0']) / q['v'] for s in P.scans for q in s['pieces'] if q['kind'] == 'line') / 60
    valley = sum(L.valley for L in P.lines)
    rows = [('<b>Polygon</b>', html.escape(name)),
            ('Area', f'{P.poly.area / 1e6:.3f} km²'),
            ('<b>Paper C plan</b>', ''),
            ('Lines', f'{len(path_lines(P.path))}'),
            ('Scans', f'{len(res.scans)}'),
            *([('Terrain regions', f'{len(P.regions)}')] if len(P.regions) > 1 else []),
            *([('Side valley lines', f'{valley}')] if valley else []),
            ('Time', f'{total:.1f} min'),
            ('&nbsp;&nbsp;on lines', f'{lines:.1f} min'),
            ('&nbsp;&nbsp;in turns', f'{total - lines:.1f} min'),
            (f'Area at ≥ {p.rho:.0f} pts/m²', f"{100 * P.density['share']:.1f}%")]
    n = sum(L.prof.get('changes', 0) if p.calm else calm.changes(L.z, L.prof['v'], p.du)[0] for L in P.flown)
    rows.append(('Vertical speed changed', {0: 'never', 1: 'once'}.get(n, f'{n} times')))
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
    return ''.join(out)
