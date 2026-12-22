"""Figures for one part of a plan: a whole scan, or one stretch of a line. A stretch is
(k, i0, i1): samples i0..i1 of flown line k."""
import numpy as np

from . import calm
from .density import contribution
from .lines import pair_overlap


def stretches(scan):
    """The line stretches of a scan (an entry of P.scans)."""
    return [(q["line"], q["i0"], q["i1"]) for q in scan["pieces"] if q["kind"] == "line"]


def part_density(P, parts):
    """Density [pts/m2] that these stretches alone put on each cell: (cell indices, density)."""
    rho = np.zeros(len(P.cells))
    hit = np.zeros(len(P.cells), bool)
    for k, i0, i1 in parts:
        L = P.flown[k]
        idx, val, j = contribution(P.T, L, P.cells, P.p)
        m = (j >= i0) & (j <= i1)
        rho[idx[m]] += val[m] / L.prof["v"]
        hit[idx[m]] = True
    i = np.flatnonzero(hit)
    return i, rho[i]


def line_overlap(P, k, other):
    """Side overlap of flown line k towards line `other`: (distance along k, share), or None when
    they do not lie side by side."""
    if not 0 <= other < len(P.flown):
        return None
    A, B = P.flown[k], P.flown[other]
    if A.region != B.region or A.valley or B.valley:
        return None
    s, o, _ = pair_overlap(P.T, A, B, P.p)
    return (s, o) if np.isfinite(o).any() else None


def part_overlaps(P, parts):
    """[(line, neighbour, distances, shares)] for the neighbours before and after each stretch."""
    out = []
    for k, i0, i1 in parts:
        s = P.flown[k].s
        for other in (k - 1, k + 1):
            got = line_overlap(P, k, other)
            if got is None:
                continue
            m = (got[0] >= s[i0] - 1e-6) & (got[0] <= s[i1] + 1e-6)
            if np.isfinite(got[1][m]).any():
                out.append((k, other, got[0][m], got[1][m]))
    return out


def track(P, pieces):
    """Altitude profile along pieces of a scan: (distance, ground, altitude, which samples are on
    a line rather than in a turn), and where each line starts {line: distance}."""
    d, g, z, on, starts = [], [], [], [], {}
    at = 0.0
    for q in pieces:
        xy = q["xy"]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        d.append(at + s)
        g.append(P.T.h(xy[:, 0], xy[:, 1]))
        z.append(np.asarray(q["z"], float))
        on.append(np.full(len(s), q["kind"] == "line"))
        if q["kind"] == "line":
            starts[q["line"]] = at
        at += s[-1]
    return tuple(np.concatenate(a) for a in (d, g, z, on)), starts


def describe(P, scan, pieces=None):
    """Everything the viewer shows about a scan, or about some of its pieces."""
    whole = pieces is None
    pieces = scan["pieces"] if whole else pieces
    parts = stretches(dict(pieces=pieces))
    (d, g, z, on), starts = track(P, pieces)
    agl = (z - g)[on]
    lens = [P.flown[k].s[i1] - P.flown[k].s[i0] for k, i0, i1 in parts]
    speeds = [P.flown[k].prof["v"] for k, _, _ in parts]
    line_time = float(sum(a / v for a, v in zip(lens, speeds)))
    cells, own = part_density(P, parts)
    total = P.density["rho"][cells]
    overlaps = part_overlaps(P, parts)
    lows = [float(np.nanmin(o)) for _, _, _, o in overlaps]
    lift = [(calm.changes(q["z"], q["v"], P.p.du), calm.figures(q["z"], q["v"], P.p.du))
            for q in pieces if q["kind"] == "line"]
    peak = max((float(np.abs(a).max()) for _, (_, a) in lift if len(a)), default=0.0)
    kinds = [k for q in pieces if q["kind"] == "line" for k in q["kinds"]]
    n = max(1, len(kinds))
    return dict(
        lines=[k + 1 for k, _, _ in parts], starts={k: starts[k] - float(P.flown[k].s[i0]) for k, i0, _ in parts}, length=float(sum(lens)),
        time=scan["time"] if whole else line_time, line_time=line_time,
        speed=(min(speeds), max(speeds)),
        altitude=(float(z[on].min()), float(z[on].max())),
        agl=(float(agl.min()), float(agl.mean()), float(agl.max())),
        changes=sum(c for (c, _), _ in lift), az_max=peak,
        vz=(min(float(w.min()) for _, (w, _) in lift), max(float(w.max()) for _, (w, _) in lift)),
        level=kinds.count("F") / n, climb=kinds.count("C") / n, descent=kinds.count("D") / n,
        overlap=min(lows) if lows else None, overlaps=overlaps,
        area=len(cells) * P.p.dens_cell ** 2,
        density=float(np.median(own)) if len(own) else 0.0,
        share_alone=float((own >= P.p.rho).mean()) if len(own) else 0.0,
        share_all=float((total >= P.p.rho).mean()) if len(own) else 0.0,
        cells=cells, own=own, profile=(d, g, z, on))
