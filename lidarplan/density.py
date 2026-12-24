"""Step 5 (Paper C §6): predicted density on a grid, per-line steady-speed repair,
re-profiling of slowed lines above their old profile."""
import math

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from . import calm
from .profile import floor01
from .lines import facing_cosine, pair_overlap, turn_rate
from .progress import check


def cell_grid(poly, step):
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    X, Y = np.meshgrid(xs, ys)
    inside = contains_xy(poly, X, Y)
    return X, Y, inside


def beam(T, L, Q, j, p, n_occ=12):
    """How line L sees the ground points Q (n, 3) from its samples j (one per point): arrays R
    (range), angle (off the vertical), cosi (cosine of incidence), spread (how far a bend pulls
    the scan lines apart), the tests facing, in_fan, in_range and clear (line of sight), and
    val, the density at 1 m/s (fp cos i / (2 alpha R spread)) before the tests."""
    P3 = np.column_stack([L.xy[j], L.z[j]])
    vec = Q - P3
    R = np.linalg.norm(vec, axis=1)
    hd = np.hypot(vec[:, 0], vec[:, 1])
    dz = -vec[:, 2]
    angle = np.arctan2(hd, np.maximum(dz, 1e-9))
    cosi = facing_cosine(T, vec, R, Q)
    # In a bend the scan lines fan out on the outer side and crowd on the inner side
    t = np.gradient(L.xy, axis=0)[j]
    left = (t[:, 0] * vec[:, 1] - t[:, 1] * vec[:, 0]) / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)
    spread = np.maximum(1.0 - turn_rate(L.xy)[j] * left, 0.25)
    # occlusion: march the ray, ignore the last 8% next to the target
    ts = np.linspace(0.05, 0.92, n_occ)
    px = P3[:, None, 0] + vec[:, None, 0] * ts
    py = P3[:, None, 1] + vec[:, None, 1] * ts
    pz = P3[:, None, 2] + vec[:, None, 2] * ts
    return dict(R=R, angle=angle, cosi=cosi, spread=spread, facing=cosi > 0,
                in_fan=(dz > 0) & (angle <= p.alpha + 1e-6), in_range=R <= p.rmax,
                clear=~(T.h(px, py) > pz + 0.5).any(axis=1),
                val=p.fp * cosi / (2 * p.alpha * np.maximum(R, 1e-9)) / spread)


def line_contrib(T, L, cells, p, n_occ=12, with_sample=False):
    """Density from line L at speed 1 m/s for each cell it sees (see beam), with a line-of-sight
    check. Returns (cell indices, values), plus the index of the line sample nearest each cell
    when with_sample is set."""
    check()
    tree = cKDTree(L.xy)
    reach = p.rmax * math.sin(p.alpha) + 5
    d, j = tree.query(cells[:, :2], distance_upper_bound=reach)
    ok = np.isfinite(d) & (j > 0) & (j < len(L.xy) - 1)
    idx = np.where(ok)[0]
    if not len(idx):
        return (idx, np.zeros(0), idx) if with_sample else (idx, np.zeros(0))
    j = j[idx]
    b = beam(T, L, cells[idx], j, p, n_occ)
    keep = b["in_fan"] & b["in_range"] & b["clear"]
    if with_sample:
        return idx[keep], b["val"][keep], j[keep]
    return idx[keep], b["val"][keep]


def contribution(T, L, cells, p):
    """line_contrib with the sample index, remembered on the line until its profile changes."""
    if L._contrib is None or L._contrib[0] is not cells:
        L._contrib = (cells, line_contrib(T, L, cells, p, with_sample=True))
    return L._contrib[1]


def compute_density(T, lines, cells, speeds, p):
    contrib = [contribution(T, L, cells, p)[:2] for L in lines]
    rho = np.zeros(len(cells))
    for (ix, val), v in zip(contrib, speeds):
        rho[ix] += val / v
    return rho, contrib


def repair_speeds(lines, contrib, ncell, p, log=print):
    """Paper C §6: lower each line's one steady speed where that fixes its short cells."""
    v = np.array([L.prof["v"] for L in lines], float)
    for _ in range(30):
        rho = np.zeros(ncell)
        for (ix, val), vk in zip(contrib, v):
            rho[ix] += val / vk
        changed = False
        for k, (ix, val) in enumerate(contrib):
            r = rho[ix] / p.rho
            fix = (r < 1) & (r >= p.vmin / v[k]) & (val > 0)
            if fix.any():
                nv = max(p.vmin, floor01(v[k] * r[fix].min()))
                if nv < v[k] - 1e-9:
                    v[k] = nv
                    changed = True
        if not changed:
            break
    return v


def reprofile_slowed(T, lines, new_v, p, log=print):
    """Re-solve each slowed line at its new speed, never lower than its old profile minus
    a small slack (0, 2, 4, 6 m): smallest slack with links <= old+2 and flats >= 50 m."""
    slack_used = {}
    for k, L in enumerate(lines):
        if new_v[k] >= L.prof["v"] - 1e-9:
            continue
        old = L.prof
        if p.calm:                          # slower only makes the same altitudes calmer
            L.prof = calm.describe(dict(old), L.g, float(new_v[k]), p)
            log(f"Line {k+1} slowed to {new_v[k]:.1f} m/s")
            continue
        chosen = None
        for slack in (0, 2, 4, 6):
            pr = L.solve(p, new_v[k], floor=old["z"] - slack, min_flat=50.0)
            if pr is not None and pr["links"] <= old["links"] + 2:
                chosen, slack_used[k] = pr, (slack, old["z"])
                break
        if chosen is None:
            chosen = L.solve(p, new_v[k], floor=old["z"])
            slack_used[k] = (0, old["z"])
        if chosen is not None:
            chosen["flags"] = old.get("flags", []) + chosen.get("flags", [])
            L.prof = chosen
            log(f"Line {k+1} slowed to {chosen['v']:.1f} m/s, re-profiled with {slack_used[k][0]} m slack, {chosen['links']} links")
    return slack_used


def restore_overlaps(T, lines, slack_used, p, log=print):
    for k in range(len(lines) - 1):
        if lines[k].region != lines[k + 1].region or lines[k].valley or lines[k + 1].valley:
            continue
        s, o, _ = pair_overlap(T, lines[k], lines[k + 1], p)
        if np.isfinite(o).any() and np.nanmin(o) < p.omega:
            for m in (k, k + 1):
                if m in slack_used and slack_used[m][0] > 0:
                    pr = lines[m].solve(p, lines[m].prof["v"], floor=slack_used[m][1])
                    if pr is not None:
                        pr["flags"] = lines[m].prof.get("flags", [])
                        lines[m].prof = pr
                        slack_used[m] = (0, slack_used[m][1])
                        log(f"Line {m+1}: full floor restored to keep overlap with its neighbour")
