"""Step 5 (Paper C §6): predicted density on a grid, per-line steady-speed repair,
re-profiling of slowed lines above their old profile."""
import math

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from .profile import solve_line, floor01
from .lines import pair_overlap


def cell_grid(poly, step):
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    X, Y = np.meshgrid(xs, ys)
    inside = contains_xy(poly, X, Y)
    return X, Y, inside


def line_contrib(T, L, cells, p, n_occ=12, with_sample=False):
    """Density from line L at speed 1 m/s for each cell (fp cos i / (2 alpha R)), with a
    line-of-sight check. Returns (cell indices, values), plus the index of the line sample
    nearest each cell when with_sample is set."""
    tree = cKDTree(L.xy)
    reach = p.rmax * math.sin(p.alpha) + 5
    d, j = tree.query(cells[:, :2], distance_upper_bound=reach)
    ok = np.isfinite(d) & (j > 0) & (j < len(L.xy) - 1)
    idx = np.where(ok)[0]
    if not len(idx):
        return (idx, np.zeros(0), idx) if with_sample else (idx, np.zeros(0))
    j = j[idx]
    P3 = np.column_stack([L.xy[j], L.z[j]])
    Q = cells[idx]
    vec = Q - P3
    R = np.linalg.norm(vec, axis=1)
    hd = np.hypot(vec[:, 0], vec[:, 1])
    dz = -vec[:, 2]
    fan = (dz > 0) & (np.arctan2(hd, np.maximum(dz, 1e-9)) <= p.alpha + 1e-6) & (R <= p.rmax)
    N = T.normal(Q[:, 0], Q[:, 1])
    cosi = np.abs((vec / np.maximum(R, 1e-9)[:, None] * N).sum(1))
    val = p.fp * cosi / (2 * p.alpha * np.maximum(R, 1e-9))
    # occlusion: march the ray, ignore the last 8% next to the target
    ts = np.linspace(0.05, 0.92, n_occ)
    px = P3[:, None, 0] + vec[:, None, 0] * ts
    py = P3[:, None, 1] + vec[:, None, 1] * ts
    pz = P3[:, None, 2] + vec[:, None, 2] * ts
    vis = ~(T.h(px, py) > pz + 0.5).any(axis=1)
    keep = fan & vis
    if with_sample:
        return idx[keep], val[keep], j[keep]
    return idx[keep], val[keep]


def compute_density(T, lines, cells, speeds, p):
    contrib = [line_contrib(T, L, cells, p) for L in lines]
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
        chosen = None
        for slack in (0, 2, 4, 6):
            pr = solve_line(L.g, p, new_v[k], floor=old["z"] - slack, refine=True, min_flat=50.0)
            if pr is not None and pr["links"] <= old["links"] + 2:
                chosen, slack_used[k] = pr, (slack, old["z"])
                break
        if chosen is None:
            chosen = solve_line(L.g, p, new_v[k], floor=old["z"], refine=True)
            slack_used[k] = (0, old["z"])
        if chosen is not None:
            chosen["flags"] = old.get("flags", []) + chosen.get("flags", [])
            L.prof = chosen
            log(f"Line {k+1} slowed to {chosen['v']:.1f} m/s, re-profiled with {slack_used[k][0]} m slack, {chosen['links']} links")
    return slack_used


def restore_overlaps(T, lines, slack_used, p, log=print):
    for k in range(len(lines) - 1):
        s, o, _ = pair_overlap(T, lines[k], lines[k + 1], p)
        if np.nanmin(o) < p.omega:
            for m in (k, k + 1):
                if m in slack_used and slack_used[m][0] > 0:
                    pr = solve_line(lines[m].g, p, lines[m].prof["v"], floor=slack_used[m][1], refine=True)
                    if pr is not None:
                        pr["flags"] = lines[m].prof.get("flags", [])
                        lines[m].prof = pr
                        slack_used[m] = (0, slack_used[m][1])
                        log(f"Line {m+1}: full floor restored to keep overlap with its neighbour")
