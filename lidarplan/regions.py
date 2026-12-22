"""Split a polygon where the terrain turns, so that each region gets its own family of lines.

Every cell of a coarse grid gets one of a few line headings. A heading is cheap in a cell when a
line along it could follow the ground there at the fixed climb and descent rates, and changing
heading between neighbouring cells costs `region_cost`. The labelling is improved by
alpha-expansion: repeatedly let any set of cells switch to one heading, the best such set being a
minimum cut (Boykov, Veksler, Zabih 2001)."""
import math

import numpy as np
import rasterio.features
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import unary_union

from .progress import check

CELL = 25.0             # labelling grid [m]
HEADINGS = 12           # line headings, every 15 degrees
CHORD = 400.0           # length of the test line through each cell [m]
HALF_WIDTH = 150.0      # regions thinner than twice this are dissolved [m]
MIN_AREA = 0.25e6       # and so are regions smaller than this [m2]
_UNIT = 1000            # capacities are whole numbers of 1/1000


def heading_costs(T, xs, ys, p):
    """Cost of each heading at the points xs, ys: array (points, HEADINGS). The main part is how
    many tens of metres a line would leave the height band; a small slope term settles flats."""
    t = np.arange(-CHORD / 2, CHORD / 2 + 1, 20.0)
    ahead = t[None, :] - t[:, None]
    pairs = ahead > 0
    band = p.hhi - p.hlo
    smooth = ndimage.gaussian_filter(T.z, 40.0 / T.res, mode="nearest")
    gy, gx = np.gradient(smooth, T.res)
    at = [(ys - T.y0) / T.res, (xs - T.x0) / T.res]
    gx, gy = (ndimage.map_coordinates(g, at, order=1, mode="nearest") for g in (gx, gy))
    out = np.empty((len(xs), HEADINGS))
    for k in range(HEADINGS):
        check()
        a = math.pi * k / HEADINGS
        g = T.h(xs[:, None] + math.cos(a) * t, ys[:, None] + math.sin(a) * t)
        rise = (g[:, None, :] - g[:, :, None])[:, pairs]
        excess = np.maximum(rise - ahead[pairs] * p.wup / p.vmin, -rise - ahead[pairs] * p.wdn / p.vmin)
        along = np.abs(gx * math.cos(a) + gy * math.sin(a))
        out[:, k] = np.maximum(excess.max(axis=1) - band, 0.0) / 10.0 + np.minimum(along, 0.6) ** 2
    return out


def _switch_set(keep, switch, pairs, w_kk, w_ks, w_sk):
    """Cells that should switch label: minimum of sum(keep or switch cost per cell) + pair costs
    (both keep, first keeps, second keeps; both switching is free), found as a minimum cut."""
    n = len(keep)
    a, b = pairs
    c0, c1 = keep.astype(np.int64), switch.astype(np.int64)
    c1 = c1 + np.bincount(a, w_sk - w_kk, n).astype(np.int64) - np.bincount(b, w_sk, n).astype(np.int64)
    link = w_ks + w_sk - w_kk                       # >= 0 for this model
    low = np.minimum(c0, c1)
    src, dst = n, n + 1
    cells = np.arange(n)
    rows = np.concatenate([np.full(n, src), cells, a])
    cols = np.concatenate([cells, np.full(n, dst), b])
    caps = np.concatenate([c1 - low, c0 - low, link])
    use = caps > 0
    G = coo_matrix((caps[use].astype(np.int32), (rows[use], cols[use])), shape=(n + 2, n + 2)).tocsr()
    flow = maximum_flow(G, src, dst).flow
    left = G - flow
    left.data[left.data < 0] = 0
    left.eliminate_zeros()
    kept = np.zeros(n + 2, bool)
    kept[breadth_first_order(left, src, return_predecessors=False)] = True
    return ~kept[:n]


def label_cells(cost, inside, border):
    """Heading per cell (grid of ints; -1 outside) minimising cost plus `border` per change."""
    idx = -np.ones(inside.shape, int)
    idx[inside] = np.arange(inside.sum())
    a = np.concatenate([idx[:, :-1].ravel(), idx[:-1].ravel()])
    b = np.concatenate([idx[:, 1:].ravel(), idx[1:].ravel()])
    ok = (a >= 0) & (b >= 0)
    a, b = a[ok], b[ok]
    unit = np.round(np.minimum(cost, 1000.0) * _UNIT).astype(np.int64)
    w = int(round(border * _UNIT))
    n = np.arange(len(unit))

    def energy(lab):
        return int(unit[n, lab].sum()) + w * int((lab[a] != lab[b]).sum())
    lab = np.full(len(unit), int(unit.sum(axis=0).argmin()))      # start from one heading
    best = energy(lab)
    for _ in range(6):
        before = best
        for k in range(unit.shape[1]):
            check()
            go = _switch_set(unit[n, lab], unit[:, k], (a, b), w * (lab[a] != lab[b]),
                             w * (lab[a] != k), w * (lab[b] != k))
            new = np.where(go, k, lab)
            e = energy(new)
            if e < best:
                lab, best = new, e
        if best == before:
            break
    out = -np.ones(inside.shape, int)
    out[inside] = lab
    return out


def _clean(lab, inside):
    """Dissolve thin and small regions into their nearest neighbour. Returns region numbers from
    1 (0 outside)."""
    r = HALF_WIDTH / CELL
    core = np.zeros(lab.shape, int)
    count = 0
    for k in np.unique(lab[inside]):
        m = np.pad(lab == k, 1)
        if not m.all():
            thick = ndimage.distance_transform_edt(m) >= r
            m = m & (ndimage.distance_transform_edt(~thick) <= r) if thick.any() else thick
        parts, n = ndimage.label(m[1:-1, 1:-1])
        for i in range(1, n + 1):
            if (parts == i).sum() * CELL ** 2 >= MIN_AREA:
                count += 1
                core[parts == i] = count
    if count < 2:
        return inside.astype(int)
    near = ndimage.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    return np.where(inside, core[tuple(near)], 0)


def split_polygon(T, poly, p, log=print):
    """Regions of the polygon as a list of polygons (just [poly] when one family fits)."""
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0 - CELL / 2, x1 + CELL, CELL)
    ys = np.arange(y0 - CELL / 2, y1 + CELL, CELL)
    X, Y = np.meshgrid(xs, ys)
    inside = contains_xy(poly.buffer(CELL), X, Y)
    cost = heading_costs(T, X[inside], Y[inside], p)
    region = _clean(label_cells(cost, inside, p.region_cost), inside)
    n = int(region.max())
    if n < 2:
        log("Terrain split: one family of lines fits the whole polygon")
        return [poly]
    tr = from_origin(xs[0] - CELL / 2, ys[-1] + CELL / 2, CELL, CELL)
    shapes = [[] for _ in range(n)]
    for geom, v in rasterio.features.shapes(region[::-1].astype("int32"), transform=tr):
        if v > 0:
            shapes[int(v) - 1].append(shape(geom))
    parts = [unary_union(s).simplify(CELL / 2).buffer(CELL / 2).intersection(poly) for s in shapes]
    # keep each region in one piece: loose bits go to the region they touch most
    out = []
    loose = []
    for g in parts:
        bits = sorted((q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon"), key=lambda q: -q.area)
        if bits:
            out.append(bits[0])
            loose += bits[1:]
    for q in loose + [q for q in _polygons(poly.difference(unary_union(out)))]:
        k = max(range(len(out)), key=lambda i: out[i].buffer(1.0).intersection(q).area)
        u = unary_union([out[k], q.buffer(0.5)]).intersection(poly)
        out[k] = max(_polygons(u), key=lambda s: s.area)
    log("Terrain split: " + ", ".join(f"{g.area / 1e6:.2f} km²" for g in out))
    return out


def _polygons(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1.0]


def order_regions(groups, p, turn_between, flight):
    """Join the line groups of the regions into one flight order: the order of the regions, and
    whether each is flown from its first or its last line, with the least total turn time."""
    if len(groups) < 2:
        return [L for g in groups for L in g]
    ends = {}
    inner = {}
    for i, g in enumerate(groups):
        fl = [[flight(L, d, p) for d in (0, 1)] for L in g]
        for back in (0, 1):
            f = fl[::-1] if back else fl
            M = np.where(np.eye(2) > 0, 0.0, np.inf)     # turn time by (first, last) direction
            for u, v in zip(f, f[1:]):
                check()
                t = np.array([[turn_between(u[a], v[b], p)["time"] for b in (0, 1)] for a in (0, 1)])
                M = (M[:, :, None] + t[None]).min(axis=1)
            inner[i, back], ends[i, back] = M, (f[0], f[-1])
    joint = {}

    def join(a, b):
        if (a, b) not in joint:
            u, v = ends[a][1], ends[b][0]
            joint[a, b] = np.array([[turn_between(u[i], v[j], p)["time"] for j in (0, 1)] for i in (0, 1)])
        return joint[a, b]
    best = (np.inf, None)

    def grow(path, row, left):
        nonlocal best
        if row.min() >= best[0]:
            return
        if not left:
            best = (float(row.min()), path)
            return
        for i in sorted(left):
            for back in (0, 1):
                step = (i, back)
                r = np.zeros(2) if not path else (row[:, None] + join(path[-1], step)).min(axis=0)
                grow(path + [step], (r[:, None] + inner[step]).min(axis=0), left - {i})
    grow([], np.zeros(2), frozenset(range(len(groups))))
    return [L for i, back in best[1] for L in (groups[i][::-1] if back else groups[i])]
