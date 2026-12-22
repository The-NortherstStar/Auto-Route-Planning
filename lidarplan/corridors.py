"""Side valleys. A valley that runs across the lines and is deeper than the height band forces
each line to dive in and climb out, or to pass far above its floor. Here such a valley gets a line
of its own along its floor, and the lines that cross it may stay high over it."""
import heapq
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import LineString
from shapely.ops import unary_union

from .lines import make_line, resample, smooth_curvature
from .progress import check

CATCHMENT = 4e4         # a stream starts where this much ground drains [m2]
MIN_LENGTH = 150.0      # shortest valley worth a line [m]
HALF_WIDTH = 80.0       # corridor on each side of the valley floor [m]
RIM = 150.0             # how far to look for the valley's rims [m]
OVER = 5.0              # act only where a line passes this far above the AGL ceiling [m]
LIFT = 250.0            # how much higher crossing lines may fly over a corridor [m]
ENDS = 60.0             # run-out at both ends of a valley line [m]


def drainage(z):
    """Flood the grid from its edge inwards, lowest cell first. Returns for every cell the cell
    it drains to (-1 at the edge) and the number of cells draining through it."""
    ny, nx = z.shape
    flat = z.ravel().tolist()
    down = np.full(ny * nx, -1)
    seen = np.zeros(ny * nx, bool)
    heap = []
    edge = np.zeros(z.shape, bool)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    for i in np.flatnonzero(edge):
        heap.append((flat[i], int(i)))
        seen[i] = True
    heapq.heapify(heap)
    order = []
    around = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while heap:
        level, i = heapq.heappop(heap)
        order.append(i)
        if len(order) % 20000 == 0:
            check()
        y, x = divmod(i, nx)
        for dy, dx in around:
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx:
                j = yy * nx + xx
                if not seen[j]:
                    seen[j] = True
                    down[j] = i
                    heapq.heappush(heap, (max(flat[j], level + 1e-4), j))
    size = np.ones(ny * nx)
    for i in reversed(order):
        if down[i] >= 0:
            size[down[i]] += size[i]
    return down, size


def find_valleys(T, lines, poly, p):
    """Side valleys the lines cross too high: list of centre lines (n, 2), downstream."""
    step = max(1, int(round(10.0 / T.res)))
    z = T.z[::step, ::step]
    res = T.res * step
    ny, nx = z.shape
    down, size = drainage(z)
    i = np.flatnonzero((size * res ** 2 >= CATCHMENT) & (down >= 0))
    pos = np.column_stack([T.x0 + (np.arange(ny * nx) % nx) * res, T.y0 + (np.arange(ny * nx) // nx) * res])
    i = i[contains_xy(poly.buffer(30), pos[i, 0], pos[i, 1])]
    if not len(i):
        return []
    # direction: towards the point 80 m downstream
    far = i.copy()
    for _ in range(int(round(80.0 / res))):
        far = np.where(down[far] >= 0, down[far], far)
    d = pos[far] - pos[i]
    ang = np.arctan2(d[:, 1], d[:, 0])
    # depth: the lower of the two rims, above the floor
    t = np.arange(res, RIM + 1, res)
    rims = []
    for side in (1, -1):
        a = ang + side * math.pi / 2
        rims.append(T.h(pos[i, 0, None] + np.cos(a)[:, None] * t, pos[i, 1, None] + np.sin(a)[:, None] * t).max(axis=1))
    depth = np.minimum(*rims) - z.ravel()[i]
    # angle to the nearest line
    xy = np.vstack([L.xy for L in lines])
    tan = np.vstack([np.gradient(L.xy, axis=0) for L in lines])
    agl = np.concatenate([L.z - L.g for L in lines])
    tree = cKDTree(xy)
    _, j = tree.query(pos[i])
    cross = np.degrees(np.abs((ang - np.arctan2(tan[j, 1], tan[j, 0]) + math.pi / 2) % math.pi - math.pi / 2))
    good = set(i[(depth >= p.cor_depth) & (cross >= p.cor_angle)].tolist())
    # follow each valley down from its heads, over gaps of up to 50 m
    fed = {int(down[k]) for k in good}
    chains = []
    for head in sorted(good - fed):
        chain, k, gap = [head], int(down[head]), []
        while k >= 0 and len(gap) <= 50.0 / res:
            gap.append(k)
            if k in good:
                chain += gap
                gap = []
            k = int(down[k])
        chains.append(chain)
    out = []
    used = set()
    for chain in sorted(chains, key=len, reverse=True):
        keep = []
        for k in chain:                                     # stop where a longer valley is joined
            if k in used:
                break
            keep.append(k)
        c = pos[keep]
        if len(c) < 3 or np.hypot(*np.diff(c, axis=0).T).sum() < MIN_LENGTH:
            continue
        used.update(keep)
        near = np.unique(np.concatenate([np.asarray(q, int) for q in tree.query_ball_point(c, 20.0)]))
        if len(near) and agl[near].max() > p.hhi + OVER:
            out.append(c)
    return out


def valley_track(c, p):
    """Flyable ground track along a valley's centre line, with run-out at both ends."""
    c = np.column_stack([ndimage.gaussian_filter1d(c[:, k], 3, mode="nearest") for k in (0, 1)])
    a, b = c[0] - c[min(5, len(c) - 1)], c[-1] - c[max(-6, -len(c))]
    c = np.vstack([c[0] + a / np.linalg.norm(a) * ENDS, c, c[-1] + b / np.linalg.norm(b) * ENDS])
    return resample(smooth_curvature(c, min(p.rmin, 150.0)), p.du)


def add_corridors(T, lines, poly, p, v, log=print):
    """New line list with a line along each side valley (inserted later, by turn time) and the
    crossing lines freed from the ceiling over it. Returns (lines, valley lines)."""
    valleys = find_valleys(T, lines, poly, p)
    extra = []
    for c in valleys:
        L = make_line(T, valley_track(c, p), poly, p, v, valley=True)
        if L is not None:
            extra.append((L, LineString(c).buffer(HALF_WIDTH)))
    if not extra:
        log("Side valleys: none that the lines cross too high")
        return lines, []
    zone = unary_union([g for _, g in extra])
    out = []
    for L in lines:
        over = contains_xy(zone, L.xy[:, 0], L.xy[:, 1])
        if not over.any():
            out.append(L)
            continue
        over = ndimage.binary_dilation(over, iterations=4)
        M = make_line(T, L.xy, poly, p, L.prof["v"], c=L.c, region=L.region,
                      floor=np.where(over, L.g + p.hlo, L.z - 0.05),         # elsewhere never lower than before
                      ceil=np.where(over, L.g + p.hhi + LIFT, np.maximum(L.g + p.hhi, L.z + 0.2)))
        out.append(L if M is None or M.prof["v"] < L.prof["v"] - 1e-9 else M)
    log(f"Side valleys: {len(extra)} lines added")
    return out, [L for L, _ in extra]


def insert_lines(lines, extra, p, turn_between, flight):
    """Put each extra line into the flight order where it adds the least turn time."""
    lines = list(lines)

    def turn(A, B):
        return min(turn_between(flight(A, a, p), flight(B, b, p), p)["time"] for a in (0, 1) for b in (0, 1))
    for L in extra:
        check()
        cost = []
        for i in range(len(lines) + 1):
            c = 0.0
            if i > 0:
                c += turn(lines[i - 1], L)
            if i < len(lines):
                c += turn(L, lines[i])
            if 0 < i < len(lines):
                c -= turn(lines[i - 1], lines[i])
            cost.append(c)
        lines.insert(int(np.argmin(cost)), L)
    return lines
