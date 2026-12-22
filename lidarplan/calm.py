"""Calm lift: the altitude profile with the least change of vertical speed.

A steady climb does not disturb the IMU; changing the vertical speed does. So a line does not
follow the ground: anywhere inside a band around the desired height is equally good, and within
that band the profile changes its vertical speed as little as possible, never faster than a set
vertical acceleration.

The altitude is a quadratic spline over the distance flown, so vertical speed is continuous and
vertical acceleration is constant between knots. Minimising the summed size of the changes in
vertical speed is a linear program, solved exactly. The AGL floor is never broken. The ceiling
(top of the band, and the MTA limit) gives way only where no flyable profile fits, and is flagged.

MTA zones: a pulse that returns after the next one was sent has an ambiguous range. The first zone
ends at c / (2 x pulse rate). `mta_ceiling` is the altitude above which some beam of the fan would
reach ground beyond it."""
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, identity, vstack

from .progress import check

C_AIR = 299_702_547.0       # speed of light in air [m/s]
KNOT = 25.0                 # knot spacing [m]
STEADY = 0.05               # vertical speeds closer to zero than this count as level [m/s]
QUIET = 0.02                # vertical accelerations below this count as steady [m/s2]


def mta_range(p):
    """Longest range that stays in the first MTA zone, with the safety margin [m]."""
    return C_AIR / (2.0 * p.fp) * (1.0 - p.mta_margin)


def mta_ceiling(T, xy, nrm, g, p):
    """Highest altitude at each sample from which every beam of the scan fan meets the ground
    within the first MTA zone. Ground hidden behind nearer ground does not count."""
    R = mta_range(p)
    ta = math.tan(p.alpha)
    d = np.arange(5.0, R * 1.6, 5.0)
    out = np.full(len(xy), np.inf)
    every = 4
    i = np.arange(0, len(xy), every)
    for side in (1.0, -1.0):
        x = xy[i, 0, None] + side * nrm[i, 0, None] * d
        y = xy[i, 1, None] + side * nrm[i, 1, None] * d
        h = T.h(x, y)
        # seen from the desired height: the angle from straight down must keep growing
        drop = np.maximum(g[i, None] + p.h - h, 1e-3)
        ang = np.arctan2(d, drop)
        seen = ang >= np.maximum.accumulate(ang, axis=1) - 1e-9
        # beyond R sin(alpha) a point enters the fan only at a range that is already too long
        top = h + np.where(d <= R * math.sin(p.alpha), np.sqrt(np.maximum(R * R - d * d, 0.0)), d / ta)
        low = np.where(seen, top, np.inf).min(axis=1)
        out[i] = np.minimum(out[i], low)
    out[i] = np.minimum(out[i], g[i] + R)
    s = np.arange(len(xy))
    # between the samples looked at, take the lower neighbour
    return np.minimum(out[i][np.minimum(s // every, len(i) - 1)], out[i][np.minimum(s // every + 1, len(i) - 1)])


def _basis(n, du):
    """Quadratic B-spline basis over n samples: (matrix samples x controls, knot spacing)."""
    length = (n - 1) * du
    m = max(1, int(round(length / KNOT)))
    ds = length / m
    u = np.arange(n) * du / ds
    k = np.minimum(u.astype(int), m - 1)
    t = u - k
    r = np.arange(n)
    B = coo_matrix((np.concatenate([0.5 * (1 - t) ** 2, 0.5 + t - t * t, 0.5 * t * t]),
                    (np.concatenate([r, r, r]), np.concatenate([k, k + 1, k + 2]))), shape=(n, m + 2)).tocsr()
    return B, ds


def _diff(n):
    return diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1))


# Prices, all against a change of vertical speed of 1 m/s. A metre is the average over the line.
BAND = 20.0                 # per metre above the height band
MTA = 1.0                   # per metre above the MTA limit
NEAR = 0.02                 # per metre away from the desired height: only breaks ties
BLOCK = 4                   # samples per ceiling test


def solve(L, U, cap, target, v, p):
    """The calmest profile above L, and below U and cap where possible, flown at v m/s.
    Returns the altitude per sample, or None. L holds everywhere; U and cap have a price."""
    check()
    n = len(L)
    B, ds = _basis(n, p.du)
    m = B.shape[1]
    q = m - 2
    D1, D2 = _diff(m - 1), _diff(m - 2) @ _diff(m - 1)
    at = np.arange(0, n, BLOCK)
    f = len(at)
    Z = lambda r, c: csr_matrix((r, c))                                      # noqa: E731
    low = np.minimum.reduceat
    # unknowns: controls c | size t of each change of slope | distance e from the desired height |
    # metres x above the band | metres w above the MTA limit
    blocks = [
        ([-B, Z(n, q), Z(n, 3 * f)], -(L + 0.05)),
        ([D2, -identity(q), Z(q, 3 * f)], np.zeros(q)),
        ([-D2, -identity(q), Z(q, 3 * f)], np.zeros(q)),
        ([D1, Z(m - 1, q), Z(m - 1, 3 * f)], np.full(m - 1, p.wup / v * ds)),
        ([-D1, Z(m - 1, q), Z(m - 1, 3 * f)], np.full(m - 1, p.wdn / v * ds)),
        ([B[at], Z(f, q), -identity(f), Z(f, 2 * f)], target[at]),
        ([-B[at], Z(f, q), -identity(f), Z(f, 2 * f)], -target[at]),
        ([B[at], Z(f, q), Z(f, f), -identity(f), Z(f, f)], low(U, at) - 0.05),
    ]
    if cap is not None:
        blocks.append(([B[at], Z(f, q), Z(f, 2 * f), -identity(f)], low(cap, at)))
    A = vstack([hstack(r) for r, _ in blocks]).tocsr()
    b = np.concatenate([r for _, r in blocks])
    top = p.azmax * (ds / v) ** 2
    bounds = [(None, None)] * m + [(0, top)] * q + [(0, None)] * (3 * f)
    w = np.ones(q)
    z = None
    for _ in range(2):              # the second round favours few changes over many small ones
        cost = np.concatenate([np.zeros(m), w * v / ds, np.full(f, NEAR / f), np.full(f, BAND / f), np.full(f, MTA / f)])
        r = linprog(cost, A, b, bounds=bounds, method="highs")
        if r.status != 0:
            return z
        z = B @ r.x[:m]
        dv = np.abs(np.diff(r.x[:m], 2)) * v / ds                            # [m/s] per knot
        w = 0.5 + 0.15 / (dv + 0.05) / 2
    return z


def figures(z, v, du):
    """(vertical speed, vertical acceleration) per step, at v m/s along the ground."""
    vz = np.diff(z) / du * v
    k = max(1, int(round(10.0 / du)))
    # over 10 m: finer than the knots, coarse enough to be free of rounding
    a = np.zeros(len(vz))
    if len(vz) > k:
        d = (vz[k:] - vz[:-k]) * v / (k * du)
        a[k // 2:k // 2 + len(d)] = d
    return vz, a


def changes(z, v, du):
    """Number of times the vertical speed is changed, and the summed size of the changes [m/s]."""
    vz, a = figures(z, v, du)
    busy = np.concatenate([[0], (np.abs(a) > QUIET).astype(int), [0]])
    return int((np.diff(busy) == 1).sum()), float(np.abs(np.diff(vz)).sum())


def profile(g, p, v, floor=None, ceil=None, cap=None):
    """Altitude profile of a line at speed v (or slower, where the ground needs it)."""
    L = g + p.hlo if floor is None else np.maximum(g + p.hlo, floor)
    U = g + p.hhi if ceil is None else np.maximum(ceil, L + 0.2)
    if cap is not None:
        cap = np.maximum(cap, L)            # lower than the floor cannot be asked for
    target = g + p.h if floor is None else L + (p.h - p.hlo)

    def over(z):
        return float(np.maximum(z - U, 0).max())
    z, rule = solve(L, U, cap, target, v, p), "R1"
    if v > p.vmin and (z is None or over(z) > 0.5):       # slower = steeper lines are flyable
        slow = solve(L, U, cap, target, p.vmin, p)
        if slow is not None and (z is None or over(slow) < over(z) - 0.5):
            z, v, rule = slow, p.vmin, "R2"
    if z is None:
        return None
    flags = []
    if over(z) > 0.5:
        i = np.flatnonzero(z > U + 0.5)
        flags.append(dict(rule="R4", s0=float(i[0] * p.du), s1=float(i[-1] * p.du), max_agl=round(float((z - g).max()), 1),
                          text=f"too steep for the height band: up to {(z - g).max():.0f} m above ground"))
    return describe(dict(z=z, rule=rule, flags=flags), g, v, p)


def mta_share(T, lines, p, every=8):
    """Share of the pulses fired over the polygon whose ground is beyond the first MTA zone (with
    the margin), per line."""
    R = mta_range(p)
    ang = np.linspace(-p.alpha, p.alpha, 41)
    r = np.arange(10.0, 2.5 * R, 5.0)
    out = []
    for L in lines:
        if L._mta is not None:
            out.append(L._mta)
            continue
        check()
        i = np.flatnonzero(L.inP)[::every]
        if not len(i):
            L._mta = 0.0
            out.append(0.0)
            continue
        far = 0
        for a in ang:
            x = L.xy[i, 0, None] + L.nrm[i, 0, None] * math.sin(a) * r
            y = L.xy[i, 1, None] + L.nrm[i, 1, None] * math.sin(a) * r
            hit = L.z[i, None] - math.cos(a) * r <= T.h(x, y)
            far += int((np.where(hit.any(axis=1), r[hit.argmax(axis=1)], np.inf) > R).sum())
        L._mta = far / (len(i) * len(ang))
        out.append(L._mta)
    return np.array(out)


def describe(prof, g, v, p):
    """Fill in what follows from the altitudes and the speed."""
    z = prof["z"]
    vz, a = figures(z, v, p.du)
    n, total = changes(z, v, p.du)
    prof.update(v=v, kinds=["F" if abs(w) < STEADY else "C" if w > 0 else "D" for w in vz], links=2 * n + 1,
                changes=n, vz_total=total, az_max=float(np.abs(a).max()) if len(a) else 0.0,
                agl_min=float((z - g).min()), agl_max=float((z - g).max()), shortest_flat=math.inf)
    return prof


def reverse(prof, g, p):
    """The same altitudes flown the other way, or None if the climb rates do not allow it."""
    z, v = prof["z"][::-1].copy(), prof["v"]
    vz, _ = figures(z, v, p.du)
    if vz.max() > p.wup + 0.01 or -vz.min() > p.wdn + 0.01:
        return None
    return describe(dict(z=z, rule=prof["rule"], flags=[dict(f) for f in prof["flags"]]), g[::-1], v, p)
