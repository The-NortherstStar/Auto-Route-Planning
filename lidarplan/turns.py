"""Step 6 (Paper C §7): line directions by a two-state dynamic program and Dubins turns."""
import math

import numpy as np

from .profile import solve_line

TWO_PI = 2 * math.pi


def mod2pi(a):
    return a % TWO_PI


def dubins(q0, q1, r):
    """Shortest Dubins path. Returns (length, word, (t, p, q)) with t,p,q normalised by r."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy)
    d = D / r
    th = mod2pi(math.atan2(dy, dx)) if D > 1e-9 else 0.0
    a = mod2pi(q0[2] - th)
    b = mod2pi(q1[2] - th)
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    c_ab = math.cos(a - b)
    out = []
    # LSL
    p2 = 2 + d * d - 2 * c_ab + 2 * d * (sa - sb)
    if p2 >= 0:
        t1 = math.atan2(cb - ca, d + sa - sb)
        out.append(("LSL", mod2pi(-a + t1), math.sqrt(p2), mod2pi(b - t1)))
    # RSR
    p2 = 2 + d * d - 2 * c_ab + 2 * d * (sb - sa)
    if p2 >= 0:
        t1 = math.atan2(ca - cb, d - sa + sb)
        out.append(("RSR", mod2pi(a - t1), math.sqrt(p2), mod2pi(-b + t1)))
    # LSR
    p2 = -2 + d * d + 2 * c_ab + 2 * d * (sa + sb)
    if p2 >= 0:
        pp = math.sqrt(p2)
        t2 = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, pp)
        out.append(("LSR", mod2pi(-a + t2), pp, mod2pi(-mod2pi(b) + t2)))
    # RSL
    p2 = d * d - 2 + 2 * c_ab - 2 * d * (sa + sb)
    if p2 >= 0:
        pp = math.sqrt(p2)
        t2 = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, pp)
        out.append(("RSL", mod2pi(a - t2), pp, mod2pi(b - t2)))
    # RLR
    tmp = (6 - d * d + 2 * c_ab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        pp = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + mod2pi(pp / 2))
        out.append(("RLR", t, pp, mod2pi(a - b - t + mod2pi(pp))))
    # LRL
    tmp = (6 - d * d + 2 * c_ab + 2 * d * (-sa + sb)) / 8
    if abs(tmp) <= 1:
        pp = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + pp / 2)
        out.append(("LRL", t, pp, mod2pi(mod2pi(b) - a - t + mod2pi(pp))))
    w, t, pp, q = min(out, key=lambda o: o[1] + o[2] + o[3])
    return (t + pp + q) * r, w, (t, pp, q)


def dubins_sample(q0, r, word, tpq, step=2.0):
    x, y, th = q0
    pts = [(x, y)]
    for seg, ln in zip(word, tpq):
        L = ln * r
        n = max(1, int(math.ceil(L / step)))
        ds = L / n
        for _ in range(n):
            if seg == "S":
                x += ds * math.cos(th)
                y += ds * math.sin(th)
            else:
                sgn = 1 if seg == "L" else -1
                dth = sgn * ds / r
                x += r * sgn * (math.sin(th + dth) - math.sin(th))
                y += r * sgn * (-math.cos(th + dth) + math.cos(th))
                th += dth
            pts.append((x, y))
    return np.array(pts)


def heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def flight(L, direction, prof):
    """A line as flown: arrays in flight order."""
    xy = L.xy if direction == 0 else L.xy[::-1]
    g = L.g if direction == 0 else L.g[::-1]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return dict(xy=xy, g=g, z=prof["z"], kinds=prof["kinds"], v=prof["v"], s=s, links=prof["links"],
                prof=prof, dir=direction)


def both_directions(L, p):
    fwd = L.prof
    rev = solve_line(L.g[::-1].copy(), p, L.prof["v"], refine=True)
    if rev is None:
        rev = dict(fwd)
        rev["z"] = fwd["z"][::-1]
        rev["kinds"] = [{"C": "D", "D": "C"}.get(k, k) for k in fwd["kinds"][::-1]]
    rev.setdefault("flags", [])
    return [fwd, rev]


def turn_between(fa, fb, p):
    q0 = (*fa["xy"][-1], heading(fa["xy"][-2], fa["xy"][-1]))
    q1 = (*fb["xy"][0], heading(fb["xy"][0], fb["xy"][1]))
    length, word, tpq = dubins(q0, q1, p.rt)
    dz = fb["z"][0] - fa["z"][-1]
    t_h = length / min(fa["v"], fb["v"])
    t_v = max(dz, 0) / p.wup + max(-dz, 0) / p.wdn
    return dict(length=length, word=word, tpq=tpq, q0=q0, dz=dz, time=max(t_h, t_v), t_h=t_h, t_v=t_v)


def order_and_turns(T, lines, p, log=print):
    """Two-state DP over directions; returns the unrolled path (lines and turns with times)."""
    profs = [both_directions(L, p) for L in lines]
    fl = [[flight(L, d, profs[k][d]) for d in (0, 1)] for k, L in enumerate(lines)]
    n = len(lines)
    cost = np.array([[f["links"] * 1e-3 for f in fl[0]]])
    back = []
    turns = {}
    for k in range(1, n):
        row = np.full(2, np.inf)
        bk = np.zeros(2, int)
        for d in (0, 1):
            for dp_ in (0, 1):
                tr = turn_between(fl[k - 1][dp_], fl[k][d], p)
                turns[(k, dp_, d)] = tr
                c = cost[-1][dp_] + tr["time"] + fl[k][d]["links"] * 1e-3
                if c < row[d]:
                    row[d], bk[d] = c, dp_
        cost = np.vstack([cost, row])
        back.append(bk)
    d = int(np.argmin(cost[-1]))
    dirs = [d]
    for k in range(n - 1, 0, -1):
        d = int(back[k - 1][d])
        dirs.append(d)
    dirs = dirs[::-1]
    # unroll
    path = []
    t = 0.0
    for k in range(n):
        f = fl[k][dirs[k]]
        if k > 0:
            tr = turns[(k, dirs[k - 1], dirs[k])]
            pts = dubins_sample(tr["q0"], p.rt, tr["word"], tr["tpq"])
            za, zb = path[-1]["z"][-1], f["z"][0]
            frac = np.linspace(0, 1, len(pts))
            zt = za + (zb - za) * frac
            gt = T.h(pts[:, 0], pts[:, 1])
            zt = np.maximum(zt, gt + p.hlo)
            path.append(dict(kind="turn", after=k - 1, xy=pts, z=zt, g=gt, t0=t, t1=t + tr["time"],
                             length=tr["length"], dz=tr["dz"], time=tr["time"], word=tr["word"]))
            t += tr["time"]
        dur = f["s"][-1] / f["v"]
        path.append(dict(kind="line", line=k, dir=dirs[k], xy=f["xy"], z=f["z"], g=f["g"], kinds=f["kinds"],
                         v=f["v"], s=f["s"], links=f["links"], prof=f["prof"], t0=t, t1=t + dur, length=f["s"][-1]))
        t += dur
    line_time = sum(e["time"] if e["kind"] == "turn" else 0 for e in path)
    log(f"Directions chosen; {n} lines, {sum(1 for e in path if e['kind']=='turn')} turns, total {t/60:.1f} min")
    return path
