"""Sortie around each mission: vertical take-off at home, terrain-clear transit to the
mission start, IMU runs, the scan window, transit back, vertical landing."""
import math

import numpy as np

from .profile import least_envelope


def rdp(pts, eps):
    """Ramer–Douglas–Peucker on an (n, d) array; returns kept indices."""
    n = len(pts)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        L2 = float((seg ** 2).sum())
        rel = pts[a + 1:b] - pts[a]
        if L2 < 1e-12:
            d = np.linalg.norm(rel, axis=1)
        else:
            t = np.clip((rel @ seg) / L2, 0, 1)
            d = np.linalg.norm(rel - t[:, None] * seg[None, :], axis=1)
        i = int(d.argmax())
        if d[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.where(keep)[0]


def transit_leg(T, A, zA, B, zB, p, step=20.0):
    """Straight leg A->B (xy) from altitude zA to zB, staying transit_clear above ground.
    Altitude is the least profile above the clearance floor with slopes set by the fixed
    rates at transit speed; any extra height needed at either end is gained/lost vertically."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = float(np.hypot(*(B - A)))
    n = max(2, int(math.ceil(d / step)) + 1)
    t = np.linspace(0, 1, n)
    xy = A[None] + t[:, None] * (B - A)[None]
    g = T.h(xy[:, 0], xy[:, 1])
    floor = g + p.transit_clear
    floor[0] = max(floor[0], zA)
    floor[-1] = max(floor[-1], zB)
    du = d / (n - 1) if n > 1 else 1.0
    z = least_envelope(floor, p.wup / p.transit_speed, p.wdn / p.transit_speed, du)
    pts = [(xy[0, 0], xy[0, 1], zA)]
    extra_up = z[0] - zA
    # keep only the shape-changing points
    keep = rdp(np.column_stack([np.arange(n) * du, z]), 1.0)
    for i in keep:
        pts.append((xy[i, 0], xy[i, 1], z[i]))
    pts.append((xy[-1, 0], xy[-1, 1], zB))
    pts = np.array(pts)
    # time: each segment takes the longer of horizontal and vertical time
    tt = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        h = math.hypot(b[0] - a[0], b[1] - a[1])
        dz = b[2] - a[2]
        tt += max(h / p.transit_speed, max(dz, 0) / p.wup + max(-dz, 0) / p.wdn)
    agl = pts[:, 2] - T.h(pts[:, 0], pts[:, 1])
    return dict(pts=pts, time=tt, dist=d, extra_vertical_climb=max(0.0, extra_up), min_agl=float(agl.min()))


def build_sorties(T, home_xy, path, split_res, p):
    L = [e for e in path if e["kind"] == "line"]
    turns = {e["after"]: e for e in path if e["kind"] == "turn"}
    gH = float(T.h(np.array(home_xy[0]), np.array(home_xy[1])))
    z_to = gH + p.takeoff_climb
    budget = p.endurance_min * 60 * (1 - p.reserve)
    sorties = []
    for mi, m in enumerate(split_res["missions"]):
        segs = []
        # scan segments: strips and the turns between them
        for (k, s0, s1, turn_follows) in m["strips"]:
            e = L[k]
            i0 = int(np.searchsorted(e["s"], s0, side="left"))
            i1 = int(np.searchsorted(e["s"], s1, side="right")) - 1
            i0, i1 = max(0, min(i0, len(e["s"]) - 2)), max(i0 + 1, min(i1, len(e["s"]) - 1))
            segs.append(dict(kind="scan", line=k, i0=i0, i1=i1, s0=s0, s1=s1, v=e["v"]))
            if turn_follows:
                segs.append(dict(kind="turn", after=k))
        first, last = segs[0], segs[-1]
        e0, e1 = L[first["line"]], L[last["line"]]
        p0, z0 = e0["xy"][first["i0"]], e0["z"][first["i0"]]
        h0 = e0["xy"][min(first["i0"] + 4, len(e0["xy"]) - 1)] - p0
        h0 = h0 / (np.linalg.norm(h0) + 1e-9)
        p1, z1 = e1["xy"][last["i1"]], e1["z"][last["i1"]]
        h1 = p1 - e1["xy"][max(last["i1"] - 4, 0)]
        h1 = h1 / (np.linalg.norm(h1) + 1e-9)
        imu_a = p0 - p.imu_run * h0
        imu_b = p1 + p.imu_run * h1
        out = transit_leg(T, home_xy, z_to, imu_a, z0, p)
        back = transit_leg(T, imu_b, z1, home_xy, z_to, p)
        t_takeoff = p.takeoff_climb / p.wup
        t_land = p.takeoff_climb / p.wdn
        t_imu = 2 * p.imu_run / ((first["v"] + last["v"]) / 2)
        total = t_takeoff + out["time"] + t_imu + m["time"] + back["time"] + t_land
        flags = []
        if total > budget:
            flags.append(dict(rule="endurance", text=f"scan {mi+1} needs {total/60:.1f} min with take-off, transit and landing; the battery allows {budget/60:.1f} min"))
        if out["extra_vertical_climb"] > 5:
            flags.append(dict(rule="climb", text=f"scan {mi+1}: extra {out['extra_vertical_climb']:.0f} m vertical climb at home to clear terrain"))
        sorties.append(dict(index=mi + 1, mission=m, segs=segs, out=out, back=back, imu_a=imu_a, imu_b=imu_b,
                            z0=z0, z1=z1, home=home_xy, z_home=gH, z_takeoff=z_to,
                            times=dict(takeoff=t_takeoff, transit_out=out["time"], imu=t_imu, scan=m["time"],
                                       transit_back=back["time"], landing=t_land, total=total, budget=budget),
                            flags=flags, turns=turns))
    return sorties
