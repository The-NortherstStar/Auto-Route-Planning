"""Why one ground cell has the density it has: which lines see it, from where, and what keeps the
others from it. Uses the same formula as the plan itself, so the parts add up to its total."""
import math

import numpy as np

from .density import beam

STEEP = 0.7             # cosine of incidence below which the slope is what costs most density


def cell_at(P, x, y):
    """Index into P.cells of the cell holding the local point (x, y), or None outside."""
    s, X, Y = P.p.dens_cell, P.grid.X, P.grid.Y
    c = int(math.floor((x - X[0, 0]) / s + 0.5))
    r = int(math.floor((y - Y[0, 0]) / s + 0.5))
    if not (0 <= r < X.shape[0] and 0 <= c < X.shape[1]) or not P.grid.ins[r, c]:
        return None
    return int(np.count_nonzero(P.grid.ins[:r]) + np.count_nonzero(P.grid.ins[r, :c]))


def scans_at(P, k, j):
    """Numbers of the scans that fly sample j of line k (two where a cut is repeated)."""
    return [s["index"] for s in P.scans if any(
        q["kind"] == "line" and q["line"] == k and q["i0"] <= j <= q["i1"] for q in s["pieces"])]


def explain(P, i):
    """Everything about cell i. `lines` holds one entry per line near enough to matter, those
    that see the cell first; `why` is None, or what keeps that line from seeing it."""
    p, Q = P.p, P.cells[i:i + 1]
    reach = p.rmax * math.sin(p.alpha) + 5
    seen, lost = [], []
    for k, L in enumerate(P.flown):
        d2 = ((L.xy - Q[0, :2]) ** 2).sum(axis=1)
        j = int(np.argmin(d2))
        if d2[j] > reach ** 2:
            continue
        b = {n: a[0] for n, a in beam(P.T, L, Q, np.array([j]), p).items()}
        why = ("the line ends before it" if not 0 < j < len(L.xy) - 1 else
               "outside the scan angle" if not b["in_fan"] else
               "out of range" if not b["in_range"] else
               "hidden behind terrain" if not b["clear"] else
               "the slope faces away" if not b["facing"] else None)
        v = L.prof["v"]
        (lost if why else seen).append(dict(
            line=k, sample=j, scans=scans_at(P, k, j), why=why, speed=float(v),
            density=0.0 if why else float(b["val"] / v), range=float(b["R"]),
            scan_angle=math.degrees(b["angle"]), incidence=math.degrees(math.acos(min(1.0, b["cosi"]))),
            spread=float(b["spread"]), source=(float(L.xy[j, 0]), float(L.xy[j, 1]), float(L.z[j]))))
    seen.sort(key=lambda e: -e["density"])
    lost.sort(key=lambda e: e["range"])
    n = P.T.normal(Q[:, 0], Q[:, 1])[0]
    e = dict(cell=i, xy=(float(Q[0, 0]), float(Q[0, 1])), ground=float(Q[0, 2]), size=p.dens_cell,
             slope=math.degrees(math.acos(min(1.0, float(n[2])))), density=float(P.density["rho"][i]),
             target=float(p.rho), lines=seen + lost)
    e["reason"] = _reason(e, seen, lost, p)
    return e


def _reason(e, seen, lost, p):
    """One sentence on why the cell is below the target ('' when it is not)."""
    if e["density"] >= e["target"]:
        return ""
    if not seen:
        if not lost:
            return "No line passes near enough."
        why = [q["why"] for q in lost]
        top = max(dict.fromkeys(why), key=why.count)
        return f"No line sees it: {top}" + (" for all of them." if len(set(why)) == 1 and len(why) > 1 else ".")
    best = seen[0]
    if math.cos(math.radians(best["incidence"])) < STEEP:
        slant = f"{best['incidence']:.0f}° off square, on a {e['slope']:.0f}° slope."
        text = (f"Only line {best['line'] + 1} sees it, and at a slant: {slant}" if len(seen) == 1 else
                f"The beams strike the ground at a slant: {slant}")
    elif any(q["why"] == "hidden behind terrain" for q in lost):
        text = f"Terrain hides it from line {next(q['line'] for q in lost if q['why'] == 'hidden behind terrain') + 1}."
    elif best["range"] > 1.5 * p.h0:
        text = f"The nearest line is {best['range']:.0f} m away."
    elif len(seen) == 1:
        text = f"Only line {best['line'] + 1} sees it."
    else:
        text = "The lines that see it fly too fast for it."
    need = best["density"] * best["speed"] / max(e["target"] - e["density"] + best["density"], 1e-9)
    if p.vmin <= need < best["speed"]:
        text += f" Line {best['line'] + 1} at {math.floor(need * 10) / 10:.1f} m/s would reach the target."
    return text
